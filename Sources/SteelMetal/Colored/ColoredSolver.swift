import Foundation
import Metal
import simd

/// The parameter block of one substep, as the kernels declare it (`StepParams` in Common.metal).
private struct StepParameters {
    var dt: Float = 0
    var substep: UInt32 = 0
    /// Which half of the warm-start and anchor tables this substep reads; the other is written.
    var parity: UInt32 = 0
    var iterations: UInt32 = 0
    var phase: Float = 0
    var frameDt: Float = 0
    var baumgarte: Float = 0
    var maxDepenetration: Float = 0
    var gravity = SIMD4<Float>()
    var substeps: UInt32 = 0
    var warmStartScale: Float = 0
    var targetFrames: UInt32 = 0
    var drivenDofs: UInt32 = 0
    var integralCount: UInt32 = 0
    var regularization: Float = 0
    var detectionSlack: Float = 0
    var narrowGroups: UInt32 = 0
    /// The grabbed point in its body's frame, with the body index in w.
    var pickLocal = SIMD4<Float>()
    /// Where the grabbed point is pulled to, with 1 in w while a grab is active.
    var pickTarget = SIMD4<Float>()
}

/// Counters the step leaves for the host.
public struct ColoredStatistics: Equatable, Sendable {
    /// Contacts and colors of the last substep.
    public var contacts = 0, colors = 0
    /// Bodies asleep after the last substep.
    public var sleepingNodes = 0
    /// Peaks since the last reset. Detected contacts, broad-phase pairs and contact body pairs are
    /// counted before they are clipped to the scene's capacities (`ColoredPackedScene.capacity`), so a
    /// peak over a capacity means the step lost some; `ColoredSolver` stops the process when it sees one.
    public var peakDetectedContacts = 0, peakPairs = 0, peakBodyPairs = 0, peakColors = 0, peakDenseRows = 0
    /// The most shapes the broad phase had to test against every shape (BroadPhase.metal): those
    /// too large for its grid, as a plane is. Many of them make the broad phase slow, never wrong.
    public var peakLargeShapes = 0

    /// Each peak that is bounded by a capacity, with that capacity and the key of the scene's
    /// `solver` block that sets it.
    public func peaks(
        against capacity: ColoredScenePacker.Capacities
    ) -> [(name: String, peak: Int, capacity: Int, sceneKey: String)] {
        let keys = ColoredScenePacker.Capacities.sceneKeys
        return [
            ("broad-phase pairs", peakPairs, capacity.pairs, keys.pairs),
            ("detected contacts", peakDetectedContacts, capacity.contacts, keys.contacts),
            ("contact body pairs", peakBodyPairs, capacity.units, keys.units),
            ("rows inside articulations", peakDenseRows, capacity.articulationRows, keys.articulationRows),
        ]
    }
}

/// The colored step of one scene on one device.
///
/// A frame is every substep encoded into one compute pass of one command buffer; nothing waits on
/// the GPU in between. `step()` returns as soon as the frame is committed, and the body poses in
/// `poses` are those of the last completed frame.
public final class ColoredSolver {
    private typealias Code = ColoredStepCode
    public let scene: ColoredPackedScene
    public let device: MTLDevice
    public private(set) var frame = 0
    /// Seconds a frame simulates, in `substeps` steps. Starts at the scene's.
    var frameDuration: Double
    /// Simulated seconds since creation or the last reset.
    public var time = 0.0
    /// GPU seconds of the last frame that `advance` stepped.
    var lastAdvanceGPUSeconds: Double?
    /// Substeps per frame, from 1 to `ColoredScenePacker.Capacity.substeps`. Starts at the scene's.
    var substeps: Int {
        didSet { precondition((1...ColoredScenePacker.Capacity.substeps).contains(substeps), "substeps out of range") }
    }
    /// Solver iterations per substep. Starts at the scene's.
    var iterations: Int
    /// Gravity. Starts at the scene's.
    var gravity: SIMD3<Float>
    /// Contacts are detected once per frame, from each body's motion at that moment. With a slack,
    /// they are detected again within the frame when a body leaves the path that motion gave it
    /// by more than this fraction of its bounding radius, so a contact the candidates missed is
    /// found while the bodies overlap by about that much at most; on scenes full of bouncing or
    /// pouring bodies that is most substeps. Nil: once per frame only, and such a contact is found
    /// at the next frame.
    public var detectionSlack: Float?
    /// Rebuild the collision candidates each substep. Use this when the application needs
    /// contacts for the current poses even after an unexpected impact or change in motion.
    /// Takes precedence over adaptive detection slack.
    public var detectsContactsEverySubstep = false
    /// Whether the iteration count can change: a scene that starts friction at a fixed iteration
    /// compiles that iteration into its kernels.
    var iterationsAreAdjustable: Bool { (scene.constants["FSTART"] ?? 0) == 0 }

    private struct Dispatch {
        let stage: ColoredStage
        let strides: [UInt64]
        let pipeline: MTLComputePipelineState
        let bindings: [(index: Int, buffer: MTLBuffer)]
        /// Threadgroup counts, or nil where the host picks the count per frame.
        let groups: MTLSize?
        let threads: MTLSize
    }

    /// Independent buffer planes; topology and clocks are shared, mutable state is not.
    public let batchWorlds: Int
    private let queue: MTLCommandQueue
    private var buffers: [ColoredBuffer: MTLBuffer] = [:]
    private var observationTimeStep: Float = 0
    private var observationWorlds: Set<Int> = []
    private let jointResponse: MTLBuffer
    /// Every body's twist after the last substep, every body's twist at the last detection, and
    /// the path that twist gives each body's centre
    /// (`request_detection` in Solve.metal).
    private let motion: MTLBuffer
    /// The rows of the closures between bodies, with the impulse each has accumulated and whether
    /// it has broken (Common.metal, ClosureRecord).
    private let closureRows: MTLBuffer
    /// Threadgroups of the narrow phase in the frame being encoded.
    private var narrowGroups = 1024
    /// The stages a substep encodes, in order, and the loop stages of a sequenced step by the
    /// stage they belong to.
    private var dispatches: [Dispatch] = []
    private var loopDispatches: [ColoredStage: Dispatch] = [:]
    /// Threadgroups of 256 threads an M5 runs at once: a loop dispatched over more only queues.
    private static let concurrentGroups = 32
    /// The parameter slot shared by the parts of a sequenced stage.
    private var sequencedParameterSlot = 0
    private var partSeconds: [String: (seconds: Double, dispatches: Int)]?
    private var partError: Error?
    /// A scene of thousands of bodies: the host sequences prepare and the solve (Prepare.metal,
    /// Solve.metal).
    private let sequencesSolve: Bool
    private let sweepSchedule:
        (contactsThenJoints: Bool, momentum: Bool, patches: Bool, torsion: Bool, velocityIterations: Int, colors: Int)
    /// The exact colors whose rows get a dispatch of their own in a sweep, and the threadgroups of
    /// each, for the frame being encoded. Any choice solves every row.
    private var colorDispatches = (colors: 16, groups: 8, unitGroups: 8)
    /// Threadgroups of the per-substep contact update in the frame being encoded.
    private var updateGroups = 16
    /// Coloring rounds dispatched over many threadgroups at a detection of the frame being encoded.
    private var coloringRounds = 32
    private let parameters: MTLBuffer
    // Each slot holds the viewer world parameters followed by the common unpicked parameters.
    private let parameterStride = 2 * MemoryLayout<StepParameters>.stride
    /// Frames whose parameter blocks may be in use by the GPU at once.
    private static let framesInFlight = 3
    private let inFlight = DispatchSemaphore(value: ColoredSolver.framesInFlight)
    private var substepCount = 0
    private(set) var initialCoordinates: [Float] = []
    private(set) var initialRates: [Float] = []
    private var phase: Double = 0
    private var pick: (local: SIMD4<Float>, target: SIMD4<Float>)?
    /// Edited records from the otherwise shared scene table.
    private var runtimeConstraintFloats: [Int: SIMD4<Float>] = [:]
    private let bodyTable: Int
    private let keepWarm: GPUKeepWarm?

    /// - Parameter keepsGPUWarm: hold the GPU at its working clock between frames (see
    ///   `GPUKeepWarm`). Without it a frame paced at display rate takes about three times longer.
    public init(scene: ColoredPackedScene, device: MTLDevice, keepsGPUWarm: Bool = true, batchWorlds: Int = 1) throws {
        precondition(MemoryLayout<StepParameters>.stride == 112, "StepParameters must match StepParams in Common.metal")
        var scene = scene
        // A smaller scan covers these articulations while leaving room for other worlds.
        if batchWorlds > 1, scene.constants["WIDE"] == 0,
            let articulations = scene.constants["NA"], articulations <= 256
        {
            scene.constants["PWG"] = 256
        }

        guard batchWorlds > 0 else {
            throw ColoredSolverError.scene("independent batching requires a positive world count")
        }
        guard Int(scene.constants["NA"] ?? 0) <= Code.solveThreads else {
            throw ColoredSolverError.scene("solve width must cover every articulation (NA)")
        }
        self.batchWorlds = batchWorlds
        self.scene = scene
        self.device = device
        substeps = scene.substeps
        frameDuration = 1 / scene.framesPerSecond
        iterations = scene.iterations
        gravity = scene.gravity
        guard let queue = device.makeCommandQueue() else { throw ColoredSolverError.device("no command queue") }
        self.queue = queue
        queue.label = "steel colored step"
        keepWarm = keepsGPUWarm ? try GPUKeepWarm(device: device) : nil
        var strides: [ObjectIdentifier: UInt64] = [:]
        func makeBuffer(_ length: Int, _ label: String, shared: Bool = false) throws -> MTLBuffer {
            guard length <= Int.max - 255 else { throw ColoredSolverError.device("buffer size overflow") }
            let plane = (max(length, 1) + 255) / 256 * 256
            let (total, overflow) = plane.multipliedReportingOverflow(by: shared ? 1 : batchWorlds)
            guard !overflow, total <= device.maxBufferLength else {
                throw ColoredSolverError.device("batched buffer exceeds device limit: \(label)")
            }
            guard let buffer = device.makeBuffer(length: total, options: .storageModeShared) else {
                throw ColoredSolverError.device("no memory for \(label) (\(length) bytes)")
            }
            buffer.label = label
            memset(buffer.contents(), 0, total)
            strides[ObjectIdentifier(buffer)] = shared ? 0 : UInt64(plane)
            return buffer
        }
        for buffer in ColoredBuffer.allCases {
            guard let contents = scene.buffers[buffer] else {
                throw ColoredSolverError.scene("the packed scene has no \(buffer.rawValue) buffer")
            }
            buffers[buffer] = try makeBuffer(contents.size, buffer.rawValue, shared: buffer == .sceneFloats || buffer == .sceneWords)
        }
        func constant(_ name: String) throws -> Int {
            guard let value = scene.constants[name] else {
                throw ColoredSolverError.scene("the packed scene has no constant \(name)")
            }
            return Int(value)
        }
        jointResponse = try makeBuffer(max(try constant("ND") * constant("NDA"), 1) * 4, "joint response")
        let candidates = try makeBuffer((1 + 8 * (try constant("MAXC"))) * 16, "contact candidates")
        motion = try makeBuffer(max(5 * (try constant("NB")), 1) * 16, "body motion")
        closureRows = try makeBuffer(max(try constant("NPIN"), 1) * constant("PINR") * 16, "closure rows")
        // Per-body scratch for scenes too large for threadgroup memory (Common.metal, BODY_SCRATCH).
        let bodySlots = try constant("NBP"), linkSlots = try constant("NLP")
        let buckets = try constant("GRID_BUCKETS")
        let grid = try makeBuffer((2 * buckets + 1 + 24 * (try constant("NS"))) * 4, "broad-phase grid")
        sequencesSolve = scene.constants["WIDE"] == 1
        sweepSchedule = (
            contactsThenJoints: scene.constants["CTI"] == 1, momentum: scene.constants["NEST"] == 1,
            patches: scene.constants["PATCH"] == 1, torsion: scene.constants["TORS"] == 1,
            velocityIterations: try constant("VELITERS"), colors: try constant("NCOL")
        )
        let responses = try makeBuffer(try constant("MAXC") * constant("RSP") * 16, "link responses")
        let bodyResponse = try makeBuffer(max(try constant("NB"), 1) * 3 * 16, "body responses")
        let jointRates = try makeBuffer(max(try constant("NDP"), 1) * 4, "joint rates")
        let momentum = try makeBuffer(8, "momentum")
        let solveScratch = try makeBuffer(2 * (try constant("NBP2")) * 16, "solve body scratch")
        let prepareScratch = try makeBuffer((bodySlots + linkSlots) * 4, "prepare body scratch")
        let colorScratch = try makeBuffer(bodySlots * (try constant("NCOLW")) * 4, "coloring masks")
        let coloringWork = try makeBuffer(try constant("MAXC") * 16, "coloring work")
        // Two more words: the contacts a coloring round left uncolored, and whether the coloring is finished.
        let countScratch = try makeBuffer((bodySlots + 2) * 4, "coloring counts")
        parameters = try makeBuffer(
            parameterStride * ColoredScenePacker.Capacity.substeps * (Self.framesInFlight + 1), "step parameters", shared: true)

        bodyTable = try constant("SF_BODY")
        var shaderConstants = scene.constants
        if sequencesSolve && batchWorlds > 1 { shaderConstants["WIDE_BATCHED"] = 1 }
        let shaders = ColoredShaders(constants: shaderConstants)
        func size(_ width: Int, _ height: Int = 1) -> MTLSize { MTLSize(width: width, height: height, depth: 1) }
        let shapes = try constant("NS")
        let collision = try ColoredContactDetection(
            rawPoints: buffers[.rawContacts]!, counters: buffers[.counters]!, pointCapacity: constant("MAXC"),
            shapes: shapes, gridLevels: constant("GRID_LEVELS"), usesCellMasks: scene.constants["PAIR_CELL_MASKS"] == 1)
        let contacts = collision.manifolds.capacity
        // The sorted list is complete before reduction. Its old raw buffer can hold the
        // current keys and survivor flags.
        let reductionInputs: [(Int, ColoredBuffer)] = [
            (0, .sceneFloats), (2, .poses), (4, .counters), (6, .contacts), (14, .rawContacts),
        ]
        let solvePlan: [ColoredStagePlan] = [
            (
                .contactSortBlocks, [(6, .contacts), (13, .sortScratch)],
                size(contacts / (try constant("CSB"))), size(try constant("CSB") / 2)
            ),
            (
                .contactSortMerge, [(6, .contacts), (13, .sortScratch)],
                size(contacts / 1024), size(256)
            ),
            (.reductionKeys, reductionInputs, nil, size(64)),
            (.reductionWinners, reductionInputs, nil, size(64)),
            (
                .contactReduce,
                [
                    (0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts),
                    (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics),
                ],
                size(1), size(try constant("PWG"))
            ),
            (
                .contactReduceWide,
                [
                    (0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts),
                    (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics),
                ],
                nil, size(Code.wideThreads)
            ),
            (
                .contactRefresh,
                [(0, .sceneFloats), (2, .poses), (4, .counters), (6, .contacts), (7, .schedule), (11, .statistics)],
                size(1), size(Code.refreshThreads)
            ),
            (
                .contactRefreshWide,
                [(0, .sceneFloats), (2, .poses), (4, .counters), (6, .contacts), (7, .schedule), (11, .statistics)],
                nil, size(Code.wideThreads)
            ),
            (.contactUpdate, [(2, .poses), (6, .contacts)], nil, size(Code.wideThreads)),
            (
                .prepare,
                [
                    (0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts),
                    (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics),
                ],
                size(1), size(try constant("PWG"))
            ),
            (
                .prepareWide,
                [
                    (0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts),
                    (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics),
                ],
                nil, size(Code.wideThreads)
            ),
            (
                .solve,
                [
                    (0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (7, .schedule),
                    (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics),
                ],
                size(1), size(Code.solveThreads)
            ),
            (
                .solveWide,
                [
                    (0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (7, .schedule),
                    (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics),
                ],
                nil, size(Code.solveThreads)
            ),
        ]
        let stages = ColoredStage.stages(constants: scene.constants)
        for (stage, uses, groups, threads) in collision.stages + solvePlan where stages.compiled.contains(stage) {
            let descriptor = MTLComputePipelineDescriptor()
            descriptor.computeFunction = try shaders.function(stage, device: device)
            descriptor.maxTotalThreadsPerThreadgroup = threads.width * threads.height
            descriptor.label = stage.rawValue
            let pipeline: MTLComputePipelineState
            do {
                pipeline = try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil)
            } catch {
                throw ColoredShaderError.compile(stage: stage, message: "\(error)")
            }
            var bindings = uses.map { (index: $0.0, buffer: buffers[$0.1]!) }
            bindings += collision.bindings(for: stage, motion: motion, grid: grid)
            if stage == .solve || stage == .solveWide {
                bindings += [
                    (index: 12, buffer: jointResponse), (index: 6, buffer: motion), (index: 17, buffer: bodyResponse),
                    (index: 18, buffer: responses),
                ]
                bindings.append((index: 14, buffer: solveScratch))
                // What a solve the host sequences keeps between its dispatches.
                if sequencesSolve { bindings += [(index: 5, buffer: momentum), (index: 13, buffer: jointRates)] }
            }
            // Prepare builds the closures' rows and the solve sweeps them.
            if stage == .prepare || stage == .prepareWide || stage == .solve || stage == .solveWide {
                bindings.append((index: 19, buffer: closureRows))
            }
            if stage == .contactUpdate { bindings.append((index: 12, buffer: candidates)) }
            if stage == .contactRefresh || stage == .contactRefreshWide {
                bindings += [
                    (index: 5, buffer: coloringWork),
                    (index: 12, buffer: candidates), (index: 13, buffer: colorScratch),
                    (index: 14, buffer: countScratch),
                ]
            }
            if stage == .prepare || stage == .prepareWide || stage == .contactReduce || stage == .contactReduceWide {
                bindings += [(index: 12, buffer: prepareScratch), (index: 13, buffer: responses)]
            }
            if stage == .contactReduce, scene.constants["REDUCE_RUNS"] == 1 {
                bindings.append((index: 14, buffer: buffers[.rawContacts]!))
            }
            var bindingStrides = [UInt64](repeating: 0, count: 20)
            for binding in bindings { bindingStrides[binding.index] = strides[ObjectIdentifier(binding.buffer)]! }
            let dispatch = Dispatch(
                stage: stage, strides: bindingStrides, pipeline: pipeline, bindings: bindings, groups: groups, threads: threads)
            if stages.encoded.contains(stage) { dispatches.append(dispatch) }
            if let owner = stages.encoded.first(where: { $0.loops == stage }) { loopDispatches[owner] = dispatch }
        }
        reset()
        // All independent planes start with the same packed model. Keep one copy
        // for validating an upload before it clears live state and contact history.
        var q = [Float](repeating: 0, count: jointCoordinateCount)
        var qd = [Float](repeating: 0, count: jointDofCount)
        readJointState(coordinates: &q, rates: &qd)
        initialCoordinates = q
        initialRates = qd
    }

    /// Restores the scene's initial state. Call with no frame in flight.
    public func reset() {
        reset(using: scene)
    }

    private func reset(using packed: ColoredPackedScene) {
        waitUntilIdle()
        for table in [ColoredBuffer.sceneFloats, .sceneWords] {
            let buffer = buffers[table]!
            memset(buffer.contents(), 0, buffer.length)
            packed.buffers[table]?.initial?.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress { buffer.contents().copyMemory(from: base, byteCount: bytes.count) }
            }
        }
        let sceneRecords = buffers[.sceneFloats]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for (index, value) in runtimeConstraintFloats { sceneRecords[index] = value }
        for world in 0..<batchWorlds { resetPlane(world, using: packed) }
        narrowGroups = 1024
        frame = 0
        observationTimeStep = 0
        observationWorlds.removeAll()
        time = 0
        lastAdvanceGPUSeconds = nil
        substepCount = 0
        phase = 0
        pick = nil
    }

    private func resetPlane(_ world: Int, using packed: ColoredPackedScene) {
        for (key, contents) in packed.buffers where key != .sceneFloats && key != .sceneWords {
            let target = buffers[key]!
            let plane = worldContents(target, world)
            memset(plane, 0, target.length / batchWorlds)
            contents.initial?.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress { plane.copyMemory(from: base, byteCount: bytes.count) }
            }
        }
        for buffer in [jointResponse, closureRows, motion] {
            memset(worldContents(buffer, world), 0, buffer.length / batchWorlds)
        }
        let bodies = scene.bodyCount, initialMotion = worldContents(motion, world)
        let twists = worldContents(buffers[.twists]!, world)
        for copy in 0..<2 { (initialMotion + copy * bodies * 32).copyMemory(from: twists, byteCount: bodies * 32) }
        let poses = worldContents(buffers[.poses]!, world)
        for body in 0..<bodies {
            (initialMotion + bodies * 64 + body * 16).copyMemory(from: poses + body * 32, byteCount: 16)
        }
        worldContents(buffers[.counters]!, world).storeBytes(of: 1, toByteOffset: 12, as: UInt32.self)
    }

    private func validateResetLayout(_ packed: ColoredPackedScene) throws {
        let layoutIndependent = Set(["F_GRID_X", "F_GRID_Y", "F_GRID_Z", "PWG"])
        guard packed.constants.filter({ !layoutIndependent.contains($0.key) }) == scene.constants.filter({ !layoutIndependent.contains($0.key) }),
              packed.buffers.allSatisfy({ scene.buffers[$0.key]?.size == $0.value.size })
        else { throw ColoredSolverError.scene("reset changed the packed scene layout") }
    }

    /// The number of scalar mimic rows and authored loop closures in the input's order.
    public var mimicConstraintCount: Int { scene.mimicLayout.count }
    public var loopClosureCount: Int { scene.loopLayout.count }

    /// Edits a compiled scalar mimic between frames. In an independent batch the constraint
    /// table is shared, so the edit applies to every replica. State resets preserve edits.
    public func updateMimic(
        _ index: Int, offset: Float? = nil, scale: Float? = nil, enabled: Bool? = nil
    ) throws {
        guard (0..<mimicConstraintCount).contains(index) else { throw SteelConstraintUpdateError.invalidMimic(index) }
        waitUntilIdle()
        let records = buffers[.sceneFloats]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let i = scene.mimicLayout[index]
        var first = records[i], second = records[i + 1]
        var record = SteelMimicParameters(offset: second.z, scale: first.w, enabled: second.w == 0)
        try record.update(offset: offset, scale: scale, enabled: enabled)
        first.w = record.scale
        second.z = record.offset
        second.w = record.enabled ? 0 : 1
        records[i] = first
        records[i + 1] = second
        runtimeConstraintFloats[i] = first
        runtimeConstraintFloats[i + 1] = second
    }

    /// Edits an authored loop closure between frames, in the input's order. Anchors and axes
    /// use the endpoint body frames. In an independent batch the edit applies to every replica.
    public func updateLoopClosure(
        _ index: Int, enabled: Bool? = nil, parentAnchor: SIMD3<Float>? = nil, childAnchor: SIMD3<Float>? = nil,
        parentHingeAxis: SIMD3<Float>? = nil, childHingeAxis: SIMD3<Float>? = nil, restRotation: simd_quatf? = nil
    ) throws {
        guard scene.loopLayout.indices.contains(index) else { throw SteelConstraintUpdateError.invalidLoopClosure(index) }
        waitUntilIdle()
        let records = buffers[.sceneFloats]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        func xyz(_ v: SIMD4<Float>) -> SIMD3<Float> { SIMD3(v.x, v.y, v.z) }
        func store(_ i: Int, _ value: SIMD4<Float>) {
            records[i] = value
            runtimeConstraintFloats[i] = value
        }
        let identity = simd_quatf(real: 1, imag: .zero)
        switch scene.loopLayout[index] {
        case .dense(let slot):
            let i = Int(scene.constants["SF_LOOP"]!) + slot * 5
            let isHinge = records[i].w > 0.5
            var record = SteelClosureParameters(
                enabled: records[i + 1].w == 0, parentAnchor: xyz(records[i + 1]), childAnchor: xyz(records[i + 2]),
                parentHingeAxis: xyz(records[i + 3]), childHingeAxis: xyz(records[i + 4]), restRotation: identity)
            try record.update(
                enabled: enabled, parentAnchor: parentAnchor, childAnchor: childAnchor,
                parentHingeAxis: parentHingeAxis, childHingeAxis: childHingeAxis, restRotation: restRotation,
                isHinge: isHinge, isWeld: false)
            store(i + 1, SIMD4(record.parentAnchor, record.enabled ? 0 : 1))
            store(i + 2, SIMD4(record.childAnchor, 0))
            if isHinge {
                store(i + 3, SIMD4(record.parentHingeAxis, 0))
                store(i + 4, SIMD4(record.childHingeAxis, 0))
            }
        case .bodies(let slot):
            let i = Int(scene.constants["SF_PIN"]!) + slot * 4
            var head = records[i]
            let a = Int(head.x), b = Int(head.y)
            let parentCOM = a >= 0 ? centreOfMass(a) : .zero, childCOM = centreOfMass(b)
            let flags = UInt32(head.z), isWeld = flags & 1 != 0, isHinge = flags & 8 != 0
            let axis = Int(scene.constants["SF_PIN_AXIS"]!) + slot * 2
            var record = SteelClosureParameters(
                enabled: flags & 16 == 0, parentAnchor: xyz(records[i + 1]) + parentCOM,
                childAnchor: xyz(records[i + 2]) + childCOM,
                parentHingeAxis: isHinge ? xyz(records[axis]) : .zero,
                childHingeAxis: isHinge ? xyz(records[axis + 1]) : .zero,
                restRotation: isWeld ? simd_quatf(vector: records[i + 3]) : identity)
            try record.update(
                enabled: enabled, parentAnchor: parentAnchor, childAnchor: childAnchor,
                parentHingeAxis: parentHingeAxis, childHingeAxis: childHingeAxis, restRotation: restRotation,
                isHinge: isHinge, isWeld: isWeld)
            head.z = Float(record.enabled ? flags & ~16 : flags | 16)
            store(i, head)
            if parentAnchor != nil { store(i + 1, SIMD4(record.parentAnchor - parentCOM, 0)) }
            if childAnchor != nil { store(i + 2, SIMD4(record.childAnchor - childCOM, 0)) }
            if isHinge {
                store(axis, SIMD4(record.parentHingeAxis, 0))
                store(axis + 1, SIMD4(record.childHingeAxis, 0))
            }
            if isWeld { store(i + 3, record.restRotation.vector) }
            // Common.metal's ClosureRecord places the retained linear and angular impulses here.
            let base = slot * ColoredScenePacker.closureRecords + 39
            for world in 0..<batchWorlds {
                let impulses = worldContents(closureRows, world).assumingMemoryBound(to: SIMD4<Float>.self)
                impulses[base] = .zero
                impulses[base + 1] = .zero
            }
        }
    }

    /// Load a different initial state of the same packed model without recompiling kernels.
    public func reset(initialStateOf packed: ColoredPackedScene) throws {
        try validateResetLayout(packed)
        reset(using: packed)
    }

    /// Restore selected independent worlds atomically with respect to validation.
    /// World clocks and unselected contact histories retain their current values.
    public func reset(worlds: [Int: ColoredPackedScene]) throws {
        for (world, packed) in worlds {
            guard (0..<batchWorlds).contains(world) else { throw ColoredSolverError.scene("invalid world index") }
            try validateResetLayout(packed)
            guard packed.buffers[.sceneFloats] == scene.buffers[.sceneFloats],
                  packed.buffers[.sceneWords] == scene.buffers[.sceneWords]
            else { throw ColoredSolverError.scene("independent states must share the same model tables") }
        }
        waitUntilIdle()
        for (world, packed) in worlds { resetPlane(world, using: packed) }
        invalidateForceObservations(worlds: worlds.keys)
    }

    /// The buffer holding body poses: for body b, its centre of mass at float4 index `2 b` and its
    /// orientation (x, y, z, w) at `2 b + 1`.
    var poses: MTLBuffer { buffers[.poses]! }

    private func worldContents(_ buffer: MTLBuffer, _ world: Int) -> UnsafeMutableRawPointer {
        precondition((0..<batchWorlds).contains(world))
        return buffer.contents() + world * (buffer.length / batchWorlds)
    }
    /// Body flags in scene order, read after the last GPU step completes.
    public func bodyAwake(world: Int = 0) -> [Bool] {
        guard scene.constants["SLEEP"] == 1 else { return Array(repeating: true, count: scene.bodyCount) }
        let records = buffers[.sceneFloats]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let firstBody = bodyTable
        let firstSleep = Int(scene.constants["A_SLP"]!)
        let state = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
        return (0..<scene.bodyCount).map { body in
            let record = records[firstBody + body * 8]
            let articulation = Int(record.z)
            let node = articulation >= 0 ? scene.bodyCount + articulation : body
            return state[firstSleep + node * 4 + 1] == 0
        }
    }

    public func bodyPoses(world: Int) -> [Float] {
        let p = worldContents(poses, world).assumingMemoryBound(to: Float.self)
        return Array(UnsafeBufferPointer(start: p, count: scene.bodyCount * 8))
    }


    /// Body b's frame in the world, from its centre-of-mass pose: position and orientation
    /// (x, y, z, w). Reads the poses of the last completed frame.
    public func bodyFrame(_ body: Int, world: Int = 0) -> (position: SIMD3<Float>, orientation: SIMD4<Float>) {
        precondition((0..<scene.bodyCount).contains(body), "body index outside scene")
        let pose = worldContents(poses, world).bindMemory(to: SIMD4<Float>.self, capacity: scene.bodyCount * 2)
        let centre = pose[body * 2], q = pose[body * 2 + 1]
        return (SIMD3(centre.x, centre.y, centre.z) - Self.rotate(q, centreOfMass(body)), q)
    }

    /// A body's centre of mass in its own frame.
    func centreOfMass(_ body: Int) -> SIMD3<Float> {
        let records = buffers[.sceneFloats]!.contents().bindMemory(
            to: SIMD4<Float>.self, capacity: bodyTable + scene.bodyCount * 8)
        let record = records[bodyTable + body * 8 + 1]
        return SIMD3(record.x, record.y, record.z)
    }

    private static func rotate(_ q: SIMD4<Float>, _ v: SIMD3<Float>) -> SIMD3<Float> {
        let u = SIMD3(q.x, q.y, q.z)
        return v + 2 * simd_cross(u, simd_cross(u, v) + q.w * v)
    }

    public var jointCoordinateCount: Int { scene.jointLayout.coordinate.count }
    public var jointDofCount: Int { scene.jointLayout.dof.count }

    /// The joint coordinates and rates of the last finished frame, in the input's layout and the
    /// serial model's conventions (`ColoredPackedScene.FreeRoot`). Call with no frame in flight.
    public func readJointState(coordinates: inout [Float], rates: inout [Float], world: Int = 0) {
        readJointState(coordinates: &coordinates, rates: &rates, world: world, coordinateOffset: 0, rateOffset: 0)
    }

    func readJointState(coordinates: inout [Float], rates: inout [Float], world: Int, coordinateOffset: Int, rateOffset: Int) {
        let layout = scene.jointLayout
        precondition(coordinates.count >= coordinateOffset + jointCoordinateCount && rates.count >= rateOffset + jointDofCount)
        let state = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
        let firstCoordinate = Int(scene.constants["A_Q"] ?? 0), firstRate = Int(scene.constants["A_QD"] ?? 0)
        for (index, packed) in layout.coordinate.enumerated() where packed >= 0 {
            coordinates[coordinateOffset + index] = state[firstCoordinate + packed]
        }
        for (index, packed) in layout.dof.enumerated() where packed >= 0 { rates[rateOffset + index] = state[firstRate + packed] }
        let twists = worldContents(buffers[.twists]!, world).assumingMemoryBound(to: SIMD4<Float>.self)
        func quaternion(_ q: SIMD4<Double>) -> simd_quatf { simd_quatf(vector: SIMD4<Float>(q)) }
        for root in layout.freeRoots {
            let frame = bodyFrame(root.body, world: world)
            let toParent = quaternion(root.parentFrame.rotation).inverse
            var linear = SIMD3<Float>(), angular = SIMD3<Float>()
            if root.floating {
                // The step keeps a base's rate at the body's origin; the convention is the centre of mass's.
                angular = SIMD3(
                    state[firstRate + layout.dof[root.dof] + 3], state[firstRate + layout.dof[root.dof] + 4],
                    state[firstRate + layout.dof[root.dof] + 5])
                let origin = SIMD3(
                    state[firstRate + layout.dof[root.dof]], state[firstRate + layout.dof[root.dof] + 1],
                    state[firstRate + layout.dof[root.dof] + 2])
                linear = origin + simd_cross(angular, Self.rotate(frame.orientation, centreOfMass(root.body)))
            } else {
                // A free body's coordinates: the joint's transform, from the body's pose.
                let pose = simd_quatf(vector: frame.orientation)
                let child = quaternion(root.childFrame.rotation)
                let rotation = toParent * pose * child
                let position = toParent.act(
                    frame.position + pose.act(SIMD3<Float>(root.childFrame.position))
                        - SIMD3<Float>(root.parentFrame.position))
                for k in 0..<3 { coordinates[coordinateOffset + root.coordinate + k] = position[k] }
                for k in 0..<4 { coordinates[coordinateOffset + root.coordinate + 3 + k] = rotation.vector[k] }
                linear = simd_make_float3(twists[root.body * 2])
                angular = simd_make_float3(twists[root.body * 2 + 1])
            }
            linear = toParent.act(linear)
            angular = toParent.act(angular)
            for k in 0..<3 {
                rates[rateOffset + root.dof + k] = linear[k]
                rates[rateOffset + root.dof + 3 + k] = angular[k]
            }
        }
    }

    /// Closures between bodies that have broken since the last reset.
    var brokenClosures: Int {
        let count = Int(scene.constants["NPIN"] ?? 0), records = Int(scene.constants["PINR"] ?? 0)

        // The last record of a closure's row holds whether it has broken (Common.metal, ClosureRecord).
        return (0..<batchWorlds).reduce(0) { total, world in
            let rows = worldContents(closureRows, world).assumingMemoryBound(to: SIMD4<Float>.self)
            return total + (0..<count).filter { rows[$0 * records + records - 1].x != 0 }.count
        }
    }

    /// Sets the drives' targets, one position and one velocity per dof in the input's layout. They
    /// hold until set again. Call with no frame in flight.
    public func setDriveTargets(positions: [Float], velocities: [Float], world: Int = 0) {
        setDriveTargets(positions: positions[...], velocities: velocities[...], world: world)
    }

    func setDriveTargets(positions: ArraySlice<Float>, velocities: ArraySlice<Float>, world: Int) {
        precondition(positions.count >= jointDofCount && velocities.count >= jointDofCount)
        let state = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
        let firstPosition = Int(scene.constants["A_TGT"] ?? 0), firstVelocity = Int(scene.constants["A_TGTV"] ?? 0)
        for (index, packed) in scene.jointLayout.dof.enumerated() where packed >= 0 {
            state[firstPosition + packed] = positions[positions.startIndex + index]
            state[firstVelocity + packed] = velocities[velocities.startIndex + index]
        }
    }

    /// Applied forces in the public joint layout, held through the next advance.
    func setJointForces(_ forces: ArraySlice<Float>, world: Int) {
        let state = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
        let firstJoint = Int(scene.constants["A_JF"] ?? 0)
        let firstBody = Int(scene.constants["A_BF"] ?? 0)
        for (index, packed) in scene.jointLayout.dof.enumerated() where packed >= 0 {
            state[firstJoint + packed] = forces[forces.startIndex + index]
        }
        for root in scene.jointLayout.freeRoots where !root.floating {
            let axes = simd_quatf(vector: SIMD4<Float>(root.parentFrame.rotation))
            let d = forces.startIndex + root.dof
            let force = axes.act(SIMD3(forces[d], forces[d + 1], forces[d + 2]))
            let torque = axes.act(SIMD3(forces[d + 3], forces[d + 4], forces[d + 5]))
            for k in 0..<3 {
                state[firstBody + root.body * 8 + k] = force[k]
                state[firstBody + root.body * 8 + 4 + k] = torque[k]
            }
        }
    }

    /// Pulls a point of a body, given in the body's frame, toward a target with the mouse spring,
    /// until `releasePick`.
    func setPick(body: Int, localPoint: SIMD3<Float>, target: SIMD3<Float>) {
        pick = (SIMD4(localPoint - centreOfMass(body), Float(body)), SIMD4(target, 1))
    }
    func releasePick() { pick = nil }

    /// The stages a frame encodes, for profiling (`stepProfiled`).
    public var stages: [ColoredStage] { ColoredStage.stages(constants: scene.constants).encoded }

    /// Stops on capacity overflow. Use `checkCapacity()` to handle the error.
    public func requireCapacity() {
        do { try checkCapacity() } catch { fatalError(String(describing: error)) }
    }

    public func checkCapacity() throws {
        for world in 0..<batchWorlds {
            for (name, peak, capacity, key) in statistics(world: world).peaks(against: scene.capacity) where peak > capacity {
                throw ColoredSolverError.capacity("world \(world), scene \(scene.name): \(peak) \(name), capacity \(capacity) (solver.\(key))")
            }
        }
    }

    public var statistics: ColoredStatistics { statistics(world: 0) }
    public func statistics(world: Int) -> ColoredStatistics {
        let words = worldContents(buffers[.statistics]!, world).bindMemory(to: UInt32.self, capacity: 16)
        return ColoredStatistics(
            contacts: Int(words[5]), colors: Int(words[6]), sleepingNodes: Int(words[8]),
            peakDetectedContacts: Int(words[10]), peakPairs: Int(words[4]), peakBodyPairs: Int(words[9]),
            peakColors: Int(words[2]), peakDenseRows: Int(words[7]), peakLargeShapes: Int(words[12]))
    }

    /// Encodes and commits one frame; returns without waiting for the GPU. Blocks only when the
    /// GPU is already `framesInFlight` frames behind.
    @discardableResult
    public func step() throws -> MTLCommandBuffer {
        inFlight.wait()
        do { try checkCapacity() } catch {
            inFlight.signal()
            throw error
        }
        guard let commands = queue.makeCommandBuffer(), let encoder = commands.makeComputeCommandEncoder() else {
            inFlight.signal()
            throw ColoredSolverError.device("no command buffer")
        }
        commands.label = "steel frame \(frame)"
        encoder.label = "colored step"
        chooseDispatchSizes()
        let block = frame % (Self.framesInFlight + 1)
        for substep in 0..<substeps {
            let slot = block * ColoredScenePacker.Capacity.substeps + substep
            writeParameters(slot: slot, substep: substep)
            substepCount += 1
            encoder.pushDebugGroup("substep \(substep + 1) of \(substeps)")
            for dispatch in dispatches where runs(dispatch.stage, inSubstep: substep) {
                encode(dispatch, substep: substep, parameterSlot: slot, into: encoder)
            }
            encoder.popDebugGroup()
        }
        encoder.endEncoding()
        commands.addCompletedHandler { [weak self] finished in
            guard let self else { return }
            self.keepWarm?.frameFinished(gpuSeconds: finished.gpuEndTime - finished.gpuStartTime)
            self.inFlight.signal()
        }
        keepWarm?.frameStarted()
        commands.commit()
        recordObservationClock()
        frame += 1
        phase += frameDuration
        time += frameDuration
        return commands
    }

    /// Steps one frame with every dispatch in its own command buffer and returns the GPU seconds
    /// of each stage, summed over the substeps. The extra submissions inflate the times; use them
    /// to rank the stages, not as the frame's cost.
    /// A frame timed dispatch by dispatch within the sequenced stages (a scene of thousands of
    /// bodies): GPU seconds and dispatches by stage and part. The other stages are not in it.
    public func stepProfiledParts() throws -> [String: (seconds: Double, dispatches: Int)] {
        partSeconds = [:]
        defer {
            partSeconds = nil
            partError = nil
        }
        _ = try stepProfiled()
        return partSeconds!
    }

    public func stepProfiled() throws -> [ColoredStage: Double] {
        waitUntilIdle()
        try checkCapacity()
        var seconds: [ColoredStage: Double] = [:]
        chooseDispatchSizes()
        let block = frame % (Self.framesInFlight + 1)
        for substep in 0..<substeps {
            let slot = block * ColoredScenePacker.Capacity.substeps + substep
            writeParameters(slot: slot, substep: substep)
            substepCount += 1
            for dispatch in dispatches where runs(dispatch.stage, inSubstep: substep) {
                guard let commands = queue.makeCommandBuffer(), let encoder = commands.makeComputeCommandEncoder()
                else {
                    throw ColoredSolverError.device("no command buffer")
                }
                encode(dispatch, substep: substep, parameterSlot: slot, into: encoder)
                encoder.endEncoding()
                if let partError { throw partError }
                commands.commit()
                commands.waitUntilCompleted()
                if let error = commands.error { throw error }
                seconds[dispatch.stage, default: 0] += commands.gpuEndTime - commands.gpuStartTime
            }
        }
        recordObservationClock()
        frame += 1
        phase += frameDuration
        time += frameDuration
        try checkCapacity()
        return seconds
    }

    /// Per-frame detection dispatches only in the first substep. Adaptive detection dispatches
    /// throughout the frame and skips work unless the solve requested it.
    private func runs(_ stage: ColoredStage, inSubstep substep: Int) -> Bool {
        substep == 0 || detectsContactsEverySubstep || (detectionSlack ?? 0) > 0 || !stage.detectsContacts
    }

    /// Sizes the dispatches whose work the host cannot know while encoding, from the last frame
    /// that has finished. Every size does all the work; a good one does it fastest.
    ///
    /// - The narrow phase: a threadgroup per pair of the last detection, with a quarter to spare.
    /// - The loops over contacts (the contact update, the reduction, the coloring, the rows): two
    ///   threads per contact of the last substep, in at most 32 threadgroups, which is as many as
    ///   an M5 runs at once; more only queue.
    /// - A sequenced solve: a dispatch for each exact color of the last substep (one threadgroup
    ///   solves the batches, and any exact color beyond those), each with twice the threadgroups
    ///   that an even share of that substep's contacts would fill, and a thread per contact for
    ///   the unit loads.
    private func chooseDispatchSizes() {
        let words = buffers[.statistics]!.contents().bindMemory(to: UInt32.self, capacity: 16)
        let lastPairs = (0..<batchWorlds).map {
            Int(worldContents(buffers[.statistics]!, $0).assumingMemoryBound(to: UInt32.self)[11])
        }.max() ?? 0
        let wanted = lastPairs == 0 ? 1024 : lastPairs + lastPairs / 4 + 32
        narrowGroups = min(max(wanted, 64), scene.capacity.pairs)
        var contacts = Int(words[5]), colors = Int(words[6]), exactColors = Int(words[13])
        if sequencesSolve && batchWorlds > 1 {
            for world in 1..<batchWorlds {
                let stats = worldContents(buffers[.statistics]!, world).assumingMemoryBound(to: UInt32.self)
                contacts = max(contacts, Int(stats[5]))
                colors = max(colors, Int(stats[6]))
                exactColors = max(exactColors, Int(stats[13]))
            }
        }
        let widest = Self.concurrentGroups, threads = Code.wideThreads
        if contacts > 0 { updateGroups = min(max(2 * contacts / threads, 1), widest) }
        if colors > 0 {
            coloringRounds = min(colors + 8, 72)
            colorDispatches = (
                exactColors, min(max(2 * contacts / colors / threads, 1), 2 * widest),
                min(max(contacts / threads, 1), widest)
            )
        }
    }

    /// The sweeps of a solve, as the kernels read them (`ColoredStepCode.Sweep`): the warm start,
    /// the position iterations (contact rows then joint rows, or both together), then the
    /// velocity iterations.
    private var sweeps: [UInt32] {
        typealias Sweep = Code.Sweep
        let momentum = sweepSchedule.momentum ? Sweep.momentum : 0
        func iteration(_ index: Int) -> UInt32 { UInt32(index) << Sweep.iterationShift }
        var list = [Sweep.valid]
        if sweepSchedule.contactsThenJoints {
            list += (0..<iterations).map {
                Sweep.valid | Sweep.rows | momentum | Sweep.contactRows << Sweep.phaseShift | iteration($0)
            }
            list += (0..<iterations).map {
                Sweep.valid | Sweep.rows | Sweep.jointRows << Sweep.phaseShift | iteration($0)
            }
        } else {
            list += (0..<iterations).map { Sweep.valid | Sweep.rows | momentum | iteration($0) }
        }
        list += (0..<sweepSchedule.velocityIterations).map {
            Sweep.valid | Sweep.rows | Sweep.velocity | iteration(iterations + $0)
        }
        return list
    }

    /// Encodes a stage of a substep: one dispatch, or on a scene of thousands of bodies the
    /// stage's sequence of them. Both pipelines of a sequenced stage read the same buffers, which
    /// are bound once.
    private func encode(
        _ dispatch: Dispatch, substep: Int, parameterSlot slot: Int, into encoder: MTLComputeCommandEncoder
    ) {
        for binding in dispatch.bindings { encoder.setBuffer(binding.buffer, offset: 0, index: binding.index) }
        encoder.setBuffer(parameters, offset: slot * parameterStride, index: 15)
        dispatch.strides.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 20) }
        sequencedParameterSlot = slot
        guard let loops = loopDispatches[dispatch.stage] else { return encodeWhole(dispatch, parameterSlot: slot, into: encoder) }
        switch dispatch.stage {
        case .contactReduce: encodeSequencedReduce(dispatch, loops, into: encoder)
        case .contactRefresh:
            encodeSequencedRefresh(dispatch, loops, detects: runs(.contactReduce, inSubstep: substep), into: encoder)
        case .prepare: encodeSequencedPrepare(dispatch, loops, into: encoder)
        default: encodeSequencedSolve(dispatch, loops, into: encoder)
        }
    }

    /// One dispatch of a sequenced stage: its step (`SolveStep` or `PrepareStep` in Common.metal)
    /// and its threadgroups.
    private func run<Step>(
        _ dispatch: Dispatch, _ step: Step, groups: Int, name: String, into encoder: MTLComputeCommandEncoder
    ) {
        var step = step
        // Timing the parts: each dispatch is its own command buffer, with the stage's buffers.
        if partSeconds != nil {
            guard partError == nil else { return }
            guard let commands = queue.makeCommandBuffer(), let own = commands.makeComputeCommandEncoder() else {
                partError = ColoredSolverError.device("could not encode profiling dispatch for \(dispatch.stage.rawValue) \(name)")
                return
            }
            for binding in dispatch.bindings { own.setBuffer(binding.buffer, offset: 0, index: binding.index) }
            own.setBuffer(parameters, offset: sequencedParameterSlot * parameterStride, index: 15)
            dispatch.strides.withUnsafeBytes { own.setBytes($0.baseAddress!, length: $0.count, index: 20) }
            own.setComputePipelineState(dispatch.pipeline)
            own.setBytes(&step, length: MemoryLayout<Step>.size, index: 16)
            own.dispatchThreadgroups(
                MTLSize(width: groups, height: 1, depth: batchWorlds), threadsPerThreadgroup: dispatch.threads)
            own.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            if let error = commands.error {
                partError = error
                return
            }
            let key = "\(dispatch.stage.rawValue) \(name)"
            partSeconds![key, default: (0, 0)].seconds += commands.gpuEndTime - commands.gpuStartTime
            partSeconds![key]!.dispatches += 1
            return
        }
        encoder.setComputePipelineState(dispatch.pipeline)
        encoder.setBytes(&step, length: MemoryLayout<Step>.size, index: 16)
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: batchWorlds), threadsPerThreadgroup: dispatch.threads)
    }
    private func run(_ dispatch: Dispatch, part: UInt32, groups: Int = 1, into encoder: MTLComputeCommandEncoder) {
        run(dispatch, (part, UInt32(groups)), groups: groups, name: "part \(part)", into: encoder)
    }

    /// A detection's grouping: one threadgroup groups the contacts into units, the passes of the
    /// reduction each run over many, and one threadgroup gives the contacts kept their rows.
    private func encodeSequencedReduce(_ one: Dispatch, _ loops: Dispatch, into encoder: MTLComputeCommandEncoder) {
        run(one, part: Code.ReducePart.group.rawValue, into: encoder)
        let policy = Int(scene.constants["CONTACT_REDUCTION"] ?? 2)
        for pass in 0..<Code.reducePasses {
            if policy != 2 && (3...5).contains(pass) || policy == 0 && pass == 2 { continue }
            run(loops, part: UInt32(pass), groups: updateGroups, into: encoder)
        }
        run(one, part: Code.ReducePart.rows.rawValue, into: encoder)
    }

    /// The refresh stage. One threadgroup does what every substep needs. In a substep that can
    /// detect, the candidates are stored and counted over many threadgroups, one threadgroup
    /// sizes the palette, the coloring's rounds run over many, one threadgroup colors what they
    /// left, and the colors are stored over many.
    private func encodeSequencedRefresh(
        _ one: Dispatch, _ loops: Dispatch, detects: Bool, into encoder: MTLComputeCommandEncoder
    ) {
        typealias Part = Code.RefreshPart
        run(one, part: Part.open.rawValue, into: encoder)
        guard detects else { return }
        run(loops, part: Part.store.rawValue, groups: updateGroups, into: encoder)
        run(loops, part: Part.count.rawValue, groups: updateGroups, into: encoder)
        run(one, part: Part.palette.rawValue, into: encoder)
        run(loops, part: Part.mark.rawValue, groups: updateGroups, into: encoder)
        for round in 0..<coloringRounds {
            run(loops, part: (round == 0 ? Part.firstReset : Part.reset).rawValue, groups: updateGroups, into: encoder)
            run(loops, part: Part.bid.rawValue, groups: updateGroups, into: encoder)
            run(loops, part: Part.color.rawValue, groups: updateGroups, into: encoder)
        }
        run(one, part: Part.finish.rawValue, into: encoder)
        run(loops, part: Part.storeColors.rawValue, groups: updateGroups, into: encoder)
    }

    /// A substep's prepare: the warm-start tables are cleared over many threadgroups, one
    /// threadgroup does what comes before the rows, the rows and then the units' torsion and
    /// patch rows are built over many, and one threadgroup does what comes after.
    private func encodeSequencedPrepare(_ one: Dispatch, _ loops: Dispatch, into encoder: MTLComputeCommandEncoder) {
        typealias Part = Code.PreparePart
        run(loops, part: Part.clear.rawValue, groups: Self.concurrentGroups, into: encoder)
        run(one, part: Part.open.rawValue, into: encoder)
        run(loops, part: Part.rows.rawValue, groups: updateGroups, into: encoder)
        if sweepSchedule.torsion {
            run(loops, part: Part.torsion.rawValue, groups: colorDispatches.unitGroups, into: encoder)
        }
        if sweepSchedule.patches {
            run(loops, part: Part.patches.rawValue, groups: colorDispatches.unitGroups, into: encoder)
        }
        run(one, part: Part.close.rawValue, into: encoder)
    }

    /// A substep's solve: between two sweeps one threadgroup finishes the first and starts the
    /// second, the rows of each exact color of a sweep are a dispatch over many threadgroups, and
    /// so are the loops over bodies and rows that open and close the solve.
    private func encodeSequencedSolve(_ one: Dispatch, _ loops: Dispatch, into encoder: MTLComputeCommandEncoder) {
        typealias Part = Code.SolvePart
        typealias Loop = Code.SolveLoop
        typealias Sweep = Code.Sweep
        let dispatched = UInt32(colorDispatches.colors)
        func part(_ part: Part, finishing previous: UInt32 = 0, starting next: UInt32 = 0) {
            run(one, (previous, next, dispatched, part.rawValue, UInt32(1)), groups: 1, name: "\(part)", into: encoder)
        }
        func loop(_ color: UInt32, of sweep: UInt32 = 0, groups: Int) {
            let name = color < dispatched ? "a color's rows" : "\(Loop(rawValue: color).map { "\($0)" } ?? "\(color)")"
            run(loops, (UInt32(0), sweep, dispatched, color, UInt32(groups)), groups: groups, name: name, into: encoder)
        }
        let bodyGroups = min(max(scene.bodyCount / 128, 1), 2 * Self.concurrentGroups), rowGroups = updateGroups
        part(.open)
        loop(Loop.beginBodies.rawValue, groups: bodyGroups)
        loop(Loop.beginSlots.rawValue, groups: rowGroups)
        var previous: UInt32 = 0
        for sweep in sweeps {
            part(.between, finishing: previous, starting: sweep)
            // Joint-phase sweeps have no contact rows.
            if (sweep >> Sweep.phaseShift) & 3 != Sweep.jointRows {
                if sweepSchedule.patches && sweep & Sweep.rows != 0 {
                    loop(Loop.unitLoads.rawValue, of: sweep, groups: colorDispatches.unitGroups)
                }
                for color in 0..<colorDispatches.colors {
                    loop(UInt32(color), of: sweep, groups: colorDispatches.groups)
                }
            }
            previous = sweep
        }
        part(.between, finishing: previous)
        loop(Loop.warmClaim.rawValue, groups: rowGroups)
        loop(Loop.warmStore.rawValue, groups: rowGroups)
        if sweepSchedule.patches { loop(Loop.startPoses.rawValue, groups: bodyGroups) }
        loop(Loop.integrate.rawValue, groups: bodyGroups)
        part(.joints)
        if sweepSchedule.patches { loop(Loop.anchors.rawValue, groups: rowGroups) }
        loop(Loop.motion.rawValue, groups: bodyGroups)
        part(.close)
    }

    /// A stage that is one dispatch, with its buffers bound.
    private func encodeWhole(_ dispatch: Dispatch, parameterSlot slot: Int, into encoder: MTLComputeCommandEncoder) {
        encoder.setComputePipelineState(dispatch.pipeline)
        var groups = dispatch.groups
        if dispatch.stage == .narrowPhase { groups = MTLSize(width: narrowGroups, height: 1, depth: 1) }
        if [.buildManifolds, .reductionKeys, .reductionWinners].contains(dispatch.stage) {
            groups = MTLSize(width: updateGroups, height: 1, depth: 1)
        }
        if dispatch.stage == .contactUpdate {
            // The kernel strides over the candidates by the threads it is dispatched with.
            var count = UInt32(updateGroups)
            encoder.setBytes(&count, length: 4, index: 16)
            groups = MTLSize(width: updateGroups, height: 1, depth: 1)
        }
        // The non-sequenced shaders take one parameter block. Bind the viewer
        // pull on plane zero and the unpicked block on the remaining planes.
        if pick != nil, batchWorlds > 1, dispatch.stage == .prepare || dispatch.stage == .solve {
            groups!.depth = 1
            encoder.dispatchThreadgroups(groups!, threadsPerThreadgroup: dispatch.threads)
            for binding in dispatch.bindings {
                encoder.setBufferOffset(Int(dispatch.strides[binding.index]), index: binding.index)
            }
            encoder.setBufferOffset(slot * parameterStride + MemoryLayout<StepParameters>.stride, index: 15)
            groups!.depth = batchWorlds - 1
        } else {
            groups!.depth = batchWorlds
        }
        encoder.dispatchThreadgroups(groups!, threadsPerThreadgroup: dispatch.threads)
    }

    /// Waits for every committed frame to finish.
    public func waitUntilIdle() {
        for _ in 0..<Self.framesInFlight { inFlight.wait() }
        for _ in 0..<Self.framesInFlight { inFlight.signal() }
    }

    private func writeParameters(slot: Int, substep: Int) {
        var block = StepParameters()
        block.dt = Float(frameDuration / Double(substeps))
        block.substep = UInt32(substep)
        block.substeps = UInt32(substeps)
        block.parity = UInt32(substepCount % 2)
        block.iterations = UInt32(iterations)
        block.phase = Float(phase)
        block.frameDt = Float(frameDuration)
        block.baumgarte = scene.settings.baumgarte
        block.maxDepenetration = scene.settings.maxDepenetration
        block.gravity = SIMD4(gravity, 0)
        block.warmStartScale = scene.settings.warmStartScale
        block.targetFrames = scene.settings.targetFrames
        block.drivenDofs = scene.settings.drivenDofs
        block.integralCount = scene.settings.integralCount
        block.regularization = scene.settings.regularization
        block.detectionSlack = detectsContactsEverySubstep ? -1 : max(detectionSlack ?? 0, 0)
        block.narrowGroups = UInt32(narrowGroups)
        let destination = parameters.contents() + slot * parameterStride
        if batchWorlds > 1 {
            (destination + MemoryLayout<StepParameters>.stride).storeBytes(of: block, as: StepParameters.self)
        }
        if let pick {
            block.pickLocal = pick.local
            block.pickTarget = pick.target
        }
        destination.storeBytes(of: block, as: StepParameters.self)
    }
}

public enum ColoredSolverError: Error, CustomStringConvertible {
    case device(String)
    case scene(String)
    case capacity(String)

    public var description: String {
        switch self {
        case .device(let what): return "colored solver: \(what)"
        case .scene(let what), .capacity(let what): return "colored solver: \(what)"
        }
    }
}

extension ColoredSolver {
    private func observationConstant(_ name: String) -> Int { Int(scene.constants[name] ?? 0) }

    private func recordObservationClock() {
        guard scene.constants["OBSERVE"] == 1 else { return }
        observationTimeStep = Float(frameDuration / Double(substeps))
        observationWorlds = Set(0..<batchWorlds)
    }

    func invalidateForceObservations(worlds: some Sequence<Int>) {
        observationWorlds.subtract(worlds)
    }

    /// Contact force on side A. Calls wait for the most recently submitted frame.
    /// Rows and witnesses come from that frame's last substep, before integration.
    public func contactForces() -> [SteelContactForce] {
        guard scene.constants["OBS_CONTACT"] == 1, observationTimeStep > 0 else { return [] }
        waitUntilIdle()
        var result: [SteelContactForce] = []
        for world in 0..<batchWorlds where observationWorlds.contains(world) {
            forEachContactForce(world: world) { ids, a, b, point, normal, force in
                let base = world * scene.bodyCount
                result.append(SteelContactForce(
                    world: world, bodyA: a >= 0 ? base + a : -1,
                    bodyB: b >= 0 ? base + b : -1,
                    shapeA: Int(ids.y), shapeB: Int(ids.z), feature: ids.w,
                    point: point, normal: normal, wrench: SteelSpatialForce(force: force)))
            }
        }
        return result
    }

    /// Inbound joint force and torque about each body's start-of-substep centre
    /// of mass, in world axes. A sleeping articulation keeps its last valid result.
    /// Output is in batch-plane then packed-body order.
    public func bodyParentForces() -> [SteelSpatialForce] {
        guard scene.constants["OBS_PARENT"] == 1, observationTimeStep > 0 else { return [] }
        waitUntilIdle()
        let bodyTable = observationConstant("SF_BODY")
        let sceneRecords = buffers[.sceneFloats]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let output = observationConstant("A_OBREACT")
        return (0..<batchWorlds).flatMap { world in
            let art = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
            return (0..<scene.bodyCount).map { body in
                let link = Int(sceneRecords[bodyTable + 8 * body].w)
                guard link >= 0, observationWorlds.contains(world) else { return SteelSpatialForce() }
                return SteelSpatialForce(force: vector3(art, output + 6 * link + 3),
                                         torque: vector3(art, output + 6 * link))
            }
        }
    }

    private func vector3(_ source: UnsafePointer<Float>, _ offset: Int) -> SIMD3<Float> {
        SIMD3(source[offset], source[offset + 1], source[offset + 2])
    }

    private func forEachContactForce(
        world: Int, _ action: (SIMD4<UInt32>, Int, Int, SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) -> Void
    ) {
        let s = worldContents(buffers[.schedule]!, world).assumingMemoryBound(to: UInt32.self)
        let c = worldContents(buffers[.contacts]!, world).assumingMemoryBound(to: SIMD4<Float>.self)
        let rows = worldContents(buffers[.rows]!, world).assumingMemoryBound(to: SIMD4<Float>.self)
        let art = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
        let f = buffers[.sceneFloats]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let meta = observationConstant("S_META"), maxContacts = observationConstant("MAXC")
        let contactCount = min(Int(s[meta + 2]), maxContacts)
        let units = min(Int(s[meta]), observationConstant("MAXU"))
        let rowCount = min(Int(s[observationConstant("S_USTART") + units]), maxContacts)
        let stride = observationConstant("ROWS"), rowToContact = observationConstant("S_RCON")
        let dt = observationTimeStep

        func idsOf(_ contact: Int) -> (SIMD4<UInt32>, Int, Int) {
            let record = c[contact * 5 + 2]
            var ids = SIMD4(record.x.bitPattern, record.y.bitPattern, record.z.bitPattern, record.w.bitPattern)
            let a = Int(ids.x & 65535) - 1, b = Int(ids.x >> 16) - 1
            let shapeBase = observationConstant("SF_SHAPE")
            if Int(f[shapeBase + Int(ids.y) * 7].x) != a { (ids.y, ids.z) = (ids.z, ids.y) }
            return (ids, a, b)
        }

        for i in 0..<rowCount {
            let o = i * stride, contact = Int(s[rowToContact + i])
            guard contact < contactCount, rows[o + 1].w != 1e30 else { continue }
            let (ids, a, b) = idsOf(contact)
            let n = rows[o].steelXYZ, t1 = rows[o + 1].steelXYZ, t2 = rows[o + 2].steelXYZ
            let lambda = rows[o + 6]
            let force = -(n * lambda.x + t1 * lambda.y + t2 * lambda.z) / dt
            action(ids, a, b, c[contact * 5].steelXYZ, n, force)
        }
        let denseCount = min(Int(s[meta + 3]), observationConstant("MAXDENSE"))
        for i in 0..<denseCount {
            let o = observationConstant("A_DENSE") + i * observationConstant("DPS")
            let observed = art[o + observationConstant("DOBS")]
            guard observed >= 0, observed < Float(contactCount) else { continue }
            let contact = Int(observed)
            let (ids, a, b) = idsOf(contact)
            let n = vector3(art, o + 18), t1 = vector3(art, o + 12), t2 = vector3(art, o + 15)
            let l = vector3(art, o + 9)
            let point = c[contact * 5].steelXYZ
            action(ids, a, b, point, n, -(n * l.x + t1 * l.y + t2 * l.z) / dt)
        }
    }
}

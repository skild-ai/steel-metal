import Foundation
import Metal
import SteelCore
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
    var colorStep: UInt32 = 0
    var relaxation: Float = 1
    var restitutionSpeed: Float = 0
    var speculativeScale: Float = 1
    var contactGap: Float = 0
    var frictionGap: Float = 0
    var activeVelocityDrives: UInt32 = 0
    var freeSpeedLimits: UInt32 = 0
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
    private var hasFreeSpeedLimits: Bool
    private var runtimeOptions: SteelOptions

    public func updateStepSettings(_ update: SteelRuntimeSettings) throws {
        var changed = runtimeOptions
        try update.apply(to: &changed)
        runtimeOptions = changed
    }
    private let globalContactWorlds: Int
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
    var gravity: SIMD3<Float> {
        get { uniformGravity }
        set {
            if scene.constants["SLEEP"] == 1 { waitUntilIdle() }
            applyGravity(newValue, overrides: [])
        }
    }
    private var usesAuthoredGravity = false
    private var uniformGravity: SIMD3<Float>
    private var worldGravities: [SIMD3<Float>] = []

    /// Replace gravity for all independent planes. A single vector broadcasts to every plane.
    public func setWorldGravity(_ vectors: [SIMD3<Float>]) throws {
        let overrides = try steelGravityOverrides(vectors, worlds: batchWorlds)
        waitUntilIdle()
        applyGravity(vectors[0], overrides: overrides)
    }

    private func applyGravity(_ uniform: SIMD3<Float>, overrides: [SIMD3<Float>]) {
        if scene.constants["SLEEP"] == 1 {
            let start = Int(scene.constants["A_SLP"]!)
            let nodes = scene.bodyCount + Int(scene.constants["NA"]!)
            for world in 0..<batchWorlds {
                let old = worldGravities.isEmpty ? uniformGravity : worldGravities[world]
                guard usesAuthoredGravity || old != (overrides.isEmpty ? uniform : overrides[world]) else { continue }
                let art = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
                for n in 0..<nodes {
                    art[start + n * 4] = 0
                    art[start + n * 4 + 1] = 0
                    art[start + n * 4 + 3] = 1
                }
            }
        }
        usesAuthoredGravity = false
        uniformGravity = uniform
        worldGravities = overrides
        for world in overrides.indices { writeGravity(world: world) }
    }

    private func writeGravity(world: Int) {
        let slot = Int(scene.constants["P_WORLD_GRAVITY"]!)
        let table = worldContents(buffers[.poses]!, world).assumingMemoryBound(to: SIMD4<Float>.self)
        table[slot] = SIMD4(worldGravities[world], 0)
    }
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
        var strides: [UInt64]
        var pipeline: MTLComputePipelineState
        var bindings: [(index: Int, buffer: MTLBuffer)]
        /// Threadgroup counts, or nil where the host picks the count per frame.
        let groups: MTLSize?
        let threads: MTLSize
    }

    /// Independent buffer planes; topology and clocks are shared, mutable state is not.
    public let batchWorlds: Int
    private let queue: MTLCommandQueue
    private var contactMarkReduction: MTLComputePipelineState?
    private var capturedCapacity: (bytes: MTLBuffer, command: MTLCommandBuffer)?
    private var constraintWarnings = SteelConstraintWarnings()
    public var warnConstraintOverflow: Bool {
        get { constraintWarnings.enabled }
        set { constraintWarnings.enabled = newValue }
    }
    private var checkedConstraintSnapshot = false
    private var capacityAfterReset: [UInt32]?
    // Two device history generations, also inspected by the selective invalidation paths.
    var frictionHistory: MTLBuffer { buffers[.warmStart]! }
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
    private let torsionStatus: Int
    private let sweepSchedule:
        (contactsThenJoints: Bool, momentum: Bool, patches: Bool, torsion: Bool, velocityIterations: Int, colors: Int)
    /// The exact colors whose rows get a dispatch of their own in a sweep, and the threadgroups of
    /// each, for the frame being encoded. Any choice solves every row.
    private var colorDispatches = (colors: 16, groups: 8, unitGroups: 8)
    /// Threadgroups of the per-substep contact update in the frame being encoded.
    private var updateGroups = 16
    /// Coloring rounds dispatched over many threadgroups at a detection of the frame being encoded.
    private var coloringRounds = 32
    private var twistObservation: (pipeline: MTLComputePipelineState, scratch: MTLBuffer, output: MTLBuffer)?
    private struct ContactMatcher {
        let history: SteelMatchHistory
        // Per batch, two selectors indexed by the encoding turn. The GPU publishes the actual
        // history generation here, since adaptive detection can differ between replicas.
        let generations: MTLBuffer
    }
    private var contactMatcher: ContactMatcher?
    private let parameters: MTLBuffer
    // Each slot holds the viewer world parameters followed by the common unpicked parameters.
    private let parameterStride = 2 * MemoryLayout<StepParameters>.stride
    /// Frames whose parameter blocks may be in use by the GPU at once.
    private static let framesInFlight = 3
    private let inFlight = DispatchSemaphore(value: ColoredSolver.framesInFlight)
    private var substepCount = 0
    var hadBodyWrenches = false
    private(set) var initialCoordinates: [Float] = []
    private(set) var initialRates: [Float] = []
    private var phase: Double = 0
    private var pick: (local: SIMD4<Float>, target: SIMD4<Float>)?
    /// Edited records from the otherwise shared scene table.
    private var materialKeys: [Int: [ColoredMaterialKey]] = [:]
    private var perWorldSceneFloats = false
    // Differences from the original packed COM, needed when resetting a mutable state plane.
    private struct FreeFrames {
        var parent, child: Transform
        init(_ root: ColoredPackedScene.FreeRoot) {
            func transform(_ pose: ColoredSceneInput.Pose) -> Transform {
                Transform(position: SIMD3<Float>(pose.position), rotation: Quat(vector: SIMD4<Float>(pose.rotation)))
            }
            parent = transform(root.parentFrame)
            child = transform(root.childFrame)
        }
    }
    private var freeFrameEdits: [Int: [Int: FreeFrames]] = [:]
    private var comOffsets: [Int: [Int: SIMD3<Float>]] = [:]
    private var liveD6AngularPairs: [Int: [Int: SteelD6AngularPair]] = [:]
    private var runtimeModelFloats: [Int: [Int: SIMD4<Float>]] = [:]
    private var prescribedDOFs: [Int: [Int: SIMD3<Float>]] = [:]
    /// Nil uses the original scalar-mass shaders. Install the anisotropic variant on first edit.
    private var freeRotorTable: Int?
    private let bodyTable: Int
    private let keepWarm: GPUKeepWarm?

    /// - Parameter keepsGPUWarm: hold the GPU at its working clock between frames (see
    ///   `GPUKeepWarm`). Without it a frame paced at display rate takes about three times longer.
    public init(scene: ColoredPackedScene, device: MTLDevice, keepsGPUWarm: Bool = true, batchWorlds: Int = 1) throws {
        precondition(MemoryLayout<StepParameters>.stride == 144, "StepParameters must match StepParams in Common.metal")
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
        self.batchWorlds = batchWorlds
        self.scene = scene
        hasFreeSpeedLimits = scene.constants["VLIM_FREE"] == 1
        if !scene.unsolvableGlobalArticulations.isEmpty {
            let ids = Array(scene.unsolvableGlobalArticulations.prefix(16))
            let warning = "Steel: global articulations \(ids) can contact responsive bodies outside world zero. " +
                "These cross-world contacts are dropped and reported by constraint status.\n"
            FileHandle.standardError.write(Data(warning.utf8))
        }
        constraintWarnings.enabled = scene.runtimeOptions.constraintFamilies?.warnConstraintOverflow ?? scene.runtimeOptions.warnConstraintOverflow
        runtimeOptions = scene.runtimeOptions
        globalContactWorlds = Int(scene.constants["GLOBAL_CONTACT_WORLDS"] ?? 0)
        self.device = device
        substeps = scene.substeps
        frameDuration = 1 / scene.framesPerSecond
        iterations = scene.iterations
        uniformGravity = scene.gravity
        usesAuthoredGravity = scene.constants["HAS_LOCAL_GRAVITY"] == 1
        guard let queue = device.makeCommandQueue() else { throw ColoredSolverError.device("no command queue") }
        self.queue = queue
        queue.label = "steel colored step"
        if batchWorlds > 1 && scene.constants["FAMILY_MARKS"] == 1 {
            let library = try SteelShaderResources.library(device: device, source: SteelShaderResources.source("ConstraintWatermark"), options: nil)
            guard let function = library.makeFunction(name: "colored_contact_watermark") else {
                throw ColoredSolverError.device("missing contact watermark kernel")
            }
            contactMarkReduction = try device.makeLabeledPipeline(function)
        }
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
        torsionStatus = Int(scene.constants["TORSION_STATUS"] ?? 0)
        sweepSchedule = (
            contactsThenJoints: scene.constants["CTI"] == 1, momentum: scene.constants["NEST"] == 1,
            patches: scene.constants["PATCH"] == 1, torsion: scene.constants["TORS"] == 1,
            velocityIterations: try constant("VELITERS"), colors: try constant("NCOL")
        )
        let responses = try makeBuffer(try constant("MAXC") * constant("RSP") * 16, "link responses")
        let responseRecords = scene.constants["HAS_FREE_ARMATURE"] == 1 ? 6 : 3
        let bodyResponse = try makeBuffer(max(try constant("NB"), 1) * responseRecords * 16, "body responses")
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
        if scene.constants["HAS_FREE_ARMATURE"] == 1 { freeRotorTable = try constant("SF_FREE_ARMATURE") }
        var shaderConstants = scene.constants
        if sequencesSolve && batchWorlds > 1 { shaderConstants["WIDE_BATCHED"] = 1 }
        let shaders = ColoredShaders(constants: shaderConstants)
        func size(_ width: Int, _ height: Int = 1) -> MTLSize { MTLSize(width: width, height: height, depth: 1) }
        let shapes = try constant("NS")
        let collision = try ColoredContactDetection(
            rawPoints: buffers[.rawContacts]!, counters: buffers[.counters]!, pointCapacity: constant("MAXC"),
            shapes: shapes, gridLevels: constant("GRID_LEVELS"), usesCellMasks: scene.constants["PAIR_CELL_MASKS"] == 1)
        let contacts = collision.manifolds.capacity
        if scene.runtimeOptions.contactMatching != .disabled {
            // Colored stores point impulses in ContactHistoryTable.
            let history = try SteelMatchHistory(device: device, capacity: contacts * batchWorlds,
                                                options: scene.runtimeOptions, storesWarmImpulses: false)
            guard let generations = device.makeBuffer(length: batchWorlds * 2 * MemoryLayout<UInt32>.stride, options: .storageModeShared) else {
                throw ColoredSolverError.device("cannot allocate contact matching generations")
            }
            memset(generations.contents(), 0, generations.length)
            contactMatcher = ContactMatcher(history: history, generations: generations)
        }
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
            (.contactMatch, [(0, .sceneFloats), (2, .poses), (4, .counters), (6, .contacts), (7, .schedule)], size((contacts+63)/64), size(64)),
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
            let pipeline = try Self.makePipeline(stage, threads: threads, shaders: shaders, device: device)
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
        contactMatcher?.history.reset()
        for table in [ColoredBuffer.sceneFloats, .sceneWords] {
            let buffer = buffers[table]!
            memset(buffer.contents(), 0, buffer.length)
            packed.buffers[table]?.initial?.withUnsafeBytes { bytes in
                guard let base = bytes.baseAddress else { return }
                let planes = table == .sceneFloats && perWorldSceneFloats ? batchWorlds : 1
                for world in 0..<planes {
                    let target = buffer.contents() + world * (buffer.length / planes)
                    target.copyMemory(from: base, byteCount: bytes.count)
                }
            }
        }
        for world in 0..<(perWorldSceneFloats ? batchWorlds : 1) {
            let table = sceneFloatRecords(world)
            for (i, value) in runtimeModelFloats[world] ?? [:] { table[i] = value }
        }
        for world in 0..<batchWorlds { resetPlane(world, using: packed) }
        refreshCheckedConstraintSnapshot()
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
        // Frames and snapshot blits use the same queue; CPU reset writes must also
        // wait for a pending copy of the old counters.
        capturedCapacity?.command.waitUntilCompleted()
        hadBodyWrenches = hadBodyWrenches || packed.hasInitialBodyWrenches
        for (key, contents) in packed.buffers where key != .sceneFloats && key != .sceneWords {
            let target = buffers[key]!
            let plane = worldContents(target, world)
            let family = Int(scene.constants["FAMILY_STATUS"] ?? 0)
            let preservesMarks = key == .counters && family > 0 && scene.constants["FAMILY_MARKS"] == 1
            let marks = plane.assumingMemoryBound(to: UInt32.self) + family + 1
            let saved = preservesMarks ? Array(UnsafeBufferPointer(start: marks, count: 16)) : []
            memset(plane, 0, target.length / batchWorlds)
            if preservesMarks { marks.update(from: saved, count: saved.count) }
            contents.initial?.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress { plane.copyMemory(from: base, byteCount: bytes.count) }
            }
        }
        for buffer in [jointResponse, closureRows, motion] {
            memset(worldContents(buffer, world), 0, buffer.length / batchWorlds)
        }
        for (b, desired) in comOffsets[perWorldSceneFloats ? world : 0] ?? [:] {
            let original = packed.buffers[.sceneFloats]!.initial!.withUnsafeBytes { bytes in
                bytes.bindMemory(to: SIMD4<Float>.self)[bodyTable + 8 * b + 1]
            }
            shiftCOMState(body: b, world: world, delta: desired - SIMD3(original.x, original.y, original.z), resetting: true)
        }
        restoreFreeFrames(packed, world: world)
        let bodies = scene.bodyCount, initialMotion = worldContents(motion, world)
        let twists = worldContents(buffers[.twists]!, world)
        for copy in 0..<2 { (initialMotion + copy * bodies * 32).copyMemory(from: twists, byteCount: bodies * 32) }
        let poses = worldContents(buffers[.poses]!, world)
        for body in 0..<bodies {
            (initialMotion + bodies * 64 + body * 16).copyMemory(from: poses + body * 32, byteCount: 16)
        }
        if !worldGravities.isEmpty { writeGravity(world: world) }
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

    /// Model edits persist through reset. Applying a partial edit to all replicas reads the
    /// current values in each replica, including previously selected anchors and enable flags.
    private func editConstraintPlanes(
        world: Int?, _ changes: (Int, UnsafeMutablePointer<SIMD4<Float>>) throws -> [Int: SIMD4<Float>]
    ) throws {
        guard world.map({ (0..<batchWorlds).contains($0) }) ?? true else {
            throw ColoredSolverError.scene("invalid world for constraint update")
        }
        waitUntilIdle()
        if world != nil { try separateSceneFloatPlanes() }
        let planes = perWorldSceneFloats ? (world.map { [$0] } ?? Array(0..<batchWorlds)) : [0]
        let edits = try planes.map { plane in (plane, try changes(plane, sceneFloatRecords(plane))) }
        for (plane, values) in edits {
            let table = sceneFloatRecords(plane)
            for (index, value) in values {
                table[index] = value
                runtimeModelFloats[plane, default: [:]][index] = value
            }
        }
    }

    /// Edits a compiled scalar mimic in one replica, or all replicas when world is omitted.
    public func updateMimic(
        _ index: Int, offset: Float? = nil, scale: Float? = nil, enabled: Bool? = nil, world: Int? = nil
    ) throws {
        guard scene.mimicLayout.indices.contains(index) else { throw SteelConstraintUpdateError.invalidMimic(index) }
        let i = scene.mimicLayout[index]
        try editConstraintPlanes(world: world) { _, records in
            var first = records[i], second = records[i + 1]
            var record = SteelMimicParameters(offset: second.z, scale: first.w, enabled: second.w == 0)
            try record.update(offset: offset, scale: scale, enabled: enabled)
            first.w = record.scale
            second.z = record.offset
            second.w = record.enabled ? 0 : 1
            return [i: first, i + 1: second]
        }
    }

    /// Edits an authored loop closure in one or every replica. Anchors and axes use the endpoint body frames.
    public func updateLoopClosure(
        _ index: Int, enabled: Bool? = nil, parentAnchor: SIMD3<Float>? = nil, childAnchor: SIMD3<Float>? = nil,
        parentHingeAxis: SIMD3<Float>? = nil, childHingeAxis: SIMD3<Float>? = nil, restRotation: simd_quatf? = nil,
        world: Int? = nil
    ) throws {
        guard scene.loopLayout.indices.contains(index) else { throw SteelConstraintUpdateError.invalidLoopClosure(index) }
        func xyz(_ v: SIMD4<Float>) -> SIMD3<Float> { SIMD3(v.x, v.y, v.z) }
        let identity = simd_quatf(real: 1, imag: .zero)
        try editConstraintPlanes(world: world) { plane, records in
            var values: [Int: SIMD4<Float>] = [:]
            switch self.scene.loopLayout[index] {
            case .dense(let slot):
                let i = Int(self.scene.constants["SF_LOOP"]!) + slot * 5
                let isHinge = records[i].w > 0.5
                var record = SteelClosureParameters(
                    enabled: records[i + 1].w == 0, parentAnchor: xyz(records[i + 1]), childAnchor: xyz(records[i + 2]),
                    parentHingeAxis: xyz(records[i + 3]), childHingeAxis: xyz(records[i + 4]), restRotation: identity)
                try record.update(
                    enabled: enabled, parentAnchor: parentAnchor, childAnchor: childAnchor,
                    parentHingeAxis: parentHingeAxis, childHingeAxis: childHingeAxis, restRotation: restRotation,
                    isHinge: isHinge, isWeld: false)
                values[i + 1] = SIMD4(record.parentAnchor, record.enabled ? 0 : 1)
                values[i + 2] = SIMD4(record.childAnchor, 0)
                if isHinge {
                    values[i + 3] = SIMD4(record.parentHingeAxis, 0)
                    values[i + 4] = SIMD4(record.childHingeAxis, 0)
                }
            case .bodies(let slot):
                let i = Int(self.scene.constants["SF_PIN"]!) + slot * 4
                var head = records[i]
                let a = Int(head.x), b = Int(head.y)
                let parentCOM = a >= 0 ? self.centreOfMass(a, world: plane) : .zero, childCOM = self.centreOfMass(b, world: plane)
                let flags = UInt32(head.z), isWeld = flags & 1 != 0, isHinge = flags & 8 != 0
                let axis = Int(self.scene.constants["SF_PIN_AXIS"]!) + slot * 2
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
                values[i] = head
                if let parentAnchor { values[i + 1] = SIMD4(parentAnchor - parentCOM, 0) }
                if let childAnchor { values[i + 2] = SIMD4(childAnchor - childCOM, 0) }
                if isHinge {
                    values[axis] = SIMD4(record.parentHingeAxis, 0)
                    values[axis + 1] = SIMD4(record.childHingeAxis, 0)
                }
                if isWeld { values[i + 3] = record.restRotation.vector }
            }
            return values
        }
        if case .bodies(let slot) = scene.loopLayout[index] {
            // ClosureRecord retains separate linear and angular impulses in each replica.
            let base = slot * ColoredScenePacker.closureRecords + 39
            for w in world.map({ [$0] }) ?? Array(0..<batchWorlds) {
                let impulses = worldContents(closureRows, w).assumingMemoryBound(to: SIMD4<Float>.self)
                impulses[base] = .zero
                impulses[base + 1] = .zero
            }
        }
    }

    private static func makePipeline(_ stage: ColoredStage, threads: MTLSize, shaders: ColoredShaders,
                                     device: MTLDevice) throws -> MTLComputePipelineState {
        let descriptor = MTLComputePipelineDescriptor()
        descriptor.computeFunction = try shaders.function(stage, device: device)
        descriptor.maxTotalThreadsPerThreadgroup = threads.width * threads.height
        descriptor.label = stage.rawValue
        do { return try device.makeComputePipelineState(descriptor: descriptor, options: [], reflection: nil) }
        catch { throw ColoredShaderError.compile(stage: stage, message: "\(error)") }
    }

    /// The unmodified model keeps its scalar inverse mass and its original shader and buffer sizes.
    /// Install both extended buffers and both response stages together at the first nonzero edit.
    private func activateFreeRotors() throws -> Int {
        if let freeRotorTable { return freeRotorTable }
        waitUntilIdle()
        let old = buffers[.sceneFloats]!
        let planes = perWorldSceneFloats ? batchWorlds : 1
        let oldPlane = old.length / planes
        let offset = oldPlane / MemoryLayout<SIMD4<Float>>.stride
        let sceneStride = (oldPlane + scene.bodyCount * 48 + 255) / 256 * 256
        let responseStride = (max(scene.bodyCount, 1) * 96 + 255) / 256 * 256
        guard sceneStride <= device.maxBufferLength / planes, responseStride <= device.maxBufferLength / batchWorlds,
              let table = device.makeBuffer(length: sceneStride * planes, options: .storageModeShared),
              let response = device.makeBuffer(length: responseStride * batchWorlds, options: .storageModeShared)
        else { throw ColoredSolverError.device("cannot allocate live free joint armature") }
        table.label = old.label
        response.label = "body responses with free armature"
        var constants = scene.constants
        constants["SF_FREE_ARMATURE"] = Double(offset)
        constants["HAS_FREE_ARMATURE"] = 1
        if sequencesSolve && batchWorlds > 1 { constants["WIDE_BATCHED"] = 1 }
        let shaders = ColoredShaders(constants: constants)
        func replacement(_ original: Dispatch) throws -> Dispatch {
            var d = original
            let solves = d.stage == .solve || d.stage == .solveWide
            if solves || d.stage == .prepare || d.stage == .prepareWide {
                d.pipeline = try Self.makePipeline(d.stage, threads: d.threads, shaders: shaders, device: device)
            }
            for i in d.bindings.indices {
                let slot = d.bindings[i].index
                if d.bindings[i].buffer === old {
                    d.bindings[i].buffer = table
                    d.strides[slot] = perWorldSceneFloats ? UInt64(sceneStride) : 0
                } else if solves && slot == 17 {
                    d.bindings[i].buffer = response
                    d.strides[slot] = UInt64(responseStride)
                }
            }
            return d
        }
        let next = try dispatches.map(replacement)
        let loops = try loopDispatches.mapValues(replacement)
        for plane in 0..<planes {
            let target = table.contents() + plane * sceneStride
            target.copyMemory(from: old.contents() + plane * oldPlane, byteCount: oldPlane)
            memset(target + oldPlane, 0, sceneStride - oldPlane)
            let records = target.assumingMemoryBound(to: SIMD4<Float>.self)
            for root in scene.jointLayout.freeRoots where !root.floating {
                let index = offset + 3 * root.body + 2
                records[index] = freeFrames(root, world: plane).parent.rotation.vector
                runtimeModelFloats[plane, default: [:]][index] = records[index]
            }
        }
        dispatches = next
        loopDispatches = loops
        buffers[.sceneFloats] = table
        freeRotorTable = offset
        return offset
    }

    private func sceneFloatRecords(_ world: Int) -> UnsafeMutablePointer<SIMD4<Float>> {
        let buffer = buffers[.sceneFloats]!
        let plane = perWorldSceneFloats ? worldContents(buffer, world) : buffer.contents()
        return plane.assumingMemoryBound(to: SIMD4<Float>.self)
    }

    /// Keep identical replicas on a single immutable table until a caller edits an individual
    /// model. Existing dispatches then use the same plane addressing as mutable solver state.
    private func separateSceneFloatPlanes() throws {
        guard batchWorlds > 1 && !perWorldSceneFloats else { return }
        let old = buffers[.sceneFloats]!
        let (size, overflow) = old.length.multipliedReportingOverflow(by: batchWorlds)
        guard !overflow, size <= device.maxBufferLength,
              let new = device.makeBuffer(length: size, options: .storageModeShared) else {
            throw ColoredSolverError.device("cannot allocate per-world model properties")
        }
        new.label = old.label
        for world in 0..<batchWorlds {
            (new.contents() + world * old.length).copyMemory(from: old.contents(), byteCount: old.length)
            if world > 0 {
                runtimeModelFloats[world] = runtimeModelFloats[0]
                liveD6AngularPairs[world] = liveD6AngularPairs[0]
                comOffsets[world] = comOffsets[0]
                freeFrameEdits[world] = freeFrameEdits[0]
                prescribedDOFs[world] = prescribedDOFs[0]
                materialKeys[world] = materialKeys[0]
            }
        }
        func rebind(_ original: Dispatch) -> Dispatch {
            var dispatch = original
            for i in dispatch.bindings.indices where dispatch.bindings[i].buffer === old {
                dispatch.strides[dispatch.bindings[i].index] = UInt64(old.length)
                dispatch.bindings[i].buffer = new
            }
            return dispatch
        }
        dispatches = dispatches.map(rebind)
        loopDispatches = loopDispatches.mapValues(rebind)
        buffers[.sceneFloats] = new
        perWorldSceneFloats = true
    }

    private func freeFrames(_ root: ColoredPackedScene.FreeRoot, world: Int) -> FreeFrames {
        freeFrameEdits[perWorldSceneFloats ? world : 0]?[root.body] ?? FreeFrames(root)
    }

    /// Retain public free-joint coordinates and COM rates as the attachment frames move.
    /// Independent roots store world poses/twists. A floating tree stores its pivot rate in parent axes.
    private func reframe(_ root: ColoredPackedScene.FreeRoot, from old: FreeFrames, to next: FreeFrames, world: Int) {
        let body = root.body, com = centreOfMass(body, world: world)
        let current = bodyFrame(body, world: world)
        let pose = Transform(position: current.position, rotation: Quat(vector: current.orientation))
        let updated = next.parent * old.parent.inverse * pose * old.child * next.child.inverse
        let rotation = next.parent.rotation * old.parent.rotation.inverse
        let twists = worldContents(buffers[.twists]!, world).assumingMemoryBound(to: SIMD4<Float>.self)
        if root.floating {
            let rates = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
                + Int(scene.constants["A_QD"]!) + scene.jointLayout.dof[root.dof]
            let angular = SIMD3(rates[3], rates[4], rates[5])
            let oldArm = old.parent.rotation.inverse.act(pose.vector(com - old.child.position))
            let newArm = next.parent.rotation.inverse.act(updated.vector(com - next.child.position))
            let delta = simd_cross(angular, oldArm - newArm)
            for k in 0..<3 { rates[k] += delta[k] }
        }
        for slot in (body * 2)...(body * 2 + 1) {
            twists[slot] = SIMD4(rotation.act(simd_make_float3(twists[slot])), 0)
        }
        let records = worldContents(buffers[.poses]!, world).assumingMemoryBound(to: SIMD4<Float>.self)
        records[body * 2] = SIMD4(updated.point(com), records[body * 2].w)
        records[body * 2 + 1] = updated.rotation.vector
    }

    private func restoreFreeFrames(_ packed: ColoredPackedScene, world: Int, selected: (Int) -> Bool = { _ in true }) {
        guard let edits = freeFrameEdits[perWorldSceneFloats ? world : 0] else { return }
        for root in packed.jointLayout.freeRoots where selected(root.body) {
            if let frames = edits[root.body] { reframe(root, from: FreeFrames(root), to: frames, world: world) }
        }
    }

    private func shiftCOMState(body: Int, world: Int, delta: SIMD3<Float>, adjustPrevious: Bool = true,
                               resetting: Bool = false, parentRotation: Quat? = nil) {
        let records = worldContents(buffers[.poses]!, world).assumingMemoryBound(to: SIMD4<Float>.self)
        let current = body * 2
        let q = records[current + 1], shift = Self.rotate(q, delta)
        records[current] += SIMD4(shift, 0)
        let prev = Int(scene.constants["P_PREV"]!) + current
        if adjustPrevious && simd_length_squared(records[prev + 1]) > 0.5 {
            records[prev] += SIMD4(Self.rotate(records[prev + 1], delta), 0)
        }
        if let root = scene.jointLayout.freeRoots.first(where: { $0.body == body && $0.floating }) {
            let rates = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
                + Int(scene.constants["A_QD"]!) + scene.jointLayout.dof[root.dof]
            let frames = resetting ? FreeFrames(root) : freeFrames(root, world: world)
            let tangent = simd_cross(SIMD3(rates[3], rates[4], rates[5]), (parentRotation ?? frames.parent.rotation).inverse.act(shift))
            for i in 0..<3 { rates[i] -= tangent[i] }
        }
    }

    public func setBodyPrescribed(_ body: Int, prescribed: Bool, world: Int? = nil) throws {
        guard (0..<scene.bodyCount).contains(body), world.map({ (0..<batchWorlds).contains($0) }) ?? true else {
            throw ColoredSolverError.scene("invalid body or world for prescription")
        }
        waitUntilIdle()
        let start = bodyTable + body * 8
        let records = sceneFloatRecords(world ?? 0), link = Int(records[start].w)
        let independent = scene.jointLayout.freeRoots.contains { $0.body == body && !$0.floating }
        guard link >= 0 || independent else { throw ColoredSolverError.scene("body has no retained joint") }
        let edit = SteelBodyPrescriptionEdit(prescribed: prescribed)
        let affected = (world.map { [$0] } ?? Array(0..<batchWorlds)).filter { w in
            edit.changes(UInt32(sceneFloatRecords(w)[start + 7].w) & 1 != 0)
        }
        guard !affected.isEmpty else { return }
        try edit.validate(initiallyElided: scene.initiallyElidedBodies.contains(body), crossArticulationParent:
            scene.loopLayout.contains { location in
                guard case .bodies(let slot) = location else { return false }
                let pin = records[Int(scene.constants["SF_PIN"]!) + 4 * slot]
                guard Int(pin.x) == body, pin.y >= 0 else { return false }
                return independent || Int(records[bodyTable + 8 * Int(pin.y)].z) != Int(records[start].z)
            })
        if world != nil { try separateSceneFloatPlanes() }
        for plane in perWorldSceneFloats ? affected : [0] {
            let table = sceneFloatRecords(plane), flags = UInt32(table[start + 7].w)
            func store(_ i: Int, _ value: SIMD4<Float>) {
                table[i] = value
                runtimeModelFloats[plane, default: [:]][i] = value
            }
            let mass = table[start + 1].w
            var head = table[start]
            head.x = prescribed || mass <= 0 ? 0 : 1 / mass
            store(start, head)
            func xyz(_ row: SIMD4<Float>) -> SIMD3<Float> { SIMD3(row.x, row.y, row.z) }
            let inertia = simd_float3x3(rows: (2...4).map { xyz(table[start + $0]) })
            let inverse = !prescribed && abs(inertia.determinant) > 0 ? inertia.inverse : simd_float3x3()
            for r in 0..<3 {
                let i = start + 5 + r
                store(i, SIMD4(prescribed ? .zero : inverse.transpose[r], table[i].w))
            }
            var flagRecord = table[start + 7]
            flagRecord.w = Float(prescribed ? flags | 1 : flags & ~1)
            store(start + 7, flagRecord)
            if link >= 0 {
                let h = Int(scene.constants["SF_LINK"]!) + 6 * link
                let first = Int(table[h].z), count = Int(table[h + 1].w)
                for d in first..<(first + count) {
                    let i = Int(scene.constants["SF_DOF"]!) + 5 * d
                    var base = table[i], passive = table[i + 2], axis = table[i + 3]
                    var saved = prescribedDOFs[plane]?[d] ?? scene.prescribedDOFProperties[d]
                    let value = edit.response(current: F3(base.x, passive.y, axis.w), saved: &saved)
                    prescribedDOFs[plane, default: [:]][d] = saved
                    base.x = value.x
                    passive.y = value.y
                    axis.w = value.z
                    store(i, base)
                    store(i + 2, passive)
                    store(i + 3, axis)
                }
            } else if let freeRotorTable {
                let i = freeRotorTable + 3 * body
                var linear = table[i]
                linear.w = !prescribed && (simd_length_squared(xyz(linear)) > 0 || simd_length_squared(xyz(table[i + 1])) > 0) ? 1 : 0
                store(i, linear)
            }
        }
        for w in affected { finishModelEdit(.prescription, world: w, body: body) }
    }

    public func updateBodyMotion(_ body: Int, _ update: SteelBodyMotionUpdate, world: Int? = nil) throws {
        try update.validate()
        guard (0..<scene.bodyCount).contains(body), world.map({ (0..<batchWorlds).contains($0) }) ?? true else {
            throw ColoredSolverError.scene("invalid body or world for damping and speed limits")
        }
        let editsSpeed = update.maxLinearSpeed != nil || update.maxAngularSpeed != nil
        guard update.linearDamping == nil || scene.constants["BODY_LINEAR_DAMPING"] == 1,
              !editsSpeed || scene.constants["NEWTON_INTEGRATION"] == 1 || scene.constants["VLIM_FREE"] == 1 else {
            throw ColoredSolverError.scene("live body drag and speed bounds require Newton integration or authored tables")
        }
        waitUntilIdle()
        if world != nil { try separateSceneFloatPlanes() }
        let affected = world.map { [$0] } ?? Array(0..<batchWorlds)
        let start = bodyTable + 8 * body
        for plane in perWorldSceneFloats ? affected : [0] {
            let table = sceneFloatRecords(plane)
            if let v = update.linearDamping {
                let i = observationConstant("SF_LINEAR_DAMPING") + body / 4
                table[i][body % 4] = v
                runtimeModelFloats[plane, default: [:]][i] = table[i]
            }
            for (offset, value) in [(3, update.angularDamping), (4, update.maxLinearSpeed),
                                    (5, update.maxAngularSpeed), (6, update.maxDepenetrationSpeed)] {
                if let value {
                    table[start + offset].w = SteelBodyMotionUpdate.bound(value)
                    runtimeModelFloats[plane, default: [:]][start + offset] = table[start + offset]
                }
            }
        }
        if editsSpeed {
            hasFreeSpeedLimits = (0..<(perWorldSceneFloats ? batchWorlds : 1)).contains { plane in
                let table = sceneFloatRecords(plane)
                return (0..<scene.bodyCount).contains { b in
                    let offset = bodyTable + 8 * b
                    return table[offset + 4].w > 0 || table[offset + 5].w > 0
                }
            }
        }
        for w in affected { finishModelEdit(.bodyMotion, world: w, body: body) }
    }

    public func setBodyGravity(_ body: Int, enabled: Bool, world: Int? = nil) throws {
        guard (0..<scene.bodyCount).contains(body), world.map({ (0..<batchWorlds).contains($0) }) ?? true else {
            throw ColoredSolverError.scene("invalid body or world for gravity flag update")
        }
        waitUntilIdle()
        if world != nil { try separateSceneFloatPlanes() }
        let affected = world.map { [$0] } ?? Array(0..<batchWorlds)
        let index = bodyTable + 8 * body + 7
        for plane in perWorldSceneFloats ? affected : [0] {
            let table = sceneFloatRecords(plane), flags = UInt32(table[index].w)
            table[index].w = Float(enabled ? flags & ~2 : flags | 2)
            runtimeModelFloats[plane, default: [:]][index] = table[index]
        }
        for w in affected { finishModelEdit(.gravity, world: w, body: body) }
    }

    public func updateLinkFrames(_ body: Int, _ update: SteelLinkFrameUpdate, world: Int? = nil) throws {
        try update.validate()
        guard (0..<scene.bodyCount).contains(body), world.map({ (0..<batchWorlds).contains($0) }) ?? true else {
            throw ColoredSolverError.scene("invalid body or world for link frame update")
        }
        waitUntilIdle()
        let head = bodyTable + body * 8
        let link = Int(sceneFloatRecords(world ?? 0)[head].w)
        let root = scene.jointLayout.freeRoots.first { $0.body == body }
        let changesAnchor = update.parent != nil || update.child != nil
        if changesAnchor, link < 0 && root == nil {
            throw ColoredSolverError.scene("body has no retained joint attachment frames")
        }
        if world != nil { try separateSceneFloatPlanes() }
        let affected = world.map { [$0] } ?? Array(0..<batchWorlds)
        if let root, changesAnchor {
            for w in affected {
                let old = freeFrames(root, world: w)
                var next = old
                if let p = update.parent { next.parent = p }
                if let c = update.child { next.child = c }
                reframe(root, from: old, to: next, world: w)
            }
        }
        if let com = update.com {
            for w in affected { shiftCOMState(body: body, world: w, delta: com - centreOfMass(body, world: w), parentRotation: update.parent?.rotation) }
        }
        for plane in perWorldSceneFloats ? affected : [0] {
            let records = sceneFloatRecords(plane)
            func store(_ index: Int, _ value: SIMD4<Float>) {
                records[index] = value
                runtimeModelFloats[plane, default: [:]][index] = value
            }
            if let com = update.com {
                let delta = com - centreOfMass(body, world: plane)
                // Packed pin arms are measured from the COM. Keep the authored points on the
                // same part of the rigid body as its inertia origin changes.
                let pins = Int(scene.constants["SF_PIN"]!)
                for slot in 0..<Int(scene.constants["NPIN"]!) {
                    let i = pins + 4 * slot
                    let ends = records[i]
                    for (endpoint, offset) in [(Int(ends.x), 1), (Int(ends.y), 2)] where endpoint == body {
                        let arm = records[i + offset]
                        store(i + offset, arm - SIMD4(delta, 0))
                    }
                }
                comOffsets[plane, default: [:]][body] = com
                store(head + 1, SIMD4(com, records[head + 1].w))
            }
            if let root, changesAnchor {
                var frames = freeFrames(root, world: plane)
                if let p = update.parent { frames.parent = p }
                if let c = update.child { frames.child = c }
                freeFrameEdits[plane, default: [:]][body] = frames
                if !root.floating, let freeRotorTable {
                    store(freeRotorTable + 3 * body + 2, frames.parent.rotation.vector)
                }
            }
            for (offset, frame) in [(1, update.parent), (3, update.child)] where link >= 0 {
                if let frame {
                    let i = Int(scene.constants["SF_LINK"]!) + 6 * link + offset
                    store(i, SIMD4(frame.position, records[i].w))
                    store(i + 1, frame.rotation.vector)
                }
            }
        }
        for w in affected {
            finishModelEdit(.frames(update), world: w, body: body)
        }
    }

    /// Replace a body's mass and principal moments in its current body axes, in every replica or
    /// one selected replica. The simulation clock, coordinates, velocities and controls persist.
    public func setBodyInertia(_ body: Int, mass: Float, inertia: SIMD3<Float>, world: Int? = nil) throws {
        try steelValidateBodyInertia(mass: mass, inertia: inertia)
        try replaceBodyInertia(body, mass: mass, tensor: simd_float3x3(diagonal: inertia),
                               inverse: simd_float3x3(diagonal: 1 / inertia), world: world)
    }

    public func setBodyInertia(_ body: Int, mass: Float, tensor: simd_float3x3, world: Int? = nil) throws {
        let value = try SteelBodyInertiaTensor(mass: mass, tensor: tensor)
        try replaceBodyInertia(body, mass: mass, tensor: 0.5 * tensor + 0.5 * tensor.transpose,
                               inverse: value.inverse, world: world)
    }

    private func replaceBodyInertia(_ body: Int, mass: Float, tensor: simd_float3x3,
                                    inverse: simd_float3x3, world: Int?) throws {
        guard (0..<scene.bodyCount).contains(body), world.map({ (0..<batchWorlds).contains($0) }) ?? true else {
            throw ColoredSolverError.scene("invalid body or world for inertial update")
        }
        waitUntilIdle()
        let start = bodyTable + body * 8
        guard sceneFloatRecords(world ?? 0)[start + 1].w > 0 else {
            throw ColoredSolverError.scene("inertial update requires an existing massive body")
        }
        if world != nil { try separateSceneFloatPlanes() }
        let affected = world.map { [$0] } ?? Array(0..<batchWorlds)
        let planes = perWorldSceneFloats ? affected : [0]
        for plane in planes {
            let table = sceneFloatRecords(plane)
            let prescribed = UInt32(table[start + 7].w) & 1 != 0
            table[start].x = prescribed ? 0 : 1 / mass
            table[start + 1].w = mass
            for r in 0..<3 {
                table[start + 2 + r] = SIMD4(tensor[r], table[start + 2 + r].w)
                table[start + 5 + r] = SIMD4(prescribed ? .zero : inverse[r], table[start + 5 + r].w)
            }
            for i in start..<(start + 8) { runtimeModelFloats[plane, default: [:]][i] = table[i] }
        }
        for world in affected { finishModelEdit(.inertia, world: world, body: body) }
    }

    private func finishModelEdit(_ edit: SteelLiveModelEdit, world: Int, body: Int, leaves: [Int] = []) {
        edit.finish(refreshMass: {
            if let offset = scene.constants["A_MASS_DT"] {
                let art = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
                memset(art + Int(offset), 0, Int(scene.constants["NA"] ?? 0) * MemoryLayout<Float>.stride)
            }
        }, invalidate: { invalidateContactHistory($0, batch: world) }, wake: {
            guard scene.constants["SLEEP"] == 1 else { return }
            let records = sceneFloatRecords(world)
            let isSupport = body < 0 || UInt32(records[bodyTable + body * 8 + 7].w) & 1 != 0
                || Int(records[bodyTable + body * 8].y) == 3
            let targets = edit.wakeTargets(owner: body, isSupport: isSupport) {
                visibleBodies(owner: body, leaves: leaves)
            }
            let art = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
            let sleep = observationConstant("A_SLP")
            for b in targets {
                let articulation = Int(records[bodyTable + b * 8].z)
                let node = articulation >= 0 ? scene.bodyCount + articulation : b
                art[sleep + node * 4] = 0
                art[sleep + node * 4 + 3] = 1
            }
        })
    }

    private func invalidateContactHistory(_ edit: SteelEditedContactHistory, batch: Int) {
        let local = max(observationConstant("MATCH_WORLDS"), 1)
        // colored_contact_match stores this replica in its own contiguous MAXC slots.
        let count = scene.capacity.contacts
        contactMatcher?.history.invalidate(edit, worlds: Set((batch * local)..<((batch + 1) * local)),
                                   slots: (batch * count)..<((batch + 1) * count))
        let warm = worldContents(buffers[.warmStart]!, batch).assumingMemoryBound(to: UInt32.self)
        let points = scene.capacity.warmStartHash, anchors = scene.capacity.anchorHash
        let rows = scene.capacity.contacts + scene.capacity.articulationRows
        let anchorKeys = 10 * points, anchorValues = anchorKeys + 2 * anchors
        let words = observationConstant("AVN")
        let records = observationConstant("AVCOUNT")
        let identities = anchorValues + 2 * records * words
        // Geometrically matched point keys already use authored IDs. Unmatched keys store leaves.
        let pointSources = contactMatcher == nil ? scene.contactShapeSources : []
        if edit.source == nil {
            memset(warm + 2 * points, 0, 8 * points * 4)
        } else {
            for g in 0..<2 {
                let generation = g * points
                forEachOccupiedContactSlot(warm + generation, count: points) { slot, key in
                    let address = generation + slot, entry = Int(key)
                    guard entry <= rows else { return }
                    let id = identities + 3 * (g * rows + entry - 1)
                    if edit.affects(Int(warm[id]), Int(warm[id + 1]), sources: pointSources) {
                        // Clearing a hash key would break the probe chain of unrelated points.
                        memset(warm + 2 * points + 4 * address, 0, 16)
                    }
                }
            }
        }
        guard scene.constants["PATCH"] == 1 else { return }
        // A generation stores one record per witness. Clearing its presence
        // forces a sleeping pair to rebuild without breaking the pair hash.
        for slot in 0..<(2 * records) {
            let record = anchorValues + slot * words
            guard (warm[record + 1] & 4) != 0,
                  edit.affects(Int(warm[record + 20]), Int(warm[record + 21]), sources: scene.contactShapeSources)
            else { continue }
            if edit.retireWitnesses { warm[record + 1] = 0 }
            else { memset(warm + record + 8, 0, 3 * 4) }
        }
    }

    /// Change a collider's attachment or select another authored geometry in the same replica.
    /// Hull topology is shared. Each replica owns its selected hull and shape frame after an edit.
    public func updateShapeGeometry(body: Int, slot: Int = 0, pose: Transform? = nil,
                                    sourceBody: Int? = nil, sourceSlot: Int = 0, world: Int? = nil,
                                    gap: Float? = nil, margin: Float? = nil) throws {
        try SteelEditedCollider.validateGeometry(pose: pose, sourceBody: sourceBody, gap: gap, margin: margin)
        guard world.map({ (0..<batchWorlds).contains($0) }) ?? true else {
            throw SteelConfigurationError.unsupported("invalid world for shape geometry")
        }
        let collider = try scene.editedCollider(body: body, slot: slot)
        let dest = collider.leaves
        let donor = try collider.donorLeaves(sourceBody.map { try scene.editedCollider(body: $0, slot: sourceSlot) })
        waitUntilIdle()
        if world != nil { try separateSceneFloatPlanes() }
        let affected = world.map { [$0] } ?? Array(0..<batchWorlds)
        let shapes = observationConstant("SF_SHAPE"), terrain = observationConstant("SF_TERRAIN")
        let hasTerrain = scene.constants["HAS_TERRAIN"] == 1
        var changed: Set<Int> = []
        for plane in perWorldSceneFloats ? affected : [0] {
            let table = sceneFloatRecords(plane)
            func frame(_ i: Int) -> Transform {
                Transform(position: simd_make_float3(table[i]), rotation: Quat(vector: table[i + 1]))
            }
            func hasGrid(_ i: Int) -> Bool { hasTerrain && table[terrain + 4 * i].w > 0 }
            func origin(_ i: Int) -> Transform { frame(hasGrid(i) ? terrain + 4 * i : shapes + 7 * i + 1) }
            let destinationFrame = pose ?? origin(dest[0])
            let change = destinationFrame * origin(donor[0]).inverse
            func write(_ i: Int, _ value: SIMD4<Float>) {
                guard table[i] != value else { return }
                table[i] = value
                runtimeModelFloats[plane, default: [:]][i] = value
                changed.insert(plane)
            }
            let patches = observationConstant("PATCH") == 1
            let patchRadii = observationConstant("SF_PATCH_RADIUS")
            func collisionRadius(_ index: Int) -> Float { table[patchRadii + index / 4][index % 4] }
            func writeRadius(_ index: Int, _ value: Float) {
                let offset = patchRadii + index / 4
                var packed = table[offset]
                packed[index % 4] = value
                write(offset, packed)
            }
            for (dst, src) in zip(dest, donor) {
                let a = shapes + 7 * dst, b = shapes + 7 * src
                let sourceGrid = hasGrid(src)
                // A terrain's triangles can have different leaf poses relative to the source frame.
                let leaf = sourceGrid ? change * frame(b + 1) : destinationFrame
                if sourceBody != nil {
                    var header = table[a], kind = table[b + 3]
                    header.y = table[b].y
                    kind.w = table[a + 3].w
                    write(a, header)
                    write(a + 3, kind)
                    write(a + 6, table[b + 6])
                    if patches { writeRadius(dst, collisionRadius(src)) }
                }
                if let gap {
                    var head = table[a]
                    head.w = gap
                    write(a, head)
                }
                if pose == nil && sourceBody == nil {
                    if let margin { write(a + 1, SIMD4(simd_make_float3(table[a + 1]), margin)) }
                    continue
                }
                write(a + 1, SIMD4(leaf.position, margin ?? table[a + 1].w))
                let rotation = leaf.rotation.vector
                write(a + 2, simd_dot(rotation, table[a + 2]) < 0 ? -rotation : rotation)
                if sourceGrid {
                    let da = terrain + 4 * dst, db = terrain + 4 * src
                    write(da, SIMD4(destinationFrame.position, Float(collider.source + 1)))
                    write(da + 1, destinationFrame.rotation.vector)
                    write(da + 2, table[db + 2])
                    write(da + 3, table[db + 3])
                } else if hasGrid(dst) {
                    write(terrain + 4 * dst, .zero)
                }
            }
            if let gap, scene.constants["ADHESION"] == 1 {
                var keys = materialKeys[plane] ?? scene.shapeMaterialKeys
                for leaf in dest { keys[leaf].generationGap = Double(gap) }
                materialKeys[plane] = keys
                let groups = SteelContactReduction.groups(for: Array(keys.indices), body: { scene.shapeBodies[$0] }, material: { keys[$0].components })
                for (i, group) in groups.enumerated() {
                    let index = shapes + i * 7 + 5
                    var material = table[index]
                    material.z = Float(group)
                    write(index, material)
                }
            }
            if body >= 0 && changed.contains(plane) && (pose != nil || sourceBody != nil) {
                // Match the construction radius used for rotational broad-phase sweep and friction patches.
                let head = bodyTable + body * 8
                let com = simd_make_float3(table[head + 1])
                var radius: Float = 0, patchRadius: Float = 0
                for i in scene.shapeBodies.indices where scene.shapeBodies[i] == body {
                    let start = shapes + 7 * i, primitive = table[start + 3]
                    if patches {
                        patchRadius = max(patchRadius, simd_length(simd_make_float3(table[start + 1])) + collisionRadius(i))
                    }
                    if primitive.x == 4 { continue }
                    let reach = primitive.x != 0 ? primitive.y + primitive.z : scene.hullRadii[Int(table[start].y)]
                    radius = max(radius, simd_distance(com, simd_make_float3(table[start + 1])) + reach)
                }
                if patches { writeRadius(scene.shapeBodies.count + body, patchRadius) }
                var row = table[head + 2]
                row.w = radius
                write(head + 2, row)
            }
        }
        let updated = affected.filter { changed.contains(perWorldSceneFloats ? $0 : 0) }
        for batch in updated {
            finishModelEdit(.geometry(collider.source), world: batch, body: body, leaves: dest)
            worldContents(buffers[.counters]!, batch).storeBytes(of: 1, toByteOffset: 12, as: UInt32.self)
        }
    }

    /// Collision visibility of a support, including global shapes in combined scenes.
    private func visibleBodies(owner: Int, leaves: [Int]) -> [Int] {
        let visible = Set(leaves.map { scene.shapeWorlds[$0] })
        let checkDomains = (scene.constants["GLOBAL_CONTACT_WORLDS"] ?? 0) > 0
        if visible.contains(-1) && !checkDomains { return Array(0..<scene.bodyCount) }
        let words = buffers[.sceneWords]!.contents().assumingMemoryBound(to: UInt32.self)
        let domains = observationConstant("SU_CONTACT_WORLD")
        func domain(_ leaf: Int) -> UInt32 { checkDomains ? words[domains + leaf] >> 1 : 0 }
        let supportDomain = leaves.first.map(domain) ?? 0
        var owners: Set<Int> = owner < 0 ? [] : [owner]
        for i in scene.shapeBodies.indices where scene.shapeBodies[i] >= 0 {
            let w = scene.shapeWorlds[i]
            guard w < 0 || visible.contains(-1) || visible.contains(w) else { continue }
            let other = domain(i)
            if min(supportDomain, other) == 1 && max(supportDomain, other) > 2 { continue }
            owners.insert(scene.shapeBodies[i])
        }
        return owners.sorted()
    }

    public func updateShapeMaterial(body: Int, slot: Int = 0, world: Int? = nil, friction: Float? = nil, restitution: Float? = nil) throws {
        try updateShapeMaterial(body: body, slot: slot, world: world,
                                update: SteelShapeMaterialUpdate(friction: friction, restitution: restitution))
    }

    public func updateShapeMaterial(body: Int, slot: Int = 0, world: Int? = nil, update: SteelShapeMaterialUpdate) throws {
        try update.validate()
        guard body >= -1, body < scene.bodyCount, world.map({ (0..<batchWorlds).contains($0) }) ?? true else {
            throw ColoredSolverError.scene("invalid body or world for shape material")
        }
        waitUntilIdle()
        let base = observationConstant("SF_SHAPE"), original = sceneFloatRecords(world ?? 0)
        let collider = try scene.editedCollider(body: body, slot: slot)
        let leaves = collider.leaves
        let terrain = observationConstant("SF_TERRAIN")
        let editsTerrain = (update.minTorsionalPatchRadius ?? 0) > 0 && scene.constants["HAS_TERRAIN"] == 1 &&
            leaves.contains { original[terrain + 4 * $0].w > 0 }
        try update.validateRows(adhesive: scene.constants["ADHESION"] == 1, torsion: scene.constants["TORS"] == 1, terrain: editsTerrain)
        let affected = world.map { [$0] } ?? Array(0..<batchWorlds)
        if update.contactDimension != nil || update.torsionalFriction != nil || update.rollingFriction != nil {
            for plane in perWorldSceneFloats ? affected : [0] {
                let table = sceneFloatRecords(plane)
                for leaf in leaves {
                    let row = table[base + 7 * leaf + 4]
                    let current = SteelShapeAngularMaterial(SIMD2(row.y, row.z), dimension: Int(row.w))
                    try current.applying(update).validateRows(available: scene.supportsFreeAngularMaterials, fixedNormal: scene.constants["FMODE"] == 0)
                }
            }
        }
        if world != nil { try separateSceneFloatPlanes() }
        for plane in perWorldSceneFloats ? affected : [0] {
            let table = sceneFloatRecords(plane)
            var keys = materialKeys[plane] ?? scene.shapeMaterialKeys
            for i in leaves {
                let index = base + i * 7
                keys[i].apply(update)
                if let value = update.friction { table[index].z = value }
                if let value = update.restitution { table[index + 4].x = value }
                if let value = update.torsionalFriction { table[index + 4].y = value }
                if let value = update.rollingFriction { table[index + 4].z = value }
                if let value = update.contactDimension { table[index + 4].w = Float(value) }
                if let value = update.minTorsionalPatchRadius {
                    table[index + 3].w = value
                    runtimeModelFloats[plane, default: [:]][index + 3] = table[index + 3]
                }
                if let value = update.adhesion {
                    table[index + 5].w = value
                    runtimeModelFloats[plane, default: [:]][index + 5] = table[index + 5]
                }
                runtimeModelFloats[plane, default: [:]][index] = table[index]
                runtimeModelFloats[plane, default: [:]][index + 4] = table[index + 4]
            }
            materialKeys[plane] = keys
            let groups = SteelContactReduction.groups(for: Array(keys.indices), body: { Int(table[base + $0 * 7].x) }, material: { keys[$0].components })
            for i in groups.indices where table[base + i * 7 + 5].z != Float(groups[i]) {
                let index = base + i * 7 + 5
                table[index].z = Float(groups[i])
                runtimeModelFloats[plane, default: [:]][index] = table[index]
            }
        }
        for batch in affected {
            finishModelEdit(.material(collider.source), world: batch, body: body, leaves: leaves)
        }
    }

    public func updateJointDOF(_ dof: Int, _ update: SteelJointDOFUpdate, world: Int? = nil) throws {
        try update.validate()
        guard scene.jointLayout.dof.indices.contains(dof), world.map({ (0..<batchWorlds).contains($0) }) ?? true else {
            throw ColoredSolverError.scene("invalid joint DOF or world")
        }
        let packed = scene.jointLayout.dof[dof]
        let slot: Int, body: Int
        let free = scene.jointLayout.freeRoots.first { !$0.floating && (0..<6).contains(dof - $0.dof) }
        if let free {
            try update.validateCoordinate(scalar: false, ball: false, currentLower: -.infinity, currentUpper: .infinity,
                                          supportsPassiveDamping: false)
            if freeRotorTable == nil && (update.armature ?? 0) == 0 { return }
            body = free.body
            slot = try activateFreeRotors() + 3 * body
        } else {
            guard packed >= 0 else { throw ColoredSolverError.scene("joint DOF is outside the packed articulation") }
            slot = observationConstant("SF_DOF") + 5 * packed
            let records = sceneFloatRecords(world ?? 0)
            let link = Int(records[slot + 1].w)
            let linkRecord = records[observationConstant("SF_LINK") + 6 * link]
            body = Int(linkRecord.w)
            if (update.frictionLoadCoefficient ?? 0) > 0 && scene.constants["JFL"] != 1 {
                throw SteelConfigurationError.unsupported("load-dependent joint friction coefficients were zero at construction")
            }
            let planes = perWorldSceneFloats ? (world.map { [$0] } ?? Array(0..<batchWorlds)) : [0]
            for plane in planes {
                let limits = sceneFloatRecords(plane)[slot + 1]
                try update.validateCoordinate(scalar: records[slot + 2].w != 0, ball: linkRecord.x == Float(scene.constants["JT_BALL"]!),
                                              currentLower: limits.x, currentUpper: limits.y)
            }
        }
        waitUntilIdle()
        if world != nil { try separateSceneFloatPlanes() }
        let affected = world.map { [$0] } ?? Array(0..<batchWorlds)
        for plane in perWorldSceneFloats ? affected : [0] {
            let table = sceneFloatRecords(plane)
            if let free {
                let component = dof - free.dof
                if let v = update.armature { table[slot + component / 3][component % 3] = v }
                let linear = table[slot], angular = table[slot + 1]
                let prescribed = UInt32(table[bodyTable + 8 * body + 7].w) & 1 != 0
                let active = max(linear.x, linear.y, linear.z, angular.x, angular.y, angular.z) > 0
                table[slot].w = active && !prescribed ? 1 : 0
                for i in slot...slot + 1 { runtimeModelFloats[plane, default: [:]][i] = table[i] }
            } else {
                if UInt32(table[bodyTable + 8 * body + 7].w) & 1 == 0 {
                    let value = update.massAndFriction(F3(table[slot].x, table[slot + 2].y, table[slot + 3].w))
                    table[slot].x = value.x
                    table[slot + 2].y = value.y
                    table[slot + 3].w = value.z
                } else if update.armature != nil || update.friction != nil || update.frictionLoadCoefficient != nil {
                    let original = prescribedDOFs[plane]?[packed] ?? scene.prescribedDOFProperties[packed] ?? .zero
                    prescribedDOFs[plane, default: [:]][packed] = update.massAndFriction(original)
                }
                if let axis = update.normalizedAxis {
                    let pair = scene.d6AngularPairs[packed] != nil ? packed : packed - 1
                    func storeAxis(_ i: Int, _ value: F3) {
                        table[i] = SIMD4(value, table[i].w)
                        runtimeModelFloats[plane, default: [:]][i] = table[i]
                    }
                    if var raw = liveD6AngularPairs[plane]?[pair] ?? scene.d6AngularPairs[pair] {
                        if packed == pair { raw.first = axis } else { raw.second = axis }
                        liveD6AngularPairs[plane, default: [:]][pair] = raw
                        let first = observationConstant("SF_DOF") + 5 * pair + 3, basis = raw.basis
                        storeAxis(first, basis.first)
                        storeAxis(first + 5, basis.second)
                    } else {
                        storeAxis(slot + 3, axis)
                        let link = Int(table[slot + 1].w), record = observationConstant("SF_LINK") + 6 * link
                        if table[record].x != Float(scene.constants["JT_D6"]!) { storeAxis(record + 5, axis) }
                    }
                }
                if let cap = update.effortLimit {
                    table[slot].w = SteelModel.driveEffortBound(cap, augmented: false)
                    // The model bridge selects a finite-effort row for this drive. Direct
                    // colored input with no per-axis override keeps its scene-wide policy.
                    if table[slot + 4].z != 0 && table[slot + 4].w == 0 { table[slot + 4].z = 1 }
                }
                if let v = update.stiffness { table[slot].y = v }
                if let v = update.damping { table[slot].z = v }
                if let v = update.lower { table[slot + 1].x = max(v, -1e10) }
                if let v = update.upper { table[slot + 1].y = min(v, 1e10) }
                if update.lower != nil || update.upper != nil {
                    let row = table[slot + 1]
                    table[slot + 1].z = scene.positionLimitsEnabled && (row.x > -1e10 || row.y < 1e10) ? 1 : 0
                }
                if let v = update.velocityLimit { table[slot + 2].z = v.isFinite ? v : -1 }
                if let v = update.passiveDamping { table[slot + 2].x = v }
                if let v = update.passiveStiffness { table[slot + 4].x = v }
                if let v = update.springReference { table[slot + 4].y = v }
                for i in slot...slot + 4 { runtimeModelFloats[plane, default: [:]][i] = table[i] }
            }
        }
        for world in affected { finishModelEdit(.joint(update), world: world, body: body) }
    }

    /// Load a different initial state of the same packed model without recompiling kernels.
    public func reset(initialStateOf packed: ColoredPackedScene) throws {
        try validateResetLayout(packed)
        reset(using: packed)
    }

    /// Clear carried impulses, anchors, sleep and cached factors without writing simulation state.
    /// A mask selects source worlds in batch order, followed by an optional global entry.
    /// A full reset restarts factor/color cadence and retains the simulation clock.
    public func resetHistory(worldMask: [Bool]? = nil) throws {
        try resetSelected(worldMask, source: nil)
    }

    /// Replace the selected source bodies and joint coordinates, preserving all other worlds.
    public func resetState(from packed: ColoredPackedScene, worldMask: [Bool]) throws {
        try validateResetLayout(packed)
        guard packed.buffers[.sceneFloats] == scene.buffers[.sceneFloats],
              packed.buffers[.sceneWords] == scene.buffers[.sceneWords],
              packed.bodyWorlds == scene.bodyWorlds, packed.shapeWorlds == scene.shapeWorlds else {
            throw ColoredSolverError.scene("masked state must use the same model tables and world ownership")
        }
        try resetSelected(worldMask, source: packed)
    }

    private func resetSelected(_ mask: [Bool]?, source: ColoredPackedScene?) throws {
        let local = batchWorlds * logicalWorlds
        let selection = mask ?? Array(repeating: true, count: local + 1)
        guard selection.count == local || selection.count == local + 1 else {
            throw ColoredSolverError.scene("reset mask must select the local worlds and optional global entry")
        }
        waitUntilIdle()
        let global = selection.count > local && selection[local]
        contactMatcher?.history.reset(worlds: Set((0..<local).filter { selection[$0] }))
        for batch in 0..<batchWorlds {
            let offset = batch * logicalWorlds
            let worlds = Array(selection[offset..<(offset + logicalWorlds)])
            guard worlds.contains(true) || global && scene.bodyWorlds.contains(-1) else { continue }
            func selected(_ world: Int) -> Bool { world < 0 ? global : worlds[world] }
            let topology = scene.articulationState
            let all = worlds.allSatisfy { $0 } && (global || !scene.bodyWorlds.contains(-1))
            let bodyOwners = scene.bodyWorlds.isEmpty ? Array(repeating: 0, count: scene.bodyCount) : scene.bodyWorlds
            let bodies = bodyOwners.indices.filter { selected(bodyOwners[$0]) }
            let articulations = topology.indices.filter { selected(topology[$0].world) }
            let poses = worldContents(buffers[.poses]!, batch).assumingMemoryBound(to: SIMD4<Float>.self)
            let twists = worldContents(buffers[.twists]!, batch).assumingMemoryBound(to: SIMD4<Float>.self)
            let art = worldContents(buffers[.articulations]!, batch).assumingMemoryBound(to: Float.self)
            if let source {
                func copySpatial(_ key: ColoredBuffer, _ target: UnsafeMutablePointer<SIMD4<Float>>) {
                    guard let bytes = source.buffers[key]?.initial else {
                        for b in bodies { target[2 * b] = .zero; target[2 * b + 1] = .zero }
                        return
                    }
                    bytes.withUnsafeBytes { raw in
                        let initial = raw.bindMemory(to: SIMD4<Float>.self)
                        for b in bodies {
                            target[2 * b] = initial[2 * b]
                            target[2 * b + 1] = initial[2 * b + 1]
                        }
                    }
                }
                copySpatial(.poses, poses)
                copySpatial(.twists, twists)
                let configuration = Int(scene.constants["A_Q"]!), rates = Int(scene.constants["A_QD"]!)
                var slices: [Range<Int>] = []
                if topology.isEmpty && all {
                    // Prepacked single-world assets predate the host source-world ownership tables.
                    slices.append(configuration..<(rates + Int(scene.constants["ND"] ?? 0)))
                } else {
                    for a in articulations {
                        let layout = topology[a]
                        slices.append((configuration + layout.coordinates.lowerBound)..<(configuration + layout.coordinates.upperBound))
                        slices.append((rates + layout.rates.lowerBound)..<(rates + layout.rates.upperBound))
                    }
                }
                if let bytes = source.buffers[.articulations]?.initial {
                    bytes.withUnsafeBytes { raw in
                        let initial = raw.bindMemory(to: Float.self)
                        for range in slices where !range.isEmpty {
                            (art + range.lowerBound).update(from: initial.baseAddress! + range.lowerBound, count: range.count)
                        }
                    }
                } else {
                    for range in slices where !range.isEmpty { memset(art + range.lowerBound, 0, 4 * range.count) }
                }
                for (b, desired) in comOffsets[perWorldSceneFloats ? batch : 0] ?? [:] where selected(bodyOwners[b]) {
                    let original = source.buffers[.sceneFloats]!.initial!.withUnsafeBytes {
                        $0.bindMemory(to: SIMD4<Float>.self)[bodyTable + 8 * b + 1]
                    }
                    shiftCOMState(body: b, world: batch, delta: desired - SIMD3(original.x, original.y, original.z), adjustPrevious: false, resetting: true)
                }
                restoreFreeFrames(source, world: batch) { selected(bodyOwners[$0]) }
            }
            let warm = worldContents(frictionHistory, batch).assumingMemoryBound(to: UInt32.self)
            if all {
                memset(warm, 0, buffers[.warmStart]!.length / batchWorlds)
            } else {
                clearSelectedWarmHistory(warm, worlds: worlds, global: global, bodyOwners: bodyOwners)
            }
            // Closure rows carry warm-start impulses and, once fractured, the broken state.
            if let table = scene.constants["SF_PIN"], let pins = scene.constants["NPIN"], pins > 0 {
                let rows = worldContents(closureRows, batch).assumingMemoryBound(to: SIMD4<Float>.self)
                let records = sceneFloatRecords(batch)
                for i in 0..<Int(pins) {
                    let head = records[Int(table) + 4 * i], a = Int(head.x), b = Int(head.y)
                    guard (a >= 0 && selected(bodyOwners[a])) || selected(bodyOwners[b]) else { continue }
                    let base = i * ColoredScenePacker.closureRecords
                    rows[base + 39] = .zero
                    rows[base + 40] = .zero
                    if source != nil { rows[base + 41] = .zero }
                }
            }
            if source != nil && all { invalidateForceObservations(worlds: [batch]) }
            let lastPose = Int(scene.constants["P_PREV"]!)
            let past = worldContents(motion, batch).assumingMemoryBound(to: SIMD4<Float>.self)
            let sleep = Int(scene.constants["A_SLP"]!)
            var sharedSupports = Set<Int>()
            if !all && scene.constants["SLEEP"] == 1 {
                // A shape world can differ from its body world. Preserve a support's previous
                // pose while any unselected island could still collide with one of its shapes.
                let shapeOwners = scene.shapeBodies
                let visibleWorlds = Set(shapeOwners.indices.compactMap { i -> Int? in
                    let b = shapeOwners[i]
                    return b >= 0 && !selected(bodyOwners[b]) ? scene.shapeWorlds[i] : nil
                })
                for i in shapeOwners.indices where shapeOwners[i] >= 0 {
                    let w = scene.shapeWorlds[i]
                    if !visibleWorlds.isEmpty && (w < 0 || visibleWorlds.contains(-1) || visibleWorlds.contains(w)) {
                        sharedSupports.insert(shapeOwners[i])
                    }
                }
            }
            for b in bodies {
                memset(art + sleep + 4 * b, 0, 16)
                if sharedSupports.contains(b) {
                    let table = sceneFloatRecords(batch), head = bodyTable + 8 * b
                    if UInt32(table[head + 7].w) & 1 != 0 || Int(table[head].y) == 3 { continue }
                }
                for axis in 0..<2 {
                    poses[lastPose + 2 * b + axis] = poses[2 * b + axis]
                    past[2 * b + axis] = twists[2 * b + axis]
                    past[2 * scene.bodyCount + 2 * b + axis] = twists[2 * b + axis]
                }
                past[4 * scene.bodyCount + b] = poses[2 * b]
            }
            let arts = topology.isEmpty && all ? Array(0..<Int(scene.constants["NA"] ?? 0)) : articulations
            for a in arts {
                memset(art + sleep + 4 * (scene.bodyCount + a), 0, 16)
                if let cache = scene.constants["A_MASS_DT"] { art[Int(cache) + a] = 0 }
            }
            // Rebuild contact geometry before reusing any pre-reset witnesses.
            let counters = worldContents(buffers[.counters]!, batch).assumingMemoryBound(to: UInt32.self)
            counters[3] = 1
            if all {
                let stats = worldContents(buffers[.statistics]!, batch).assumingMemoryBound(to: UInt32.self)
                for i in [2, 4, 7, 9, 10, 12] { stats[i] = 0 }
                if torsionStatus > 0 { counters[torsionStatus] = 0 }
                if scene.constants["HAS_CURVED"] == 1 { counters[Int(scene.constants["CURVED_QUERY_STATUS"]!)] = 0 }
            }
        }
        resetConstraintFlags(mask: selection)
        if mask == nil { substepCount = 0 }
    }

    func clearSelectedWarmHistory(
        _ warm: UnsafeMutablePointer<UInt32>, worlds: [Bool], global: Bool, bodyOwners: [Int]
    ) {
        let points = scene.capacity.warmStartHash, anchors = scene.capacity.anchorHash
        let rows = scene.capacity.contacts + scene.capacity.articulationRows
        let anchorKeys = 10 * points, anchorValues = anchorKeys + 2 * anchors
        let anchorWords = observationConstant("AVN")
        let records = observationConstant("AVCOUNT")
        let identities = anchorValues + 2 * records * anchorWords
        let globalSharesZero = global && scene.constants["FAMILY_RESPONDS_GLOBAL"] == 1
        func bodyWorld(_ shape: UInt32) -> Int? {
            guard shape < UInt32(scene.shapeBodies.count) else { return nil }
            let b = scene.shapeBodies[Int(shape)]
            return b >= 0 ? bodyOwners[b] : nil
        }
        for generation in 0..<2 {
            for slot in 0..<points {
                let address = generation * points + slot, entry = warm[address]
                guard entry > 0 && entry <= UInt32(rows) else { continue }
                let key = identities + 3 * (generation * rows + Int(entry - 1))
                let owner = max(max(bodyWorld(warm[key]) ?? -1, bodyWorld(warm[key + 1]) ?? -1), 0)
                if worlds[owner] || owner == 0 && globalSharesZero {
                    // Preserve the open-addressed probe chain for every unselected key.
                    memset(warm + 2 * points + 4 * address, 0, 16)
                }
            }
            guard scene.constants["PATCH"] == 1 else { continue }
            for slot in 0..<records {
                let address = generation * records + slot
                let record = anchorValues + anchorWords * address, pair = warm[record]
                func selectedBody(_ encoded: UInt32) -> Bool {
                    guard encoded > 0, encoded <= UInt32(bodyOwners.count) else { return false }
                    let world = bodyOwners[Int(encoded - 1)]
                    return world < 0 ? global : worlds[world]
                }
                if selectedBody(pair & 0xffff) || selectedBody(pair >> 16) {
                    warm[record + 1] = 0
                }
            }
        }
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
        if let history = contactMatcher?.history {
            let selected = worlds.keys.flatMap { batch in
                (batch * logicalWorlds)..<((batch + 1) * logicalWorlds)
            }
            history.reset(worlds: Set(selected))
        }
        for (world, packed) in worlds { resetPlane(world, using: packed) }
        refreshCheckedConstraintSnapshot()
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

    /// World-space angular and COM linear velocity of each body at its current configuration.
    public func bodyTwists(world: Int) throws -> [SteelBodyTwist] {
        guard (0..<batchWorlds).contains(world) else { throw ColoredSolverError.scene("body twist world is out of range") }
        waitUntilIdle()
        let twists = buffers[.twists]!, bytes = scene.bodyCount * 32
        var records = worldContents(twists, world).assumingMemoryBound(to: SIMD4<Float>.self)
        let count = Int(scene.constants["NA"] ?? 0)
        if count > 0 {
            let art = buffers[.articulations]!, plane = art.length / batchWorlds
            if twistObservation == nil {
                let fn = try ColoredShaders(constants: scene.constants).function(.prepare, kernel: "read_articulated_twists", device: device)
                guard let scratch = device.makeBuffer(length: plane, options: .storageModeShared),
                      let output = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                    throw ColoredSolverError.device("cannot allocate articulated twist observation")
                }
                twistObservation = (try device.makeLabeledPipeline(fn), scratch, output)
            }
            let query = twistObservation!
            let first = Int(scene.constants["A_Q"]!) * 4, end = (Int(scene.constants["A_QD"]!) + Int(scene.constants["ND"]!)) * 4
            (query.scratch.contents() + first).copyMemory(from: worldContents(art, world) + first, byteCount: end - first)
            query.output.contents().copyMemory(from: records, byteCount: bytes)
            guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else {
                throw ColoredSolverError.device("cannot encode articulated twist observation")
            }
            encoder.setComputePipelineState(query.pipeline)
            let model = buffers[.sceneFloats]!
            encoder.setBuffer(model, offset: perWorldSceneFloats ? world * (model.length / batchWorlds) : 0, index: 0)
            encoder.setBuffer(buffers[.sceneWords]!, offset: 0, index: 1)
            encoder.setBuffer(query.scratch, offset: 0, index: 2)
            encoder.setBuffer(query.output, offset: 0, index: 3)
            var params = StepParameters()
            encoder.setBytes(&params, length: MemoryLayout<StepParameters>.stride, index: 4)
            encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: min(count, query.pipeline.threadExecutionWidth), height: 1, depth: 1))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            records = query.output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        }
        return (0..<scene.bodyCount).map { b in
            scene.passthroughTwists[b] ?? SteelBodyTwist(linear: simd_make_float3(records[2 * b]),
                                                         angular: simd_make_float3(records[2 * b + 1]))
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
        return (SIMD3(centre.x, centre.y, centre.z) - Self.rotate(q, centreOfMass(body, world: world)), q)
    }

    /// A body's centre of mass in its own frame.
    func centreOfMass(_ body: Int, world: Int = 0) -> SIMD3<Float> {
        let records = sceneFloatRecords(world)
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
        for (i, value) in layout.closureCoordinates { coordinates[coordinateOffset + i] = value }
        for (i, value) in layout.closureRates { rates[rateOffset + i] = value }
        for root in layout.freeRoots {
            let frame = bodyFrame(root.body, world: world)
            let frames = freeFrames(root, world: world)
            let toParent = frames.parent.rotation.inverse
            var linear = SIMD3<Float>(), angular = SIMD3<Float>()
            if root.floating {
                // The step keeps a base's rate at the body's origin; the convention is the centre of mass's.
                angular = SIMD3(
                    state[firstRate + layout.dof[root.dof] + 3], state[firstRate + layout.dof[root.dof] + 4],
                    state[firstRate + layout.dof[root.dof] + 5])
                let origin = SIMD3(
                    state[firstRate + layout.dof[root.dof]], state[firstRate + layout.dof[root.dof] + 1],
                    state[firstRate + layout.dof[root.dof] + 2])
                let arm = Self.rotate(frame.orientation, centreOfMass(root.body, world: world) - frames.child.position)
                angular = frames.parent.rotation.act(angular)
                linear = frames.parent.rotation.act(origin) + simd_cross(angular, arm)
            } else {
                // A free body's coordinates: the joint's transform, from the body's pose.
                let pose = simd_quatf(vector: frame.orientation)
                let child = frames.child.rotation
                let rotation = toParent * pose * child
                let position = toParent.act(
                    frame.position + pose.act(frames.child.position) - frames.parent.position)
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
    func setJointForces(_ forces: ArraySlice<Float>, bodyWrenches wrenches: [Float] = [], world: Int) {
        let state = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
        let firstJoint = Int(scene.constants["A_JF"] ?? 0)
        let firstBody = Int(scene.constants["A_BF"] ?? 0)
        for (index, packed) in scene.jointLayout.dof.enumerated() where packed >= 0 {
            state[firstJoint + packed] = forces[forces.startIndex + index]
        }
        // Standalone free-root joint forces share the body's world-frame wrench slot.
        // Rebuild the combined value from independent inputs on every control upload.
        if !wrenches.isEmpty || hadBodyWrenches {
            for body in 0..<bodiesPerWorld {
                let source = (world * bodiesPerWorld + body) * 6
                for k in 0..<3 {
                    state[firstBody + body * 8 + k] = wrenches.isEmpty ? 0 : wrenches[source + k]
                    state[firstBody + body * 8 + 4 + k] = wrenches.isEmpty ? 0 : wrenches[source + 3 + k]
                }
            }
        }
        for root in scene.jointLayout.freeRoots where !root.floating {
            let axes = freeFrameEdits[perWorldSceneFloats ? world : 0]?[root.body]?.parent.rotation
                ?? simd_quatf(vector: SIMD4<Float>(root.parentFrame.rotation))
            let d = forces.startIndex + root.dof
            let force = axes.act(SIMD3(forces[d], forces[d + 1], forces[d + 2]))
            let torque = axes.act(SIMD3(forces[d + 3], forces[d + 4], forces[d + 5]))
            if let start = scene.constants["A_OBFREE"] {
                let observer = Int(start) + 12 * root.body
                for k in 0..<3 {
                    state[observer + k] = force[k]
                    state[observer + 3 + k] = torque[k]
                }
            }
            for k in 0..<3 {
                let source = (world * bodiesPerWorld + root.body) * 6
                state[firstBody + root.body * 8 + k] = force[k] + (wrenches.isEmpty ? 0 : wrenches[source + k])
                state[firstBody + root.body * 8 + 4 + k] = torque[k] + (wrenches.isEmpty ? 0 : wrenches[source + 3 + k])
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

    /// Sticky dropped cross-world contact flags in a combined scene. Local worlds come first,
    /// followed by the global slot. An empty array means the scene cannot form such a contact.
    public func crossWorldContactOverflow(batchWorld: Int = 0) -> [Bool] {
        waitUntilIdle()
        return readCrossWorldContactOverflow(batchWorld)
    }

    private func readCrossWorldContactOverflow(_ batchWorld: Int) -> [Bool] {
        guard globalContactWorlds > 0 else { return [] }
        let words = worldContents(buffers[.counters]!, batchWorld).assumingMemoryBound(to: UInt32.self)
        return (0...globalContactWorlds).map { words[16 + $0] != 0 }
    }

    private var logicalWorlds: Int { Int(scene.constants["FAMILY_WORLDS"] ?? 1) }

    /// Queue a device copy after prior steps. Later steps keep writing the live counters.
    public func snapshotConstraintStatus() throws {
        let n = logicalWorlds + 1, stride = 16 + 2 * n
        guard let bytes = device.makeBuffer(length: batchWorlds * stride * 4, options: .storageModeShared),
              let command = queue.makeCommandBuffer(), let blit = command.makeBlitCommandEncoder() else {
            throw ColoredSolverError.device("cannot capture constraint status")
        }
        memset(bytes.contents(), 0, bytes.length)
        let stats = buffers[.statistics]!, counters = buffers[.counters]!
        let family = Int(scene.constants["FAMILY_FLAGS"] ?? 0)
        for w in 0..<batchWorlds {
            let start = w * stride * 4, counterBase = w * (counters.length / batchWorlds)
            blit.copy(from: stats, sourceOffset: w * (stats.length / batchWorlds), to: bytes,
                      destinationOffset: start, size: 64)
            if family > 0 {
                blit.copy(from: counters, sourceOffset: counterBase + 4 * family, to: bytes, destinationOffset: start + 64, size: n * 4)
            }
            if globalContactWorlds > 0 {
                blit.copy(from: counters, sourceOffset: counterBase + 64, to: bytes, destinationOffset: start + 64 + n * 4, size: n * 4)
            }
        }
        blit.endEncoding()
        command.commit()
        capturedCapacity = (bytes, command)
        capacityAfterReset = nil
        checkedConstraintSnapshot = false
    }

    private func combinedFlags(_ read: (Int) -> (UnsafePointer<UInt32>, UnsafePointer<UInt32>?, UnsafePointer<UInt32>?)) -> [UInt32] {
        let n = logicalWorlds, globalSlot = batchWorlds * n
        var result = [UInt32](repeating: 0, count: globalSlot + 1)
        for batch in 0..<batchWorlds {
            let (stats, family, cross) = read(batch)
            let lostContacts = family == nil && readStatistics(stats).peaks(against: scene.capacity).contains { $0.peak > $0.capacity }
            for w in 0...n {
                let slot = w == n ? globalSlot : batch * n + w
                result[slot] |= family?[w] ?? 0
                if lostContacts || (cross?[w] ?? 0) != 0 { result[slot] |= 8 }
            }
        }
        return result
    }

    public func constraintOverflowSnapshot() throws -> [UInt32] {
        guard let (bytes, command) = capturedCapacity else {
            throw ColoredSolverError.scene("call snapshot_constraint_status before checking its snapshot")
        }
        checkedConstraintSnapshot = true
        if let capacityAfterReset { return capacityAfterReset }
        command.waitUntilCompleted()
        if let error = command.error { throw error }
        let n = logicalWorlds + 1, stride = 16 + 2 * n
        let base = UnsafePointer(bytes.contents().assumingMemoryBound(to: UInt32.self))
        return combinedFlags { batch in
            let p = base + batch * stride
            return (p, scene.runtimeOptions.constraintFamilies == nil ? nil : p + 16, p + 16 + n)
        }
    }

    public func checkConstraintCapacity(snapshot: Bool = false) throws {
        let flags = try snapshot ? constraintOverflowSnapshot() : constraintOverflow()
        if flags.contains(where: { $0 != 0 }) {
            throw ColoredSolverError.capacity("dropped contacts or constraint rows")
        }
    }

    private func refreshCheckedConstraintSnapshot() {
        if checkedConstraintSnapshot { capacityAfterReset = constraintOverflow() }
    }

    public func constraintOverflow() -> [UInt32] {
        waitUntilIdle()
        return liveConstraintFlags()
    }

    private func liveConstraintFlags() -> [UInt32] {
        let family = Int(scene.constants["FAMILY_FLAGS"] ?? 0)
        return combinedFlags { batch in
            let counters = UnsafePointer(worldContents(buffers[.counters]!, batch).assumingMemoryBound(to: UInt32.self))
            let stats = UnsafePointer(worldContents(buffers[.statistics]!, batch).assumingMemoryBound(to: UInt32.self))
            return (stats, family > 0 ? counters + family : nil, globalContactWorlds > 0 ? counters + 16 : nil)
        }
    }

    public func resetConstraintFlags(mask: [Bool]) {
        let n = logicalWorlds, globalSlot = batchWorlds * n
        guard mask.count == globalSlot || mask.count == globalSlot + 1 else { return }
        waitUntilIdle()
        capturedCapacity?.command.waitUntilCompleted()
        let family = Int(scene.constants["FAMILY_FLAGS"] ?? 0)
        for batch in 0..<batchWorlds {
            let counters = worldContents(buffers[.counters]!, batch).assumingMemoryBound(to: UInt32.self)
            for w in 0...n {
                let slot = w == n ? globalSlot : batch * n + w
                if slot < mask.count && mask[slot] {
                    if family > 0 { counters[family + w] = 0 }
                    if globalContactWorlds > 0 { counters[16 + w] = 0 }
                }
            }
        }
        refreshCheckedConstraintSnapshot()
    }

    private func encodeContactWatermark(_ encoder: MTLComputeCommandEncoder) {
        guard let contactMarkReduction else { return }
        let counters = buffers[.counters]!
        var dimensions = SIMD3<UInt32>(UInt32(batchWorlds), UInt32(counters.length / 4 / batchWorlds),
                                       UInt32(scene.constants["FAMILY_STATUS"]!))
        encoder.setComputePipelineState(contactMarkReduction)
        encoder.setBuffer(counters, offset: 0, index: 0)
        encoder.setBytes(&dimensions, length: MemoryLayout.stride(ofValue: dimensions), index: 1)
        let size = MTLSize(width: 1, height: 1, depth: 1)
        encoder.dispatchThreadgroups(size, threadsPerThreadgroup: size)
    }

    public func constraintRowWatermarks() -> [UInt32] {
        var marks = [UInt32](repeating: 0, count: 16)
        let base = Int(scene.constants["FAMILY_STATUS"] ?? 0)
        guard base > 0, scene.constants["FAMILY_MARKS"] == 1 else { return marks }
        waitUntilIdle()
        for w in 0..<batchWorlds {
            let words = worldContents(buffers[.counters]!, w).assumingMemoryBound(to: UInt32.self) + base + 1
            for i in marks.indices {
                if i < 15 && i % 5 == 4 { marks[i] += words[i] }
                else { marks[i] = max(marks[i], words[i]) }
            }
        }
        return marks
    }

    public func checkCapacity() throws {
        try checkCapacity(deferContactLoss: false)
    }

    func checkStepCapacity() throws {
        try checkCapacity(deferContactLoss: scene.runtimeOptions.constraintFamilies != nil)
    }

    private func checkTorsionMaterials() throws {
        // Reported once, as the serial run diagnostics are: a later step that no longer meets the
        // condition runs normally. Every world's status is taken before any is reported.
        let statuses = (0..<batchWorlds).map { world in
            let words = worldContents(buffers[.counters]!, world).assumingMemoryBound(to: UInt32.self)
            defer { words[torsionStatus] = 0 }
            return words[torsionStatus]
        }
        for (world, status) in statuses.enumerated() {
            if status & 1 != 0 {
                throw ColoredSceneError.unsupported("world \(world): " + SteelContactTorsion.mixedPatch)
            }
            if status & 2 != 0 {
                throw ColoredSceneError.unsupported("world \(world): touching links of the same articulation requested patch torsion on dense contact rows; enable propagation_same_articulation_rows or use serial Metal")
            }
        }
    }

    private func checkCapacity(deferContactLoss: Bool) throws {
        if torsionStatus > 0 { try checkTorsionMaterials() }
        if sweepSchedule.torsion && scene.runtimeOptions.constraintFamilies != nil,
           let w = liveConstraintFlags().firstIndex(where: { $0 != 0 }) {
            throw ColoredSolverError.capacity("world \(w): incomplete contact or constraint rows with articulated torsion; increase the contact or constraint row capacity")
        }
        reportConstraintWarnings()
        for world in 0..<batchWorlds {
            if scene.constants["HAS_CURVED"] == 1 {
                let words = worldContents(buffers[.counters]!, world).assumingMemoryBound(to: UInt32.self)
                if words[Int(scene.constants["CURVED_QUERY_STATUS"]!)] != 0 {
                    throw ColoredSolverError.scene("world \(world): curved convex contact query failed to converge")
                }
            }
            if deferContactLoss { continue }
            if globalContactWorlds > 0 {
                let flags = readCrossWorldContactOverflow(world)
                if flags.last == true {
                    let local = (0..<globalContactWorlds).filter { flags[$0] }
                    throw ColoredSolverError.capacity("worlds \(local) and global: contact cannot be solved per world")
                }
            }
            for (name, peak, capacity, key) in statistics(world: world).peaks(against: scene.capacity) where peak > capacity {
                throw ColoredSolverError.capacity("world \(world), scene \(scene.name): \(peak) \(name), capacity \(capacity) (solver.\(key))")
            }
        }
    }

    /// Detected-contact indices in each color of the last completed propagation schedule.
    /// Dense self-contact rows have their own sweep. Reading the schedule synchronizes the GPU.
    public func propagationContactColors(world: Int = 0) -> [[Int]] {
        waitUntilIdle()
        let s = worldContents(buffers[.schedule]!, world).assumingMemoryBound(to: UInt32.self)
        let count = Int(s[observationConstant("S_META") + 1])
        let start = observationConstant("S_CSTART"), order = observationConstant("S_PORD")
        let contact = observationConstant("S_RCON")
        return (0..<count).map { color in
            (Int(s[start + color])..<Int(s[start + color + 1])).map { Int(s[contact + Int(s[order + $0])]) }
        }
    }

    public var statistics: ColoredStatistics { statistics(world: 0) }
    public func statistics(world: Int) -> ColoredStatistics {
        readStatistics(worldContents(buffers[.statistics]!, world).assumingMemoryBound(to: UInt32.self))
    }

    private func readStatistics(_ words: UnsafePointer<UInt32>) -> ColoredStatistics {
        ColoredStatistics(
            contacts: Int(words[5]), colors: Int(words[6]), sleepingNodes: Int(words[8]),
            peakDetectedContacts: Int(words[10]), peakPairs: Int(words[4]), peakBodyPairs: Int(words[9]),
            peakColors: Int(words[2]), peakDenseRows: Int(words[7]), peakLargeShapes: Int(words[12]))
    }

    /// Encodes and commits one frame; returns without waiting for the GPU. Blocks only when the
    /// GPU is already `framesInFlight` frames behind.
    @discardableResult
    public func step() throws -> MTLCommandBuffer {
        inFlight.wait()
        do { try checkStepCapacity() } catch {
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
            encodeContactWatermark(encoder)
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
        if torsionStatus > 0 || (sweepSchedule.torsion && scene.runtimeOptions.constraintFamilies != nil) {
            commands.waitUntilCompleted()
            if let error = commands.error { throw error }
            try checkStepCapacity()
        }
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
        try checkStepCapacity()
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
                if dispatch.stage == .solve { encodeContactWatermark(encoder) }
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
        try checkStepCapacity()
        return seconds
    }

    /// Per-frame detection dispatches only in the first substep. Adaptive detection dispatches
    /// throughout the frame and skips work unless the solve requested it.
    private func runs(_ stage: ColoredStage, inSubstep substep: Int) -> Bool {
        substep == 0 || globalContactWorlds > 0 || detectsContactsEverySubstep || (detectionSlack ?? 0) > 0 || !stage.detectsContacts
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
        if dispatch.stage == .contactMatch, let matcher = contactMatcher {
            let history = matcher.history
            history.current = 1 - history.current
            encoder.setBuffer(history.frames[0], offset: 0, index: 8)
            encoder.setBuffer(history.frames[1], offset: 0, index: 9)
            encoder.setBuffer(history.heads[0], offset: 0, index: 12)
            encoder.setBuffer(history.heads[1], offset: 0, index: 13)
            encoder.setBuffer(matcher.generations, offset: 0, index: 14)
            var limits = SIMD2(history.parameters.squaredDistance, history.parameters.normalDot)
            encoder.setBytes(&limits, length: MemoryLayout.size(ofValue: limits), index: 11)
            encoder.setComputePipelineState(dispatch.pipeline)
            for stage in 0..<5 {
                var part = SIMD3<UInt32>(UInt32(stage), UInt32(history.current), history.parameters.bodyFrame)
                encoder.setBytes(&part, length: MemoryLayout.size(ofValue: part), index: 10)
                encoder.dispatchThreadgroups(MTLSize(width: (scene.capacity.contacts+63)/64, height: 1, depth: batchWorlds),
                                             threadsPerThreadgroup: dispatch.threads)
            }
            return
        }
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
        if sweepSchedule.patches {
            run(loops, part: Part.patches.rawValue, groups: colorDispatches.unitGroups, into: encoder)
        }
        if sweepSchedule.torsion {
            run(loops, part: Part.torsion.rawValue, groups: colorDispatches.unitGroups, into: encoder)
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
        if sweepSchedule.patches || scene.constants["SLEEP"] == 1 { loop(Loop.startPoses.rawValue, groups: bodyGroups) }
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
    public func contactMatchReport() throws -> SteelContactMatchReport {
        waitUntilIdle()
        guard let contactMatcher else { throw ColoredSolverError.scene("contact matching is disabled") }
        let phases = contactMatcher.generations.contents().assumingMemoryBound(to: UInt32.self)
        let history = contactMatcher.history
        let currentFrames = (0..<batchWorlds).map { Int(phases[2 * $0 + history.current]) }
        return history.report(contactsPerBatch: scene.capacity.contacts, currentFrames: currentFrames)
    }

    public func waitUntilIdle() {
        for _ in 0..<Self.framesInFlight { inFlight.wait() }
        for _ in 0..<Self.framesInFlight { inFlight.signal() }
        reportConstraintWarnings()
    }

    /// Call once queued frames have finished; warning state lives with the native solver.
    private func reportConstraintWarnings() {
        if scene.runtimeOptions.constraintFamilies != nil && constraintWarnings.pending {
            constraintWarnings.report(liveConstraintFlags())
        }
    }

    private func writeParameters(slot: Int, substep: Int) {
        var block = StepParameters()
        block.dt = Float(frameDuration / Double(substeps))
        block.substep = UInt32(substep)
        block.substeps = UInt32(substeps)
        block.parity = UInt32(substepCount % 2)
        block.colorStep = UInt32(truncatingIfNeeded: substepCount)
        block.iterations = UInt32(iterations)
        block.phase = Float(phase)
        block.frameDt = Float(frameDuration)
        block.baumgarte = runtimeOptions.beta
        block.relaxation = runtimeOptions.omega
        block.restitutionSpeed = runtimeOptions.restitutionVelocityThreshold
        block.speculativeScale = runtimeOptions.contactSpeculativeScale
        block.contactGap = min(runtimeOptions.contactGapGate, .greatestFiniteMagnitude)
        block.frictionGap = min(max(runtimeOptions.contactFrictionGapMax, -.greatestFiniteMagnitude), .greatestFiniteMagnitude)
        block.freeSpeedLimits = hasFreeSpeedLimits ? 1 : 0
        block.activeVelocityDrives = runtimeOptions.activeVelocityDrives ? 1 : 0
        block.maxDepenetration = scene.settings.maxDepenetration
        block.gravity = SIMD4(gravity, usesAuthoredGravity ? -1 : (worldGravities.isEmpty ? 0 : 1))
        block.warmStartScale = runtimeOptions.contactWarmStart ? runtimeOptions.contactWarmStartDecay : 0
        block.targetFrames = scene.settings.targetFrames
        block.drivenDofs = scene.settings.drivenDofs
        block.integralCount = scene.settings.integralCount
        block.regularization = scene.settings.regularization
        block.detectionSlack = (globalContactWorlds > 0 || detectsContactsEverySubstep) ? -1 : max(detectionSlack ?? 0, 0)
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
                let (shapeA, shapeB, key) = contactIdentity(Int(ids.y), Int(ids.z), feature: ids.w,
                                                            sources: scene.contactShapeSources)
                result.append(SteelContactForce(
                    world: world, bodyA: a >= 0 ? base + a : -1,
                    bodyB: b >= 0 ? base + b : -1,
                    shapeA: shapeA, shapeB: shapeB, feature: key,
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
                guard observationWorlds.contains(world) else { return SteelSpatialForce() }
                if link < 0 {
                    guard sceneRecords[bodyTable + 8 * body].y == 1,
                          let free = scene.constants["A_OBFREE"] else { return SteelSpatialForce() }
                    let slot = Int(free) + body * 12
                    return SteelSpatialForce(force: vector3(art, slot + 6), torque: vector3(art, slot + 9))
                }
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

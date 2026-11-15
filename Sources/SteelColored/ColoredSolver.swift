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
    public func peaks(against capacity: ColoredScenePacker.Capacities) -> [(name: String, peak: Int, capacity: Int, sceneKey: String)] {
        let keys = ColoredScenePacker.Capacities.sceneKeys
        return [("broad-phase pairs", peakPairs, capacity.pairs, keys.pairs), ("detected contacts", peakDetectedContacts, capacity.contacts, keys.contacts),
                ("contact body pairs", peakBodyPairs, capacity.units, keys.units),
                ("rows inside articulations", peakDenseRows, capacity.articulationRows, keys.articulationRows)]
    }
}

/// The colored step of one scene on one device.
///
/// A frame is every substep encoded into one compute pass of one command buffer; nothing waits on
/// the GPU in between. `step()` returns as soon as the frame is committed, and the body poses in
/// `poses` are those of the last completed frame.
public final class ColoredSolver {
    public let scene: ColoredPackedScene
    public let device: MTLDevice
    /// Whether the GPU is held at its working clock between frames.
    public var keepsGPUWarm: Bool { keepWarm != nil }
    public private(set) var frame = 0
    /// Substeps per frame, from 1 to `ColoredScenePacker.Capacity.substeps`. Starts at the scene's.
    public var substeps: Int {
        didSet { precondition((1...ColoredScenePacker.Capacity.substeps).contains(substeps), "substeps out of range") }
    }
    /// Solver iterations per substep. Starts at the scene's.
    public var iterations: Int
    /// Gravity. Starts at the scene's.
    public var gravity: SIMD3<Float>
    /// Contacts are detected once per frame, from each body's motion at that moment. With a slack,
    /// they are detected again within the frame when a body leaves the path that motion gave it
    /// by more than this fraction of its bounding radius, so a contact the candidates missed is
    /// found while the bodies overlap by about that much at most; on scenes full of bouncing or
    /// pouring bodies that is most substeps. Nil: once per frame only, and such a contact is found
    /// at the next frame.
    public var detectionSlack: Float?
    /// Whether the scene's baked joint targets drive its joints. Turn off to leave the targets
    /// where they are.
    public var playsBakedTargets = true
    /// Whether the iteration count can change: a scene that starts friction at a fixed iteration
    /// compiles that iteration into its kernels.
    public var iterationsAreAdjustable: Bool { (scene.constants["FSTART"] ?? 0) == 0 }
    /// GPU seconds the last completed frame took.
    public private(set) var lastFrameGPUSeconds: Double = 0

    private struct Dispatch {
        let stage: ColoredStage
        let pipeline: MTLComputePipelineState
        let bindings: [(index: Int, buffer: MTLBuffer)]
        /// Threadgroup counts, or nil where the host picks the count per frame.
        let groups: MTLSize?
        let threads: MTLSize
    }

    private let queue: MTLCommandQueue
    private var buffers: [ColoredBuffer: MTLBuffer] = [:]
    private let jointResponse: MTLBuffer
    /// The contact candidates (ContactRefresh.metal): a header, then eight records each.
    private let candidates: MTLBuffer
    /// Every body's twist after the last substep, every body's twist at the last detection, and
    /// the path that twist gives each body's centre
    /// (`request_detection` in Solve.metal).
    private let motion: MTLBuffer
    /// Threadgroups of the narrow phase in the frame being encoded.
    private var narrowGroups = 1024
    private var dispatches: [Dispatch] = []
    /// A scene of thousands of bodies: the host sequences prepare and the solve (Prepare.metal,
    /// Solve.metal).
    private let sequencesSolve: Bool
    private let sweepSchedule: (contactsThenJoints: Bool, momentum: Bool, patches: Bool, torsion: Bool, velocityIterations: Int, colors: Int)
    /// The exact colors whose rows get a dispatch of their own in a sweep, and the threadgroups of
    /// each, for the frame being encoded. Any choice solves every row.
    private var colorDispatches = (colors: 16, groups: 8, unitGroups: 8)
    /// Threadgroups of the per-substep contact update in the frame being encoded.
    private var updateGroups = 16
    /// Coloring rounds dispatched over many threadgroups at a detection of the frame being encoded.
    private var coloringRounds = 32
    private let parameters: MTLBuffer
    private let parameterStride = MemoryLayout<StepParameters>.stride
    /// Frames whose parameter blocks may be in use by the GPU at once.
    private static let framesInFlight = 3
    private let inFlight = DispatchSemaphore(value: ColoredSolver.framesInFlight)
    private var substepCount = 0
    private var phase: Double = 0
    private var pick: (local: SIMD4<Float>, target: SIMD4<Float>)?
    private let completion = NSLock()
    private let bodyTable: Int
    private let keepWarm: GPUKeepWarm?

    /// - Parameter keepsGPUWarm: hold the GPU at its working clock between frames (see
    ///   `GPUKeepWarm`). Without it a frame paced at display rate takes about three times longer.
    public init(scene: ColoredPackedScene, device: MTLDevice, keepsGPUWarm: Bool = true) throws {
        precondition(MemoryLayout<StepParameters>.stride == 112, "StepParameters must match StepParams in Common.metal")
        self.scene = scene
        self.device = device
        substeps = scene.substeps
        iterations = scene.iterations
        gravity = scene.gravity
        guard let queue = device.makeCommandQueue() else { throw ColoredSolverError.device("no command queue") }
        self.queue = queue
        queue.label = "steel colored step"
        keepWarm = keepsGPUWarm ? try GPUKeepWarm(device: device) : nil
        func makeBuffer(_ length: Int, _ label: String) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else { throw ColoredSolverError.device("no memory for \(label) (\(length) bytes)") }
            buffer.label = label
            return buffer
        }
        for buffer in ColoredBuffer.allCases {
            guard let contents = scene.buffers[buffer] else { throw ColoredSolverError.scene("the packed scene has no \(buffer.rawValue) buffer") }
            buffers[buffer] = try makeBuffer(contents.size, buffer.rawValue)
        }
        func constant(_ name: String) throws -> Int {
            guard let value = scene.constants[name] else { throw ColoredSolverError.scene("the packed scene has no constant \(name)") }
            return Int(value)
        }
        jointResponse = try makeBuffer(max(try constant("ND") * constant("NDA"), 1) * 4, "joint response")
        candidates = try makeBuffer((1 + 8 * (try constant("MAXC"))) * 16, "contact candidates")
        motion = try makeBuffer(max(5 * (try constant("NB")), 1) * 16, "body motion")
        // Per-body scratch for scenes too large for threadgroup memory (Common.metal, BODY_SCRATCH).
        let bodySlots = try constant("NBP"), linkSlots = try constant("NLP")
        let buckets = try constant("GRID_BUCKETS")
        let grid = try makeBuffer((2 * buckets + 1 + 24 * (try constant("NS"))) * 4, "broad-phase grid")
        sequencesSolve = scene.constants["WIDE"] == 1
        sweepSchedule = (contactsThenJoints: scene.constants["CTI"] == 1, momentum: scene.constants["NEST"] == 1, patches: scene.constants["PATCH"] == 1, torsion: scene.constants["TORS"] == 1,
                         velocityIterations: try constant("VELITERS"), colors: try constant("NCOL"))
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
        parameters = try makeBuffer(parameterStride * ColoredScenePacker.Capacity.substeps * (Self.framesInFlight + 1), "step parameters")

        bodyTable = try constant("SF_BODY")
        let shaders = ColoredShaders(constants: scene.constants)
        func size(_ width: Int, _ height: Int = 1) -> MTLSize { MTLSize(width: width, height: height, depth: 1) }
        let shapes = try constant("NS"), contacts = try constant("MAXC")
        let plan: [(ColoredStage, [(Int, ColoredBuffer)], MTLSize?, MTLSize)] = [
            (.shapePoses, [(0, .sceneFloats), (2, .poses)], size((shapes + 63) / 64), size(64)),
            (.gridCount, [(0, .sceneFloats), (2, .poses), (4, .counters)], size((shapes + 63) / 64), size(64)),
            (.gridOffsets, [(4, .counters)], size(1), size(1024)),
            (.gridFill, [(4, .counters)], size((shapes + 63) / 64), size(64)),
            // A thread per shape and grid level, and one more row for the large shapes.
            (.broadPhase, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (4, .counters), (5, .pairs)], size((shapes + 31) / 32, try constant("GRID_LEVELS") + 1), size(32, 1)),
            (.narrowPhase, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (4, .counters), (5, .pairs), (6, .rawContacts)], nil, size(32)),
            (.contactSortBlocks, [(4, .counters), (6, .contacts), (13, .sortScratch), (14, .rawContacts)], size(contacts / (try constant("CSB"))), size(512)),
            (.contactSortMerge, [(4, .counters), (6, .contacts), (13, .sortScratch), (14, .rawContacts)], size(contacts / 1024), size(256)),
            (.contactReduce, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts), (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics)],
             size(1), size(try constant("PWG"))),
            (.contactReduceWide, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts), (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics)],
             nil, size(256)),
            (.contactRefresh, [(0, .sceneFloats), (2, .poses), (4, .counters), (6, .contacts), (7, .schedule), (11, .statistics)], size(1), size(1024)),
            (.contactRefreshWide, [(0, .sceneFloats), (2, .poses), (4, .counters), (6, .contacts), (7, .schedule), (11, .statistics)], nil, size(256)),
            (.contactUpdate, [(2, .poses), (6, .contacts)], nil, size(256)),
            (.prepare, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts), (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics)],
             size(1), size(try constant("PWG"))),
            (.prepareWide, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts), (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics)],
             nil, size(256)),
            (.solve, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics)],
             size(1), size(256)),
            (.solveWide, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics)],
             nil, size(256)),
        ]
        let stages = ColoredStage.stages(constants: scene.constants)
        for (stage, uses, groups, threads) in plan where stages.contains(stage) {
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
            if stage == .solve || stage == .solveWide {
                bindings += [(index: 12, buffer: jointResponse), (index: 6, buffer: motion), (index: 17, buffer: bodyResponse), (index: 18, buffer: responses)]
                bindings.append((index: 14, buffer: solveScratch))
                // What a solve the host sequences keeps between its dispatches.
                if sequencesSolve { bindings += [(index: 5, buffer: momentum), (index: 13, buffer: jointRates)] }
            }
            if stage == .shapePoses || stage == .gridCount || stage == .broadPhase || stage == .narrowPhase { bindings.append((index: 3, buffer: motion)) }
            if stage == .gridCount || stage == .gridOffsets || stage == .gridFill { bindings.append((index: 5, buffer: grid)) }
            if stage == .broadPhase { bindings.append((index: 6, buffer: grid)) }
            if stage == .contactUpdate { bindings.append((index: 12, buffer: candidates)) }
            if stage == .contactRefresh || stage == .contactRefreshWide { bindings.append((index: 5, buffer: coloringWork)) }
            if stage == .contactRefresh || stage == .contactRefreshWide { bindings += [(index: 12, buffer: candidates), (index: 13, buffer: colorScratch), (index: 14, buffer: countScratch)] }
            if stage == .prepare || stage == .prepareWide || stage == .contactReduce || stage == .contactReduceWide { bindings += [(index: 12, buffer: prepareScratch), (index: 13, buffer: responses)] }
            dispatches.append(Dispatch(stage: stage, pipeline: pipeline, bindings: bindings, groups: groups, threads: threads))
        }
        reset()
    }

    /// Restores the scene's initial state. Call with no frame in flight.
    public func reset() {
        waitUntilIdle()
        for (buffer, contents) in scene.buffers {
            let target = buffers[buffer]!
            memset(target.contents(), 0, target.length)
            contents.initial?.withUnsafeBytes { target.contents().copyMemory(from: $0.baseAddress!, byteCount: min($0.count, target.length)) }
        }
        memset(jointResponse.contents(), 0, jointResponse.length)
        // Detection runs in the first substep: the published motion starts as the scene's twists
        // and the detection flag is set.
        memset(motion.contents(), 0, motion.length)
        scene.buffers[.twists]?.initial?.withUnsafeBytes { motion.contents().copyMemory(from: $0.baseAddress!, byteCount: min($0.count, scene.bodyCount * 32)) }
        buffers[.counters]!.contents().storeBytes(of: 1, toByteOffset: 12, as: UInt32.self)
        narrowGroups = 1024
        frame = 0; substepCount = 0; phase = 0; pick = nil
    }

    /// The buffer holding body poses: for body b, its centre of mass at float4 index `2 b` and its
    /// orientation (x, y, z, w) at `2 b + 1`.
    public var poses: MTLBuffer { buffers[.poses]! }

    /// Body b's frame in the world, from its centre-of-mass pose: position and orientation
    /// (x, y, z, w). Reads the poses of the last completed frame.
    public func bodyFrame(_ body: Int) -> (position: SIMD3<Float>, orientation: SIMD4<Float>) {
        let pose = poses.contents().bindMemory(to: SIMD4<Float>.self, capacity: scene.bodyCount * 2)
        let centre = pose[body * 2], q = pose[body * 2 + 1]
        return (SIMD3(centre.x, centre.y, centre.z) - Self.rotate(q, centreOfMass(body)), q)
    }

    /// A body's centre of mass in its own frame.
    public func centreOfMass(_ body: Int) -> SIMD3<Float> {
        let records = buffers[.sceneFloats]!.contents().bindMemory(to: SIMD4<Float>.self, capacity: bodyTable + scene.bodyCount * 8)
        let record = records[bodyTable + body * 8 + 1]
        return SIMD3(record.x, record.y, record.z)
    }

    private static func rotate(_ q: SIMD4<Float>, _ v: SIMD3<Float>) -> SIMD3<Float> {
        let u = SIMD3(q.x, q.y, q.z)
        return v + 2 * simd_cross(u, simd_cross(u, v) + q.w * v)
    }

    /// Pulls a point of a body, given in the body's frame, toward a target with the mouse spring,
    /// until `releasePick`.
    public func setPick(body: Int, localPoint: SIMD3<Float>, target: SIMD3<Float>) {
        pick = (SIMD4(localPoint - centreOfMass(body), Float(body)), SIMD4(target, 1))
    }
    /// Moves the target of the current pick.
    public func movePick(to target: SIMD3<Float>) { pick?.target = SIMD4(target, 1) }
    public func releasePick() { pick = nil }

    /// Stops the process if a finished frame needed more than a capacity holds: the step would have
    /// gone on without the excess pairs, contacts or rows, and simulated something else than the scene.
    /// Every `step()` checks the frames before it; call this after the last one.
    public func requireCapacity() {
        for (name, peak, capacity, key) in statistics.peaks(against: scene.capacity) where peak > capacity {
            fatalError("steel colored, scene \(scene.name): \(peak) \(name) in a frame, capacity \(capacity). Set solver.\(key) in the scene's scene.json")
        }
    }

    public var statistics: ColoredStatistics {
        let words = buffers[.statistics]!.contents().bindMemory(to: UInt32.self, capacity: 16)
        return ColoredStatistics(contacts: Int(words[5]), colors: Int(words[6]), sleepingNodes: Int(words[8]),
                                 peakDetectedContacts: Int(words[10]), peakPairs: Int(words[4]), peakBodyPairs: Int(words[9]),
                                 peakColors: Int(words[2]), peakDenseRows: Int(words[7]), peakLargeShapes: Int(words[12]))
    }

    /// Encodes and commits one frame; returns without waiting for the GPU. Blocks only when the
    /// GPU is already `framesInFlight` frames behind.
    @discardableResult
    public func step() throws -> MTLCommandBuffer {
        inFlight.wait()
        guard let commands = queue.makeCommandBuffer(), let encoder = commands.makeComputeCommandEncoder() else {
            inFlight.signal()
            throw ColoredSolverError.device("no command buffer")
        }
        commands.label = "steel frame \(frame)"
        encoder.label = "colored step"
        requireCapacity()
        chooseDispatchSizes()
        let block = frame % (Self.framesInFlight + 1)
        for substep in 0..<substeps {
            let slot = block * ColoredScenePacker.Capacity.substeps + substep
            writeParameters(slot: slot, substep: substep)
            substepCount += 1
            encoder.pushDebugGroup("substep \(substep + 1) of \(substeps)")
            for dispatch in dispatches where runs(dispatch.stage, inSubstep: substep) && ![.solveWide, .prepareWide, .contactReduceWide, .contactRefreshWide].contains(dispatch.stage) {
                if dispatch.stage == .solve && sequencesSolve {
                    encodeSequencedSolve(parameterSlot: slot, into: encoder)
                } else if dispatch.stage == .prepare && sequencesSolve {
                    encodeSequencedPrepare(parameterSlot: slot, into: encoder)
                } else if dispatch.stage == .contactReduce && sequencesSolve {
                    encodeSequencedReduce(parameterSlot: slot, into: encoder)
                } else if dispatch.stage == .contactRefresh && sequencesSolve {
                    encodeSequencedRefresh(parameterSlot: slot, detects: runs(.contactReduce, inSubstep: substep), into: encoder)
                } else {
                    encode(dispatch, parameterSlot: slot, into: encoder)
                }
            }
            encoder.popDebugGroup()
        }
        encoder.endEncoding()
        commands.addCompletedHandler { [weak self] finished in
            guard let self else { return }
            self.completion.lock()
            self.lastFrameGPUSeconds = finished.gpuEndTime - finished.gpuStartTime
            self.completion.unlock()
            self.keepWarm?.frameFinished(gpuSeconds: finished.gpuEndTime - finished.gpuStartTime)
            self.inFlight.signal()
        }
        keepWarm?.frameStarted()
        commands.commit()
        frame += 1
        phase += 1 / scene.framesPerSecond
        return commands
    }

    /// Steps one frame with every dispatch in its own command buffer and returns the GPU seconds
    /// of each stage, summed over the substeps. The extra submissions inflate the times; use them
    /// to rank the stages, not as the frame's cost.
    public func stepProfiled() throws -> [ColoredStage: Double] {
        waitUntilIdle()
        var seconds: [ColoredStage: Double] = [:]
        chooseDispatchSizes()
        let block = frame % (Self.framesInFlight + 1)
        for substep in 0..<substeps {
            let slot = block * ColoredScenePacker.Capacity.substeps + substep
            writeParameters(slot: slot, substep: substep)
            substepCount += 1
            for dispatch in dispatches where runs(dispatch.stage, inSubstep: substep) && ![.solveWide, .prepareWide, .contactReduceWide, .contactRefreshWide].contains(dispatch.stage) {
                guard let commands = queue.makeCommandBuffer(), let encoder = commands.makeComputeCommandEncoder() else {
                    throw ColoredSolverError.device("no command buffer")
                }
                if dispatch.stage == .solve && sequencesSolve {
                    encodeSequencedSolve(parameterSlot: slot, into: encoder)
                } else if dispatch.stage == .prepare && sequencesSolve {
                    encodeSequencedPrepare(parameterSlot: slot, into: encoder)
                } else if dispatch.stage == .contactReduce && sequencesSolve {
                    encodeSequencedReduce(parameterSlot: slot, into: encoder)
                } else if dispatch.stage == .contactRefresh && sequencesSolve {
                    encodeSequencedRefresh(parameterSlot: slot, detects: runs(.contactReduce, inSubstep: substep), into: encoder)
                } else {
                    encode(dispatch, parameterSlot: slot, into: encoder)
                }
                encoder.endEncoding()
                commands.commit()
                commands.waitUntilCompleted()
                if let error = commands.error { throw error }
                seconds[dispatch.stage, default: 0] += commands.gpuEndTime - commands.gpuStartTime
            }
        }
        frame += 1
        phase += 1 / scene.framesPerSecond
        return seconds
    }

    /// The detection stages are dispatched in a frame's first substep. With a detection slack they
    /// are dispatched in every substep, and return at once unless the solve asked for a detection.
    private func runs(_ stage: ColoredStage, inSubstep substep: Int) -> Bool {
        substep == 0 || detectionSlack != nil || !stage.detectsContacts
    }

    /// Sizes the dispatches whose work the host cannot know while encoding, from the last frame
    /// that has finished. Every size does all the work; a good one does it fastest.
    ///
    /// - The narrow phase: a threadgroup per pair of the last detection, with a quarter to spare.
    /// - The loops over contacts (the contact update, the reduction, the coloring, the rows): two
    ///   threads per contact of the last substep, in at most 32 threadgroups, which is as many as
    ///   an M5 runs at once; more only queue.
    /// - A sequenced solve: a dispatch for each color the last substep used and four more, each
    ///   with twice the threadgroups that an even share of that substep's contacts would fill, and
    ///   a thread per contact for the unit loads.
    private func chooseDispatchSizes() {
        let words = buffers[.statistics]!.contents().bindMemory(to: UInt32.self, capacity: 16)
        let lastPairs = Int(words[11])
        let wanted = lastPairs == 0 ? 1024 : lastPairs + lastPairs / 4 + 32
        narrowGroups = min(max(wanted, 64), scene.capacity.pairs)
        let contacts = Int(words[5]), colors = Int(words[6])
        if contacts > 0 { updateGroups = min(max(2 * contacts / 256, 1), 32) }
        if colors > 0 { coloringRounds = min(colors + 8, 72) }
        if colors > 0 {
            colorDispatches = (min(colors + 4, sweepSchedule.colors), min(max(2 * contacts / colors / 256, 1), 64), min(max(contacts / 256, 1), 32))
        }
    }

    /// The sweeps of a solve, as the kernels read them (`SweepBits` in Common.metal): the warm
    /// start, the position iterations (contact rows then joint rows, or both together), then the
    /// velocity iterations.
    private var sweeps: [UInt32] {
        let valid: UInt32 = 1, rows: UInt32 = 2, velocity: UInt32 = 4, momentum: UInt32 = sweepSchedule.momentum ? 8 : 0
        let contactPhase: UInt32 = 1 << 4, jointPhase: UInt32 = 2 << 4
        func iteration(_ index: Int) -> UInt32 { UInt32(index) << 8 }
        var list = [valid]
        if sweepSchedule.contactsThenJoints {
            list += (0..<iterations).map { valid | rows | momentum | contactPhase | iteration($0) }
            list += (0..<iterations).map { valid | rows | jointPhase | iteration($0) }
        } else {
            list += (0..<iterations).map { valid | rows | momentum | iteration($0) }
        }
        list += (0..<sweepSchedule.velocityIterations).map { valid | rows | velocity | iteration(iterations + $0) }
        return list
    }

    /// A detection's grouping on a scene of thousands of bodies: one threadgroup groups the
    /// contacts into units, the eight passes of the reduction each run over many, and one
    /// threadgroup gives the contacts kept their rows.
    private func encodeSequencedReduce(parameterSlot slot: Int, into encoder: MTLComputeCommandEncoder) {
        let narrow = dispatches.first { $0.stage == .contactReduce }!, wide = dispatches.first { $0.stage == .contactReduceWide }!
        func run(_ dispatch: Dispatch, part: UInt32, groups: Int) {
            encoder.setComputePipelineState(dispatch.pipeline)
            for binding in dispatch.bindings { encoder.setBuffer(binding.buffer, offset: 0, index: binding.index) }
            encoder.setBuffer(parameters, offset: slot * parameterStride, index: 15)
            var step = (part, UInt32(groups))
            encoder.setBytes(&step, length: MemoryLayout.size(ofValue: step), index: 16)
            encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: dispatch.threads)
        }
        run(narrow, part: 0, groups: 1)
        for pass in 0..<8 { run(wide, part: UInt32(pass), groups: updateGroups) }
        run(narrow, part: 1, groups: 1)
    }

    /// The refresh stage on a scene of thousands of bodies (`RefreshPart` in Common.metal). One
    /// threadgroup does what every substep needs. In a substep that can detect, the candidates
    /// are stored and their touching contacts counted over many threadgroups, one threadgroup
    /// sizes the palette, the coloring rounds follow, three dispatches each, as many as the colors
    /// of the last finished frame and eight more, one threadgroup colors whatever is left, and
    /// the colors go to the candidates.
    private func encodeSequencedRefresh(parameterSlot slot: Int, detects: Bool, into encoder: MTLComputeCommandEncoder) {
        let narrow = dispatches.first { $0.stage == .contactRefresh }!, wide = dispatches.first { $0.stage == .contactRefreshWide }!
        func run(_ dispatch: Dispatch, part: UInt32, groups: Int = 1) {
            encoder.setComputePipelineState(dispatch.pipeline)
            for binding in dispatch.bindings { encoder.setBuffer(binding.buffer, offset: 0, index: binding.index) }
            encoder.setBuffer(parameters, offset: slot * parameterStride, index: 15)
            var step = (part, UInt32(groups))
            encoder.setBytes(&step, length: MemoryLayout.size(ofValue: step), index: 16)
            encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: dispatch.threads)
        }
        let open: UInt32 = 0, palette: UInt32 = 1, finish: UInt32 = 2, store: UInt32 = 3, count: UInt32 = 4, mark: UInt32 = 5
        let firstReset: UInt32 = 6, reset: UInt32 = 7, bid: UInt32 = 8, color: UInt32 = 9
        run(narrow, part: open)
        guard detects else { return }
        run(wide, part: store, groups: updateGroups)
        run(wide, part: count, groups: updateGroups)
        run(narrow, part: palette)
        run(wide, part: mark, groups: updateGroups)
        for round in 0..<coloringRounds {
            run(wide, part: round == 0 ? firstReset : reset, groups: updateGroups)
            run(wide, part: bid, groups: updateGroups)
            run(wide, part: color, groups: updateGroups)
        }
        run(narrow, part: finish)
        run(wide, part: 10, groups: updateGroups)
    }

    /// A substep's prepare on a scene of thousands of bodies: one threadgroup for what comes
    /// before the rows, the rows and then the units' torsion and patch rows over many, and one
    /// threadgroup for what comes after (`PreparePart` in Common.metal).
    private func encodeSequencedPrepare(parameterSlot slot: Int, into encoder: MTLComputeCommandEncoder) {
        let narrow = dispatches.first { $0.stage == .prepare }!, wide = dispatches.first { $0.stage == .prepareWide }!
        func run(_ dispatch: Dispatch, part: UInt32, groups: Int) {
            encoder.setComputePipelineState(dispatch.pipeline)
            for binding in dispatch.bindings { encoder.setBuffer(binding.buffer, offset: 0, index: binding.index) }
            encoder.setBuffer(parameters, offset: slot * parameterStride, index: 15)
            var step = (part, UInt32(groups))
            encoder.setBytes(&step, length: MemoryLayout.size(ofValue: step), index: 16)
            encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: dispatch.threads)
        }
        // The tables cleared are twice the contact capacity.
        run(wide, part: 5, groups: 32)
        run(narrow, part: 0, groups: 1)
        run(wide, part: 1, groups: updateGroups)
        if sweepSchedule.torsion { run(wide, part: 2, groups: colorDispatches.unitGroups) }
        if sweepSchedule.patches { run(wide, part: 3, groups: colorDispatches.unitGroups) }
        run(narrow, part: 4, groups: 1)
    }

    /// A substep's solve on a scene of thousands of bodies: between two sweeps one threadgroup
    /// finishes the first and starts the second, the rows of each exact color of a sweep are a
    /// dispatch over many threadgroups, and so are the loops over bodies and rows that open and
    /// close the solve.
    private func encodeSequencedSolve(parameterSlot slot: Int, into encoder: MTLComputeCommandEncoder) {
        let between = dispatches.first { $0.stage == .solve }!, wide = dispatches.first { $0.stage == .solveWide }!
        let threads = MTLSize(width: 256, height: 1, depth: 1)
        func bind(_ dispatch: Dispatch) {
            encoder.setComputePipelineState(dispatch.pipeline)
            for binding in dispatch.bindings { encoder.setBuffer(binding.buffer, offset: 0, index: binding.index) }
            encoder.setBuffer(parameters, offset: slot * parameterStride, index: 15)
        }
        func run(previous: UInt32, next: UInt32, color: Int = 0, groups: Int = 1) {
            var step = (previous, next, UInt32(colorDispatches.colors), UInt32(truncatingIfNeeded: color), UInt32(groups))
            encoder.setBytes(&step, length: MemoryLayout.size(ofValue: step), index: 16)
            encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: threads)
        }
        // The loops of WideLoop and the parts of SolvePart (Common.metal).
        let bodyGroups = min(max(scene.bodyCount / 128, 1), 64), rowGroups = updateGroups
        let open = 1, joints = 2, close = 3
        let beginBodies = 0xfffffff0, beginSlots = 0xfffffff1, warmClaim = 0xfffffff2, warmStore = 0xfffffff3
        let startPoses = 0xfffffff4, integrate = 0xfffffff5, anchors = 0xfffffff6, motion = 0xfffffff7, unitLoads = 0xffffffff
        bind(between)
        run(previous: 0, next: 0, color: open)
        bind(wide)
        run(previous: 0, next: 0, color: beginBodies, groups: bodyGroups)
        run(previous: 0, next: 0, color: beginSlots, groups: rowGroups)
        var previous: UInt32 = 0
        for sweep in sweeps {
            bind(between)
            run(previous: previous, next: sweep)
            // Joint-phase sweeps have no contact rows.
            if (sweep >> 4) & 3 != 2 {
                bind(wide)
                if sweepSchedule.patches && sweep & 2 != 0 { run(previous: 0, next: sweep, color: unitLoads, groups: colorDispatches.unitGroups) }
                for index in 0..<colorDispatches.colors { run(previous: 0, next: sweep, color: index, groups: colorDispatches.groups) }
            }
            previous = sweep
        }
        bind(between)
        run(previous: previous, next: 0)
        bind(wide)
        run(previous: 0, next: 0, color: warmClaim, groups: rowGroups)
        run(previous: 0, next: 0, color: warmStore, groups: rowGroups)
        if sweepSchedule.patches { run(previous: 0, next: 0, color: startPoses, groups: bodyGroups) }
        run(previous: 0, next: 0, color: integrate, groups: bodyGroups)
        bind(between)
        run(previous: 0, next: 0, color: joints)
        bind(wide)
        if sweepSchedule.patches { run(previous: 0, next: 0, color: anchors, groups: rowGroups) }
        run(previous: 0, next: 0, color: motion, groups: bodyGroups)
        bind(between)
        run(previous: 0, next: 0, color: close)
    }

    private func encode(_ dispatch: Dispatch, parameterSlot slot: Int, into encoder: MTLComputeCommandEncoder) {
        encoder.setComputePipelineState(dispatch.pipeline)
        for binding in dispatch.bindings { encoder.setBuffer(binding.buffer, offset: 0, index: binding.index) }
        encoder.setBuffer(parameters, offset: slot * parameterStride, index: 15)
        var groups = dispatch.groups
        if dispatch.stage == .narrowPhase { groups = MTLSize(width: narrowGroups, height: 1, depth: 1) }
        if dispatch.stage == .contactUpdate {
            // The kernel strides over the candidates by the threads it is dispatched with.
            var count = UInt32(updateGroups)
            encoder.setBytes(&count, length: 4, index: 16)
            groups = MTLSize(width: updateGroups, height: 1, depth: 1)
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
        block.dt = Float(1 / scene.framesPerSecond / Double(substeps))
        block.substep = UInt32(substep)
        block.substeps = UInt32(substeps)
        block.parity = UInt32(substepCount % 2)
        block.iterations = UInt32(iterations)
        block.phase = Float(phase)
        block.frameDt = Float(1 / scene.framesPerSecond)
        block.baumgarte = scene.settings.baumgarte
        block.maxDepenetration = scene.settings.maxDepenetration
        block.gravity = SIMD4(gravity, 0)
        block.warmStartScale = scene.settings.warmStartScale
        block.targetFrames = scene.settings.targetFrames
        block.drivenDofs = playsBakedTargets ? scene.settings.drivenDofs : 0
        block.integralCount = scene.settings.integralCount
        block.regularization = scene.settings.regularization
        block.detectionSlack = detectionSlack ?? 0
        block.narrowGroups = UInt32(narrowGroups)
        if let pick { block.pickLocal = pick.local; block.pickTarget = pick.target }
        (parameters.contents() + slot * parameterStride).storeBytes(of: block, as: StepParameters.self)
    }
}

public enum ColoredSolverError: Error, CustomStringConvertible {
    case device(String)
    case scene(String)

    public var description: String {
        switch self {
        case .device(let what): return "colored solver: \(what)"
        case .scene(let what): return "colored solver: \(what)"
        }
    }
}

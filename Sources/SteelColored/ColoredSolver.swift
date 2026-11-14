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
    var pad2: Float = 0
    /// The grabbed point in its body's frame, with the body index in w.
    var pickLocal = SIMD4<Float>()
    /// Where the grabbed point is pulled to, with 1 in w while a grab is active.
    var pickTarget = SIMD4<Float>()
}

/// Counters the solve leaves for the host after a frame.
public struct ColoredStatistics: Equatable, Sendable {
    public var contacts = 0, colors = 0, peakContacts = 0, peakColors = 0, peakUnits = 0, peakPairs = 0, sleepingNodes = 0, peakDenseRows = 0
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
        /// Threadgroup counts, or nil for a stage that reads them from the GPU.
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
    /// Indirect arguments of the detection stages, which the solve fills each substep.
    private let detectionArguments: MTLBuffer
    private var dispatches: [Dispatch] = []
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
        detectionArguments = try makeBuffer(Self.detectionOrder.count * 16, "detection arguments")
        parameters = try makeBuffer(parameterStride * ColoredScenePacker.Capacity.substeps * (Self.framesInFlight + 1), "step parameters")

        bodyTable = try constant("SF_BODY")
        let shaders = ColoredShaders(constants: scene.constants)
        func size(_ width: Int, _ height: Int = 1) -> MTLSize { MTLSize(width: width, height: height, depth: 1) }
        // Detection stages dispatch indirectly: the solve decides each substep whether they run.
        let plan: [(ColoredStage, [(Int, ColoredBuffer)], MTLSize?, MTLSize)] = [
            (.shapePoses, [(0, .sceneFloats), (2, .poses)], nil, size(64)),
            (.broadPhase, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (4, .counters), (5, .pairs)], nil, size(16, 16)),
            (.narrowPhaseArguments, [(4, .counters), (12, .indirectArguments)], nil, size(1)),
            (.narrowPhase, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (4, .counters), (5, .pairs), (6, .rawContacts)], nil, size(32)),
            (.contactSortBlocks, [(4, .counters), (6, .contacts), (13, .sortScratch), (14, .rawContacts)], nil, size(512)),
            (.contactSortMerge, [(4, .counters), (6, .contacts), (13, .sortScratch), (14, .rawContacts)], nil, size(256)),
            (.contactReduce, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts), (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations)],
             nil, size(try constant("PWG"))),
            (.contactRefresh, [(0, .sceneFloats), (2, .poses), (4, .counters), (6, .contacts), (7, .schedule)], size(1), size(1024)),
            (.prepare, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (6, .contacts), (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations)],
             size(1), size(try constant("PWG"))),
            (.solve, [(0, .sceneFloats), (1, .sceneWords), (2, .poses), (3, .twists), (4, .counters), (7, .schedule), (8, .rows), (9, .warmStart), (10, .articulations), (11, .statistics)],
             size(1), size(256)),
        ]
        for (stage, uses, groups, threads) in plan {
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
            if stage == .solve {
                bindings += [(index: 12, buffer: jointResponse), (index: 6, buffer: motion), (index: 5, buffer: detectionArguments),
                             (index: 13, buffer: buffers[.indirectArguments]!)]
            }
            if stage == .shapePoses || stage == .narrowPhase { bindings.append((index: 3, buffer: motion)) }
            if stage == .contactRefresh { bindings.append((index: 12, buffer: candidates)) }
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
        // Detection runs in the first substep: the published motion starts as the scene's twists,
        // the flag is set and the stages get their full threadgroup counts.
        memset(motion.contents(), 0, motion.length)
        scene.buffers[.twists]?.initial?.withUnsafeBytes { motion.contents().copyMemory(from: $0.baseAddress!, byteCount: min($0.count, scene.bodyCount * 32)) }
        buffers[.counters]!.contents().storeBytes(of: 1, toByteOffset: 12, as: UInt32.self)
        let shapes = Int(scene.constants["NS"] ?? 0), contacts = Int(scene.constants["MAXC"] ?? 0), block = Int(scene.constants["CSB"] ?? 1)
        let groups: [[UInt32]] = [[UInt32((shapes + 63) / 64), 1, 1], [UInt32((shapes + 15) / 16), UInt32((shapes + 15) / 16), 1], [1, 1, 1],
                                  [UInt32(contacts / block), 1, 1], [8, 1, 1], [1, 1, 1]]
        let arguments = detectionArguments.contents().bindMemory(to: UInt32.self, capacity: groups.count * 4)
        for (stage, counts) in groups.enumerated() { for (k, count) in counts.enumerated() { arguments[stage * 4 + k] = count } }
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

    public var statistics: ColoredStatistics {
        let words = buffers[.statistics]!.contents().bindMemory(to: UInt32.self, capacity: 16)
        return ColoredStatistics(contacts: Int(words[5]), colors: Int(words[6]), peakContacts: Int(words[1]), peakColors: Int(words[2]), peakUnits: Int(words[3]),
                                 peakPairs: Int(words[4]), sleepingNodes: Int(words[8]), peakDenseRows: Int(words[7]))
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
        let block = frame % (Self.framesInFlight + 1)
        for substep in 0..<substeps {
            let slot = block * ColoredScenePacker.Capacity.substeps + substep
            writeParameters(slot: slot, substep: substep)
            substepCount += 1
            encoder.pushDebugGroup("substep \(substep + 1) of \(substeps)")
            for dispatch in dispatches { encode(dispatch, parameterSlot: slot, into: encoder) }
            encoder.popDebugGroup()
        }
        encoder.endEncoding()
        commands.addCompletedHandler { [weak self] finished in
            guard let self else { return }
            self.completion.lock()
            self.lastFrameGPUSeconds = finished.gpuEndTime - finished.gpuStartTime
            self.completion.unlock()
            self.keepWarm?.frameFinished()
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
        let block = frame % (Self.framesInFlight + 1)
        for substep in 0..<substeps {
            let slot = block * ColoredScenePacker.Capacity.substeps + substep
            writeParameters(slot: slot, substep: substep)
            substepCount += 1
            for dispatch in dispatches {
                guard let commands = queue.makeCommandBuffer(), let encoder = commands.makeComputeCommandEncoder() else {
                    throw ColoredSolverError.device("no command buffer")
                }
                encode(dispatch, parameterSlot: slot, into: encoder)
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

    /// The stages whose threadgroup counts the solve writes to `detectionArguments`, in its order.
    private static let detectionOrder: [ColoredStage] = [.shapePoses, .broadPhase, .narrowPhaseArguments, .contactSortBlocks, .contactSortMerge, .contactReduce]

    private func encode(_ dispatch: Dispatch, parameterSlot slot: Int, into encoder: MTLComputeCommandEncoder) {
        encoder.setComputePipelineState(dispatch.pipeline)
        for binding in dispatch.bindings { encoder.setBuffer(binding.buffer, offset: 0, index: binding.index) }
        encoder.setBuffer(parameters, offset: slot * parameterStride, index: 15)
        if let groups = dispatch.groups {
            encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: dispatch.threads)
        } else if let index = Self.detectionOrder.firstIndex(of: dispatch.stage) {
            encoder.dispatchThreadgroups(indirectBuffer: detectionArguments, indirectBufferOffset: index * 16, threadsPerThreadgroup: dispatch.threads)
        } else {
            encoder.dispatchThreadgroups(indirectBuffer: buffers[.indirectArguments]!, indirectBufferOffset: 0, threadsPerThreadgroup: dispatch.threads)
        }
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

#if compiler(>=6.2)
import Foundation
import Metal
import simd

/// A constant world-space force or a spring attached to a material probe.
/// Springs target the probe's position in the initial configuration.
public struct SteelReducedPointLoad: Sendable {
    public var point: Int
    public var force: SIMD3<Float>
    public var stiffness: Float
    public var damping: Float

    public init(point: Int, force: SIMD3<Float> = .zero, stiffness: Float = 0, damping: Float = 0) {
        self.point = point
        self.force = force
        self.stiffness = stiffness
        self.damping = damping
    }
}

public struct SteelReducedSnapshot: Sendable {
    public let substeps: UInt32
    public let coordinates: [Float]
    public let translation: SIMD3<Float>
    public let rotation: simd_quatf
    public let points: [SIMD3<Float>]
    /// Three world-space derivative rows per material probe. Columns follow
    /// `coordinates`, then the three local rotation increments and three world
    /// translations when the asset has a free frame.
    public let pointJacobians: [Float]
}

/// Opt-in GPU dynamics of one reduced deformable body. Solver state and
/// material history remain on the device. Call `snapshot()` for explicit readback.
@available(macOS 26.0, iOS 26.0, *)
public final class SteelReducedSolver {
    private struct Parameters {
        var gravityAndTimeStep: SIMD4<Float>
        var dofs, internalDOFs, cubature, points, loads, framed: UInt32
        var regularization, drag: Float
    }

    private struct StepStatus {
        var committedSubsteps: UInt32
        var failure: UInt32
    }

    private struct PointLoad {
        var forceAndStiffness: SIMD4<Float>
        var point: UInt32
        var damping: Float
    }

    private struct Work {
        let buffer: MTLBuffer
        let groups: Int
    }

    private let asset: SteelReducedAsset
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let iterations: Int
    private let hasLoads: Bool
    private let encodeLock = NSLock()
    private var initialized = false
    private let pipelines: [String: MTLComputePipelineState]
    private let model, material, instance, state, scratch, inputs, history, out, points, system: MTLBuffer
    private let pointHistory, stepStatus, parameters, masses, loads, dummy, productBlocks, factor: MTLBuffer
    private let front, placementOnly, materialPoints, observationPoints, values, products, finish: Work

    public let timeStep: Float

    public init(
        asset: SteelReducedAsset,
        device: MTLDevice,
        timeStep: Float,
        iterations: Int = 3,
        gravity: SIMD3<Float> = SIMD3(0, 0, -9.81),
        dampingTime: Float = 0,
        velocityDrag: Float = 0,
        regularization: Float = 1e-6,
        initialCoordinates: [Float]? = nil,
        translation: SIMD3<Float> = .zero,
        rotation: simd_quatf = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
        pointLoads: [SteelReducedPointLoad] = []
    ) throws {
        let p = asset.header.cubature, b = asset.header, n = b.dofs
        guard timeStep.isFinite, (timeStep * timeStep).isNormal, timeStep > 0, (1...64).contains(iterations),
              dampingTime.isFinite, dampingTime >= 0, (dampingTime/timeStep).isFinite,
              velocityDrag.isFinite, velocityDrag >= 0, (velocityDrag*timeStep).isFinite,
              regularization.isFinite, regularization > 0,
              allFinite(gravity), allFinite(translation * 1024),
              rotation.length.isFinite, rotation.length > 0 else {
            throw SteelReducedError.invalidInput("invalid timestep, iteration count, material parameters or pose")
        }
        let q = initialCoordinates ?? [Float](repeating: 0, count: b.internalDOFs)
        guard q.count == b.internalDOFs, q.allSatisfy(\.isFinite) else {
            throw SteelReducedError.invalidInput("expected \(b.internalDOFs) finite initial material coordinates")
        }
        guard pointLoads.count <= Int(UInt32.max), pointLoads.allSatisfy({
            (0..<b.listed).contains($0.point) && allFinite($0.force) && $0.stiffness.isFinite
                && $0.stiffness >= 0 && $0.damping.isFinite && $0.damping >= 0 && ($0.damping/timeStep).isFinite
        }) else { throw SteelReducedError.invalidInput("invalid material point load") }
        guard device.supportsFamily(.metal4), device.supportsFamily(.apple7), let queue = device.makeCommandQueue() else {
            throw SteelReducedError.unavailable("Metal 4 and an Apple GPU are required")
        }

        self.asset = asset
        self.device = device
        self.queue = queue
        self.iterations = iterations
        self.hasLoads = !pointLoads.isEmpty
        self.timeStep = timeStep

        let library = try Self.shaderLibrary(device: device)
        var pipelines = [String: MTLComputePipelineState]()
        for name in ["reducedEvaluateTreeAndMaps", "reducedEvaluateSample", "reducedEvaluatePositions", "reducedAssembleProducts", "reducedFinishAssembly",
                     "reducedInitialize", "reducedBegin", "reducedPointLoads", "reducedFactorAndUpdate", "reducedCommit",
                     "reducedPublishPointPositions"] {
            guard let f = library.makeFunction(name: name) else {
                throw SteelReducedError.unavailable("missing GPU kernel \(name)")
            }
            let pipeline = try device.makeComputePipelineState(function: f)
            guard pipeline.threadExecutionWidth == 32, pipeline.maxTotalThreadsPerThreadgroup >= 256 else {
                throw SteelReducedError.unavailable("unsupported threadgroup dimensions for \(name)")
            }
            pipelines[name] = pipeline
        }
        self.pipelines = pipelines

        func makeBuffer(_ label: String, _ bytes: Int, _ options: MTLResourceOptions = .storageModePrivate) throws -> MTLBuffer {
            guard bytes <= device.maxBufferLength, let buffer = device.makeBuffer(length: max(16, bytes), options: options) else {
                throw SteelReducedError.unavailable("cannot allocate \(bytes) bytes for \(label)")
            }
            buffer.label = "reduced \(label)"
            return buffer
        }
        func upload<T>(_ label: String, _ a: [T]) throws -> MTLBuffer {
            try a.withUnsafeBytes { data in
                let buffer = try makeBuffer(label, data.count, .storageModeShared)
                if let baseAddress = data.baseAddress, !data.isEmpty {
                    buffer.contents().copyMemory(from: baseAddress, byteCount: data.count)
                }
                return buffer
            }
        }
        func work<T>(_ name: String, _ a: [T]) throws -> Work {
            Work(buffer: try upload(name, a), groups: a.count)
        }

        let plan = try ReducedPlan(asset: asset, dampingPerStep: dampingTime / timeStep,
                               loadedPoints: Set(pointLoads.map(\.point)).sorted())
        model = try upload("model", asset.model)
        material = try upload("material", asset.material)
        instance = try upload("instance", plan.instance)
        let R = simd_float3x3(simd_normalize(rotation))
        let high = SIMD3(round(translation.x * 1024), round(translation.y * 1024), round(translation.z * 1024)) / 1024
        let low = translation - high
        var initial = q + [Float](repeating: 0, count: 2 * n - q.count)
        for row in 0..<3 { for col in 0..<3 { initial.append(R[col][row]) } }
        initial += [high.x, high.y, high.z, low.x, low.y, low.z, 0, 0, 0]
        state = try upload("state", initial)
        scratch = try makeBuffer("scratch", plan.scratchWords * 4)
        inputs = try makeBuffer("inertia and load inputs", 7 * p * 4)
        history = try makeBuffer("cubature history", 12 * p * 4)
        out = try makeBuffer("cubature positions and energy", (3 * p + 4) * 4)
        points = try makeBuffer("probe positions and derivatives", b.listed * (3 + 3*n) * 4)
        system = try makeBuffer("reduced Hessian and gradient", (n*n + n) * 4)
        factor = try makeBuffer("large factorization", n > ReducedLimits.onChipCoordinates ? 4*n*n : 0)
        pointHistory = try makeBuffer("probe targets and history", b.listed * 6 * 4)
        stepStatus = try makeBuffer("commit count and failure", MemoryLayout<StepStatus>.stride)
        dummy = try upload("empty evaluator inputs", [UInt32](repeating: 0, count: 16))
        parameters = try upload("step parameters", [Parameters(
            gravityAndTimeStep: SIMD4(gravity.x, gravity.y, gravity.z, timeStep),
            dofs: UInt32(n), internalDOFs: UInt32(b.internalDOFs), cubature: UInt32(p),
            points: UInt32(b.listed), loads: UInt32(pointLoads.count), framed: UInt32(b.framed),
            regularization: regularization, drag: velocityDrag)])
        masses = try upload("quadrature masses", zip(asset.weights, asset.densities).map(*))
        loads = try upload("point loads", pointLoads.map {
            PointLoad(forceAndStiffness: SIMD4($0.force.x, $0.force.y, $0.force.z, $0.stiffness),
                      point: UInt32($0.point), damping: $0.damping)
        })
        front = try work("map and tree work", plan.front)
        placementOnly = try work("tree value work", plan.placementOnly)
        materialPoints = try work("cubature and loaded point work", plan.cubatureAndLoadedPoints)
        observationPoints = try work("probe derivative work", plan.observationPoints)
        values = try work("point value work", plan.values)
        products = try work("split Hessian products", plan.products)
        productBlocks = try upload("Hessian block masks", plan.productBlocks)
        finish = try work("Hessian reduction work", plan.finish)
    }

    static func shaderLibrary(device: MTLDevice) throws -> MTLLibrary {
        let source = try [
            "Reduced/Util.h",
            "Reduced/Deformation.metal",
            "Reduced/Evaluate.metal",
            "Reduced/Assemble.metal",
            "Reduced/Step.metal",
        ].map(SteelShaderResources.sourceFile).joined(separator: "\n")
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        options.mathMode = .safe
        options.mathFloatingPointFunctions = .precise
        options.preprocessorMacros = [
            "REDUCED_ON_CHIP_LIMIT": NSNumber(value: ReducedLimits.onChipCoordinates),
            "REDUCED_PANEL_COLUMNS": NSNumber(value: ReducedLimits.panelColumns),
        ]
        return try SteelShaderResources.library(device: device, source: source, options: options)
    }

    /// Submit one or more substeps to the solver's GPU queue. No CPU waits or readbacks.
    @discardableResult
    public func advance(substeps: Int = 1) throws -> MTLCommandBuffer {
        guard substeps > 0 else { throw SteelReducedError.invalidInput("substeps must be positive") }
        return try submit(substeps: substeps, publication: nil)
    }

    /// Writes the listed material point positions as world-space `SIMD4<Float>`
    /// values in asset order. Zero substeps publishes the current configuration.
    /// A consumer on another queue waits on the supplied event before reading
    /// the buffer and finishes reading before the next write to that range.
    @discardableResult
    public func publishPointPositions(advancing substeps: Int = 0, to destination: MTLBuffer, offset: Int = 0,
                                      signal event: MTLSharedEvent, value: UInt64) throws -> MTLCommandBuffer {
        let stride = MemoryLayout<SIMD4<Float>>.stride
        guard substeps >= 0, asset.pointCount > 0, offset >= 0, offset.isMultiple(of: stride),
              offset <= destination.length, asset.pointCount <= (destination.length - offset) / stride,
              destination.device.registryID == device.registryID else {
            throw SteelReducedError.invalidInput("invalid point position destination or substep count")
        }
        return try submit(substeps: substeps, publication: (destination, offset, event, value))
    }

    private func submit(substeps: Int, publication: (buffer: MTLBuffer, offset: Int, event: MTLSharedEvent, value: UInt64)?)
        throws -> MTLCommandBuffer {
        encodeLock.lock()
        defer { encodeLock.unlock() }

        let command = try beginCommand("Steel reduced dynamics")
        let encoder = try makeEncoder(command)
        let p = asset.cubatureCount, count = asset.coordinateCount
        for _ in 0..<substeps {
            dispatch(encoder, "reducedBegin", [parameters, state, masses, history, inputs, stepStatus],
                     groups: groups(for: max(p, count)))
            for iteration in 0..<iterations {
                evaluateTreeAndMaps(encoder, work: front)
                evaluatePoints(encoder, work: materialPoints, captureStrain: iteration == 0)
                assemble(encoder)
                if hasLoads {
                    dispatch(encoder, "reducedPointLoads", [parameters, loads, points, pointHistory, system, stepStatus],
                             groups: groups(for: count * count + count))
                }
                let columns = count <= ReducedLimits.onChipCoordinates ? count : ReducedLimits.panelColumns + 1
                let bytes = 4 * (count * columns + 2 * count)
                encoder.setThreadgroupMemoryLength((bytes + 15) / 16 * 16, index: 0)
                dispatch(encoder, "reducedFactorAndUpdate", [parameters, system, out, state, stepStatus, factor], groups: 1, threads: 256)
            }
            evaluateValues(encoder)
            dispatch(encoder, "reducedCommit", [parameters, state, out, points, history, pointHistory, stepStatus], groups: 1)
        }
        if let publication {
            if substeps == 0 && initialized { evaluateValues(encoder) }
            encoder.setBuffer(publication.buffer, offset: publication.offset, index: 3)
            dispatch(encoder, "reducedPublishPointPositions", [parameters, points, stepStatus], groups: groups(for: asset.pointCount))
        }
        encoder.endEncoding()
        if let publication {
            command.encodeSignalEvent(publication.event, value: publication.value)
            let event = publication.event
            let value = publication.value
            command.addCompletedHandler { completed in
                // Release a waiting consumer if Metal aborted before the signal.
                if completed.status == .error && event.signaledValue < value { event.signaledValue = value }
            }
        }
        command.commit()
        initialized = true
        return command
    }

    /// Copy the committed state and deformation Jacobians to the host.
    /// This readback waits for earlier work on the solver's queue.
    public func snapshot() throws -> SteelReducedSnapshot {
        encodeLock.lock()
        defer { encodeLock.unlock() }

        let command = try beginCommand("Steel reduced readback")
        let encoder = try makeEncoder(command)
        if observationPoints.groups > 0 {
            evaluateTreeAndMaps(encoder, work: front)
            evaluatePoints(encoder, work: observationPoints)
        }
        encoder.endEncoding()
        let sources = [state, points, stepStatus]
        let copies: [MTLBuffer] = try sources.map { source in
            guard let copy = device.makeBuffer(length: source.length, options: .storageModeShared) else {
                throw SteelReducedError.unavailable("cannot allocate snapshot")
            }
            return copy
        }
        guard let blit = command.makeBlitCommandEncoder() else {
            throw SteelReducedError.unavailable("cannot encode snapshot")
        }
        for (source, copy) in zip(sources, copies) {
            blit.copy(from: source, sourceOffset: 0, to: copy, destinationOffset: 0, size: source.length)
        }
        blit.endEncoding()
        command.commit()
        initialized = true
        command.waitUntilCompleted()
        if let error = command.error { throw error }
        let status = copies[2].contents().load(as: StepStatus.self)
        if status.failure != 0 { throw SteelReducedError.failedSubstep }
        let s = copies[0].contents().assumingMemoryBound(to: Float.self)
        let q = Array(UnsafeBufferPointer(start: s, count: asset.header.internalDOFs))
        let f = s + 2 * asset.coordinateCount
        let R = simd_float3x3(columns: (
            SIMD3(f[0], f[3], f[6]), SIMD3(f[1], f[4], f[7]), SIMD3(f[2], f[5], f[8])))
        let t = SIMD3(f[9] + f[12], f[10] + f[13], f[11] + f[14])
        let pointData = copies[1].contents().assumingMemoryBound(to: Float.self)
        let width = 3 * asset.coordinateCount
        var positions = [SIMD3<Float>]()
        var jacobians = [Float]()
        for i in 0..<asset.pointCount {
            let p = pointData + (3 + width) * i
            positions.append(SIMD3(p[0], p[1], p[2]))
            jacobians.append(contentsOf: UnsafeBufferPointer(start: p + 3, count: width))
        }
        return SteelReducedSnapshot(substeps: status.committedSubsteps, coordinates: q, translation: t, rotation: simd_quatf(R),
                                    points: positions, pointJacobians: jacobians)
    }

    private func beginCommand(_ label: String) throws -> MTLCommandBuffer {
        guard let command = queue.makeCommandBuffer() else {
            throw SteelReducedError.unavailable("cannot make command buffer")
        }
        command.label = label
        if !initialized {
            guard let blit = command.makeBlitCommandEncoder() else {
                throw SteelReducedError.unavailable("cannot initialize GPU storage")
            }
            for buffer in [scratch, stepStatus, history, pointHistory] {
                blit.fill(buffer: buffer, range: 0..<buffer.length, value: 0)
            }
            blit.endEncoding()
            let encoder = try makeEncoder(command)
            evaluateValues(encoder)
            dispatch(encoder, "reducedInitialize", [parameters, out, points, history, pointHistory],
                     groups: groups(for: max(asset.pointCount, asset.cubatureCount)))
            encoder.endEncoding()
        }
        return command
    }

    private func makeEncoder(_ command: MTLCommandBuffer) throws -> MTLComputeCommandEncoder {
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw SteelReducedError.unavailable("cannot encode on the GPU")
        }
        return encoder
    }

    private func groups(for count: Int) -> Int { (count + 127) / 128 }

    private func dispatch(_ encoder: MTLComputeCommandEncoder, _ name: String, _ buffers: [MTLBuffer],
                          groups: Int, threads: Int = 128) {
        for (i, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: i) }
        encoder.setComputePipelineState(pipelines[name]!)
        encoder.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }

    private func bind(_ encoder: MTLComputeCommandEncoder, index: Int, buffer: MTLBuffer) {
        encoder.setBuffer(buffer, offset: 0, index: index)
    }

    private func evaluateTreeAndMaps(_ encoder: MTLComputeCommandEncoder, work: Work) {
        bind(encoder, index: 11, buffer: stepStatus)
        dispatch(encoder, "reducedEvaluateTreeAndMaps", [model, material, instance, state, scratch, work.buffer], groups: work.groups, threads: 32)
    }

    private func evaluatePoints(_ encoder: MTLComputeCommandEncoder, work: Work, captureStrain: Bool = false) {
        bind(encoder, index: 11, buffer: stepStatus)
        var mode: UInt32 = captureStrain ? 16 : 0
        var pairs = UInt32(asset.maxPairs)
        encoder.setBytes(&mode, length: 4, index: 8)
        encoder.setBytes(&pairs, length: 4, index: 10)
        let bytes = 4 * (288 + 100 * asset.maxPairs)
        encoder.setThreadgroupMemoryLength((bytes + 15) / 16 * 16, index: 0)
        bind(encoder, index: 9, buffer: out)
        dispatch(encoder, "reducedEvaluateSample", [model, material, instance, state, scratch, work.buffer, inputs, points],
                 groups: work.groups, threads: 32)
    }

    private func assemble(_ encoder: MTLComputeCommandEncoder) {
        bind(encoder, index: 11, buffer: stepStatus)
        dispatch(encoder, "reducedAssembleProducts", [model, dummy, instance, dummy, scratch, products.buffer, productBlocks],
                 groups: products.groups)
        dispatch(encoder, "reducedFinishAssembly", [model, dummy, instance, dummy, scratch, finish.buffer, system, out],
                 groups: finish.groups, threads: 256)
    }

    private func evaluateValues(_ encoder: MTLComputeCommandEncoder) {
        evaluateTreeAndMaps(encoder, work: placementOnly)
        bind(encoder, index: 7, buffer: points)
        bind(encoder, index: 9, buffer: out)
        bind(encoder, index: 11, buffer: stepStatus)
        dispatch(encoder, "reducedEvaluatePositions", [model, material, instance, state, scratch, values.buffer],
                 groups: values.groups, threads: 32)
    }
}

private func allFinite(_ v: SIMD3<Float>) -> Bool { v.x.isFinite && v.y.isFinite && v.z.isFinite }
#endif

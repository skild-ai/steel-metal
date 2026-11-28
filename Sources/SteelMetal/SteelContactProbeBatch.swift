import Metal
import SteelCore

/// Scratch worlds only. The first B worlds follow the nominal path. Every other
/// block of B replays the identical hard contact history with one signed input.
final class SteelContactProbeBatch {
    let base: Int
    let sources, targets, bodies, perturbations, stationaryLinks, articulationOrder: MTLBuffer
    let nominalArticulations: Int
    let historyTable: [SteelResidentSegmentGPU]
    let historyBuffers: [MTLBuffer]
    let broadcast, publish, difference: MTLComputePipelineState
    let modes: Int
    let widths: SIMD2<Float>
    private var recording: MTLBuffer?
    private var capacity = 0
    private var written = 0

    init(
        solver: SteelMetalSolver, ops: SteelResidentWorldOps, history: [SteelResidentSegment],
        base: Int, feet: [Int], gap: Float, speed: Float
    ) throws {
        let model = solver.model, worlds = model.worldCount
        let n = model.bodyCount / worlds
        guard solver.contactProbePipelines.count == 3 else {
            throw SteelConfigurationError.unsupported(
                "construct the scratch solver with the contact probe library enabled")
        }
        guard base > 0, !feet.isEmpty, feet.count <= 2,
            Set(feet).count == feet.count, feet.allSatisfy({ (0..<n).contains($0) }),
            worlds == base * (1 + feet.count * 8), gap.isFinite, speed.isFinite, gap > 0, speed > 0
        else { throw SteelConfigurationError.unsupported("invalid contact probe widths, supports or lane count") }
        let arts = model.articulationCount / worlds
        guard arts > 0, model.articulationCount == arts * worlds,
            model.dofCount % worlds == 0, model.bodyCount % worlds == 0,
            model.articulationWorld.enumerated().allSatisfy({ $0.offset / arts == Int($0.element) }),
            (0..<arts).filter({ model.articulationDofCount[$0] > 0 }).count == 1,
            model.articulationDofCount.enumerated().allSatisfy({
                $0.element == model.articulationDofCount[$0.offset % arts]
            })
        else {
            throw SteelConfigurationError.unsupported(
                "contact probes require replicated worlds with one moving articulation and optional fixed terrain")
        }
        guard model.closureBodyA.isEmpty, model.jointFrictionLoadCoefficient.allSatisfy({ $0 == 0 }),
            model.dofCount / worlds <= 64, solver.options.speculativeContactGapMax == nil
        else {
            throw SteelConfigurationError.unsupported(
                "contact probes require a tree of at most 64 DOFs without load-dependent joint friction or predictive gap expansion"
            )
        }
        guard model.kinematicRotations.isEmpty,
            feet.allSatisfy({ model.articulationDofCount[Int(model.jointArticulation[$0])] > 0 })
        else { throw SteelConfigurationError.unsupported("support probes require moving links and stationary terrain") }
        self.base = base
        modes = feet.count * 4
        widths = SIMD2(2 * gap, 2 * speed)
        difference = solver.contactProbePipelines[2]
        func buffer<T>(_ elements: [T]) throws -> MTLBuffer {
            let b = elements.withUnsafeBytes { raw in
                solver.device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
            }
            guard let b else { throw SteelConfigurationError.unsupported("contact probe buffer allocation failed") }
            return b
        }
        sources = try buffer((base..<worlds).map { UInt32($0 % base) })
        targets = try buffer((base..<worlds).map(UInt32.init))
        let order = solver.bModel["articulationOrder"]!.contents().assumingMemoryBound(to: UInt32.self)
        let nominal = (0..<model.articulationCount).map { order[$0] }.filter {
            Int(model.articulationWorld[Int($0)]) < base
        }
        nominalArticulations = nominal.count
        articulationOrder = try buffer(nominal)
        stationaryLinks = try buffer(
            (0..<n).map { body -> UInt32 in
                let articulation = Int(model.jointArticulation[body])
                return model.articulationDofCount[articulation] == 0 ? 1 : 0
            })
        var body = [Int32](repeating: -1, count: worlds)
        var inputs = [SIMD4<Float>](repeating: .zero, count: worlds)
        for w in base..<worlds {
            let lane = w / base - 1, channel = lane / 2 % 4
            body[w] = Int32(w * n + feet[lane / 8])
            inputs[w][channel] = (lane.isMultiple(of: 2) ? -1 : 1) * (channel == 0 ? gap : speed)
        }
        bodies = try buffer(body)
        perturbations = try buffer(inputs)
        historyTable = ops.worldToWorld(history)
        historyBuffers = history.map(\.buffer)
        (broadcast, publish) = (solver.contactProbePipelines[0], solver.contactProbePipelines[1])
    }

    /// Each recording owns its output. Subsequent steps can reuse solver scratch
    /// while a caller still holds a view of these columns.
    func record(solver: SteelMetalSolver, substeps: Int, advance: () throws -> Void) throws -> MTLBuffer {
        let n = solver.model.dofCount / solver.model.worldCount
        let elements = base * modes * n
        guard recording == nil, substeps > 0, elements <= Int(UInt32.max),
            substeps <= solver.device.maxBufferLength / 4 / elements,
            let output = solver.device.makeBuffer(length: substeps * elements * 4, options: .storageModeShared)
        else {
            throw SteelConfigurationError.unsupported("invalid contact difference recording size or nested recording")
        }
        recording = output
        written = 0
        capacity = substeps
        defer { recording = nil }
        try advance()
        guard written == capacity else {
            throw SteelConfigurationError.unsupported("incomplete contact difference recording")
        }
        return output
    }

    func capture(_ solver: SteelMetalSolver, _ enc: MTLComputeCommandEncoder) {
        guard let output = recording else { return }
        defer { written += 1 }
        guard written < capacity else { return }
        let n = solver.model.dofCount / solver.model.worldCount
        let count = base * modes * n
        var layout = SIMD3(UInt32(base), UInt32(modes), UInt32(n))
        var denominators = widths
        enc.setBytes(&layout, length: MemoryLayout.size(ofValue: layout), index: 0)
        enc.setBytes(&denominators, length: MemoryLayout.size(ofValue: denominators), index: 1)
        enc.setBuffer(solver.bVOut, offset: 0, index: 2)
        enc.setBuffer(output, offset: written * count * 4, index: 3)
        solver.dispatch(enc, difference, threads: count)
    }

    /// Replicated trees have identical controls, mass and unconstrained motion.
    /// Factors and free velocity are calculated only in the B nominal worlds.
    func shareDynamics(_ solver: SteelMetalSolver, _ encoder: MTLComputeCommandEncoder) {
        let worlds = solver.model.worldCount
        var scratch = [
            solver.bL, solver.bBodyQ, solver.bBodyComWorld, solver.bArtOrigin, solver.bJointS, solver.bQdWork,
            solver.bVHat, solver.bBodySpeed,
        ]
        if let observed = solver.bObservationTime { scratch.append(observed) }
        if solver.hasCentroidalTranslation { scratch.append(solver.bCentroidalBias) }
        for buffer in scratch {
            let stride = buffer.length / 4 / worlds
            var dims = SIMD3(UInt32(base), UInt32(worlds), UInt32(stride))
            encoder.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 0)
            encoder.setBuffer(buffer, offset: 0, index: 1)
            solver.dispatch(encoder, broadcast, threads: (worlds - base) * stride)
        }
    }
}

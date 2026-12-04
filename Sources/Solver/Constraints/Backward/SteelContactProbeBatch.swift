// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Scene

/// Scratch worlds only. The first B worlds follow the nominal path. Every other
/// block of B replays the identical hard contact history with one signed input.
final class SteelContactProbeBatch {
    private struct Input {
        var translation = SIMD4<Float>.zero
        var velocity = SIMD4<Float>.zero
    }
    let base: Int
    let sources, targets, bodies, perturbations, stationaryLinks, articulationOrder: MTLBuffer
    private let sharedDynamics: [(buffer: MTLBuffer, wordsPerWorld: Int)]
    let nominalMassFactor: SteelMetalSolver.MassFactorDispatch?
    let nominalArticulations: Int
    let historyTable: [SteelResidentSegmentGPU]
    let historyBuffers: [MTLBuffer]
    let broadcast, publish: MTLComputePipelineState

    init(
        solver: SteelMetalSolver, ops: SteelResidentWorldOps, history: [SteelResidentSegment],
        base: Int, feet: [Int], gap: Float, speed: Float, directions: [F3]?
    ) throws {
        let model = solver.model, worlds = model.worldCount
        let n = model.bodyCount / worlds
        guard solver.contactProbePipelines.count == 2 else {
            throw SteelConfigurationError.unsupported(
                "construct the scratch solver with the contact probe library enabled")
        }
        guard base > 0, !feet.isEmpty, feet.count <= 2,
            Set(feet).count == feet.count, feet.allSatisfy({ (0..<n).contains($0) }),
            worlds == base * (1 + feet.count * 8), gap.isFinite, speed.isFinite, gap > 0, speed > 0
        else { throw SteelConfigurationError.unsupported("invalid contact probe widths, supports or lane count") }
        let axes = directions ?? Array(repeating: F3(0, 0, 1), count: feet.count)
        guard axes.count == feet.count, axes.allSatisfy({ abs(simd_length_squared($0) - 1) < 1e-5 })
        else { throw SteelConfigurationError.unsupported("contact probe directions must be finite unit vectors") }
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
        // Logical strides of each replicated field. Metal allocations can be
        // padded. The centroidal buffer also has private scratch after its first plane.
        let dofs = model.dofCount / worlds
        var dynamics: [(MTLBuffer, Int)] = [
            (solver.bL, dofs * dofs), (solver.bBodyQ, n * 8), (solver.bBodyComWorld, n * 4),
            (solver.bArtOrigin, arts * 4), (solver.bJointS, dofs * 6), (solver.bQdWork, dofs),
            (solver.bVHat, dofs), (solver.bBodySpeed, n),
        ]
        if let observed = solver.bObservationTime { dynamics.append((observed, 1)) }
        if solver.hasCentroidalTranslation { dynamics.append((solver.bCentroidalBias, arts * 4)) }
        guard dynamics.allSatisfy({ $0.1 <= $0.0.length / MemoryLayout<Float>.stride / worlds }) else {
            throw SteelConfigurationError.unsupported("invalid contact probe dynamics buffer layout")
        }
        sharedDynamics = dynamics
        self.base = base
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
        if var factor = solver.groupedMassFactor {
            // The grouped IDs are in model order. The validated world-major
            // layout puts all nominal IDs first, including in scenes with fixed terrain.
            let ids = solver.bModel["groupedMassFactorArticulations"]!.contents().assumingMemoryBound(to: UInt32.self)
            let ordered = UnsafeBufferPointer(start: ids, count: factor.count)
            factor.count = ordered.prefix { Int($0) < nominal.count }.count
            if nominal.count <= SteelMetalSolver.denseMassBatchLimit, let dense = solver.probeDenseChainFactor {
                factor = .init(pipeline: dense, count: factor.count, sparseWarps: 0)
            }
            nominalMassFactor = factor
        } else {
            nominalMassFactor = nil
        }
        stationaryLinks = try buffer(
            (0..<n).map { body -> UInt32 in
                let articulation = Int(model.jointArticulation[body])
                return model.articulationDofCount[articulation] == 0 ? 1 : 0
            })
        var body = [Int32](repeating: -1, count: worlds)
        var inputs = [Input](repeating: Input(), count: worlds)
        for w in base..<worlds {
            let lane = w / base - 1, channel = lane / 2 % 4
            body[w] = Int32(w * n + feet[lane / 8])
            let sign: Float = lane.isMultiple(of: 2) ? -1 : 1
            if channel == 0 {
                let shift: F3 = axes[lane / 8] * F3(repeating: sign * gap)
                inputs[w].translation = SIMD4(shift.x, shift.y, shift.z, 0)
            } else {
                inputs[w].velocity[channel - 1] = sign * speed
            }
        }
        bodies = try buffer(body)
        perturbations = try buffer(inputs)
        historyTable = ops.worldToWorld(history)
        historyBuffers = history.map(\.buffer)
        (broadcast, publish) = (solver.contactProbePipelines[0], solver.contactProbePipelines[1])
    }

    /// Replicated trees have identical controls, mass and unconstrained motion.
    /// Factors and free velocity are calculated only in the B nominal worlds.
    func shareDynamics(_ solver: SteelMetalSolver, _ encoder: MTLComputeCommandEncoder) {
        let worlds = solver.model.worldCount
        for (buffer, stride) in sharedDynamics {
            var dims = SIMD3(UInt32(base), UInt32(worlds), UInt32(stride))
            encoder.setBytes(&dims, length: MemoryLayout.size(ofValue: dims), index: 0)
            encoder.setBuffer(buffer, offset: 0, index: 1)
            solver.dispatch(encoder, broadcast, threads: (worlds - base) * stride)
        }
    }
}

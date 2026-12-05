// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// Analytic tangent of the production adaptive kinetic integrator. Basis
/// directions share the model and run in parallel. The reusable scratch is
/// independent of how many consecutive steps are held by a public tape.
final class SteelLinkedFlowDifferential {
    private let seedState, seedSchedule, integrate, seedCentroidal, finish, pack: MTLComputePipelineState
    private let predict, packPrediction, packClocks: MTLComputePipelineState
    private let packIntervalInputs, packIntervalState, expandInterval: MTLComputePipelineState
    let warmAcceptance: MTLComputePipelineState
    private let scratch: MTLBuffer
    private let batch, directions: Int
    private let offsets: [Int]
    let intervalSlots: Int
    private let intervalArticulations: MTLBuffer

    static func isUnconstrainedTree(_ m: SteelModel) -> Bool {
        let active = SteelLinkedFlow.eligibility(m)
        let rigid = m.freeRotationFlows
        return (0..<m.jointCount).allSatisfy { j in
            let k = m.jointType[j], art = Int(m.jointArticulation[j])
            return k == SteelJointType.fixed.rawValue || k == SteelJointType.revolute.rawValue
                || k == SteelJointType.prismatic.rawValue || active[art] || rigid[art]
        } && m.bodyShape.allSatisfy { $0 == .none } && m.contactBodyOfShape.isEmpty
            && m.closureBodyA.isEmpty && m.mimicConstraints.isEmpty
            && m.limitLower.allSatisfy { !$0.isFinite } && m.limitUpper.allSatisfy { !$0.isFinite }
            && m.velocityLimit.allSatisfy { !$0.isFinite } && m.jointFriction.allSatisfy { $0 == 0 }
            && m.effortLimit.indices.allSatisfy {
                !m.effortLimit[$0].isFinite || m.targetKe[$0] == 0 && m.targetKd[$0] == 0
            }
    }

    init(solver: SteelMetalSolver, library: MTLLibrary, separateClocks: Bool) throws {
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try SteelShaderResources.backwardPipeline(name, in: library)
        }
        warmAcceptance = try pipeline("steel_accept_warm_start")
        packIntervalInputs = try pipeline("kinetic_pack_interval_inputs")
        packIntervalState = try pipeline("kinetic_pack_interval_state")
        expandInterval = try pipeline("kinetic_expand_interval")
        seedState = try pipeline("kinetic_seed_state")
        seedSchedule = try pipeline("kinetic_seed_schedule")
        pack = try pipeline("kinetic_pack_response")
        packClocks = try pipeline("kinetic_pack_clocks")
        seedCentroidal = try pipeline("kinetic_seed_centroidal")
        finish = try pipeline("kinetic_finish_state")
        let constants = MTLFunctionConstantValues()
        var predicting = false
        constants.setConstantValue(&predicting, type: .bool, index: 0)
        integrate = try solver.device.makeLabeledPipeline(
            library.makeFunction(name: "steel_adaptive_flow", constantValues: constants),
            variant: "tangent", maxTotalThreadsPerThreadgroup: 32)
        predicting = true
        constants.setConstantValue(&predicting, type: .bool, index: 0)
        predict = try solver.device.makeLabeledPipeline(
            library.makeFunction(name: "steel_adaptive_flow", constantValues: constants),
            variant: "predict-tangent", maxTotalThreadsPerThreadgroup: 32)
        packPrediction = try pipeline("kinetic_pack_prediction")
        let m = solver.model
        let v = m.dofCount * 8, q = m.coordCount * 8, arts = m.articulationCount
        let artsPerWorld = arts / m.worldCount
        let active = SteelLinkedFlow.eligibility(m)
        let slots = (0..<artsPerWorld).filter { a in (0..<m.worldCount).contains { active[$0 * artsPerWorld + a] } }
        let local = slots.map(UInt32.init)
        guard !local.isEmpty,
            let ids = local.withUnsafeBytes({ solver.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count,
                                                                        options: .storageModeShared) })
        else { throw SteelMetalRunError.scratchAllocationFailed(name: "kinetic interval indices", bytes: local.count * 4) }
        intervalSlots = local.count
        intervalArticulations = ids
        let floating = m.jointType.contains(SteelJointType.free.rawValue)
        directions = separateClocks ? 5 : (floating ? 3 : 2)
        // Every seed owns the same fields. Only floating trees use the spatial
        // momentum workspace. Tiling bounds temporary memory across replicas.
        let sizes = [
            q, q, v, v, v, v, q, v, v, arts * 8, arts * 4,
            floating ? m.bodyCount * 32 : 0, floating ? 6 * v : 0, floating ? arts * 64 : 0,
        ]
        let perSeed = sizes.reduce(0, +)
        batch = min(m.dofCount / m.worldCount, max(1, (4 * 1024 * 1024) / (directions * perSeed)))
        let capacity = batch * directions
        offsets = sizes.reduce(into: [0]) { $0.append($0.last! + $1 * capacity) }
        let bytes = offsets.last!
        guard bytes <= solver.device.maxBufferLength,
            let buffer = solver.device.makeBuffer(length: bytes, options: .storageModePrivate)
        else { throw SteelMetalRunError.scratchAllocationFailed(name: "linked flow tangent", bytes: bytes) }
        scratch = buffer
    }

    func makeColumns(for solver: SteelMetalSolver) throws -> MTLBuffer {
        let total = solver.model.dofCount, n = total / solver.model.worldCount
        guard total <= min(Int(UInt32.max), solver.device.maxBufferLength / 16) / 2 / n,
            let buffer = solver.device.makeBuffer(length: total * n * 32, options: .storageModeShared)
        else { throw SteelConfigurationError.unsupported("linked flow response exceeds Metal buffer capacity") }
        return buffer
    }

    /// Columns are indexed by global output DOF and articulation-local input.
    struct Prediction {
        let width: Int
        let columns, values: MTLBuffer
    }

    func prediction(
        _ solver: SteelMetalSolver, flow: SteelLinkedFlow, encoder: MTLComputeCommandEncoder,
        params: SteelMetalSolver.Params, velocity: MTLBuffer
    ) throws -> Prediction {
        let total = solver.model.dofCount, width = flow.responseWidth
        guard total <= min(Int(UInt32.max), solver.device.maxBufferLength / 8) / width,
            let columns = solver.device.makeBuffer(length: total * width * 8, options: .storageModeShared),
            let values = solver.device.makeBuffer(length: total * 4, options: .storageModeShared)
        else { throw SteelConfigurationError.unsupported("kinetic predictor response exceeds device capacity") }
        encode(solver, flow: flow, encoder: encoder, params: params, columns: columns, predictionVelocity: velocity)
        var size = UInt32(total)
        encoder.setBuffer(flow.stageVelocity, offset: 0, index: 0)
        encoder.setBuffer(values, offset: 0, index: 1)
        encoder.setBytes(&size, length: 4, index: 2)
        solver.dispatch(encoder, solver.copyDofs, threads: total)
        return Prediction(width: width, columns: columns, values: values)
    }

    /// Each articulation carries one proposed interval across physics steps.
    /// The proposal affects only its own tree. Capture that sparse column and
    /// row alongside the visible state, including the derivative of the
    /// outgoing proposal with respect to the entering one.
    struct Interval {
        let inputs, state, carry: MTLBuffer
        init(_ solver: SteelMetalSolver, families: Int) throws {
            func buffer(_ words: Int) throws -> MTLBuffer {
                guard words <= min(Int(UInt32.max), solver.device.maxBufferLength / 4),
                    let b = solver.device.makeBuffer(length: 4 * words, options: .storageModePrivate)
                else { throw SteelConfigurationError.unsupported("kinetic interval response exceeds device capacity") }
                return b
            }
            inputs = try buffer(families * solver.model.dofCount)
            state = try buffer(2 * solver.model.dofCount)
            carry = try buffer(solver.model.articulationCount)
        }
    }

    func captureDense(
        _ solver: SteelMetalSolver, flow: SteelLinkedFlow, encoder: MTLComputeCommandEncoder,
        params: SteelMetalSolver.Params, columns: MTLBuffer, interval: Interval, history: SteelStepHistory
    ) {
        encode(solver, flow: flow, encoder: encoder, params: params, columns: columns, interval: interval)
        var p = params, layout = SIMD2(UInt32(directions), UInt32(history.slots))
        encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        encoder.setBytes(&layout, length: 8, index: 1)
        for (i, b) in [solver.bModel["dofArticulation"]!, interval.inputs, interval.state, interval.carry,
                       history.local, history.transport, intervalArticulations].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i + 2)
        }
        let worlds = solver.model.worldCount
        solver.dispatch(encoder, expandInterval, threads: history.slots * (2 * solver.model.dofCount + worlds * history.slots))
    }

    func makeInterval(for solver: SteelMetalSolver) throws -> Interval {
        try Interval(solver, families: directions)
    }

    /// A local block maps pose, incoming speed, force kick, solved position
    /// speed and solved terminal speed to the published pose and speed.
    struct ClockResponse {
        let width: Int
        let columns: MTLBuffer
        let interval: Interval
    }

    func clocks(
        _ solver: SteelMetalSolver, flow: SteelLinkedFlow, encoder: MTLComputeCommandEncoder,
        params: SteelMetalSolver.Params
    ) throws -> ClockResponse {
        let n = solver.model.dofCount, width = Int(solver.model.articulationDofCount.max()!)
        guard directions == 5, n <= min(Int(UInt32.max), solver.device.maxBufferLength / 8) / 5 / width,
            let b = solver.device.makeBuffer(length: n * width * 5 * 8, options: .storageModeShared)
        else { throw SteelConfigurationError.unsupported("kinetic clock response exceeds Metal buffer capacity") }
        let interval = try makeInterval(for: solver)
        encode(solver, flow: flow, encoder: encoder, params: params, columns: b, interval: interval)
        return ClockResponse(width: width, columns: b, interval: interval)
    }

    func encode(
        _ solver: SteelMetalSolver, flow: SteelLinkedFlow, encoder: MTLComputeCommandEncoder,
        params: SteelMetalSolver.Params, columns: MTLBuffer, predictionVelocity: MTLBuffer? = nil, interval: Interval? = nil
    ) {
        let m = solver.model, n = m.dofCount / m.worldCount, arts = m.articulationCount
        func field(_ i: Int, _ slot: Int) {
            encoder.setBuffer(scratch, offset: offsets[i] < scratch.length ? offsets[i] : 0, index: slot)
        }
        var p = params, tolerance: Float = 5e-4
        var topology = SIMD2(UInt32(flow.activeCount), UInt32(m.coordCount))
        func paramsAt(_ slot: Int) {
            encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: slot)
        }
        func model(_ names: [String], at slot: Int) {
            for (i, key) in names.enumerated() { encoder.setBuffer(solver.bModel[key]!, offset: 0, index: slot + i) }
        }
        let predicting = predictionVelocity != nil
        let split = !predicting && directions == 5
        let width = predicting ? flow.responseWidth : split ? Int(m.articulationDofCount.max()!) : n
        let families = predicting ? 2 : directions
        if predicting { p.velocityPass = 3 }
        let tiles = (width + batch - 1) / batch
        for tile in 0..<(tiles + (interval == nil ? 0 : 1)) {
            let intervalSeed = tile == tiles
            let start = min(tile * batch, width)
            let count = intervalSeed ? 1 : min(width - start, batch)
            let seeds = intervalSeed ? 1 : families * count
            var layout = SIMD4(UInt32(m.coordCount), UInt32(width), UInt32(start), UInt32(families))
            encoder.setBytes(&layout, length: 16, index: 0)
            paramsAt(1)
            model(["topo"], at: 2)
            for (i, b) in [solver.bQ, solver.bQd, predictionVelocity ?? solver.bVOut].enumerated() {
                encoder.setBuffer(b, offset: 0, index: 3 + i)
            }
            for i in 0..<6 { field(i, 6 + i) }
            field(8, 12)
            var localBasis = UInt32(predicting || split ? 1 : 0)
            encoder.setBytes(&localBasis, length: 4, index: 13)
            model(["jointArticulation"], at: 14)
            field(7, 15)
            encoder.setBuffer(solver.bVSnap, offset: 0, index: 16)
            encoder.setBuffer(solver.bVHat, offset: 0, index: 17)
            solver.dispatch(encoder, seedState, threads: seeds * m.jointCount)
            var artCount = UInt32(arts)
            encoder.setBytes(&artCount, length: 4, index: 0)
            encoder.setBuffer(flow.suggested, offset: 0, index: 1)
            encoder.setBuffer(flow.failed, offset: 0, index: 2)
            field(9, 3)
            field(10, 4)
            var intervalTangent: Float = intervalSeed ? 1 : 0
            encoder.setBytes(&intervalTangent, length: 4, index: 5)
            solver.dispatch(encoder, seedSchedule, threads: seeds * arts)
            if !predicting && (directions == 3 || split && solver.hasCentroidalTranslation) {
                paramsAt(0)
                encoder.setBytes(&topology, length: 8, index: 1)
                model(["topo"], at: 2)
                model(["jointXp", "jointXc", "jointAxis", "bodyCom", "bodyMass"], at: 4)
                field(0, 9)
                field(11, 10)
                field(12, 11)
                encoder.setBuffer(solver.bBodyComWorld, offset: 0, index: 12)
                encoder.setBuffer(solver.bJointS, offset: 0, index: 13)
                for (i, slot) in [(2, 14), (8, 15), (4, 16), (3, 17), (13, 18)] { field(i, slot) }
                encoder.setBuffer(solver.bCentroidalBias, offset: 0, index: 19)
                solver.dispatch(encoder, seedCentroidal, threads: seeds * arts)
            }
            paramsAt(0)
            model(
                ["topo", "dofParams", "jointXp", "jointXc", "jointAxis", "bodyMass", "bodyInertia", "bodyCom"], at: 1)
            for (i, slot) in [
                (2, 9), (1, 10), (3, 11), (5, 12), (6, 13), (7, 14), (10, 15), (9, 16), (0, 18), (4, 19), (8, 21),
            ] {
                field(i, slot)
            }
            encoder.setBytes(&tolerance, length: 4, index: 17)
            encoder.setBuffer(flow.activeArticulations, offset: 0, index: 20)
            encoder.setBuffer(solver.bRowCount, offset: 0, index: 22)
            encoder.setBuffer(solver.bRowBlockMeta, offset: 0, index: 23)
            for i in 0..<3 { field(11 + i, 24 + i) }
            encoder.setBytes(&topology, length: 8, index: 27)
            encoder.setBuffer(solver.bRowType, offset: 0, index: 28)
            solver.dispatch(
                encoder, predicting ? predict : integrate, threads: seeds * flow.activeCount, threadgroup: 32)
            if predicting {
                encoder.setBytes(&layout, length: 16, index: 0)
                paramsAt(1)
                field(7, 2)
                encoder.setBuffer(columns, offset: 0, index: 3)
                solver.dispatch(encoder, packPrediction, threads: count * m.dofCount)
                continue
            }
            paramsAt(0)
            encoder.setBytes(&topology, length: 8, index: 1)
            model(["topo", "jointXp", "jointXc", "jointAxis", "bodyCom", "bodyMass"], at: 2)
            for (i, slot) in [(0, 8), (1, 9), (4, 10), (5, 11), (13, 12)] { field(i, slot) }
            encoder.setBuffer(solver.bArtAsleep, offset: 0, index: 13)
            model(["bodyInertia", "dofParams"], at: 14)
            solver.dispatch(encoder, finish, threads: seeds * arts)
            if let interval {
                paramsAt(0)
                if intervalSeed {
                    model(["topo"], at: 1)
                    field(1, 2)
                    field(5, 3)
                    field(9, 4)
                    encoder.setBuffer(interval.state, offset: 0, index: 5)
                    encoder.setBuffer(interval.carry, offset: 0, index: 6)
                    solver.dispatch(encoder, packIntervalState, threads: max(arts, m.jointCount))
                    continue
                }
                encoder.setBytes(&layout, length: 16, index: 1)
                model(["topo", "dofArticulation"], at: 2)
                field(9, 4)
                encoder.setBuffer(interval.inputs, offset: 0, index: 5)
                var tileCount = UInt32(count)
                encoder.setBytes(&tileCount, length: 4, index: 6)
                solver.dispatch(encoder, packIntervalInputs, threads: m.dofCount)
            }
            encoder.setBytes(&layout, length: 16, index: 0)
            paramsAt(1)
            model(["topo"], at: 2)
            field(1, 3)
            field(5, 4)
            encoder.setBuffer(columns, offset: 0, index: 5)
            solver.dispatch(encoder, split ? packClocks : pack, threads: count * m.jointCount)
        }
    }
}

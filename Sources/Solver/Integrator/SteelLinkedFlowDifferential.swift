// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// Analytic tangent of the production adaptive kinetic integrator. Basis
/// directions share the model and run in parallel. The reusable scratch is
/// independent of how many consecutive steps are held by a public tape.
final class SteelLinkedFlowDifferential {
    private let seedState, seedSchedule, integrate, seedCentroidal, finish, pack: MTLComputePipelineState
    private let scratch: MTLBuffer
    private let batch, directions: Int
    private let offsets: [Int]

    static func isUnconstrainedTree(_ m: SteelModel) -> Bool {
        let active = SteelLinkedFlow.eligibility(m)
        return (0..<m.jointCount).allSatisfy { j in
            let k = m.jointType[j]
            return k == SteelJointType.fixed.rawValue || k == SteelJointType.revolute.rawValue
                || k == SteelJointType.prismatic.rawValue || active[Int(m.jointArticulation[j])]
        } && m.bodyShape.allSatisfy { $0 == .none } && m.contactBodyOfShape.isEmpty
            && m.closureBodyA.isEmpty && m.mimicConstraints.isEmpty
            && m.limitLower.allSatisfy { !$0.isFinite } && m.limitUpper.allSatisfy { !$0.isFinite }
            && m.velocityLimit.allSatisfy { !$0.isFinite } && m.jointFriction.allSatisfy { $0 == 0 }
            && m.effortLimit.indices.allSatisfy {
                !m.effortLimit[$0].isFinite || m.targetKe[$0] == 0 && m.targetKd[$0] == 0
            }
    }

    init(solver: SteelMetalSolver, library: MTLLibrary) throws {
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try SteelShaderResources.backwardPipeline(name, in: library)
        }
        seedState = try pipeline("kinetic_seed_state")
        seedSchedule = try pipeline("kinetic_seed_schedule")
        pack = try pipeline("kinetic_pack_response")
        seedCentroidal = try pipeline("kinetic_seed_centroidal")
        finish = try pipeline("kinetic_finish_state")
        let constants = MTLFunctionConstantValues()
        var predicting = false
        constants.setConstantValue(&predicting, type: .bool, index: 0)
        integrate = try solver.device.makeLabeledPipeline(
            library.makeFunction(name: "steel_adaptive_flow", constantValues: constants),
            variant: "tangent", maxTotalThreadsPerThreadgroup: 32)
        let m = solver.model
        let v = m.dofCount * 8, q = m.coordCount * 8, arts = m.articulationCount
        let floating = m.jointType.contains(SteelJointType.free.rawValue)
        directions = floating ? 3 : 2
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

    func encode(
        _ solver: SteelMetalSolver, flow: SteelLinkedFlow, encoder: MTLComputeCommandEncoder,
        params: SteelMetalSolver.Params, columns: MTLBuffer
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
        for start in stride(from: 0, to: n, by: batch) {
            let count = min(n - start, batch), seeds = directions * count
            var layout = SIMD4(UInt32(m.coordCount), UInt32(n), UInt32(start), UInt32(directions))
            encoder.setBytes(&layout, length: 16, index: 0)
            paramsAt(1)
            model(["topo"], at: 2)
            for (i, b) in [solver.bQ, solver.bQd, solver.bVOut].enumerated() {
                encoder.setBuffer(b, offset: 0, index: 3 + i)
            }
            for i in 0..<6 { field(i, 6 + i) }
            field(8, 12)
            solver.dispatch(encoder, seedState, threads: seeds * m.jointCount)
            var artCount = UInt32(arts)
            encoder.setBytes(&artCount, length: 4, index: 0)
            encoder.setBuffer(flow.suggested, offset: 0, index: 1)
            encoder.setBuffer(flow.failed, offset: 0, index: 2)
            field(9, 3)
            field(10, 4)
            solver.dispatch(encoder, seedSchedule, threads: seeds * arts)
            if directions == 3 {
                paramsAt(0)
                encoder.setBytes(&topology, length: 8, index: 1)
                model(["topo"], at: 2)
                encoder.setBuffer(flow.activeArticulations, offset: 0, index: 3)
                model(["jointXp", "jointXc", "jointAxis", "bodyCom", "bodyMass"], at: 4)
                field(0, 9)
                field(11, 10)
                field(12, 11)
                encoder.setBuffer(solver.bBodyComWorld, offset: 0, index: 12)
                encoder.setBuffer(solver.bJointS, offset: 0, index: 13)
                solver.dispatch(encoder, seedCentroidal, threads: seeds * flow.activeCount)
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
            solver.dispatch(encoder, integrate, threads: seeds * flow.activeCount, threadgroup: 32)
            paramsAt(0)
            encoder.setBytes(&topology, length: 8, index: 1)
            model(["topo", "jointXp", "jointXc", "jointAxis", "bodyCom", "bodyMass"], at: 2)
            for (i, slot) in [(0, 8), (1, 9), (4, 10), (5, 11), (13, 12)] { field(i, slot) }
            encoder.setBuffer(solver.bArtAsleep, offset: 0, index: 13)
            solver.dispatch(encoder, finish, threads: seeds * arts)
            encoder.setBytes(&layout, length: 16, index: 0)
            paramsAt(1)
            model(["topo"], at: 2)
            field(1, 3)
            field(5, 4)
            encoder.setBuffer(columns, offset: 0, index: 5)
            solver.dispatch(encoder, pack, threads: count * m.jointCount)
        }
    }
}

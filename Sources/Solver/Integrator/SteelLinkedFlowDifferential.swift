// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// Analytic tangent of the production adaptive kinetic integrator. Basis
/// directions share the model and run in parallel. The reusable scratch is
/// independent of how many consecutive steps are held by a public tape.
final class SteelLinkedFlowDifferential {
    private let seedState, seedSchedule, integrate, pack: MTLComputePipelineState
    private let scratch: MTLBuffer
    private let batch: Int

    // In a free scalar tree, q1 = q0 + h * positionVelocity and the two entering
    // velocities are the same force kick. With contact their cotangents must
    // pass through different solves; a floating base also has centroidal outputs.
    static func isUnconstrainedScalarTree(_ m: SteelModel) -> Bool {
        m.jointType.allSatisfy {
            $0 == SteelJointType.fixed.rawValue || $0 == SteelJointType.revolute.rawValue || $0 == SteelJointType.prismatic.rawValue
        } && m.bodyShape.allSatisfy { $0 == .none } && m.contactBodyOfShape.isEmpty
            && m.closureBodyA.isEmpty && m.mimicConstraints.isEmpty
            && m.limitLower.allSatisfy { !$0.isFinite } && m.limitUpper.allSatisfy { !$0.isFinite }
            && m.velocityLimit.allSatisfy { !$0.isFinite } && m.jointFriction.allSatisfy { $0 == 0 }
            && m.effortLimit.indices.allSatisfy { !m.effortLimit[$0].isFinite || m.targetKe[$0] == 0 && m.targetKd[$0] == 0 }
    }

    init(solver: SteelMetalSolver, library: MTLLibrary) throws {
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try SteelShaderResources.backwardPipeline(name, in: library)
        }
        seedState = try pipeline("kinetic_seed_state")
        seedSchedule = try pipeline("kinetic_seed_schedule")
        pack = try pipeline("kinetic_pack_response")
        let constants = MTLFunctionConstantValues()
        var predicting = false
        constants.setConstantValue(&predicting, type: .bool, index: 0)
        integrate = try solver.device.makeLabeledPipeline(
            library.makeFunction(name: "steel_adaptive_flow", constantValues: constants),
            variant: "tangent", maxTotalThreadsPerThreadgroup: 32)
        let total = solver.model.dofCount, arts = solver.model.articulationCount
        // Eight value/tangent state arrays, proposed intervals and failure flags.
        let stride = total * 8 * 8 + arts * 12
        batch = min(total / solver.model.worldCount, max(1, (4 * 1024 * 1024) / (2 * stride)))
        let bytes = 2 * batch * stride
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

    func encode(_ solver: SteelMetalSolver, flow: SteelLinkedFlow, encoder: MTLComputeCommandEncoder,
                params: SteelMetalSolver.Params, columns: MTLBuffer) {
        let m = solver.model, total = m.dofCount, n = total / m.worldCount, arts = m.articulationCount
        let pitch = 2 * batch * total * 8
        let schedule = 8 * pitch, failed = schedule + 2 * batch * arts * 8
        func field(_ i: Int, _ slot: Int) { encoder.setBuffer(scratch, offset: i * pitch, index: slot) }
        for start in stride(from: 0, to: n, by: batch) {
            let count = min(n - start, batch), seeds = 2 * count
            var layout = SIMD4(UInt32(total), UInt32(n), UInt32(start), 0)
            encoder.setBytes(&layout, length: 16, index: 0)
            for (i, b) in [solver.bQ, solver.bQd, solver.bVOut].enumerated() { encoder.setBuffer(b, offset: 0, index: i+1) }
            for i in 0..<6 { field(i, i+4) }
            solver.dispatch(encoder, seedState, threads: seeds * total)
            var artCount = UInt32(arts)
            encoder.setBytes(&artCount, length: 4, index: 0)
            encoder.setBuffer(flow.suggested, offset: 0, index: 1)
            encoder.setBuffer(flow.failed, offset: 0, index: 2)
            encoder.setBuffer(scratch, offset: schedule, index: 3)
            encoder.setBuffer(scratch, offset: failed, index: 4)
            solver.dispatch(encoder, seedSchedule, threads: seeds * arts)
            var p = params, tolerance: Float = 5e-4
            encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
            for (i, key) in ["topo", "dofParams", "jointXp", "jointXc", "jointAxis", "bodyMass", "bodyInertia", "bodyCom"].enumerated() {
                encoder.setBuffer(solver.bModel[key]!, offset: 0, index: i+1)
            }
            // q0, q-work, incoming, kicked, position, terminal, stage-q, stage-v.
            for (i, slot) in [(2,9),(1,10),(3,11),(5,12),(6,13),(7,14),(0,18),(4,19),(3,21)] { field(i,slot) }
            encoder.setBuffer(scratch, offset: failed, index: 15)
            encoder.setBuffer(scratch, offset: schedule, index: 16)
            encoder.setBytes(&tolerance, length: 4, index: 17)
            encoder.setBuffer(flow.activeArticulations, offset: 0, index: 20)
            encoder.setBuffer(solver.bRowCount, offset: 0, index: 22)
            encoder.setBuffer(solver.bRowBlockMeta, offset: 0, index: 23)
            // Only free roots access centroidal state.
            for i in 24...26 { encoder.setBuffer(scratch, offset: 0, index: i) }
            var topology = SIMD2(UInt32(flow.activeCount), UInt32(m.coordCount))
            encoder.setBytes(&topology, length: 8, index: 27)
            encoder.setBuffer(solver.bRowType, offset: 0, index: 28)
            solver.dispatch(encoder, integrate, threads: seeds * flow.activeCount, threadgroup: 32)
            encoder.setBytes(&layout, length: 16, index: 0)
            field(4,1)
            field(5,2)
            encoder.setBuffer(columns, offset: 0, index: 3)
            solver.dispatch(encoder, pack, threads: total * count)
        }
    }
}

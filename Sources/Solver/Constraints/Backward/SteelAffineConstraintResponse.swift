// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// Jacobians of the two solved velocities for constant-mass, affine bilateral
/// systems. The response is produced from the executed iterations, so shared
/// coordinates, rank deficiency, regularization and restarts follow forward.
final class SteelAffineConstraintResponse {
    let columns: MTLBuffer
    private let seedWorlds, seedRows, seedVelocity, pack: MTLComputePipelineState

    static func applies(to solver: SteelMetalSolver) -> Bool {
        let m = solver.model
        return solver.articulatedContactResponse == .immediate
            && (!m.closureBodyA.isEmpty || !m.mimicConstraints.isEmpty)
            && m.jointType.allSatisfy { $0 == SteelJointType.fixed.rawValue || $0 == SteelJointType.prismatic.rawValue }
            && !solver.options.sleepEnabled
    }

    init(solver: SteelMetalSolver) throws {
        try solver.enableSweepPipelines()
        guard let library = solver.sweepLibrary else { throw SteelMetalRunError.commandBufferUnavailable }
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try SteelShaderResources.backwardPipeline(name, in: library)
        }
        seedWorlds = try pipeline("steel_sweep_seed_worlds")
        seedRows = try pipeline("steel_sweep_seed_rows")
        seedVelocity = try pipeline("steel_sweep_seed_velocity")
        pack = try pipeline("steel_sweep_response_columns")
        let total = solver.model.dofCount, n = total / solver.model.worldCount
        let limit = min(Int(UInt32.max), solver.device.maxBufferLength / 16)
        guard total <= limit / 2 / n,
              let buffer = solver.device.makeBuffer(length: 2 * n * total * 16, options: .storageModeShared)
        else { throw SteelConfigurationError.unsupported("bilateral response exceeds Metal buffer capacity") }
        columns = buffer
    }

    func capture(_ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, sweeps: SteelConstraintSweepTape) throws {
        guard let first = sweeps.passes.first else { throw SteelConfigurationError.unsupported("missing constraint sweeps") }
        let worlds = first.worlds, rows = first.rows, total = solver.model.dofCount, n = total / worlds
        let capacity = worlds * rows
        // Bound temporary storage independently of the number of differentiated coordinates.
        let bytesPerSeed = 4 * (worlds + 2 * total + 8 * capacity)
        let batch = min(2 * n, max(1, (4 * 1024 * 1024) / bytesPerSeed))
        func buffer(_ words: Int) throws -> MTLBuffer {
            let bytes = words * batch * 4
            guard bytes <= solver.device.maxBufferLength, let b = solver.device.makeBuffer(length: bytes, options: .storageModePrivate)
            else { throw SteelMetalRunError.scratchAllocationFailed(name: "constraint response", bytes: bytes) }
            return b
        }
        let velocity = try buffer(total), incoming = try buffer(total), impulses = try buffer(capacity)
        let targets = try buffer(4 * capacity), rhs = try buffer(capacity), status = try buffer(worlds)
        for offset in stride(from: 0, to: 2 * n, by: batch) {
            let seeds = min(batch, 2 * n - offset)
            var p = SIMD4(UInt32(worlds), UInt32(n), UInt32(rows), UInt32(offset))
            func bind(_ buffers: [MTLBuffer]) {
                encoder.setBytes(&p, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 0)
                for (i, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: i + 1) }
            }
            func velocitySeed(position: Bool) {
                var flag = UInt32(position ? 1 : 0)
                bind([velocity])
                encoder.setBytes(&flag, length: 4, index: 2)
                solver.dispatch(encoder, seedVelocity, threads: total * seeds)
            }
            bind([first.inputs[1], first.inputs[5], status])
            solver.dispatch(encoder, seedWorlds, threads: worlds * seeds)
            encoder.setBuffer(impulses, offset: 0, index: 0)
            encoder.setBuffer(targets, offset: 0, index: 1)
            solver.dispatch(encoder, seedRows, threads: capacity * seeds)
            velocitySeed(position: false)
            for pass in sweeps.passes.reversed() {
                if pass === first { velocitySeed(position: true) }
                try pass.encodePullback(solver: solver, encoder: encoder, velocity: velocity, impulse: impulses,
                                        rhs: rhs, status: status, incoming: incoming, seeds: seeds)
                try pass.encodeTargetPullback(solver: solver, encoder: encoder, rhs: rhs, rowInputs: targets, seeds: seeds)
            }
            bind([first.inputs[1], first.inputs[0], solver.bRowJ, targets, velocity, status, columns])
            solver.dispatch(encoder, pack, threads: total * seeds)
        }
    }
}

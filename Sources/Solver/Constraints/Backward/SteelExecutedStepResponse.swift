// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal

/// The native consumer transposes one output seed directly. An external graph
/// can borrow reusable response columns, materialized only on first export.
final class SteelExecutedStepResponse {
    private let seed, gather: MTLComputePipelineState
    private var exported: MTLBuffer?
    private var lastStatus: MTLBuffer?

    init(_ solver: SteelMetalSolver) throws {
        try solver.enableConstraintPullback()
        guard let lib = solver.constraintPullbackLibrary else { throw SteelMetalRunError.commandBufferUnavailable }
        seed = try SteelShaderResources.backwardPipeline("steel_endpoint_seed", in: lib)
        gather = try SteelShaderResources.backwardPipeline("steel_endpoint_gather", in: lib)
    }

    func invalidateColumns() {
        exported = nil
    }

    func reset() {
        invalidateColumns()
        lastStatus = nil
    }

    private func buffer(_ solver: SteelMetalSolver, words: Int) throws -> MTLBuffer {
        guard words <= min(Int(UInt32.max), solver.device.maxBufferLength / 4),
            let b = solver.device.makeBuffer(length: 4 * words, options: .storageModeShared)
        else { throw SteelMetalRunError.scratchAllocationFailed(name: "step pullback", bytes: 4 * words) }
        return b
    }

    @discardableResult
    func encode(
        _ solver: SteelMetalSolver, _ tape: SteelConstraintSolutionTape, encoder: MTLComputeCommandEncoder,
        inputs: MTLBuffer, output: MTLBuffer, inputOffset: Int = 0, outputOffset: Int = 0,
        first: Int? = nil, seeds: Int = 1, add: Bool = false,
        command: MTLCommandBuffer? = nil, stored: SteelConstraintSolutionTape.StoredContactState? = nil,
        diagnostics: MTLBuffer? = nil
    ) throws -> (impulses: MTLBuffer, targets: MTLBuffer) {
        let total = solver.model.dofCount, worlds = solver.model.worldCount
        let motion = try tape.encodeMotionPullback(
            solver, encoder: encoder, poseSeed: inputs, speedSeed: inputs,
            seeds: seeds, poseSeedOffset: inputOffset, speedSeedOffset: inputOffset + 4 * total * seeds,
            workspace: command.map { solver.backwardWorkspace.acquire(until: $0) }, stored: stored,
            diagnostics: diagnostics)
        let controls = try tape.encodeActuationPullback(solver, encoder: encoder, motion: motion, seeds: seeds)
        try tape.accumulateKickPullback(
            solver, encoder: encoder, motion: motion, controls: controls, seeds: seeds, stored: stored)
        var spec = SIMD4(Int32(worlds), Int32(total / worlds), Int32(first ?? -1), Int32(add ? 1 : 0))
        encoder.setBytes(&spec, length: 16, index: 0)
        for (i, b) in [motion.directPose, motion.incoming, controls].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i + 1)
        }
        encoder.setBuffer(output, offset: outputOffset, index: 4)
        solver.dispatch(encoder, gather, threads: total * seeds)
        lastStatus = motion.status
        return (motion.initialImpulses, motion.targets)
    }

    func validate() throws {
        guard let lastStatus else { return }
        let codes = UnsafeBufferPointer(
            start: lastStatus.contents().assumingMemoryBound(to: Int32.self), count: lastStatus.length / 4)
        if let value = codes.first(where: { $0 != 0 }) {
            throw SteelMetalRunError.executionFailed(status: Int(value), message: "constraint adjoint did not converge")
        }
    }

    func columns(_ solver: SteelMetalSolver, _ tape: SteelConstraintSolutionTape) throws -> MTLBuffer {
        if let exported { return exported }
        let total = solver.model.dofCount, worlds = solver.model.worldCount, n = total / worlds
        let result = try buffer(solver, words: 10 * n * total)
        // Release temporary constraint adjoints between batches. Width is limited by
        // the sparse row allocation, independent of the size of the final matrix.
        let constraintBytes = 4 * worlds * tape.adjointWordsPerWorld(solver)
        let bytesPerSeed = constraintBytes + 4 * solver.bRowY.length + 64 * worlds * solver.maxRows + total * 64
        let batch = min(2 * n, max(1, 8 * 1024 * 1024 / bytesPerSeed))
        let inputs = try buffer(solver, words: 2 * batch * total)
        for first in stride(from: 0, to: 2 * n, by: batch) {
            let count = min(batch, 2 * n - first)
            guard let command = solver.queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder()
            else { throw SteelMetalRunError.commandEncoderUnavailable }
            do {
                var layout = SIMD4(UInt32(worlds), UInt32(n), UInt32(first), UInt32(count))
                encoder.setBytes(&layout, length: 16, index: 0)
                encoder.setBuffer(inputs, offset: 0, index: 1)
                solver.dispatch(encoder, seed, threads: count * total)
                try encode(
                    solver, tape, encoder: encoder, inputs: inputs, output: result, first: first, seeds: count,
                    command: command)
            } catch {
                encoder.endEncoding()
                throw error
            }
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            guard command.status == .completed else {
                throw SteelMetalRunError.executionFailed(
                    status: Int(command.status.rawValue),
                    message: command.error?.localizedDescription ?? "step response export failed")
            }
            try validate()
        }
        exported = result
        return result
    }
}

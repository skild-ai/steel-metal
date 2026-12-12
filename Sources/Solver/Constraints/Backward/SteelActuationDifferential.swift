// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal

/// Splits the two native actuator paths. Unbounded and explicitly clipped PD
/// contribute to the kick. Bounded implicit PD contributes a target to a row.
/// Both share the immutable mass factor used by the recorded forward step.
final class SteelActuationDifferential {
    private let factors, slopes, biasColumns: MTLBuffer
    private let transposeGyro: MTLComputePipelineState?
    private let transposeMass, transposeDrive: MTLComputePipelineState

    init(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, rows: SteelConstraintSolutionTape.RowSystem,
        params: SteelMetalSolver.Params
    ) throws {
        let kick = try solver.kickDifferential ?? SteelKickDifferential(solver)
        solver.kickDifferential = kick
        biasColumns = try kick.capture(solver, encoder: encoder, params: params)
        factors = rows.mass
        let n = solver.model.dofCount
        guard let library = solver.constraintPullbackLibrary, n <= solver.device.maxBufferLength / 16,
            let storage = SteelConstraintSolutionTape.privateBuffer(solver, bytes: 16 * n)
        else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "actuator slopes", bytes: 16 * n)
        }
        slopes = storage
        let record = try SteelShaderResources.backwardPipeline("steel_record_drive_slopes", in: library)
        transposeGyro = kick.transposeGyro
        transposeMass = try SteelShaderResources.backwardPipeline("steel_kick_force_pull", in: library)
        transposeDrive = try SteelShaderResources.backwardPipeline("steel_actuator_pull", in: library)
        var p = params
        encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        let buffers = [
            solver.bModel["jointQdStart"]!, solver.bModel["dofParams"]!, solver.bQ,
            solver.bQdWork, solver.bControls, slopes, solver.bModel["jointQStart"]!, solver.bModel["jointType"]!,
        ]
        for (i, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: 1 + i) }
        solver.dispatch(encoder, record, threads: solver.model.jointCount)
    }

    /// The result has three world-major planes per seed in the public control
    /// order: target position, target speed and generalized applied force.
    func pullback(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, first: SteelConstraintSolutionTape.Pass,
        jacobian: MTLBuffer, frames: MTLBuffer, motion: SteelConstraintSolutionTape.MotionInputs, seeds: Int
    ) throws -> MTLBuffer {
        let n = solver.model.dofCount
        guard seeds > 0, n <= solver.device.maxBufferLength / 12 / seeds,
            let output = solver.device.makeBuffer(length: 12 * n * seeds, options: .storageModeShared)
        else {
            throw SteelConfigurationError.unsupported("actuation cotangent exceeds device capacity")
        }
        var p = first.params
        func bind(_ buffers: [MTLBuffer]) {
            encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
            for (i, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: i + 1) }
        }
        let m = solver.bModel
        if let transposeGyro {
            guard let incoming = first.incomingSpeed, let corrected = first.forceSpeed else {
                throw SteelConfigurationError.unsupported("missing recorded free-body velocities")
            }
            bind([
                m["topo"]!, factors, frames, m["jointXp"]!, m["bodyInertia"]!, m["bodyCom"]!,
                incoming, corrected, motion.force, motion.directPose,
            ])
            solver.dispatch(encoder, transposeGyro, threads: seeds * solver.model.articulationCount)
        }
        bind([
            m["artDofStart"]!, factors, motion.force, output, m["bodyCom"]!, m["artLStart"]!, m["artRootIsFree"]!,
            m["artJointStart"]!, m["jointChild"]!, m["jointQdStart"]!,
        ])
        solver.dispatch(encoder, transposeMass, threads: 32 * seeds * solver.model.articulationCount, threadgroup: 32)
        bind([first.inputs[0], first.inputs[1], first.inputs[5], jacobian, slopes, motion.targets, output])
        solver.dispatch(encoder, transposeDrive, threads: n * seeds)
        return output
    }
    /// Adds derivatives through the mass solve and PD targets to the independent
    /// clock covectors. Geometry derivatives of the constraint rows are separate.
    func pullState(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, motion: SteelConstraintSolutionTape.MotionInputs,
        controls: MTLBuffer, params: SteelMetalSolver.Params, seeds: Int
    ) throws {
        guard let library = solver.constraintPullbackLibrary else { throw SteelMetalRunError.commandBufferUnavailable }
        let pipeline = try SteelShaderResources.backwardPipeline("steel_kick_state_pull", in: library)
        var p = params
        encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        for (i, b) in [biasColumns, slopes, controls, motion.force, motion.directPose, motion.incoming].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i + 1)
        }
        solver.dispatch(encoder, pipeline, threads: seeds * solver.model.dofCount)
    }

}

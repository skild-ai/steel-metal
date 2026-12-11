// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal

/// Differentiates the kick before any warm impulse, using the same Newton–Euler
/// tree differential as the native public tape. Only columns persist per step.
final class SteelKickDifferential {
    private let tree, acceleration: MTLBuffer
    private let differential, prepare: MTLComputePipelineState
    let transposeGyro: MTLComputePipelineState?
    private let width: Int

    init(_ solver: SteelMetalSolver) throws {
        let m = solver.model, joints = SteelBackwardTape.jointTree(solver.model)
        width = m.dofCount / m.worldCount
        guard let library = solver.constraintPullbackLibrary,
            let t = joints.withUnsafeBytes({
                solver.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
            }),
            let a = solver.device.makeBuffer(length: m.dofCount * 4, options: .storageModePrivate)
        else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "inverse dynamics tangent", bytes: m.dofCount * 4)
        }
        let hasFreeBody = (0..<m.articulationCount).contains { art in
            m.articulationRootIsFree[art] != 0 && m.articulationJointStart[art + 1] - m.articulationJointStart[art] == 1
        }
        transposeGyro = hasFreeBody ? try SteelShaderResources.backwardPipeline("steel_gyro_kick_pull", in: library) : nil
        tree = t
        acceleration = a
        let options = MTLCompileOptions()
        options.preprocessorMacros = [
            "BACKWARD_DOFS": NSNumber(value: width), "BACKWARD_JOINTS": NSNumber(value: joints.count),
        ]
        let source =
            try SteelShaderResources.source("Serial/BackwardTape") + "\n"
            + SteelShaderResources.source("Serial/FreeMotionBackward")
        let lib = try SteelShaderResources.library(device: solver.device, source: source, options: options)
        differential = try SteelShaderResources.backwardPipeline("free_inverse_differential", in: lib)
        prepare = try SteelShaderResources.backwardPipeline("steel_kick_acceleration", in: library)
    }

    func capture(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, params: SteelMetalSolver.Params
    ) throws -> MTLBuffer {
        let m = solver.model, n = m.dofCount
        guard n <= solver.device.maxBufferLength / 8 / width,
            let columns = SteelConstraintSolutionTape.privateBuffer(solver, bytes: 8 * n * width)
        else {
            throw SteelConfigurationError.unsupported("kick differential exceeds device capacity")
        }
        var p = params
        encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        for (i, b) in [solver.bQdWork, solver.bVHat, acceleration].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i + 1)
        }
        solver.dispatch(encoder, prepare, threads: n)
        var c = SteelBackwardTape.Config(
            worlds: p.worldCount, bodies: p.bodyCount / p.worldCount, probes: 0,
            maxRows: UInt32(solver.maxRows), duration: p.dt, dt: p.dt, band: 0, friction: 0,
            center: .zero, halfSize: .zero, hasBodyDamping: solver.hasBodyDamping ? 1 : 0)
        var properties = SteelBackwardTape.FreeParameters(p)
        SteelBackwardTape.encodeInverseDynamics(
            solver, encoder: encoder, config: &c, properties: &properties, tree: tree,
            acceleration: acceleration, columns: columns, loads: nil, pipeline: differential)
        return columns
    }
}

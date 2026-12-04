// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal

/// The recorded screw axes and COM frames suffice to differentiate the
/// articulated mass. No dense third-order mass derivative is materialized.
struct SteelConstraintMassDifferential {
    let frames, centers, axes: MTLBuffer

    init(_ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder) throws {
        func snapshot(_ source: MTLBuffer) throws -> MTLBuffer {
            try SteelConstraintSweepTape.snapshot(source, solver: solver, encoder: encoder)
        }
        frames = try snapshot(solver.bBodyQ)
        centers = try snapshot(solver.bBodyComWorld)
        axes = try snapshot(solver.bJointS)
    }

    func pull(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, pass: SteelConstraintSweepTape.Pass,
        response: MTLBuffer, pose: MTLBuffer, seeds: Int
    ) throws {
        var p = pass.params
        guard p.refreshMass != 0 else { return }
        guard let lib = solver.sweepLibrary else { throw SteelMetalRunError.commandBufferUnavailable }
        let m = solver.model, model = solver.bModel, topology = model["topo"]!
        let width = Int(m.articulationDofCount.max()!), words = pass.inputs[11].length / 4
        var layout = SIMD2(UInt32(width), UInt32(words))
        func buffer(_ bytes: Int) throws -> MTLBuffer {
            guard bytes <= solver.device.maxBufferLength,
                let b = solver.device.makeBuffer(length: bytes, options: .storageModePrivate)
            else { throw SteelMetalRunError.scratchAllocationFailed(name: "constraint mass pullback", bytes: bytes) }
            return b
        }
        func run(_ name: String, _ buffers: [MTLBuffer], count: Int) throws {
            let pipe = try SteelShaderResources.backwardPipeline(name, in: lib)
            encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
            for (i, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: i + 1) }
            solver.dispatch(encoder, pipe, threads: count * seeds)
        }
        let solved = try buffer(response.length)
        let matrix = try buffer(words * seeds * 4)
        let momenta = try buffer(width * m.jointCount * seeds * 32)
        try run(
            "steel_mass_response_solve",
            [
                topology, pass.inputs[1], pass.inputs[0], model["dofArticulation"]!,
                pass.inputs[11], response, solved,
            ], count: 2 * pass.worlds * pass.rows)
        encoder.setBytes(&layout, length: 8, index: 8)
        try run(
            "steel_mass_response_matrix",
            [
                topology, model["dofArticulation"]!, pass.inputs[1], pass.inputs[0],
                pass.inputs[3], solved, matrix,
            ], count: width * m.dofCount)
        encoder.setBytes(&layout, length: 8, index: 11)
        try run(
            "steel_mass_body_momenta",
            [
                topology, model["jointArticulation"]!, centers, frames, axes, model["bodyMass"]!,
                model["bodyInertia"]!, model["bodyCom"]!, matrix, momenta,
            ], count: width * m.jointCount)
        encoder.setBytes(&layout, length: 4, index: 6)
        encoder.setBuffer(pose, offset: 0, index: 7)
        try run(
            "steel_mass_pose_pull", [topology, model["dofArticulation"]!, centers, axes, momenta], count: m.dofCount)
    }
}

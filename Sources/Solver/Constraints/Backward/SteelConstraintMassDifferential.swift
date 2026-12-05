// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal

/// The recorded screw axes and COM frames suffice to differentiate the
/// articulated mass. No dense third-order mass derivative is materialized.
struct SteelConstraintMassDifferential {
    let frames, centers, axes: MTLBuffer
    let closures: MTLBuffer?
    let hasMovingRows: Bool
    let contacts, portals, anchorRows, anchorInputs: MTLBuffer?

    init(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, params: SteelMetalSolver.Params,
        anchors: MTLBuffer?
    ) throws {
        func snapshot(_ source: MTLBuffer) throws -> MTLBuffer {
            try SteelConstraintSolutionTape.snapshot(source, solver: solver, encoder: encoder)
        }
        frames = try snapshot(solver.bBodyQ)
        centers = try snapshot(solver.bBodyComWorld)
        axes = try snapshot(solver.bJointS)
        anchorInputs = anchors
        let model = solver.model
        hasMovingRows =
            !model.closureBodyA.isEmpty || !model.contactBodyOfShape.isEmpty || model.bodyShape.contains { $0 != .none }
        closures = model.closureBodyA.isEmpty ? nil : try snapshot(solver.bModel["closures"]!)
        if !model.contactBodyOfShape.isEmpty || model.bodyShape.contains(where: { $0 != .none }) {
            (contacts, portals, anchorRows) = try Self.recordContacts(
                solver, encoder: encoder, params: params, anchors: anchorInputs)
        } else {
            contacts = nil
            portals = nil
            anchorRows = nil
        }

    }

    private static func recordContacts(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, params: SteelMetalSolver.Params, anchors: MTLBuffer?
    ) throws -> (MTLBuffer, MTLBuffer?, MTLBuffer?) {
        let m = solver.model, count = m.worldCount * solver.maxRows
        let bytes = 6 * 16 * count
        guard let lib = solver.constraintPullbackLibrary,
            let values = SteelConstraintSolutionTape.privateBuffer(solver, bytes: bytes)
        else { throw SteelMetalRunError.scratchAllocationFailed(name: "recorded contact rows", bytes: bytes) }
        if solver.contactDifferentialShapes == nil {
            // Center and dimensions use the owner frame for moving leaves and world space for static leaves.
            var shapes = m.contactPatchLeaves.flatMap { leaf in
                [
                    SIMD4(leaf.center, leaf.isInfinitePlane ? -1 : (leaf.isSphere ? leaf.radius : 0)),
                    SIMD4(leaf.boxHalfExtents, leaf.surfaceMargin), leaf.boxRotation,
                ]
            }
            if shapes.isEmpty { shapes = [.zero, .zero, .zero] }
            let bytes = MemoryLayout<SIMD4<Float>>.stride * shapes.count
            guard let buffer = solver.device.makeBuffer(bytes: shapes, length: bytes, options: .storageModeShared)
            else { throw SteelMetalRunError.scratchAllocationFailed(name: "contact leaf geometry", bytes: bytes) }
            solver.contactDifferentialShapes = buffer
        }
        let offset =
            4 * (8 * count + (solver.compoundPatches == nil ? 0 : SteelMetalSolver.compoundLinkWords(rows: count)))
        var p = params
        var layout = SIMD2(
            UInt32(m.contactPatchLeaves.isEmpty ? 0 : m.contactBodyOfShape.count),
            UInt32(m.contactPatchLeaves.count > m.contactBodyOfShape.count ? m.contactBodyOfShape.count : 0))
        encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        for (i, b) in [solver.bRowCount, solver.bRowBlockMeta, solver.bRowType, solver.bRowParent].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i + 1)
        }
        encoder.setBuffer(solver.bRowBlockMeta, offset: offset, index: 5)
        encoder.setBuffer(solver.bRowBlockMeta, offset: offset + 64 * count, index: 6)
        let model = solver.bModel
        for (i, b) in [
            solver.bStaged, model["bodyShapeType"]!, model["bodyShapeSize"]!,
            model["staticShapeType"]!, model["staticShapeSize"]!, solver.contactDifferentialShapes!,
        ].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i + 7)
        }
        encoder.setBytes(&layout, length: 8, index: 13)
        encoder.setBuffer(values, offset: 0, index: 14)
        encoder.setBuffer(solver.bBodyQ, offset: 0, index: 15)
        encoder.setBuffer(model["staticPose"]!, offset: 0, index: 16)
        let producer = solver.differentiableCollisionProducer
        var capturePortals: UInt32 = producer?.hasPortalHulls == true ? 1 : 0
        let requests =
            capturePortals == 0 ? nil : SteelConstraintSolutionTape.privateBuffer(solver, bytes: count * 8)
        if capturePortals != 0 && requests == nil {
            throw SteelMetalRunError.scratchAllocationFailed(name: "convex contact requests", bytes: count * 8)
        }
        encoder.setBytes(&capturePortals, length: 4, index: 17)
        encoder.setBuffer(requests ?? values, offset: 0, index: 18)
        encoder.setBuffer(solver.bExternalSourcePair, offset: 0, index: 19)
        let anchorRows = anchors != nil ? SteelConstraintSolutionTape.privateBuffer(solver, bytes: count * 4) : nil
        if anchors != nil && anchorRows == nil {
            throw SteelMetalRunError.scratchAllocationFailed(name: "anchor row indices", bytes: count * 4)
        }
        var hasAnchors: UInt32 = anchors != nil ? 1 : 0
        encoder.setBytes(&hasAnchors, length: 4, index: 20)
        encoder.setBuffer(anchorRows ?? values, offset: 0, index: 21)
        encoder.setBuffer(anchors ?? values, offset: 0, index: 22)
        let kernel = try SteelShaderResources.backwardPipeline("steel_record_contact_geometry", in: lib)
        solver.dispatch(encoder, kernel, threads: count)
        let portals = try requests.flatMap { try producer?.recordPortalDifferentials($0, rows: count, into: encoder) }
        return (values, portals, anchorRows)
    }

    func pull(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, pass: SteelConstraintSolutionTape.Pass,
        response: MTLBuffer, pose: MTLBuffer, seeds: Int, jacobian: MTLBuffer? = nil,
        workspace: SteelBackwardWorkspace? = nil
    ) throws {
        var p = pass.params
        guard p.refreshMass != 0 || jacobian != nil else { return }
        guard let lib = solver.constraintPullbackLibrary else { throw SteelMetalRunError.commandBufferUnavailable }
        let m = solver.model, model = solver.bModel, topology = model["topo"]!
        let width = Int(m.articulationDofCount.max()!), words = pass.inputs[11].length / 4
        var layout = SIMD2(UInt32(width), UInt32(words))
        func buffer(_ bytes: Int) throws -> MTLBuffer {
            if let workspace { return try workspace.buffer(solver.device, bytes: bytes, storage: .private) }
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
        var accumulate: UInt32 = jacobian != nil ? 1 : 0
        encoder.setBytes(&accumulate, length: 4, index: 9)
        try run(
            "steel_mass_response_solve",
            [
                topology, pass.inputs[1], pass.inputs[0], model["dofArticulation"]!,
                pass.inputs[11], response, solved, jacobian ?? solved,
            ], count: 2 * pass.worlds * pass.rows)
        guard p.refreshMass != 0 else { return }
        let matrix = try buffer(words * seeds * 4)
        let momenta = try buffer(width * m.jointCount * seeds * 32)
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
    func pullClosures(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, pass: SteelConstraintSolutionTape.Pass,
        jacobian: MTLBuffer, targets: MTLBuffer, pose: MTLBuffer, seeds: Int
    ) throws {
        guard let closures, let library = solver.constraintPullbackLibrary else { return }
        var p = pass.params
        let model = solver.bModel
        encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        let buffers = [
            model["topo"]!, pass.inputs[1], pass.inputs[0], pass.inputs[5], model["bodyJoint"]!,
            model["jointArticulation"]!, model["dofArticulation"]!, closures, frames, centers, axes,
            model["bodyCom"]!, model["jointXc"]!, jacobian, targets, pose,
        ]
        for (i, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: i + 1) }
        let pipeline = try SteelShaderResources.backwardPipeline("steel_closure_geometry_pull", in: library)
        solver.dispatch(encoder, pipeline, threads: seeds * solver.model.dofCount)
    }

    func transferAnchorHistory(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder,
        pass: SteelConstraintSolutionTape.Pass, old: SteelConstraintSolutionTape.Pass,
        earlier: SteelConstraintMassDifferential?, targets: MTLBuffer, future: MTLBuffer?
    ) throws -> MTLBuffer? {
        guard let contacts, let anchorInputs, let anchorRows, let oldContacts = earlier?.contacts,
              let oldSlots = earlier?.anchorRows, let oldAnchors = earlier?.anchorInputs,
              let lib = solver.constraintPullbackLibrary else { return nil }
        let fields = 7 * pass.rows * pass.worlds, bytes = fields * MemoryLayout<SIMD4<Float>>.stride
        guard bytes <= solver.device.maxBufferLength / 2,
            let outgoing = solver.device.makeBuffer(length: 2 * bytes, options: .storageModePrivate),
            let result = solver.device.makeBuffer(length: bytes, options: .storageModePrivate)
        else { throw SteelMetalRunError.scratchAllocationFailed(name: "material anchor adjoints", bytes: 2 * bytes) }
        var p = pass.params, hasFuture: UInt32 = future == nil ? 0 : 1
        encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        for (i, b) in [pass.inputs[1], contacts, anchorRows, anchorInputs, frames, targets, future ?? contacts]
            .enumerated()
        {
            encoder.setBuffer(b, offset: 0, index: i + 1)
        }
        encoder.setBytes(&hasFuture, length: 4, index: 8)
        encoder.setBuffer(outgoing, offset: 0, index: 9)
        solver.dispatch(
            encoder, try SteelShaderResources.backwardPipeline("steel_anchor_history_fields", in: lib),
            threads: 2 * fields)
        for (i, b) in [
            old.inputs[1], pass.inputs[1], contacts, anchorRows, anchorInputs, outgoing, result, oldContacts, oldSlots, oldAnchors,
        ].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i)
        }
        solver.dispatch(
            encoder, try SteelShaderResources.backwardPipeline("steel_gather_anchor_history", in: lib), threads: fields)
        return result
    }

    func pullContacts(
        _ solver: SteelMetalSolver, encoder: MTLComputeCommandEncoder, pass: SteelConstraintSolutionTape.Pass,
        jacobian: MTLBuffer, targets: MTLBuffer, pose: MTLBuffer, speed: MTLBuffer, seeds: Int,
        stored: MTLBuffer? = nil, warm: MTLBuffer? = nil, impulses: MTLBuffer? = nil, priorFrame: MTLBuffer? = nil
    ) throws {
        guard let contacts, let lib = solver.constraintPullbackLibrary else { return }
        var p = pass.params
        let m = solver.bModel
        encoder.setBytes(&p, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
        var locationBars: MTLBuffer?
        var hasStored: UInt32 = stored == nil ? 0 : 1
        if let anchorInputs, let anchorRows {
            let count = pass.rows * pass.worlds * seeds
            let bytes = 16 * count
            guard let bars = solver.device.makeBuffer(length: bytes, options: .storageModePrivate)
            else { throw SteelMetalRunError.scratchAllocationFailed(name: "friction footprint adjoints", bytes: bytes) }
            for (i, b) in [
                m["topo"]!, pass.inputs[1], pass.inputs[0], contacts, m["bodyJoint"]!, m["jointArticulation"]!,
                axes, jacobian, targets, anchorRows, anchorInputs, frames, stored ?? contacts,
            ].enumerated() { encoder.setBuffer(b, offset: 0, index: i + 1) }
            encoder.setBytes(&hasStored, length: 4, index: 14)
            encoder.setBuffer(bars, offset: 0, index: 15)
            let kernel = try SteelShaderResources.backwardPipeline("steel_footprint_location_bar", in: lib)
            solver.dispatch(encoder, kernel, threads: count)
            locationBars = bars
        }
        let buffers = [
            m["topo"]!, pass.inputs[1], pass.inputs[0], contacts, m["bodyJoint"]!, m["jointArticulation"]!,
            m["dofArticulation"]!, frames, centers, axes, m["bodyCom"]!, m["jointXc"]!, jacobian, targets, pose,
        ]
        for (i, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: i + 1) }
        var captured: UInt32 = portals == nil ? 0 : 1
        encoder.setBytes(&captured, length: 4, index: 16)
        encoder.setBuffer(portals ?? contacts, offset: 0, index: 17)
        encoder.setBuffer(pass.incomingSpeed ?? speed, offset: 0, index: 18)
        encoder.setBuffer(speed, offset: 0, index: 19)
        var hasAnchors: UInt32 = anchorInputs == nil ? 0 : 1
        encoder.setBytes(&hasAnchors, length: 4, index: 20)
        encoder.setBuffer(anchorRows ?? contacts, offset: 0, index: 21)
        encoder.setBuffer(anchorInputs ?? contacts, offset: 0, index: 22)
        encoder.setBuffer(stored ?? contacts, offset: 0, index: 23)
        encoder.setBytes(&hasStored, length: 4, index: 24)
        var warmFlags = SIMD2<UInt32>(warm == nil ? 0 : 1, priorFrame == nil ? 0 : 1)
        encoder.setBytes(&warmFlags, length: 8, index: 25)
        encoder.setBuffer(warm ?? contacts, offset: 0, index: 26)
        encoder.setBuffer(impulses ?? contacts, offset: 0, index: 27)
        encoder.setBuffer(priorFrame ?? contacts, offset: 0, index: 28)
        encoder.setBuffer(locationBars ?? contacts, offset: 0, index: 29)
        let pipeline = try SteelShaderResources.backwardPipeline("steel_contact_geometry_pull", in: lib)
        solver.dispatch(encoder, pipeline, threads: seeds * solver.model.dofCount)
    }

}

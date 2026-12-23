// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
import Metal
import simd
import Scene
import Solver

/// Adapts the colored solver to the shared C buffer layout. The buffers always
/// keep their addresses, including when reset repacks the pose and joint state.
final class SteelColoredSimulation {
    private let model: SteelModel
    private let options: SteelOptions
    private let colliders: ColoredSceneInput
    let solver: ColoredSolver
    private var state: SteelState
    private var resetState: SteelState
    private var defaultResetPacked: ColoredPackedScene
    private var customResetPacked: [Int: ColoredPackedScene] = [:]
    private(set) var status: [UInt8]
    var time: Double { state.time }

    var readsBodyWrenches = false
    let coordinates, velocities, controls: MTLBuffer
    let poses: SteelPoseTarget
    /// Per body of one world: the turn from its compiled (principal-axes) frame back to the
    /// authored link frame; nil when every body is compiled in its link frame.
    private let linkFrames: [Quat]?

    init(builder: SteelModelBuilder, model: SteelModel, options: SteelOptions, worlds: Int, dt: Float, device: MTLDevice,
         familyLimits: SteelConstraintFamilyLimits?, response: SteelArticulatedContactResponse) throws {
        for link in builder.links where link.desc.target_ke != 0 || link.desc.target_kd != 0 {
            let type = SteelJointType(rawValue: link.desc.joint_type)!
            guard type == .revolute || type == .prismatic || type == .d6 else {
                throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), "colored drive targets require a hinge or slider")
            }
        }
        self.model = model
        self.options = options
        let initial = SteelState(model: model)
        func copies(_ values: [Float]) -> [Float] { Array(repeating: values, count: worlds).flatMap { $0 } }
        state = SteelState(q: copies(initial.q), qd: copies(initial.qd), targetPos: copies(initial.targetPos),
                           targetVel: copies(initial.targetVel))
        resetState = state
        status = Array(repeating: 0, count: worlds)
        var colliders = try Self.makeColliders(builder, options: options)
        colliders.options.constraintFamilies = familyLimits
        colliders.options.constraintFamilyResponse = response
        self.colliders = colliders

        func buffer(_ count: Int) throws -> MTLBuffer {
            guard let result = device.makeBuffer(length: max(worlds * count, 1) * 4, options: .storageModeShared)
            else { throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot allocate colored state buffers") }
            return result
        }

        coordinates = try buffer(model.coordCount)
        velocities = try buffer(model.dofCount)
        controls = try buffer(3 * model.dofCount + 6 * model.bodyCount)
        poses = SteelPoseTarget(
            positions: try buffer(4 * model.bodyCount), rotations: try buffer(4 * model.bodyCount),
            posesPerWorld: model.bodyCount)
        let principal = builder.imported?.layout.principalRotation ?? []
        linkFrames = principal.count == model.bodyCount && principal.contains(where: { $0.vector != SIMD4(0, 0, 0, 1) })
            ? principal.map(\.inverse) : nil
        let initialPacked = try Self.pack(model: model, options: options, colliders: colliders, state: initial, dt: dt)
        defaultResetPacked = initialPacked
        solver = try ColoredSolver(scene: initialPacked, device: device, batchWorlds: worlds)
        let control = controls.contents().assumingMemoryBound(to: Float.self)
        Self.write(state.targetPos, to: control)
        Self.write(state.targetVel, to: control + state.qd.count)
        Self.write(state.appliedTau, to: control + 2 * state.qd.count)
        publish()
    }

    private static func makeColliders(_ builder: SteelModelBuilder, options: SteelOptions) throws -> ColoredSceneInput {
        let gap = Double(options.contactMargin) / 2
        if let imported = builder.imported {
            // The compile already rejected (strict) or reported (lenient) unconverted equalities.
            var description = imported.description
            // Use the options chosen for this simulation, including a preset override.
            description.solver = .init(options: options, articulatedContactResponse: .propagation, solveMode: .colored)
            for i in description.importedEqualities.indices where !description.importedEqualities[i].hasProjection {
                description.importedEqualities[i].enabled = false
            }
            var input = try SceneCompiler.coloredInput(description)
            for i in input.shapes.indices where input.shapes[i].body >= 0 {
                let body = imported.layout.steelBodyOfSceneBody[input.shapes[i].body]
                let change = simd_quatd(vector: SIMD4<Double>(imported.layout.principalRotation[body].vector)).inverse
                let p = input.shapes[i].pose
                input.shapes[i].body = body
                input.shapes[i].pose = .init(position: change.act(p.position),
                                              rotation: (change * simd_quatd(vector: p.rotation)).vector)
            }
            return input
        }
        var input = ColoredSceneInput(name: "C model")
        input.usesNativeCollisionGroups = true
        for source in builder.shapes {
            let pose = ColoredSceneInput.Pose(
                position: SIMD3<Double>(source.pose.position), rotation: SIMD4<Double>(source.pose.rotation.vector))
            let body = source.link, friction = Double(source.friction)
            var shape: ColoredSceneInput.Shape
            switch source.type {
            case steel_shape_type(STEEL_SHAPE_PLANE):
                if source.size.x == 0 && source.size.y == 0 {
                    shape = ColoredSceneInput.plane(pose: pose, friction: friction)
                    shape.body = body
                } else {
                    shape = input.box(body: body, pose: pose, halfExtents: SIMD3(Double(source.size.x), Double(source.size.y), 0),
                                      friction: friction)
                }
            case steel_shape_type(STEEL_SHAPE_BOX):
                shape = input.box(body: body, pose: pose, halfExtents: SIMD3<Double>(source.size), friction: friction)
            case steel_shape_type(STEEL_SHAPE_CAPSULE):
                shape = input.capsule(
                    body: body, pose: pose, radius: Double(source.size.x), halfHeight: Double(source.size.y),
                    friction: friction)
            case steel_shape_type(STEEL_SHAPE_SPHERE):
                shape = input.sphere(body: body, pose: pose, radius: Double(source.size.x), friction: friction)
            case steel_shape_type(STEEL_SHAPE_CYLINDER), steel_shape_type(STEEL_SHAPE_CONE), steel_shape_type(STEEL_SHAPE_ELLIPSOID):
                let kind: BodyShape = source.type == steel_shape_type(STEEL_SHAPE_CYLINDER) ? .cylinder
                    : (source.type == steel_shape_type(STEEL_SHAPE_CONE) ? .cone : .ellipsoid)
                shape = input.curved(body: body, pose: pose, kind: kind, size: SIMD3<Double>(source.size), friction: friction)
            case steel_shape_type(STEEL_SHAPE_CONVEX_HULL):
                let hull = try ConvexHullBuilder.hull(of: source.vertices)
                shape = ColoredSceneInput.Shape(body: body, pose: pose, geometry: .convexHull, friction: friction)
                shape.hull = input.addHull(
                    vertices: hull.vertices, facePlanes: hull.facePlanes,
                    faceStart: hull.faceStart, faceVertices: hull.faceVertices)
            default:
                throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), "unsupported colored collision shape")
            }
            shape.adhesion = Double(source.adhesion)
            shape.torsionRadius = Double(source.torsionRadius)
            shape.torsionalFriction = Double(source.angularFriction.x)
            shape.rollingFriction = Double(source.angularFriction.y)
            shape.contactDimension = source.contactDimension ?? (source.angularFriction.y > 0 ? 6 : (source.angularFriction.x > 0 ? 4 : 3))
            shape.gap = source.contactGap.map(Double.init) ?? gap
            shape.surfaceMargin = Double(source.surfaceMargin)
            shape.restitution = Double(source.restitution)
            shape.group = Int(source.group)
            input.shapes.append(shape)
        }
        input.excludedShapePairs = builder.filters
        let shapesByLink = Dictionary(grouping: builder.shapes.indices, by: { builder.shapes[$0].link })
        for (i, shape) in builder.shapes.enumerated() {
            let parent = builder.links[shape.link].parent
            for other in shapesByLink[parent] ?? [] { input.excludedShapePairs.append((i, other)) }
        }
        if builder.ground.enabled {
            var ground = ColoredSceneInput.plane(friction: Double(builder.ground.friction))
            ground.adhesion = Double(builder.groundAdhesion)
            ground.torsionRadius = Double(builder.groundTorsionRadius)
            ground.torsionalFriction = Double(builder.groundAngularFriction.x)
            ground.rollingFriction = Double(builder.groundAngularFriction.y)
            ground.contactDimension = builder.groundContactDimension ?? (ground.rollingFriction > 0 ? 6 : (ground.torsionalFriction > 0 ? 4 : 3))
            ground.group = 0
            ground.gap = builder.groundContactGap.map(Double.init) ?? gap
            ground.surfaceMargin = Double(builder.groundSurfaceMargin)
            ground.restitution = Double(builder.ground.restitution)
            input.shapes.append(ground)
        }
        return input
    }

    private static func pack(
        model: SteelModel, options: SteelOptions, colliders: ColoredSceneInput, state: SteelState, dt: Float
    ) throws -> ColoredPackedScene {
        var input = try ColoredSceneInput(
            name: colliders.name, model: model, state: state, options: options,
            frameDuration: Double(dt), substeps: 1)
        input.options.constraintFamilies = colliders.options.constraintFamilies
        input.options.constraintFamilyResponse = colliders.options.constraintFamilyResponse
        input.usesNativeCollisionGroups = colliders.usesNativeCollisionGroups
        input.shapes = colliders.shapes
        input.hulls = colliders.hulls
        input.excludedShapePairs = colliders.excludedShapePairs
        return try ColoredScenePacker.pack(input)
    }

    private func repack(_ source: SteelState, world: Int, dt: Float) throws -> ColoredPackedScene {
        let nq = model.coordCount, nv = model.dofCount
        let q = world * nq..<(world + 1) * nq, v = world * nv..<(world + 1) * nv
        let plane = SteelState(q: Array(source.q[q]), qd: Array(source.qd[v]), targetPos: Array(source.targetPos[v]),
                               targetVel: Array(source.targetVel[v]))
        return try Self.pack(model: model, options: options, colliders: colliders, state: plane, dt: dt)
    }

    private struct WorldStateKey: Hashable {
        let q: [Float]
        let qd: [Float]
    }

    private func packDistinct(_ source: SteelState, worlds: [Int], dt: Float) throws -> [Int: ColoredPackedScene] {
        let nq = model.coordCount, nv = model.dofCount
        var cache: [WorldStateKey: ColoredPackedScene] = [:]
        var result: [Int: ColoredPackedScene] = [:]
        result.reserveCapacity(worlds.count)
        for world in worlds {
            let qSlice = Array(source.q[world * nq..<(world + 1) * nq])
            let vSlice = Array(source.qd[world * nv..<(world + 1) * nv])
            let key = WorldStateKey(q: qSlice, qd: vSlice)
            if let existing = cache[key] {
                result[world] = existing
            } else {
                let packed = try repack(source, world: world, dt: dt)
                cache[key] = packed
                result[world] = packed
            }
        }
        return result
    }

    func contactForces() -> [SteelContactForce] { solver.contactForces() }
    var bodyAwake: [Bool] { status.indices.flatMap { solver.bodyAwake(world: $0) } }

    func setArticulationActivity(_ active: [Bool], model: SteelModel) throws {
        let bodiesPerWorld = max(model.bodyCount / max(model.worldCount, 1), 1)
        for art in 0..<model.articulationCount {
            let world = Int(model.articulationWorld[art])
            let jStart = Int(model.articulationJointStart[art])
            let jEnd = Int(model.articulationJointStart[art + 1])
            for j in jStart..<jEnd {
                let globalBody = Int(model.jointChild[j])
                let localBody = globalBody % bodiesPerWorld
                try solver.setBodyActive(localBody, active: active[art], world: world)
            }
        }
    }

    func setState(q: [Float], qd: [Float], dt: Float) throws {
        var next = resetState
        next.q = q
        next.qd = qd
        next.time = 0
        let packed = try packDistinct(next, worlds: Array(status.indices), dt: dt)
        if status.count == 1 {
            let single = packed[0]!
            try solver.reset(initialStateOf: single)
            defaultResetPacked = single
            customResetPacked.removeAll(keepingCapacity: true)
        } else {
            try solver.reset(worlds: packed)
            customResetPacked = packed
        }
        solver.time = 0
        state = next
        resetState = next
        status = Array(repeating: 0, count: status.count)
        publish()
    }

    func writeState(_ slot: SteelResidentStateSlot, worlds: [Int], coordinates: SteelResidentSource,
                    velocities: SteelResidentSource?, dt: Float) throws {
        guard Set(worlds).count == worlds.count, worlds.allSatisfy(status.indices.contains) else {
            throw SteelCError.invalid("world indices must be distinct and in range")
        }
        guard !worlds.isEmpty else { return }
        func values(_ source: SteelResidentSource, count: Int) throws -> [Float] {
            switch source {
            case .host(let values):
                guard values.count == count else { throw SteelCError.invalid("wrong state buffer size") }
                return values
            case .device(let buffer, let offset):
                let bytes = count * MemoryLayout<Float>.stride
                guard buffer.device.registryID == solver.device.registryID, offset >= 0, offset % 4 == 0,
                      bytes <= buffer.length, offset <= buffer.length - bytes
                else { throw SteelCError.invalid("device state buffer range is invalid") }
                guard count > 0 else { return [] }
                let host: UnsafeRawPointer
                let staging: MTLBuffer?
                if buffer.storageMode == .shared {
                    staging = nil
                    host = UnsafeRawPointer(buffer.contents() + offset)
                } else {
                    guard let copy = solver.device.makeBuffer(length: bytes, options: .storageModeShared),
                          let cmd = solver.device.makeCommandQueue()?.makeCommandBuffer(),
                          let blit = cmd.makeBlitCommandEncoder()
                    else { throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot read device state") }
                    blit.copy(from: buffer, sourceOffset: offset, to: copy, destinationOffset: 0, size: bytes)
                    blit.endEncoding()
                    cmd.commit()
                    cmd.waitUntilCompleted()
                    if let error = cmd.error { throw error }
                    staging = copy
                    host = UnsafeRawPointer(copy.contents())
                }
                return withExtendedLifetime(staging) {
                    Array(UnsafeBufferPointer(start: host.assumingMemoryBound(to: Float.self), count: count))
                }
            }
        }
        let nq = model.coordCount, nv = model.dofCount
        let q = try values(coordinates, count: worlds.count * nq)
        let v = try velocities.map { try values($0, count: worlds.count * nv) }
            ?? Array(repeating: 0, count: worlds.count * nv)
        guard q.allSatisfy(\.isFinite), v.allSatisfy(\.isFinite) else {
            throw SteelCError.invalid("state contains non-finite values")
        }
        var next = slot == .reset ? resetState : state
        for (row, world) in worlds.enumerated() {
            next.q[world * nq..<(world + 1) * nq] = q[row * nq..<(row + 1) * nq]
            next.qd[world * nv..<(world + 1) * nv] = v[row * nv..<(row + 1) * nv]
        }
        let packed = try packDistinct(next, worlds: worlds, dt: dt)
        if slot == .reset {
            resetState = next
            for (world, scene) in packed { customResetPacked[world] = scene }
        } else {
            try solver.reset(worlds: packed)
            state = next
            for world in worlds { status[world] = 0 }
            publish()
        }
    }

    func reset(mask: [Bool], dt: Float, historyOnly: Bool, allWorlds: Bool) throws {
        let selected = status.indices.filter { mask[$0] }
        if historyOnly {
            try solver.resetHistory(worldMask: allWorlds ? nil : mask)
            for world in selected { status[world] = 0 }
            return
        }
        guard !selected.isEmpty else { return }
        let source = resetState
        if status.count == 1 {
            try solver.reset(initialStateOf: customResetPacked[0] ?? defaultResetPacked)
            solver.time = state.time
        } else {
            var packed: [Int: ColoredPackedScene] = [:]
            packed.reserveCapacity(selected.count)
            for world in selected { packed[world] = customResetPacked[world] ?? defaultResetPacked }
            try solver.reset(worlds: packed)
        }
        for world in selected {
            status[world] = 0
            let q = world * model.coordCount..<(world + 1) * model.coordCount
            let v = world * model.dofCount..<(world + 1) * model.dofCount
            state.q[q] = source.q[q]
            state.qd[v] = source.qd[v]
        }
        publish()
    }

    func step(
        substeps: Int, dt: Float,
        observationInterval: Int? = nil,
        encodeControl: ((MTLCommandBuffer, Int) throws -> Void)? = nil,
        encodeObservation: ((MTLCommandBuffer, Int) throws -> Void)? = nil
    ) throws {
        guard !status.contains(where: { $0 & UInt8(STEEL_WORLD_FAILED) != 0 }) else {
            throw SteelCError(Int32(STEEL_ERROR_SIM_FAILED), "restore the colored state before stepping again")
        }
        let encoded = observationInterval != nil || encodeControl != nil || encodeObservation != nil
        if encoded {
            let interval = observationInterval ?? substeps
            do {
                try solver.advanceEncoded(
                    substeps: substeps, interval: interval, dt: dt,
                    controls: controls, readsBodyWrenches: readsBodyWrenches,
                    coordinates: coordinates, velocities: velocities, poses: poses,
                    beforeStep: encodeControl, afterStep: encodeObservation)
            } catch ColoredSolverError.capacity(let detail) {
                for world in status.indices where solver.statistics(world: world).peaks(against: solver.scene.capacity)
                    .contains(where: { $0.1 > $0.2 }) {
                    status[world] = UInt8(STEEL_WORLD_FAILED | STEEL_WORLD_LAST_CAPACITY)
                }
                solver.download(into: &state)
                publish()
                throw ColoredSolverError.capacity(detail)
            }
        } else {
            let control = controls.contents().assumingMemoryBound(to: Float.self)
            let n = state.qd.count
            var input = state
            input.targetPos = Array(UnsafeBufferPointer(start: control, count: n))
            input.targetVel = Array(UnsafeBufferPointer(start: control + n, count: n))
            input.appliedTau = Array(UnsafeBufferPointer(start: control + 2 * n, count: n))
            if readsBodyWrenches {
                input.bodyWrenches = Array(UnsafeBufferPointer(start: control + 3 * n, count: 6 * model.bodyCount * status.count))
            }
            try solver.uploadControls(input)
            do {
                try solver.advance(frames: 1, substeps: substeps, dt: dt)
            } catch ColoredSolverError.capacity(let detail) {
                for world in status.indices where solver.statistics(world: world).peaks(against: solver.scene.capacity)
                    .contains(where: { $0.1 > $0.2 }) {
                    status[world] = UInt8(STEEL_WORLD_FAILED | STEEL_WORLD_LAST_CAPACITY)
                }
                solver.download(into: &state)
                publish()
                throw ColoredSolverError.capacity(detail)
            }
        }
        solver.download(into: &state)
        publish()
        for world in status.indices {
            let q = world * model.coordCount..<(world + 1) * model.coordCount
            let v = world * model.dofCount..<(world + 1) * model.dofCount
            if !state.q[q].allSatisfy(\.isFinite) || !state.qd[v].allSatisfy(\.isFinite) {
                status[world] = UInt8(STEEL_WORLD_FAILED | STEEL_WORLD_LAST_NON_FINITE)
            }
        }
        if status.contains(where: { $0 != 0 }) {
            throw SteelCError(Int32(STEEL_ERROR_NON_FINITE), "colored stepping produced non-finite state")
        }
    }

    private static func write(_ values: [Float], to pointer: UnsafeMutablePointer<Float>) {
        values.withUnsafeBufferPointer {
            if let base = $0.baseAddress { pointer.update(from: base, count: $0.count) }
        }
    }

    private func publish() {
        Self.write(state.q, to: coordinates.contents().assumingMemoryBound(to: Float.self))
        Self.write(state.qd, to: velocities.contents().assumingMemoryBound(to: Float.self))
        solver.publishPoses(into: poses)
        guard let linkFrames else { return }
        let rotations = poses.rotations.contents().assumingMemoryBound(to: Quat.self)
        for world in status.indices {
            for (body, frame) in linkFrames.enumerated() {
                let i = world * poses.posesPerWorld + body
                rotations[i] = rotations[i] * frame
            }
        }
    }
}

import CSteel
import Metal
import SteelCore
import SteelMetal
import SteelScene

/// Adapts the colored solver to the shared C buffer layout. The buffers always
/// keep their addresses, including when reset repacks the pose and joint state.
final class SteelColoredSimulation {
    private let model: SteelModel
    private let options: SteelOptions
    private let colliders: ColoredSceneInput
    private let solver: ColoredSolver
    private var state: SteelState
    private var resetState: SteelState
    private(set) var status: UInt8 = 0
    var time: Double { state.time }

    let coordinates, velocities, controls: MTLBuffer
    let poses: SteelPoseTarget

    init(builder: SteelModelBuilder, model: SteelModel, options: SteelOptions, dt: Float, device: MTLDevice) throws {
        for link in builder.links where link.desc.target_ke != 0 || link.desc.target_kd != 0 {
            let type = SteelJointType(rawValue: link.desc.joint_type)!
            guard type == .revolute || type == .prismatic else {
                throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), "colored drive targets require a hinge or slider")
            }
        }
        self.model = model
        self.options = options
        state = SteelState(model: model)
        resetState = state
        let colliders = try Self.makeColliders(builder, gap: Double(options.contactMargin) / 2)
        self.colliders = colliders

        func buffer(_ count: Int) throws -> MTLBuffer {
            guard let result = device.makeBuffer(length: max(count, 1) * 4, options: .storageModeShared)
            else { throw SteelCError(Int32(STEEL_ERROR_METAL), "cannot allocate colored state buffers") }
            return result
        }

        coordinates = try buffer(model.coordCount)
        velocities = try buffer(model.dofCount)
        controls = try buffer(3 * model.dofCount)
        poses = SteelPoseTarget(
            positions: try buffer(4 * model.bodyCount), rotations: try buffer(4 * model.bodyCount),
            posesPerWorld: model.bodyCount)
        solver = try ColoredSolver(
            scene: Self.pack(model: model, options: options, colliders: colliders, state: state, dt: dt),
            device: device)
        let control = controls.contents().assumingMemoryBound(to: Float.self)
        Self.write(state.targetPos, to: control)
        Self.write(state.targetVel, to: control + model.dofCount)
        Self.write(state.appliedTau, to: control + 2 * model.dofCount)
        publish()
    }

    private static func makeColliders(_ builder: SteelModelBuilder, gap: Double) throws -> ColoredSceneInput {
        var input = ColoredSceneInput(name: "C model")
        for source in builder.shapes {
            let pose = ColoredSceneInput.Pose(
                position: SIMD3<Double>(source.pose.position), rotation: SIMD4<Double>(source.pose.rotation.vector))
            let body = source.link, friction = Double(source.friction)
            var shape: ColoredSceneInput.Shape
            switch source.type {
            case steel_shape_type(STEEL_SHAPE_BOX):
                shape = input.box(body: body, pose: pose, halfExtents: SIMD3<Double>(source.size), friction: friction)
            case steel_shape_type(STEEL_SHAPE_CAPSULE):
                shape = input.capsule(
                    body: body, pose: pose, radius: Double(source.size.x), halfHeight: Double(source.size.y),
                    friction: friction)
            case steel_shape_type(STEEL_SHAPE_SPHERE):
                shape = input.sphere(body: body, pose: pose, radius: Double(source.size.x), friction: friction)
            case steel_shape_type(STEEL_SHAPE_CONVEX_HULL):
                let hull = try ConvexHullBuilder.hull(of: source.vertices)
                shape = ColoredSceneInput.Shape(body: body, pose: pose, geometry: .convexHull, friction: friction)
                shape.hull = input.addHull(
                    vertices: hull.vertices, facePlanes: hull.facePlanes,
                    faceStart: hull.faceStart, faceVertices: hull.faceVertices)
            default:
                throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED), "unsupported colored collision shape")
            }
            shape.gap = gap
            shape.restitution = Double(source.restitution)
            shape.group = 1
            shape.reductionKey = [shape.friction, shape.restitution]
            input.shapes.append(shape)
        }
        input.excludedShapePairs = builder.filters
        for (i, a) in builder.shapes.enumerated() {
            for j in 0..<i {
                let b = builder.shapes[j]
                let differentGroups = a.group != 0 && b.group != 0 && a.group != b.group
                let parentPair = builder.links[a.link].parent == b.link || builder.links[b.link].parent == a.link
                if differentGroups || parentPair { input.excludedShapePairs.append((j, i)) }
            }
        }
        if builder.ground.enabled {
            var ground = ColoredSceneInput.plane(friction: Double(builder.ground.friction))
            ground.group = 1
            ground.gap = gap
            ground.restitution = Double(builder.ground.restitution)
            input.shapes.append(ground)
            for (index, shape) in builder.shapes.enumerated() where shape.group != 0 {
                input.excludedShapePairs.append((index, input.shapes.count - 1))
            }
        }
        return input
    }

    private static func pack(
        model: SteelModel, options: SteelOptions, colliders: ColoredSceneInput, state: SteelState, dt: Float
    ) throws -> ColoredPackedScene {
        var input = try ColoredSceneInput(
            name: colliders.name, model: model, state: state, options: options,
            frameDuration: Double(dt), substeps: 1)
        input.shapes = colliders.shapes
        input.hulls = colliders.hulls
        input.excludedShapePairs = colliders.excludedShapePairs
        return try ColoredScenePacker.pack(input)
    }

    private func restore(_ initial: SteelState, dt: Float) throws {
        let packed = try Self.pack(model: model, options: options, colliders: colliders, state: initial, dt: dt)
        try solver.reset(initialStateOf: packed)
        solver.time = initial.time
        state = initial
        status = 0
        publish()
    }

    func setState(_ initial: SteelState, dt: Float) throws {
        try restore(initial, dt: dt)
        resetState = initial
    }

    func reset(dt: Float, historyOnly: Bool) throws {
        var initial = historyOnly ? state : resetState
        initial.time = state.time
        try restore(initial, dt: dt)
    }

    func step(substeps: Int, dt: Float) throws {
        guard status & UInt8(STEEL_WORLD_FAILED) == 0 else {
            throw SteelCError(Int32(STEEL_ERROR_SIM_FAILED), "restore the colored state before stepping again")
        }
        let control = controls.contents().assumingMemoryBound(to: Float.self)
        let n = model.dofCount
        var input = state
        input.targetPos = Array(UnsafeBufferPointer(start: control, count: n))
        input.targetVel = Array(UnsafeBufferPointer(start: control + n, count: n))
        input.appliedTau = Array(UnsafeBufferPointer(start: control + 2 * n, count: n))
        try solver.uploadControls(input)
        do {
            try solver.advance(frames: 1, substeps: substeps, dt: dt)
        } catch ColoredSolverError.capacity(let detail) {
            status = UInt8(STEEL_WORLD_FAILED | STEEL_WORLD_LAST_CAPACITY)
            solver.download(into: &state)
            publish()
            throw ColoredSolverError.capacity(detail)
        }
        solver.download(into: &state)
        publish()
        guard state.q.allSatisfy(\.isFinite), state.qd.allSatisfy(\.isFinite) else {
            status = UInt8(STEEL_WORLD_FAILED | STEEL_WORLD_LAST_NON_FINITE)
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
    }
}

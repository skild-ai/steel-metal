import Foundation
import simd
import SteelCore
import SteelMetal

/// A scene description as the colored step's input (`ColoredSceneInput`): the same description
/// the serial solvers compile to a model, laid out for the step that solves one world's contacts
/// in colors. The colored step collides hulls, so boxes, cylinders and cones go over as their
/// hulls, and spheres and capsules as their analytic form next to a hull that bounds them.
extension SceneCompiler {
    public static func coloredInput(_ description: SceneDescription) throws -> ColoredSceneInput {
        let builder = CompileBuilder(description: description, options: SceneCompileOptions())
        do { try description.validate() } catch let error as SceneDescriptionError {
            throw builder.fail(.malformed, error.path, error.message)
        }
        guard description.worldCount == 1 else {
            throw builder.fail(
                .worlds, "worldCount", "the colored step runs one world; the description has \(description.worldCount)")
        }
        let topology = try builder.deriveTopology()
        var input = ColoredSceneInput(name: description.name)
        input.gravity = description.gravity
        input.framesPerSecond = 1 / description.timing.frameDuration
        input.substeps = description.timing.substeps
        let solver = description.solver.options
        input.iterations = solver.iterations

        // Joints go over tree by tree, parents first, then the loop closures.
        let order = topology.trees.flatMap { $0 } + topology.loops
        var position = [Int](repeating: -1, count: description.joints.count)
        for (index, j) in order.enumerated() { position[j] = index }
        var articulation = [Int](repeating: -1, count: description.joints.count)
        for (tree, joints) in topology.trees.enumerated() { for j in joints { articulation[j] = tree } }

        // Body poses, by forward kinematics down each tree.
        var bodyPose = [ScenePose](repeating: .identity, count: description.bodies.count)
        for j in topology.trees.flatMap({ $0 }) {
            let joint = description.joints[j]
            let parent = joint.parent.map { bodyPose[$0] } ?? .identity
            bodyPose[joint.child] = parent * joint.parentFrame * jointTransform(joint) * joint.childFrame.inverse
        }

        func pose(_ source: ScenePose) -> ColoredSceneInput.Pose {
            .init(position: source.position, rotation: SIMD4(source.rotation.imag, source.rotation.real))
        }
        input.bodies = description.bodies.enumerated().map { b, source in
            var body = ColoredSceneInput.Body(
                mass: source.mass, inertia: source.inertia, centreOfMass: source.centerOfMass, pose: pose(bodyPose[b]))
            body.kinematic = source.kinematic
            body.gravityDisabled = !source.affectedByGravity
            body.angularDamping = source.angularDamping ?? Double(solver.angularDamping)
            body.maxLinearSpeed = source.maxLinearSpeed ?? -1
            body.maxAngularSpeed = source.maxAngularSpeed ?? -1
            body.maxDepenetrationSpeed = source.maxDepenetrationSpeed ?? Double(solver.maxDepenetrationVelocity)
            return body
        }

        var bounded = false
        input.joints = try order.map { j in
            let source = description.joints[j], location = "joints[\(j)] (\(source.name))"
            let kind: ColoredSceneInput.JointKind
            var linearDofs = 0
            switch source.kind {
            case .revolute: kind = .revolute
            case .prismatic: kind = .prismatic
            case .ball: kind = .ball
            case .fixed: kind = .fixed
            case .free: kind = .free
            case .distance: kind = .distance
            case .d6(let linear, _):
                kind = .d6
                linearDofs = linear
            case .cable: throw builder.fail(.jointType, location, "a cable joint; the colored step has no elastic rods")
            }
            var joint = ColoredSceneInput.Joint(
                kind: kind, parent: source.parent ?? -1, child: source.child,
                articulation: source.isLoopClosure ? -1 : articulation[j],
                parentFrame: pose(source.parentFrame), childFrame: pose(source.childFrame))
            joint.linearDofs = linearDofs
            joint.coordinates = source.position ?? source.kind.neutralCoordinates
            joint.targetCoordinates = joint.coordinates
            joint.dofs = source.dofs.enumerated().map { k, dof in
                var packed = ColoredSceneInput.Dof(axis: dof.axis)
                packed.armature = dof.armature
                if let drive = dof.drive {
                    (packed.stiffness, packed.damping, packed.targetVelocity) = (
                        drive.stiffness, drive.damping, drive.targetVelocity
                    )
                    // A bounded drive is solved as a row within its bound.
                    if let bound = drive.maxForce {
                        packed.effort = bound
                        bounded = true
                    } else {
                        packed.effort = 1e6
                    }
                    if k < joint.targetCoordinates.count, source.kind.coordinateCount == source.kind.dofCount {
                        joint.targetCoordinates[k] = drive.targetPosition
                    }
                }
                if dof.lower.isFinite { packed.lower = dof.lower }
                if dof.upper.isFinite { packed.upper = dof.upper }
                packed.velocityLimit = dof.velocityLimit ?? 1e6
                packed.friction = dof.friction
                (packed.passiveDamping, packed.springStiffness, packed.springReference) = (
                    dof.passiveDamping, dof.passiveStiffness, dof.springReference
                )
                return packed
            }
            // A free root moves with its body's twist; the colored step starts every other joint at rest.
            if let velocity = source.velocity, velocity.contains(where: { $0 != 0 }) {
                guard source.kind == .free || source.kind == .distance, source.parent == nil else {
                    throw builder.fail(
                        .malformed, "\(location).velocity",
                        "an initial joint velocity; the colored step starts joints other than free roots at rest")
                }
                input.bodies[source.child].twist = (
                    SIMD3(velocity[0], velocity[1], velocity[2]), SIMD3(velocity[3], velocity[4], velocity[5])
                )
            }
            return joint
        }
        for (j, source) in description.joints.enumerated() {
            if let mimic = source.mimic {
                input.mimics.append(
                    .init(
                        follower: position[j], leader: position[mimic.leader], offset: mimic.offset, ratio: mimic.scale)
                )
            }
        }

        for (i, source) in description.shapes.enumerated() {
            if source.body != nil, source.geometry == .plane {
                throw builder.fail(.plane, "shapes[\(i)] (\(source.name))", "a plane on a moving body")
            }
            var shape = ColoredSceneInput.Shape(
                body: source.body ?? -1, pose: pose(source.pose), geometry: .plane, friction: source.material.friction)
            func hull(_ points: [SIMD3<Float>]) throws -> Int {
                let hull = try ConvexHullBuilder.hull(of: points)
                input.hulls.append(
                    .init(
                        vertices: hull.vertices.flatMap { [$0.x, $0.y, $0.z] },
                        facePlanes: hull.facePlanes.flatMap { [$0.x, $0.y, $0.z, $0.w] },
                        faceStart: hull.faceStart, faceVertices: hull.faceVertices))
                return input.hulls.count - 1
            }
            switch source.geometry {
            case .plane: break
            case .sphere(let radius):
                shape.geometry = .sphere
                shape.round = .init(isCapsule: false, radius: radius, halfHeight: 0)
                shape.hull = try hull(roundPoints(radius: radius, halfLength: 0))
            case let .capsule(radius, halfLength):
                shape.geometry = .capsule
                shape.round = .init(isCapsule: true, radius: radius, halfHeight: halfLength)
                shape.hull = try hull(roundPoints(radius: radius, halfLength: halfLength))
            case .box(let half):
                shape.geometry = .box
                let h = SIMD3<Float>(half)
                shape.hull = try hull(
                    (0..<8).map { SIMD3($0 & 1 == 0 ? -h.x : h.x, $0 & 2 == 0 ? -h.y : h.y, $0 & 4 == 0 ? -h.z : h.z) })
            case let .cylinder(radius, halfLength):
                shape.geometry = .cylinder
                shape.hull = try hull(CompileBuilder.prismPoints(radius: radius, halfLength: halfLength, apex: false))
            case let .cone(radius, halfLength):
                shape.geometry = .cone
                shape.hull = try hull(CompileBuilder.prismPoints(radius: radius, halfLength: halfLength, apex: true))
            case .convexHull(let given):
                shape.geometry = .convexHull
                input.hulls.append(
                    .init(
                        vertices: given.vertices.flatMap { [$0.x, $0.y, $0.z] },
                        facePlanes: given.facePlanes.flatMap { [$0.x, $0.y, $0.z, $0.w] },
                        faceStart: given.faceStart, faceVertices: given.faceVertices))
                shape.hull = input.hulls.count - 1
            }
            shape.gap = source.gap
            shape.restitution = source.material.restitution
            shape.torsionalFriction = source.material.torsionalFriction
            shape.rollingFriction = source.material.rollingFriction
            shape.contactDimension =
                source.material.rollingFriction > 0 ? 6 : (source.material.torsionalFriction > 0 ? 4 : 3)
            shape.group = source.collisionGroup
            shape.world = -1
            shape.reductionKey = [shape.friction, shape.restitution, shape.torsionalFriction, shape.rollingFriction]
            input.shapes.append(shape)
        }
        input.excludedShapePairs = description.excludedShapePairs.map { ($0.a, $0.b) }

        var options = ColoredSceneInput.Options()
        // A description's limits, friction and velocity limits are what its dofs say.
        options.jointLimits = true
        options.jointFriction = true
        options.jointVelocityLimits = true
        options.driveRows = bounded
        options.velocityLimitActivationFraction = Double(solver.velocityLimitActivationFraction)
        options.jointLimitActivationGap = Double(solver.jointLimitActivationGap)
        options.frictionAnchorBeta = Double(solver.frictionAnchorBeta)
        options.frictionCombine =
            ColoredSceneInput.CombineRule(rawValue: Int(solver.frictionCombine.rawValue)) ?? .average
        options.restitutionCombine =
            ColoredSceneInput.CombineRule(rawValue: Int(solver.restitutionCombine.rawValue)) ?? .average
        options.sharedAnchor = solver.contactSharedAnchor
        options.sharedFrictionAnchor = solver.contactFrictionSharedAnchor
        options.freeTorsionalFriction = solver.freeRigidTorsionalFriction.map(Double.init) ?? -1
        options.freeRollingFriction = solver.freeRigidRollingFriction.map(Double.init) ?? -1
        options.restitutionSpeedThreshold = Double(solver.restitutionVelocityThreshold)
        options.regularization = Double(solver.contactRegularization)
        options.warmStart = solver.contactWarmStart
        options.baumgarte = Double(solver.beta)
        options.cfm = Double(solver.cfm)
        options.relaxation = Double(solver.omega)
        options.speculativeScale = Double(solver.contactSpeculativeScale)
        options.velocityIterations = Double(solver.velocityIterations)
        options.sleeping = solver.sleepEnabled
        options.sleepLinearThreshold = Double(solver.sleepLinearSpeed)
        options.sleepAngularThreshold = Double(solver.sleepAngularSpeed)
        options.sleepQuietTime = Double(solver.sleepSteps) * description.timing.stepDuration
        input.options = options
        return input
    }

    /// The transform of a joint at its initial coordinates, from the child's joint frame to the
    /// parent's.
    private static func jointTransform(_ joint: SceneDescription.Joint) -> ScenePose {
        let q = joint.position ?? joint.kind.neutralCoordinates
        func rotation(about axis: SIMD3<Double>, by angle: Double) -> ScenePose {
            ScenePose(rotation: simd_quatd(angle: angle, axis: simd_normalize(axis)))
        }
        switch joint.kind {
        case .fixed: return .identity
        case .revolute: return rotation(about: joint.dofs[0].axis, by: q[0])
        case .prismatic: return ScenePose(position: joint.dofs[0].axis * q[0])
        case .ball: return ScenePose(rotation: simd_quatd(ix: q[0], iy: q[1], iz: q[2], r: q[3]))
        case .free, .distance:
            return ScenePose(
                position: SIMD3(q[0], q[1], q[2]), rotation: simd_quatd(ix: q[3], iy: q[4], iz: q[5], r: q[6]))
        case let .d6(linear, angular), let .cable(linear, angular):
            var transform = ScenePose.identity
            for k in 0..<linear { transform = transform * ScenePose(position: joint.dofs[k].axis * q[k]) }
            for k in linear..<linear + angular { transform = transform * rotation(about: joint.dofs[k].axis, by: q[k]) }
            return transform
        }
    }

    /// Points on a sphere, or on a capsule along Z: what its hull is built from.
    private static func roundPoints(radius: Double, halfLength: Double) -> [SIMD3<Float>] {
        let rings = 6, sides = 12
        var points: [SIMD3<Float>] = [
            SIMD3(0, 0, Float(halfLength + radius)), SIMD3(0, 0, Float(-halfLength - radius)),
        ]
        for ring in 1..<rings {
            let polar = Double.pi * Double(ring) / Double(rings)
            // The upper half sits on the top cap and the lower on the bottom one; a capsule's
            // equator ring is on both.
            let ends: [Double] =
                halfLength > 0 && ring == rings / 2
                ? [halfLength, -halfLength] : [cos(polar) >= 0 ? halfLength : -halfLength]
            for end in ends {
                for side in 0..<sides {
                    let turn = 2 * Double.pi * Double(side) / Double(sides)
                    points.append(
                        SIMD3(
                            Float(radius * sin(polar) * cos(turn)), Float(radius * sin(polar) * sin(turn)),
                            Float(end + radius * cos(polar))))
                }
            }
        }
        return points
    }
}

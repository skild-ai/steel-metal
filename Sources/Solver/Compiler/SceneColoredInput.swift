// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Scene

/// A scene description as the colored step's input (`ColoredSceneInput`): the same description
/// the serial solvers compile to a model, laid out for the step that solves one world's contacts
/// in colors. Analytic, convex hull and mesh SDF shapes keep their collision geometry.
/// Bounded shapes also supply hull bounds for the colored broad phase.
extension SceneCompiler {
    public static func coloredInput(_ source: SceneDescription) throws -> ColoredSceneInput {
        let description = source.resolvingPassthroughBodies()
        let builder = CompileBuilder(description: description, options: SceneCompileOptions())
        do { try description.validate() } catch let error as SceneDescriptionError {
            throw builder.fail(.malformed, error.path, error.message)
        }
        // A combined scene can contain different local trees. Its broad phase filters by shape
        // world. The shared prescribed body keeps one pose, twist and contact identity.
        let topology = try builder.deriveTopology()
        var input = ColoredSceneInput(name: description.name)
        input.localWorldCount = description.worldCount
        input.gravity = description.gravity
        input.localWorldGravities = description.worldGravities
        input.framesPerSecond = 1 / description.timing.frameDuration
        input.substeps = description.timing.substeps
        let solver = description.solver.options
        if !topology.loops.isEmpty && solver.requiresImmediateClosures {
            throw ColoredSceneError.unsupported(
                "closureWarmStart, closureDirectSolve and closureEigenbasis require immediate response for scenes with loops")
        }
        if solver.propagationInterval != 1 {
            throw ColoredSceneError.unsupported("propagation_interval > 1 is not supported in colored solve mode")
        }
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
        input.bodies = try description.bodies.enumerated().map { b, source in
            let effectiveGravityScale = source.gravityScale ?? (source.affectedByGravity ? 1.0 : 0.0)
            if effectiveGravityScale != 0.0 && effectiveGravityScale != 1.0 {
                throw ColoredSceneError.unsupported(
                    "body \(b) (\(source.name)) has fractional gravityScale \(effectiveGravityScale), which is not supported by the colored solver")
            }
            var body = ColoredSceneInput.Body(
                mass: source.mass, inertia: source.inertia, centreOfMass: source.centerOfMass, pose: pose(bodyPose[b]))
            body.world = source.world
            body.passthroughTwist = source.passthrough?.twist
            body.kinematic = source.kinematic
            body.sourceGravity = source.sourceGravity
            body.gravityDisabled = effectiveGravityScale == 0.0
            body.linearDamping = source.linearDamping
            body.angularDamping = source.angularDamping ?? Double(solver.angularDamping)
            body.maxLinearSpeed = source.maxLinearSpeed ?? -1
            body.maxAngularSpeed = source.maxAngularSpeed ?? -1
            body.maxDepenetrationSpeed = source.maxDepenetrationSpeed ?? Double(solver.maxDepenetrationVelocity)
            return body
        }

        var bounded = false
        input.joints = try order.map { j in
            let source = description.joints[j], location = "joints[\(j)] (\(source.name))"
            if let issue = builder.ballSpringIssue(j) { throw SceneCompileError.unsupported(issue) }
            let kind: ColoredSceneInput.JointKind
            var linearDofs = 0
            switch source.kind {
            case .revolute: kind = .revolute
            case .prismatic: kind = .prismatic
            case .ball: kind = .ball
            case .fixed: kind = .fixed
            case .free: kind = .free
            case .distance: throw builder.fail(.jointType, location, "distance joints are not supported")
            case .d6(let linear, _):
                kind = .d6
                linearDofs = linear
            case .cable(let linear, _):
                if source.isLoopClosure {
                    throw builder.fail(.loopJoint, location, "cable loop closures are not yet supported in the colored solver")
                }
                kind = .cable
                linearDofs = linear
            }
            var joint = ColoredSceneInput.Joint(
                kind: kind, parent: source.parent ?? -1, child: source.child,
                articulation: source.isLoopClosure ? -1 : articulation[j],
                parentFrame: pose(source.parentFrame), childFrame: pose(source.childFrame))
            joint.loopEnabled = source.loopEnabled
            joint.linearDofs = linearDofs
            if kind == .cable {
                if let rest = source.restPosition {
                    let qi = linearDofs == 0 ? 0 : 3
                    if rest.count >= qi + 4 {
                        let q = simd_quatd(ix: rest[qi], iy: rest[qi + 1], iz: rest[qi + 2], r: rest[qi + 3]).normalized
                        joint.cableRestRotation = SIMD4(q.imag.x, q.imag.y, q.imag.z, q.real)
                    }
                }
                joint.dahlEpsMax = source.dahlEpsMax
                joint.dahlTau = source.dahlTau
            }
            joint.coordinates = source.position ?? source.kind.neutralCoordinates
            joint.targetCoordinates = joint.coordinates
            joint.dofs = source.dofs.enumerated().map { k, dof in
                var packed = ColoredSceneInput.Dof(axis: dof.axis)
                packed.armature = dof.armature
                if let drive = dof.drive {
                    (packed.stiffness, packed.damping, packed.targetVelocity) = (
                        drive.stiffness, drive.damping, drive.targetVelocity
                    )
                    let useRow = drive.maxForce != nil && !drive.clampsExplicitEffort
                    packed.effort = drive.maxForce ?? 0
                    packed.driveAsRow = useRow
                    packed.clampsExplicitDriveEffort = drive.clampsExplicitEffort
                    bounded = bounded || (useRow && (drive.stiffness > 0 || drive.damping > 0))
                    if k < joint.targetCoordinates.count, source.kind.coordinateCount == source.kind.dofCount {
                        joint.targetCoordinates[k] = drive.targetPosition
                    }
                }
                if dof.lower.isFinite { packed.lower = dof.lower }
                if dof.upper.isFinite { packed.upper = dof.upper }
                packed.velocityLimit = dof.velocityLimit ?? 1e6
                packed.friction = dof.friction
                packed.frictionLoadCoefficient = dof.frictionLoadCoefficient
                (packed.passiveDamping, packed.springStiffness, packed.springReference) = (
                    dof.passiveDamping, dof.passiveStiffness, dof.springReference
                )
                return packed
            }
            // A free root moves with its body's twist, every other joint with its rates.
            if let velocity = source.velocity, velocity.contains(where: { $0 != 0 }) {
                if source.kind == .free, source.parent == nil {
                    let axes = source.parentFrame.rotation
                    input.bodies[source.child].twist = (
                        axes.act(SIMD3(velocity[0], velocity[1], velocity[2])),
                        axes.act(SIMD3(velocity[3], velocity[4], velocity[5])))
                } else {
                    joint.rates = velocity
                }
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

        for entry in description.mimicConstraints {
            let mimic = entry.relationship
            input.mimics.append(
                .init(follower: position[entry.follower], leader: position[mimic.leader],
                      offset: mimic.offset, ratio: mimic.scale, enabled: entry.enabled))
        }

        for (i, source) in description.shapes.enumerated() {
            let body = source.body ?? -1, friction = source.material.friction, frame = pose(source.pose)
            var shape: ColoredSceneInput.Shape
            switch source.geometry {
            case .rectangularPlane(let h):
                shape = input.box(body: body, pose: frame, halfExtents: SIMD3(h, 0), friction: friction)
            case .plane:
                shape = ColoredSceneInput.plane(pose: frame, friction: friction)
                shape.body = body
            case .sphere(let radius):
                shape = input.sphere(body: body, pose: frame, radius: radius, friction: friction)
            case .capsule(let radius, let halfLength):
                shape = input.capsule(
                    body: body, pose: frame, radius: radius, halfHeight: halfLength, friction: friction)
            case .box(let half):
                shape = input.box(body: body, pose: frame, halfExtents: half, friction: friction)
            case let .cylinder(r, h, b):
                shape = input.curved(body: body, pose: frame, kind: .cylinder, size: SIMD3(r, h, b), friction: friction)
            case let .cone(r, h):
                shape = input.curved(body: body, pose: frame, kind: .cone, size: SIMD3(r, h, 0), friction: friction)
            case let .ellipsoid(r):
                shape = input.curved(body: body, pose: frame, kind: .ellipsoid, size: r, friction: friction)
            case .meshSDF(let field):
                shape = input.meshSDF(body: body, pose: frame, field: field, friction: friction)
            case .convexHull(let given):
                shape = ColoredSceneInput.Shape(body: body, pose: frame, geometry: .convexHull, friction: friction)
                shape.hull = input.addHull(try given.collisionBoundary())
            }
            shape.sourceShape = source.sourceShape
            shape.object = source.object
            shape.sourceIndex = i
            shape.gap = source.gap
            shape.surfaceMargin = source.surfaceMargin
            shape.adhesion = source.adhesion
            shape.torsionRadius = source.minTorsionalPatchRadius
            shape.restitution = source.material.restitution
            shape.stiffness = source.material.contactStiffness
            shape.damping = source.material.contactDamping
            shape.torsionalFriction = source.material.torsionalFriction
            shape.rollingFriction = source.material.rollingFriction
            shape.contactDimension = source.material.angular.resolvedDimension
            shape.group = source.collisionGroup
            shape.world = builder.shapeWorld(source)
            input.shapes.append(shape)
        }
        input.excludedShapePairs = description.excludedShapePairs.map { ($0.a, $0.b) }

        if input.shapes.contains(where: { $0.torsionRadius > 0 }) { try SteelContactTorsion.requireFixedNormal(solver) }
        var options = ColoredSceneInput.Options(solver, stepDuration: description.timing.stepDuration)
        // A description's limits, friction and velocity limits are what its dofs say.
        options.jointLimits = true
        options.jointVelocityLimits = true
        options.driveRows = bounded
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
}

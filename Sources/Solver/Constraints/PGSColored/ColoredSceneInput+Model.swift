// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import Collision
import simd

/// A compiled model as the colored step's input: the bodies and joints the serial solvers step,
/// in the same order and frames, colliding by what the model's built-in narrow phase collides
/// (each body's shape, the ground, the static shapes). Whatever is compiled to a model can
/// therefore run in either solve mode.
extension ColoredSceneInput {
    /// - Parameters:
    ///   - state: the coordinates, rates and drive targets to start from.
    ///   - frameDuration: seconds per frame, stepped in `substeps` solver steps.
    ///   - colliders: the authored scene the model was compiled from, with the scene body of
    ///     every model body, when the model takes its contacts from that scene's colliders (a
    ///     contact producer) and not from its built-in shapes.
    public init(
        name: String, model: SteelModel, state: SteelState, options solver: SteelOptions, frameDuration: Double,
        substeps: Int, colliders: (scene: PhysicsScene, sceneBodyOfModelBody: [Int])? = nil
    ) throws {
        guard model.worldCount == 1 else {
            throw ColoredSceneError.unsupported("\(model.worldCount) worlds; it runs one")
        }
        guard model.kinematicRotations.isEmpty || colliders != nil else {
            throw ColoredSceneError.unsupported("bodies on a prescribed rotation without the scene's colliders")
        }
        if let reason = model.mimicUnsupportedReason() ?? model.passiveMaterialUnsupportedReason() {
            throw ColoredSceneError.unsupported(reason)
        }
        if solver.contactSurfaceNormalVelocity {
            throw ColoredSceneError.unsupported("contact_surface_normal_velocity is not supported: steel-metal has no surface-velocity input buffer")
        }
        if solver.scaleSaturatedDrives && solver.massMatrixInterval > 1 {
            throw ColoredSceneError.unsupported("scaleSaturatedDrives (drive_mode=\"scaled\") requires massMatrixInterval == 1")
        }
        try state.validateInput(for: model)
        self.init(name: name)
        sharedBodies = model.bodyCount
        gravity = SIMD3<Double>(model.gravity)
        framesPerSecond = 1 / frameDuration
        self.substeps = substeps
        iterations = solver.iterations

        let pose = Self.pose
        // Where the model's forward kinematics puts every body, and how it moves.
        var poseOptions = solver
        // This helper evaluates only forward kinematics.
        poseOptions.contactCompliance = false
        let states = SteelCPUSolver(model: model, options: poseOptions).worldBodyStates(state)
        let fields = model.initialArticulationGravities
        var bodyFields: [Int: SIMD3<Double>] = [:]
        for art in fields.indices {
            for joint in Int(model.articulationJointStart[art])..<Int(model.articulationJointStart[art + 1]) {
                bodyFields[Int(model.jointChild[joint])] = SIMD3<Double>(fields[art])
            }
        }
        bodies = try (0..<model.bodyCount).map { b in
            let inertia = simd_float3x3(diagonal: model.bodyInertia[b])
            var body = Body(
                mass: Double(model.bodyMass[b]),
                inertia: (0..<3).flatMap { r in (0..<3).map { c in Double(inertia[c][r]) } },
                centreOfMass: SIMD3<Double>(model.bodyCom[b]), pose: pose(states[b].pose))
            body.sourceGravity = bodyFields[b]
            if !state.bodyWrenches.isEmpty {
                let offset = 6 * b, w = state.bodyWrenches
                body.appliedWrench = .init(force: F3(w[offset], w[offset + 1], w[offset + 2]),
                                           torque: F3(w[offset + 3], w[offset + 4], w[offset + 5]))
            }
            body.passthroughTwist = model.passthroughTwists[b]
            // A body without mass is held where it is.
            body.kinematic = model.bodyMass[b] <= 0 || model.bodyMotionParameters[b].w != 0
            switch model.bodyGravityScale[b] {
            case 1: break
            case 0: body.gravityDisabled = true
            case let scale:
                throw ColoredSceneError.unsupported("body \(b)'s gravity scale of \(scale): gravity is on or off")
            }
            let parameters = model.bodyMotionParameters[b]
            body.angularDamping = Double(parameters.x >= 0 ? parameters.x : solver.angularDamping)
            body.linearDamping = Double(parameters.y)
            let speed = model.bodySpeedLimits[b]
            body.maxLinearSpeed = speed.x > 0 ? Double(speed.x) : -1
            body.maxAngularSpeed = speed.y > 0 ? Double(speed.y) : -1
            body.maxDepenetrationSpeed = Double(parameters.z > 0 ? parameters.z : solver.maxDepenetrationVelocity)
            return body
        }

        var bounded = false
        let axes = [SIMD3<Double>(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)]
        joints = try (0..<model.jointCount).map { j in
            let type = SteelJointType(rawValue: model.jointType[j])!
            let kind: JointKind
            switch type {
            case .prismatic: kind = .prismatic
            case .revolute: kind = .revolute
            case .fixed: kind = .fixed
            case .free: kind = .free
            case .ball: kind = .ball
            case .d6: kind = .d6
            case .cable: kind = .cable
            }
            let child = Int(model.jointChild[j])
            var joint = Joint(
                kind: kind, parent: Int(model.jointParent[j]), child: child,
                articulation: Int(model.jointArticulation[j]),
                parentFrame: pose(model.jointXp[j]), childFrame: pose(model.jointXc[j]))
            joint.linearDofs = type == .cable ? (model.jointIsInextensibleCable(j) ? 0 : 3) : Int(model.jointD6LinearDofCount[j])
            if type == .cable {
                if j < model.jointRestQ.count {
                    let q = model.jointRestQ[j]
                    joint.cableRestRotation = SIMD4<Double>(Double(q.imag.x), Double(q.imag.y), Double(q.imag.z), Double(q.real))
                }
                if j < model.jointDahlEpsMax.count { joint.dahlEpsMax = Double(model.jointDahlEpsMax[j]) }
                if j < model.jointDahlTau.count { joint.dahlTau = Double(model.jointDahlTau[j]) }
            }
            let firstCoordinate = Int(model.jointQStart[j]), firstDof = Int(model.jointQdStart[j])
            joint.coordinates = (firstCoordinate..<Int(model.jointQStart[j + 1])).map { Double(state.q[$0]) }
            joint.targetCoordinates = joint.coordinates
            let scalar = type.hasScalarCoordinates
            joint.dofs = try (firstDof..<Int(model.jointQdStart[j + 1])).map { d in
                let axis = type == .d6 ? SIMD3<Double>(model.jointDofAxis[d])
                    : scalar ? SIMD3<Double>(model.jointAxis[j]) : axes[(d - firstDof) % 3]
                var dof = Dof(axis: axis)
                dof.armature = Double(model.armature[d])
                (dof.stiffness, dof.damping) = (Double(model.targetKe[d]), Double(model.targetKd[d]))
                // Keep a dormant drive's effort and policy so a live gain change uses the
                // same row or augmented response as an initially active drive.
                let finite = model.effortLimit[d].isFinite
                let useRow = finite && !model.clampsExplicitDriveEffort[d]
                dof.effort = finite ? Double(model.effortLimit[d]) : 0
                dof.driveAsRow = useRow
                dof.clampsExplicitDriveEffort = model.clampsExplicitDriveEffort[d]
                bounded = bounded || (useRow && (dof.stiffness > 0 || dof.damping > 0))
                if model.limitLower[d].isFinite { dof.lower = Double(model.limitLower[d]) }
                if model.limitUpper[d].isFinite { dof.upper = Double(model.limitUpper[d]) }
                if model.velocityLimit[d].isFinite, model.velocityLimit[d] > 0 {
                    dof.velocityLimit = Double(model.velocityLimit[d])
                }
                dof.friction = Double(model.jointFriction[d])
                dof.passiveDamping = Double(model.passiveDamping[d])
                dof.springStiffness = Double(model.passiveStiffness[d])
                dof.springReference = Double(model.springReference[d])
                dof.frictionLoadCoefficient = Double(model.jointFrictionLoadCoefficient[d])
                guard scalar || type == .cable || dof.springStiffness == 0 else {
                    throw ColoredSceneError.unsupported(
                        "a passive spring on joint \(j), which is not a hinge or a slider")
                }
                dof.targetVelocity = Double(state.targetVel[d])
                if scalar { joint.targetCoordinates[d - firstDof] = Double(state.targetPos[d]) }
                return dof
            }
            // A free root starts with its body's twist, every other joint with its rates.
            let rates = (firstDof..<Int(model.jointQdStart[j + 1])).map { Double(state.qd[$0]) }
            if type == .free, model.jointParent[j] < 0 {
                if rates.contains(where: { $0 != 0 }) {
                    let angular = SIMD3<Double>(states[child].angularVelocity)
                    let arm = simd_act(simd_quatd(vector: bodies[child].pose.rotation), bodies[child].centreOfMass)
                    bodies[child].twist = (
                        SIMD3<Double>(states[child].linearVelocity) + simd_cross(angular, arm), angular
                    )
                }
            } else if type == .cable, rates.count == 6, joint.coordinates.count == 7 {
                // Serial extensible cable linear rates are at the child COM in the parent anchor
                // frame; colored kernels use the child joint-frame origin in the parent anchor frame.
                let qJoint = simd_normalize(simd_quatd(vector: SIMD4<Double>(
                    joint.coordinates[3], joint.coordinates[4], joint.coordinates[5], joint.coordinates[6])))
                let qChild = simd_quatd(vector: joint.childFrame.rotation)
                let lever = simd_act(qJoint * qChild.inverse, bodies[child].centreOfMass - joint.childFrame.position)
                let vCom = SIMD3<Double>(rates[0], rates[1], rates[2])
                let omega = SIMD3<Double>(rates[3], rates[4], rates[5])
                let vOrigin = vCom - simd_cross(omega, lever)
                joint.rates = [vOrigin.x, vOrigin.y, vOrigin.z, omega.x, omega.y, omega.z]
            } else {
                joint.rates = rates
            }
            return joint
        }

        // Loop closures. A pin between two links of one articulation, or from a link to the world,
        // is a loop joint, solved in the articulation's own coordinates; every other is a closure
        // between bodies.
        var articulationSize: [Int: Int] = [:]
        for joint in joints { articulationSize[joint.articulation, default: 0] += 1 }
        func link(_ body: Int) -> Int? {
            let articulation = Int(model.jointArticulation[model.jointChild.firstIndex(of: Int32(body))!])
            let lone =
                articulationSize[articulation] == 1
                && model.jointType[Int(model.articulationJointStart[articulation])] == SteelJointType.free.rawValue
            return lone ? nil : articulation
        }
        var loopOrder: [AuthoredLoop] = []
        for k in model.closureBodyA.indices {
            if k < model.closureIsCable.count && model.closureIsCable[k] != 0 {
                throw ColoredSceneError.unsupported("cable loop closures are not yet supported in the colored solver")
            }
            let a = Int(model.closureBodyA[k]), b = Int(model.closureBodyB[k])
            let resists = model.closureArmature[k] > 0 || model.closureDamping[k] > 0
            let weld = model.closureLockRotation[k] != 0
            let breaks = model.closureFracture[k].isFinite && model.closureFracture[k] > 0
            let anchorA = SIMD3<Double>(model.closureRA[k]), anchorB = SIMD3<Double>(model.closureRB[k])
            if model.closureHingeAxisA[k] != .zero, !breaks {
                let axis = SIMD3<Double>(1, 0, 0)
                let parent = simd_quatd(from: axis, to: SIMD3<Double>(model.closureHingeAxisA[k]))
                let child = simd_quatd(from: axis, to: SIMD3<Double>(model.closureHingeAxisB[k]))
                var hinge = Joint(
                    kind: .revolute, parent: a, child: b, articulation: -1,
                    parentFrame: Pose(position: anchorA, rotation: parent.vector),
                    childFrame: Pose(position: anchorB, rotation: child.vector))
                hinge.loopAxis = axis
                hinge.loopEnabled = model.closureIsInitiallyEnabled(k)
                loopOrder.append(.joint(joints.count))
                joints.append(hinge)
                continue
            }
            if !weld, !breaks, !resists, let articulation = link(b), a < 0 || link(a) == articulation {
                var pin = Joint(
                    kind: .ball, parent: a, child: b, articulation: -1, parentFrame: Pose(position: anchorA),
                    childFrame: Pose(position: anchorB))
                pin.loopEnabled = model.closureIsInitiallyEnabled(k)
                // A loop joint has no coordinates or rates of its own in the model's state.
                loopOrder.append(.joint(joints.count))
                joints.append(pin)
                continue
            }
            var closure = Closure(bodyA: a, bodyB: b, anchorA: anchorA, anchorB: anchorB)
            closure.weld = weld
            closure.enabled = model.closureIsInitiallyEnabled(k)
            if model.closureHingeAxisA[k] != .zero {
                closure.hingeAxes = (SIMD3<Double>(model.closureHingeAxisA[k]), SIMD3<Double>(model.closureHingeAxisB[k]))
            }
            closure.relativeInertia = Double(model.closureArmature[k])
            closure.relativeDamping = Double(model.closureDamping[k])
            let rest = model.closureRestRotation[k]
            closure.restRotation = SIMD4<Double>(SIMD4(rest.imag, rest.real))
            if breaks {
                closure.fracture = Double(model.closureFracture[k])
                closure.fractureCountsForce = model.closureFractureLinear[k] != 0
            }
            loopOrder.append(.bodies(closures.count))
            closures.append(closure)
        }
        authoredLoopOrder = loopOrder

        if !model.mimicConstraints.isEmpty {
            let owners = model.dofJoint
            for mimic in model.mimicConstraints {
                let follower = Int(owners[mimic.followerDof]), leader = Int(owners[mimic.leaderDof])
                let f = mimic.followerDof - Int(model.jointQdStart[follower])
                let l = mimic.leaderDof - Int(model.jointQdStart[leader])
                guard mimic.followerCoordinate == Int(model.jointQStart[follower]) + f,
                    mimic.leaderCoordinate == Int(model.jointQStart[leader]) + l
                else {
                    throw ColoredSceneError.unsupported("a compiled mimic with independent coordinate and DOF indices")
                }
                mimics.append(Mimic(
                    follower: follower, leader: leader, offset: Double(mimic.offset), ratio: Double(mimic.scale),
                    coordinatePair: SIMD2(Int32(f), Int32(l)), enabled: mimic.enabled))
            }
        }

        let gap = Double(solver.contactMargin) / 2
        if let colliders {
            try addColliders(
                of: colliders.scene, sceneBodyOfModelBody: colliders.sceneBodyOfModelBody, model: model, gap: gap)
        } else {
            addBuiltInShapes(of: model, gap: gap)
        }

        if solver.requiresImmediateClosures && !model.closureBodyA.isEmpty {
            throw ColoredSceneError.unsupported(
                "closureWarmStart, closureDirectSolve and closureEigenbasis require contact_response='immediate'")
        }
        if solver.propagationInterval != 1 {
            throw ColoredSceneError.unsupported("propagation_interval > 1 is not supported in colored solve mode")
        }
        if model.hasContactTorsion {
            try SteelContactTorsion.requireFixedNormal(solver)
        }
        self.options = Options(solver, stepDuration: frameDuration / Double(substeps))
        // A model's limits, joint friction and velocity limits are what its dofs say.
        self.options.jointLimits = true
        self.options.jointVelocityLimits = true
        self.options.driveRows = bounded
        self.options.closureCompliance = Double(solver.closureCompliance)
        self.options.pinchBlocks = solver.pinchBlocks
    }

    private static func pose(_ transform: Transform) -> Pose {
        Pose(
            position: SIMD3<Double>(transform.position),
            rotation: SIMD4<Double>(SIMD4(transform.rotation.imag, transform.rotation.real)))
    }

    /// A shape's contact material and gap. Shapes of one material on a body reduce together.
    private func finished(
        _ given: Shape, gap: Double, restitution: Float, torsional: Float, rolling: Float,
        raw: SteelShapeAngularMaterial? = nil, adhesion: Float = 0, torsionRadius: Float = 0
    ) -> Shape {
        var shape = given
        shape.gap = gap
        shape.adhesion = Double(adhesion)
        shape.torsionRadius = Double(torsionRadius)
        shape.restitution = Double(restitution)
        let angular = raw ?? .init(SIMD2(torsional, rolling))
        shape.torsionalFriction = Double(angular.coefficients.x)
        shape.rollingFriction = Double(angular.coefficients.y)
        shape.contactDimension = angular.resolvedDimension
        shape.group = 1
        return shape
    }

    /// What the model's built-in narrow phase collides: one shape a body at its frame, the
    /// ground, and the static shapes.
    private mutating func addBuiltInShapes(of model: SteelModel, gap: Double) {
        func built(_ shape: SteelShape, body: Int, pose: Pose, friction: Float) -> Shape? {
            switch shape {
            case .none: return nil
            case .sphere(let radius):
                return sphere(body: body, pose: pose, radius: Double(radius), friction: Double(friction))
            case .box(let half):
                return box(body: body, pose: pose, halfExtents: SIMD3<Double>(half), friction: Double(friction))
            case .capsule(let radius, let halfLength):
                return capsule(
                    body: body, pose: pose, radius: Double(radius), halfHeight: Double(halfLength),
                    friction: Double(friction))
            }
        }
        func angular(_ values: [SIMD2<Float>], _ index: Int) -> SIMD2<Float> {
            values.indices.contains(index) ? values[index] : .zero
        }
        var shapeOfBody = [Int?](repeating: nil, count: model.bodyCount)
        for b in 0..<model.bodyCount {
            guard let shape = built(model.bodyShape[b], body: b, pose: Pose(), friction: model.bodyFriction[b]) else {
                continue
            }
            shapeOfBody[b] = shapes.count
            let friction = angular(model.bodyAngularFriction, b)
            shapes.append(
                finished(
                    shape, gap: model.shapeContactGap(b).map(Double.init) ?? gap, restitution: model.bodyRestitution[b], torsional: friction.x, rolling: friction.y,
                    raw: model.builtinAngularMaterial[b], adhesion: model.bodyAdhesion.indices.contains(b) ? model.bodyAdhesion[b] : 0,
                    torsionRadius: model.bodyTorsionRadius.indices.contains(b) ? model.bodyTorsionRadius[b] : 0))
        }
        if model.groundEnabled {
            let ground = Self.plane(friction: Double(model.groundFriction))
            let friction = model.groundAngularFriction
            shapes.append(
                finished(
                    ground, gap: model.groundContactGap.map(Double.init) ?? gap, restitution: model.groundRestitution, torsional: friction.x, rolling: friction.y,
                    raw: model.builtinAngularMaterial[-1], adhesion: model.groundAdhesion, torsionRadius: model.groundTorsionRadius))
        }
        var shapeOfStatic = [Int?](repeating: nil, count: model.staticShapes.count)
        for k in model.staticShapes.indices {
            let placed = Self.pose(model.staticPoses[k])
            guard let shape = built(model.staticShapes[k], body: -1, pose: placed, friction: model.staticFriction[k])
            else { continue }
            shapeOfStatic[k] = shapes.count
            let friction = angular(model.staticAngularFriction, k)
            shapes.append(
                finished(
                    shape, gap: model.shapeContactGap(-2 - k).map(Double.init) ?? gap, restitution: model.staticRestitution[k], torsional: friction.x, rolling: friction.y,
                    raw: model.builtinAngularMaterial[-2 - k], adhesion: model.staticAdhesion.indices.contains(k) ? model.staticAdhesion[k] : 0,
                    torsionRadius: model.staticTorsionRadius.indices.contains(k) ? model.staticTorsionRadius[k] : 0
                ))
        }
        for key in model.collisionExcluded {
            if let a = shapeOfBody[Int(key >> 32)], let b = shapeOfBody[Int(key & 0xffff_ffff)] {
                excludedShapePairs.append((a, b))
            }
        }
        for key in model.collisionExcludedStatic {
            if let a = shapeOfBody[Int(key >> 32)], let b = shapeOfStatic[Int(key & 0xffff_ffff)] {
                excludedShapePairs.append((a, b))
            }
        }
    }

    /// The authored scene's colliders, each on the model body its scene body compiled to, on a
    /// body turning at a prescribed rate, or fixed in the world. A body may carry several, at
    /// their own poses.
    private mutating func addColliders(
        of scene: PhysicsScene, sceneBodyOfModelBody: [Int], model: SteelModel, gap: Double
    ) throws {
        var bodyOfSceneBody: [Int: Int] = [:]
        for (body, sceneBody) in sceneBodyOfModelBody.enumerated() { bodyOfSceneBody[sceneBody] = body }
        // A prescribed rotation is a body of its own that nothing can push: it keeps its twist.
        for rotation in model.kinematicRotations {
            var body = Body(
                mass: 0, inertia: [Double](repeating: 0, count: 9), centreOfMass: .zero,
                pose: Self.pose(rotation.initialPose))
            body.kinematic = true
            body.advancesKinematicPose = true
            body.gravityDisabled = true
            body.twist = (.zero, SIMD3<Double>(rotation.angularVelocity))
            bodyOfSceneBody[rotation.sceneBody] = bodies.count
            bodies.append(body)
        }
        usesNativeCollisionGroups = true
        let hasHulls = scene.colliders.contains { $0.convexAssetID != nil || !$0.convexHullVertices.isEmpty }
        let hullStart = hulls.count
        let geometry = try hasHulls ? scene.collisionHulls { vertices, planes, offsets, corners in
            _ = addHull(vertices: vertices, facePlanes: planes, faceStart: offsets, faceVertices: corners)
        } : nil
        var shapesOfBody: [Int: [Int]] = [:]
        for (index, collider) in scene.colliders.enumerated() where collider.collisionEnabled {
            guard scene.bodies.indices.contains(collider.body) else {
                throw ColoredSceneError.unsupported("collider \(index) has no body")
            }
            let authored = scene.bodies[collider.body]
            let hullID = geometry?.indices[index] ?? UInt32.max
            let local = collider.meshSDF == nil
                ? Transform(position: geometry?.localPositions[index] ?? collider.localPosition, rotation: collider.localRotation)
                : collider.sourceLocalPose
            let body: Int, frame: Transform
            if let moving = bodyOfSceneBody[collider.body] {
                (body, frame) = (moving, local)
            } else {
                guard authored.density == 0 else {
                    throw ColoredSceneError.unsupported(
                        "collider \(index) on scene body \(collider.body), which the model does not hold")
                }
                (body, frame) = (-1, Transform(position: authored.position, rotation: authored.rotation) * local)
            }
            let friction = Double(collider.friction), size = SIMD3<Double>(collider.size)
            var parts: [Shape] = []
            if let field = collider.meshSDF {
                parts = [meshSDF(body: body, pose: Self.pose(frame), field: field, friction: friction)]
            } else {
                switch collider.shape {
                case _ where hullID != UInt32.max:
                    var hull = Shape(body: body, pose: Self.pose(frame), geometry: .convexHull, friction: friction)
                    hull.hull = hullStart + Int(hullID)
                    parts = [hull]
                case _ where collider.isInfinitePlane:
                    var plane = Self.plane(pose: Self.pose(frame), friction: friction)
                    plane.body = body
                    parts = [plane]
                case .box:
                    parts = [box(body: body, pose: Self.pose(frame), halfExtents: size / 2, friction: friction)]
                case .sphere:
                    parts = [sphere(body: body, pose: Self.pose(frame), radius: size.x / 2, friction: friction)]
                case .capsule:
                    parts = [
                        capsule(
                            body: body, pose: Self.pose(frame), radius: size.y, halfHeight: size.x / 2, friction: friction)
                    ]
                case .cylinder, .cone, .ellipsoid:
                    parts = [curved(body: body, pose: Self.pose(frame), kind: collider.shape, size: size, friction: friction)]
                }
            }
            let angular = model.contactShapeAngularFriction.indices.contains(index)
                ? model.contactShapeAngularFriction[index] : SIMD2(collider.torsionalFriction, 0)
            let adhesiveMaterial = model.contactShapeAdhesion.indices.contains(index) ? model.contactShapeAdhesion[index] : nil
            for part in parts {
                shapesOfBody[body, default: []].append(shapes.count)
                var shape = finished(
                        part, gap: collider.contactGap.map(Double.init) ?? adhesiveMaterial.map { Double($0.y) } ?? gap, restitution: collider.restitution,
                        torsional: angular.x, rolling: angular.y, raw: model.externalAngularMaterial[index], adhesion: adhesiveMaterial?.x ?? 0,
                        torsionRadius: model.contactShapeTorsionRadius.indices.contains(index) ? model.contactShapeTorsionRadius[index] : 0)
                shape.group = Int(collider.collisionGroup)
                shape.surfaceMargin = Double(collider.surfaceMargin)
                shape.collidesWithSharedGeometry = collider.collidesWithSharedGeometry
                shape.sourceShape = model.contactShapeSources.indices.contains(index) ? model.contactShapeSources[index] : index
                shapes.append(shape)
            }
        }
        // Bodies that never collide: every shape of one with every shape of the other.
        for key in model.collisionExcluded {
            for a in shapesOfBody[Int(key >> 32)] ?? [] {
                for b in shapesOfBody[Int(key & 0xffff_ffff)] ?? [] { excludedShapePairs.append((a, b)) }
            }
        }
    }
}

import Foundation
import SteelCore
import simd

/// A compiled model as the colored step's input: the bodies and joints the serial solvers step,
/// in the same order and frames, colliding by what the model's built-in narrow phase collides
/// (each body's shape, the ground, the static shapes). Whatever is compiled to a model can
/// therefore run in either solve mode.
extension ColoredSceneInput {
    /// - Parameters:
    ///   - state: the coordinates, rates and drive targets to start from.
    ///   - frameDuration: seconds per frame, stepped in `substeps` solver steps.
    public init(
        name: String, model: SteelModel, state: SteelState, options solver: SteelOptions, frameDuration: Double,
        substeps: Int
    ) throws {
        guard model.worldCount == 1 else {
            throw ColoredSceneError.unsupported("\(model.worldCount) worlds: the colored step runs one")
        }
        guard model.kinematicRotations.isEmpty else {
            throw ColoredSceneError.unsupported("bodies on a prescribed rotation")
        }
        self.init(name: name)
        gravity = SIMD3<Double>(model.gravity)
        framesPerSecond = 1 / frameDuration
        self.substeps = substeps
        iterations = solver.iterations

        func pose(_ transform: Transform) -> Pose {
            Pose(
                position: SIMD3<Double>(transform.position),
                rotation: SIMD4<Double>(SIMD4(transform.rotation.imag, transform.rotation.real)))
        }
        // Where the model's forward kinematics puts every body, and how it moves.
        let states = SteelCPUSolver(model: model, options: solver).worldBodyStates(state)
        bodies = try (0..<model.bodyCount).map { b in
            let inertia = model.bodyInertia[b]
            var body = Body(
                mass: Double(model.bodyMass[b]),
                inertia: [Double(inertia.x), 0, 0, 0, Double(inertia.y), 0, 0, 0, Double(inertia.z)],
                centreOfMass: SIMD3<Double>(model.bodyCom[b]), pose: pose(states[b].pose))
            // A body without mass is held where it is.
            body.kinematic = model.bodyMass[b] <= 0
            switch model.bodyGravityScale[b] {
            case 1: break
            case 0: body.gravityDisabled = true
            case let scale:
                throw ColoredSceneError.unsupported("body \(b)'s gravity scale of \(scale): gravity is on or off")
            }
            body.angularDamping = Double(solver.angularDamping)
            body.maxDepenetrationSpeed = Double(solver.maxDepenetrationVelocity)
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
            }
            let child = Int(model.jointChild[j])
            var joint = Joint(
                kind: kind, parent: Int(model.jointParent[j]), child: child,
                articulation: Int(model.jointArticulation[j]),
                parentFrame: pose(model.jointXp[j]), childFrame: pose(model.jointXc[j]))
            let firstCoordinate = Int(model.jointQStart[j]), firstDof = Int(model.jointQdStart[j])
            joint.coordinates = (firstCoordinate..<Int(model.jointQStart[j + 1])).map { Double(state.q[$0]) }
            joint.targetCoordinates = joint.coordinates
            let scalar = type == .prismatic || type == .revolute
            joint.dofs = try (firstDof..<Int(model.jointQdStart[j + 1])).map { d in
                var dof = Dof(axis: scalar ? SIMD3<Double>(model.jointAxis[j]) : axes[(d - firstDof) % 3])
                dof.armature = Double(model.armature[d])
                (dof.stiffness, dof.damping) = (Double(model.targetKe[d]), Double(model.targetKd[d]))
                // A finite effort bounds the drive, which is then solved as a row.
                if model.effortLimit[d].isFinite {
                    dof.effort = Double(model.effortLimit[d])
                    bounded = bounded || dof.stiffness > 0 || dof.damping > 0
                } else {
                    dof.effort = 1e6
                }
                if model.limitLower[d].isFinite { dof.lower = Double(model.limitLower[d]) }
                if model.limitUpper[d].isFinite { dof.upper = Double(model.limitUpper[d]) }
                if model.velocityLimit[d].isFinite, model.velocityLimit[d] > 0 {
                    dof.velocityLimit = Double(model.velocityLimit[d])
                }
                dof.friction = Double(model.jointFriction[d])
                dof.passiveDamping = Double(model.passiveDamping[d])
                // The model's passive springs rest at zero.
                dof.springStiffness = Double(model.passiveStiffness[d])
                guard scalar || dof.springStiffness == 0 else {
                    throw ColoredSceneError.unsupported(
                        "a passive spring on joint \(j), which is not a hinge or a slider")
                }
                dof.targetVelocity = Double(state.targetVel[d])
                if scalar { joint.targetCoordinates[d - firstDof] = Double(state.targetPos[d]) }
                return dof
            }
            // A free root starts with its body's twist; the colored step starts every other joint at rest.
            let moving = (firstDof..<Int(model.jointQdStart[j + 1])).contains { state.qd[$0] != 0 }
            if moving {
                guard type == .free, model.jointParent[j] < 0 else {
                    throw ColoredSceneError.unsupported("an initial rate on joint \(j): only free roots start moving")
                }
                let angular = SIMD3<Double>(states[child].angularVelocity)
                let arm = simd_act(simd_quatd(vector: bodies[child].pose.rotation), bodies[child].centreOfMass)
                bodies[child].twist = (SIMD3<Double>(states[child].linearVelocity) + simd_cross(angular, arm), angular)
            }
            return joint
        }

        // Loop closures: a pin between two links of one articulation, or to the world.
        for k in model.closureBodyA.indices {
            let a = Int(model.closureBodyA[k]), b = Int(model.closureBodyB[k])
            guard model.closureLockRotation[k] == 0 else {
                throw ColoredSceneError.unsupported("a weld closing a loop (closure \(k))")
            }
            guard model.closureFracture[k] <= 0 || !model.closureFracture[k].isFinite else {
                throw ColoredSceneError.unsupported("a loop closure that breaks (closure \(k))")
            }
            var pin = Joint(
                kind: .ball, parent: a, child: b, articulation: -1,
                parentFrame: Pose(position: SIMD3<Double>(model.closureRA[k])),
                childFrame: Pose(position: SIMD3<Double>(model.closureRB[k])))
            pin.dofs = axes.map { Dof(axis: $0) }
            joints.append(pin)
        }

        // Shapes: one a body at its frame, the ground, the static shapes.
        let gap = Double(solver.contactMargin) / 2
        func finished(_ given: Shape, restitution: Float, angular: SIMD2<Float>?) -> Shape {
            var shape = given
            shape.gap = gap
            shape.restitution = Double(restitution)
            shape.torsionalFriction = Double(angular?.x ?? 0)
            shape.rollingFriction = Double(angular?.y ?? 0)
            shape.contactDimension = shape.rollingFriction > 0 ? 6 : (shape.torsionalFriction > 0 ? 4 : 3)
            shape.group = 1
            shape.reductionKey = [shape.friction, shape.restitution, shape.torsionalFriction, shape.rollingFriction]
            return shape
        }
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
        var shapeOfBody = [Int?](repeating: nil, count: model.bodyCount)
        for b in 0..<model.bodyCount {
            guard let shape = built(model.bodyShape[b], body: b, pose: Pose(), friction: model.bodyFriction[b]) else {
                continue
            }
            shapeOfBody[b] = shapes.count
            let angular = model.bodyAngularFriction.indices.contains(b) ? model.bodyAngularFriction[b] : nil
            shapes.append(finished(shape, restitution: model.bodyRestitution[b], angular: angular))
        }
        if model.groundEnabled {
            let ground = Self.plane(friction: Double(model.groundFriction))
            shapes.append(finished(ground, restitution: model.groundRestitution, angular: model.groundAngularFriction))
        }
        var shapeOfStatic = [Int?](repeating: nil, count: model.staticShapes.count)
        for k in model.staticShapes.indices {
            guard
                let shape = built(
                    model.staticShapes[k], body: -1, pose: pose(model.staticPoses[k]), friction: model.staticFriction[k]
                )
            else { continue }
            shapeOfStatic[k] = shapes.count
            let angular = model.staticAngularFriction.indices.contains(k) ? model.staticAngularFriction[k] : nil
            shapes.append(finished(shape, restitution: model.staticRestitution[k], angular: angular))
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

        self.options = Options(solver, stepDuration: frameDuration / Double(substeps))
        // A model's limits, joint friction and velocity limits are what its dofs say.
        self.options.jointLimits = true
        self.options.jointFriction = true
        self.options.jointVelocityLimits = true
        self.options.driveRows = bounded
    }
}

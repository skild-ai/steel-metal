import Foundation
import SteelMetal
import SteelSceneIO

/// A Newton scene folder as the colored step's input. The folder is Newton's own model, which is
/// what the colored step solves, so nothing is approximated: bodies, joints, shapes and their
/// hulls go over as exported, and the `solver` block's options by their Steel names.
extension ColoredSceneInput {
    public init(newtonScene scene: SteelScene) throws {
        self.init(name: scene.folder.lastPathComponent)
        let document = scene.document, bodies = scene.bodies, joints = scene.joints
        gravity = document.gravity.simd
        framesPerSecond = document.fps
        substeps = document.substeps
        iterations = document.iterations
        options = try Options(newtonSolver: scene.solver)
        let augmentedDrives = !options.driveRows


        func pose(_ transform: SceneTransform) -> Pose {
            Pose(position: transform.position, rotation: transform.rotation)
        }
        self.bodies = (0..<bodies.count).map { b in
            var body = Body(
                mass: bodies.mass[b], inertia: bodies.inertia[b].m, centreOfMass: bodies.com[b].simd,
                pose: pose(bodies.q[b]))
            if let twists = bodies.twist, twists.indices.contains(b) {
                body.twist = (twists[b].linear, twists[b].angular)
            }
            body.kinematic = bodies.isKinematic(b)
            body.gravityDisabled = !bodies.hasGravity(b)
            body.linearDamping = element(bodies.linearDamping, b) ?? 0
            body.angularDamping = (element(bodies.angularDamping, b) ?? nil) ?? 0.05
            body.maxLinearSpeed = (element(bodies.maxLinearVelocity, b) ?? nil) ?? -1
            body.maxAngularSpeed = (element(bodies.maxAngularVelocity, b) ?? nil) ?? -1
            body.maxDepenetrationSpeed = (element(bodies.maxDepenetrationVelocity, b) ?? nil) ?? -1
            return body
        }

        self.joints = try (0..<joints.count).map { j in
            guard let kind = JointKind(rawValue: joints.type[j]) else {
                throw ColoredSceneError.unsupported("joint type \(joints.kind(j).newtonName)")
            }
            var joint = Joint(
                kind: kind, parent: joints.parent[j], child: joints.child[j], articulation: joints.articulation[j],
                parentFrame: pose(joints.xP[j]), childFrame: pose(joints.xC[j]))
            joint.loopEnabled = element(joints.enabled, j) ?? true
            if joint.articulation >= 0 && !joint.loopEnabled {
                throw ColoredSceneError.unsupported("disabling an articulation tree joint")
            }
            joint.linearDofs = element(joints.dofDim, j)?.linear ?? 0
            joint.dofs = joints.dofRange(j).map { d in
                var dof = Dof(axis: joints.axis[d].simd)
                dof.armature = joints.armature[d]
                (dof.stiffness, dof.damping, dof.effort) = (joints.ke[d], joints.kd[d], joints.effort[d])
                dof.clampsExplicitDriveEffort = augmentedDrives
                (dof.lower, dof.upper, dof.velocityLimit) = (joints.lower[d], joints.upper[d], joints.velLimit[d])
                dof.friction = joints.friction[d]
                dof.frictionLoadCoefficient = joints.frictionLoadCoefficient(dof: d)
                dof.passiveDamping = joints.passiveDamping(dof: d)
                dof.springStiffness = joints.springStiffness(dof: d)
                dof.springReference = joints.springRef(dof: d)
                dof.targetVelocity = joints.targetQd(dof: d)
                return dof
            }
            joint.coordinates = Array(joints.q[joints.coordRange(j)])
            if let rates = joints.qd, rates.count == joints.dofCount {
                joint.rates = Array(rates[joints.dofRange(j)])
            }
            joint.targetCoordinates = Array((joints.targetQ ?? joints.q)[joints.coordRange(j)])
            return joint
        }
        // Legacy equality rows replace joint-owned mimics on the same follower.
        let legacyMimics = document.mimics ?? []
        let legacyFollowers = Set(legacyMimics.map(\.follower))
        for j in 0..<joints.count where !legacyFollowers.contains(j) {
            if let (leader, coefficients) = joints.mimic(of: j) {
                mimics.append(Mimic(follower: j, leader: leader, offset: coefficients.c0, ratio: coefficients.c1))
            }
        }
        for mimic in legacyMimics {
            mimics.append(Mimic(
                follower: mimic.follower, leader: mimic.leader, offset: mimic.c0, ratio: mimic.c1, enabled: mimic.enabled))
        }

        hulls = scene.hulls.map { hull in
            Hull(
                vertices: hull.vertices.flatMap { [$0.x, $0.y, $0.z] },
                facePlanes: hull.facePlanes.flatMap { [$0.x, $0.y, $0.z, $0.w] },
                faceStart: hull.faceStart, faceVertices: hull.faceVertices)
        }
        // The shapes that collide: planes, and everything with a hull.
        var collisionIndex: [Int: Int] = [:]
        for (i, source) in scene.shapes.enumerated() where source.isPlane || scene.shapeHull[i] != nil {
            guard let geometry = source.isPlane ? Geometry.plane : Geometry(rawValue: source.type) else {
                throw ColoredSceneError.unsupported("shape \(i)'s geometry type \(source.type)")
            }
            collisionIndex[i] = shapes.count
            var shape = Shape(body: source.body, pose: pose(source.xf), geometry: geometry, friction: source.mu)
            shape.hull = scene.shapeHull[i]
            if let primitive = source.prim, primitive.kind == 1 || primitive.kind == 2 {
                shape.round = Round(isCapsule: primitive.kind == 2, radius: primitive.r, halfHeight: primitive.h)
            }
            shape.gap = source.resolvedGap
            shape.adhesion = source.adhesion ?? 0
            shape.restitution = source.restitution ?? 0
            shape.torsionalFriction = source.muTorsional ?? 0
            shape.rollingFriction = source.muRolling ?? 0
            shape.contactDimension = source.resolvedCondim
            shape.stiffness = source.ke ?? 0
            shape.damping = source.kd ?? 0
            shape.torsionRadius = source.torsionRadius ?? 0
            shape.group = source.resolvedGroup
            shape.world = source.resolvedWorld
            // A value the export leaves out is not the same material as one it writes as zero.
            shape.reductionKey = [
                source.mu, source.restitution, source.muTorsional, source.muRolling, source.ke, source.kd,
                source.condim.map(Double.init), source.torsionRadius,
            ]
            shapes.append(shape)
        }
        for pair in document.filters {
            if let a = collisionIndex[pair.a], let b = collisionIndex[pair.b] { excludedShapePairs.append((a, b)) }
        }

        if options.propagationSameArticulationRows && shapes.contains(where: { $0.torsionRadius > 0 })
            && scene.solver.bool("contact_torsion_device") != true
        {
            throw ColoredSceneError.unsupported("solver.contact_torsion_device must be enabled for propagation contact torsion")
        }
        let held = document.targetsHeld ?? false
        if document.targetFrames != 0 || document.driven != 0 || document.integralCount != 0 || held {
            var targets = BakedTargets(
                frames: document.targetFrames, driven: document.driven, values: scene.targets.values)
            targets.held = held
            targets.integralCount = document.integralCount
            bakedTargets = targets
        }
        if let control = document.control, control["type"]?.stringValue == "fader" {
            self.control = FaderControl(
                faderCoordinate: control["fader_q"]?.intValue ?? -1, wheelDof: control["wheel_v"]?.intValue ?? -1,
                travel: control["travel"]?.doubleValue ?? .nan, maxSpeed: control["max_speed"]?.doubleValue ?? .nan)
        }
        switch scene.rendering.document.mouseDrag {
        case .some(.none): dragging = .none
        case .some(.all): dragging = .all
        default: dragging = .undriven
        }
    }
}

extension ColoredSceneInput.Options {
    /// The options of a scene folder's `solver` block, by their Steel names. A name with a value
    /// the colored step does not implement is an error.
    init(newtonSolver solver: SceneSolverOptions) throws {
        self.init()
        func value(_ key: String) -> JSONValue? {
            guard let value = solver.raw[key], !value.isNull else { return nil }
            return value
        }
        // Switched on: present, and not false, zero or empty text.
        func isOn(_ key: String) -> Bool {
            switch value(key) {
            case nil: return false
            case .bool(let flag)?: return flag
            case .number(let number)?: return number != 0
            case .string(let text)?: return !text.isEmpty
            default: return true
            }
        }
        func number(_ key: String, or fallback: Double) throws -> Double {
            switch value(key) {
            case nil: return fallback
            case .number(let number)?: return number
            case .bool(let flag)?: return flag ? 1 : 0
            default: throw ColoredSceneError.unsupported("solver.\(key), which is not a number")
            }
        }
        func choice<Rule: RawRepresentable>(_ key: String, _ names: [String], default fallback: Rule) throws -> Rule
        where Rule.RawValue == Int {
            guard let given = value(key) else { return fallback }
            guard let index = names.firstIndex(of: given.stringValue ?? ""), let rule = Rule(rawValue: index) else {
                throw ColoredSceneError.unsupported("solver.\(key) = \(given.stringValue ?? "\(given)")")
            }
            return rule
        }
        func capacity(_ key: String) throws -> Int? {
            guard value(key) != nil else { return nil }
            let number = try number(key, or: 0)
            guard number == number.rounded(), abs(number) <= Double(1 << 30) else {
                throw ColoredSceneError.unsupported("solver.\(key) = \(number): a capacity is a whole number")
            }
            return Int(number)
        }

        // Contacts are colored in contact order, once per detection; the other order Steel offers
        // (longest first, by row count) needs the rows, which change every substep.
        if let order = value("propagation_color_order"), order.stringValue != "contact" {
            throw ColoredSceneError.unsupported("solver.propagation_color_order = \(order.stringValue ?? "\(order)")")
        }
        for (key, standard) in [
            ("enable_bilateral_preelimination", 0.0),
            ("update_mass_matrix_interval", 1.0),
        ] {
            if value(key) != nil, try number(key, or: standard) != standard {
                throw ColoredSceneError.unsupported("solver.\(key) = \(value(key)!)")
            }
        }

        jointLimits = isOn("enable_joint_limits")
        jointFriction = isOn("enable_joint_friction")
        jointVelocityLimits = isOn("enable_joint_velocity_limits")
        fusedVelocityLimits = value("fuse_joint_velocity_limits") == nil || isOn("fuse_joint_velocity_limits")
        velocityLimitActivationFraction = try number("velocity_limit_activation_fraction", or: 0)
        jointLimitActivationGap =
            value("joint_limit_activation_gap") == nil ? nil : try number("joint_limit_activation_gap", or: 0)
        if let mode = value("drive_mode") {
            switch mode.stringValue {
            case "augmented": driveRows = false
            case "rows": driveRows = true
            default: throw ColoredSceneError.unsupported("solver.drive_mode = \(mode)")
            }
        }
        activeVelocityDrives = value("velocity_drive_mode")?.stringValue == "active"

        frictionMode = try choice(
            "friction_mode", ["fixed_normal", "bisection", "bisection_desaxce", "coulomb_newton"], default: .fixedNormal
        )
        let combineRules = ["average", "min", "multiply", "max"]
        frictionCombine = try choice("friction_combine", combineRules, default: .average)
        restitutionCombine = try choice("restitution_combine", combineRules, default: .average)
        frictionAnchorBeta = value("friction_anchor_beta") == nil ? nil : try number("friction_anchor_beta", or: 0)
        sharedAnchor = isOn("contact_shared_anchor")
        sharedFrictionAnchor = isOn("contact_friction_shared_anchor")
        frictionScale = try number("contact_friction_scale", or: 1)
        frictionPositionIterations = try number("contact_friction_position_iterations", or: -1)
        frictionGapMax = try number("contact_friction_gap_max", or: 1e30)
        articulatedAngularFriction = isOn("enable_torsional_rolling_friction")
        pyramidalAngularCone = value("torsional_rolling_friction_cone")?.stringValue == "pyramidal"
        angularFrictionCreepSpeed = try number("torsional_rolling_friction_creep_speed", or: 0)
        freeTorsionalFriction = try number("free_rigid_torsional_friction", or: -1)
        freeRollingFriction = try number("free_rigid_rolling_friction", or: -1)

        restitution = value("enable_restitution") == nil || isOn("enable_restitution")
        restitutionSpeedThreshold = try number("restitution_velocity_threshold", or: 0.5)
        compliance = isOn("contact_compliance")
        regularization = try number("contact_regularization", or: 0)
        warmStart = isOn("contact_warmstart")
        warmStartDecay = try number("contact_warmstart_decay", or: 1)
        baumgarte = try number("baumgarte", or: 0.2)
        cfm = try number("cfm", or: 1e-6)
        relaxation = try number("relaxation", or: 1)
        speculativeScale = try number("contact_speculative_scale", or: 1)
        gapGate = try number("contact_gap_gate", or: 1e30)
        bodyPairCellSize = try number("body_pair_cell_size", or: 0.06)

        momentum = isOn("nesterov_momentum")
        propagationSameArticulationRows = try number("propagation_same_articulation_rows", or: 0) != 0
        if propagationSameArticulationRows {
            let coloredMode = value("solve_mode")?.stringValue == "colored"
                || value("contact_response")?.stringValue == "propagation_colored"
            let response = value("articulated_contact_response")?.stringValue ?? (coloredMode ? "propagation" : nil)
            guard response == "propagation" || response == "propagation_colored" else {
                throw ColoredSceneError.unsupported("solver.propagation_same_articulation_rows requires propagation")
            }
        }
        contactsThenJoints = value("row_schedule")?.stringValue == "contact_then_internal"
        velocityIterations = try number("velocity_iterations", or: 0)

        sleeping = isOn("enable_sleeping")
        sleepRequiresPhysicalSupport = true
        sleepLinearThreshold = try number("sleep_linear_threshold", or: 0.05)
        sleepAngularThreshold = try number("sleep_angular_threshold", or: 0.15)
        sleepQuietTime = try number("sleep_quiet_time", or: 0.5)

        let keys = ColoredScenePacker.Capacities.sceneKeys
        maxPairs = try capacity(keys.pairs)
        maxContacts = try capacity(keys.contacts)
        maxBodyPairs = try capacity(keys.units)
        maxArticulationRows = try capacity(keys.articulationRows)
        sequenced = value("wide_solve") == nil ? nil : isOn("wide_solve")
    }
}

extension ColoredScenePacker {
    /// Packs a Newton scene folder for the colored step.
    /// Packs a scene folder, as `worlds` copies side by side when there are more than one
    /// (`ColoredSceneInput.replicated`).
    public static func pack(sceneFolder: URL, worlds: Int = 1, spacing: Double? = nil) throws -> ColoredPackedScene {
        try pack(
            ColoredSceneInput(newtonScene: SteelScene.load(from: sceneFolder)).replicated(
                worlds: worlds, spacing: spacing))
    }
}

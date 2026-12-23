// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Geometry
import Scene
import Solver

/// A Newton scene folder as the colored step's input. The folder is Newton's own model, which is
/// what the colored step solves, so nothing is approximated: bodies, joints, shapes and their
/// hulls go over as exported, and the `solver` block's options by their Steel names.
extension ColoredSceneInput {
    public init(newtonScene scene: SteelScene) throws {
        try self.init(newtonScene: scene, responseOverride: nil)
    }

    package init(newtonScene scene: SteelScene, responseOverride: SteelArticulatedContactResponse?) throws {
        guard !scene.requiresImmediateClosures else {
            throw ColoredSceneError.unsupported(
                "closureWarmStart, closureDirectSolve and closureEigenbasis require immediate response for scenes with loops")
        }
        self.init(name: scene.folder.lastPathComponent)
        let document = scene.document, bodies = scene.bodies, joints = scene.joints
        localWorldCount = max(document.worlds?.count ?? 1, 1)
        gravity = document.gravity.simd
        localWorldGravities = document.worlds?.gravity?.map(\.simd) ?? []
        framesPerSecond = document.fps
        substeps = document.substeps
        if let count = scene.solver.integer("iterations"), count != document.iterations {
            throw ColoredSceneError.unsupported("solver.iterations differs from the top-level iterations")
        }
        iterations = document.iterations
        var solver = scene.solver
        if let responseOverride {
            solver.raw["solve_mode"] = .string("colored")
            solver.raw["articulated_contact_response"] = .string(responseOverride.rawValue)
        }
        options = try Options(newtonSolver: solver)
        try scene.validateTorsionDevice(propagation: true)
        let augmentedDrives = !options.driveRows
        let jointFrictionEnabled = scene.solver.bool("enable_joint_friction") ?? false
        let articulatedAngularEnabled = scene.solver.bool("enable_torsional_rolling_friction") ?? false


        func pose(_ transform: SceneTransform) -> Pose {
            Pose(position: transform.position, rotation: transform.rotation)
        }
        let attached = Set((0..<joints.count).filter { joints.articulation[$0] >= 0 }.map { joints.child[$0] })
        self.bodies = (0..<bodies.count).map { b in
            var body = Body(
                mass: bodies.mass[b], inertia: bodies.inertia[b].m, centreOfMass: bodies.com[b].simd,
                pose: pose(bodies.q[b]))
            if let twists = bodies.twist, twists.indices.contains(b) {
                body.twist = (twists[b].linear, twists[b].angular)
            }
            body.world = document.worlds?.body[b] ?? 0
            if !attached.contains(b) {
                let twist = bodies.initialTwist(b)
                body.passthroughTwist = .init(linear: SIMD3<Float>(twist.linear), angular: SIMD3<Float>(twist.angular))
                body.twist = nil
            }
            body.kinematic = bodies.isKinematic(b) || body.passthroughTwist != nil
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
            if kind == .cable {
                if joint.articulation < 0 {
                    throw ColoredSceneError.unsupported("cable loop closures in the colored solver")
                }
                if let q0 = joints.restQ, q0.count == joints.q.count {
                    let cr = joints.coordRange(j)
                    let qi = cr.lowerBound + (joint.linearDofs == 0 ? 0 : 3)
                    if qi + 3 < cr.upperBound {
                        let q = simd_quatd(ix: q0[qi], iy: q0[qi + 1], iz: q0[qi + 2], r: q0[qi + 3]).normalized
                        joint.cableRestRotation = SIMD4(q.imag.x, q.imag.y, q.imag.z, q.real)
                    }
                }
                joint.dahlEpsMax = element(joints.dahlEpsMax, j) ?? 0
                joint.dahlTau = element(joints.dahlTau, j) ?? 0
            }
            joint.dofs = joints.dofRange(j).map { d in
                var dof = Dof(axis: joints.axis[d].simd)
                dof.armature = joints.armature[d]
                (dof.stiffness, dof.damping, dof.effort) = (joints.ke[d], joints.kd[d], joints.effort[d])
                dof.clampsExplicitDriveEffort = augmentedDrives
                (dof.lower, dof.upper, dof.velocityLimit) = (joints.lower[d], joints.upper[d], joints.velLimit[d])
                dof.friction = jointFrictionEnabled ? joints.friction[d] : 0
                dof.frictionLoadCoefficient = jointFrictionEnabled ? joints.frictionLoadCoefficient(dof: d) : 0
                dof.passiveDamping = joints.passiveDamping(dof: d)
                dof.springStiffness = joints.springStiffness(dof: d)
                dof.springReference = joints.springRef(dof: d)
                dof.targetVelocity = joints.targetQd(dof: d)
                return dof
            }
            joint.coordinates = Array(joints.q[joints.coordRange(j)])
            if let rates = joints.qd, rates.count == joints.dofCount {
                let local = Array(rates[joints.dofRange(j)])
                joint.rates = local
                if kind == .free, joints.parent[j] < 0 {
                    let axes = simd_quatd(vector: joint.parentFrame.rotation)
                    self.bodies[joints.child[j]].twist = (
                        axes.act(SIMD3(local[0], local[1], local[2])), axes.act(SIMD3(local[3], local[4], local[5])))
                }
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

        for hull in scene.hulls { addHull(try hull.collisionBoundary()) }
        // The shapes that collide: planes, and everything with a hull or triangle mesh. A triangle
        // mesh without its triangles collides as its hull, which is recorded.
        if let issue = scene.hullOnlyMeshIssue { issues.append(issue) }
        var meshSDFs = NewtonMeshSDFCache()
        var collisionIndex: [Int: Range<Int>] = [:]
        var articulationJointCounts: [Int: Int] = [:]
        for j in 0..<joints.count where joints.articulation[j] >= 0 {
            articulationJointCounts[joints.articulation[j], default: 0] += 1
        }
        var articulatedBodies = Set<Int>()
        for j in 0..<joints.count where joints.articulation[j] >= 0 {
            let singleFreeRoot =
                articulationJointCounts[joints.articulation[j]] == 1
                && joints.kind(j) == .free && joints.parent[j] < 0
            if !singleFreeRoot { articulatedBodies.insert(joints.child[j]) }
        }
        for (i, source) in scene.shapes.enumerated() where source.isPlane || scene.shapeHull[i] != nil || scene.shapeMesh[i] != nil {
            let first = shapes.count
            var shape: Shape
            if source.geoType == .mesh, scene.shapeMesh[i] != nil {
                let field: MeshSDF
                do {
                    field = try meshSDFs.field(forShape: i, in: scene)!
                } catch {
                    throw ColoredSceneError.unsupported("shape \(i)'s mesh SDF could not be cooked: \(error)")
                }
                shape = meshSDF(body: source.body, pose: pose(source.xf), field: field, friction: source.mu)
            } else {
                guard let geometry = source.isPlane ? Geometry.plane : Geometry(rawValue: source.type) else {
                    throw ColoredSceneError.unsupported("shape \(i)'s geometry type \(source.type)")
                }
                shape = Shape(body: source.body, pose: pose(source.xf), geometry: geometry, friction: source.mu)
                shape.hull = scene.shapeHull[i]
                if let h = source.planeHalfExtents {
                    shape = box(body: source.body, pose: shape.pose, halfExtents: SIMD3(h, 0), friction: source.mu)
                }
                shape.curvedScale = scene.curvedScale(ofShape: i)
                if let primitive = source.prim, primitive.kind == 1 || primitive.kind == 2 {
                    shape.round = Round(isCapsule: primitive.kind == 2, radius: primitive.r, halfHeight: primitive.h)
                }
            }
            shape.object = scene.rendering.document.shapeStyles[i].object
            shape.sourceIndex = i
            shape.gap = source.resolvedGap
            shape.surfaceMargin = source.margin ?? 0
            shape.adhesion = source.adhesion ?? 0
            shape.restitution = source.restitution ?? 0
            shape.torsionalFriction = source.muTorsional ?? 0
            shape.rollingFriction = source.muRolling ?? 0
            var contactDim = source.resolvedCondim
            if articulatedAngularEnabled, source.body >= 0, articulatedBodies.contains(source.body),
                shape.torsionalFriction > 0 || shape.rollingFriction > 0, contactDim < 4
            {
                contactDim = 6
            }
            shape.contactDimension = contactDim
            shape.stiffness = source.ke ?? 0
            shape.damping = source.kd ?? 0
            shape.torsionRadius = source.torsionRadius ?? 0
            shape.group = source.resolvedGroup
            shape.world = source.resolvedWorld
            // A value the export leaves out is not the same material as one it writes as zero.
            shape.authoredMaterial = ColoredMaterialKey(
                friction: source.mu, restitution: source.restitution, torsionalFriction: source.muTorsional,
                rollingFriction: source.muRolling, contactDimension: source.condim.map(Double.init),
                adhesion: shape.adhesion, torsionRadius: source.torsionRadius, other: [source.ke, source.kd])
            shapes.append(shape)
            collisionIndex[i] = first..<shapes.count
        }
        for pair in document.filters {
            if let first = collisionIndex[pair.a], let second = collisionIndex[pair.b] {
                for a in first { for b in second { excludedShapePairs.append((a, b)) } }
            }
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
        // An option Steel does not provide: its Newton default is accepted, any other value is not.
        func requireDefault(_ key: String, _ fallback: SteelDefaults.Value) throws {
            guard let given = value(key) else { return }
            guard SteelDefaults.matches(given, fallback) else {
                throw ColoredSceneError.unsupported("solver.\(key) = \(given.stringValue ?? "\(given)") is not supported (only the default)")
            }
        }

        let (solveMode, response) = solver.newtonSelectors
        guard solveMode == "colored" || solveMode == "serial" else { throw ColoredSceneError.unsupported("solver.solve_mode = " + solveMode) }
        let coloredMode = solveMode == "colored"
        guard response == "propagation" || (response == "immediate" && !coloredMode) else {
            throw ColoredSceneError.unsupported("solver.articulated_contact_response = " + response + " for " + solveMode)
        }
        // `propagation_color_order` is accepted and ignored: every colored scene colors its
        // contacts the same way.
        try requireDefault("enable_bilateral_preelimination", .bool(false))
        try requireDefault("bilateral_preelimination_include_mimics", .bool(true))
        try requireDefault("propagation_same_articulation_rows", .bool(false))

        // warn_constraint_overflow is accepted and ignored: the overflow flags report overflow.
        let dense = try capacity("articulation_constraint_max"), free = try capacity("free_body_constraint_max")
        let propagation = try capacity("propagation_constraint_max")
        if propagation != nil && response != "propagation" {
            throw ColoredSceneError.unsupported("solver.propagation_constraint_max requires the propagation contact response")
        }
        if dense != nil || free != nil || propagation != nil {
            guard [dense, free, propagation].compactMap({ $0 }).allSatisfy({ $0 > 0 && $0 <= Int(UInt16.max) }) else {
                throw ColoredSceneError.unsupported("constraint capacities must be positive packed row counts")
            }
            constraintFamilies = SteelConstraintFamilyLimits(articulation: dense ?? 32, freeBody: free ?? 512,
                propagation: propagation)
        }
        // `deterministic` is accepted and ignored: every run repeats bit for bit.
        massMatrixInterval = try capacity("update_mass_matrix_interval") ?? 1
        guard massMatrixInterval >= 1 else { throw ColoredSceneError.unsupported("update_mass_matrix_interval must be >= 1") }
        jointLimits = isOn("enable_joint_limits")
        jointVelocityLimits = isOn("enable_joint_velocity_limits")
        fusedVelocityLimits = value("fuse_joint_velocity_limits") == nil || isOn("fuse_joint_velocity_limits")
        velocityLimitActivationFraction = try number("velocity_limit_activation_fraction", or: 0)
        jointLimitActivationGap =
            value("joint_limit_activation_gap") == nil ? nil : try number("joint_limit_activation_gap", or: 0)
        if let mode = value("drive_mode") {
            switch mode.stringValue {
            case "augmented": driveRows = false; scaleSaturatedDrives = false
            case "scaled":
                guard massMatrixInterval == 1 else {
                    throw ColoredSceneError.unsupported("solver.drive_mode = \"scaled\" requires update_mass_matrix_interval = 1")
                }
                driveRows = false; scaleSaturatedDrives = true
            case "rows": driveRows = true; scaleSaturatedDrives = false
            default: throw ColoredSceneError.unsupported("solver.drive_mode = \(mode)")
            }
        }
        try requireDefault("velocity_drive_mode", .string("freeze"))

        let rawFrictionMode = value("friction_mode")?.stringValue
        if let mode = value("friction_mode") {
            switch mode.stringValue {
            case "patch", "fixed_normal": frictionMode = .patch
            case "point": frictionMode = .point
            case "bisection": frictionMode = .bisection
            case "bisection_desaxce": frictionMode = .bisectionDeSaxce
            case "coulomb_newton": frictionMode = .coulombNewton
            default: throw ColoredSceneError.unsupported("solver.friction_mode = \(mode.stringValue ?? "\(mode)")")
            }
        }
        let combineRules = ["average", "min", "multiply", "max"]
        frictionCombine = try choice("friction_combine", combineRules, default: .average)
        restitutionCombine = try choice("restitution_combine", combineRules, default: .average)
        if value("friction_anchor_beta") != nil {
            let beta = try number("friction_anchor_beta", or: 0)
            guard beta.isFinite && beta >= 0 else {
                throw ColoredSceneError.unsupported("solver.friction_anchor_beta must be finite and non-negative")
            }
            if rawFrictionMode == nil || rawFrictionMode == "fixed_normal" {
                frictionMode = beta == 0 ? .point : .patch
            } else if rawFrictionMode == "point" {
                guard beta == 0 else {
                    throw ColoredSceneError.unsupported("point friction conflicts with positive friction_anchor_beta")
                }
            } else if rawFrictionMode == "patch" {
                guard beta > 0 else {
                    throw ColoredSceneError.unsupported("patch friction conflicts with friction_anchor_beta=0")
                }
            } else if beta > 0 {
                throw ColoredSceneError.unsupported("coupled friction requires friction_anchor_beta=0")
            }
        }

        restitution = value("enable_restitution") == nil || isOn("enable_restitution")
        restitutionSpeedThreshold = try number("restitution_velocity_threshold", or: 0.5)
        compliance = isOn("contact_compliance")
        if compliance && value("friction_anchor_beta") == nil && (rawFrictionMode == nil || rawFrictionMode == "fixed_normal") {
            frictionMode = .point
        }
        if let rawHertz = solver.raw["contact_hertz"], !rawHertz.isNull {
            let h = try number("contact_hertz", or: 0)
            guard h.isFinite && h >= 0 else {
                throw ColoredSceneError.unsupported("contact_hertz must be finite and non-negative")
            }
            contactHertz = h > 0 ? h : nil
        }
        if let rawDamp = solver.raw["contact_damping_ratio"], !rawDamp.isNull {
            guard contactHertz != nil else {
                throw ColoredSceneError.unsupported("contact_damping_ratio requires contact_hertz > 0")
            }
            let d = try number("contact_damping_ratio", or: 1.0)
            guard d.isFinite && d >= 0 else {
                throw ColoredSceneError.unsupported("contact_damping_ratio must be finite and non-negative")
            }
            contactDampingRatio = d
        }
        if let rawReg = solver.raw["contact_regularization"], !rawReg.isNull {
            if solver.raw["contact_hertz"].map({ !$0.isNull }) == true {
                throw ColoredSceneError.unsupported("solver.contact_regularization cannot be combined with contact_hertz")
            }
            let reg = try number("contact_regularization", or: 0)
            guard reg == 0 else {
                throw ColoredSceneError.unsupported("solver.contact_regularization was removed; use contact_hertz and contact_damping_ratio instead")
            }
        }
        if isOn("contact_surface_normal_velocity") {
            throw ColoredSceneError.unsupported("solver.contact_surface_normal_velocity is not supported: steel-metal has no surface-velocity input buffer")
        }
        contactSurfaceNormalVelocity = false
        warmStart = isOn("contact_warmstart")
        warmStartDecay = try number("contact_warmstart_decay", or: 1)
        baumgarte = try number("baumgarte", or: 0.2)
        cfm = try number("cfm", or: 1e-6)
        relaxation = try number("relaxation", or: 1)
        speculativeScale = try number("contact_speculative_scale", or: 1)
        gapGate = try number("contact_gap_gate", or: 1e30)
        if value("speculative_contact_gap_max") != nil {
            let cap = try number("speculative_contact_gap_max", or: 0)
            guard cap >= 0 && Float(cap).isFinite else {
                throw ColoredSceneError.unsupported("solver.speculative_contact_gap_max must be finite and nonnegative")
            }
            speculativeContactGapMax = Float(cap)
        }
        try requireDefault("contact_matching", .string("disabled"))
        try requireDefault("contact_matching_pos_threshold", .number(0.0005))
        try requireDefault("contact_matching_normal_dot_threshold", .number(0.995))
        try requireDefault("contact_matching_body_frame", .bool(false))
        if value("body_pair_reduction") != nil { contactReductionPolicy = isOn("body_pair_reduction") ? .spatialExtremes : .allWitnesses }
        try requireDefault("reduce_heightfield_contacts", .bool(true))
        if let cell = solver.number("body_pair_cell_size") { bodyPairCellSize = cell }
        if let reason = contactPreparationError { throw ColoredSceneError.unsupported(reason) }

        momentum = isOn("nesterov_momentum")
        try requireDefault("row_schedule", .string("interleaved"))
        velocityIterations = try number("velocity_iterations", or: 0)

        sleeping = isOn("enable_sleeping")
        try requireDefault("sleep_skip_constraints", .bool(true))
        sleepRequiresPhysicalSupport = true
        sleepLinearThreshold = try number("sleep_linear_threshold", or: 0.05)
        sleepAngularThreshold = try number("sleep_angular_threshold", or: 0.15)
        if let motion = solver.raw["sleep_motion_threshold"], !motion.isNull {
            let value = try number("sleep_motion_threshold", or: 0.0)
            guard value.isFinite && value >= 0 else {
                throw ColoredSceneError.unsupported("sleep_motion_threshold must be finite and non-negative")
            }
            sleepMotionThreshold = value
        }
        sleepQuietTime = try number("sleep_quiet_time", or: 0.5)

        let keys = ColoredScenePacker.Capacities.sceneKeys
        maxPairs = try capacity(keys.pairs)
        maxContacts = try capacity(keys.contacts)
        maxBodyPairs = try capacity(keys.units)
        maxArticulationRows = try capacity(keys.articulationRows)
        sequenced = value("wide_solve") == nil ? nil : isOn("wide_solve")

        let handled: Set<String> = [
            "solve_mode", "articulated_contact_response", "contact_response", "iterations",
            "propagation_color_order", "enable_bilateral_preelimination",
            "bilateral_preelimination_include_mimics", "propagation_same_articulation_rows",
            "deterministic", "update_mass_matrix_interval",
            "enable_joint_limits", "enable_joint_friction", "enable_joint_velocity_limits",
            "fuse_joint_velocity_limits", "velocity_limit_activation_fraction", "joint_limit_activation_gap",
            "drive_mode", "velocity_drive_mode",
            "friction_mode", "friction_combine", "restitution_combine", "friction_anchor_beta",
            "enable_torsional_rolling_friction", "enable_restitution", "restitution_velocity_threshold",
            "contact_compliance", "contact_hertz", "contact_damping_ratio",
            "contact_regularization", "contact_surface_normal_velocity", "contact_warmstart", "contact_warmstart_decay",
            "closure_warmstart", // checked against the topology before packing
            "baumgarte", "cfm", "relaxation", "contact_speculative_scale", "contact_gap_gate",
            "speculative_contact_gap_max", "contact_matching", "contact_matching_pos_threshold",
            "contact_matching_normal_dot_threshold", "contact_matching_body_frame",
            "body_pair_reduction", "reduce_heightfield_contacts", "body_pair_cell_size",
            "nesterov_momentum", "row_schedule", "velocity_iterations",
            "enable_sleeping", "sleep_skip_constraints", "sleep_linear_threshold",
            "sleep_angular_threshold", "sleep_motion_threshold", "sleep_quiet_time", "contact_torsion_device",
            "wide_solve", keys.pairs, keys.contacts, keys.units, keys.articulationRows,
        ]
        for key in solver.raw.keys.sorted() where !handled.contains(key) && !SteelDefaults.nonPhysical.contains(key) {
            guard let def = SteelDefaults.values[key] else {
                throw ColoredSceneError.unsupported("solver.\(key): unknown Steel option")
            }
            try requireDefault(key, def)
        }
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

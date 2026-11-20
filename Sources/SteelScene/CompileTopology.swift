import simd
import SteelCore
import SteelMetal

/// Trees and loop closures derived from the joints.
struct SceneTopology {
    /// One entry per tree: its joints, parents before children (description order where possible),
    /// the root (world-parented) joint first. Trees in the order of their root joints.
    var trees: [[Int]]
    /// Loop-closure joints, in description order.
    var loops: [Int]
}

extension CompileBuilder {
    /// Every body is the child of exactly one tree joint; trees hang from the world.
    func deriveTopology(groupBilateralRoots: Bool = false) throws -> SceneTopology {
        var jointOfChild: [Int: Int] = [:]
        var loops: [Int] = []
        for (j, joint) in d.joints.enumerated() {
            if joint.isLoopClosure {
                guard joint.kind == .ball || joint.kind == .fixed || joint.kind == .revolute else {
                    throw fail(
                        .loopJoint, "joints[\(j)] (\(joint.name))",
                        "\(joint.kind.name) loop closure; the solver closes loops with ball, revolute or weld closures only")
                }
                loops.append(j)
                continue
            }
            guard joint.loopEnabled else {
                throw fail(.jointType, "joints[\(j)] (\(joint.name))", "Steel supports disabling only loop-closing joints")
            }
            if let other = jointOfChild[joint.child] {
                throw fail(
                    .articulationTopology, "joints[\(j)] (\(joint.name))",
                    "body \(joint.child) is already the child of joints[\(other)]; close loops with isLoopClosure")
            }
            jointOfChild[joint.child] = j
        }
        if let orphan = d.bodies.indices.first(where: { jointOfChild[$0] == nil }) {
            throw fail(
                .articulationTopology, "bodies[\(orphan)] (\(d.bodies[orphan].name))",
                "body is the child of no joint; attach it with a free joint (floating) or a fixed one")
        }
        // Root joint of every tree joint, with cycle detection.
        var rootOf: [Int: Int] = [:]
        func root(_ j: Int) throws -> Int {
            var chain: [Int] = []
            var current = j
            while true {
                if let r = rootOf[current] {
                    chain.forEach { rootOf[$0] = r }
                    return r
                }
                chain.append(current)
                guard let parent = d.joints[current].parent else {
                    chain.forEach { rootOf[$0] = current }
                    return current
                }
                guard let next = jointOfChild[parent] else { return current }  // unreachable: every body has a joint
                if chain.contains(next) {
                    throw fail(
                        .articulationTopology, "joints[\(j)] (\(d.joints[j].name))",
                        "the joints form a cycle without a world-rooted joint")
                }
                current = next
            }
        }
        var members: [Int: [Int]] = [:]
        for j in d.joints.indices where !d.joints[j].isLoopClosure {
            members[try root(j), default: []].append(j)
        }
        var trees: [[Int]] = []
        for rootJoint in members.keys.sorted() {
            // Stable topological order: description order, a joint once its parent body is placed.
            var pending = members[rootJoint] ?? []
            var placed = Set<Int>()
            var ordered: [Int] = []
            while !pending.isEmpty {
                let ready = pending.filter { j in d.joints[j].parent.map { placed.contains($0) } ?? true }
                guard !ready.isEmpty else {
                    throw fail(.articulationTopology, "joints[\(pending[0])]", "joint order cannot be resolved")
                }
                for j in ready {
                    ordered.append(j)
                    placed.insert(d.joints[j].child)
                }
                pending.removeAll { ready.contains($0) }
            }
            let w = bodyWorld(d.joints[rootJoint].child)
            if let other = ordered.first(where: { bodyWorld(d.joints[$0].child) != w }) {
                throw fail(.worlds, "joints[\(other)]", "a tree spans several worlds")
            }
            trees.append(ordered)
        }
        if groupBilateralRoots {
            // A Newton articulation may collect independent trees under the same world
            // root. Keep a local mass factor for each coupled group so the projected
            // response can reach every branch without leaving its row block.
            var parent: [Int: Int] = [:]
            func group(_ root: Int) -> Int {
                var group = root
                while let next = parent[group] { group = next }
                return group
            }
            func unite(_ a: Int, _ b: Int) {
                guard let ar = rootOf[a], let br = rootOf[b],
                    !d.bodies[d.joints[ar].child].kinematic, !d.bodies[d.joints[br].child].kinematic,
                    bodyWorld(d.joints[ar].child) == bodyWorld(d.joints[br].child) else { return }
                let ga = group(ar), gb = group(br)
                if ga != gb { parent[max(ga, gb)] = min(ga, gb) }
            }
            if d.solver.options.bilateralPreeliminationIncludeMimics {
                for (i, joint) in d.joints.enumerated() {
                    if let mimic = joint.mimic { unite(i, mimic.leader) }
                }
                for mimic in d.mimicConstraints { unite(mimic.follower, mimic.relationship.leader) }
            }
            for j in loops {
                guard let parentBody = d.joints[j].parent, let a = jointOfChild[parentBody],
                    let b = jointOfChild[d.joints[j].child],
                    let source = d.joints[a].sourceArticulation, d.joints[b].sourceArticulation == source
                else { continue }
                unite(a, b)
            }
            let grouped = Dictionary(grouping: trees) { group($0[0]) }
            trees = grouped.keys.sorted().flatMap { key in
                let branches = grouped[key]!
                let floating = branches.filter { d.joints[$0[0]].kind == .free || d.joints[$0[0]].kind == .distance }
                if floating.count > 1 { return branches }
                let anchored = branches.filter { d.joints[$0[0]].kind != .free && d.joints[$0[0]].kind != .distance }
                return [(floating + anchored).flatMap { $0 }]
            }
        }
        return SceneTopology(trees: trees, loops: loops)
    }

    // MARK: articulations

    mutating func addArticulation(_ tree: [Int], to world: inout World, frames: [BodyFrame], plan: ShapePlan) throws {
        var local: [Int: Int32] = [:]
        var fjoints: [SteelJoint] = []
        var fbodies: [SteelBody] = []
        var signature: [Int32] = []
        for (k, j) in tree.enumerated() {
            let joint = d.joints[j]
            let loc = "joints[\(j)] (\(joint.name))"
            let parentLocal: Int32
            if let parent = joint.parent {
                guard let p = local[parent] else {
                    throw fail(
                        .articulationTopology, loc, "parent body \(parent) is not an earlier body of the same tree")
                }
                parentLocal = p
            } else {
                parentLocal = -1
            }
            let type = try jointType(j, isRoot: joint.parent == nil)
            if type == .free && !joint.parentFrame.isIdentity {
                throw fail(
                    .freeJoint, "\(loc).parentFrame",
                    "free root with a non-identity parent frame; the solver keeps the world pose in q")
            }
            local[joint.child] = Int32(k)
            let scalar = type == .revolute || type == .prismatic
            let parentAnchor =
                joint.parent.map { frames[$0].toPrincipal(joint.parentFrame) } ?? joint.parentFrame.transform
            let childAnchor = frames[joint.child].toPrincipal(joint.childFrame)
            let axis: F3 = scalar ? SIMD3<Float>(joint.dofs[0].axis) : F3(0, 0, 1)
            let passive = try passiveMaterial(j, type: type)
            let linear: Int
            if case .d6(let count, _) = joint.kind { linear = count } else { linear = 0 }
            fjoints.append(
                SteelJoint(
                    type: type, parent: parentLocal, child: Int32(k),
                    parentAnchor: parentAnchor, childAnchor: childAnchor, axis: axis,
                    armature: Float(joint.dofs.first?.armature ?? 0),
                    passiveStiffness: passive.stiffness, passiveDamping: passive.damping,
                    d6Axes: type == .d6 ? joint.dofs.map { SIMD3<Float>($0.axis) } : [],
                    d6LinearDofCount: type == .d6 ? linear : 0))
            signature += [type.rawValue, parentLocal, Int32(type == .d6 ? linear : 0), Int32(joint.dofs.count)]

            let b = joint.child
            let body = d.bodies[b]
            let axes = frames[b].axes
            let shape = plan.bodyShape[b]
            fbodies.append(
                SteelBody(
                    mass: Float(body.mass),
                    inertia: F3(Float(axes.moments.x), Float(axes.moments.y), Float(axes.moments.z)),
                    com: frames[b].toPrincipal(point: body.centerOfMass),
                    shape: shape?.shape ?? .none,
                    friction: shape?.friction ?? 0.8,
                    restitution: shape?.restitution ?? 0,
                    gravityScale: body.affectedByGravity ? 1 : 0))
            let angular = plan.angularFriction[b] ?? .zero
            fbodies[fbodies.count - 1].torsionalFriction = angular.x
            fbodies[fbodies.count - 1].rollingFriction = angular.y
            fbodies[fbodies.count - 1].kinematic = body.kinematic && supportsKinematicBody(b)
            fbodies[fbodies.count - 1].angularDamping = Float(body.angularDamping ?? -1)
            fbodies[fbodies.count - 1].linearDamping = Float(body.linearDamping)
            fbodies[fbodies.count - 1].maxLinearSpeed = Float(body.maxLinearSpeed ?? 0)
            fbodies[fbodies.count - 1].maxAngularSpeed = Float(body.maxAngularSpeed ?? 0)
            fbodies[fbodies.count - 1].maxDepenetrationSpeed = Float(body.maxDepenetrationSpeed ?? 0)
            world.sceneBody.append(b)
            world.sceneJoint.append(j)
        }
        world.articulations.append(SteelArticulation(bodies: fbodies, joints: fjoints))
        world.signature.append(signature)
    }

    /// Description joint kind -> Steel joint type.
    mutating func jointType(_ j: Int, isRoot: Bool) throws -> SteelJointType {
        let joint = d.joints[j]
        let loc = "joints[\(j)] (\(joint.name)).kind"
        let type: SteelJointType
        switch joint.kind {
        case .prismatic: type = .prismatic
        case .revolute: type = .revolute
        case .ball: type = .ball
        case .fixed: type = .fixed
        case .free: type = .free
        case .distance: type = .distance
        case let .d6(linear, angular):
            guard (0...3).contains(linear), (0...3).contains(angular) else {
                throw fail(.jointType, loc, "D6 supports up to three linear and three angular axes")
            }
            switch (linear, angular) {
            case (0, 0): type = .fixed
            case (1, 0): type = .prismatic
            case (0, 1): type = .revolute
            default: type = .d6
            }
        case .cable:
            throw fail(.jointType, loc, "cable joints have no solver equivalent")
        }
        if type == .free && !isRoot {
            throw fail(
                .freeJoint, loc, "free joint below the root of its tree; free joints are supported at roots only")
        }
        return type
    }

    mutating func passiveMaterial(_ j: Int, type: SteelJointType) throws -> (stiffness: Float, damping: Float) {
        let dofs = d.joints[j].dofs
        guard !dofs.isEmpty else { return (0, 0) }
        let k = dofs.map(\.passiveStiffness), c = dofs.map(\.passiveDamping), ref = dofs.map(\.springReference)
        let loc = "joints[\(j)] (\(d.joints[j].name))"
        if type == .d6 { return (0, 0) }
        if type == .free || type == .distance || type == .fixed {
            if k.contains(where: { $0 != 0 }) {
                try report(.passiveSpring, "\(loc).passiveStiffness", "passive spring on a \(type) joint")
            }
            if c.contains(where: { $0 != 0 }) {
                try report(.passiveDamping, "\(loc).passiveDamping", "passive damping on a \(type) joint")
            }
            return (0, 0)
        }
        if type == .ball && zip(k, ref).contains(where: { $0 != 0 && $1 != 0 }) {
            try report(
                .passiveSpring, "\(loc).springReference",
                "a ball spring's rest pose is the identity orientation")
        }
        if type == .ball && Set(k).count > 1 {
            try report(.passiveSpring, loc, "a native ball spring uses isotropic stiffness")
        }
        return (Float(k[0]), Float(c[0]))
    }

    /// Drive gains, targets, force bounds and limits of one joint's dofs.
    mutating func writeDofs(of j: Int, type: SteelJointType, dofStart ds: Int, model: inout SteelModel) throws {
        let joint = d.joints[j]
        let loc = "joints[\(j)] (\(joint.name))"
        let scalar = type == .revolute || type == .prismatic || type == .d6
        let q = joint.position ?? joint.kind.neutralCoordinates
        for (k, dof) in joint.dofs.enumerated() {
            let fd = ds + k
            if dof.friction != 0 || dof.frictionLoadCoefficient != 0 {
                guard dof.friction.isFinite, dof.friction >= 0,
                      dof.frictionLoadCoefficient.isFinite, dof.frictionLoadCoefficient >= 0,
                      type != .free, type != .distance, type != .fixed else {
                    throw fail(
                        .jointFriction, "\(loc).dofs[\(k)].friction",
                        "joint friction \(dof.friction) on a \(type) dof; finite non-negative friction is accepted on prismatic, revolute, ball and D6 dofs"
                    )
                }
            }
            model.jointFriction[fd] = Float(max(dof.friction, 0))
            model.jointFrictionLoadCoefficient[fd] = Float(dof.frictionLoadCoefficient)
            if scalar || type == .ball {
                model.passiveDamping[fd] = Float(dof.passiveDamping)
            }
            if scalar {
                model.passiveStiffness[fd] = Float(dof.passiveStiffness)
                model.springReference[fd] = Float(dof.springReference)
            }
            if type == .distance && k == 0 {
                model.limitLower[fd] = dof.lower >= 0 ? Float(dof.lower) : -.infinity
                model.limitUpper[fd] = dof.upper >= 0 ? Float(dof.upper) : .infinity
            }
            if !scalar {
                if let drive = dof.drive, drive.stiffness > 0 || drive.damping > 0 {
                    try report(
                        .multiDofDrive, "\(loc).dofs[\(k)].drive",
                        "drive on a \(type) dof; the solver drives revolute and prismatic dofs only")
                }
                if dof.isLimited && type != .fixed && !(type == .distance && k == 0) {
                    try report(
                        .multiDofLimit, "\(loc).dofs[\(k)]",
                        "finite limit on a \(type) dof; the solver limits single-dof joints only")
                }
                model.targetKe[fd] = 0
                model.targetKd[fd] = 0
                model.effortLimit[fd] = .infinity
                continue
            }
            let drive = dof.drive
            model.clampsExplicitDriveEffort[fd] = drive?.clampsExplicitEffort ?? false
            model.targetKe[fd] = Float(max(drive?.stiffness ?? 0, 0))
            model.targetKd[fd] = Float(max(drive?.damping ?? 0, 0))
            model.initialTargetPos[fd] = Float(drive?.targetPosition ?? (q.indices.contains(k) ? q[k] : 0))
            model.initialTargetVel[fd] = Float(drive?.targetVelocity ?? 0)
            if let bound = drive?.maxForce {
                guard bound > 0 else {
                    throw fail(
                        .driveEffortLimit, "\(loc).dofs[\(k)].drive.maxForce", "must be positive, found \(bound)")
                }
                model.effortLimit[fd] = Float(bound)
            } else {
                model.effortLimit[fd] = .infinity
            }
            model.limitLower[fd] = dof.lower.isFinite ? Float(dof.lower) : -.infinity
            model.limitUpper[fd] = dof.upper.isFinite ? Float(dof.upper) : .infinity
            model.velocityLimit[fd] =
                dof.velocityLimit.map { $0 > 0 && $0.isFinite ? Float($0) : .infinity } ?? .infinity
        }
    }

    mutating func addMimicRows(
        _ entries: [SceneDescription.MimicConstraint],
        coordinates: [Int], dofs: [Int], coordinateStarts: [Int], dofStarts: [Int],
        to model: inout SteelModel
    ) throws {
        func hasScalarCoordinates(_ kind: SceneDescription.Joint.Kind) -> Bool {
            switch kind {
            case .revolute, .prismatic, .fixed, .d6: return true
            default: return false
            }
        }
        for entry in entries {
            let j = entry.follower, joint = d.joints[j], mimic = entry.relationship
            let loc = "joints[\(j)] (\(joint.name)).mimic"
            let leader = d.joints[mimic.leader]
            let count = joint.kind.dofCount
            guard mimic.leader != j, !joint.isLoopClosure, !leader.isLoopClosure,
                bodyWorld(joint.child) == bodyWorld(leader.child),
                hasScalarCoordinates(joint.kind), hasScalarCoordinates(leader.kind), leader.kind.dofCount >= count
            else {
                try report(.mimic, loc, "mimic requires distinct joints with corresponding scalar coordinates in one world")
                continue
            }
            let offset = Float(mimic.offset), scale = Float(mimic.scale)
            guard offset.isFinite, scale.isFinite else {
                try report(.mimic, loc, "mimic coefficients must be finite Float32 values")
                continue
            }
            for k in 0..<count {
                model.mimicConstraints.append(
                    SteelMimicConstraint(
                        followerDof: dofs[dofStarts[j] + k], leaderDof: dofs[dofStarts[mimic.leader] + k],
                        followerCoordinate: coordinates[coordinateStarts[j] + k],
                        leaderCoordinate: coordinates[coordinateStarts[mimic.leader] + k],
                        offset: offset, scale: scale, enabled: entry.enabled))
            }
        }
    }

    // MARK: loop closures

    mutating func addLoopJoint(_ j: Int, to world: inout World, frames: [BodyFrame]) throws {
        let joint = d.joints[j]
        let loc = "joints[\(j)] (\(joint.name))"
        guard joint.kind == .ball || joint.kind == .fixed || joint.kind == .revolute else {
            throw fail(
                .loopJoint, loc,
                "\(joint.kind.name) loop closure; the solver closes loops with ball, revolute or weld closures only")
        }
        for (k, dof) in joint.dofs.enumerated() {
            if let drive = dof.drive, drive.stiffness > 0 || drive.damping > 0 {
                try report(.loopJoint, "\(loc).dofs[\(k)].drive", "drive on a loop closure")
            }
            if dof.isLimited { try report(.loopJoint, "\(loc).dofs[\(k)]", "limit on a loop closure") }
        }
        let armature = joint.dofs.map(\.armature), damping = joint.dofs.map(\.passiveDamping)
        if Set(armature).count > 1 || Set(damping).count > 1 {
            try report(.loopJoint, loc, "anisotropic armature/damping on a ball loop closure")
        }
        guard let bLocal = world.sceneBody.firstIndex(of: joint.child) else {
            throw fail(.loopJoint, loc, "child body \(joint.child) is not in the closure's world")
        }
        var aLocal: Int32 = -1
        var xp = joint.parentFrame.transform
        if let parent = joint.parent {
            guard let a = world.sceneBody.firstIndex(of: parent) else {
                throw fail(.loopJoint, loc, "parent body \(parent) is not in the closure's world")
            }
            aLocal = Int32(a)
            xp = frames[parent].toPrincipal(joint.parentFrame)
        }
        let xc = frames[joint.child].toPrincipal(joint.childFrame)
        let lock = joint.kind == .fixed
        let hinge = joint.kind == .revolute
        let hingeAxis = hinge ? SIMD3<Float>(joint.dofs[0].axis) : .zero
        if hinge, simd_length_squared(hingeAxis) < 1e-12 {
            throw fail(.loopJoint, loc, "the hinge axis is zero")
        }
        if hinge, (armature.first ?? 0) > 0 || (damping.first ?? 0) > 0 {
            try report(.loopJoint, loc, "armature or damping on a revolute loop closure")
        }
        world.closures.append(
            SteelLoopClosure(
                bodyA: aLocal, bodyB: Int32(bLocal), rA: xp.position, rB: xc.position, lockRotation: lock,
                armature: lock || hinge ? 0 : Float(armature.first ?? 0),
                passiveDamping: lock || hinge ? 0 : Float(damping.first ?? 0),
                // The weld holds the joint frames together: R_A X_p.q == R_B X_c.q.
                restRotation: (xp.rotation * xc.rotation.inverse).normalized,
                hingeAxes: hinge ? (xp.rotation.act(hingeAxis), xc.rotation.act(hingeAxis)) : nil,
                enabled: joint.loopEnabled))
        world.closureSignature.append([aLocal, Int32(bLocal), lock ? 1 : (hinge ? 2 : 0)])
    }
}

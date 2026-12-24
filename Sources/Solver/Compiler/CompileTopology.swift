// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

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
    func deriveTopology() throws -> SceneTopology {
        var jointOfChild: [Int: Int] = [:]
        var loops: [Int] = []
        for (j, joint) in d.joints.enumerated() {
            if joint.isLoopClosure {
                let validLoop: Bool
                switch joint.kind {
                case .ball, .fixed, .revolute, .cable(linear: 3, angular: 3):
                    validLoop = true
                default:
                    validLoop = false
                }
                guard validLoop else {
                    throw fail(
                        .loopJoint, "joints[\(j)] (\(joint.name))",
                        "\(joint.kind.name) loop closure; the solver closes loops with ball, revolute, weld or extensible cable closures only")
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
            local[joint.child] = Int32(k)
            let scalar = type == .revolute || type == .prismatic
            let parentAnchor =
                joint.parent.map { frames[$0].toPrincipal(joint.parentFrame) } ?? joint.parentFrame.transform
            let childAnchor = frames[joint.child].toPrincipal(joint.childFrame)
            let axis: F3 = scalar ? SIMD3<Float>(joint.dofs[0].axis) : F3(0, 0, 1)
            let passive = try passiveMaterial(j, type: type)
            let linear: Int
            let cableInextensible: Bool
            if case .d6(let count, _) = joint.kind {
                linear = count
                cableInextensible = false
            } else if case .cable(let l, _) = joint.kind {
                linear = l
                cableInextensible = (l == 0)
            } else {
                linear = 0
                cableInextensible = false
            }
            var sj = SteelJoint(
                type: type, parent: parentLocal, child: Int32(k),
                parentAnchor: parentAnchor, childAnchor: childAnchor, axis: axis,
                armature: Float(joint.dofs.first?.armature ?? 0),
                passiveStiffness: passive.stiffness, passiveDamping: passive.damping,
                d6Axes: type == .d6 ? joint.dofs.map { SIMD3<Float>($0.axis) } : [],
                d6LinearDofCount: type == .d6 ? linear : 0)
            if type == .cable {
                sj.cableInextensible = cableInextensible
                if let rest = joint.restPosition {
                    guard rest.count == joint.kind.coordinateCount else {
                        throw fail(
                            .jointType, "joints[\(j)] (\(joint.name)).restPosition",
                            "cable restPosition has \(rest.count) values; expected \(joint.kind.coordinateCount)")
                    }
                    if !cableInextensible {
                        let linRest = SIMD3<Double>(rest[0], rest[1], rest[2])
                        guard simd_length_squared(linRest) <= 1e-12 else {
                            throw fail(
                                .jointType, "joints[\(j)] (\(joint.name)).restPosition",
                                "nonzero translational restPosition is not supported on extensible cable joints; encode rest offset in parentFrame/childFrame")
                        }
                    }
                    let qi = cableInextensible ? 0 : 3
                    sj.restRotation = Quat(
                        ix: Float(rest[qi]), iy: Float(rest[qi + 1]),
                        iz: Float(rest[qi + 2]), r: Float(rest[qi + 3])
                    ).normalized
                }
                sj.dahlEpsMax = Float(joint.dahlEpsMax)
                sj.dahlTau = Float(joint.dahlTau)
                sj.cableStiffness = joint.dofs.map { Float($0.passiveStiffness) }
                sj.cableDamping = joint.dofs.map { Float($0.passiveDamping) }
            }
            fjoints.append(sj)
            signature += [type.rawValue, parentLocal, Int32(type == .d6 || type == .cable ? linear : 0), Int32(joint.dofs.count)]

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
                    gravityScale: Float(body.gravityScale ?? (body.affectedByGravity ? 1.0 : 0.0))))
            let angular = plan.angularFriction[b] ?? .zero
            fbodies[fbodies.count - 1].torsionalFriction = angular.x
            fbodies[fbodies.count - 1].rollingFriction = angular.y
            fbodies[fbodies.count - 1].kinematic = body.kinematic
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
        case .distance: throw fail(.jointType, loc, "distance joints are not supported")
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
        case let .cable(linear, angular):
            guard angular == 3 && (linear == 0 || linear == 3) else {
                throw fail(.jointType, loc, "cable joints require (3, 3) extensible or (0, 3) inextensible dofs")
            }
            type = .cable
        }
        if type == .free && !isRoot {
            throw fail(
                .freeJoint, loc, "free joint below the root of its tree; free joints are supported at roots only")
        }
        return type
    }

    /// Newton integrates passive springs on scalar coordinates only: a ball joint takes passive
    /// damping but no passive stiffness. Shared by the serial and colored compilers.
    func ballSpringIssue(_ j: Int) -> SceneCompileIssue? {
        let joint = d.joints[j]
        guard case .ball = joint.kind, joint.dofs.contains(where: { $0.passiveStiffness != 0 }) else { return nil }
        return SceneCompileIssue(.passiveSpring, "joints[\(j)] (\(joint.name)).passiveStiffness", "passive spring on a ball joint")
    }

    mutating func passiveMaterial(_ j: Int, type: SteelJointType) throws -> (stiffness: Float, damping: Float) {
        let dofs = d.joints[j].dofs
        guard !dofs.isEmpty else { return (0, 0) }
        let k = dofs.map(\.passiveStiffness), c = dofs.map(\.passiveDamping)
        let loc = "joints[\(j)] (\(d.joints[j].name))"
        if type == .d6 || type == .cable { return (0, 0) }
        if type == .free || type == .fixed {
            if k.contains(where: { $0 != 0 }) {
                try report(.passiveSpring, "\(loc).passiveStiffness", "passive spring on a \(type) joint")
            }
            if c.contains(where: { $0 != 0 }) {
                try report(.passiveDamping, "\(loc).passiveDamping", "passive damping on a \(type) joint")
            }
            return (0, 0)
        }
        if type == .ball {
            if let issue = ballSpringIssue(j) { try report(issue.feature, issue.location, issue.detail) }
            return (0, Float(c[0]))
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
                      type != .free, type != .fixed else {
                    throw fail(
                        .jointFriction, "\(loc).dofs[\(k)].friction",
                        "joint friction \(dof.friction) on a \(type) dof; finite non-negative friction is accepted on prismatic, revolute, ball and D6 dofs"
                    )
                }
            }
            model.jointFriction[fd] = Float(max(dof.friction, 0))
            model.jointFrictionLoadCoefficient[fd] = Float(dof.frictionLoadCoefficient)
            if scalar || type == .ball || type == .cable {
                model.passiveDamping[fd] = Float(dof.passiveDamping)
            }
            if scalar {
                model.passiveStiffness[fd] = Float(dof.passiveStiffness)
                model.springReference[fd] = Float(dof.springReference)
            } else if type == .cable {
                model.passiveStiffness[fd] = Float(dof.passiveStiffness)
            }
            if !scalar {
                if let drive = dof.drive, drive.stiffness > 0 || drive.damping > 0 {
                    try report(
                        .multiDofDrive, "\(loc).dofs[\(k)].drive",
                        "drive on a \(type) dof; the solver drives revolute and prismatic dofs only")
                }
                if dof.isLimited && type != .fixed {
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
        let isCableClosure: Bool
        switch joint.kind {
        case .ball, .fixed, .revolute:
            isCableClosure = false
        case .cable(let l, let a):
            guard l == 3 && a == 3 else {
                throw fail(.loopJoint, loc, "loop-closing inextensible cable joints are not supported")
            }
            isCableClosure = true
        default:
            throw fail(
                .loopJoint, loc,
                "\(joint.kind.name) loop closure; the solver closes loops with ball, revolute, weld or extensible cable closures only")
        }
        for (k, dof) in joint.dofs.enumerated() {
            if let drive = dof.drive, drive.stiffness > 0 || drive.damping > 0 {
                try report(.loopJoint, "\(loc).dofs[\(k)].drive", "drive on a loop closure")
            }
            if dof.isLimited { try report(.loopJoint, "\(loc).dofs[\(k)]", "limit on a loop closure") }
        }
        let armature = joint.dofs.map(\.armature), damping = joint.dofs.map(\.passiveDamping)
        if !isCableClosure && (Set(armature).count > 1 || Set(damping).count > 1) {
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
        if isCableClosure {
            var qRest = Quat(real: 1, imag: .zero)
            if let rest = joint.restPosition {
                guard rest.count == 7 else {
                    throw fail(
                        .loopJoint, "\(loc).restPosition",
                        "extensible cable closure restPosition has \(rest.count) values; expected 7")
                }
                let linRest = SIMD3<Double>(rest[0], rest[1], rest[2])
                guard simd_length_squared(linRest) <= 1e-12 else {
                    throw fail(
                        .loopJoint, "\(loc).restPosition",
                        "nonzero translational restPosition is not supported on extensible cable closures; encode rest offset in parentFrame/childFrame")
                }
                qRest = Quat(
                    ix: Float(rest[3]), iy: Float(rest[4]),
                    iz: Float(rest[5]), r: Float(rest[6])
                ).normalized
            }
            let cablePayload = SteelCableClosure(
                parentAnchorRotation: xp.rotation,
                childAnchorRotation: xc.rotation,
                restRotation: qRest,
                stiffness: joint.dofs.map { Float($0.passiveStiffness) },
                damping: joint.dofs.map { Float($0.passiveDamping) },
                dahlEpsMax: Float(joint.dahlEpsMax),
                dahlTau: Float(joint.dahlTau)
            )
            world.closures.append(
                SteelLoopClosure(
                    bodyA: aLocal, bodyB: Int32(bLocal), rA: xp.position, rB: xc.position,
                    lockRotation: true,
                    restRotation: (xp.rotation * xc.rotation.inverse).normalized,
                    cable: cablePayload,
                    enabled: joint.loopEnabled))
            world.closureSignature.append([aLocal, Int32(bLocal), 3])
            return
        }
        let lock = joint.kind == .fixed
        let hinge = joint.kind == .revolute
        let rawHingeAxis = hinge ? SIMD3<Float>(joint.dofs[0].axis) : .zero
        if hinge, simd_length_squared(rawHingeAxis) < 1e-12 {
            throw fail(.loopJoint, loc, "the hinge axis is zero")
        }
        let hingeAxis = hinge ? simd_normalize(rawHingeAxis) : .zero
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

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
import Collision
import Foundation
import Metal
import Scene
import Solver
import simd

extension SteelModelBuilder {
    /// Convert this model builder (either imported or programmatically constructed via the C API)
    /// into a self-contained `SceneDescription` suitable for heterogeneous multi-world batching.
    func toSceneDescription() throws -> SceneDescription {
        if let imported {
            return imported.description
        }
        guard !links.isEmpty else {
            throw SteelCError.invalid("model has no links")
        }
        var d = SceneDescription(name: "steel_model")
        d.gravity = SIMD3<Double>(Double(gravity.x), Double(gravity.y), Double(gravity.z))

        for (i, record) in links.enumerated() {
            let desc = record.desc
            let bodyNameStr = String(cString: record.name)
            let jointNameStr = String(cString: record.jointName)
            var b = SceneDescription.Body(
                name: bodyNameStr.isEmpty ? "link\(i)" : bodyNameStr,
                mass: Double(desc.mass),
                principalInertia: SIMD3(Double(desc.inertia.0), Double(desc.inertia.1), Double(desc.inertia.2)),
                centerOfMass: SIMD3(Double(desc.com.0), Double(desc.com.1), Double(desc.com.2)))
            b.kinematic = desc.kinematic != 0
            b.angularDamping = desc.angular_damping < 0 ? nil : Double(desc.angular_damping)
            b.linearDamping = Double(desc.linear_damping)
            b.maxLinearSpeed = desc.max_linear_speed > 0 ? Double(desc.max_linear_speed) : nil
            b.maxAngularSpeed = desc.max_angular_speed > 0 ? Double(desc.max_angular_speed) : nil
            b.maxDepenetrationSpeed = desc.max_depenetration_speed > 0 ? Double(desc.max_depenetration_speed) : nil
            b.affectedByGravity = desc.gravity_scale != 0
            b.gravityScale = Double(desc.gravity_scale)
            d.bodies.append(b)

            let kind: SceneDescription.Joint.Kind
            switch desc.joint_type {
            case steel_joint_type(STEEL_JOINT_PRISMATIC): kind = .prismatic
            case steel_joint_type(STEEL_JOINT_REVOLUTE): kind = .revolute
            case steel_joint_type(STEEL_JOINT_FIXED): kind = .fixed
            case steel_joint_type(STEEL_JOINT_FREE): kind = .free
            case steel_joint_type(STEEL_JOINT_BALL): kind = .ball
            case steel_joint_type(STEEL_JOINT_D6): kind = .d6(linear: Int(desc.d6_linear), angular: Int(desc.d6_angular))
            case steel_joint_type(STEEL_JOINT_CABLE): kind = .cable(linear: Int(desc.d6_linear), angular: Int(desc.d6_angular))
            default: throw SteelCError.invalid("link \(i): unknown joint type \(desc.joint_type)")
            }
            let parent: Int? = record.parent < 0 ? nil : record.parent
            var joint = SceneDescription.Joint(
                name: jointNameStr.isEmpty ? "joint\(i)" : jointNameStr,
                kind: kind,
                parent: parent,
                child: i,
                parentFrame: SteelImportedModel.pose(desc.parent_anchor),
                childFrame: SteelImportedModel.pose(desc.child_anchor))
            if kind == .free {
                let arm = freeArmatures[i]
                for k in joint.dofs.indices {
                    joint.dofs[k].armature = Double(arm?[k] ?? desc.armature)
                }
                let p = SteelImportedModel.pose(desc.parent_anchor)
                joint.parentFrame = .identity
                joint.position = [
                    p.position.x, p.position.y, p.position.z,
                    p.rotation.imag.x, p.rotation.imag.y, p.rotation.imag.z, p.rotation.real,
                ]
            } else if kind == .revolute || kind == .prismatic {
                var dof = SceneDescription.Dof(
                    axis: SIMD3(Double(desc.axis.0), Double(desc.axis.1), Double(desc.axis.2)))
                dof.springReference = Double(desc.spring_reference)
                dof.friction = Double(desc.joint_friction)
                dof.frictionLoadCoefficient = Double(desc.joint_friction_load_coefficient)
                dof.armature = Double(desc.armature)
                dof.lower = Double(desc.limit_lower)
                dof.upper = Double(desc.limit_upper)
                dof.velocityLimit = desc.velocity_limit.isFinite ? Double(desc.velocity_limit) : nil
                dof.passiveStiffness = Double(desc.passive_stiffness)
                dof.passiveDamping = Double(desc.passive_damping)
                if desc.target_ke > 0 || desc.target_kd > 0 {
                    dof.drive = .init(
                        stiffness: Double(desc.target_ke), damping: Double(desc.target_kd),
                        maxForce: desc.effort_limit.isFinite ? Double(desc.effort_limit) : nil)
                }
                dof.drive?.clampsExplicitEffort = desc.clamp_explicit_drive_effort != 0
                joint.dofs = [dof]
            } else if kind == .ball {
                for k in joint.dofs.indices {
                    joint.dofs[k].armature = Double(desc.armature)
                }
            } else if desc.joint_type == STEEL_JOINT_D6 {
                joint.dofs = desc.axes.map(\.sceneDof)
            } else if desc.joint_type == STEEL_JOINT_CABLE {
                var cableDofs = SceneDescription.Joint.defaultDofs(kind)
                for (k, axis) in desc.axes.enumerated() where k < cableDofs.count {
                    cableDofs[k].armature = axis.armature != 0 ? Double(axis.armature) : Double(desc.armature)
                    cableDofs[k].passiveStiffness = Double(axis.passive_stiffness)
                    cableDofs[k].passiveDamping = Double(axis.passive_damping)
                }
                joint.dofs = cableDofs
                let rq = SIMD4<Float>(
                    desc.cable_rest_rotation.0, desc.cable_rest_rotation.1,
                    desc.cable_rest_rotation.2, desc.cable_rest_rotation.3)
                if simd_length_squared(rq) > 1e-12 {
                    let qn = simd_normalize(rq)
                    let qArr = [Double(qn.x), Double(qn.y), Double(qn.z), Double(qn.w)]
                    joint.restPosition = (desc.d6_linear == 0) ? qArr : ([0.0, 0.0, 0.0] + qArr)
                }
                joint.dahlEpsMax = Double(desc.dahl_eps_max)
                joint.dahlTau = Double(desc.dahl_tau)
            }
            joint.sourceArticulation = record.articulation
            d.joints.append(joint)
        }

        for (ci, c) in closures.enumerated() {
            let kind: SceneDescription.Joint.Kind = c.lockRotation
                ? .fixed : (c.hingeAxes != nil ? .revolute : .ball)
            let pPos = SIMD3<Double>(Double(c.rA.x), Double(c.rA.y), Double(c.rA.z))
            let cPos = SIMD3<Double>(Double(c.rB.x), Double(c.rB.y), Double(c.rB.z))
            let restQ = simd_quatd(
                ix: Double(c.restRotation.imag.x), iy: Double(c.restRotation.imag.y),
                iz: Double(c.restRotation.imag.z), r: Double(c.restRotation.real))
            let pFrame = ScenePose(position: pPos, rotation: restQ)
            let cFrame = ScenePose(position: cPos, rotation: simd_quatd(ix: 0, iy: 0, iz: 0, r: 1))
            var j = SceneDescription.Joint(
                name: "closure\(ci)",
                kind: kind,
                parent: c.bodyA < 0 ? nil : Int(c.bodyA),
                child: Int(c.bodyB),
                parentFrame: pFrame,
                childFrame: cFrame)
            if kind == .revolute, let axes = c.hingeAxes {
                j.dofs[0].axis = SIMD3<Double>(Double(axes.1.x), Double(axes.1.y), Double(axes.1.z))
            }
            j.isLoopClosure = true
            j.loopEnabled = c.enabled
            d.joints.append(j)
        }

        for m in mimics {
            d.mimicConstraints.append(.init(
                follower: m.follower, leader: m.leader,
                offset: Double(m.offset), scale: Double(m.scale), enabled: m.enabled))
        }

        // Translate C collision-group rules (0 = wildcard colliding with everything including ground,
        // distinct positive groups mutually excluded) into Newton SceneDescription collision groups
        // (0 = collides with nothing, >0 collides with same >0 and any <0, <0 collides with all except same <0).
        // When at most one nonzero C group exists, every shape and the ground collide with each other,
        // so group 1 preserves exact semantics and keeps built-in narrow-phase eligibility.
        let sortedNonzeroGroups = Set(shapes.map(\.group).filter { $0 != 0 }).sorted()
        let hasDistinctNonzeroGroups = sortedNonzeroGroups.count > 1
        let groupRemap = Dictionary(uniqueKeysWithValues: sortedNonzeroGroups.enumerated().map { ($0.element, $0.offset + 1) })
        var nextWildcardGroup = -1

        if ground.enabled {
            var plane = SceneDescription.Shape.ground(friction: Double(ground.friction))
            plane.material.restitution = Double(ground.restitution)
            plane.adhesion = Double(groundAdhesion)
            if let gap = groundContactGap { plane.gap = Double(gap) }
            plane.surfaceMargin = Double(groundSurfaceMargin)
            plane.minTorsionalPatchRadius = Double(groundTorsionRadius)
            plane.material.torsionalFriction = Double(groundAngularFriction.x)
            plane.material.rollingFriction = Double(groundAngularFriction.y)
            plane.material.contactDimension = groundContactDimension
            if hasDistinctNonzeroGroups {
                plane.collisionGroup = nextWildcardGroup
                nextWildcardGroup -= 1
            } else {
                plane.collisionGroup = 1
            }
            d.shapes.append(plane)
        }

        var shapeIndexMap: [Int] = []
        shapeIndexMap.reserveCapacity(shapes.count)
        for (si, s) in shapes.enumerated() {
            let geom = try SteelImportedModel.geometry(
                s.type, size: (s.size.x, s.size.y, s.size.z), vertices: s.vertices, what: "shape \(si)")
            let pose = ScenePose(
                position: SIMD3<Double>(Double(s.pose.position.x), Double(s.pose.position.y), Double(s.pose.position.z)),
                rotation: simd_quatd(
                    ix: Double(s.pose.rotation.imag.x), iy: Double(s.pose.rotation.imag.y),
                    iz: Double(s.pose.rotation.imag.z), r: Double(s.pose.rotation.real)))
            let dstIdx = d.shapes.count
            shapeIndexMap.append(dstIdx)
            var shape = SceneDescription.Shape(
                name: "\(d.bodies[s.link].name)/shape\(si)",
                body: s.link,
                pose: pose,
                geometry: geom,
                material: .init(friction: Double(s.friction), restitution: Double(s.restitution)))
            shape.adhesion = Double(s.adhesion)
            if let gap = s.contactGap { shape.gap = Double(gap) }
            shape.surfaceMargin = Double(s.surfaceMargin)
            shape.minTorsionalPatchRadius = Double(s.torsionRadius)
            shape.material.torsionalFriction = Double(s.angularFriction.x)
            shape.material.rollingFriction = Double(s.angularFriction.y)
            shape.material.contactDimension = s.contactDimension
            if !hasDistinctNonzeroGroups {
                shape.collisionGroup = 1
            } else if s.group == 0 {
                shape.collisionGroup = nextWildcardGroup
                nextWildcardGroup -= 1
            } else {
                shape.collisionGroup = groupRemap[s.group]!
            }
            d.shapes.append(shape)
        }

        // Parent-child exclusion (C API rule) + explicit shape-pair filters.
        var excludedPairs = Set<SceneDescription.ShapePair>()
        for (si, s) in shapes.enumerated() {
            let parent = links[s.link].parent
            guard parent >= 0 else { continue }
            for (oi, other) in shapes.enumerated() where other.link == parent {
                let a = shapeIndexMap[si], b = shapeIndexMap[oi]
                excludedPairs.insert(.init(min(a, b), max(a, b)))
            }
        }
        for (a, b) in filters {
            let da = shapeIndexMap[a], db = shapeIndexMap[b]
            excludedPairs.insert(.init(min(da, db), max(da, db)))
        }
        d.excludedShapePairs = excludedPairs.sorted { ($0.a, $0.b) < ($1.a, $1.b) }
        return d
    }
}

extension SteelSimulation {
    var isHomogeneous: Bool {
        if let batched {
            let u = batched.unifiedState
            guard u.worldCount > 0 else { return true }
            let nq0 = u.worldCoordStart[1] - u.worldCoordStart[0]
            let nd0 = u.worldDofStart[1] - u.worldDofStart[0]
            let nb0 = u.worldBodyStart[1] - u.worldBodyStart[0]
            for w in 1..<u.worldCount {
                if (u.worldCoordStart[w + 1] - u.worldCoordStart[w]) != nq0
                    || (u.worldDofStart[w + 1] - u.worldDofStart[w]) != nd0
                    || (u.worldBodyStart[w + 1] - u.worldBodyStart[w]) != nb0
                {
                    return false
                }
            }
            return true
        }
        return true
    }

    var bucketCount: Int {
        if let batched { return batched.bucketCount }
        return 1
    }

    func worldOffsets() -> (coords: [UInt32], dofs: [UInt32], bodies: [UInt32]) {
        if let batched {
            let u = batched.unifiedState
            return (
                u.worldCoordStart.map(UInt32.init),
                u.worldDofStart.map(UInt32.init),
                u.worldBodyStart.map(UInt32.init)
            )
        }
        var c = [UInt32](), d = [UInt32](), b = [UInt32]()
        c.reserveCapacity(worlds + 1)
        d.reserveCapacity(worlds + 1)
        b.reserveCapacity(worlds + 1)
        for w in 0...worlds {
            c.append(UInt32(w * coordsPerWorld))
            d.append(UInt32(w * dofsPerWorld))
            b.append(UInt32(w * linksPerWorld))
        }
        return (c, d, b)
    }

    func bucketInfo(_ index: Int) throws -> (info: steel_bucket_info, worldIds: [UInt32]) {
        guard (0..<bucketCount).contains(index) else {
            throw SteelCError.invalid("bucket index \(index) out of range 0..<\(bucketCount)")
        }
        var info = steel_bucket_info()
        info.struct_size = UInt32(MemoryLayout<steel_bucket_info>.size)
        info.bucket_index = UInt32(index)
        if let batched {
            let bucket = batched.buckets[index]
            let m = bucket.compiled.model
            info.world_count = UInt32(bucket.worldCount)
            info.is_pure_homogeneous = bucket.isPureHomogeneous ? 1 : 0
            info.total_coords = UInt32(m.coordCount)
            info.total_dofs = UInt32(m.dofCount)
            info.total_links = UInt32(m.bodyCount)
            if m.isUniformWorldLayout && bucket.worldCount > 0 {
                info.coords_per_world = UInt32(m.coordCount / bucket.worldCount)
                info.dofs_per_world = UInt32(m.dofCount / bucket.worldCount)
                info.links_per_world = UInt32(m.bodyCount / bucket.worldCount)
            }
            return (info, bucket.sourceWorlds.map(UInt32.init))
        }
        info.world_count = UInt32(worlds)
        info.is_pure_homogeneous = 1
        info.coords_per_world = UInt32(coordsPerWorld)
        info.dofs_per_world = UInt32(dofsPerWorld)
        info.links_per_world = UInt32(linksPerWorld)
        info.total_coords = UInt32(worlds * coordsPerWorld)
        info.total_dofs = UInt32(worlds * dofsPerWorld)
        info.total_links = UInt32(worlds * linksPerWorld)
        return (info, (0..<worlds).map(UInt32.init))
    }

    func bucketView(_ index: Int, id: Int) throws -> (buffer: MTLBuffer, offset: Int, shape: [Int], writable: Bool) {
        guard (0..<bucketCount).contains(index) else {
            throw SteelCError.invalid("bucket index \(index) out of range 0..<\(bucketCount)")
        }
        guard let batched else {
            return try view(id)
        }
        let bucket = batched.buckets[index]
        let state = bucket.state
        let m = bucket.compiled.model
        let W = bucket.worldCount
        let uniform = m.isUniformWorldLayout && W > 0
        let nq = uniform ? m.coordCount / W : 0
        let nd = uniform ? m.dofCount / W : 0
        let nb = uniform ? m.bodyCount / W : 0
        let dofBlock = m.dofCount * 4
        let inputWritable = batched.unifiedState.isZeroCopyAlias || useBucketInputs
        if id == STEEL_BUFFER_BODY_WRENCH {
            _ = bucket.residentSolver.bodyWrenchControl()
            return (state.controls, 3 * dofBlock, uniform ? [W, nb, 6] : [m.bodyCount, 6], inputWritable)
        }
        switch id {
        case STEEL_BUFFER_JOINT_Q:
            return (state.coordinates, 0, uniform ? [W, nq] : [m.coordCount], false)
        case STEEL_BUFFER_JOINT_QD:
            return (state.velocities, 0, uniform ? [W, nd] : [m.dofCount], false)
        case STEEL_BUFFER_TARGET_POS:
            return (state.controls, 0, uniform ? [W, nd] : [m.dofCount], inputWritable)
        case STEEL_BUFFER_TARGET_VEL:
            return (state.controls, dofBlock, uniform ? [W, nd] : [m.dofCount], inputWritable)
        case STEEL_BUFFER_JOINT_TORQUE:
            return (state.controls, 2 * dofBlock, uniform ? [W, nd] : [m.dofCount], inputWritable)
        case STEEL_BUFFER_BODY_POSITION:
            return (state.bodyPositions, 0, uniform ? [W, nb, 4] : [m.bodyCount, 4], false)
        case STEEL_BUFFER_BODY_ROTATION:
            return (state.linkRotations, 0, uniform ? [W, nb, 4] : [m.bodyCount, 4], false)
        case STEEL_BUFFER_BODY_PARENT_F:
            guard let buffer = bucket.residentSolver.bodyParentForceBuffer else {
                throw SteelCError.invalid("body_parent_f was not requested at construction")
            }
            return (buffer, 0, uniform ? [W, nb, 6] : [m.bodyCount, 6], false)
        default:
            throw SteelCError.invalid("unknown buffer id \(id)")
        }
    }
}

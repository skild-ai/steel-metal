// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
import simd
import SteelCore
import SteelMetal
import SteelScene

extension SteelModelBuilder {
    func addMimic(follower: Int, leader: Int, offset: Float, scale: Float, enabled: Bool) throws {
        guard links.indices.contains(follower), links.indices.contains(leader), follower != leader,
            scale.isFinite, offset.isFinite
        else { throw SteelCError.invalid("invalid mimic endpoints or coefficients") }
        if let imported {
            let f = imported.layout.sceneJointOfSteelJoint[follower], l = imported.layout.sceneJointOfSteelJoint[leader]
            try imported.edit { scene in
                guard scene.joints[f].mimic == nil, !scene.mimicConstraints.contains(where: { $0.follower == f }) else {
                    throw SteelCError.invalid("joint already has a mimic")
                }
                scene.mimicConstraints.append(.init(follower: f, leader: l, offset: Double(offset), scale: Double(scale),
                                                    enabled: enabled))
            }
        } else {
            let f = links[follower].desc, l = links[leader].desc
            let scalar = [Int32(STEEL_JOINT_PRISMATIC), Int32(STEEL_JOINT_REVOLUTE), Int32(STEEL_JOINT_D6)]
            guard scalar.contains(f.joint_type), scalar.contains(l.joint_type), f.velocityWidth <= l.velocityWidth,
                !mimics.contains(where: { $0.follower == follower })
            else {
                throw SteelCError.invalid("mimic joints require compatible scalar coordinates and a unique follower")
            }
            mimics.append((follower, leader, offset, scale, enabled))
        }
    }

    func addClosure(kind: Int32, parent: Int, child: Int, a: steel_transform, b: steel_transform, enabled: Bool) throws {
        guard parent == -1 || links.indices.contains(parent), links.indices.contains(child), parent != child else {
            throw SteelCError.invalid("closure requires distinct valid body indices")
        }
        for frame in [a, b] {
            let q = SIMD4(frame.rotation.0, frame.rotation.1, frame.rotation.2, frame.rotation.3)
            let len = simd_length_squared(q)
            guard len.isFinite, len > 1e-12,
                [frame.position.0, frame.position.1, frame.position.2].allSatisfy(\.isFinite)
            else { throw SteelCError.invalid("closure frames require finite positions and nonzero finite rotations") }
        }
        let joint: SceneDescription.Joint.Kind
        switch kind {
        case Int32(STEEL_JOINT_FIXED): joint = .fixed
        case Int32(STEEL_JOINT_BALL): joint = .ball
        case Int32(STEEL_JOINT_REVOLUTE): joint = .revolute
        default: throw SteelCError.invalid("a closure must be fixed, ball, or revolute")
        }
        let pa = SteelImportedModel.pose(a), pb = SteelImportedModel.pose(b)
        if let imported {
            let childBody = imported.layout.sceneBodyOfSteelBody[child]
            let parentBody = parent < 0 ? nil : imported.layout.sceneBodyOfSteelBody[parent]
            try imported.edit { scene in
                var loop = SceneDescription.Joint(
                    name: "closure\(scene.joints.count)", kind: joint, parent: parentBody,
                    child: childBody, parentFrame: pa, childFrame: pb)
                if joint == .revolute { loop.dofs[0].axis = SIMD3(0, 0, 1) }
                loop.isLoopClosure = true
                loop.loopEnabled = enabled
                scene.joints.append(loop)
            }
        } else {
            let axis = SIMD3<Double>(0, 0, 1)
            let rest = pa.rotation * pb.rotation.inverse
            closures.append(
                .init(
                    bodyA: Int32(parent), bodyB: Int32(child), rA: F3(pa.position), rB: F3(pb.position),
                    lockRotation: joint == .fixed, restRotation: Quat(vector: SIMD4<Float>(rest.vector)),
                    hingeAxes: joint == .revolute ? (F3(pa.rotation.act(axis)), F3(pb.rotation.act(axis))) : nil, enabled: enabled))
        }
    }
}

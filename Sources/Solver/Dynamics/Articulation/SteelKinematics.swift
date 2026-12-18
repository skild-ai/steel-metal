// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene
import simd

extension SteelModel {
    func jointTransform(_ j: Int, q: [Float]) -> Transform {
        let type = SteelJointType(rawValue: jointType[j])!
        let qs = Int(jointQStart[j])
        switch type {
        case .prismatic:
            return Transform(
                position: jointAxis[j] * q[qs],
                rotation: Quat(real: 1, imag: .zero))
        case .revolute:
            return Transform(
                position: .zero,
                rotation: Quat(angle: q[qs], axis: jointAxis[j]))
        case .fixed:
            return .identity
        case .ball:
            return Transform(
                position: .zero,
                rotation: Quat(
                    ix: q[qs], iy: q[qs + 1],
                    iz: q[qs + 2], r: q[qs + 3]))
        case .d6:
            let ds = Int(jointQdStart[j]), de = Int(jointQdStart[j + 1])
            let linearEnd = ds + Int(jointD6LinearDofCount[j])
            var pose = Transform.identity
            for d in ds..<linearEnd { pose.position += solveAxis(d) * q[qs + d - ds] }
            for d in linearEnd..<de { pose.rotation *= Quat(angle: q[qs + d - ds], axis: solveAxis(d)) }
            return pose
        case .free:
            return Transform(
                position: F3(q[qs], q[qs + 1], q[qs + 2]),
                rotation: Quat(
                    ix: q[qs + 3], iy: q[qs + 4],
                    iz: q[qs + 5], r: q[qs + 6]))
        case .cable:
            if jointIsInextensibleCable(j) {
                return Transform(
                    position: .zero,
                    rotation: Quat(
                        ix: q[qs], iy: q[qs + 1],
                        iz: q[qs + 2], r: q[qs + 3]))
            }
            return Transform(
                position: F3(q[qs], q[qs + 1], q[qs + 2]),
                rotation: Quat(
                    ix: q[qs + 3], iy: q[qs + 4],
                    iz: q[qs + 5], r: q[qs + 6]))
        }
    }

    /// Populate world poses and COMs for one tree and return its solve-frame origin.
    func forwardKinematics(
        _ state: SteelState, art: Int, bodyQ: inout [Transform], bodyComWorld: inout [F3]
    ) -> F3 {
        let jStart = Int(articulationJointStart[art])
        let jEnd = Int(articulationJointStart[art + 1])
        for j in jStart..<jEnd {
            let parent = Int(jointParent[j])
            let child = Int(jointChild[j])
            var xwpj = jointXp[j]
            if parent >= 0 { xwpj = bodyQ[parent] * xwpj }
            let xj = jointTransform(j, q: state.q)
            let xwc = xwpj * xj * jointXc[j].inverse
            bodyQ[child] = xwc
            bodyComWorld[child] = xwc.point(bodyCom[child])
        }
        // Origin = root body COM (articulation-local solve frame anchor).
        let rootChild = Int(jointChild[jStart])
        return bodyComWorld[rootChild]
    }

    /// Joint twist and acceleration bias, expressed about the articulation origin.
    func jointMotion(
        _ j: Int, q: [Float], rates: [Float], frame: Transform, origin: F3, subspace: inout [SpatialVector]
    ) -> (SpatialVector, F3, F3) {
        let type = SteelJointType(rawValue: jointType[j])!
        let ds = Int(jointQdStart[j])
        let anchorLocal = frame.position - origin
        let rot = frame.rotation
        var vj = SpatialVector.zero
        var slideVelocity = F3.zero
        var angularBias = F3.zero
        switch type {
        case .prismatic:
            let axis = rot.act(jointAxis[j])
            // Pure translation has no lever term.
            subspace[ds] = SpatialVector(lin: axis, ang: .zero)
            vj = rates[ds] * subspace[ds]
        case .revolute:
            let axis = rot.act(jointAxis[j])
            subspace[ds] = SpatialVector(lin: .zero, ang: axis)
                .twistTranslated(destMinusSource: -anchorLocal)
            vj = rates[ds] * subspace[ds]
        case .fixed:
            break
        case .ball:
            for a in 0..<3 {
                var e = F3.zero
                e[a] = 1
                let axis = rot.act(e)
                subspace[ds + a] = SpatialVector(lin: .zero, ang: axis)
                    .twistTranslated(destMinusSource: -anchorLocal)
                vj = vj + rates[ds + a] * subspace[ds + a]
            }
        case .d6:
            let de = Int(jointQdStart[j + 1])
            let cs = Int(jointQStart[j])
            let linearEnd = ds + Int(jointD6LinearDofCount[j])
            let pivot = anchorLocal + rot.act(jointTransform(j, q: q).position)
            var chain = rot
            for d in ds..<de {
                let localAxis = solveAxis(d)
                if d < linearEnd {
                    let axis = rot.act(localAxis)
                    subspace[d] = SpatialVector(lin: axis, ang: .zero)
                    slideVelocity += axis * rates[d]
                } else {
                    let axis = chain.act(localAxis)
                    subspace[d] = SpatialVector(lin: simd_cross(axis, -pivot), ang: axis)
                    angularBias += simd_cross(vj.ang, axis * rates[d])
                    chain *= Quat(angle: q[cs + d - ds], axis: localAxis)
                }
                vj = vj + rates[d] * subspace[d]
            }
        case .free:
            // Public convention: (v_com_world, ω_world), with the
            // basis rotated by the authored root-anchor rotation.
            for a in 0..<3 {
                var e = F3.zero
                e[a] = 1
                let axis = rot.act(e)
                subspace[ds + a] = SpatialVector(lin: axis, ang: .zero)
                subspace[ds + 3 + a] = SpatialVector(lin: .zero, ang: axis)
            }
            let vLocal = F3(rates[ds], rates[ds + 1], rates[ds + 2])
            let wLocal = F3(
                rates[ds + 3], rates[ds + 4],
                rates[ds + 5])
            vj = SpatialVector(lin: rot.act(vLocal), ang: rot.act(wLocal))
        case .cable:
            if jointIsInextensibleCable(j) {
                for a in 0..<3 {
                    var e = F3.zero
                    e[a] = 1
                    let axis = rot.act(e)
                    subspace[ds + a] = SpatialVector(lin: .zero, ang: axis)
                        .twistTranslated(destMinusSource: -anchorLocal)
                    vj = vj + rates[ds + a] * subspace[ds + a]
                }
            } else {
                // Extensible 6-DOF rod: relative linear/angular velocity of child COM in parent anchor frame.
                let child = Int(jointChild[j])
                let xwc = frame * jointTransform(j, q: q) * jointXc[j].inverse
                let pivot = xwc.point(bodyCom[child]) - origin
                for a in 0..<3 {
                    var e = F3.zero
                    e[a] = 1
                    let axis = rot.act(e)
                    subspace[ds + a] = SpatialVector(lin: axis, ang: .zero)
                    subspace[ds + 3 + a] = SpatialVector(lin: .zero, ang: axis)
                        .twistTranslated(destMinusSource: -pivot)
                }
                for d in ds..<(ds + 6) {
                    vj = vj + rates[d] * subspace[d]
                }
                let vRel = rot.act(F3(rates[ds], rates[ds + 1], rates[ds + 2]))
                slideVelocity = vRel
            }
        }

        return (vj, slideVelocity, angularBias)
    }

    func worldBodyState(_ body: Int, pose: Transform, velocity: SpatialVector, origin: F3) -> SteelBodyState {
        if let twist = passthroughTwists[body] {
            let com = pose.rotation.act(bodyCom[body])
            return SteelBodyState(
                pose: pose, linearVelocity: twist.linear - simd_cross(twist.angular, com),
                angularVelocity: twist.angular)
        }
        return SteelBodyState(
            pose: pose, linearVelocity: velocity.lin + simd_cross(velocity.ang, pose.position - origin),
            angularVelocity: velocity.ang)
    }
}

extension CompiledScene {
    /// Authored body poses and COM twists reconstructed without allocating a dynamics or contact solver.
    package func initialBodyStates() -> [SceneBodyState] {
        let model = model.integrated()
        var poses = Array(repeating: Transform.identity, count: model.bodyCount)
        var coms = Array(repeating: F3.zero, count: model.bodyCount)
        var velocities = Array(repeating: SpatialVector.zero, count: model.bodyCount)
        var subspace = Array(repeating: SpatialVector.zero, count: model.dofCount)
        var states = Array(
            repeating: SteelBodyState(pose: .identity, linearVelocity: .zero, angularVelocity: .zero),
            count: model.bodyCount)
        for art in 0..<model.articulationCount {
            let origin = model.forwardKinematics(initialState, art: art, bodyQ: &poses, bodyComWorld: &coms)
            for j in Int(model.articulationJointStart[art])..<Int(model.articulationJointStart[art + 1]) {
                let parent = Int(model.jointParent[j]), child = Int(model.jointChild[j])
                let frame = parent >= 0 ? poses[parent] * model.jointXp[j] : model.jointXp[j]
                let (relative, _, _) = model.jointMotion(
                    j, q: initialState.q, rates: initialState.qd, frame: frame, origin: origin, subspace: &subspace)
                velocities[child] = (parent >= 0 ? velocities[parent] : .zero) + relative
                states[child] = model.worldBodyState(
                    child, pose: poses[child], velocity: velocities[child], origin: origin)
            }
        }
        return bodyStates(states)
    }
}

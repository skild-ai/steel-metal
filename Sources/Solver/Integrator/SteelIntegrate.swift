// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene
import Dispatch
import Foundation

/// Rotation by the world angular velocity `w` over `dt`: Newton's first-order
/// update `normalize(r + 0.5 (w, 0) r dt)` (kernels.py `jcalc_integrate`).
/// Metal: `steel_rotation_step`.
@inline(__always)
func steelRotationStep(_ r: Quat, _ w: F3, _ dt: Float) -> Quat {
    (r + Quat(real: 0, imag: w) * r * (0.5 * dt)).normalized
}

extension SteelCPUSolver {

    /// Integrate generalized coordinates from the solved velocity
    /// (symplectic Euler).
    func integrate(_ state: inout SteelState, velocity: [Float], dt: Float) {
        integrate(
            &state, positionVelocity: velocity,
            finalVelocity: velocity, dt: dt)
    }

    /// Integrate the pose from the position pass while committing the final
    /// velocity pass in one traversal. With no velocity pass the two inputs
    /// alias.
    func integrate(
        _ state: inout SteelState,
        positionVelocity: [Float], finalVelocity: [Float],
        dt: Float
    ) {
        state.time += Double(dt)
        precondition(
            positionVelocity.count == model.dofCount
                && finalVelocity.count == model.dofCount)
        // Drag is already resolved with forces and constraints. Altering
        // generalized velocities here can inject energy into coupled bodies.
        // Newton's semi-implicit Euler is the exception: its free-root damping
        // and first-order rotation update are reproduced exactly.
        // Snapshot world COM twists before integration for spatial-cable relative-twist
        // integration and inextensible-cable carried momenta.
        let needPostTwists = articulationIsSpatialCable.contains(true) || !carriedValid.isEmpty
        var posComTwists: [SpatialVector] = []
        var finalComTwists: [SpatialVector] = []
        if needPostTwists {
            posComTwists = Array(repeating: .zero, count: model.bodyCount)
            finalComTwists = Array(repeating: .zero, count: model.bodyCount)
            for art in 0..<model.articulationCount where articulationIsSpatialCable[art] || (!carriedValid.isEmpty && articulationIsInextensibleCable[art]) {
                let origin = articulationOrigin[art]
                let j0 = Int(model.articulationJointStart[art])
                let j1 = Int(model.articulationJointStart[art + 1])
                var vPosSpatial = Array(repeating: SpatialVector.zero, count: j1 - j0)
                var vFinSpatial = Array(repeating: SpatialVector.zero, count: j1 - j0)
                for j in j0..<j1 {
                    let localIdx = j - j0
                    let anc = Int(model.jointAncestor[j])
                    var vp = anc >= 0 ? vPosSpatial[anc - j0] : .zero
                    var vf = anc >= 0 ? vFinSpatial[anc - j0] : .zero
                    for d in Int(model.jointQdStart[j])..<Int(model.jointQdStart[j + 1]) {
                        vp = vp + positionVelocity[d] * jointS[d]
                        vf = vf + finalVelocity[d] * jointS[d]
                    }
                    vPosSpatial[localIdx] = vp
                    vFinSpatial[localIdx] = vf
                    let child = Int(model.jointChild[j])
                    let comLocal = bodyComWorld[child] - origin
                    posComTwists[child] = SpatialVector(lin: vp.lin + simd_cross(vp.ang, comLocal), ang: vp.ang)
                    finalComTwists[child] = SpatialVector(lin: vf.lin + simd_cross(vf.ang, comLocal), ang: vf.ang)
                }
            }
        }

        for j in 0..<model.jointCount {
            let art = Int(model.jointArticulation[j])
            let ds = Int(model.jointQdStart[j])
            if !articulationActive[art] {
                for d in ds..<Int(model.jointQdStart[j + 1]) { state.qd[d] = 0 }
                continue
            }
            let type = SteelJointType(rawValue: model.jointType[j])!
            let cs = Int(model.jointQStart[j])
            if model.jointIsPrescribed(j) { continue }
            switch type {
            case .fixed:
                break
            case .prismatic, .revolute, .d6:
                for d in ds..<Int(model.jointQdStart[j + 1]) {
                    state.qd[d] = finalVelocity[d]
                    state.q[cs + d - ds] += positionVelocity[d] * dt
                }
            case .ball:
                let w = F3(
                    positionVelocity[ds],
                    positionVelocity[ds + 1],
                    positionVelocity[ds + 2])
                var r = Quat(
                    ix: state.q[cs], iy: state.q[cs + 1],
                    iz: state.q[cs + 2], r: state.q[cs + 3])
                r = steelRotationStep(r, w, dt)
                state.q[cs] = r.imag.x
                state.q[cs + 1] = r.imag.y
                state.q[cs + 2] = r.imag.z
                state.q[cs + 3] = r.real
                let wFinal = F3(
                    finalVelocity[ds], finalVelocity[ds + 1],
                    finalVelocity[ds + 2])
                state.qd[ds] = wFinal.x
                state.qd[ds + 1] = wFinal.y
                state.qd[ds + 2] = wFinal.z
            case .cable:
                if model.jointIsInextensibleCable(j) {
                    let w = F3(
                        positionVelocity[ds],
                        positionVelocity[ds + 1],
                        positionVelocity[ds + 2])
                    var r = Quat(
                        ix: state.q[cs], iy: state.q[cs + 1],
                        iz: state.q[cs + 2], r: state.q[cs + 3])
                    r = steelRotationStep(r, w, dt)
                    state.q[cs] = r.imag.x
                    state.q[cs + 1] = r.imag.y
                    state.q[cs + 2] = r.imag.z
                    state.q[cs + 3] = r.real
                    state.qd[ds] = finalVelocity[ds]
                    state.qd[ds + 1] = finalVelocity[ds + 1]
                    state.qd[ds + 2] = finalVelocity[ds + 2]
                } else {
                    let art = Int(model.jointArticulation[j])
                    let parent = Int(model.jointParent[j])
                    let child = Int(model.jointChild[j])
                    if articulationIsSpatialCable[art] {
                        // Exact Rodrigues relative-twist integration (Newton `_integrate_relative_twists`).
                        var frame = model.jointXp[j].rotation
                        var vp = F3.zero, wp = F3.zero, parentArm = F3.zero
                        var dp = Quat(real: 1, imag: .zero)
                        var parentShift = F3.zero
                        if parent >= 0 {
                            frame = (bodyQ[parent].rotation * frame).normalized
                            vp = frame.inverse.act(posComTwists[parent].lin)
                            wp = frame.inverse.act(posComTwists[parent].ang)
                            parentArm = model.jointXp[j].inverse.point(model.bodyCom[parent])
                            if model.bodyMotionParameters[parent].w == 0 {
                                dp = SteelRodMaterial.rotationIncrement(wp, dt: dt)
                                parentShift = dt * vp - SteelRodMaterial.rotationDisplacement(dp, parentArm)
                            }
                        }
                        let vc = frame.inverse.act(posComTwists[child].lin)
                        let wc = frame.inverse.act(posComTwists[child].ang)
                        let dc = SteelRodMaterial.rotationIncrement(wc, dt: dt)
                        let x = F3(state.q[cs], state.q[cs + 1], state.q[cs + 2])
                        let r = Quat(ix: state.q[cs + 3], iy: state.q[cs + 4], iz: state.q[cs + 5], r: state.q[cs + 6])
                        let childArm = model.jointXc[j].inverse.point(model.bodyCom[child])
                        let childShift = dt * vc - SteelRodMaterial.rotationDisplacement(dc, r.act(childArm))
                        let x1 = dp.inverse.act(x + (childShift - parentShift))
                        let r1 = (dp.inverse * dc * r).normalized
                        let vpF = parent >= 0 ? frame.inverse.act(finalComTwists[parent].lin) : .zero
                        let wpF = parent >= 0 ? frame.inverse.act(finalComTwists[parent].ang) : .zero
                        let vcF = frame.inverse.act(finalComTwists[child].lin)
                        let wcF = frame.inverse.act(finalComTwists[child].ang)
                        let separation = x1 + r1.act(childArm) - parentArm
                        let linear = dp.inverse.act(vcF - vpF) - simd_cross(dp.inverse.act(wpF), separation)
                        let angular = dp.inverse.act(wcF - wpF)
                        state.q[cs] = x1.x
                        state.q[cs + 1] = x1.y
                        state.q[cs + 2] = x1.z
                        state.q[cs + 3] = r1.imag.x
                        state.q[cs + 4] = r1.imag.y
                        state.q[cs + 5] = r1.imag.z
                        state.q[cs + 6] = r1.real
                        state.qd[ds] = linear.x
                        state.qd[ds + 1] = linear.y
                        state.qd[ds + 2] = linear.z
                        state.qd[ds + 3] = angular.x
                        state.qd[ds + 4] = angular.y
                        state.qd[ds + 5] = angular.z
                    } else {
                        let v = F3(positionVelocity[ds], positionVelocity[ds + 1], positionVelocity[ds + 2])
                        let w = F3(positionVelocity[ds + 3], positionVelocity[ds + 4], positionVelocity[ds + 5])
                        var p = F3(state.q[cs], state.q[cs + 1], state.q[cs + 2])
                        let r = Quat(ix: state.q[cs + 3], iy: state.q[cs + 4], iz: state.q[cs + 5], r: state.q[cs + 6])
                        let rAc = model.jointXc[j].inverse.point(model.bodyCom[child])
                        let rNew = steelRotationStep(r, w, dt)
                        p += (v - simd_cross(w, r.act(rAc))) * dt
                        state.q[cs] = p.x
                        state.q[cs + 1] = p.y
                        state.q[cs + 2] = p.z
                        state.q[cs + 3] = rNew.imag.x
                        state.q[cs + 4] = rNew.imag.y
                        state.q[cs + 5] = rNew.imag.z
                        state.q[cs + 6] = rNew.real
                        for k in 0..<6 { state.qd[ds + k] = finalVelocity[ds + k] }
                    }
                }
            case .free:
                let isRoot = model.jointParent[j] < 0
                let child = Int(model.jointChild[j])
                let kinematic = model.bodyMotionParameters[child].w != 0
                let v = F3(
                    positionVelocity[ds],
                    positionVelocity[ds + 1],
                    positionVelocity[ds + 2])
                let w = F3(
                    positionVelocity[ds + 3],
                    positionVelocity[ds + 4],
                    positionVelocity[ds + 5])

                var p = F3(state.q[cs], state.q[cs + 1], state.q[cs + 2])
                var r = Quat(
                    ix: state.q[cs + 3], iy: state.q[cs + 4],
                    iz: state.q[cs + 5], r: state.q[cs + 6])
                // Lever from the child anchor to the COM in anchor coords.
                let rAc = model.jointXc[j].inverse.point(model.bodyCom[child])
                let rNew = steelRotationStep(r, w, dt)
                if isRoot {
                    // Reconstruct the anchor from the integrated COM: kills
                    // the O(ω²·|r|·dt²) drift of the linearized update.
                    let xComNew = p + r.act(rAc) + v * dt
                    p = xComNew - rNew.act(rAc)
                } else {
                    let dpdt = v - simd_cross(w, r.act(rAc))
                    p += dpdt * dt
                }
                r = rNew
                state.q[cs] = p.x
                state.q[cs + 1] = p.y
                state.q[cs + 2] = p.z
                state.q[cs + 3] = r.imag.x
                state.q[cs + 4] = r.imag.y
                state.q[cs + 5] = r.imag.z
                state.q[cs + 6] = r.real
                var vFinal = F3(
                    finalVelocity[ds], finalVelocity[ds + 1],
                    finalVelocity[ds + 2])
                var wFinal = F3(finalVelocity[ds + 3], finalVelocity[ds + 4], finalVelocity[ds + 5])
                if isRoot && !kinematic {
                    // Authored root damping, and Newton's fallback angular
                    // rate, act on the stored velocity after advancing pose.
                    let material = model.bodyMotionParameters[child]
                    vFinal *= max(1 - material.y * dt, 0)
                    let angular = material.x >= 0 ? material.x : options.angularDamping
                    wFinal *= max(1 - angular * dt, 0)
                }
                state.qd[ds] = vFinal.x
                state.qd[ds + 1] = vFinal.y
                state.qd[ds + 2] = vFinal.z
                state.qd[ds + 3] = wFinal.x
                state.qd[ds + 4] = wFinal.y
                state.qd[ds + 5] = wFinal.z
            }
        }

        // Commit Dahl hysteresis history at the newly integrated pose.
        if !dahlJointInitialized.isEmpty {
            for j in 0..<model.jointCount where model.jointType[j] == SteelJointType.cable.rawValue {
                let decay = model.jointDahlTau[j], limit = model.jointDahlEpsMax[j]
                guard decay > 0 && limit > 0 else { continue }
                let cs = Int(model.jointQStart[j])
                let ds = Int(model.jointQdStart[j])
                let isInext = model.jointIsInextensibleCable(j)
                let qi = isInext ? cs : cs + 3
                let q = Quat(ix: state.q[qi], iy: state.q[qi + 1], iz: state.q[qi + 2], r: state.q[qi + 3])
                let (strain, _) = SteelRodMaterial.strain(q, rest: model.jointRestQ[j])
                let delta = SteelRodMaterial.angleDelta(strain, dahlJointStrain[j])
                var stress = F3.zero
                if dahlJointInitialized[j] {
                    let angBase = isInext ? ds : ds + 3
                    for i in 0..<3 {
                        let bound = limit * model.passiveStiffness[angBase + i]
                        if bound > 0 {
                            let s = SteelRodMaterial.advanceDahlStress(
                                previous: dahlJointStress[j][i], increment: delta[i], envelope: bound, decay: decay)
                            stress[i] = max(-bound, min(bound, s))
                        }
                    }
                }
                dahlJointStrain[j] = strain
                dahlJointStress[j] = stress
                dahlJointInitialized[j] = true
            }
            if !model.closureIsCable.isEmpty && model.closureIsCable.contains(1) {
                forwardKinematics(state)
                for c in 0..<model.closureBodyA.count where model.closureIsCable[c] != 0 {
                    let decay = model.closureCableDahlTau[c], limit = model.closureCableDahlEpsMax[c]
                    guard decay > 0 && limit > 0 else { continue }
                    let active = !closureBroken[c] && model.closureIsInitiallyEnabled(c)
                    let bodyA = Int(model.closureBodyA[c]), bodyB = Int(model.closureBodyB[c])
                    let qA = bodyA >= 0 ? bodyQ[bodyA].rotation : Quat(real: 1, imag: .zero)
                    let Rp = (qA * model.closureCableParentRot[c]).normalized
                    let Rc = (bodyQ[bodyB].rotation * model.closureCableChildRot[c]).normalized
                    let qRel = (Rp.conjugate * Rc).normalized
                    let (strain, _) = SteelRodMaterial.strain(qRel, rest: model.closureCableRestQ[c])
                    let delta = SteelRodMaterial.angleDelta(strain, dahlClosureStrain[c])
                    var stress = F3.zero
                    if active && dahlClosureInitialized[c] {
                        let base6 = c * 6
                        for i in 0..<3 {
                            let bound = limit * model.closureCableKe[base6 + 3 + i]
                            if bound > 0 {
                                let s = SteelRodMaterial.advanceDahlStress(
                                    previous: dahlClosureStress[c][i], increment: delta[i], envelope: bound, decay: decay)
                                stress[i] = max(-bound, min(bound, s))
                            }
                        }
                    }
                    dahlClosureStrain[c] = strain
                    dahlClosureStress[c] = stress
                    dahlClosureInitialized[c] = active
                }
            }
        }

        // Record carried world-COM twists for inextensible cable articulations.
        if !carriedValid.isEmpty {
            for art in 0..<model.articulationCount where articulationIsInextensibleCable[art] {
                let j0 = Int(model.articulationJointStart[art])
                let j1 = Int(model.articulationJointStart[art + 1])
                for j in j0..<j1 {
                    let child = Int(model.jointChild[j])
                    carriedBodyTwist[child] = finalComTwists[child]
                    for c in Int(model.jointQStart[j])..<Int(model.jointQStart[j + 1]) {
                        carriedExpectedQ[c] = state.q[c]
                    }
                    for d in Int(model.jointQdStart[j])..<Int(model.jointQdStart[j + 1]) {
                        carriedExpectedQd[d] = state.qd[d]
                    }
                }
                carriedValid[art] = true
            }
        }
    }

    /// Newton uses one speed scale per articulation for its scalar joint DOFs.
    /// A fused drive is excluded from both the limiting ratio and the scaling.
    private func prescaleJointVelocities(dt: Float) {
        guard !speedLimitedArticulations.isEmpty else { return }
        let fused = options.fuseJointVelocityLimits && options.velocityLimitActivationFraction.isFinite
            && closureDirectPlan == nil
        for art in speedLimitedArticulations where articulationActive[art] {
            let joints = Int(model.articulationJointStart[art])..<Int(model.articulationJointStart[art + 1])
            func eligible(_ d: Int) -> Bool {
                !(fused && !model.clampsExplicitDriveEffort[d] && model.effortLimit[d].isFinite
                  && model.effortLimit[d] > 0 && model.targetKe[d] * dt + model.targetKd[d] > 0)
            }
            var scale: Float = 1
            for j in joints where SteelJointType(rawValue: model.jointType[j])!.hasScalarCoordinates && !model.jointIsPrescribed(j) {
                for d in Int(model.jointQdStart[j])..<Int(model.jointQdStart[j+1]) where eligible(d) {
                    let limit = model.velocityLimit[d], speed = abs(qdWork[d])
                    if limit > 0 && speed > limit { scale = min(scale, limit / speed) }
                }
            }
            if scale == 1 { continue }
            for j in joints where SteelJointType(rawValue: model.jointType[j])!.hasScalarCoordinates && !model.jointIsPrescribed(j) {
                for d in Int(model.jointQdStart[j])..<Int(model.jointQdStart[j+1]) where eligible(d) { qdWork[d] *= scale }
            }
        }
    }

    /// Stages shared by internal and externally generated contacts.
    func prepareStep(_ state: SteelState, dt: Float) {
        state.preconditionLayout(for: model)
        steelPreconditionTimeStep(dt)
        lastStageTimings = SteelStageTimings()
        timingStepStart = DispatchTime.now().uptimeNanoseconds
        var stageStart = timingStepStart
        qdWork = state.qd
        // Validate carried body momenta for inextensible cable articulations:
        // invalidate if state.q or state.qd was edited externally since the previous step.
        if !carriedValid.isEmpty {
            for art in 0..<model.articulationCount where carriedValid[art] {
                let j0 = Int(model.articulationJointStart[art])
                let j1 = Int(model.articulationJointStart[art + 1])
                var valid = true
                outer: for j in j0..<j1 {
                    for c in Int(model.jointQStart[j])..<Int(model.jointQStart[j + 1]) {
                        if state.q[c] != carriedExpectedQ[c] { valid = false; break outer }
                    }
                    for d in Int(model.jointQdStart[j])..<Int(model.jointQdStart[j + 1]) {
                        if state.qd[d] != carriedExpectedQd[d] { valid = false; break outer }
                    }
                }
                carriedValid[art] = valid
            }
        }
        prescaleJointVelocities(dt: dt)
        forwardKinematics(state)
        inverseDynamics(state, dt: dt)
        computeTau(state, dt: dt)
        var now = DispatchTime.now().uptimeNanoseconds
        lastStageTimings.forwardInverseDynamics = Double(now - stageStart) * 1e-9
        // Mass-matrix reuse across substeps (Newton
        // update_mass_matrix_interval): H(q) drifts slowly and L persists.
        let fullRefresh = massFactorTimeStep != dt || stepCounter % max(options.massMatrixInterval, 1) == 0
        if fullRefresh || !pendingMassWorlds.isEmpty {
            let worlds = fullRefresh ? nil : pendingMassWorlds
            stageStart = now
            massMatrix(worlds: worlds)
            now = DispatchTime.now().uptimeNanoseconds
            lastStageTimings.massMatrix = Double(now - stageStart) * 1e-9
            stageStart = now
            factorize(worlds: worlds)
            massFactorTimeStep = dt
            now = DispatchTime.now().uptimeNanoseconds
            lastStageTimings.factorization = Double(now - stageStart) * 1e-9
        }
        stepCounter += 1
        stageStart = now
        predictor(state, dt: dt)
        evaluateJointFrictionLoads(state)
        now = DispatchTime.now().uptimeNanoseconds
        lastStageTimings.forwardInverseDynamics += Double(now - stageStart) * 1e-9
    }

    /// Compatibility and focused-test path using Steel's small built-in
    /// primitive narrow phase. Production hosts should inject the shared
    /// backend-neutral contact stream with the throwing overload below, or
    /// use `stepChecked` for primitive fixtures. This legacy overload exposes
    /// overflow through `rowCapacityUsage` and does not throw.
    public func step(_ state: inout SteelState, dt: Float) {
        precondition(
            model.kinematicRotations.isEmpty,
            "prescribed rotation requires an external contact stream")
        if let reason = constraintScheduleUnsupportedReason() { preconditionFailure(reason) }
        prepareStep(state, dt: dt)
        solveConstraints(&state, dt: dt)
    }

    /// Validated primitive step. Overflow is rejected before integration;
    /// non-finite output is reported instead of accepted as a trajectory.
    public func stepChecked(_ state: inout SteelState, dt: Float) throws {
        guard model.kinematicRotations.isEmpty else {
            throw SteelInputError.kinematicContactsRequireExternalStream
        }
        if let reason = constraintScheduleUnsupportedReason() {
            throw SteelConfigurationError.unsupported(reason)
        }
        try steelValidateTimeStep(dt)
        try state.validateInput(for: model)
        prepareStep(state, dt: dt)
        try solveChecked(&state, contacts: collide(state, dt: dt), dt: dt)
    }

    private func solveChecked(
        _ state: inout SteelState,
        contacts: [ContactPoint], dt: Float
    ) throws {
        let start = DispatchTime.now().uptimeNanoseconds
        buildRows(state, contacts: contacts, dt: dt)
        lastStageTimings.contactRowAssembly +=
            Double(
                DispatchTime.now().uptimeNanoseconds - start) * 1e-9
        guard !rowCapacityUsage.contains(where: \.overflowed) else {
            throw SteelStepError.rowCapacityExceeded(rowCapacityUsage)
        }
        solveConstraints(&state, contacts: contacts, dt: dt, preparedRows: true)
        guard state.q.allSatisfy(\.isFinite), state.qd.allSatisfy(\.isFinite) else {
            throw SteelStepError.nonFiniteState
        }
    }

    /// Full step consuming contacts produced outside the solver. Local
    /// witness points are reconstructed after forward kinematics, so the
    /// stream remains valid across a solver-owned substep.
    public func step(
        _ state: inout SteelState, contacts: RigidContactStream,
        dt: Float
    ) throws {
        if let reason = constraintScheduleUnsupportedReason() {
            throw SteelConfigurationError.unsupported(reason)
        }
        try steelValidateTimeStep(dt)
        try state.validateInput(for: model)
        let validationStart = DispatchTime.now().uptimeNanoseconds
        let runs = try validatedExternalContactRuns(contacts)
        let validationTime =
            DispatchTime.now().uptimeNanoseconds
            - validationStart
        prepareStep(state, dt: dt)
        let stageStart = DispatchTime.now().uptimeNanoseconds
        let points = contactPoints(from: contacts, runs: runs)
        lastStageTimings.contactProduction +=
            Double(
                DispatchTime.now().uptimeNanoseconds - stageStart
                    + validationTime) * 1e-9
        try solveChecked(&state, contacts: points, dt: dt)
    }
}

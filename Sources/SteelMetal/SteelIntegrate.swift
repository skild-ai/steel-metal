import simd
import SteelCore
import Dispatch
import Foundation

/// Rotation by the world angular velocity `w` over `dt`: the exact
/// exponential, or under `SteelIntegrator.semiImplicitEuler` Newton's
/// first-order update `normalize(r + 0.5 (w, 0) r dt)` (kernels.py
/// `jcalc_integrate`). Metal: `steel_rotation_step`.
@inline(__always)
func steelRotationStep(_ r: Quat, _ w: F3, _ dt: Float, newton: Bool) -> Quat {
    if newton { return (r + Quat(real: 0, imag: w) * r * (0.5 * dt)).normalized }
    let angle = simd_length(w) * dt
    return angle > 1e-9 ? (Quat(angle: angle, axis: w / simd_length(w)) * r).normalized : r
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
    /// alias. Passive scalar trees use nonlinear kinetic drift below; the
    /// remaining joint layouts retain their existing integration path.
    func integrate(
        _ state: inout SteelState,
        positionVelocity: [Float], finalVelocity: [Float],
        dt: Float
    ) {
        let initial = state
        defer {
            integrateScalarDrift(
                initial, into: &state, positionVelocity: positionVelocity,
                finalVelocity: finalVelocity, dt: dt)
        }
        state.time += Double(dt)
        precondition(
            positionVelocity.count == model.dofCount
                && finalVelocity.count == model.dofCount)
        // Drag is already resolved with forces and constraints. Altering
        // generalized velocities here can inject energy into coupled bodies.
        // Newton's semi-implicit Euler is the exception: its free-root damping
        // and first-order rotation update are reproduced exactly.
        let newtonIntegrator = options.integrator == .semiImplicitEuler
        for j in 0..<model.jointCount {
            let type = SteelJointType(rawValue: model.jointType[j])!
            let ds = Int(model.jointQdStart[j])
            let cs = Int(model.jointQStart[j])
            if model.jointIsPrescribed(j) && (newtonIntegrator || type != .free || !kinematicArticulations[Int(model.jointArticulation[j])]) { continue }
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
                r = steelRotationStep(r, w, dt, newton: newtonIntegrator)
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
            case .distance:
                let rotation = Quat(
                    ix: state.q[cs + 3], iy: state.q[cs + 4], iz: state.q[cs + 5], r: state.q[cs + 6])
                let w = F3(positionVelocity[ds + 3], positionVelocity[ds + 4], positionVelocity[ds + 5])
                let advanced = steelRotationStep(rotation, w, dt, newton: newtonIntegrator)
                for axis in 0..<3 { state.q[cs + axis] += positionVelocity[ds + axis] * dt }
                for axis in 0..<4 { state.q[cs + 3 + axis] = advanced.vector[axis] }
                for d in ds..<ds + 6 { state.qd[d] = finalVelocity[d] }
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
                var rNew = steelRotationStep(r, w, dt, newton: newtonIntegrator)
                let art = Int(model.jointArticulation[j])
                let useFreeFlow = freeRotationFlows[art]
                let initialBodyRotation = (r * model.jointXc[j].rotation.inverse).normalized
                let effectiveInertia = model.bodyInertia[child] + F3(repeating: model.armature[ds + 3])
                if useFreeFlow {
                    let bodyOmega = initialBodyRotation.inverse.act(w)
                    if let drift = SteelFreeRotation.drift(inertia: effectiveInertia, velocity: bodyOmega, dt: dt) {
                        rNew = (initialBodyRotation * drift * model.jointXc[j].rotation).normalized
                    } else {
                        // Checked run reports bounded nonlinear failure as an
                        // invalid state; never silently fall back to Euler.
                        rNew = Quat(vector: SIMD4<Float>(repeating: .nan))
                    }
                }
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
                    if newtonIntegrator || material.x >= 0 {
                        let angular = material.x >= 0 ? material.x : options.angularDamping
                        wFinal *= max(1 - angular * dt, 0)
                    }
                }
                if useFreeFlow {
                    // The split velocity pass may differ from the pose pass.
                    // Transport its own angular momentum into the new frame.
                    let momentum = initialBodyRotation.act(effectiveInertia * initialBodyRotation.inverse.act(wFinal))
                    let finalBodyRotation = (rNew * model.jointXc[j].rotation.inverse).normalized
                    wFinal = finalBodyRotation.act(finalBodyRotation.inverse.act(momentum) / effectiveInertia)
                }
                state.qd[ds] = vFinal.x
                state.qd[ds + 1] = vFinal.y
                state.qd[ds + 2] = vFinal.z
                state.qd[ds + 3] = wFinal.x
                state.qd[ds + 4] = wFinal.y
                state.qd[ds + 5] = wFinal.z
            }
        }
    }

    /// Newton uses one speed scale per articulation for its scalar joint DOFs.
    /// A fused drive is excluded from both the limiting ratio and the scaling.
    private func prescaleJointVelocities(dt: Float) {
        guard options.integrator == .semiImplicitEuler, !speedLimitedArticulations.isEmpty else { return }
        let fused = options.fuseJointVelocityLimits && options.velocityLimitActivationFraction.isFinite
        for art in speedLimitedArticulations {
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
        prescaleJointVelocities(dt: dt)
        forwardKinematics(state)
        inverseDynamics(state, dt: dt, freeDrift: true)
        computeTau(state, dt: dt)
        var now = DispatchTime.now().uptimeNanoseconds
        lastStageTimings.forwardInverseDynamics = Double(now - stageStart) * 1e-9
        // Mass-matrix reuse across substeps (Newton
        // update_mass_matrix_interval): H(q) drifts slowly and L persists.
        if massFactorTimeStep != dt
            || stepCounter % max(options.massMatrixInterval, 1) == 0
        {
            stageStart = now
            massMatrix()
            now = DispatchTime.now().uptimeNanoseconds
            lastStageTimings.massMatrix = Double(now - stageStart) * 1e-9
            stageStart = now
            factorize()
            massFactorTimeStep = dt
            now = DispatchTime.now().uptimeNanoseconds
            lastStageTimings.factorization = Double(now - stageStart) * 1e-9
        }
        stepCounter += 1
        stageStart = now
        predictor(state, dt: dt)
        evaluateJointFrictionLoads(state)
        predictScalarDrift(state, dt: dt)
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
        let contacts = matchPoints(contacts)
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

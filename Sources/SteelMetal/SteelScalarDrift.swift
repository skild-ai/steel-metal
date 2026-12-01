// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import SteelCore
import simd

extension SteelModel {
    var scalarKineticArticulations: [Bool] {
        var result = [Bool](repeating: false, count: articulationCount)
        if kineticFlowsDisabled { return result }
        for art in 0..<articulationCount {
            guard articulationDofCount[art] > 1 else { continue }
            let range = Int(articulationJointStart[art])..<Int(articulationJointStart[art + 1])
            guard
                range.allSatisfy({ j in
                    if jointIsPrescribed(j) { return false }
                    let t = jointType[j]
                    return t == SteelJointType.fixed.rawValue || t == SteelJointType.revolute.rawValue
                        || t == SteelJointType.prismatic.rawValue
                })
            else { continue }
            let ds = Int(articulationDofStart[art])
            let de = ds + Int(articulationDofCount[art])
            guard
                (ds..<de).allSatisfy({
                    targetKe[$0] == 0 && targetKd[$0] == 0 && !velocityLimit[$0].isFinite && !limitLower[$0].isFinite
                        && !limitUpper[$0].isFinite
                }),
                !(closureBodyA + closureBodyB).contains(where: { b in
                    b >= 0 && range.contains(where: { jointChild[$0] == b })
                })
            else { continue }
            result[art] = true
        }
        return result
    }
}

extension SteelCPUSolver {
    /// Scalar-coordinate passive trees need nonlinear free-flight integration:
    /// Euler can pump energy into light links carrying a heavy payload.
    /// Contacts keep their existing impulse solve; only unconstrained drift
    /// and its coordinate transport are replaced by embedded third-order integration.
    func predictScalarDrift(_ state: SteelState, dt: Float) {
        let joints = scalarDriftJoints
        guard !joints.isEmpty else { return }
        if scalarDriftWorkspace == nil {
            // Material forces belong to the implicit kick, not the unforced
            // kinetic flow. Keep the same integrator when a spring is enabled.
            var kineticModel = model
            kineticModel.passiveStiffness = Array(repeating: 0, count: model.dofCount)
            kineticModel.passiveDamping = Array(repeating: 0, count: model.dofCount)
            scalarDriftWorkspace = SteelCPUSolver(
                model: kineticModel, options: options,
                capacity: SteelCapacity(maxRowsPerWorld: 1), contactStorage: .externalOnly)
        }
        let work = scalarDriftWorkspace!
        work.options = options
        work.gravity = .zero
        prepareScalarKineticBias(state, velocity: state.qd)
        // Remove the kinetic bias through the kick's own (possibly damped)
        // response. The subsequent drift uses the physical, undamped metric.
        for art in 0..<model.articulationCount where scalarDriftArts[art] {
            solveInPlace(art: art, &work.tau, base: Int(model.articulationDofStart[art]))
        }
        for j in joints {
            let d = Int(model.jointQdStart[j])
            vHat[d] -= dt * work.tau[d]
        }
    }

    private func prepareScalarKineticBias(_ state: SteelState, velocity: [Float]) {
        let work = scalarDriftWorkspace!
        var sample = state
        sample.appliedTau = Array(repeating: 0, count: model.dofCount)
        sample.bodyWrenches = []
        sample.qd = velocity
        work.qdWork = velocity
        work.forwardKinematics(sample)
        work.inverseDynamics(sample)
        work.computeTau(sample, dt: 0)
    }

    private func scalarKineticAcceleration(_ state: SteelState, velocity: [Float], refactor: Bool = true) -> [Float] {
        let work = scalarDriftWorkspace!
        work.forwardKinematics(state)
        work.qdWork = velocity
        for art in 0..<model.articulationCount where scalarDriftArts[art] {
            work.motionSweep(state, art: art)
        }
        var bias = work.scalarKineticBiasDouble(state, velocity: velocity)
        if refactor { work.factorizePhysicalMass() }
        for art in 0..<model.articulationCount where scalarDriftArts[art] {
            work.solvePhysicalMassDouble(
                art: art, values: &bias, base: Int(model.articulationDofStart[art]),
                count: Int(model.articulationDofCount[art]))
        }
        return bias.map(Float.init)
    }

    /// Keep the correlated generalized forces in Double through the mass solve.
    /// Rounding each force before an ill-conditioned solve creates acceleration
    /// noise that an adaptive integrator cannot resolve by shortening its step.
    private func scalarKineticBiasDouble(_ state: SteelState, velocity: [Float]) -> [Double] {
        typealias D3 = SIMD3<Double>
        var omega = [D3](repeating: .zero, count: model.bodyCount)
        var angularAcceleration = omega, acceleration = omega, force = omega, torque = omega
        var result = [Double](repeating: 0, count: model.dofCount)
        for art in 0..<model.articulationCount where scalarDriftArts[art] {
            let start = Int(model.articulationJointStart[art]), end = Int(model.articulationJointStart[art + 1])
            for j in start..<end {
                let child = Int(model.jointChild[j]), parent = Int(model.jointParent[j])
                let wp = parent >= 0 ? omega[parent] : .zero
                let ap = parent >= 0 ? angularAcceleration[parent] : .zero
                let lp = parent >= 0 ? acceleration[parent] : .zero
                let r = D3(childCOMOffset(j, state: state))
                let arm = D3(bodyQ[child].rotation.act(model.bodyCom[child] - model.jointXc[j].position))
                var wj = D3.zero, relative = D3.zero
                if model.jointType[j] != SteelJointType.fixed.rawValue {
                    let d = Int(model.jointQdStart[j]), rate = Double(velocity[d])
                    wj = D3(jointS[d].ang) * rate
                    relative =
                        model.jointType[j] == SteelJointType.revolute.rawValue
                        ? cross(wj, arm) : D3(jointS[d].lin) * rate
                }
                omega[child] = wp + wj
                angularAcceleration[child] = ap + cross(wp, wj)
                acceleration[child] =
                    lp + cross(ap, r) + cross(wp, cross(wp, r))
                    + 2 * cross(wp, relative) + cross(wj, cross(wj, arm))
                let rotation = simd_float3x3(bodyQ[child].rotation)
                let inertia = rotation * simd_float3x3(diagonal: model.bodyInertia[child]) * rotation.transpose
                bodyIs[child] = CompositeInertia(
                    mass: model.bodyMass[child],
                    center: bodyComWorld[child] - articulationOrigin[art], rotational: inertia)
                let id = simd_double3x3(columns: (D3(inertia.columns.0), D3(inertia.columns.1), D3(inertia.columns.2)))
                force[child] = Double(model.bodyMass[child]) * acceleration[child]
                torque[child] = id * angularAcceleration[child] + cross(omega[child], id * omega[child])
            }
            for j in stride(from: end - 1, through: start, by: -1) {
                let child = Int(model.jointChild[j]), parent = Int(model.jointParent[j])
                if model.jointType[j] != SteelJointType.fixed.rawValue {
                    let d = Int(model.jointQdStart[j])
                    let arm = D3(bodyQ[child].rotation.act(model.bodyCom[child] - model.jointXc[j].position))
                    let linear =
                        model.jointType[j] == SteelJointType.revolute.rawValue
                        ? cross(D3(jointS[d].ang), arm) : D3(jointS[d].lin)
                    result[d] = -dot(linear, force[child]) - dot(D3(jointS[d].ang), torque[child])
                }
                if parent >= 0 {
                    force[parent] += force[child]
                    torque[parent] += torque[child] + cross(D3(childCOMOffset(j, state: state)), force[child])
                }
            }
        }
        return result
    }

    /// Integrate unforced kinetic flow after the force/contact kick. The
    /// terminal velocity is parallel transported along the position flow;
    /// adding a coordinate correction alone does not preserve kinetic energy.
    func integrateScalarDrift(
        _ initial: SteelState, into state: inout SteelState,
        positionVelocity: [Float], finalVelocity: [Float], dt: Float
    ) {
        guard !scalarDriftJoints.isEmpty else { return }
        let joints = scalarDriftJoints
        let tolerance: Float = 5e-4
        typealias Derivative = (q: [Float], u: [Float], v: [Float])
        func derivative(_ pose: SteelState, _ u: [Float], _ v: [Float]) -> Derivative {
            let a = scalarKineticAcceleration(pose, velocity: u)
            if u == v { return (u, a, a) }
            let b = scalarKineticAcceleration(pose, velocity: v, refactor: false)
            let c = scalarKineticAcceleration(pose, velocity: zip(u, v).map(+), refactor: false)
            return (u, a, c.indices.map { (c[$0] - a[$0] - b[$0]) * 0.5 })
        }
        // Embedded Heun / SSPRK3, matching the Metal kinetic flow. Three
        // derivative evaluations provide both the trajectory and its error.
        func advance(
            _ initial: SteelState, _ positionVelocity: [Float], _ finalVelocity: [Float], _ h: Float
        )
            -> (SteelState, [Float], Float)
        {
            func stage(_ first: Derivative, _ second: Derivative? = nil) -> (SteelState, [Float], [Float]) {
                var pose = initial, u = positionVelocity, v = finalVelocity
                for j in joints {
                    let d = Int(model.jointQdStart[j]), q = Int(model.jointQStart[j])
                    let weight: Float = second == nil ? 1 : 0.25
                    pose.q[q] += h * weight * (first.q[d] + (second?.q[d] ?? 0))
                    u[d] += h * weight * (first.u[d] + (second?.u[d] ?? 0))
                    v[d] += h * weight * (first.v[d] + (second?.v[d] ?? 0))
                }
                return (pose, u, v)
            }
            let a = derivative(initial, positionVelocity, finalVelocity)
            let s2 = stage(a), b = derivative(s2.0, s2.1, s2.2)
            let s3 = stage(a, b), c = derivative(s3.0, s3.1, s3.2)
            var result = initial, u = positionVelocity, error: Float = 0
            var errorU = u.map { _ in Float(0) }, errorV = errorU
            for j in joints {
                let d = Int(model.jointQdStart[j]), q = Int(model.jointQStart[j])
                result.q[q] += h / 6 * (a.q[d] + b.q[d] + 4 * c.q[d])
                u[d] += h / 6 * (a.u[d] + b.u[d] + 4 * c.u[d])
                result.qd[d] = finalVelocity[d] + h / 6 * (a.v[d] + b.v[d] + 4 * c.v[d])
                error = max(error, abs(h / 3 * (2 * c.q[d] - a.q[d] - b.q[d])) / (0.1 * tolerance))
                errorU[d] = h / 3 * (2 * c.u[d] - a.u[d] - b.u[d])
                errorV[d] = h / 3 * (2 * c.v[d] - a.v[d] - b.v[d])
                if !result.q[q].isFinite || !result.qd[d].isFinite || !u[d].isFinite { error = .infinity }
            }
            // Velocity coordinates have different inertial importance. Measure
            // their embedded error in the physical kinetic metric, while the
            // coordinate error above independently protects contact geometry.
            let factors = scalarDriftWorkspace!.preciseFactors
            for art in 0..<model.articulationCount where scalarDriftArts[art] {
                let n = Int(model.articulationDofCount[art]), base = Int(model.articulationDofStart[art])
                let l = factors[art]
                var eu = 0.0, ev = 0.0, ui = 0.0, uf = 0.0, vi = 0.0, vf = 0.0, floor = 0.0
                for col in 0..<n {
                    var du = 0.0, dv = 0.0, xui = 0.0, xuf = 0.0, xvi = 0.0, xvf = 0.0
                    for row in col..<n {
                        let weight = l[row * n + col], d = base + row
                        du += weight * Double(errorU[d])
                        dv += weight * Double(errorV[d])
                        xui += weight * Double(positionVelocity[d])
                        xuf += weight * Double(u[d])
                        xvi += weight * Double(finalVelocity[d])
                        xvf += weight * Double(result.qd[d])
                        floor += weight * weight
                    }
                    eu += du * du
                    ev += dv * dv
                    ui += xui * xui
                    uf += xuf * xuf
                    vi += xvi * xvi
                    vf += xvf * xvf
                }
                error = max(
                    error, Float(sqrt(eu / max(floor + max(ui, uf), 1e-30))) / tolerance,
                    Float(sqrt(ev / max(floor + max(vi, vf), 1e-30))) / tolerance)
            }
            return (result, u, error)
        }
        var current = initial, u = positionVelocity, v = finalVelocity
        var elapsed: Float = 0, h = dt, attempts = 0
        while elapsed < dt {
            attempts += 1
            if attempts > 2048 {
                for j in joints { state.qd[Int(model.jointQdStart[j])] = .nan }
                return
            }
            h = min(h, dt - elapsed)
            let result = advance(current, u, v, h), error = result.2
            let factor = error > 0 ? min(2, max(0.2, 0.9 * pow(error, -1 / 3))) : 2
            if error > 1 {
                if h <= dt / 65536 {
                    for j in joints { state.qd[Int(model.jointQdStart[j])] = .nan }
                    return
                }
                h *= factor
                continue
            }
            current = result.0
            u = result.1
            v = current.qd
            elapsed += h
            h *= factor
        }
        for j in joints {
            let d = Int(model.jointQdStart[j]), q = Int(model.jointQStart[j])
            state.q[q] = current.q[q]
            state.qd[d] = current.qd[d]
        }
    }
}

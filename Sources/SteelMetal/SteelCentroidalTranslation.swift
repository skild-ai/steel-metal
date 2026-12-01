// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import SteelCore
import simd

extension SteelModel {
    /// Root translation can use total body momentum when no translational
    /// rotor inertia anchors an additional mass to the generalized coordinate.
    var centroidalTranslationFlows: [Bool] {
        (0..<articulationCount).map { art in
            if kineticFlowsDisabled { return false }
            let j = Int(articulationJointStart[art])
            let d = Int(jointQdStart[j])
            return articulationJointStart[art + 1] > j + 1
                && bodyMotionParameters[Int(jointChild[j])].y == 0
                && jointType[j] == SteelJointType.free.rawValue && jointParent[j] < 0
                && (d..<d + 3).allSatisfy { armature[$0] == 0 }
                && (j..<Int(articulationJointStart[art + 1])).contains { bodyMass[Int(jointChild[$0])] > 0 }
                && (j..<Int(articulationJointStart[art + 1])).allSatisfy {
                    !jointIsPrescribed($0) && jointType[$0] != SteelJointType.d6.rawValue
                }
        }
    }

}

extension SteelCPUSolver {
    /// Evolve the assembly's translation in COM momentum coordinates. The
    /// frozen predictor contains -h*Jdot*v/(1+theta*linearDrag); undo that
    /// coordinate acceleration before reconstructing the new root velocity.
    /// Torque, actuator and contact impulses still come from the same solve.
    /// This does not replace angular or internal-joint integration.
    func integrateSolvedVelocity(
        _ state: inout SteelState,
        positionVelocity: [Float], finalVelocity: [Float], dt: Float
    ) {
        guard !centroidalTranslationArts.isEmpty else {
            integrate(
                &state, positionVelocity: positionVelocity,
                finalVelocity: finalVelocity, dt: dt)
            return
        }
        // Preserve the constraint-stage geometry/motion used by impulse
        // diagnostics, just as the Metal integration kernel does.
        let saved = (bodyQ, bodyComWorld, articulationOrigin, jointS, bodyV, bodyA, qdWork)
        defer { (bodyQ, bodyComWorld, articulationOrigin, jointS, bodyV, bodyA, qdWork) = saved }
        let transport = centroidalTranslationTargets(
            state, positionVelocity: positionVelocity,
            finalVelocity: finalVelocity, dt: dt)
        integrate(&state, positionVelocity: positionVelocity, finalVelocity: finalVelocity, dt: dt)
        if !transport.isEmpty {
            updateBodyMotion(state)
            for (art, mass, targetCenter, targetMomentum) in transport {
                let j = Int(model.articulationJointStart[art])
                let end = Int(model.articulationJointStart[art + 1])
                let origin = articulationOrigin[art]
                var center = F3.zero
                var momentum = F3.zero
                for k in j..<end {
                    let b = Int(model.jointChild[k])
                    let v = bodyV[b]
                    let m = model.bodyMass[b]
                    center += m * (bodyComWorld[b] - origin)
                    momentum += m * (v.lin + cross(v.ang, bodyComWorld[b] - origin))
                }
                let basis = model.jointXp[j].rotation.inverse
                let dp = basis.act(targetCenter - (origin + center / mass))
                let dv = basis.act((targetMomentum - momentum) / mass)
                let c = Int(model.jointQStart[j])
                let d = Int(model.jointQdStart[j])
                for axis in 0..<3 {
                    state.q[c + axis] += dp[axis]
                    state.qd[d + axis] += dv[axis]
                }
            }
        }
    }

    private func centroidalTranslationTargets(
        _ state: SteelState,
        positionVelocity: [Float], finalVelocity: [Float], dt: Float
    ) -> [(Int, Float, F3, F3)] {
        var targets: [(Int, Float, F3, F3)] = []
        let rate = max(
            model.authoredLinearDamping, model.authoredAngularDamping, options.angularDamping)
        let linearRate = max(model.authoredLinearDamping, 0)
        let scale = 1 + steelDragIntegrationTime(rate: rate, dt: dt) * linearRate
        forwardKinematics(state)
        for art in centroidalTranslationArts {
            let j = Int(model.articulationJointStart[art])
            let end = Int(model.articulationJointStart[art + 1])
            let origin = articulationOrigin[art]
            qdWork = state.qd
            motionSweep(state, art: art)
            var bias = F3.zero
            var center = F3.zero
            var initialMomentum = F3.zero
            var mass: Float = 0
            for k in j..<end {
                let b = Int(model.jointChild[k])
                let m = model.bodyMass[b]
                bias += m * bodyA[b].lin
                mass += m
                center += m * (bodyComWorld[b] - origin)
                initialMomentum += m * (bodyV[b].lin + cross(bodyV[b].ang, bodyComWorld[b] - origin))
            }
            func momentum(_ velocity: [Float]) -> F3 {
                qdWork = velocity
                motionSweep(state, art: art)
                var result = F3.zero
                for k in j..<end {
                    let b = Int(model.jointChild[k])
                    let v = bodyV[b]
                    result += model.bodyMass[b] * (v.lin + cross(v.ang, bodyComWorld[b] - origin))
                }
                return result + dt / scale * bias
            }
            let solvedMomentum = momentum(positionVelocity)
            let dofs = Int(model.articulationDofStart[art])..<Int(model.articulationDofStart[art + 1])
            let unconstrained = dofs.allSatisfy {
                positionVelocity[$0] == vHat[$0] && finalVelocity[$0] == vHat[$0]
            }
            // With no net constraint impulse, COM momentum obeys Pdot=F-rP.
            // Its analytic time average gives the ballistic h²/2 term at r=0.
            // Active constraint corrections retain their solved displacement.
            let displacement =
                unconstrained
                ? (dt * initialMomentum + steelDragIntegrationTime(rate: linearRate, dt: dt)
                    * (solvedMomentum - initialMomentum)) / mass
                : dt / mass * solvedMomentum
            let position = origin + center / mass + displacement
            targets.append((art, mass, position, momentum(finalVelocity)))
        }
        return targets
    }

}

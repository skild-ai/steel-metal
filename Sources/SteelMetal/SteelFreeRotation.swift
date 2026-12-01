// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import SteelCore

extension SteelModel {
    /// A single free joint has a constant principal inertia in body axes.
    /// This is per response owner, independent of world size and other robots.
    var freeRotationFlows: [Bool] {
        (0..<articulationCount).map { art in
            if kineticFlowsDisabled { return false }
            let j = Int(articulationJointStart[art])
            guard articulationJointStart[art + 1] == j + 1,
                jointType[j] == SteelJointType.free.rawValue, jointParent[j] < 0
            else { return false }
            let body = Int(jointChild[j])
            guard bodyMass[body] > 0, bodyMotionParameters[body].w == 0 else { return false }
            let inertia = bodyInertia[body]
            guard inertia.x != inertia.y || inertia.y != inertia.z else { return false }
            let d = Int(jointQdStart[j]) + 3
            return armature[d] == armature[d + 1] && armature[d] == armature[d + 2]
        }
    }
}

/// Torque-free body drift after the solved angular-impulse kick. Body momentum
/// uses implicit midpoint; orientation uses the matching Cayley reconstruction.
/// Thus R*m and m·I^-1*m are invariant at convergence, unlike updating the same
/// angular velocity with an unrelated quaternion exponential.
struct SteelFreeRotation {
    /// Newton's isolated FREE predictor preserves the effective rotational energy of the
    /// torque kick. Only the physical inertia contributes a gyroscopic torque.
    static func gyroscopicVelocity(
        principal: F3, effective: simd_float3x3, omega: F3, predicted: F3, dt: Float
    ) -> F3 {
        let scale = 1 / max(effective[0, 0], effective[1, 1], effective[2, 2])
        let a = effective * scale, physical = principal * scale, inverse = a.inverse
        var velocity = predicted + dt * (inverse * simd_cross(omega, physical * omega))
        let speed = sqrt(max(0, simd_dot(velocity, a * velocity) * (inverse[0, 0] + inverse[1, 1] + inverse[2, 2])))
        guard speed.isFinite else { return F3(repeating: .nan) }
        let count = Int(min(32, max(1, ceil(2 * abs(dt) * speed))))
        let h = dt / Float(count)
        for _ in 0..<count {
            let start = velocity, energy = simd_dot(start, a * start)
            for _ in 0..<8 {
                let r = (h * 0.25) * physical * (start + velocity)
                let skew = simd_float3x3(columns: (F3(0, r.z, -r.y), F3(-r.z, 0, r.x), F3(r.y, -r.x, 0)))
                let next = (a - skew).inverse * ((a + skew) * start), change = next - velocity
                velocity = next
                if simd_dot(change, a * change) <= 1e-12 * energy { break }
            }
        }
        return velocity
    }

    static func drift(inertia physical: F3, velocity: F3, dt: Float) -> Quat? {
        if velocity == .zero { return Quat(real: 1, imag: .zero) }
        let inertia = physical / max(physical.x, physical.y, physical.z)
        let inverse = 1 / inertia
        let initialMomentum = inertia * velocity
        let speedBound = sqrt(max(simd_dot(initialMomentum, velocity) * (inverse.x + inverse.y + inverse.z), 0))
        let intervals = ceil(dt * speedBound * 2)
        guard intervals.isFinite, intervals <= 128 else { return nil }
        let count = max(Int(intervals), 1), h = dt / Float(max(Int(intervals), 1))
        var rotation = Quat(real: 1, imag: .zero)
        func crossMatrix(_ v: F3) -> simd_float3x3 {
            simd_float3x3(columns: (F3(0, v.z, -v.y), F3(-v.z, 0, v.x), F3(v.y, -v.x, 0)))
        }
        for _ in 0..<count {
            let m0 = rotation.inverse.act(initialMomentum)
            var m = m0
            var midpoint = m0
            var converged = false
            let tolerance = 2e-7 * max(simd_length(m0), 1e-6)
            for _ in 0..<12 {
                midpoint = (m0 + m) * 0.5
                let omega = inverse * midpoint
                let residual = m - m0 - h * simd_cross(midpoint, omega)
                if simd_length(residual) <= tolerance {
                    converged = true
                    break
                }
                let derivative = -crossMatrix(omega) + crossMatrix(midpoint) * simd_float3x3(diagonal: inverse)
                let jacobian = matrix_identity_float3x3 - (h * 0.5) * derivative
                let correction = jacobian.inverse * residual
                guard correction.x.isFinite, correction.y.isFinite, correction.z.isFinite else { return nil }
                m -= correction
            }
            guard converged else { return nil }
            let delta = Quat(real: 1, imag: (h * 0.5) * (inverse * midpoint)).normalized
            rotation = (rotation * delta).normalized
        }
        return rotation
    }
}

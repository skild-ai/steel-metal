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

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

/// Gyroscopic predictor for an isolated free body.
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
}

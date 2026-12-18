// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import simd

/// Exact discrete elastic rod material math (Newton `newton/_src/solvers/steel/rod.py`).
///
/// Shared by the CPU oracle and mirrored verbatim in `Shaders/Shared/RodMaterial.metal`.
package enum SteelRodMaterial {
    /// Material curvature `2 (z x t) / (1 + t_z)` (capped at 20 near 180 deg fold),
    /// parallel-transported twist, and their 3x3 left-rotation Jacobian `Jw` (rows: bendX, bendY, twist).
    @inline(__always)
    package static func angularMeasure(_ q: Quat) -> (alpha: F3, Jw: simd_float3x3) {
        let z = F3(0, 0, 1)
        let t = q.act(z)
        // 1 + t.z = 2 (w^2 + z^2): retains precision near a 180 deg fold.
        let denom = 2 * (q.real * q.real + q.imag.z * q.imag.z)
        let cross = F3(-t.y, t.x, 0)  // z x t
        let c = simd_length(cross)
        // d(z x t) / d(phi) for left rotation q -> exp(phi) * q: t_z * I - t * z^T
        // Rows of d_cross:
        //   row 0 = (t.z, 0, -t.x)
        //   row 1 = (0, t.z, -t.y)
        //   row 2 = (0, 0, 0)
        let dCross0 = F3(t.z, 0, -t.x)
        let dCross1 = F3(0, t.z, -t.y)

        let bend: F3
        let dBendRow0: F3
        let dBendRow1: F3
        if denom > 1.0e-12 && 2 * c <= 20 * denom {
            let invDenom = 1 / denom
            bend = (2 * invDenom) * cross
            dBendRow0 = (2 * invDenom) * dCross0 + (bend.x * invDenom) * cross
            dBendRow1 = (2 * invDenom) * dCross1 + (bend.y * invDenom) * cross
        } else {
            let unit = c > 1.0e-12 ? cross / c : F3(1, 0, 0)
            bend = 20 * unit
            let gain = 20 / max(c, 1.0e-3)
            // (I - u u^T) * d_cross, rows 0 and 1 (note u.z == 0 and dCross row 2 == 0).
            let p00 = 1 - unit.x * unit.x
            let p01 = -unit.x * unit.y
            let p11 = 1 - unit.y * unit.y
            dBendRow0 = gain * (p00 * dCross0 + p01 * dCross1)
            dBendRow1 = gain * (p01 * dCross0 + p11 * dCross1)
        }

        let twist: Float
        let twistRow: F3
        if denom > 1.0e-12 {
            twist = atan2(2 * q.imag.z * q.real, q.real * q.real - q.imag.z * q.imag.z)
            twistRow = F3(t.x / denom, t.y / denom, 1)
        } else {
            let normal = q.act(F3(1, 0, 0))
            twist = atan2(-normal.y, normal.x)
            twistRow = t
        }

        // simd_float3x3 is column-major; store rows [dBendRow0, dBendRow1, twistRow].
        let Jw = simd_float3x3(rows: [dBendRow0, dBendRow1, twistRow])
        return (F3(bend.x, bend.y, twist), Jw)
    }

    @inline(__always)
    package static func angleDelta(_ a: F3, _ b: F3) -> F3 {
        var delta = a - b
        delta.z = atan2(sin(delta.z), cos(delta.z))
        return delta
    }

    @inline(__always)
    package static func strain(_ q: Quat, rest: Quat) -> (strain: F3, Jw: simd_float3x3) {
        let (angular, Jw) = angularMeasure(q)
        let (intrinsic, _) = angularMeasure(rest)
        return (angleDelta(angular, intrinsic), Jw)
    }

    /// Exact integral of d(sigma)/d(kappa) along one monotonic loading segment.
    @inline(__always)
    package static func advanceDahlStress(
        previous: Float, increment: Float, envelope: Float, decay: Float
    ) -> Float {
        let direction: Float = increment > 0 ? 1 : (increment < 0 ? -1 : 0)
        let x = abs(increment) / decay
        let fraction: Float = x < 1.0e-3 ? x * (1 - 0.5 * x) : (1 - exp(-x))
        return previous + (direction * envelope - previous) * fraction
    }

    /// Dahl stress after `delta` and its implicit tangent `d(sigma)/d(kappa)` at starting `rate`.
    @inline(__always)
    package static func dahlTerms(
        previousStress: Float, delta: Float, limit: Float, decay: Float, k: Float, rate: Float
    ) -> (stress: Float, tangent: Float) {
        let bound = limit * k
        guard bound > 0 && decay > 0 else { return (0, 0) }
        let stress = advanceDahlStress(previous: previousStress, increment: delta, envelope: bound, decay: decay)
        let loaded: Float
        if rate != 0 {
            loaded = (rate > 0 ? 1 : -1) * stress
        } else {
            loaded = abs(stress)
        }
        return (stress, max(0, (bound - loaded) / decay))
    }

    /// Rodrigues rotation increment `exp(w * dt)` without small-angle cancellation.
    @inline(__always)
    package static func rotationIncrement(_ w: F3, dt: Float) -> Quat {
        let half = 0.5 * dt
        let mag = simd_length(w)
        if mag * dt < 1.0e-4 {
            return Quat(vector: simd_normalize(SIMD4(w.x * half, w.y * half, w.z * half, 1)))
        }
        return Quat(angle: mag * dt, axis: w / mag)
    }

    /// `(R(q) - I) * arm` without cancellation for small rotations.
    @inline(__always)
    package static func rotationDisplacement(_ q: Quat, _ arm: F3) -> F3 {
        let u = q.imag
        return 2 * simd_cross(u, q.real * arm + simd_cross(u, arm))
    }

    /// Linearize a 3-DOF inextensible rod joint: returns generalized torque (3) and
    /// lower/full symmetric 3x3 material mass block `M_mat = Jw^T diag(h * d) Jw`.
    package static func linearize3(
        q: Quat, rest: Quat, w: F3,
        ke: F3, kd: F3, dt: Float,
        dahlLimit: Float, dahlDecay: Float,
        dahlInitialized: Bool, dahlPrevStrain: F3, dahlPrevStress: F3
    ) -> (tau: F3, block: simd_float3x3, strain: F3) {
        let (a, Jw) = strain(q, rest: rest)
        let delta = dahlInitialized ? angleDelta(a, dahlPrevStrain) : .zero
        let rate = Jw * w
        var force = F3.zero
        var hd = F3.zero
        for i in 0..<3 {
            let k = ke[i]
            let (sigma, kDahl) = dahlInitialized
                ? dahlTerms(
                    previousStress: dahlPrevStress[i], delta: delta[i],
                    limit: dahlLimit, decay: dahlDecay, k: k, rate: rate[i])
                : (Float(0), Float(0))
            let d = kd[i] + dt * (k + kDahl)
            force[i] = -(k * a[i] + sigma + d * rate[i])
            hd[i] = dt * d
        }
        let tau = Jw.transpose * force
        // M_mat = sum_i (hd_i) * row_i^T * row_i
        let r0 = F3(Jw[0][0], Jw[1][0], Jw[2][0])
        let r1 = F3(Jw[0][1], Jw[1][1], Jw[2][1])
        let r2 = F3(Jw[0][2], Jw[1][2], Jw[2][2])
        var block = simd_float3x3(0)
        for col in 0..<3 {
            let v = hd.x * r0[col] * r0 + hd.y * r1[col] * r1 + hd.z * r2[col] * r2
            block[col] = v
        }
        return (tau, block, a)
    }

    /// Linearize a 6-DOF extensible rod joint: returns generalized wrench (6) and
    /// symmetric 6x6 material mass block `M_mat = J^T diag(h * d) J` (row-major 36 floats).
    package static func linearize6(
        p: F3, q: Quat, rest: Quat,
        vCom: F3, w: F3, lever: F3,
        keLin: F3, kdLin: F3, keAng: F3, kdAng: F3, dt: Float,
        dahlLimit: Float, dahlDecay: Float,
        dahlInitialized: Bool, dahlPrevStrain: F3, dahlPrevStress: F3
    ) -> (tauLin: F3, tauAng: F3, block: [Float], strain: F3) {
        let (a, Jw) = strain(q, rest: rest)
        let delta = dahlInitialized ? angleDelta(a, dahlPrevStrain) : .zero
        // J = [ I_3,  [lever]_x ]
        //     [  0 ,     Jw     ]
        // rate_lin = vCom + lever x w, rate_ang = Jw * w
        let rateLin = vCom + simd_cross(lever, w)
        let rateAng = Jw * w

        var forceLin = F3.zero
        var forceAng = F3.zero
        var hdLin = F3.zero
        var hdAng = F3.zero
        for i in 0..<3 {
            let k = keLin[i]
            let d = kdLin[i] + dt * k
            forceLin[i] = -(k * p[i] + d * rateLin[i])
            hdLin[i] = dt * d
        }
        for i in 0..<3 {
            let k = keAng[i]
            let (sigma, kDahl) = dahlInitialized
                ? dahlTerms(
                    previousStress: dahlPrevStress[i], delta: delta[i],
                    limit: dahlLimit, decay: dahlDecay, k: k, rate: rateAng[i])
                : (Float(0), Float(0))
            let d = kdAng[i] + dt * (k + kDahl)
            forceAng[i] = -(k * a[i] + sigma + d * rateAng[i])
            hdAng[i] = dt * d
        }

        // J^T * force:
        //   tauLin = forceLin
        //   tauAng = [lever]_x^T * forceLin + Jw^T * forceAng = (forceLin x lever) + Jw^T * forceAng
        // Note: ([lever]_x w) . f = (lever x w) . f = w . (f x lever)
        let tauLin = forceLin
        let tauAng = simd_cross(forceLin, lever) + Jw.transpose * forceAng

        // Assemble 6x6 symmetric M_mat = J^T diag(hd) J:
        //   rows 0..2 of J: [e_i^T, ([lever]_x)_i]
        //   rows 3..5 of J: [0,     (Jw)_i]
        // Row-major 6x6:
        var M = [Float](repeating: 0, count: 36)
        // [lever]_x rows:
        let skewRows = (
            F3(0, -lever.z, lever.y),
            F3(lever.z, 0, -lever.x),
            F3(-lever.y, lever.x, 0)
        )
        let sRows = [skewRows.0, skewRows.1, skewRows.2]
        for i in 0..<3 {
            let wgt = hdLin[i]
            // (i, i)
            M[i * 6 + i] += wgt
            // (i, 3+c) and (3+c, i)
            let sr = sRows[i]
            for c in 0..<3 {
                let v = wgt * sr[c]
                M[i * 6 + (3 + c)] += v
                M[(3 + c) * 6 + i] += v
            }
            // (3+r, 3+c)
            for r in 0..<3 {
                for c in 0..<3 {
                    M[(3 + r) * 6 + (3 + c)] += wgt * sr[r] * sr[c]
                }
            }
        }
        let jwRows = [
            F3(Jw[0][0], Jw[1][0], Jw[2][0]),
            F3(Jw[0][1], Jw[1][1], Jw[2][1]),
            F3(Jw[0][2], Jw[1][2], Jw[2][2]),
        ]
        for i in 0..<3 {
            let wgt = hdAng[i]
            let jr = jwRows[i]
            for r in 0..<3 {
                for c in 0..<3 {
                    M[(3 + r) * 6 + (3 + c)] += wgt * jr[r] * jr[c]
                }
            }
        }
        return (tauLin, tauAng, M, a)
    }
}

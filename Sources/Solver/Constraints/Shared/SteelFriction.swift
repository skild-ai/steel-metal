// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

/// Conditional maximum-dissipation solve: minimize p.K.p/2 + b.p on
/// |p| <= radius. K is the symmetric positive-semidefinite tangent response.
/// A radial projection of -K^-1 b is valid only for an isotropic K.
func steelFrictionDisk(
    k00: Float, k11: Float, k01: Float,
    b: SIMD2<Float>, radius: Float
) -> SIMD2<Float> {
    guard radius > 0 else { return .zero }
    let determinant = max(0, k00 * k11 - k01 * k01)
    func solve(_ eta: Float) -> SIMD2<Float> {
        let det = determinant + eta * (k00 + k11 + eta)
        return SIMD2(
            -(k11 + eta) * b.x + k01 * b.y,
            k01 * b.x - (k00 + eta) * b.y) / det
    }
    if determinant > 0 {
        let free = solve(0)
        if simd_length_squared(free) <= radius * radius { return free }
    }
    let speed = simd_length(b)
    guard speed > 0 else { return .zero }
    let halfTrace = 0.5 * (k00 + k11)
    let split = hypot(0.5 * (k00 - k11), k01)
    let lowerEigen = max(0, halfTrace - split)
    let upperEigen = halfTrace + split
    let speedPerImpulse = speed / radius
    var lo = max(0, speedPerImpulse - upperEigen)
    var hi = max(lo, speedPerImpulse - lowerEigen)
    var eta = determinant > 0 || lo > 0 ? lo : hi
    var result = SIMD2<Float>.zero
    // Solve 1/|p(eta)| - 1/radius = 0. This increasing, concave residual
    // lets Newton advance from a finite lower bound without overshooting.
    // A singular lower endpoint starts at hi; bracketing remains the safeguard.
    for _ in 0..<16 {
        result = solve(eta)
        let magnitude = simd_length(result)
        if abs(magnitude - radius) <= radius * 1e-5 { break }
        if magnitude > radius { lo = eta } else { hi = eta }
        let det = determinant + eta * (k00 + k11 + eta)
        let response =
            SIMD2(
                (k11 + eta) * result.x - k01 * result.y,
                (k00 + eta) * result.y - k01 * result.x) / det
        let derivative = -simd_dot(result, response) / max(magnitude, 1e-30)
        let next = eta - (magnitude - radius) / derivative * (magnitude / radius)
        eta = next > lo && next < hi ? next : 0.5 * (lo + hi)
    }
    let magnitude = simd_length(result)
    return magnitude > radius ? result * (radius / magnitude) : result
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

// A straight kinetic-velocity ray reaches rest during this step. Use a
// sufficient geometric condition; a turn through ninety degrees is not rest.
func steelFrictionStopFraction(start: SIMD3<Float>, change: SIMD3<Float>) -> Float? {
    let square = length_squared(change)
    guard square > 0 else { return nil }
    let fraction = -dot(start, change) / square
    guard fraction >= 0, fraction <= 1 else { return nil }
    let tolerance = max(1e-6, 32 * Float.ulpOfOne * (length(start) + length(change)))
    return length(start + fraction * change) <= tolerance ? fraction : nil
}

func steelFrictionDiskEvent(
    k00: Float, k11: Float, k01: Float,
    free: SIMD2<Float>, start: SIMD2<Float>, normal: Float,
    dynamic: Float, stat: Float
) -> (impulse: SIMD2<Float>, sticking: Bool)? {
    guard normal > 0, length_squared(start) > 0 else { return nil }
    func response(_ p: SIMD2<Float>) -> SIMD2<Float> {
        SIMD2(k00 * p.x + k01 * p.y, k01 * p.x + k11 * p.y)
    }
    let ray = -dynamic * normal * normalize(start), increment = free - start
    let change = increment + response(ray)
    guard
        let fraction = steelFrictionStopFraction(
            start: SIMD3(start.x, start.y, 0),
            change: SIMD3(change.x, change.y, 0))
    else { return nil }
    let holding = steelFrictionDisk(k00: k00, k11: k11, k01: k01, b: increment, radius: stat * normal)
    let held = response(holding)
    let sticks = length(held + increment) <= 2e-5 * (length(held) + length(increment))
    let remaining = 1 - fraction
    let rest =
        sticks
        ? remaining * holding
        : steelFrictionDisk(
            k00: k00, k11: k11, k01: k01,
            b: remaining * increment, radius: remaining * dynamic * normal)
    return (fraction * ray + rest, sticks)
}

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

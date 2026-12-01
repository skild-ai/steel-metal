// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import SteelCore

/// Composite rigid inertia about its own center of mass. Keeping the small
/// rotational inertia separate avoids subtracting m*r² terms when a distant
/// joint rotates a body about its COM. The parallel-axis merge adds only
/// positive-semidefinite terms and preserves the CRBA ancestor traversal.
struct CompositeInertia {
    var mass: Float
    var center: F3
    var rotational: simd_float3x3

    static let zero = CompositeInertia(
        mass: 0, center: .zero,
        rotational: simd_float3x3(0))

    static func + (a: Self, b: Self) -> Self {
        let mass = a.mass + b.mass
        let fraction = mass > 0 ? b.mass / mass : 0
        let d = b.center - a.center
        let shift = simd_float3x3(
            columns: (
                F3(d.y * d.y + d.z * d.z, -d.x * d.y, -d.x * d.z),
                F3(-d.x * d.y, d.x * d.x + d.z * d.z, -d.y * d.z),
                F3(-d.x * d.z, -d.y * d.z, d.x * d.x + d.y * d.y)
            ))
        return Self(
            mass: mass, center: a.center + fraction * d,
            rotational: a.rotational + b.rotational + (a.mass * fraction) * shift)
    }
}

// Spatial (6D) algebra in Newton Steel conventions:
// a spatial vector packs (linear, angular) — for twists the linear part is
// the velocity of the frame origin, for wrenches the linear part is force.
// All solver-frame quantities are world-aligned and centered at the owning
// articulation's root COM ("origin"), which keeps every cross-product lever
// small regardless of where the world places the robot.

struct SpatialVector: Sendable, Equatable {
    var lin: F3
    var ang: F3

    static let zero = SpatialVector(lin: .zero, ang: .zero)

    init(lin: F3, ang: F3) {
        self.lin = lin
        self.ang = ang
    }

    subscript(_ i: Int) -> Float {
        get { i < 3 ? lin[i] : ang[i - 3] }
        set { if i < 3 { lin[i] = newValue } else { ang[i - 3] = newValue } }
    }

    static func + (a: Self, b: Self) -> Self {
        .init(lin: a.lin + b.lin, ang: a.ang + b.ang)
    }
    static func - (a: Self, b: Self) -> Self {
        .init(lin: a.lin - b.lin, ang: a.ang - b.ang)
    }
    static func * (s: Float, v: Self) -> Self {
        .init(lin: s * v.lin, ang: s * v.ang)
    }
    static prefix func - (v: Self) -> Self {
        .init(lin: -v.lin, ang: -v.ang)
    }

    func dot(_ o: Self) -> Float {
        simd_dot(lin, o.lin) + simd_dot(ang, o.ang)
    }

    /// Motion cross product: a ×ₘ b for twists.
    func crossMotion(_ b: Self) -> Self {
        .init(
            lin: simd_cross(ang, b.lin) + simd_cross(lin, b.ang),
            ang: simd_cross(ang, b.ang))
    }

    /// Force (dual) cross product: a ×* b, a twist acting on a wrench.
    func crossForce(_ b: Self) -> Self {
        .init(
            lin: simd_cross(ang, b.lin),
            ang: simd_cross(ang, b.ang) + simd_cross(lin, b.lin))
    }

    /// Translate a world-aligned twist to a new reference point.
    func twistTranslated(destMinusSource d: F3) -> Self {
        .init(lin: lin + simd_cross(ang, d), ang: ang)
    }
}

/// Symmetric 6×6 spatial inertia, stored as its four 3×3 blocks
/// [[A, B], [Bᵀ, C]] acting on (lin, ang) twists to produce (force, torque).
struct SpatialMatrix: Sendable {
    var a: simd_float3x3  // upper-left
    var b: simd_float3x3  // upper-right
    var bt: simd_float3x3  // lower-left
    var c: simd_float3x3  // lower-right

    static let zero = SpatialMatrix(
        a: simd_float3x3(0), b: simd_float3x3(0),
        bt: simd_float3x3(0), c: simd_float3x3(0))

    init(
        a: simd_float3x3, b: simd_float3x3,
        bt: simd_float3x3, c: simd_float3x3
    ) {
        self.a = a
        self.b = b
        self.bt = bt
        self.c = c
    }

    /// Body-frame inertia at the COM: diag(mass) upper-left, principal
    /// rotational inertia lower-right (Newton `compute_spatial_inertia`).
    init(mass: Float, principalInertia i: F3) {
        a = simd_float3x3(diagonal: F3(repeating: mass))
        b = simd_float3x3(0)
        bt = simd_float3x3(0)
        c = simd_float3x3(diagonal: i)
    }

    static func + (l: Self, r: Self) -> Self {
        .init(a: l.a + r.a, b: l.b + r.b, bt: l.bt + r.bt, c: l.c + r.c)
    }
    static func - (l: Self, r: Self) -> Self {
        .init(a: l.a - r.a, b: l.b - r.b, bt: l.bt - r.bt, c: l.c - r.c)
    }

    static func * (m: Self, v: SpatialVector) -> SpatialVector {
        .init(
            lin: m.a * v.lin + m.b * v.ang,
            ang: m.bt * v.lin + m.c * v.ang)
    }

    subscript(_ r: Int, _ col: Int) -> Float {
        get {
            // Column-major simd matrices: m[col][row].
            if r < 3 {
                return col < 3 ? a[col][r] : b[col - 3][r]
            }
            return col < 3 ? bt[col][r - 3] : c[col - 3][r - 3]
        }
        set {
            if r < 3 {
                if col < 3 { a[col][r] = newValue } else { b[col - 3][r] = newValue }
            } else {
                if col < 3 { bt[col][r - 3] = newValue } else { c[col - 3][r - 3] = newValue }
            }
        }
    }

    /// Change of frame: adjᵀ(t⁻¹) · I · adj(t⁻¹) — Newton
    /// `transform_spatial_inertia`, expressed on the blocks. `t` maps source
    /// coordinates into destination coordinates.
    func transformed(by t: Transform) -> SpatialMatrix {
        let ti = t.inverse
        let R = simd_float3x3(ti.rotation)
        let S = skew(ti.position) * R
        // Tᵀ I T with T = [[R, S], [0, R]]:
        //   [[Rᵀ(A R), Rᵀ(A S + B R)],
        //    [Sᵀ(A R) + Rᵀ(Bᵀ R), Sᵀ(A S + B R) + Rᵀ(Bᵀ S + C R)]]
        let AR = a * R
        let AS_BR = a * S + b * R
        let BtR = bt * R
        let BtS_CR = bt * S + c * R
        let Rt = R.transpose
        let St = S.transpose
        return SpatialMatrix(
            a: Rt * AR,
            b: Rt * AS_BR,
            bt: St * AR + Rt * BtR,
            c: St * AS_BR + Rt * BtS_CR)
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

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

    /// Translate a world-aligned twist to a new reference point.
    func twistTranslated(destMinusSource d: F3) -> Self {
        .init(lin: lin + simd_cross(ang, d), ang: ang)
    }
}

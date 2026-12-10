// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Utils

public struct SteelObservables: OptionSet, Sendable, Codable {
    public let rawValue: UInt32
    public init(rawValue: UInt32) { self.rawValue = rawValue }

    public static let contactForce = Self(rawValue: 1 << 0)
    /// Newton's `body_parent_f`: each body's incoming parent-joint wrench (serial solver only).
    public static let bodyParentForce = Self(rawValue: 1 << 1)
}

/// External collider support used by Newton's persistent friction patches.
/// Dynamic centers use the body frame. Static centers use the world's frame.
public struct SteelContactPatchLeaf: Sendable, Equatable {
    public var center: F3
    public var radius: Float
    public var dynamicFriction: Float
    /// A spherical collision witness has a world-normal surface offset on a plane.
    public var isSphere: Bool = false
    package var isInfinitePlane = false
    package var surfaceMargin: Float = 0
    /// Analytic box dimensions and orientation in the same frame as the center.
    package var boxHalfExtents: F3 = .zero
    package var boxRotation = SIMD4<Float>(0, 0, 0, 1)

    public init(center: F3, radius: Float, dynamicFriction: Float) {
        self.center = center
        self.radius = radius
        self.dynamicFriction = dynamicFriction
    }
}

// Newton converts the two authored rotational axes through a quaternion made from the
// columns [a, b, a×b]. This differs from Gram–Schmidt for a nonorthogonal pair.
package struct SteelD6AngularPair: Sendable {
    package var first, second: F3
    package init(_ first: F3, _ second: F3) { self.first = first; self.second = second }

    package var basis: Self {
        let m = simd_float3x3(columns: (first, second, simd_cross(first, second)))
        let trace = m[0][0] + m[1][1] + m[2][2]
        var q = SIMD4<Float>.zero
        if trace >= 0 {
            q = SIMD4(m[1][2] - m[2][1], m[2][0] - m[0][2], m[0][1] - m[1][0], 1 + trace)
        } else {
            var i = m[1][1] > m[0][0] ? 1 : 0
            if m[2][2] > m[i][i] { i = 2 }
            let j = (i + 1) % 3, k = (i + 2) % 3
            q[i] = 1 + m[i][i] - m[j][j] - m[k][k]
            q[j] = m[i][j] + m[j][i]
            q[k] = m[i][k] + m[k][i]
            q.w = m[j][k] - m[k][j]
        }
        let rotation = Quat(vector: simd_normalize(q))
        return Self(rotation.act(F3(1, 0, 0)), rotation.act(F3(0, 1, 0)))
    }
}

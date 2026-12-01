// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import SteelCore

/// A rigid transform: a rotation, then a translation. It maps points from a child frame into its
/// parent frame, `p_parent = rotation.act(p_child) + position`. Units are metres.
public struct ScenePose: Sendable, Equatable {
    public var position: SIMD3<Double>
    public var rotation: simd_quatd

    public init(position: SIMD3<Double> = .zero, rotation: simd_quatd = simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)) {
        self.position = position
        self.rotation = rotation
    }

    public static let identity = ScenePose()

    /// A pure translation.
    public static func translation(_ x: Double, _ y: Double, _ z: Double) -> ScenePose {
        ScenePose(position: SIMD3(x, y, z))
    }

    public var isIdentity: Bool {
        position == .zero && rotation.imag == .zero && abs(rotation.real) == 1
    }

    public static func * (a: ScenePose, b: ScenePose) -> ScenePose {
        ScenePose(position: a.position + a.rotation.act(b.position), rotation: (a.rotation * b.rotation).normalized)
    }

    public var inverse: ScenePose {
        let r = rotation.inverse
        return ScenePose(position: -r.act(position), rotation: r)
    }

    public func act(_ point: SIMD3<Double>) -> SIMD3<Double> { rotation.act(point) + position }

    /// The solver's single-precision transform.
    public var transform: Transform {
        Transform(
            position: SIMD3<Float>(position),
            rotation: Quat(
                ix: Float(rotation.imag.x), iy: Float(rotation.imag.y), iz: Float(rotation.imag.z),
                r: Float(rotation.real)))
    }
}

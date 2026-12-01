// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import SteelCore

/// A body's principal frame P relative to its description frame B (same origin, rotated).
struct BodyFrame {
    var axes: PrincipalAxes
    var qBP: simd_quatd { axes.quaternion }

    /// `T_BP^-1 * x`: a pose given in B, expressed in P. Exact passthrough for the identity.
    func toPrincipal(_ x: ScenePose) -> Transform {
        if axes.isIdentity { return x.transform }
        let qInv = qBP.inverse
        return ScenePose(position: qInv.act(x.position), rotation: (qInv * x.rotation).normalized).transform
    }

    func toPrincipal(point p: SIMD3<Double>) -> F3 {
        SIMD3<Float>(axes.isIdentity ? p : qBP.inverse.act(p))
    }

    var rotationFloat: Quat {
        if axes.isIdentity { return Quat(real: 1, imag: .zero) }
        return ScenePose(rotation: qBP).transform.rotation
    }
}

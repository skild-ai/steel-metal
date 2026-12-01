// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import SteelCore

extension SteelCPUSolver {
    /// Keep the relative material frame of a fully sticking area contact. Normal target
    /// reduction is independent: differing witness gaps must not discard this
    /// history. Friction still projects each witness into its own Coulomb disk.
    /// A shared orientation is retained only when every loaded witness sticks;
    /// retaining it during partial slip would impose an unintended attachment.
    /// Lines, curved contacts and prescribed rotating surfaces keep their
    /// existing velocity law rather than acquiring a positional constraint.
    func pointFrictionBias(
        _ group: ArraySlice<ContactPoint>, pairId: Int,
        dt: Float
    ) -> (bias: F3, retained: Bool, rotation: Quat, center: F3) {
        guard let first = group.first else { return (.zero, false, Quat(real: 1, imag: .zero), .zero) }
        let normal = -first.normal
        let centerA = group.reduce(F3.zero) { $0 + $1.pointA } / Float(group.count)
        let centerB = group.reduce(F3.zero) { $0 + $1.pointB } / Float(group.count)
        let (u, v) = tangentBasis(normal)
        var eligible = options.frictionEnabled && group.count >= 3
        var minGap = Float.infinity
        var xx: Float = 0, xy: Float = 0, yy: Float = 0
        var xz: Float = 0, yz: Float = 0, zz: Float = 0
        var mask: UInt8 = 0
        for contact in group {
            eligible =
                eligible && length(contact.normal + normal) < 1e-5
                && contact.restitution == 0
                && contact.motionA.angular == .zero && contact.motionB.angular == .zero
            minGap = min(minGap, dot(normal, contact.pointA - contact.pointB))
            mask |= UInt8(1 << (contact.identity % SteelWarmLayout.contactsPerPair))
            let d = (contact.pointA + contact.pointB - centerA - centerB) * 0.5
            let x = dot(d, u), y = dot(d, v)
            let z = dot(d, normal)
            xx += x * x
            xy += x * y
            yy += y * y
            xz += x * z
            yz += y * z
            zz += z * z
        }
        let determinant = xx * yy - xy * xy
        let planeError =
            zz - (yy * xz * xz - 2 * xy * xz * yz + xx * yz * yz) / max(determinant, Float.leastNormalMagnitude)
        eligible =
            eligible && planeError <= 1e-10 * Float(group.count) && minGap <= SteelOptions.contactEndGapSlop
            && xx * yy - xy * xy > 1e-6 * (xx + yy) * (xx + yy)
        var anchor = patchFrictionAnchors[pairId]
        var retained =
            eligible && anchor.lastSeenStep == stepCounter - 1
            && anchor.pointManifold && anchor.hasPositionAnchor && anchor.pointStickingMask != 0
            && anchor.pointStickingMask == anchor.pointLoadedMask
            && anchor.featureMask & mask != 0 && dot(anchor.normal, normal) > 0.999
        var bias = F3.zero
        var rotation = Quat(real: 1, imag: .zero)
        var center = F3.zero
        let qa = first.bodyA >= 0 ? bodyQ[first.bodyA].rotation : Quat(real: 1, imag: .zero)
        let qb = first.bodyB >= 0 ? bodyQ[first.bodyB].rotation : Quat(real: 1, imag: .zero)
        if retained {
            let a = first.bodyA >= 0 ? bodyQ[first.bodyA].point(anchor.localA) : anchor.localA
            let b = first.bodyB >= 0 ? bodyQ[first.bodyB].point(anchor.localB) : anchor.localB
            var delta = a - b
            delta -= normal * dot(delta, normal)
            retained = length(delta) < max(0.005, sqrt(xx + yy) * 0.5)
            if retained {
                bias = (options.beta / dt) * delta
                rotation = qa * anchor.relativeRotation * qb.inverse
                center = b
            }
        }
        if !retained && eligible {
            anchor.relativeRotation = qa.inverse * qb
            anchor.localA = first.bodyA >= 0 ? bodyQ[first.bodyA].inverse.point(centerA) : centerA
            anchor.localB = first.bodyB >= 0 ? bodyQ[first.bodyB].inverse.point(centerB) : centerB
        }
        anchor.normal = normal
        anchor.tangent0 = u
        anchor.lastSeenStep = stepCounter
        anchor.slipped = false
        anchor.featureMask = mask
        anchor.hasPositionAnchor = eligible
        anchor.pointManifold = true
        anchor.pointStickingMask = 0
        anchor.pointLoadedMask = 0
        patchFrictionAnchors[pairId] = anchor
        return (bias, retained, rotation, center)
    }
}

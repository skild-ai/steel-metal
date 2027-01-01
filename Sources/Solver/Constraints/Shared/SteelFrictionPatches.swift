// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

// Newton SolverSteel's persistent friction patches (`friction_patches.py`,
// commit a7a32688), used by `SteelFrictionModel.patch`.
//
// Normal contacts are never reduced. The contacts of one body pair whose
// normals, contact planes and friction coefficients agree form a region; its
// friction acts at up to two anchors along the footprint's principal extent,
// which share the region's total normal impulse. An anchor carries its
// tangential displacement across steps (following the pose increments of both
// bodies) and its friction rows add `SteelFrictionModel.patchAnchorBeta * displacement / dt`.
// Anchors are released when their region is unloaded, or when it slides at the
// Coulomb limit against the friction it carries.
//
// The point cache stays keyed by collider pair. Patch history and load follow
// the Newton pair of bodies, or a body and one static shape.

/// Newton's tolerances (`friction_patches.py`). Lengths scale with the smaller
/// body's bounding radius `r`.
enum SteelFrictionPatchTolerance {
    /// `_compatible` and `_build`: normals agree within about six degrees.
    static let normalCosine: Float = 0.995
    /// `_compatible`: contact planes within `0.02 r` along the seed normal.
    static let planeOffset: Float = 0.02
    /// `_compatible`: contacts within `2 r` of the seed.
    static let regionRadiusSquared: Float = 4
    /// `_prepare`: lower bound of the body radius [m].
    static let minimumRadius: Float = 1.0e-4
    /// `_build`: two anchors when the farthest member is beyond `1e-8 r^2`.
    static let twoAnchorSeparation: Float = 1.0e-8
    /// `_build`: an isotropic footprint keeps its canonical farthest pair.
    static let isotropicSpread: Float = 1.0e-6
    /// `_SUPPORT_EDGE_FRACTION`: members within this fraction of the principal
    /// extent of an end give that end's anchor its offset and height.
    static let supportEdgeFraction: Float = 0.05
    static let supportEdgeMinimum: Float = 1.0e-5
    /// `_build` history gates: separation along the normal `0.1 r`, anchor
    /// midpoint off the contact plane `0.05 r`, support witnesses within
    /// `1e-5 r` of the envelope, carried slip within `0.1 r` (squared 0.01).
    static let anchorNormalSeparation: Float = 0.1
    static let anchorPlaneOffset: Float = 0.05
    static let supportGapSlack: Float = 1.0e-5
    static let carriedSlipSquared: Float = 0.01
    /// `_build`: a span shorter than `1e-4 r` carries translation only.
    static let partnerSpanSquared: Float = 1.0e-8
    /// `_SLIP_SATURATION_TOLERANCE` and the opposing-slip speed of
    /// `finish_patch_impulses` (`1e-5 r / dt` per unit of Coulomb radius).
    static let slipSaturation: Float = 0.05
    static let slipSpeed: Float = 1.0e-5
}

/// Newton's tangent basis (`friction.py` `contact_tangent_basis`). The patch
/// footprint statistics use it so the principal axis, and therefore which
/// member carries which anchor, matches Newton's.
@inline(__always)
func steelNewtonTangentBasis(_ n: F3) -> (F3, F3) {
    var t0 = simd_cross(n, F3(1, 0, 0))
    if simd_length_squared(t0) < 1.0e-12 { t0 = simd_cross(n, F3(0, 1, 0)) }
    t0 = simd_normalize(t0)
    return (t0, simd_normalize(simd_cross(n, t0)))
}

/// One friction region of a pair: its members (indices into the pair's
/// contacts, in contact order, seed first) and its one or two anchors.
struct SteelFrictionRegion: Equatable {
    var members: [Int]
    var anchors: [(contact: Int, location: F3)]
    var carryOnly = false

    static func == (a: Self, b: Self) -> Bool {
        a.carryOnly == b.carryOnly && a.members == b.members && a.anchors.count == b.anchors.count
            && zip(a.anchors, b.anchors).allSatisfy { $0.contact == $1.contact && $0.location == $1.location }
    }
}

/// A projected square's long axis is the intersection of the incident and tangent planes.
/// Its covariance eigenvectors lose accuracy as the two eigenvalues approach each other.
private func projectedSquareAxis(centers: [F3], gaps: [Float], corners: [Int], normal: F3, axis: F3) -> F3 {
    let base = corners[0]
    for sign: Float in [0.5, -0.5] {
        let edges = corners.dropFirst().map { centers[$0] - centers[base] + sign * (gaps[$0] - gaps[base]) * normal }
        let lengths = edges.map(simd_length_squared)
        let diagonal = lengths.indices.max { lengths[$0] < lengths[$1] }!
        let u = edges[(diagonal + 1) % 3], v = edges[(diagonal + 2) % 3]
        let size = lengths[diagonal], tolerance = 32 * Float.ulpOfOne
        guard size > 0, simd_length_squared(u + v - edges[diagonal]) <= tolerance * tolerance * size,
              abs(simd_dot(u, v)) <= tolerance * size, abs(simd_length_squared(u) - simd_length_squared(v)) <= tolerance * size
        else { continue }
        let direction = simd_cross(simd_cross(u, v), normal)
        guard simd_length_squared(direction) > Float.ulpOfOne * size * size else { continue }
        return simd_normalize(direction) * (simd_dot(direction, axis) < 0 ? -1 : 1)
    }
    return axis
}

/// `_build` without history: the regions of one pair and their anchor
/// locations. `centers` are the witness midpoints, `normals` the frame normals
/// (Newton's canonical body order), `mu` the combined coefficients, `radius`
/// the pair's body radius.
func steelFrictionRegions(
    centers: [F3], normals: [F3], mu: [Float], radius: Float, eligible: [Bool]? = nil, gaps: [Float]? = nil,
    sameMaterials: ((Int, Int) -> Bool)? = nil, adjacent: ((Int, Int) -> Bool)? = nil
) -> [SteelFrictionRegion] {
    typealias T = SteelFrictionPatchTolerance
    let count = centers.count
    var owner = [Int](repeating: -1, count: count)
    var regions: [SteelFrictionRegion] = []
    func compatible(_ seed: Int, _ c: Int) -> Bool {
        let d = centers[c] - centers[seed]
        return simd_dot(normals[seed], normals[c]) >= T.normalCosine && mu[seed] == mu[c]
            && (sameMaterials?(seed, c) ?? true)
            && abs(simd_dot(d, normals[seed])) <= T.planeOffset * radius
            && simd_length_squared(d) <= T.regionRadiusSquared * radius * radius
    }
    func precedes(_ p: F3, _ q: F3) -> Bool {
        p.x < q.x || (p.x == q.x && (p.y < q.y || (p.y == q.y && p.z < q.z)))
    }
    for seed in 0..<count where owner[seed] < 0 {
        owner[seed] = seed
        var members = [seed]
        if let adjacent {
            let candidates = ((seed + 1)..<count).filter { owner[$0] < 0 && compatible(seed, $0) }
            var cursor = 0
            while cursor < members.count {
                let source = members[cursor]
                for c in candidates where owner[c] < 0 && adjacent(source, c) {
                    owner[c] = seed
                    members.append(c)
                }
                cursor += 1
            }
            members.sort()
        } else {
            for c in (seed + 1)..<count where owner[c] < 0 && compatible(seed, c) {
                owner[c] = seed
                members.append(c)
            }
        }
        let eligibleMembers = eligible.map { flags in members.filter { flags[$0] } } ?? members
        let carryOnly = eligibleMembers.isEmpty
        let footprint = carryOnly ? members : eligibleMembers
        var first = carryOnly ? seed : footprint.min { precedes(centers[$0], centers[$1]) }!
        var second = first
        var separation: Float = 0
        for c in footprint {
            let distance = simd_length_squared(centers[c] - centers[first])
            if distance > separation {
                separation = distance
                second = c
            }
        }
        let anchorCount = separation > T.twoAnchorSeparation * radius * radius ? 2 : 1
        var location0 = centers[first], location1 = centers[second]
        if anchorCount == 2 && !carryOnly {
            let origin = location0
            let normal = normals[seed]
            let (t0, t1) = steelNewtonTangentBasis(normal)
            // Double-precision moments: contact-order roundoff must not give an
            // isotropic footprint a spurious principal axis.
            var sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, syy = 0.0
            var sumCenter = SIMD3<Double>.zero
            for c in footprint {
                let offset = centers[c] - origin
                let x = Double(simd_dot(offset, t0)), y = Double(simd_dot(offset, t1))
                sx += x
                sy += y
                sxx += x * x
                sxy += x * y
                syy += y * y
                sumCenter += SIMD3<Double>(centers[c])
            }
            let n = Double(footprint.count)
            let xx = Float(sxx - sx * sx / n), xy = Float(sxy - sx * sy / n), yy = Float(syy - sy * sy / n)
            let spread = ((xx - yy) * (xx - yy) + 4 * xy * xy).squareRoot()
            if spread > T.isotropicSpread * (xx + yy) {
                let largest = 0.5 * (xx + yy + spread)
                var axis2 = xx >= yy ? SIMD2<Float>(largest - yy, xy) : SIMD2<Float>(xy, largest - xx)
                axis2 = simd_normalize(axis2)
                var axis = axis2.x * t0 + axis2.y * t1
                if footprint.count == 4, spread < Float.ulpOfOne.squareRoot() * (xx + yy), let gaps {
                    axis = projectedSquareAxis(centers: centers, gaps: gaps, corners: footprint, normal: normal, axis: axis)
                }
                var low: Float = 1.0e30, high: Float = -1.0e30
                for c in footprint {
                    let projection = simd_dot(centers[c] - origin, axis)
                    if projection < low {
                        low = projection
                        first = c
                    }
                    if projection > high {
                        high = projection
                        second = c
                    }
                }
                let centroid = F3(sumCenter / n)
                location0 = centroid + simd_dot(centers[first] - centroid, axis) * axis
                location1 = centroid + simd_dot(centers[second] - centroid, axis) * axis
                var across = simd_cross(normal, axis)
                across = simd_normalize(across - axis * simd_dot(across, axis))
                var sum0 = SIMD3<Double>.zero, sum1 = SIMD3<Double>.zero
                var count0 = 0, count1 = 0
                let tolerance = max(T.supportEdgeMinimum * radius, T.supportEdgeFraction * (high - low))
                for c in footprint {
                    let projection = simd_dot(centers[c] - origin, axis)
                    if projection <= low + tolerance {
                        sum0 += SIMD3<Double>(centers[c])
                        count0 += 1
                    }
                    if projection >= high - tolerance {
                        sum1 += SIMD3<Double>(centers[c])
                        count1 += 1
                    }
                }
                let end0 = F3(sum0 / Double(count0)), end1 = F3(sum1 / Double(count1))
                location0 += simd_dot(end0 - centroid, across) * across
                location1 += simd_dot(end1 - centroid, across) * across
                location0 += simd_dot(end0 - centroid, normal) * normal
                location1 += simd_dot(end1 - centroid, normal) * normal
            }
        }
        var anchors = [(contact: first, location: location0)]
        if anchorCount == 2 { anchors.append((contact: second, location: location1)) }
        regions.append(SteelFrictionRegion(members: members, anchors: anchors, carryOnly: carryOnly))
    }
    return regions
}

struct SteelFrictionPair: Hashable {
    let world: Int
    let bodyA: Int
    let bodyB: Int
    let staticShape: Int32?
}

/// One anchor's carried state (`_PatchFrame` fields of a valid contact), stored
/// at the contact's position in its pair. Vectors are in the frame body `a`'s
/// local coordinates (world when `a` is static), points in their own body's.
struct SteelFrictionAnchorRecord {
    var anchorA = F3.zero
    var anchorB = F3.zero
    var surfaceA = F3.zero
    var surfaceB = F3.zero
    var normal = F3.zero
    var displacement = F3.zero
    /// Canonical tangent impulse in body A's local frame, including zero-valued matched history.
    var tangentImpulse = F3.zero
    var matched = false
    var supportRows = SIMD2<Int32>.zero
    var mu: Float = 0
    var material = SIMD2<Float>.zero
    var shapes: SIMD2<Int32>?
    var flipped = false
    /// Region of the anchor: its seed's position in the pair.
    var owner = -1
    var valid = false
    /// World-local index of the first friction row, -1 without rows.
    var row = -1
}

/// The carried anchors of one friction pair and the poses of its frame bodies
/// at the build that wrote them (Newton's `previous_q`).
struct SteelFrictionPatchHistory {
    var records: [SteelFrictionAnchorRecord] = []
    var poseA = Transform.identity
    var poseB = Transform.identity
    var step = Int.min
    /// The pair's body radius `r`.
    var radius: Float = 1
}

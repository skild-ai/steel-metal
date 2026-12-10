// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

// Newton SolverSteel's persistent friction patches (`friction_patches.py`,
// commit a7a32688), used by `SteelFrictionModel.newtonFixedNormal` with a
// positive `SteelOptions.frictionAnchorBeta`.
//
// Normal contacts are never reduced. The contacts of one body pair whose
// normals, contact planes and friction coefficients agree form a region; its
// friction acts at up to two anchors along the footprint's principal extent,
// which share the region's total normal impulse. An anchor carries its
// tangential displacement across steps (following the pose increments of both
// bodies) and its friction rows add `frictionAnchorBeta * displacement / dt`.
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

/// `_pose_motion`: the rigid pose increment's SE(3) logarithm evaluated at a
/// world point (midpoint form). An unchanged pose has no motion.
func steelPoseMotion(current: Transform, previous: Transform, at point: F3) -> F3 {
    let x0 = previous.position, x1 = current.position
    let r0 = previous.rotation, r1 = current.rotation
    if x0 == x1 && r0.vector == r1.vector { return .zero }
    var rotation = r1 * r0.inverse
    if rotation.real < 0 { rotation = Quat(vector: -rotation.vector) }
    let vector = rotation.imag
    let sine = simd_length(vector)
    var angular = 2 * vector
    let translation = x1 - x0
    var linear = translation
    if sine > 1.0e-6 {
        let halfAngle = atan2(sine, rotation.real)
        let axis = vector / sine
        angular = (2 * halfAngle) * axis
        let scale = halfAngle * rotation.real / sine
        linear = scale * translation + (1 - scale) * simd_dot(axis, translation) * axis
    }
    return linear + simd_cross(angular, point - 0.5 * (x0 + x1))
}

/// `_carried_displacement`: a stored spring displacement, parallel-transported
/// from its old normal into the current tangent plane. Both vectors are world.
func steelCarriedDisplacement(_ error: F3, oldNormal: F3, normal: F3) -> F3 {
    var error = error
    let cosine = simd_dot(oldNormal, normal)
    if cosine > 0 {
        let axis = simd_cross(oldNormal, normal)
        let crossError = simd_cross(axis, error)
        error += crossError + simd_cross(axis, crossError) / (1 + cosine)
    }
    return error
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

/// One anchor of the current step: where its friction rows act, the share of
/// the region's load it carries, and its tangential displacement in the
/// contact's own body order (A minus B), world.
struct SteelFrictionAnchorRows {
    var location: F3
    var share: Float
    var displacement: F3
}

extension SteelCPUSolver {
    /// Newton's canonical body order of a pair (`_prepare`): body `a` has the
    /// lower key, a static side the higher one. True when that swaps A and B.
    @inline(__always)
    func frictionFrameFlipped(bodyA: Int, bodyB: Int) -> Bool {
        let keyA = bodyA >= 0 ? bodyA : Int.max, keyB = bodyB >= 0 ? bodyB : Int.max
        return keyA > keyB
    }

    @inline(__always)
    private func worldPoint(_ body: Int, _ p: F3) -> F3 { body >= 0 ? bodyQ[body].point(p) : p }
    @inline(__always)
    private func localPoint(_ body: Int, _ p: F3) -> F3 { body >= 0 ? bodyQ[body].inverse.point(p) : p }
    @inline(__always)
    private func worldVector(_ body: Int, _ v: F3) -> F3 { body >= 0 ? bodyQ[body].vector(v) : v }
    @inline(__always)
    private func localVector(_ body: Int, _ v: F3) -> F3 { body >= 0 ? bodyQ[body].inverse.vector(v) : v }

    func frictionPair(_ contact: ContactPoint) -> SteelFrictionPair {
        let flipped = frictionFrameFlipped(bodyA: contact.bodyA, bodyB: contact.bodyB)
        let a = flipped ? contact.bodyB : contact.bodyA
        let b = flipped ? contact.bodyA : contact.bodyB
        return SteelFrictionPair(world: contact.world, bodyA: a, bodyB: b,
                                 staticShape: b < 0 ? (flipped ? contact.externalShapes?.x : contact.externalShapes?.y) : nil)
    }

    /// The smaller envelope of the pair's dynamic bodies.
    private func frictionPairRadius(_ pair: SteelFrictionPair, external: Bool) -> Float {
        func radius(_ b: Int) -> Float {
            guard b >= 0 else { return 1e10 }
            return external ? externalPatchRadii[b] : model.patchRadius(body: b, active: bodyRadius[b])
        }
        return max(min(radius(pair.bodyA), radius(pair.bodyB)), SteelFrictionPatchTolerance.minimumRadius)
    }

    /// `_build` for one pair: regions, anchors, and each anchor's carried
    /// displacement matched against the previous step's anchors. Writes this
    /// step's records into the body pair's history. The caller emits its rows,
    /// and `finishFrictionPatches` releases unloaded and sliding anchors.
    func buildFrictionPatches(
        _ contacts: [ContactPoint], pair: SteelFrictionPair, previous history: SteelFrictionPatchHistory?
    ) -> (regions: [SteelFrictionRegion], anchors: [Int: SteelFrictionAnchorRows]) {
        typealias T = SteelFrictionPatchTolerance
        let external = contacts[0].externalShapes != nil
        let a = pair.bodyA, b = pair.bodyB
        let r = frictionPairRadius(pair, external: external)
        let flipped = contacts.map { frictionFrameFlipped(bodyA: $0.bodyA, bodyB: $0.bodyB) }
        let shapes = contacts.indices.map { c in
            contacts[c].externalShapes.map { flipped[c] ? SIMD2($0.y, $0.x) : $0 }
        }
        let leafCount = model.contactBodyOfShape.count
        let base = model.contactPatchLeaves.count == leafCount ? 0 : pair.world * leafCount
        // A hand-built model may carry no leaf table, and the ground plane is
        // shape -1: those contacts keep their own friction and no adjacency.
        func leaf(_ shape: Int32) -> SteelContactPatchLeaf? {
            let i = base + Int(shape)
            return shape >= 0 && model.contactPatchLeaves.indices.contains(i) ? model.contactPatchLeaves[i] : nil
        }
        func adjacent(_ lhs: SIMD2<Int32>?, _ rhs: SIMD2<Int32>?) -> Bool {
            guard let lhs, let rhs else { return lhs == rhs }
            func side(_ x: Int32, _ y: Int32, body: Int) -> Bool {
                if x == y { return true }
                guard body >= 0 else { return false }
                guard let p = leaf(x), let q = leaf(y) else { return false }
                let sum = p.radius + q.radius
                return simd_length_squared(p.center - q.center) <= (1 + 1e-5) * sum * sum
            }
            return side(lhs.x, rhs.x, body: a) && side(lhs.y, rhs.y, body: b)
        }
        let material = contacts.indices.map { c in
            shapes[c].flatMap { s in leaf(s.x).flatMap { p in leaf(s.y).map { SIMD2(p.dynamicFriction, $0.dynamicFriction) } } }
                ?? SIMD2(repeating: contacts[c].friction)
        }
        let angular = external ? contacts.map { freeRigidAngularFriction($0, pairId: $0.identity / SteelWarmLayout.contactsPerPair) } : []
        // Frame normal from b to a; witnesses in frame order.
        let normals = contacts.indices.map { c in flipped[c] ? contacts[c].normal : -contacts[c].normal }
        let centers = contacts.map { 0.5 * ($0.pointA + $0.pointB) }
        let witnessA = contacts.indices.map { c in flipped[c] ? contacts[c].pointB : contacts[c].pointA }
        let witnessB = contacts.indices.map { c in flipped[c] ? contacts[c].pointA : contacts[c].pointB }
        let gaps = contacts.map { simd_dot(-$0.normal, $0.pointA - $0.pointB) }
        let anchorGap = min(options.contactFrictionGapMax, max(gaps.min() ?? 0, 0) + 0.01 * r)
        let regions = steelFrictionRegions(
            centers: centers, normals: normals,
            mu: contacts.map(\.friction), radius: r, eligible: gaps.map { $0 <= anchorGap }, gaps: gaps,
            sameMaterials: external ? { material[$0] == material[$1] && angular[$0] == angular[$1] } : nil,
            adjacent: external ? { adjacent(shapes[$0], shapes[$1]) } : nil)

        let hasPrevious = history?.step == stepCounter - 1
        let previous = hasPrevious ? history! : SteelFrictionPatchHistory()
        var used = [Bool](repeating: false, count: previous.records.count)
        let supportGapLimit = max(options.contactMargin, 0)
        func motion(at point: F3) -> F3 {
            guard hasPrevious else { return .zero }
            var m = F3.zero
            if a >= 0 { m += steelPoseMotion(current: bodyQ[a], previous: previous.poseA, at: point) }
            if b >= 0 { m -= steelPoseMotion(current: bodyQ[b], previous: previous.poseB, at: point) }
            return m
        }
        func carried(_ p: Int, normal: F3) -> F3 {
            steelCarriedDisplacement(
                worldVector(a, previous.records[p].displacement),
                oldNormal: worldVector(a, previous.records[p].normal), normal: normal)
        }
        func supportGap(_ p: Int, normal: F3) -> Float {
            simd_dot(worldPoint(a, previous.records[p].surfaceA) - worldPoint(b, previous.records[p].surfaceB), normal)
        }

        var current = SteelFrictionPatchHistory()
        current.poseA = a >= 0 ? bodyQ[a] : .identity
        current.poseB = b >= 0 ? bodyQ[b] : .identity
        current.step = stepCounter
        current.radius = r
        current.records = Array(repeating: SteelFrictionAnchorRecord(), count: contacts.count)
        var anchors: [Int: SteelFrictionAnchorRows] = [:]
        for region in regions {
            let share = 1 / Float(region.anchors.count)
            for (c, location) in region.anchors {
                let n = normals[c]
                let surfaceA = localPoint(a, witnessA[c]), surfaceB = localPoint(b, witnessB[c])
                let currentGap = simd_dot(witnessA[c] - witnessB[c], n)
                let envelope = max(currentGap, supportGapLimit) + T.supportGapSlack * r
                let pairMotion = motion(at: location)
                var chosen = -1
                var nearest: Float = 1.0e30
                for p in previous.records.indices
                where previous.records[p].valid && !used[p]
                    && previous.records[p].mu == contacts[c].friction
                    && previous.records[p].material == material[c]
                {
                    let oldShapes = previous.records[p].shapes
                    if external && !adjacent(oldShapes, shapes[c])
                        && !region.members.contains(where: { adjacent(oldShapes, shapes[$0]) }) { continue }
                    let oldNormal = worldVector(a, previous.records[p].normal)
                    guard simd_dot(oldNormal, n) >= T.normalCosine else { continue }
                    let pa = worldPoint(a, previous.records[p].anchorA)
                    let pb = worldPoint(b, previous.records[p].anchorB)
                    let delta = pa - pb
                    let offset = 0.5 * (pa + pb) - location
                    let distance = simd_length_squared(offset)
                    let support = supportGap(p, normal: n)
                    if region.carryOnly && currentGap > 0.01 * r && support < currentGap - T.supportGapSlack * r { continue }
                    guard distance < nearest, distance <= T.regionRadiusSquared * r * r,
                        abs(simd_dot(delta, n)) <= T.anchorNormalSeparation * r,
                        abs(simd_dot(offset, n)) <= T.anchorPlaneOffset * r,
                        support <= envelope
                    else { continue }
                    let error = carried(p, normal: n) + pairMotion
                    let tangential = error - n * simd_dot(error, n)
                    guard simd_length_squared(tangential) <= T.carriedSlipSquared * r * r else { continue }
                    chosen = p
                    nearest = distance
                }
                var error = F3.zero
                if chosen >= 0 {
                    used[chosen] = true
                    error = carried(chosen, normal: n)
                    let oldCenter =
                        0.5
                        * (worldPoint(a, previous.records[chosen].anchorA)
                            + worldPoint(b, previous.records[chosen].anchorB))
                    // Two carried samples describe a planar rigid displacement;
                    // evaluate that field at the new anchor.
                    for partner in previous.records.indices
                    where partner != chosen
                        && previous.records[partner].valid
                        && previous.records[partner].owner == previous.records[chosen].owner
                    {
                        let otherNormal = worldVector(a, previous.records[partner].normal)
                        if simd_dot(otherNormal, n) < T.normalCosine || supportGap(partner, normal: n) > envelope {
                            break
                        }
                        let otherCenter =
                            0.5
                            * (worldPoint(a, previous.records[partner].anchorA)
                                + worldPoint(b, previous.records[partner].anchorB))
                        var span = otherCenter - oldCenter
                        span -= n * simd_dot(span, n)
                        let spanSquared = simd_length_squared(span)
                        if spanSquared > T.partnerSpanSquared * r * r {
                            let otherError = carried(partner, normal: n)
                            let spin = simd_dot(otherError - error, simd_cross(n, span)) / spanSquared
                            error =
                                0.5 * (error + otherError)
                                + spin * simd_cross(n, location - 0.5 * (oldCenter + otherCenter))
                        }
                        break
                    }
                    error += pairMotion
                    error -= n * simd_dot(error, n)
                }
                if region.carryOnly && chosen < 0 { continue }
                current.records[c] = SteelFrictionAnchorRecord(
                    anchorA: localPoint(a, location), anchorB: localPoint(b, location),
                    surfaceA: surfaceA, surfaceB: surfaceB,
                    normal: localVector(a, n), displacement: localVector(a, error),
                    tangentImpulse: chosen >= 0 ? previous.records[chosen].tangentImpulse : .zero,
                    matched: chosen >= 0, mu: contacts[c].friction, material: material[c], shapes: shapes[c],
                    flipped: flipped[c], owner: region.members[0], valid: true, row: -1)
                anchors[c] = SteelFrictionAnchorRows(
                    location: location, share: share,
                    displacement: flipped[c] ? -error : error)
            }
        }
        frictionPatchHistory[pair] = current
        return (regions, anchors)
    }

    func seedFrictionPatchImpulses(dt: Float) {
        let scale = options.contactWarmStartDecay * dt / (previousWarmDt ?? dt)
        for (pair, history) in frictionPatchHistory where history.step == stepCounter {
            let r = rows[pair.world]
            for record in history.records where record.valid && record.row >= 0 {
                let first = record.row
                var seed = SIMD2(r.lambda[first], r.lambda[first + 1])
                if record.matched {
                    let sign: Float = record.flipped ? -1 : 1
                    let (u, v) = tangentBasis(sign * history.poseA.vector(record.normal))
                    let worldImpulse = history.poseA.vector(record.tangentImpulse)
                    let factor: Float = sign * scale
                    let impulse = factor * worldImpulse
                    seed = SIMD2(dot(u, impulse), dot(v, impulse))
                }
                let radius = max(0, r.mu[first] * frictionNormalLoad(r, first))
                let magnitude = simd_length(seed)
                if magnitude > radius { seed *= radius / magnitude }
                r.lambda[first] = seed.x
                r.lambda[first + 1] = seed.y
            }
        }
    }

    /// `finish_patch_impulses` after the solve, from the final generalized
    /// velocity: an unloaded region releases its anchors; an anchor whose
    /// friction is saturated and opposes the tangential motion at its location
    /// releases too. Merely resting at the Coulomb limit keeps the history.
    /// The motion is `J v` of the anchor's friction rows (this step's
    /// Jacobians) where Newton evaluates the published body velocities at the
    /// end-of-step pose (Documentation/Friction.md).
    func finishFrictionPatches(velocity: [Float], dt: Float) {
        typealias T = SteelFrictionPatchTolerance
        for (pair, var history) in frictionPatchHistory where history.step == stepCounter {
            let world = pair.world
            let r = rows[world]
            for k in history.records.indices {
                let record = history.records[k]
                guard record.valid else { continue }
                if record.row < 0 {
                    if patchNormalLoad(r, record.supportRows) <= 0 { history.records[k].valid = false }
                    continue
                }
                let first = record.row
                let load = frictionNormalLoad(r, first)
                if load <= 0 {
                    history.records[k].valid = false
                    continue
                }
                let radius = max(r.mu[first] * load, 0)
                let tangent = SIMD2(r.lambda[first], r.lambda[first + 1])
                if options.contactWarmStart {
                    let sign: Float = record.flipped ? -1 : 1
                    let (u, v) = tangentBasis(sign * history.poseA.vector(record.normal))
                    history.records[k].tangentImpulse = history.poseA.rotation.inverse.act(sign * (u * tangent.x + v * tangent.y))
                }
                let slip = SIMD2(
                    rowDotVelocity(world, first, velocity) - r.targetVelocity[first],
                    rowDotVelocity(world, first + 1, velocity) - r.targetVelocity[first + 1])
                if radius > 0, simd_length(tangent) >= (1 - T.slipSaturation) * radius,
                    simd_dot(slip, tangent) < -radius * (T.slipSpeed * history.radius / dt)
                {
                    history.records[k].valid = false
                }
            }
            frictionPatchHistory[pair] = history
        }
    }

    /// Newton's free-rigid (torsional, rolling) coefficients of a contact [m]
    /// (k `free_rigid_angular_friction_coefficients`, caf): the larger of its
    /// two sides', or the options' overrides; zero unless each side is a free
    /// rigid body or static geometry. Authored external shape IDs select their own materials.
    func freeRigidAngularFriction(_ contact: ContactPoint, pairId: Int) -> SIMD2<Float> {
        guard isFreeRigidOrStatic(contact.bodyA), isFreeRigidOrStatic(contact.bodyB) else { return .zero }
        func side(_ body: Int, _ shape: Int32?) -> SIMD2<Float> {
            if let shape, model.contactShapeAngularFriction.indices.contains(Int(shape)) {
                return model.contactShapeAngularFriction[Int(shape)]
            }
            if body >= 0 { return model.bodyAngularFriction[body] }
            if pairId < pairBodyB.count, Int(pairBodyA[pairId]) == max(contact.bodyA, contact.bodyB),
                pairBodyB[pairId] <= -2
            {
                let k = Int(-2 - pairBodyB[pairId])
                return k < model.staticAngularFriction.count ? model.staticAngularFriction[k] : .zero
            }
            return model.groundAngularFriction
        }
        var angular = simd_max(side(contact.bodyA, contact.externalShapes?.x), side(contact.bodyB, contact.externalShapes?.y))
        if let torsional = options.freeRigidTorsionalFriction { angular.x = torsional }
        if let rolling = options.freeRigidRollingFriction { angular.y = rolling }
        return simd_max(angular, .zero)
    }

    func isFreeRigidOrStatic(_ body: Int) -> Bool {
        body < 0 || model.usesFreeRigidContactRoute(body: body)
    }

    /// Normal load of a friction row's Coulomb disk: its region's normal
    /// impulses with patches (Newton `patch_normal_load`), else its own
    /// contact's.
    @inline(__always)
    func frictionNormalLoad(_ r: Rows, _ friction: Int) -> Float {
        let region = r.frictionLoad[friction]
        guard region.y != 0 else { return max(r.lambda[r.parent[friction]], 0) }
        return patchNormalLoad(r, region)
    }

    @inline(__always)
    private func patchNormalLoad(_ r: Rows, _ range: SIMD2<Int32>) -> Float {
        var load: Float = 0
        for row in Int(range.x)..<Int(range.y) where r.type[row] == .contact {
            load += r.lambda[row]
        }
        return load
    }
}

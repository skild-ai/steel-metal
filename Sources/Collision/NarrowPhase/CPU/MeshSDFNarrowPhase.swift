// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

/// The CPU reference of `MeshContacts.metal`: a mesh and a plane collide through the mesh
/// vertices, a mesh and a convex shape per nearby triangle (`meshTriangleConvexContacts`), two
/// meshes through each contact edge's deepest point in the other's distance field. The candidates
/// are reduced by the same slots and ranks as the Metal reduction, so both keep the same winners.
extension CPUNarrowPhase {
    private struct MeshCandidate {
        var pointA: F3, pointB: F3, normal: F3, id: Int
        var point: F3 { 0.5 * (pointA + pointB) }
        var gap: Float { dot(pointB - pointA, normal) }
    }

    /// Twenty icosahedron bins with six spatial extremes and the deepest contact each, and a
    /// hundred voxel cells of the reference mesh. A slot keeps the highest rank, then the lowest
    /// candidate id; ranks are the Metal slot words' quantised scores.
    private struct MeshReduction {
        static let normals = meshReductionNormals
        static let directions = 6, voxels = 100

        let center: F3, orientation: Quat, size: F3, grid: SIMD3<Int>, beta: Float
        var slots: [Int: (rank: UInt32, candidate: MeshCandidate)] = [:]

        /// `size` is the reference mesh collider's authored size.
        init(center: F3, orientation: Quat, size: F3) {
            self.center = center
            self.orientation = orientation
            self.size = simd_max(size, F3(repeating: 1e-8))
            beta = 1e-4 * length(size)
            grid = Self.voxelGrid(self.size)
        }

        /// About `voxels` cells shaped like the box.
        static func voxelGrid(_ size: F3) -> SIMD3<Int> {
            let cell = pow(max(size.x * size.y * size.z, 1e-30) / Float(voxels), 1 / 3)
            var grid = SIMD3<Int>(simd_clamp((size / max(cell, 1e-30)).rounded(.toNearestOrEven), F3(repeating: 1),
                                             F3(repeating: Float(voxels))))
            while grid.x * grid.y * grid.z > voxels {
                let longest = grid.x >= max(grid.y, grid.z) ? 0 : grid.y >= grid.z ? 1 : 2
                grid[longest] -= 1
            }
            return grid
        }

        /// A float's bits in an order that compares like the float.
        static func orderedScore(_ value: Float) -> UInt32 {
            let bits = value.bitPattern
            return bits ^ (bits >> 31 != 0 ? .max : 0x8000_0000)
        }

        /// An ordinary slot's rank: the top 22 bits of the ordered score.
        static func rank(_ score: Float) -> UInt32 { orderedScore(score) >> 10 }

        mutating func offer(_ slot: Int, rank: UInt32, _ c: MeshCandidate) {
            if let old = slots[slot], old.rank > rank || (old.rank == rank && old.candidate.id <= c.id) { return }
            slots[slot] = (rank, c)
        }

        /// The first bin of the largest cosine.
        static func bin(_ normal: F3) -> Int {
            var bin = 0, best = -Float.greatestFiniteMagnitude
            for (i, pole) in normals.enumerated() where dot(normal, pole) > best {
                best = dot(normal, pole)
                bin = i
            }
            return bin
        }

        /// The point's projections on the six spatial directions of a bin's plane.
        func spatialScores(_ point: F3, bin: Int) -> [Float] {
            let pole = Self.normals[bin], seed = abs(pole.y) < 0.9 ? F3(0, 1, 0) : F3(1, 0, 0)
            let u = normalize(seed - pole * dot(seed, pole)), v = cross(pole, u)
            let offset = point - center
            let position = SIMD2<Float>(dot(offset, u), dot(offset, v))
            return (0..<Self.directions).map { i in
                let angle = Float(i) * (2 * Float.pi / Float(Self.directions))
                return dot(position, SIMD2(cos(angle), sin(angle)))
            }
        }

        /// The voxel slot of a point in a box's frame.
        static func voxelSlot(_ point: F3, center: F3, orientation: Quat, size: F3, grid: SIMD3<Int>) -> Int {
            let local = orientation.inverse.act(point - center)
            let cell = SIMD3<Int>(simd_clamp((local / size + 0.5) * F3(grid), .zero, F3(grid &- 1)))
            let voxel = min(cell.x + grid.x * (cell.y + grid.y * cell.z), voxels - 1)
            return normals.count * (directions + 1) + voxel
        }

        /// A plane or triangle candidate: the deepest slot of its normal bin, the spatial extremes
        /// when within `beta`, and a voxel cell of the reference mesh.
        mutating func offer(_ c: MeshCandidate) {
            let point = c.point, gap = c.gap
            let bin = Self.bin(c.normal), base = bin * (Self.directions + 1)
            offer(base + Self.directions, rank: Self.rank(-gap), c)
            if gap < beta {
                for (i, score) in spatialScores(point, bin: bin).enumerated() { offer(base + i, rank: Self.rank(score), c) }
            }
            offer(Self.voxelSlot(point, center: center, orientation: orientation, size: size, grid: grid),
                  rank: Self.rank(-gap), c)
        }

        /// A mesh-mesh edge candidate. It competes for the spatial slots, the deepest slot of its bin
        /// and a voxel slot (the cell taken in the frame and size of the mesh that owns the edge),
        /// an inner one outranking any outer one in each (rank: the inner flag over the top 21
        /// ordered-score bits). Unlike Newton, outer candidates take the deepest and voxel slots
        /// that no inner one holds: a face approaching another inside the speculative gap is
        /// otherwise outranked spatially by farther, wider edges and gets no contact.
        mutating func offerTiered(
            _ c: MeshCandidate, inner: Bool, owner: (position: F3, orientation: Quat),
            ownerSize: F3, ownerGrid: SIMD3<Int>
        ) {
            let point = c.point, gap = c.gap
            let bin = Self.bin(c.normal), base = bin * (Self.directions + 1)
            let tier: UInt32 = inner ? 1 << 21 : 0
            for (i, score) in spatialScores(point, bin: bin).enumerated() {
                offer(base + i, rank: tier | Self.orderedScore(score) >> 11, c)
            }
            offer(base + Self.directions, rank: tier | Self.orderedScore(-gap) >> 11, c)
            offer(Self.voxelSlot(point, center: owner.position, orientation: owner.orientation, size: ownerSize,
                                 grid: ownerGrid), rank: tier | Self.orderedScore(-gap) >> 11, c)
        }

        /// Each winner once, at its first slot, in slot order.
        var winners: [MeshCandidate] {
            var seen = Set<Int>()
            return slots.keys.sorted().compactMap { slots[$0]!.candidate }.filter { seen.insert($0.id).inserted }
        }
    }

    /// `margin` is the pair's contact reach; `surfaceMargins` the sum of the two surface margins,
    /// which sets the edge search's precision and the inner reduction tier.
    static func collideMeshSDF(
        _ a: CPUCollider, _ bodyA: CollisionProxy, _ b: CPUCollider, _ bodyB: CollisionProxy,
        margin: Float, surfaceMargins: Float, assets: [ConvexHullAsset], contacts: inout [CPUContactPoint]
    ) {
        let poseA = a.worldPose(bodyA), poseB = b.worldPose(bodyB)
        let meshA = a.meshSDF != nil
        let mesh = meshA ? a : b, other = meshA ? b : a
        let meshPose = meshA ? poseA : poseB, otherPose = meshA ? poseB : poseA
        guard let field = mesh.meshSDF else { return }
        var reduction = MeshReduction(center: meshPose.position, orientation: meshPose.orientation, size: mesh.size)

        if other.isInfinitePlane {
            let n = otherPose.orientation.act(F3(0, 0, 1))
            for index in field.supportVertexIndices {
                let point = meshPose.position + meshPose.orientation.act(field.vertices[index])
                let gap = dot(point - otherPose.position, n)
                guard gap <= margin else { continue }
                let onPlane = point - gap * n
                reduction.offer(MeshCandidate(pointA: meshA ? point : onPlane, pointB: meshA ? onPlane : point,
                                              normal: meshA ? -n : n, id: index))
            }
        } else if other.meshSDF != nil {
            // Each contact edge of either mesh against the other's field: one candidate per edge,
            // id (side << 28) | (edge << 2) | part, part 0 for an interior point, 1 for v0, 2 for v1.
            for side in 0..<2 {
                let source = side == 0 ? a : b, target = side == 0 ? b : a
                let sourcePose = side == 0 ? poseA : poseB, targetPose = side == 0 ? poseB : poseA
                guard let targetField = target.meshSDF else { continue }
                let inverse = targetPose.orientation.inverse
                let rotation = inverse * sourcePose.orientation
                let offset = inverse.act(sourcePose.position - targetPose.position)
                // Inner tier: the margins plus the queried field's voxel radius, at most the reach.
                let radius = 0.5 * length(targetField.cellSize)
                let inner = surfaceMargins + min(radius, max(margin - surfaceMargins, 0))
                let ownerSize = simd_max(source.size, F3(repeating: 1e-8))
                let ownerGrid = MeshReduction.voxelGrid(ownerSize)
                for (index, edge) in source.meshEdges.prefix(0x03ff_ffff).enumerated() {
                    let v0 = offset + rotation.act(edge.v0), v1 = offset + rotation.act(edge.v1)
                    for found in edgeContacts(targetField, v0, v1, owned: edge.owned, reach: margin,
                                              precision: surfaceMargins) {
                        let outward = targetPose.orientation.act(found.direction)
                        let point = targetPose.position + targetPose.orientation.act(found.local)
                        let onTarget = point - found.gap * outward
                        let candidate = MeshCandidate(
                            pointA: side == 0 ? point : onTarget, pointB: side == 0 ? onTarget : point,
                            normal: side == 0 ? -outward : outward, id: side << 28 | index << 2 | Int(found.endpoint))
                        reduction.offerTiered(candidate, inner: candidate.gap < inner, owner: sourcePose,
                                              ownerSize: ownerSize, ownerGrid: ownerGrid)
                    }
                }
            }
        } else {
            let local = meshPose.orientation.inverse.act(otherPose.position - meshPose.position)
            let reach = other.boundingRadius + simd_length(other.localBoundsCenter) + margin
            for (index, face) in field.triangles.enumerated() {
                let t = (0..<3).map { meshPose.position + meshPose.orientation.act(field.vertices[Int(face[$0])]) }
                let local3 = (0..<3).map { field.vertices[Int(face[$0])] }
                let lower = simd_min(simd_min(local3[0], local3[1]), local3[2])
                let upper = simd_max(simd_max(local3[0], local3[1]), local3[2])
                guard simd_reduce_max(simd_max(lower - local, local - upper)) <= reach else { continue }
                // Newton keeps the triangles whose front faces the convex shape's interior point.
                guard !(dot(cross(local3[1] - local3[0], local3[2] - local3[0]), local - local3[0]) < 0) else { continue }
                let found = meshTriangleConvexContacts(t, other, otherPose, margin: margin, assets: assets)
                for (k, contact) in found.prefix(8).enumerated() where contact.gap <= margin {
                    reduction.offer(MeshCandidate(
                        pointA: meshA ? contact.onTriangle : contact.onConvex,
                        pointB: meshA ? contact.onConvex : contact.onTriangle,
                        normal: meshA ? contact.normal : -contact.normal, id: index << 3 | k))
                }
            }
        }
        contacts.append(contentsOf: reduction.winners.map {
            CPUContactPoint(featureKey: Int32(truncatingIfNeeded: $0.id),
                rA: ownerAnchor(worldPoint: $0.pointA, body: bodyA, collider: a),
                rB: ownerAnchor(worldPoint: $0.pointB, body: bodyB, collider: b),
                normalAB: $0.normal)
        })
    }

    /// The contacts of one world-space mesh triangle and a convex collider, with the normal from
    /// the triangle to the collider: the triangle as a flat hull through the CPU convex query, as
    /// `MeshContacts.metal` runs it as a flat hull through the shared GPU narrow phase. The two
    /// are different algorithms; they agree on normals and depths, not on every witness.
    private static func meshTriangleConvexContacts(
        _ triangle: [F3], _ convex: CPUCollider, _ pose: (position: F3, orientation: Quat),
        margin: Float, assets: [ConvexHullAsset]
    ) -> [(onTriangle: F3, onConvex: F3, normal: F3, gap: Float)] {
        let hull = colliderHullVertices(assets: assets, collider: convex)
        guard let shape = try? ConvexNarrowPhase.validate(convexShape(convex, hullVertices: hull), operand: .b),
              let flat = triangleShape(triangle, toward: pose.position) else { return [] }
        guard case .success(let manifold) = ConvexNarrowPhase.query(
            validatedA: flat, poseA: .identity, validatedB: shape,
            poseB: ConvexNarrowPhase.Pose(position: pose.position, orientation: pose.orientation),
            options: ConvexNarrowPhase.Options(contactThreshold: margin)) else { return [] }
        return manifold.contacts.map { ($0.pointA, $0.pointB, $0.normalAtoB, $0.signedDistance) }
    }

    /// A mesh triangle as a flat hull centred on Newton's MPR seed: the convex
    /// shape's centre projected onto the triangle, nudged toward the centroid.
    private static func triangleShape(_ t: [F3], toward point: F3) -> ConvexNarrowPhase.ValidatedShape? {
        let crossed = cross(t[1] - t[0], t[2] - t[0])
        let scale = max(length_squared(t[1] - t[0]), length_squared(t[2] - t[0]), length_squared(t[2] - t[1]))
        guard scale > 0, length_squared(crossed) > 1e-12 * scale * scale else { return nil }
        let n = normalize(crossed)
        var seed = closestPointOnTriangle(point, t[0], t[1], t[2])
        var toCentroid = (t[0] + t[1] + t[2]) / 3 - seed
        toCentroid -= dot(toCentroid, n) * n
        let centroidDistance = length(toCentroid)
        if centroidDistance > 1e-12 {
            seed += toCentroid * (0.01 * min(centroidDistance, abs(dot(point - t[0], n))) / centroidDistance)
        }
        return .hull(vertices: t.map { $0 - seed }, sourceCenter: seed, scale: sqrt(scale))
    }

    private static func closestPointOnTriangle(_ p: F3, _ a: F3, _ b: F3, _ c: F3) -> F3 {
        let ab = b - a, ac = c - a, ap = p - a
        let d1 = dot(ab, ap), d2 = dot(ac, ap)
        if d1 <= 0 && d2 <= 0 { return a }
        let bp = p - b
        let d3 = dot(ab, bp), d4 = dot(ac, bp)
        if d3 >= 0 && d4 <= d3 { return b }
        let vc = d1 * d4 - d3 * d2
        if vc <= 0 && d1 >= 0 && d3 <= 0 { return a + d1 / (d1 - d3) * ab }
        let cp = p - c
        let d5 = dot(ab, cp), d6 = dot(ac, cp)
        if d6 >= 0 && d5 <= d6 { return c }
        let vb = d5 * d2 - d1 * d6
        if vb <= 0 && d2 >= 0 && d6 <= 0 { return a + d2 / (d2 - d6) * ac }
        let va = d3 * d6 - d5 * d4
        if va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0 { return b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b) }
        let denominator = 1 / (va + vb + vc)
        return a + ab * (vb * denominator) + ac * (vc * denominator)
    }


    /// The field outside its grid: distance to the grid box plus the nearest grid value.
    private static func sampleClamped(_ field: MeshSDF, _ point: F3) -> Float {
        let upper = field.origin + F3(field.dimensions &- 1) * field.cellSize
        let clamped = simd_clamp(point, field.origin, upper)
        guard let hit = field.sample(clamped) else { return .greatestFiniteMagnitude }
        return hit.distance + length(point - clamped)
    }

    /// A mesh-mesh contact normal (unnormalized): outside the grid box the unit vector from the
    /// clamped point; inside, a centred difference with a half-cell step per axis of the clamped
    /// field.
    private static func contactGradient(_ field: MeshSDF, _ point: F3) -> F3 {
        let upper = field.origin + F3(field.dimensions &- 1) * field.cellSize
        let outside = point - simd_clamp(point, field.origin, upper)
        if outside != .zero {
            let away = length(outside)
            if away > 0 { return outside / away }
        }
        var gradient = F3.zero
        for axis in 0..<3 {
            let h = 0.5 * field.cellSize[axis]
            var step = F3.zero
            step[axis] = h
            gradient[axis] = (sampleClamped(field, point + step) - sampleClamped(field, point - step)) / (2 * h)
        }
        return gradient
    }

    /// The nearest point of a mesh's surface within `radius` of a point of its frame.
    private static func closestSurfacePoint(_ field: MeshSDF, _ point: F3, radius: Float) -> F3? {
        var best = radius * radius, closest: F3?
        for face in field.triangles {
            let a = field.vertices[Int(face.x)], b = field.vertices[Int(face.y)], c = field.vertices[Int(face.z)]
            let lower = simd_min(simd_min(a, b), c) - F3(repeating: radius)
            let upper = simd_max(simd_max(a, b), c) + F3(repeating: radius)
            guard simd_reduce_max(simd_max(lower - point, point - upper)) <= 0 else { continue }
            let q = closestPointOnTriangle(point, a, b, c), squared = length_squared(point - q)
            if squared < best { best = squared; closest = q }
        }
        return closest
    }

    /// The contact of a contact edge (`v0`, `v1` in the field's frame) with the field, or nil:
    /// the edge's deepest point, its gap and unit outward direction there, and which endpoint it
    /// is (0 interior, 1 `v0`, 2 `v1`). An edge whose midpoint is past half its length plus the
    /// reach has none, as a penetration that fails the inner cull of a 1-Lipschitz field, and an
    /// endpoint the edge does not own (each corner is reported by its one owning edge).
    /// An edge's contacts: the search winner, and (unlike Newton) each owned endpoint as deep as
    /// it within the search precision, so a face lying flat on another keeps its corners.
    private static func edgeContacts(_ field: MeshSDF, _ v0: F3, _ v1: F3, owned: UInt32, reach: Float,
                                     precision: Float) -> [(local: F3, gap: Float, direction: F3, endpoint: UInt32)] {
        let center = 0.5 * (v0 + v1)
        let midpoint = sampleClamped(field, center)
        let halfLength = 0.5 * distance(v0, v1)
        guard midpoint <= halfLength + reach else { return [] }
        let (gap, local, endpoint, ends) = edgeSearch(field, v0, v1, midpoint, precision: precision)
        if gap < precision {
            let cull = halfLength + precision
            let upper = field.origin + F3(field.dimensions &- 1) * field.cellSize
            if length_squared(center - simd_clamp(center, field.origin, upper)) > cull * cull || midpoint > cull {
                return []
            }
        }
        var found: [(local: F3, gap: Float, direction: F3, endpoint: UInt32)] = []
        if (endpoint == 0 || owned & endpoint != 0) && gap <= reach {
            found.append(edgeContact(field, local, gap, endpoint))
        }
        // Without surface margins the tie still covers an edge tilted by up to 10 µrad, so a face
        // flat to float rounding keeps its corners.
        let tie = max(0.5 * min(precision, 0.5 * length(field.cellSize)), 2e-5 * halfLength)
        for part: UInt32 in [1, 2] where part != endpoint && owned & part != 0 {
            let depth = part == 1 ? ends.x : ends.y
            if depth <= gap + tie, depth <= reach { found.append(edgeContact(field, part == 1 ? v0 : v1, depth, part)) }
        }
        return found
    }

    /// One edge contact at `local` with the field's gap there.
    private static func edgeContact(_ field: MeshSDF, _ local: F3, _ gap: Float, _ endpoint: UInt32)
        -> (local: F3, gap: Float, direction: F3, endpoint: UInt32) {
        var gap = gap
        var direction = contactGradient(field, local)
        if gap < 0, length_squared(direction) < 1e-6 {
            // Inside the mesh where the field has no usable gradient (a medial point): the exact
            // nearest surface point gives the normal and depth, kept when it agrees with the field
            // within the cell's half diagonal.
            let tolerance = 0.5 * length(field.cellSize)
            if let closest = closestSurfacePoint(field, local, radius: (tolerance - gap) * 1.01) {
                let offset = closest - local, span = length(offset)
                if span > 0, abs(span + gap) <= tolerance { direction = offset; gap = -span }
            }
        }
        let magnitude = length(direction)
        direction = magnitude > 0 ? direction / magnitude : normalize(local + F3(0, 0, 1e-12))
        return (local, gap, direction, endpoint)
    }

    /// The deepest point of an edge in the field: a symmetric golden pair about the midpoint
    /// narrows the bracket, then three Brent queries (five when the precision floor leaves no room
    /// for the pair), then both endpoints, since a nonconvex field can have a deeper well at
    /// either end. `endpoint` is 0 for an interior point, 1 for v0 and 2 for v1.
    private static func edgeSearch(_ field: MeshSDF, _ v0: F3, _ v1: F3, _ midpoint: Float, precision: Float)
        -> (gap: Float, point: F3, endpoint: UInt32, ends: SIMD2<Float>) {
        let golden: Float = 0.381966011
        let edge = v1 - v0
        let length2 = length_squared(edge)
        let inverseLength: Float = length2 > 0 ? 1 / sqrt(length2) : 1e12
        // Search precision: the margins, at most the field's voxel radius.
        let floor = 0.5 * min(precision, 0.5 * length(field.cellSize)) * inverseLength
        func f(_ t: Float) -> Float { sampleClamped(field, v0 + edge * t) }
        var a: Float = 0, b: Float = 1, x: Float = 0.5, w: Float = 0.5, v: Float = 0.5
        var fx = midpoint, fw = midpoint, fv = midpoint, d: Float = 0, e: Float = 0
        if floor < 0.25 {
            let left = 0.5 - 0.5 * golden, right = 0.5 + 0.5 * golden
            let fl = f(left), fr = f(right)
            if fl < fx && fl <= fr {
                (b, x, fx, w, fw, v, fv) = (0.5, left, fl, 0.5, midpoint, right, fr)
            } else if fr < fx {
                (a, x, fx, w, fw, v, fv) = (0.5, right, fr, 0.5, midpoint, left, fl)
            } else {
                (a, b, w, fw, v, fv) = (left, right, left, fl, right, fr)
            }
        }
        for _ in 0..<(floor < 0.25 ? 3 : 5) {
            let m = 0.5 * (a + b), tol = max(1e-2 * abs(x) + 1e-8, floor), tol2 = 2 * tol
            if abs(x - m) <= tol2 - 0.5 * (b - a) { break }
            var parabolic = false, trial: Float = 0
            if abs(e) > tol {
                let r = (x - w) * (fx - fv)
                var q = (x - v) * (fx - fw)
                var p = (x - v) * q - (x - w) * r
                q = 2 * (q - r)
                if q > 0 { p = -p } else { q = -q }
                if abs(p) < 0.5 * abs(q * e) {
                    trial = p / q
                    let u = x + trial
                    parabolic = u - a >= tol2 && b - u >= tol2
                }
            }
            if parabolic {
                e = d
                d = trial
            } else {
                e = x >= m ? a - x : b - x
                d = golden * e
            }
            let u = abs(d) >= tol ? x + d : (d > 0 ? x + tol : x - tol)
            let fu = f(u)
            if fu <= fx {
                if u < x { b = x } else { a = x }
                (v, fv, w, fw, x, fx) = (w, fw, x, fx, u, fu)
            } else {
                if u < x { a = u } else { b = u }
                if fu <= fw || w == x {
                    (v, fv, w, fw) = (w, fw, u, fu)
                } else if fu <= fv || v == x || v == w {
                    (v, fv) = (u, fu)
                }
            }
        }
        var bestT = x, best = fx, endpoint: UInt32 = 0
        let f0 = f(0)
        if f0 < best { (bestT, best, endpoint) = (0, f0, 1) }
        let f1 = f(1)
        if f1 < best { (bestT, best, endpoint) = (1, f1, 2) }
        return (best, v0 + edge * bestT, endpoint, SIMD2(f0, f1))
    }
}

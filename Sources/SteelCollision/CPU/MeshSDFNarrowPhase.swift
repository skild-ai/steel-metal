import simd
import SteelCore

/// The CPU reference of `MeshContacts.metal` (Newton's mesh collision): a mesh and a
/// plane collide through the mesh vertices, a mesh and a convex shape per nearby triangle
/// (`meshTriangleConvexContacts`), two meshes through each feature edge's deepest point in the
/// other's distance field. The candidates are reduced by Newton's contact slots.
extension CPUNarrowPhase {
    private struct MeshCandidate {
        var pointA: F3, pointB: F3, normal: F3, gap: Float, id: Int
    }

    /// contact_reduction.py: twenty icosahedron bins with six spatial extremes and
    /// the deepest contact each, and a hundred voxel cells of the reference mesh.
    private struct MeshReduction {
        static let normals = meshReductionNormals
        static let directions = 6, voxels = 100

        let center: F3, orientation: Quat, size: F3, grid: SIMD3<Int>, beta: Float
        var slots: [Int: (score: Float, candidate: MeshCandidate)] = [:]

        init(center: F3, orientation: Quat, size: F3) {
            self.center = center
            self.orientation = orientation
            self.size = simd_max(size, F3(repeating: 1e-8))
            beta = 1e-4 * length(size)
            let cell = pow(max(self.size.x * self.size.y * self.size.z, 1e-30) / Float(Self.voxels), 1 / 3)
            var grid = SIMD3<Int>(simd_clamp((self.size / max(cell, 1e-30)).rounded(.toNearestOrEven), F3(repeating: 1),
                                             F3(repeating: Float(Self.voxels))))
            while grid.x * grid.y * grid.z > Self.voxels {
                let longest = grid.x >= max(grid.y, grid.z) ? 0 : grid.y >= grid.z ? 1 : 2
                grid[longest] -= 1
            }
            self.grid = grid
        }

        mutating func offer(_ slot: Int, _ score: Float, _ c: MeshCandidate) {
            if let old = slots[slot], old.score > score || (old.score == score && old.candidate.id <= c.id) { return }
            slots[slot] = (score, c)
        }

        mutating func offer(_ c: MeshCandidate) {
            let point = 0.5 * (c.pointA + c.pointB)
            let bin = Self.normals.indices.max { dot(c.normal, Self.normals[$0]) < dot(c.normal, Self.normals[$1]) }!
            let base = bin * (Self.directions + 1)
            offer(base + Self.directions, -c.gap, c)
            if c.gap < beta {
                let pole = Self.normals[bin], seed = abs(pole.y) < 0.9 ? F3(0, 1, 0) : F3(1, 0, 0)
                let u = normalize(seed - pole * dot(seed, pole)), v = cross(pole, u)
                let offset = point - center
                let position = SIMD2<Float>(dot(offset, u), dot(offset, v))
                for i in 0..<Self.directions {
                    let angle = Float(i) * 2 * .pi / Float(Self.directions)
                    offer(base + i, dot(position, SIMD2(cos(angle), sin(angle))), c)
                }
            }
            let local = orientation.inverse.act(point - center)
            let cell = SIMD3<Int>(simd_clamp((local / size + 0.5) * F3(grid), .zero, F3(grid &- 1)))
            let voxel = min(cell.x + grid.x * (cell.y + grid.y * cell.z), Self.voxels - 1)
            offer(Self.normals.count * (Self.directions + 1) + voxel, -c.gap, c)
        }

        var winners: [MeshCandidate] {
            var seen = Set<Int>()
            return slots.keys.sorted().compactMap { slots[$0]!.candidate }.filter { seen.insert($0.id).inserted }
        }
    }

    static func collideMeshSDF(
        _ a: CPUCollider, _ bodyA: CollisionProxy, _ b: CPUCollider, _ bodyB: CollisionProxy,
        margin: Float, assets: [ConvexHullAsset], contacts: inout [CPUContactPoint]
    ) {
        let poseA = a.worldPose(bodyA), poseB = b.worldPose(bodyB)
        let meshA = a.meshSDF != nil
        let mesh = meshA ? a : b, other = meshA ? b : a
        let meshPose = meshA ? poseA : poseB, otherPose = meshA ? poseB : poseA
        guard let field = mesh.meshSDF else { return }
        var reduction = MeshReduction(center: meshPose.position, orientation: meshPose.orientation, size: field.size)

        if other.isInfinitePlane {
            let n = otherPose.orientation.act(F3(0, 0, 1))
            for index in field.supportVertexIndices {
                let point = meshPose.position + meshPose.orientation.act(field.vertices[index])
                let gap = dot(point - otherPose.position, n)
                guard gap <= margin else { continue }
                let onPlane = point - gap * n
                reduction.offer(MeshCandidate(pointA: meshA ? point : onPlane, pointB: meshA ? onPlane : point,
                                              normal: meshA ? -n : n, gap: gap, id: index))
            }
        } else if other.meshSDF != nil {
            for side in 0..<2 {
                let source = side == 0 ? a : b
                let sourcePose = side == 0 ? poseA : poseB, targetPose = side == 0 ? poseB : poseA
                guard let targetField = (side == 0 ? b : a).meshSDF else { continue }
                let inverse = targetPose.orientation.inverse
                // As MeshContacts.metal: each edge's deepest interior point (part 0) and the
                // endpoints it owns (parts 1 and 2), id (side << 28) | (edge << 2) | part.
                func offer(_ local: F3, _ found: Float, _ id: Int) {
                    var gap = found
                    var direction = sampleClamped(targetField, local).direction
                    if gap < 0, length_squared(direction) < 1e-6 {
                        // Newton main's flat-interior recovery: the exact nearest surface point.
                        let tolerance = 0.8660254 * targetField.voxelSize
                        if let closest = closestSurfacePoint(targetField, local, radius: (tolerance - gap) * 1.01) {
                            let offset = closest - local, span = length(offset)
                            if span > 0, abs(span + gap) <= tolerance { direction = offset; gap = -span }
                        }
                    }
                    let magnitude = length(direction)
                    direction = magnitude > 0 ? direction / magnitude : normalize(local + F3(0, 0, 1e-12))
                    let outward = targetPose.orientation.act(direction)
                    let point = targetPose.position + targetPose.orientation.act(local)
                    let onTarget = point - gap * outward
                    reduction.offer(MeshCandidate(
                        pointA: side == 0 ? point : onTarget, pointB: side == 0 ? onTarget : point,
                        normal: side == 0 ? -outward : outward, gap: gap, id: id))
                }
                for (index, edge) in source.meshEdges.enumerated() {
                    let v0 = inverse.act(sourcePose.position + sourcePose.orientation.act(edge.v0) - targetPose.position)
                    let v1 = inverse.act(sourcePose.position + sourcePose.orientation.act(edge.v1) - targetPose.position)
                    let midpoint = sampleClamped(targetField, 0.5 * (v0 + v1)).distance
                    guard midpoint <= 0.5 * distance(v0, v1) + margin else { continue }
                    let base = side << 28 | index << 2
                    let (gap, local, endpoint) = edgeSearch(targetField, v0, v1, midpoint)
                    if gap < margin, endpoint == 0 { offer(local, gap, base) }
                    for (part, corner) in [(1, v0), (2, v1)] where edge.owned & UInt32(part) != 0 {
                        let cornerGap = sampleClamped(targetField, corner).distance
                        if cornerGap < margin { offer(corner, cornerGap, base | part) }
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
                        normal: meshA ? contact.normal : -contact.normal, gap: contact.gap, id: index << 3 | k))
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
    private static func sampleClamped(_ field: MeshSDF, _ point: F3) -> (distance: Float, direction: F3) {
        let upper = field.origin + F3(field.dimensions &- 1) * field.voxelSize
        let clamped = simd_clamp(point, field.origin, upper)
        guard let hit = field.sample(clamped) else { return (.greatestFiniteMagnitude, F3(0, 0, 1)) }
        let outside = point - clamped, away = length(outside)
        return (hit.distance + away, away > 0 ? outside / away : hit.gradient)
    }

    /// The nearest point of a mesh's surface within `radius` of a point of its frame.
    private static func closestSurfacePoint(_ field: MeshSDF, _ point: F3, radius: Float) -> F3? {
        var best = radius * radius, closest: F3?
        for face in field.triangles {
            let a = field.vertices[Int(face.x)], b = field.vertices[Int(face.y)], c = field.vertices[Int(face.z)]
            let lower = simd_min(simd_min(a, b), c) - F3(repeating: radius)
            let upper = simd_max(simd_max(a, b), c) + F3(repeating: radius)
            guard simd_reduce_max(simd_max(lower - point, point - upper)) <= 0 else { continue }
            let q = closestOnTriangle(point, a, b, c), squared = length_squared(point - q)
            if squared < best { best = squared; closest = q }
        }
        return closest
    }

    private static func closestOnTriangle(_ p: F3, _ a: F3, _ b: F3, _ c: F3) -> F3 {
        let ab = b - a, ac = c - a, ap = p - a
        let d1 = dot(ab, ap), d2 = dot(ac, ap)
        if d1 <= 0 && d2 <= 0 { return a }
        let bp = p - b, d3 = dot(ab, bp), d4 = dot(ac, bp)
        if d3 >= 0 && d4 <= d3 { return b }
        let vc = d1 * d4 - d3 * d2
        if vc <= 0 && d1 >= 0 && d3 <= 0 { return a + d1 / (d1 - d3) * ab }
        let cp = p - c, d5 = dot(ab, cp), d6 = dot(ac, cp)
        if d6 >= 0 && d5 <= d6 { return c }
        let vb = d5 * d2 - d1 * d6
        if vb <= 0 && d2 >= 0 && d6 <= 0 { return a + d2 / (d2 - d6) * ac }
        let va = d3 * d6 - d5 * d4
        if va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0 { return b + (d4 - d3) / ((d4 - d3) + (d5 - d6)) * (c - b) }
        let denominator = 1 / (va + vb + vc)
        return a + ab * (vb * denominator) + ac * (vc * denominator)
    }

    /// Newton's do_edge_sdf_collision_func: five Brent queries past the midpoint, then
    /// both endpoints (endpoint 1 is v0, 2 is v1).
    private static func edgeSearch(_ field: MeshSDF, _ v0: F3, _ v1: F3, _ midpoint: Float)
        -> (gap: Float, point: F3, endpoint: UInt32) {
        let golden: Float = 0.381966011
        let edge = v1 - v0
        func f(_ t: Float) -> Float { sampleClamped(field, v0 + edge * t).distance }
        var a: Float = 0, b: Float = 1, x: Float = 0.5, w: Float = 0.5, v: Float = 0.5
        var fx = midpoint, fw = midpoint, fv = midpoint, d: Float = 0, e: Float = 0
        for _ in 0..<5 {
            let m = 0.5 * (a + b), tol: Float = 1e-2 * abs(x) + 1e-8, tol2 = 2 * tol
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
                    parabolic = x + trial - a >= tol2 && b - x - trial >= tol2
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
        // Brent's bracket only describes the local search: a nonconvex field can have a deeper
        // well at either endpoint, so both are checked (Newton main).
        var bestT = x, best = fx, endpoint: UInt32 = 0
        let f0 = f(0)
        if f0 < best { (bestT, best, endpoint) = (0, f0, 1) }
        let f1 = f(1)
        if f1 < best { (bestT, best, endpoint) = (1, f1, 2) }
        return (best, v0 + edge * bestT, endpoint)
    }
}

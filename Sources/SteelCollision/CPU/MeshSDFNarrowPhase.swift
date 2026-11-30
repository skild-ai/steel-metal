import simd
import SteelCore

/// The CPU reference of `MeshContacts.metal` (Newton's mesh collision): a mesh and a
/// plane collide through the mesh vertices, a mesh and a convex shape per nearby triangle
/// (see the hand-off below), two meshes through each feature edge's deepest point in the
/// other's distance field. The candidates are reduced by Newton's contact slots.
extension CPUNarrowPhase {
    private struct MeshCandidate {
        var pointA: F3, pointB: F3, normal: F3, gap: Float, id: Int
    }

    /// contact_reduction.py: twenty icosahedron bins with six spatial extremes and
    /// the deepest contact each, and a hundred voxel cells of the reference mesh.
    private struct MeshReduction {
        static let normals: [F3] = [
            F3(0.801030710, 0.296408060, -0.520088510), F3(0.296408080, 0.801030700, -0.520088510),
            F3(-0.296408060, 0.520088510, -0.801030710), F3(-0.158165950, -0.158165960, -0.974662540),
            F3(0.520088510, -0.296408080, -0.801030700), F3(0.801030700, -0.520088510, 0.296408080),
            F3(0.520088510, -0.801030710, -0.296408060), F3(0.577350270, 0.577350270, 0.577350270),
            F3(0.974662540, 0.158165950, 0.158165960), F3(-0.520088510, 0.801030710, 0.296408060),
            F3(0.158165960, 0.974662540, 0.158165950), F3(-0.974662540, -0.158165950, -0.158165960),
            F3(-0.801030700, 0.520088510, -0.296408080), F3(-0.158165960, -0.974662540, -0.158165950),
            F3(-0.577350270, -0.577350270, -0.577350270), F3(0.158165950, 0.158165960, 0.974662540),
            F3(-0.520088510, 0.296408080, 0.801030700), F3(-0.801030710, -0.296408060, 0.520088510),
            F3(-0.296408080, -0.801030700, 0.520088510), F3(0.296408060, -0.520088510, 0.801030710)]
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
            // Speculative candidates still apart compete below every touching one (see MeshContacts.metal).
            let pole = Self.normals[bin], seed = abs(pole.y) < 0.9 ? F3(0, 1, 0) : F3(1, 0, 0)
            let u = normalize(seed - pole * dot(seed, pole)), v = cross(pole, u)
            let offset = point - center
            let position = SIMD2<Float>(dot(offset, u), dot(offset, v))
            let extent = 4 * length(size), tier: Float = c.gap < beta ? 0 : 4 * extent
            for i in 0..<Self.directions {
                let angle = Float(i) * 2 * .pi / Float(Self.directions)
                offer(base + i, min(max(dot(position, SIMD2(cos(angle), sin(angle))), -extent), extent) - tier, c)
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
        // A torus has no exact support map and no mesh contacts.
        if !other.isInfinitePlane && other.meshSDF == nil && !other.hasConvexHull && other.shape == .torus { return }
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
                for (index, edge) in source.meshEdges.enumerated() {
                    let v0 = inverse.act(sourcePose.position + sourcePose.orientation.act(edge.v0) - targetPose.position)
                    let v1 = inverse.act(sourcePose.position + sourcePose.orientation.act(edge.v1) - targetPose.position)
                    let midpoint = sampleClamped(targetField, 0.5 * (v0 + v1)).distance
                    guard midpoint <= 0.5 * distance(v0, v1) + margin else { continue }
                    let (gap, local, endpoint) = edgeSearch(targetField, v0, v1, midpoint)
                    guard gap < margin, endpoint == 0 || edge.owned & endpoint != 0 else { continue }
                    var direction = sampleClamped(targetField, local).direction
                    let magnitude = length(direction)
                    direction = magnitude > 0 ? direction / magnitude : F3(0, 0, 1)
                    let outward = targetPose.orientation.act(direction)
                    let point = targetPose.position + targetPose.orientation.act(local)
                    let onTarget = point - gap * outward
                    reduction.offer(MeshCandidate(
                        pointA: side == 0 ? point : onTarget, pointB: side == 0 ? onTarget : point,
                        normal: side == 0 ? -outward : outward, gap: gap, id: side << 28 | index))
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

    /// HAND-OFF to the unified narrow phase, as in `MeshContacts.metal`
    /// (`meshTriangleConvexContacts`): the contacts of one world-space mesh triangle and a
    /// convex collider through the convex pair code, with the normal from the triangle
    /// to the collider. Until it is filled in, a mesh and a convex shape have no contacts.
    private static func meshTriangleConvexContacts(
        _ triangle: [F3], _ convex: CPUCollider, _ pose: (position: F3, orientation: Quat),
        margin: Float, assets: [ConvexHullAsset]
    ) -> [(onTriangle: F3, onConvex: F3, normal: F3, gap: Float)] {
        []
    }

    /// The field outside its grid: distance to the grid box plus the nearest grid value.
    private static func sampleClamped(_ field: MeshSDF, _ point: F3) -> (distance: Float, direction: F3) {
        let upper = field.origin + F3(field.dimensions &- 1) * field.voxelSize
        let clamped = simd_clamp(point, field.origin, upper)
        guard let hit = field.sample(clamped) else { return (.greatestFiniteMagnitude, F3(0, 0, 1)) }
        let outside = point - clamped, away = length(outside)
        return (hit.distance + away, away > 0 ? outside / away : hit.gradient)
    }

    /// Newton's do_edge_sdf_collision_func: five Brent queries past the midpoint, then
    /// the endpoints the bracket still contains (endpoint 1 is v0, 2 is v1).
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
        var bestT = x, best = fx, endpoint: UInt32 = 0
        if a == 0 {
            let f0 = f(0)
            if f0 < best { (bestT, best, endpoint) = (0, f0, 1) }
        }
        if b == 1 {
            let f1 = f(1)
            if f1 < best { (bestT, best, endpoint) = (1, f1, 2) }
        }
        return (best, v0 + edge * bestT, endpoint)
    }
}

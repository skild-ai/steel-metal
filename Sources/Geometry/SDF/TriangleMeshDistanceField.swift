// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Utils

/// Signed distance to a triangle mesh, negative inside.
///
/// Distance is the exact closest point over a uniform triangle grid with a
/// shell search. The sign depends on what the mesh is:
/// - a closed, consistently oriented 2-manifold uses the angle-weighted
///   pseudonormal of the closest feature (Baerentzen and Aanaes 2005),
///   which is exact and costs nothing beyond the closest point;
/// - anything else (holes, non-manifold edges, inconsistent winding, as
///   scans and vertex-clustered proxies routinely are) uses the generalised
///   winding number (Jacobson et al. 2013), which degrades gracefully.
/// A globally reversed mesh is detected from its signed volume and flipped,
/// so callers never get the padded exterior meshed by mistake.
///
/// Construction throws on input that cannot be interpreted at all:
/// non-finite vertices, triangle indices out of range, or no non-degenerate
/// triangle. Degenerate triangles are dropped and counted.
public struct TriangleMeshDistanceField: Sendable {
    public enum Error: Swift.Error, Equatable {
        case nonFiniteVertex(index: Int)
        case triangleIndexOutOfRange(triangle: Int)
        case noUsableTriangles
    }

    public enum SignMethod: Sendable, Equatable {
        /// Closed consistently oriented manifold: pseudonormal sign.
        case pseudonormal
        /// Open, non-manifold or inconsistently wound: winding-number sign.
        case windingNumber
    }

    /// What the constructor found in the input.
    public struct Topology: Sendable, Equatable {
        public var degenerateTriangles: Int
        public var boundaryEdges: Int
        public var nonManifoldEdges: Int
        public var inconsistentlyWoundEdges: Int
        /// True when the signed volume was negative and every triangle was
        /// flipped to make the surface face outward.
        public var orientationFlipped: Bool
        public var isClosedManifold: Bool {
            boundaryEdges == 0 && nonManifoldEdges == 0 && inconsistentlyWoundEdges == 0
        }
    }

    public let vertices: [F3]
    public let triangles: [SIMD3<Int32>]
    public let topology: Topology
    public let signMethod: SignMethod
    let faceNormals: [F3]
    let vertexNormals: [F3]  // angle weighted
    let edgeNormals: [UInt64: F3]  // key = min << 32 | max
    private let origin: F3
    private let cell: Float
    private let dims: SIMD3<Int>
    private let cellStart: [Int32]
    private let cellTris: [Int32]

    public init(mesh: SurfaceMesh, cellSize: Float? = nil) throws {
        try self.init(mesh: mesh, cellSize: cellSize, buildsSurfaceGrid: true)
    }

    // MeshSDF queries the same oriented triangles through its cooking BVH.
    init(mesh: SurfaceMesh, cellSize: Float? = nil, buildsSurfaceGrid: Bool, discardedDegenerateTriangles: Int = 0) throws {
        for (i, v) in mesh.vertices.enumerated()
        where !(v.x.isFinite && v.y.isFinite && v.z.isFinite) {
            throw Error.nonFiniteVertex(index: i)
        }
        let count = mesh.vertices.count
        var tris: [SIMD3<Int32>] = []
        tris.reserveCapacity(mesh.triangles.count)
        var degenerate = discardedDegenerateTriangles
        for (t, tri) in mesh.triangles.enumerated() {
            guard tri.0 >= 0, tri.0 < count, tri.1 >= 0, tri.1 < count,
                tri.2 >= 0, tri.2 < count
            else {
                throw Error.triangleIndexOutOfRange(triangle: t)
            }
            let a = mesh.vertices[tri.0], b = mesh.vertices[tri.1], c = mesh.vertices[tri.2]
            if Self.isDegenerate(a, b, c) {
                degenerate += 1
                continue
            }
            tris.append(SIMD3<Int32>(Int32(tri.0), Int32(tri.1), Int32(tri.2)))
        }
        guard !tris.isEmpty else { throw Error.noUsableTriangles }

        // Global orientation from the divergence theorem: a closed outward
        // surface has positive signed volume. Open meshes still get a
        // meaningful sign when most of the surface is present.
        var signedVolume: Double = 0
        for tri in tris {
            let a = mesh.vertices[Int(tri.x)], b = mesh.vertices[Int(tri.y)], c = mesh.vertices[Int(tri.z)]
            signedVolume += Double(simd_dot(a, simd_cross(b, c))) / 6
        }
        let flipped = signedVolume < 0
        if flipped { tris = tris.map { SIMD3($0.x, $0.z, $0.y) } }

        // Edge census: manifoldness and winding consistency.
        func key(_ a: Int32, _ b: Int32) -> UInt64 {
            UInt64(min(a, b)) << 32 | UInt64(max(a, b))
        }
        var edgeUse: [UInt64: (count: Int, forward: Int)] = [:]
        edgeUse.reserveCapacity(tris.count * 3)
        for tri in tris {
            for (a, b) in [(tri.x, tri.y), (tri.y, tri.z), (tri.z, tri.x)] {
                var e = edgeUse[key(a, b)] ?? (0, 0)
                e.count += 1
                if a < b { e.forward += 1 }
                edgeUse[key(a, b)] = e
            }
        }
        var boundary = 0, nonManifold = 0, inconsistent = 0
        for e in edgeUse.values {
            if e.count == 1 {
                boundary += 1
            } else if e.count > 2 {
                nonManifold += 1
            } else if e.forward != 1 {
                inconsistent += 1
            }  // both faces traverse it the same way
        }
        let topology = Topology(
            degenerateTriangles: degenerate, boundaryEdges: boundary,
            nonManifoldEdges: nonManifold,
            inconsistentlyWoundEdges: inconsistent,
            orientationFlipped: flipped)

        vertices = mesh.vertices
        triangles = tris
        self.topology = topology
        signMethod = topology.isClosedManifold ? .pseudonormal : .windingNumber

        var fn = [F3](repeating: .zero, count: tris.count)
        var vn = [F3](repeating: .zero, count: count)
        var en: [UInt64: F3] = [:]
        var edgeSum: Float = 0
        for (t, tri) in tris.enumerated() {
            let a = vertices[Int(tri.x)], b = vertices[Int(tri.y)], c = vertices[Int(tri.z)]
            let unit = simd_normalize(simd_cross(b - a, c - a))
            fn[t] = unit
            let corners = [(tri.x, a, b, c), (tri.y, b, c, a), (tri.z, c, a, b)]
            for (v, p, q, r) in corners {
                let u = simd_normalize(q - p), w = simd_normalize(r - p)
                let angle = acos(max(-1, min(1, simd_dot(u, w))))
                vn[Int(v)] += unit * angle
            }
            en[key(tri.x, tri.y), default: .zero] += unit
            en[key(tri.y, tri.z), default: .zero] += unit
            en[key(tri.z, tri.x), default: .zero] += unit
            if buildsSurfaceGrid {
                edgeSum += simd_length(b - a) + simd_length(c - b) + simd_length(a - c)
            }
        }
        faceNormals = fn
        vertexNormals = vn
        edgeNormals = en

        guard buildsSurfaceGrid else {
            origin = .zero
            cell = 1
            dims = .zero
            cellStart = []
            cellTris = []
            return
        }
        let (lo, hi) = mesh.bounds()
        let meanEdge = edgeSum / Float(tris.count * 3)
        cell = max(cellSize ?? meanEdge * 2, 1e-5)
        origin = lo - F3(repeating: cell)
        let span = hi - lo + F3(repeating: 2 * cell)
        dims = SIMD3<Int>(
            max(1, Int(ceil(span.x / cell))),
            max(1, Int(ceil(span.y / cell))),
            max(1, Int(ceil(span.z / cell))))
        let cellCount = dims.x * dims.y * dims.z
        var counts = [Int32](repeating: 0, count: cellCount + 1)
        var entries: [(Int, Int32)] = []
        entries.reserveCapacity(tris.count * 2)
        for (t, tri) in tris.enumerated() {
            let a = vertices[Int(tri.x)], b = vertices[Int(tri.y)], c = vertices[Int(tri.z)]
            let tlo = simd_min(simd_min(a, b), c), thi = simd_max(simd_max(a, b), c)
            let c0 = Self.coord(tlo, origin, cell, dims), c1 = Self.coord(thi, origin, cell, dims)
            for i in c0.x...c1.x {
                for j in c0.y...c1.y {
                    for k in c0.z...c1.z {
                        let idx = (i * dims.y + j) * dims.z + k
                        counts[idx + 1] += 1
                        entries.append((idx, Int32(t)))
                    }
                }
            }
        }
        for i in 0..<cellCount { counts[i + 1] += counts[i] }
        var cursor = counts
        var packed = [Int32](repeating: 0, count: entries.count)
        for (idx, t) in entries {
            packed[Int(cursor[idx])] = t
            cursor[idx] += 1
        }
        cellStart = counts
        cellTris = packed
    }

    static func isDegenerate(_ a: F3, _ b: F3, _ c: F3) -> Bool {
        simd_length_squared(simd_cross(b - a, c - a)) <= 1e-24
    }

    private static func coord(
        _ p: F3, _ origin: F3, _ cell: Float,
        _ dims: SIMD3<Int>
    ) -> SIMD3<Int> {
        let q = (p - origin) / cell
        return SIMD3<Int>(
            min(dims.x - 1, max(0, Int(floor(q.x)))),
            min(dims.y - 1, max(0, Int(floor(q.y)))),
            min(dims.z - 1, max(0, Int(floor(q.z)))))
    }

    /// Closest point on triangle abc to p; feature 0-2 vertex, 3-5 edge
    /// (ab, bc, ca), 6 face.
    fileprivate static func closest(
        _ p: F3, _ a: F3, _ b: F3, _ c: F3
    )
        -> (point: F3, feature: Int)
    {
        let ab = b - a, ac = c - a, ap = p - a
        let d1 = simd_dot(ab, ap), d2 = simd_dot(ac, ap)
        if d1 <= 0 && d2 <= 0 { return (a, 0) }
        let bp = p - b
        let d3 = simd_dot(ab, bp), d4 = simd_dot(ac, bp)
        if d3 >= 0 && d4 <= d3 { return (b, 1) }
        let vc = d1 * d4 - d3 * d2
        if vc <= 0 && d1 >= 0 && d3 <= 0 { return (a + ab * (d1 / (d1 - d3)), 3) }
        let cp = p - c
        let d5 = simd_dot(ab, cp), d6 = simd_dot(ac, cp)
        if d6 >= 0 && d5 <= d6 { return (c, 2) }
        let vb = d5 * d2 - d1 * d6
        if vb <= 0 && d2 >= 0 && d6 <= 0 { return (a + ac * (d2 / (d2 - d6)), 5) }
        let va = d3 * d6 - d5 * d4
        if va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            return (b + (c - b) * w, 4)
        }
        let denom = 1 / (va + vb + vc)
        return (a + ab * (vb * denom) + ac * (vc * denom), 6)
    }

    /// Unsigned distance and the closest feature.
    private func closestFeature(_ p: F3) -> (distance: Float, tri: Int, point: F3, feature: Int) {
        var best = Float.infinity
        var bestTri = -1
        var bestPoint = F3.zero
        var bestFeature = 6
        let center = Self.coord(p, origin, cell, dims)
        let maxRing = max(dims.x, max(dims.y, dims.z))
        var ring = 0
        while ring <= maxRing {
            if ring > 0 && best.isFinite && best <= Float(ring - 1) * cell { break }
            for i in (center.x - ring)...(center.x + ring) {
                guard i >= 0, i < dims.x else { continue }
                for j in (center.y - ring)...(center.y + ring) {
                    guard j >= 0, j < dims.y else { continue }
                    let onSide = abs(i - center.x) == ring || abs(j - center.y) == ring
                    let ks: [Int] =
                        onSide
                        ? Array((center.z - ring)...(center.z + ring))
                        : (ring == 0 ? [center.z] : [center.z - ring, center.z + ring])
                    for k in ks {
                        guard k >= 0, k < dims.z else { continue }
                        let idx = (i * dims.y + j) * dims.z + k
                        for e in Int(cellStart[idx])..<Int(cellStart[idx + 1]) {
                            let t = Int(cellTris[e])
                            let tri = triangles[t]
                            let (q, feature) = Self.closest(
                                p, vertices[Int(tri.x)], vertices[Int(tri.y)], vertices[Int(tri.z)])
                            let d = simd_length(q - p)
                            if d < best {
                                best = d
                                bestTri = t
                                bestPoint = q
                                bestFeature = feature
                            }
                        }
                    }
                }
            }
            ring += 1
        }
        return (best, bestTri, bestPoint, bestFeature)
    }

    /// Generalised winding number of the surface around p (1 deep inside a
    /// closed surface, 0 outside, fractional near holes).
    public func windingNumber(_ p: F3) -> Float {
        var total: Double = 0
        for tri in triangles {
            let a = vertices[Int(tri.x)] - p, b = vertices[Int(tri.y)] - p, c = vertices[Int(tri.z)] - p
            let la = simd_length(a), lb = simd_length(b), lc = simd_length(c)
            let num = simd_dot(a, simd_cross(b, c))
            let den = la * lb * lc + simd_dot(a, b) * lc + simd_dot(b, c) * la + simd_dot(c, a) * lb
            total += Double(atan2(num, den))
        }
        return Float(total / (2 * .pi))
    }

    /// Signed distance: negative inside.
    public func signedDistance(_ p: F3) -> Float {
        if cellStart.isEmpty { return TriangleMeshCookingQueries(self).distance(p) }
        return signedDistance(p, feature: closestFeature(p), winding: nil)
    }

    fileprivate func signedDistance(
        _ p: F3, feature hit: (distance: Float, tri: Int, point: F3, feature: Int),
        winding: Float?
    ) -> Float {
        let (distance, t, point, feature) = hit
        guard t >= 0 else { return .infinity }
        let inside: Bool
        switch signMethod {
        case .windingNumber:
            inside = (winding ?? windingNumber(p)) > 0.5
        case .pseudonormal:
            let tri = triangles[t]
            let normal: F3
            switch feature {
            case 0: normal = vertexNormals[Int(tri.x)]
            case 1: normal = vertexNormals[Int(tri.y)]
            case 2: normal = vertexNormals[Int(tri.z)]
            case 3: normal = edgeNormals[UInt64(min(tri.x, tri.y)) << 32 | UInt64(max(tri.x, tri.y))] ?? faceNormals[t]
            case 4: normal = edgeNormals[UInt64(min(tri.y, tri.z)) << 32 | UInt64(max(tri.y, tri.z))] ?? faceNormals[t]
            case 5: normal = edgeNormals[UInt64(min(tri.z, tri.x)) << 32 | UInt64(max(tri.z, tri.x))] ?? faceNormals[t]
            default: normal = faceNormals[t]
            }
            inside = simd_dot(p - point, normal) < 0
        }
        return inside ? -distance : distance
    }
}

/// BVH for repeated queries during grid cooking. Near the surface it evaluates
/// winding contributions explicitly. Distant nodes use their aggregate area
/// vector, with exact winding as a fallback near the inside/outside threshold.
struct TriangleMeshCookingQueries: Sendable {
    private struct Node: Sendable {
        let lower, upper, centroid, areaVector: F3
        let radius: Float
        let left, right: Int
        let triangles: [Int]
    }

    private let field: TriangleMeshDistanceField
    private let nodes: [Node]
    private let root: Int

    init(_ field: TriangleMeshDistanceField) {
        self.field = field
        let geometry = field.triangles.map { tri in
            let a = field.vertices[Int(tri.x)], b = field.vertices[Int(tri.y)], c = field.vertices[Int(tri.z)]
            return (lower: simd_min(a, simd_min(b, c)), upper: simd_max(a, simd_max(b, c)),
                centroid: (a + b + c) / 3, area: 0.5 * simd_cross(b - a, c - a))
        }
        var nodes: [Node] = []
        func build(_ indices: [Int]) -> Int {
            var lower = F3(repeating: .infinity), upper = F3(repeating: -.infinity)
            var areaVector = F3.zero, firstMoment = F3.zero, area: Float = 0
            for index in indices {
                let t = geometry[index]
                lower = simd_min(lower, t.lower)
                upper = simd_max(upper, t.upper)
                let weight = simd_length(t.area)
                area += weight
                firstMoment += weight * t.centroid
                areaVector += t.area
            }
            let centroid = firstMoment / area
            let radius = simd_length(simd_max(simd_abs(upper - centroid), simd_abs(lower - centroid)))
            let left: Int, right: Int
            if indices.count <= 8 {
                left = -1; right = -1
            } else {
                let size = upper - lower
                let axis = size.x >= size.y && size.x >= size.z ? 0 : size.y >= size.z ? 1 : 2
                let sorted = indices.sorted { (geometry[$0].centroid[axis], $0) < (geometry[$1].centroid[axis], $1) }
                let middle = sorted.count / 2
                left = build(Array(sorted[..<middle]))
                right = build(Array(sorted[middle...]))
            }
            nodes.append(Node(lower: lower, upper: upper, centroid: centroid,
                areaVector: areaVector, radius: radius, left: left, right: right,
                triangles: left < 0 ? indices : []))
            return nodes.count - 1
        }
        root = build(Array(geometry.indices))
        self.nodes = nodes
    }

    /// Leaves are appended in spatial order by the depth-first cooker.
    /// Retain that order for traversals of the original surface after cooking.
    var spatialTriangleOrder: [UInt32] {
        var order: [UInt32] = []
        order.reserveCapacity(field.triangles.count)
        for node in nodes {
            order.append(contentsOf: node.triangles.lazy.map(UInt32.init))
        }
        return order
    }

    /// The hierarchy as flat arrays for the GPU cook (MeshSDFGPUCook): per node its bounds,
    /// children (-1 for a leaf), centroid, radius, area vector and leaf triangle range.
    struct FlatNodes {
        var lower: [F3] = [], upper: [F3] = [], centroid: [F3] = [], areaVector: [F3] = []
        var radius: [Float] = [], left: [Int32] = [], right: [Int32] = []
        var leafStart: [UInt32] = [], leafCount: [UInt32] = [], leafTriangles: [UInt32] = []
        var root: Int32 = 0
    }

    var flatNodes: FlatNodes {
        var flat = FlatNodes()
        flat.root = Int32(root)
        for node in nodes {
            flat.lower.append(node.lower)
            flat.upper.append(node.upper)
            flat.centroid.append(node.centroid)
            flat.areaVector.append(node.areaVector)
            flat.radius.append(node.radius)
            flat.left.append(Int32(node.left))
            flat.right.append(Int32(node.right))
            flat.leafStart.append(UInt32(flat.leafTriangles.count))
            flat.leafCount.append(UInt32(node.triangles.count))
            flat.leafTriangles.append(contentsOf: node.triangles.lazy.map(UInt32.init))
        }
        return flat
    }

    private struct Closest {
        var squaredDistance: Float = .infinity
        var triangle = -1
        var point = F3.zero
        var feature = 0
    }

    private func boundsDistance(_ i: Int, _ p: F3) -> Float {
        let node = nodes[i]
        return simd_length_squared(simd_max(.zero, simd_max(node.lower - p, p - node.upper)))
    }

    private func find(_ i: Int, _ p: F3, _ best: inout Closest) {
        let node = nodes[i]
        if node.left < 0 {
            for index in node.triangles {
                let t = field.triangles[index]
                let hit = TriangleMeshDistanceField.closest(p,
                    field.vertices[Int(t.x)], field.vertices[Int(t.y)], field.vertices[Int(t.z)])
                let distance = simd_length_squared(hit.point - p)
                if distance < best.squaredDistance || (distance == best.squaredDistance && index < best.triangle) {
                    best = Closest(squaredDistance: distance, triangle: index, point: hit.point, feature: hit.feature)
                }
            }
        } else {
            let a = boundsDistance(node.left, p), b = boundsDistance(node.right, p)
            if a <= b {
                if a <= best.squaredDistance { find(node.left, p, &best) }
                if b <= best.squaredDistance { find(node.right, p, &best) }
            } else {
                if b <= best.squaredDistance { find(node.right, p, &best) }
                if a <= best.squaredDistance { find(node.left, p, &best) }
            }
        }
    }

    private func winding(_ i: Int, _ p: F3) -> Float {
        let node = nodes[i], delta = node.centroid - p
        let r2 = simd_length_squared(delta)
        if r2 > 16 * node.radius * node.radius {
            return simd_dot(node.areaVector, delta) / (4 * .pi * r2 * sqrt(r2))
        }
        if node.left >= 0 { return winding(node.left, p) + winding(node.right, p) }
        var total: Float = 0
        for index in node.triangles {
            let t = field.triangles[index]
            let a = field.vertices[Int(t.x)] - p
            let b = field.vertices[Int(t.y)] - p
            let c = field.vertices[Int(t.z)] - p
            let la = simd_length(a), lb = simd_length(b), lc = simd_length(c)
            total += atan2(simd_dot(a, simd_cross(b, c)),
                la * lb * lc + simd_dot(a, b) * lc + simd_dot(b, c) * la + simd_dot(c, a) * lb)
        }
        return total / (2 * .pi)
    }

    func distance(_ p: F3) -> Float {
        var closest = Closest()
        find(root, p, &closest)
        var approximateWinding: Float?
        if field.signMethod == .windingNumber {
            let w = winding(root, p)
            if abs(w - 0.5) > 0.08 { approximateWinding = w }
        }
        return field.signedDistance(p, feature: (sqrt(closest.squaredDistance),
            closest.triangle, closest.point, closest.feature), winding: approximateWinding)
    }

    /// True if any triangle's AABB lies within Euclidean distance `band` of `[boxLower, boxUpper]`.
    /// Conservative (never misses a triangle within `band` of the box) and early-exits on the first hit.
    func hasTriangleWithin(_ band: Float, of boxLower: F3, _ boxUpper: F3) -> Bool {
        let bandSquared = band * band
        func boxDistanceSquared(_ aLo: F3, _ aHi: F3, _ bLo: F3, _ bHi: F3) -> Float {
            let gap = simd_max(.zero, simd_max(aLo - bHi, bLo - aHi))
            return simd_length_squared(gap)
        }
        func visit(_ i: Int) -> Bool {
            let node = nodes[i]
            if boxDistanceSquared(node.lower, node.upper, boxLower, boxUpper) > bandSquared {
                return false
            }
            if node.left < 0 {
                for index in node.triangles {
                    let t = field.triangles[index]
                    let a = field.vertices[Int(t.x)], b = field.vertices[Int(t.y)], c = field.vertices[Int(t.z)]
                    let tLo = simd_min(a, simd_min(b, c)), tHi = simd_max(a, simd_max(b, c))
                    if boxDistanceSquared(tLo, tHi, boxLower, boxUpper) <= bandSquared {
                        return true
                    }
                }
                return false
            }
            return visit(node.left) || visit(node.right)
        }
        return visit(root)
    }
}

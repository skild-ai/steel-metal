// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

/// Why a point set has no convex hull.
public enum ConvexHullError: Error, Equatable, Sendable, CustomStringConvertible {
    /// Fewer than four points, or a non-finite coordinate.
    case invalidInput(String)
    /// The points lie on a plane, a line or a single point (within the tolerance), so they enclose no
    /// volume.
    case degenerate(String)

    public var description: String {
        switch self {
        case .invalidInput(let why): return "no convex hull: \(why)"
        case .degenerate(let why): return "no convex hull: the points are \(why)"
        }
    }
}

/// Convex hulls of point sets (`ConvexHull`: vertices, outward
/// face planes, counter-clockwise face polygons with coplanar triangles merged).
///
/// The algorithm is Quickhull (Barber, Dobkin and Huhdanpaa 1996): an initial tetrahedron from
/// extreme points, then repeatedly the farthest point outside a face is added, the faces it sees are
/// removed and the horizon is joined to it. Arithmetic is in Double. Points within
/// `tolerance` of the current hull count as inside, so near-coplanar noise (float meshes) does not
/// create slivers; coplanar triangles whose normals agree to `1e-6` (cosine) are merged into one
/// polygon.
public enum ConvexHullBuilder {
    /// The hull of `points`. Throws `ConvexHullError` for fewer than four points, non-finite
    /// coordinates, or points that span no volume.
    ///
    /// - Parameter tolerance: distance below which a point counts as on the hull; default
    ///   `1e-7` times the bounding box diagonal (float data rounding).
    public static func hull(of points: [SIMD3<Float>], tolerance: Double? = nil) throws -> ConvexHull {
        try hull(of: points.map { SIMD3<Double>($0) }, tolerance: tolerance)
    }

    /// The hull of `points` (Double precision input).
    public static func hull(of points: [SIMD3<Double>], tolerance: Double? = nil) throws -> ConvexHull {
        guard points.count >= 4 else {
            throw ConvexHullError.invalidInput("\(points.count) points; a hull needs at least four")
        }
        guard points.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
            throw ConvexHullError.invalidInput("a point has a non-finite coordinate")
        }
        var builder = Quickhull(points: points, tolerance: tolerance)
        try builder.run()
        return builder.polygonHull()
    }

    /// A hull of at most `maxVertices` vertices that approximates `hull` from inside: the support
    /// points of `hull` along evenly spread directions (plus the six axis extremes), hulled again.
    /// Returns the hull unchanged when it is small enough.
    ///
    /// `deviation` is the largest distance by which a vertex of the original hull lies outside the
    /// reduced one (0 when nothing was removed).
    public static func reduced(
        _ hull: ConvexHull, maxVertices: Int
    ) throws
        -> (hull: ConvexHull, deviation: Double)
    {
        precondition(maxVertices >= 8, "a reduced hull keeps at least 8 vertices")
        guard hull.vertices.count > maxVertices else { return (hull, 0) }
        let points = hull.vertices.map { SIMD3<Double>($0) }
        // The most directions whose distinct support points still fit the budget (binary search;
        // the count of distinct supports grows with the number of directions).
        var best = supportPoints(points, directionCount: 1)
        var lo = 1, hi = 8 * maxVertices
        while lo <= hi {
            let mid = (lo + hi) / 2
            let chosen = supportPoints(points, directionCount: mid)
            if chosen.count <= maxVertices {
                if chosen.count > best.count { best = chosen }
                lo = mid + 1
            } else {
                hi = mid - 1
            }
        }
        if best.count < 4 { best = supportPoints(points, directionCount: 4) }
        let reduced = try Self.hull(of: best.map { points[$0] })
        var deviation = 0.0
        for p in points {
            for plane in reduced.facePlanes {
                let n = SIMD3<Double>(Double(plane.x), Double(plane.y), Double(plane.z))
                deviation = max(deviation, simd_dot(n, p) - Double(plane.w))
            }
        }
        return (reduced, deviation)
    }

    /// Indices of the points extreme along `directionCount` directions spread over the sphere
    /// (a Fibonacci lattice) and the six axis directions, in first-found order without repeats.
    static func supportPoints(_ points: [SIMD3<Double>], directionCount: Int) -> [Int] {
        var directions: [SIMD3<Double>] = [
            SIMD3(1, 0, 0), SIMD3(-1, 0, 0), SIMD3(0, 1, 0),
            SIMD3(0, -1, 0), SIMD3(0, 0, 1), SIMD3(0, 0, -1),
        ]
        let golden = Double.pi * (3 - 5.0.squareRoot())
        for i in 0..<directionCount {
            let z = 1 - 2 * (Double(i) + 0.5) / Double(directionCount)
            let r = (1 - z * z).squareRoot()
            let a = golden * Double(i)
            directions.append(SIMD3(r * cos(a), r * sin(a), z))
        }
        var seen = Set<Int>()
        var out: [Int] = []
        for d in directions {
            var best = 0
            var bestValue = -Double.infinity
            for (i, p) in points.enumerated() {
                let v = simd_dot(p, d)
                if v > bestValue {
                    bestValue = v
                    best = i
                }
            }
            if seen.insert(best).inserted { out.append(best) }
        }
        return out
    }
}

/// The incremental Quickhull state: triangles with conflict lists and a directed-edge map.
private struct Quickhull {
    struct Face {
        var a: Int, b: Int, c: Int
        var normal: SIMD3<Double>
        var offset: Double
        var outside: [Int] = []
        var alive = true

        func distance(_ p: SIMD3<Double>) -> Double { simd_dot(normal, p) - offset }
        var edges: [(Int, Int)] { [(a, b), (b, c), (c, a)] }
    }

    struct Edge: Hashable { let from: Int, to: Int }

    let points: [SIMD3<Double>]
    let tolerance: Double
    var faces: [Face] = []
    /// Directed edge -> the live face that has it (counter-clockwise from outside).
    var faceOfEdge: [Edge: Int] = [:]

    init(points: [SIMD3<Double>], tolerance: Double?) {
        self.points = points
        var lo = points[0], hi = points[0]
        for p in points {
            lo = simd_min(lo, p)
            hi = simd_max(hi, p)
        }
        let scale = max(simd_length(hi - lo), 1e-300)
        self.tolerance = tolerance ?? 1e-7 * scale
    }

    mutating func makeFace(_ a: Int, _ b: Int, _ c: Int) -> Int {
        let pa = points[a], pb = points[b], pc = points[c]
        let n = simd_normalize(simd_cross(pb - pa, pc - pa))
        faces.append(Face(a: a, b: b, c: c, normal: n, offset: simd_dot(n, pa)))
        let index = faces.count - 1
        for (u, v) in faces[index].edges { faceOfEdge[Edge(from: u, to: v)] = index }
        return index
    }

    mutating func run() throws {
        let (i0, i1, i2, i3) = try initialTetrahedron()
        // Orient the tetrahedron outward: i3 must be below face (i0, i1, i2).
        let n = simd_cross(points[i1] - points[i0], points[i2] - points[i0])
        let below = simd_dot(n, points[i3] - points[i0]) < 0
        let (a, b, c) = below ? (i0, i1, i2) : (i0, i2, i1)
        let initial = [makeFace(a, b, c), makeFace(a, i3, b), makeFace(b, i3, c), makeFace(c, i3, a)]
        let used: Set<Int> = [i0, i1, i2, i3]
        assign(Array((0..<points.count).filter { !used.contains($0) }), to: initial)

        while let f = faces.indices.first(where: { faces[$0].alive && !faces[$0].outside.isEmpty }) {
            guard let eye = faces[f].outside.max(by: { faces[f].distance(points[$0]) < faces[f].distance(points[$1]) })
            else { break }
            addPoint(eye, seenFrom: f)
        }
    }

    /// Distributes points to the first face they lie outside of (beyond the tolerance); the rest are
    /// inside the hull and dropped.
    mutating func assign(_ candidates: [Int], to targets: [Int]) {
        for p in candidates {
            var best = -1
            var bestDistance = tolerance
            for f in targets where faces[f].alive {
                let d = faces[f].distance(points[p])
                if d > bestDistance {
                    bestDistance = d
                    best = f
                }
            }
            if best >= 0 { faces[best].outside.append(p) }
        }
    }

    mutating func addPoint(_ eye: Int, seenFrom start: Int) {
        let p = points[eye]
        // Every face that sees the eye, by flood fill from the starting face over shared edges.
        var visible: Set<Int> = [start]
        var stack = [start]
        while let f = stack.popLast() {
            for (u, v) in faces[f].edges {
                guard let g = faceOfEdge[Edge(from: v, to: u)], !visible.contains(g) else { continue }
                if faces[g].distance(p) > tolerance {
                    visible.insert(g)
                    stack.append(g)
                }
            }
        }
        // Horizon: edges of visible faces whose twin belongs to a face that does not see the eye.
        var horizon: [Edge] = []
        var orphans: [Int] = []
        for f in visible {
            for (u, v) in faces[f].edges {
                if let g = faceOfEdge[Edge(from: v, to: u)], !visible.contains(g) {
                    horizon.append(Edge(from: u, to: v))
                }
            }
            orphans += faces[f].outside.filter { $0 != eye }
        }
        for f in visible {
            faces[f].alive = false
            faces[f].outside = []
            for (u, v) in faces[f].edges where faceOfEdge[Edge(from: u, to: v)] == f {
                faceOfEdge[Edge(from: u, to: v)] = nil
            }
        }
        let created = horizon.map { makeFace($0.from, $0.to, eye) }
        assign(orphans, to: created)
    }

    func initialTetrahedron() throws -> (Int, Int, Int, Int) {
        // Two points farthest apart among the axis extremes.
        var extremes: [Int] = []
        for axis in 0..<3 {
            var lo = 0, hi = 0
            for (i, p) in points.enumerated() {
                if p[axis] < points[lo][axis] { lo = i }
                if p[axis] > points[hi][axis] { hi = i }
            }
            extremes += [lo, hi]
        }
        var i0 = extremes[0], i1 = extremes[1], best = -1.0
        for a in extremes {
            for b in extremes {
                let d = simd_length_squared(points[a] - points[b])
                if d > best {
                    best = d
                    i0 = a
                    i1 = b
                }
            }
        }
        guard best.squareRoot() > tolerance else { throw ConvexHullError.degenerate("all at one point") }
        let axis = simd_normalize(points[i1] - points[i0])
        var i2 = -1, far = tolerance
        for (i, p) in points.enumerated() {
            let r = p - points[i0]
            let d = simd_length(r - simd_dot(r, axis) * axis)
            if d > far {
                far = d
                i2 = i
            }
        }
        guard i2 >= 0 else { throw ConvexHullError.degenerate("collinear") }
        let normal = simd_normalize(simd_cross(points[i1] - points[i0], points[i2] - points[i0]))
        var i3 = -1
        far = tolerance
        for (i, p) in points.enumerated() {
            let d = abs(simd_dot(normal, p - points[i0]))
            if d > far {
                far = d
                i3 = i
            }
        }
        guard i3 >= 0 else { throw ConvexHullError.degenerate("coplanar") }
        return (i0, i1, i2, i3)
    }

    /// The live triangles merged into coplanar polygons, with vertices renumbered to those used.
    func polygonHull() -> ConvexHull {
        let live = faces.indices.filter { faces[$0].alive }
        // Union-find over triangles sharing an edge with (nearly) the same plane.
        var parent = Dictionary(uniqueKeysWithValues: live.map { ($0, $0) })
        func root(_ x: Int) -> Int {
            var x = x
            while let p = parent[x], p != x { x = p }
            return x
        }
        for f in live {
            for (u, v) in faces[f].edges {
                guard let g = faceOfEdge[Edge(from: v, to: u)], g > f else { continue }
                let coplanar =
                    simd_dot(faces[f].normal, faces[g].normal) > 1 - 1e-6
                    && abs(faces[f].distance(points[faces[g].a])) <= tolerance
                    && abs(faces[f].distance(points[faces[g].b])) <= tolerance
                    && abs(faces[f].distance(points[faces[g].c])) <= tolerance
                if coplanar { parent[root(g)] = root(f) }
            }
        }
        var groups: [Int: [Int]] = [:]
        for f in live { groups[root(f), default: []].append(f) }

        var vertexIndex: [Int: UInt32] = [:]
        var vertices: [SIMD3<Float>] = []
        var planes: [SIMD4<Float>] = []
        var faceStart: [UInt32] = [0]
        var faceVertices: [UInt32] = []
        for (_, members) in groups.sorted(by: { $0.key < $1.key }) {
            let memberSet = Set(members)
            // Boundary edges of the group, chained into one counter-clockwise loop.
            var next: [Int: Int] = [:]
            for f in members {
                for (u, v) in faces[f].edges {
                    if let g = faceOfEdge[Edge(from: v, to: u)], memberSet.contains(g) { continue }
                    next[u] = v
                }
            }
            guard let first = next.keys.min(), var current = next[first] else { continue }
            var loop = [first]
            while current != first, loop.count <= next.count {
                loop.append(current)
                guard let n = next[current] else { break }
                current = n
            }
            var normal = SIMD3<Double>.zero
            for f in members {
                let t = faces[f]
                normal += simd_cross(points[t.b] - points[t.a], points[t.c] - points[t.a])
            }
            normal = simd_normalize(normal)
            let offset = loop.reduce(0.0) { $0 + simd_dot(normal, points[$1]) } / Double(loop.count)
            for v in loop {
                let index = vertexIndex[v] ?? UInt32(vertices.count)
                if vertexIndex[v] == nil {
                    vertexIndex[v] = index
                    vertices.append(SIMD3<Float>(points[v]))
                }
                faceVertices.append(index)
            }
            faceStart.append(UInt32(faceVertices.count))
            planes.append(SIMD4<Float>(Float(normal.x), Float(normal.y), Float(normal.z), Float(offset)))
        }
        return ConvexHull(vertices: vertices, facePlanes: planes, faceStart: faceStart, faceVertices: faceVertices)
    }
}

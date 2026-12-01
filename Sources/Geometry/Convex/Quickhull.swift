// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Utils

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

/// The incremental Quickhull state: triangles with conflict lists and a directed-edge map.
package struct Quickhull {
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

    package init(points: [SIMD3<Double>], tolerance: Double?) {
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

    package mutating func run() throws {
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

    package var vertexIndices: Set<Int> {
        var result: Set<Int> = []
        for f in faces where f.alive {
            result.insert(f.a)
            result.insert(f.b)
            result.insert(f.c)
        }
        return result
    }

    /// The live triangles merged into coplanar polygons, with vertices renumbered to those used.
    package func polygons() -> (vertices: [SIMD3<Float>], planes: [SIMD4<Float>], starts: [UInt32], indices: [UInt32]) {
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
        return (vertices, planes, faceStart, faceVertices)
    }
}

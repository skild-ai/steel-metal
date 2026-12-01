// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

/// Newton's mesh-mesh contact edges (`Mesh._build_collision_edges` with its `build_sdf` defaults:
/// a 0.1 degree dihedral filter and the fully concave edge filter, no box absorption), computed on
/// the same triangles in the same order so the edge list, each edge's orientation and the endpoint
/// owners agree with Newton's.
///
/// Port of `newton/_src/geometry/types.py` (`_canonical_vertex_ids`, `_build_edge_slot_topology`,
/// `_filter_edges_by_dihedral_angle`) and `edge_concave_filter.py` (`filter_fully_concave_edges`).
package enum NewtonCollisionEdges {
    package static let defaultLowerAngle = 0.1 * Double.pi / 180
    private static let minval = 1.0e-15

    /// Edges as vertex index pairs into `vertices`, in Newton's first-slot order, with the
    /// canonical (geometric) vertex id of every vertex.
    package static func edges(
        vertices: [SIMD3<Double>], triangles: [SIMD3<UInt32>],
        lowerAngle: Double = defaultLowerAngle, concaveFilter: Bool = true
    ) -> (edges: [SIMD2<UInt32>], canonical: [Int]) {
        let canonical = canonicalIDs(vertices)
        guard !triangles.isEmpty, !vertices.isEmpty else { return ([], canonical) }
        let topology = Topology(vertices: vertices, triangles: triangles, canonical: canonical)
        var kept = topology.dihedralFilter(lowerAngle: lowerAngle)
        if concaveFilter, !kept.isEmpty {
            kept = topology.concaveFilter(kept)
        }
        return (kept, canonical)
    }

    /// Positions quantized to 1e-7 m; coincident buckets share an id.
    static func canonicalIDs(_ vertices: [SIMD3<Double>]) -> [Int] {
        var ids = [SIMD3<Int64>: Int]()
        return vertices.map { v in
            let key = SIMD3<Int64>(Int64((v.x * 1e7).rounded(.toNearestOrEven)), Int64((v.y * 1e7).rounded(.toNearestOrEven)),
                                   Int64((v.z * 1e7).rounded(.toNearestOrEven)))
            if let id = ids[key] { return id }
            ids[key] = ids.count
            return ids.count - 1
        }
    }

    private static func key(_ a: Int, _ b: Int) -> Int64 { Int64(min(a, b)) << 32 | Int64(max(a, b)) }

    struct Topology {
        let vertices: [SIMD3<Double>]
        let triangles: [SIMD3<UInt32>]
        let canonical: [Int]
        /// One slot per (triangle, edge) in Newton's order (0,1), (1,2), (0,2): the oriented source edge.
        let slotEdges: [SIMD2<UInt32>]
        /// Slots of every canonical edge in ascending slot order.
        let groups: [Int64: [Int]]
        let faceNormals: [SIMD3<Double>]
        let faceNorms: [Double]

        init(vertices: [SIMD3<Double>], triangles: [SIMD3<UInt32>], canonical: [Int]) {
            self.vertices = vertices
            self.triangles = triangles
            self.canonical = canonical
            var slots: [SIMD2<UInt32>] = []
            slots.reserveCapacity(triangles.count * 3)
            var groups = [Int64: [Int]]()
            var normals: [SIMD3<Double>] = []
            var norms: [Double] = []
            for (t, tri) in triangles.enumerated() {
                for (k, pair) in [(0, 1), (1, 2), (0, 2)].enumerated() {
                    let a = tri[pair.0], b = tri[pair.1]
                    slots.append(SIMD2(a, b))
                    groups[NewtonCollisionEdges.key(canonical[Int(a)], canonical[Int(b)]), default: []].append(3 * t + k)
                }
                let v0 = vertices[Int(tri.x)], v1 = vertices[Int(tri.y)], v2 = vertices[Int(tri.z)]
                let n = simd_cross(v1 - v0, v2 - v0)
                normals.append(n)
                norms.append(simd_length(n))
            }
            slotEdges = slots
            self.groups = groups
            faceNormals = normals
            faceNorms = norms
        }

        /// `_filter_edges_by_dihedral_angle`: the first slot of every boundary or non-manifold edge, and
        /// of a two-triangle edge unless both faces are valid and meet below the threshold.
        func dihedralFilter(lowerAngle: Double) -> [SIMD2<UInt32>] {
            let cosThreshold = cos(lowerAngle)
            var keep: [Int] = []
            for slots in groups.values {
                guard slots.count == 2 else {
                    keep.append(slots[0])
                    continue
                }
                let ta = slots[0] / 3, tb = slots[1] / 3
                let valid = faceNorms[ta] > 0 && faceNorms[tb] > 0
                if !valid {
                    keep.append(slots[0])
                    continue
                }
                let cosine = min(max(simd_dot(faceNormals[ta], faceNormals[tb]) / (faceNorms[ta] * faceNorms[tb]), -1), 1)
                if cosine <= cosThreshold { keep.append(slots[0]) }
            }
            return keep.sorted().map { slotEdges[$0] }
        }

        /// `filter_fully_concave_edges`.
        func concaveFilter(_ edges: [SIMD2<UInt32>]) -> [SIMD2<UInt32>] {
            let minval = NewtonCollisionEdges.minval
            var lower = vertices[0], upper = vertices[0]
            for v in vertices {
                lower = simd_min(lower, v)
                upper = simd_max(upper, v)
            }
            let volumeOrigin = 0.5 * (lower + upper)
            var signedVolume = 0.0
            for tri in triangles {
                let v0 = vertices[Int(tri.x)] - volumeOrigin, v1 = vertices[Int(tri.y)] - volumeOrigin
                let v2 = vertices[Int(tri.z)] - volumeOrigin
                signedVolume += simd_dot(v0, simd_cross(v1, v2))
            }
            signedVolume /= 6
            let diagonal = max(simd_length(upper - lower), 1.0)
            let volumeTolerance = Double.ulpOfOne * diagonal * diagonal * diagonal * Double(max(triangles.count, 1))
            if abs(signedVolume) <= volumeTolerance { return edges }
            let orientation = signedVolume > 0 ? 1.0 : -1.0
            let planeTolerance = 1.0e-7 * diagonal

            // Positions by canonical id: the last vertex written wins, as in NumPy fancy assignment.
            let canonicalCount = (canonical.max() ?? -1) + 1
            var position = [SIMD3<Double>](repeating: .zero, count: canonicalCount)
            for (i, c) in canonical.enumerated() { position[c] = vertices[i] }
            func count(_ a: Int, _ b: Int) -> Int { groups[NewtonCollisionEdges.key(a, b)]?.count ?? 0 }

            struct Corner {
                var previous: Int, next: Int
                var valid: Bool
                var contribution: SIMD3<Double>
                var nextDelta: SIMD3<Double>
            }
            // Corners of every canonical vertex in corner order (3 * triangle + corner).
            var corners = [Int: [Corner]]()
            var cornerOrder: [Int] = []
            for (t, tri) in triangles.enumerated() {
                let c = [canonical[Int(tri.x)], canonical[Int(tri.y)], canonical[Int(tri.z)]]
                let distinct = c[0] != c[1] && c[1] != c[2] && c[2] != c[0] && faceNorms[t] > minval
                let unit = faceNorms[t] > minval ? faceNormals[t] / faceNorms[t] : .zero
                for j in 0..<3 {
                    var previous = c[(j + 2) % 3], next = c[(j + 1) % 3]
                    if orientation < 0 { swap(&previous, &next) }
                    let pd = position[previous] - position[c[j]], nd = position[next] - position[c[j]]
                    let pl = simd_length(pd), nl = simd_length(nd)
                    let valid = distinct && pl > minval && nl > minval
                    var angle = 0.0
                    if valid { angle = acos(min(max(simd_dot(pd, nd) / (pl * nl), -1), 1)) }
                    if corners[c[j]] == nil { cornerOrder.append(c[j]) }
                    corners[c[j], default: []].append(Corner(
                        previous: previous, next: next,
                        valid: valid && count(c[j], previous) == 2 && count(c[j], next) == 2,
                        contribution: angle * orientation * unit, nextDelta: nd))
                }
            }
            var fullyConcave = Set<Int>()
            for (vertex, ring) in corners {
                var topologyValid = ring.count >= 3 && ring.allSatisfy(\.valid)
                if topologyValid {
                    // Each neighbor appears once as a previous and once as a next vertex.
                    let previous = ring.map(\.previous).sorted(), next = ring.map(\.next).sorted()
                    if previous != next || Set(previous).count != previous.count { topologyValid = false }
                }
                if topologyValid {
                    // One oriented cycle through every corner.
                    var successor = [Int: Int]()
                    for corner in ring { successor[corner.previous] = corner.next }
                    let first = ring[0].previous
                    var current = first
                    var reached = Set<Int>()
                    while !reached.contains(current), let following = successor[current] {
                        reached.insert(current)
                        current = following
                    }
                    if current != first || reached.count != ring.count { topologyValid = false }
                }
                let sum = ring.reduce(SIMD3<Double>.zero) { $0 + $1.contribution }
                let length = simd_length(sum)
                guard topologyValid, length > minval else { continue }
                let normal = sum / length
                let heights = ring.map { simd_dot($0.nextDelta, normal) }
                if heights.min()! >= -planeTolerance && heights.max()! > planeTolerance { fullyConcave.insert(vertex) }
            }
            if fullyConcave.count < 2 { return edges }

            var concave = Set<Int64>()
            for (edgeKey, slots) in groups where slots.count == 2 {
                let ta = slots[0] / 3, tb = slots[1] / 3
                guard faceNorms[ta] > minval, faceNorms[tb] > minval else { continue }
                let edge = slotEdges[slots[0]]
                let ca = min(canonical[Int(edge.x)], canonical[Int(edge.y)])
                let cb = max(canonical[Int(edge.x)], canonical[Int(edge.y)])
                func opposite(_ t: Int) -> UInt32? {
                    let face = triangles[t]
                    let off = [face.x, face.y, face.z].filter { canonical[Int($0)] != ca && canonical[Int($0)] != cb }
                    return off.count == 1 ? off[0] : nil
                }
                guard let oa = opposite(ta), let ob = opposite(tb) else { continue }
                let point = vertices[Int(edge.x)]
                let normalA = orientation * faceNormals[ta] / faceNorms[ta]
                let normalB = orientation * faceNormals[tb] / faceNorms[tb]
                let sideB = simd_dot(normalA, vertices[Int(ob)] - point)
                let sideA = simd_dot(normalB, vertices[Int(oa)] - point)
                if sideA > planeTolerance && sideB > planeTolerance { concave.insert(edgeKey) }
            }
            return edges.filter { e in
                let a = canonical[Int(e.x)], b = canonical[Int(e.y)]
                return !(fullyConcave.contains(a) && fullyConcave.contains(b)
                         && concave.contains(NewtonCollisionEdges.key(a, b)))
            }
        }
    }
}

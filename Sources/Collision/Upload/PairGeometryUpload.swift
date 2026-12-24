// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Scene

/// Deduplicated read-only hull geometry tables shared across one or more collision scenes
/// (`PackedNarrowPhase.metal`).
package struct PairGeometryHullTable {
    /// Per hull: first vertex, vertex count, first face, face count.
    package var hulls: [SIMD4<UInt32>] = []
    /// Per hull: centre and half extent of its vertices' bounds.
    package var hullBounds: [SIMD4<Float>] = []
    /// Per hull: first edge and edge count.
    package var hullEdges: [SIMD2<UInt32>] = []
    package var vertices: [SIMD4<Float>] = []
    /// Per face: outward plane (n, d) with dot(n, x) <= d inside.
    package var facePlanes: [SIMD4<Float>] = []
    /// Per face: first loop entry and loop length.
    package var faces: [SIMD2<UInt32>] = []
    /// Hull-local vertex indices of the face loops.
    package var faceVertices: [UInt32] = []
    /// Per edge: vertices v0 < v1 and its two faces (hull-local), in the colored packer's order.
    package var edges: [SIMD4<UInt32>] = []
    /// Per vertex (same indexing as `vertices`): `(first neighbor, neighbor count)` in `vertAdjNeighbors`.
    package var vertAdjRanges: [SIMD2<UInt32>] = []
    /// Hull-local neighbor vertex indices for vertex-graph hill-climbing support queries.
    package var vertAdjNeighbors: [UInt32] = []

    private var boxHulls: [SIMD3<UInt32>: UInt32] = [:]
    private var cookedHullBuckets: [UInt64: [UInt32]] = [:]
    private var cookedKeys: [UInt32: (vertices: [F3], planes: [SIMD4<Float>], faceStart: [UInt32], faceVertices: [UInt32])] = [:]

    package var hasPortalHulls: Bool { hulls.contains { $0.y > 16 } }
    package var distinctHullCount: Int { hulls.count }

    package init() {}

    package mutating func ensureNonEmpty() {
        if hulls.isEmpty { _ = boxHull(F3(repeating: 0.5)) }
    }

    package func boxHalf(_ hull: UInt32) -> F3 {
        let h = hulls[Int(hull)]
        var extent = F3.zero
        for v in vertices[Int(h.x)..<Int(h.x + h.y)] { extent = simd.max(extent, abs(F3(v.x, v.y, v.z))) }
        return extent
    }

    package mutating func boxHull(_ half: F3) -> UInt32 {
        let key = SIMD3(half.x.bitPattern, half.y.bitPattern, half.z.bitPattern)
        if let hull = boxHulls[key] { return hull }
        let hull = appendBoxHull(halfExtents: half)
        boxHulls[key] = hull
        return hull
    }

    /// Deduplicates cooked hulls by exact centered vertices, face planes, and face loops.
    package mutating func internCookedHull(
        vertices source: [F3], planes: [SIMD4<Float>], faceStart: [UInt32], faceVertices loops: [UInt32]
    ) -> UInt32 {
        var h: UInt64 = 1469598103934665603
        @inline(__always) func mix(_ word: UInt32) {
            h ^= UInt64(word)
            h &*= 1099511628211
        }
        mix(UInt32(source.count))
        mix(UInt32(planes.count))
        mix(UInt32(loops.count))
        for v in source { mix(v.x.bitPattern); mix(v.y.bitPattern); mix(v.z.bitPattern) }
        for p in planes { mix(p.x.bitPattern); mix(p.y.bitPattern); mix(p.z.bitPattern); mix(p.w.bitPattern) }
        for idx in loops { mix(idx) }
        if let candidates = cookedHullBuckets[h] {
            for id in candidates {
                if let entry = cookedKeys[id],
                   entry.vertices.count == source.count,
                   entry.planes.count == planes.count,
                   entry.faceStart == faceStart,
                   entry.faceVertices == loops,
                   zip(entry.vertices, source).allSatisfy({
                       $0.x.bitPattern == $1.x.bitPattern && $0.y.bitPattern == $1.y.bitPattern && $0.z.bitPattern == $1.z.bitPattern
                   }),
                   zip(entry.planes, planes).allSatisfy({
                       $0.x.bitPattern == $1.x.bitPattern && $0.y.bitPattern == $1.y.bitPattern
                           && $0.z.bitPattern == $1.z.bitPattern && $0.w.bitPattern == $1.w.bitPattern
                   })
                {
                    return id
                }
            }
        }
        let id = UInt32(hulls.count)
        appendHull(vertices: source, planes: planes, faceStart: faceStart, faceVertices: loops)
        cookedHullBuckets[h, default: []].append(id)
        cookedKeys[id] = (source, planes, faceStart, loops)
        return id
    }

    private mutating func appendBoxHull(halfExtents h: F3) -> UInt32 {
        let corners = (0..<8).map { corner in
            F3(corner & 1 == 0 ? -h.x : h.x, corner & 2 == 0 ? -h.y : h.y, corner & 4 == 0 ? -h.z : h.z)
        }
        let faces: [(corners: [UInt32], plane: SIMD4<Float>)] = [
            ([0, 4, 6, 2], SIMD4(-1, 0, 0, h.x)), ([1, 3, 7, 5], SIMD4(1, 0, 0, h.x)),
            ([0, 1, 5, 4], SIMD4(0, -1, 0, h.y)), ([2, 6, 7, 3], SIMD4(0, 1, 0, h.y)),
            ([0, 2, 3, 1], SIMD4(0, 0, -1, h.z)), ([4, 5, 7, 6], SIMD4(0, 0, 1, h.z)),
        ]
        appendHull(
            vertices: corners, planes: faces.map(\.plane), faceStart: (0...6).map { UInt32($0 * 4) },
            faceVertices: faces.flatMap(\.corners))
        return UInt32(hulls.count - 1)
    }

    /// Appends a hull the way `ColoredScenePacker` packs one: bounds in Double, then the unique
    /// edges (v0 < v1) in face-loop order with the first and last face that has each.
    package mutating func appendHull(
        vertices source: [F3], planes: [SIMD4<Float>], faceStart: [UInt32], faceVertices loops: [UInt32]
    ) {
        let faceCount = planes.count
        var facesOfEdge: [UInt32: [UInt32]] = [:], ordered: [(UInt32, UInt32, UInt32)] = []
        for f in 0..<faceCount {
            let n = Int(faceStart[f + 1] - faceStart[f])
            for i in 0..<n {
                let a = loops[Int(faceStart[f]) + i], b = loops[Int(faceStart[f]) + (i + 1) % n]
                let key = min(a, b) * 65536 + max(a, b)
                facesOfEdge[key, default: []].append(UInt32(f))
                if a < b { ordered.append((a, b, key)) }
            }
        }
        hullEdges.append(SIMD2(UInt32(edges.count), UInt32(ordered.count)))
        edges += ordered.map { SIMD4($0.0, $0.1, facesOfEdge[$0.2]!.first!, facesOfEdge[$0.2]!.last!) }
        var neighbors = Array(repeating: [UInt32](), count: source.count)
        for e in ordered {
            neighbors[Int(e.0)].append(e.1)
            neighbors[Int(e.1)].append(e.0)
        }
        for v in 0..<source.count {
            vertAdjRanges.append(SIMD2(UInt32(vertAdjNeighbors.count), UInt32(neighbors[v].count)))
            vertAdjNeighbors.append(contentsOf: neighbors[v])
        }
        var seed: UInt32 = 0
        var hasSeed = false
        for i in 0..<source.count where !neighbors[i].isEmpty {
            if !hasSeed {
                seed = UInt32(i)
                hasSeed = true
            } else {
                let a = source[i], b = source[Int(seed)]
                if a.x > b.x || (a.x == b.x && (a.y > b.y || (a.y == b.y && a.z > b.z))) {
                    seed = UInt32(i)
                }
            }
        }
        var low = SIMD3<Double>(repeating: 1e30), high = SIMD3<Double>(repeating: -1e30)
        for v in source {
            low = simd.min(low, SIMD3<Double>(v))
            high = simd.max(high, SIMD3<Double>(v))
        }
        hullBounds += [SIMD4(F3((low + high) / 2), Float(bitPattern: seed)), SIMD4(F3((high - low) / 2), 0)]
        hulls.append(SIMD4(UInt32(vertices.count), UInt32(source.count), UInt32(facePlanes.count), UInt32(faceCount)))
        for f in 0..<faceCount {
            faces.append(SIMD2(UInt32(faceVertices.count) + faceStart[f], faceStart[f + 1] - faceStart[f]))
        }
        vertices += source.map { SIMD4($0, 0) }
        facePlanes += planes
        faceVertices += loops
    }

    /// Encode per-collider shape records and hull indices referencing this table.
    mutating func encodeColliders(
        scene: PhysicsScene, convex: ConvexGPUUpload, cookedIDMap: [UInt32]
    ) -> (shapes: [SIMD4<Float>], colliderHulls: [UInt32]) {
        var shapes: [SIMD4<Float>] = []
        shapes.reserveCapacity(scene.colliders.count * 2)
        var colliderHulls: [UInt32] = []
        colliderHulls.reserveCapacity(scene.colliders.count)
        for (index, collider) in scene.colliders.enumerated() {
            let size = collider.size, asset = convex.colliderAssetIDs[index]
            var record = (geometry: SIMD4<Float>(PairGeometryUpload.Geometry.convex, 1, 1, 1), primitive: SIMD4<Float>.zero)
            let hull: UInt32
            if collider.isInfinitePlane {
                record.geometry = SIMD4(PairGeometryUpload.Geometry.plane, 1, 1, 1)
                record.primitive = SIMD4(4, 0, 0, 0)
                hull = boxHull(F3(repeating: 0.5))
            } else if collider.meshSDF != nil {
                record.geometry.x = PairGeometryUpload.Geometry.meshSDF
                hull = boxHull(F3(repeating: 0.5))
            } else if asset != .max {
                hull = cookedIDMap[Int(asset)]
            } else {
                switch collider.shape {
                case .box:
                    hull = boxHull(F3(Float(Double(size.x) / 2), Float(Double(size.y) / 2), Float(Double(size.z) / 2)))
                    let half = boxHalf(hull)
                    record.geometry = SIMD4(PairGeometryUpload.Geometry.box, half.x, half.y, half.z)
                case .sphere:
                    let radius = Float(Double(size.x) / 2)
                    record.geometry = SIMD4(PairGeometryUpload.Geometry.sphere, radius, 0, 0)
                    record.primitive = SIMD4(1, radius, 0, 0)
                    hull = boxHull(F3(repeating: radius))
                case .capsule:
                    let radius = size.y, half = Float(Double(size.x) / 2)
                    record.geometry = SIMD4(PairGeometryUpload.Geometry.capsule, radius, half, 0)
                    record.primitive = SIMD4(2, radius, half, 0)
                    hull = boxHull(F3(radius, radius, Float(Double(half) + Double(radius))))
                case .cylinder, .cone, .ellipsoid:
                    let kind = collider.shape
                    record.geometry = SIMD4(
                        kind == .cylinder ? PairGeometryUpload.Geometry.cylinder
                            : kind == .cone ? PairGeometryUpload.Geometry.cone : PairGeometryUpload.Geometry.ellipsoid,
                        size.x, size.y, size.z)
                    hull = boxHull(kind.curvedBoundsHalf(size: size))
                }
            }
            shapes += [record.geometry, record.primitive]
            colliderHulls.append(hull)
        }
        return (shapes, colliderHulls)
    }
}

/// Shapes and hulls as the shared pair narrow phase (Shaders/PackedNarrowPhase.metal) reads them:
/// the same records and hull tables the colored step packs, so both solvers give a pair the same
/// geometry. Every collider names a hull: its cooked hull, the box hull of a box, or a bounding
/// box (never read for a sphere, capsule, plane or curved shape, but always a valid table entry).
struct PairGeometryUpload {
    /// Per collider: Newton geometry type and scale, then the primitive kind (0 hull, 1 sphere,
    /// 2 capsule, 4 plane), radius, half height and 0.
    var shapes: [SIMD4<Float>] = []
    /// Per collider: the hull it collides as or is bounded by.
    var colliderHulls: [UInt32] = []
    var table = PairGeometryHullTable()

    var hulls: [SIMD4<UInt32>] { table.hulls }
    var hullBounds: [SIMD4<Float>] { table.hullBounds }
    var hullEdges: [SIMD2<UInt32>] { table.hullEdges }
    var vertices: [SIMD4<Float>] { table.vertices }
    var facePlanes: [SIMD4<Float>] { table.facePlanes }
    var faces: [SIMD2<UInt32>] { table.faces }
    var faceVertices: [UInt32] { table.faceVertices }
    var edges: [SIMD4<UInt32>] { table.edges }
    var vertAdjRanges: [SIMD2<UInt32>] { table.vertAdjRanges }
    var vertAdjNeighbors: [UInt32] { table.vertAdjNeighbors }

    /// Newton geometry types (geometry/types.py).
    enum Geometry {
        static let plane: Float = 1, sphere: Float = 3, capsule: Float = 4, ellipsoid: Float = 5, cylinder: Float = 6
        static let box: Float = 7, cone: Float = 9, convex: Float = 10, meshSDF: Float = 11
    }

    init(scene: PhysicsScene, convex: ConvexGPUUpload) {
        var cookedIDMap: [UInt32] = []
        cookedIDMap.reserveCapacity(convex.hulls.count)
        // Cooked hulls keep their upload index.
        for (index, header) in convex.hulls.enumerated() {
            let h = header.verticesFaces
            let faces = convex.faces[Int(h.z)..<Int(h.z + h.w)]
            let start = header.edgesLoops.z, count = header.edgesLoops.w
            cookedIDMap.append(UInt32(table.hulls.count))
            table.appendHull(
                vertices: convex.records[index].centeredVertices, planes: faces.map(\.plane),
                faceStart: faces.map { $0.loop.x - start } + [count],
                faceVertices: Array(convex.faceVertexIndices[Int(start)..<Int(start + count)]))
        }
        (shapes, colliderHulls) = table.encodeColliders(scene: scene, convex: convex, cookedIDMap: cookedIDMap)
        table.ensureNonEmpty()
    }
}

import Foundation
import simd
import SteelCore

/// Device layout of every convex hull a scene uses: deduplicated, recentred
/// support vertices plus polygon faces and edges for manifold clipping.
/// Ported from avbd-metal's GPU solver upload.
struct ConvexGPUUpload {
    /// Hull record per collider; `UInt32.max` for analytic colliders.
    var colliderAssetIDs: [UInt32]
    /// (first vertex, vertex count) per collider.
    var colliderRanges: [SIMD2<UInt32>]
    /// Collider positions shifted to the hull support centre.
    var colliderLocalPositions: [F3]
    /// Support radius per hull collider (0 for analytic colliders).
    var colliderRadii: [Float]
    var vertices: [SIMD4<Float>] = []
    var hulls: [ConvexHullGPU] = []
    var faces: [ConvexFaceGPU] = []
    var faceVertexIndices: [UInt32] = []
    var edges: [ConvexEdgeGPU] = []
    var records: [ConvexUploadRecord] = []

    var needsWideEdgeIndices: Bool { hulls.contains { $0.edgesLoops.y > UInt16.max } }
    var largestFaceVertexCount: Int { faces.map { Int($0.loop.y) }.max() ?? 0 }
}

struct ConvexUploadRecord {
    var sourceAssetID: Int?
    var legacyVertices: [F3]?
    var sourceFaces: ConvexFaceLoops?
    var gpuID: UInt32
    var range: SIMD2<UInt32>
    var centeredVertices: [F3]
    var triangles: [SIMD3<UInt32>]
    var edges: [SIMD2<UInt32>]
    var sourceCenter: F3
    var radius: Float
}

/// Visit each distinct support hull once in the same centered frame and with the same polygons
/// as the Metal contact producer. Return its shape mapping and corrected local positions.
extension PhysicsScene {
    package func collisionHulls(_ visit: ([F3], [SIMD4<Float>], [UInt32], [UInt32]) -> Void) throws
        -> (indices: [UInt32], localPositions: [F3]) {
        let layout = try ConvexGPUUploadBuilder.makeConvexGPUUpload(scene: self)
        for (index, header) in layout.hulls.enumerated() {
            let h = header.verticesFaces
            let faces = layout.faces[Int(h.z)..<Int(h.z + h.w)]
            let start = header.edgesLoops.z, count = header.edgesLoops.w
            let faceStarts = faces.map { $0.loop.x - start } + [count]
            visit(layout.records[index].centeredVertices, faces.map(\.plane), faceStarts,
                  Array(layout.faceVertexIndices[Int(start)..<Int(start + count)]))
        }
        return (layout.colliderAssetIDs, layout.colliderLocalPositions)
    }
}

enum ConvexGPUUploadBuilder {
    struct ConvexEdgeKey: Hashable {
        var a: UInt32
        var b: UInt32

        init(_ u: UInt32, _ v: UInt32) {
            a = min(u, v)
            b = max(u, v)
        }
    }

    struct ConvexPlaneGroup {
        var normal: SIMD3<Double>
        var distance: Double
        var triangles: [SIMD3<UInt32>]
        /// Edges of every member, so adjacency can be tested cheaply.
        var edges: Set<ConvexEdgeKey>
    }

    struct ConvexPolygonFace {
        var normal: F3
        var distance: Float
        var vertices: [UInt32]
    }

    struct ConvexPolygonEdge {
        var endpoints: SIMD2<UInt32>
        var faces: SIMD2<UInt32>
    }

    /// Merge the canonical triangle soup into maximal coplanar polygons. The
    /// cooker intentionally stores triangles as its interchange topology,
    /// while the contact generator needs polygon boundaries so a broad square
    /// face yields four well-spread contacts instead of one triangle's three.
    /// Grouping and loop tracing are deterministic because the source arrays,
    /// edge keys, and adjacency choices are all canonically ordered.
    static func makeConvexPolygonTopology(
        vertices: [F3], triangles: [SIMD3<UInt32>], stableID: String, origin: F3 = .zero
    ) throws -> (faces: [ConvexPolygonFace], edges: [ConvexPolygonEdge]) {
        guard !triangles.isEmpty else { return ([], []) }

        let lo = vertices.reduce(F3(repeating: .infinity), simd.min)
        let hi = vertices.reduce(F3(repeating: -.infinity), simd.max)
        let scale = max(simd_length(hi - lo), 1e-4)
        let planeTolerance = max(scale * 2e-6, 1e-7)
        let normalTolerance: Double = 5e-5
        var groups: [ConvexPlaneGroup] = []
        groups.reserveCapacity(triangles.count)

        // Group triangles into coplanar faces. Faces are seeded from the
        // largest triangle so a sliver never defines a plane; a triangle joins
        // a face only if its vertices lie on the plane, its normal agrees, and
        // it shares an edge. Must match the cooker and ConvexAssets.swift.
        struct Prepared {
            var key: Float
            var index: Int
            var triangle: SIMD3<UInt32>
            var normal: SIMD3<Double>
            var distance: Double
        }
        var prepared: [Prepared] = []
        prepared.reserveCapacity(triangles.count)
        for (triangleIndex, triangle) in triangles.enumerated() {
            let ids = [triangle.x, triangle.y, triangle.z]
            guard ids.allSatisfy({ Int($0) < vertices.count }) else {
                throw CollisionSceneError.invalidAssetGeometry(
                    asset: stableID,
                    reason: "triangle \(triangleIndex) references a missing vertex")
            }
            let a = SIMD3<Double>(vertices[Int(triangle.x)])
            let b = SIMD3<Double>(vertices[Int(triangle.y)])
            let c = SIMD3<Double>(vertices[Int(triangle.z)])
            let crossValue = simd_cross(b - a, c - a)
            let crossLength = simd_length(crossValue)
            guard crossLength.isFinite && crossLength > 1e-12 else {
                throw CollisionSceneError.invalidAssetGeometry(
                    asset: stableID,
                    reason: "triangle \(triangleIndex) is degenerate")
            }
            let normal = crossValue / crossLength
            prepared.append(
                Prepared(
                    key: Float(crossLength), index: triangleIndex, triangle: triangle,
                    normal: normal, distance: simd_dot(normal, a)))
        }
        prepared.sort { $0.key == $1.key ? $0.index < $1.index : $0.key > $1.key }

        func edgeKeys(_ triangle: SIMD3<UInt32>) -> Set<ConvexEdgeKey> {
            [
                ConvexEdgeKey(triangle.x, triangle.y),
                ConvexEdgeKey(triangle.y, triangle.z),
                ConvexEdgeKey(triangle.z, triangle.x),
            ]
        }
        func onPlane(_ group: ConvexPlaneGroup, _ triangle: SIMD3<UInt32>) -> Bool {
            [triangle.x, triangle.y, triangle.z].allSatisfy {
                abs(simd_dot(group.normal, SIMD3<Double>(vertices[Int($0)])) - group.distance)
                    <= Double(planeTolerance)
            }
        }

        for item in prepared {
            let edges = edgeKeys(item.triangle)
            if let groupIndex = groups.firstIndex(where: { group in
                simd_dot(group.normal, item.normal) > 0
                    && simd_length(simd_cross(group.normal, item.normal)) <= normalTolerance
                    && onPlane(group, item.triangle)
                    && !edges.isDisjoint(with: group.edges)
            }) {
                groups[groupIndex].triangles.append(item.triangle)
                groups[groupIndex].edges.formUnion(edges)
            } else {
                groups.append(
                    ConvexPlaneGroup(
                        normal: item.normal, distance: item.distance,
                        triangles: [item.triangle], edges: edges))
            }
        }
        var merged = true
        while merged {
            merged = false
            outer: for i in 0..<groups.count {
                for j in (i + 1)..<max(i + 1, groups.count) {
                    let first = groups[i], second = groups[j]
                    guard simd_dot(first.normal, second.normal) > 0,
                        simd_length(simd_cross(first.normal, second.normal)) <= normalTolerance,
                        !first.edges.isDisjoint(with: second.edges),
                        second.triangles.allSatisfy({ onPlane(first, $0) })
                    else { continue }
                    groups[i].triangles.append(contentsOf: second.triangles)
                    groups[i].edges.formUnion(second.edges)
                    groups.remove(at: j)
                    merged = true
                    break outer
                }
            }
        }

        var faces: [ConvexPolygonFace] = []
        faces.reserveCapacity(groups.count)
        for (groupIndex, group) in groups.enumerated() {
            var counts: [ConvexEdgeKey: Int] = [:]
            for triangle in group.triangles {
                for (u, v) in [
                    (triangle.x, triangle.y),
                    (triangle.y, triangle.z),
                    (triangle.z, triangle.x),
                ] {
                    counts[ConvexEdgeKey(u, v), default: 0] += 1
                }
            }
            var boundary: [ConvexEdgeKey] = []
            boundary.reserveCapacity(counts.count)
            for (key, count) in counts where count == 1 {
                boundary.append(key)
            }
            boundary.sort {
                $0.a == $1.a ? $0.b < $1.b : $0.a < $1.a
            }
            guard boundary.count >= 3 else {
                throw CollisionSceneError.invalidAssetGeometry(
                    asset: stableID,
                    reason: "coplanar face \(groupIndex) has no closed boundary")
            }

            var adjacency: [UInt32: [UInt32]] = [:]
            for edge in boundary {
                adjacency[edge.a, default: []].append(edge.b)
                adjacency[edge.b, default: []].append(edge.a)
            }
            for key in adjacency.keys {
                adjacency[key]!.sort()
            }
            guard adjacency.values.allSatisfy({ $0.count == 2 }),
                let start = adjacency.keys.min(),
                let first = adjacency[start]?.first
            else {
                throw CollisionSceneError.invalidAssetGeometry(
                    asset: stableID,
                    reason: "coplanar face \(groupIndex) is not one convex loop")
            }

            var loop = [start]
            loop.reserveCapacity(boundary.count)
            var previous = start
            var current = first
            while current != start && loop.count <= boundary.count {
                loop.append(current)
                guard let neighbours = adjacency[current],
                    let next = neighbours.first(where: { $0 != previous })
                else {
                    break
                }
                previous = current
                current = next
            }
            guard current == start, loop.count == boundary.count,
                Set(loop).count == boundary.count
            else {
                throw CollisionSceneError.invalidAssetGeometry(
                    asset: stableID,
                    reason: "coplanar face \(groupIndex) boundary is disconnected")
            }

            let reference = SIMD3<Double>(vertices[Int(loop[0])])
            var areaNormal = SIMD3<Double>.zero
            for index in loop.indices {
                let next = loop[(index + 1) % loop.count]
                areaNormal += simd_cross(
                    SIMD3<Double>(vertices[Int(loop[index])]) - reference,
                    SIMD3<Double>(vertices[Int(next)]) - reference)
            }
            if simd_dot(areaNormal, group.normal) < 0 {
                loop = [loop[0]] + loop.dropFirst().reversed()
            }
            guard loop.count <= ConvexHullGPU.maximumSourceFaceVertices else {
                throw CollisionSceneError.invalidAssetGeometry(
                    asset: stableID,
                    reason:
                        "coplanar face \(groupIndex) has \(loop.count) vertices; runtime assets support at most \(ConvexHullGPU.maximumSourceFaceVertices)"
                )
            }
            faces.append(
                ConvexPolygonFace(
                    normal: F3(group.normal),
                    distance: Float(group.distance - simd_dot(group.normal, SIMD3<Double>(origin))),
                    vertices: loop))
        }

        var incident: [ConvexEdgeKey: [UInt32]] = [:]
        for (faceIndex, face) in faces.enumerated() {
            for index in face.vertices.indices {
                let next = face.vertices[(index + 1) % face.vertices.count]
                incident[ConvexEdgeKey(face.vertices[index], next), default: []]
                    .append(UInt32(faceIndex))
            }
        }
        let edgeKeys = incident.keys.sorted {
            $0.a == $1.a ? $0.b < $1.b : $0.a < $1.a
        }
        var edges: [ConvexPolygonEdge] = []
        edges.reserveCapacity(edgeKeys.count)
        for edge in edgeKeys {
            guard let adjacent = incident[edge]?.sorted(), adjacent.count == 2 else {
                throw CollisionSceneError.invalidAssetGeometry(
                    asset: stableID,
                    reason: "polygon edge \(edge.a)-\(edge.b) is not manifold")
            }
            edges.append(
                ConvexPolygonEdge(
                    endpoints: SIMD2(edge.a, edge.b),
                    faces: SIMD2(adjacent[0], adjacent[1])))
        }
        return (faces, edges)
    }

    /// Exporters can split a shared boundary differently on its two faces. The support
    /// vertices and face polygons still describe the hull. Retain unique boundary segments;
    /// edge enrichment reads their endpoints, including segments with one incident face.
    static func sourceTopology(_ loops: ConvexFaceLoops, vertices: [F3], center: F3, id: String) throws
        -> (faces: [ConvexPolygonFace], edges: [ConvexPolygonEdge], triangles: [SIMD3<UInt32>]) {
        func invalid(_ reason: String) -> CollisionSceneError {
            .invalidAssetGeometry(asset: id, reason: reason)
        }
        guard loops.planes.count >= 4, loops.starts.count == loops.planes.count + 1,
              loops.starts.first == 0, loops.starts.last == UInt32(exactly: loops.indices.count) else {
            throw invalid("inconsistent indexed convex face arrays")
        }
        var faces: [ConvexPolygonFace] = [], triangles: [SIMD3<UInt32>] = []
        var edges: [ConvexPolygonEdge] = []
        var edgeIndices: [ConvexEdgeKey: Int] = [:]
        for (i, plane) in loops.planes.enumerated() {
            let a = Int(loops.starts[i]), b = Int(loops.starts[i + 1])
            guard b <= loops.indices.count, b - a >= 3, b - a <= ConvexHullGPU.maximumSourceFaceVertices else {
                throw invalid("invalid polygon range for convex face \(i)")
            }
            let loop = Array(loops.indices[a..<b]), n = F3(plane.x, plane.y, plane.z)
            let length = simd_length(n)
            guard length > 0, length.isFinite, plane.w.isFinite,
                  loop.allSatisfy({ Int($0) < vertices.count }) else {
                throw invalid("invalid plane or vertex index for convex face \(i)")
            }
            let unit = n / length
            faces.append(.init(normal: unit, distance: plane.w / length - simd_dot(unit, center), vertices: loop))
            let f = UInt32(i)
            for j in loop.indices {
                let key = ConvexEdgeKey(loop[j], loop[(j + 1) % loop.count])
                if key.a != key.b {
                    if let e = edgeIndices[key] { edges[e].faces.y = f }
                    else {
                        edgeIndices[key] = edges.count
                        edges.append(.init(endpoints: SIMD2(key.a, key.b), faces: SIMD2(repeating: f)))
                    }
                }
                if j > 1 { triangles.append(SIMD3(loop[0], loop[j - 1], loop[j])) }
            }
        }
        return (faces, edges, triangles)
    }

    static func sameLegacyVertices(_ a: [F3], _ b: [F3]) -> Bool {
        guard a.count == b.count else { return false }
        for (x, y) in zip(a, b) {
            guard x.x.bitPattern == y.x.bitPattern,
                x.y.bitPattern == y.y.bitPattern,
                x.z.bitPattern == y.z.bitPattern
            else { return false }
        }
        return true
    }

    /// Stable bucket key for legacy inline hulls. Exact Float bitwise equality
    /// is still checked within each bucket, so hash collisions cannot alias
    /// geometry while repeated robot hulls avoid a linear scan of all uploads.
    static func legacyConvexVertexHash(_ vertices: [F3]) -> UInt64 {
        var hash: UInt64 = 0xcbf29ce484222325
        func mix(_ value: UInt32) {
            hash ^= UInt64(value)
            hash &*= 0x100000001b3
        }
        mix(UInt32(vertices.count))
        for vertex in vertices {
            mix(vertex.x.bitPattern)
            mix(vertex.y.bitPattern)
            mix(vertex.z.bitPattern)
        }
        return hash
    }

    static func makeConvexGPUUpload(
        scene: PhysicsScene
    ) throws -> ConvexGPUUpload {
        var upload = ConvexGPUUpload(
            colliderAssetIDs: [UInt32](
                repeating: .max,
                count: scene.colliders.count),
            colliderRanges: [SIMD2<UInt32>](
                repeating: .zero,
                count: scene.colliders.count),
            colliderLocalPositions: scene.colliders.map(\.localPosition),
            colliderRadii: [Float](
                repeating: 0,
                count: scene.colliders.count))
        var recordBySourceAssetID: [Int: Int] = [:]
        var legacyRecordBuckets: [UInt64: [Int]] = [:]

        func checkedBounds(
            _ vertices: [F3], asset: String
        ) throws
            -> (F3, F3)
        {
            guard vertices.count >= 4 else {
                throw CollisionSceneError.invalidAssetGeometry(
                    asset: asset, reason: "requires at least four vertices")
            }
            var lo = F3(repeating: Float.greatestFiniteMagnitude)
            var hi = F3(repeating: -Float.greatestFiniteMagnitude)
            for vertex in vertices {
                guard
                    vertex.x.isFinite && vertex.y.isFinite
                        && vertex.z.isFinite
                else {
                    throw CollisionSceneError.invalidAssetGeometry(
                        asset: asset, reason: "contains a non-finite vertex")
                }
                lo = simd.min(lo, vertex)
                hi = simd.max(hi, vertex)
            }
            return (lo, hi)
        }

        func appendRecord(
            sourceAssetID: Int?, legacyVertices: [F3]?, vertices: [F3],
            triangles: [SIMD3<UInt32>], boundsMin: F3, boundsMax: F3,
            volume: Float, stableID: String, sourceFaces: ConvexFaceLoops? = nil
        ) throws -> ConvexUploadRecord {
            // MPR's portal origin must be strictly inside each convex shape.
            // A hull AABB midpoint is not generally inside an asymmetric
            // hull (the canonical simplex tetrahedron is a counterexample).
            // The mean of every validated vertex is a strict positive convex
            // combination, so it is inside every full-dimensional hull. Do
            // not trust a serialized mass centroid for this geometric role:
            // its validation tolerance need not prove strict containment.
            let center = stableConvexSupportCenter(vertices)
            guard center.x.isFinite, center.y.isFinite, center.z.isFinite else {
                throw CollisionSceneError.invalidAssetGeometry(
                    asset: stableID, reason: "has a non-finite support center")
            }
            let centered = vertices.map { $0 - center }
            let radius = centered.reduce(Float.zero) {
                max($0, simd_length($1))
            }
            guard radius.isFinite && radius > 0 else {
                throw CollisionSceneError.invalidAssetGeometry(
                    asset: stableID, reason: "has zero or non-finite radius")
            }
            guard vertices.count <= Int(UInt32.max) - upload.vertices.count else {
                throw CollisionSceneError.invalidAssetGeometry(asset: stableID, reason: "vertex buffer exceeds 32-bit addressing")
            }
            let vertexStart = UInt32(upload.vertices.count)
            upload.vertices.append(contentsOf: centered.map { SIMD4($0, 0) })
            let faceStart = UInt32(upload.faces.count)
            let loopStart = UInt32(upload.faceVertexIndices.count)
            let edgeStart = UInt32(upload.edges.count)
            let topology: (faces: [ConvexPolygonFace], edges: [ConvexPolygonEdge])
            var boundaryTriangles = triangles
            if let sourceFaces {
                let boundary = try sourceTopology(sourceFaces, vertices: vertices, center: center, id: stableID)
                topology = (boundary.faces, boundary.edges)
                boundaryTriangles = boundary.triangles
            } else {
                topology = try makeConvexPolygonTopology(
                    vertices: vertices, triangles: triangles, stableID: stableID, origin: center)
            }

            let loopCount = topology.faces.reduce(0) { $0 + $1.vertices.count }
            guard topology.faces.count <= Int(UInt32.max) - upload.faces.count,
                  topology.edges.count <= Int(UInt32.max) - upload.edges.count,
                  loopCount <= Int(UInt32.max) - upload.faceVertexIndices.count else {
                throw CollisionSceneError.invalidAssetGeometry(asset: stableID, reason: "topology buffers exceed 32-bit addressing")
            }
            for (faceIndex, polygon) in topology.faces.enumerated() {
                var face = ConvexFaceGPU()
                face.plane = SIMD4(polygon.normal, polygon.distance)
                face.loop = SIMD4(
                    UInt32(upload.faceVertexIndices.count),
                    UInt32(polygon.vertices.count),
                    UInt32(faceIndex), 0)
                upload.faces.append(face)
                upload.faceVertexIndices.append(contentsOf: polygon.vertices)
            }
            for polygonEdge in topology.edges {
                var edge = ConvexEdgeGPU()
                edge.endpointsFaces = SIMD4(
                    polygonEdge.endpoints.x, polygonEdge.endpoints.y,
                    polygonEdge.faces.x, polygonEdge.faces.y)
                upload.edges.append(edge)
            }

            var header = ConvexHullGPU()
            header.verticesFaces = SIMD4(
                vertexStart, UInt32(centered.count), faceStart,
                UInt32(upload.faces.count) - faceStart)
            header.edgesLoops = SIMD4(
                edgeStart, UInt32(upload.edges.count) - edgeStart, loopStart,
                UInt32(upload.faceVertexIndices.count) - loopStart)
            header.boundsMinRadius = SIMD4(boundsMin - center, radius)
            header.boundsMaxVolume = SIMD4(boundsMax - center, volume)
            let gpuID = UInt32(upload.hulls.count)
            upload.hulls.append(header)
            let record = ConvexUploadRecord(
                sourceAssetID: sourceAssetID,
                legacyVertices: legacyVertices, sourceFaces: sourceFaces,
                gpuID: gpuID,
                range: SIMD2(vertexStart, UInt32(centered.count)),
                centeredVertices: centered,
                triangles: boundaryTriangles,
                edges: topology.edges.map(\.endpoints),
                sourceCenter: center,
                radius: radius)
            upload.records.append(record)
            return record
        }

        for (colliderIndex, collider) in scene.colliders.enumerated() {
            if collider.convexAssetID != nil
                && !collider.convexHullVertices.isEmpty
            {
                throw CollisionSceneError.conflictingAssetSources(
                    collider: colliderIndex)
            }
            let record: ConvexUploadRecord
            if let sourceAssetID = collider.convexAssetID {
                guard scene.convexAssets.indices.contains(sourceAssetID) else {
                    throw CollisionSceneError.invalidAssetReference(
                        collider: colliderIndex, asset: sourceAssetID)
                }
                let asset = scene.convexAssets[sourceAssetID]
                if let recordIndex = recordBySourceAssetID[sourceAssetID] {
                    record = upload.records[recordIndex]
                } else {
                    let checked = try checkedBounds(
                        asset.vertices, asset: asset.stableID)
                    record = try appendRecord(
                        sourceAssetID: sourceAssetID, legacyVertices: nil,
                        vertices: asset.vertices, triangles: asset.triangles,
                        boundsMin: checked.0, boundsMax: checked.1,
                        volume: asset.volume, stableID: asset.stableID)
                    recordBySourceAssetID[sourceAssetID] =
                        upload.records.count - 1
                }
            } else if !collider.convexHullVertices.isEmpty {
                let vertices = collider.convexHullVertices
                let vertexHash = legacyConvexVertexHash(vertices)
                let recordIndex = legacyRecordBuckets[vertexHash]?.first {
                    guard let legacy = upload.records[$0].legacyVertices else {
                        return false
                    }
                    return upload.records[$0].sourceFaces == collider.convexFaceLoops && sameLegacyVertices(legacy, vertices)
                }
                if let recordIndex {
                    record = upload.records[recordIndex]
                } else {
                    let checked = try checkedBounds(
                        vertices, asset: "legacy collider \(colliderIndex)")
                    let triangles: [SIMD3<UInt32>]
                    do {
                        triangles = collider.convexFaceLoops == nil ? try ConvexHullTopologyBuilder.triangulate(vertices: vertices) : []
                    } catch let failure as ConvexHullTopologyBuilder.Failure {
                        throw CollisionSceneError.invalidAssetGeometry(
                            asset: "legacy collider \(colliderIndex)",
                            reason: failure.reason)
                    }
                    record = try appendRecord(
                        sourceAssetID: nil, legacyVertices: vertices,
                        vertices: vertices, triangles: triangles,
                        boundsMin: checked.0, boundsMax: checked.1,
                        volume: 0, stableID: "legacy collider \(colliderIndex)", sourceFaces: collider.convexFaceLoops)
                    legacyRecordBuckets[vertexHash, default: []].append(
                        upload.records.count - 1)
                    let delta = record.sourceCenter
                    if simd_length_squared(delta) > 0 {
                        // `appendRecord` centers every support range. Apply
                        // the inverse translation here so legacy world poses
                        // remain byte-for-byte compatible.
                        upload.colliderLocalPositions[colliderIndex] +=
                            collider.localRotation.act(delta)
                    }
                }
            } else {
                continue
            }

            upload.colliderAssetIDs[colliderIndex] = record.gpuID
            upload.colliderRanges[colliderIndex] = record.range
            upload.colliderRadii[colliderIndex] = record.radius
            if collider.convexAssetID != nil {
                upload.colliderLocalPositions[colliderIndex] +=
                    collider.localRotation.act(record.sourceCenter)
            } else if record.legacyVertices != nil
                && simd_length_squared(record.sourceCenter) > 0
            {
                // Also apply the shift for a deduplicated legacy record.
                upload.colliderLocalPositions[colliderIndex] =
                    collider.localPosition
                    + collider.localRotation.act(record.sourceCenter)
            }
        }
        return upload
    }
}

/// Immutable convex tables for the shared Metal pair query. Pose adapters add
/// each hull's support-centre offset before calling the query.
package struct GPUConvexPairTables {
    package let buffers: [Data]
    package let largestFace: Int
    package let usesWideEdges: Bool

    package init(hulls source: [(vertices: [F3], faces: ConvexFaceLoops)], hullOfShape: [Int?]) throws {
        var scene = PhysicsScene(name: "convex query tables")
        let owner = scene.addBody(size: F3(repeating: 1), density: 0, friction: 0, position: .zero, collisionEnabled: false)
        scene.colliders = source.map { hull in
            var collider = SceneCollider(body: owner, size: F3(repeating: 1), friction: 0, convexHullVertices: hull.vertices)
            collider.convexFaceLoops = hull.faces
            return collider
        }
        let table = try ConvexGPUUploadBuilder.makeConvexGPUUpload(scene: scene)
        let centres = hullOfShape.map { id -> SIMD4<Float> in
            guard let id else { return .zero }
            return SIMD4(table.colliderLocalPositions[id], table.colliderRadii[id])
        }
        let ranges = hullOfShape.map { $0.map { table.colliderRanges[$0] } ?? .zero }
        let assets = hullOfShape.map { $0.map { table.colliderAssetIDs[$0] } ?? UInt32.max }
        func bytes<T>(_ values: [T]) -> Data { values.withUnsafeBytes { Data($0) } }
        buffers = [bytes(centres), bytes(ranges), bytes(table.vertices), bytes(assets), bytes(table.hulls),
                   bytes(table.faces), bytes(table.faceVertexIndices), bytes(table.edges)]
        largestFace = ConvexHullGPU.clipWorkspaceVertices(largestSourceFace: table.largestFaceVertexCount)
        usesWideEdges = table.needsWideEdgeIndices
    }
}

import simd
import SteelCore

/// Header per collider, with ranges into the immutable mesh data (`MeshSDFCollider` in MeshContacts.metal).
package struct MeshSDFColliderGPU: Sendable, Equatable {
    var originVoxel = SIMD4<Float>.zero
    var dimensionsOffset = SIMD4<UInt32>.zero
    var vertexRange = SIMD2<UInt32>.zero
    var edgeRange = SIMD2<UInt32>.zero
    var triangleTree = SIMD2<UInt32>.zero
    // The header is uploaded and compared byte-for-byte on a masked reset.
    private var reserved = SIMD2<UInt32>.zero
}

/// A feature edge of a mesh and the endpoints it owns (bit 0: v0, bit 1: v1), so
/// each mesh vertex yields at most one endpoint contact (Newton's corner ownership).
package struct MeshFeatureEdge: Equatable, Sendable {
    package var v0: F3, v1: F3
    package var owned: UInt32
}

/// Consecutive GPU address ranges backed by the original immutable cooked grids.
package struct MeshSDFDistanceGrids: Equatable, Sendable {
    private var grids: [[Float]] = []
    package private(set) var count = 0
    package var byteCount: Int { count * MemoryLayout<Float>.stride }

    fileprivate mutating func append(_ grid: [Float]) {
        grids.append(grid)
        count += grid.count
    }

    package func copy(to destination: UnsafeMutableRawBufferPointer) {
        precondition(destination.count >= byteCount)
        var offset = 0
        for grid in grids {
            grid.withUnsafeBytes { source in
                if let base = source.baseAddress, !source.isEmpty {
                    destination.baseAddress!.advanced(by: offset).copyMemory(from: base, byteCount: source.count)
                }
                offset += source.count
            }
        }
    }
}

/// Packs one header per shape and one immutable grid per distinct cooked field.
/// Solver backends bind the same three buffers to the Metal pair query.
package struct MeshSDFUpload: Sendable {
    package private(set) var colliders: [MeshSDFColliderGPU] = []
    package private(set) var distances = MeshSDFDistanceGrids()
    package private(set) var samples: [SIMD4<Float>] = []

    private var fields: [ObjectIdentifier: MeshSDFColliderGPU] = [:]

    package init() {}

    init(scene: PhysicsScene) throws {
        for collider in scene.colliders { try append(field: collider.meshSDF) }
    }

    /// One header per shape; a shape without a field has an empty header.
    package mutating func append(field: MeshSDF?) throws {
        var header = MeshSDFColliderGPU()
        if let field {
            let key = ObjectIdentifier(field)
            if let existing = fields[key] {
                header = existing
            } else {
                guard distances.count + field.distances.count <= Int(UInt32.max),
                      samples.count + field.supportVertexIndices.count < 1 << 31 else {
                    throw RigidContactGPUProducer.ProducerError.allocationFailed("SDF grid or vertex index range")
                }
                header.originVoxel = SIMD4(field.origin, field.voxelSize)
                header.dimensionsOffset = SIMD4(
                    UInt32(field.dimensions.x), UInt32(field.dimensions.y), UInt32(field.dimensions.z),
                    UInt32(distances.count))
                distances.append(field.distances)
                header.vertexRange = SIMD2(UInt32(samples.count), UInt32(field.supportVertexIndices.count))
                samples.append(contentsOf: field.supportVertexIndices.map { SIMD4(field.vertices[$0], 0) })
                let edges = Self.featureEdges(of: field)
                guard edges.count < 1 << 28, samples.count + 2 * edges.count < 1 << 31 else {
                    throw RigidContactGPUProducer.ProducerError.allocationFailed("SDF feature edge index range")
                }
                header.edgeRange = SIMD2(UInt32(samples.count), UInt32(edges.count))
                for edge in edges {
                    samples.append(SIMD4(edge.v0, 0))
                    samples.append(SIMD4(edge.v1, Float(bitPattern: edge.owned)))
                }
                header.triangleTree = try Self.appendTriangleTree(field, to: &samples)
                fields[key] = header
            }
        }
        colliders.append(header)
    }

    /// A node stores its bounds and the address immediately past its subtree.
    /// A leaf follows its two bounds with three vertices per triangle.
    private static func appendTriangleTree(_ field: MeshSDF, to data: inout [SIMD4<Float>]) throws -> SIMD2<UInt32> {
        let order = field.spatialTriangleOrder
        guard !order.isEmpty else { return .zero }
        // Candidate ids carry a triangle's address offset times eight in 29 bits.
        guard order.count <= (Int(UInt32.max) - data.count) / 7, 7 * order.count < 1 << 26 else {
            throw RigidContactGPUProducer.ProducerError.allocationFailed("SDF triangle hierarchy")
        }
        func append(_ range: Range<Int>) -> (lower: F3, upper: F3) {
            let node = data.count
            data.append(.zero)
            data.append(.zero)
            var lower = F3(repeating: .infinity), upper = F3(repeating: -.infinity)
            let leaf = range.count <= 8
            if leaf {
                for index in order[range] {
                    let face = field.triangles[Int(index)]
                    for j in 0..<3 {
                        let vertex = field.vertices[Int(face[j])]
                        lower = simd_min(lower, vertex)
                        upper = simd_max(upper, vertex)
                        data.append(SIMD4(vertex, 0))
                    }
                }
            } else {
                let middle = range.lowerBound + range.count / 2
                let left = append(range.lowerBound..<middle)
                let right = append(middle..<range.upperBound)
                lower = simd_min(left.lower, right.lower)
                upper = simd_max(left.upper, right.upper)
            }
            data[node] = SIMD4(lower, Float(bitPattern: UInt32(data.count)))
            data[node + 1] = SIMD4(upper, Float(bitPattern: leaf ? UInt32(range.count) : 0))
            return (lower, upper)
        }
        let start = data.count
        _ = append(order.indices)
        return SIMD2(UInt32(start), UInt32(data.count))
    }

    /// The mesh-mesh contact edges, sorted by vertex pair: every edge except the
    /// diagonals shared by two coplanar triangles (Newton drops near-coplanar
    /// interior edges as well). The first edge to reach a vertex owns it.
    package static func featureEdges(of field: MeshSDF) -> [MeshFeatureEdge] {
        struct Incidence {
            var normal: F3
            var opposite: F3
            var count: Int
            var coplanar: Bool
        }
        var incidence = [UInt64: Incidence]()
        let tolerance = 8 * Float.ulpOfOne * field.size.max()
        for triangle in field.triangles {
            let a = field.vertices[Int(triangle.x)]
            let b = field.vertices[Int(triangle.y)]
            let c = field.vertices[Int(triangle.z)]
            let normal = simd_normalize(simd_cross(b - a, c - a))
            for axis in 0..<3 {
                let x = triangle[axis], y = triangle[(axis + 1) % 3]
                let origin = field.vertices[Int(x)]
                let opposite = field.vertices[Int(triangle[(axis + 2) % 3])]
                let key = UInt64(min(x, y)) << 32 | UInt64(max(x, y))
                if var edge = incidence[key] {
                    edge.count += 1
                    // Both triangles share this edge. Test the two remaining
                    // vertices against the opposing planes in mesh units.
                    edge.coplanar = edge.coplanar && simd_dot(edge.normal, normal) > 0
                        && abs(simd_dot(edge.normal, opposite - origin)) <= tolerance
                        && abs(simd_dot(normal, edge.opposite - origin)) <= tolerance
                    incidence[key] = edge
                } else {
                    incidence[key] = Incidence(normal: normal, opposite: opposite, count: 1, coplanar: true)
                }
            }
        }
        let keys = incidence.compactMap { key, edge in edge.count == 2 && edge.coplanar ? nil : key }.sorted()
        var owner = Set<UInt32>()
        var edges: [MeshFeatureEdge] = []
        for key in keys {
            let first = UInt32(key >> 32), second = UInt32(truncatingIfNeeded: key)
            let ownsFirst = owner.insert(first).inserted, ownsSecond = owner.insert(second).inserted
            let a = field.vertices[Int(first)], b = field.vertices[Int(second)]
            // Newton's search returns one deepest point per edge. An edge much longer
            // than the field's resolution is split so a flat edge facing a surface keeps
            // a contact per piece; every new vertex has one owner.
            let length = simd_distance(a, b) / (edgePieceVoxels * field.voxelSize)
            let pieces = max(1, min(edgePieces, Int(length.rounded(.up))))
            for piece in 0..<pieces {
                let v0 = piece == 0 ? a : a + (b - a) * (Float(piece) / Float(pieces))
                let v1 = piece == pieces - 1 ? b : a + (b - a) * (Float(piece + 1) / Float(pieces))
                let owned = (piece > 0 || ownsFirst ? 1 as UInt32 : 0) | (piece == pieces - 1 && ownsSecond ? 2 : 0)
                edges.append(MeshFeatureEdge(v0: v0, v1: v1, owned: owned))
            }
        }
        return edges
    }

    /// A contact edge spans at most this many voxels and splits into at most this many pieces.
    private static let edgePieceVoxels: Float = 4
    private static let edgePieces = 32
}

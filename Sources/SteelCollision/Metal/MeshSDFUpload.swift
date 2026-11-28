import simd
import SteelCore

/// Header per collider, with ranges into immutable mesh and witness storage.
package struct MeshSDFColliderGPU: Sendable {
    var originVoxel = SIMD4<Float>.zero
    var dimensionsOffset = SIMD4<UInt32>.zero
    var sampleRange = SIMD4<UInt32>.zero
    var sampleBlocks = SIMD4<UInt32>.zero
    var edgeRange = SIMD2<UInt32>.zero
    var exteriorFaceMask: UInt32 = 0
    // The header is uploaded and compared byte-for-byte on a masked reset.
    private var reserved0: UInt32 = 0
    var triangleTree = SIMD2<UInt32>.zero
    private var reserved1 = SIMD2<UInt32>.zero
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
    private static let samplesPerBlock = 64
    package private(set) var colliders: [MeshSDFColliderGPU] = []
    package private(set) var distances = MeshSDFDistanceGrids()
    package private(set) var samples: [SIMD4<Float>] = []

    private var fields: [ObjectIdentifier: MeshSDFColliderGPU] = [:]
    private var primitives: [PrimitiveKey: SIMD4<UInt32>] = [:]

    package init() {}

    init(scene: PhysicsScene, convex: ConvexGPUUpload) throws {
        for (index, collider) in scene.colliders.enumerated() {
            let primitive = collider.collisionEnabled && !collider.isInfinitePlane && convex.colliderRanges[index].y == 0
            try append(field: collider.meshSDF, primitive: primitive ? collider.shape : nil, size: collider.size)
        }
    }

    package mutating func append(field: MeshSDF?, primitive: BodyShape?, size: F3) throws {
        var header = MeshSDFColliderGPU()
        if let field {
            let key = ObjectIdentifier(field)
            if let existing = fields[key] {
                header = existing
            } else {
                let start = samples.count
                let support = start + field.surface.count
                let blocks = (field.surface.count + Self.samplesPerBlock - 1) / Self.samplesPerBlock
                let blockStart = support + field.supportVertexIndices.count
                guard distances.count + field.distances.count <= Int(UInt32.max),
                      blockStart + 2 * blocks <= 1 << 31 else {
                    throw RigidContactGPUProducer.ProducerError.allocationFailed("SDF grid or sample index range")
                }
                header.originVoxel = SIMD4(field.origin, field.voxelSize)
                header.dimensionsOffset = SIMD4(
                    UInt32(field.dimensions.x), UInt32(field.dimensions.y), UInt32(field.dimensions.z),
                    UInt32(distances.count))
                header.sampleRange = SIMD4(
                    UInt32(start), UInt32(field.surface.count), UInt32(support), UInt32(field.supportVertexIndices.count))
                header.sampleBlocks = SIMD4(UInt32(blockStart), UInt32(blocks), UInt32(Self.samplesPerBlock),
                                            Self.extrusionAxis(field))
                distances.append(field.distances)
                let ordered = Self.spatialSamples(field)
                samples.append(contentsOf: ordered)
                let material = field.supportVertexIndices.map { field.vertices[$0] }
                // A plane constraint is affine in the material point. Interior vertices
                // are convex combinations of hull vertices for every orientation.
                var hull = Quickhull(points: material.map(SIMD3<Double>.init), tolerance: nil)
                let extreme = (try? hull.run()).map { hull.vertexIndices }
                samples.append(contentsOf: material.enumerated().map { index, vertex in
                    SIMD4(vertex, extreme?.contains(index) == false ? 0 : 1)
                })
                // Spatially adjacent witnesses share a tight block bound.
                for first in stride(from: 0, to: field.surface.count, by: Self.samplesPerBlock) {
                    let points = ordered[first..<min(first + Self.samplesPerBlock, ordered.count)]
                    let lower = points.reduce(ordered[first], simd_min)
                    let upper = points.reduce(ordered[first], simd_max)
                    samples.append(lower)
                    samples.append(upper)
                }
                (header.edgeRange, header.exteriorFaceMask) = try Self.appendEdges(of: field, to: &samples)
                header.triangleTree = try Self.appendTriangleTree(field, to: &samples)
                fields[key] = header
            }
        } else if let primitive {
            let key = PrimitiveKey(shape: primitive, size: size)
            if let range = primitives[key] {
                header.sampleRange = range
            } else {
                let points = sdfPrimitiveSamples(primitive, size: size)
                guard samples.count + points.count <= Int(UInt32.max) else {
                    throw RigidContactGPUProducer.ProducerError.allocationFailed("SDF primitive sample index range")
                }
                header.sampleRange = SIMD4(UInt32(samples.count), UInt32(points.count), 0, 0)
                samples.append(contentsOf: points.lazy.map { SIMD4($0, 0) })
                primitives[key] = header.sampleRange
            }
        }
        colliders.append(header)
    }

    /// A node stores its bounds and the address immediately past its subtree.
    /// A leaf follows its two bounds with three vertices per triangle.
    private static func appendTriangleTree(_ field: MeshSDF, to data: inout [SIMD4<Float>]) throws -> SIMD2<UInt32> {
        let order = field.spatialTriangleOrder
        guard !order.isEmpty else { return .zero }
        guard order.count <= (Int(UInt32.max) - data.count) / 7 else {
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

    /// Surface edges carry continuous SDF minima between the samples used for
    /// face contact. A coplanar triangulation diagonal is not a feature edge.
    private static func appendEdges(
        of field: MeshSDF, to samples: inout [SIMD4<Float>]
    ) throws -> (range: SIMD2<UInt32>, exteriorFaces: UInt32) {
        struct Incidence {
            var normal: F3
            var opposite: F3
            var count: Int
            var coplanar: Bool
            var exteriorBoundary: UInt32
        }
        var incidence = [UInt64: Incidence]()
        var exteriorFaces: UInt32 = 0
        let half = 0.5 * field.size
        let tolerance = 8 * Float.ulpOfOne * field.size.max()
        for triangle in field.triangles {
            let a = field.vertices[Int(triangle.x)]
            let b = field.vertices[Int(triangle.y)]
            let c = field.vertices[Int(triangle.z)]
            let normal = simd_normalize(simd_cross(b - a, c - a))
            // A triangle on an extremal plane contributes its three edges to
            // the planar region. Interior triangulation edges cancel in pairs.
            var face: UInt32 = 0
            if field.topology.isClosedManifold {
                for axis in 0..<3 where abs(normal[axis]) >= 1 - 4 * Float.ulpOfOne {
                    let positive = normal[axis] > 0
                    let offset = positive ? half[axis] : -half[axis]
                    if max(abs(a[axis] - offset), max(abs(b[axis] - offset), abs(c[axis] - offset))) <= tolerance {
                        face = 1 << (2 * axis + (positive ? 1 : 0))
                        exteriorFaces |= face
                    }
                }
            }
            for axis in 0..<3 {
                let x = triangle[axis], y = triangle[(axis + 1) % 3]
                let origin = field.vertices[Int(x)]
                let opposite = field.vertices[Int(triangle[(axis + 2) % 3])]
                let key = UInt64(min(x, y)) << 32 | UInt64(max(x, y))
                if var edge = incidence[key] {
                    edge.count += 1
                    edge.exteriorBoundary ^= face
                    // Both triangles share this edge. Test the two remaining
                    // vertices against the opposing planes in mesh units.
                    edge.coplanar = edge.coplanar && simd_dot(edge.normal, normal) > 0
                        && abs(simd_dot(edge.normal, opposite - origin)) <= tolerance
                        && abs(simd_dot(normal, edge.opposite - origin)) <= tolerance
                    incidence[key] = edge
                } else {
                    incidence[key] = Incidence(normal: normal, opposite: opposite, count: 1,
                                               coplanar: true, exteriorBoundary: face)
                }
            }
        }
        let edges = incidence.compactMap { key, edge -> (UInt64, UInt32)? in
            if edge.count == 2 && edge.coplanar {
                // A diagonal shared by only one extremal triangle leaves
                // that extremal face without a complete feature outline.
                exteriorFaces &= ~edge.exteriorBoundary
                return nil
            }
            return (key, edge.exteriorBoundary)
        }.sorted { $0.0 < $1.0 }
        let start = samples.count
        guard edges.count < 1 << 27, start + 2 * edges.count < 1 << 31 else {
            throw RigidContactGPUProducer.ProducerError.allocationFailed("SDF feature edge index range")
        }
        for (key, boundary) in edges {
            samples.append(SIMD4(field.vertices[Int(key >> 32)], Float(bitPattern: boundary)))
            samples.append(SIMD4(field.vertices[Int(UInt32(truncatingIfNeeded: key))], 0))
        }
        return (SIMD2(UInt32(start), UInt32(edges.count)), exteriorFaces)
    }

    // A capped extrusion is invariant along its axis between the cap planes.
    // The shader can query its side walls directly when both caps clear the other shape.
    private static func extrusionAxis(_ field: MeshSDF) -> UInt32 {
        guard field.topology.isClosedManifold else { return 0 }
        let size = field.size
        let axis = size.x > max(size.y, size.z) ? 0 : (size.y > size.z ? 1 : 2)
        let half = 0.5 * size[axis]
        let tolerance = 16 * Float.ulpOfOne
        var caps = 0
        for triangle in field.triangles {
            let a = field.vertices[Int(triangle.x)], b = field.vertices[Int(triangle.y)]
            let c = field.vertices[Int(triangle.z)]
            let normal = simd_normalize(simd_cross(b - a, c - a))
            if abs(normal[axis]) <= tolerance { continue }
            let cap = a[axis] < 0 ? -half : half
            guard [a, b, c].allSatisfy({ abs($0[axis] - cap) <= tolerance * half }) else { return 0 }
            caps |= cap < 0 ? 1 : 2
        }
        return caps == 3 ? UInt32(axis + 1) : 0
    }

    /// Morton order improves block culling while the fourth component carries the
    /// original surface feature for contact matching between frames and backends.
    private static func spatialSamples(_ field: MeshSDF) -> [SIMD4<Float>] {
        func spreadBits(_ value: UInt32) -> UInt32 {
            var x = value & 0x3ff
            x = (x | x << 16) & 0x030000ff
            x = (x | x << 8) & 0x0300f00f
            x = (x | x << 4) & 0x030c30c3
            return (x | x << 2) & 0x09249249
        }
        let extent = field.size.max()
        let half = 0.5 * field.size
        let keys = field.surface.map { point -> UInt32 in
            let p = simd_clamp((point + half) / extent * 1023, .zero, F3(repeating: 1023))
            return spreadBits(UInt32(p.x)) | spreadBits(UInt32(p.y)) << 1 | spreadBits(UInt32(p.z)) << 2
        }
        return field.surface.indices.sorted { (keys[$0], $0) < (keys[$1], $1) }.map {
            SIMD4(field.surface[$0], Float(bitPattern: UInt32($0)))
        }
    }

    private struct PrimitiveKey: Hashable, Sendable {
        let shape: BodyShape
        let size: F3
    }
}

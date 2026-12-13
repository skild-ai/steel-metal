// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

/// Header per collider, with ranges into the immutable mesh data (`MeshSDFCollider` in MeshContacts.metal).
package struct MeshSDFColliderGPU: Sendable, Equatable {
    var originVoxel = SIMD4<Float>.zero
    var dimensionsOffset = SIMD4<UInt32>.zero
    var vertexRange = SIMD2<UInt32>.zero
    var edgeRange = SIMD2<UInt32>.zero
    var triangleTree = SIMD2<UInt32>.zero
    // The header is uploaded and compared byte-for-byte on a masked reset.
    private var reserved = SIMD2<UInt32>.zero
    var cell = SIMD4<Float>.zero  // per-axis cell size, w the largest
}

/// A feature edge of a mesh and the endpoints it owns (bit 0: v0, bit 1: v1), so
/// each mesh vertex yields at most one endpoint contact (Newton's corner ownership).
package struct MeshFeatureEdge: Equatable, Sendable {
    package var v0: F3, v1: F3
    package var owned: UInt32
}

/// Consecutive GPU address ranges backed by the original immutable cooked sparse grids.
/// Each grid is packed as `[coarseDistances | brickTable (UInt32 bits) | brickDistances]`.
package struct MeshSDFDistanceGrids: Equatable, Sendable {
    private var grids: [MeshSDF.SparseGrid] = []
    package private(set) var count = 0
    package var byteCount: Int { count * MemoryLayout<Float>.stride }

    fileprivate mutating func append(_ grid: MeshSDF.SparseGrid) {
        grids.append(grid)
        count += grid.packedWordCount
    }

    package func copy(to destination: UnsafeMutableRawBufferPointer) {
        precondition(destination.count >= byteCount)
        var offset = 0
        for grid in grids {
            let bytes = grid.packedWordCount * MemoryLayout<Float>.stride
            let slice = UnsafeMutableRawBufferPointer(start: destination.baseAddress!.advanced(by: offset), count: bytes)
            grid.copyPacked(to: slice)
            offset += bytes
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
                guard distances.count + field.sparseGrid.packedWordCount <= Int(UInt32.max),
                      samples.count + field.supportVertexIndices.count < 1 << 31 else {
                    throw RigidContactGPUProducer.ProducerError.allocationFailed("SDF grid or vertex index range")
                }
                header.originVoxel = SIMD4(field.origin, field.voxelSize)
                header.cell = SIMD4(field.cellSize, field.voxelSize)
                header.dimensionsOffset = SIMD4(
                    UInt32(field.dimensions.x), UInt32(field.dimensions.y), UInt32(field.dimensions.z),
                    UInt32(distances.count))
                distances.append(field.sparseGrid)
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

    /// The mesh-mesh contact edges cooked with the field (`MeshSDF.contactEdges`), with their
    /// endpoint owners.
    package static func featureEdges(of field: MeshSDF) -> [MeshFeatureEdge] {
        field.contactEdges.map { MeshFeatureEdge(v0: $0.v0, v1: $0.v1, owned: $0.owned) }
    }
}

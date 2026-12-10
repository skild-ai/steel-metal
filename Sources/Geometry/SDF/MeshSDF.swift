// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Dispatch
import simd
import Utils

/// Cooked collision data shared by every instance of a triangle mesh. The grid
/// and vertices use metres relative to the source mesh's AABB centre.
public final class MeshSDF: Sendable, Equatable {
    public enum CookingError: Swift.Error {
        case invalidSettings
        case gridTooLarge
        case invalidDistance
    }

    public let center: F3
    public let size: F3
    public let origin: F3
    /// The largest cell side; `cellSize` holds every axis (the bounds layout has per-axis cells).
    public let voxelSize: Float
    public let cellSize: F3
    public let dimensions: SIMD3<Int>
    /// Dense, X-major grid. Distances are negative inside the mesh.
    public let distances: [Float]
    /// Indices of vertices referenced by non-degenerate triangles, in source order.
    public let supportVertexIndices: [Int]
    public let vertices: [F3]
    public let triangles: [SIMD3<UInt32>]
    package let spatialTriangleOrder: [UInt32]
    public let topology: TriangleMeshDistanceField.Topology
    /// Mesh-mesh contact edges in the centred frame, selected on the source mesh
    /// (`MeshContactEdges`). `owned` marks the endpoints this edge owns
    /// (bit 0 `v0`, bit 1 `v1`): the first edge to reach a vertex owns it.
    public let contactEdges: [ContactEdge]

    public struct ContactEdge: Sendable, Equatable {
        public var v0: F3, v1: F3
        public var owned: UInt32
    }

    /// `resolution` is the number of cells along the longest unpadded axis.
    /// The padding covers contact offsets outside the surface. A caller using
    /// speculative contacts should include that reach in its padding budget.
    public convenience init(mesh: SurfaceMesh, resolution: Int = 96, padding: Float = 0.01) throws {
        guard (8...256).contains(resolution), padding.isFinite, padding >= 0 else {
            throw CookingError.invalidSettings
        }
        try self.init(mesh: mesh, layout: .centred(resolution: resolution, padding: padding))
    }

    /// A grid fitted to the bounds: the domain is the mesh bounds grown by `margin`, the target cell is the longest domain side over
    /// `maxResolution`, `dims = ceil(extent / cell) + 1` and each axis divides its extent into
    /// `dims - 1` cells, so samples sit on the domain faces.
    public convenience init(mesh: SurfaceMesh, maxResolution: Int, margin: Float) throws {
        guard maxResolution > 0, maxResolution < 1 << 16, margin.isFinite, margin >= 0 else {
            throw CookingError.invalidSettings
        }
        try self.init(mesh: mesh, layout: .bounds(maxResolution: maxResolution, margin: margin))
    }

    enum Layout {
        case centred(resolution: Int, padding: Float)
        case bounds(maxResolution: Int, margin: Float)
    }

    private init(mesh: SurfaceMesh, layout: Layout) throws {

        // USD meshes often split shared vertices by material or normal.
        // Exact welding restores their topology without changing geometry.
        var unique: [F3] = []
        var indices: [F3: Int] = [:]
        var remap: [Int] = []
        for (index, vertex) in mesh.vertices.enumerated() {
            guard vertex.x.isFinite, vertex.y.isFinite, vertex.z.isFinite else {
                throw TriangleMeshDistanceField.Error.nonFiniteVertex(index: index)
            }
            if let previous = indices[vertex] {
                remap.append(previous)
            } else {
                remap.append(unique.count)
                indices[vertex] = unique.count
                unique.append(vertex)
            }
        }
        var usable: [SIMD3<Int>] = []
        var usedVertices = Set<Int>()
        for (index, triangle) in mesh.triangles.enumerated() {
            guard remap.indices.contains(triangle.0), remap.indices.contains(triangle.1),
                  remap.indices.contains(triangle.2) else {
                throw TriangleMeshDistanceField.Error.triangleIndexOutOfRange(triangle: index)
            }
            let a = remap[triangle.0], b = remap[triangle.1], c = remap[triangle.2]
            if !TriangleMeshDistanceField.isDegenerate(unique[a], unique[b], unique[c]) {
                usable.append(SIMD3(a, b, c))
                usedVertices.formUnion([a, b, c])
            }
        }
        var compactIndices = [Int](repeating: -1, count: unique.count)
        var referenced: [F3] = []
        for i in unique.indices where usedVertices.contains(i) {
            compactIndices[i] = referenced.count
            referenced.append(unique[i])
        }
        guard let first = referenced.first else { throw TriangleMeshDistanceField.Error.noUsableTriangles }
        let lower = referenced.reduce(first, simd_min)
        let upper = referenced.reduce(first, simd_max)
        let size = upper - lower
        let center = lower + 0.5 * size
        let dims: SIMD3<Int>, origin: F3, cell: F3
        switch layout {
        case let .centred(resolution, padding):
            let voxel = size.max() / Float(resolution)
            guard voxel.isFinite, voxel > 0, padding / voxel <= 256 else {
                throw CookingError.invalidSettings
            }
            let border = max(2 * voxel, padding)
            let half = 0.5 * size + F3(repeating: border)
            dims = SIMD3<Int>(
                Int(ceilf(2 * half.x / voxel)) + 1, Int(ceilf(2 * half.y / voxel)) + 1,
                Int(ceilf(2 * half.z / voxel)) + 1)
            origin = -0.5 * voxel * F3(Float(dims.x - 1), Float(dims.y - 1), Float(dims.z - 1))
            cell = F3(repeating: voxel)
        case let .bounds(maxResolution, margin):
            // Bounds of every source vertex, in double precision.
            var low = SIMD3<Double>(mesh.vertices[0]), high = low
            for v in mesh.vertices {
                low = simd_min(low, SIMD3<Double>(v))
                high = simd_max(high, SIMD3<Double>(v))
            }
            let lower = low - Double(margin), extent = high + Double(margin) - lower
            let target = extent.max() / Double(maxResolution)
            guard target.isFinite, target > 0 else { throw CookingError.invalidSettings }
            let d = SIMD3<Int>(Int((extent.x / target).rounded(.up)) + 1, Int((extent.y / target).rounded(.up)) + 1,
                               Int((extent.z / target).rounded(.up)) + 1)
            // A flat axis with no margin has no extent to divide into cells.
            guard d.x >= 2, d.y >= 2, d.z >= 2 else { throw CookingError.invalidSettings }
            dims = d
            let cells = extent / SIMD3<Double>(Double(d.x - 1), Double(d.y - 1), Double(d.z - 1))
            guard cells.x.isFinite, cells.y.isFinite, cells.z.isFinite, cells.min() > 0 else {
                throw CookingError.invalidSettings
            }
            cell = F3(cells)
            origin = F3(lower - SIMD3<Double>(center))
        }
        let voxel = cell.max()
        let count = dims.x * dims.y * dims.z
        guard count <= 24_000_000 else { throw CookingError.gridTooLarge }

        let triangles = usable.map { (compactIndices[$0.x], compactIndices[$0.y], compactIndices[$0.z]) }
        let vertices = referenced.map { $0 - center }
        let field = try TriangleMeshDistanceField(
            mesh: SurfaceMesh(vertices: vertices, normals: [], triangles: triangles), buildsSurfaceGrid: false,
            discardedDegenerateTriangles: mesh.triangles.count - usable.count)

        let queries = TriangleMeshCookingQueries(field)

        // The GPU cooks the grid (MeshSDFGPUCook); the CPU cook is the fallback without one.
        let distances = MeshSDFGPUCook.distances(field: field, queries: queries, origin: origin, cell: cell, dims: dims)
            ?? Self.cpuDistances(queries: queries, origin: origin, cell: cell, dims: dims)
        guard distances.allSatisfy(\.isFinite) else { throw CookingError.invalidDistance }

        var used: Set<Int32> = []
        for tri in field.triangles {
            for index in [tri.x, tri.y, tri.z] { used.insert(index) }
        }
        self.center = center
        self.size = size
        self.voxelSize = voxel
        self.cellSize = cell
        self.dimensions = dims
        self.origin = origin
        self.distances = distances
        self.supportVertexIndices = used.map(Int.init).sorted()
        self.vertices = field.vertices
        self.triangles = field.triangles.map { SIMD3<UInt32>(truncatingIfNeeded: $0) }
        self.spatialTriangleOrder = queries.spatialTriangleOrder
        self.topology = field.topology
        // Edges are selected on the mesh as given, before welding and degenerate removal.
        // Unlike Newton, concave edges between fully concave corners are kept: they are the
        // only features of a pocket or bore floor, and without them a body whose every edge
        // is nearer a side wall never sees the floor and passes through it.
        let sourceVertices = mesh.vertices.map { SIMD3<Double>($0) }
        let sourceTriangles = mesh.triangles.map { SIMD3<UInt32>(UInt32($0.0), UInt32($0.1), UInt32($0.2)) }
        let (edges, canonical) = MeshContactEdges.edges(
            vertices: sourceVertices, triangles: sourceTriangles, concaveFilter: false)
        var owner = Set<Int>()
        self.contactEdges = edges.map { e in
            let ownsFirst = owner.insert(canonical[Int(e.x)]).inserted
            let ownsSecond = owner.insert(canonical[Int(e.y)]).inserted
            return ContactEdge(v0: mesh.vertices[Int(e.x)] - center, v1: mesh.vertices[Int(e.y)] - center,
                               owned: (ownsFirst ? 1 : 0) | (ownsSecond ? 2 : 0))
        }
    }

    public static func == (lhs: MeshSDF, rhs: MeshSDF) -> Bool { lhs === rhs }

    /// Uniformly scales a cooked grid without resampling it.
    public func scaled(by factor: Float) -> MeshSDF {
        factor == 1 ? self : MeshSDF(self, scale: factor)
    }

    private init(_ source: MeshSDF, scale: Float) {
        center = source.center * scale
        size = source.size * scale
        origin = source.origin * scale
        voxelSize = source.voxelSize * scale
        cellSize = source.cellSize * scale
        dimensions = source.dimensions
        distances = source.distances.map { $0 * scale }
        supportVertexIndices = source.supportVertexIndices
        vertices = source.vertices.map { $0 * scale }
        triangles = source.triangles
        spatialTriangleOrder = source.spatialTriangleOrder
        topology = source.topology
        contactEdges = source.contactEdges.map { ContactEdge(v0: $0.v0 * scale, v1: $0.v1 * scale, owned: $0.owned) }
    }

    /// Trilinear distance and its analytic gradient in the centred mesh frame.
    /// A query outside the cooked grid has no distance sample.
    public func sample(_ point: F3) -> (distance: Float, gradient: F3)? {
        let p = (point - origin) / cellSize
        let maximum = F3(Float(dimensions.x - 1), Float(dimensions.y - 1), Float(dimensions.z - 1))
        guard p.x >= 0, p.x <= maximum.x, p.y >= 0, p.y <= maximum.y, p.z >= 0, p.z <= maximum.z else {
            return nil
        }
        let b = SIMD3(min(Int(p.x), dimensions.x - 2), min(Int(p.y), dimensions.y - 2), min(Int(p.z), dimensions.z - 2))
        let f = p - F3(Float(b.x), Float(b.y), Float(b.z))
        let stride = dimensions.x, plane = stride * dimensions.y
        let i = b.x + stride * (b.y + dimensions.y * b.z)
        let d000 = distances[i], d100 = distances[i + 1], d010 = distances[i + stride], d110 = distances[i + stride + 1]
        let d001 = distances[i + plane], d101 = distances[i + plane + 1]
        let d011 = distances[i + plane + stride], d111 = distances[i + plane + stride + 1]
        func mix(_ a: Float, _ b: Float, _ t: Float) -> Float { a + t * (b - a) }
        let z0y0 = mix(d000, d100, f.x), z0y1 = mix(d010, d110, f.x)
        let z1y0 = mix(d001, d101, f.x), z1y1 = mix(d011, d111, f.x)
        let z0 = mix(z0y0, z0y1, f.y), z1 = mix(z1y0, z1y1, f.y)
        let dx = mix(mix(d100 - d000, d110 - d010, f.y), mix(d101 - d001, d111 - d011, f.y), f.z)
        let dy = mix(z0y1 - z0y0, z1y1 - z1y0, f.z)
        return (mix(z0, z1, f.z), F3(dx, dy, z1 - z0) / cellSize)
    }

    private struct GridStorage: @unchecked Sendable {
        let base: UnsafeMutablePointer<Float>
    }
}

extension MeshSDF {
    /// The CPU cook of the grid `origin + voxel * (x, y, z)`, x fastest. Each worker owns a
    /// disjoint Z slice of the buffer.
    static func cpuDistances(queries: TriangleMeshCookingQueries, origin: F3, cell: F3,
                             dims: SIMD3<Int>) -> [Float] {
        let count = dims.x * dims.y * dims.z
        return Array<Float>(unsafeUninitializedCapacity: count) { buffer, initialized in
            let storage = GridStorage(base: buffer.baseAddress!)
            DispatchQueue.concurrentPerform(iterations: dims.z) { z in
                for y in 0..<dims.y {
                    for x in 0..<dims.x {
                        let p = origin + cell * F3(Float(x), Float(y), Float(z))
                        let index = x + dims.x * (y + dims.y * z)
                        storage.base.advanced(by: index).initialize(to: queries.distance(p))
                    }
                }
            }
            initialized = count
        }
    }
}

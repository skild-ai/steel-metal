import Dispatch
import simd

/// Cooked collision data shared by every instance of a triangle mesh. The grid
/// and surface samples use metres relative to the source mesh's AABB centre.
public final class MeshSDF: Sendable, Equatable {
    public enum CookingError: Swift.Error {
        case invalidSettings
        case gridTooLarge
        case surfaceTooLarge
        case invalidDistance
    }

    public let center: F3
    public let size: F3
    public let origin: F3
    public let voxelSize: Float
    public let dimensions: SIMD3<Int>
    /// Dense, X-major grid. Distances are negative inside the mesh.
    public let distances: [Float]
    /// Deterministic local-space surface witnesses. Indices are contact features.
    public let surface: [F3]
    /// Indices of vertices referenced by non-degenerate triangles, in source order.
    public let supportVertexIndices: [Int]
    public let vertices: [F3]
    public let triangles: [SIMD3<UInt32>]
    package let spatialTriangleOrder: [UInt32]
    public let topology: TriangleMeshDistanceField.Topology

    /// `resolution` is the number of cells along the longest unpadded axis.
    /// The padding covers contact offsets outside the surface. A caller using
    /// speculative contacts should include that reach in its padding budget.
    public init(mesh: SurfaceMesh, resolution: Int = 96, padding: Float = 0.01) throws {
        guard (8...256).contains(resolution), padding.isFinite, padding >= 0 else {
            throw CookingError.invalidSettings
        }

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
        let voxel = size.max() / Float(resolution)
        guard voxel.isFinite, voxel > 0, padding / voxel <= 256 else {
            throw CookingError.invalidSettings
        }
        let border = max(2 * voxel, padding)
        let half = 0.5 * size + F3(repeating: border)
        let dims = SIMD3<Int>(
            Int(ceilf(2 * half.x / voxel)) + 1, Int(ceilf(2 * half.y / voxel)) + 1,
            Int(ceilf(2 * half.z / voxel)) + 1)
        let count = dims.x * dims.y * dims.z
        guard count <= 24_000_000 else { throw CookingError.gridTooLarge }
        let origin = -0.5 * voxel * F3(Float(dims.x - 1), Float(dims.y - 1), Float(dims.z - 1))

        let triangles = usable.map { (compactIndices[$0.x], compactIndices[$0.y], compactIndices[$0.z]) }
        let vertices = referenced.map { $0 - center }
        let field = try TriangleMeshDistanceField(
            mesh: SurfaceMesh(vertices: vertices, normals: [], triangles: triangles), buildsSurfaceGrid: false,
            discardedDegenerateTriangles: mesh.triangles.count - usable.count)

        let queries = TriangleMeshCookingQueries(field)

        // Each worker owns a disjoint Z slice of this temporary buffer.
        let distances = Array<Float>(unsafeUninitializedCapacity: count) { buffer, initialized in
            let storage = GridStorage(base: buffer.baseAddress!)
            DispatchQueue.concurrentPerform(iterations: dims.z) { z in
                for y in 0..<dims.y {
                    for x in 0..<dims.x {
                        let p = origin + voxel * F3(Float(x), Float(y), Float(z))
                        let index = x + dims.x * (y + dims.y * z)
                        storage.base.advanced(by: index).initialize(to: queries.distance(p))
                    }
                }
            }
            initialized = count
        }
        guard distances.allSatisfy(\.isFinite) else { throw CookingError.invalidDistance }

        // Sample triangle interiors as well as vertices. A large planar face
        // must detect a small feature meeting it away from its vertices.
        let spacing = max(2 * voxel, size.max() / 48)
        let cellSize = spacing * 0.5
        var seen: Set<SIMD4<Int32>> = []
        var surface: [F3] = []
        func sampleKey(_ p: F3, face: Int32) -> SIMD4<Int32> {
            let bin = (p / cellSize).rounded(.toNearestOrEven)
            return SIMD4(Int32(bin.x), Int32(bin.y), Int32(bin.z), face)
        }
        func faceBin(_ tri: SIMD3<Int32>) -> Int32 {
            let a = vertices[Int(tri.x)], b = vertices[Int(tri.y)], c = vertices[Int(tri.z)]
            let normal = simd_cross(b - a, c - a), magnitude = simd_abs(normal)
            let axis = magnitude.x >= max(magnitude.y, magnitude.z) ? 0 : (magnitude.y >= magnitude.z ? 1 : 2)
            return Int32(2 * axis + (normal[axis] < 0 ? 1 : 0))
        }
        let faces = field.triangles.map(faceBin)
        var used: Set<Int32> = []
        for (tri, face) in zip(field.triangles, faces) {
            for index in [tri.x, tri.y, tri.z] {
                let point = vertices[Int(index)]
                seen.insert(sampleKey(point, face: face))
                if used.insert(index).inserted { surface.append(point) }
            }
        }
        // Opposing sides can share a spatial cell without sharing a material surface.
        for (tri, face) in zip(field.triangles, faces) {
            let a = vertices[Int(tri.x)], b = vertices[Int(tri.y)], c = vertices[Int(tri.z)]
            let longest = max(simd_length(b - a), simd_length(c - b), simd_length(a - c))
            let steps = Int(ceilf(longest / spacing))
            if steps > 1 {
                for i in 0...steps {
                    for j in 0...(steps - i) {
                        let point = a + (Float(i) / Float(steps)) * (b - a) + (Float(j) / Float(steps)) * (c - a)
                        if seen.insert(sampleKey(point, face: face)).inserted { surface.append(point) }
                    }
                }
            }
        }
        guard surface.count < 1 << 29 else { throw CookingError.surfaceTooLarge }
        self.center = center
        self.size = size
        self.voxelSize = voxel
        self.dimensions = dims
        self.origin = origin
        self.distances = distances
        self.surface = surface
        self.supportVertexIndices = used.map(Int.init).sorted()
        self.vertices = field.vertices
        self.triangles = field.triangles.map { SIMD3<UInt32>(truncatingIfNeeded: $0) }
        self.spatialTriangleOrder = queries.spatialTriangleOrder
        self.topology = field.topology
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
        dimensions = source.dimensions
        distances = source.distances.map { $0 * scale }
        surface = source.surface.map { $0 * scale }
        supportVertexIndices = source.supportVertexIndices
        vertices = source.vertices.map { $0 * scale }
        triangles = source.triangles
        spatialTriangleOrder = source.spatialTriangleOrder
        topology = source.topology
    }

    /// Trilinear distance and its analytic gradient in the centred mesh frame.
    /// A query outside the cooked grid has no distance sample.
    public func sample(_ point: F3) -> (distance: Float, gradient: F3)? {
        let p = (point - origin) / voxelSize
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
        return (mix(z0, z1, f.z), F3(dx, dy, z1 - z0) / voxelSize)
    }

    private struct GridStorage: @unchecked Sendable {
        let base: UnsafeMutablePointer<Float>
    }
}

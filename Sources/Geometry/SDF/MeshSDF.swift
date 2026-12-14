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

    /// Brick-sparse narrow-band distance grid with a dense 2× coarse fallback.
    ///
    /// Fine samples are partitioned into `8×8×8` (`512` float32) bricks with zero
    /// corner duplication and full float32 precision. Cells strictly inside an active
    /// brick (`(b & 7) < 7`) read all 8 corners from a single contiguous 2 KB brick;
    /// cells on a brick's upper face fetch neighbor corners from adjacent active bricks
    /// (falling back to the 2× coarse grid only at the outer rim of the narrow band).
    /// Any fine node touching a cell in an empty brick stores the 2× coarse trilinear
    /// value so active/empty brick faces stay continuous. Empty bricks (`emptyBrick`)
    /// fall back to trilinear interpolation on the dense 2× coarse grid
    /// (`4 * brickDimensions + 1` samples at `2 * cellSize`), keeping signed distance
    /// and gradient valid everywhere inside the AABB.
    public struct SparseGrid: Sendable, Equatable {
        public static let brickSize = 8
        public static let coarseStride = 2
        public static let brickSampleCount = 512
        public static let emptyBrick: UInt32 = .max

        public let brickDimensions: SIMD3<Int>
        public let coarseDimensions: SIMD3<Int>
        /// Dense X-major coarse grid at `2 * cellSize`, same origin as the fine grid.
        public let coarseDistances: [Float]
        /// Flat X-major indirection table (`brickDimensions.x * brickDimensions.y * brickDimensions.z`).
        /// Either `emptyBrick` or an index `0..<activeBrickCount` into `brickDistances`.
        public let brickTable: [UInt32]
        /// Packed `8×8×8` X-major fine bricks (`activeBrickCount * 512` floats).
        public let brickDistances: [Float]

        public var activeBrickCount: Int { brickDistances.count / Self.brickSampleCount }
        public var totalBrickCount: Int { brickDimensions.x * brickDimensions.y * brickDimensions.z }
        /// Number of 32-bit words in the packed GPU layout: `[coarse | brickTable | bricks]`.
        public var packedWordCount: Int { coarseDistances.count + brickTable.count + brickDistances.count }

        public static func brickDimensions(for fineDimensions: SIMD3<Int>) -> SIMD3<Int> {
            SIMD3<Int>(
                (fineDimensions.x + brickSize - 1) / brickSize,
                (fineDimensions.y + brickSize - 1) / brickSize,
                (fineDimensions.z + brickSize - 1) / brickSize)
        }

        public static func coarseDimensions(for brickDimensions: SIMD3<Int>) -> SIMD3<Int> {
            brickDimensions &* (brickSize / coarseStride) &+ 1
        }

        public var isAllFinite: Bool {
            coarseDistances.allSatisfy(\.isFinite) && brickDistances.allSatisfy(\.isFinite)
        }

        public func scaled(by factor: Float) -> SparseGrid {
            SparseGrid(
                brickDimensions: brickDimensions,
                coarseDimensions: coarseDimensions,
                coarseDistances: coarseDistances.map { $0 * factor },
                brickTable: brickTable,
                brickDistances: brickDistances.map { $0 * factor })
        }

        /// Copies `[coarseDistances | brickTable (as UInt32 bit patterns) | brickDistances]`
        /// into `destination` (which must hold at least `packedWordCount * 4` bytes).
        public func copyPacked(to destination: UnsafeMutableRawBufferPointer) {
            let coarseBytes = coarseDistances.count * MemoryLayout<Float>.stride
            let tableBytes = brickTable.count * MemoryLayout<UInt32>.stride
            let brickBytes = brickDistances.count * MemoryLayout<Float>.stride
            precondition(destination.count >= coarseBytes + tableBytes + brickBytes)
            var offset = 0
            coarseDistances.withUnsafeBytes { src in
                if let base = src.baseAddress, !src.isEmpty {
                    destination.baseAddress!.advanced(by: offset).copyMemory(from: base, byteCount: src.count)
                }
                offset += src.count
            }
            brickTable.withUnsafeBytes { src in
                if let base = src.baseAddress, !src.isEmpty {
                    destination.baseAddress!.advanced(by: offset).copyMemory(from: base, byteCount: src.count)
                }
                offset += src.count
            }
            brickDistances.withUnsafeBytes { src in
                if let base = src.baseAddress, !src.isEmpty {
                    destination.baseAddress!.advanced(by: offset).copyMemory(from: base, byteCount: src.count)
                }
            }
        }

        /// Conservatively selects every `8×8×8` brick within `band` of the surface (and skips
        /// bricks strictly deeper than `interiorBand` inside solid interiors).
        /// Uses the 8 coarse corners for O(1) rejection of far-exterior and deep-interior bricks,
        /// then queries the triangle BVH (`hasTriangleWithin`) for tight AABB-to-mesh culling.
        static func selectActiveBricks(
            queries: TriangleMeshCookingQueries,
            origin: F3,
            coarseDistances: [Float],
            coarseDims: SIMD3<Int>,
            brickDims: SIMD3<Int>,
            cell: F3,
            band: Float,
            interiorBand: Float
        ) -> (table: [UInt32], activeBricks: [SIMD3<UInt32>]) {
            let brickCount = brickDims.x * brickDims.y * brickDims.z
            var table = [UInt32](repeating: emptyBrick, count: brickCount)
            var active: [SIMD3<UInt32>] = []
            let brickExtent = cell * Float(brickSize)
            let brickHalfDiag = 0.5 * simd_length(brickExtent)
            let paddedBand = band + simd_length(cell)
            let exteriorThreshold = paddedBand + brickHalfDiag
            let interiorReject = -(interiorBand + simd_length(cell) + brickHalfDiag)
            let cy = coarseDims.x
            let cz = coarseDims.x * coarseDims.y
            let coarsePerBrick = brickSize / coarseStride
            let halfCoarsePerBrick = coarsePerBrick / 2
            for bz in 0..<brickDims.z {
                for by in 0..<brickDims.y {
                    for bx in 0..<brickDims.x {
                        // Coarse grid has `coarsePerBrick` cells per 8-cell brick, so
                        // `(coarsePerBrick * b + halfCoarsePerBrick)` is the exact centre of brick `b`.
                        let cx = coarsePerBrick * bx + halfCoarsePerBrick
                        let cyIdx = coarsePerBrick * by + halfCoarsePerBrick
                        let czIdx = coarsePerBrick * bz + halfCoarsePerBrick
                        let dCenter = coarseDistances[cx + cy * cyIdx + cz * czIdx]
                        if dCenter > exteriorThreshold || dCenter < interiorReject {
                            continue
                        }
                        let brickLo = origin + brickExtent * F3(Float(bx), Float(by), Float(bz))
                        let brickHi = brickLo + brickExtent
                        if queries.hasTriangleWithin(paddedBand, of: brickLo, brickHi) {
                            let flat = bx + brickDims.x * (by + brickDims.y * bz)
                            table[flat] = UInt32(active.count)
                            active.append(SIMD3<UInt32>(UInt32(bx), UInt32(by), UInt32(bz)))
                        }
                    }
                }
            }
            return (table, active)
        }
    }

    public let center: F3
    public let size: F3
    public let origin: F3
    /// The largest cell side; `cellSize` holds every axis (the bounds layout has per-axis cells).
    public let voxelSize: Float
    public let cellSize: F3
    public let dimensions: SIMD3<Int>
    /// Brick-sparse narrow-band grid with dense 2× coarse fallback. Distances are negative inside the mesh.
    public let sparseGrid: SparseGrid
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

        // The GPU cooks the sparse grid (MeshSDFGPUCook); the CPU cook is the fallback without one.
        // Keep the fine narrow band tight (2 voxels) so large speculative padding stays on the
        // 2× coarse grid without inflating brick occupancy.
        let narrowBand = 2 * voxel
        let sparseGrid = MeshSDFGPUCook.sparseGrid(
            field: field, queries: queries, origin: origin, cell: cell, dims: dims,
            band: narrowBand, interiorBand: narrowBand)
            ?? Self.cpuSparseGrid(
                queries: queries, origin: origin, cell: cell, dims: dims,
                band: narrowBand, interiorBand: narrowBand)
        guard sparseGrid.isAllFinite else { throw CookingError.invalidDistance }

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
        self.sparseGrid = sparseGrid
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
        sparseGrid = source.sparseGrid.scaled(by: scale)
        supportVertexIndices = source.supportVertexIndices
        vertices = source.vertices.map { $0 * scale }
        triangles = source.triangles
        spatialTriangleOrder = source.spatialTriangleOrder
        topology = source.topology
        contactEdges = source.contactEdges.map { ContactEdge(v0: $0.v0 * scale, v1: $0.v1 * scale, owned: $0.owned) }
    }

    /// Trilinear distance and its analytic gradient in the centred mesh frame.
    /// Uses the fine `8×8×8` brick when allocated, falling back to the 2× coarse grid otherwise.
    /// A query outside the cooked grid has no distance sample.
    public func sample(_ point: F3) -> (distance: Float, gradient: F3)? {
        let p = (point - origin) / cellSize
        let maximum = F3(Float(dimensions.x - 1), Float(dimensions.y - 1), Float(dimensions.z - 1))
        guard p.x >= 0, p.x <= maximum.x, p.y >= 0, p.y <= maximum.y, p.z >= 0, p.z <= maximum.z else {
            return nil
        }
        func mix(_ a: Float, _ b: Float, _ t: Float) -> Float { a + t * (b - a) }
        func trilinear(
            _ d000: Float, _ d100: Float, _ d010: Float, _ d110: Float,
            _ d001: Float, _ d101: Float, _ d011: Float, _ d111: Float,
            _ f: F3, _ invCell: F3
        ) -> (distance: Float, gradient: F3) {
            let z0y0 = mix(d000, d100, f.x), z0y1 = mix(d010, d110, f.x)
            let z1y0 = mix(d001, d101, f.x), z1y1 = mix(d011, d111, f.x)
            let z0 = mix(z0y0, z0y1, f.y), z1 = mix(z1y0, z1y1, f.y)
            let dx = mix(mix(d100 - d000, d110 - d010, f.y), mix(d101 - d001, d111 - d011, f.y), f.z)
            let dy = mix(z0y1 - z0y0, z1y1 - z1y0, f.z)
            return (mix(z0, z1, f.z), F3(dx, dy, z1 - z0) * invCell)
        }

        let b = SIMD3(min(Int(p.x), dimensions.x - 2), min(Int(p.y), dimensions.y - 2), min(Int(p.z), dimensions.z - 2))
        let bi = SIMD3(b.x >> 3, b.y >> 3, b.z >> 3)
        let brickDims = sparseGrid.brickDimensions
        let coarseDims = sparseGrid.coarseDimensions
        let cy = coarseDims.x, cz = cy * coarseDims.y
        let coarse = sparseGrid.coarseDistances

        func sampleCoarseValue(_ cp: F3) -> Float {
            let cb = SIMD3(
                min(Int(cp.x), coarseDims.x - 2),
                min(Int(cp.y), coarseDims.y - 2),
                min(Int(cp.z), coarseDims.z - 2))
            let cf = cp - F3(Float(cb.x), Float(cb.y), Float(cb.z))
            let ci = cb.x + cy * cb.y + cz * cb.z
            let z0y0 = mix(coarse[ci], coarse[ci + 1], cf.x)
            let z0y1 = mix(coarse[ci + cy], coarse[ci + cy + 1], cf.x)
            let z1y0 = mix(coarse[ci + cz], coarse[ci + cz + 1], cf.x)
            let z1y1 = mix(coarse[ci + cz + cy], coarse[ci + cz + cy + 1], cf.x)
            return mix(mix(z0y0, z0y1, cf.y), mix(z1y0, z1y1, cf.y), cf.z)
        }

        let brickFlat = bi.x + brickDims.x * (bi.y + brickDims.y * bi.z)
        let brickId = sparseGrid.brickTable[brickFlat]
        if brickId != SparseGrid.emptyBrick {
            let f = p - F3(Float(b.x), Float(b.y), Float(b.z))
            let l = SIMD3(b.x & 7, b.y & 7, b.z & 7)
            let bricks = sparseGrid.brickDistances
            if l.x < 7 && l.y < 7 && l.z < 7 {
                let i = Int(brickId) * SparseGrid.brickSampleCount + l.x + 8 * (l.y + 8 * l.z)
                return trilinear(
                    bricks[i], bricks[i + 1], bricks[i + 8], bricks[i + 9],
                    bricks[i + 64], bricks[i + 65], bricks[i + 72], bricks[i + 73],
                    f, 1 / cellSize)
            }
            func fineCorner(_ gx: Int, _ gy: Int, _ gz: Int) -> Float {
                let cbi = SIMD3(gx >> 3, gy >> 3, gz >> 3)
                let cid = sparseGrid.brickTable[cbi.x + brickDims.x * (cbi.y + brickDims.y * cbi.z)]
                if cid != SparseGrid.emptyBrick {
                    let idx = Int(cid) * SparseGrid.brickSampleCount + (gx & 7) + 8 * ((gy & 7) + 8 * (gz & 7))
                    return bricks[idx]
                }
                return sampleCoarseValue(F3(Float(gx), Float(gy), Float(gz)) * (1 / Float(SparseGrid.coarseStride)))
            }
            return trilinear(
                fineCorner(b.x, b.y, b.z), fineCorner(b.x + 1, b.y, b.z),
                fineCorner(b.x, b.y + 1, b.z), fineCorner(b.x + 1, b.y + 1, b.z),
                fineCorner(b.x, b.y, b.z + 1), fineCorner(b.x + 1, b.y, b.z + 1),
                fineCorner(b.x, b.y + 1, b.z + 1), fineCorner(b.x + 1, b.y + 1, b.z + 1),
                f, 1 / cellSize)
        }

        let cp = p * (1 / Float(SparseGrid.coarseStride))
        let cb = SIMD3(
            min(Int(cp.x), coarseDims.x - 2),
            min(Int(cp.y), coarseDims.y - 2),
            min(Int(cp.z), coarseDims.z - 2))
        let cf = cp - F3(Float(cb.x), Float(cb.y), Float(cb.z))
        let ci = cb.x + cy * cb.y + cz * cb.z
        return trilinear(
            coarse[ci], coarse[ci + 1], coarse[ci + cy], coarse[ci + cy + 1],
            coarse[ci + cz], coarse[ci + cz + 1], coarse[ci + cz + cy], coarse[ci + cz + cy + 1],
            cf, 1 / (cellSize * Float(SparseGrid.coarseStride)))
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

    /// Two-stage CPU cook of a brick-sparse grid: dense 2× coarse grid first, then only active `8×8×8` bricks.
    static func cpuSparseGrid(
        queries: TriangleMeshCookingQueries,
        origin: F3,
        cell: F3,
        dims: SIMD3<Int>,
        band: Float,
        interiorBand: Float? = nil
    ) -> SparseGrid {
        let brickDims = SparseGrid.brickDimensions(for: dims)
        let coarseDims = SparseGrid.coarseDimensions(for: brickDims)
        let coarseCell = cell * Float(SparseGrid.coarseStride)
        let coarseDistances = cpuDistances(queries: queries, origin: origin, cell: coarseCell, dims: coarseDims)
        let (table, activeBricks) = SparseGrid.selectActiveBricks(
            queries: queries, origin: origin, coarseDistances: coarseDistances,
            coarseDims: coarseDims, brickDims: brickDims, cell: cell,
            band: band, interiorBand: interiorBand ?? band)
        let totalSamples = activeBricks.count * SparseGrid.brickSampleCount
        let strideY = coarseDims.x
        let strideZ = coarseDims.x * coarseDims.y
        @inline(__always)
        func sampleCoarseNode(_ gx: Int, _ gy: Int, _ gz: Int) -> Float {
            let cx = gx >> 1, cy = gy >> 1, cz = gz >> 1
            let fx = Float(gx & 1) * 0.5, fy = Float(gy & 1) * 0.5, fz = Float(gz & 1) * 0.5
            let base = cx + strideY * cy + strideZ * cz
            let d000 = coarseDistances[base]
            let d100 = coarseDistances[base + 1]
            let d010 = coarseDistances[base + strideY]
            let d110 = coarseDistances[base + strideY + 1]
            let d001 = coarseDistances[base + strideZ]
            let d101 = coarseDistances[base + strideZ + 1]
            let d011 = coarseDistances[base + strideZ + strideY]
            let d111 = coarseDistances[base + strideZ + strideY + 1]
            let z0 = (d000 + (d100 - d000) * fx) * (1 - fy) + (d010 + (d110 - d010) * fx) * fy
            let z1 = (d001 + (d101 - d001) * fx) * (1 - fy) + (d011 + (d111 - d011) * fx) * fy
            return z0 + (z1 - z0) * fz
        }
        let brickDistances = Array<Float>(unsafeUninitializedCapacity: totalSamples) { buffer, initialized in
            if totalSamples > 0 {
                let storage = GridStorage(base: buffer.baseAddress!)
                DispatchQueue.concurrentPerform(iterations: activeBricks.count) { brickIndex in
                    let bi = activeBricks[brickIndex]
                    let bx = Int(bi.x), by = Int(bi.y), bz = Int(bi.z)
                    let baseX = bx * SparseGrid.brickSize
                    let baseY = by * SparseGrid.brickSize
                    let baseZ = bz * SparseGrid.brickSize
                    let outBase = brickIndex * SparseGrid.brickSampleCount
                    for lz in 0..<SparseGrid.brickSize {
                        let z0 = (lz == 0 && bz > 0) ? (bz - 1) : bz
                        for ly in 0..<SparseGrid.brickSize {
                            let y0 = (ly == 0 && by > 0) ? (by - 1) : by
                            for lx in 0..<SparseGrid.brickSize {
                                let x0 = (lx == 0 && bx > 0) ? (bx - 1) : bx
                                var touchesEmpty = false
                                for nz in z0...bz where !touchesEmpty {
                                    for ny in y0...by where !touchesEmpty {
                                        for nx in x0...bx where !touchesEmpty {
                                            if table[nx + brickDims.x * (ny + brickDims.y * nz)] == SparseGrid.emptyBrick {
                                                touchesEmpty = true
                                            }
                                        }
                                    }
                                }
                                let gx = baseX + lx, gy = baseY + ly, gz = baseZ + lz
                                let value: Float
                                if touchesEmpty {
                                    value = sampleCoarseNode(gx, gy, gz)
                                } else {
                                    let p = origin + cell * F3(Float(gx), Float(gy), Float(gz))
                                    value = queries.distance(p)
                                }
                                let local = lx + SparseGrid.brickSize * (ly + SparseGrid.brickSize * lz)
                                storage.base.advanced(by: outBase + local).initialize(to: value)
                            }
                        }
                    }
                }
            }
            initialized = totalSamples
        }
        return SparseGrid(
            brickDimensions: brickDims,
            coarseDimensions: coarseDims,
            coarseDistances: coarseDistances,
            brickTable: table,
            brickDistances: brickDistances)
    }
}

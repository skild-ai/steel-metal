import simd
import SteelCore
import SteelMetal

/// A regular grid of surface elevations in metres, centered in the local XY plane.
/// Columns run along X, rows along Y. Each cell is split along its lower-left to upper-right diagonal.
public struct SceneHeightfield: Sendable, Equatable {
    public private(set) var rows: Int
    public private(set) var columns: Int
    public private(set) var halfExtents: SIMD2<Float>
    public private(set) var heights: [Float]

    public init(rows: Int, columns: Int, halfExtents: SIMD2<Float>, heights: [Float]) throws {
        self.rows = rows
        self.columns = columns
        self.halfExtents = halfExtents
        self.heights = heights
        try validate()
    }

    func scaled(by factor: Float) -> SceneHeightfield {
        var field = self
        field.halfExtents *= factor
        field.heights = heights.map { $0 * factor }
        return field
    }

    func validate() throws {
        let (count, overflow) = rows.multipliedReportingOverflow(by: columns)
        guard rows >= 2, columns >= 2, !overflow, count <= Int(UInt32.max), count == heights.count else {
            throw SceneDescriptionError("heightfield", "requires at least 2 rows and columns and one elevation per grid point")
        }
        guard halfExtents.min() > 0, halfExtents.x.isFinite, halfExtents.y.isFinite,
              heights.allSatisfy(\.isFinite) else {
            throw SceneDescriptionError("heightfield", "extents must be positive and elevations and extents finite")
        }
    }

    public func contactGrid(frame: Transform) -> SteelTerrainContactGrid {
        SteelTerrainContactGrid(lower: SIMD3(-halfExtents, heights.min()!), upper: SIMD3(halfExtents, heights.max()!), frame: frame)
    }

    private func point(_ index: Int) -> SIMD3<Float> {
        let xy = SIMD2<Float>(Float(index % columns) / Float(columns - 1), Float(index / columns) / Float(rows - 1))
        return SIMD3((2 * xy - 1) * halfExtents, heights[index])
    }

    private func triangles(_ visit: (Int, Int, Int) -> Void) {
        for row in 0..<(rows - 1) {
            for col in 0..<(columns - 1) {
                let a = row * columns + col, b = a + 1, c = b + columns, d = a + columns
                visit(a, b, c)
                visit(a, c, d)
            }
        }
    }

    public var surface: TriangleMesh {
        var indices: [SIMD3<UInt32>] = []
        triangles { indices.append(SIMD3(UInt32($0), UInt32($1), UInt32($2))) }
        return TriangleMesh(positions: heights.indices.map(point), triangles: indices, flatShaded: true)
    }

    /// Newton gives each triangle a one-metre extrusion along local -Z. Center each leaf so
    /// bounds, support directions and feature IDs remain local to the cell.
    public func forEachPrism(_ visit: (SIMD3<Float>, ConvexHull) -> Void) {
        let down = SIMD3<Float>(0, 0, -1)
        triangles { i, j, k in
            let a = point(i), b = point(j), c = point(k)
            let center = a + ((b - a) + (c - a)) / 3 + down / 2
            let rim = [a - center, b - center, c - center]
            let points = rim + rim.map { $0 + down }
            let faces: [[Int]] = [[0, 1, 2], [5, 4, 3], [0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 3, 0]]
            let planes = faces.map { face -> SIMD4<Float> in
                let v = points[face[0]]
                let n = simd_normalize(simd_cross(points[face[1]] - v, points[face[2]] - v))
                return SIMD4(n, simd_dot(n, v))
            }
            visit(center, ConvexHull(vertices: points, facePlanes: planes, faceStart: [0, 3, 6, 10, 14, 18],
                                     faceVertices: faces.joined().map(UInt32.init)))
        }
    }
}

extension SceneDescription {
    /// Retain the authored shape index for its first leaf and fan each shape filter out to
    /// every component. Each collision leaf has a distinct, deterministic solver feature space.
    func expandingHeightfields() throws -> SceneDescription {
        guard shapes.contains(where: { if case .heightfield = $0.geometry { return true }; return false }) else { return self }
        try validate()
        var expanded = self
        var extra: [Int: Range<Int>] = [:]
        for index in shapes.indices { expanded.shapes[index].sourceShape = index }
        for (index, shape) in shapes.enumerated() {
            guard case .heightfield(let field) = shape.geometry else { continue }
            var first = true
            let start = expanded.shapes.count
            let grid = field.contactGrid(frame: shape.pose.transform)
            field.forEachPrism { center, hull in
                var piece = expanded.shapes[index]
                piece.sourceShape = index
                piece.terrainContactGrid = grid
                piece.geometry = .convexHull(hull)
                piece.pose.position = shape.pose.act(SIMD3<Double>(center))
                if first { expanded.shapes[index] = piece; first = false } else { expanded.shapes.append(piece) }
            }
            extra[index] = start..<expanded.shapes.count
        }
        for pair in excludedShapePairs {
            for a in [pair.a] + Array(extra[pair.a] ?? 0..<0) {
                for b in [pair.b] + Array(extra[pair.b] ?? 0..<0) where a != pair.a || b != pair.b {
                    expanded.excludedShapePairs.append(ShapePair(a, b))
                }
            }
        }
        return expanded
    }
}

extension ColoredSceneInput {
    /// Append a heightfield through the same triangle supports used by the serial collision producer.
    public mutating func appendHeightfield(_ field: SceneHeightfield, shape: Shape) throws {
        try field.validate()
        let frame = simd_quatd(vector: shape.pose.rotation)
        let source = shape.sourceShape ?? shapes.count
        let grid = field.contactGrid(frame: Transform(position: SIMD3<Float>(shape.pose.position),
            rotation: simd_quatf(vector: SIMD4<Float>(shape.pose.rotation))))
        field.forEachPrism { center, hull in
            var piece = shape
            piece.geometry = .convexHull
            piece.sourceShape = source
            piece.terrainContactGrid = grid
            piece.pose.position += frame.act(SIMD3<Double>(center))
            piece.hull = addHull(vertices: hull.vertices, facePlanes: hull.facePlanes,
                                 faceStart: hull.faceStart, faceVertices: hull.faceVertices)
            shapes.append(piece)
        }
    }
}

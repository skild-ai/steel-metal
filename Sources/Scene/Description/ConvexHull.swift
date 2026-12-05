// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd

/// A convex polyhedron in its shape's frame: vertices, outward face planes and counter-clockwise
/// face polygons (coplanar triangles merged). Build one from points with `ConvexHull(points:)`.
public struct ConvexHull: Sendable, Equatable {
    /// Vertex positions, m.
    public var vertices: [SIMD3<Float>]
    /// One plane per face: outward unit normal (xyz) and offset (w), `dot(n, x) == w` on the face.
    public var facePlanes: [SIMD4<Float>]
    /// CSR starts into `faceVertices` (`faceCount + 1` entries).
    public var faceStart: [UInt32]
    /// Vertex indices of every face polygon, counter-clockwise seen from outside.
    public var faceVertices: [UInt32]

    public init(vertices: [SIMD3<Float>], facePlanes: [SIMD4<Float>], faceStart: [UInt32], faceVertices: [UInt32]) {
        self.vertices = vertices
        self.facePlanes = facePlanes
        self.faceStart = faceStart
        self.faceVertices = faceVertices
    }

    /// The convex hull of `points` (Quickhull, `ConvexHullBuilder`).
    public init(points: [SIMD3<Float>]) throws {
        self = try ConvexHullBuilder.hull(of: points)
    }

    /// Preserve complete indexed faces. Point clouds and incomplete face tables need a new boundary.
    package func collisionBoundary() throws -> Self {
        guard facePlanes.count >= 4, faceStart.count == facePlanes.count + 1,
            faceStart.first == 0, faceStart.last.map(Int.init) == faceVertices.count,
            zip(faceStart, faceStart.dropFirst()).allSatisfy({ Int($1) - Int($0) >= 3 }),
            faceVertices.allSatisfy({ Int($0) < vertices.count })
        else { return try Self(points: vertices) }
        return self
    }

    public var faceCount: Int { max(faceStart.count - 1, 0) }

    /// The vertex indices of face `f`.
    public func face(_ f: Int) -> ArraySlice<UInt32> { faceVertices[Int(faceStart[f])..<Int(faceStart[f + 1])] }

    /// Triangle fans of the face polygons, for drawing.
    public var triangles: [SIMD3<UInt32>] {
        var out: [SIMD3<UInt32>] = []
        for f in 0..<faceCount {
            let corners = Array(face(f))
            guard corners.count >= 3 else { continue }
            for i in 1..<(corners.count - 1) { out.append(SIMD3(corners[0], corners[i], corners[i + 1])) }
        }
        return out
    }

    /// Volume, centroid and inertia about the centroid (row-major, unit density) of the solid hull.
    public var massProperties: (volume: Double, centroid: SIMD3<Double>, inertia: [Double]) {
        MassProperties.of(vertices: vertices.map(SIMD3<Double>.init), triangles: triangles)
    }
}

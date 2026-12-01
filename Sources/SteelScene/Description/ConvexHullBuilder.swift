// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import SteelCore

public typealias ConvexHullError = SteelCore.ConvexHullError

/// Convex hulls of point sets (`ConvexHull`: vertices, outward
/// face planes, counter-clockwise face polygons with coplanar triangles merged).
///
/// The algorithm is Quickhull (Barber, Dobkin and Huhdanpaa 1996): an initial tetrahedron from
/// extreme points, then repeatedly the farthest point outside a face is added, the faces it sees are
/// removed and the horizon is joined to it. Arithmetic is in Double. Points within
/// `tolerance` of the current hull count as inside, so near-coplanar noise (float meshes) does not
/// create slivers; coplanar triangles whose normals agree to `1e-6` (cosine) are merged into one
/// polygon.
public enum ConvexHullBuilder {
    /// The hull of `points`. Throws `ConvexHullError` for fewer than four points, non-finite
    /// coordinates, or points that span no volume.
    ///
    /// - Parameter tolerance: distance below which a point counts as on the hull; default
    ///   `1e-7` times the bounding box diagonal (float data rounding).
    public static func hull(of points: [SIMD3<Float>], tolerance: Double? = nil) throws -> ConvexHull {
        try hull(of: points.map { SIMD3<Double>($0) }, tolerance: tolerance)
    }

    /// The hull of `points` (Double precision input).
    public static func hull(of points: [SIMD3<Double>], tolerance: Double? = nil) throws -> ConvexHull {
        guard points.count >= 4 else {
            throw ConvexHullError.invalidInput("\(points.count) points; a hull needs at least four")
        }
        guard points.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
            throw ConvexHullError.invalidInput("a point has a non-finite coordinate")
        }
        var builder = Quickhull(points: points, tolerance: tolerance)
        try builder.run()
        let p = builder.polygons()
        return ConvexHull(vertices: p.vertices, facePlanes: p.planes, faceStart: p.starts, faceVertices: p.indices)
    }

    /// A hull of at most `maxVertices` vertices that approximates `hull` from inside: the support
    /// points of `hull` along evenly spread directions (plus the six axis extremes), hulled again.
    /// Returns the hull unchanged when it is small enough.
    ///
    /// `deviation` is the largest distance by which a vertex of the original hull lies outside the
    /// reduced one (0 when nothing was removed).
    public static func reduced(
        _ hull: ConvexHull, maxVertices: Int
    ) throws
        -> (hull: ConvexHull, deviation: Double)
    {
        precondition(maxVertices >= 8, "a reduced hull keeps at least 8 vertices")
        guard hull.vertices.count > maxVertices else { return (hull, 0) }
        let points = hull.vertices.map { SIMD3<Double>($0) }
        // The most directions whose distinct support points still fit the budget (binary search;
        // the count of distinct supports grows with the number of directions).
        var best = supportPoints(points, directionCount: 1)
        var lo = 1, hi = 8 * maxVertices
        while lo <= hi {
            let mid = (lo + hi) / 2
            let chosen = supportPoints(points, directionCount: mid)
            if chosen.count <= maxVertices {
                if chosen.count > best.count { best = chosen }
                lo = mid + 1
            } else {
                hi = mid - 1
            }
        }
        if best.count < 4 { best = supportPoints(points, directionCount: 4) }
        let reduced = try Self.hull(of: best.map { points[$0] })
        var deviation = 0.0
        for p in points {
            for plane in reduced.facePlanes {
                let n = SIMD3<Double>(Double(plane.x), Double(plane.y), Double(plane.z))
                deviation = max(deviation, simd_dot(n, p) - Double(plane.w))
            }
        }
        return (reduced, deviation)
    }

    /// Indices of the points extreme along `directionCount` directions spread over the sphere
    /// (a Fibonacci lattice) and the six axis directions, in first-found order without repeats.
    static func supportPoints(_ points: [SIMD3<Double>], directionCount: Int) -> [Int] {
        var directions: [SIMD3<Double>] = [
            SIMD3(1, 0, 0), SIMD3(-1, 0, 0), SIMD3(0, 1, 0),
            SIMD3(0, -1, 0), SIMD3(0, 0, 1), SIMD3(0, 0, -1),
        ]
        let golden = Double.pi * (3 - 5.0.squareRoot())
        for i in 0..<directionCount {
            let z = 1 - 2 * (Double(i) + 0.5) / Double(directionCount)
            let r = (1 - z * z).squareRoot()
            let a = golden * Double(i)
            directions.append(SIMD3(r * cos(a), r * sin(a), z))
        }
        var seen = Set<Int>()
        var out: [Int] = []
        for d in directions {
            var best = 0
            var bestValue = -Double.infinity
            for (i, p) in points.enumerated() {
                let v = simd_dot(p, d)
                if v > bestValue {
                    bestValue = v
                    best = i
                }
            }
            if seen.insert(best).inserted { out.append(best) }
        }
        return out
    }
}

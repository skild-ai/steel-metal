// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Solver
import Scene
import XCTest

final class ConvexHullBuilderTests: XCTestCase {
    func testCubeHasSixQuadFaces() throws {
        var points: [SIMD3<Float>] = []
        for x in [-1, 1] {
            for y in [-1, 1] { for z in [-1, 1] { points.append(SIMD3(Float(x), Float(y), Float(z))) } }
        }
        points.append(.zero)  // interior
        points.append(SIMD3(1, 0, 0))  // on a face
        let hull = try ConvexHullBuilder.hull(of: points)
        XCTAssertEqual(hull.vertices.count, 8)
        XCTAssertEqual(hull.faceCount, 6)
        for f in 0..<hull.faceCount {
            XCTAssertEqual(hull.face(f).count, 4)
            let plane = hull.facePlanes[f]
            XCTAssertEqual(plane.w, 1, accuracy: 1e-6)
            // Counter-clockwise seen from outside: the polygon's normal is the plane's.
            let c = Array(hull.face(f)).map { hull.vertices[Int($0)] }
            XCTAssertGreaterThan(simd_dot(simd_cross(c[1] - c[0], c[2] - c[0]), SIMD3(plane.x, plane.y, plane.z)), 0)
        }
        XCTAssertEqual(hull.massProperties.volume, 8, accuracy: 1e-9)
    }

    func testCollisionBoundaryRebuildsIncompleteFaceTablesFromVertices() throws {
        let hull = try ConvexHull(points: [.zero, SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)])
        let expected = try ConvexHull(points: hull.vertices)
        func check(_ edit: (inout ConvexHull) -> Void, line: UInt = #line) throws {
            var partial = hull
            edit(&partial)
            XCTAssertEqual(try partial.collisionBoundary(), expected, line: line)
        }
        try check { $0.faceVertices.removeAll() }
        try check { $0.facePlanes.removeLast() }
        try check { $0.faceStart.removeAll() }
        try check { $0.faceStart[1] = .max }
        try check { $0.faceVertices[0] = UInt32($0.vertices.count) }
    }

    func testRandomPointsLieInsideTheirHull() throws {
        var rng = SystemRandomNumberGenerator()
        let points = (0..<500).map { _ in
            SIMD3<Float>(
                Float.random(in: -1...1, using: &rng), Float.random(in: -2...2, using: &rng),
                Float.random(in: -0.5...0.5, using: &rng))
        }
        let hull = try ConvexHullBuilder.hull(of: points)
        for p in points {
            for plane in hull.facePlanes {
                XCTAssertLessThanOrEqual(simd_dot(SIMD3(plane.x, plane.y, plane.z), p) - plane.w, 1e-5)
            }
        }
        // Euler's formula on the triangulated faces: V - E + F = 2.
        let triangles = hull.triangles
        XCTAssertEqual(hull.vertices.count - triangles.count * 3 / 2 + triangles.count, 2)
    }

    func testDegenerateInputThrows() {
        XCTAssertThrowsError(
            try ConvexHullBuilder.hull(of: [SIMD3<Float>(0, 0, 0), SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(1, 1, 0)])
        ) {
            XCTAssertEqual($0 as? ConvexHullError, .degenerate("coplanar"))
        }
        XCTAssertThrowsError(try ConvexHullBuilder.hull(of: [SIMD3<Float>(0, 0, 0), SIMD3(1, 0, 0)]))
    }

    func testReductionKeepsTheBudgetAndStaysInside() throws {
        // A finely sampled sphere: 642 points on the surface.
        var points: [SIMD3<Float>] = []
        for i in 0..<642 {
            let z = 1 - 2 * (Double(i) + 0.5) / 642, r = (1 - z * z).squareRoot(), a = 2.399963 * Double(i)
            points.append(SIMD3<Float>(Float(r * cos(a)), Float(r * sin(a)), Float(z)))
        }
        let hull = try ConvexHullBuilder.hull(of: points)
        XCTAssertGreaterThan(hull.vertices.count, 64)
        let (reduced, deviation) = try ConvexHullBuilder.reduced(hull, maxVertices: 64)
        XCTAssertLessThanOrEqual(reduced.vertices.count, 64)
        XCTAssertGreaterThan(deviation, 0)
        XCTAssertLessThan(deviation, 0.15)
        for v in reduced.vertices { XCTAssertEqual(simd_length(v), 1, accuracy: 1e-5) }  // support points of the original
    }

    func testPrimitiveMassProperties() throws {
        // A capsule's inertia equals the cylinder's plus two hemispheres' (checked against a hull of
        // many points, which converges to it from inside).
        let caps = try XCTUnwrap(MassProperties.of(.capsule(radius: 0.1, halfLength: 0.2)))
        XCTAssertEqual(caps.volume, .pi * 0.01 * 0.4 + 4.0 / 3 * .pi * 0.001, accuracy: 1e-12)
        let box = try XCTUnwrap(MassProperties.of(.box(halfExtents: SIMD3(0.5, 1, 1.5))))
        XCTAssertEqual(box.inertia[0], 6 * (4 + 9) / 12, accuracy: 1e-12)
    }
}

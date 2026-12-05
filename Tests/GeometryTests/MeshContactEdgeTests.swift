// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import XCTest
import simd
import Utils
@testable import Geometry

/// Mesh-mesh contact inputs: the contact-edge selection and the bounds-fitted SDF grid.
final class MeshContactEdgeTests: XCTestCase {
    private struct Fixture: Decodable {
        struct Mesh: Decodable {
            let name: String
            let vertices: [[Float]]
            let triangles: [[Int]]
            let edges: [[Int]]
        }
        let meshes: [Mesh]
    }

    /// Reference edge lists (0.1 degree dihedral filter, fully concave filter) for a star prism (concave vertical edges), a grooved bar and a box with split
    /// vertices and a degenerate triangle: same edges, same order, same orientation.
    func testContactEdgesMatchReference() throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/contact-edges.json")
        let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
        XCTAssertEqual(fixture.meshes.count, 3)
        for mesh in fixture.meshes {
            let vertices = mesh.vertices.map { SIMD3<Double>(Double($0[0]), Double($0[1]), Double($0[2])) }
            let triangles = mesh.triangles.map { SIMD3<UInt32>(UInt32($0[0]), UInt32($0[1]), UInt32($0[2])) }
            let ours = MeshContactEdges.edges(vertices: vertices, triangles: triangles).edges
            let theirs = mesh.edges.map { SIMD2<UInt32>(UInt32($0[0]), UInt32($0[1])) }
            XCTAssertEqual(ours, theirs, mesh.name)
        }
    }

    /// The cooked field carries the edges without Newton's concave filter (pocket floors keep
    /// their edges), in the centred frame, with unique endpoint owners.
    func testMeshSDFCooksContactEdges() throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("Fixtures/contact-edges.json")
        let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
        let star = try XCTUnwrap(fixture.meshes.first { $0.name == "star_prism" })
        let mesh = SurfaceMesh(vertices: star.vertices.map { F3($0[0], $0[1], $0[2]) }, normals: [],
                               triangles: star.triangles.map { ($0[0], $0[1], $0[2]) })
        let field = try MeshSDF(mesh: mesh, resolution: 32, padding: 0.002)
        let unfiltered = MeshContactEdges.edges(
            vertices: star.vertices.map { SIMD3<Double>(Double($0[0]), Double($0[1]), Double($0[2])) },
            triangles: star.triangles.map { SIMD3<UInt32>(UInt32($0[0]), UInt32($0[1]), UInt32($0[2])) },
            concaveFilter: false).edges
        XCTAssertGreaterThanOrEqual(unfiltered.count, star.edges.count)
        XCTAssertEqual(field.contactEdges.count, unfiltered.count)
        var owned = Set<SIMD3<Float>>()
        for (edge, reference) in zip(field.contactEdges, unfiltered.map { [Int($0.x), Int($0.y)] }) {
            let a = star.vertices[reference[0]], b = star.vertices[reference[1]]
            XCTAssertEqual(simd_distance(edge.v0 + field.center, F3(a[0], a[1], a[2])), 0, accuracy: 1e-7)
            XCTAssertEqual(simd_distance(edge.v1 + field.center, F3(b[0], b[1], b[2])), 0, accuracy: 1e-7)
            for (bit, vertex) in [(UInt32(1), edge.v0), (UInt32(2), edge.v1)] where edge.owned & bit != 0 {
                XCTAssertTrue(owned.insert(vertex).inserted, "a vertex has one owner")
            }
        }
    }

    /// `MeshSDF(mesh:maxResolution:margin:)` fits the grid to the bounds: the domain is the
    /// bounds grown by the margin, `dims = ceil(extent / (longest / maxResolution)) + 1` and every axis
    /// divides its extent into `dims - 1` cells, so samples lie on the domain faces.
    func testBoundsGridLayout() throws {
        let size = F3(0.03, 0.017, 0.011), margin: Float = 0.004, maxResolution = 64
        let h = 0.5 * size
        let corners = (0..<8).map { i in F3(i & 1 == 0 ? -h.x : h.x, i & 2 == 0 ? -h.y : h.y, i & 4 == 0 ? -h.z : h.z) }
        // Outward-wound quads of the box, two triangles each.
        let quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        let mesh = SurfaceMesh(vertices: corners, normals: [],
                               triangles: quads.flatMap { [($0.0, $0.1, $0.2), ($0.0, $0.2, $0.3)] })
        let field = try MeshSDF(mesh: mesh, maxResolution: maxResolution, margin: margin)
        let extent = SIMD3<Double>(size) + 2 * Double(margin)
        let target = extent.max() / Double(maxResolution)
        let dims = SIMD3<Int>(Int((extent.x / target).rounded(.up)) + 1, Int((extent.y / target).rounded(.up)) + 1,
                              Int((extent.z / target).rounded(.up)) + 1)
        XCTAssertEqual(field.dimensions, dims)
        let cells = extent / SIMD3<Double>(Double(dims.x - 1), Double(dims.y - 1), Double(dims.z - 1))
        for axis in 0..<3 {
            XCTAssertEqual(Double(field.cellSize[axis]), cells[axis], accuracy: 1e-9)
        }
        XCTAssertEqual(field.voxelSize, field.cellSize.max())
        // The grid starts at the lower bound minus the margin (the field is centred on the box).
        for axis in 0..<3 {
            XCTAssertEqual(field.origin[axis], -0.5 * size[axis] - margin, accuracy: 1e-7)
        }
        // A sample on the +x face reads the exact distance, the trilinear blend sitting on grid nodes in x.
        let probe = F3(0.5 * size.x, 0, 0)
        let sample = try XCTUnwrap(field.sample(probe))
        XCTAssertEqual(sample.distance, 0, accuracy: 0.05 * field.voxelSize)
    }

    /// A flat mesh with no margin has a flat grid axis: no cells to divide, so cooking refuses it.
    func testFlatMeshWithoutMarginThrows() {
        let square = SurfaceMesh(vertices: [F3(0, 0, 0), F3(0.02, 0, 0), F3(0.02, 0.02, 0), F3(0, 0.02, 0)], normals: [],
                                 triangles: [(0, 1, 2), (0, 2, 3)])
        XCTAssertThrowsError(try MeshSDF(mesh: square, maxResolution: 32, margin: 0)) { error in
            guard case MeshSDF.CookingError.invalidSettings = error else { return XCTFail("\(error)") }
        }
        XCTAssertNoThrow(try MeshSDF(mesh: square, maxResolution: 32, margin: 0.002))
    }
}

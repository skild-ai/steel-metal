// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import XCTest
@testable import Geometry
import Utils

/// The GPU cook (MeshSDFGPUCook) against the CPU cook of the same grid.
final class MeshSDFGPUCookTests: XCTestCase {
    /// A torus around z: `major` x `minor` quads split into triangles. `open` removes a band of
    /// faces, leaving a mesh with a boundary, which the winding-number sign handles.
    private func torus(segments: Int = 48, rings: Int = 24, open: Bool = false) -> SurfaceMesh {
        var vertices: [F3] = []
        for i in 0..<segments {
            let u = 2 * Float.pi * Float(i) / Float(segments)
            for j in 0..<rings {
                let v = 2 * Float.pi * Float(j) / Float(rings)
                let r = 0.03 + 0.012 * cos(v)
                vertices.append(F3(r * cos(u), r * sin(u), 0.012 * sin(v)))
            }
        }
        var triangles: [(Int, Int, Int)] = []
        for i in 0..<segments where !(open && i < 4) {
            for j in 0..<rings {
                let a = i * rings + j, b = ((i + 1) % segments) * rings + j
                let c = ((i + 1) % segments) * rings + (j + 1) % rings, d = i * rings + (j + 1) % rings
                triangles += [(a, b, c), (a, c, d)]
            }
        }
        return SurfaceMesh(vertices: vertices, normals: [], triangles: triangles)
    }

    private func compare(_ mesh: SurfaceMesh, resolution: Int, expect method: TriangleMeshDistanceField.SignMethod) throws {
        let field = try TriangleMeshDistanceField(mesh: mesh, buildsSurfaceGrid: false)
        XCTAssertEqual(field.signMethod, method)
        let queries = TriangleMeshCookingQueries(field)
        let (lower, upper) = mesh.bounds()
        let voxel = (upper - lower).max() / Float(resolution)
        let dims = SIMD3<Int>(((upper - lower) / voxel).rounded(.up)) &+ 5
        let origin = lower - 2 * voxel
        let gpu = try XCTUnwrap(MeshSDFGPUCook.distances(field: field, queries: queries, origin: origin, cell: F3(repeating: voxel), dims: dims))
        let cpu = MeshSDF.cpuDistances(queries: queries, origin: origin, cell: F3(repeating: voxel), dims: dims)
        XCTAssertEqual(gpu.count, cpu.count)
        var worst: Float = 0, signs = 0
        for (g, c) in zip(gpu, cpu) {
            worst = max(worst, abs(g - c))
            // A voxel within rounding of the surface may take either sign.
            if (g < 0) != (c < 0) && min(abs(g), abs(c)) > 1e-6 { signs += 1 }
        }
        XCTAssertLessThan(worst, 1e-6, "largest GPU-CPU distance difference [m]")
        XCTAssertEqual(signs, 0, "voxels whose sign differs away from the surface")
    }

    func testClosedMeshMatchesTheCPUCook() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "needs Metal")
        try compare(torus(), resolution: 48, expect: .pseudonormal)
    }

    func testOpenMeshMatchesTheCPUCook() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "needs Metal")
        try compare(torus(open: true), resolution: 32, expect: .windingNumber)
    }

    func testCooksAFineGridQuickly() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "needs Metal")
        let started = Date()
        let field = try MeshSDF(mesh: torus(segments: 192, rings: 96), resolution: 256, padding: 0)
        let seconds = Date().timeIntervalSince(started)
        print("MeshSDF 256 cook: \(field.dimensions) voxels in \(String(format: "%.2f", seconds)) s")
        XCTAssertTrue(field.distances.allSatisfy(\.isFinite))
    }
}

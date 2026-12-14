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

    func testSparseCookMatchesCPUAndSavesMemory() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "needs Metal")
        let mesh = torus(segments: 48, rings: 24)
        let field = try TriangleMeshDistanceField(mesh: mesh, buildsSurfaceGrid: false)
        let queries = TriangleMeshCookingQueries(field)
        let (lower, upper) = mesh.bounds()
        let voxel = (upper - lower).max() / 64
        let dims = SIMD3<Int>(((upper - lower) / voxel).rounded(.up)) &+ 5
        let origin = lower - 2 * voxel
        let cell = F3(repeating: voxel)
        let band = 2 * voxel
        let gpu = try XCTUnwrap(MeshSDFGPUCook.sparseGrid(
            field: field, queries: queries, origin: origin, cell: cell, dims: dims, band: band))
        let cpu = MeshSDF.cpuSparseGrid(queries: queries, origin: origin, cell: cell, dims: dims, band: band)
        XCTAssertEqual(gpu.brickDimensions, cpu.brickDimensions)
        XCTAssertEqual(gpu.coarseDimensions, cpu.coarseDimensions)
        XCTAssertEqual(gpu.brickTable, cpu.brickTable)
        XCTAssertEqual(gpu.coarseDistances.count, cpu.coarseDistances.count)
        XCTAssertEqual(gpu.brickDistances.count, cpu.brickDistances.count)
        var worst: Float = 0
        for (g, c) in zip(gpu.coarseDistances, cpu.coarseDistances) { worst = max(worst, abs(g - c)) }
        for (g, c) in zip(gpu.brickDistances, cpu.brickDistances) { worst = max(worst, abs(g - c)) }
        XCTAssertLessThan(worst, 1e-6, "largest sparse GPU-CPU distance difference [m]")
        XCTAssertLessThan(gpu.activeBrickCount, gpu.totalBrickCount, "sparse grid should omit empty bricks")
    }

    func testCooksAFineGridQuickly() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "needs Metal")
        let started = Date()
        let field = try MeshSDF(mesh: torus(segments: 192, rings: 96), resolution: 256, padding: 0)
        let seconds = Date().timeIntervalSince(started)
        let denseWords = field.dimensions.x * field.dimensions.y * field.dimensions.z
        let ratio = Double(field.sparseGrid.packedWordCount) / Double(denseWords)
        print("MeshSDF 256 sparse cook: \(field.dimensions) dims, \(field.sparseGrid.activeBrickCount)/\(field.sparseGrid.totalBrickCount) bricks (\(String(format: "%.1f%%", ratio * 100)) of dense) in \(String(format: "%.2f", seconds)) s")
        XCTAssertTrue(field.sparseGrid.isAllFinite)
        XCTAssertLessThan(field.sparseGrid.activeBrickCount, field.sparseGrid.totalBrickCount / 2,
                          "256^3 torus should allocate fewer than half of its 8x8x8 bricks")
        XCTAssertLessThan(ratio, 0.65, "256^3 torus sparse SDF (2x coarse + active 8x8x8 bricks) should stay well below dense size")
    }

    func testSparseMatchesDenseInBandAndIsContinuousAcrossBrickFaces() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "needs Metal")
        let mesh = torus(segments: 48, rings: 24)
        let sdf = try MeshSDF(mesh: mesh, resolution: 64, padding: 0.01)
        let field = try TriangleMeshDistanceField(
            mesh: SurfaceMesh(vertices: sdf.vertices, normals: [], triangles: sdf.triangles.map { (Int($0.x), Int($0.y), Int($0.z)) }),
            buildsSurfaceGrid: false)
        let queries = TriangleMeshCookingQueries(field)
        let dense = try XCTUnwrap(MeshSDFGPUCook.distances(
            field: field, queries: queries, origin: sdf.origin, cell: sdf.cellSize, dims: sdf.dimensions))

        // 1) Inside the narrow band (|d| < 1.5 * voxel), sparse matches dense to float rounding.
        let bandLimit = 1.5 * sdf.voxelSize
        var inBandChecked = 0
        var maxInBandDiff: Float = 0
        for z in 1..<(sdf.dimensions.z - 1) {
            for y in 1..<(sdf.dimensions.y - 1) {
                for x in 1..<(sdf.dimensions.x - 1) {
                    let idx = x + sdf.dimensions.x * (y + sdf.dimensions.y * z)
                    let d = dense[idx]
                    if abs(d) < bandLimit {
                        let p = sdf.origin + sdf.cellSize * F3(Float(x), Float(y), Float(z))
                        let s = try XCTUnwrap(sdf.sample(p)).distance
                        maxInBandDiff = max(maxInBandDiff, abs(s - d))
                        inBandChecked += 1
                    }
                }
            }
        }
        XCTAssertGreaterThan(inBandChecked, 100)
        XCTAssertLessThan(maxInBandDiff, 1e-5, "sparse SDF must match dense cook inside the narrow band")

        // 2) Across every active/empty brick face (both lower and upper), distance must be C0-continuous.
        let bd = sdf.sparseGrid.brickDimensions
        let table = sdf.sparseGrid.brickTable
        let eps: Float = 1e-3
        var facesChecked = 0
        var maxJump: Float = 0
        for bz in 0..<bd.z {
            for by in 0..<bd.y {
                for bx in 0..<bd.x {
                    let cur = table[bx + bd.x * (by + bd.y * bz)] != MeshSDF.SparseGrid.emptyBrick
                    for axis in 0..<3 {
                        let nbx = bx + (axis == 0 ? 1 : 0)
                        let nby = by + (axis == 1 ? 1 : 0)
                        let nbz = bz + (axis == 2 ? 1 : 0)
                        guard nbx < bd.x, nby < bd.y, nbz < bd.z else { continue }
                        let nbr = table[nbx + bd.x * (nby + bd.y * nbz)] != MeshSDF.SparseGrid.emptyBrick
                        guard cur != nbr else { continue }
                        // Sample on both sides of the shared face at an odd fine coordinate (maximum coarse error).
                        var g = F3(Float(bx * 8 + 3), Float(by * 8 + 3), Float(bz * 8 + 3))
                        g[axis] = Float((axis == 0 ? nbx : (axis == 1 ? nby : nbz)) * 8)
                        var gMinus = g; gMinus[axis] -= eps
                        var gPlus = g; gPlus[axis] += eps
                        let pMinus = sdf.origin + sdf.cellSize * gMinus
                        let pPlus = sdf.origin + sdf.cellSize * gPlus
                        if let sMinus = sdf.sample(pMinus), let sPlus = sdf.sample(pPlus) {
                            // Continuity: |d(+eps) - d(-eps)| <= ~2 * eps * cellSize (since |grad d| <= 1).
                            let expected = 2 * eps * sdf.cellSize[axis]
                            let jump = max(0, abs(sPlus.distance - sMinus.distance) - expected * 1.5)
                            maxJump = max(maxJump, jump)
                            facesChecked += 1
                        }
                    }
                }
            }
        }
        XCTAssertGreaterThan(facesChecked, 20, "torus grid should have active/empty brick boundaries")
        XCTAssertLessThan(maxJump, 1e-4 * sdf.voxelSize, "active/empty brick faces must be C0-continuous")
    }
}

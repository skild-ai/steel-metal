import XCTest
import simd
@testable import SteelCore

// Quarantined from Tests/SteelCoreTests/IsosurfaceStuffingTests.swift: these tests need the
// Stanford armadillo demo asset, which is not in this repository (see Tests/Quarantine/README.md).
// To restore, append this extension to the kept file and add the asset.

extension IsosurfaceStuffingTests {
    private func armadillo() throws -> SurfaceMesh {
        let path = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/GPUSimDemos/Assets/classic/stanford-armadillo.obj").path
        let raw = try SurfaceMesh.load(path: path, upAxis: .z, normalPolicy: .preserveImported)
        let mesh = raw.withSmoothNormals()
        let (lo, hi) = mesh.bounds()
        let scale: Float = 0.10 / (hi - lo).max()
        return SurfaceMesh(vertices: mesh.vertices.map { ($0 - (lo + hi) * 0.5) * scale },
                           normals: mesh.normals, triangles: mesh.triangles)
    }

    /// The real asset through the production proxy path: a clustered
    /// 3,000-vertex decimation (no longer a closed manifold, so the field
    /// uses winding numbers) stuffed at plush scale must close, stay well
    /// shaped and keep the asset's volume.
    func testArmadilloProxyCage() throws {
        let scaled = try armadillo()
        let proxy = scaled.simplified(maxVertices: 3000)
        let field = try TriangleMeshDistanceField(mesh: proxy)
        XCTAssertGreaterThan(field.topology.boundaryEdges + field.topology.nonManifoldEdges
                             + field.topology.inconsistentlyWoundEdges, 0,
                             "the clustered proxy is expected to be imperfect")
        XCTAssertEqual(field.signMethod, .windingNumber)
        XCTAssertFalse(field.topology.orientationFlipped)
        var options = IsosurfaceStuffing.Options(spacing: 0.010)
        options.fieldOffset = -0.003
        let cage = try IsosurfaceStuffing.mesh(
            field: { field.signedDistance($0) }, bounds: proxy.bounds(), options: options)
        let angles = cage.dihedralRange()
        print("armadillo proxy h=0.010: nodes \(cage.nodes.count) tets \(cage.tets.count) "
            + "dihedral \(angles) volume \(cage.volume * 1e6) cm3")
        assertConforming(cage, "armadillo proxy")
        XCTAssertGreaterThan(angles.min, 8)
        XCTAssertLessThan(angles.max, 168)
        XCTAssertGreaterThan(cage.nodes.count, 300)
        XCTAssertGreaterThan(cage.volume * 1e6, 90, "cm3; the asset is about 100 cm3 at this size")
        XCTAssertLessThan(cage.volume * 1e6, 140)
    }

    /// The full-resolution asset (100k triangles) at three spacings; too
    /// slow unoptimised, run with `swift test -c release -Xswiftc -enable-testing`.
    func testArmadilloPlushCage() throws {
        try XCTSkipUnless(
            ProcessInfo.processInfo.environment["AVBD_MESHING_ASSET_TESTS"] != nil,
            "set AVBD_MESHING_ASSET_TESTS=1 (release build) to mesh the full-resolution armadillo")
        let scaled = try armadillo()
        let t0 = Date()
        let field = try TriangleMeshDistanceField(mesh: scaled)
        let t1 = Date()
        for (spacing, offset) in [(Float(0.010), Float(-0.003)), (0.008, -0.003), (0.006, -0.002)] {
            var options = IsosurfaceStuffing.Options(spacing: spacing)
            options.fieldOffset = offset
            let start = Date()
            let cage = try IsosurfaceStuffing.mesh(field: { field.signedDistance($0) },
                                               bounds: scaled.bounds(), options: options)
            let angles = cage.dihedralRange()
            print(String(format: "armadillo h=%.3f offset=%.3f: nodes %d tets %d boundary %d dihedral %.1f..%.1f volume %.1f cm3 mesh %.2fs (field %.2fs)",
                         spacing, offset, cage.nodes.count, cage.tets.count, cage.boundaryFaces.count,
                         angles.min, angles.max, cage.volume * 1e6, Date().timeIntervalSince(start),
                         t1.timeIntervalSince(t0)))
            assertConforming(cage, "armadillo h=\(spacing)")
            XCTAssertGreaterThan(angles.min, 8)
            XCTAssertLessThan(angles.max, 168)
        }
    }
}

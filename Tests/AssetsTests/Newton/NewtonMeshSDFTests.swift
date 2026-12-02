// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import XCTest
@testable import Assets
import Geometry
import Scene
@testable import Solver

final class NewtonMeshSDFTests: XCTestCase {
    /// Builds a closed, non-convex U-shaped trough mesh (floor + two raised walls) whose convex
    /// hull bridges the top of the walls at z = 0.25, while the true floor inside the channel
    /// sits at z = 0.05.
    private static func troughMesh() -> (vertices: [Float], indices: [UInt32]) {
        // Three boxes fused into a single closed-component mesh:
        // Floor: x in [-0.30, 0.30], y in [-0.30, 0.30], z in [0.00, 0.05]
        // Left wall: x in [-0.30, -0.20], y in [-0.30, 0.30], z in [0.05, 0.25]
        // Right wall: x in [0.20, 0.30], y in [-0.30, 0.30], z in [0.05, 0.25]
        var vertices: [Float] = []
        var indices: [UInt32] = []

        func appendBox(_ lo: SIMD3<Float>, _ hi: SIMD3<Float>) {
            let base = UInt32(vertices.count / 3)
            let corners: [SIMD3<Float>] = [
                SIMD3(lo.x, lo.y, lo.z), SIMD3(hi.x, lo.y, lo.z),
                SIMD3(hi.x, hi.y, lo.z), SIMD3(lo.x, hi.y, lo.z),
                SIMD3(lo.x, lo.y, hi.z), SIMD3(hi.x, lo.y, hi.z),
                SIMD3(hi.x, hi.y, hi.z), SIMD3(lo.x, hi.y, hi.z),
            ]
            for c in corners { vertices.append(contentsOf: [c.x, c.y, c.z]) }
            let faces: [(UInt32, UInt32, UInt32)] = [
                // -Z
                (0, 2, 1), (0, 3, 2),
                // +Z
                (4, 5, 6), (4, 6, 7),
                // -Y
                (0, 1, 5), (0, 5, 4),
                // +Y
                (3, 7, 6), (3, 6, 2),
                // -X
                (0, 4, 7), (0, 7, 3),
                // +X
                (1, 2, 6), (1, 6, 5),
            ]
            for (a, b, c) in faces {
                indices.append(contentsOf: [base + a, base + b, base + c])
            }
        }

        appendBox(SIMD3(-0.30, -0.30, 0.00), SIMD3(0.30, 0.30, 0.05))
        appendBox(SIMD3(-0.30, -0.30, 0.05), SIMD3(-0.20, 0.30, 0.25))
        appendBox(SIMD3(0.20, -0.30, 0.05), SIMD3(0.30, 0.30, 0.25))
        return (vertices, indices)
    }

    /// Writes a synthetic Newton scene folder containing a static U-trough MESH shape and a
    /// dynamic sphere dropped above the concave channel.
    private func makeTroughSceneFolder(
        sphereStartZ: Double = 0.22,
        sphereRadius: Double = 0.04,
        sdfResolution: Int? = 32,
        sdfPadding: Double? = 0.02,
        duplicateTrough: Bool = false,
        useSharedFile: Bool = false
    ) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("steel-newton-sdf-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let (verts, tris) = Self.troughMesh()
        var bin = Data()

        func appendFloats(_ values: [Float]) -> [String: Any] {
            let off = bin.count
            for v in values {
                var bits = v.bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { bin.append(contentsOf: $0) }
            }
            return ["off": off, "n": values.count]
        }

        func appendUInts(_ values: [UInt32]) -> [String: Any] {
            let off = bin.count
            for v in values {
                var le = v.littleEndian
                withUnsafeBytes(of: &le) { bin.append(contentsOf: $0) }
            }
            return ["off": off, "n": values.count]
        }

        // Minimal bounding box hull for the sphere (required by Newton scene schema for non-plane shapes).
        let r = Float(sphereRadius)
        let boxVerts: [Float] = [
            -r, -r, -r,  r, -r, -r,  -r,  r, -r,  r,  r, -r,
            -r, -r,  r,  r, -r,  r,  -r,  r,  r,  r,  r,  r,
        ]
        let boxPlanes: [Float] = [
            -1, 0, 0, r,  1, 0, 0, r,
            0, -1, 0, r,  0, 1, 0, r,
            0, 0, -1, r,  0, 0, 1, r,
        ]
        let boxFaceStart: [UInt32] = [0, 4, 8, 12, 16, 20, 24]
        let boxFaceVerts: [UInt32] = [
            0, 4, 6, 2,  1, 3, 7, 5,
            0, 1, 5, 4,  2, 6, 7, 3,
            0, 2, 3, 1,  4, 5, 7, 6,
        ]
        let sphereHull: [String: Any] = [
            "verts": appendFloats(boxVerts),
            "face_planes": appendFloats(boxPlanes),
            "face_start": appendUInts(boxFaceStart),
            "face_verts": appendUInts(boxFaceVerts),
            "nv": 8,
            "nf": 6,
        ]

        let meshRef: [String: Any]
        if useSharedFile {
            let sharedDir = dir.appendingPathComponent("shared")
            try FileManager.default.createDirectory(at: sharedDir, withIntermediateDirectories: true)
            var meshData = Data()
            for v in verts {
                var bits = v.bitPattern.littleEndian
                withUnsafeBytes(of: &bits) { meshData.append(contentsOf: $0) }
            }
            for idx in tris {
                var le = UInt16(idx).littleEndian
                withUnsafeBytes(of: &le) { meshData.append(contentsOf: $0) }
            }
            try meshData.write(to: sharedDir.appendingPathComponent("trough.bin"))
            meshRef = [
                "file": "shared/trough.bin",
                "nv": verts.count / 3,
                "ni": tris.count,
                "index": "u16",
                "uv": false,
            ]
        } else {
            meshRef = [
                "v": appendFloats(verts),
                "i": appendUInts(tris),
            ]
        }

        var troughShape: [String: Any] = [
            "sid": 0,
            "body": -1,
            "xf": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            "type": SceneGeoType.mesh.rawValue,
            "mesh": meshRef,
            "mu": 0.5,
            "gap": 0.005,
            "group": -1,
        ]
        if let sdfResolution { troughShape["sdf_resolution"] = sdfResolution }
        if let sdfPadding { troughShape["sdf_padding"] = sdfPadding }

        let sphereShape: [String: Any] = [
            "sid": 1,
            "body": 0,
            "xf": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            "type": SceneGeoType.sphere.rawValue,
            "hull": sphereHull,
            "prim": ["kind": 1, "r": sphereRadius, "h": 0.0],
            "mu": 0.5,
            "gap": 0.005,
            "group": 1,
        ]

        var shapes: [[String: Any]] = [troughShape, sphereShape]
        if duplicateTrough {
            var second = troughShape
            second["sid"] = 2
            second["xf"] = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
            shapes.append(second)
        }

        let inertia = 0.4 * 1.0 * sphereRadius * sphereRadius
        let sceneObject: [String: Any] = [
            "gravity": [0.0, 0.0, -9.81],
            "fps": 60.0,
            "substeps": 4,
            "iterations": 12,
            "bodies": [
                "count": 1,
                "mass": [1.0],
                "inertia": [[inertia, 0.0, 0.0, 0.0, inertia, 0.0, 0.0, 0.0, inertia]],
                "com": [[0.0, 0.0, 0.0]],
                "q": [[0.0, 0.0, sphereStartZ, 0.0, 0.0, 0.0, 1.0]],
            ],
            "joints": [
                "count": 1,
                "type": [SceneJointType.free.rawValue],
                "parent": [-1],
                "child": [0],
                "X_p": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
                "X_c": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
                "axis": [
                    [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                ],
                "q_start": [0, 7],
                "qd_start": [0, 6],
                "articulation": [0],
                "q": [0.0, 0.0, sphereStartZ, 0.0, 0.0, 0.0, 1.0],
                "armature": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "ke": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "kd": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "effort": [1.0e6, 1.0e6, 1.0e6, 1.0e6, 1.0e6, 1.0e6],
                "lower": [-1.0e10, -1.0e10, -1.0e10, -1.0e10, -1.0e10, -1.0e10],
                "upper": [1.0e10, 1.0e10, 1.0e10, 1.0e10, 1.0e10, 1.0e10],
                "vel_limit": [1.0e6, 1.0e6, 1.0e6, 1.0e6, 1.0e6, 1.0e6],
                "friction": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            "shapes": shapes,
            "visuals": [],
            "filters": [],
            "targets": ["off": 0, "n": 0],
            "target_frames": 0,
            "driven": 0,
            "integral_count": 0,
            "demo": "trough_sdf",
        ]

        let json = try JSONSerialization.data(withJSONObject: sceneObject)
        try json.write(to: dir.appendingPathComponent("scene.json"))
        try bin.write(to: dir.appendingPathComponent("scene.bin"))
        return dir
    }

    func testNewtonSceneLoadsInlineAndSharedCollisionMeshAndDeduplicatesSDF() throws {
        for useShared in [false, true] {
            let dir = try makeTroughSceneFolder(duplicateTrough: true, useSharedFile: useShared)
            defer { try? FileManager.default.removeItem(at: dir) }

            let scene = try SteelScene.load(from: dir)
            XCTAssertEqual(scene.meshes.count, 1)
            XCTAssertEqual(scene.shapeMesh, [0, nil, 0])
            XCTAssertNil(scene.hull(ofShape: 0))
            XCTAssertEqual(scene.mesh(ofShape: 0)?.vertices.count, 24)
            XCTAssertEqual(scene.mesh(ofShape: 0)?.triangles.count, 36)

            let (description, _) = try NewtonSceneConversion.description(of: scene)
            guard case let .meshSDF(first) = description.shapes[0].geometry,
                  case let .meshSDF(second) = description.shapes[2].geometry else {
                return XCTFail("expected cooked MeshSDF geometries for shapes 0 and 2")
            }
            XCTAssertTrue(first === second, "shapes sharing the same mesh and SDF settings should share one MeshSDF")
            XCTAssertEqual(first.voxelSize, 0.60 / 32, accuracy: 1e-5)

            let colored = try ColoredSceneInput(newtonScene: scene)
            XCTAssertEqual(colored.shapes.count, 3)
            XCTAssertEqual(colored.shapes[0].geometry, .meshSDF)
            XCTAssertEqual(colored.shapes[2].geometry, .meshSDF)
            XCTAssertTrue(colored.shapes[0].meshSDF === colored.shapes[2].meshSDF)
        }
    }

    func testNewtonSceneMeshSDFValidationErrors() throws {
        let dir = try makeTroughSceneFolder()
        defer { try? FileManager.default.removeItem(at: dir) }
        let jsonData = try Data(contentsOf: dir.appendingPathComponent("scene.json"))
        let binData = try Data(contentsOf: dir.appendingPathComponent("scene.bin"))

        func loadEdited(_ edit: (inout [String: Any]) -> Void) throws {
            var obj = try JSONSerialization.jsonObject(with: jsonData) as! [String: Any]
            edit(&obj)
            let encoded = try JSONSerialization.data(withJSONObject: obj)
            _ = try SteelScene.load(json: encoded, bin: binData, folder: dir)
        }

        assertSceneError(.invalidValue, file: "scene.json", field: "shapes[0].mesh") {
            try loadEdited { o in
                var shapes = o["shapes"] as! [[String: Any]]
                shapes[0]["type"] = SceneGeoType.box.rawValue
                o["shapes"] = shapes
            }
        }
        assertSceneError(.invalidValue, file: "scene.json", field: "shapes[0].sdf_resolution") {
            try loadEdited { o in
                var shapes = o["shapes"] as! [[String: Any]]
                shapes[0]["sdf_resolution"] = 4
                o["shapes"] = shapes
            }
        }
        assertSceneError(.invalidValue, file: "scene.json", field: "shapes[0].sdf_padding") {
            try loadEdited { o in
                var shapes = o["shapes"] as! [[String: Any]]
                shapes[0]["sdf_padding"] = -0.01
                o["shapes"] = shapes
            }
        }
        assertSceneError(.invalidValue, file: "scene.json", field: "shapes[0].sdf_padding") {
            try loadEdited { o in
                var shapes = o["shapes"] as! [[String: Any]]
                shapes[0]["sdf_padding"] = 1.0e40
                o["shapes"] = shapes
            }
        }
        assertSceneError(.invalidValue, file: "scene.json", field: "shapes[1].sdf_resolution") {
            try loadEdited { o in
                var shapes = o["shapes"] as! [[String: Any]]
                shapes[1]["sdf_resolution"] = 32
                o["shapes"] = shapes
            }
        }
        assertSceneError(.invalidValue, file: "scene.json", field: "shapes[1].sdf_padding") {
            try loadEdited { o in
                var shapes = o["shapes"] as! [[String: Any]]
                shapes[1]["sdf_padding"] = 0.01
                o["shapes"] = shapes
            }
        }
    }

    func testNewtonSceneMeshOnlyShapeSupportsTorsionRadiusAndDistinctSDFSettings() throws {
        let dir = try makeTroughSceneFolder(duplicateTrough: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let jsonURL = dir.appendingPathComponent("scene.json")
        var obj = try JSONSerialization.jsonObject(with: Data(contentsOf: jsonURL)) as! [String: Any]
        var shapes = obj["shapes"] as! [[String: Any]]
        shapes[0]["torsion_radius"] = 0.01
        shapes[2]["sdf_resolution"] = 16
        obj["shapes"] = shapes
        try JSONSerialization.data(withJSONObject: obj).write(to: jsonURL)

        let scene = try SteelScene.load(from: dir)
        let (description, _) = try NewtonSceneConversion.description(of: scene)
        guard case let .meshSDF(first) = description.shapes[0].geometry,
              case let .meshSDF(second) = description.shapes[2].geometry else {
            return XCTFail("expected MeshSDF geometries")
        }
        XCTAssertFalse(first === second, "different sdf_resolution must cook distinct MeshSDFs")
        XCTAssertEqual(description.shapes[0].minTorsionalPatchRadius, 0.01, accuracy: 1e-9)

        let colored = try ColoredSceneInput(newtonScene: scene)
        XCTAssertEqual(colored.shapes[0].geometry, .meshSDF)
        XCTAssertEqual(colored.shapes[0].torsionRadius, 0.01, accuracy: 1e-9)
        XCTAssertFalse(colored.shapes[0].meshSDF === colored.shapes[2].meshSDF)
    }

    func testSceneMeshRefCodableRoundTripAndSharedFileOverflowProtection() throws {
        let inline = SceneMeshRef.inline(
            positions: BinRange(off: 0, n: 9), indices: BinRange(off: 36, n: 3),
            uvs: nil, texture: nil, crease: false)
        let file = SceneMeshRef.file(
            path: "shared/m.bin", vertexCount: 3, indexCount: 3, index16: false,
            hasUVs: true, texture: "tex.png", crease: true)
        for ref in [inline, file] {
            let encoded = try JSONEncoder().encode(ref)
            let decoded = try JSONDecoder().decode(SceneMeshRef.self, from: encoded)
            XCTAssertEqual(decoded, ref)
        }
        XCTAssertNil(SceneMeshRef.sharedFileLayout(vertexCount: Int.max / 4, indexCount: 3, index16: false, hasUVs: false))
        XCTAssertNil(SceneMeshRef.sharedFileLayout(vertexCount: 3, indexCount: Int.max / 2, index16: false, hasUVs: false))
        XCTAssertNil(SceneMeshRef.sharedFileLayout(vertexCount: -1, indexCount: 3, index16: true, hasUVs: false))
    }

    func testNewtonSceneConcaveMeshSDFCollidesInSerialAndColoredSolvers() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let dir = try makeTroughSceneFolder(sphereStartZ: 0.22, sphereRadius: 0.04, sdfResolution: 32, sdfPadding: 0.02)
        defer { try? FileManager.default.removeItem(at: dir) }

        let scene = try SteelScene.load(from: dir)

        // Serial Metal path via SceneCompiler.compile(_:).
        let compiled = try SceneCompiler.compile(scene)
        let serialOutcome = try compiled.run(frames: 30, on: .metal)
        XCTAssertTrue(serialOutcome.finite)
        let serialZ = serialOutcome.state.q[2]
        // True recessed floor is at z = 0.05 (+ radius 0.04 => 0.09); a convex hull would block at z >= 0.29.
        XCTAssertEqual(serialZ, 0.09, accuracy: 0.015, "serial sphere should settle on recessed floor, not convex hull rim")

        // Colored Metal path via ColoredSceneInput(newtonScene:).
        let coloredInput = try ColoredSceneInput(newtonScene: scene)
        let packed = try ColoredScenePacker.pack(coloredInput)
        let colored = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        for _ in 0..<30 {
            let cmd = try colored.step()
            cmd.waitUntilCompleted()
            XCTAssertNil(cmd.error)
        }
        let poseFloats = colored.poses.contents().bindMemory(to: Float.self, capacity: colored.scene.bodyCount * 8)
        let coloredZ = poseFloats[2]
        XCTAssertEqual(coloredZ, 0.09, accuracy: 0.015, "colored sphere should settle on recessed floor, not convex hull rim")
    }

    /// Two MESH shapes without triangle data (the sphere's box hull stands in for theirs) and one
    /// CONVEX_MESH shape: one report entry names the two meshes, in strict and lenient mode alike,
    /// and in the colored step's input.
    func testHullOnlyMeshCollidersAreReportedOnceInBothModes() throws {
        let dir = try makeTroughSceneFolder(duplicateTrough: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let withMesh = try SteelScene.load(from: dir)
        for lenient in [false, true] {
            let (_, issues) = try NewtonSceneConversion.description(of: withMesh, lenient: lenient)
            XCTAssertFalse(issues.contains { $0.feature == .meshHull }, "mesh data must not be reported")
        }

        let jsonURL = dir.appendingPathComponent("scene.json")
        var obj = try JSONSerialization.jsonObject(with: Data(contentsOf: jsonURL)) as! [String: Any]
        var shapes = obj["shapes"] as! [[String: Any]]
        let boxHull = shapes[1]["hull"]!
        for i in [0, 2] {
            shapes[i]["mesh"] = nil
            shapes[i]["sdf_resolution"] = nil
            shapes[i]["sdf_padding"] = nil
            shapes[i]["hull"] = boxHull
        }
        var convex = shapes[0]
        convex["sid"] = 3
        convex["type"] = SceneGeoType.convexMesh.rawValue
        convex["xf"] = [4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        shapes.append(convex)
        obj["shapes"] = shapes
        try JSONSerialization.data(withJSONObject: obj).write(to: jsonURL)

        let hullOnly = try SteelScene.load(from: dir)
        for lenient in [false, true] {
            let (description, issues) = try NewtonSceneConversion.description(of: hullOnly, lenient: lenient)
            let reported = issues.filter { $0.feature == .meshHull }
            XCTAssertEqual(reported.count, 1, "lenient \(lenient): \(issues)")
            XCTAssertEqual(reported.first?.location, "shapes")
            XCTAssertEqual(
                reported.first?.detail,
                "2 mesh colliders have no triangle data and collide as their convex hulls, "
                    + "which fills holes and cavities: shapes [0, 2]")
            for i in [0, 2, 3] {
                guard case .convexHull = description.shapes[i].geometry else {
                    return XCTFail("shape \(i) should collide as its hull")
                }
            }

            let compiled = try SceneCompiler.compile(hullOnly, options: SceneCompileOptions(lenient: lenient))
            XCTAssertEqual(compiled.issues.filter { $0.feature == .meshHull }, reported)
        }

        // The colored step's input records the same entry, and none when the mesh data is there.
        XCTAssertEqual(try ColoredSceneInput(newtonScene: hullOnly).issues.filter { $0.feature == .meshHull }.count, 1)
        XCTAssertEqual(
            try ColoredSceneInput(newtonScene: hullOnly).issues,
            try NewtonSceneConversion.description(of: hullOnly).issues.filter { $0.feature == .meshHull })
        XCTAssertTrue(try ColoredSceneInput(newtonScene: withMesh).issues.isEmpty)
    }
}

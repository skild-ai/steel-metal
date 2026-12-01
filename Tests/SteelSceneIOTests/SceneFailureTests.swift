// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import XCTest
@testable import SteelSceneIO

final class SceneFailureTests: XCTestCase {
    private func load(_ json: Data, _ bin: Data, folder: String = "d6") throws {
        _ = try SteelScene.load(json: json, bin: bin, folder: Fixtures.url(folder))
    }

    /// Edits the d6 fixture's JSON and loads it with its real scene.bin.
    private func loadEdited(_ name: String = "d6", _ edit: (inout [String: Any]) -> Void) throws {
        var object = try Fixtures.object(name)
        edit(&object)
        try load(try Fixtures.data(object), try Fixtures.bin(name), folder: name)
    }

    func testTruncatedBinNamesTheFirstRangePastTheEnd() throws {
        let bin = try Fixtures.bin("d6")
        // 5084 bytes; the last hull's face_verts (24 uint32 at byte 4988) ends at 5084.
        assertSceneError(.binaryOutOfBounds, file: "scene.bin", field: "targets") {
            try load(try Fixtures.json("d6"), bin.prefix(5000))
        }
        // Cut into the first hull instead.
        assertSceneError(.binaryOutOfBounds, file: "scene.bin", field: "targets") {
            try load(try Fixtures.json("d6"), bin.prefix(100))
        }
        do {
            try load(try Fixtures.json("d6"), bin.prefix(5000))
        } catch let error as SteelSceneError {
            XCTAssertTrue(error.description.contains("5000 bytes"), error.description)
        }
    }

    func testTruncatedBinInsideAHull() throws {
        // With targets moved to offset 0 (n = 0 fits anywhere), the first failing range is a hull's.
        var object = try Fixtures.object("d6")
        object["targets"] = ["off": 0, "n": 0]
        let bin = try Fixtures.bin("d6").prefix(150)
        assertSceneError(.binaryOutOfBounds, file: "scene.bin", field: "shapes[1].hull.face_start") {
            try load(try Fixtures.data(object), bin)
        }
    }

    func testMissingSceneBin() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("steel-scene-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Fixtures.json("d6").write(to: dir.appendingPathComponent("scene.json"))
        assertSceneError(.unreadableFile, file: "scene.bin", field: "") { _ = try SteelScene.load(from: dir) }
    }

    func testMissingRequiredTopLevelKey() throws {
        assertSceneError(.missingKey, file: "scene.json", field: "fps") {
            try loadEdited { $0.removeValue(forKey: "fps") }
        }
        assertSceneError(.missingKey, file: "scene.json", field: "visuals") {
            try loadEdited { $0.removeValue(forKey: "visuals") }
        }
    }

    func testMissingRequiredNestedKey() throws {
        assertSceneError(.missingKey, file: "scene.json", field: "joints.qd_start") {
            try loadEdited { o in
                var joints = o["joints"] as! [String: Any]
                joints.removeValue(forKey: "qd_start")
                o["joints"] = joints
            }
        }
        assertSceneError(.missingKey, file: "scene.json", field: "shapes[3].mu") {
            try loadEdited { o in
                var shapes = o["shapes"] as! [[String: Any]]
                shapes[3].removeValue(forKey: "mu")
                o["shapes"] = shapes
            }
        }
    }

    func testOptionalKeysMayBeAbsent() throws {
        try loadEdited { o in
            for key in ["solver", "info", "mimics", "targets_held", "joint_type_names", "geo_type_names", "control"] {
                o.removeValue(forKey: key)
            }
            var joints = o["joints"] as! [String: Any]
            for key in [
                "target_mode", "damping", "dof_dim", "label", "articulation_start", "passive_damping", "target_q",
            ] {
                joints.removeValue(forKey: key)
            }
            o["joints"] = joints
        }
    }

    func testUnknownKeysAreIgnored() throws {
        try loadEdited { o in
            o["future_key"] = ["anything": [1, 2, 3]]
            var bodies = o["bodies"] as! [String: Any]
            bodies["future_array"] = [1, 2]
            o["bodies"] = bodies
        }
    }

    func testWrongTransformLength() throws {
        assertSceneError(.typeMismatch, file: "scene.json", field: "joints.X_p[2]") {
            try loadEdited { o in
                var joints = o["joints"] as! [String: Any]
                var xp = joints["X_p"] as! [[Double]]
                xp[2].removeLast()
                joints["X_p"] = xp
                o["joints"] = joints
            }
        }
    }

    func testWrongTypeIsReported() throws {
        assertSceneError(.typeMismatch, file: "scene.json", field: "bodies.count") {
            try loadEdited { o in
                var bodies = o["bodies"] as! [String: Any]
                bodies["count"] = "four"
                o["bodies"] = bodies
            }
        }
        assertSceneError(.typeMismatch, file: "scene.json", field: "solver.substeps") {
            try loadEdited { o in
                var solver = o["solver"] as! [String: Any]
                solver["substeps"] = "4"
                o["solver"] = solver
            }
        }
    }

    func testCountMismatches() throws {
        assertSceneError(.invalidValue, file: "scene.json", field: "bodies.mass") {
            try loadEdited { o in
                var bodies = o["bodies"] as! [String: Any]
                bodies["mass"] = [1.0, 2.0]
                o["bodies"] = bodies
            }
        }
        assertSceneError(.invalidValue, file: "scene.json", field: "joints.armature") {
            try loadEdited { o in
                var joints = o["joints"] as! [String: Any]
                joints["armature"] = [0.0]
                o["joints"] = joints
            }
        }
    }

    func testOutOfRangeIndices() throws {
        assertSceneError(.invalidValue, file: "scene.json", field: "joints.child[1]") {
            try loadEdited { o in
                var joints = o["joints"] as! [String: Any]
                joints["child"] = [0, 9, 2, 3]
                o["joints"] = joints
            }
        }
        assertSceneError(.invalidValue, file: "scene.json", field: "filters[0]") {
            try loadEdited { $0["filters"] = [[1, 6]] }
        }
        assertSceneError(.invalidValue, file: "scene.json", field: "joints.type[0]") {
            try loadEdited { o in
                var joints = o["joints"] as! [String: Any]
                joints["type"] = [42, 2, 6, 6]
                o["joints"] = joints
            }
        }
    }

    func testJointLayoutMustMatchItsType() throws {
        // Call the ball joint (3 dofs, 4 coordinates) a revolute.
        assertSceneError(.invalidValue, file: "scene.json", field: "joints.q_start[1]") {
            try loadEdited { o in
                var joints = o["joints"] as! [String: Any]
                joints["type"] = [6, 1, 6, 6]
                o["joints"] = joints
            }
        }
    }

    func testChangedTypeCodesAreRejected() throws {
        assertSceneError(.invalidValue, file: "scene.json", field: "joint_type_names.BALL") {
            try loadEdited { o in
                var names = o["joint_type_names"] as! [String: Any]
                names["BALL"] = 9
                o["joint_type_names"] = names
            }
        }
    }

    func testTargetCountMustMatchFramesTimesDriven() throws {
        assertSceneError(.invalidValue, file: "scene.json", field: "targets.n") {
            try loadEdited("synthetic_driven") { $0["target_frames"] = 4 }
        }
    }

    func testMisalignedRange() throws {
        assertSceneError(.binaryMisaligned, file: "scene.bin", field: "targets") {
            try loadEdited("synthetic_driven") { $0["targets"] = ["off": 2, "n": 6] }
        }
    }

    func testCorruptHullTopology() throws {
        // Point face_verts at the face_start block: its values (0, 4, ..., 24) exceed 8 vertices.
        assertSceneError(.invalidValue, file: "scene.json", field: "shapes[1].hull.face_verts") {
            try loadEdited { o in
                var shapes = o["shapes"] as! [[String: Any]]
                var hull = shapes[1]["hull"] as! [String: Any]
                hull["face_verts"] = ["off": 192, "n": 24]
                hull["face_start"] = ["off": 192, "n": 7]
                shapes[1]["hull"] = hull
                o["shapes"] = shapes
            }
        }
    }

    func testNotJSON() throws {
        assertSceneError(.malformedJSON, file: "scene.json", field: "") {
            try load(Data("{ not json".utf8), try Fixtures.bin("d6"))
        }
    }

    func testTruncatedSharedMeshFile() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("steel-scene-\(UUID().uuidString)")
        let sceneDir = dir.appendingPathComponent("synthetic_driven")
        let meshes = dir.appendingPathComponent("shared/meshes")
        try FileManager.default.createDirectory(at: sceneDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: meshes, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Fixtures.json("synthetic_driven").write(to: sceneDir.appendingPathComponent("scene.json"))
        try Fixtures.bin("synthetic_driven").write(to: sceneDir.appendingPathComponent("scene.bin"))
        let mesh = try Data(contentsOf: Fixtures.url("shared/meshes/triangle.bin"))
        try mesh.prefix(40).write(to: meshes.appendingPathComponent("triangle.bin"))

        // The simulation part loads without the shared file being intact.
        let scene = try SteelScene.load(from: sceneDir)
        assertSceneError(.binaryOutOfBounds, file: "../shared/meshes/triangle.bin", field: "visuals[1].mesh") {
            _ = try scene.rendering.mesh(ofVisual: 1)
        }
        try FileManager.default.removeItem(at: meshes.appendingPathComponent("triangle.bin"))
        assertSceneError(.unreadableFile, file: "../shared/meshes/triangle.bin", field: "visuals[1].mesh") {
            _ = try scene.rendering.mesh(ofVisual: 1)
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Foundation
import XCTest

final class SceneFolderCopyTests: XCTestCase {
    func testMovedCopyRetainsSharedMeshInlineUVsAndTextureBytes() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let library = root.appendingPathComponent("library"), source = library.appendingPathComponent("scene")
        let shared = library.appendingPathComponent("shared")
        try fm.createDirectory(at: shared, withIntermediateDirectories: true)
        try fm.createDirectory(at: source, withIntermediateDirectories: false)
        let positions: [Float] = [0, 0, 0, 1, 0, 0, 0, 1, 0]
        let uvs: [Float] = [0, 0, 1, 0, 0, 1]
        let indices: [UInt32] = [0, 1, 2]
        var mesh = positions.withUnsafeBytes { Data($0) }
        mesh.append(indices.withUnsafeBytes { Data($0) })
        mesh.append(uvs.withUnsafeBytes { Data($0) })
        try mesh.write(to: shared.appendingPathComponent("triangle.mesh"))
        let texture = try XCTUnwrap(
            Data(
                base64Encoded:
                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jNl8AAAAASUVORK5CYII="))
        try texture.write(to: shared.appendingPathComponent("color.png"))
        var document = try Fixtures.object("synthetic_driven")
        var binary = try Fixtures.bin("synthetic_driven")
        let offset = binary.count
        binary.append(mesh)
        try binary.write(to: source.appendingPathComponent("scene.bin"))
        let xf = [0.0, 0, 0, 0, 0, 0, 1]
        let image = "../shared/color.png"
        let external: [String: Any] = [
            "file": "../shared/triangle.mesh", "nv": 3, "ni": 3, "index": "u32", "uv": true, "texture": image,
        ]
        let inline: [String: Any] = [
            "v": ["off": offset, "n": 9], "i": ["off": offset + 36, "n": 3], "uv": ["off": offset + 48, "n": 6],
            "texture": image,
        ]
        document["visuals"] = [external, inline].map { ["body": 0, "xf": xf, "color": [1, 1, 1], "mesh": $0] }
        var shapes = try XCTUnwrap(document["shapes"] as? [[String: Any]])
        var collider = shapes[0]
        collider["sid"] = shapes.count
        collider["plane"] = false
        collider["type"] = SceneGeoType.mesh.rawValue
        collider["mesh"] = external
        shapes.append(collider)
        document["shapes"] = shapes
        document["custom_payload"] = ["future": 42]
        let metadata = source.appendingPathComponent("scene.json")
        try Fixtures.data(document).write(to: metadata)
        let saved = root.appendingPathComponent("saved"), moved = root.appendingPathComponent("moved")
        XCTAssertThrowsError(try SceneFolderWriter.write(from: source, to: saved))
        XCTAssertFalse(fm.fileExists(atPath: saved.path))
        try SceneFolderWriter.write(from: source, to: saved, assetRoot: library)
        XCTAssertThrowsError(try SceneFolderWriter.write(from: source, to: saved, assetRoot: library))
        try fm.moveItem(at: saved, to: moved)
        try fm.removeItem(at: library)
        XCTAssertEqual(try Data(contentsOf: moved.appendingPathComponent("scene.bin")), binary)
        XCTAssertEqual(try fm.contentsOfDirectory(atPath: moved.appendingPathComponent("assets").path).count, 2)
        let result = try SteelScene.load(from: moved)
        XCTAssertEqual(result.mesh(ofShape: shapes.count - 1)?.vertices.count, 3)
        XCTAssertEqual(result.targets.frames, try Fixtures.load("synthetic_driven").targets.frames)
        for i in 0..<2 {
            let visual = try XCTUnwrap(result.rendering.mesh(ofVisual: i))
            XCTAssertEqual(visual.positions, positions)
            XCTAssertEqual(visual.indices, indices)
            XCTAssertEqual(visual.uvs, uvs)
            let path = try XCTUnwrap(visual.texture)
            XCTAssertEqual(try Data(contentsOf: moved.appendingPathComponent(path)), texture)
        }
        let json = try Data(contentsOf: moved.appendingPathComponent("scene.json"))
        let copied = try XCTUnwrap(JSONSerialization.jsonObject(with: json) as? [String: Any])
        XCTAssertEqual(copied["custom_payload"] as? [String: Int], ["future": 42])
    }

    func testMissingOrEscapingTextureLeavesNoOutput() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let source = root.appendingPathComponent("source"), saved = root.appendingPathComponent("saved")
        try fm.createDirectory(at: source, withIntermediateDirectories: true)
        let outside = root.appendingPathComponent("outside.png")
        try Data([42]).write(to: outside)
        try fm.createSymbolicLink(at: source.appendingPathComponent("linked.png"), withDestinationURL: outside)
        try Fixtures.bin("d6").write(to: source.appendingPathComponent("scene.bin"))
        var doc = try Fixtures.object("d6")
        for path in ["missing.png", "../outside.png", outside.path, "linked.png"] {
            doc["visuals"] = [["mesh": ["texture": path]]]
            try Fixtures.data(doc).write(to: source.appendingPathComponent("scene.json"))
            XCTAssertThrowsError(try SceneFolderWriter.write(from: source, to: saved))
            XCTAssertEqual(Set(try fm.contentsOfDirectory(atPath: root.path)), ["outside.png", "source"])
        }
    }
}

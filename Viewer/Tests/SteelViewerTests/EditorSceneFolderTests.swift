// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import CryptoKit
import Foundation
import Scene
@testable import SteelViewerEditor
import XCTest

final class EditorSceneFolderTests: XCTestCase {
    private func temporaryDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        addTeardownBlock { try FileManager.default.removeItem(at: directory) }
        return directory
    }

    @MainActor
    func testSaveStatusFollowsTheAuthoredSceneAndSuccessfulWrites() async throws {
        let directory = try temporaryDirectory()
        let folder = directory.appendingPathComponent("My scene")
        let editor = try SceneEditor()
        XCTAssertEqual(editor.saveStatus, .untitled)
        try editor.addObject(EditorCatalog.cube)
        XCTAssertEqual(editor.saveStatus, .modified)
        try await editor.saveScene(to: folder)
        XCTAssertEqual(editor.saveStatus, .saved(folder))
        try editor.togglePreview()
        try editor.togglePreview()
        XCTAssertEqual(editor.saveStatus, .saved(folder))
        try editor.addObject(EditorCatalog.cube)
        do {
            try await editor.saveScene(to: folder)
            XCTFail("An existing folder must not be overwritten")
        } catch {
            XCTAssertEqual(editor.saveStatus, .modified)
        }
        try editor.openScene(EditorScene.load(from: folder), from: folder)
        XCTAssertEqual(editor.saveStatus, .saved(folder))
        XCTAssertEqual(editor.scene.entities.count, 1)
        try editor.newScene()
        XCTAssertEqual(editor.saveStatus, .untitled)
    }

    @MainActor
    func testApplyChangesThenPlayKeepsSceneAppliedAndTracksFolderIndependently() async throws {
        let folder = try temporaryDirectory().appendingPathComponent("Applied cube")
        let editor = try SceneEditor()
        try editor.addObject(EditorCatalog.cube)
        let cube = try XCTUnwrap(editor.scene.entities.first)
        editor.select(cube.id)
        let draft = TransformDraft(cube)
        XCTAssertFalse(draft.differs(from: cube))
        draft.size[0] = "0.12"
        XCTAssertTrue(draft.differs(from: cube))
        try draft.apply(to: cube, in: editor)
        let applied = try XCTUnwrap(editor.scene.entity(cube.id))
        XCTAssertEqual(applied.boxSize?.x, 0.12)
        XCTAssertFalse(draft.differs(from: applied))
        XCTAssertNil(editor.savedFolder)
        try editor.togglePreview()
        try editor.togglePreview()
        XCTAssertFalse(TransformDraft(try XCTUnwrap(editor.scene.entity(cube.id))).differs(from: applied))
        try await editor.saveScene(to: folder)
        editor.select(cube.id)
        draft.size[0] = "invalid"
        XCTAssertThrowsError(try draft.apply(to: applied, in: editor))
        XCTAssertTrue(draft.differs(from: applied))
        XCTAssertEqual(editor.saveStatus, .saved(folder))
        draft.size[0] = "0.1200"
        XCTAssertFalse(draft.differs(from: applied))
        draft.size[0] = "0.15"
        try draft.apply(to: applied, in: editor)
        XCTAssertEqual(editor.saveStatus, .modified)
        draft.size[0] = "0.12"
        try draft.apply(to: try XCTUnwrap(editor.scene.entity(cube.id)), in: editor)
        XCTAssertEqual(editor.saveStatus, .saved(folder))
    }

    func testRelocatedSceneRetainsEditableInstancesAndSharedGeometry() throws {
        let directory = try temporaryDirectory()
        let original = directory.appendingPathComponent("original")
        let moved = directory.appendingPathComponent("relocated")
        let source = directory.appendingPathComponent("import.xml")
        try Data(
            """
            <mujoco><worldbody><body name="arm"><geom type="box" size=".03 .02 .05"/>
            <body name="jaw" pos="0 0 .05"><joint type="hinge" axis="0 1 0"/>
            <geom type="sphere" size=".01"/></body></body></worldbody></mujoco>
            """.utf8
        ).write(to: source)
        var options = MJCFImporter.Options()
        options.base = .fixed
        options.groundIfMissing = false
        var model = try MJCFImporter(options: options).load(source).scene
        model.visuals.append(
            .init(
                name: "face", body: 0,
                geometry: .mesh(
                    TriangleMesh(positions: [.zero, SIMD3(0.01, 0, 0), SIMD3(0, 0.01, 0)], triangles: [SIMD3(0, 1, 2)])),
                color: SIMD3(0.4, 0.5, 0.6)))
        var scene = EditorScene()
        let table = scene.addTable(), cube = scene.addCube()
        let first = scene.addRobot(model, name: "Arm"), second = scene.addRobot(model, name: "Arm")
        let dimensions = SIMD3(0.025, 0.035, 0.045), rotation = SIMD3(5.0, 10, 15)
        XCTAssertTrue(
            scene.configure(
                cube, position: SIMD3(0.1, 0, EditorScene.tableHeight), rotation: rotation, fixed: true,
                size: dimensions))
        try scene.save(to: original)
        XCTAssertThrowsError(try scene.save(to: original))
        try FileManager.default.moveItem(at: original, to: moved)
        try FileManager.default.removeItem(at: source)
        XCTAssertFalse(try SteelScene.load(from: moved).bodies.mass.isEmpty)
        var loaded = try EditorScene.load(from: moved)
        XCTAssertEqual(loaded.entities.map(\.id), scene.entities.map(\.id))
        XCTAssertEqual(loaded.entity(cube)?.boxSize, dimensions)
        XCTAssertEqual(loaded.entity(cube)?.rotationDegrees, rotation)
        XCTAssertEqual(loaded.entity(cube)?.fixedBase, true)
        XCTAssertEqual(loaded.entity(cube)?.support, table)
        XCTAssertEqual(loaded.entity(second)?.name, "Arm 2")
        guard let visual = loaded.entity(first)?.model.visuals.last, case .mesh(let mesh) = visual.geometry else {
            return XCTFail("Missing embedded triangle")
        }
        XCTAssertEqual(mesh.triangles, [SIMD3(0, 1, 2)])
        let newPosition = SIMD3(0.6, 0.0, 0.12)
        XCTAssertTrue(loaded.configure(first, position: newPosition, rotation: rotation, fixed: false, size: nil))
        XCTAssertEqual(loaded.entity(second)?.fixedBase, true)
        loaded.remove(table)
        XCTAssertNil(loaded.entity(cube)?.support)
        XCTAssertEqual(loaded.entity(cube)?.position.z, 0)
        let resaved = directory.appendingPathComponent("second")
        try loaded.save(to: resaved)
        let again = try EditorScene.load(from: resaved)
        XCTAssertEqual(again.entity(first)?.position, newPosition)
        XCTAssertEqual(again.entity(first)?.fixedBase, false)
    }

    func testCatalogAttributionSurvivesOfflineResaveAndFollowsItsInstance() throws {
        let directory = try temporaryDirectory()
        var scene = EditorScene()
        let fixture = SceneDescription.editorBox(half: SIMD3(repeating: 0.03))
        // A local asset can have the same display name as the official catalog entry.
        scene.addRobot(fixture, name: "SO-101")
        let catalogID = scene.addRobot(fixture, name: "SO-101", catalogSource: EditorCatalog.so101.id)
        let first = directory.appendingPathComponent("first")
        try scene.save(to: first)
        var restored = try EditorScene.load(from: first)
        try FileManager.default.removeItem(at: first)
        let second = directory.appendingPathComponent("second")
        try restored.save(to: second)
        let notices = second.appendingPathComponent("ThirdPartyNotices/SO101")
        let license = try Data(contentsOf: notices.appendingPathComponent("LICENSE"))
        let digest = SHA256.hash(data: license).map { String(format: "%02x", $0) }.joined()
        XCTAssertEqual(digest, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4")
        let source = try String(contentsOf: notices.appendingPathComponent("SOURCE.md"), encoding: .utf8)
        XCTAssertTrue(source.contains("TheRobotStudio"))
        XCTAssertTrue(source.contains(CatalogRobotAssets.so101.revision))
        restored.remove(catalogID)
        let localOnly = directory.appendingPathComponent("local")
        try restored.save(to: localOnly)
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: localOnly.appendingPathComponent("ThirdPartyNotices").path))
    }

    func testRejectsDamagedStandaloneSimulationEvenWhenAllEntitiesAreBuiltIn() throws {
        let directory = try temporaryDirectory()
        let folder = directory.appendingPathComponent("scene")
        var scene = EditorScene()
        scene.addCube()
        try scene.save(to: folder)
        try Data().write(to: folder.appendingPathComponent("scene.bin"))
        XCTAssertThrowsError(try EditorScene.load(from: folder))
    }

    func testRejectsSymlinkedMetadataAndExternalMeshReferences() throws {
        let directory = try temporaryDirectory()
        let folder = directory.appendingPathComponent("scene")
        var scene = EditorScene()
        let id = scene.addRobot(.editorBox(half: SIMD3(repeating: 0.03)), name: "Test")
        try scene.save(to: folder)
        let model = folder.appendingPathComponent(id.uuidString + ".json")
        let outside = directory.appendingPathComponent("outside.json")
        try FileManager.default.moveItem(at: model, to: outside)
        try FileManager.default.createSymbolicLink(at: model, withDestinationURL: outside)
        XCTAssertThrowsError(try EditorScene.load(from: folder))
        try FileManager.default.removeItem(at: model)
        var document = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: outside)) as? [String: Any])
        var shapes = try XCTUnwrap(document["shapes"] as? [[String: Any]])
        shapes[0]["mesh"] = ["file": "../outside.bin"]
        document["shapes"] = shapes
        try JSONSerialization.data(withJSONObject: document).write(to: model)
        XCTAssertThrowsError(try EditorScene.load(from: folder)) {
            XCTAssertTrue(String(describing: $0).contains("embedded"))
        }
    }
}

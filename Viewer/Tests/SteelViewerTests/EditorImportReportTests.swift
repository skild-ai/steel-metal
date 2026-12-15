// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Foundation
@testable import SteelViewerEditor
import XCTest

final class EditorImportReportTests: XCTestCase {
    func testSelectionRetainsEachImportReport() async throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).xml")
        defer { try? FileManager.default.removeItem(at: file) }
        let model = """
            <mujoco><worldbody><body name="base"><freejoint/><geom type="sphere" size=".1"/>
            <site name="tip"/></body></worldbody></mujoco>
            """
        try model.write(to: file, atomically: true, encoding: .utf8)
        let first = try SceneEditor.importRobot(at: file)
        XCTAssertFalse(first.report.ignored.isEmpty)
        XCTAssertFalse(first.report.conversions.isEmpty)
        try await MainActor.run {
            let editor = try SceneEditor()
            try editor.addRobot(first, name: "Arm")
            let second = ImportedAsset(scene: first.scene, report: AssetImportReport())
            try editor.addRobot(second, name: "Arm")
            try editor.addObject(EditorCatalog.cube)
            let items = editor.scene.entities
            for (entity, report) in zip(items, [first.report, second.report, nil]) {
                editor.select(entity.id)
                let id = try XCTUnwrap(editor.selectedID)
                XCTAssertEqual(editor.scene.entity(id)?.importReport, report)
            }
        }
    }

    func testMissingMeshNamesModelElementAndReferencedFile() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).xml")
        defer { try? FileManager.default.removeItem(at: file) }
        let model = """
            <mujoco><asset><mesh name="tool" file="absent-tool.stl"/></asset>
            <worldbody><body><geom type="mesh" mesh="tool"/></body></worldbody></mujoco>
            """
        try model.write(to: file, atomically: true, encoding: .utf8)
        XCTAssertThrowsError(try SceneEditor.importRobot(at: file)) { error in
            guard case AssetImportError.missingMesh(let source, let element, let mesh) = error else {
                return XCTFail("Unexpected import error: \(error)")
            }
            XCTAssertTrue(source.contains(file.lastPathComponent))
            XCTAssertFalse(element.isEmpty)
            XCTAssertTrue(mesh.contains("absent-tool.stl"))
            let message = String(describing: error)
            XCTAssertTrue(message.contains(source))
            XCTAssertTrue(message.contains(element))
            XCTAssertTrue(message.contains(mesh))
        }
    }
}

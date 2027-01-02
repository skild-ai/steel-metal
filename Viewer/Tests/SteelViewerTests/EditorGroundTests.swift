// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import SteelViewer
@testable import SteelViewerEditor
import XCTest

final class EditorGroundTests: XCTestCase {
    func testCheckerGroundInEmptySceneAndDuringPlayback() async throws {
        try await MainActor.run {
            let editor = try SceneEditor()
            let stage = editor.stage
            XCTAssertEqual(stage.player.renderScene.visuals.bodiesPerWorld, 0)
            XCTAssertTrue(stage.player.renderScene.visuals.showsGround)

            let capture = try HeadlessCapture(stage: stage, width: 320, height: 200)
            stage.quality.groundPlane = true
            let ground = try capture.render()
            stage.quality.groundPlane = false
            let background = try capture.render()
            let changed = stride(from: 0, to: ground.pixels.count, by: 4).filter {
                abs(Int(ground.pixels[$0]) - Int(background.pixels[$0])) > 12
            }.count
            XCTAssertGreaterThan(changed, ground.width * ground.height / 10)

            stage.quality.groundPlane = true
            try editor.addObject(EditorCatalog.table)
            try editor.addObject(EditorCatalog.cube)
            XCTAssertTrue(stage.rendererOptions.showsGroundPlane)
            try editor.togglePreview()
            defer { stage.player.stop() }
            XCTAssertTrue(stage.player.renderScene.visuals.showsGround)
            XCTAssertTrue(stage.rendererOptions.showsGroundPlane)
        }
    }
}

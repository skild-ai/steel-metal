// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import AppKit
import SteelViewer
@testable import SteelViewerEditor
@testable import SteelViewerRender
import XCTest

final class EditorPlacementTests: XCTestCase {
    @MainActor
    func testEditorClickAndDragDoNotTriggerViewerInspection() async throws {
        let editor = try SceneEditor()
        let view = OrbitMTKView(stage: editor.stage)
        view.setFrameSize(CGSize(width: 320, height: 200))
        var inspections: [Bool] = []
        editor.stage.objectClicked = { _, doubleClick in inspections.append(doubleClick) }
        var clicks = 0
        view.onClick = { _ in clicks += 1 }

        func event(_ type: NSEvent.EventType, x: CGFloat, count: Int = 1) throws -> NSEvent {
            try XCTUnwrap(
                NSEvent.mouseEvent(
                    with: type, location: CGPoint(x: x, y: 100), modifierFlags: [], timestamp: 0,
                    windowNumber: 0, context: nil, eventNumber: 0, clickCount: count, pressure: 1))
        }
        view.mouseDown(with: try event(.leftMouseDown, x: 160))
        view.mouseUp(with: try event(.leftMouseUp, x: 161))
        XCTAssertEqual(clicks, 1)

        let camera = OrbitCamera(renderer: editor.stage.renderer)
        view.mouseDown(with: try event(.leftMouseDown, x: 160))
        view.mouseDragged(with: try event(.leftMouseDragged, x: 180))
        view.mouseUp(with: try event(.leftMouseUp, x: 180))
        XCTAssertNotEqual(OrbitCamera(renderer: editor.stage.renderer), camera)
        XCTAssertEqual(clicks, 1)
        XCTAssertTrue(inspections.isEmpty)

        view.onClick = nil
        for count in 1...2 {
            view.mouseDown(with: try event(.leftMouseDown, x: 160, count: count))
            view.mouseUp(with: try event(.leftMouseUp, x: 160, count: count))
        }
        XCTAssertEqual(inspections, [false, true])
        XCTAssertEqual(clicks, 1)
    }

    func testClickSelectionCancellationAndPlacement() async throws {
        try await MainActor.run {
            let editor = try SceneEditor()
            XCTAssertTrue(editor.scene.isEmpty)
            XCTAssertTrue(editor.stage.player.renderScene.visuals.showsGround)
            XCTAssertTrue(editor.scene.description.bodies.isEmpty)
            try editor.addObject(EditorCatalog.table)
            try editor.addObject(EditorCatalog.cube)
            let cube = try XCTUnwrap(editor.scene.entities.last)
            let initial = SIMD2(cube.position.x, cube.position.y)
            @MainActor func click(_ xy: SIMD2<Double>) throws {
                let eye = SIMD3(Float(xy.x), Float(xy.y), 1)
                try editor.click(
                    PointerRay(origin: eye, direction: SIMD3(0, 0, -1), eye: eye, forward: SIMD3(0, 0, -1)))
            }
            try click(initial)
            XCTAssertEqual(editor.selectedID, cube.id)
            try click(initial)
            XCTAssertNil(editor.selectedID)
            XCTAssertEqual(editor.scene.entity(cube.id)?.position, cube.position)
            try click(initial)
            try click(SIMD2(0.379, 0))  // The cube would overhang the edge.
            XCTAssertEqual(editor.selectedID, cube.id)
            XCTAssertEqual(editor.scene.entity(cube.id)?.position, cube.position)
            let destination = SIMD2(-0.125, 0.125)
            try click(destination)
            XCTAssertNil(editor.selectedID)
            XCTAssertEqual(
                editor.scene.entity(cube.id)?.position, SIMD3(destination.x, destination.y, EditorScene.tableHeight))
            try click(initial)
            XCTAssertEqual(editor.selectedID, editor.scene.entities.first?.id)
            try click(destination)
            XCTAssertEqual(editor.selectedID, cube.id)
            try editor.togglePreview()
            try XCTUnwrap(editor.preview).stage.player.advance(wallSeconds: 1.0 / 60)
            XCTAssertNil(editor.stage.player.status.error)
            try editor.addObject(EditorCatalog.cube)
            try editor.addObject(EditorCatalog.table)
            editor.select(cube.id)
            try editor.deleteSelection()
            XCTAssertNil(editor.selectedID)
            XCTAssertEqual(editor.scene.entities.count, 2)
            try editor.togglePreview()
            XCTAssertNil(editor.selectedID)
            try click(destination)
            XCTAssertEqual(editor.selectedID, cube.id)
            try editor.deleteSelection()
            XCTAssertNil(editor.scene.entity(cube.id))
            XCTAssertTrue(editor.scene.hasTable)
            try editor.addObject(EditorCatalog.cube)
            XCTAssertEqual(editor.scene.entities.last?.position, cube.position)
            try editor.togglePreview()
            try editor.newScene()
            XCTAssertNil(editor.preview)
            XCTAssertTrue(editor.scene.isEmpty)
            XCTAssertTrue(editor.stage.player.renderScene.visuals.showsGround)
        }
    }

    func testGroundPlacementAndDeletingLastCube() async throws {
        try await MainActor.run {
            let editor = try SceneEditor()
            try editor.addObject(EditorCatalog.cube)
            let cube = try XCTUnwrap(editor.scene.entities.last)
            let initial = SIMD2(cube.position.x, cube.position.y)
            @MainActor func click(_ xy: SIMD2<Double>) throws {
                let eye = SIMD3(Float(xy.x), Float(xy.y), 1)
                try editor.click(
                    PointerRay(origin: eye, direction: SIMD3(0, 0, -1), eye: eye, forward: SIMD3(0, 0, -1)))
            }
            try editor.deleteSelection()
            XCTAssertEqual(editor.scene.entity(cube.id)?.position, cube.position)
            try click(initial)
            let destination = SIMD2(-0.125, 0.25)
            try click(destination)
            XCTAssertEqual(editor.scene.entity(cube.id)?.position, SIMD3(destination.x, destination.y, 0))
            try click(destination)
            try editor.deleteSelection()
            XCTAssertTrue(editor.scene.isEmpty)
            XCTAssertTrue(editor.scene.description.bodies.isEmpty)
            XCTAssertTrue(editor.stage.player.renderScene.visuals.showsGround)
            try editor.addObject(EditorCatalog.cube)
            XCTAssertEqual(editor.scene.entities.last?.position, cube.position)
            let cubeID = try XCTUnwrap(editor.scene.entities.last?.id)
            try editor.addObject(EditorCatalog.table)
            let lifted = try XCTUnwrap(editor.scene.entity(cubeID))
            XCTAssertEqual(lifted.position, SIMD3(initial.x, initial.y, EditorScene.tableHeight))
        }
    }
    func testRepeatedTablesCubesAndRobotsHaveIndependentSelections() async throws {
        try await MainActor.run {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).xml")
            let robot = """
                <mujoco><worldbody><body name="base"><geom type="box" size=".02 .02 .02"/>
                <body name="tip" pos="0 0 .08"><joint type="hinge" axis="0 1 0"/>
                <geom type="sphere" size=".02"/></body></body></worldbody></mujoco>
                """
            try robot.write(to: url, atomically: true, encoding: .utf8)
            defer { try? FileManager.default.removeItem(at: url) }
            let editor = try SceneEditor()
            try editor.addObject(EditorCatalog.table)
            try editor.addObject(EditorCatalog.table)
            try editor.addObject(EditorCatalog.cube)
            try editor.addObject(EditorCatalog.cube)
            try editor.addRobot(url, name: "Arm")
            try editor.addRobot(url, name: "Arm")
            let entities = editor.scene.entities
            XCTAssertEqual(entities.count, 6)
            XCTAssertEqual(Set(entities.map(\.id)).count, 6)
            let robotInstance = try XCTUnwrap(entities.last)
            @MainActor func clickDown(_ x: Double, _ y: Double) throws {
                let eye = SIMD3(Float(x), Float(y), 2)
                try editor.click(
                    PointerRay(origin: eye, direction: SIMD3(0, 0, -1), eye: eye, forward: SIMD3(0, 0, -1)))
            }
            // The uppermost hit is the child link. Either link must select the whole robot.
            try clickDown(robotInstance.position.x, robotInstance.position.y)
            XCTAssertEqual(editor.selectedID, robotInstance.id)
            try clickDown(-2, 1)
            XCTAssertEqual(editor.scene.entity(robotInstance.id)?.position, SIMD3(-2, 1, 0))
            let firstTable = try XCTUnwrap(entities.first)
            editor.select(firstTable.id)
            try clickDown(-3, -2)
            XCTAssertEqual(editor.scene.entity(firstTable.id)?.position, SIMD3(-3, -2, 0))
            for entity in entities.reversed() {
                editor.select(entity.id)
                XCTAssertEqual(editor.selectedName, entity.name)
                try editor.deleteSelection()
                XCTAssertNil(editor.scene.entity(entity.id))
            }
            XCTAssertTrue(editor.scene.isEmpty)
        }
    }

}

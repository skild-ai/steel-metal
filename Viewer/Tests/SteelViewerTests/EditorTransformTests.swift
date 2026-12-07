// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene
import Solver
import SteelViewer
@testable import SteelViewerEditor
import XCTest
import simd

final class EditorTransformTests: XCTestCase {
    @MainActor
    func testDraggingInPlaybackLeavesAuthoredBoxAtItsOriginalPose() async throws {
        let editor = try SceneEditor()
        try editor.addObject(EditorCatalog.cube)
        let box = try XCTUnwrap(editor.scene.entities.first)
        let editPlayer = editor.stage.player
        try editor.togglePreview()
        let running = editor.stage.player
        defer { editor.stopPreview() }
        let direction = SIMD3<Float>(0, 0, -1)
        let offset = running.renderScene.worldOffsets[0]
        let eye = SIMD3<Float>(box.position) + offset + SIMD3(0, 0, 1)
        func ray(_ point: SIMD3<Float>) -> PointerRay {
            PointerRay(origin: point, direction: direction, eye: point, forward: direction)
        }
        let deadline = ContinuousClock.now + .seconds(5)
        while !running.canPull(at: ray(eye)) && ContinuousClock.now < deadline {
            running.advance(wallSeconds: 0)
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertTrue(running.grab(ray(eye)))
        let from = try XCTUnwrap(running.pullLine?.grab)
        running.drag(ray(eye + SIMD3(0.1, 0, 0)))
        XCTAssertGreaterThan(try XCTUnwrap(running.pullLine?.target.x) - from.x, 0.05)
        let moved = ContinuousClock.now + .seconds(5)
        while (running.pullLine?.grab.x ?? from.x) < from.x + 0.005 && ContinuousClock.now < moved {
            running.advance(wallSeconds: 0)
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertGreaterThan(try XCTUnwrap(running.pullLine?.grab.x) - from.x, 0.005)
        running.release()
        try editor.togglePreview()
        XCTAssertTrue(editor.stage.player === editPlayer)
        XCTAssertEqual(editor.scene.entity(box.id)?.position, box.position)
        try editor.click(ray(eye))
        XCTAssertEqual(editor.selectedID, box.id)
    }

    func testFixedAndFreeRootsPreserveAuthoredTransformsAndChildJoints() throws {
        var arm = SceneDescription(name: "Arm")
        arm.bodies = (0..<2).map { .box(name: "Link \($0)", mass: 1, halfExtents: .one) }
        arm.joints = [
            .fixed(
                "Base", parent: nil, child: 0, parentFrame: .translation(1, 0, 0), childFrame: .translation(0, 0, 0.1)),
            .revolute("Elbow", parent: 0, child: 1, parentFrame: .translation(0, 0, 0.4), axis: SIMD3(1, 0, 0)),
        ]
        var scene = EditorScene()
        let id = scene.addRobot(arm)
        let other = scene.addRobot(arm)
        for fixed in [false, true] {
            XCTAssertTrue(
                scene.configure(id, position: SIMD3(2, 3, 4), rotation: SIMD3(90, 0, 90), fixed: fixed, size: nil))
            let root = scene.description.joints[0]
            let actual: ScenePose
            if fixed {
                actual = root.parentFrame * root.childFrame.inverse
                XCTAssertEqual(root.kind, .fixed)
            } else {
                let q = try XCTUnwrap(root.position)
                XCTAssertEqual(q, root.kind.neutralCoordinates)
                actual = root.parentFrame * root.childFrame.inverse
                XCTAssertEqual(root.kind, .free)
            }
            XCTAssertLessThan(simd_distance(actual.position, SIMD3(1.9, 4, 4)), 1e-9)
            XCTAssertLessThan(simd_distance(actual.rotation.act(SIMD3(0, 1, 0)), SIMD3(0, 0, 1)), 1e-9)
            XCTAssertEqual(scene.description.joints[1].parentFrame, arm.joints[1].parentFrame)
            XCTAssertEqual(scene.description.joints[2].kind, .fixed)
            XCTAssertEqual(scene.entity(other)?.rotationDegrees, .zero)
        }
    }

    func testPlacedFreeRootKeepsJointCoordinatesAndWeldsAtCurrentPose() throws {
        let placement = ScenePose(position: SIMD3(2, 3, 4), rotation: simd_quatd(angle: .pi / 3, axis: SIMD3(0, 0, 1)))
        let motion = ScenePose(position: SIMD3(1, -2, 3), rotation: simd_quatd(angle: .pi / 4, axis: SIMD3(0, 1, 0)))
        var joint = SceneDescription.Joint.free("Base", child: 0, pose: motion)
        joint.parentFrame = ScenePose(
            position: SIMD3(0, 1, 0), rotation: simd_quatd(angle: .pi / 6, axis: SIMD3(1, 0, 0)))
        joint.childFrame = ScenePose(
            position: SIMD3(0, 0, 0.5), rotation: simd_quatd(angle: .pi / 5, axis: SIMD3(0, 0, 1)))
        joint.velocity = [1, 2, 3, 4, 5, 6]
        var asset = SceneDescription(name: "Floating")
        asset.bodies = [.box(name: "Link", mass: 1, halfExtents: .one)]
        asset.joints = [joint]

        func initialBody(_ description: SceneDescription) throws -> SceneBodyState {
            let compiled = try SceneCompiler.compile(description)
            let solver = SteelCPUSolver(model: compiled.model)
            return try XCTUnwrap(compiled.bodyStates(solver.worldBodyStates(compiled.initialState)).first)
        }
        let source = try initialBody(asset)
        let expectedPose = placement * joint.parentFrame * motion * joint.childFrame.inverse
        for fixed in [nil, false, true] as [Bool?] {
            var scene = SceneDescription(name: "Placed")
            scene.appendInstance(asset, placement: placement, fixedBase: fixed)
            let root = try XCTUnwrap(scene.joints.first)
            XCTAssertEqual(root.childFrame, joint.childFrame)
            if fixed == true {
                XCTAssertEqual(root.kind, .fixed)
                XCTAssertEqual(root.parentFrame, placement * joint.parentFrame * motion)
                XCTAssertNil(root.position)
                XCTAssertNil(root.velocity)
                XCTAssertTrue(root.dofs.isEmpty)
            } else {
                XCTAssertEqual(root.kind, .free)
                XCTAssertEqual(root.parentFrame, placement * joint.parentFrame)
                XCTAssertEqual(root.position, joint.position)
                XCTAssertEqual(root.velocity, joint.velocity)
                XCTAssertEqual(root.dofs, joint.dofs)
            }
            let body = try initialBody(scene)
            XCTAssertLessThan(simd_distance(SIMD3<Double>(body.position), expectedPose.position), 1e-5)
            for axis in [SIMD3<Float>(1, 0, 0), SIMD3<Float>(0, 1, 0)] {
                XCTAssertLessThan(
                    simd_distance(
                        SIMD3<Double>(body.rotation.act(axis)), expectedPose.rotation.act(SIMD3<Double>(axis))),
                    1e-5)
            }
            let linear = fixed == true ? .zero : placement.rotation.act(SIMD3<Double>(source.linearVelocity))
            let angular = fixed == true ? .zero : placement.rotation.act(SIMD3<Double>(source.angularVelocity))
            XCTAssertLessThan(simd_distance(SIMD3<Double>(body.linearVelocity), linear), 1e-5)
            XCTAssertLessThan(simd_distance(SIMD3<Double>(body.angularVelocity), angular), 1e-5)
        }
    }

    @MainActor
    func testRotatingSelectedRobotChangesItsOrientationAndSurvivesSave() async throws {
        let editor = try SceneEditor()
        let robot = try XCTUnwrap(EditorCatalog().robots.first { $0.name == "Two-link arm" })
        try editor.addRobot(robot.url)
        let original = try XCTUnwrap(editor.scene.entities.first)
        editor.select(original.id)
        let angles = SIMD3<Double>(17, 90, -28)
        try editor.rotateSelection(to: angles)
        let rotated = try XCTUnwrap(editor.scene.entity(original.id))
        XCTAssertEqual(editor.selectedID, original.id)
        XCTAssertEqual(rotated.position, original.position)
        XCTAssertEqual(rotated.rotationDegrees, angles)
        XCTAssertEqual(rotated.model.joints.map(\.position), original.model.joints.map(\.position))
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: folder) }
        try await editor.saveScene(to: folder)
        try editor.openScene(EditorScene.load(from: folder), from: folder)
        XCTAssertEqual(editor.scene.entity(original.id)?.rotationDegrees, angles)
        XCTAssertEqual(editor.saveStatus, .saved(folder))
    }

    func testTableRotationUpdatesPlacementSurfaceAndPreservesIndependentObjects() throws {
        var scene = EditorScene()
        let table = scene.addTable()
        let cube = scene.addCube()
        let original = try XCTUnwrap(scene.entity(cube))
        XCTAssertTrue(scene.rotate(table, to: SIMD3(0, 0, 90)))
        // The long side of the tabletop now extends along world Y.
        XCTAssertTrue(scene.move(cube, to: SIMD3(0, 0.33, EditorScene.tableHeight), on: table))
        let placed = try XCTUnwrap(scene.entity(cube))
        XCTAssertTrue(scene.rotate(table, to: SIMD3(90, 0, 90)))
        XCTAssertEqual(scene.entity(cube)?.position, placed.position)
        XCTAssertEqual(scene.entity(cube)?.rotationDegrees, original.rotationDegrees)
        XCTAssertNil(scene.entity(cube)?.support)
        XCTAssertFalse(scene.move(cube, to: placed.position, on: table))
        XCTAssertTrue(scene.rotate(cube, to: SIMD3(0, 37, 12)))
    }

    func testBoxDimensionsAndPlacementBetweenLegs() throws {
        var scene = EditorScene()
        let table = scene.addTable()
        let box = scene.addCube()
        XCTAssertTrue(
            scene.configure(box, position: .zero, rotation: SIMD3(0, 90, 0), fixed: true, size: SIMD3(0.10, 0.06, 0.04))
        )
        let root = try XCTUnwrap(scene.description.joints.last)
        XCTAssertEqual(root.kind, .fixed)
        XCTAssertLessThan(simd_distance(root.parentFrame.position, SIMD3(0, 0, 0.05)), 1e-9)
        XCTAssertEqual(scene.description.shapes.last?.geometry, .box(halfExtents: SIMD3(0.05, 0.03, 0.02)))
        XCTAssertFalse(scene.move(box, to: SIMD3(0.34, 0.22, 0), on: nil))
        XCTAssertFalse(
            scene.configure(box, position: .zero, rotation: .zero, fixed: false, size: SIMD3(0.05, 0.05, 0.29)))
        XCTAssertTrue(scene.move(table, to: SIMD3(1, 0, 0), on: nil))
        XCTAssertEqual(scene.entity(box)?.position, .zero)
    }

    func testOccludedFloorPlacementAndPreviewReset() async throws {
        try await MainActor.run {
            let editor = try SceneEditor()
            try editor.addObject(EditorCatalog.table)
            try editor.addObject(EditorCatalog.cube)
            let id = try XCTUnwrap(editor.scene.entities.last?.id)
            editor.select(id)
            let side = SIMD3<Float>(0, -1, 0.1)
            let direction = simd_normalize(-side)
            try editor.click(PointerRay(origin: side, direction: direction, eye: side, forward: direction))
            let floorPosition = try XCTUnwrap(editor.scene.entity(id)?.position)
            XCTAssertLessThan(simd_length(floorPosition), 1e-6)
            XCTAssertNil(editor.scene.entity(id)?.support)
            editor.select(id)
            editor.placeOnFloor = true
            let aboveLeg = SIMD3<Float>(0.34, 0.22, 1)
            let down = SIMD3<Float>(0, 0, -1)
            try editor.click(PointerRay(origin: aboveLeg, direction: down, eye: aboveLeg, forward: down))
            XCTAssertNotNil(editor.placementMessage)
            XCTAssertEqual(editor.selectedID, id)
            let front = SIMD3<Float>(0, -1, 0.015)
            let towardBox = SIMD3<Float>(0, 1, 0)
            try editor.click(PointerRay(origin: front, direction: towardBox, eye: front, forward: towardBox))
            XCTAssertNil(editor.selectedID)
            editor.select(id)
            editor.placeOnFloor = true
            let eye = SIMD3<Float>(0.125, 0, 1)
            try editor.click(PointerRay(origin: eye, direction: SIMD3(0, 0, -1), eye: eye, forward: SIMD3(0, 0, -1)))
            XCTAssertEqual(editor.scene.entity(id)?.position, SIMD3(0.125, 0, 0))
            XCTAssertNil(editor.scene.entity(id)?.support)
            editor.select(id)
            try editor.configureSelection(
                position: SIMD3(1, 0, 0.5), rotation: SIMD3(10, 20, 30), fixed: false, size: SIMD3(0.10, 0.06, 0.04))
            let player = editor.stage.player
            let authored = editor.scene.description.joints.last?.position
            try editor.togglePreview()
            editor.stage.player.advance(wallSeconds: 1.0 / 30)
            try editor.togglePreview()
            XCTAssertTrue(editor.stage.player === player)
            XCTAssertEqual(editor.scene.description.joints.last?.position, authored)
        }
    }
}

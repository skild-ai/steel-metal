// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import Solver
import SteelViewer
@testable import SteelViewerEditor
import XCTest

final class EditorRobotControlsTests: XCTestCase {
    func testCommandsReachOnlyTheSelectedInstance() async throws {
        let robot = try XCTUnwrap(EditorCatalog().robots.first { $0.name == "Two-link arm" })
        var arm = try SceneEditor.importRobot(at: robot.url).scene
        let joint = try XCTUnwrap(arm.joints.firstIndex { $0.kind == .revolute })
        arm.joints[joint].dofs[0].drive = .init(stiffness: 20, damping: 1)
        arm.actuators = [.init(name: "Servo", joint: joint, kind: .position, controlRange: -0.4...0.4)]
        var scene = EditorScene()
        scene.addCube()
        scene.addRobot(arm)
        scene.addRobot(arm)
        let compiled = try SceneCompiler.compile(scene.description)
        let controls = RobotJointControls(scene: scene, compiled: compiled)
        XCTAssertEqual(controls.joints.count, 2)
        let first = controls.joints[0], second = controls.joints[1]
        XCTAssertNotEqual(first.id, second.id)
        let content = try SimulationContent.description(scene.description) { _ in controls }
        let session = try SimulationSession(content: content, backend: .metal)
        await controls.set(2, for: second)
        XCTAssertEqual(controls.target(first), 0)
        XCTAssertEqual(controls.target(second), 0.4)
        try session.step(frames: 4)
        XCTAssertEqual(session.state.targetPos[first.id], 0)
        XCTAssertEqual(session.state.targetPos[second.id], 0.4, accuracy: 1e-6)
    }

    func testResetButtonRestoresEveryRobotAndItsDriveTargets() async throws {
        try await MainActor.run {
            let entry = try XCTUnwrap(EditorCatalog().robots.first { $0.name == "Two-link arm" })
            var robot = try SceneEditor.importRobot(at: entry.url).scene
            for index in robot.joints.indices where robot.joints[index].kind == .revolute {
                let home = index.isMultiple(of: 2) ? 0.2 : -0.15
                robot.joints[index].dofs[0].drive = .init(stiffness: 20, damping: 1, targetPosition: home)
                robot.actuators.append(.init(name: robot.joints[index].name, joint: index, kind: .position))
            }
            var scene = EditorScene()
            scene.addRobot(robot)
            scene.addRobot(robot)
            let compiled = try SceneCompiler.compile(scene.description)
            let controls = RobotJointControls(scene: scene, compiled: compiled)
            let content = try SimulationContent.description(scene.description) { _ in controls }
            let session = try SimulationSession(content: content, backend: .metal)
            let editor = try SceneEditor()
            let render = try RenderScene(
                device: editor.stage.renderer.device, visuals: content.visuals, worlds: 1,
                poses: session.bodyPoses(), textures: editor.stage.textures)
            let player = SessionPlayer(session: session, renderScene: render, playing: false)
            try editor.stage.replace(player: player)
            let toolbar = PlayerModel(stage: editor.stage)

            let initial = session.state
            let initialPoses = session.bodyPoses()
            let initialTargets = controls.joints.map(controls.target)
            XCTAssertEqual(initialTargets.count, 4)
            XCTAssertTrue(initialTargets.allSatisfy { $0 != 0 })
            for joint in controls.joints { controls.set(0.5, for: joint) }
            for _ in 0..<6 {
                toolbar.stepOnce()
                player.advance(wallSeconds: 0)
            }
            XCTAssertNotEqual(session.state.q, initial.q)
            XCTAssertNotEqual(session.state.qd, initial.qd)
            XCTAssertNotEqual(session.bodyPoses(), initialPoses)
            XCTAssertNotEqual(session.state.targetPos, initial.targetPos)

            toolbar.reset()
            XCTAssertNil(toolbar.status.error)
            XCTAssertEqual(toolbar.status.frame, 0)
            XCTAssertEqual(session.state.time, initial.time)
            XCTAssertEqual(session.state.q, initial.q)
            XCTAssertEqual(session.state.qd, initial.qd)
            XCTAssertEqual(session.state.targetPos, initial.targetPos)
            XCTAssertEqual(session.state.targetVel, initial.targetVel)
            XCTAssertEqual(session.state.appliedTau, initial.appliedTau)
            XCTAssertEqual(session.state.bodyWrenches, initial.bodyWrenches)
            XCTAssertEqual(session.bodyPoses(), initialPoses)
            XCTAssertEqual(controls.joints.map(controls.target), initialTargets)

            // The first controller tick after reset must also use the authored targets.
            toolbar.stepOnce()
            player.advance(wallSeconds: 0)
            XCTAssertEqual(session.frame, 1)
            XCTAssertEqual(session.state.targetPos, initial.targetPos)
        }
    }

    func testFloatingRobotStartsOnFloorRegardlessOfInsertionOrder() {
        let robot = SceneDescription.editorBox(half: .init(repeating: 0.05))
        for tableFirst in [true, false] {
            var scene = EditorScene()
            if tableFirst { scene.addTable() }
            let id = scene.addRobot(robot)
            if !tableFirst { scene.addTable() }
            XCTAssertEqual(scene.entity(id)?.position.z, 0)
            XCTAssertNil(scene.entity(id)?.support)
        }
    }
}

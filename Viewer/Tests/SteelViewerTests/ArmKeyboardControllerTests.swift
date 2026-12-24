// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene
import Solver
import SteelViewer
import SteelViewerRender
import XCTest
import simd

final class ArmKeyboardControllerTests: XCTestCase {
    private func makeArmModel(withGripper: Bool = true, freeBase: Bool = false, driven: Bool = true) -> (
        model: SteelModel, jointNames: [String], bodyNames: [String]
    ) {
        let link = SteelBody(
            mass: 0.4, inertia: F3(0.01, 0.01, 0.01), com: .zero,
            shape: .none, friction: 0.5, restitution: 0)
        let finger = SteelBody(
            mass: 0.05, inertia: F3(0.001, 0.001, 0.001), com: .zero,
            shape: .none, friction: 0.5, restitution: 0)

        func tr(_ p: F3) -> Transform { Transform(position: p, rotation: Quat(real: 1, imag: .zero)) }

        var joints: [SteelJoint] = []
        var bodies: [SteelBody] = []
        var jointNames: [String] = []
        var bodyNames: [String] = []

        if freeBase {
            joints.append(SteelJoint(
                type: .free, parent: -1, child: 0,
                parentAnchor: tr(F3(0, 0, 0.5)), childAnchor: tr(.zero), axis: F3(0, 0, 1)))
            bodies.append(link)
            jointNames.append("root")
            bodyNames.append("base")
        }

        let baseOffset = bodies.count
        var j0 = SteelJoint(
            type: .revolute, parent: freeBase ? 0 : -1, child: Int32(baseOffset),
            parentAnchor: tr(F3(0, 0, 0.1)), childAnchor: tr(.zero), axis: F3(0, 0, 1))
        var j1 = SteelJoint(
            type: .revolute, parent: Int32(baseOffset), child: Int32(baseOffset + 1),
            parentAnchor: tr(F3(0, 0, 0.15)), childAnchor: tr(F3(0, 0, -0.1)), axis: F3(0, 1, 0))
        var j2 = SteelJoint(
            type: .revolute, parent: Int32(baseOffset + 1), child: Int32(baseOffset + 2),
            parentAnchor: tr(F3(0, 0, 0.15)), childAnchor: tr(F3(0, 0, -0.1)), axis: F3(0, 1, 0))

        for j in [j0, j1, j2] { _ = j }
        if driven {
            j0.targetKe = 80; j0.targetKd = 8; j0.limitLower = -2.5; j0.limitUpper = 2.5
            j1.targetKe = 80; j1.targetKd = 8; j1.limitLower = -2.0; j1.limitUpper = 2.0
            j2.targetKe = 80; j2.targetKd = 8; j2.limitLower = -2.0; j2.limitUpper = 2.0
        }
        joints.append(contentsOf: [j0, j1, j2])
        bodies.append(contentsOf: [link, link, link])
        jointNames.append(contentsOf: ["shoulder_yaw", "shoulder_pitch", "elbow_pitch"])
        bodyNames.append(contentsOf: ["arm_base", "upper_arm", "forearm"])

        if withGripper {
            let wristBody = Int32(baseOffset + 2)
            var gL = SteelJoint(
                type: .prismatic, parent: wristBody, child: Int32(baseOffset + 3),
                parentAnchor: tr(F3(0, 0.02, 0.12)), childAnchor: tr(.zero), axis: F3(0, 1, 0))
            var gR = SteelJoint(
                type: .prismatic, parent: wristBody, child: Int32(baseOffset + 4),
                parentAnchor: tr(F3(0, -0.02, 0.12)), childAnchor: tr(.zero), axis: F3(0, -1, 0))
            if driven {
                gL.targetKe = 200; gL.targetKd = 15; gL.limitLower = 0.0; gL.limitUpper = 0.04
                gR.targetKe = 200; gR.targetKd = 15; gR.limitLower = 0.0; gR.limitUpper = 0.04
            }
            joints.append(contentsOf: [gL, gR])
            bodies.append(contentsOf: [finger, finger])
            jointNames.append(contentsOf: ["left_finger_joint", "right_finger_joint"])
            bodyNames.append(contentsOf: ["left_finger", "right_finger"])
        }

        let model = SteelModel(
            articulations: [SteelArticulation(bodies: bodies, joints: joints)],
            worlds: 1, gravity: .zero)
        return (model, jointNames, bodyNames)
    }

    func testKeyMappingWASDQERFAndPrecisionAndActions() {
        // Camera looking along +Y (eye at (0, -2, 1), target at (0, 0, 0)).
        let cam = VisualCamera(eye: SIMD3(0, -2, 1), target: SIMD3(0, 0, 0))

        let fwd = ArmKeyMapping.input(heldKeys: ["w"], camera: cam, precision: false)
        XCTAssertEqual(fwd.linearVelocity.y, ArmKeyMapping.defaultLinearSpeed, accuracy: 1e-4)
        XCTAssertEqual(fwd.linearVelocity.x, 0, accuracy: 1e-4)
        XCTAssertEqual(fwd.linearVelocity.z, 0, accuracy: 1e-4)

        let rightUp = ArmKeyMapping.input(heldKeys: ["d", "e"], camera: cam, precision: false)
        XCTAssertGreaterThan(rightUp.linearVelocity.x, 0)
        XCTAssertGreaterThan(rightUp.linearVelocity.z, 0)
        XCTAssertEqual(simd_length(rightUp.linearVelocity), ArmKeyMapping.defaultLinearSpeed, accuracy: 1e-4)

        let downSlow = ArmKeyMapping.input(heldKeys: ["q"], camera: cam, precision: true)
        XCTAssertEqual(
            downSlow.linearVelocity.z,
            -ArmKeyMapping.defaultLinearSpeed * ArmKeyMapping.precisionScale,
            accuracy: 1e-4)

        let squeeze = ArmKeyMapping.input(heldKeys: ["f"], camera: cam, precision: false)
        XCTAssertEqual(squeeze.gripperVelocity, ArmKeyMapping.defaultGripperSpeed, accuracy: 1e-4)

        let release = ArmKeyMapping.input(heldKeys: ["r"], camera: cam, precision: false)
        XCTAssertEqual(release.gripperVelocity, -ArmKeyMapping.defaultGripperSpeed, accuracy: 1e-4)

        let orient = ArmKeyMapping.input(heldKeys: ["j"], camera: cam, precision: false)
        XCTAssertEqual(orient.angularVelocity.z, ArmKeyMapping.defaultAngularSpeed, accuracy: 1e-4)

        XCTAssertEqual(ArmKeyMapping.action(for: "g"), .toggleGripper)
        XCTAssertEqual(ArmKeyMapping.action(for: "x"), .resyncTarget)
        XCTAssertEqual(ArmKeyMapping.action(for: "", keyCode: 48), .cycleArm)
        XCTAssertTrue(ArmKeyMapping.isMovementKey("w"))
        XCTAssertTrue(ArmKeyMapping.isMovementKey("f"))
        XCTAssertFalse(ArmKeyMapping.isMovementKey("z"))
    }

    func testArmDetectionIdentifiesFixedBaseArmAndGripperAndSkipsFreeOrPassiveModels() {
        let drivenArm = makeArmModel(withGripper: true, freeBase: false, driven: true)
        let rigs = ArmKeyboardController.detectRigs(
            in: drivenArm.model, jointNames: drivenArm.jointNames, bodyNames: drivenArm.bodyNames)
        XCTAssertEqual(rigs.count, 1)
        XCTAssertEqual(rigs[0].armJoints.count, 3)
        XCTAssertEqual(rigs[0].gripperJoints.count, 2)
        XCTAssertTrue(rigs[0].hasGripper)
        XCTAssertEqual(rigs[0].endEffectorBody, 2)
        XCTAssertEqual(rigs[0].name, "arm_base")

        // Unnamed gripper still detected via sibling leaf pair heuristic.
        let unnamed = ArmKeyboardController.detectRigs(in: drivenArm.model)
        XCTAssertEqual(unnamed.count, 1)
        XCTAssertEqual(unnamed[0].armJoints.count, 3)
        XCTAssertEqual(unnamed[0].gripperJoints.count, 2)

        // Floating-base robot is not classified as a fixed-base arm.
        let freeRobot = makeArmModel(withGripper: true, freeBase: true, driven: true)
        XCTAssertTrue(ArmKeyboardController.detectRigs(in: freeRobot.model).isEmpty)

        // Passive undriven linkage (targetKe == 0) is not classified as a controllable arm.
        let passive = makeArmModel(withGripper: false, freeBase: false, driven: false)
        XCTAssertTrue(ArmKeyboardController.detectRigs(in: passive.model).isEmpty)
    }

    func testEndEffectorIKMovesTowardTargetAndGripperSqueezesAndReleases() throws {
        let (model, jointNames, bodyNames) = makeArmModel(withGripper: true, freeBase: false, driven: true)
        guard let controller = ArmKeyboardController(model: model, jointNames: jointNames, bodyNames: bodyNames) else {
            XCTFail("Expected arm controller to be created")
            return
        }
        let cpu = SteelCPUSolver(
            model: model, options: SteelOptions(), capacity: SteelCapacity(maxRowsPerWorld: 64))
        var state = SteelState(model: model)
        // Start slightly bent away from straight-up singularity with gripper open (0.04 m).
        state.q[1] = 0.4
        state.q[2] = 0.5
        state.q[3] = 0.04
        state.q[4] = 0.04
        for d in 0..<model.dofCount { state.targetPos[d] = state.q[d] }
        controller.reset(state: state, kinematics: cpu)

        // Passive until input arrives.
        XCTAssertFalse(controller.apply(dt: 1.0 / 60.0, state: &state, kinematics: cpu))
        XCTAssertFalse(controller.status.active)

        let rig = controller.activeRig
        let startEE = cpu.worldBodyStates(state)[rig.endEffectorBody].pose.point(rig.endEffectorLocalPoint)

        // Command -X/+Y end-effector motion (inside workspace) and squeeze gripper (F) for ~0.42 s, then settle.
        controller.setInput(ArmControlInput(
            linearVelocity: SIMD3(-0.15, 0.15, 0),
            gripperVelocity: ArmKeyMapping.defaultGripperSpeed))
        for _ in 0..<25 {
            XCTAssertTrue(controller.apply(dt: 1.0 / 60.0, state: &state, kinematics: cpu))
            for _ in 0..<4 { try cpu.stepChecked(&state, dt: 1.0 / 240.0) }
        }
        controller.setInput(.zero)
        for _ in 0..<20 {
            XCTAssertTrue(controller.apply(dt: 1.0 / 60.0, state: &state, kinematics: cpu))
            for _ in 0..<4 { try cpu.stepChecked(&state, dt: 1.0 / 240.0) }
        }
        XCTAssertTrue(controller.status.active)
        let movedEE = cpu.worldBodyStates(state)[rig.endEffectorBody].pose.point(rig.endEffectorLocalPoint)
        XCTAssertGreaterThan(movedEE.y - startEE.y, 0.04, "EE should move in +Y toward target")
        XCTAssertLessThan(movedEE.x - startEE.x, -0.04, "EE should move in -X toward target")
        XCTAssertLessThan(simd_length(controller.status.targetPosition - movedEE), 0.015,
                          "EE should track IK target closely once settled")
        XCTAssertGreaterThan(controller.status.gripperClosure, 0.5)
        XCTAssertLessThan(state.q[3], 0.025, "Left gripper finger should squeeze toward closed limit")
        XCTAssertLessThan(state.q[4], 0.025, "Right gripper finger should squeeze toward closed limit")

        // Toggle gripper open (G) and release input.
        controller.perform(.toggleGripper, state: state, kinematics: cpu)
        XCTAssertEqual(controller.status.gripperClosure, 0, accuracy: 1e-5)
        for _ in 0..<20 {
            _ = controller.apply(dt: 1.0 / 60.0, state: &state, kinematics: cpu)
            for _ in 0..<4 { try cpu.stepChecked(&state, dt: 1.0 / 240.0) }
        }
        XCTAssertGreaterThan(state.q[3], 0.035, "Left gripper finger should open after toggle")
        XCTAssertGreaterThan(state.q[4], 0.035, "Right gripper finger should open after toggle")

        // Reset returns controller to inactive.
        controller.reset(state: state, kinematics: cpu)
        XCTAssertFalse(controller.status.active)
    }

    func testHUDTextFormatsArmControlHintAndLiveLine() {
        let status = ArmControlStatus(
            armName: "SO-101", armIndex: 0, armCount: 2,
            active: true, hasGripper: true,
            targetPosition: SIMD3(0.12, -0.34, 0.56), gripperClosure: 0.75)
        let hint = HUDText.armControlHint(status)
        XCTAssertTrue(hint.contains("WASD/QE"))
        XCTAssertTrue(hint.contains("F/R"))
        XCTAssertTrue(hint.contains("Tab"))
        let line = HUDText.armControlLine(status)
        XCTAssertTrue(line.contains("SO-101 (1/2)"))
        XCTAssertTrue(line.contains("0.12"))
        XCTAssertTrue(line.contains("Grip 75%"))
    }
}

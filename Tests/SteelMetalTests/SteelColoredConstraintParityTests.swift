// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import SteelCore
import XCTest
import simd
@testable import SteelMetal

final class SteelColoredConstraintParityTests: XCTestCase {
    private func run(
        _ model: SteelModel, from initial: SteelState, frames: Int
    ) throws -> (state: SteelState, scene: ColoredPackedScene) {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var options = SteelOptions.newtonSteel
        options.angularDamping = 0
        options.iterations = 12
        let input = try ColoredSceneInput(
            name: "compiled constraints", model: model, state: initial, options: options, frameDuration: 0.01, substeps: 1)
        let packed = try ColoredScenePacker.pack(input)
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        for _ in 0..<frames {
            let command = try solver.step()
            command.waitUntilCompleted()
            XCTAssertNil(command.error)
        }
        var result = initial
        solver.readJointState(coordinates: &result.q, rates: &result.qd)
        XCTAssertTrue(result.q.allSatisfy(\.isFinite))
        XCTAssertTrue(result.qd.allSatisfy(\.isFinite))
        return (result, packed)
    }

    func testCompiledD6MimicUsesExactlyTheAuthoredCoordinatePairs() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let x = F3(1, 0, 0), y = F3(0, 1, 0)
        let joints = (0..<2).map { i in
            SteelJoint(type: .d6, parent: Int32(i - 1), child: Int32(i), armature: 0,
                       d6Axes: [x, y], d6LinearDofCount: 2)
        }
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: [body, body], joints: joints)], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.mimicConstraints = [
            SteelMimicConstraint(followerDof: 2, leaderDof: 1, followerCoordinate: 2, leaderCoordinate: 1,
                                 offset: 0.25, scale: -0.5),
            SteelMimicConstraint(followerDof: 3, leaderDof: 0, followerCoordinate: 3, leaderCoordinate: 0,
                                 offset: -0.1, scale: 2),
        ]
        var initial = SteelState(model: model)
        initial.q = [0.06, 0.12, 0.16, 0.09]
        let result = try run(model, from: initial, frames: 60)
        XCTAssertEqual(result.scene.constants["NMIMIC"], 2)
        XCTAssertEqual(result.state.q[2], 0.25 - 0.5 * result.state.q[1], accuracy: 1e-5)
        XCTAssertEqual(result.state.q[3], -0.1 + 2 * result.state.q[0], accuracy: 1e-5)
    }

    func testCompiledMimicCanJoinWorldRootedTrees() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let joint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0), armature: 0)
        let tree = SteelArticulation(bodies: [body], joints: [joint])
        var model = SteelModel(articulations: [tree, tree], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.mimicConstraints = [
            SteelMimicConstraint(followerDof: 1, leaderDof: 0, followerCoordinate: 1, leaderCoordinate: 0,
                                 offset: -0.05, scale: -1)
        ]
        var initial = SteelState(model: model)
        initial.q = [0.3, 0.7]
        let result = try run(model, from: initial, frames: 60)
        XCTAssertEqual(result.scene.constants["NA"], 1)
        XCTAssertEqual(result.state.q[1] + result.state.q[0], -0.05, accuracy: 1e-5)
    }

    func testCompiledCrossArticulationHingePinsAndAlignsWithoutLockingSpin() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let axis = F3(0, 0, 1)
        let hinge = SteelLoopClosure(bodyA: 0, bodyB: 1, rA: .zero, rB: .zero, lockRotation: false, hingeAxes: (axis, axis))
        let tilt = Quat(angle: 0.35, axis: F3(0, 1, 0))
        for type in [SteelJointType.free, .ball] {
            let root = SteelJoint(type: type, parent: -1, child: 0, armature: 0)
            let single = SteelArticulation(bodies: [body], joints: [root])
            var model = SteelModel(articulations: [single, single], worlds: 1, gravity: .zero, closures: [hinge])
            model.groundEnabled = false
            var initial = SteelState(model: model)
            if type == .free { initial.q.replaceSubrange(7..<10, with: [0.02, -0.03, 0.04]) }
            initial.q.replaceSubrange((initial.q.count - 4)..<initial.q.count,
                                      with: [tilt.imag.x, tilt.imag.y, tilt.imag.z, tilt.real])
            initial.qd[initial.qd.count - 1] = 1
            let result = try run(model, from: initial, frames: 90)
            XCTAssertEqual(result.scene.constants["NLOOP"], 0)
            XCTAssertEqual(result.scene.constants["PIN_HINGES"], 1)
            let poses = SteelCPUSolver(model: model).worldBodyStates(result.state)
            XCTAssertLessThan(simd_length(poses[0].pose.position - poses[1].pose.position), 1e-4)
            let a = poses[0].pose.rotation.act(axis), b = poses[1].pose.rotation.act(axis)
            XCTAssertGreaterThan(simd_dot(a, b), 0.9999)
            XCTAssertGreaterThan(simd_dot(poses[1].angularVelocity - poses[0].angularVelocity, a), 0.9)
        }
    }

}

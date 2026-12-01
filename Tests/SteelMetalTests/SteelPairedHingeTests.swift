// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import SteelCore
@testable import SteelMetal

final class SteelPairedHingeTests: XCTestCase {
    func scene(explicit: Bool = false, reverseSecond: Bool = false) -> PhysicsScene {
        var s = PhysicsScene(name: "equivalent point-pair hinge")
        let qA = Quat(angle: 0.3, axis: F3(0, 0, 1))
        let qB = Quat(angle: 0.4, axis: F3(1, 0, 0)) * qA
        let pA = F3(0, 0, 1), pB = F3(1, 0, 1), center = F3(0.5, 0, 1)
        _ = s.addBody(
            size: F3(0.2, 0.3, 0.4), density: 10, friction: 0,
            position: pA, rotation: qA)
        _ = s.addBody(
            size: F3(0.3, 0.4, 0.5), density: 10, friction: 0,
            position: pB, rotation: qB)
        let axis = normalize(F3(1, 2, 3))
        let a0 = qA.inverse.act(center - 0.3 * axis - pA)
        let b0 = qB.inverse.act(center - 0.3 * axis - pB)
        let a1 = qA.inverse.act(center + 0.3 * axis - pA)
        let b1 = qB.inverse.act(center + 0.3 * axis - pB)
        if explicit {
            s.addJoint(
                SceneJoint(
                    bodyA: 0, bodyB: 1, rA: a0, rB: b0,
                    stiffnessAng: .infinity, hingeAxis: normalize(b1 - b0), armature: 0.5))
        } else {
            s.addJoint(SceneJoint(bodyA: 0, bodyB: 1, rA: a0, rB: b0, armature: 0.2))
            s.addJoint(
                SceneJoint(
                    bodyA: reverseSecond ? 1 : 0, bodyB: reverseSecond ? 0 : 1,
                    rA: reverseSecond ? b1 : a1, rB: reverseSecond ? a1 : b1, armature: 0.3))
        }
        return s
    }

    func testPairedPointsMatchExplicitHingeAndSumRotorInertia() throws {
        let reference = try SteelSceneCompiler.compile(from: scene(explicit: true), gravity: .zero)
        for reversed in [false, true] {
            let compiled = try SteelSceneCompiler.compile(from: scene(reverseSecond: reversed), gravity: .zero)
            XCTAssertEqual(compiled.model.jointType, reference.model.jointType)
            XCTAssertEqual(compiled.model.dofCount, 7)
            XCTAssertEqual(compiled.model.closureBodyA.count, 0)
            XCTAssertEqual(compiled.model.armature.last!, 0.5)
            var options = SteelOptions()
            options.iterations = 0
            options.velocityIterations = 0
            let contacts = RigidContactStream(capacity: 0)
            for backend in ["cpu", "serial"] {
                func run(_ m: SteelModel) throws -> SteelState {
                    var state = SteelState(model: m)
                    state.appliedTau[6] = 0.2
                    if backend == "cpu" {
                        let cpu = SteelCPUSolver(model: m, options: options)
                        for _ in 0..<60 { try cpu.step(&state, contacts: contacts, dt: 1 / 240) }
                    } else {
                        let gpu = try SteelMetalSolver(model: m, options: options)
                        gpu.upload(state)
                        for _ in 0..<60 { try gpu.run(steps: 1, dt: 1 / 240, contacts: contacts) }
                        gpu.download(into: &state)
                    }
                    return state
                }
                let expected = try run(reference.model), actual = try run(compiled.model)
                for (a, b) in zip(actual.q + actual.qd, expected.q + expected.qd) {
                    XCTAssertEqual(a, b, accuracy: 1e-6, backend)
                }
            }
        }
    }

    func testIncompatibleAndBreakablePairsKeepPointSemantics() throws {
        for variant in 0..<3 {
            var s = scene()
            switch variant {
            case 0: s.joints[1].rB.x += 0.001
            case 1: s.joints[1].fracture = 1
            default:
                s.joints[1].rA = s.joints[0].rA
                s.joints[1].rB = s.joints[0].rB
            }
            let compiled = try SteelSceneCompiler.compile(from: s)
            XCTAssertFalse(compiled.model.jointType.contains(SteelJointType.revolute.rawValue))
            XCTAssertEqual(compiled.model.closureBodyA.count, 1)
        }
        let limited = SteelSceneCompiler.TreeBudget(jointDofs: 0, joints: 28)
        let compiled = try SteelSceneCompiler.compile(from: scene(), budget: limited)
        XCTAssertEqual(compiled.model.closureBodyA.count, 2)
        XCTAssertEqual(compiled.model.closureArmature.reduce(0, +), 0.5)
    }


}

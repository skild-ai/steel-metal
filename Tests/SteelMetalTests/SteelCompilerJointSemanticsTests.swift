// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import SteelCore
@testable import SteelMetal

final class SteelCompilerJointSemanticsTests: XCTestCase {
    /// Ball joints on a fixed support exercise compilation of a 39-DOF tree and smaller tree budgets.
    static func anchoredChain(links: Int = 13) -> PhysicsScene {
        var scene = PhysicsScene(name: "anchored ball joints")
        let origin = F3(1, 0, 2)
        var parent = scene.addBody(size: F3(repeating: 0.2), density: 0, friction: 0.5, position: origin)
        let half = F3(0.15, 0, 0)
        for i in 0..<links {
            let body = scene.addBody(size: F3(0.3, 0.08, 0.08), density: 1, friction: 0.5,
                                     position: origin + Float(2 * i + 1) * half)
            scene.addJoint(SceneJoint(bodyA: parent, bodyB: body, rA: i == 0 ? .zero : half,
                                      rB: -half, armature: 0.02, passiveDamping: 0.0001))
            parent = body
        }
        return scene
    }

    private func chain() -> PhysicsScene {
        var scene = PhysicsScene(name: "compiler-joint-semantics")
        for i in 0..<3 {
            scene.addBody(
                size: F3(repeating: 0.2), density: 500, friction: 0,
                position: F3(0, 0, 1 + Float(i) * 0.3), shape: .sphere)
        }
        scene.joints = (0..<2).map { i in
            SceneJoint(bodyA: i, bodyB: i + 1, rA: F3(0, 0, 0.3), rB: .zero)
        }
        return scene
    }

    func testOnlyTheCyclicComponentUsesTheCompactTreeBudget() throws {
        var scene = PhysicsScene(name: "open chain and closed linkage")
        let chainCount = 144, ringCount = 48
        for i in 0..<(chainCount + ringCount) {
            scene.addBody(size: F3(repeating: 0.1), density: 500, friction: 0,
                          position: .zero, shape: .sphere)
            if i == 0 || i == chainCount { continue }
            var joint = SceneJoint(bodyA: i - 1, bodyB: i, rA: .zero, rB: .zero)
            if i < chainCount {
                joint.hingeAxis = F3(0, 0, 1)
                joint.stiffnessAng = .infinity
            }
            scene.joints.append(joint)
        }
        scene.joints.append(SceneJoint(bodyA: chainCount + ringCount - 1, bodyB: chainCount,
                                       rA: .zero, rB: .zero))
        let compiled = try SteelSceneCompiler.compile(from: scene)
        let model = compiled.model
        let chainTip = try XCTUnwrap(compiled.bodyMap.steelBodyOfSceneBody[chainCount - 1])
        let chainArt = Int(model.jointArticulation[chainTip])
        XCTAssertEqual(model.articulationJointStart[chainArt + 1] - model.articulationJointStart[chainArt],
                       Int32(chainCount))
        for i in chainCount..<(chainCount + ringCount) {
            let link = try XCTUnwrap(compiled.bodyMap.steelBodyOfSceneBody[i])
            let art = Int(model.jointArticulation[link])
            XCTAssertLessThanOrEqual(model.articulationDofCount[art], 64)
        }
    }

    func testBudgetCutPreservesRelativeRotorInertiaAndTorqueResponse() throws {
        var scene = chain()
        scene.joints[1].armature = 0.02
        let compiled = try SteelSceneCompiler.compile(
            from: scene, gravity: .zero,
            budget: .init(jointDofs: 24, joints: 1))
        let model = compiled.model
        let child = try XCTUnwrap(compiled.bodyMap.steelBodyOfSceneBody[2])
        let joint = try XCTUnwrap(model.jointChild.firstIndex(of: Int32(child)))
        XCTAssertEqual(model.jointType[joint], SteelJointType.ball.rawValue)
        let ds = Int(model.jointQdStart[joint])
        XCTAssertEqual(Array(model.armature[ds..<ds + 3]), [0.02, 0.02, 0.02])
        XCTAssertEqual(model.closureBodyA.count, 1)
        let parent = try XCTUnwrap(compiled.bodyMap.steelBodyOfSceneBody[1])
        let ip = model.bodyInertia[parent].z, ic = model.bodyInertia[child].z
        // Equal-axis spin leaves the closure's coincident anchors at rest.
        // Eliminate the free parent's angular velocity from the 2x2 mass
        // matrix: rotor inertia acts on relative wrist speed, not world spin.
        let effectiveInertia = ic + 0.02 - ic * ic / (ip + ic)
        let dt: Float = 0.001
        var state = compiled.initialState
        state.appliedTau[ds + 2] = 1
        var options = SteelOptions()
        options.angularDamping = 0
        let cpu = SteelCPUSolver(model: model, options: options)
        let empty = RigidContactStream(capacity: 0)
        var reference = state
        try cpu.step(&reference, contacts: empty, dt: dt)
        XCTAssertEqual(reference.qd[ds + 2], dt / effectiveInertia, accuracy: 1e-6)
        let gpu = try SteelMetalSolver(model: model, options: options)
        gpu.upload(state)
        try gpu.run(steps: 1, dt: dt, contacts: empty)
        var result = state
        gpu.download(into: &result)
        XCTAssertEqual(result.qd[ds + 2], dt / effectiveInertia, accuracy: 1e-6)
    }

    func testBudgetCutPreservesHingeAxisLimitsAndDrive() throws {
        var scene = chain()
        scene.joints[1].hingeAxis = F3(0, 0, 1)
        scene.joints[1].stiffnessAng = .infinity
        scene.joints[1].limitLo = -0.4
        scene.joints[1].limitHi = 0.6
        scene.joints[1].motorTorque = 3
        scene.joints[1].motorStiffness = 400
        scene.joints[1].motorTarget = 0.2
        let compiled = try SteelSceneCompiler.compile(
            from: scene,
            budget: .init(jointDofs: 24, joints: 1))
        let child = try XCTUnwrap(compiled.bodyMap.steelBodyOfSceneBody[2])
        let model = compiled.model
        let joint = try XCTUnwrap(model.jointChild.firstIndex(of: Int32(child)))
        XCTAssertEqual(model.jointType[joint], SteelJointType.revolute.rawValue)
        let ds = Int(model.jointQdStart[joint])
        XCTAssertEqual(model.limitLower[ds], -0.4)
        XCTAssertEqual(model.limitUpper[ds], 0.6)
        XCTAssertEqual(model.effortLimit[ds], 3)
        XCTAssertGreaterThan(model.targetKe[ds], 0)
    }

    func testRequiredHingeOutranksOptionalRotorRegardlessOfAuthoredOrder() throws {
        for secondInbound in [false, true] {
            for reversed in [false, true] {
                var scene = chain()
                scene.joints[0].armature = 0.02
                scene.joints[1].hingeAxis = F3(0, 0, 1)
                scene.joints[1].stiffnessAng = .infinity
                scene.joints[1].limitLo = -0.4
                scene.joints[1].limitHi = 0.6
                scene.joints[1].motorTorque = 3
                scene.joints[1].motorStiffness = 400
                scene.joints[1].motorTarget = 0.2
                if secondInbound {
                    scene.joints[1].bodyA = 2
                    scene.joints[1].bodyB = 1
                    scene.joints[1].rA = F3(0, 0, -0.3)
                }
                if reversed { scene.joints.reverse() }
                let budget: SteelSceneCompiler.TreeBudget =
                    secondInbound
                    ? .metal : .init(jointDofs: 24, joints: 1)
                let support = SteelSceneCompiler.supportReport(for: scene, budget: budget)
                XCTAssertTrue(
                    support.supported,
                    "secondInbound=\(secondInbound), reversed=\(reversed): \(support.summary)")
                guard support.supported else { continue }
                let compiled = try SteelSceneCompiler.compile(from: scene, budget: budget)
                let child = try XCTUnwrap(compiled.bodyMap.steelBodyOfSceneBody[secondInbound ? 1 : 2])
                let model = compiled.model
                let joint = try XCTUnwrap(model.jointChild.firstIndex(of: Int32(child)))
                XCTAssertEqual(model.jointType[joint], SteelJointType.revolute.rawValue)
                let ds = Int(model.jointQdStart[joint])
                XCTAssertEqual(model.limitLower[ds], -0.4)
                XCTAssertEqual(model.limitUpper[ds], 0.6)
                XCTAssertEqual(model.effortLimit[ds], 3)
                XCTAssertGreaterThan(model.targetKe[ds], 0)
                XCTAssertEqual(model.closureArmature, [0.02])
            }
        }
    }

    func testHingeCycleRejectsAndBreakableRotorPreservesItsInertia() throws {
        var scene = chain()
        scene.joints.append(SceneJoint(bodyA: 2, bodyB: 0, rA: F3(0, 0, -0.6), rB: .zero))
        for j in scene.joints.indices {
            scene.joints[j].hingeAxis = F3(0, 0, 1)
            scene.joints[j].stiffnessAng = .infinity
        }
        for budget in [SteelSceneCompiler.TreeBudget.metal, .cpu] {
            XCTAssertFalse(SteelSceneCompiler.supportReport(for: scene, budget: budget).supported)
            XCTAssertThrowsError(try SteelSceneCompiler.compile(from: scene, budget: budget)) {
                XCTAssertTrue(String(describing: $0).contains("hinge"))
            }
        }
        scene = chain()
        scene.joints[1].armature = 0.02
        scene.joints[1].fracture = 10
        let rotor = try SteelSceneCompiler.compile(from: scene)
        XCTAssertEqual(rotor.model.closureArmature, [0.02])
        XCTAssertEqual(rotor.model.closureFracture, [10])
    }

    func testSupportUsesTheSelectedBudgetAndRejectsInvalidEndpoints() throws {
        var scene = chain()
        for i in scene.joints.indices { scene.joints[i].armature = 0.02 }
        let tiny = SteelSceneCompiler.TreeBudget(jointDofs: 3, joints: 1)
        let cut = try SteelSceneCompiler.compile(from: scene, budget: tiny)
        XCTAssertTrue(cut.support.supported)
        XCTAssertEqual(cut.model.closureArmature, [0.02])
        XCTAssertEqual(cut.model.armature.filter { $0 == 0.02 }.count, 3)
        XCTAssertTrue(SteelSceneCompiler.supportReport(for: scene, budget: .cpu).supported)
        XCTAssertNoThrow(try SteelSceneCompiler.compile(from: scene, budget: .cpu))
        scene.joints[0].bodyB = 99
        XCTAssertThrowsError(try SteelSceneCompiler.compile(from: scene))
    }

    func testMetalKeepsA39DOFChainIntact() throws {
        let compiled = try SteelSceneCompiler.compile(from: SteelCompilerJointSemanticsTests.anchoredChain(), budget: .metal)
        XCTAssertEqual(compiled.model.articulationDofCount.max(), 39)
        XCTAssertTrue(compiled.model.closureBodyA.isEmpty)
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import SteelCore
@testable import SteelMetal

final class SteelWreckingSnapshotTests: XCTestCase {
    /// Preserve the pre-fix diagnostic instead of silently changing its input
    /// when comparing a static body anchor to an equivalent world-space anchor.
    func legacyWorldAnchorScene() -> PhysicsScene {
        var scene = SteelCompilerJointSemanticsTests.anchoredChain()
        var restored = 0
        for i in scene.joints.indices {
            let joint = scene.joints[i]
            guard joint.bodyA >= 0, !scene.bodies[joint.bodyA].isDynamic,
                scene.bodies[joint.bodyB].isDynamic
            else { continue }
            let parent = scene.bodies[joint.bodyA]
            scene.joints[i].rA = parent.position + parent.rotation.act(joint.rA)
            scene.joints[i].bodyA = -1
            restored += 1
        }
        XCTAssertEqual(restored, 1)
        return scene
    }

    func testStaticParentPreservesDynamicsAndExcludesOnlyTheConnectedPair() throws {
        let scene = SteelCompilerJointSemanticsTests.anchoredChain(), legacy = legacyWorldAnchorScene()
        for budget in [SteelSceneCompiler.TreeBudget.cpu, .metal] {
            let current = try SteelSceneCompiler.model(from: scene, worlds: 1, budget: budget)
            let old = try SteelSceneCompiler.model(from: legacy, worlds: 1, budget: budget)
            XCTAssertEqual(current.initialQ, old.initialQ)
            XCTAssertEqual(current.jointParent, old.jointParent)
            XCTAssertEqual(current.bodyMass, old.bodyMass)
            XCTAssertEqual(current.bodyInertia, old.bodyInertia)
            XCTAssertEqual(current.armature, old.armature)
            XCTAssertEqual(current.collisionExcluded, old.collisionExcluded)
            XCTAssertTrue(old.collisionExcludedStatic.isSubset(of: current.collisionExcludedStatic))
            XCTAssertEqual(current.collisionExcludedStatic.count, old.collisionExcludedStatic.count + 1)
            let a = SteelCPUSolver(model: current), b = SteelCPUSolver(model: old)
            var state = SteelState(model: current)
            for d in state.qd.indices { state.qd[d] = Float(d % 7 - 3) * 0.2 }
            a.prepareStep(state, dt: 1.0 / 240)
            b.prepareStep(state, dt: 1.0 / 240)
            XCTAssertEqual(a.bodyComWorld, b.bodyComWorld)
            XCTAssertEqual(a.vHat, b.vHat)
        }
    }
    struct Isolated {
        let model: SteelModel
        let coordinates: Range<Int>
        let velocities: Range<Int>
        let bodies: Range<Int>
        func state(from full: SteelState) -> SteelState {
            var result = SteelState(model: model)
            result.q = Array(full.q[coordinates])
            result.qd = Array(full.qd[velocities])
            result.targetPos = Array(full.targetPos[velocities])
            result.targetVel = Array(full.targetVel[velocities])
            result.appliedTau = Array(full.appliedTau[velocities])
            return result
        }
    }

    func isolate(_ model: SteelModel, articulation art: Int) -> Isolated {
        let start = Int(model.articulationJointStart[art])
        let end = Int(model.articulationJointStart[art + 1])
        let bodies = (start..<end).map { b in
            SteelBody(mass: model.bodyMass[b], inertia: model.bodyInertia[b], com: model.bodyCom[b])
        }
        let joints = (start..<end).map { j -> SteelJoint in
            let d = Int(model.jointQdStart[j]), de = Int(model.jointQdStart[j + 1])
            return SteelJoint(
                type: SteelJointType(rawValue: model.jointType[j])!,
                parent: model.jointParent[j] < 0 ? -1 : model.jointParent[j] - Int32(start),
                child: Int32(j - start), parentAnchor: model.jointXp[j], childAnchor: model.jointXc[j],
                axis: model.jointAxis[j], armature: de > d ? model.armature[d] : 0,
                passiveStiffness: de > d ? model.passiveStiffness[d] : 0,
                passiveDamping: de > d ? model.passiveDamping[d] : 0)
        }
        var isolated = SteelModel(
            articulations: [SteelArticulation(bodies: bodies, joints: joints)],
            worlds: 1, gravity: model.gravity)
        isolated.groundEnabled = false
        return Isolated(
            model: isolated,
            coordinates: Int(model.jointQStart[start])..<Int(model.jointQStart[end]),
            velocities: Int(model.jointQdStart[start])..<Int(model.jointQdStart[end]),
            bodies: start..<end)
    }

    func testIsolatedChainPreservesPoseAndUnconstrainedResponse() throws {
        let scene = legacyWorldAnchorScene()
        var model = try SteelSceneCompiler.model(
            from: scene, worlds: 1, gravity: F3(0, 0, scene.settings.gravity), budget: .cpu)
        model.authoredLinearDamping = 0
        model.authoredAngularDamping = 0
        let art = model.articulationDofCount.indices.max {
            model.articulationDofCount[$0] < model.articulationDofCount[$1]
        }!
        let isolated = isolate(model, articulation: art)
        XCTAssertEqual(isolated.model.dofCount, 39)
        var options = SteelOptions()
        options.angularDamping = 0
        let full = SteelCPUSolver(model: model, options: options)
        let sub = SteelCPUSolver(model: isolated.model, options: options, contactStorage: .externalOnly)
        var state = SteelState(model: model)
        for d in isolated.velocities { state.qd[d] = Float(d % 7 - 3) * 0.2 }
        let subset = isolated.state(from: state)
        full.prepareStep(state, dt: 1.0 / 240)
        sub.prepareStep(subset, dt: 1.0 / 240)
        for (local, global) in isolated.bodies.enumerated() {
            XCTAssertLessThan(simd_length(full.bodyComWorld[global] - sub.bodyComWorld[local]), 1e-5)
        }
        for (local, global) in isolated.velocities.enumerated() {
            XCTAssertEqual(full.vHat[global], sub.vHat[local], accuracy: 1e-5)
            XCTAssertEqual(model.armature[global], isolated.model.armature[local])
        }
    }


}

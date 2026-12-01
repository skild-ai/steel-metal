// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal
import SteelCollision

final class SteelSceneDampingTests: XCTestCase {
    func testClosureDamperAndRotorMatchAnalyticRelativeDecay() throws {
        for inertia: Float in [0, 0.4] {
            let body = SteelBody(mass: 2, inertia: F3(repeating: 2))
            let art = SteelArticulation(bodies: [body], joints: [SteelJoint(type: .free, parent: -1, child: 0)])
            var m = SteelModel(
                articulations: [art, art], worlds: 1, gravity: .zero,
                closures: [
                    SteelLoopClosure(
                        bodyA: 0, bodyB: 1, rA: .zero, rB: .zero,
                        lockRotation: false, armature: inertia, passiveDamping: 6)
                ])
            m.groundEnabled = false
            var o = SteelOptions()
            o.iterations = 4
            o.velocityIterations = 1
            o.angularDamping = 0
            var initial = SteelState(model: m)
            initial.qd[5] = 2
            initial.qd[11] = -2
            let expected: Float = -4 / pow(1 + 0.06 / (1 + inertia), 20)
            for metal in [false, true] {
                var state = initial
                if metal {
                    let gpu = try SteelMetalSolver(model: m, options: o)
                    gpu.upload(initial)
                    try gpu.run(steps: 20, dt: 0.01)
                    gpu.download(into: &state)
                } else {
                    let cpu = SteelCPUSolver(model: m, options: o)
                    for _ in 0..<20 { try cpu.stepChecked(&state, dt: 0.01) }
                }
                XCTAssertEqual(state.qd[11] - state.qd[5], expected, accuracy: 5e-4)
                XCTAssertEqual(state.qd[11] + state.qd[5], 0, accuracy: 2e-4)
            }
        }
    }


    func testDampingSurvivesArticulationCuts() throws {
        let scene = SteelCompilerJointSemanticsTests.anchoredChain(links: 20)
        let model = try SteelSceneCompiler.compile(from: scene, budget: .init(jointDofs: 24, joints: 9)).model
        XCTAssertTrue(model.closureDamping.contains { $0 > 0 })
        XCTAssertEqual(model.passiveDamping.filter { $0 > 0 }.count / 3 + model.closureDamping.filter { $0 > 0 }.count,
                       scene.joints.count)
    }
}

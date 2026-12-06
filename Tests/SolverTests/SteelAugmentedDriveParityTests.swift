// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest
@testable import Solver

final class SteelAugmentedDriveParityTests: XCTestCase {
    func testSaturatedAugmentedDriveKeepsItsDiagonalThroughSignReversal() throws {
        let dt: Float = 0.02
        let mass: Float = 0.01
        let gain: Float = 1_000
        let damping: Float = 4
        let effort: Float = 2
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var options = SteelOptions()
        options.iterations = 12
        options.massMatrixRelativeLoad = 0  // exact Newton values: unloaded H

        for (dofs, wide) in [(2, false), (2, true), (65, true)] {
            let body = SteelBody(mass: mass, inertia: F3(repeating: 1), shape: .none)
            let root = SteelJoint(type: .fixed, parent: -1, child: 0)
            let sliders = (1...dofs).map { i in
                SteelJoint(type: .prismatic, parent: 0, child: Int32(i), axis: F3(1, 0, 0), armature: 0)
            }
            let art = SteelArticulation(bodies: Array(repeating: body, count: dofs + 1), joints: [root] + sliders)
            var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
            model.groundEnabled = false
            // The first slider uses Newton augmented clipping. Its sibling uses a bounded drive row.
            for d in 0..<2 {
                model.targetKe[d] = gain
                model.targetKd[d] = damping
                model.effortLimit[d] = effort
            }
            model.clampsExplicitDriveEffort[0] = true

            var state = SteelState(model: model)
            for d in 0..<2 {
                state.qd[d] = 0.5
                state.targetPos[d] = 1
                state.targetVel[d] = 0.4
            }
            var input = try ColoredSceneInput(
                name: "Saturated augmented and bounded drives", model: model, state: state, options: options,
                frameDuration: Double(dt), substeps: 1)
            input.options.sequenced = wide
            let packed = try ColoredScenePacker.pack(input)
            XCTAssertEqual(packed.constants["WIDE"], wide ? 1 : 0)
            XCTAssertEqual(packed.constants["NDA"], Double(dofs))
            let colored = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            let serial = try SteelMetalSolver(model: model, options: options, device: device)
            serial.upload(state)

            var coloredQ = state.q
            var coloredQd = state.qd
            var expectedQ = state.q
            var expectedQd = state.qd
            let width = mass + gain * dt * dt + damping * dt
            for sign: Float in [1, -1] {
                for d in 0..<2 { state.targetPos[d] = sign }
                serial.uploadControls(state)
                colored.setDriveTargets(positions: state.targetPos, velocities: state.targetVel)
                try serial.run(steps: 1, dt: dt)
                serial.download(into: &state)
                let command = try colored.step()
                command.waitUntilCompleted()
                if let error = command.error { throw error }
                try colored.checkCapacity()
                colored.readJointState(coordinates: &coloredQ, rates: &coloredQd)

                expectedQd[0] += sign * dt * effort / width
                expectedQd[1] += sign * dt * effort / mass
                for d in 0..<2 {
                    expectedQ[d] += dt * expectedQd[d]
                    XCTAssertEqual(state.qd[d], expectedQd[d], accuracy: 1e-5, "serial dof \(d), target \(sign)")
                    XCTAssertEqual(coloredQd[d], expectedQd[d], accuracy: 1e-5, "colored dof \(d), target \(sign)")
                    XCTAssertEqual(state.q[d], expectedQ[d], accuracy: 1e-6)
                    XCTAssertEqual(coloredQ[d], expectedQ[d], accuracy: 1e-6)
                }
            }
        }
    }
}

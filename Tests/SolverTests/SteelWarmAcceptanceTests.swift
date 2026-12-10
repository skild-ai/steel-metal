// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest

@testable import Solver

final class SteelWarmAcceptanceTests: XCTestCase {
    func testVelocityDriveImpulseUsesForceClock() throws {
        let art = SteelArticulation(
            bodies: [
                SteelBody(mass: 1, inertia: F3(repeating: 0.1)),
                SteelBody(mass: 1, inertia: F3(repeating: 0.01)),
            ],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0, axis: F3(0, 0, 1),
                    targetKd: 0.2, effortLimit: 100),
                SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(1, 0, 0)),
            ])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var options = SteelOptions()
        options.angularDamping = 0
        let gpu = try SteelMetalSolver(
            model: model, options: options,
            capacity: SteelCapacity(maxRowsPerWorld: 8))
        var state = SteelState(model: model)
        state.q[1] = 1
        state.qd = [4, 0.5]
        gpu.upload(state)
        try gpu.run(steps: 1, dt: 0.01)
        // At this pose M_theta = .1 + .01 + m*r^2. The implicit damper obeys
        // lambda = -h*d*(omega_hat + lambda/M), where the semi-implicit predictor
        // omega_hat includes the Coriolis torque -2*m*r*rdot*omega.
        let predicted: Float = 4 + 0.01 * (-2 * 1 * 1 * 0.5 * 4) / 1.11
        let expected: Float = -predicted / (1 / 1.11 + 1 / (0.01 * 0.2))
        let actual = gpu.bPositionLambda.contents().assumingMemoryBound(to: Float.self)[0]
        print("VELOCITY_DRIVE_CLOCK", actual, expected)
        XCTAssertEqual(actual, expected, accuracy: 2e-7)
    }

}

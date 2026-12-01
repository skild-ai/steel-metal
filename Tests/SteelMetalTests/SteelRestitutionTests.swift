// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import SteelCore
@testable import SteelMetal

/// Newton's restitution under SteelImpactModel.steelBias (kernels.py contact_rebound_velocity,
/// contact_restitution_fires): a contact closing faster than the threshold at the start of the step
/// leaves with `-e * u_start`; slower contacts keep the ordinary contact law.
final class SteelRestitutionTests: XCTestCase {
    func testReboundTargetAndThreshold() {
        // Touching, closing at 2 m/s: rebound 1.2 m/s with e = 0.6.
        XCTAssertEqual(
            steelSteelRebound(gap: 0, start: -2, incident: -2, restitution: 0.6, dt: 0.01, threshold: 0.5)!,
            1.2, accuracy: 1e-6)
        // Below the threshold, or without restitution: none.
        XCTAssertNil(steelSteelRebound(gap: 0, start: -0.4, incident: -0.4, restitution: 0.6, dt: 0.01, threshold: 0.5))
        XCTAssertNil(steelSteelRebound(gap: 0, start: -2, incident: -2, restitution: 0, dt: 0.01, threshold: 0.5))
        // Separated and not reaching the surface within the step: none yet.
        XCTAssertNil(steelSteelRebound(gap: 0.05, start: -2, incident: -2, restitution: 0.6, dt: 0.01, threshold: 0.5))
        // Predicted to arrive within the step: fires.
        XCTAssertNotNil(
            steelSteelRebound(gap: 0.01, start: -2, incident: -2, restitution: 0.6, dt: 0.01, threshold: 0.5))
    }

    /// A sphere dropped onto the ground rebounds with e times its impact speed, on the CPU oracle and
    /// on Metal.
    func testDroppedSphereReboundsWithTheCoefficient() throws {
        let e: Float = 0.5
        let art = SteelArticulation(
            bodies: [
                SteelBody(
                    mass: 1, inertia: F3(repeating: 0.004), shape: .sphere(radius: 0.1),
                    friction: 0.5, restitution: e)
            ],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundRestitution = e
        var initial = SteelState(model: model)
        initial.q[2] = 0.1 + 0.002
        initial.qd[2] = -2
        var options = SteelOptions.newtonSteel
        options.angularDamping = 0
        let dt: Float = 1.0 / 240
        for metal in [false, true] {
            var state = initial
            var peak: Float = -.infinity
            let cpu = SteelCPUSolver(model: model, options: options)
            let gpu = metal ? try SteelMetalSolver(model: model, options: options) : nil
            gpu?.upload(state)
            for _ in 0..<12 {
                if let gpu {
                    try gpu.run(steps: 1, dt: dt)
                    gpu.download(into: &state)
                } else {
                    try cpu.stepChecked(&state, dt: dt)
                }
                peak = max(peak, state.qd[2])
            }
            // Impact speed about 2 m/s (one step of gravity at most): rebound e * u.
            XCTAssertEqual(peak, e * 2.02, accuracy: 0.03, "metal \(metal)")
        }
    }
}

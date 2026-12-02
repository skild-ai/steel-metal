// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Scene
@testable import Solver

final class SteelVelocityLimitComplementarityTests: XCTestCase {
    func testCoupledLimitsReleaseInactiveImpulse() throws {
        try checkCoupledLimits(incoming: false)
    }

    func testIncomingVelocityUsesCoupledMassProjection() throws {
        try checkCoupledLimits(incoming: true)
    }

    func testDrivenSpeedLimitsRetainPassiveMomentum() throws {
        // Three collinear sliders. Generalized impulse [106,104,4] produces
        // free rates [2,2,0]. Capping the first two at one must leave the
        // third body's absolute speed at four, hence its relative rate is two.
        let masses: [Float] = [1, 25, 1]
        let bodies = masses.map { SteelBody(mass: $0, inertia: F3(repeating: 0.1)) }
        var joints: [SteelJoint] = []
        for i in masses.indices {
            var joint = SteelJoint(type: .prismatic, parent: Int32(i - 1), child: Int32(i), axis: F3(1, 0, 0))
            if i < 2 {
                joint.targetKe = 1
                joint.effortLimit = 1
                joint.velocityLimit = 1
            }
            joints.append(joint)
        }
        let art = SteelArticulation(bodies: bodies, joints: joints)
        var model = SteelModel(articulations: [art], worlds: 3, gravity: .zero)
        model.groundEnabled = false
        let dt: Float = 1 / 60
        var initial = SteelState(model: model)
        let expected: [Float] = [1, 1, 2, -1, -1, -2, -23.0 / 26, -1, -3.0 / 26]
        // In the last world the second lower bound releases the first upper bound.
        initial.appliedTau = [106, 104, 4, -106, -104, -4, -50, -52, -2].map { Float($0) / dt }
        initial.targetPos = expected.map { $0 * dt }
        for fused in [false, true] {
            var options = SteelOptions.newtonSteel
            options.iterations = 32
            options.fuseJointVelocityLimits = fused
            var state = initial
            try SteelCPUSolver(model: model, options: options).stepChecked(&state, dt: dt)
            func check(_ state: SteelState, _ path: String) {
                for (i, expected) in expected.enumerated() {
                    XCTAssertEqual(state.qd[i], expected, accuracy: 0.0002, "\(path) fused=\(fused), DOF \(i)")
                    XCTAssertEqual(state.q[i], expected * dt, accuracy: 0.00001, path)
                }
            }
            check(state, "CPU")
            for config in [SteelSolverConfiguration.immediate, .propagation] {
                let solver = try SteelMetalSolver(model: model, options: options, configuration: config)
                solver.upload(initial)
                try solver.run(steps: 1, dt: dt)
                solver.download(into: &state)
                check(state, "\(config)")
            }
        }
    }

    private func checkCoupledLimits(incoming: Bool) throws {
        // Two collinear sliders have M = [[2,1],[1,1]]. The closest admissible
        // velocity to [2,-4] in this kinetic metric is [0.5,-1], with only the
        // second lower bound active. The first upper-bound impulse must release
        // after the second constraint changes the coupled response.
        let art = SteelArticulation(
            bodies: [
                SteelBody(mass: 1, inertia: F3(repeating: 0.1)),
                SteelBody(mass: 1, inertia: F3(repeating: 0.1)),
            ],
            joints: [
                SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0), velocityLimit: 1),
                SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(1, 0, 0), velocityLimit: 1),
            ])
        var model = SteelModel(articulations: [art], worlds: 2, gravity: .zero)
        model.groundEnabled = false
        var options = SteelOptions()
        options.angularDamping = 0
        options.iterations = 24
        options.velocityIterations = 1
        options.velocityLimitActivationFraction = 0
        var initial = SteelState(model: model)
        // Start within the limits; the external impulse creates vHat=[2,-4].
        // This avoids exercising the separate incoming-velocity prescaler.
        let expected: [Float]
        if incoming {
            initial.qd = [3, -2, -3, 2]
            // Production mass factors use 10 ppm relative diagonal loading:
            // M_e=[[2(1+e),1],[1,1+e]]. Its projected inactive velocity is
            // -2+2/(1+e), rather than exactly zero. Keep the 1e-5 solve gate.
            let inactive: Float = -2 + 2 / (1 + 1e-5)
            expected = [1, inactive, -1, -inactive]
        } else {
            initial.appliedTau = [0, -240, 0, 240]
            expected = [0.5, -1, -0.5, 1]
        }
        let cpu = SteelCPUSolver(model: model, options: options)
        var state = initial
        try cpu.stepChecked(&state, dt: 1 / 120)
        for (dof, expected) in expected.enumerated() {
            XCTAssertEqual(state.qd[dof], expected, accuracy: 1e-5)
            XCTAssertEqual(state.q[dof], expected / 120, accuracy: 1e-6)
        }
        let gpu = try SteelMetalSolver(model: model, options: options)
        gpu.upload(initial)
        try gpu.run(steps: 1, dt: 1 / 120)
        gpu.download(into: &state)
        for (dof, expected) in expected.enumerated() {
            XCTAssertEqual(state.qd[dof], expected, accuracy: 1e-5)
            XCTAssertEqual(state.q[dof], expected / 120, accuracy: 1e-6)
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import SteelCore
@testable import SteelMetal

/// Dry joint friction (Newton `enable_joint_friction`, `SteelJoint.friction`): one row per DOF with a
/// zero-velocity target and an impulse bounded by `friction * dt`. Analytic checks on a slider and a
/// hinge, the CPU oracle against every Metal configuration (Documentation/Friction.md).
final class SteelJointFrictionTests: XCTestCase {
    static let dt: Float = 1.0 / 240
    static let g: Float = 9.81

    enum Backend: CaseIterable { case cpu, immediate, propagation }

    static func run(_ model: SteelModel, _ initial: SteelState, _ backend: Backend, steps: Int) throws -> SteelState {
        var state = initial
        let options = SteelOptions.newtonSteel
        switch backend {
        case .cpu:
            let solver = SteelCPUSolver(model: model, options: options)
            for _ in 0..<steps { try solver.stepChecked(&state, dt: dt) }
        case .immediate, .propagation:
            let configuration: SteelSolverConfiguration = backend == .immediate ? .immediate : .propagation
            let solver = try SteelMetalSolver(model: model, options: options, configuration: configuration)
            solver.upload(state)
            try solver.run(steps: steps, dt: dt)
            solver.download(into: &state)
        }
        return state
    }

    /// A 1 kg slider on a vertical prismatic joint: friction above m g holds it, below m g it falls at
    /// g - f / m (one row, so the box projection is exact).
    func testVerticalSliderHoldsAboveAndFallsBelowItsWeight() throws {
        let frictions: [Float] = [1.2 * Self.g, 0.6 * Self.g, 0]
        let arts = frictions.map { friction -> SteelArticulation in
            var joint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
            joint.friction = friction
            return SteelArticulation(bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.01))], joints: [joint])
        }
        var model = SteelModel(articulations: arts, worlds: 1, gravity: F3(0, 0, -Self.g))
        model.groundEnabled = false
        let steps = 48
        let t = Float(steps) * Self.dt
        for backend in Backend.allCases {
            let end = try Self.run(model, SteelState(model: model), backend, steps: steps)
            XCTAssertEqual(end.qd[0], 0, accuracy: 1e-6, "\(backend): held slider moves")
            XCTAssertEqual(end.qd[1], -(Self.g - frictions[1]) * t, accuracy: 1e-4, "\(backend): sliding slider")
            XCTAssertEqual(end.qd[2], -Self.g * t, accuracy: 1e-4, "\(backend): frictionless slider")
        }
    }

    /// A horizontal 0.5 m arm (1 kg at its tip) on a hinge: friction above the gravity torque m g L
    /// holds it; below, it starts to swing with angular acceleration (m g L - f) / (m L^2 + I).
    func testHingeHoldsBelowTheBreakawayTorque() throws {
        let length: Float = 0.5, mass: Float = 1, inertia: Float = 0.001
        let torque = mass * Self.g * length
        let frictions: [Float] = [1.1 * torque, 0.5 * torque]
        let arts = frictions.map { friction -> SteelArticulation in
            var joint = SteelJoint(type: .revolute, parent: -1, child: 0, axis: F3(0, 1, 0))
            joint.friction = friction
            return SteelArticulation(
                bodies: [SteelBody(mass: mass, inertia: F3(repeating: inertia), com: F3(length, 0, 0))],
                joints: [joint])
        }
        var model = SteelModel(articulations: arts, worlds: 1, gravity: F3(0, 0, -Self.g))
        model.groundEnabled = false
        let steps = 12
        let t = Float(steps) * Self.dt
        let alpha = (torque - frictions[1]) / (mass * length * length + inertia)
        for backend in Backend.allCases {
            let end = try Self.run(model, SteelState(model: model), backend, steps: steps)
            XCTAssertEqual(end.qd[0], 0, accuracy: 1e-5, "\(backend): held hinge moves")
            // Gravity on +x pulls the tip down: positive rotation about +y.
            XCTAssertEqual(end.qd[1], alpha * t, accuracy: 0.01 * alpha * t, "\(backend): swinging hinge")
        }
    }

    /// A ball joint's three DOFs are separate boxes about its angular velocity axes.
    func testBallJointFrictionBoxesEachAxis() throws {
        var joint = SteelJoint(type: .ball, parent: -1, child: 0)
        joint.friction = 0.2
        let art = SteelArticulation(bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.1))], joints: [joint])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var initial = SteelState(model: model)
        initial.qd = [1, -0.5, 0.25]
        // Each axis decelerates at f / I = 2 rad/s^2 until it stops (axes are decoupled: I is isotropic).
        let steps = 24
        let t = Float(steps) * Self.dt
        for backend in Backend.allCases {
            let end = try Self.run(model, initial, backend, steps: steps)
            for (axis, start) in [Float(1), -0.5, 0.25].enumerated() {
                let expected = start > 0 ? max(start - 2 * t, 0) : min(start + 2 * t, 0)
                XCTAssertEqual(end.qd[axis], expected, accuracy: 1e-4, "\(backend): axis \(axis)")
            }
        }
    }
}

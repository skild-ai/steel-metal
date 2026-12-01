// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Metal
import SteelCore
@testable import SteelMetal

/// Newton's free-rigid torsional and rolling friction (`steel:condim` 4 / 6, `SteelBody`
/// `torsionalFriction` / `rollingFriction`): a spinning sphere stops in the predicted time, a rolling
/// sphere decelerates at the predicted rate, on the CPU oracle and every Metal configuration. Newton
/// runs these rows only on CUDA, so no golden covers them (Documentation/Friction.md).
final class SteelAngularFrictionTests: XCTestCase {
    static let dt: Float = 1.0 / 240
    static let g: Float = 9.81
    static let radius: Float = 0.1
    static let mass: Float = 1
    static var inertia: Float { 0.4 * mass * radius * radius }

    enum Backend: CaseIterable { case cpu, immediate, propagation }

    static func sphere(torsional: Float, rolling: Float) -> SteelModel {
        var body = SteelBody(mass: mass, inertia: F3(repeating: inertia), shape: .sphere(radius: radius), friction: 0.8)
        body.torsionalFriction = torsional
        body.rollingFriction = rolling
        let art = SteelArticulation(bodies: [body], joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(0, 0, -g))
        model.groundFriction = 0.8
        return model
    }

    func testColoredConstraintMixingForFreeSpinAndRolling() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var body = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.1), friction: 0)
        body.angularDamping = 0
        let tree = SteelArticulation(bodies: [body], joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [tree], worlds: 1, gravity: .zero)
        model.groundFriction = 0
        var initial = SteelState(model: model)
        initial.q[2] = 0.1
        initial.qd = [0, 0, -1, 1, 0, 1]
        for cfm: Float in [0, 1] {
            var options = SteelOptions.newtonSteel
            options.iterations = 1
            options.velocityIterations = 0
            options.cfm = cfm
            options.angularDamping = 0
            options.frictionAnchorBeta = 0
            options.freeRigidTorsionalFriction = 100
            options.freeRigidRollingFriction = 100
            let input = try ColoredSceneInput(name: "spin and roll", model: model, state: initial, options: options,
                                             frameDuration: Double(Self.dt), substeps: 1)
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            try solver.advance(frames: 1, substeps: 1, dt: Self.dt)
            var actual = initial
            solver.download(into: &actual)
            XCTAssertEqual(actual.qd[3], 1 - 1 / (1 + cfm), accuracy: 0.0001)
            XCTAssertEqual(actual.qd[5], 1 - 1 / (1 + cfm), accuracy: 0.0001)
        }
    }

    static func run(_ model: SteelModel, _ initial: SteelState, _ backend: Backend, steps: Int) throws -> SteelState {
        var options = SteelOptions.newtonSteel
        options.angularDamping = 0
        var state = initial
        switch backend {
        case .cpu:
            let solver = SteelCPUSolver(model: model, options: options)
            for _ in 0..<steps { try solver.stepChecked(&state, dt: dt) }
        case .immediate, .propagation:
            let configuration: SteelSolverConfiguration = backend == .immediate ? .immediate : .propagation
            let solver = try SteelMetalSolver(model: model, options: options, configuration: configuration)
            solver.upload(state)
            for _ in 0..<steps { try solver.run(steps: 1, dt: dt) }
            solver.download(into: &state)
        }
        return state
    }

    func testSpeculativeContactIncludesTheGapGateBoundary() throws {
        let gap: Float = 1.0 / 256, dt: Float = 1.0 / 64
        let ball = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.5))
        let art = SteelArticulation(bodies: [ball], joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        let model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        var initial = SteelState(model: model)
        initial.q[2] = 0.5 + gap
        initial.qd[2] = -2
        for gate in [gap.nextDown, gap] {
            var options = SteelOptions.newtonSteel
            options.contactMargin = 0.02
            options.contactGapGate = gate
            let expected: Float = gate < gap ? -2 : -gap / dt
            var cpuState = initial
            try SteelCPUSolver(model: model, options: options).stepChecked(&cpuState, dt: dt)
            XCTAssertEqual(cpuState.qd[2], expected, accuracy: 1e-4)
            let serial = try SteelMetalSolver(model: model, options: options)
            serial.upload(initial)
            try serial.run(steps: 1, dt: dt)
            var state = initial
            serial.download(into: &state)
            XCTAssertEqual(state.qd[2], expected, accuracy: 1e-4)
            let input = try ColoredSceneInput(name: "contact gap boundary", model: model, state: initial, options: options,
                                              frameDuration: Double(dt), substeps: 1)
            let colored = try ColoredSolver(scene: ColoredScenePacker.pack(input),
                                            device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
            try colored.advance(frames: 1, substeps: 1, dt: dt)
            colored.download(into: &state)
            XCTAssertEqual(state.qd[2], expected, accuracy: 1e-4)
        }
    }

    /// Spin about the vertical decelerates at mu_t m g / I and stops; without the coefficient a point
    /// contact exerts no spin torque.
    func testSpinningSphereStopsUnderTorsionalFriction() throws {
        let torsional: Float = 0.01, spin: Float = 5
        let alpha = torsional * Self.mass * Self.g / Self.inertia
        for backend in Backend.allCases {
            for coefficient in [torsional, 0] {
                let model = Self.sphere(torsional: coefficient, rolling: 0)
                var initial = SteelState(model: model)
                initial.q[2] = Self.radius
                initial.qd[5] = spin
                let steps = 24
                let half = try Self.run(model, initial, backend, steps: steps)
                let expected = coefficient > 0 ? spin - alpha * Float(steps) * Self.dt : spin
                XCTAssertEqual(half.qd[5], expected, accuracy: 0.02 * spin, "\(backend) mu_t \(coefficient)")
                if coefficient > 0 {
                    let stopped = try Self.run(model, initial, backend, steps: Int(1.5 * spin / alpha / Self.dt))
                    XCTAssertEqual(stopped.qd[5], 0, accuracy: 1e-3, "\(backend): spin did not stop")
                }
            }
        }
    }

    /// A sphere rolling without slip decelerates at mu_r g / (r (1 + I / (m r^2))).
    func testRollingSphereDeceleratesAtThePredictedRate() throws {
        let rolling: Float = 0.002, speed: Float = 1
        let deceleration =
            rolling * Self.g / (Self.radius * (1 + Self.inertia / (Self.mass * Self.radius * Self.radius)))
        let model = Self.sphere(torsional: 0, rolling: rolling)
        var initial = SteelState(model: model)
        initial.q[2] = Self.radius
        initial.qd[0] = speed
        initial.qd[4] = speed / Self.radius
        let steps = 240
        for backend in Backend.allCases {
            let end = try Self.run(model, initial, backend, steps: steps)
            let expected = speed - deceleration * Float(steps) * Self.dt
            XCTAssertEqual(end.qd[0], expected, accuracy: 0.05 * deceleration, "\(backend): rolling speed")
            XCTAssertEqual(end.qd[4] * Self.radius, end.qd[0], accuracy: 1e-3, "\(backend): still rolling")
        }
        // Without the coefficient it keeps rolling.
        let free = try Self.run(Self.sphere(torsional: 0, rolling: 0), initial, .cpu, steps: steps)
        XCTAssertEqual(free.qd[0], speed, accuracy: 1e-3)
    }
}

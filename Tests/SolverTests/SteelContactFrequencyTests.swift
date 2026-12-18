// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Solver

final class SteelContactFrequencyTests: XCTestCase {

    func testFrequencyWeightsProperties() {
        // Non-positive or non-finite frequency selects rigid contacts with fallback beta.
        for hertz in [0.0, -10.0, .nan, .infinity] {
            let w = SteelContactFrequency.weights(hertz: hertz, dt: 1.0 / 240, iterations: 12, fallbackBeta: 0.2)
            XCTAssertEqual(w.contactBeta, 0.2)
            XCTAssertEqual(w.weight, 1.0)
            XCTAssertEqual(w.regularization, 0.0)
        }

        // Uncapped critically-damped contact satisfies g / contactBeta == 1 / (2 * pi * f * dt)^2.
        let dt = 1.0 / 240.0
        let f = 30.0
        let w = SteelContactFrequency.weights(hertz: f, dt: dt, iterations: 12, sampleSubsteps: 4)
        let x = 2.0 * .pi * f * dt
        XCTAssertEqual(Double(w.contactBeta), x / (2.0 + x), accuracy: 1e-6)
        XCTAssertEqual(Double(w.weight), (x * (2.0 + x)) / (1.0 + x * (2.0 + x)), accuracy: 1e-6)
        XCTAssertEqual(Double(w.regularization) / Double(w.contactBeta), 1.0 / (x * x), accuracy: 1e-5)

        // Low iterations trigger the PGS slow-mode stability cap below Nyquist.
        let lowIter = SteelContactFrequency.weights(hertz: 200.0, dt: dt, iterations: 2, sampleSubsteps: 1)
        let highIter = SteelContactFrequency.weights(hertz: 200.0, dt: dt, iterations: 16, sampleSubsteps: 1)
        XCTAssertLessThan(lowIter.contactBeta, highIter.contactBeta)
        let retained = pow(Double(lowIter.weight), 2.0)
        let a = 1.0 / Double(lowIter.regularization)
        let xLow = 2.0 * Double(lowIter.contactBeta) / (1.0 - Double(lowIter.contactBeta))
        XCTAssertLessThanOrEqual(xLow * xLow * retained, a * (1.0 - retained) + 1e-5)

        // Shared collision-sample cap limits frequency to 4*pi / sampleSubsteps.
        let shared8 = SteelContactFrequency.weights(hertz: 500.0, dt: dt, iterations: 24, sampleSubsteps: 8)
        let xCap = 4.0 * .pi / 8.0
        XCTAssertLessThanOrEqual(Double(shared8.contactBeta), xCap / (2.0 + xCap) + 1e-6)
    }

    func testRestingCompressionIsMassAndTimestepInvariantAcrossAllBackends() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let hertz: Float = 20.0
        let gravity: Float = 9.81
        let omega = 2.0 * Float.pi * hertz
        let expectedPenetration = gravity / (omega * omega)  // ~0.621 mm
        let radius: Float = 0.1

        // 1. CPU & Serial Metal across 1x, 10x, 100x mass and dt = 1/120, 1/240, 1/480.
        for mass: Float in [1.0, 10.0, 100.0] {
            for rate in [120, 240, 480] {
                let dt = Float(1.0 / Double(rate))
                let steps = rate  // 1.0 s (well settled at 20 Hz critically damped)
                let model = SteelModel(
                    articulations: [
                        SteelSystemTests.freeSphere(radius: radius, mass: mass, friction: 0, at: F3(0, 0, radius))
                    ],
                    worlds: 1, gravity: F3(0, 0, -gravity))
                var options = SteelOptions()
                options.iterations = 12
                options.velocityIterations = 0
                options.contactHertz = hertz
                options.cfm = 0

                let cpu = SteelCPUSolver(model: model, options: options)
                var cpuState = SteelState(model: model)
                for _ in 0..<steps { cpu.step(&cpuState, dt: dt) }
                let cpuPen = radius - cpuState.q[2]
                XCTAssertEqual(cpuPen, expectedPenetration, accuracy: expectedPenetration * 0.02,
                               "CPU mass=\(mass) rate=\(rate)")

                if rate == 240 {
                    let metal = try SteelMetalSolver(model: model, options: options)
                    var metalState = SteelState(model: model)
                    metal.upload(metalState)
                    try metal.run(steps: steps, dt: dt)
                    metal.download(into: &metalState)
                    let metalPen = radius - metalState.q[2]
                    XCTAssertEqual(metalPen, expectedPenetration, accuracy: expectedPenetration * 0.02,
                                   "Serial Metal mass=\(mass)")
                    XCTAssertEqual(metalPen, cpuPen, accuracy: 2e-5,
                                   "Serial Metal vs CPU mass=\(mass)")
                }
            }
        }

        // 2. Colored Metal across 1x and 50x mass and substeps = 2, 4.
        for mass: Float in [1.0, 50.0] {
            for substeps in [2, 4] {
                let model = SteelModel(
                    articulations: [
                        SteelSystemTests.freeSphere(radius: radius, mass: mass, friction: 0, at: F3(0, 0, radius))
                    ],
                    worlds: 1, gravity: F3(0, 0, -gravity))
                var options = SteelOptions()
                options.iterations = 12
                options.velocityIterations = 0
                options.contactHertz = hertz
                options.cfm = 0
                let input = try ColoredSceneInput(
                    name: "freq-\(mass)-\(substeps)", model: model, state: SteelState(model: model),
                    options: options, frameDuration: 1.0 / 60.0, substeps: substeps)
                let packed = try ColoredScenePacker.pack(input)
                let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
                try solver.advance(frames: 60, substeps: substeps, dt: Float(1.0 / (60.0 * Double(substeps))))
                let z = solver.bodyFrame(0).position.z
                let coloredPen = radius - z
                XCTAssertEqual(coloredPen, expectedPenetration, accuracy: expectedPenetration * 0.02,
                               "Colored Metal mass=\(mass) substeps=\(substeps)")
            }
        }
    }

    func testColoredSpeculativeAndReboundingContactsStayRigid() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let radius: Float = 0.1
        var bounceModel = SteelModel(
            articulations: [
                SteelSystemTests.freeSphere(
                    radius: radius, mass: 1, friction: 0, restitution: 1,
                    at: F3(0, 0, radius))
            ],
            worlds: 1, gravity: .zero)
        bounceModel.groundRestitution = 1
        var initial = SteelState(model: bounceModel)
        initial.qd[2] = -1.0

        func runBounce(hertz: Float) throws -> Float {
            var options = SteelOptions()
            options.iterations = 4
            options.velocityIterations = 0
            options.contactHertz = hertz
            options.cfm = 0
            let input = try ColoredSceneInput(
                name: "bounce-\(hertz)", model: bounceModel, state: initial,
                options: options, frameDuration: 1.0 / 240.0, substeps: 1)
            let solver = try ColoredSolver(scene: try ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            try solver.advance(frames: 1, substeps: 1, dt: 1.0 / 240.0)
            return solver.bodyFrame(0).position.z
        }

        let rigidZ = try runBounce(hertz: 0)
        let freqZ = try runBounce(hertz: 20)
        XCTAssertGreaterThan(rigidZ, radius + 0.003, "expected elastic rebound")
        XCTAssertEqual(freqZ, rigidZ, accuracy: 1e-5, "rebounding contact must stay rigid under contactHertz")
    }

    func testColoredRuntimeSetContactHertzValidationAndEffect() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let radius: Float = 0.1
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeSphere(radius: radius, mass: 1, friction: 0, at: F3(0, 0, radius))
            ],
            worlds: 1, gravity: F3(0, 0, -9.81))
        var options = SteelOptions()
        options.iterations = 12
        options.cfm = 0
        let input = try ColoredSceneInput(
            name: "runtime-hertz", model: model, state: SteelState(model: model),
            options: options, frameDuration: 1.0 / 60.0, substeps: 4)
        let solver = try ColoredSolver(scene: try ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)

        XCTAssertThrowsError(try solver.setContactHertz(-5))
        XCTAssertThrowsError(try solver.setContactHertz(.nan))
        XCTAssertThrowsError(try solver.setContactHertz(.infinity))

        try solver.setContactHertz(20)
        try solver.advance(frames: 60, substeps: 4, dt: 1.0 / 240.0)
        let expected = Float(9.81 / pow(2.0 * Double.pi * 20.0, 2))
        XCTAssertEqual(radius - solver.bodyFrame(0).position.z, expected, accuracy: expected * 0.02)

        // Switching back to 0 restores rigid contact recovery.
        try solver.setContactHertz(0)
        try solver.advance(frames: 30, substeps: 4, dt: 1.0 / 240.0)
        XCTAssertLessThan(radius - solver.bodyFrame(0).position.z, 5e-5)
    }

    func testSerialMetalAppliesSharedSampleCapForContactIntervalGreaterThanFour() throws {
        let dt: Float = 1.0 / 480.0
        let radius: Float = 0.1
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeSphere(radius: radius, mass: 1, friction: 0, at: F3(0, 0, radius - 0.005))
            ],
            worlds: 1, gravity: F3(0, 0, -9.81))

        func makeSolver(hertz: Float, cadence: SteelContactCadence) throws -> SteelMetalSolver {
            var options = SteelOptions()
            options.iterations = 32
            options.velocityIterations = 0
            options.contactHertz = hertz
            options.cfm = 0
            let solver = try SteelMetalSolver(model: model, options: options)
            solver.contactCadence = cadence
            return solver
        }

        // Verify both position and velocity pass parameters respect sampleSubsteps = 8:
        // at dt = 1/480, 32 iters, 240 Hz is uncapped at sampleSubsteps = 1 (beta ~= 0.611),
        // and capped to 120 Hz at sampleSubsteps = 8 (beta ~= 0.440).
        let cappedSolver = try makeSolver(hertz: 240, cadence: .perRun(maxSubsteps: 8))
        let uncappedExpected = SteelContactFrequency.weights(
            hertz: 240, dt: Double(dt), iterations: 32, velocityIterations: 0, sampleSubsteps: 1)
        let cappedExpected = SteelContactFrequency.weights(
            hertz: 240, dt: Double(dt), iterations: 32, velocityIterations: 0, sampleSubsteps: 8)
        XCTAssertEqual(uncappedExpected.contactBeta, 0.611, accuracy: 0.002)
        XCTAssertEqual(cappedExpected.contactBeta, 0.440, accuracy: 0.002)

        for velocityPass in [false, true] {
            let p1 = cappedSolver.params(dt: dt, velocityPass: velocityPass, sampleSubsteps: 1)
            let p8 = cappedSolver.params(dt: dt, velocityPass: velocityPass, sampleSubsteps: 8)
            XCTAssertEqual(p1.contactBeta, uncappedExpected.contactBeta, accuracy: 1e-6)
            XCTAssertEqual(p1.contactRegularization, uncappedExpected.regularization, accuracy: 1e-6)
            XCTAssertEqual(p8.contactBeta, cappedExpected.contactBeta, accuracy: 1e-6)
            XCTAssertEqual(p8.contactRegularization, cappedExpected.regularization, accuracy: 1e-6)
        }

        // End-to-end GPU run with interval 8: 240 Hz must match 120 Hz (shared-sample cap active)
        // and recover less penetration than an uncapped everySubstep 240 Hz run.
        func runEightSteps(hertz: Float, cadence: SteelContactCadence) throws -> SteelState {
            let solver = try makeSolver(hertz: hertz, cadence: cadence)
            var state = SteelState(model: model)
            solver.upload(state)
            try solver.run(steps: 8, dt: dt)
            solver.download(into: &state)
            return state
        }

        let reused240 = try runEightSteps(hertz: 240, cadence: .perRun(maxSubsteps: 8))
        let reused120 = try runEightSteps(hertz: 120, cadence: .perRun(maxSubsteps: 8))
        let everySubstep240 = try runEightSteps(hertz: 240, cadence: .everySubstep)

        XCTAssertEqual(reused240.q[2], reused120.q[2], accuracy: 1e-6)
        XCTAssertEqual(reused240.qd[2], reused120.qd[2], accuracy: 1e-5)
        XCTAssertLessThan(reused240.q[2], everySubstep240.q[2] - 1e-4,
                          "expected interval-8 shared-sample cap to limit 240 Hz below uncapped everySubstep recovery")
    }
}

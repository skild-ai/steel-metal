// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest
import simd
@testable import Solver

/// Colored-solver state that must not depend on body order, observables or the reset path taken.
final class SteelColoredRegressionTests: XCTestCase {
    private let dt: Float = 1 / 240
    private let identity = Quat(real: 1, imag: .zero)

    private func solver(_ input: ColoredSceneInput, worlds: Int = 1) throws -> (ColoredSolver, ColoredPackedScene) {
        let scene = try ColoredScenePacker.pack(input)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        return (try ColoredSolver(scene: scene, device: device, keepsGPUWarm: false, batchWorlds: worlds), scene)
    }

    private func advance(_ solver: ColoredSolver, _ steps: Int) throws {
        for _ in 0..<steps {
            let command = try solver.step()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
        }
    }

    private func restingBox(friction: Float, ground: Float, gravity: F3) -> SteelModel {
        let body = SteelBody(mass: 1, inertia: F3(0.0027, 0.0035, 0.0045), shape: .box(F3(0.09, 0.075, 0.05)),
                             friction: friction)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [
            .init(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0, 0, 0.05), rotation: identity))
        ])], worlds: 1, gravity: gravity)
        model.groundEnabled = true
        model.groundFriction = ground
        return model
    }

    func testFrictionAnchorsCarryBetweenShapesOfUnequalFriction() throws {
        var options = SteelOptions()
        options.frictionAnchorBeta = 0.2
        options.contactWarmStart = true
        options.iterations = 12
        options.velocityIterations = 0
        options.angularDamping = 0
        // Below the slip limit the anchors hold the box where it stopped, whichever shape is the slicker.
        for (box, ground) in [(Float(0.7), Float(0.7)), (0.5, 1.0), (1.0, 0.5)] {
            let model = restingBox(friction: box, ground: ground, gravity: F3(1.5, 0, -9.81))
            let input = try ColoredSceneInput(name: "unequal anchors", model: model, state: SteelState(model: model),
                                              options: options, frameDuration: Double(dt), substeps: 1)
            let (colored, _) = try solver(input)
            colored.detectsContactsEverySubstep = true
            try advance(colored, 60)
            let settled = colored.bodyFrame(0).position
            try advance(colored, 240)
            XCTAssertLessThan(simd_distance(settled, colored.bodyFrame(0).position), 2e-5, "box \(box) ground \(ground)")
        }
    }

    func testMaskedStateResetRestoresAFracturedClosure() throws {
        let hung = SteelArticulation(bodies: [SteelBody(mass: 2, inertia: F3(repeating: 0.02))], joints: [
            SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0, 0, 1), rotation: identity))
        ])
        let model = SteelModel(articulations: [hung], worlds: 1, gravity: F3(0, 0, -10))
        var input = try ColoredSceneInput(name: "fractured pin", model: model, state: SteelState(model: model),
                                          options: SteelOptions(), frameDuration: Double(dt), substeps: 1)
        var pin = ColoredSceneInput.Closure(bodyA: -1, bodyB: 0, anchorA: SIMD3(0, 0, 1.2), anchorB: SIMD3(0, 0, 0.2))
        pin.fracture = 50
        pin.fractureCountsForce = true
        input.closures = [pin]
        let (colored, scene) = try solver(input)
        try advance(colored, 30)
        XCTAssertEqual(colored.bodyFrame(0).position.z, 1, accuracy: 1e-3)
        // Ten times the weight breaks the 50 N pin, and the body falls.
        try colored.setWorldGravity([SIMD3(0, 0, -100)])
        try advance(colored, 1)
        try colored.setWorldGravity([SIMD3(0, 0, -10)])
        try advance(colored, 30)
        XCTAssertLessThan(colored.bodyFrame(0).position.z, 0.95)
        try colored.resetState(from: scene, worldMask: [true])
        try advance(colored, 30)
        XCTAssertEqual(colored.bodyFrame(0).position.z, 1, accuracy: 1e-3)
    }

    func testDisabledClosureTakesNoneOfTheRowBudget() throws {
        func hung(at x: Float) -> SteelArticulation {
            SteelArticulation(bodies: [SteelBody(mass: 2, inertia: F3(repeating: 0.02))], joints: [
                SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(x, 0, 1), rotation: identity))
            ])
        }
        let model = SteelModel(articulations: [hung(at: 0), hung(at: 2)], worlds: 1, gravity: F3(0, 0, -10))
        var input = try ColoredSceneInput(name: "budgeted pins", model: model, state: SteelState(model: model),
                                          options: SteelOptions(), frameDuration: Double(dt), substeps: 1)
        var off = ColoredSceneInput.Closure(bodyA: -1, bodyB: 0, anchorA: SIMD3(0, 0, 1.2), anchorB: SIMD3(0, 0, 0.2))
        off.enabled = false
        let on = ColoredSceneInput.Closure(bodyA: -1, bodyB: 1, anchorA: SIMD3(2, 0, 1.2), anchorB: SIMD3(0, 0, 0.2))
        input.closures = [off, on]
        // Room for one pin's three rows.
        input.options.constraintFamilies = .init(articulation: 3)
        let (colored, _) = try solver(input)
        try advance(colored, 30)
        XCTAssertTrue(colored.constraintOverflow().allSatisfy { $0 == 0 })
        XCTAssertEqual(colored.bodyFrame(1).position.z, 1, accuracy: 1e-3)
        XCTAssertLessThan(colored.bodyFrame(0).position.z, 0.95)
    }

    func testSleepingArticulationRestsWhetherOrNotItsContactForceIsObserved() throws {
        // A slider held by friction against a tilted gravity falls asleep; its skipped contact must
        // not let gravity move it, with or without a contact-force observable compiled in.
        let body = SteelBody(mass: 2, inertia: F3(repeating: 1), shape: .sphere(radius: 0.25), friction: 1)
        let slide = SteelJoint(type: .prismatic, parent: -1, child: 0,
                               parentAnchor: Transform(position: F3(0, 0, 0.25), rotation: identity),
                               axis: F3(1, 0, 0), armature: 0)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [slide])], worlds: 1, gravity: F3(0.5, 0, -10))
        model.groundEnabled = true
        var traces: [[Float]] = []
        for observed in [false, true] {
            var options = SteelOptions()
            options.observables = observed ? [.contactForce] : []
            options.sleepEnabled = true
            options.sleepSteps = 1
            let input = try ColoredSceneInput(name: "sleeping slider", model: model, state: SteelState(model: model),
                                              options: options, frameDuration: Double(dt), substeps: 1)
            let (colored, _) = try solver(input)
            var trace: [Float] = []
            for _ in 0..<120 {
                try advance(colored, 1)
                trace.append(colored.bodyFrame(0).position.x)
            }
            XCTAssertEqual(colored.bodyAwake(), [false], "observed \(observed)")
            XCTAssertEqual(trace[10], trace[119], "observed \(observed)")
            traces.append(trace)
        }
        XCTAssertEqual(traces[0], traces[1])
    }

    func testLooseConvergenceThresholdStopsAfterFirstSweep() throws {
        let model = restingBox(friction: 0.7, ground: 0.7, gravity: F3(1.5, 0, -9.81))
        func pose(iterations: Int, epsilon: Float) throws -> [Float] {
            var options = SteelOptions()
            options.iterations = iterations
            options.velocityIterations = 0
            options.convergenceEpsilon = epsilon
            let input = try ColoredSceneInput(name: "sweep count", model: model, state: SteelState(model: model),
                                              options: options, frameDuration: Double(dt), substeps: 1)
            let (simulation, _) = try solver(input)
            try advance(simulation, 1)
            return Array(simulation.bodyPoses(world: 0))
        }
        let single = try pose(iterations: 1, epsilon: 0)
        let full = try pose(iterations: 16, epsilon: 0)
        let early = try pose(iterations: 16, epsilon: 1)
        XCTAssertNotEqual(single, full)
        XCTAssertEqual(early, single)
    }

    func testConvergenceEpsilonEarlyExitMatchesFullSweeps() throws {
        let model = restingBox(friction: 0.7, ground: 0.7, gravity: F3(1.5, 0, -9.81))
        var fullOptions = SteelOptions()
        fullOptions.frictionAnchorBeta = 0.2
        fullOptions.contactWarmStart = true
        fullOptions.iterations = 16
        fullOptions.velocityIterations = 0
        fullOptions.convergenceEpsilon = 0

        var earlyOptions = fullOptions
        earlyOptions.convergenceEpsilon = 1e-5

        let fullInput = try ColoredSceneInput(name: "full sweeps", model: model, state: SteelState(model: model),
                                              options: fullOptions, frameDuration: Double(dt), substeps: 1)
        let earlyInput = try ColoredSceneInput(name: "early exit", model: model, state: SteelState(model: model),
                                               options: earlyOptions, frameDuration: Double(dt), substeps: 1)
        let (fullSolver, fullScene) = try solver(fullInput)
        let (earlySolver, earlyScene) = try solver(earlyInput)
        XCTAssertEqual(fullScene.constants["TRACK_CONVERGENCE"], 0)
        XCTAssertEqual(earlyScene.constants["TRACK_CONVERGENCE"], 1)
        fullSolver.detectsContactsEverySubstep = true
        earlySolver.detectsContactsEverySubstep = true
        try advance(fullSolver, 120)
        try advance(earlySolver, 120)
        XCTAssertLessThan(simd_distance(fullSolver.bodyFrame(0).position, earlySolver.bodyFrame(0).position), 1e-4)
        XCTAssertTrue(earlySolver.bodyPoses(world: 0).allSatisfy(\.isFinite))

        // Serial Metal and CPU solvers honor the same convergenceEpsilon.
        let serialFull = try SteelMetalSolver(model: model, options: fullOptions)
        let serialEarly = try SteelMetalSolver(model: model, options: earlyOptions)
        let cpuFull = SteelCPUSolver(model: model, options: fullOptions)
        let cpuEarly = SteelCPUSolver(model: model, options: earlyOptions)
        var sFull = SteelState(model: model), sEarly = SteelState(model: model)
        var cFull = SteelState(model: model), cEarly = SteelState(model: model)
        serialFull.upload(sFull)
        serialEarly.upload(sEarly)
        try serialFull.run(steps: 120, dt: dt)
        try serialEarly.run(steps: 120, dt: dt)
        serialFull.download(into: &sFull)
        serialEarly.download(into: &sEarly)
        for _ in 0..<120 {
            cpuFull.step(&cFull, dt: dt)
            cpuEarly.step(&cEarly, dt: dt)
        }
        let sFullPos = SIMD3<Float>(sFull.q[0], sFull.q[1], sFull.q[2])
        let sEarlyPos = SIMD3<Float>(sEarly.q[0], sEarly.q[1], sEarly.q[2])
        let cFullPos = SIMD3<Float>(cFull.q[0], cFull.q[1], cFull.q[2])
        let cEarlyPos = SIMD3<Float>(cEarly.q[0], cEarly.q[1], cEarly.q[2])
        XCTAssertLessThan(simd_distance(sFullPos, sEarlyPos), 1e-4)
        XCTAssertLessThan(simd_distance(cFullPos, cEarlyPos), 1e-4)
    }
}

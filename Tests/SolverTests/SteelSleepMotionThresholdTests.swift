// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
@testable import Solver
import XCTest

final class SteelSleepMotionThresholdTests: XCTestCase {
    private func requireDevice() throws -> MTLDevice {
        try XCTUnwrap(MTLCreateSystemDefaultDevice(), "Metal device required")
    }

    /// A body drifting steadily at 0.02 m/s (below sleepLinearThreshold = 0.05 m/s)
    /// sleeps under speed-based sleeping, but stays awake when sleepMotionThreshold = 0.5 mm.
    func testColoredSlowDriftStaysAwakeUnderMotionThreshold() throws {
        let device = try requireDevice()
        func makeSolver(motionThreshold: Double) throws -> ColoredSolver {
            var input = ColoredSceneInput(name: "colored slow drift")
            input.gravity = .zero
            input.options.sleeping = true
            input.options.sleepRequiresPhysicalSupport = false
            input.options.sleepLinearThreshold = 0.05
            input.options.sleepAngularThreshold = 0.15
            input.options.sleepMotionThreshold = motionThreshold
            input.options.sleepQuietTime = 0.1
            var body = ColoredSceneInput.Body(
                mass: 1, inertia: [1, 0, 0, 0, 1, 0, 0, 0, 1], centreOfMass: .zero,
                pose: .init(position: SIMD3(0, 0, 1)))
            body.twist = (linear: SIMD3(0.02, 0, 0), angular: .zero)
            body.linearDamping = 0
            body.angularDamping = 0
            input.bodies.append(body)
            input.shapes.append(input.sphere(body: 0, pose: .init(), radius: 0.1, friction: 0.5))
            return try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
        }

        let speedSolver = try makeSolver(motionThreshold: 0.0)
        let motionSolver = try makeSolver(motionThreshold: 0.0005)
        for _ in 0..<25 {
            try speedSolver.advance(frames: 1, substeps: 1, dt: 0.01)
            try motionSolver.advance(frames: 1, substeps: 1, dt: 0.01)
        }
        XCTAssertEqual(speedSolver.bodyAwake(), [false], "velocity threshold should let 0.02 m/s body sleep")
        XCTAssertEqual(motionSolver.bodyAwake(), [true], "displacement threshold must keep drifting body awake")
    }

    /// Pure rotation below sleepAngularThreshold = 0.15 rad/s stays awake under sleepMotionThreshold,
    /// while a settled supported box sleeps and wakes cleanly across resetHistory.
    func testColoredPureRotationWakesAndSettledBoxSleeps() throws {
        let device = try requireDevice()

        // 1. Slow pure rotation (0.05 rad/s < 0.15 rad/s, I = 1, m = 1 -> RMS ~0.5 mm/step).
        var spinInput = ColoredSceneInput(name: "colored slow spin")
        spinInput.gravity = .zero
        spinInput.options.sleeping = true
        spinInput.options.sleepRequiresPhysicalSupport = false
        spinInput.options.sleepLinearThreshold = 0.05
        spinInput.options.sleepAngularThreshold = 0.15
        spinInput.options.sleepMotionThreshold = 0.001
        spinInput.options.sleepQuietTime = 0.1
        var spinner = ColoredSceneInput.Body(
            mass: 1, inertia: [1, 0, 0, 0, 1, 0, 0, 0, 1], centreOfMass: .zero,
            pose: .init(position: SIMD3(0, 0, 1)))
        spinner.twist = (linear: .zero, angular: SIMD3(0, 0, 0.05))
        spinner.linearDamping = 0
        spinner.angularDamping = 0
        spinInput.bodies.append(spinner)
        spinInput.shapes.append(spinInput.sphere(body: 0, pose: .init(), radius: 0.1, friction: 0.5))
        let spinSolver = try ColoredSolver(scene: ColoredScenePacker.pack(spinInput), device: device, keepsGPUWarm: false)
        for _ in 0..<25 { try spinSolver.advance(frames: 1, substeps: 1, dt: 0.01) }
        XCTAssertEqual(spinSolver.bodyAwake(), [true], "slowly rotating body exceeds RMS displacement threshold")

        // 2. Supported box resting on static ground sleeps under motion threshold and re-sleeps after resetHistory.
        var restInput = ColoredSceneInput(name: "colored resting box")
        restInput.gravity = SIMD3(0, 0, -9.81)
        restInput.options.sleeping = true
        restInput.options.sleepRequiresPhysicalSupport = true
        restInput.options.sleepMotionThreshold = 0.0005
        restInput.options.sleepQuietTime = 0.08
        var ground = ColoredSceneInput.plane(friction: 0.6)
        ground.group = 1
        restInput.shapes.append(ground)
        restInput.bodies.append(.init(
            mass: 1, inertia: [0.02, 0, 0, 0, 0.02, 0, 0, 0, 0.02], centreOfMass: .zero,
            pose: .init(position: SIMD3(0, 0, 0.1))))
        var box = restInput.box(body: 0, pose: .init(), halfExtents: SIMD3(0.1, 0.1, 0.1), friction: 0.6)
        box.group = 1
        restInput.shapes.append(box)
        let restSolver = try ColoredSolver(scene: ColoredScenePacker.pack(restInput), device: device, keepsGPUWarm: false)
        for _ in 0..<40 { try restSolver.advance(frames: 1, substeps: 2, dt: 1.0 / 120.0) }
        XCTAssertEqual(restSolver.bodyAwake(), [false], "resting box should sleep under displacement threshold")

        try restSolver.resetHistory(worldMask: [true])
        XCTAssertEqual(restSolver.bodyAwake(), [true])
        for _ in 0..<25 { try restSolver.advance(frames: 1, substeps: 2, dt: 1.0 / 120.0) }
        XCTAssertEqual(restSolver.bodyAwake(), [false], "box should sleep again after resetHistory")
    }

    /// Serial SteelMetalSolver honors sleepMotionThreshold identically: slow drift stays awake,
    /// settled box sleeps, and wake(bodies:) resets the quiet reference pose cleanly.
    func testSerialSlowDriftStaysAwakeAndSettledBoxSleepsUnderMotionThreshold() throws {
        let device = try requireDevice()

        // 1. Slow drifting free body in zero gravity.
        func makeDriftSolver(motionThreshold: Float) throws -> SteelMetalSolver {
            let body = SteelBody(mass: 1, inertia: F3(1, 1, 1), shape: .sphere(radius: 0.1))
            let joint = SteelJoint(type: .free, parent: -1, child: 0)
            let art = SteelArticulation(bodies: [body], joints: [joint])
            let model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
            var opts = SteelOptions()
            opts.angularDamping = 0
            opts.sleepEnabled = true
            opts.sleepRequiresPhysicalSupport = false
            opts.sleepLinearSpeed = 0.05
            opts.sleepAngularSpeed = 0.15
            opts.sleepMotionThreshold = motionThreshold
            opts.sleepQuietTime = 0.1
            let solver = try SteelMetalSolver(model: model, options: opts, device: device)
            var state = SteelState(model: model)
            state.q = [0, 0, 1, 0, 0, 0, 1]
            state.qd = [0.02, 0, 0, 0, 0, 0]
            try solver.uploadChecked(state, resetSolverHistory: true)
            return solver
        }

        let serialSpeed = try makeDriftSolver(motionThreshold: 0)
        let serialMotion = try makeDriftSolver(motionThreshold: 0.0005)
        try serialSpeed.run(steps: 25, dt: 0.01)
        try serialMotion.run(steps: 25, dt: 0.01)
        XCTAssertEqual(serialSpeed.bodyAwake, [false], "velocity threshold should let 0.02 m/s body sleep")
        XCTAssertEqual(serialMotion.bodyAwake, [true], "displacement threshold must keep drifting body awake")

        // 2. Box resting on ground sleeps under motion threshold, wakes via wake(bodies:), and sleeps again.
        let boxBody = SteelBody(mass: 1, inertia: F3(0.02, 0.02, 0.02),
                                shape: .box(F3(0.1, 0.1, 0.1)), friction: 0.6)
        let boxJoint = SteelJoint(type: .free, parent: -1, child: 0)
        let restModel = SteelModel(
            articulations: [SteelArticulation(bodies: [boxBody], joints: [boxJoint])],
            worlds: 1, gravity: F3(0, 0, -9.81))
        var restOpts = SteelOptions()
        restOpts.sleepEnabled = true
        restOpts.sleepRequiresPhysicalSupport = true
        restOpts.sleepMotionThreshold = 0.0005
        restOpts.sleepQuietTime = 0.08
        let restSolver = try SteelMetalSolver(model: restModel, options: restOpts, device: device)
        var restState = SteelState(model: restModel)
        restState.q = [0, 0, 0.1, 0, 0, 0, 1]
        try restSolver.uploadChecked(restState, resetSolverHistory: true)
        try restSolver.run(steps: 60, dt: 1.0 / 120.0)
        XCTAssertEqual(restSolver.bodyAwake, [false], "resting box should sleep under displacement threshold")

        restSolver.wake(bodies: [0], holdSteps: 4)
        XCTAssertEqual(restSolver.bodyAwake, [true])
        try restSolver.run(steps: 2, dt: 1.0 / 120.0)
        XCTAssertEqual(restSolver.bodyAwake, [true])
        try restSolver.run(steps: 30, dt: 1.0 / 120.0)
        XCTAssertEqual(restSolver.bodyAwake, [false], "box should sleep again after wake hold expires")
    }
}

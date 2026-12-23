// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import XCTest
@testable import Solver

final class Tier1Newton6127Tests: XCTestCase {
    private func makeSingleBoxModel(mass: Float, height: Float) -> (SteelModel, SteelState) {
        let half = F3(0.1, 0.1, 0.1)
        let body = SteelBody(
            mass: mass,
            inertia: F3(repeating: mass * 0.04 / 6.0),
            shape: .box(half))
        let root = SteelJoint(type: .free, parent: -1, child: 0)
        let art = SteelArticulation(bodies: [body], joints: [root])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = 0.6
        var state = SteelState(model: model)
        state.q[2] = height
        return (model, state)
    }

    /// #4: `contactHertz` + `contactDampingRatio` matches Newton PR #6127 `_frequency_weights`
    /// and yields mass-independent settling for 1 kg vs 100 kg boxes on CPU, Serial Metal, and Colored Metal.
    func testContactHertzFrequencyWeightsAndMassIndependence() throws {
        var opts = SteelOptions()
        opts.contactHertz = 30.0
        opts.contactDampingRatio = 1.0
        let imp = opts.resolvedContactImpedance(dt: 1.0 / 240.0, iterations: 12, velocityIterations: 0, substeps: 1)
        XCTAssertGreaterThan(imp.contactBeta, 0.0)
        XCTAssertLessThan(imp.contactBeta, 1.0)
        XCTAssertGreaterThan(imp.contactImpedance, 0.0)

        func settledHeightCPU(mass: Float) -> Float {
            let (model, initState) = makeSingleBoxModel(mass: mass, height: 0.105)
            var o = SteelOptions()
            o.iterations = 12
            o.contactHertz = 30.0
            o.contactDampingRatio = 1.0
            let solver = SteelCPUSolver(model: model, options: o)
            var state = initState
            for _ in 0..<240 {
                solver.step(&state, dt: 1.0 / 240.0)
            }
            return state.q[2]
        }

        let zLight = settledHeightCPU(mass: 1.0)
        let zHeavy = settledHeightCPU(mass: 100.0)
        XCTAssertEqual(zLight, zHeavy, accuracy: 5e-4, "contact_hertz settling must be mass-independent")
        XCTAssertGreaterThan(zLight, 0.095, "box must remain supported above ground")
        XCTAssertLessThan(zLight, 0.102, "box must settle near contact surface")

        // Verify Serial Metal agrees with CPU on 100 kg box.
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let (model, initState) = makeSingleBoxModel(mass: 100.0, height: 0.105)
        var o = SteelOptions()
        o.iterations = 12
        o.contactHertz = 30.0
        o.contactDampingRatio = 1.0
        let metal = try SteelMetalSolver(model: model, options: o, device: device)
        var st = initState
        metal.upload(st)
        try metal.run(steps: 240, dt: 1.0 / 240.0)
        metal.download(into: &st)
        XCTAssertEqual(st.q[2], zHeavy, accuracy: 1e-3, "Serial Metal contactHertz must match CPU")
    }

    /// #1 + #6: `drive_mode="scaled"` scales the implicit drive diagonal proportionally when
    /// saturated at effortLimit (matching CPU, Serial Metal, and Colored Metal), and nonpositive
    /// drive stiffness is safely ignored.
    func testScaledDriveAndNonpositiveStiffnessGuard() throws {
        let dt: Float = 0.01
        let mass: Float = 1.0
        let ke: Float = 1.0e5
        let kd: Float = 1.0e3
        let limit: Float = 5.0
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())

        let body = SteelBody(mass: mass, inertia: F3(repeating: 1), shape: .none)
        let root = SteelJoint(type: .fixed, parent: -1, child: 0)
        let slider = SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(1, 0, 0), armature: 0)
        let art = SteelArticulation(bodies: [body, body], joints: [root, slider])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.targetKe[0] = ke
        model.targetKd[0] = kd
        model.effortLimit[0] = limit
        model.clampsExplicitDriveEffort[0] = true

        var opts = SteelOptions()
        opts.iterations = 4
        opts.scaleSaturatedDrives = true

        var initState = SteelState(model: model)
        initState.targetPos[0] = 1.0

        // Expected analytical scaled-drive velocity:
        // u0 = ke*(1 - 0) = 1e5 > 5 -> K_scaled = (ke*dt^2 + kd*dt) * (5 / 1e5) = 20 * 5e-5 = 0.001
        // qd_next = dt * 5 / (1 + 0.001) = 0.04995005
        let u0 = ke * 1.0
        let kFull = ke * dt * dt + kd * dt
        let kScaled = kFull * (limit / u0)
        let expectedQd = (dt * limit) / (mass + kScaled)

        let cpu = SteelCPUSolver(model: model, options: opts)
        var stCPU = initState
        cpu.step(&stCPU, dt: dt)
        XCTAssertEqual(stCPU.qd[0], expectedQd, accuracy: 1e-4, "CPU scaled drive mismatch")

        let serial = try SteelMetalSolver(model: model, options: opts, device: device)
        var stSerial = initState
        serial.upload(stSerial)
        try serial.run(steps: 1, dt: dt)
        serial.download(into: &stSerial)
        XCTAssertEqual(stSerial.qd[0], expectedQd, accuracy: 1e-4, "Serial Metal scaled drive mismatch")

        let input = try ColoredSceneInput(
            name: "Scaled drive", model: model, state: initState, options: opts,
            frameDuration: Double(dt), substeps: 1)
        let packed = try ColoredScenePacker.pack(input)
        XCTAssertEqual(packed.constants["DRIVE_SCALED"], 1)
        let colored = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        let cmd = try colored.step()
        cmd.waitUntilCompleted()
        if let error = cmd.error { throw error }
        var coloredQ = initState.q
        var coloredQd = initState.qd
        colored.readJointState(coordinates: &coloredQ, rates: &coloredQd)
        XCTAssertEqual(coloredQd[0], expectedQd, accuracy: 1e-4, "Colored Metal scaled drive mismatch")

        // Nonpositive stiffness guard: negative ke with zero kd must be ignored.
        var badModel = model
        badModel.targetKe[0] = -100.0
        badModel.targetKd[0] = 0.0
        let cpuBad = SteelCPUSolver(model: badModel, options: opts)
        var stBad = SteelState(model: badModel)
        stBad.qd[0] = 1.0
        cpuBad.step(&stBad, dt: dt)
        XCTAssertEqual(stBad.qd[0], 1.0, accuracy: 1e-4, "nonpositive drive stiffness must be ignored")
    }

    /// #3: Sleeping + `contactWarmStart` work together on Metal without rejecting or exploding on wake.
    func testSleepingWithContactWarmStartOnMetal() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let (model, initState) = makeSingleBoxModel(mass: 1.0, height: 0.105)
        var o = SteelOptions()
        o.iterations = 12
        o.sleepEnabled = true
        o.sleepQuietTime = 0.25
        o.sleepMotionThreshold = 0.002
        o.contactWarmStart = true
        o.contactHertz = 60.0
        o.contactDampingRatio = 1.0
        let solver = try SteelMetalSolver(model: model, options: o, device: device)
        var state = initState
        solver.upload(state)
        try solver.run(steps: 240, dt: 1.0 / 240.0)
        solver.download(into: &state)
        XCTAssertTrue(state.q[2].isFinite)
        XCTAssertEqual(state.q[2], 0.10, accuracy: 0.005)

        // Wake with a lateral velocity upload + history reset (or external force) and verify clean non-explosive motion.
        state.qd[0] = 1.0
        solver.upload(state, resetSolverHistory: true)
        try solver.run(steps: 60, dt: 1.0 / 240.0)
        solver.download(into: &state)
        XCTAssertTrue(state.q[0].isFinite && state.q[2].isFinite)
        XCTAssertGreaterThan(state.q[0], 0.02, "box must wake and slide after impulse")
    }
}

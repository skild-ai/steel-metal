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

        func settledDepthCPU(mass: Float) throws -> Float {
            let (model, initState) = makeSingleBoxModel(mass: mass, height: 0.105)
            var o = SteelOptions()
            o.iterations = 12
            o.contactHertz = 30.0
            o.contactDampingRatio = 1.0
            let solver = SteelCPUSolver(model: model, options: o)
            var state = initState
            for _ in 0..<240 {
                try solver.stepChecked(&state, dt: 1.0 / 240.0)
            }
            return 0.1 - state.q[2]
        }

        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        func settledDepthSerialMetal(mass: Float) throws -> Float {
            let (model, initState) = makeSingleBoxModel(mass: mass, height: 0.105)
            var o = SteelOptions()
            o.iterations = 12
            o.contactHertz = 30.0
            o.contactDampingRatio = 1.0
            let metal = try SteelMetalSolver(model: model, options: o, device: device)
            var st = initState
            metal.upload(st)
            try metal.run(steps: 240, dt: 1.0 / 240.0)
            metal.download(into: &st)
            return 0.1 - st.q[2]
        }

        func settledDepthColoredMetal(mass: Float) throws -> Float {
            let (model, initState) = makeSingleBoxModel(mass: mass, height: 0.105)
            var o = SteelOptions()
            o.iterations = 12
            o.contactHertz = 30.0
            o.contactDampingRatio = 1.0
            let input = try ColoredSceneInput(
                name: "Hertz box", model: model, state: initState, options: o,
                frameDuration: 1.0 / 240.0, substeps: 1)
            let packed = try ColoredScenePacker.pack(input)
            let colored = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            for _ in 0..<240 {
                let cmd = try colored.step()
                cmd.waitUntilCompleted()
                if let error = cmd.error { throw error }
            }
            var q = initState.q, qd = initState.qd
            colored.readJointState(coordinates: &q, rates: &qd)
            return 0.1 - q[2]
        }

        let depthCPULight = try settledDepthCPU(mass: 1.0)
        let depthCPUHeavy = try settledDepthCPU(mass: 100.0)
        XCTAssertGreaterThan(depthCPULight, 100e-6, "CPU Hertz contact must produce nonzero soft settling (> 100 um)")
        XCTAssertGreaterThan(depthCPUHeavy, 100e-6, "CPU Hertz contact must produce nonzero soft settling (> 100 um)")
        XCTAssertEqual(depthCPULight, depthCPUHeavy, accuracy: 15e-6, "CPU contact_hertz settling must be mass-independent within 15 um")

        let depthSerialLight = try settledDepthSerialMetal(mass: 1.0)
        let depthSerialHeavy = try settledDepthSerialMetal(mass: 100.0)
        XCTAssertGreaterThan(depthSerialLight, 100e-6, "Serial Metal Hertz contact must settle > 100 um")
        XCTAssertEqual(depthSerialLight, depthSerialHeavy, accuracy: 15e-6, "Serial Metal contact_hertz settling must be mass-independent within 15 um")
        XCTAssertEqual(depthSerialHeavy, depthCPUHeavy, accuracy: 15e-6, "Serial Metal contact_hertz must match CPU within 15 um")

        let depthColoredLight = try settledDepthColoredMetal(mass: 1.0)
        let depthColoredHeavy = try settledDepthColoredMetal(mass: 100.0)
        XCTAssertGreaterThan(depthColoredLight, 100e-6, "Colored Metal Hertz contact must settle > 100 um")
        XCTAssertEqual(depthColoredLight, depthColoredHeavy, accuracy: 15e-6, "Colored Metal contact_hertz settling must be mass-independent within 15 um")
        XCTAssertEqual(depthColoredHeavy, depthCPUHeavy, accuracy: 15e-6, "Colored Metal contact_hertz must match CPU within 15 um")
    }

    /// Runtime `ColoredSolver.setOptions` must apply `contactHertz` + `contactDampingRatio` live
    /// and reject incompatible option updates instead of silently ignoring them.
    func testColoredSetOptionsUpdatesContactHertzLive() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let (model, initState) = makeSingleBoxModel(mass: 1.0, height: 0.105)
        var rigidOpts = SteelOptions()
        rigidOpts.iterations = 12
        rigidOpts.contactHertz = nil
        let input = try ColoredSceneInput(
            name: "Hertz live", model: model, state: initState, options: rigidOpts,
            frameDuration: 1.0 / 240.0, substeps: 1)
        let packed = try ColoredScenePacker.pack(input)
        let colored = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)

        for _ in 0..<240 {
            let cmd = try colored.step()
            cmd.waitUntilCompleted()
            if let error = cmd.error { throw error }
        }
        var q = initState.q, qd = initState.qd
        colored.readJointState(coordinates: &q, rates: &qd)
        let rigidDepth = 0.1 - q[2]
        XCTAssertLessThan(rigidDepth, 50e-6, "rigid contacts should settle near zero penetration")

        var softOpts = rigidOpts
        softOpts.contactHertz = 30.0
        softOpts.contactDampingRatio = 1.0
        XCTAssertTrue(colored.setOptions(softOpts), "ColoredSolver.setOptions should accept contactHertz update")
        for _ in 0..<240 {
            let cmd = try colored.step()
            cmd.waitUntilCompleted()
            if let error = cmd.error { throw error }
        }
        colored.readJointState(coordinates: &q, rates: &qd)
        let softDepth = 0.1 - q[2]
        XCTAssertGreaterThan(softDepth, 100e-6, "live contactHertz update must visibly soften resting depth")

        var badSurf = softOpts
        badSurf.contactSurfaceNormalVelocity = true
        XCTAssertFalse(colored.setOptions(badSurf), "ColoredSolver.setOptions must reject contactSurfaceNormalVelocity")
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
        try cpu.stepChecked(&stCPU, dt: dt)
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

        // Nonpositive stiffness guard: ke=100, kd=-10 on a 10g slider (dt=0.01 -> driveK = 0.01 - 0.10 = -0.09 <= 0)
        // must be ignored across CPU, Serial Metal, and Colored Metal (both augmented and drive-row paths).
        let lightBody = SteelBody(mass: 0.01, inertia: F3(repeating: 0.01), shape: .none)
        let lightArt = SteelArticulation(bodies: [lightBody, lightBody], joints: [root, slider])
        for clampExplicit in [true, false] {
            var badModel = SteelModel(articulations: [lightArt], worlds: 1, gravity: .zero)
            badModel.groundEnabled = false
            badModel.targetKe[0] = 100.0
            badModel.targetKd[0] = -10.0
            badModel.effortLimit[0] = 5.0
            badModel.clampsExplicitDriveEffort[0] = clampExplicit

            var badOpts = SteelOptions()
            badOpts.iterations = 4
            var stBadInit = SteelState(model: badModel)
            stBadInit.qd[0] = 1.0

            let cpuBad = SteelCPUSolver(model: badModel, options: badOpts)
            var stCPU = stBadInit
            try cpuBad.stepChecked(&stCPU, dt: dt)
            XCTAssertEqual(stCPU.qd[0], 1.0, accuracy: 1e-4, "CPU nonpositive drive must be ignored (clampExplicit=\(clampExplicit))")

            let serialBad = try SteelMetalSolver(model: badModel, options: badOpts, device: device)
            var stSer = stBadInit
            serialBad.upload(stSer)
            try serialBad.run(steps: 1, dt: dt)
            serialBad.download(into: &stSer)
            XCTAssertEqual(stSer.qd[0], 1.0, accuracy: 1e-4, "Serial Metal nonpositive drive must be ignored (clampExplicit=\(clampExplicit))")

            let badInput = try ColoredSceneInput(
                name: "Nonpositive drive", model: badModel, state: stBadInit, options: badOpts,
                frameDuration: Double(dt), substeps: 1)
            let badPacked = try ColoredScenePacker.pack(badInput)
            let badColored = try ColoredSolver(scene: badPacked, device: device, keepsGPUWarm: false)
            let badCmd = try badColored.step()
            badCmd.waitUntilCompleted()
            if let error = badCmd.error { throw error }
            var cq = stBadInit.q, cqd = stBadInit.qd
            badColored.readJointState(coordinates: &cq, rates: &cqd)
            XCTAssertEqual(cqd[0], 1.0, accuracy: 1e-4, "Colored Metal nonpositive drive must be ignored (clampExplicit=\(clampExplicit))")
        }
    }

    /// Swift API validation: `contactSurfaceNormalVelocity == true` and
    /// `scaleSaturatedDrives == true && massMatrixInterval > 1` are rejected across CPU, Serial, and Colored.
    func testSwiftAPIRejectsUnsupportedTier1Options() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let (model, initState) = makeSingleBoxModel(mass: 1.0, height: 0.15)

        var surfOpts = SteelOptions()
        surfOpts.contactSurfaceNormalVelocity = true
        XCTAssertThrowsError(try SteelCPUSolver(model: model, options: surfOpts, configuration: .init())) { err in
            guard case SteelConfigurationError.unsupported = err else {
                return XCTFail("Expected SteelConfigurationError.unsupported, got \(err)")
            }
        }
        XCTAssertThrowsError(try SteelMetalSolver(model: model, options: surfOpts, device: device)) { err in
            guard case SteelConfigurationError.unsupported = err else {
                return XCTFail("Expected SteelConfigurationError.unsupported, got \(err)")
            }
        }
        XCTAssertThrowsError(try ColoredSceneInput(
            name: "SurfVel", model: model, state: initState, options: surfOpts,
            frameDuration: 1.0 / 240.0, substeps: 1))

        var scaledBadOpts = SteelOptions()
        scaledBadOpts.scaleSaturatedDrives = true
        scaledBadOpts.massMatrixInterval = 2
        XCTAssertThrowsError(try SteelCPUSolver(model: model, options: scaledBadOpts, configuration: .init())) { err in
            guard case SteelConfigurationError.unsupported = err else {
                return XCTFail("Expected SteelConfigurationError.unsupported, got \(err)")
            }
        }
        XCTAssertThrowsError(try SteelMetalSolver(model: model, options: scaledBadOpts, device: device)) { err in
            guard case SteelConfigurationError.unsupported = err else {
                return XCTFail("Expected SteelConfigurationError.unsupported, got \(err)")
            }
        }
        XCTAssertThrowsError(try ColoredSceneInput(
            name: "ScaledBad", model: model, state: initState, options: scaledBadOpts,
            frameDuration: 1.0 / 240.0, substeps: 1))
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

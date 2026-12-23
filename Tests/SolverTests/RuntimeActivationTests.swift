// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest
import simd
@testable import Solver

final class RuntimeActivationTests: XCTestCase {
    private let dt: Float = 1 / 120
    private let identity = Quat(real: 1, imag: .zero)

    private func twoBoxesModel(groundEnabled: Bool = true) -> SteelModel {
        let half = F3(0.25, 0.25, 0.25)
        let body = SteelBody(
            mass: 1.0,
            inertia: F3(repeating: 1.0 / 6.0 * (0.5 * 0.5 + 0.5 * 0.5)),
            shape: .box(half),
            friction: 0.5,
            restitution: 0.0
        )
        let art0 = SteelArticulation(
            bodies: [body],
            joints: [.init(type: .free, parent: -1, child: 0)]
        )
        let art1 = SteelArticulation(
            bodies: [body],
            joints: [.init(type: .free, parent: -1, child: 0)]
        )
        var model = SteelModel(articulations: [art0, art1], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = groundEnabled
        model.groundFriction = 0.5
        return model
    }

    private func poolModel(slotCount: Int) -> SteelModel {
        let half = F3(0.2, 0.2, 0.2)
        let body = SteelBody(
            mass: 1.0,
            inertia: F3(repeating: 0.05),
            shape: .box(half),
            friction: 0.5,
            restitution: 0.0
        )
        let arts = (0..<slotCount).map { _ in
            SteelArticulation(
                bodies: [body],
                joints: [.init(type: .free, parent: -1, child: 0)]
            )
        }
        var model = SteelModel(articulations: arts, worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = 0.5
        return model
    }

    private func setFreeBox(_ state: inout SteelState, model: SteelModel, art: Int, pos: F3, vel: F3 = .zero) {
        SteelTemplatePool.applyFreeRoot(
            articulation: art,
            pose: Transform(position: pos, rotation: identity),
            twist: SteelBodyTwist(linear: vel, angular: .zero),
            to: &state,
            model: model
        )
    }

    private func freeBoxZ(_ state: SteelState, model: SteelModel, art: Int) -> Float {
        let j = Int(model.articulationJointStart[art])
        return state.q[Int(model.jointQStart[j]) + 2]
    }

    private func freeBoxVz(_ state: SteelState, model: SteelModel, art: Int) -> Float {
        let j = Int(model.articulationJointStart[art])
        return state.qd[Int(model.jointQdStart[j]) + 2]
    }

    // MARK: - CPU Solver

    func testCPUInactiveBodyFrozenAndNoCollisionThenReactivates() throws {
        let model = twoBoxesModel()
        var options = SteelOptions()
        options.iterations = 12
        options.velocityIterations = 0
        let solver = SteelCPUSolver(model: model, options: options)

        var state = SteelState(model: model)
        // Box 0 parked directly underneath Box 1 at z = 0.25 (resting on ground).
        setFreeBox(&state, model: model, art: 0, pos: F3(0, 0, 0.25))
        // Box 1 starts directly above Box 0 at z = 1.2.
        setFreeBox(&state, model: model, art: 1, pos: F3(0, 0, 1.2))

        // Deactivate Box 0: it should stay frozen AND Box 1 should fall right through it to the ground (z ~ 0.25).
        try solver.setArticulationActivity([false, true])
        XCTAssertEqual(solver.articulationActive, [false, true])
        XCTAssertEqual(solver.bodyActive, [false, true])

        for _ in 0..<80 {
            try solver.stepChecked(&state, dt: dt)
        }
        // Box 0 remained frozen at z = 0.25 with zero velocity.
        XCTAssertEqual(freeBoxZ(state, model: model, art: 0), 0.25, accuracy: 1e-6)
        XCTAssertEqual(freeBoxVz(state, model: model, art: 0), 0.0, accuracy: 1e-6)
        // Box 1 fell past Box 0 (which would have stopped it at z = 0.75) all the way to the ground (z ~ 0.25).
        XCTAssertLessThan(freeBoxZ(state, model: model, art: 1), 0.35)

        // Now reactivate Box 0 at a new pose z = 2.0 with downward velocity -1.0, well separated in x.
        setFreeBox(&state, model: model, art: 0, pos: F3(2.0, 0, 2.0), vel: F3(0, 0, -1.0))
        try solver.setArticulationActive(0, active: true)
        XCTAssertTrue(solver.articulationActive[0])
        XCTAssertTrue(solver.bodyActive[0])

        for _ in 0..<100 {
            try solver.stepChecked(&state, dt: dt)
        }
        // Box 0 fell under gravity and landed on the ground at z ~ 0.25.
        XCTAssertEqual(freeBoxZ(state, model: model, art: 0), 0.25, accuracy: 0.03)
    }

    // MARK: - Serial Metal Solver

    func testSerialMetalInactiveBodyFrozenAndNoCollisionThenReactivates() throws {
        let model = twoBoxesModel()
        var options = SteelOptions()
        options.iterations = 12
        options.velocityIterations = 0
        let solver = try SteelMetalSolver(model: model, options: options)

        var state = SteelState(model: model)
        setFreeBox(&state, model: model, art: 0, pos: F3(0, 0, 0.25))
        setFreeBox(&state, model: model, art: 1, pos: F3(0, 0, 1.2))
        solver.upload(state)

        try solver.setArticulationActivity([false, true])
        XCTAssertEqual(solver.articulationActive, [false, true])
        XCTAssertEqual(solver.bodyActive, [false, true])

        try solver.run(steps: 80, dt: dt)
        solver.download(into: &state)

        // Box 0 stayed frozen at z = 0.25 with zero velocity.
        XCTAssertEqual(freeBoxZ(state, model: model, art: 0), 0.25, accuracy: 1e-6)
        XCTAssertEqual(freeBoxVz(state, model: model, art: 0), 0.0, accuracy: 1e-6)
        // Box 1 passed straight through inactive Box 0 and landed on the ground (z ~ 0.25).
        XCTAssertLessThan(freeBoxZ(state, model: model, art: 1), 0.35)

        // Reactivate Box 0 at a new pose/twist without rebuilding pipelines or resizing buffers.
        setFreeBox(&state, model: model, art: 0, pos: F3(2.0, 0, 2.0), vel: F3(0, 0, -1.0))
        solver.upload(state)
        try solver.setArticulationActive(0, active: true)

        try solver.run(steps: 100, dt: dt)
        solver.download(into: &state)
        XCTAssertEqual(freeBoxZ(state, model: model, art: 0), 0.25, accuracy: 0.03)
    }

    func testCPUAndSerialMetalParityWithSetBodyActive() throws {
        let model = twoBoxesModel()
        var options = SteelOptions()
        options.iterations = 12
        options.velocityIterations = 0
        let cpu = SteelCPUSolver(model: model, options: options)
        let gpu = try SteelMetalSolver(model: model, options: options)

        var cpuState = SteelState(model: model)
        setFreeBox(&cpuState, model: model, art: 0, pos: F3(0, 0, 1.5))
        setFreeBox(&cpuState, model: model, art: 1, pos: F3(1.5, 0, 1.5))
        var gpuState = cpuState

        try cpu.setBodyActive(0, active: false)
        try gpu.setBodyActive(0, active: false)
        gpu.upload(gpuState)

        for _ in 0..<25 {
            try cpu.stepChecked(&cpuState, dt: dt)
        }
        try gpu.run(steps: 25, dt: dt)
        gpu.download(into: &gpuState)

        XCTAssertEqual(freeBoxZ(cpuState, model: model, art: 0), 1.5, accuracy: 1e-6)
        XCTAssertEqual(freeBoxZ(gpuState, model: model, art: 0), 1.5, accuracy: 1e-6)
        XCTAssertEqual(freeBoxZ(cpuState, model: model, art: 1), freeBoxZ(gpuState, model: model, art: 1), accuracy: 1e-3)
    }

    // MARK: - Colored Metal Solver

    func testColoredMetalInactiveBodyFrozenAndNoCollisionThenReactivates() throws {
        let model = twoBoxesModel()
        var options = SteelOptions()
        options.iterations = 12
        options.velocityIterations = 0
        options.angularDamping = 0
        var initial = SteelState(model: model)
        setFreeBox(&initial, model: model, art: 0, pos: F3(0, 0, 0.25))
        setFreeBox(&initial, model: model, art: 1, pos: F3(0, 0, 1.2))

        let input = try ColoredSceneInput(
            name: "runtime-activation-colored",
            model: model,
            state: initial,
            options: options,
            frameDuration: Double(dt),
            substeps: 1
        )
        let packed = try ColoredScenePacker.pack(input)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false, batchWorlds: 1)
        solver.detectsContactsEverySubstep = true

        // Deactivate body 0.
        try solver.setBodyActive(0, active: false)
        XCTAssertEqual(solver.bodyActive(), [false, true])

        for _ in 0..<80 {
            let cmd = try solver.step()
            cmd.waitUntilCompleted()
            if let error = cmd.error { throw error }
        }

        // Body 0 stayed frozen at z = 0.25.
        XCTAssertEqual(solver.bodyFrame(0).position.z, 0.25, accuracy: 1e-5)
        // Body 1 fell through inactive body 0 to the ground (z ~ 0.25).
        XCTAssertLessThan(solver.bodyFrame(1).position.z, 0.35)

        // Move body 0 to (2, 0, 2.0) and reactivate it without rebuilding pipelines.
        try solver.setBodyPose(0, position: F3(2.0, 0, 2.0), rotation: identity)
        try solver.setBodyActive(0, active: true)
        XCTAssertEqual(solver.bodyActive(), [true, true])

        for _ in 0..<100 {
            let cmd = try solver.step()
            cmd.waitUntilCompleted()
            if let error = cmd.error { throw error }
        }
        // Body 0 fell under gravity and landed on the ground at z ~ 0.25.
        XCTAssertEqual(solver.bodyFrame(0).position.z, 0.25, accuracy: 0.04)
    }

    // MARK: - SteelTemplatePool

    func testTemplatePoolAcquireReleaseExhaustionAndRecycling() throws {
        var pool = SteelTemplatePool(range: 0..<3)
        XCTAssertEqual(pool.capacity, 3)
        XCTAssertEqual(pool.activeCount, 0)
        XCTAssertEqual(pool.availableCount, 3)

        let s0 = pool.acquire(pose: Transform(position: F3(0, 0, 1), rotation: identity))
        let s1 = pool.acquire(pose: Transform(position: F3(1, 0, 1), rotation: identity))
        let s2 = pool.acquire(pose: Transform(position: F3(2, 0, 1), rotation: identity))
        XCTAssertEqual(s0, 0)
        XCTAssertEqual(s1, 1)
        XCTAssertEqual(s2, 2)
        XCTAssertEqual(pool.activeCount, 3)
        XCTAssertEqual(pool.availableCount, 0)

        // Pool exhausted -> returns nil.
        XCTAssertNil(pool.acquire())

        // Release slot 1 and verify idempotent double-release.
        XCTAssertTrue(pool.release(slot: 1))
        XCTAssertFalse(pool.release(slot: 1))
        XCTAssertEqual(pool.activeCount, 2)
        XCTAssertFalse(pool.isActive(slot: 1))

        // Re-acquiring recycles slot 1.
        let recycled = pool.acquire(
            pose: Transform(position: F3(5, 0, 2), rotation: identity),
            twist: SteelBodyTwist(linear: F3(0, 0, -2), angular: .zero)
        )
        XCTAssertEqual(recycled, 1)
        XCTAssertEqual(pool.activeCount, 3)
        XCTAssertEqual(pool.pose(for: 1)?.position, F3(5, 0, 2))
        XCTAssertEqual(pool.twist(for: 1)?.linear, F3(0, 0, -2))

        // Drive an actual Serial Metal simulation across multiple spawn/recycle waves without rebuilding pipelines.
        let model = poolModel(slotCount: 3)
        let solver = try SteelMetalSolver(model: model, options: SteelOptions())
        var state = SteelState(model: model)
        pool.releaseAll()
        try solver.setArticulationActivity(pool.activeMask)
        solver.upload(state)

        for wave in 0..<3 {
            let slot = try XCTUnwrap(pool.acquire(pose: Transform(position: F3(Float(wave), 0, 1.5), rotation: identity)))
            SteelTemplatePool.applyFreeRoot(
                articulation: slot,
                pose: pool.pose(for: slot)!,
                twist: SteelBodyTwist(linear: .zero, angular: .zero),
                to: &state,
                model: model
            )
            solver.upload(state)
            try solver.setArticulationActive(slot, active: true)
            try solver.run(steps: 40, dt: dt)
            solver.download(into: &state)
            // The spawned box fell significantly from z = 1.5.
            XCTAssertLessThan(freeBoxZ(state, model: model, art: slot), 1.1)

            // Recycle the slot back to inactive.
            XCTAssertTrue(pool.release(slot: slot))
            try solver.setArticulationActive(slot, active: false)
            let zAfterRelease = freeBoxZ(state, model: model, art: slot)
            try solver.run(steps: 10, dt: dt)
            solver.download(into: &state)
            XCTAssertEqual(freeBoxZ(state, model: model, art: slot), zAfterRelease, accuracy: 1e-6)
        }
    }

    // MARK: - Review Finding Regressions

    private func stackedSmallBoxesModel() -> SteelModel {
        let half = F3(0.1, 0.1, 0.1) // 0.2 m box
        let iVal = Float(1.0 / 6.0 * (0.2 * 0.2 + 0.2 * 0.2))
        let body = SteelBody(
            mass: 1.0,
            inertia: F3(repeating: iVal),
            shape: .box(half),
            friction: 0.6,
            restitution: 0.0
        )
        let art0 = SteelArticulation(bodies: [body], joints: [.init(type: .free, parent: -1, child: 0)])
        let art1 = SteelArticulation(bodies: [body], joints: [.init(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art0, art1], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = 0.6
        return model
    }

    private func twoLinkPendulumModel() -> SteelModel {
        let linkBody = SteelBody(
            mass: 1.0,
            inertia: F3(0.05, 0.05, 0.05),
            shape: .box(F3(0.1, 0.1, 0.4)),
            friction: 0.5,
            restitution: 0.0
        )
        let j0 = SteelJoint(
            type: .revolute,
            parent: -1,
            child: 0,
            parentAnchor: Transform(position: F3(0, 0, 2.0), rotation: identity),
            childAnchor: Transform(position: F3(0, 0, 0.5), rotation: identity),
            axis: F3(0, 1, 0)
        )
        let j1 = SteelJoint(
            type: .revolute,
            parent: 0,
            child: 1,
            parentAnchor: Transform(position: F3(0, 0, -0.5), rotation: identity),
            childAnchor: Transform(position: F3(0, 0, 0.5), rotation: identity),
            axis: F3(0, 1, 0)
        )
        let pendulum = SteelArticulation(bodies: [linkBody, linkBody], joints: [j0, j1])
        var model = SteelModel(articulations: [pendulum], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        return model
    }

    /// Finding 1: Stacked sleeping 0.2 m boxes on CPU, Serial Metal, and Colored Metal:
    /// deactivating the bottom box wakes the sleeping top box so it falls and lands at z ≈ 0.100.
    func testStackedSleepingBoxesWakeWhenSupportDeactivated() throws {
        let model = stackedSmallBoxesModel()
        var options = SteelOptions()
        options.iterations = 12
        options.velocityIterations = 0
        options.sleepEnabled = true
        options.sleepQuietTime = 0.15

        var initial = SteelState(model: model)
        setFreeBox(&initial, model: model, art: 0, pos: F3(0, 0, 0.1))
        setFreeBox(&initial, model: model, art: 1, pos: F3(0, 0, 0.3))

        // 1. CPU
        do {
            let cpu = SteelCPUSolver(model: model, options: options)
            var state = initial
            for _ in 0..<80 { try cpu.stepChecked(&state, dt: dt) }
            XCTAssertEqual(freeBoxZ(state, model: model, art: 1), 0.3, accuracy: 0.01)
            try cpu.setArticulationActive(0, active: false)
            for _ in 0..<80 { try cpu.stepChecked(&state, dt: dt) }
            XCTAssertEqual(freeBoxZ(state, model: model, art: 1), 0.1, accuracy: 0.015)
        }

        // 2. Serial Metal
        do {
            let gpu = try SteelMetalSolver(model: model, options: options)
            var state = initial
            gpu.upload(state)
            try gpu.run(steps: 120, dt: dt)
            XCTAssertEqual(gpu.sleepingArticulationCount, 2, "both stacked boxes should be asleep before deactivation")
            gpu.download(into: &state)
            XCTAssertEqual(freeBoxZ(state, model: model, art: 1), 0.3, accuracy: 0.01)

            try gpu.setArticulationActive(0, active: false)
            try gpu.run(steps: 120, dt: dt)
            gpu.download(into: &state)
            XCTAssertEqual(freeBoxZ(state, model: model, art: 1), 0.1, accuracy: 0.015)
        }

        // 3. Colored Metal
        do {
            let input = try ColoredSceneInput(
                name: "stacked-sleep-wake",
                model: model,
                state: initial,
                options: options,
                frameDuration: Double(dt),
                substeps: 1
            )
            let packed = try ColoredScenePacker.pack(input)
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false, batchWorlds: 1)
            solver.detectsContactsEverySubstep = true

            for _ in 0..<120 {
                let cmd = try solver.step()
                cmd.waitUntilCompleted()
                if let error = cmd.error { throw error }
            }
            XCTAssertEqual(solver.bodyAwake(), [false, false], "both stacked boxes should be asleep before deactivation")
            XCTAssertEqual(solver.bodyFrame(1).position.z, 0.3, accuracy: 0.01)

            try solver.setArticulationActive(0, active: false)
            for _ in 0..<120 {
                let cmd = try solver.step()
                cmd.waitUntilCompleted()
                if let error = cmd.error { throw error }
            }
            XCTAssertEqual(solver.bodyFrame(1).position.z, 0.1, accuracy: 0.015)
        }
    }

    /// Finding 2: Box moving at -3 m/s, deactivated 20 steps, reactivated 24 steps at 1/240 s:
    /// CPU, Serial Metal, and Colored Metal all zero velocity while inactive and match z ≈ 4.949 / v ≈ -0.98.
    func testDeactivatedBoxZeroesVelocityAndMatchesAcrossSolvers() throws {
        let stepDt: Float = 1.0 / 240.0
        let body = SteelBody(
            mass: 1.0,
            inertia: F3(repeating: 0.05),
            shape: .box(F3(0.1, 0.1, 0.1)),
            friction: 0.5,
            restitution: 0.0
        )
        let art = SteelArticulation(bodies: [body], joints: [.init(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true

        var options = SteelOptions()
        options.iterations = 12
        options.velocityIterations = 0
        options.angularDamping = 0

        var initial = SteelState(model: model)
        setFreeBox(&initial, model: model, art: 0, pos: F3(0, 0, 5.0), vel: F3(0, 0, -3.0))

        // 1. CPU
        var cpuState = initial
        let cpu = SteelCPUSolver(model: model, options: options)
        try cpu.setArticulationActive(0, active: false)
        for _ in 0..<20 { try cpu.stepChecked(&cpuState, dt: stepDt) }
        XCTAssertEqual(freeBoxVz(cpuState, model: model, art: 0), 0.0, accuracy: 1e-6)
        XCTAssertEqual(freeBoxZ(cpuState, model: model, art: 0), 5.0, accuracy: 1e-6)
        try cpu.setArticulationActive(0, active: true)
        for _ in 0..<24 { try cpu.stepChecked(&cpuState, dt: stepDt) }
        let cpuZ = freeBoxZ(cpuState, model: model, art: 0)
        let cpuVz = freeBoxVz(cpuState, model: model, art: 0)
        XCTAssertEqual(cpuZ, 4.949, accuracy: 0.002)
        XCTAssertEqual(cpuVz, -0.981, accuracy: 0.005)

        // 2. Serial Metal
        var gpuState = initial
        let gpu = try SteelMetalSolver(model: model, options: options)
        gpu.upload(gpuState)
        try gpu.setArticulationActive(0, active: false)
        // Velocity should already be zero immediately upon deactivation.
        gpu.download(into: &gpuState)
        XCTAssertEqual(freeBoxVz(gpuState, model: model, art: 0), 0.0, accuracy: 1e-6)
        // Re-upload non-zero velocity while inactive to verify steel_integrate also zeroes it.
        setFreeBox(&gpuState, model: model, art: 0, pos: F3(0, 0, 5.0), vel: F3(0, 0, -3.0))
        gpu.upload(gpuState)
        try gpu.run(steps: 20, dt: stepDt)
        gpu.download(into: &gpuState)
        XCTAssertEqual(freeBoxVz(gpuState, model: model, art: 0), 0.0, accuracy: 1e-6)
        XCTAssertEqual(freeBoxZ(gpuState, model: model, art: 0), 5.0, accuracy: 1e-6)
        try gpu.setArticulationActive(0, active: true)
        try gpu.run(steps: 24, dt: stepDt)
        gpu.download(into: &gpuState)
        let gpuZ = freeBoxZ(gpuState, model: model, art: 0)
        let gpuVz = freeBoxVz(gpuState, model: model, art: 0)
        XCTAssertEqual(gpuZ, cpuZ, accuracy: 1e-4)
        XCTAssertEqual(gpuVz, cpuVz, accuracy: 1e-4)

        // 3. Colored Metal
        let input = try ColoredSceneInput(
            name: "deactivate-zero-velocity",
            model: model,
            state: initial,
            options: options,
            frameDuration: Double(stepDt),
            substeps: 1
        )
        let packed = try ColoredScenePacker.pack(input)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let colored = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false, batchWorlds: 1)
        colored.detectsContactsEverySubstep = true
        try colored.setArticulationActive(0, active: false)
        for _ in 0..<20 {
            let cmd = try colored.step()
            cmd.waitUntilCompleted()
            if let error = cmd.error { throw error }
        }
        var coloredState = initial
        colored.download(into: &coloredState)
        XCTAssertEqual(freeBoxVz(coloredState, model: model, art: 0), 0.0, accuracy: 1e-6)
        XCTAssertEqual(freeBoxZ(coloredState, model: model, art: 0), 5.0, accuracy: 1e-6)
        try colored.setArticulationActive(0, active: true)
        for _ in 0..<24 {
            let cmd = try colored.step()
            cmd.waitUntilCompleted()
            if let error = cmd.error { throw error }
        }
        colored.download(into: &coloredState)
        XCTAssertEqual(freeBoxZ(coloredState, model: model, art: 0), cpuZ, accuracy: 1e-4)
        XCTAssertEqual(freeBoxVz(coloredState, model: model, art: 0), cpuVz, accuracy: 1e-4)
    }

    /// Findings 3 & 6: `setBodyActive` on a link of a two-link pendulum throws on CPU, Serial Metal,
    /// and Colored Metal; `setBodyPose` on an articulated link throws on Colored Metal.
    func testSetBodyActiveAndSetBodyPoseRejectArticulatedLinks() throws {
        let model = twoLinkPendulumModel()
        let state = SteelState(model: model)
        let options = SteelOptions()

        // CPU
        let cpu = SteelCPUSolver(model: model, options: options)
        XCTAssertThrowsError(try cpu.setBodyActive(0, active: false)) { error in
            guard case SteelConfigurationError.unsupported = error else {
                XCTFail("Expected SteelConfigurationError.unsupported, got \(error)")
                return
            }
        }
        XCTAssertThrowsError(try cpu.setBodyActive(1, active: false))

        // Serial Metal
        let gpu = try SteelMetalSolver(model: model, options: options)
        XCTAssertThrowsError(try gpu.setBodyActive(0, active: false)) { error in
            guard case SteelConfigurationError.unsupported = error else {
                XCTFail("Expected SteelConfigurationError.unsupported, got \(error)")
                return
            }
        }
        XCTAssertThrowsError(try gpu.setBodyActive(1, active: false))

        // Colored Metal
        let input = try ColoredSceneInput(
            name: "pendulum-reject",
            model: model,
            state: state,
            options: options,
            frameDuration: Double(dt),
            substeps: 1
        )
        let packed = try ColoredScenePacker.pack(input)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let colored = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false, batchWorlds: 1)

        XCTAssertThrowsError(try colored.setBodyActive(0, active: false)) { error in
            guard case SteelConfigurationError.unsupported = error else {
                XCTFail("Expected SteelConfigurationError.unsupported, got \(error)")
                return
            }
        }
        XCTAssertThrowsError(try colored.setBodyActive(1, active: false))
        XCTAssertThrowsError(try colored.setBodyPose(0, position: F3(0, 0, 1), rotation: identity)) { error in
            guard case SteelConfigurationError.unsupported = error else {
                XCTFail("Expected SteelConfigurationError.unsupported, got \(error)")
                return
            }
        }
        XCTAssertThrowsError(try colored.setBodyPose(1, position: F3(0, 0, 1), rotation: identity))

        // setArticulationActive succeeds on the pendulum.
        try colored.setArticulationActive(0, active: false)
        XCTAssertEqual(colored.articulationActive(), [false])
        XCTAssertEqual(colored.bodyActive(), [false, false])
    }

    /// Finding 4: Toggling an unrelated body 20 m away on Colored Metal does not wipe warm starts
    /// of resting boxes on a 20° slope.
    func testColoredWarmStartPreservedOnSlopeWhenTogglingUnrelatedBody() throws {
        let slopeAngle = Float(20.0 * Double.pi / 180.0)
        // Gravity tilted by 20° on a flat ground plane is physically identical to a 20° slope.
        let g = F3(9.81 * sin(slopeAngle), 0, -9.81 * cos(slopeAngle))
        let half = F3(0.2, 0.2, 0.2)
        let box = SteelBody(
            mass: 1.0,
            inertia: F3(repeating: Float(1.0 / 6.0 * (0.4 * 0.4 + 0.4 * 0.4))),
            shape: .box(half),
            friction: 0.8,
            restitution: 0.0
        )
        let arts = (0..<4).map { _ in
            SteelArticulation(bodies: [box], joints: [.init(type: .free, parent: -1, child: 0)])
        }
        var model = SteelModel(articulations: arts, worlds: 1, gravity: g)
        model.groundEnabled = true
        model.groundFriction = 0.8

        var options = SteelOptions()
        options.iterations = 12
        options.velocityIterations = 0
        options.sleepEnabled = false

        var initial = SteelState(model: model)
        // 3 boxes resting on the 20° slope near the origin.
        setFreeBox(&initial, model: model, art: 0, pos: F3(0.0, 0.0, 0.2))
        setFreeBox(&initial, model: model, art: 1, pos: F3(0.0, 0.8, 0.2))
        setFreeBox(&initial, model: model, art: 2, pos: F3(0.0, 1.6, 0.2))
        // 1 unrelated box 20 m away.
        setFreeBox(&initial, model: model, art: 3, pos: F3(0.0, 20.0, 2.0))

        let input = try ColoredSceneInput(
            name: "slope-warmstart-preservation",
            model: model,
            state: initial,
            options: options,
            frameDuration: Double(dt),
            substeps: 1
        )
        let packed = try ColoredScenePacker.pack(input)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false, batchWorlds: 1)
        solver.detectsContactsEverySubstep = true

        // Let the boxes settle completely on the 20° slope.
        for _ in 0..<120 {
            let cmd = try solver.step()
            cmd.waitUntilCompleted()
            if let error = cmd.error { throw error }
        }

        // Now toggle the unrelated box 20 m away every frame for 40 frames and measure peak speed of slope boxes.
        var peakSpeed: Float = 0
        var state = initial
        for step in 0..<40 {
            try solver.setBodyActive(3, active: step % 2 == 0)
            let cmd = try solver.step()
            cmd.waitUntilCompleted()
            if let error = cmd.error { throw error }
            solver.download(into: &state)
            for art in 0..<3 {
                let ds = Int(model.jointQdStart[Int(model.articulationJointStart[art])])
                let v = F3(state.qd[ds], state.qd[ds + 1], state.qd[ds + 2])
                peakSpeed = max(peakSpeed, simd_length(v))
            }
        }
        XCTAssertLessThan(peakSpeed, 0.01, "slope boxes should remain at rest without world-wide warm-start wipe")
    }

    /// Finding 5: Colored `setArticulationActive` / `setArticulationActivity` use the exact same
    /// model articulation indexing as CPU and Serial Metal in a mixed scene (free boxes + multi-link robot).
    func testColoredConsistentArticulationIndexingInMixedScene() throws {
        let freeBody = SteelBody(
            mass: 1.0,
            inertia: F3(repeating: 0.05),
            shape: .box(F3(0.15, 0.15, 0.15)),
            friction: 0.5,
            restitution: 0.0
        )
        let linkBody = SteelBody(
            mass: 1.0,
            inertia: F3(0.05, 0.05, 0.05),
            shape: .box(F3(0.1, 0.1, 0.3)),
            friction: 0.5,
            restitution: 0.0
        )
        let box0Art = SteelArticulation(bodies: [freeBody], joints: [.init(type: .free, parent: -1, child: 0)])
        let pendulumArt = SteelArticulation(
            bodies: [linkBody, linkBody],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(2.0, 0, 2.0), rotation: identity),
                    childAnchor: Transform(position: F3(0, 0, 0.35), rotation: identity),
                    axis: F3(0, 1, 0)
                ),
                SteelJoint(
                    type: .revolute, parent: 0, child: 1,
                    parentAnchor: Transform(position: F3(0, 0, -0.35), rotation: identity),
                    childAnchor: Transform(position: F3(0, 0, 0.35), rotation: identity),
                    axis: F3(0, 1, 0)
                ),
            ]
        )
        let box2Art = SteelArticulation(bodies: [freeBody], joints: [.init(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [box0Art, pendulumArt, box2Art], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true

        var initial = SteelState(model: model)
        setFreeBox(&initial, model: model, art: 0, pos: F3(0, 0, 2.0))
        // Start pendulum tilted at 0.5 rad so it swings if active.
        let pJ0 = Int(model.articulationJointStart[1])
        initial.q[Int(model.jointQStart[pJ0])] = 0.5
        setFreeBox(&initial, model: model, art: 2, pos: F3(4.0, 0, 2.0))

        var options = SteelOptions()
        options.iterations = 12
        options.velocityIterations = 0

        let input = try ColoredSceneInput(
            name: "mixed-scene-articulation-indexing",
            model: model,
            state: initial,
            options: options,
            frameDuration: Double(dt),
            substeps: 1
        )
        let packed = try ColoredScenePacker.pack(input)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false, batchWorlds: 1)
        solver.detectsContactsEverySubstep = true

        XCTAssertEqual(solver.articulationCount, model.articulationCount)
        XCTAssertEqual(solver.articulationCount, 3)

        // Deactivate art 0 (free box 0) and art 1 (2-link pendulum); keep art 2 (free box 2) active.
        try solver.setArticulationActivity([false, false, true])
        XCTAssertEqual(solver.articulationActive(), [false, false, true])
        XCTAssertEqual(solver.bodyActive(), [false, false, false, true])

        for _ in 0..<30 {
            let cmd = try solver.step()
            cmd.waitUntilCompleted()
            if let error = cmd.error { throw error }
        }
        var state = initial
        solver.download(into: &state)
        // Art 0 (body 0) stayed frozen at z = 2.0.
        XCTAssertEqual(freeBoxZ(state, model: model, art: 0), 2.0, accuracy: 1e-5)
        // Art 1 (pendulum) stayed frozen at q = 0.5.
        XCTAssertEqual(state.q[Int(model.jointQStart[pJ0])], 0.5, accuracy: 1e-5)
        // Art 2 (body 3) fell under gravity.
        XCTAssertLessThan(freeBoxZ(state, model: model, art: 2), 1.8)

        // Now activate art 0 and deactivate art 2 using setArticulationActive.
        try solver.setArticulationActive(0, active: true)
        try solver.setArticulationActive(2, active: false)
        XCTAssertEqual(solver.articulationActive(), [true, false, false])
        XCTAssertEqual(solver.bodyActive(), [true, false, false, false])
        let frozenZ2 = freeBoxZ(state, model: model, art: 2)

        for _ in 0..<30 {
            let cmd = try solver.step()
            cmd.waitUntilCompleted()
            if let error = cmd.error { throw error }
        }
        solver.download(into: &state)
        XCTAssertLessThan(freeBoxZ(state, model: model, art: 0), 1.8)
        XCTAssertEqual(state.q[Int(model.jointQStart[pJ0])], 0.5, accuracy: 1e-5)
        XCTAssertEqual(freeBoxZ(state, model: model, art: 2), frozenZ2, accuracy: 1e-5)
    }

    /// Review items #1 & #5: Inactive flag must stay out of `bArtAsleep` on Serial Metal:
    /// 1. Deactivating X -> `snapshot()` -> reactivating X -> `restore()` must NOT freeze X.
    /// 2. `sleepingArticulationCount` and `bodyAwake` must NOT miscount inactive articulations as asleep.
    func testResidentSnapshotRestoreAndSleepingCountWithInactiveArticulation() throws {
        let model = twoBoxesModel()
        var options = SteelOptions()
        options.iterations = 12
        options.velocityIterations = 0
        options.sleepEnabled = true
        options.sleepQuietTime = 0.15

        var initial = SteelState(model: model)
        setFreeBox(&initial, model: model, art: 0, pos: F3(0, 0, 2.0))
        setFreeBox(&initial, model: model, art: 1, pos: F3(2.0, 0, 0.25))

        let resident = try SteelResidentSolver(model: model, initialState: initial, options: options)

        // Deactivate box 0 (in the air at z = 2.0); keep box 1 resting on the ground.
        try resident.setArticulationActivity([false, true])
        XCTAssertEqual(resident.sleepingArticulationCount, 0, "inactive articulation must not be counted as asleep")
        XCTAssertEqual(try resident.bodyAwake(), [true, true])

        // Step long enough for active box 1 to fall asleep on the ground.
        try resident.run(steps: 120, dt: dt)
        XCTAssertEqual(resident.sleepingArticulationCount, 1, "only active box 1 should be asleep, not inactive box 0")
        XCTAssertEqual(try resident.bodyAwake(), [true, false])

        // Capture a snapshot while box 0 is inactive.
        let snap = try resident.snapshot()

        // Reactivate box 0, then restore the snapshot taken while box 0 was inactive.
        try resident.setArticulationActivity([true, true])
        try resident.restore(snap)

        // Box 0 must still be active and fall normally under gravity from z = 2.0!
        try resident.run(steps: 40, dt: dt)
        var state = initial
        try resident.download(into: &state)
        XCTAssertLessThan(
            freeBoxZ(state, model: model, art: 0),
            1.5,
            "restoring a snapshot taken while X was inactive must not freeze reactivated X"
        )
    }

    /// Review item #3: Runtime activation must throw `SteelConfigurationError.unsupported`
    /// on models with mimic constraints or loop closures across CPU, Serial Metal, and Colored Metal.
    func testRejectsRuntimeActivityWithMimicOrLoopClosure() throws {
        func assertUnsupported(_ block: () throws -> Void, _ message: String) {
            XCTAssertThrowsError(try block(), message) { error in
                guard case SteelConfigurationError.unsupported = error else {
                    XCTFail("expected SteelConfigurationError.unsupported (\(message)), got \(error)")
                    return
                }
            }
        }

        // 1. Model with a mimic constraint (2-link pendulum + standalone free box).
        do {
            let linkBody = SteelBody(
                mass: 1.0,
                inertia: F3(0.05, 0.05, 0.05),
                shape: .box(F3(0.1, 0.1, 0.3)),
                friction: 0.5,
                restitution: 0.0
            )
            let freeBody = SteelBody(
                mass: 1.0,
                inertia: F3(repeating: 0.05),
                shape: .box(F3(0.15, 0.15, 0.15)),
                friction: 0.5,
                restitution: 0.0
            )
            let pendulum = SteelArticulation(
                bodies: [linkBody, linkBody],
                joints: [
                    SteelJoint(
                        type: .revolute, parent: -1, child: 0,
                        parentAnchor: Transform(position: F3(0, 0, 2.0), rotation: identity),
                        childAnchor: Transform(position: F3(0, 0, 0.35), rotation: identity),
                        axis: F3(0, 1, 0)
                    ),
                    SteelJoint(
                        type: .revolute, parent: 0, child: 1,
                        parentAnchor: Transform(position: F3(0, 0, -0.35), rotation: identity),
                        childAnchor: Transform(position: F3(0, 0, 0.35), rotation: identity),
                        axis: F3(0, 1, 0)
                    ),
                ]
            )
            let freeArt = SteelArticulation(bodies: [freeBody], joints: [.init(type: .free, parent: -1, child: 0)])
            var model = SteelModel(articulations: [pendulum, freeArt], worlds: 1, gravity: F3(0, 0, -9.81))
            model.groundEnabled = true
            model.mimicConstraints = [
                SteelMimicConstraint(followerDof: 1, leaderDof: 0, followerCoordinate: 1, leaderCoordinate: 0, offset: 0, scale: 1)
            ]
            var initial = SteelState(model: model)
            setFreeBox(&initial, model: model, art: 1, pos: F3(2.0, 0, 1.0))

            let options = SteelOptions()
            let cpu = SteelCPUSolver(model: model, options: options)
            assertUnsupported({ try cpu.setArticulationActivity([true, false]) }, "CPU mimic setArticulationActivity")
            assertUnsupported({ try cpu.setArticulationActive(1, active: false) }, "CPU mimic setArticulationActive")
            assertUnsupported({ try cpu.setBodyActive(2, active: false) }, "CPU mimic setBodyActive")

            let gpu = try SteelMetalSolver(model: model, options: options)
            assertUnsupported({ try gpu.setArticulationActivity([true, false]) }, "Serial mimic setArticulationActivity")
            assertUnsupported({ try gpu.setArticulationActive(1, active: false) }, "Serial mimic setArticulationActive")
            assertUnsupported({ try gpu.setBodyActive(2, active: false) }, "Serial mimic setBodyActive")

            let input = try ColoredSceneInput(
                name: "mimic-reject-runtime-activity",
                model: model,
                state: initial,
                options: options,
                frameDuration: Double(dt),
                substeps: 1
            )
            let packed = try ColoredScenePacker.pack(input)
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let colored = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false, batchWorlds: 1)
            assertUnsupported({ try colored.setArticulationActivity([true, false]) }, "Colored mimic setArticulationActivity")
            assertUnsupported({ try colored.setArticulationActive(1, active: false) }, "Colored mimic setArticulationActive")
            assertUnsupported({ try colored.setBodyActive(2, active: false) }, "Colored mimic setBodyActive")
        }

        // 2. Model with a loop closure (pinned rope + standalone free box).
        do {
            var scene = PhysicsScene(name: "closure-reject-runtime-activity")
            let b0 = scene.addBody(size: F3(0.4, 0.08, 0.08), density: 300, friction: 0.5, position: F3(-0.2, 0, 2.0))
            let b1 = scene.addBody(size: F3(0.4, 0.08, 0.08), density: 300, friction: 0.5, position: F3(0.2, 0, 2.0))
            scene.addJoint(SceneJoint(bodyA: -1, bodyB: b0, rA: F3(-0.4, 0, 2.0), rB: F3(-0.2, 0, 0)))
            scene.addJoint(SceneJoint(bodyA: b0, bodyB: b1, rA: F3(0.2, 0, 0), rB: F3(-0.2, 0, 0)))
            // Loop closure pinning the far end to the world.
            scene.addJoint(SceneJoint(bodyA: -1, bodyB: b1, rA: F3(0.4, 0, 2.0), rB: F3(0.2, 0, 0)))
            // Also add a standalone free body.
            _ = scene.addBody(size: F3(0.3, 0.3, 0.3), density: 500, friction: 0.5, position: F3(2.0, 0, 1.0))

            let compiled = try SteelSceneCompiler.compile(from: scene)
            let model = compiled.model
            let initial = compiled.initialState
            XCTAssertFalse(model.closureBodyA.isEmpty)
            let freeArtIndex = try XCTUnwrap((0..<model.articulationCount).first { art in
                let j0 = Int(model.articulationJointStart[art])
                let j1 = Int(model.articulationJointStart[art + 1])
                return j1 - j0 == 1 && model.jointType[j0] == SteelJointType.free.rawValue
            })
            let freeBodyIndex = Int(model.jointChild[Int(model.articulationJointStart[freeArtIndex])])
            let mask = Array(repeating: true, count: model.articulationCount)

            let options = SteelOptions()
            let cpu = SteelCPUSolver(model: model, options: options)
            assertUnsupported({ try cpu.setArticulationActivity(mask) }, "CPU closure setArticulationActivity")
            assertUnsupported({ try cpu.setArticulationActive(freeArtIndex, active: false) }, "CPU closure setArticulationActive")
            assertUnsupported({ try cpu.setBodyActive(freeBodyIndex, active: false) }, "CPU closure setBodyActive")

            let gpu = try SteelMetalSolver(model: model, options: options)
            assertUnsupported({ try gpu.setArticulationActivity(mask) }, "Serial closure setArticulationActivity")
            assertUnsupported({ try gpu.setArticulationActive(freeArtIndex, active: false) }, "Serial closure setArticulationActive")
            assertUnsupported({ try gpu.setBodyActive(freeBodyIndex, active: false) }, "Serial closure setBodyActive")

            let input = try ColoredSceneInput(
                name: "closure-reject-runtime-activity",
                model: model,
                state: initial,
                options: options,
                frameDuration: Double(dt),
                substeps: 1
            )
            let packed = try ColoredScenePacker.pack(input)
            let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
            let colored = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false, batchWorlds: 1)
            assertUnsupported({ try colored.setArticulationActivity(mask) }, "Colored closure setArticulationActivity")
            assertUnsupported({ try colored.setArticulationActive(freeArtIndex, active: false) }, "Colored closure setArticulationActive")
            assertUnsupported({ try colored.setBodyActive(freeBodyIndex, active: false) }, "Colored closure setBodyActive")
        }
    }

    /// Regression test for Serial Metal's `SteelMetalRodTree` cable fast path:
    /// a deactivated free box in a cable scene must remain frozen (not fall through the ground),
    /// keep `sleepingArticulationCount` / `bodyAwake` accurate, and fall normally when reactivated.
    /// Also verifies deactivating/reactivating the cable articulation itself and rejecting `setBodyActive` on cable links.
    func testSerialMetalRodTreeCableSceneRuntimeActivation() throws {
        // Build a 3-segment cable articulation (RodTree eligible) + a standalone free box.
        let segLen: Float = 0.25
        let segRadius: Float = 0.03
        let segBody = SteelBody(
            mass: 0.2,
            inertia: F3(1e-3, 1e-3, 1e-3),
            com: .zero,
            shape: .capsule(radius: segRadius, halfLength: segLen * 0.5),
            friction: 0.5,
            restitution: 0.0
        )
        var j0 = SteelJoint(
            type: .cable, parent: -1, child: 0,
            parentAnchor: Transform(position: F3(-1.5, 0, 1.5), rotation: identity),
            childAnchor: Transform(position: F3(-segLen * 0.5, 0, 0), rotation: identity)
        )
        j0.cableInextensible = true
        j0.cableStiffness = [0, 0, 0, 2.0, 2.0, 2.0]
        j0.cableDamping = [0, 0, 0, 0.05, 0.05, 0.05]

        var j1 = SteelJoint(
            type: .cable, parent: 0, child: 1,
            parentAnchor: Transform(position: F3(segLen * 0.5, 0, 0), rotation: identity),
            childAnchor: Transform(position: F3(-segLen * 0.5, 0, 0), rotation: identity)
        )
        j1.cableInextensible = true
        j1.cableStiffness = [0, 0, 0, 2.0, 2.0, 2.0]
        j1.cableDamping = [0, 0, 0, 0.05, 0.05, 0.05]

        var j2 = SteelJoint(
            type: .cable, parent: 1, child: 2,
            parentAnchor: Transform(position: F3(segLen * 0.5, 0, 0), rotation: identity),
            childAnchor: Transform(position: F3(-segLen * 0.5, 0, 0), rotation: identity)
        )
        j2.cableInextensible = true
        j2.cableStiffness = [0, 0, 0, 2.0, 2.0, 2.0]
        j2.cableDamping = [0, 0, 0, 0.05, 0.05, 0.05]

        let cableArt = SteelArticulation(bodies: [segBody, segBody, segBody], joints: [j0, j1, j2])

        let boxHalf = F3(0.25, 0.25, 0.25)
        let boxBody = SteelBody(
            mass: 1.0,
            inertia: F3(repeating: 1.0 / 6.0 * (0.5 * 0.5 + 0.5 * 0.5)),
            shape: .box(boxHalf),
            friction: 0.5,
            restitution: 0.0
        )
        let boxArt = SteelArticulation(bodies: [boxBody], joints: [.init(type: .free, parent: -1, child: 0)])

        var model = SteelModel(articulations: [cableArt, boxArt], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = 0.5

        var options = SteelOptions()
        options.iterations = 12
        options.velocityIterations = 0
        options.sleepEnabled = true
        options.sleepQuietTime = nil
        options.sleepSteps = 10
        options.sleepLinearSpeed = 0.05
        options.sleepAngularSpeed = 0.05

        let solver = try SteelMetalSolver(
            model: model, options: options, articulatedContactResponse: .propagation)
        XCTAssertNotNil(solver.rodTree, "Cable + free box propagation scene must engage SteelMetalRodTree")

        let boxArtIndex = 1
        let boxBodyIndex = Int(model.jointChild[Int(model.articulationJointStart[boxArtIndex])])
        XCTAssertEqual(boxBodyIndex, 3)

        // setBodyActive must reject a cable link (multi-link non-free articulation).
        XCTAssertThrowsError(try solver.setBodyActive(0, active: false)) { error in
            guard case SteelConfigurationError.unsupported = error else {
                XCTFail("expected SteelConfigurationError.unsupported for cable link, got \(error)")
                return
            }
        }

        // Place the free box resting on the ground at z = 0.25.
        var state = SteelState(model: model)
        setFreeBox(&state, model: model, art: boxArtIndex, pos: F3(1.5, 0, 0.25))
        solver.upload(state)

        // Deactivate the free box and step under gravity.
        try solver.setBodyActive(boxBodyIndex, active: false)
        XCTAssertEqual(solver.articulationActive, [true, false])
        XCTAssertEqual(solver.bodyActive, [true, true, true, false])

        try solver.run(steps: 60, dt: dt)
        solver.download(into: &state)

        // 1. Free box must remain frozen at z = 0.25 with zero velocity (must NOT fall through the ground!).
        XCTAssertEqual(freeBoxZ(state, model: model, art: boxArtIndex), 0.25, accuracy: 1e-6)
        XCTAssertEqual(freeBoxVz(state, model: model, art: boxArtIndex), 0.0, accuracy: 1e-6)

        // 2. Inactive free box must NOT be misclassified as asleep by steel_update_sleep.
        let awake = solver.bodyAwake
        XCTAssertTrue(awake[boxBodyIndex], "inactive box must not be marked asleep (artOrigin.w = -1 sentinel)")
        let expectedSleeping = awake[0] ? 0 : 1
        XCTAssertEqual(solver.sleepingArticulationCount, expectedSleeping)

        // 3. Cable articulation should have swung under gravity while the box was inactive.
        let cableQStart = Int(model.jointQStart[Int(model.articulationJointStart[0])])
        let cableRootQuatAfterSwing = SIMD4<Float>(
            state.q[cableQStart], state.q[cableQStart + 1], state.q[cableQStart + 2], state.q[cableQStart + 3]
        )
        XCTAssertGreaterThan(
            simd_length(cableRootQuatAfterSwing - SIMD4<Float>(0, 0, 0, 1)),
            1e-3,
            "active cable must continue simulating while free box is inactive"
        )

        // 4. Reactivate the free box at z = 1.2 and verify it falls and lands on the ground (z ~ 0.25).
        setFreeBox(&state, model: model, art: boxArtIndex, pos: F3(1.5, 0, 1.2))
        solver.upload(state)
        try solver.setBodyActive(boxBodyIndex, active: true)
        XCTAssertEqual(solver.articulationActive, [true, true])

        try solver.run(steps: 100, dt: dt)
        solver.download(into: &state)
        XCTAssertEqual(freeBoxZ(state, model: model, art: boxArtIndex), 0.25, accuracy: 0.03)

        // 5. Deactivate the cable articulation itself, verify its coordinates stay frozen and velocities zeroed.
        let frozenCableQ = Array(state.q[0..<Int(model.jointQStart[Int(model.articulationJointStart[boxArtIndex])])])
        try solver.setArticulationActive(0, active: false)
        try solver.run(steps: 30, dt: dt)
        solver.download(into: &state)
        let afterCableQ = Array(state.q[0..<frozenCableQ.count])
        for i in 0..<frozenCableQ.count {
            XCTAssertEqual(afterCableQ[i], frozenCableQ[i], accuracy: 1e-6)
        }
        let cableDofEnd = Int(model.articulationDofStart[1])
        for d in 0..<cableDofEnd {
            XCTAssertEqual(state.qd[d], 0.0, accuracy: 1e-6)
        }
        XCTAssertTrue(solver.bodyAwake[0], "inactive cable articulation must not be marked asleep")
    }
}

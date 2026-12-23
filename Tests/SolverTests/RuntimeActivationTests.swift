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
        solver.setArticulationActivity([false, true])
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
        solver.setArticulationActive(0, active: true)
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

        solver.setArticulationActivity([false, true])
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
        solver.setArticulationActive(0, active: true)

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

        cpu.setBodyActive(0, active: false)
        gpu.setBodyActive(0, active: false)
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
        solver.setBodyPose(0, position: F3(2.0, 0, 2.0), rotation: identity)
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
        solver.setArticulationActivity(pool.activeMask)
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
            solver.setArticulationActive(slot, active: true)
            try solver.run(steps: 40, dt: dt)
            solver.download(into: &state)
            // The spawned box fell significantly from z = 1.5.
            XCTAssertLessThan(freeBoxZ(state, model: model, art: slot), 1.1)

            // Recycle the slot back to inactive.
            XCTAssertTrue(pool.release(slot: slot))
            solver.setArticulationActive(slot, active: false)
            let zAfterRelease = freeBoxZ(state, model: model, art: slot)
            try solver.run(steps: 10, dt: dt)
            solver.download(into: &state)
            XCTAssertEqual(freeBoxZ(state, model: model, art: slot), zAfterRelease, accuracy: 1e-6)
        }
    }
}

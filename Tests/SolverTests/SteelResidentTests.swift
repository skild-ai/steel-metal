// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
@testable import Solver
import XCTest

/// The resident loop with its built-in narrow phase: contacts, per-world
/// reset, state writes, branching, snapshots and failure policies. Every
/// replay check is bitwise.
final class SteelResidentTests: XCTestCase {
    /// One world: a box sliding on the ground (friction anchors, warm starts)
    /// and a free-base biped with driven legs standing on spheres.
    static func contactModel(worlds: Int) -> SteelModel {
        let box = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.004), shape: .box(F3(0.1, 0.1, 0.05)), friction: 0.6)],
            joints: [
                SteelJoint(
                    type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(1, 0, 0.06), rotation: Quat(real: 1, imag: .zero)))
            ])
        return SteelModel(articulations: [box, SteelChainTests.freeBaseBiped()], worlds: worlds)
    }

    /// Initial state: the box slides along +x.
    static func initialState(_ model: SteelModel) -> SteelState {
        var state = SteelState(model: model)
        let dofsPerWorld = model.dofCount / model.worldCount
        for w in 0..<model.worldCount { state.qd[w * dofsPerWorld] = 1.5 }
        return state
    }

    func makeSolver(
        worlds: Int, options: SteelOptions = SteelOptions(), policy: SteelResidentFailurePolicy = .strict
    ) throws -> SteelResidentSolver {
        let model = Self.contactModel(worlds: worlds)
        return try SteelResidentSolver(
            model: model, initialState: Self.initialState(model), options: options, failurePolicy: policy)
    }

    /// Warm-started contact history (not Newton's default), which a branch must carry over.
    static var warmStarted: SteelOptions {
        var o = SteelOptions()
        o.contactWarmStart = true
        return o
    }

    func rows(_ buffer: MTLBuffer, _ width: Int, _ worlds: Int) -> [[Float]] {
        let values = buffer.contents().assumingMemoryBound(to: Float.self)
        return (0..<worlds).map { w in (0..<width).map { values[w * width + $0] } }
    }

    /// Per step: q and qd of every world.
    func rollout(_ sim: SteelResidentSolver, _ steps: Int) throws -> [[[Float]]] {
        let s = sim.state
        return try (0..<steps).map { _ in
            try sim.run(steps: 1, dt: 1.0 / 240.0)
            return zip(
                rows(s.coordinates, s.coordinatesPerWorld, s.worldCount),
                rows(s.velocities, s.dofsPerWorld, s.worldCount)
            ).map { $0 + $1 }
        }
    }

    func world(_ trajectory: [[[Float]]], _ w: Int) -> [[Float]] { trajectory.map { $0[w] } }

    func testBuiltInContactsHoldBoxAndBipedOnTheGround() throws {
        let sim = try makeSolver(worlds: 2)
        _ = try rollout(sim, 240)
        let s = sim.state
        let q = rows(s.coordinates, s.coordinatesPerWorld, 2)[0]
        XCTAssertTrue(q.allSatisfy(\.isFinite))
        XCTAssertEqual(q[2], 0.05, accuracy: 0.01, "box rests on its half height")
        XCTAssertLessThan(q[0], 1.0 + 1.5 * 1.0, "friction slowed the sliding box")
        XCTAssertGreaterThan(q[0], 1.05)
        // Body poses: body 0 is the box; position and rotation follow q.
        let poses = s.bodyTransforms.contents().assumingMemoryBound(to: Float.self)
        XCTAssertEqual(poses[0], q[0])
        XCTAssertEqual(poses[2], q[2])
        XCTAssertEqual(poses[7], q[6], accuracy: 1e-6)
        XCTAssertGreaterThan(poses[8 * 1 + 2], 0.2, "biped torso stays up")
        XCTAssertEqual(sim.lastRunFailures, [])
    }

    func testBranchGivesIdenticalRolloutsAndTheSourceTrajectory() throws {
        let sim = try makeSolver(worlds: 6, options: Self.warmStarted)
        _ = try rollout(sim, 30)
        // Disturb world 4 so the branch has to overwrite real history.
        try sim.writeState(
            worlds: [4], coordinates: .host(rows(sim.state.coordinates, sim.state.coordinatesPerWorld, 6)[5]),
            velocities: nil)
        try sim.branch(from: 0, to: [1, 2, 4, 0])
        // Negative control: world 5 gets world 0's q and qd but no history.
        let s = sim.state
        try sim.writeState(
            worlds: [5], coordinates: .host(rows(s.coordinates, s.coordinatesPerWorld, 6)[0]),
            velocities: .host(rows(s.velocities, s.dofsPerWorld, 6)[0]))
        let after = try rollout(sim, 60)
        for w in [1, 2, 4] { XCTAssertEqual(world(after, w), world(after, 0), "world \(w)") }
        XCTAssertNotEqual(world(after, 5), world(after, 0), "history matters: state alone does not replay")

        // The source itself follows the trajectory of an unbranched run.
        let reference = try makeSolver(worlds: 6, options: Self.warmStarted)
        _ = try rollout(reference, 30)
        XCTAssertEqual(world(try rollout(reference, 60), 0), world(after, 0))
    }

    func testRestoredSnapshotReplaysBitwise() throws {
        let sim = try makeSolver(worlds: 3)
        _ = try rollout(sim, 25)
        let snapshot = try sim.snapshot()
        let first = try rollout(sim, 50)
        _ = try rollout(sim, 17)  // shift the step counter before restoring
        try sim.restore(snapshot)
        XCTAssertEqual(try rollout(sim, 50), first)
        // One world of a snapshot into others.
        let one = try sim.snapshot(worlds: [2])
        let reference = try rollout(sim, 10)
        try sim.restore(one, worlds: [0, 1, 2])
        _ = reference
        let spread = try rollout(sim, 10)
        XCTAssertEqual(world(spread, 0), world(spread, 2))
        XCTAssertEqual(world(spread, 1), world(spread, 2))
    }

    func testPartialRestoreAfterTimeStepChangeRefreshesOnlyCopiedFactor() throws {
        var options = SteelOptions()
        options.massMatrixInterval = 8
        let sim = try makeSolver(worlds: 2, options: options)
        let reference = try makeSolver(worlds: 2, options: options)
        for solver in [sim, reference] { try solver.run(steps: 5, dt: 1.0 / 120.0) }
        let snapshot = try sim.snapshot(worlds: [0])
        // Shift by one whole interval. The phase still matches, but the cached factor
        // in the snapshot was computed with a different timestep.
        let undisturbed = try rollout(sim, 8)
        try sim.restore(snapshot)
        let actual = try rollout(sim, 1)
        let expected = try rollout(reference, 9)
        XCTAssertEqual(world(actual, 0)[0], world(expected, 0)[0])
        XCTAssertEqual(world(undisturbed + actual, 1), world(expected, 1))
    }

    func testMaskedResetReplaysAndLeavesOthersBitwise() throws {
        let sim = try makeSolver(worlds: 4)
        let reference = try makeSolver(worlds: 4)
        let start = try rollout(sim, 40)
        let undisturbed = try rollout(reference, 80)
        try sim.reset(worldMask: [false, true, false, true, false])
        let after = try rollout(sim, 40)
        for w in [1, 3] { XCTAssertEqual(world(after, w), world(start, w), "reset world \(w) replays") }
        for w in [0, 2] { XCTAssertEqual(world(after, w), Array(world(undisturbed, w)[40...]), "world \(w) untouched") }
    }

    func testResetHistoryKeepsStateAndPerWorldResetTemplates() throws {
        let sim = try makeSolver(worlds: 2)
        _ = try rollout(sim, 30)
        let s = sim.state
        let before = rows(s.coordinates, s.coordinatesPerWorld, 2)
        try sim.resetHistory(worldMask: [true, false])
        XCTAssertEqual(rows(s.coordinates, s.coordinatesPerWorld, 2), before)

        var template = rows(s.resetCoordinates, s.coordinatesPerWorld, 2)[1]
        template[0] = 0.5
        try sim.writeState(.reset, worlds: [1], coordinates: .host(template), velocities: nil)
        try sim.reset(worlds: [0, 1])
        let q = rows(s.coordinates, s.coordinatesPerWorld, 2)
        XCTAssertEqual(q[1], template)
        XCTAssertEqual(q[0][0], 1.0)
        XCTAssertEqual(rows(s.velocities, s.dofsPerWorld, 2)[0][0], 1.5, "template velocity of world 0")
        XCTAssertEqual(rows(s.velocities, s.dofsPerWorld, 2)[1][0], 0, "written template had zero velocity")
    }

    func testRejectedStateWriteChangesNothing() throws {
        let sim = try makeSolver(worlds: 2)
        let s = sim.state
        let before = rows(s.coordinates, s.coordinatesPerWorld, 2)
        var bad = before[1]
        bad[3] = 2  // box quaternion x: not unit
        XCTAssertThrowsError(try sim.writeState(worlds: [1], coordinates: .host(bad), velocities: nil)) {
            XCTAssertTrue(String(describing: $0).contains("quaternion"), "\($0)")
        }
        bad = before[1]
        bad[0] = .nan
        XCTAssertThrowsError(try sim.writeState(worlds: [1], coordinates: .host(bad), velocities: nil))
        XCTAssertThrowsError(
            try sim.writeState(worlds: [1, 1], coordinates: .host(before[1] + before[1]), velocities: nil))
        XCTAssertThrowsError(try sim.writeState(worlds: [2], coordinates: .host(before[1]), velocities: nil))
        XCTAssertEqual(rows(s.coordinates, s.coordinatesPerWorld, 2), before)
        // From a device buffer, at an offset.
        let source = sim.device.makeBuffer(length: (before[0].count + 1) * 4, options: .storageModeShared)!
        var shifted = before[0]
        shifted[0] = 3
        source.contents().advanced(by: 4).copyMemory(from: shifted, byteCount: shifted.count * 4)
        try sim.writeState(worlds: [1], coordinates: .device(source, offset: 4), velocities: nil)
        XCTAssertEqual(rows(s.coordinates, s.coordinatesPerWorld, 2)[1], shifted)
        XCTAssertEqual(rows(s.coordinates, s.coordinatesPerWorld, 2)[0], before[0])
        XCTAssertEqual(
            s.bodyTransforms.contents().assumingMemoryBound(to: Float.self)[8 * s.bodiesPerWorld], 3,
            "poses refreshed")
    }

    func nanControl(_ sim: SteelResidentSolver, world: Int) {
        let s = sim.state
        s.controls.contents().assumingMemoryBound(to: Float.self)[
            2 * s.worldCount * s.dofsPerWorld
                + world * s.dofsPerWorld + 7] = .nan
    }

    func clearControls(_ sim: SteelResidentSolver) {
        memset(sim.state.controls.contents(), 0, sim.state.controls.length)
    }

    func testIsolatedFailureLeavesOtherWorldsBitwise() throws {
        let sim = try makeSolver(worlds: 3, policy: .isolate)
        let reference = try makeSolver(worlds: 3)
        nanControl(sim, world: 1)
        let failing = try rollout(sim, 5)
        let clean = try rollout(reference, 5)
        XCTAssertEqual(sim.failedWorlds, [1])
        XCTAssertEqual(sim.lastRunFailures.map(\.world), [1])
        XCTAssertTrue(sim.lastRunFailures[0].nonFinite)
        for w in [0, 2] { XCTAssertEqual(world(failing, w), world(clean, w)) }
        clearControls(sim)
        try sim.reset(worlds: [1])
        XCTAssertEqual(sim.failedWorlds, [])
        XCTAssertEqual(world(try rollout(sim, 3), 1), world(clean, 1).prefix(3).map { $0 })
    }

    func testAutoResetRestoresFailedWorldsAtTheEndOfTheRun() throws {
        let sim = try makeSolver(worlds: 2, policy: .autoReset)
        nanControl(sim, world: 0)
        try sim.run(steps: 2, dt: 1.0 / 240.0)
        XCTAssertEqual(sim.lastRunFailures.map(\.world), [0])
        XCTAssertEqual(sim.failedWorlds, [])
        let s = sim.state
        XCTAssertEqual(
            rows(s.coordinates, s.coordinatesPerWorld, 2)[0], rows(s.resetCoordinates, s.coordinatesPerWorld, 2)[0])
    }

    func testStrictFailureBlocksUntilTheFailedWorldIsRestored() throws {
        let sim = try makeSolver(worlds: 2)
        nanControl(sim, world: 1)
        XCTAssertThrowsError(try sim.run(steps: 1, dt: 1.0 / 240.0)) {
            guard case SteelMetalRunError.nonFiniteState(let worlds) = $0 else { return XCTFail("\($0)") }
            XCTAssertEqual(worlds, [1])
        }
        clearControls(sim)
        XCTAssertThrowsError(try sim.run(steps: 1, dt: 1.0 / 240.0)) {
            XCTAssertEqual($0 as? SteelResidentError, .failedWorlds([1]))
        }
        try sim.reset(worlds: [1])
        try sim.run(steps: 1, dt: 1.0 / 240.0)
    }

    func testPropagationConfigurationBranchesBitwise() throws {
        let model = Self.contactModel(worlds: 3)
        let configuration = SteelSolverConfiguration(articulatedContactResponse: .propagation)
        let sim = try SteelResidentSolver(
            model: model, initialState: Self.initialState(model),
            options: SteelOptions(), configuration: configuration)
        _ = try rollout(sim, 20)
        try sim.branch(from: 2, to: [0, 1])
        let after = try rollout(sim, 30)
        XCTAssertEqual(world(after, 0), world(after, 2))
        XCTAssertEqual(world(after, 1), world(after, 2))
    }
}

extension SteelResidentTests {
    func testPipelinedRunsMatchBlockingRunsBitwise() throws {
        let blocking = try makeSolver(worlds: 3)
        let pipelined = try makeSolver(worlds: 3)
        pipelined.maxCommandsInFlight = 3
        for _ in 0..<10 { try blocking.run(steps: 2, dt: 1.0 / 240.0) }
        for _ in 0..<10 { try pipelined.run(steps: 2, dt: 1.0 / 240.0, waitUntilCompleted: false) }
        XCTAssertTrue(pipelined.hasPendingWork)
        try pipelined.synchronize()
        XCTAssertFalse(pipelined.hasPendingWork)
        let a = blocking.state, b = pipelined.state
        XCTAssertEqual(rows(a.coordinates, a.coordinatesPerWorld, 3), rows(b.coordinates, b.coordinatesPerWorld, 3))
        XCTAssertEqual(rows(a.velocities, a.dofsPerWorld, 3), rows(b.velocities, b.dofsPerWorld, 3))
    }

    func testPipelinedFailureIsReportedAtSynchronization() throws {
        let sim = try makeSolver(worlds: 2)
        nanControl(sim, world: 0)
        try sim.run(steps: 1, dt: 1.0 / 240.0, waitUntilCompleted: false)
        try sim.run(steps: 1, dt: 1.0 / 240.0, waitUntilCompleted: false)
        XCTAssertThrowsError(try sim.synchronize()) {
            guard case SteelMetalRunError.nonFiniteState(let worlds) = $0 else { return XCTFail("\($0)") }
            XCTAssertEqual(worlds, [0])
        }
        clearControls(sim)
        try sim.reset(worlds: [0])
        try sim.run(steps: 1, dt: 1.0 / 240.0)
    }
}

extension SteelResidentTests {
    func testBodyPosePublisherMatchesTheResidentPoses() throws {
        let model = Self.contactModel(worlds: 2)
        let state = Self.initialState(model)
        let resident = try SteelResidentSolver(model: model, initialState: state)
        let solver = try SteelMetalSolver(model: model)
        try solver.uploadChecked(state)
        let bytes = model.bodyCount * 16
        let positions = solver.device.makeBuffer(length: bytes, options: .storageModeShared)!
        let rotations = solver.device.makeBuffer(length: bytes, options: .storageModeShared)!
        try SteelBodyPosePublisher(solver: solver, positions: positions, rotations: rotations).publish()
        let s = resident.state
        XCTAssertEqual(memcmp(positions.contents(), s.bodyPositions.contents(), bytes), 0)
        XCTAssertEqual(memcmp(rotations.contents(), s.bodyRotations.contents(), bytes), 0)
        // A free root's pose is its coordinates.
        let p = positions.contents().assumingMemoryBound(to: Float.self)
        XCTAssertEqual(p[0], state.q[0])
        XCTAssertEqual(p[2], state.q[2])
    }
}

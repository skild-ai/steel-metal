// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

/// Runtime grasp slots: closures reserved before the solver is built, bound
/// and released between steps. A prescribed robot hand has no body in the
/// reduced-coordinate model, so holding a payload is a weld to a moving world
/// frame; a screwed-on lid is the same weld with a parent body.
final class SteelGraspSlotTests: XCTestCase {
    private func fallingBoxes(count: Int) -> SteelModel {
        SteelModel(
            articulations: (0..<count).map { index in
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.05), mass: 1,
                    at: F3(Float(index) * 0.5, 0, 1))
            }, worlds: 1, gravity: F3(0, 0, -10))
    }

    /// A reserved slot must not constrain its placeholder. Before this was
    /// explicit, every reserved slot welded that body to the world origin.
    func testReservedSlotsHoldNothing() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        var model = fallingBoxes(count: 2)
        let slots = model.reserveGraspSlots(3, placeholder: 0)
        XCTAssertEqual(slots.count, 3)
        var options = SteelOptions()
        options.iterations = 4
        let solver = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        solver.upload(state)
        for slot in slots { XCTAssertFalse(solver.graspIsActive(slot: slot)) }
        try solver.run(steps: 30, dt: 1.0 / 120)
        solver.download(into: &state)
        // Discrete free fall over n steps of dt: g dt² n(n+1)/2.
        let dt = Float(1.0 / 120), steps = Float(30)
        let drop = 1 - state.q[2]
        XCTAssertEqual(drop, 10 * dt * dt * steps * (steps + 1) / 2, accuracy: 1e-3)
        XCTAssertEqual(state.q[0], 0, accuracy: 1e-5)
        XCTAssertEqual(state.q[1], 0, accuracy: 1e-5)
    }

    /// A bound slot holds its body at the commanded world frame against
    /// gravity, follows a moving target, and frees the body when released.
    func testGraspHoldsFollowsAndReleases() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        var model = fallingBoxes(count: 1)
        let slots = model.reserveGraspSlots(1, placeholder: 0)
        var options = SteelOptions()
        options.iterations = 6
        let solver = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        solver.upload(state)

        let target = F3(0, 0, 1)
        solver.setGrasp(
            slot: slots.lowerBound, body: 0, worldAnchor: target,
            restRotation: Quat(real: 1, imag: .zero))
        XCTAssertTrue(solver.graspIsActive(slot: slots.lowerBound))
        for _ in 0..<60 { try solver.run(steps: 1, dt: 1.0 / 240) }
        solver.download(into: &state)
        XCTAssertEqual(
            simd_length(F3(state.q[0], state.q[1], state.q[2]) - target), 0,
            accuracy: 1e-3)

        // A hand that moves and turns carries the payload with it. The hold
        // needs the target's velocity: position error alone is corrected at
        // the closure recovery rate, which lags a fast hand badly.
        let speed = F3(0.48, 0, 0), spin = F3(0, 0, 2.4)
        var moved = target
        var turn = Quat(real: 1, imag: .zero)
        for step in 1...120 {
            moved = target + speed * (Float(step) / 240)
            turn = Quat(angle: spin.z * Float(step) / 240, axis: F3(0, 0, 1))
            solver.updateGrasp(
                slot: slots.lowerBound, worldAnchor: moved,
                restRotation: turn)
            solver.setGraspTargetVelocity(
                slot: slots.lowerBound,
                linear: speed, angular: spin)
            try solver.run(steps: 1, dt: 1.0 / 240)
        }
        solver.download(into: &state)
        // One step of lead remains: the target names the end of the step the
        // solver is about to take. At 0.48 m/s that is 2 mm.
        XCTAssertEqual(
            simd_length(F3(state.q[0], state.q[1], state.q[2]) - moved),
            0.48 / 240, accuracy: 5e-4)
        let held = Quat(vector: SIMD4(state.q[3], state.q[4], state.q[5], state.q[6]))
        XCTAssertEqual(
            abs(simd_dot(held.normalized.vector, turn.normalized.vector)), 1,
            accuracy: 2e-3)
        solver.setGraspTargetVelocity(slot: slots.lowerBound)

        solver.releaseGrasp(slot: slots.lowerBound)
        XCTAssertFalse(solver.graspIsActive(slot: slots.lowerBound))
        let before = state.q[2]
        try solver.run(steps: 30, dt: 1.0 / 120)
        solver.download(into: &state)
        XCTAssertEqual(before - state.q[2], 0.5 * 10 * pow(0.25, 2), accuracy: 0.02)
    }

    /// A coupling between two dynamic bodies carries load both ways: a lid
    /// welded to a jar rests on it instead of falling through it.
    func testCouplingCarriesLoadBothWays() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        var model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.5)),
                SteelSystemTests.freeBox(half: F3(repeating: 0.02), mass: 0.05, at: F3(0, 0, 0.7)),
            ], worlds: 1, gravity: F3(0, 0, -10))
        let slots = model.reserveGraspSlots(2, placeholder: 0)
        var options = SteelOptions()
        options.iterations = 8
        let solver = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        solver.upload(state)
        // Hold the lower body in the air and screw the lid onto its top.
        solver.setGrasp(
            slot: slots.lowerBound, body: 0, worldAnchor: F3(0, 0, 0.5),
            restRotation: Quat(real: 1, imag: .zero))
        solver.setCoupling(
            slot: slots.lowerBound + 1, parent: 0, body: 1,
            parentAnchor: F3(0, 0, 0.2),
            restRotation: Quat(real: 1, imag: .zero))
        for _ in 0..<120 { try solver.run(steps: 1, dt: 1.0 / 240) }
        solver.download(into: &state)
        XCTAssertEqual(state.q[2], 0.5, accuracy: 2e-3)  // jar held
        XCTAssertEqual(state.q[7 + 2], 0.7, accuracy: 3e-3)  // lid carried

        // Unscrew it at one turn per second for three turns: a 6 mm lead
        // lifts it 18 mm, and the turn must not slip a revolution.
        let rate = 2 * Float.pi
        for step in 1...720 {
            let turn = rate * Float(step) / 240
            solver.updateGrasp(
                slot: slots.lowerBound + 1,
                worldAnchor: F3(0, 0, 0.2 + 0.006 * turn / (2 * .pi)),
                restRotation: Quat(angle: turn, axis: F3(0, 0, 1)))
            solver.setGraspTargetVelocity(
                slot: slots.lowerBound + 1,
                linear: F3(0, 0, 0.006 * rate / (2 * .pi)),
                angular: F3(0, 0, rate))
            try solver.run(steps: 1, dt: 1.0 / 240)
        }
        solver.download(into: &state)
        XCTAssertEqual(state.q[7 + 2], 0.718, accuracy: 3e-3)
        let lid = Quat(
            vector: SIMD4(
                state.q[7 + 3], state.q[7 + 4],
                state.q[7 + 5], state.q[7 + 6])
        ).normalized
        XCTAssertEqual(abs(2 * atan2(lid.imag.z, lid.real)), 2 * Float.pi, accuracy: 0.05)
        solver.setGraspTargetVelocity(slot: slots.lowerBound + 1)

        // Released, the lid falls and the held body stays.
        solver.releaseGrasp(slot: slots.lowerBound + 1)
        try solver.run(steps: 30, dt: 1.0 / 120)
        solver.download(into: &state)
        XCTAssertEqual(state.q[2], 0.5, accuracy: 2e-3)
        XCTAssertLessThan(state.q[7 + 2], 0.70)
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Solver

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

    private func shapelessBodies(
        count: Int, closures: [SteelLoopClosure] = []
    ) -> SteelModel {
        let body = SteelBody(
            mass: 1, inertia: F3(0.01, 0.02, 0.03), com: .zero,
            shape: .none, friction: 0, restitution: 0)
        return SteelModel(
            articulations: (0..<count).map { index in
                SteelArticulation(
                    bodies: [body],
                    joints: [
                        SteelJoint(
                            type: .free, parent: -1, child: 0,
                            parentAnchor: Transform(
                                position: F3(Float(index) * 0.5, 0, 1),
                                rotation: Quat(real: 1, imag: .zero)),
                            childAnchor: .identity,
                            axis: F3(0, 0, 1))
                    ])
            },
            worlds: 1, gravity: F3(0, 0, -9.81), closures: closures)
    }

    private func assertClosureTurnRejected(
        _ body: () throws -> Any?,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertThrowsError(try body(), file: file, line: line) { error in
            guard case let SteelConfigurationError.unsupported(message) = error else {
                XCTFail("expected SteelConfigurationError.unsupported, got \(error)", file: file, line: line)
                return
            }
            XCTAssertEqual(
                message, "a body with a loop closure keeps its principal axes",
                file: file, line: line)
        }
    }

    /// A body held by a retargeted grasp slot rejects principal-axis turns and
    /// keeps its pose intact across the rejected edit (#108).
    func testPrincipalTurnOfHeldBodyIsRejectedAndPreservesHold() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        var model = shapelessBodies(count: 2)
        let slot = model.reserveGraspSlots(1, placeholder: 0).lowerBound
        var options = SteelOptions()
        options.iterations = 8
        let solver = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        solver.upload(state)

        let identity = Quat(real: 1, imag: .zero)
        solver.setGrasp(
            slot: slot, body: 1, localAnchor: F3(0.1, 0, 0),
            worldAnchor: F3(0.6, 0, 1), restRotation: identity)
        for _ in 0..<60 { try solver.run(steps: 1, dt: 1.0 / 240) }

        let tiltedTensor = SteelMassPropertiesUpdate(
            inertia: SteelMassPropertiesTests.update(SteelMassPropertiesTests.tilted).inertia)
        assertClosureTurnRejected { try solver.setBodyMassProperties([1], tiltedTensor) }
        XCTAssertTrue(solver.graspIsActive(slot: slot))

        for _ in 0..<120 { try solver.run(steps: 1, dt: 1.0 / 240) }
        solver.download(into: &state)
        let held = Quat(
            vector: SIMD4(state.q[10], state.q[11], state.q[12], state.q[13])
        ).normalized
        XCTAssertEqual(abs(simd_dot(held.vector, identity.vector)), 1, accuracy: 2e-3)
        XCTAssertEqual(
            simd_length(F3(state.q[7], state.q[8], state.q[9]) - F3(0.5, 0, 1)),
            0, accuracy: 2e-3)
    }

    /// Both the parent and the child of an active coupling slot keep their
    /// principal axes, while an unbound placeholder remains free to turn.
    func testPrincipalTurnOfCouplingEndpointsIsRejected() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        var model = shapelessBodies(count: 3)
        let slot = model.reserveGraspSlots(1, placeholder: 0).lowerBound
        let solver = try SteelMetalSolver(model: model, options: SteelOptions())
        solver.upload(SteelState(model: model))

        solver.setCoupling(
            slot: slot, parent: 1, body: 2,
            parentAnchor: F3(0.1, 0, 0), localAnchor: F3(-0.05, 0, 0),
            restRotation: Quat(real: 1, imag: .zero))

        let tiltedTensor = SteelMassPropertiesUpdate(
            inertia: SteelMassPropertiesTests.update(SteelMassPropertiesTests.tilted).inertia)
        assertClosureTurnRejected { try solver.setBodyMassProperties([1], tiltedTensor) }
        assertClosureTurnRejected { try solver.setBodyMassProperties([2], tiltedTensor) }

        let turned = try XCTUnwrap(try solver.setBodyMassProperties([0], tiltedTensor))
        XCTAssertNotEqual(turned.vector, Quat(real: 1, imag: .zero).vector)
    }

    /// Unbound placeholders, released holds, and holds cleared by history reset
    /// allow principal-axis turns; rebinding or a second active slot restores the guard.
    func testUnboundAndReleasedGraspBodiesCanTurn() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        var model = shapelessBodies(count: 2)
        let slots = model.reserveGraspSlots(2, placeholder: 0)
        let slot0 = slots.lowerBound, slot1 = slots.lowerBound + 1
        let solver = try SteelMetalSolver(model: model, options: SteelOptions())
        solver.upload(SteelState(model: model))

        let identity = Quat(real: 1, imag: .zero)
        let tiltedTensor = SteelMassPropertiesUpdate(
            inertia: SteelMassPropertiesTests.update(SteelMassPropertiesTests.tilted).inertia)
        let skewedTensor = SteelMassPropertiesUpdate(
            inertia: SteelMassPropertiesTests.update(SteelMassPropertiesTests.skewed).inertia)

        // Never-bound placeholder 0 can turn.
        let tiltedFrame0 = try XCTUnwrap(try solver.setBodyMassProperties([0], tiltedTensor))
        XCTAssertNotEqual(tiltedFrame0.vector, identity.vector)

        // Actively binding placeholder 0 blocks turning it.
        solver.setGrasp(slot: slot0, body: 0, worldAnchor: F3(0, 0, 1), restRotation: identity)
        assertClosureTurnRejected {
            try solver.setBodyMassProperties([0], skewedTensor, principalRotations: [tiltedFrame0])
        }

        // Releasing the hold allows turning body 0 again to a new orientation.
        solver.releaseGrasp(slot: slot0)
        let skewedFrame0 = try XCTUnwrap(
            try solver.setBodyMassProperties([0], skewedTensor, principalRotations: [tiltedFrame0]))
        XCTAssertNotEqual(skewedFrame0.vector, identity.vector)
        XCTAssertNotEqual(skewedFrame0.vector, tiltedFrame0.vector)

        // A second active slot after a released earlier slot still protects body 1.
        solver.setGrasp(slot: slot1, body: 1, worldAnchor: F3(0.5, 0, 1), restRotation: identity)
        assertClosureTurnRejected { try solver.setBodyMassProperties([1], tiltedTensor) }

        // History reset releases reserved slots so body 1 can turn again.
        solver.resetHistory()
        XCTAssertFalse(solver.graspIsActive(slot: slot1))
        let frame1 = try XCTUnwrap(try solver.setBodyMassProperties([1], tiltedTensor))
        XCTAssertNotEqual(frame1.vector, identity.vector)
    }

    /// Skipping reserved slots in the static model check must not relax an
    /// authored closure (enabled or disabled) that shares the placeholder body.
    func testAuthoredClosureStillProtectsGraspPlaceholder() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let tiltedTensor = SteelMassPropertiesUpdate(
            inertia: SteelMassPropertiesTests.update(SteelMassPropertiesTests.tilted).inertia)
        for enabled in [true, false] {
            let authored = SteelLoopClosure(
                bodyA: -1, bodyB: 0, rA: F3(0, 0, 1), rB: .zero, lockRotation: true, enabled: enabled)
            var model = shapelessBodies(count: 2, closures: [authored])
            let slot = model.reserveGraspSlots(1, placeholder: 0).lowerBound
            let solver = try SteelMetalSolver(model: model, options: SteelOptions())
            solver.upload(SteelState(model: model))

            // Reserved slot is unbound: authored closure still protects body 0 even when disabled.
            assertClosureTurnRejected { try solver.setBodyMassProperties([0], tiltedTensor) }
            // Retargeting the reserved slot away to body 1 protects both 0 and 1.
            solver.setGrasp(
                slot: slot, body: 1, worldAnchor: F3(0.5, 0, 1),
                restRotation: Quat(real: 1, imag: .zero))
            assertClosureTurnRejected { try solver.setBodyMassProperties([0], tiltedTensor) }
            assertClosureTurnRejected { try solver.setBodyMassProperties([1], tiltedTensor) }
        }
    }

    /// Edits that keep a held body's principal axes (mass, COM, diagonal tensor)
    /// remain allowed while the grasp is active.
    func testHeldBodyAcceptsMassAndComEditsWithoutTurning() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        var model = shapelessBodies(count: 2)
        let slot = model.reserveGraspSlots(1, placeholder: 0).lowerBound
        let solver = try SteelMetalSolver(model: model, options: SteelOptions())
        solver.upload(SteelState(model: model))
        solver.setGrasp(
            slot: slot, body: 1, localAnchor: F3(0.05, 0, 0),
            worldAnchor: F3(0.55, 0, 1), restRotation: Quat(real: 1, imag: .zero))

        try solver.setBodyMassProperties([1], SteelMassPropertiesUpdate(mass: 2.5))
        try solver.setBodyMassProperties([1], SteelMassPropertiesUpdate(com: F3(0.05, 0, 0)))
        let diag = SteelMassPropertiesUpdate(
            inertia: SteelMassPropertiesTests.update(SteelMassPropertiesTests.diagonal).inertia)
        let frame = try solver.setBodyMassProperties([1], diag)
        XCTAssertEqual(frame?.vector, Quat(real: 1, imag: .zero).vector)
        XCTAssertEqual(solver.model.bodyMass[1], 2.5)
        XCTAssertEqual(solver.model.bodyCom[1], F3(0.05, 0, 0))
        XCTAssertEqual(solver.model.bodyInertia[1], F3(0.25, 0.25, 0.5))
    }

    /// Models with cable closures pack 16 words per closure record; live grasp
    /// endpoint checks must honor the extended record stride.
    func testGraspAfterCableClosureProtectsLiveEndpoints() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let cable = SteelCableClosure(
            stiffness: [0, 0, 200, 0, 0, 0], damping: Array(repeating: 0, count: 6))
        let cableClosure = SteelLoopClosure(
            bodyA: -1, bodyB: 0, rA: F3(0, 0, 1), rB: .zero, lockRotation: true, cable: cable)
        var model = shapelessBodies(count: 3, closures: [cableClosure])
        let slot = model.reserveGraspSlots(1, placeholder: 0).lowerBound
        XCTAssertEqual(slot, 1)
        let solver = try SteelMetalSolver(model: model, options: SteelOptions())
        XCTAssertEqual(solver.closureRecordWords, 16)
        solver.upload(SteelState(model: model))
        solver.setGrasp(
            slot: slot, body: 2, localAnchor: F3(0.1, 0, 0),
            worldAnchor: F3(1.1, 0, 1), restRotation: Quat(real: 1, imag: .zero))

        let tiltedTensor = SteelMassPropertiesUpdate(
            inertia: SteelMassPropertiesTests.update(SteelMassPropertiesTests.tilted).inertia)
        assertClosureTurnRejected { try solver.setBodyMassProperties([2], tiltedTensor) }
        assertClosureTurnRejected { try solver.setBodyMassProperties([0], tiltedTensor) }
        let turned = try XCTUnwrap(try solver.setBodyMassProperties([1], tiltedTensor))
        XCTAssertNotEqual(turned.vector, Quat(real: 1, imag: .zero).vector)
    }

    /// Rejecting a multi-body batch that includes a held endpoint must leave
    /// model tables, GPU buffers, warm closure loads and subsequent rollout
    /// bit-identical to an untouched solver.
    func testRejectedGraspTurnLeavesBatchAndWarmHistoryUnchanged() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        var model = shapelessBodies(count: 3)
        let slot = model.reserveGraspSlots(1, placeholder: 0).lowerBound
        var options = SteelOptions()
        options.iterations = 8
        options.closureDirectSolve = true
        options.closureWarmStart = true

        let edited = try SteelMetalSolver(model: model, options: options)
        let untouched = try SteelMetalSolver(model: model, options: options)
        let initial = SteelState(model: model)
        edited.upload(initial)
        untouched.upload(initial)

        let identity = Quat(real: 1, imag: .zero)
        for s in [edited, untouched] {
            s.setGrasp(
                slot: slot, body: 1, localAnchor: F3(0.1, 0, 0),
                worldAnchor: F3(0.6, 0, 1), restRotation: identity)
            for _ in 0..<30 { try s.run(steps: 1, dt: 1.0 / 240) }
        }

        func warmClosureLoads(_ s: SteelMetalSolver) -> [Float] {
            let base = s.warmPairCapacity * SteelWarmLayout.rowsPerPair + slot * 6
            let ptr = s.bWarmStore.contents().assumingMemoryBound(to: Float.self)
            return Array(UnsafeBufferPointer(start: ptr + base, count: 6))
        }
        let warmBefore = warmClosureLoads(edited)
        XCTAssertGreaterThan(
            warmBefore.map(abs).max() ?? 0, 0,
            "expected nonzero warm closure loads before rejection")

        // Body 2 is unrestricted, body 1 is actively held: the whole batch must fail atomically.
        assertClosureTurnRejected {
            try edited.setBodyMassProperties(
                [2, 1], SteelMassPropertiesTests.update(SteelMassPropertiesTests.tilted))
        }
        XCTAssertTrue(edited.graspIsActive(slot: slot))
        XCTAssertEqual(warmClosureLoads(edited), warmBefore)
        XCTAssertEqual(warmClosureLoads(edited), warmClosureLoads(untouched))
        XCTAssertEqual(edited.model.bodyMass, untouched.model.bodyMass)
        XCTAssertEqual(edited.model.bodyInertia, untouched.model.bodyInertia)
        XCTAssertEqual(edited.model.bodyCom, untouched.model.bodyCom)
        XCTAssertEqual(edited.model.jointXc, untouched.model.jointXc)
        for name in ["bodyMass", "bodyInertia", "bodyCom", "jointXp", "jointXc", "closures"] {
            let a = edited.bModel[name]!, b = untouched.bModel[name]!
            XCTAssertEqual(
                memcmp(a.contents(), b.contents(), min(a.length, b.length)), 0,
                "\(name) GPU buffer mutated on rejected edit")
        }

        for _ in 0..<60 {
            try edited.run(steps: 1, dt: 1.0 / 240)
            try untouched.run(steps: 1, dt: 1.0 / 240)
        }
        var stateA = SteelState(model: model), stateB = SteelState(model: model)
        edited.download(into: &stateA)
        untouched.download(into: &stateB)
        XCTAssertEqual(stateA.q, stateB.q)
        XCTAssertEqual(stateA.qd, stateB.qd)
    }
}

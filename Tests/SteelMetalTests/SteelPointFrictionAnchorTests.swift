// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

final class SteelPointFrictionAnchorTests: XCTestCase {
    /// Four individual normal witnesses on a plane, with one-coefficient
    /// friction. A small material displacement must recover; clearing history
    /// must remove that recovery, and a supercritical load must still slide.
    private func checkMaterialHistory(metal: Bool) throws {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1))
            ], worlds: 1)
        var options = SteelOptions()
        options.patchWrenchContacts = false
        options.contactRegularization = 0
        options.angularDamping = 0
        options.iterations = 12
        let cpu = SteelCPUSolver(model: model, options: options)
        let gpu =
            metal
            ? try SteelMetalSolver(
                model: model, options: options,
                capacity: SteelCapacity(maxRowsPerWorld: 32)) : nil
        let dt: Float = 1 / 240
        func step(_ state: inout SteelState, reset: Bool = false) throws {
            if let gpu {
                gpu.upload(state, resetSolverHistory: reset)
                try gpu.run(steps: 1, dt: dt)
                gpu.download(into: &state)
            } else {
                if reset { cpu.resetHistory() }
                cpu.step(&state, dt: dt)
            }
        }
        var state = SteelState(model: model)
        // Establish loaded static contact before perturbing its material points.
        for _ in 0..<8 { try step(&state) }
        if let gpu {
            XCTAssertEqual(gpu.debugSnapshot().rowTypes.filter { $0 == 0 }.count, 4)
        } else {
            XCTAssertEqual((0..<cpu.rows[0].count).filter { cpu.rows[0].type[$0] == .contact }.count, 4)
        }
        let captured = state
        state.q[0] += 0.0001
        state.qd = Array(repeating: 0, count: model.dofCount)
        try step(&state)
        XCTAssertLessThan(
            state.q[0] - captured.q[0], 0.000099,
            "material displacement must recover in the position pass")

        state = captured
        state.q[0] += 0.0001
        state.qd = Array(repeating: 0, count: model.dofCount)
        try step(&state, reset: true)
        XCTAssertEqual(
            state.q[0] - captured.q[0], 0.0001, accuracy: 0.000001,
            "reset must remove position-pass material recovery")
        XCTAssertLessThan(abs(state.qd[0]), 0.00001)

        // A material frame also resists torsional creep, within the same
        // witness friction disks; there is no independent twist budget.
        state = captured
        try step(&state, reset: true)
        state.q[3] = 0
        state.q[4] = 0
        state.q[5] = sin(0.0005)
        state.q[6] = cos(0.0005)
        state.qd = Array(repeating: 0, count: model.dofCount)
        try step(&state)
        XCTAssertLessThan(
            abs(state.q[5]), 0.000499,
            "retained material orientation must recover in the position pass")

        state.appliedTau[0] = 20
        state.qd = Array(repeating: 0, count: model.dofCount)
        try step(&state)
        XCTAssertGreaterThan(state.qd[0], 0.04, "a static anchor cannot exceed the Coulomb force budget")
    }

    func testTiltedPlaneEligibility() {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1))
            ], worlds: 1)
        let cpu = SteelCPUSolver(model: model)
        cpu.updateBodyMotion(SteelState(model: model))
        var points = [SteelCPUSolver.ContactPoint]()
        for (i, xy) in [
            F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0),
            F3(0.1, 0.1, 0), F3(-0.1, 0.1, 0),
        ].enumerated() {
            let gap = 0.002 * xy.x + 0.003 * xy.y
            points.append(
                .init(
                    world: 0, bodyA: 0, bodyB: -1,
                    pointA: xy + F3(0, 0, gap), pointB: xy, normal: F3(0, 0, -1),
                    friction: 0.6, restitution: 0, identity: i))
        }
        _ = cpu.pointFrictionBias(points[...], pairId: 0, dt: 1 / 240)
        XCTAssertTrue(
            cpu.patchFrictionAnchors[0].hasPositionAnchor,
            "a tilted plane remains a plane even when normal gaps differ")
        points[0].pointA.z += 0.01
        _ = cpu.pointFrictionBias(points[...], pairId: 0, dt: 1 / 240)
        XCTAssertFalse(
            cpu.patchFrictionAnchors[0].hasPositionAnchor,
            "a nonplanar set must not acquire a planar material frame")
    }

    func testCPUMaterialHistoryAndRelease() throws { try checkMaterialHistory(metal: false) }

    func testMetalMaterialHistoryAndRelease() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        try checkMaterialHistory(metal: true)
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import SteelCore
@testable import SteelMetal

/// `SteelOptions.newtonSteel` (Newton-compatible integration and contact/limit
/// treatment) and the masked history reset (Newton `reset(state, world_mask)`).
final class SteelNewtonPresetTests: XCTestCase {
    /// Four revolute links with limits and implicit PD drives, started outside
    /// two limits with joint velocities: Newton's `chain_limits_drive` shape.
    static func drivenLimitedChain() -> SteelArticulation {
        let link = SteelBody(mass: 0.4, inertia: F3(1e-3, 2e-3, 2e-3), com: F3(0.1, 0, 0))
        var joints: [SteelJoint] = []
        for k in 0..<4 {
            joints.append(
                SteelJoint(
                    type: .revolute, parent: Int32(k) - 1, child: Int32(k),
                    parentAnchor: Transform(
                        position: k == 0 ? F3(0, 0, 1) : F3(0.2, 0, 0),
                        rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 1, 0), targetKe: 20, targetKd: 0.5,
                    targetPosition: k % 2 == 0 ? 0.3 : -0.3,
                    limitLower: k == 0 ? -0.2 : -0.35, limitUpper: k == 0 ? 0.6 : 0.35))
        }
        return SteelArticulation(bodies: Array(repeating: link, count: 4), joints: joints)
    }

    func testPresetIsNewtonsSchedule() {
        let options = SteelOptions.newtonSteel
        XCTAssertEqual(options.integrator, .semiImplicitEuler)
        XCTAssertEqual(options.massMatrixRelativeLoad, 0)
        XCTAssertEqual(options.impactModel, .steelBias)
        XCTAssertEqual(options.jointLimitActivationGap, 0.05)
        XCTAssertEqual(options.jointLimitActivationSpeedScale, 2)
        XCTAssertEqual(options.beta, 0.2)
        XCTAssertEqual(options.contactRegularization, 0)
        XCTAssertFalse(options.contactWarmStart)
        // The default stays steel-metal's own behaviour.
        let defaults = SteelOptions()
        XCTAssertEqual(defaults.integrator, .kineticFlows)
        XCTAssertEqual(defaults.massMatrixRelativeLoad, 1e-5)
        XCTAssertEqual(defaults.impactModel, .analyticTargets)
        XCTAssertTrue(defaults.contactWarmStart)
    }

    /// Under the preset neither backend runs a nonlinear flow, so the CPU
    /// oracle and Metal integrate a driven, limited chain the same way (D3).
    func testPresetDrivenLimitedChainAgreesAcrossBackends() throws {
        let model = SteelModel(articulations: [Self.drivenLimitedChain()], worlds: 2)
        var initial = SteelState(model: model)
        for w in 0..<2 {
            initial.q[w * 4] = 0.65  // outside the upper limit
            initial.q[w * 4 + 1] = -0.4  // outside the lower limit
            for k in 0..<4 { initial.qd[w * 4 + k] = (k % 2 == 0 ? 1.5 : -2.0) * Float(w + 1) }
        }
        let options = SteelOptions.newtonSteel
        let cpu = SteelCPUSolver(model: model, options: options)
        XCTAssertFalse(cpu.scalarDriftArts.contains(true))
        let gpu = try SteelMetalSolver(model: model, options: options)
        XCTAssertNil(gpu.linkedFlow)
        var expected = initial, actual = initial
        gpu.upload(actual)
        for step in 0..<120 {
            cpu.step(&expected, dt: 1.0 / 240)
            try gpu.run(steps: 1, dt: 1.0 / 240)
            gpu.download(into: &actual)
            for (a, b) in zip(actual.q, expected.q) { XCTAssertEqual(a, b, accuracy: 1e-4, "q step \(step)") }
            for (a, b) in zip(actual.qd, expected.qd) { XCTAssertEqual(a, b, accuracy: 1e-3, "qd step \(step)") }
        }
        // The limits hold: no joint ends far outside its range.
        for w in 0..<2 {
            XCTAssertLessThan(expected.q[w * 4], 0.6 + 0.05)
            XCTAssertGreaterThan(expected.q[w * 4 + 1], -0.35 - 0.05)
        }
    }

    func testMaskRejectsWrongLayout() throws {
        let model = SteelModel(articulations: [Self.drivenLimitedChain()], worlds: 3)
        let cpu = SteelCPUSolver(model: model)
        XCTAssertThrowsError(try cpu.resetHistory(worldMask: [true]))
        XCTAssertNoThrow(try cpu.resetHistory(worldMask: [false, true, false, false]))
        XCTAssertNoThrow(try cpu.resetHistory(worldMask: [false, true, false]))
        let gpu = try SteelMetalSolver(model: model)
        XCTAssertThrowsError(try gpu.resetHistory(worldMask: [true, true]))
    }

    /// Run A: 80 steps. Run B: 40 steps, then world 1 gets its initial state
    /// back and a masked history reset, then 40 steps. World 1 must replay A's
    /// first 40 steps bitwise and the other worlds must equal A bitwise.
    func testMaskedResetReplaysBitwiseOnBothBackends() throws {
        var box = SteelSystemTests.freeBox(half: F3(repeating: 0.05), mass: 0.5, at: F3(0.5, 0, 0.0505))
        box.bodies[0].friction = 0.8
        let model = SteelModel(articulations: [Self.drivenLimitedChain(), box], worlds: 3)
        var initial = SteelState(model: model)
        let dofs = model.dofCount / 3
        for w in 0..<3 {
            initial.qd[w * dofs + 4] = 0.3 + 0.1 * Float(w)  // the box slides, then sticks
            initial.qd[w * dofs] = Float(w)
        }
        let coords = model.coordCount / 3
        func rows(_ restore: Bool, metal: Bool) throws -> [SteelState] {
            var state = initial
            var out = [state]
            let cpu = SteelCPUSolver(model: model)
            let gpu = metal ? try SteelMetalSolver(model: model) : nil
            gpu?.upload(state)
            for k in 1...80 {
                if let gpu {
                    try gpu.run(steps: 1, dt: 1.0 / 240)
                    gpu.download(into: &state)
                } else {
                    cpu.step(&state, dt: 1.0 / 240)
                }
                if restore && k == 40 {
                    for i in 0..<coords { state.q[coords + i] = initial.q[coords + i] }
                    for i in 0..<dofs { state.qd[dofs + i] = initial.qd[dofs + i] }
                    if let gpu {
                        gpu.upload(state)
                        try gpu.resetHistory(worldMask: [false, true, false, false])
                    } else {
                        try cpu.resetHistory(worldMask: [false, true, false, false])
                    }
                }
                out.append(state)
            }
            return out
        }
        for metal in [false, true] {
            let a = try rows(false, metal: metal), b = try rows(true, metal: metal)
            let label = metal ? "Metal" : "CPU"
            for i in 0...40 {
                for c in 0..<coords {
                    XCTAssertEqual(
                        b[40 + i].q[coords + c].bitPattern, a[i].q[coords + c].bitPattern,
                        "\(label) reset world row \(40 + i) coordinate \(c)")
                }
            }
            for k in 0...80 {
                for w in [0, 2] {
                    for c in 0..<coords {
                        XCTAssertEqual(
                            b[k].q[w * coords + c].bitPattern, a[k].q[w * coords + c].bitPattern,
                            "\(label) untouched world \(w) row \(k)")
                    }
                }
            }
        }
    }
}

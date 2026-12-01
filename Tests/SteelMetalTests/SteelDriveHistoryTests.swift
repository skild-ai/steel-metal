// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import SteelCore
@testable import SteelMetal

final class SteelDriveHistoryTests: XCTestCase {
    func testLoadedDriveWarmStartOnCPU() throws {
        try checkHistory(backends: ["cpu"])
    }

    func testLoadedDriveWarmStartOnMetal() throws {
        try checkHistory(backends: ["serial"])
    }

    func testDeviceSubsetResetClearsOnlySelectedDriveHistory() throws {
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 2, inertia: F3(repeating: 0.2))],
            joints: [
                SteelJoint(
                    type: .prismatic, parent: -1, child: 0,
                    targetKe: 1000, targetKd: 50, effortLimit: 20)
            ])
        var model = SteelModel(articulations: [art], worlds: 3, gravity: F3(0, 0, -10))
        model.contactBodyOfShape = [0]
        var options = SteelOptions()
        options.iterations = 1
        options.angularDamping = 0
        let gpu = try SteelMetalSolver(
            model: model, options: options,
            capacity: SteelCapacity(maxRowsPerWorld: 16, maxContactPairsPerWorld: 1),
            contactStorage: .externalOnly)
        var state = SteelState(model: model)
        state.targetPos = [0.02, 0.02, 0.02]
        gpu.upload(state)
        func copy(_ source: MTLBuffer) throws -> MTLBuffer {
            try XCTUnwrap(
                gpu.device.makeBuffer(
                    bytes: source.contents(),
                    length: source.length, options: .storageModeShared))
        }
        let initialQ = try copy(gpu.bQ), initialQd = try copy(gpu.bQd)
        let empty = RigidContactStream(capacity: 1)
        try gpu.run(steps: 1, dt: 0.004, contacts: empty)
        let mask = try XCTUnwrap(gpu.device.makeBuffer(length: 12, options: .storageModeShared))
        let values = mask.contents().assumingMemoryBound(to: UInt32.self)
        values[0] = 0
        values[1] = 1
        values[2] = 0
        let preparation = try SteelDeviceContactPreparation(solver: gpu)
        let ops = try SteelResidentWorldOps(solver: gpu, preparation: preparation, resetQ: initialQ, resetQd: initialQd)
        let queue = try XCTUnwrap(gpu.device.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        ops.encodeClear(
            ops.templates + ops.history, mask: mask, worlds: 3, stamp: gpu.stepCounter,
            consumeMask: true, into: encoder)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        gpu.options.iterations = 0
        try gpu.run(steps: 1, dt: 0.004, contacts: empty)
        gpu.download(into: &state)
        XCTAssertEqual(state.qd[0], 0, accuracy: 1e-7)
        XCTAssertEqual(state.qd[1], -0.04, accuracy: 5e-7)
        XCTAssertEqual(state.qd[2], 0, accuracy: 1e-7)
        XCTAssertEqual(values[1], 0)
    }

    private func checkHistory(backends: [String]) throws {
        // A 2 kg vertical slider at rest requires 20 N. Its PD target is
        // displaced by exactly force/stiffness, so this is a static solution
        // of the implicit drive equation, including at the effort bound.
        for worlds in [1, 33] {
            for backend in backends {
                let art = SteelArticulation(
                    bodies: [SteelBody(mass: 2, inertia: F3(repeating: 0.2))],
                    joints: [
                        SteelJoint(
                            type: .prismatic, parent: -1, child: 0,
                            axis: F3(0, 0, 1), targetKe: 1000, targetKd: 50,
                            effortLimit: 20, limitLower: -1, limitUpper: 1)
                    ])
                let model = SteelModel(
                    articulations: [art], worlds: worlds,
                    gravity: F3(0, 0, -10))
                var options = SteelOptions()
                options.iterations = 1
                options.velocityIterations = 0
                options.omega = 1
                options.angularDamping = 0
                let cpu = SteelCPUSolver(model: model, options: options)
                let gpu =
                    backend == "cpu"
                    ? nil
                    : try SteelMetalSolver(
                        model: model, options: options)
                var state = SteelState(model: model)
                state.targetPos = Array(repeating: 0.02, count: model.dofCount)
                gpu?.upload(state)
                func step(_ dt: Float) throws {
                    if let gpu {
                        try gpu.run(steps: 1, dt: dt)
                        gpu.download(into: &state)
                    } else {
                        try cpu.stepChecked(&state, dt: dt)
                    }
                }
                try step(0.004)
                for v in state.qd { XCTAssertEqual(v, 0, accuracy: 1e-7) }
                // No sweeps: only the warm impulse can balance gravity. Halving
                // dt also requires respecting the new, smaller impulse bound.
                cpu.options.iterations = 0
                gpu?.options.iterations = 0
                for dt: Float in [0.004, 0.002] {
                    try step(dt)
                    for v in state.qd {
                        XCTAssertEqual(
                            v, 0, accuracy: 1e-7,
                            "\(backend), \(worlds) worlds, dt=\(dt)")
                    }
                }
                cpu.resetHistory()
                gpu?.resetHistory()
                try step(0.002)
                // Nonzero accelerations include the solver's 10 ppm mass loading.
                for v in state.qd { XCTAssertEqual(v, -0.02, accuracy: 5e-7) }
                // A changed target must be solved afresh, not treated as an
                // applied force. One scalar sweep reaches the opposite cap.
                state.targetPos = Array(repeating: -1, count: model.dofCount)
                state.qd = Array(repeating: 0, count: model.dofCount)
                gpu?.upload(state)
                cpu.options.iterations = 1
                gpu?.options.iterations = 1
                try step(0.002)
                for v in state.qd { XCTAssertEqual(v, -0.04, accuracy: 5e-7) }
                state.targetPos = Array(repeating: 1, count: model.dofCount)
                state.qd = Array(repeating: 0, count: model.dofCount)
                gpu?.upload(state)
                try step(0.002)
                for v in state.qd { XCTAssertEqual(v, 0, accuracy: 1e-7) }
            }
        }
    }
}

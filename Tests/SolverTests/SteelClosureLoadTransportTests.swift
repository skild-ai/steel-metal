// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
@testable import Solver
import Utils
import XCTest
import simd

final class SteelClosureLoadTransportTests: XCTestCase {
    // Zero sweeps expose the seed itself. Rotate an off-center anchor to
    // change the normalized basis and halve dt between the two probes.
    func testRotatedAnchorKeepsWorldLoadAcrossTimestepChange() throws {
        let body = SteelSystemTests.freeBox(half: F3(repeating: 0.5), mass: 2, at: .zero)
        let pin = SteelLoopClosure(
            bodyA: -1, bodyB: 0, rA: .zero, rB: F3(0.3, -0.2, 0.4), lockRotation: false)
        var model = SteelModel(articulations: [body], worlds: 1, gravity: .zero, closures: [pin])
        model.groundEnabled = false
        var options = SteelOptions()
        options.closureEigenbasis = true
        options.angularDamping = 0  // Compare directly to the undamped r x F response.
        options.closureWarmStart = true
        options.contactWarmStart = true
        options.iterations = 0
        options.velocityIterations = 0
        let force = F3(7, -11, 3)
        let cpu = SteelCPUSolver(model: model, options: options)
        let base = cpu.contactPairWarmCapacity * SteelWarmLayout.rowsPerPair
        for a in 0..<3 { cpu.warmLambda[base + a] = force[a] }
        let gpu = try MTLCreateSystemDefaultDevice().map { _ in
            try SteelMetalSolver(model: model, options: options, configuration: .coloredImmediate)
        }
        let loads = gpu.map {
            $0.bWarmStore.contents().assumingMemoryBound(to: Float.self)
                .advanced(by: $0.warmPairCapacity * SteelWarmLayout.rowsPerPair)
        }
        for a in 0..<3 { loads?[a] = force[a] }

        for dt: Float in [1.0 / 120, 1.0 / 240] {
            var state = SteelState(model: model)
            let rotation = Quat(angle: dt * 200, axis: simd_normalize(F3(-1, 3, 2)))
            for k in 0..<4 { state.q[3 + k] = rotation.vector[k] }
            gpu?.upload(state)
            try cpu.stepChecked(&state, dt: dt)
            let moment = simd_cross(rotation.act(pin.rB), -force)
            for a in 0..<3 {
                XCTAssertEqual(cpu.warmLambda[base + a], force[a], accuracy: 2e-5)
                XCTAssertEqual(state.qd[a], -force[a] * dt / 2, accuracy: 1e-5)
                XCTAssertEqual(state.qd[3 + a], moment[a] * dt * 3, accuracy: 1e-5)
            }
            if let gpu, let loads {
                try gpu.run(steps: 1, dt: dt)
                var result = SteelState(model: model)
                gpu.download(into: &result)
                for a in 0..<3 { XCTAssertEqual(loads[a], force[a], accuracy: 2e-5) }
                for a in state.qd.indices { XCTAssertEqual(result.qd[a], state.qd[a], accuracy: 1e-5) }
            }
        }
    }

    func testMixedDirectPinAndIterativeLoopTransportOnlySupportedLoad() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.1))
        let art = SteelArticulation(
            bodies: [body],
            joints: [
                SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
            ])
        let pin = SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: false)
        let link = SteelLoopClosure(bodyA: 0, bodyB: 1, rA: .zero, rB: .zero, lockRotation: false)
        let model = SteelModel(articulations: [art, art], worlds: 1, gravity: .zero, closures: [pin, link])
        var options = SteelOptions()
        options.closureDirectSolve = true
        options.closureWarmStart = true
        options.closureCompliance = 0
        options.closureComplianceSoft = 0
        options.iterations = 0
        options.velocityIterations = 0
        let dt: Float = 1.0 / 120
        let seed: [Float] = [0, 0, 50, 0, 0, 0, 10, 20, 6, 0, 0, 0]
        func check(_ state: SteelState, _ read: (Int) -> Float) {
            XCTAssertEqual(state.qd[0], 0, accuracy: 1e-5)
            XCTAssertEqual(state.qd[1], -6 * dt, accuracy: 1e-5)
            for a in seed.indices { XCTAssertEqual(read(a), a == 8 ? 6 : 0, accuracy: 1e-5) }
        }
        let cpu = SteelCPUSolver(model: model, options: options)
        let base = cpu.contactPairWarmCapacity * SteelWarmLayout.rowsPerPair
        for a in seed.indices { cpu.warmLambda[base + a] = seed[a] }
        var state = SteelState(model: model)
        try cpu.stepChecked(&state, dt: dt)
        check(state) { cpu.warmLambda[base + $0] }
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let gpu = try SteelMetalSolver(model: model, options: options, configuration: .coloredImmediate)
        gpu.upload(SteelState(model: model))
        let loads = gpu.bWarmStore.contents().assumingMemoryBound(to: Float.self)
            .advanced(by: gpu.warmPairCapacity * SteelWarmLayout.rowsPerPair)
        for a in seed.indices { loads[a] = seed[a] }
        try gpu.run(steps: 1, dt: dt)
        gpu.download(into: &state)
        check(state) { loads[$0] }
    }

    func testTwistFractureClearsUnweldedCableAndDropsInactiveAxes() throws {
        let body = SteelSystemTests.freeBox(half: F3(repeating: 0.5), mass: 2, at: .zero)
        let cable = SteelCableClosure(stiffness: [0, 0, 0, 0, 0, 5], damping: [0, 0, 0, 0, 0, 1])
        let cut = SteelLoopClosure(
            bodyA: -1, bodyB: 0, rA: .zero, rB: .zero,
            lockRotation: false, fracture: 3, cable: cable)
        var model = SteelModel(articulations: [body], worlds: 1, gravity: .zero, closures: [cut])
        model.groundEnabled = false
        var options = SteelOptions()
        options.iterations = 0
        options.velocityIterations = 0
        options.closureWarmStart = true
        let cpu = SteelCPUSolver(model: model, options: options)
        let base = cpu.contactPairWarmCapacity * SteelWarmLayout.rowsPerPair
        let gpu = try MTLCreateSystemDefaultDevice().map { _ in
            try SteelMetalSolver(model: model, options: options)
        }
        let loads = gpu.map {
            $0.bWarmStore.contents().assumingMemoryBound(to: Float.self)
                .advanced(by: $0.warmPairCapacity * SteelWarmLayout.rowsPerPair)
        }
        var state = SteelState(model: model)
        gpu?.upload(state)
        for torque: Float in [2, 4] {
            for a in 0..<6 {
                cpu.warmLambda[base + a] = a == 5 ? torque : 100
                loads?[a] = cpu.warmLambda[base + a]
            }
            try cpu.stepChecked(&state, dt: 1.0 / 120)
            try gpu?.run(steps: 1, dt: 1.0 / 120)
            XCTAssertEqual(cpu.brokenClosureCount, torque > 3 ? 1 : 0)
            if let gpu { XCTAssertEqual(gpu.brokenClosureCount, cpu.brokenClosureCount) }
            for a in 0..<6 {
                let expected: Float = a == 5 && torque <= 3 ? torque : 0
                XCTAssertEqual(cpu.warmLambda[base + a], expected, accuracy: 1e-5)
                if let loads { XCTAssertEqual(loads[a], expected, accuracy: 1e-5) }
            }
        }
    }

    func testSparseRetryDoesNotEraseLoadOrFractureBeforeReplay() throws {
        guard #available(macOS 26.0, iOS 26.0, *), let device = MTLCreateSystemDefaultDevice(),
            MetalSparseContext.isSupported(on: device)
        else { throw XCTSkip("Requires Metal sparse buffers") }
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.1))
        let slider = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
        let art = SteelArticulation(bodies: [body], joints: [slider])
        // 135 rows exceed the initial 128. Each pin carries 10 N and breaks at 15 N.
        let pins = (0..<45).map {
            SteelLoopClosure(
                bodyA: -1, bodyB: Int32($0), rA: .zero, rB: .zero,
                lockRotation: false, fracture: 15, fractureLinear: true)
        }
        let model = SteelModel(
            articulations: Array(repeating: art, count: pins.count),
            worlds: 1, gravity: F3(0, 0, -10), closures: pins)
        var options = SteelOptions()
        options.iterations = 0
        options.velocityIterations = 0
        options.closureWarmStart = true
        let gpu = try SteelMetalSolver(
            model: model, options: options, capacity: SteelCapacity(maxRowsPerWorld: 512, maxContactPairsPerWorld: 4))
        XCTAssertLessThan(gpu.mappedRowCapacity, pins.count * 3)
        var state = SteelState(model: model)
        gpu.upload(state)
        let loads = gpu.bWarmStore.contents().assumingMemoryBound(to: Float.self)
            .advanced(by: gpu.warmPairCapacity * SteelWarmLayout.rowsPerPair)
        for c in pins.indices { loads[c * 6 + 2] = -10 }
        try gpu.run(steps: 1, dt: 1.0 / 120)
        gpu.download(into: &state)
        XCTAssertGreaterThanOrEqual(gpu.mappedRowCapacity, pins.count * 3)
        XCTAssertEqual(gpu.brokenClosureCount, 0)
        XCTAssertLessThan(state.qd.map(abs).max()!, 1e-5)
        // A genuinely excessive load must still break, then lose its seed.
        loads[2] = -25
        try gpu.run(steps: 1, dt: 1.0 / 120)
        XCTAssertEqual(gpu.brokenClosureCount, 1)
        XCTAssertEqual(loads[2], 0)
    }
}

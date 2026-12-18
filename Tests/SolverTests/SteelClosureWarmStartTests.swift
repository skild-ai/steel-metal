// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
@testable import Solver
import XCTest

final class SteelClosureWarmStartTests: XCTestCase {
    func testCableAndPinConvergeWithOneSweepAndResetPerWorld() throws {
        try checkSuspendedPair(cable: true)
    }

    func testRigidLoopConvergesWithOneSweepAndResetsPerWorld() throws {
        try checkSuspendedPair(cable: false)
    }

    func testResidentSnapshotAndBranchPreserveCableHistoryWhenDtChanges() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Requires Metal") }
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.1))
        let joint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
        let art = SteelArticulation(bodies: [body], joints: [joint])
        let cable = SteelCableClosure(stiffness: [0, 0, 30_000, 0, 0, 0], damping: [0, 0, 200, 0, 0, 0])
        let model = SteelModel(
            articulations: [art, art], worlds: 3, gravity: F3(0, 0, -10),
            closures: [
                SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: false),
                SteelLoopClosure(bodyA: 0, bodyB: 1, rA: .zero, rB: .zero, lockRotation: true, cable: cable),
            ])
        var options = SteelOptions()
        options.iterations = 1
        options.velocityIterations = 0
        options.closureWarmStart = true
        let sim = try SteelResidentSolver(model: model, initialState: SteelState(model: model), options: options)
        try sim.run(steps: 24, dt: 1.0 / 120)
        let snapshot = try sim.snapshot(worlds: [0])
        try sim.resetHistory(worldMask: [false, true, true])
        try sim.branch(from: 0, to: [1])
        try sim.run(steps: 1, dt: 1.0 / 240)
        let v = sim.state.velocities.contents().assumingMemoryBound(to: Float.self)
        let expected = [v[0], v[1]]
        XCTAssertEqual([v[2], v[3]], expected)
        XCTAssertNotEqual([v[4], v[5]], expected)
        try sim.restore(snapshot, worlds: [2])
        try sim.run(steps: 1, dt: 1.0 / 240)
        XCTAssertEqual([v[4], v[5]], expected)
    }

    // A world pin holds the first slider. The second hangs from it by
    // either a point constraint or the stretch axis of a cable. Solving
    // the second block disturbs the pin, so a single cold sweep leaves sag.
    private func checkSuspendedPair(cable: Bool) throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.1))
        let slider = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
        let tree = SteelArticulation(bodies: [body], joints: [slider])
        let stiffness: Float = 30_000
        let axial = SteelCableClosure(
            stiffness: [0, 0, stiffness, 0, 0, 0], damping: [0, 0, 200, 0, 0, 0])
        var model = SteelModel(
            articulations: [tree, tree], worlds: 2, gravity: F3(0, 0, -10),
            closures: [
                SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: false),
                SteelLoopClosure(
                    bodyA: 0, bodyB: 1, rA: .zero, rB: .zero, lockRotation: cable,
                    cable: cable ? axial : nil),
            ])
        model.groundEnabled = false
        let dt: Float = 1.0 / 120
        let steps = 48
        var options = SteelOptions()
        options.iterations = 1
        options.velocityIterations = 0
        options.contactWarmStart = false
        options.closureCompliance = 0
        options.closureComplianceSoft = 0

        // A converged cold solve must support both weights at the pin and
        // stretch only the cable, by mg/k.
        var converged = options
        converged.iterations = 20
        let referenceSolver = SteelCPUSolver(model: model, options: converged)
        var reference = SteelState(model: model)
        for _ in 0..<steps { try referenceSolver.stepChecked(&reference, dt: dt) }
        XCTAssertEqual(reference.q[0], 0, accuracy: 1e-6)
        XCTAssertEqual(reference.q[1], cable ? -10 / stiffness : 0, accuracy: 1e-6)

        func checkResetCache(_ read: (Int) -> Float) {
            // The pin supports both kilograms. Rigid and cable rows use
            // opposite relative-velocity conventions for the second body.
            XCTAssertEqual(read(2), -20, accuracy: 0.02)
            XCTAssertEqual(read(6 + 2), cable ? 10 : -10, accuracy: 0.02)
            for i in 12..<24 { XCTAssertEqual(read(i), 0) }
        }

        typealias Trial = (first: SteelState, settled: SteelState, resumed: SteelState)
        func run(_ configuration: SteelSolverConfiguration?, warm: Bool) throws -> Trial {
            var settings = options
            settings.closureWarmStart = warm
            var first = SteelState(model: model), settled = first, resumed = first
            if let configuration {
                let gpu = try SteelMetalSolver(model: model, options: settings, configuration: configuration)
                gpu.upload(first)
                try gpu.run(steps: 1, dt: dt)
                gpu.download(into: &first)
                try gpu.run(steps: steps - 1, dt: dt)
                gpu.download(into: &settled)
                try gpu.resetHistory(worldMask: [false, true])
                if warm {
                    let base = gpu.warmPairCapacity * SteelWarmLayout.rowsPerPair
                    let store = gpu.bWarmStore.contents().assumingMemoryBound(to: Float.self)
                    checkResetCache { store[base + $0] }
                }
                try gpu.run(steps: 1, dt: dt)
                gpu.download(into: &resumed)
            } else {
                let cpu = SteelCPUSolver(model: model, options: settings)
                try cpu.stepChecked(&first, dt: dt)
                settled = first
                for _ in 1..<steps { try cpu.stepChecked(&settled, dt: dt) }
                try cpu.resetHistory(worldMask: [false, true])
                if warm {
                    let base = cpu.contactPairWarmCapacity * SteelWarmLayout.rowsPerPair
                    checkResetCache { cpu.warmLambda[base + $0] }
                }
                resumed = settled
                try cpu.stepChecked(&resumed, dt: dt)
            }
            return (first, settled, resumed)
        }

        var backends: [SteelSolverConfiguration?] = [nil]
        if MTLCreateSystemDefaultDevice() != nil { backends += [.immediate, .coloredImmediate] }
        for backend in backends {
            let cold = try run(backend, warm: false)
            let warm = try run(backend, warm: true)
            XCTAssertEqual(warm.first.q, cold.first.q)
            XCTAssertEqual(warm.first.qd, cold.first.qd)
            XCTAssertGreaterThan(abs(cold.settled.q[0]), 1e-3)
            for i in reference.q.indices {
                XCTAssertEqual(warm.settled.q[i], reference.q[i], accuracy: 2e-6)
                XCTAssertEqual(warm.settled.qd[i], reference.qd[i], accuracy: 1e-4)
            }
            // Only world 1 loses the support force on the next one-sweep solve.
            XCTAssertEqual(warm.resumed.qd[0], 0, accuracy: 1e-4)
            XCTAssertLessThan(warm.resumed.qd[2], -0.02)
        }
    }
}

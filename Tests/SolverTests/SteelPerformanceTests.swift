// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Scene
@testable import Solver

/// Release-only throughput measurements for the contact solver hot paths.
/// Kept in the heavy tier because wall-clock measurements are diagnostic,
/// not per-change unit tests.
final class SteelPerformanceTests: XCTestCase {
    /// Diagnostic budget study, not a license to select a softer default
    /// from throughput alone. Each row reports physical error and failure.
    func testContactConvergenceBudgetStudy() throws {
        try skipUnlessPerformanceReady()
        struct Budget {
            let name: String
            let position: Int
            let velocity: Int
            let gamma: Float
            let beta: Float
        }
        let hw: Float = .pi / 4  // dimensionless substep angular frequency
        let budgets = [
            Budget(name: "baseline", position: 12, velocity: 0, gamma: 0.0125, beta: 0.1),
            Budget(name: "six", position: 6, velocity: 0, gamma: 0.0125, beta: 0.1),
            Budget(name: "six-plus-two", position: 6, velocity: 2, gamma: 0.0125, beta: 0.1),
            Budget(name: "four-plus-two", position: 4, velocity: 2, gamma: 0.0125, beta: 0.1),
            Budget(name: "soft-six-plus-two", position: 6, velocity: 2, gamma: 0.025, beta: 0.1),
            Budget(name: "soft-four-plus-two", position: 4, velocity: 2, gamma: 0.05, beta: 0.1),
            Budget(
                name: "oscillator", position: 4, velocity: 2,
                gamma: 1 / (hw * (2 + hw)), beta: hw / (2 + hw)),
        ]
        for dt: Float in [0.004, 1.0 / 60.0] {
            for payload: Float in [1, 50] {
                var bodies: [SteelArticulation] = []
                for k in 0..<7 {
                    let mass: Float = k == 6 ? payload : 1
                    let x: Float = k % 2 == 0 ? -0.02 : 0.02
                    let position = F3(x, 0, 0.2 + Float(k) * 0.4)
                    bodies.append(
                        SteelSystemTests.freeBox(
                            half: F3(repeating: 0.2), mass: mass,
                            friction: 0.7, at: position))
                }
                let model = SteelModel(articulations: bodies, worlds: 1)
                for budget in budgets {
                    var options = SteelOptions()
                    options.iterations = budget.position
                    options.velocityIterations = budget.velocity
                    options.contactHertz = Float(SteelContactFrequency.hertzFromLegacyRegularization(
                        Double(budget.gamma), dt: Double(dt), beta: Double(budget.beta)))
                    options.beta = budget.beta
                    let solver = SteelCPUSolver(
                        model: model, options: options,
                        capacity: SteelCapacity(maxRowsPerWorld: 128))
                    var state = SteelState(model: model)
                    var failure = "none"
                    let steps = Int((3 / dt).rounded())
                    var completed = 0
                    let start = Date()
                    do {
                        for _ in 0..<steps {
                            try solver.stepChecked(&state, dt: dt)
                            completed += 1
                        }
                    } catch { failure = String(describing: error) }
                    let seconds = Date().timeIntervalSince(start)
                    if budget.name == "baseline" {
                        XCTAssertEqual(failure, "none")
                        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
                        XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
                    }
                    guard failure == "none" else {
                        print(
                            "Steel budget \(budget.name) dt=\(dt) payload=\(payload) completed=\(completed)/\(steps) failure=\(failure)"
                        )
                        continue
                    }
                    solver.updateBodyMotion(state)
                    var penetration: Float = 0
                    for contact in solver.collide(state, dt: dt) {
                        penetration = max(
                            penetration,
                            simd_dot(contact.normal, contact.pointA - contact.pointB))
                    }
                    let poses = solver.worldPoses(state)
                    let lean = poses.map { simd_length(SIMD2($0.position.x, $0.position.y)) }.max() ?? 0
                    let topHeight = poses.last!.position.z
                    let speed = state.qd.map(abs).max() ?? 0
                    print(
                        String(
                            format:
                                "Steel budget %@ dt=%.6f payload=%.0f steps/s=%.0f pen_mm=%.5f speed=%.5f lean=%.5f top_z=%.5f failure=%@",
                            budget.name, dt, payload, Double(completed) / seconds,
                            penetration * 1_000, speed, lean, topHeight, failure))
                }
            }
        }
    }

    func testClosureThroughput() throws {
        try skipUnlessPerformanceReady()
        let bodies = [Float(0), 0.4].map { x in
            SteelSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1,
                at: F3(x, 0, 2))
        }
        let closures = [
            SteelLoopClosure(
                bodyA: -1, bodyB: 0, rA: F3(0, 0, 2),
                rB: .zero, lockRotation: true),
            SteelLoopClosure(
                bodyA: 0, bodyB: 1, rA: F3(0.2, 0, 0),
                rB: F3(-0.2, 0, 0), lockRotation: true),
        ]
        var options = SteelOptions()
        options.iterations = 12
        options.velocityIterations = 2
        options.closureExtraIterations = 1
        for metal in [false, true] {
            let worlds = metal ? 256 : 32
            var model = SteelModel(
                articulations: bodies, worlds: worlds,
                closures: closures)
            model.groundEnabled = false
            var state = SteelState(model: model)
            let steps = metal ? 1_000 : 300
            let elapsed: TimeInterval
            if metal {
                let solver = try SteelMetalSolver(model: model, options: options)
                solver.upload(state)
                try solver.run(steps: 20, dt: 0.004)
                let start = Date()
                try solver.run(steps: steps, dt: 0.004)
                elapsed = Date().timeIntervalSince(start)
                solver.download(into: &state)
            } else {
                let solver = SteelCPUSolver(model: model, options: options)
                for _ in 0..<20 { try solver.stepChecked(&state, dt: 0.004) }
                let start = Date()
                for _ in 0..<steps { try solver.stepChecked(&state, dt: 0.004) }
                elapsed = Date().timeIntervalSince(start)
            }
            var maxDrift: Float = 0
            for w in 0..<worlds {
                for body in 0..<2 {
                    let q = w * 14 + body * 7
                    maxDrift = max(
                        maxDrift,
                        simd_length(
                            F3(state.q[q], state.q[q + 1], state.q[q + 2])
                                - F3(Float(body) * 0.4, 0, 2)))
                }
            }
            let speed = state.qd.map(abs).max() ?? 0
            print(
                String(
                    format: "Steel closure %@ %d worlds %.0f world-steps/s drift=%.7f speed=%.7f",
                    metal ? "Metal" : "CPU", worlds,
                    Double(worlds * steps) / elapsed, maxDrift, speed))
            XCTAssertTrue(state.q.allSatisfy(\.isFinite))
            XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
            XCTAssertLessThan(maxDrift, 0.005)
            XCTAssertLessThan(speed, 0.05)
        }
    }

    /// Opt-in single-step trace for gpudebug. Warmup stays outside the
    /// capture, so replay repeatedly measures identical state and contacts.
    func testMetalMechanismGPUTrace() throws {
        guard let path = ProcessInfo.processInfo.environment["STEEL_GPU_TRACE"] else {
            throw XCTSkip("Set STEEL_GPU_TRACE to an absolute .gputrace path")
        }
        try skipUnlessPerformanceReady()
        XCTAssertTrue(path.hasPrefix("/"), "trace path must be absolute")
        let mechanism = SteelChainTests.freeBaseBiped()
        let model = SteelModel(articulations: [mechanism, mechanism], worlds: 256)
        let solver = try SteelMetalSolver(
            model: model,
            capacity: SteelCapacity(maxRowsPerWorld: 128))
        solver.upload(SteelState(model: model))
        try solver.run(steps: 608, dt: 0.004)
        let manager = MTLCaptureManager.shared()
        guard manager.supportsDestination(.gpuTraceDocument) else {
            throw XCTSkip("Set MTL_CAPTURE_ENABLED=1 before launching the test")
        }
        let descriptor = MTLCaptureDescriptor()
        descriptor.captureObject = solver.queue
        descriptor.destination = .gpuTraceDocument
        descriptor.outputURL = URL(fileURLWithPath: path)
        try manager.startCapture(with: descriptor)
        defer { manager.stopCapture() }
        try solver.run(steps: 1, dt: 0.004)
        var state = SteelState(model: model)
        solver.download(into: &state)
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
    }

    func testMetalMechanismStageProfile() throws {
        try skipUnlessPerformanceReady()
        let mechanism = SteelChainTests.freeBaseBiped()
        let model = SteelModel(articulations: [mechanism, mechanism], worlds: 256)
        let solver = try SteelMetalSolver(
            model: model,
            capacity: SteelCapacity(maxRowsPerWorld: 128))
        solver.upload(SteelState(model: model))
        try solver.run(steps: 608, dt: 0.004)
        var totals = [Double](repeating: 0, count: 10)
        let labels = [
            "dynamics", "contacts", "rows", "response", "warm-start",
            "position", "persistence", "velocity", "integration", "total",
        ]
        for _ in 0..<12 {
            let t: SteelStageTimings
            do {
                t = try solver.runProfiled(dt: 0.004)
            } catch SteelMetalRunError.profilingUnavailable(let reason) {
                throw XCTSkip("Metal timestamps unavailable: \(reason)")
            }
            let values = [
                t.fusedDynamicsMassFactor, t.contactProduction,
                t.contactRowAssembly, t.responseSolve, t.warmStart,
                t.positionPGS, t.warmPersistence, t.velocityPGS,
                t.integration, t.total,
            ]
            for index in totals.indices { totals[index] += values[index] }
        }
        for (label, seconds) in zip(labels, totals) {
            print(String(format: "Steel stage %@ %.2f us/step", label, seconds * 1e6 / 12))
        }
        var state = SteelState(model: model)
        solver.download(into: &state)
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
    }

    func testHeavyLoadGPUThroughput() throws {
        let env = ProcessInfo.processInfo.environment
        guard let output = env["STEEL_CONTACT_LOAD_OUTPUT"] else { throw XCTSkip("opt-in heavy-load GPU measurement") }
        try skipUnlessPerformanceReady()
        let worlds = Int(env["STEEL_CONTACT_LOAD_WORLDS"] ?? "1")!
        var o = SteelOptions()
        o.contactHertz = 0
        o.angularDamping = 0
        o.iterations = Int(env["STEEL_CONTACT_LOAD_ITERATIONS"] ?? "12")!
        o.velocityIterations = 1
        let count = 20, dt: Float = 1 / 240
        var parts = [SteelArticulation]()
        for i in 0..<count {
            let mass: Float = i == count - 1 ? 50 : 1, x: Float = i == count - 1 ? 0.03 : 0
            parts.append(
                SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: mass, at: F3(x, 0, 0.1 + Float(i) * 0.2)))
        }
        let model = SteelModel(articulations: parts, worlds: worlds)
        let gpu = try SteelMetalSolver(model: model, options: o, capacity: SteelCapacity(maxRowsPerWorld: count * 16))
        var state = SteelState(model: model)
        gpu.upload(state)
        var loss: Float = 0, drift: Float = 0, tilt: Float = 0, lateSpeed: Float = 0
        for chunk in 0..<30 {
            try gpu.run(steps: 16, dt: dt)
            gpu.download(into: &state)
            for i in 0..<count * worlds {
                loss = max(loss, model.initialQ[i * 7 + 2] - state.q[i * 7 + 2])
                drift = max(
                    drift,
                    length(
                        SIMD2(state.q[i * 7] - model.initialQ[i * 7], state.q[i * 7 + 1] - model.initialQ[i * 7 + 1])))
                let q = Quat(
                    ix: state.q[i * 7 + 3], iy: state.q[i * 7 + 4], iz: state.q[i * 7 + 5], r: state.q[i * 7 + 6])
                tilt = max(tilt, length(q.act(F3(0, 0, 1)) - F3(0, 0, 1)))
                if chunk >= 15 {
                    lateSpeed = max(lateSpeed, length(F3(state.qd[i * 6], state.qd[i * 6 + 1], state.qd[i * 6 + 2])))
                }
            }
        }
        let steps = 128, start = Date()
        try gpu.run(steps: steps, dt: dt)
        let seconds = Date().timeIntervalSince(start)
        gpu.download(into: &state)
        let finite = state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite)
        let passed = finite && loss < 0.005 && drift < 0.01 && tilt < 0.02 && lateSpeed < 0.02
        let record: [String: Any] = [
            "worlds": worlds, "bodiesPerWorld": count, "iterations": o.iterations,
            "velocityIterations": o.velocityIterations,
            "passed": passed, "heightLoss": loss, "drift": drift, "tilt": tilt, "lateSpeed": lateSpeed,
            "seconds": seconds, "measuredSteps": steps, "worldStepsPerSecond": Double(worlds * steps) / seconds,
        ]
        try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys]).write(
            to: URL(fileURLWithPath: output))
        XCTAssertTrue(finite)
        if env["STEEL_CONTACT_LOAD_STRICT"] == "1" { XCTAssertTrue(passed, "\(record)") }
    }
    func testMetalOneIterationRigidContactThroughput() throws {
        try skipUnlessPerformanceReady()
        let worlds = 1_024
        let free = SteelSystemTests.freeBox(
            half: F3(0.1, 0.1, 0.02), mass: 1, friction: 0.2,
            at: F3(0, 0, 0.02))
        let model = SteelModel(
            articulations: [free], worlds: worlds,
            gravity: F3(4, 4, -9.81))
        var options = SteelOptions()
        options.iterations = 1
        options.velocityIterations = 0
        let solver = try SteelMetalSolver(
            model: model, options: options,
            capacity: SteelCapacity(maxRowsPerWorld: 64))
        var state = SteelState(model: model)
        solver.upload(state)
        try solver.run(steps: 8, dt: 0.004)
        let steps = 6_000
        let start = Date()
        try solver.run(steps: steps, dt: 0.004)
        let seconds = Date().timeIntervalSince(start)
        solver.download(into: &state)
        let throughput = Double(worlds * steps) / seconds
        print(
            String(
                format:
                    "Steel Metal one-iteration %9.0f world-steps/s", throughput))
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        XCTAssertGreaterThan(throughput, 0)
    }

    func testCPUContactThroughputMatrix() throws {
        try skipUnlessPerformanceReady()
        struct Workload {
            let name: String
            let worlds: Int
            let articulations: [SteelArticulation]
            let gravity: F3
            let iterations: Int
            let velocityIterations: Int
        }

        let free = SteelSystemTests.freeBox(
            half: F3(0.1, 0.1, 0.02), mass: 1, friction: 0.2,
            at: F3(0, 0, 0.02))
        let contactStress = (0..<4).map { index in
            SteelSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1,
                at: F3(
                    Float(index % 2) * 0.03,
                    Float(index / 2) * 0.03, 0.095))
        }
        let workloads = [
            Workload(
                name: "sliding-rigid", worlds: 64,
                articulations: [free], gravity: F3(4, 4, -9.81),
                iterations: 1, velocityIterations: 0),
            Workload(
                name: "contact-stress", worlds: 16,
                articulations: contactStress, gravity: F3(0, 0, -9.81),
                iterations: 12, velocityIterations: 0),
        ]

        for workload in workloads {
            let model = SteelModel(
                articulations: workload.articulations,
                worlds: workload.worlds,
                gravity: workload.gravity)
            var options = SteelOptions()
            options.iterations = workload.iterations
            options.velocityIterations = workload.velocityIterations
            let solver = SteelCPUSolver(model: model, options: options)
            var state = SteelState(model: model)
            for _ in 0..<20 { solver.step(&state, dt: 0.004) }
            let steps = 2_000
            let start = Date()
            for _ in 0..<steps { solver.step(&state, dt: 0.004) }
            let seconds = Date().timeIntervalSince(start)
            let throughput = Double(workload.worlds * steps) / seconds
            print(
                String(
                    format:
                        "Steel CPU matrix %-16@ %3d worlds  %9.0f world-steps/s",
                    workload.name as NSString, workload.worlds, throughput))
            XCTAssertTrue(state.q.allSatisfy(\.isFinite), workload.name)
            XCTAssertGreaterThan(throughput, 0, workload.name)
        }
    }
}

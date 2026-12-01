// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import CryptoKit
import simd
import SteelCore
@testable import SteelMetal

final class SteelDynamicsThroughputTests: XCTestCase {
    func testWideArticulationThroughput() throws {
        try skipUnlessPerformanceReady()
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.1))
        let rotation = Quat(real: 1, imag: .zero)
        var joints = [SteelJoint(type: .fixed, parent: -1, child: 0)]
        for branch in 0..<16 {
            for link in 0..<8 {
                let child = Int32(joints.count)
                joints.append(SteelJoint(
                    type: .revolute, parent: link == 0 ? 0 : child - 1, child: child,
                    parentAnchor: Transform(position: F3(0.08, 0.02 * Float(branch), 0.04), rotation: rotation),
                    axis: F3(0, 1, 0), armature: 0.05))
            }
        }
        for _ in 0..<3 { joints.append(SteelJoint(type: .fixed, parent: 0, child: Int32(joints.count))) }
        let art = SteelArticulation(bodies: Array(repeating: body, count: joints.count), joints: joints)
        let worlds = 64, steps = 64, dt: Float = 0.004
        var model = SteelModel(articulations: [art], worlds: worlds, gravity: .zero)
        model.groundEnabled = false
        XCTAssertEqual(joints.count, 132)
        XCTAssertEqual(model.articulationDofCount.first, 128)
        var options = SteelOptions()
        options.integrator = .semiImplicitEuler
        let solver = try SteelMetalSolver(model: model, options: options,
            capacity: SteelCapacity(maxRowsPerWorld: 16, maxContactPairsPerWorld: 1))
        var initial = SteelState(model: model)
        for dof in initial.qd.indices {
            initial.qd[dof] = 0.02 * Float(dof % 11)
            initial.appliedTau[dof] = Float(dof % 5) * 0.01
        }
        var wall: [Double] = [], gpu: [Double] = []
        var expected: SteelState?
        for pass in 0..<6 {
            solver.upload(initial, resetSolverHistory: true)
            let start = Date()
            try solver.run(steps: steps, dt: dt)
            let elapsed = Date().timeIntervalSince(start)
            if pass > 0 {
                wall.append(elapsed)
                gpu.append(solver.lastGPUTime)
            }
            var actual = initial
            solver.download(into: &actual)
            XCTAssertTrue(actual.q.allSatisfy(\.isFinite) && actual.qd.allSatisfy(\.isFinite))
            XCTAssertFalse(solver.rowCapacityUsage.contains(where: \.overflowed))
            if let expected {
                XCTAssertEqual(actual.q, expected.q)
                XCTAssertEqual(actual.qd, expected.qd)
            } else {
                expected = actual
            }
        }
        let actual = try XCTUnwrap(expected)
        var referenceModel = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        referenceModel.groundEnabled = false
        let cpu = SteelCPUSolver(model: referenceModel, options: options)
        var reference = SteelState(model: referenceModel)
        reference.qd = Array(initial.qd.prefix(referenceModel.dofCount))
        reference.appliedTau = Array(initial.appliedTau.prefix(referenceModel.dofCount))
        for _ in 0..<steps { try cpu.stepChecked(&reference, dt: dt) }
        let poseError = zip(actual.q, reference.q).map { abs($0 - $1) }.max() ?? 0
        let speedError = zip(actual.qd, reference.qd).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(poseError, 0.0002)
        XCTAssertLessThan(speedError, 0.0005)
        print("First world CPU agreement: max coordinate error \(poseError), max speed error \(speedError)")
        let wallMedian = wall.sorted()[wall.count / 2], gpuMedian = gpu.sorted()[gpu.count / 2]
        print("132 joints, 128 DOFs, \(worlds) worlds, \(steps) steps, per-step mass refresh, no contacts")
        print("Median wall \(wallMedian) s, GPU \(gpuMedian) s, throughput \(Double(worlds * steps) / wallMedian) world-steps/s")
    }

    /// Sustained production submissions separate dynamics work from frequent
    /// host waits. Both free-body and linked-body dynamics must be measured;
    /// exact complete state hashes gate before/after comparisons.
    func testBatchedDynamicsThroughput() throws {
        try skipUnlessPerformanceReady()
        let interval = Int(ProcessInfo.processInfo.environment["STEEL_DYNAMICS_MASS_INTERVAL"] ?? "1") ?? 1
        XCTAssertTrue((1...8).contains(interval))
        let free = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.02))],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        var biped = SteelChainTests.freeBaseBiped()
        for body in biped.bodies.indices { biped.bodies[body].shape = .none }
        var rows: [[String: Any]] = []
        for (name, art) in [("free6", free), ("biped12", biped)] {
            for worlds in [1024, 4096] {
                try autoreleasepool {
                    var model = SteelModel(articulations: [art], worlds: worlds, gravity: .zero)
                    model.groundEnabled = false
                    var options = SteelOptions()
                    options.angularDamping = 0
                    options.massMatrixInterval = interval
                    let gpu = try SteelMetalSolver(
                        model: model, options: options,
                        capacity: SteelCapacity(maxRowsPerWorld: 16, maxContactPairsPerWorld: 1))
                    XCTAssertEqual(gpu.rowBlockDofs, name == "free6" ? 8 : 16)
                    var initial = SteelState(model: model)
                    let stride = model.dofCount / worlds
                    for world in 0..<worlds {
                        initial.qd[world * stride] = 1
                        initial.qd[world * stride + 3] = 2
                    }
                    for dof in initial.qd.indices where model.targetKe[dof] > 0 {
                        initial.targetPos[dof] = 0.3
                    }
                    func digest(_ state: SteelState) -> String {
                        (state.q + state.qd).withUnsafeBytes { bytes in
                            SHA256.hash(data: Data(bytes)).map { String(format: "%02x", $0) }.joined()
                        }
                    }
                    let steps = 200
                    var wall: [Double] = [], device: [Double] = []
                    for pass in 0..<9 {
                        gpu.upload(initial, resetSolverHistory: true)
                        let start = Date()
                        try gpu.run(steps: steps, dt: 0.004)
                        if pass >= 2 {
                            wall.append(Date().timeIntervalSince(start))
                            device.append(gpu.lastGPUTime)
                        }
                    }
                    var final = initial
                    gpu.download(into: &final)
                    XCTAssertTrue(final.q.allSatisfy(\.isFinite) && final.qd.allSatisfy(\.isFinite))
                    XCTAssertFalse(gpu.rowCapacityUsage.contains(where: \.overflowed))
                    // Every replica starts identically and remains independent.
                    let qStride = model.coordCount / worlds
                    for world in 1..<worlds {
                        XCTAssertEqual(
                            Array(final.q[(world * qStride)..<((world + 1) * qStride)]), Array(final.q.prefix(qStride)))
                        XCTAssertEqual(
                            Array(final.qd[(world * stride)..<((world + 1) * stride)]), Array(final.qd.prefix(stride)))
                    }
                    let medianWall = wall.sorted()[wall.count / 2]
                    let medianGPU = device.sorted()[device.count / 2]
                    rows.append([
                        "model": name, "worlds": worlds, "steps": steps, "massMatrixInterval": interval,
                        "wallSeconds": wall, "gpuSeconds": device,
                        "medianWallSeconds": medianWall, "medianGPUSeconds": medianGPU,
                        "worldStepsPerSecond": Double(worlds * steps) / medianWall,
                        "initialPositionVelocitySHA256": digest(initial),
                        "finalPositionVelocitySHA256": digest(final),
                    ])
                    print(
                        "batched dynamics \(name) \(worlds): \(Double(worlds*steps)/medianWall) world-steps/s, GPU \(medianGPU) s"
                    )
                }
            }
        }
        if let path = ProcessInfo.processInfo.environment["STEEL_DYNAMICS_COST_OUTPUT"] {
            try JSONSerialization.data(withJSONObject: rows, options: [.prettyPrinted, .sortedKeys])
                .write(to: URL(fileURLWithPath: path))
        }
    }
}

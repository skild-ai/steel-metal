import XCTest
import Metal
import CryptoKit
import simd
import SteelCore
@testable import SteelMetal

final class SteelDynamicsThroughputTests: XCTestCase {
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

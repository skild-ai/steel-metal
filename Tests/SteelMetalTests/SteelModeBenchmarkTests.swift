import XCTest
import Foundation
import SteelCore
@testable import SteelMetal

/// Opt-in latency/throughput measurement of every solve-mode combination.
///
///     STEEL_MODE_BENCH=1 swift test -c release --filter SteelModeBenchmarkTests
///
/// Optional: STEEL_MODE_BENCH_WORLDS=1,64,1024,4096 (batch sizes),
/// STEEL_MODE_BENCH_OUTPUT=/path/result.json. Remove MTL_DEBUG_LAYER and
/// MTL_SHADER_VALIDATION for native timing; other GPU work on the machine
/// skews the numbers, so compare rows of one run.
///
/// Scene, per world: a two-footed slider walker (two contact-bearing links
/// sharing a joint), a two-link revolute arm resting its tip on the ground and
/// a free box, all on the ground plane (about 13 contacts, 40-50 rows).
final class SteelModeBenchmarkTests: XCTestCase {
    struct Row: Codable {
        let mode: String
        let worlds: Int
        /// Wall time of one `run(steps: 1)` (encode, commit, wait), median.
        let stepLatencyMs: Double
        /// Device time of one step inside a batched `run(steps: n)`.
        let gpuStepMs: Double
        /// worlds * steps / wall time of a batched `run(steps: n)`.
        let worldStepsPerSecond: Double
    }

    func testModeLatencyAndThroughput() throws {
        let environment = ProcessInfo.processInfo.environment
        try XCTSkipUnless(environment["STEEL_MODE_BENCH"] == "1",
                          "opt-in benchmark: STEEL_MODE_BENCH=1")
        let worldCounts = (environment["STEEL_MODE_BENCH_WORLDS"] ?? "1,64,1024,4096")
            .split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        var box = SteelSystemTests.freeBox(half: F3(repeating: 0.08), mass: 1, at: F3(-0.6, 0, 0.08))
        box.bodies[0].friction = 0.6
        var arm = SteelModeParityTests.swingingArm()
        arm.joints[0].parentAnchor = Transform(position: F3(0.6, 0, 0.3),
                                               rotation: SteelModeParityTests.identity)
        let articulations = [SteelModeParityTests.sliderWalker(), arm, box]
        var options = SteelOptions()
        options.patchWrenchContacts = false
        let capacity = SteelCapacity(maxRowsPerWorld: 96)
        let modes: [(String, (SteelModel) throws -> SteelMetalSolver)] = [
            ("serial+immediate", { try SteelMetalSolver(model: $0, options: options,
                                                       configuration: .throughput, capacity: capacity) }),
            ("serial+propagation", { try SteelMetalSolver(model: $0, options: options,
                                                         configuration: .serialPropagation, capacity: capacity) }),
            ("colored+propagation", { try SteelMetalSolver(model: $0, options: options,
                                                          configuration: .latency, capacity: capacity) }),
            ("legacy colored+immediate", { try SteelMetalSolver(model: $0, options: options, capacity: capacity,
                                                               solveMode: .colored) }),
        ]
        let dt: Float = 1.0 / 240
        var results: [Row] = []
        for worlds in worldCounts {
            let model = SteelModel(articulations: articulations, worlds: worlds)
            var initial = SteelState(model: model)
            let dofs = model.dofCount / worlds
            for w in 0..<worlds { initial.qd[w * dofs + 3] = 1.2 } // arm swings onto the ground
            for (name, make) in modes {
                let solver = try make(model)
                solver.upload(initial)
                try solver.run(steps: 120, dt: dt)  // settle: contacts established
                var latencies: [Double] = []
                for _ in 0..<(worlds <= 64 ? 60 : 15) {
                    let start = DispatchTime.now().uptimeNanoseconds
                    try solver.run(steps: 1, dt: dt)
                    latencies.append(Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-6)
                }
                latencies.sort()
                let batch = worlds <= 64 ? 240 : 60
                var best = Double.infinity
                var gpu = Double.infinity
                for _ in 0..<3 {
                    let start = DispatchTime.now().uptimeNanoseconds
                    try solver.run(steps: batch, dt: dt)
                    best = min(best, Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-9)
                    gpu = min(gpu, solver.lastGPUTime)
                }
                var final = initial
                solver.download(into: &final)
                XCTAssertTrue(final.q.allSatisfy(\.isFinite), "\(name) worlds=\(worlds)")
                let row = Row(mode: name, worlds: worlds,
                              stepLatencyMs: latencies[latencies.count / 2],
                              gpuStepMs: gpu / Double(batch) * 1e3,
                              worldStepsPerSecond: Double(worlds * batch) / best)
                results.append(row)
                print(String(format: "Steel mode bench %-26@ worlds %5d  step latency %7.3f ms  "
                             + "GPU/step %7.3f ms  %12.0f world-steps/s",
                             row.mode as NSString, row.worlds, row.stepLatencyMs, row.gpuStepMs,
                             row.worldStepsPerSecond))
            }
        }
        if let path = environment["STEEL_MODE_BENCH_OUTPUT"] {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try encoder.encode(results).write(to: URL(fileURLWithPath: path))
        }
    }
}

import Foundation
import SteelCore
import XCTest
@testable import SteelMetal

final class SteelNesterovTimingTests: XCTestCase {
    func testBenchmark() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let requested = environment["STEEL_BENCH_NESTEROV"] else { throw XCTSkip("opt-in timing") }
        let timedSweeps = environment["STEEL_BENCH_SWEEPS"].flatMap(Int.init) ?? 12
        let step: Float = 1 / 240
        let worlds = 1024, count = 8
        let axes = [F3(1, 0, 0), F3(0, 1, 0), F3(0, 0, 1)]
        let joints = (0..<count).map { j in
            SteelJoint(type: .prismatic, parent: Int32(j - 1), child: Int32(j), axis: axes[j % 3], armature: 0)
        }
        let bodies = Array(repeating: SteelBody(mass: 1, inertia: F3(repeating: 1)), count: count)
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: bodies, joints: joints)], worlds: worlds, gravity: .zero)
        model.groundEnabled = false
        for w in 0..<worlds {
            for i in 1..<count {
                let d = w * count + i
                model.mimicConstraints.append(
                    SteelMimicConstraint(followerDof: d, leaderDof: d - 1, followerCoordinate: d,
                                         leaderCoordinate: d - 1, offset: 0, scale: 1))
            }
        }
        var options = SteelOptions.newtonSteel
        options.iterations = timedSweeps
        options.nesterovMomentum = requested == "1"
        options.frictionEnabled = false
        let solver = try SteelMetalSolver(model: model, options: options, capacity: SteelCapacity(maxRowsPerWorld: 32))
        var initial = SteelState(model: model)
        for d in initial.qd.indices {
            initial.qd[d] = d % 2 == 0 ? 1 : -1
            initial.appliedTau[d] = d % 2 == 0 ? 2 : -2
        }
        solver.upload(initial)
        var residual = [(Int, Float)]()
        for sweeps in 1...16 {
            solver.options.iterations = sweeps
            solver.upload(initial)
            try solver.run(steps: 1, dt: step)
            var state = initial
            solver.download(into: &state)
            var error: Float = 0
            for world in 0..<worlds {
                for j in 1..<count {
                    let i = world * count + j
                    error = max(error, abs(state.qd[i] - state.qd[i - 1]))
                }
            }
            residual.append((sweeps, error))
        }
        solver.options.iterations = timedSweeps
        solver.upload(initial)
        try solver.run(steps: 30, dt: step)
        var wall: [Double] = []
        for _ in 0..<5 {
            let t = DispatchTime.now().uptimeNanoseconds
            try solver.run(steps: 80, dt: step)
            wall.append(Double(DispatchTime.now().uptimeNanoseconds - t) / 80e6)
        }
        var stages: [Double] = []
        for _ in 0..<12 { stages.append(1000 * (try solver.runProfiled(dt: step)).positionPGS) }
        var final = initial
        solver.download(into: &final)
        XCTAssertTrue(final.q.allSatisfy(\.isFinite))
        XCTAssertTrue(final.qd.allSatisfy(\.isFinite))
        XCTAssertTrue(solver.rowCapacityUsage.allSatisfy { $0.demanded == count - 1 && !$0.overflowed })
        let residuals = residual.map { "\($0.0):\($0.1)" }.joined(separator: ",")
        print("LAYOUT=\(solver.worldLayout) WORLDS=\(worlds) ROWS=\(count - 1) SWEEPS=\(timedSweeps)")
        print("RESIDUALS=\(residuals)")
        print("E2E_MS=\(wall.sorted()[wall.count / 2])")
        print("POSITION_MS=\(stages.sorted()[stages.count / 2])")
    }
}

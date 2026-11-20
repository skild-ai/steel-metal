import Foundation
import Metal
import SteelCore
import SteelNewtonScene
import SteelMetal
import SteelScene
import SteelSceneIO
import XCTest

/// Free-running replay of every Newton golden (Conformance/golden) on the CPU oracle and on Metal
/// (serial mode): start from row 0, step with the recorded dt and iterations, apply the golden's
/// events, compare joint_q, joint_qd, body_q, body_qd with `trajectory.bin` over the scene's
/// `horizon` against its `accumulated` tolerances (Conformance/tolerances.json).
///
/// A known solver difference is recorded with `XCTExpectFailure` and its diagnosis
/// (Documentation/Conformance.md): the test keeps running and fails loudly as soon as the solver
/// matches Newton.
final class GoldenReplayTests: XCTestCase {
    func run(_ name: String, _ backend: Backend, expectedFailure: String? = nil) throws {
        let golden = try Golden(name)
        let compiled = try SceneCompiler.compile(golden.scene())
        XCTAssertEqual(compiled.dt, golden.meta.dt, accuracy: 1e-12, "scene fps/substeps disagree with the golden's dt")
        let tolerance = try Tolerance.load(name)
        let reference = golden.trajectory()
        let trajectory = try replay(compiled, steps: golden.meta.steps, events: golden.meta.events, backend: backend)
        trajectory.dumpIfRequested(name, backend)
        let result = compare(
            trajectory, reference, tolerance: tolerance.accumulated, horizon: tolerance.horizon,
            quaternionStarts: compiled.sceneQuaternionStarts, name: name, backend: backend.rawValue)
        print("GOLDEN \(result)")
        if let expectedFailure {
            XCTExpectFailure(expectedFailure, strict: true)
        }
        XCTAssertTrue(result.passed, "\(result)")
    }

    func testBoxDropCPU() throws { try run("box_drop", .cpu) }
    func testBoxDropMetal() throws { try run("box_drop", .metal) }
    func testInclineStickCPU() throws { try run("incline_stick", .cpu) }
    func testInclineStickMetal() throws { try run("incline_stick", .metal) }
    func testInclineSlipCPU() throws { try run("incline_slip", .cpu) }
    func testInclineSlipMetal() throws { try run("incline_slip", .metal) }
    func testChainCPU() throws { try run("chain", .cpu) }
    func testChainMetal() throws { try run("chain", .metal) }
    func testChainLimitsDriveCPU() throws { try run("chain_limits_drive", .cpu) }
    func testChainLimitsDriveMetal() throws { try run("chain_limits_drive", .metal) }
    func testDrivenFourBarCPU() throws { try run("driven_four_bar", .cpu) }
    func testDrivenFourBarMetal() throws { try run("driven_four_bar", .metal) }
    func testDrivenFourBarColored() throws { try runColored("driven_four_bar") }
    func testFloatingBaseCPU() throws { try run("floating_base", .cpu) }
    func testFloatingBaseMetal() throws { try run("floating_base", .metal) }
    func testMultiWorldCPU() throws { try run("multi_world", .cpu) }
    func testMultiWorldMetal() throws { try run("multi_world", .metal) }
    func testResetWorldsCPU() throws { try run("reset_worlds", .cpu) }
    func testResetWorldsMetal() throws { try run("reset_worlds", .metal) }

    // Friction and restitution (Documentation/Friction.md).
    func testBoxSlideCPU() throws { try run("box_slide", .cpu) }
    func testBoxSlideMetal() throws { try run("box_slide", .metal) }
    func testBoxSlidePointCPU() throws { try run("box_slide_point", .cpu) }
    func testBoxSlidePointMetal() throws { try run("box_slide_point", .metal) }
    func testBoxSlideSharedCPU() throws { try run("box_slide_shared", .cpu) }
    func testBoxSlideSharedMetal() throws { try run("box_slide_shared", .metal) }
    func testBoxSpinCPU() throws { try run("box_spin", .cpu) }
    func testBoxSpinMetal() throws { try run("box_spin", .metal) }
    func testInclineCombineCPU() throws { try run("incline_combine", .cpu) }
    func testInclineCombineMetal() throws { try run("incline_combine", .metal) }
    func testBounceCPU() throws { try run("bounce", .cpu) }
    func testBounceMetal() throws { try run("bounce", .metal) }

    /// Replay the original world and contact producer on the Apple GPU. The pinned Newton CPU
    /// reference uses a serial propagation sweep for the colored solver setting.
    func testFloatingBaseColoredPropagation() throws { try runColored("floating_base_propagation") }

    private func runColored(_ name: String) throws {
        let golden = try Golden(name)
        let tolerance = try Tolerance.load(golden.name)
        let description = try NewtonSceneConversion.description(of: golden.scene(), acceptsColoredSolveMode: true).description
        let compiled = try SceneCompiler.compile(description)
        let packed = try ColoredScenePacker.pack(sceneFolder: golden.folder)
        let solver = try ColoredSolver(scene: packed, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        solver.detectsContactsEverySubstep = true
        var coordinates = [Float](repeating: 0, count: solver.jointCoordinateCount)
        var rates = [Float](repeating: 0, count: solver.jointDofCount)
        var trajectory = Trajectory()
        for step in 0...tolerance.horizon {
            if step > 0 { try solver.advance(frames: 1, substeps: 1, dt: Float(golden.meta.dt)) }
            solver.readJointState(coordinates: &coordinates, rates: &rates)
            trajectory.jointQ.append(coordinates)
            trajectory.jointQd.append(rates)
            let twists = try solver.bodyTwists(world: 0)
            trajectory.bodies.append(twists.enumerated().map { i, twist in
                let pose = solver.bodyFrame(i)
                return SceneBodyState(position: pose.position, rotation: Quat(vector: pose.orientation),
                                      linearVelocity: twist.linear, angularVelocity: twist.angular)
            })
        }
        let result = compare(trajectory, golden.trajectory(), tolerance: tolerance.accumulated, horizon: tolerance.horizon,
                             quaternionStarts: compiled.sceneQuaternionStarts, name: golden.name, backend: "Metal colored")
        print("GOLDEN \(result)")
        XCTAssertTrue(result.passed, "\(result)")
        try solver.checkCapacity()
    }

    func testSerialCompilerRejectsExplicitColoredSolve() throws {
        let golden = try Golden("floating_base_propagation")
        XCTAssertThrowsError(try SceneCompiler.compile(golden.scene())) { error in
            guard let error = error as? SceneCompileError else { return XCTFail("\(error)") }
            XCTAssertEqual(error.issue.feature, .solverOption)
            XCTAssertEqual(error.issue.location, "solver.solve_mode")
        }
    }
}

/// Teacher-forced replay of the contact-free goldens (README "One-step replay"): from golden row k,
/// one step, compared with row k + 1 against the `one_step` tolerances. It localizes a difference to
/// a single step; contact scenes carry friction anchors between steps and are excluded.
final class GoldenOneStepTests: XCTestCase {
    private func run(_ name: String, _ backend: Backend, angularRateLimits: [Metric: Double]) throws {
        let golden = try Golden(name)
        let compiled = try SceneCompiler.compile(golden.scene())
        let tolerance = try Tolerance.load(name)
        let reference = golden.trajectory()
        let trajectory = try oneStepReplay(compiled, golden: reference, steps: golden.meta.steps, backend: backend)
        let result = compare(
            trajectory, reference, tolerance: tolerance.oneStep, horizon: golden.meta.steps,
            quaternionStarts: compiled.sceneQuaternionStarts, name: name + " one-step",
            backend: backend.rawValue)
        print("GOLDEN \(result)")
        // Preserve all unrelated tolerances, and fail if the known FP32 residual grows.
        // Only the tighter Newton agreement assertion belongs inside the expected failure.
        for metric in Metric.allCases {
            let maximum = try XCTUnwrap(result.maxima[metric]?.value)
            let ceiling = try XCTUnwrap(angularRateLimits[metric] ?? tolerance.oneStep[metric])
            XCTAssertLessThanOrEqual(maximum, ceiling, "\(name) \(backend.rawValue) \(metric.rawValue)")
        }
        XCTExpectFailure("One-step angular-rate residual above Newton's strict tolerance. See Documentation/Conformance.md.", strict: true) {
            XCTAssertTrue(result.passed, "\(result)")
        }
    }

    private let passiveRateLimits: [Metric: Double] = [.jointQd: 4e-5, .bodyAngVel: 2.5e-5]
    private let drivenRateLimits: [Metric: Double] = [.jointQd: 7e-5]

    func testChainCPU() throws { try run("chain", .cpu, angularRateLimits: passiveRateLimits) }
    func testChainMetal() throws { try run("chain", .metal, angularRateLimits: passiveRateLimits) }
    func testChainLimitsDriveCPU() throws { try run("chain_limits_drive", .cpu, angularRateLimits: drivenRateLimits) }
    func testChainLimitsDriveMetal() throws { try run("chain_limits_drive", .metal, angularRateLimits: drivenRateLimits) }
}

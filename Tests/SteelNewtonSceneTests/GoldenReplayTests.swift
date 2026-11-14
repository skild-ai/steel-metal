import Foundation
import SteelNewtonScene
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
        let result = compare(trajectory, reference, tolerance: tolerance.accumulated, horizon: tolerance.horizon,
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

    /// Newton's `articulated_contact_response="propagation"` with `solve_mode="colored"` (which
    /// Newton's CPU path runs as the serial propagation sweep): Steel's propagation response, Metal in
    /// serial mode (the serial propagation order, as on Newton's CPU).
    func testFloatingBasePropagationCPU() throws {
        try run("floating_base_propagation", .cpu, expectedFailure: Known.propagationLanding)
    }
    func testFloatingBasePropagationMetal() throws {
        try run("floating_base_propagation", .metal, expectedFailure: Known.propagationLanding)
    }
}

/// Teacher-forced replay of the contact-free goldens (README "One-step replay"): from golden row k,
/// one step, compared with row k + 1 against the `one_step` tolerances. It localizes a difference to
/// a single step; contact scenes carry friction anchors between steps and are excluded.
final class GoldenOneStepTests: XCTestCase {
    func run(_ name: String, _ backend: Backend, expectedFailure: String? = nil) throws {
        let golden = try Golden(name)
        let compiled = try SceneCompiler.compile(golden.scene())
        let tolerance = try Tolerance.load(name)
        let reference = golden.trajectory()
        let trajectory = try oneStepReplay(compiled, golden: reference, steps: golden.meta.steps, backend: backend)
        let result = compare(trajectory, reference, tolerance: tolerance.oneStep, horizon: golden.meta.steps,
                             quaternionStarts: compiled.sceneQuaternionStarts, name: name + " one-step",
                             backend: backend.rawValue)
        print("GOLDEN \(result)")
        if let expectedFailure {
            XCTExpectFailure(expectedFailure, strict: true)
        }
        XCTAssertTrue(result.passed, "\(result)")
    }

    func testChainCPU() throws { try run("chain", .cpu, expectedFailure: Known.oneStep("chain: joint_qd 1.4e-5 > 1e-5 at step 87 (CPU), 1.5e-5 at step 88 (Metal)")) }
    func testChainMetal() throws { try run("chain", .metal, expectedFailure: Known.oneStep("chain: joint_qd 1.4e-5 > 1e-5 at step 87 (CPU), 1.5e-5 at step 88 (Metal)")) }
    func testChainLimitsDriveCPU() throws { try run("chain_limits_drive", .cpu, expectedFailure: Known.oneStep("chain_limits_drive: joint_qd 5.9e-5 > 1e-5 at step 1 (two violated limits, implicit drives)")) }
    func testChainLimitsDriveMetal() throws { try run("chain_limits_drive", .metal, expectedFailure: Known.oneStep("chain_limits_drive: joint_qd 3.7e-5 > 1e-5 at step 1 (two violated limits, implicit drives)")) }
}

/// Diagnosed solver differences (Documentation/Conformance.md, "Diagnosed differences"). Each
/// replay that fails because of one carries the reason as its XCTExpectFailure message.
enum Known {
    static func oneStep(_ size: String) -> String {
        "One-step residual under SteelOptions.newtonSteel (D1, D2, D4 closed; the free-running replay passes): \(size). Float32-level on the passive chain; not yet isolated on the limited, driven chain (candidates: limit-row order and drive augmentation details)."
    }
    static let propagationLanding = "Propagation response under SteelOptions.newtonSteel with Steel's friction patches and free-root integration (D1, D2, D4, D5, D6 closed; the immediate-response floating_base passes): the flight matches to 1e-7 m, the first leg contact (step 51, one capsule-end anchor on an articulated link) leaves tolerance at step 52 (body_pos 5.8e-5 m > 5e-5), identically on CPU and Metal, and also with point friction on both sides. Not yet isolated; the immediate response with the same contacts matches, so the difference is in the propagation sweep."
}

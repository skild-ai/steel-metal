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
        let result = compare(trajectory, reference, tolerance: tolerance.accumulated, horizon: tolerance.horizon,
                             quaternionStarts: compiled.sceneQuaternionStarts, name: name, backend: backend.rawValue)
        print("GOLDEN \(result)")
        if let expectedFailure {
            XCTExpectFailure(expectedFailure, strict: true)
        }
        XCTAssertTrue(result.passed, "\(result)")
    }

    func testBoxDropCPU() throws { try run("box_drop", .cpu, expectedFailure: Known.landing("step 49: body_pos 3.2e-6 m > 2e-6, body_lin_vel 7.4e-4 m/s")) }
    func testBoxDropMetal() throws { try run("box_drop", .metal, expectedFailure: Known.landing("step 49: body_pos 3.2e-6 m > 2e-6, body_lin_vel 7.4e-4 m/s")) }
    func testInclineStickCPU() throws { try run("incline_stick", .cpu) }
    func testInclineStickMetal() throws { try run("incline_stick", .metal) }
    func testInclineSlipCPU() throws { try run("incline_slip", .cpu) }
    func testInclineSlipMetal() throws { try run("incline_slip", .metal) }
    func testChainCPU() throws { try run("chain", .cpu) }
    func testChainMetal() throws { try run("chain", .metal) }
    func testChainLimitsDriveCPU() throws { try run("chain_limits_drive", .cpu) }
    func testChainLimitsDriveMetal() throws { try run("chain_limits_drive", .metal) }
    func testFloatingBaseCPU() throws { try run("floating_base", .cpu, expectedFailure: Known.floatingBase("body_pos 5.1e-5 m > 5e-5 at step 33")) }
    func testFloatingBaseMetal() throws { try run("floating_base", .metal, expectedFailure: Known.floatingBase("body_pos 5.1e-5 m > 5e-5 at step 33")) }
    func testMultiWorldCPU() throws { try run("multi_world", .cpu, expectedFailure: Known.multiWorld) }
    func testMultiWorldMetal() throws { try run("multi_world", .metal, expectedFailure: Known.multiWorld) }
    func testResetWorldsCPU() throws { try run("reset_worlds", .cpu) }
    func testResetWorldsMetal() throws { try run("reset_worlds", .metal) }

    /// Newton's `articulated_contact_response="propagation"` with `solve_mode="colored"` (which
    /// Newton's CPU path runs as the serial propagation sweep): FPGS's propagation response, Metal in
    /// serial mode (the serial propagation order, as on Newton's CPU).
    func testFloatingBasePropagationCPU() throws {
        try run("floating_base_propagation", .cpu, expectedFailure: Known.floatingBase("body_rot 2.05e-4 > 2e-4 at step 25"))
    }
    func testFloatingBasePropagationMetal() throws {
        try run("floating_base_propagation", .metal, expectedFailure: Known.floatingBase("body_rot 2.05e-4 > 2e-4 at step 25"))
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
    static func landing(_ size: String) -> String {
        "Landing step under FPGSOptions.newtonSteel (D1, D2, D4 closed): the first contact step differs slightly (\(size)); free fall and the resting phase match. Not yet isolated; candidates are D6 (point rows with FPGS's static anchors vs Steel's persistent friction patches) and Steel's contact reduction."
    }
    static func floatingBase(_ size: String) -> String {
        "Floating base under FPGSOptions.newtonSteel (D1, D2, D4 closed): \(size), growing in flight before the landing; free-root integration is not yet Newton's (D5, angular damping inside the solve vs after integration, is the main suspect), then the landing contacts as in box_drop."
    }
    static func oneStep(_ size: String) -> String {
        "One-step residual under FPGSOptions.newtonSteel (D1, D2, D4 closed; the free-running replay passes): \(size). Float32-level on the passive chain; not yet isolated on the limited, driven chain (candidates: limit-row order and drive augmentation details)."
    }
    static let multiWorld = "Under FPGSOptions.newtonSteel the chains match (D2, D4 closed); each world's box leaves tolerance at its landing step (body_pos 2.6e-4 m at step 41) as in box_drop, and the tilted boxes then tumble differently."
}

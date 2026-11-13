import Foundation
import SteelCore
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

    func testBoxDropCPU() throws { try run("box_drop", .cpu, expectedFailure: Known.impactVelocity("step 48: 1.89 m/s")) }
    func testBoxDropMetal() throws { try run("box_drop", .metal, expectedFailure: Known.impactVelocity("step 48: 1.89 m/s")) }
    func testInclineStickCPU() throws { try run("incline_stick", .cpu, expectedFailure: Known.impactVelocity("step 4: 0.0098 m/s")) }
    func testInclineStickMetal() throws { try run("incline_stick", .metal, expectedFailure: Known.impactVelocity("step 4: 0.0098 m/s")) }
    func testInclineSlipCPU() throws { try run("incline_slip", .cpu) }
    func testInclineSlipMetal() throws { try run("incline_slip", .metal) }
    func testChainCPU() throws { try run("chain", .cpu, expectedFailure: Known.kineticDrift("joint_qd 1.5e-3 at step 2, 1.05 rad/s at step 240")) }
    func testChainMetal() throws { try run("chain", .metal, expectedFailure: Known.kineticDrift("joint_qd 1.5e-3 at step 2, 1.04 rad/s at step 240")) }
    func testChainLimitsDriveCPU() throws { try run("chain_limits_drive", .cpu, expectedFailure: Known.limitImpact) }
    func testChainLimitsDriveMetal() throws { try run("chain_limits_drive", .metal, expectedFailure: Known.limitImpact + " " + Known.metalLinkedFlow) }
    func testFloatingBaseCPU() throws { try run("floating_base", .cpu, expectedFailure: Known.centroidalFlow) }
    func testFloatingBaseMetal() throws { try run("floating_base", .metal, expectedFailure: Known.centroidalFlow) }
    func testMultiWorldCPU() throws { try run("multi_world", .cpu, expectedFailure: Known.multiWorld) }
    func testMultiWorldMetal() throws { try run("multi_world", .metal, expectedFailure: Known.multiWorld) }
    func testResetWorldsCPU() throws { try run("reset_worlds", .cpu, expectedFailure: Known.resetWorlds) }
    func testResetWorldsMetal() throws { try run("reset_worlds", .metal, expectedFailure: Known.resetWorlds) }

    /// Newton's `articulated_contact_response="propagation"` with `solve_mode="colored"` (which
    /// Newton's CPU path runs as the serial propagation sweep). This branch's FPGS has the immediate
    /// response only, so the compiler rejects the scene; once FPGSOptions exposes the propagation
    /// response and SceneCompiler.applyArticulatedContactResponse maps it, this test replays the
    /// golden like the others (Metal stays in serial mode, matching Newton's CPU order).
    func testFloatingBasePropagation() throws {
        for backend in [Backend.cpu, .metal] {
            do {
                _ = try SceneCompiler.compile(Golden("floating_base_propagation").scene())
            } catch let error as SceneCompileError where error.issue.location == "solver.articulated_contact_response" {
                XCTExpectFailure("FPGS has no articulated_contact_response=\"propagation\" on this branch; the compiler rejects it (\(error.issue.detail))", strict: true)
                XCTFail("floating_base_propagation [\(backend.rawValue)] not compiled: \(error)")
                continue
            }
            try run("floating_base_propagation", backend)
        }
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

    func testChainCPU() throws { try run("chain", .cpu, expectedFailure: Known.kineticDrift("one step from rest: joint_qd 2.2e-5..1.3e-4, up to 0.08 rad/s from fast states")) }
    func testChainMetal() throws { try run("chain", .metal, expectedFailure: Known.kineticDrift("one step from rest: joint_qd 2.2e-5..1.3e-4, up to 0.08 rad/s from fast states")) }
    func testChainLimitsDriveCPU() throws { try run("chain_limits_drive", .cpu, expectedFailure: Known.limitImpact) }
    func testChainLimitsDriveMetal() throws { try run("chain_limits_drive", .metal, expectedFailure: Known.limitImpact + " " + Known.metalLinkedFlow) }
}

/// Diagnosed solver differences (Documentation/Conformance.md, "Diagnosed differences"). Each
/// replay that fails because of one carries the reason as its XCTExpectFailure message.
enum Known {
    static func impactVelocity(_ size: String) -> String {
        "D1 impact model: FPGS solves a landing contact with analytic impact targets (FPGSImpact.swift fpgsImpactTargets, fpgs.metal fpgs_impact_targets) and reports the terminal velocity (about 0) at the landing step; Steel's speculative contact row leaves the closing velocity -phi/dt for that step and stops the body one step later (\(size); positions agree to a few 1e-6 m)."
    }
    static func kineticDrift(_ size: String) -> String {
        "D2 kinetic drift: FPGS integrates passive scalar chains with a nonlinear kinetic drift (CPU FPGSScalarDrift.swift, Metal FPGSLinkedFlow) instead of Steel's semi-implicit Euler; D4 diagonal loading: FPGS factors the mass matrix with a relative 1e-5 diagonal load (FPGSCPUSolver.choleskyInPlace, fpgs.metal:740), 2e-4 relative error per step on this chain (\(size))."
    }
    static let limitImpact = "D1 impact model on joint limits: FPGS emits every finite limit row and applies impact targets to it; Steel emits a speculative limit row inside its speed-aware activation gap. At step 2 joint 1 reaches q 0.348 at 11.5 rad/s: Steel stops at the limit (q 0.35, qd 0.46), FPGS CPU rebounds (q 0.32, qd -14.8); body_pos 4.2e-3 m at step 2."
    static let metalLinkedFlow = "D3 Metal/CPU split: Metal's linked kinetic flow also covers driven and limited chains (FPGSLinkedFlow.eligibility) while the CPU oracle keeps semi-implicit Euler for them (scalarKineticArticulations); Metal differs from CPU and Newton already at step 1 (joint_qd 22 rad/s)."
    static let centroidalFlow = "D2 centroidal flow: FPGS integrates a floating base's translation by centroidal momentum (FPGSCentroidalTranslation.swift), x += v dt + g dt^2/2 in flight, where Steel's semi-implicit Euler gives x += v' dt: body_pos 8.5e-5 m (= g dt^2 / 2) at step 1, growing linearly in flight; D1 impacts at the landing make it 1.4e-2 m by step 86."
    static let multiWorld = "D2 kinetic drift in the chains (joint_q 2.6e-4 at step 10; within tolerance with the drift disabled) and D1 impact model in the boxes (each world's box leaves tolerance at its landing step 41, 50, 60, 69; 3 cm after the tilted boxes tumble)."
    static let resetWorlds = "D2 kinetic drift in the chains (joint_qd 1.3e-2 at step 8); with the drift disabled only D4 diagonal loading remains (joint_q 1.02e-4 > 1e-4 at step 99). The boxes resting on the slab stay within tolerance (1.6e-6 m, 2.7e-4 m/s)."
}

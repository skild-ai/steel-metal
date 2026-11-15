import Foundation
import SteelNewtonScene
import SteelCore
import SteelNewtonScene
import SteelMetal
import SteelScene
import SteelSceneIO
import XCTest

/// Reset correctness by bitwise replay on the Metal side (Conformance/RESET.md, "Verified on CPU"):
/// a golden comparison cannot see a missing history reset (Newton's leak is 1e-6 m, below the
/// trajectory tolerances), so the reset_worlds scene is stepped twice on Metal:
///
/// - run A: 240 steps, no reset;
/// - run B: 120 steps, then worlds 1 and 3 get their initial joint state back, then 120 steps.
///
/// Required, bitwise: B's reset worlds at rows 120 + i equal A's rows i (they replay their first
/// segment), and B's other worlds equal A at every row (no cross-world leak).
final class ResetReplayTests: XCTestCase {
    struct Rows {
        var q: [[Float]] = []
        var qd: [[Float]] = []
    }

    let resetStep = 120
    let steps = 240
    let resetWorlds: Set<Int> = [1, 3]

    /// How the replay restores the selected worlds on the plain Metal solver.
    enum Restore {
        /// Write q/qd of the selected worlds and upload, keeping every world's solver history.
        /// This is the only per-world operation `SteelMetalSolver` offers.
        case stateOnly
        /// Write q/qd and upload with `resetSolverHistory: true`, which clears every world's history.
        case stateAndAllHistory
        /// Write q/qd, upload, and clear the reset worlds' history with `resetHistory(worldMask:)`.
        case stateAndMaskedHistory
    }

    func run(_ compiled: CompiledScene, restore: Restore?) throws -> Rows {
        let solver = try SteelMetalSolver(
            model: compiled.model, options: compiled.options,
            capacity: compiled.capacity)
        var state = compiled.initialState
        solver.upload(state, resetSolverHistory: true)
        let q0 = compiled.newtonJointQ(compiled.initialState)
        let qd0 = compiled.newtonJointQd(compiled.initialState)
        var rows = Rows()
        rows.q.append(compiled.newtonJointQ(state))
        rows.qd.append(compiled.newtonJointQd(state))
        for k in 1...steps {
            try solver.run(steps: 1, dt: Float(compiled.dt))
            solver.download(into: &state)
            if k == resetStep, let restore {
                compiled.write(newtonJointQ: q0, jointQd: qd0, into: &state, worlds: resetWorlds)
                solver.upload(state, resetSolverHistory: restore == .stateAndAllHistory)
                if restore == .stateAndMaskedHistory {
                    // Newton's layout: world_count + 1 entries, the last for global articulations.
                    try solver.resetHistory(worldMask: (0...compiled.worldCount).map { resetWorlds.contains($0) })
                }
            }
            rows.q.append(compiled.newtonJointQ(state))
            rows.qd.append(compiled.newtonJointQd(state))
        }
        return rows
    }

    struct Mismatch: CustomStringConvertible {
        var firstRow: Int
        var maxDiff: Float
        var description: String { "first differing row \(firstRow), max |diff| \(maxDiff)" }
    }

    /// Compares the coordinates and dofs of `worlds`, rows `ra` of a against rows `rb` of b; nil when
    /// bitwise equal. `firstRow` is in a's numbering.
    func mismatch(
        _ a: Rows, _ ra: [Int], _ b: Rows, _ rb: [Int], worlds: Set<Int>,
        compiled: CompiledScene
    ) -> Mismatch? {
        var result: Mismatch?
        func note(_ row: Int, _ x: Float, _ y: Float) {
            guard x.bitPattern != y.bitPattern else { return }
            let d = abs(x - y)
            if var r = result {
                r.maxDiff = max(r.maxDiff, d)
                result = r
            } else {
                result = Mismatch(firstRow: row, maxDiff: d)
            }
        }
        for (x, y) in zip(ra, rb) {
            for (i, w) in compiled.worldOfSceneCoord.enumerated() where worlds.contains(w) {
                note(x, a.q[x][i], b.q[y][i])
            }
            for (i, w) in compiled.worldOfSceneDof.enumerated() where worlds.contains(w) {
                note(x, a.qd[x][i], b.qd[y][i])
            }
        }
        return result
    }

    func check(_ restore: Restore, replayExpectation: String?, isolationExpectation: String?) throws {
        let golden = try Golden("reset_worlds")
        let compiled = try SceneCompiler.compile(golden.scene())
        XCTAssertEqual(compiled.worldCount, 4)
        let a = try run(compiled, restore: nil)
        let b = try run(compiled, restore: restore)
        let others = Set(0..<compiled.worldCount).subtracting(resetWorlds)

        // Sanity: the run is deterministic (two runs without reset are bitwise equal).
        let a2 = try run(compiled, restore: nil)
        XCTAssertNil(
            mismatch(a, Array(0...steps), a2, Array(0...steps), worlds: Set(0..<4), compiled: compiled),
            "Metal serial replay is not deterministic; the bitwise reset checks are meaningless")

        let replay = mismatch(
            b, Array(resetStep...steps), a, Array(0...(steps - resetStep)),
            worlds: resetWorlds, compiled: compiled)
        print("RESET \(restore) replay of reset worlds: " + (replay.map { "\($0)" } ?? "bitwise equal"))
        do {
            if let replayExpectation { XCTExpectFailure(replayExpectation, strict: true) }
            XCTAssertNil(
                replay,
                "reset worlds do not replay their first \(steps - resetStep) steps bitwise: \(String(describing: replay))"
            )
        }
        let isolation = mismatch(b, Array(0...steps), a, Array(0...steps), worlds: others, compiled: compiled)
        print("RESET \(restore) untouched worlds: " + (isolation.map { "\($0)" } ?? "bitwise equal"))
        do {
            if let isolationExpectation { XCTExpectFailure(isolationExpectation, strict: true) }
            XCTAssertNil(
                isolation, "worlds without reset differ from the run without reset: \(String(describing: isolation))")
        }
    }

    /// State write only (the per-world operation SteelMetalSolver has). Isolation holds; the replay
    /// fails because the reset worlds keep their solver history.
    func testMaskedResetByStateWrite() throws {
        try check(
            .stateOnly,
            replayExpectation:
                "SteelMetalSolver has no per-world history reset: the friction-patch anchors and warm-start impulses (bPatchFrictionAnchor, bWarmStore) of worlds 1 and 3 at step 120 carry into their replay (measured: first differing row 121, max |diff| 2.9e-5). Needs resetHistory(worldMask:) as in Conformance/RESET.md section 3.",
            isolationExpectation: nil)
    }

    /// State write plus the masked history reset: Newton's `reset(state, world_mask)`. Both the
    /// replay and the isolation hold bitwise.
    func testMaskedResetWithMaskedHistoryReset() throws {
        try check(.stateAndMaskedHistory, replayExpectation: nil, isolationExpectation: nil)
    }

    /// State write plus the solver-wide history reset. The replay holds; isolation fails because
    /// the untouched worlds lose their history too.
    func testMaskedResetWithFullHistoryReset() throws {
        try check(
            .stateAndAllHistory,
            replayExpectation: nil,
            isolationExpectation:
                "SteelMetalSolver.resetHistory() clears every world: worlds 0 and 2 lose their friction-patch anchors at step 120 (measured: first differing row 121, max |diff| 2.9e-5). Needs resetHistory(worldMask:) as in Conformance/RESET.md section 3."
        )
    }
}

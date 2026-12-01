// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import SteelCore
import SteelNewtonScene
import SteelMetal
import SteelScene
import SteelSceneIO
import XCTest

/// Reset correctness by bitwise replay on Metal:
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

    func testMaskedResetReplaysSelectedWorldsAndPreservesOtherWorlds() throws {
        let compiled = try SceneCompiler.compile(SteelScene.load(from: ColoredFixtures.golden("reset_worlds")))
        XCTAssertEqual(compiled.worldCount, 4)
        let baseline = try run(compiled, restore: nil)
        let repeated = try run(compiled, restore: nil)
        let allRows = Array(0...steps), allWorlds = Set(0..<compiled.worldCount)
        XCTAssertNil(mismatch(baseline, allRows, repeated, allRows, worlds: allWorlds, compiled: compiled),
                     "Two uninterrupted runs must be bitwise identical")

        for restore in [Restore.stateOnly, .stateAndAllHistory, .stateAndMaskedHistory] {
            let result = try run(compiled, restore: restore)
            let replay = mismatch(result, Array(resetStep...steps), baseline, Array(0...(steps - resetStep)),
                                  worlds: resetWorlds, compiled: compiled)
            let isolation = mismatch(result, allRows, baseline, allRows,
                                     worlds: allWorlds.subtracting(resetWorlds), compiled: compiled)
            switch restore {
            case .stateOnly:
                XCTAssertNotNil(replay, "This control must detect the retained history in the selected worlds")
                XCTAssertNil(isolation)
            case .stateAndAllHistory:
                XCTAssertNil(replay)
                XCTAssertNotNil(isolation, "This control must detect the cleared history in the unselected worlds")
            case .stateAndMaskedHistory:
                XCTAssertNil(replay, "Selected worlds must match a fresh episode bitwise")
                XCTAssertNil(isolation, "Unselected worlds must match uninterrupted execution bitwise")
            }
        }
    }
}

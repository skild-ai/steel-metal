// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Solver

final class SteelInputValidationTests: XCTestCase {
    func fixture() -> SteelModel {
        SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1))
            ], worlds: 1)
    }

    func assertInputError(
        _ action: () throws -> Void,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertThrowsError(try action(), file: file, line: line) {
            XCTAssertTrue($0 is SteelInputError, "\($0)", file: file, line: line)
        }
    }

    func malformedStates(_ initial: SteelState) -> [SteelState] {
        var result: [SteelState] = []
        for key in [\SteelState.q, \.qd, \.targetPos, \.targetVel, \.appliedTau] {
            var truncated = initial
            truncated[keyPath: key].removeLast()
            result.append(truncated)
            for value: Float in [.nan, .infinity, -.infinity] {
                var invalid = initial
                invalid[keyPath: key][0] = value
                result.append(invalid)
            }
        }
        for value: Float in [0, 2, 1e30] {
            var invalid = initial
            invalid.q[6] = value
            result.append(invalid)
        }
        return result
    }

    func testCheckedCPURejectsInputsWithoutMutatingHistoryOrState() throws {
        let model = fixture()
        let cpu = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        try cpu.stepChecked(&state, dt: 1 / 240)
        let counter = cpu.stepCounter
        let factor = cpu.L
        let history = cpu.debugSnapshot(state: state).positionImpulses
        for dt: Float in [0, -0.01, .nan, .infinity, -.infinity] {
            assertInputError { try cpu.stepChecked(&state, dt: dt) }
            assertInputError { try cpu.step(&state, contacts: RigidContactStream(capacity: 0), dt: dt) }
        }
        for initial in malformedStates(state) {
            var bad = initial
            assertInputError { try cpu.stepChecked(&bad, dt: 1 / 240) }
            assertInputError { try cpu.step(&bad, contacts: RigidContactStream(capacity: 0), dt: 1 / 240) }
            for key in [\SteelState.q, \.qd, \.targetPos, \.targetVel, \.appliedTau] {
                XCTAssertEqual(bad[keyPath: key].map(\.bitPattern), initial[keyPath: key].map(\.bitPattern))
            }
        }
        XCTAssertEqual(cpu.stepCounter, counter)
        XCTAssertEqual(cpu.L, factor)
        XCTAssertEqual(cpu.debugSnapshot(state: state).positionImpulses, history)
        let reference = SteelCPUSolver(model: model)
        var expected = SteelState(model: model)
        try reference.stepChecked(&expected, dt: 1 / 240)
        try reference.stepChecked(&expected, dt: 1 / 240)
        try cpu.stepChecked(&state, dt: 1 / 240)
        XCTAssertEqual(state.q, expected.q)
        XCTAssertEqual(state.qd, expected.qd)
    }

    func testMetalRejectsInvalidRunAndUploadBeforeChangingState() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal unavailable")
        let model = fixture()
        let gpu = try SteelMetalSolver(model: model)
        var state = SteelState(model: model)
        try gpu.uploadChecked(state)
        try gpu.run(steps: 3, dt: 1 / 240)
        gpu.download(into: &state)
        let history = gpu.debugSnapshot().positionImpulses
        let counter = gpu.stepCounter
        let controls = Data(bytes: gpu.bControls.contents(), count: gpu.bControls.length)
        let empty = RigidContactStream(capacity: 0)
        let buffer = try XCTUnwrap(gpu.device.makeBuffer(length: 128, options: .storageModeShared))
        let deviceEmpty = SteelMetalContactStream(
            records: buffer, materials: buffer,
            pairContactCounts: buffer, pairShapes: buffer, pairFeatures: buffer,
            pairCount: 0, candidatePairCount: 0, pairCapacity: 0)
        for dt: Float in [0, -0.01, .nan, .infinity, -.infinity] {
            assertInputError { try gpu.run(steps: 1, dt: dt) }
            assertInputError { try gpu.run(steps: 1, dt: dt, contacts: empty) }
            assertInputError { try gpu.run(steps: 1, dt: dt, metalContacts: deviceEmpty) }
            assertInputError { _ = try gpu.runProfiled(dt: dt) }
            assertInputError { _ = try gpu.runProfiled(dt: dt, contacts: empty) }
            assertInputError { _ = try gpu.runProfiled(dt: dt, metalContacts: deviceEmpty) }
        }
        assertInputError { try gpu.run(steps: -1, dt: 1 / 240) }
        assertInputError { try gpu.run(steps: -1, dt: 1 / 240, contacts: empty) }
        assertInputError { try gpu.run(steps: -1, dt: 1 / 240, metalContacts: deviceEmpty) }
        for invalid in malformedStates(state) {
            assertInputError { try gpu.uploadChecked(invalid, resetSolverHistory: true) }
        }
        var after = state
        gpu.download(into: &after)
        XCTAssertEqual(after.q, state.q)
        XCTAssertEqual(after.qd, state.qd)
        XCTAssertEqual(after.targetPos, state.targetPos)
        XCTAssertEqual(after.targetVel, state.targetVel)
        XCTAssertEqual(after.appliedTau, state.appliedTau)
        XCTAssertEqual(gpu.stepCounter, counter)
        XCTAssertEqual(Data(bytes: gpu.bControls.contents(), count: gpu.bControls.length), controls)
        XCTAssertEqual(gpu.debugSnapshot().positionImpulses, history)
        try gpu.run(steps: 1, dt: 1 / 240)
        gpu.download(into: &after)
        // The same accepted calls (contacts are detected once per run, so 3 + 1 steps is not
        // one run of 4); the rejected ones in between changed nothing.
        let reference = try SteelMetalSolver(model: model)
        try reference.run(steps: 3, dt: 1 / 240)
        try reference.run(steps: 1, dt: 1 / 240)
        var expected = SteelState(model: model)
        reference.download(into: &expected)
        XCTAssertEqual(after.q, expected.q)
        XCTAssertEqual(after.qd, expected.qd)
    }

    func testRowGrowthPreservesIndependentContactCapacity() {
        for pairs in [24, 128] {
            let initial = SteelCapacity(maxRowsPerWorld: 64, maxContactPairsPerWorld: pairs)
            let grown = initial.grown(toFit: 65)
            XCTAssertEqual(grown, SteelCapacity(maxRowsPerWorld: 96, maxContactPairsPerWorld: pairs))
            XCTAssertEqual(
                grown.grown(toFit: 200),
                SteelCapacity(maxRowsPerWorld: 200, maxContactPairsPerWorld: pairs))
        }
        let coupled = SteelCapacity(maxRowsPerWorld: 64).grown(toFit: 65)
        XCTAssertEqual(coupled, SteelCapacity(maxRowsPerWorld: 96))
        XCTAssertEqual(coupled.grown(toFit: 200), SteelCapacity(maxRowsPerWorld: 200))
    }

    func testBackendNamesRoundTrip() {
        XCTAssertEqual(SteelBackend.allCases, [.cpu, .metal])
        XCTAssertNil(SteelBackend(name: "colored"), "colored is a solve mode, not a backend")
        for backend in SteelBackend.allCases {
            XCTAssertEqual(SteelBackend(name: backend.description), backend)
        }
        XCTAssertNil(SteelBackend(name: "metal-nonsense"))
    }
}

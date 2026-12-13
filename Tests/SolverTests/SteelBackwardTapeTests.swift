// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Scene
@testable import Solver

final class SteelBackwardTapeTests: XCTestCase {
    func testTapeAllowsPinchWithoutEligibleContacts() throws {
        let slider = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.1))],
            joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))])
        let model = SteelModel(articulations: [slider], worlds: 1, gravity: .zero)
        var options = SteelOptions()
        options.pinchBlocks = true
        let resident = try SteelResidentSolver(model: model, initialState: SteelState(model: model), options: options)
        let tape = try SteelBackwardTape(resident: resident)
        try tape.record(substeps: 1, dt: 0.01) { try resident.run(steps: 1, dt: 0.01) }
        XCTAssertEqual(tape.constraintSolution?.passes.first?.pinchCount, 0)
        XCTAssertNoThrow(try tape.recordedBuffer(.executedResponse))
    }

    func testTapeRejectsPatchWrenchContacts() throws {
        let slider = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.1))],
            joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))])
        let model = SteelModel(articulations: [slider], worlds: 1, gravity: .zero)
        var options = SteelOptions()
        options.patchWrenchContacts = true
        let resident = try SteelResidentSolver(model: model, initialState: SteelState(model: model), options: options)
        XCTAssertThrowsError(try SteelBackwardTape(resident: resident)) { error in
            XCTAssertEqual(
                error as? SteelConfigurationError,
                .unsupported("serial backward tape: patchWrenchContacts are not supported"))
        }
    }

    func testTapeRejectsArticulatedContactTorsion() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.1), shape: .sphere(radius: 0.1), friction: 0.5)
        let slider = SteelArticulation(
            bodies: [body],
            joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))])
        var model = SteelModel(articulations: [slider], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundTorsionRadius = 0.02
        let resident = try SteelResidentSolver(model: model, initialState: SteelState(model: model), options: SteelOptions())
        XCTAssertThrowsError(try SteelBackwardTape(resident: resident)) { error in
            XCTAssertEqual(
                error as? SteelConfigurationError,
                .unsupported("serial backward tape: articulated contact torsion is not supported"))
        }
    }

    func testImplicitRegularizationPersistsAcrossRecordingForExecutedResponse() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.1), shape: .sphere(radius: 0.1), friction: 0.5)
        let slider = SteelArticulation(
            bodies: [body],
            joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))])
        let model = SteelModel(articulations: [slider], worlds: 1, gravity: F3(0, 0, -9.81))
        var state = SteelState(model: model)
        state.q = [0.095]
        let resident = try SteelResidentSolver(model: model, initialState: state, options: SteelOptions())
        let tape = try SteelBackwardTape(resident: resident)

        func executedResponseValues(reg: Float) throws -> [Float] {
            resident.solver.upload(state, resetSolverHistory: true)
            tape.implicitRegularization = reg
            try tape.record(substeps: 1, dt: 0.01) { try resident.run(steps: 1, dt: 0.01) }
            let buf = try tape.recordedBuffer(.executedResponse)
            let count = buf.length / MemoryLayout<Float>.stride
            return Array(UnsafeBufferPointer(start: buf.contents().assumingMemoryBound(to: Float.self), count: count))
        }

        let unreg = try executedResponseValues(reg: 0)
        let reg = try executedResponseValues(reg: 0.25)
        XCTAssertNotEqual(unreg, reg)
    }

    func testTapeRejectsHeterogeneousJointKindsWithEqualDOFCounts() throws {
        let slider = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.1))],
            joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))])
        var model = SteelModel(articulations: [slider], worlds: 2, gravity: .zero)
        model.groundEnabled = false
        model.jointType[1] = SteelJointType.revolute.rawValue
        let resident = try SteelResidentSolver(
            model: model, initialState: SteelState(model: model), options: SteelOptions())
        try resident.run(steps: 1, dt: 0.02)
        XCTAssertThrowsError(try SteelBackwardTape(resident: resident)) { error in
            XCTAssertEqual(
                error as? SteelConfigurationError,
                .unsupported("serial backward tape: batch worlds must have matching body, joint, and DOF topology"))
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import SteelCore
import XCTest

@testable import SteelMetal

final class SteelWarmAcceptanceTests: XCTestCase {
    func testCPUWarmStartKeepsSupportAndMotorWork() {
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
            joints: [SteelJoint(type: .revolute, parent: -1, child: 0)])
        let cpu = SteelCPUSolver(
            model: SteelModel(articulations: [art], worlds: 4, gravity: .zero),
            capacity: SteelCapacity(maxRowsPerWorld: 8))
        let cases: [(Float, Float, Float, Float, Bool)] = [
            (1, 1, 0, 0, false), (-1, 1, 0, 0, true), (0, 2, 2, 0, true), (0, 1, 1, 3, false),
        ]
        for (w, c) in cases.enumerated() {
            let r = cpu.rows[w]
            r.count = 1
            r.blockStart[0][0] = Int32(w)
            r.blockWidth[0][0] = 1
            r.J[0] = 1
            r.Y[0] = 1
            r.lambda[0] = c.1
            r.rhs[0] = -c.2
            r.mu[0] = c.3
            r.type[0] = c.3 > 0 ? .drive : .contact
            cpu.vHat[w] = c.0
            cpu.vOut[w] = c.0 + c.1
        }
        cpu.acceptWarmStart(unbiased: false)
        for (w, c) in cases.enumerated() {
            XCTAssertEqual(cpu.rows[w].lambda[0], c.4 ? c.1 : 0)
            XCTAssertEqual(cpu.vOut[w], c.0 + (c.4 ? c.1 : 0))
        }
        // Terminal rejection must preserve a motor impulse already applied on
        // the force clock, while discarding the stale separating contact.
        let r = cpu.rows[0]
        r.count = 2
        r.type[0] = .drive
        r.type[1] = .contact
        for i in 0..<2 {
            r.blockStart[i][0] = 0
            r.blockWidth[i][0] = 1
            r.J[i * cpu.rowStride] = 1
            r.Y[i * cpu.rowStride] = 1
            r.lambda[i] = 1
            r.rhsUnbiased[i] = 0
            r.mu[i] = 0
        }
        cpu.vHat[0] = 0
        cpu.vOut[0] = 2
        cpu.acceptWarmStart(unbiased: true)
        XCTAssertEqual(r.lambda[0], 1)
        XCTAssertEqual(r.lambda[1], 0)
        XCTAssertEqual(cpu.vOut[0], 1)
    }

    func testWarmStartKeepsSupportAndAuthoredWorkButRejectsStaleEnergy() throws {
        let art = SteelArticulation(
            bodies: [
                SteelBody(mass: 1, inertia: F3(repeating: 1)), SteelBody(mass: 1, inertia: F3(repeating: 1)),
            ],
            joints: [
                SteelJoint(type: .revolute, parent: -1, child: 0),
                SteelJoint(type: .revolute, parent: 0, child: 1),
            ])
        let model = SteelModel(articulations: [art], worlds: 33, gravity: .zero)
        let gpu = try SteelMetalSolver(
            model: model,
            capacity: SteelCapacity(maxRowsPerWorld: 8))
        let flow = try XCTUnwrap(gpu.linkedFlow)
        let count = gpu.bRowCount.contents().assumingMemoryBound(to: Int32.self)
        let meta = gpu.bRowBlockMeta.contents().assumingMemoryBound(to: Int32.self)
        let jacobian = gpu.bRowJ.contents().assumingMemoryBound(to: Float.self)
        let lambda = gpu.bRowLambda.contents().assumingMemoryBound(to: Float.self)
        let type = gpu.bRowType.contents().assumingMemoryBound(to: Int32.self)
        let compliance = gpu.bRowMu.contents().assumingMemoryBound(to: Float.self)
        let force = gpu.bVHat.contents().assumingMemoryBound(to: Float.self)
        let velocity = gpu.bVOut.contents().assumingMemoryBound(to: Float.self)
        let rhs = gpu.bRowRhsU.contents().assumingMemoryBound(to: Float.self)
        // Each independent row has unit effective mass. These are exact
        // one-coordinate contact/drive problems, not a large-scene oracle.
        let cases: [(force: Float, impulse: Float, target: Float, soft: Float, keep: Bool)] = [
            (1, 1, 0, 0, false),  // Previous support on a separating body.
            (-1, 1, 0, 0, true),  // Support balances the force prediction.
            (0, 2, 2, 0, true),  // A moving surface legitimately adds energy.
            (0, 1, 1, 3, false),
        ]  // Authored drive compliance changes the objective.
        for w in 0..<33 {
            let c = cases[w % cases.count]
            let row = w * gpu.maxRows
            count[w] = 1
            meta[row * 8] = Int32(w * 2)
            meta[row * 8 + 1] = 1
            meta[row * 8 + 2] = -1
            meta[row * 8 + 3] = 0
            jacobian[row * gpu.rowBlockDofs * 2] = 1
            lambda[row] = c.impulse
            type[row] =
                c.soft > 0 ? SteelCPUSolver.RowType.drive.rawValue : SteelCPUSolver.RowType.contact.rawValue
            compliance[row] = c.soft
            rhs[row] = -c.target
            force[w * 2] = c.force
            force[w * 2 + 1] = Float(w)
            velocity[w * 2] = c.force + c.impulse
            velocity[w * 2 + 1] = Float(w)
        }
        let queue = try XCTUnwrap(gpu.device.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        flow.acceptWarmStart(gpu, encoder, gpu.params(dt: 0.004, velocityPass: false))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        for w in 0..<33 {
            let c = cases[w % cases.count]
            XCTAssertEqual(lambda[w * gpu.maxRows], c.keep ? c.impulse : 0)
            XCTAssertEqual(velocity[w * 2], c.force + (c.keep ? c.impulse : 0))
            XCTAssertEqual(velocity[w * 2 + 1], Float(w), "Unconstrained coordinates stay unchanged")
        }
    }
    func testWarmObjectivePreservesExplicitContactRegularization() throws {
        let art = SteelArticulation(
            bodies: [
                SteelBody(mass: 1, inertia: F3(repeating: 1)),
                SteelBody(mass: 1, inertia: F3(repeating: 1)),
            ],
            joints: [
                SteelJoint(type: .revolute, parent: -1, child: 0),
                SteelJoint(type: .revolute, parent: 0, child: 1),
            ])
        let gpu = try SteelMetalSolver(
            model: SteelModel(articulations: [art], worlds: 2),
            capacity: SteelCapacity(maxRowsPerWorld: 8))
        let flow = try XCTUnwrap(gpu.linkedFlow)
        for terminal in [false, true] {
            var parameters = gpu.params(dt: 0.004, velocityPass: terminal)
            parameters.contactRegularization = 3
            for world in 0..<2 {
                let row = world * gpu.maxRows
                gpu.bRowCount.contents().assumingMemoryBound(to: Int32.self)[world] = 1
                let meta = gpu.bRowBlockMeta.contents().assumingMemoryBound(to: Int32.self)
                meta[row * 8] = Int32(world * 2)
                meta[row * 8 + 1] = 1
                gpu.bRowJ.contents().assumingMemoryBound(to: Float.self)[row * gpu.rowBlockDofs * 2] = 1
                gpu.bRowLambda.contents().assumingMemoryBound(to: Float.self)[row] = 1
                gpu.bRowRhsU.contents().assumingMemoryBound(to: Float.self)[row] = -1
                gpu.bVOut.contents().assumingMemoryBound(to: Float.self)[world * 2] = 1
                gpu.bRowDiag.contents().assumingMemoryBound(to: Float.self)[row] = 1 + parameters.cfm
                // Speculative hard targets omit regularization in either pass.
                gpu.bRowSolveAux.contents().assumingMemoryBound(to: UInt32.self)[row] = world == 1 ? 1 : 0
            }
            let command = try XCTUnwrap(gpu.queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
            flow.acceptWarmStart(gpu, encoder, parameters)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertNil(command.error)
            XCTAssertEqual(
                gpu.bRowLambda.contents().assumingMemoryBound(to: Float.self)[0], terminal ? 1 : 0)
            XCTAssertEqual(gpu.bRowLambda.contents().assumingMemoryBound(to: Float.self)[gpu.maxRows], 1)
        }
    }

    func testTerminalContactRejectionRetainsAppliedMotorImpulse() throws {
        let art = SteelArticulation(
            bodies: [
                SteelBody(mass: 1, inertia: F3(repeating: 1)),
                SteelBody(mass: 1, inertia: F3(repeating: 1)),
            ],
            joints: [
                SteelJoint(type: .revolute, parent: -1, child: 0),
                SteelJoint(type: .revolute, parent: 0, child: 1),
            ])
        let gpu = try SteelMetalSolver(
            model: SteelModel(articulations: [art], worlds: 1),
            capacity: SteelCapacity(maxRowsPerWorld: 8))
        gpu.bRowCount.contents().assumingMemoryBound(to: Int32.self)[0] = 2
        let meta = gpu.bRowBlockMeta.contents().assumingMemoryBound(to: Int32.self)
        for row in 0..<2 {
            meta[row * 8] = 0
            meta[row * 8 + 1] = 1
            gpu.bRowJ.contents().assumingMemoryBound(to: Float.self)[row * gpu.rowBlockDofs * 2] = 1
            gpu.bRowY.contents().assumingMemoryBound(to: Float.self)[row * gpu.rowBlockDofs * 2] = 1
            gpu.bRowLambda.contents().assumingMemoryBound(to: Float.self)[row] = 1
        }
        gpu.bRowType.contents().assumingMemoryBound(to: Int32.self)[0] =
            SteelCPUSolver.RowType.drive.rawValue
        gpu.bRowRhsU.contents().assumingMemoryBound(to: Float.self)[0] = -1
        gpu.bVOut.contents().assumingMemoryBound(to: Float.self)[0] = 2
        let flow = try XCTUnwrap(gpu.linkedFlow)
        let command = try XCTUnwrap(gpu.queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        flow.acceptWarmStart(gpu, encoder, gpu.params(dt: 0.004, velocityPass: true))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        XCTAssertEqual(
            gpu.bRowLambda.contents().assumingMemoryBound(to: Float.self)[0], 1,
            "The terminal pass must not undo the applied actuator impulse")
        XCTAssertEqual(
            gpu.bRowLambda.contents().assumingMemoryBound(to: Float.self)[1], 0,
            "The stale separating contact should be rejected")
        XCTAssertEqual(gpu.bVOut.contents().assumingMemoryBound(to: Float.self)[0], 1)
    }

    func testVelocityDriveImpulseUsesForceClock() throws {
        let art = SteelArticulation(
            bodies: [
                SteelBody(mass: 1, inertia: F3(repeating: 0.1)),
                SteelBody(mass: 1, inertia: F3(repeating: 0.01)),
            ],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0, axis: F3(0, 0, 1),
                    targetKd: 0.2, effortLimit: 100),
                SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(1, 0, 0)),
            ])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var options = SteelOptions()
        options.angularDamping = 0
        let gpu = try SteelMetalSolver(
            model: model, options: options,
            capacity: SteelCapacity(maxRowsPerWorld: 8))
        var state = SteelState(model: model)
        state.q[1] = 1
        state.qd = [4, 0.5]
        gpu.upload(state)
        try gpu.run(steps: 1, dt: 0.01)
        // At this pose M_theta = .1 + .01 + m*r^2. The implicit damper
        // obeys lambda = -h*d*(omega + lambda/M), independently of later drift.
        let expected: Float = -4 / (1 / 1.11 + 1 / (0.01 * 0.2))
        let actual = gpu.bPositionLambda.contents().assumingMemoryBound(to: Float.self)[0]
        print("VELOCITY_DRIVE_CLOCK", actual, expected)
        XCTAssertEqual(actual, expected, accuracy: 2e-7)
    }

}

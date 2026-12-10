// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Scene
@testable import Solver

final class SteelAffinePatchTests: XCTestCase {
    func testTiltedHardPatchPreservesWitnessEquationsOnMetal() throws {
        var model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, at: .zero)
            ], worlds: 1, gravity: F3(0, 0, -10))
        model.groundEnabled = false
        model.contactBodyOfShape = [0]
        model.bodyInertia[0] = F3(repeating: 0.1)
        let points = [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(0.1, 0.1, 0), F3(-0.1, 0.1, 0)]
        var contacts = RigidContactStream(capacity: 4)
        for (i, p) in points.enumerated() {
            let gap: Float = -0.001 + 0.002 * p.x - 0.003 * p.y
            contacts.append(
                RigidContactRecord(
                    shapeA: 0, shapeB: -1, worldIndex: 0, feature: Int32(i),
                    pointA: p + F3(0, 0, gap), thicknessA: 0, pointB: p, thicknessB: 0,
                    normal: F3(0, 0, -1), friction: 0), material: RigidContactMaterial(restitution: 0))
        }
        var options = SteelOptions()
        // steel-metal's patch wrench, friction law (not Newton's defaults)
        options.patchWrenchContacts = true
        options.frictionModel = .steelMetal
        options.frictionEnabled = false
        options.contactRegularization = 0
        options.angularDamping = 0
        options.iterations = 1
        let gpu = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        gpu.upload(state)
        try gpu.run(steps: 1, dt: 0.01, contacts: contacts)
        gpu.download(into: &state)
        // Each witness recovers beta * gap / dt.
        let rate = options.beta / 0.01
        XCTAssertEqual(state.qd[2], 0.001 * rate, accuracy: 2e-6)
        XCTAssertEqual(state.qd[3], 0.003 * rate, accuracy: 2e-6)
        XCTAssertEqual(state.qd[4], 0.002 * rate, accuracy: 2e-6)
        for p in points {
            let gap: Float = -0.001 + 0.002 * p.x - 0.003 * p.y
            XCTAssertEqual(state.qd[2] + p.y * state.qd[3] - p.x * state.qd[4] + rate * gap, 0, accuracy: 2e-6)
        }
    }
    func testTiltedHardPatchPreservesWitnessEquationsOnCPU() throws {
        let dt: Float = 0.01
        var model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, at: .zero)
            ], worlds: 1,
            gravity: F3(0, 0, -10))
        model.groundEnabled = false
        model.bodyInertia[0] = F3(repeating: 0.1)
        let points = [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(0.1, 0.1, 0), F3(-0.1, 0.1, 0)]
        let contacts: [SteelCPUSolver.ContactPoint] = points.enumerated().map { i, p in
            let gap: Float = -0.001 + 0.002 * p.x - 0.003 * p.y
            return SteelCPUSolver.ContactPoint(
                world: 0, bodyA: 0, bodyB: -1,
                pointA: p + F3(0, 0, gap), pointB: p,
                normal: F3(0, 0, -1), friction: 0, restitution: 0, identity: i)
        }
        var answers: [[Float]] = []
        for patch in [false, true] {
            var options = SteelOptions()
            options.frictionModel = .steelMetal  // steel-metal's friction law (not Newton's default)
            options.frictionEnabled = false
            options.contactRegularization = 0
            options.angularDamping = 0
            options.patchWrenchContacts = patch
            options.iterations = patch ? 1 : 256
            let solver = SteelCPUSolver(model: model, options: options)
            var state = SteelState(model: model)
            solver.prepareStep(state, dt: dt)
            solver.solveConstraints(&state, contacts: contacts, dt: dt)
            if patch {
                XCTAssertEqual(solver.rows[0].type[1], .patchMoment)
                // Offset support must retain the slope target, not force the
                // pressure center to the geometric center as an extra equality.
                let rate = options.beta / dt
                XCTAssertEqual(solver.vOut[2], 0.001 * rate, accuracy: 2e-6)
                XCTAssertEqual(solver.vOut[3], 0.003 * rate, accuracy: 2e-6)
                XCTAssertEqual(solver.vOut[4], 0.002 * rate, accuracy: 2e-6)
            }
            for contact in contacts {
                let p = contact.pointA
                let velocity = solver.vOut[2] + p.y * solver.vOut[3] - p.x * solver.vOut[4]
                XCTAssertEqual(velocity + options.beta * p.z / dt, 0, accuracy: 2e-6)
            }
            answers.append(solver.vOut)
        }
        for d in 0..<6 { XCTAssertEqual(answers[0][d], answers[1][d], accuracy: 2e-6) }
    }

    func testAffineFitRetainsLineSupportAndRejectsWarpedTargets() throws {
        for scale: Float in [0.001, 1, 1000] {
            let points = [SIMD2<Float>(-1, -1), SIMD2(1, -1), SIMD2(1, 1), SIMD2(-1, 1)]
            let samples = points.map { p in SIMD3(p.x * scale, p.y * scale, scale * (-0.01 + 0.002 * p.x - 0.003 * p.y))
            }
            let fit = try XCTUnwrap(steelAffinePatchGap(samples, tolerance: scale * 1e-6))
            XCTAssertEqual(fit.x, -scale * 0.01, accuracy: scale * 1e-7)
            XCTAssertEqual(fit.y, -0.003, accuracy: 1e-7)
            XCTAssertEqual(fit.z, -0.002, accuracy: 1e-7)
            var warped = samples
            warped[0].z += scale * 0.001
            XCTAssertNil(steelAffinePatchGap(warped, tolerance: scale * 1e-6))
            let line = try XCTUnwrap(steelAffinePatchGap(Array(samples.prefix(2)), tolerance: scale * 1e-6))
            for p in samples.prefix(2) {
                XCTAssertEqual(line.x + p.y * line.y - p.x * line.z, p.z, accuracy: scale * 1e-7)
            }
        }
    }

    func testNonAffineCompliantAndImpactTargetsKeepIndividualWitnesses() throws {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, at: .zero)
            ], worlds: 1)
        let points = [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(0.1, 0.1, 0), F3(-0.1, 0.1, 0)]
        for kind in ["warped", "compliant", "restitution", "capped", "mixed"] {
            var options = SteelOptions()
            options.frictionEnabled = false
            options.contactRegularization = kind == "compliant" ? 0.1 : 0
            if kind == "capped" { options.maxDepenetrationVelocity = 0.001 }
            let contacts: [SteelCPUSolver.ContactPoint] = points.enumerated().map { i, p in
                var gap: Float = -0.001 + 0.002 * p.x - 0.003 * p.y
                if kind == "warped" && i == 0 { gap += 0.0001 }
                if kind == "mixed" { gap += 0.001 }
                return SteelCPUSolver.ContactPoint(
                    world: 0, bodyA: 0, bodyB: -1,
                    pointA: p + F3(0, 0, gap), pointB: p, normal: F3(0, 0, -1), friction: 0,
                    restitution: kind == "restitution" ? 0.5 : 0, identity: i)
            }
            let solver = SteelCPUSolver(model: model, options: options)
            let state = SteelState(model: model)
            solver.prepareStep(state, dt: 0.01)
            solver.buildRows(state, contacts: contacts, dt: 0.01)
            XCTAssertEqual(solver.rows[0].count, 4)
            for row in 0..<4 { XCTAssertEqual(solver.rows[0].type[row], .contact, kind) }
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Scene
@testable import Solver

final class SteelContactPressureTests: XCTestCase {
    /// steel-metal's patch wrench, friction law and warm-started history (not Newton's defaults),
    /// whose transfer between representations these tests check.
    static var patchHistoryOptions: SteelOptions {
        var o = SteelOptions()
        o.patchWrenchContacts = true
        o.frictionModel = .steelMetal
        o.contactWarmStart = true
        return o
    }

    func testLoadedContactSwitchingAcrossBackends() throws {
        var model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1))
            ], worlds: 1)
        model.contactBodyOfShape = [0]
        var contacts = RigidContactStream(capacity: 4)
        for (i, p) in [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(0.1, 0.1, 0), F3(-0.1, 0.1, 0)].enumerated() {
            contacts.append(
                RigidContactRecord(
                    shapeA: 0, shapeB: -1, worldIndex: 0,
                    feature: Int32(i), pointA: p - F3(0, 0, 0.1), thicknessA: 0,
                    pointB: p, thicknessB: 0, normal: F3(0, 0, -1), friction: 0),
                material: RigidContactMaterial(restitution: 0))
        }
        var options = Self.patchHistoryOptions
        options.contactRegularization = 0
        options.frictionEnabled = false
        options.iterations = 1
        options.velocityIterations = 0
        options.angularDamping = 0
        for backend in ["cpu", "serial"] {
            var state = SteelState(model: model)
            state.appliedTau[4] = -0.03 * 9.81
            let cpu = SteelCPUSolver(model: model, options: options)
            let gpu =
                backend == "cpu"
                ? nil
                : try SteelMetalSolver(
                    model: model,
                    options: options)
            gpu?.upload(state)
            var peak: Float = 0
            for step in 0..<120 {
                let patch = step % 2 == 0
                cpu.options.patchWrenchContacts = patch
                gpu?.options.patchWrenchContacts = patch
                if let gpu {
                    try gpu.run(steps: 1, dt: 0.01, contacts: contacts)
                    gpu.download(into: &state)
                } else {
                    try cpu.step(&state, contacts: contacts, dt: 0.01)
                }
                peak = max(peak, state.qd.map(abs).max()!)
            }
            print("PRESSURE_SWITCH backend=\(backend) peak=\(peak)")
            XCTAssertLessThan(peak, 1e-4, backend)
        }
    }

    func testPressureConservesLoadAndCenterAcrossScales() throws {
        let square: [SIMD2<Float>] = [SIMD2(-1, -1), SIMD2(1, -1), SIMD2(1, 1), SIMD2(-1, 1)]
        let triangle: [SIMD2<Float>] = [SIMD2(-1, 0), SIMD2(1, 0), SIMD2(0, 2)]
        for scale: Float in [0.0001, 1, 10000] {
            for (points, target) in [
                (square, SIMD2<Float>(0.2, 0.7)),
                (triangle, SIMD2<Float>(0, 0.5)),
                ([SIMD2<Float>(-1, 0), SIMD2(1, 0)], SIMD2<Float>(0.3, 0)),
                (square + [SIMD2(0, 0), square[0]], SIMD2<Float>(0.4, -0.2)),
            ] {
                let weights = try XCTUnwrap(
                    steelContactPressure(points: points.map { $0 * scale }, center: target * scale))
                XCTAssertTrue(weights.allSatisfy { $0 >= 0 && $0.isFinite })
                XCTAssertEqual(weights.reduce(0, +), 1, accuracy: 2e-6)
                let result = zip(points, weights).reduce(SIMD2<Float>.zero) { $0 + $1.0 * $1.1 }
                XCTAssertLessThan(length(result - target), 3e-6)
            }
        }
    }

    func testPressureProjectsToActualSupportBoundary() throws {
        let points: [SIMD2<Float>] = [SIMD2(0, 0), SIMD2(1, 0), SIMD2(0, 1)]
        let weights = try XCTUnwrap(steelContactPressure(points: points, center: SIMD2(1, 1)))
        let result = zip(points, weights).reduce(SIMD2<Float>.zero) { $0 + $1.0 * $1.1 }
        XCTAssertLessThan(length(result - SIMD2(0.5, 0.5)), 2e-6)
        XCTAssertNil(steelContactPressure(points: [], center: .zero))
        XCTAssertNil(steelContactPressure(points: points, center: SIMD2(.nan, 0)))
    }

    func testIrregularPatchTransferPreservesGeneralizedImpulse() throws {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1))
            ], worlds: 1)
        let solver = SteelCPUSolver(model: model, options: Self.patchHistoryOptions)
        let state = SteelState(model: model)
        solver.prepareStep(state, dt: 0.01)
        // Interior witness biases the arithmetic mean away from the support
        // polygon's area centroid, which is the patch wrench's true origin.
        let contacts = [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(0, 0.1, 0), F3(0, -0.08, 0)]
            .enumerated().map { index, point in
                SteelCPUSolver.ContactPoint(
                    world: 0, bodyA: 0, bodyB: -1, pointA: point, pointB: point,
                    normal: F3(0, 0, -1), friction: 0.6, restitution: 0, identity: index)
            }
        solver.buildRows(state, contacts: contacts, dt: 0.01)
        let base = SteelWarmLayout.patch(pair: 0, row: 0)
        solver.warmLambda[base] = 10
        solver.warmLambda[base + 3] = 0.1
        solver.warmLambda[base + 4] = 0.1
        let row = solver.rows[0]
        var expected = [Float](repeating: 0, count: 6)
        for r in [0, 3, 4] {
            for d in 0..<6 { expected[d] += row.J[r * solver.rowStride + d] * solver.warmLambda[base + r] }
        }
        solver.options.patchWrenchContacts = false
        solver.prepareStep(state, dt: 0.01)
        solver.buildRows(state, contacts: contacts, dt: 0.01)
        var actual = [Float](repeating: 0, count: 6)
        for r in 0..<row.count {
            for d in 0..<6 { actual[d] += row.J[r * solver.rowStride + d] * row.lambda[r] }
        }
        for d in 0..<6 { XCTAssertEqual(actual[d], expected[d], accuracy: 3e-6) }
    }

    func testRepresentationSwitchConservesNormalWrench() throws {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1))
            ], worlds: 1)
        let solver = SteelCPUSolver(model: model, options: Self.patchHistoryOptions)
        let state = SteelState(model: model)
        solver.prepareStep(state, dt: 0.01)
        let contacts = [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(0.1, 0.1, 0), F3(-0.1, 0.1, 0)]
            .enumerated().map { index, point in
                SteelCPUSolver.ContactPoint(
                    world: 0, bodyA: 0, bodyB: -1, pointA: point, pointB: point,
                    normal: F3(0, 0, -1), friction: 0.6, restitution: 0, identity: index)
            }
        solver.buildRows(state, contacts: contacts, dt: 0.01)
        let base = SteelWarmLayout.patch(pair: 0, row: 0)
        let anchor = solver.patchFrictionAnchors[0]
        let expectedN: Float = 10
        let expectedMoment = F3(0.2, -0.3, 0)
        solver.warmLambda[base] = expectedN
        solver.warmLambda[base + 3] = dot(expectedMoment, anchor.tangent0)
        solver.warmLambda[base + 4] = dot(expectedMoment, cross(anchor.normal, anchor.tangent0))
        solver.options.patchWrenchContacts = false
        solver.prepareStep(state, dt: 0.01)
        solver.buildRows(state, contacts: contacts, dt: 0.01)
        let row = solver.rows[0]
        XCTAssertEqual(row.count, 12)
        var total: Float = 0
        var moment = F3.zero
        for index in 0..<4 {
            let value = row.lambda[index * 3]
            total += value
            moment += cross(contacts[index].pointA, F3(0, 0, 1)) * value
        }
        XCTAssertEqual(total, expectedN, accuracy: 2e-6)
        XCTAssertLessThan(length(moment - expectedMoment), 2e-6)
        // Model persistence: only the active representation survives a step.
        for index in base..<(base + 6) { solver.warmLambda[index] = 0 }
        solver.options.patchWrenchContacts = true
        solver.prepareStep(state, dt: 0.01)
        solver.buildRows(state, contacts: contacts, dt: 0.01)
        XCTAssertEqual(row.count, 6)
        XCTAssertEqual(row.lambda[0], expectedN, accuracy: 2e-6)
        let next = solver.patchFrictionAnchors[0]
        let patchMoment = next.tangent0 * row.lambda[3] + cross(next.normal, next.tangent0) * row.lambda[4]
        XCTAssertLessThan(length(patchMoment - expectedMoment), 2e-6)
    }
}

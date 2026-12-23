// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Scene
import XCTest
@testable import Solver

final class SteelColoredMassIntervalTests: XCTestCase {
    private let dt: Float = 0.02
    private let radialRate: Float = 5

    // A unit-mass slider on a hinge. Its angular inertia is exactly 2 + radius².
    private func fixture(interval: Int, obstacle: Bool = false) throws -> (ColoredSolver, SteelState) {
        let base = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let slider = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.025), friction: 0)
        let arm = SteelArticulation(bodies: [base, slider], joints: [
            SteelJoint(type: .revolute, parent: -1, child: 0),
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(1, 0, 0))
        ])
        var trees = [arm]
        if obstacle {
            let anchor = Transform(position: F3(1 + dt * radialRate + 0.03, 0.04, 0), rotation: Quat(real: 1, imag: .zero))
            trees.append(SteelArticulation(bodies: [slider], joints: [
                SteelJoint(type: .fixed, parent: -1, child: 0, parentAnchor: anchor)
            ]))
        }
        var model = SteelModel(articulations: trees, worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.q[1] = 1
        state.qd[1] = radialRate
        var options = SteelOptions()
        options.massMatrixInterval = interval
        options.frictionModel = .point
        options.velocityIterations = 0
        let input = try ColoredSceneInput(name: "Radial slider", model: model, state: state,
            options: options, frameDuration: Double(dt), substeps: 1)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let packed = try ColoredScenePacker.pack(input)
        return (try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false), state)
    }

    func testColoredConstraintMixingForLimitedSliderAndFreeBody() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        body.angularDamping = 0
        var stop = SteelJoint(type: .prismatic, parent: -1, child: 0)
        stop.limitUpper = 0
        var brake = SteelJoint(type: .prismatic, parent: -1, child: 0)
        brake.friction = 1000
        var free = body
        free.maxLinearSpeed = 1
        free.maxAngularSpeed = 1
        let pair = SteelArticulation(bodies: [body, body], joints: [
            SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0)),
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(0, 1, 0))])
        let trees = [SteelArticulation(bodies: [body], joints: [stop]), SteelArticulation(bodies: [body], joints: [brake]),
                     SteelArticulation(bodies: [free], joints: [SteelJoint(type: .free, parent: -1, child: 0)]), pair]
        var model = SteelModel(articulations: trees, worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.mimicConstraints = [.init(followerDof: 9, leaderDof: 8, followerCoordinate: 10, leaderCoordinate: 9,
                                        offset: 0, scale: 1)]
        var initial = SteelState(model: model)
        initial.qd = [2, 2, 2, 0, 0, 2, 0, 0, 0, 2]
        for (cfm, sequenced): (Float, Bool) in [(0, false), (1, false), (1, true)] {
            var options = SteelOptions()
            options.cfm = cfm
            options.angularDamping = 0
            options.iterations = 1
            options.velocityIterations = 0
            let input = try ColoredSceneInput(name: "constraint mixing", model: model, state: initial, options: options,
                                             frameDuration: 0.01, substeps: 1)
            let packed = try ColoredScenePacker.pack(input, capacities: nil, sequenced: sequenced)
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            try solver.advance(frames: 1, substeps: 1, dt: 0.01)
            var state = initial
            solver.download(into: &state)
            // Unit response. The position stop and brake target zero, and both free-body caps target one.
            let step = 1 / (1 + cfm)
            XCTAssertEqual(state.qd[0], 2 - 2 * step, accuracy: 1e-5)
            XCTAssertEqual(state.qd[1], 2 - 2 * step, accuracy: 1e-5)
            XCTAssertEqual(state.qd[2], 2 - step, accuracy: 1e-5)
            XCTAssertEqual(state.qd[5], 2 - step, accuracy: 1e-5)
            // The mimic links a two-kilogram parent axis to a one-kilogram child axis.
            let mimicImpulse = 2 / (1.5 + cfm)
            XCTAssertEqual(state.qd[8], 0.5 * mimicImpulse, accuracy: 1e-5)
            XCTAssertEqual(state.qd[9], 2 - mimicImpulse, accuracy: 1e-5)
        }
    }

    func testMaskedResetRefreshesTheMassFactorsOfItsPlane() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let arm = SteelArticulation(bodies: [body, body], joints: [
            SteelJoint(type: .revolute, parent: -1, child: 0),
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(1, 0, 0))
        ])
        var model = SteelModel(articulations: [arm, arm], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.q = [0, 1, 0, 1]
        state.qd = [0, radialRate, 0, radialRate]
        var options = SteelOptions()
        options.massMatrixInterval = 100
        var input = try ColoredSceneInput(name: "two radial sliders", model: model, state: state, options: options, frameDuration: Double(dt), substeps: 1)
        input.localWorldCount = 2
        input.bodies[2].world = 1
        input.bodies[3].world = 1
        let scene = try ColoredScenePacker.pack(input)
        let solver = try ColoredSolver(scene: scene, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try solver.advance(frames: 1, substeps: 1, dt: dt)
        try solver.resetHistory(worldMask: [true, false, false])
        state.appliedTau = [3, 0, 3, 0]
        try solver.uploadControls(state)
        try solver.advance(frames: 1, substeps: 1, dt: dt)
        solver.download(into: &state)
        let newRadius = 1 + radialRate * dt
        // History is per batch plane, so both local worlds refresh their factor.
        XCTAssertEqual(state.qd[0], 3 * dt / (2 + newRadius * newRadius), accuracy: 1e-6)
        XCTAssertEqual(state.qd[2], 3 * dt / (2 + newRadius * newRadius), accuracy: 1e-6)
    }

    func testRefreshCadenceWithChangingLeverAndExternalTorque() throws {
        let (solver, initial) = try fixture(interval: 2)
        for kickAt in [1, 2] {
            try solver.upload(initial)
            try solver.advance(frames: kickAt, substeps: 1, dt: dt)
            var state = initial
            state.appliedTau[0] = 3
            try solver.uploadControls(state)
            try solver.advance(frames: 1, substeps: 1, dt: dt)
            solver.download(into: &state)
            let heldRadius = kickAt == 1 ? 1 : 1 + Float(kickAt) * dt * radialRate
            XCTAssertEqual(state.qd[0], dt * 3 / (2 + heldRadius * heldRadius), accuracy: 2e-5)
        }
    }

    func testOffCadenceContactUsesCurrentJacobianWithCachedMass() throws {
        let (solver, initial) = try fixture(interval: 8, obstacle: true)
        try solver.advance(frames: 2, substeps: 1, dt: dt)
        var state = initial
        solver.download(into: &state)
        // Unit normal (0.6, 0.8) gives J = [0.8 * current radius, 0.6].
        // The skipped factor still has the previous angular inertia, 2 + 1².
        let angularJ: Float = 0.8 * (1 + dt * radialRate)
        let impulse = (0.6 * radialRate) / (angularJ * angularJ / 3 + 0.36)
        XCTAssertEqual(state.qd[0], -impulse * angularJ / 3, accuracy: 0.002)
        XCTAssertEqual(state.qd[1], radialRate - 0.6 * impulse, accuracy: 0.002)
    }

    func testChangingInertiaRefreshesBeforeScheduledStep() throws {
        let (solver, initial) = try fixture(interval: 8)
        try solver.advance(frames: 1, substeps: 1, dt: dt)
        var change = SteelJointDOFUpdate()
        change.armature = 2
        try solver.updateJointDOF(0, change)
        var state = initial
        state.appliedTau[0] = 3
        try solver.uploadControls(state)
        try solver.advance(frames: 1, substeps: 1, dt: dt)
        solver.download(into: &state)
        let radius: Float = 1 + dt * radialRate
        XCTAssertEqual(state.qd[0], dt * 3 / (4 + radius * radius), accuracy: 2e-5)
    }

    func testUnifiedThreeLevelCadenceFreeBodyRestingAndGuardrails() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let box = SteelBody(mass: 1, inertia: F3(repeating: 0.1), shape: .box(F3(repeating: 0.1)), friction: 0.5)
        var model = SteelModel(articulations: [SteelArticulation(bodies: [box], joints: [SteelJoint(type: .free, parent: -1, child: 0)])],
                               worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        var initial = SteelState(model: model)
        initial.q[2] = 0.25 // drop from 0.25m onto ground (resting COM z = 0.10m)

        func runBox(collisionInterval: Int?, prepareInterval: Int) throws -> Float {
            var options = SteelOptions()
            options.prepareInterval = prepareInterval
            options.iterations = 8
            options.velocityIterations = 0
            let input = try ColoredSceneInput(name: "box drop", model: model, state: initial, options: options,
                                              frameDuration: 1.0 / 60.0, substeps: 4)
            let packed = try ColoredScenePacker.pack(input)
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
            solver.collisionInterval = collisionInterval
            XCTAssertEqual(solver.effectiveCollisionInterval, collisionInterval ?? 4)
            XCTAssertEqual(solver.effectivePrepareInterval, min(prepareInterval, solver.effectiveCollisionInterval))
            try solver.advance(frames: 45, substeps: 4, dt: 1.0 / 240.0)
            var out = initial
            solver.download(into: &out)
            XCTAssertTrue(out.q.allSatisfy { $0.isFinite })
            XCTAssertTrue(out.qd.allSatisfy { $0.isFinite })
            return out.q[2]
        }

        let zRef = try runBox(collisionInterval: 4, prepareInterval: 1)
        let zPrep2 = try runBox(collisionInterval: 4, prepareInterval: 2)
        let zPrep4 = try runBox(collisionInterval: 4, prepareInterval: 4)
        let zCol2 = try runBox(collisionInterval: 2, prepareInterval: 2)
        XCTAssertEqual(zRef, 0.1, accuracy: 0.015)
        XCTAssertEqual(zPrep2, zRef, accuracy: 0.01)
        XCTAssertEqual(zPrep4, zRef, accuracy: 0.015)
        XCTAssertEqual(zCol2, zRef, accuracy: 0.01)

        // Guardrail: contact compliance automatically falls back effectivePrepareInterval to 1.
        var complOptions = SteelOptions()
        complOptions.prepareInterval = 4
        complOptions.contactCompliance = true
        let complInput = try ColoredSceneInput(name: "box compl", model: model, state: initial, options: complOptions,
                                               frameDuration: 1.0 / 60.0, substeps: 4)
        let complPacked = try ColoredScenePacker.pack(complInput)
        let complSolver = try ColoredSolver(scene: complPacked, device: device, keepsGPUWarm: false)
        XCTAssertEqual(complSolver.effectivePrepareInterval, 1)
    }
}

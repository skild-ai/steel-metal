// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Scene
import XCTest
@testable import Solver

final class SteelForceObservablesTests: XCTestCase {
    private let dt: Float = 1 / 120

    private func forceOutputs(
        model: SteelModel, initial: SteelState, options: SteelOptions
    ) throws -> [[SteelContactForce]] {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let serial = try SteelMetalSolver(model: model, options: options, device: device)
        serial.upload(initial)
        try serial.run(steps: 1, dt: dt)
        let coloredInput = try ColoredSceneInput(
            name: "Force outputs", model: model, state: initial, options: options,
            frameDuration: Double(dt), substeps: 1)
        let colored = try ColoredSolver(scene: ColoredScenePacker.pack(coloredInput), device: device, keepsGPUWarm: false)
        let commands = try colored.step()
        commands.waitUntilCompleted()
        if let error = commands.error { throw error }
        try colored.checkCapacity()
        return [serial.contactForces(), colored.contactForces()]
    }

    func testIndexedExternalForcesKeepInactiveAndUnusedInputSlotsAtZero() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none)
        let joint = SteelJoint(type: .free, parent: -1, child: 0, armature: 0)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [joint])], worlds: 1, gravity: .zero)
        model.contactBodyOfShape = [0, -1]
        model.groundEnabled = false
        var options = SteelOptions()
        options.contactGapGate = 0
        options.observables = [.contactForce]
        var initial = SteelState(model: model)
        initial.qd[2] = -1
        let solver = try SteelMetalSolver(model: model, options: options)
        solver.upload(initial)
        var stream = RigidContactStream(capacity: 4)
        for (feature, z) in [(Int32(11), Float(1)), (22, 0)] {
            stream.append(.init(shapeA: 0, shapeB: 1, worldIndex: 0, feature: feature, pointA: F3(0, 0, z),
                                thicknessA: 0, pointB: .zero, thicknessB: 0, normal: F3(0, 0, -1), friction: 0),
                          material: .init(restitution: 0))
        }
        try solver.run(steps: 1, dt: 0.01, contacts: stream)
        let wrenches = solver.contactForces(for: stream)
        XCTAssertEqual(wrenches.count, 4)
        XCTAssertEqual(wrenches[1].force.z, 100, accuracy: 0.02)
        for i in [0, 2, 3] { XCTAssertEqual(wrenches[i], .init()) }
    }

    func testContactForceUsesPointAndSideBeforeIntegration() throws {
        let shape = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.025), friction: 0)
        let bodies = [Float(0), 0.05].map { x in
            SteelArticulation(bodies: [shape], joints: [
                SteelJoint(type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(x, 0, 0), rotation: Quat(real: 1, imag: .zero)), armature: 0)
            ])
        }
        var model = SteelModel(articulations: bodies, worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var initial = SteelState(model: model)
        initial.qd[0] = 2
        initial.qd[6] = -1
        var options = SteelOptions()
        options.velocityIterations = 0
        options.massMatrixRelativeLoad = 0  // exact Newton values: unloaded H
        options.frictionAnchorBeta = 0
        options.observables = [.contactForce]
        for contacts in try forceOutputs(model: model, initial: initial, options: options) {
            XCTAssertEqual(contacts.count, 1)
            let c = try XCTUnwrap(contacts.first)
            XCTAssertEqual(c.bodyA, 0)
            XCTAssertEqual(c.bodyB, 1)
            XCTAssertEqual(c.point.x, 0.025, accuracy: 1e-6)
            XCTAssertEqual(c.normal, F3(1, 0, 0))
            XCTAssertEqual(c.wrench.force.x, -1.5 / dt, accuracy: 5e-4)
            XCTAssertEqual(c.wrench.torque, .zero)
        }
    }

    func testRotatedFreeArmatureSharesImpactMomentumInAnchorAxes() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.025), friction: 0)
        let orientations = [Quat(angle: .pi / 2, axis: F3(0, 0, 1)), Quat(real: 1, imag: .zero)]
        let roots = orientations.enumerated().map { i, q in
            SteelArticulation(bodies: [body], joints: [
                SteelJoint(type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(Float(i) * 0.05, 0, 0), rotation: q), armature: 0)
            ])
        }
        var model = SteelModel(articulations: roots, worlds: 1, gravity: .zero)
        model.groundEnabled = false
        // Native SteelJoint places its free-root spawn pose in q. Newton imports can
        // additionally supply a fixed, rotated joint_X_p basis.
        model.jointXp[0].rotation = orientations[0]
        model.armature[0] = 1
        model.armature[1] = 3
        var state = SteelState(model: model)
        state.qd[1] = -1 // first root approaches along world +X, its negative local Y
        var options = SteelOptions()
        options.velocityIterations = 0
        options.frictionAnchorBeta = 0
        options.observables = [.contactForce]
        for contacts in try forceOutputs(model: model, initial: state, options: options) {
            let contact = try XCTUnwrap(contacts.first)
            // Effective masses along world X are 1+3 and 1; the plastic impulse is 4/5.
            XCTAssertEqual(contact.wrench.force.x * dt, -0.8, accuracy: 2e-5)
        }
    }

    func testCPUChildCOMWrenchAcceleratesTheHinge() throws {
        let base = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let tip = SteelBody(mass: 2, inertia: F3(repeating: 2), com: F3(0.5, 0, 0))
        let chain = SteelArticulation(bodies: [base, tip], joints: [
            SteelJoint(type: .revolute, parent: -1, child: 0, axis: F3(0, 0, 1), armature: 0),
            SteelJoint(type: .fixed, parent: 0, child: 1,
                       parentAnchor: Transform(position: F3(0.5, 0, 0), rotation: Quat(real: 1, imag: .zero)))
        ])
        var model = SteelModel(articulations: [chain], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.bodyWrenches = [0, 0, 0, 0, 0, 0, 0, 6, 0, 0, 0, 4]
        let solver = SteelCPUSolver(model: model, options: SteelOptions())
        try solver.stepChecked(&state, dt: dt)
        // Inertia about the hinge is 1 + 2 + 2*1². Applied moment is 6*1 + 4.
        XCTAssertEqual(state.qd[0], 2 * dt, accuracy: 2e-6)
        state.bodyWrenches.removeLast()
        XCTAssertThrowsError(try solver.stepChecked(&state, dt: dt))
        state.bodyWrenches.append(.infinity)
        XCTAssertThrowsError(try solver.stepChecked(&state, dt: dt))
    }

    func testColoredForceObservationsAreWorldLocalAndResetWithThePlane() throws {
        let bodies = [SteelBody(mass: 2, inertia: F3(repeating: 1)),
                      SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.025))]
        let fixed = SteelArticulation(bodies: [bodies[0]], joints: [SteelJoint(type: .fixed, parent: -1, child: 0)])
        let free = SteelArticulation(bodies: [bodies[1]], joints: [
            SteelJoint(type: .free, parent: -1, child: 0,
                parentAnchor: Transform(position: F3(0, 0, 0.025), rotation: Quat(real: 1, imag: .zero)),
                armature: 0)
        ])
        let model = SteelModel(articulations: [fixed, free], worlds: 1, gravity: F3(0, 0, -10))
        var options = SteelOptions()
        options.observables = [.contactForce]
        let input = try ColoredSceneInput(
            name: "Independent observations", model: model, state: SteelState(model: model), options: options,
            frameDuration: Double(dt), substeps: 1)
        let scene = try ColoredScenePacker.pack(input)
        let solver = try ColoredSolver(
            scene: scene, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false, batchWorlds: 2)
        XCTAssertTrue(solver.contactForces().isEmpty)
        let command = try solver.step()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
        XCTAssertEqual(solver.contactForces().map(\.world), [0, 1])
        try solver.reset(worlds: [0: scene])
        XCTAssertEqual(solver.contactForces().map(\.world), [1])
    }

}

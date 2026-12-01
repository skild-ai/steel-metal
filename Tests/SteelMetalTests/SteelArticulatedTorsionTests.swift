// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import SteelCore
import XCTest
@testable import SteelMetal

final class SteelArticulatedTorsionTests: XCTestCase {
    /// Two unit masses at a shared COM, with a fixed child: translation mass and spin inertia are both two.
    private func spin(response: SteelSolverConfiguration, patches: Bool, sliding: Bool, gap: Float = 0, velocityIterations: Int = 0, restitution: Float = 0, warmStart: Bool = false) throws -> (Float, Int) {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let modelArt = SteelArticulation(bodies: [body, body], joints: [
            .init(type: .free, parent: -1, child: 0, armature: 0),
            .init(type: .fixed, parent: 0, child: 1)])
        var model = SteelModel(articulations: [modelArt], worlds: 1, gravity: F3(0, 0, -10))
        model.groundEnabled = false
        model.contactBodyOfShape = [1, -1]
        model.contactShapeTorsionRadius = [0, 0.2]
        var settings = SteelOptions.newtonSteel
        settings.iterations = 12
        settings.angularDamping = 0
        settings.velocityIterations = velocityIterations
        settings.frictionAnchorBeta = patches ? 0.2 : 0
        settings.contactWarmStart = warmStart
        let solver = try SteelMetalSolver(model: model, options: settings, configuration: response, contactStorage: .externalOnly)
        var state = SteelState(model: model)
        state.qd[0] = sliding ? 5 : 0
        state.qd[5] = 3
        if restitution > 0 { state.qd[2] = -1 }
        solver.upload(state)
        var stream = RigidContactStream(capacity: 2)
        // Coincident witnesses with distinct feature identities must share a single spin budget.
        for feature: Int32 in [0, 1] {
            stream.append(RigidContactRecord(shapeA: 0, shapeB: 1, worldIndex: 0, feature: feature,
                pointA: .zero, thicknessA: 0, pointB: F3(0, 0, -gap), thicknessB: 0,
                normal: F3(0, 0, -1), friction: 0.5), material: .init(restitution: restitution, staticFriction: 0.5))
        }
        try solver.run(steps: 1, dt: 0.01, contacts: stream)
        solver.download(into: &state)
        return (state.qd[5], solver.debugSnapshot().rowTypes.filter { $0 == 14 }.count)
    }

    func testCoplanarWitnessesShareOneSlidingAndSpinBudget() throws {
        for response in [SteelSolverConfiguration.immediate, .propagation] {
            for patches in [false, true] {
                for warmStart in [false, true] {
                    let supported = try spin(response: response, patches: patches, sliding: false, warmStart: warmStart)
                    XCTAssertEqual(supported.1, 1)
                    // radius * friction * m*g*dt / I = .01 rad/s.
                    XCTAssertEqual(supported.0, 2.99, accuracy: 0.0002)
                    let sliding = try spin(response: response, patches: patches, sliding: true, warmStart: warmStart)
                    XCTAssertEqual(sliding.1, 1)
                    XCTAssertEqual(sliding.0, 3, accuracy: 0.0002)
                }
            }
        }
    }

    func testColoredWarmStartRetainsTheArticulatedSpinBudget() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.1), friction: 0.5)
        let art = SteelArticulation(bodies: [body, body], joints: [
            .init(type: .free, parent: -1, child: 0, armature: 0),
            .init(type: .fixed, parent: 0, child: 1),
        ])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(0, 0, -10))
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.q[2] = 0.1
        state.qd[5] = 3
        var options = SteelOptions.newtonSteel
        options.angularDamping = 0
        options.iterations = 12
        for warm in [false, true] {
            options.contactWarmStart = warm
            var input = try ColoredSceneInput(name: "supported spin", model: model, state: state, options: options,
                                              frameDuration: 0.01, substeps: 1)
            input.shapes.removeAll { $0.body == 0 }
            var floor = ColoredSceneInput.plane(friction: 0.5)
            floor.torsionRadius = 0.2
            input.shapes.append(floor)
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            for _ in 0..<8 {
                let command = try solver.step()
                command.waitUntilCompleted()
                if let error = command.error { throw error }
            }
            try solver.checkCapacity()
            // radius × friction × mass × gravity × duration / spin inertia = 0.08 rad/s.
            XCTAssertEqual(try solver.bodyTwists(world: 0)[1].angular.z, 2.92, accuracy: 0.002,
                           warm ? "warm contacts" : "cold contacts")
        }
    }

    func testVelocityPassKeepsTouchingSpinAndRefundsSpeculativeRebound() throws {
        for patches in [false, true] {
            let retained = try spin(response: .immediate, patches: patches, sliding: false,
                                    velocityIterations: 4, restitution: 0.5)
            let retired = try spin(response: .immediate, patches: patches, sliding: false,
                                   gap: 5e-6, velocityIterations: 4, restitution: 0.5)
            XCTAssertEqual(retained.1, 1)
            XCTAssertLessThan(retained.0, 2.95)
            XCTAssertEqual(retired.1, 1)
            XCTAssertEqual(retired.0, 3, accuracy: 2e-5)
        }
    }

    func testFreeBodyUsesSpecificCompoundAndStaticShapesForAngularFriction() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [.init(type: .free, parent: -1, child: 0)])],
                               worlds: 1, gravity: F3(0, 0, -10))
        model.groundEnabled = false
        model.contactBodyOfShape = [0, 0, -1, -1]
        model.contactShapeAngularFriction = [.zero, SIMD2(0.1, 0), .zero, SIMD2(0.2, 0)]
        var options = SteelOptions.newtonSteel
        options.angularDamping = 0
        for (moving, fixed, coefficient) in [(0, 2, Float(0)), (1, 2, 0.1), (1, 3, 0.2)] {
            var stream = RigidContactStream(capacity: 1)
            stream.append(RigidContactRecord(shapeA: Int32(moving), shapeB: Int32(fixed), worldIndex: 0, feature: 0,
                pointA: .zero, thicknessA: 0, pointB: .zero, thicknessB: 0, normal: F3(0, 0, -1), friction: 0.5),
                material: .init(restitution: 0, staticFriction: 0.5))
            let gpu = try SteelMetalSolver(model: model, options: options, contactStorage: .externalOnly)
            let cpu = SteelCPUSolver(model: model, options: options, contactStorage: .externalOnly)
            var state = SteelState(model: model)
            state.qd[5] = 3
            gpu.upload(state)
            try gpu.run(steps: 1, dt: 0.01, contacts: stream)
            try cpu.step(&state, contacts: stream, dt: 0.01)
            var observed = state
            gpu.download(into: &observed)
            XCTAssertEqual(state.qd[5], 3 - coefficient * 0.1, accuracy: 2e-5)
            XCTAssertEqual(observed.qd[5], state.qd[5], accuracy: 2e-5)
        }
    }

    /// A persistent friction patch that touches both a torsion-enabled shape and a zero-radius
    /// shape separates them cleanly without raising a material error.
    func testColoredMixedPatchSupportsTorsionWithoutError() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        func run(torsionRadius: Double) throws -> Float {
            let body = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.1), friction: 0.5)
            let art = SteelArticulation(bodies: [body, body], joints: [
                .init(type: .free, parent: -1, child: 0, armature: 0),
                .init(type: .fixed, parent: 0, child: 1)])
            var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(0, 0, -10))
            model.groundEnabled = false
            var state = SteelState(model: model)
            state.q[2] = 0.1 - 1e-5
            state.qd[5] = 3
            var options = SteelOptions.newtonSteel
            options.angularDamping = 0
            options.frictionAnchorBeta = 0.2
            var input = try ColoredSceneInput(name: "mixed patch", model: model, state: state, options: options,
                                              frameDuration: 0.01, substeps: 1)
            input.shapes.removeAll { $0.body == 0 }
            let marked = try XCTUnwrap(input.shapes.firstIndex { $0.body == 1 })
            var unmarkedPos = input.shapes[marked]
            var unmarkedNeg = input.shapes[marked]
            input.shapes[marked].torsionRadius = torsionRadius
            input.shapes[marked].pose.position.z -= 1e-4
            unmarkedPos.pose.position.x += 0.02
            unmarkedNeg.pose.position.x -= 0.02
            input.shapes.append(unmarkedPos)
            input.shapes.append(unmarkedNeg)
            input.shapes.append(ColoredSceneInput.plane(friction: 0.5))
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            for _ in 0..<4 {
                let cmd = try solver.step()
                cmd.waitUntilCompleted()
                if let error = cmd.error { throw error }
            }
            try solver.checkCapacity()
            return try solver.bodyTwists(world: 0)[1].angular.z
        }
        let plain = try run(torsionRadius: 0)
        let withTorsion = try run(torsionRadius: 0.2)
        XCTAssertLessThan(withTorsion, plain - 0.01, "expected torsion to damp spin beyond plain (\(plain)), got \(withTorsion)")
    }

    /// Dense same-articulation self-contacts support torsion rows without rejecting the scene.
    func testColoredDenseSelfContactSupportsTorsionWithoutError() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        func run(torsionRadius: Double) throws -> Float {
            let base = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.1), friction: 0.5)
            let top = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.1), friction: 0.5)
            var j0 = SteelJoint(type: .fixed, parent: -1, child: 0)
            j0.parentAnchor = Transform(position: F3(0, 0, 0.1), rotation: Quat(ix: 0, iy: 0, iz: 0, r: 1))
            var j1 = SteelJoint(type: .prismatic, parent: 0, child: 1)
            j1.axis = F3(0, 0, 1)
            j1.parentAnchor = Transform(position: F3(0, 0, 0.2), rotation: Quat(ix: 0, iy: 0, iz: 0, r: 1))
            var j2 = SteelJoint(type: .revolute, parent: 1, child: 2)
            j2.axis = F3(0, 0, 1)
            let carrier = SteelBody(mass: 0.1, inertia: F3(repeating: 0.1))
            let art = SteelArticulation(bodies: [base, carrier, top], joints: [j0, j1, j2])
            var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(0, 0, -10))
            model.groundEnabled = false
            var state = SteelState(model: model)
            state.q[0] = -1e-5
            state.qd[1] = 3
            var options = SteelOptions.newtonSteel
            options.angularDamping = 0
            options.iterations = 12
            var input = try ColoredSceneInput(name: "dense self torsion", model: model, state: state, options: options,
                                              frameDuration: 0.01, substeps: 1)
            for i in input.shapes.indices where input.shapes[i].body == 2 {
                input.shapes[i].torsionRadius = torsionRadius
            }
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            for _ in 0..<4 {
                let cmd = try solver.step()
                cmd.waitUntilCompleted()
                if let error = cmd.error { throw error }
            }
            try solver.checkCapacity()
            return try solver.bodyTwists(world: 0)[2].angular.z
        }
        let plain = try run(torsionRadius: 0)
        let withTorsion = try run(torsionRadius: 0.2)
        XCTAssertLessThan(withTorsion, plain - 0.01, "expected dense self-contact torsion to damp spin beyond plain (\(plain)), got \(withTorsion)")
    }

    func testOpenPointContactHasNoTorsion() throws {
        let open = try spin(response: .immediate, patches: false, sliding: false, gap: 0.001)
        XCTAssertEqual(open.1, 0)
        XCTAssertEqual(open.0, 3, accuracy: 0.0001)
    }
}

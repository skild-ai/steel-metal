// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

final class SteelDampingTests: XCTestCase {
    func testChangingRootDragRefreshesCachedMass() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let body = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
            joints: [SteelJoint(type: .free, parent: -1, child: 0, armature: 0)])
        var model = SteelModel(articulations: [body, body], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var options = SteelOptions()
        options.angularDamping = 0
        options.massMatrixInterval = 100
        for metal in [false, true] {
            var state = SteelState(model: model)
            state.qd[5] = 4
            if metal {
                let gpu = try SteelMetalSolver(
                    model: model, options: options,
                    capacity: SteelCapacity(maxRowsPerWorld: 16))

                gpu.upload(state)
                try gpu.run(steps: 1, dt: 1 / 60)
                gpu.options.angularDamping = 3
                for _ in 0..<2 {
                    try gpu.run(steps: 1, dt: 1 / 60)
                }
                gpu.download(into: &state)
            } else {
                let cpu = SteelCPUSolver(model: model, options: options)
                try cpu.stepChecked(&state, dt: 1 / 60)
                cpu.options.angularDamping = 3
                for _ in 0..<2 { try cpu.stepChecked(&state, dt: 1 / 60) }
            }
            XCTAssertEqual(state.qd[5], 4 * exp(-6.0 / 60), accuracy: 3e-5)
        }
    }

    func testAngularDragDoesNotAccelerateCompositeCOM() throws {
        try checkAngularDragCOM(strong: false)
    }

    func testStrongMixedDragMomentumAccuracy() throws {
        try checkAngularDragCOM(strong: true)
    }

    private func checkAngularDragCOM(strong: Bool) throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let assembly = SteelArticulation(
            bodies: [
                SteelBody(mass: 0.01, inertia: F3(repeating: 0.01)),
                SteelBody(mass: 100, inertia: F3(repeating: 0.01)),
            ],
            joints: [
                SteelJoint(type: .free, parent: -1, child: 0, armature: 0),
                SteelJoint(
                    type: .fixed, parent: 0, child: 1,
                    parentAnchor: Transform(position: F3(10, 0, 0), rotation: Quat(real: 1, imag: .zero))),
            ])
        let dummy = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
            joints: [SteelJoint(type: .free, parent: -1, child: 0, armature: 0)])
        let cases: [(Bool, Float, Float)] =
            strong
            ? [(false, 600, 3), (true, 3, 600)]
            : [(false, 0, 0), (false, 3, 0), (true, 3, 0)]
        for (authored, drag, linear) in cases {
            var model = SteelModel(articulations: [assembly, dummy], worlds: 1, gravity: .zero)
            model.groundEnabled = false
            model.authoredAngularDamping = authored ? drag : 0
            model.authoredLinearDamping = linear
            var options = SteelOptions()
            options.angularDamping = authored ? 0 : drag
            options.iterations = 0
            options.velocityIterations = 0
            var initial = SteelState(model: model)
            // Slow rotation separates the drag defect from H02's nonlinear
            // integration error. The zero-drag control must pass these gates.
            initial.qd[1] = -0.4 * 100 * 10 / 100.01
            initial.qd[5] = 0.4
            let reader = SteelCPUSolver(model: model, options: options)
            func measure(_ state: SteelState) -> (Float, F3) {
                reader.updateBodyMotion(state)
                var energy: Float = 0, momentum = F3.zero
                for b in 0..<2 {
                    let motion = reader.bodyV[b]
                    let v = motion.lin + cross(motion.ang, reader.bodyComWorld[b] - reader.articulationOrigin[0])
                    let w = reader.bodyQ[b].rotation.inverse.act(motion.ang)
                    energy += 0.5 * (model.bodyMass[b] * dot(v, v) + dot(w, model.bodyInertia[b] * w))
                    momentum += model.bodyMass[b] * v
                }
                return (energy, momentum)
            }
            let before = measure(initial)
            for metal in [false, true] {
                var state = initial
                if metal {
                    let gpu = try SteelMetalSolver(
                        model: model, options: options,
                        capacity: SteelCapacity(maxRowsPerWorld: 16))

                    gpu.upload(state)
                    try gpu.run(steps: 1, dt: 1 / 240)
                    gpu.download(into: &state)
                } else {
                    try SteelCPUSolver(model: model, options: options).stepChecked(&state, dt: 1 / 240)
                }
                let after = measure(state)
                print(
                    "ANGULAR_DRAG_COM mode=\(metal ? "metal" : "cpu") authored=\(authored) drag=\(drag) linear=\(linear) energyBefore=\(before.0) after=\(after.0) momentumError=\(length(after.1-before.1))"
                )
                XCTAssertLessThanOrEqual(after.0, before.0 * 1.001)
                XCTAssertLessThan(length(after.1 - before.1), 0.01)
            }
        }
    }

    func testLinearDragPreservesStaticContactReaction() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let ball = SteelSystemTests.freeSphere(
            radius: 0.1, mass: 2,
            friction: 0, restitution: 0, at: F3(0, 0, 0.1))
        let dummy = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
            joints: [SteelJoint(type: .free, parent: -1, child: 0, armature: 0)])
        for drag: Float in [0, 3, 600] {
            var model = SteelModel(articulations: [ball, dummy], worlds: 1)
            model.authoredLinearDamping = drag
            var options = SteelOptions()
            options.angularDamping = 0
            options.contactRegularization = 0
            for metal in [false, true] {
                let gpu =
                    metal
                    ? try SteelMetalSolver(
                        model: model, options: options,
                        capacity: SteelCapacity(maxRowsPerWorld: 16)) : nil

                let cpu = gpu == nil ? SteelCPUSolver(model: model, options: options) : nil
                for rate: Float in [60, 120, 240] {
                    var state = SteelState(model: model)
                    let impulse: Float
                    if let gpu {
                        gpu.upload(state, resetSolverHistory: true)
                        try gpu.run(steps: 1, dt: 1 / rate)
                        gpu.download(into: &state)
                        impulse = gpu.debugSnapshot().positionImpulses[0]
                    } else {
                        try cpu!.stepChecked(&state, dt: 1 / rate)
                        impulse = cpu!.rows[0].lambda[0]
                    }
                    let context = "\(metal ? "metal" : "cpu") drag=\(drag) rate=\(rate)"
                    XCTAssertEqual(impulse * rate, 2 * 9.81, accuracy: 5e-4, context)
                    XCTAssertEqual(state.q[2], 0.1, accuracy: 3e-6, context)
                    XCTAssertEqual(state.qd[2], 0, accuracy: 3e-5, context)
                }
            }
        }
    }

    func testCOMDragOnOffsetRotorIsPassiveAndConverges() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let rotor = SteelArticulation(
            bodies: [body],
            joints: [
                SteelJoint(
                    type: .revolute,
                    parent: -1, child: 0,
                    childAnchor: Transform(position: F3(-1, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 0, 1), armature: 0)
            ])
        let dummy = SteelArticulation(
            bodies: [body],
            joints: [
                SteelJoint(
                    type: .free,
                    parent: -1, child: 0, armature: 0)
            ])
        var model = SteelModel(articulations: [rotor, dummy], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.authoredLinearDamping = 3
        var options = SteelOptions()
        options.angularDamping = 0
        options.iterations = 0
        options.velocityIterations = 0
        for metal in [false, true] {
            let gpu =
                metal
                ? try SteelMetalSolver(
                    model: model, options: options,
                    capacity: SteelCapacity(maxRowsPerWorld: 16)) : nil

            for rate in [60, 120, 240] {
                var state = SteelState(model: model)
                state.qd[0] = 4
                let cpu = gpu == nil ? SteelCPUSolver(model: model, options: options) : nil
                gpu?.upload(state, resetSolverHistory: true)
                var previous: Float = 4, peakError: Float = 0
                for step in 1...rate / 2 {
                    if let gpu {
                        try gpu.run(steps: 1, dt: 1 / Float(rate))
                        gpu.download(into: &state)
                    } else {
                        try cpu!.stepChecked(&state, dt: 1 / Float(rate))
                    }
                    // H=I+m*l^2=2, C=r*m*l^2=3: angular decay is r/2.
                    let expected = Float(4 * exp(-1.5 * Double(step) / Double(rate)))
                    peakError = max(peakError, abs(state.qd[0] - expected))
                    XCTAssertGreaterThanOrEqual(state.qd[0], 0)
                    XCTAssertLessThanOrEqual(state.qd[0], previous)
                    previous = state.qd[0]
                }
                print("DAMPED_ROTOR mode=\(metal ? "metal" : "cpu") rate=\(rate) peakVelocityError=\(peakError)")
                XCTAssertLessThan(peakError, 2e-4)
            }
        }
    }

    func testLinearDragRetainsConstantForceResponse() throws {
        try checkBodyDragForceResponse(angular: false)
    }

    func testAngularDragRetainsConstantTorqueResponse() throws {
        try checkBodyDragForceResponse(angular: true)
    }

    private func checkBodyDragForceResponse(angular: Bool) throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let speeds: [Float] = [-4, 0, 4]
        let bodies = [Float(0.1), 1, 10].map { mass in
            SteelArticulation(
                bodies: [SteelBody(mass: mass, inertia: F3(repeating: mass))],
                joints: [SteelJoint(type: .free, parent: -1, child: 0, armature: 0)])
        }
        for drag: Float in [0, 3, 600] {
            for acceleration: Float in [0, -9.81] {
                var model = SteelModel(
                    articulations: bodies, worlds: speeds.count,
                    gravity: angular ? .zero : F3(0, 0, acceleration))
                model.groundEnabled = false
                model.authoredLinearDamping = angular ? 0 : drag
                model.authoredAngularDamping = angular ? drag : 0
                var options = SteelOptions()
                options.angularDamping = 0
                options.iterations = 0
                options.velocityIterations = 0
                var initial = SteelState(model: model)
                for w in speeds.indices {
                    for a in bodies.indices {
                        initial.qd[w * 18 + a * 6 + (angular ? 5 : 2)] = speeds[w]
                        if angular {
                            initial.appliedTau[w * 18 + a * 6 + 5] = model.bodyInertia[w * 3 + a].z * acceleration
                        }
                    }
                }
                for metal in [false, true] {
                    let gpu =
                        metal
                        ? try SteelMetalSolver(
                            model: model, options: options,
                            capacity: SteelCapacity(maxRowsPerWorld: 16)) : nil

                    let cpu = gpu == nil ? SteelCPUSolver(model: model, options: options) : nil
                    for rate: Float in [60, 120, 240] {
                        let h = 1 / rate
                        var state = initial
                        if let gpu {
                            gpu.upload(initial, resetSolverHistory: true)
                            try gpu.run(steps: 1, dt: h)
                            gpu.download(into: &state)
                        } else {
                            try cpu!.stepChecked(&state, dt: h)
                        }
                        for w in speeds.indices {
                            let decay = exp(-Double(drag) * Double(h))
                            let response = drag == 0 ? Double(h) : -expm1(-Double(drag) * Double(h)) / Double(drag)
                            let expected = Float(Double(speeds[w]) * decay + Double(acceleration) * response)
                            for a in bodies.indices {
                                let context =
                                    "\(metal ? "metal" : "cpu") drag=\(drag) rate=\(rate) g=\(acceleration) v=\(speeds[w]) body=\(a)"
                                // Existing relative mass-factor loading is 1e-5.
                                XCTAssertEqual(
                                    state.qd[w * 18 + a * 6 + (angular ? 5 : 2)], expected, accuracy: 5e-5, context)
                            }
                        }
                    }
                }
            }
        }
    }

    func testScalarKineticKickUsesDampedMassResponse() throws {
        let compiled = try SteelSceneCompiler.compile(from: SteelPassivePendulumTests.pendulum(links: 2, massRatio: 1), budget: .cpu)
        var model = compiled.model
        model.gravity = .zero
        model.authoredLinearDamping = 30
        model.authoredAngularDamping = 60
        var state = compiled.initialState
        state.qd = [7, -3, 4]
        let cpu = SteelCPUSolver(model: model)
        let h: Float = 0.02
        cpu.prepareStep(state, dt: h)
        let actual = cpu.vHat
        let reference = SteelCPUSolver(model: model)
        func acceleration(_ velocity: [Float]) -> [Float] {
            var sample = state
            sample.qd = velocity
            reference.qdWork = velocity
            reference.forwardKinematics(sample)
            reference.inverseDynamics(sample, dt: h)
            reference.computeTau(sample, dt: h)
            reference.massMatrix()
            reference.factorize()
            reference.solveInPlace(art: 0, &reference.tau, base: 0)
            return reference.tau
        }
        // Velocity reversal cancels quadratic inertial terms while retaining
        // the odd drag force, providing an independent force-kick target.
        let plus = acceleration(state.qd), minus = acceleration(state.qd.map { -$0 })
        for d in actual.indices {
            XCTAssertEqual(actual[d], state.qd[d] + 0.5 * h * (plus[d] - minus[d]), accuracy: 1e-5)
        }
    }

    private func spinningPairs(_ count: Int) -> PhysicsScene {
        var scene = PhysicsScene(name: "spinning mass pairs")
        scene.settings.rigidLinearDamping = 0
        scene.settings.rigidAngularDamping = 3
        let span: Float = 0.6, omega: Float = 0.4
        let center = 10 * span / 10.01
        for i in 0..<count {
            let a = scene.addBody(size: F3(1, 0.04, 0.04), density: 0.01 / 0.0016, friction: 0,
                                  position: F3(-center, Float(i), 2), velocity: F3(0, -omega * center, 0),
                                  collisionEnabled: false)
            let b = scene.addBody(size: F3(repeating: 0.2), density: 10 / 0.008, friction: 0,
                                  position: F3(span - center, Float(i), 2), velocity: F3(0, omega * (span - center), 0),
                                  collisionEnabled: false)
            scene.bodies[a].angularVelocity = F3(0, 0, omega)
            scene.bodies[b].angularVelocity = F3(0, 0, omega)
            scene.addJoint(SceneJoint(bodyA: a, bodyB: b, rA: F3(0.5, 0, 0), rB: F3(-0.1, 0, 0),
                                      stiffnessAng: .infinity, hingeAxis: F3(0, 0, 1)))
        }
        return scene
    }

    func testSpinningPairStartsWithStationaryCOM() throws {
        for scale in [1, 4] {
            let scene = spinningPairs(scale)
            let compiled = try SteelSceneCompiler.compile(from: scene, gravity: .zero)
            let model = compiled.model
            XCTAssertEqual(model.articulationCount, scale)
            XCTAssertEqual(model.dofCount, 7 * scale)
            XCTAssertEqual(model.authoredAngularDamping, 3)
            let reader = SteelCPUSolver(model: model)
            reader.updateBodyMotion(compiled.initialState)
            for art in 0..<scale {
                var momentum = F3.zero
                for b in 2 * art..<2 * art + 2 {
                    let motion = reader.bodyV[b]
                    let v = motion.lin + cross(motion.ang, reader.bodyComWorld[b] - reader.articulationOrigin[art])
                    momentum += model.bodyMass[b] * v
                }
                XCTAssertLessThan(length(momentum), 1e-5)
            }
        }
    }

    func testSpinningPairRetainsCOMWhileSpinDecays() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let compiled = try SteelSceneCompiler.compile(from: spinningPairs(2), gravity: .zero)
        let model = compiled.model
        let reader = SteelCPUSolver(model: model)
        func centers(_ state: SteelState) -> [F3] {
            reader.updateBodyMotion(state)
            return (0..<2).map { art in
                let a = 2 * art, b = a + 1
                return (model.bodyMass[a] * reader.bodyComWorld[a] + model.bodyMass[b] * reader.bodyComWorld[b])
                    / (model.bodyMass[a] + model.bodyMass[b])
            }
        }
        let initial = compiled.initialState, start = centers(initial)
        for metal in [false, true] {
            var state = initial, maximumDrift: Float = 0
            let gpu =
                metal
                ? try SteelMetalSolver(
                    model: model,
                    capacity: SteelCapacity(maxRowsPerWorld: 16)) : nil

            let cpu = gpu == nil ? SteelCPUSolver(model: model) : nil
            gpu?.upload(state)
            for _ in 0..<480 {
                if let gpu {
                    try gpu.run(steps: 1, dt: 1 / 240)
                    gpu.download(into: &state)
                } else {
                    try cpu!.stepChecked(&state, dt: 1 / 240)
                }
                let now = centers(state)
                for a in start.indices { maximumDrift = max(maximumDrift, length(now[a] - start[a])) }
            }
            print("DRAG_PAYLOAD mode=\(metal ? "metal" : "cpu") maxCOMDrift=\(maximumDrift)")
            XCTAssertLessThan(maximumDrift, 0.001)
            for b in 0..<model.bodyCount { XCTAssertLessThan(length(reader.bodyV[b].ang), 0.2) }
        }
    }
}

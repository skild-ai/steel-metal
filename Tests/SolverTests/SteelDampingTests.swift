// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Solver

final class SteelDampingTests: XCTestCase {
    /// Newton damps the free root after integration: w *= 1 - rate * dt.
    /// A rate changed between steps applies from the next step.
    func testChangingRootDragAppliesFromTheNextStep() throws {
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
            XCTAssertEqual(state.qd[5], 4 * (1 - 3.0 / 60) * (1 - 3.0 / 60), accuracy: 3e-5)
        }
    }

    /// Authored body drag acts in the articulated solve, so on an assembly
    /// whose root is far from its COM it stays passive and keeps momentum.
    func testAuthoredDragDoesNotAccelerateCompositeCOM() throws {
        try checkAuthoredDragCOM(drag: 3, linear: 0, convergent: false)
    }

    /// One step whose linear drag removes 92% of the motion (rate * dt = 2.5).
    /// The drag time is exact for the linear law; the momentum it leaves is
    /// the pose update's truncation, second order in dt: halving the step
    /// quarters it (the measured ratio is 3.98).
    func testStrongMixedDragMomentumAccuracy() throws {
        try checkAuthoredDragCOM(drag: 3, linear: 600, convergent: true)
    }

    private static let offsetAssembly = SteelArticulation(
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

    private func offsetAssemblyModel(angular: Float, linear: Float) -> (SteelModel, SteelState) {
        let dummy = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
            joints: [SteelJoint(type: .free, parent: -1, child: 0, armature: 0)])
        var model = SteelModel(articulations: [Self.offsetAssembly, dummy], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.authoredAngularDamping = angular
        model.authoredLinearDamping = linear
        var initial = SteelState(model: model)
        // The root moves so the composite COM is at rest while it turns slowly.
        initial.qd[1] = -0.4 * 100 * 10 / 100.01
        initial.qd[5] = 0.4
        return (model, initial)
    }

    private func stepOnce(_ model: SteelModel, _ options: SteelOptions, _ initial: SteelState, metal: Bool,
                          dt: Float = 1 / 240, steps: Int = 1) throws -> SteelState {
        var state = initial
        if metal {
            let gpu = try SteelMetalSolver(model: model, options: options, capacity: SteelCapacity(maxRowsPerWorld: 16))
            gpu.upload(state)
            try gpu.run(steps: steps, dt: dt)
            gpu.download(into: &state)
        } else {
            let cpu = SteelCPUSolver(model: model, options: options)
            for _ in 0..<steps { try cpu.stepChecked(&state, dt: dt) }
        }
        return state
    }

    private func checkAuthoredDragCOM(drag: Float, linear: Float, convergent: Bool) throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        for (angular, linearRate) in [(Float(0), Float(0)), (drag, linear)] {
            let (model, initial) = offsetAssemblyModel(angular: angular, linear: linearRate)
            var options = SteelOptions()
            options.angularDamping = 0
            options.iterations = 0
            options.velocityIterations = 0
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
                let after = measure(try stepOnce(model, options, initial, metal: metal))
                let label = "metal \(metal) angular \(angular) linear \(linearRate)"
                let error = length(after.1 - before.1)
                XCTAssertLessThanOrEqual(after.0, before.0 * 1.001, label)
                if convergent && linearRate > 0 {
                    let half = measure(try stepOnce(model, options, initial, metal: metal, dt: 1 / 480, steps: 2))
                    XCTAssertLessThan(length(half.1 - before.1), 0.3 * error, label)
                } else {
                    XCTAssertLessThan(error, 0.01, label)
                }
            }
        }
    }

    /// The solver's fallback root rate is Newton's: it scales the free root's
    /// angular velocity by max(1 - rate * dt, 0) after the pose advances and
    /// leaves the root's linear velocity and pose alone. With the root far
    /// from the COM this moves the COM, as it does in Newton.
    func testFallbackRootDragScalesRootSpinAfterIntegration() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        for (rate, linear) in [(Float(3), Float(0)), (600, 3)] {
            let (model, initial) = offsetAssemblyModel(angular: 0, linear: linear)
            var options = SteelOptions()
            options.iterations = 0
            options.velocityIterations = 0
            for metal in [false, true] {
                options.angularDamping = 0
                let free = try stepOnce(model, options, initial, metal: metal)
                options.angularDamping = rate
                let damped = try stepOnce(model, options, initial, metal: metal)
                let scale = max(1 - rate / 240, 0)
                for i in 0..<7 { XCTAssertEqual(damped.q[i], free.q[i], accuracy: 1e-6, "metal \(metal) q[\(i)]") }
                for i in 0..<3 { XCTAssertEqual(damped.qd[i], free.qd[i], accuracy: 1e-5, "metal \(metal) v[\(i)]") }
                for i in 3..<6 { XCTAssertEqual(damped.qd[i], scale * free.qd[i], accuracy: 1e-6, "metal \(metal) w[\(i)]") }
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
                                // The tolerance covers float32 rounding of the mass factor.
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
        let cpu = SteelCPUSolver(model: model, options: SteelOptions())
        let h: Float = 0.02
        cpu.prepareStep(state, dt: h)
        let actual = cpu.vHat
        let reference = SteelCPUSolver(model: model, options: SteelOptions())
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
            let reader = SteelCPUSolver(model: model, options: SteelOptions())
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
        // The scene's authored drag only: Newton's fallback root rate moves
        // the COM of an offset root (testFallbackRootDragScalesRootSpinAfterIntegration).
        var options = SteelOptions()
        options.angularDamping = 0
        let reader = SteelCPUSolver(model: model, options: options)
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
                    model: model, options: options,
                    capacity: SteelCapacity(maxRowsPerWorld: 16)) : nil

            let cpu = gpu == nil ? SteelCPUSolver(model: model, options: options) : nil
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

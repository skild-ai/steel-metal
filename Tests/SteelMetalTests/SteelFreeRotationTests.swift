// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import SteelCore
@testable import SteelMetal

final class SteelFreeRotationTests: XCTestCase {
    func testFreeDriftPreservesEnergyAndWorldMomentum() throws {
        let principal = F3(0.001, 0.02, 0.0205)
        for speed: Float in [20, 100, 300] {
            for rate: Float in [60, 240] {
                let art = SteelArticulation(
                    bodies: [SteelBody(mass: 1, inertia: principal)],
                    joints: [SteelJoint(type: .free, parent: -1, child: 0)])
                var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
                model.groundEnabled = false
                var options = SteelOptions()
                options.angularDamping = 0
                let solver = SteelCPUSolver(model: model, options: options)
                var state = SteelState(model: model)
                state.qd[3] = speed
                state.qd[4] = speed / 5
                state.qd[5] = speed / 2
                let omega = F3(state.qd[3], state.qd[4], state.qd[5])
                let initialMomentum = principal * omega, initialEnergy = simd_dot(omega, principal * omega)
                let initial = state
                var peakEnergy: Float = 0, peakMomentum: Float = 0
                for _ in 0..<1000 {
                    try solver.stepChecked(&state, dt: 1 / rate)
                    let rotation = Quat(ix: state.q[3], iy: state.q[4], iz: state.q[5], r: state.q[6])
                    let omega = F3(state.qd[3], state.qd[4], state.qd[5])
                    let local = rotation.inverse.act(omega)
                    let momentum = rotation.act(principal * local)
                    peakMomentum = max(
                        peakMomentum, simd_length(momentum - initialMomentum) / simd_length(initialMomentum))
                    peakEnergy = max(peakEnergy, abs(simd_dot(local, principal * local) / initialEnergy - 1))
                }
                print("FREE_FLOW speed=\(speed) rate=\(rate) energy=\(peakEnergy) momentum=\(peakMomentum)")
                XCTAssertLessThan(peakEnergy, 0.002)
                XCTAssertLessThan(peakMomentum, 0.002)
                let gpu = try SteelMetalSolver(model: model, options: options)
                try gpu.uploadChecked(initial)
                var actual = initial
                var peakE: Float = 0, peakL: Float = 0
                for _ in 0..<10 {
                    try gpu.run(steps: 100, dt: 1 / rate)
                    gpu.download(into: &actual)
                    let rotation = Quat(ix: actual.q[3], iy: actual.q[4], iz: actual.q[5], r: actual.q[6])
                    let omega = F3(actual.qd[3], actual.qd[4], actual.qd[5])
                    let local = rotation.inverse.act(omega)
                    peakL = max(
                        peakL, length(rotation.act(principal * local) - initialMomentum) / length(initialMomentum))
                    peakE = max(peakE, abs(dot(local, principal * local) / initialEnergy - 1))
                }
                print("FREE_FLOW_GPU speed=\(speed) rate=\(rate) energy=\(peakE) momentum=\(peakL)")
                XCTAssertLessThan(peakE, 0.002)
                XCTAssertLessThan(peakL, 0.002)
            }
        }
    }
    func testPoseAndMomentumConvergeWithTimeStep() throws {
        let principal = F3(0.001, 0.02, 0.0205)
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: principal)],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var options = SteelOptions()
        options.angularDamping = 0
        var initial = SteelState(model: model)
        initial.qd[3] = 20
        initial.qd[4] = 4
        initial.qd[5] = 10
        func orientation(_ s: SteelState) -> Quat {
            Quat(ix: s.q[3], iy: s.q[4], iz: s.q[5], r: s.q[6])
        }
        func momentum(_ s: SteelState) -> F3 {
            let q = orientation(s), w = F3(s.qd[3], s.qd[4], s.qd[5])
            return q.act(principal * q.inverse.act(w))
        }
        // Independent double RK4 reference in body coordinates, without the
        // production predictor, factorization, or pose update.
        let inertia = SIMD3<Double>(0.001, 0.02, 0.0205)
        var w = SIMD3<Double>(20, 4, 10)
        var q = simd_quatd(real: 1, imag: .zero)
        func derivative(
            _ w: SIMD3<Double>, _ q: simd_quatd
        )
            -> (SIMD3<Double>, SIMD4<Double>)
        {
            (
                cross(inertia * w, w) / inertia,
                0.5 * (q * simd_quatd(real: 0, imag: w)).vector
            )
        }
        let h = 0.25 / 8192.0
        for _ in 0..<8192 {
            let a = derivative(w, q)
            let b = derivative(w + a.0 * h / 2, simd_quatd(vector: q.vector + a.1 * h / 2))
            let c = derivative(w + b.0 * h / 2, simd_quatd(vector: q.vector + b.1 * h / 2))
            let d = derivative(w + c.0 * h, simd_quatd(vector: q.vector + c.1 * h))
            let dw: SIMD3<Double> = a.0 + b.0 * 2.0 + c.0 * 2.0 + d.0
            let dq: SIMD4<Double> = a.1 + b.1 * 2.0 + c.1 * 2.0 + d.1
            w += dw * (h / 6)
            q = simd_quatd(vector: q.vector + dq * (h / 6)).normalized
        }
        let reference = Quat(vector: SIMD4<Float>(q.vector))
        for mode in ["cpu", "serial"] {
            var errors: [(Float, Float)] = []
            for rate in [120, 240, 480, 960] {
                var state = initial
                if mode == "cpu" {
                    let cpu = SteelCPUSolver(model: model, options: options)
                    for _ in 0..<(rate / 4) { try cpu.stepChecked(&state, dt: 1 / Float(rate)) }
                } else {
                    let gpu = try SteelMetalSolver(model: model, options: options)
                    gpu.upload(state)
                    try gpu.run(steps: rate / 4, dt: 1 / Float(rate))
                    gpu.download(into: &state)
                }
                let difference = reference.inverse * orientation(state)
                let pose = 2 * atan2(length(difference.imag), abs(difference.real))
                let angular = length(momentum(state) - momentum(initial)) / length(momentum(initial))
                errors.append((pose, angular))
            }
            print("gyro refinement \(mode): pose rad / relative momentum \(errors)")
            for i in 1..<errors.count {
                XCTAssertLessThan(errors[i].0, 0.7 * errors[i - 1].0, mode)
                XCTAssertLessThan(errors[i].1, 0.002, mode)
            }
            XCTAssertLessThan(errors.last!.0, 0.001, mode)
            XCTAssertLessThan(errors.last!.1, 0.02, mode)
        }
    }
    func testScaleArmatureFramesAndCachedMassRemainBounded() throws {
        let rotation = Quat(angle: 0.7, axis: normalize(F3(1, 2, 3)))
        var arts: [SteelArticulation] = []
        for scale: Float in [0.0001, 1, 10000] {
            arts.append(
                SteelArticulation(
                    bodies: [
                        SteelBody(
                            mass: scale,
                            inertia: scale * F3(0.001, 0.02, 0.0205), com: F3(0.2, -0.1, 0.3))
                    ],
                    joints: [
                        SteelJoint(
                            type: .free, parent: -1, child: 0,
                            parentAnchor: Transform(position: F3(0, 0, 3), rotation: rotation),
                            childAnchor: Transform(position: F3(-0.1, 0.2, 0), rotation: rotation.inverse),
                            armature: scale * 0.003)
                    ]))
        }
        // An articulated tree shares the dispatch and must keep its own path.
        arts.insert(
            SteelArticulation(
                bodies: [
                    SteelBody(mass: 1, inertia: F3(repeating: 1)),
                    SteelBody(mass: 1, inertia: F3(repeating: 1)),
                ],
                joints: [
                    SteelJoint(type: .free, parent: -1, child: 0),
                    SteelJoint(type: .revolute, parent: 0, child: 1),
                ]), at: 1)
        var model = SteelModel(articulations: arts, worlds: 2, gravity: .zero)
        model.groundEnabled = false
        let flows = model.freeRotationFlows.indices.filter { model.freeRotationFlows[$0] }
        XCTAssertEqual(flows, [0, 2, 3, 4, 6, 7])
        var options = SteelOptions()
        options.angularDamping = 0
        options.massMatrixInterval = 8
        let cpu = SteelCPUSolver(model: model, options: options)
        var initial = SteelState(model: model)
        for art in flows {
            let d = Int(model.articulationDofStart[art])
            initial.qd[d] = 2
            initial.qd[d + 3] = 100
            initial.qd[d + 4] = 20
            initial.qd[d + 5] = 50
        }
        func energies(_ state: SteelState) -> [Float] {
            let bodies = cpu.worldBodyStates(state)
            return flows.map { art in
                let j = Int(model.articulationJointStart[art])
                let b = Int(model.jointChild[j]), d = Int(model.jointQdStart[j]) + 3
                let w = bodies[b].pose.rotation.inverse.act(bodies[b].angularVelocity)
                let arm = F3(state.qd[d], state.qd[d + 1], state.qd[d + 2])
                return
                    (dot(w, model.bodyInertia[b] * w)
                    + model.armature[d] * dot(arm, arm)) / 2
            }
        }
        let before = energies(initial)
        for mode in ["cpu", "serial"] {
            var state = initial
            cpu.resetHistory()
            let gpu =
                mode == "cpu"
                ? nil
                : try SteelMetalSolver(
                    model: model,
                    options: options)
            gpu?.upload(initial)
            var peak: Float = 0
            for step in 0..<600 {
                // Exercise both cached factors and a changed timestep.
                let dt: Float = step < 300 ? 1 / 240 : 1 / 60
                if let gpu {
                    try gpu.run(steps: 1, dt: dt)
                    gpu.download(into: &state)
                } else {
                    try cpu.stepChecked(&state, dt: dt)
                }
                for (value, start) in zip(energies(state), before) {
                    peak = max(peak, abs(value / start - 1))
                    XCTAssertTrue(value.isFinite)
                }
            }
            XCTAssertLessThan(peak, 0.001, mode)
            print("gyro frames/armature/cache \(mode): energy error \(peak)")
        }
    }

    func testAppliedTorqueAndLinearForceAreRetained() throws {
        let art = SteelArticulation(
            bodies: [
                SteelBody(
                    mass: 2,
                    inertia: F3(0.001, 0.02, 0.0205))
            ],
            joints: [
                SteelJoint(type: .free, parent: -1, child: 0, armature: 0.003)
            ])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var options = SteelOptions()
        options.angularDamping = 0
        for mode in ["cpu", "serial"] {
            var state = SteelState(model: model)
            state.appliedTau[3] = 0.1
            state.appliedTau[0] = 2
            let cpu = SteelCPUSolver(model: model, options: options)
            if mode == "cpu" {
                for _ in 0..<240 { try cpu.stepChecked(&state, dt: 1 / 240) }
            } else {
                let gpu = try SteelMetalSolver(model: model, options: options)
                gpu.upload(state)
                try gpu.run(steps: 240, dt: 1 / 240)
                gpu.download(into: &state)
            }
            XCTAssertEqual(state.qd[3], 25, accuracy: 0.001, mode)
            XCTAssertEqual(state.qd[0], 2 / 2.003, accuracy: 0.0001, mode)
            XCTAssertEqual(state.qd[4], 0, accuracy: 1e-6, mode)
            XCTAssertEqual(state.qd[5], 0, accuracy: 1e-6, mode)
        }
    }

    func testDriftBudgetFailureIsExplicit() throws {
        XCTAssertNil(
            SteelFreeRotation.drift(inertia: F3(0.001, 0.02, 0.0205), velocity: F3(repeating: 1e20), dt: 1 / 60))
        var model = SteelModel(
            articulations: [
                SteelArticulation(
                    bodies: [SteelBody(mass: 1, inertia: F3(0.001, 0.02, 0.0205))],
                    joints: [SteelJoint(type: .free, parent: -1, child: 0)])
            ], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var initial = SteelState(model: model)
        initial.qd[3] = 1e20
        let cpu = SteelCPUSolver(model: model)
        var state = initial
        XCTAssertThrowsError(try cpu.stepChecked(&state, dt: 1 / 60))
        let gpu = try SteelMetalSolver(model: model)
        try gpu.uploadChecked(initial)
        XCTAssertThrowsError(try gpu.run(steps: 1, dt: 1 / 60))
    }

    func testNonprincipalTorqueChangesWorldMomentumByAppliedImpulse() throws {
        let parent = Quat(angle: 0.7, axis: normalize(F3(1, 2, 3)))
        let child = Quat(angle: -0.4, axis: normalize(F3(2, -1, 1)))
        let principal = F3(0.001, 0.02, 0.0205), armature: Float = 0.003
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: principal, com: F3(0.2, -0.1, 0.3))],
            joints: [
                SteelJoint(
                    type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(0, 0, 3), rotation: parent),
                    childAnchor: Transform(position: .zero, rotation: child), armature: armature)
            ])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var options = SteelOptions()
        options.angularDamping = 0
        var initial = SteelState(model: model)
        initial.qd[3] = 20
        initial.qd[4] = 4
        initial.qd[5] = 10
        let torque = F3(0.01, 0.03, -0.02)
        for k in 0..<3 { initial.appliedTau[3 + k] = torque[k] }
        let reader = SteelCPUSolver(model: model, options: options)
        func momentum(_ state: SteelState) -> F3 {
            let body = reader.worldBodyStates(state)[0]
            let local = body.pose.rotation.inverse.act(body.angularVelocity)
            return body.pose.rotation.act((principal + F3(repeating: armature)) * local)
        }
        let first = momentum(initial), dt: Float = 1 / 240
        for mode in ["cpu", "serial"] {
            var state = initial
            if mode == "cpu" {
                for _ in 0..<120 { try reader.stepChecked(&state, dt: dt) }
            } else {
                let gpu = try SteelMetalSolver(model: model, options: options)
                try gpu.uploadChecked(initial)
                try gpu.run(steps: 120, dt: dt)
                gpu.download(into: &state)
            }
            // Free roots store the authored parent pose in q and use a
            // world-aligned generalized force basis (compiled Xp is identity).
            let expected = first + model.jointXp[0].rotation.act(torque) * (120 * dt)
            XCTAssertLessThan(length(momentum(state) - expected) / length(expected), 0.0003, mode)
        }
    }

    func testGyroFlightSceneKeepsStationaryCentersAndEnergy() throws {
        var scene = PhysicsScene(name: "free anisotropic bodies")
        scene.settings.dt = 1.0 / 240
        scene.settings.gravity = 0
        scene.settings.rigidAngularDamping = 0
        scene.settings.rigidLinearDamping = 0
        for (index, speed) in [Float(20), 100, 300].enumerated() {
            let body = scene.addBody(size: F3(0.49, 0.095, 0.055), density: 400, friction: 0,
                                     position: F3(Float(index), 0, 2))
            scene.bodies[body].angularVelocity = F3(speed, speed / 5, speed / 2)
        }
        let compiled = try SteelSceneCompiler.compile(
            from: scene, worlds: 2,
            gravity: F3(0, 0, scene.settings.gravity))
        let model = compiled.model
        XCTAssertEqual(model.freeRotationFlows.filter { $0 }.count, 6)
        var options = SteelOptions()
        options.angularDamping = 0
        let oracle = SteelCPUSolver(model: model, options: options)
        let before = oracle.worldBodyStates(compiled.initialState)
        for mode in ["cpu", "serial"] {
            var state = compiled.initialState
            if mode == "cpu" {
                for _ in 0..<1000 { try oracle.stepChecked(&state, dt: scene.settings.dt) }
            } else {
                let gpu = try SteelMetalSolver(model: model, options: options)
                gpu.upload(state)
                try gpu.run(steps: 1000, dt: scene.settings.dt)
                gpu.download(into: &state)
            }
            let after = oracle.worldBodyStates(state)
            for b in before.indices {
                func energy(_ body: SteelBodyState) -> Float {
                    let w = body.pose.rotation.inverse.act(body.angularVelocity)
                    return dot(w, model.bodyInertia[b] * w) / 2
                }
                XCTAssertLessThan(abs(energy(after[b]) / energy(before[b]) - 1), 0.001, mode)
                XCTAssertLessThan(length(after[b].pose.position - before[b].pose.position), 1e-5, mode)
            }
        }
    }
}

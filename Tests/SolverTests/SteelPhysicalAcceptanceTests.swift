// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Metal
import Scene
@testable import Solver

/// Sustained physical gates with fixed authored parameters across timestep,
/// mass and execution schedule. These supplement the frozen witness oracle.
final class SteelPhysicalAcceptanceTests: XCTestCase {
    func testUndampedPendulumRetainsPhysicalCOMMotion() throws {
        let mass: Float = 0.5, length: Float = 0.3, inertia: Float = 0.003
        let amplitude: Float = 0.03, dt: Float = 1 / 480
        let identity = Quat(real: 1, imag: .zero)
        let art = SteelArticulation(
            bodies: [SteelBody(mass: mass, inertia: F3(repeating: inertia))],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(0, 0, 0.6), rotation: identity),
                    childAnchor: Transform(position: F3(0, 0, length), rotation: identity),
                    axis: F3(0, 1, 0))
            ])
        var model = SteelModel(articulations: [art], worlds: 1)
        model.groundEnabled = false
        let effectiveInertia = inertia + mass * length * length
        let frequency = sqrt(mass * 9.81 * length / effectiveInertia)
        let initialEnergy = Double(mass * 9.81 * length) * (1 - cos(Double(amplitude)))
        for backend in ["cpu", "serial"] {
            let cpu = SteelCPUSolver(model: model)
            var state = SteelState(model: model)
            state.q[0] = amplitude
            let gpu: SteelMetalSolver? =
                backend == "cpu"
                ? nil
                : try SteelMetalSolver(
                    model: model)
            gpu?.upload(state)
            for second in 1...10 {
                if let gpu {
                    try gpu.run(steps: 480, dt: dt)
                    gpu.download(into: &state)
                } else {
                    for _ in 0..<480 { try cpu.stepChecked(&state, dt: dt) }
                }
                let phase = frequency * Float(second)
                XCTAssertEqual(state.q[0], amplitude * cos(phase), accuracy: 0.0003, backend)
                XCTAssertEqual(state.qd[0], -amplitude * frequency * sin(phase), accuracy: 0.001, backend)
                let energy =
                    0.5 * Double(effectiveInertia) * pow(Double(state.qd[0]), 2)
                    + Double(mass * 9.81 * length) * (1 - cos(Double(state.q[0])))
                XCTAssertEqual(energy / initialEnergy, 1, accuracy: 0.015, backend)
            }
            // No damping or contact removes this mode. Requiring every body
            // COM below 0.01 m/s at ten seconds would reject correct physics.
            XCTAssertGreaterThan(abs(state.qd[0]) * length, 0.03, backend)
        }
    }

    func testUndampedCapsuleCanRollWithoutContactSlip() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal unavailable")
        let radius: Float = 0.16, speed: Float = 1, mass: Float = 2
        let spinInertia: Float = 0.02
        let pose = Transform(
            position: F3(0, 0, radius),
            rotation: Quat(angle: .pi / 2, axis: F3(1, 0, 0)))
        let art = SteelArticulation(
            bodies: [
                SteelBody(
                    mass: mass, inertia: F3(0.05, 0.05, spinInertia),
                    shape: .capsule(radius: radius, halfLength: 0.375), friction: 0.7)
            ],
            joints: [SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: pose)])
        var model = SteelModel(articulations: [art], worlds: 1)
        model.groundFriction = 0.7
        var options = SteelOptions()
        options.angularDamping = 0
        options.contactRegularization = 0
        // steel-metal's contact warm start (not Newton's default): two cold
        // iterations rest at the Baumgarte depth, about 0.5 mm here.
        options.contactWarmStart = true
        options.iterations = 2
        options.velocityIterations = 1
        let duration: Float = 5, dt: Float = 1 / 240
        let kinetic = 0.5 * (mass * speed * speed + spinInertia * pow(speed / radius, 2))
        for backend in ["cpu", "serial"] {
            let cpu = SteelCPUSolver(model: model, options: options)
            var state = SteelState(model: model)
            state.qd[0] = speed
            state.qd[4] = speed / radius
            let gpu: SteelMetalSolver? =
                backend == "cpu"
                ? nil
                : try SteelMetalSolver(
                    model: model, options: options)
            gpu?.upload(state)
            for _ in 0..<5 {
                if let gpu {
                    try gpu.run(steps: 240, dt: dt)
                    gpu.download(into: &state)
                } else {
                    for _ in 0..<240 { try cpu.stepChecked(&state, dt: dt) }
                }
                let sample = SteelIntegrationAuditTests().measure(cpu, state)
                let contactVelocity = cpu.bodyV[0].lin + cross(cpu.bodyV[0].ang, F3(0, 0, -radius))
                XCTAssertLessThan(length(contactVelocity), 0.002, backend)
                XCTAssertEqual(sample.kinetic, Double(kinetic), accuracy: 0.003, backend)
                XCTAssertEqual(state.q[2], radius, accuracy: 1e-4, backend)
                XCTAssertEqual(state.qd[0], speed, accuracy: 0.002, backend)
            }
            XCTAssertEqual(state.q[0], speed * duration, accuracy: 0.005, backend)
        }
    }

    func testUndampedBallRotorMaySpinAfterItsCenterSettles() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal unavailable")
        let inertia: Float = 0.005, armature: Float = 0.02, speed: Float = 35
        var model = SteelModel(
            articulations: [
                SteelArticulation(
                    bodies: [SteelBody(mass: 1, inertia: F3(repeating: inertia))],
                    joints: [SteelJoint(type: .ball, parent: -1, child: 0, armature: armature)])
            ],
            worlds: 1, gravity: .zero)
        model.groundEnabled = false
        let expected = Double(0.5 * (inertia + armature) * speed * speed)
        for backend in ["cpu", "serial"] {
            let cpu = SteelCPUSolver(model: model)
            var state = SteelState(model: model)
            state.qd[2] = speed
            if backend == "cpu" {
                for _ in 0..<2400 { try cpu.stepChecked(&state, dt: 1 / 240) }
            } else {
                let gpu = try SteelMetalSolver(model: model)
                try gpu.uploadChecked(state)
                try gpu.run(steps: 2400, dt: 1 / 240)
                gpu.download(into: &state)
            }
            let measured = SteelIntegrationAuditTests().measure(cpu, state)
            XCTAssertEqual(state.qd[2], speed, accuracy: 0.001)
            XCTAssertEqual(measured.energy, expected, accuracy: 0.001)
            XCTAssertEqual(simd_length(cpu.bodyV[0].lin), 0, accuracy: 1e-6)
        }
    }

    func testSustainedLoadedSupportAndFriction() throws {
        try skipUnlessHeavy()
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal unavailable")
        let masses: [Float] = [0.1, 1, 100]
        let half = F3(0.2, 0.15, 0.1)
        let arts = masses.enumerated().map { index, mass in
            SteelSystemTests.freeBox(
                half: half, mass: mass, friction: 0.6,
                at: F3(Float(index), 0, half.z))
        }
        var model = SteelModel(articulations: arts, worlds: 2)
        model.groundFriction = 0.6
        var options = SteelOptions()
        options.angularDamping = 0
        options.iterations = 12
        options.velocityIterations = 1
        let capacity = SteelCapacity(maxRowsPerWorld: 64)
        for rate in [120, 240, 480] {
            let dt = 1 / Float(rate)
            for backend in ["cpu", "serial"] {
                var state = SteelState(model: model)
                // Horizontal load below static friction, plus torque of
                // 0.5*weight*halfWidth. Ground friction also contributes a
                // moment: the ideal support center is at 0.6*halfWidth.
                for body in 0..<model.bodyCount {
                    let load = masses[body % masses.count] * 9.81
                    state.appliedTau[body * 6] = 0.2 * load
                    state.appliedTau[body * 6 + 4] = 0.5 * half.x * load
                }
                let cpu = SteelCPUSolver(model: model, options: options, capacity: capacity)
                let gpu: SteelMetalSolver? =
                    backend == "cpu"
                    ? nil
                    : try SteelMetalSolver(
                        model: model, options: options, capacity: capacity)
                gpu?.upload(state)
                var maxPenetration: Float = 0, maxSlip: Float = 0, maxTilt: Float = 0
                var maxForceError: Float = 0, maxTorqueError: Float = 0
                for second in 0..<20 {
                    if let gpu {
                        try gpu.run(steps: rate, dt: dt)
                        gpu.download(into: &state)
                    } else {
                        for _ in 0..<rate { try cpu.stepChecked(&state, dt: dt) }
                    }
                    for body in 0..<model.bodyCount {
                        let c = body * 7
                        let rotation = Quat(
                            ix: state.q[c + 3], iy: state.q[c + 4], iz: state.q[c + 5], r: state.q[c + 6])
                        let extent =
                            abs(rotation.act(F3(half.x, 0, 0)).z)
                            + abs(rotation.act(F3(0, half.y, 0)).z)
                            + abs(rotation.act(F3(0, 0, half.z)).z)
                        maxPenetration = max(maxPenetration, extent - state.q[c + 2])
                        maxSlip = max(maxSlip, hypot(state.q[c] - Float(body % masses.count), state.q[c + 1]))
                        maxTilt = max(maxTilt, simd_length(rotation.act(F3(0, 0, 1)) - F3(0, 0, 1)))
                    }
                    // After the transient, J^T lambda/h must balance the
                    // authored generalized load and gravity, including torque.
                    if second >= 1 {
                        for world in 0..<model.worldCount {
                            let snapshot =
                                gpu?.debugSnapshot(world: world) ?? cpu.debugSnapshot(state: state, world: world)
                            var wrench = [Float](repeating: 0, count: snapshot.dofCount)
                            for row in 0..<snapshot.rowCount {
                                for d in wrench.indices {
                                    wrench[d] +=
                                        snapshot.jacobian[row * snapshot.dofCount + d] * snapshot.positionImpulses[row]
                                        / dt
                                }
                            }
                            for body in masses.indices {
                                let weight = masses[body] * 9.81
                                maxForceError = max(
                                    maxForceError, abs(wrench[body * 6] / weight + 0.2),
                                    abs(wrench[body * 6 + 2] / weight - 1))
                                maxTorqueError = max(
                                    maxTorqueError, abs(wrench[body * 6 + 4] / (weight * half.x) + 0.5))
                            }
                        }
                    }
                }
                print(
                    "SUPPORT_LONG backend=\(backend) rate=\(rate) penetration=\(maxPenetration) slip=\(maxSlip) tilt=\(maxTilt) forceError=\(maxForceError) torqueError=\(maxTorqueError)"
                )
                XCTAssertLessThan(maxPenetration, 0.001)
                XCTAssertLessThan(maxSlip, 0.002)
                XCTAssertLessThan(maxTilt, 0.005)
                XCTAssertLessThan(maxForceError, 0.01)
                XCTAssertLessThan(maxTorqueError, 0.01)
                XCTAssertTrue(state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite))
            }
        }
    }
}

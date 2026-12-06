// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Solver
import Collision

/// Rotor inertia belongs to relative angular motion, including joints cut
/// by the articulation forest. These references use the physical 2x2 mass
/// matrix directly, independently of the closure Schur implementation.
final class SteelClosureArmatureTests: XCTestCase {
    private func model(armature: Float, worldPin: Bool = false) -> SteelModel {
        func rotor(_ inertia: Float) -> SteelArticulation {
            SteelArticulation(
                bodies: [
                    SteelBody(
                        mass: 1,
                        inertia: F3(repeating: inertia), shape: .none)
                ],
                joints: [
                    SteelJoint(
                        type: .free, parent: -1, child: 0,
                        parentAnchor: Transform(position: F3(0, 0, 2), rotation: Quat(real: 1, imag: .zero)))
                ])
        }
        var model = SteelModel(
            articulations: [rotor(2), rotor(3)],
            worlds: 3, gravity: .zero,
            closures: [
                SteelLoopClosure(
                    bodyA: worldPin ? -1 : 0,
                    bodyB: 1, rA: worldPin ? F3(0, 0, 2) : .zero,
                    rB: .zero, lockRotation: false, armature: armature)
            ])
        model.groundEnabled = false
        return model
    }

    private func options() -> SteelOptions {
        var o = SteelOptions()
        o.iterations = 1
        o.velocityIterations = 1
        o.angularDamping = 0
        o.closureCompliance = 0
        o.closureComplianceSoft = 0
        o.massMatrixRelativeLoad = 0  // exact Newton values: unloaded H
        return o
    }

    func testReservedRowsLargerThanThreadgroupApplyClosureImpulses() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let m = model(armature: 4)
        var initial = SteelState(model: m)
        for w in 0..<m.worldCount { initial.appliedTau[w * 12 + 11] = 1 }
        let h: Float = 0.01
        let cap = SteelCapacity(maxRowsPerWorld: device.maxThreadgroupMemoryLength / 4 + 1)
        let gpu = try SteelMetalSolver(model: m, options: options(), capacity: cap, device: device)
        gpu.upload(initial)
        try gpu.run(steps: 1, dt: h)
        var actual = initial
        gpu.download(into: &actual)
        for w in 0..<m.worldCount {
            // Invert the two bodies' angular mass matrix [[6, -4], [-4, 7]].
            XCTAssertEqual(actual.qd[w * 12 + 5], h * 4 / 26, accuracy: 2e-6)
            XCTAssertEqual(actual.qd[w * 12 + 11], h * 6 / 26, accuracy: 2e-6)
        }
    }

    func testRotorFractureUsesPhysicalTorqueAndResets() throws {
        for threshold: Float in [5, 10] {
            var m = model(armature: 4, worldPin: true)
            m.closureFracture = Array(repeating: threshold, count: 3)
            for metal in [false, true] {
                if metal && MTLCreateSystemDefaultDevice() == nil { continue }
                let h: Float = 1 / 240
                var state = SteelState(model: m)
                for w in 0..<3 { state.appliedTau[w * 12 + 11] = 10 }
                // Rotor reaction is a/(I+a)*torque = 40/7 Nm.
                let broken = threshold < 40.0 / 7
                let expected = h * 10 / 7 + (broken ? h * 10 / 3 : h * 10 / 7)
                if metal {
                    let gpu = try SteelMetalSolver(model: m, options: options())

                    gpu.upload(state)
                    try gpu.run(steps: 2, dt: h)
                    gpu.download(into: &state)
                    XCTAssertEqual(gpu.brokenClosureCount, broken ? 3 : 0)
                    gpu.resetHistory()
                    XCTAssertEqual(gpu.brokenClosureCount, 0)
                } else {
                    let cpu = SteelCPUSolver(model: m, options: options())
                    for _ in 0..<2 { cpu.step(&state, dt: h) }
                    XCTAssertEqual(cpu.brokenClosureCount, broken ? 3 : 0)
                    cpu.resetHistory()
                    XCTAssertEqual(cpu.brokenClosureCount, 0)
                }
                for w in 0..<3 { XCTAssertEqual(state.qd[w * 12 + 11], expected, accuracy: 2e-6) }
            }
        }
    }

    func testWorldRotorIncludesArticulatedKinematicBias() throws {
        // A rotor from the world to an isotropic body is precisely an added
        // isotropic inertia on that body. With an intervening moving ball
        // joint, Jdot*v is nonzero; omitting it gives the wrong acceleration.
        let a: Float = 4
        func linked(_ rotor: Bool) -> SteelModel {
            let articulation = SteelArticulation(
                bodies: [
                    SteelBody(mass: 1, inertia: F3(repeating: 2)),
                    SteelBody(mass: 1, inertia: F3(repeating: rotor ? 3 : 3 + a)),
                ],
                joints: [
                    SteelJoint(type: .ball, parent: -1, child: 0),
                    SteelJoint(type: .ball, parent: 0, child: 1),
                ])
            var m = SteelModel(
                articulations: [articulation], worlds: 2, gravity: .zero,
                closures: rotor
                    ? [
                        SteelLoopClosure(
                            bodyA: -1, bodyB: 1,
                            rA: .zero, rB: .zero, lockRotation: false, armature: a)
                    ] : [])
            m.groundEnabled = false
            return m
        }
        let m = linked(true), referenceModel = linked(false)
        for metal in [false, true] {
            if metal && MTLCreateSystemDefaultDevice() == nil { continue }
            for rate: Float in [60, 240] {
                let h = 1 / rate
                var initial = SteelState(model: m)
                for w in 0..<2 {
                    for k in 0..<6 {
                        initial.qd[w * 6 + k] = [Float(1), 2, -0.5, -0.3, 0.7, 1.2][k]
                        initial.appliedTau[w * 6 + k] = [Float(0.7), -0.2, 0.3, -0.4, 0.8, 0.1][k]
                    }
                }
                var reference = initial
                let cpuReference = SteelCPUSolver(model: referenceModel, options: options())
                cpuReference.step(&reference, dt: h)
                var actual = initial
                if metal {
                    let gpu = try SteelMetalSolver(model: m, options: options())

                    gpu.upload(initial)
                    try gpu.run(steps: 1, dt: h)
                    gpu.download(into: &actual)
                } else {
                    SteelCPUSolver(model: m, options: options()).step(&actual, dt: h)
                }
                for k in actual.qd.indices {
                    XCTAssertEqual(
                        actual.qd[k], reference.qd[k], accuracy: 2e-5,
                        "\(metal ? "metal" : "cpu") at \(rate) Hz, DOF \(k)")
                }
            }
        }
    }

    func testFreeRotorPrecessionRefinesAndPreservesMomentum() throws {
        let a: Float = 0.5
        let m = model(armature: a)
        let u = F3(1, 2, -0.5), v = F3(-0.3, 0.7, 1.2)
        let momentum = 2 * u + 3 * v
        let exactRelative = Quat(
            angle: a * simd_length(momentum) / (6 + 5 * a),
            axis: simd_normalize(momentum)
        ).act(v - u)
        for metal in [false, true] {
            if metal && MTLCreateSystemDefaultDevice() == nil { continue }
            var errors: [Float] = []
            for rate in [60, 240] {
                var state = SteelState(model: m)
                for w in 0..<3 {
                    for k in 0..<3 {
                        state.qd[w * 12 + 3 + k] = u[k]
                        state.qd[w * 12 + 9 + k] = v[k]
                    }
                }
                let cpu = SteelCPUSolver(model: m, options: options())
                let audit = SteelIntegrationAuditTests()
                let initialEnergy = audit.measure(cpu, state).energy
                if metal {
                    let gpu = try SteelMetalSolver(model: m, options: options())

                    gpu.upload(state)
                    try gpu.run(steps: rate, dt: 1 / Float(rate))
                    gpu.download(into: &state)
                } else {
                    for _ in 0..<rate { cpu.step(&state, dt: 1 / Float(rate)) }
                }
                let finalEnergy = audit.measure(cpu, state).energy
                XCTAssertLessThan(abs(finalEnergy / initialEnergy - 1), 0.002)
                let actualU = F3(state.qd[3], state.qd[4], state.qd[5])
                let actualV = F3(state.qd[9], state.qd[10], state.qd[11])
                XCTAssertLessThan(simd_length(2 * actualU + 3 * actualV - momentum), 1e-4)
                errors.append(simd_length(actualV - actualU - exactRelative))
            }
            XCTAssertLessThan(errors[0], 0.004)
            XCTAssertLessThan(errors[1], errors[0] / 3.5)
        }
    }

    func testRotorTorqueAndGyroscopicResponse() throws {
        try torqueResponse(metal: false)
    }

    func testMetalRotorTorqueAndGyroscopicResponse() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        try torqueResponse(metal: true)
    }

    private func torqueResponse(metal: Bool) throws {
        for pinned in [false, true] {
            for a: Float in [0.0001, 0.5, 20] {
                let m = model(armature: a, worldPin: pinned)
                for rate: Float in [60, 240] {
                    let h = 1 / rate
                    var initial = SteelState(model: m)
                    for w in 0..<3 {
                        // Collinear motion checks acceleration; non-collinear
                        // motion needs the rotor's equal/opposite gyro torque.
                        let u = w == 0 ? F3.zero : F3(1, 2, -0.5)
                        let v = w == 0 ? F3.zero : F3(-0.3, 0.7, 1.2)
                        for k in 0..<3 {
                            initial.qd[w * 12 + 3 + k] = u[k]
                            initial.qd[w * 12 + 9 + k] = v[k]
                            initial.appliedTau[w * 12 + 3 + k] = F3(0.7, -0.2, 0.3)[k]
                            initial.appliedTau[w * 12 + 9 + k] = F3(-0.4, 0.8, 0.1)[k]
                        }
                    }
                    let o = options()
                    var actual = initial
                    if metal {
                        let gpu = try SteelMetalSolver(model: m, options: o)

                        gpu.upload(initial)
                        try gpu.run(steps: 1, dt: h)
                        gpu.download(into: &actual)
                    } else {
                        let cpu = SteelCPUSolver(model: m, options: o)
                        cpu.step(&actual, dt: h)
                    }
                    check(actual, initial: initial, armature: a, pinned: pinned, h: h)
                }
            }
        }
    }

    private func check(
        _ state: SteelState, initial: SteelState,
        armature a: Float, pinned: Bool, h: Float,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        for w in 0..<3 {
            func vector(_ x: [Float], _ offset: Int) -> F3 {
                F3(x[w * 12 + offset], x[w * 12 + offset + 1], x[w * 12 + offset + 2])
            }
            let u = vector(initial.qd, 3), v = vector(initial.qd, 9)
            let cross = pinned ? F3.zero : simd_cross(u, v)
            let torqueA = vector(initial.appliedTau, 3) - a * cross
            let torqueB = vector(initial.appliedTau, 9) + a * cross
            let det = 6 + 5 * a
            let du =
                pinned
                ? torqueA / 2
                : ((3 + a) * torqueA + a * torqueB) / det
            let dv =
                pinned
                ? torqueB / (3 + a)
                : (a * torqueA + (2 + a) * torqueB) / det
            XCTAssertLessThan(
                simd_length(vector(state.qd, 3) - u - h * du),
                3e-6, file: file, line: line)
            XCTAssertLessThan(
                simd_length(vector(state.qd, 9) - v - h * dv),
                3e-6, file: file, line: line)
            if !pinned {
                let impulse = h * (vector(initial.appliedTau, 3) + vector(initial.appliedTau, 9))
                let change = 2 * (vector(state.qd, 3) - u) + 3 * (vector(state.qd, 9) - v)
                XCTAssertLessThan(
                    simd_length(change - impulse), 8e-6,
                    file: file, line: line)
            }
        }
    }


}

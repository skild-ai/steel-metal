// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest
import simd

@testable import Solver

final class SteelCentroidalMotionTests: XCTestCase {
    private func mechanism() -> SteelArticulation {
        let identity = Quat(real: 1, imag: .zero)
        return SteelArticulation(
            bodies: [
                SteelBody(mass: 1, inertia: F3(0.2, 0.3, 0.4)),
                SteelBody(mass: 3, inertia: F3(0.3, 0.4, 0.5), com: F3(0.15, 0, 0)),
                SteelBody(mass: 2, inertia: F3(0.2, 0.3, 0.4), com: F3(0, 0.1, 0)),
            ],
            joints: [
                SteelJoint(type: .free, parent: -1, child: 0, armature: 0),
                SteelJoint(
                    type: .ball, parent: 0, child: 1,
                    parentAnchor: Transform(position: F3(0.3, 0, 0), rotation: identity), armature: 0),
                SteelJoint(
                    type: .prismatic, parent: 1, child: 2,
                    parentAnchor: Transform(position: F3(0, 0.2, 0), rotation: identity),
                    axis: F3(1, 0, 0), armature: 0),
            ])
    }

    func testUnconstrainedAssemblyCOMFollowsBallisticTrajectory() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let gravity = F3(2, -1, -9.81)
        var model = SteelModel(articulations: [mechanism()], worlds: 1, gravity: gravity)
        model.groundEnabled = false
        var options = SteelOptions()
        options.angularDamping = 0
        options.iterations = 0
        options.velocityIterations = 0
        let reader = SteelCPUSolver(model: model, options: options)
        func properties(_ state: SteelState) -> (F3, F3) {
            reader.updateBodyMotion(state)
            var center = F3.zero
            var momentum = F3.zero
            for body in 0..<model.bodyCount {
                let mass = model.bodyMass[body]
                let motion = reader.bodyV[body]
                center += mass * reader.bodyComWorld[body]
                momentum +=
                    mass
                    * (motion.lin
                        + cross(
                            motion.ang,
                            reader.bodyComWorld[body] - reader.articulationOrigin[0]))
            }
            return (center / 6, momentum / 6)
        }
        for rate in [60, 240] {
            for metal in [false, true] {
                var state = SteelState(model: model)
                state.qd[3] = 0.6
                state.qd[6] = -0.3
                state.qd[9] = 0.15
                let before = properties(state)
                if metal {
                    let gpu = try SteelMetalSolver(
                        model: model, options: options,
                        capacity: SteelCapacity(maxRowsPerWorld: 16))
                    gpu.upload(state)
                    try gpu.run(steps: rate, dt: 1 / Float(rate))
                    gpu.download(into: &state)
                } else {
                    let cpu = SteelCPUSolver(model: model, options: options)
                    for _ in 0..<rate { try cpu.stepChecked(&state, dt: 1 / Float(rate)) }
                }
                let after = properties(state)
                // Semi-implicit Euler: x_N = x_0 + T v_0 + g dt^2 N (N + 1) / 2, with T = 1.
                let dt = 1 / Float(rate)
                let error = length(after.0 - (before.0 + before.1 + gravity * (0.5 + 0.5 * dt)))
                print(
                    "CENTROIDAL_BALLISTIC mode=\(metal ? "metal" : "cpu") rate=\(rate) COMError=\(error)")
                XCTAssertLessThan(error, 0.002)
                XCTAssertLessThan(length(after.1 - (before.1 + gravity)), 0.002)
            }
        }
    }

    /// Semi-implicit Euler is first order: the momentum, work-balance and
    /// angular errors come from evaluating the new velocities at the advanced
    /// configuration, and quartering dt quarters them. The 240 Hz run meets
    /// the bounds; the forced momentum error stays below 1% of |F| T.
    func testFloatingMechanismLinearMomentumAndForceResponse() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        var coarse: [String: SIMD3<Double>] = [:]
        for metal in [false, true] {
            for rate in [60, 240] {
                for forced in [false, true] {
                    for frame in [
                        Transform.identity,
                        Transform(
                            position: F3(10, -4, 2),
                            rotation: Quat(angle: 0.7, axis: normalize(F3(1, 2, 3)))),
                    ] {
                        var articulation = mechanism()
                        articulation.joints[0].parentAnchor = frame
                        var model = SteelModel(articulations: [articulation], worlds: 1, gravity: .zero)
                        model.groundEnabled = false
                        var options = SteelOptions()
                        options.angularDamping = 0
                        options.iterations = 0
                        options.velocityIterations = 0
                        let solver = SteelCPUSolver(model: model, options: options)
                        let gpu =
                            metal
                            ? try SteelMetalSolver(
                                model: model, options: options,
                                capacity: SteelCapacity(maxRowsPerWorld: 16)) : nil
                        let reader = SteelCPUSolver(model: model, options: options)
                        let audit = SteelIntegrationAuditTests()
                        var state = SteelState(model: model)
                        state.qd = [0.3, -0.2, 0.1, 0.2, 0.4, -0.3, -0.3, 0.2, 0.1, 0.15]
                        let v = frame.rotation.act(F3(state.qd[0], state.qd[1], state.qd[2]))
                        let w = frame.rotation.act(F3(state.qd[3], state.qd[4], state.qd[5]))
                        for axis in 0..<3 {
                            state.qd[axis] = v[axis]
                            state.qd[axis + 3] = w[axis]
                        }
                        let before = audit.measure(reader, state)
                        let localForce = forced ? F3(5, -2, 1) : .zero
                        let worldForce = frame.rotation.act(localForce)
                        let force = SIMD3<Double>(
                            Double(worldForce.x), Double(worldForce.y), Double(worldForce.z))
                        let start = reader.bodyComWorld[0]
                        for axis in 0..<3 { state.appliedTau[axis] = worldForce[axis] }
                        gpu?.upload(state)
                        var momentumError = 0.0
                        var energyError = 0.0
                        var angularError = 0.0
                        for step in stride(from: 8, through: 2 * rate, by: 8) {
                            if let gpu {
                                try gpu.run(steps: 8, dt: 1 / Float(rate))
                                gpu.download(into: &state)
                            } else {
                                for _ in 0..<8 { try solver.stepChecked(&state, dt: 1 / Float(rate)) }
                            }
                            let measured = audit.measure(reader, state)
                            let expected = before.momentum + Double(step) / Double(rate) * force
                            momentumError = max(momentumError, length(measured.momentum - expected))
                            let displacement = reader.bodyComWorld[0] - start
                            let work = dot(
                                force,
                                SIMD3<Double>(
                                    Double(displacement.x), Double(displacement.y), Double(displacement.z)))
                            energyError = max(
                                energyError,
                                abs(measured.energy - before.energy - work) / max(before.energy, abs(work)))
                            angularError = max(
                                angularError, length(measured.angularMomentum - before.angularMomentum))
                        }
                        print(
                            "CENTROIDAL_MECHANISM mode=\(metal ? "metal" : "cpu") rate=\(rate) forced=\(forced) momentumError=\(momentumError) workBalanceError=\(energyError) angularError=\(angularError)"
                        )
                        let key = "metal \(metal) forced \(forced) frame \(frame.position)"
                        let errors = SIMD3(momentumError, energyError, forced ? 0 : angularError)
                        if rate == 60 {
                            coarse[key] = errors
                            continue
                        }
                        let first = try XCTUnwrap(coarse[key])
                        for i in 0..<3 where first[i] > 1e-4 {
                            XCTAssertLessThan(errors[i], first[i] / 3, "first order in dt: \(key) [\(i)]")
                        }
                        XCTAssertLessThan(momentumError, forced ? 0.01 * length(force) * 2 : 0.002, key)
                        XCTAssertLessThan(energyError, 0.02, key)
                        if !forced {
                            XCTAssertLessThan(angularError, 0.02 * max(1, length(before.angularMomentum)), key)
                        }
                    }
                }
            }
        }
    }
}

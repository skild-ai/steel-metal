// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest
import simd

@testable import Solver

final class SteelFloatingDynamicsTests: XCTestCase {
    /// A spinning free-floating biped with no springs, drives or drag. Semi-
    /// implicit Euler's explicit gyroscopic and Coriolis terms add energy at
    /// first order in dt, so over one second quartering dt quarters the drift.
    /// The CPU reference and the Metal solver integrate the same scheme.
    func testFloatingEnergyDriftIsFirstOrderAndBackendsAgree() throws {
        var art = SteelChainTests.freeBaseBiped()
        for i in art.bodies.indices { art.bodies[i].shape = .none }
        for i in art.joints.indices {
            art.joints[i].targetKe = 0
            art.joints[i].targetKd = 0
            art.joints[i].armature = 0
            art.joints[i].limitLower = -.infinity
            art.joints[i].limitUpper = .infinity
            art.joints[i].velocityLimit = .infinity
        }
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var options = SteelOptions()
        options.angularDamping = 0
        options.velocityIterations = 0
        let reader = SteelCPUSolver(model: model, options: options)
        let audit = SteelIntegrationAuditTests()
        var drift: [Double] = []
        for rate in [60, 240, 960] {
            var initial = SteelState(model: model)
            initial.qd = [0.3, -0.2, 0.1, 2, 3, -1, 4, -2, 3, -3, 2, -1]
            for i in 7..<initial.q.count { initial.q[i] = Float(i % 3 - 1) * 0.2 }
            let start = audit.measure(reader, initial).energy
            var cpuState = initial, gpuState = initial
            let cpu = SteelCPUSolver(model: model, options: options)
            for _ in 0..<rate { try cpu.stepChecked(&cpuState, dt: 1 / Float(rate)) }
            let gpu = try SteelMetalSolver(model: model, options: options, capacity: SteelCapacity(maxRowsPerWorld: 8))
            gpu.upload(gpuState)
            try gpu.run(steps: rate, dt: 1 / Float(rate))
            gpu.download(into: &gpuState)
            let cpuEnergy = audit.measure(reader, cpuState).energy, gpuEnergy = audit.measure(reader, gpuState).energy
            XCTAssertEqual(gpuEnergy / start, cpuEnergy / start, accuracy: 1e-3, "backends at \(rate) Hz")
            drift.append(abs(cpuEnergy / start - 1))
        }
        XCTAssertLessThan(drift[1], drift[0] / 3)
        XCTAssertLessThan(drift[2], drift[1] / 3)
        XCTAssertLessThan(drift[2], 0.02)
    }

    /// Uniform gravity on a floating chain is a rigid translation. Drag is
    /// integrated exactly in velocity (`steelDragIntegrationTime`), and the
    /// position follows semi-implicit Euler: x_N = dt * sum of v_k.
    /// The internal joints only see float32 roundoff of the articulated
    /// solve, which the 50x payload's mass ratio amplifies; it stays four
    /// orders below the gravity speed |g| t.
    func testUniformGravityDoesNotExciteInternalMotion() throws {
        for payload: Float in [1, 50] {
            for drag: Float in [0, 0.2] {
                var art = SteelChainTests.freeBaseBiped()
                for i in art.bodies.indices { art.bodies[i].shape = .none }
                art.bodies[art.bodies.count - 1].mass *= payload
                art.bodies[art.bodies.count - 1].inertia *= payload
                for i in art.joints.indices {
                    art.joints[i].targetKe = 0
                    art.joints[i].targetKd = 0
                    art.joints[i].armature = 0
                    art.joints[i].limitLower = -.infinity
                    art.joints[i].limitUpper = .infinity
                    art.joints[i].velocityLimit = .infinity
                }
                art.joints[0].parentAnchor.rotation = Quat(angle: 0.8, axis: normalize(F3(0.3, 0.5, 0.2)))
                let gravity = F3(1.2, -0.7, -9.8)
                var model = SteelModel(articulations: [art], worlds: 1, gravity: gravity)
                model.groundEnabled = false
                model.authoredLinearDamping = drag
                var options = SteelOptions()
                options.angularDamping = 0
                options.massMatrixRelativeLoad = 0  // exact Newton values: unloaded H
                let reader = SteelCPUSolver(model: model, options: options)
                let audit = SteelIntegrationAuditTests()
                let gpu = try SteelMetalSolver(
                    model: model, options: options, capacity: SteelCapacity(maxRowsPerWorld: 8))
                var state = SteelState(model: model)
                for j in 7..<state.q.count { state.q[j] = Float(j % 3 - 1) * 0.2 }
                let initial = audit.measure(reader, state)
                gpu.upload(state)
                try gpu.run(steps: 10, dt: 0.01)
                gpu.download(into: &state)
                let measured = audit.measure(reader, state)
                let t = 0.1
                let rate = Double(drag)
                let velocityTime = drag == 0 ? t : -expm1(-rate * t) / rate
                let positionTime = (1...10).reduce(0.0) { sum, k in
                    let tk = 0.01 * Double(k)
                    return sum + 0.01 * (drag == 0 ? tk : -expm1(-rate * tk) / rate)
                }
                let totalMass = model.bodyMass.reduce(Float(0), +)
                let expectedVelocity =
                    SIMD3<Double>(Double(gravity.x), Double(gravity.y), Double(gravity.z)) * velocityTime
                let internalSpeed = state.qd.dropFirst(3).map(abs).max() ?? 0
                let velocityError = length(measured.momentum / Double(totalMass) - expectedVelocity)
                var deformation = 0.0
                for b in measured.positions.indices {
                    let delta = SIMD3<Double>(
                        measured.positions[b][0] - initial.positions[b][0],
                        measured.positions[b][1] - initial.positions[b][1],
                        measured.positions[b][2] - initial.positions[b][2])
                    deformation = max(
                        deformation,
                        length(
                            delta - SIMD3<Double>(Double(gravity.x), Double(gravity.y), Double(gravity.z))
                                * positionTime))
                }
                print(
                    "UNIFORM_GRAVITY", payload, drag, "internal", internalSpeed, "velocity",
                    velocityError, "position", deformation)
                let gravitySpeed = Double(length(gravity)) * t
                XCTAssertLessThan(Double(internalSpeed), 1e-4 * gravitySpeed, "Uniform gravity cannot torque an internal joint")
                XCTAssertLessThan(velocityError, 2e-6)
                XCTAssertLessThan(deformation, 3e-6)
            }
        }
    }

}

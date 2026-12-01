// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import SteelCore
import XCTest
import simd

@testable import SteelMetal

final class SteelFloatingDynamicsTests: XCTestCase {
    func testControlledFloatingEnergyAndMomentum() throws {
        var art = SteelChainTests.freeBaseBiped()
        for i in art.bodies.indices { art.bodies[i].shape = .none }
        for i in art.joints.indices {
            art.joints[i].armature = 0
            art.joints[i].effortLimit = 100
        }
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var options = SteelOptions()
        options.angularDamping = 0
        options.iterations = 12
        let reader = SteelCPUSolver(model: model, options: options)
        let audit = SteelIntegrationAuditTests()
        for rate in [60, 240] {
            let gpu = try SteelMetalSolver(
                model: model, options: options,
                capacity: SteelCapacity(maxRowsPerWorld: 64))
            var state = SteelState(model: model)
            state.qd = [0.3, -0.2, 0.1, 2, 3, -1, 4, -2, 3, -3, 2, -1]
            let initial = audit.measure(reader, state)
            gpu.upload(state)
            var growth = 0.0
            var angular = 0.0
            for _ in 0..<((rate == 60 ? 20 : 4) * rate) {
                try gpu.run(steps: 1, dt: 1 / Float(rate))
                gpu.download(into: &state)
                let sample = audit.measure(reader, state)
                let spring = (7..<state.q.count).reduce(0.0) { $0 + 30 * pow(Double(state.q[$1]), 2) }
                growth = max(growth, (sample.energy + spring) / initial.energy - 1)
                angular = max(
                    angular,
                    length(sample.angularMomentum - initial.angularMomentum)
                        / max(1, length(initial.angularMomentum)))
            }
            print("CONTROLLED_PHYSICAL", rate, "growth", growth, "angular", angular)
            XCTAssertLessThan(growth, 0.02)
            XCTAssertLessThan(angular, 0.02)
        }
    }

    func testFloatingEnergyMomentum() throws {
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
        var records: [[String: Any]] = []
        for rate in [60, 240] {
            let gpu = try SteelMetalSolver(
                model: model, options: options,
                capacity: SteelCapacity(maxRowsPerWorld: 8))
            var state = SteelState(model: model)
            state.qd = [0.3, -0.2, 0.1, 2, 3, -1, 4, -2, 3, -3, 2, -1]
            for i in 7..<state.q.count { state.q[i] = Float(i % 3 - 1) * 0.2 }
            let initial = audit.measure(reader, state)
            gpu.upload(state)
            var energy = 0.0
            var linear = 0.0
            var angular = 0.0
            for _ in 0..<((rate == 60 ? 20 : 4) * rate) {
                try gpu.run(steps: 1, dt: 1 / Float(rate))
                gpu.download(into: &state)
                let sample = audit.measure(reader, state)
                energy = max(energy, abs(sample.energy / initial.energy - 1))
                linear = max(
                    linear, length(sample.momentum - initial.momentum) / max(1, length(initial.momentum)))
                angular = max(
                    angular,
                    length(sample.angularMomentum - initial.angularMomentum)
                        / max(1, length(initial.angularMomentum)))
            }
            let record: [String: Any] = [
                "rate": rate, "energyError": energy,
                "linearMomentumError": linear, "angularMomentumError": angular,
            ]
            records.append(record)
            print("FLOATING_PHYSICAL", record)
            XCTAssertLessThan(energy, 0.002)
            XCTAssertLessThan(linear, 0.001)
            XCTAssertLessThan(angular, 0.001)
        }
        if let path = ProcessInfo.processInfo.environment["STEEL_FLOATING_DYNAMICS_OUTPUT"] {
            try JSONSerialization.data(withJSONObject: records, options: [.sortedKeys])
                .write(to: URL(fileURLWithPath: path))
        }
    }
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
                let positionTime = drag == 0 ? 0.5 * t * t : (t - velocityTime) / rate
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
                XCTAssertLessThan(internalSpeed, 1e-6, "Uniform gravity cannot torque an internal joint")
                XCTAssertLessThan(velocityError, 2e-6)
                XCTAssertLessThan(deformation, 3e-6)
            }
        }
    }

}

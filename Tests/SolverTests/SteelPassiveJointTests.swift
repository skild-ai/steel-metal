// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Solver

final class SteelPassiveJointTests: XCTestCase {
    private func model(_ type: SteelJointType, k: Float, c: Float, worlds: Int = 1) -> SteelModel {
        var model = SteelModel(
            articulations: [
                SteelArticulation(
                    bodies: [SteelBody(mass: 2, inertia: F3(repeating: 2))],
                    joints: [
                        SteelJoint(
                            type: type, parent: -1, child: 0,
                            passiveStiffness: type == .ball ? 0 : k, passiveDamping: c)
                    ])
            ], worlds: worlds, gravity: .zero)
        model.groundEnabled = false
        return model
    }

    private var options: SteelOptions {
        var o = SteelOptions()
        o.iterations = 0
        o.velocityIterations = 0
        o.angularDamping = 0
        o.massMatrixInterval = 1
        return o
    }

    // I*w' = -k*theta-c*w. Check Newton's recurrence (explicit spring, implicit
    // damper: (I + h*c)*w1 = I*w0 - h*k*theta0), not merely CPU/Metal agreement.
    // Ball joints take damping only (a ball stiffness is rejected; see below).
    func testAnalyticSpringAndDamping() throws {
        for type in [SteelJointType.revolute, .prismatic, .ball] {
            for (k, c) in [(Float(0), Float(30)), (Float(2000), Float(20))] {
                let m = model(type, k: k, c: c)
                let cpu = SteelCPUSolver(model: m, options: options)
                var initial = SteelState(model: m)
                if type == .ball {
                    let rotation = Quat(angle: 0.6, axis: F3(0, 0, 1)).vector
                    initial.q = (0..<4).map { rotation[$0] }
                    initial.qd[2] = 1
                } else {
                    initial.q[0] = 0.6
                    initial.qd[0] = 1
                }
                var expectedAngle: Float = 0.6, expectedSpeed: Float = 1
                var state = initial
                let h: Float = 0.01
                let stiffness = type == .ball ? 0 : k
                for _ in 0..<40 {
                    expectedSpeed = (2 * expectedSpeed - h * stiffness * expectedAngle) / (2 + h * c)
                    expectedAngle += h * expectedSpeed
                    try cpu.stepChecked(&state, dt: h)
                    XCTAssertEqual(state.qd[type == .ball ? 2 : 0], expectedSpeed, accuracy: 1e-3)
                }
                if MTLCreateSystemDefaultDevice() != nil {
                    let gpu = try SteelMetalSolver(model: m, options: options)
                    gpu.upload(initial)
                    try gpu.run(steps: 40, dt: h)
                    var result = initial
                    gpu.download(into: &result)
                    for d in state.qd.indices { XCTAssertEqual(result.qd[d], state.qd[d], accuracy: 2e-4) }
                    for q in state.q.indices { XCTAssertEqual(result.q[q], state.q[q], accuracy: 2e-4) }
                }
            }
        }
    }

    /// As in Newton, passive springs act on scalar coordinates only. A ball stiffness set on the
    /// model directly is rejected by the CPU, Metal and colored solvers; ball damping runs.
    func testBallPassiveStiffnessIsRejectedAndBallDampingRuns() throws {
        var m = model(.ball, k: 0, c: 0.7)
        XCTAssertNil(m.passiveMaterialUnsupportedReason())
        XCTAssertNoThrow(try SteelCPUSolver(model: m, options: options, configuration: SteelSolverConfiguration()))
        XCTAssertNoThrow(try ColoredSceneInput(name: "ball", model: m, state: SteelState(model: m), options: options,
                                               frameDuration: 0.01, substeps: 1))
        m.passiveStiffness[2] = 12
        let reason = try XCTUnwrap(m.passiveMaterialUnsupportedReason())
        XCTAssertTrue(reason.contains("no passive stiffness"), reason)
        XCTAssertThrowsError(try SteelCPUSolver(model: m, options: options, configuration: SteelSolverConfiguration())) {
            XCTAssertEqual($0 as? SteelConfigurationError, .unsupported(reason))
        }
        XCTAssertThrowsError(try ColoredSceneInput(name: "ball", model: m, state: SteelState(model: m), options: options,
                                                   frameDuration: 0.01, substeps: 1))
        if MTLCreateSystemDefaultDevice() != nil {
            XCTAssertThrowsError(try SteelMetalSolver(model: m, options: options)) {
                XCTAssertEqual($0 as? SteelConfigurationError, .unsupported(reason))
            }
        }
    }

    func testInternalDamperPreservesAngularMomentum() throws {
        for scalar in [false, true] {
            let rootVelocity = scalar ? 0 : 5, jointVelocity = scalar ? 1 : 8
            var m = SteelModel(
                articulations: [
                    SteelArticulation(
                        bodies: [
                            SteelBody(mass: 2, inertia: F3(repeating: 2)),
                            SteelBody(mass: 2, inertia: F3(repeating: 2)),
                        ],
                        joints: [
                            SteelJoint(type: scalar ? .revolute : .free, parent: -1, child: 0),
                            SteelJoint(type: scalar ? .revolute : .ball, parent: 0, child: 1, passiveDamping: 6),
                        ])
                ],
                worlds: 1, gravity: .zero)
            m.groundEnabled = false
            var initial = SteelState(model: m)
            initial.qd[rootVelocity] = 2
            initial.qd[jointVelocity] = -4
            let cpu = SteelCPUSolver(model: m, options: options)
            var state = initial
            for _ in 0..<20 { try cpu.stepChecked(&state, dt: 0.01) }
            let relative: Float = -4 / pow(1.06, 20)
            XCTAssertEqual(state.qd[jointVelocity], relative, accuracy: 2e-4)
            XCTAssertEqual(4 * state.qd[rootVelocity] + 2 * state.qd[jointVelocity], 0, accuracy: 2e-4)
            let gpu = try SteelMetalSolver(model: m, options: options)
            gpu.upload(initial)
            try gpu.run(steps: 20, dt: 0.01)
            var result = initial
            gpu.download(into: &result)
            XCTAssertEqual(result.qd[jointVelocity], relative, accuracy: 2e-4)
            XCTAssertEqual(4 * result.qd[rootVelocity] + 2 * result.qd[jointVelocity], 0, accuracy: 2e-4)
        }
    }

    private func rope(c: Float, worlds: Int = 1) -> SteelModel {
        let base = SteelChainTests.chain(links: 8)
        var bodies = base.bodies
        bodies[7].mass *= 20
        bodies[7].inertia *= 20
        let joints = base.joints.map { j in
            SteelJoint(
                type: .ball, parent: j.parent, child: j.child,
                parentAnchor: j.parentAnchor, childAnchor: j.childAnchor,
                armature: 0.001, passiveDamping: c)
        }
        var m = SteelModel(
            articulations: [SteelArticulation(bodies: bodies, joints: joints)],
            worlds: worlds, gravity: F3(0, 0, -10))
        m.groundEnabled = false
        return m
    }

    func testLoadedBallRopeEnergyAndMetalParity() throws {
        let m = rope(c: 0.1)
        var initial = SteelState(model: m)
        let tilt = Quat(angle: 0.7, axis: simd_normalize(F3(1, 1, 0))).vector
        for i in 0..<4 { initial.q[i] = tilt[i] }
        let reader = SteelCPUSolver(model: m, options: options)
        func energy(_ state: SteelState) -> Float {
            reader.qdWork = state.qd
            reader.forwardKinematics(state)
            reader.inverseDynamics(state)
            var total: Float = 0
            for b in 0..<m.bodyCount {
                let v = reader.bodyV[b]
                let arm = reader.bodyComWorld[b] - reader.articulationOrigin[0]
                let linear = v.lin + simd_cross(v.ang, arm)
                let R = simd_float3x3(reader.bodyQ[b].rotation)
                let I = R * simd_float3x3(diagonal: m.bodyInertia[b]) * R.transpose
                total +=
                    -simd_dot(m.gravity, reader.bodyComWorld[b]) * m.bodyMass[b]
                    + 0.5 * m.bodyMass[b] * simd_length_squared(linear) + 0.5 * simd_dot(v.ang, I * v.ang)
            }
            for d in state.qd.indices { total += 0.5 * m.armature[d] * state.qd[d] * state.qd[d] }
            return total
        }
        let startEnergy = energy(initial)
        var reference = initial
        let cpu = SteelCPUSolver(model: m, options: options)
        for _ in 0..<240 {
            try cpu.stepChecked(&reference, dt: 1 / 240)
            XCTAssertLessThanOrEqual(energy(reference), startEnergy + 0.02)
        }
        XCTAssertLessThan(energy(reference), startEnergy - 0.1)
        let gpu = try SteelMetalSolver(model: m, options: options)
        gpu.upload(initial)
        for _ in 0..<12 {
            try gpu.run(steps: 20, dt: 1 / 240)
            var result = initial
            gpu.download(into: &result)
            XCTAssertTrue(result.q.allSatisfy(\.isFinite) && result.qd.allSatisfy(\.isFinite))
            XCTAssertLessThanOrEqual(energy(result), startEnergy + 0.02)
        }
        var result = initial
        gpu.download(into: &result)
        XCTAssertLessThan(energy(result), startEnergy - 0.1)
        for i in result.q.indices { XCTAssertEqual(result.q[i], reference.q[i], accuracy: 0.003) }
    }

    /// Under semi-implicit Euler, passive joint damping is integrated
    /// implicitly via `dt * c` on the mass diagonal, matching Newton (`newton-physics/newton#5010`)
    /// and colored Metal: a 1 kg slider at 1 m/s with c = 100 N*s/m over dt = 0.01 s lands at
    /// `1 / (1 + 0.01 * 100) = 0.5 m/s` (explicit damping would zero it).
    func testPassiveDampingIsImplicit() throws {
        var m = SteelModel(
            articulations: [
                SteelArticulation(
                    bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
                    joints: [
                        SteelJoint(type: .prismatic, parent: -1, child: 0, passiveDamping: 100)
                    ])
            ], worlds: 1, gravity: .zero)
        m.groundEnabled = false
        var newton = SteelOptions()
        newton.iterations = 0
        newton.velocityIterations = 0
        newton.massMatrixInterval = 1

        var cpuState = SteelState(model: m)
        cpuState.qd[0] = 1
        let cpu = SteelCPUSolver(model: m, options: newton)
        try cpu.stepChecked(&cpuState, dt: 0.01)
        XCTAssertEqual(cpuState.qd[0], 0.5, accuracy: 1e-4)

        if MTLCreateSystemDefaultDevice() != nil {
            var initial = SteelState(model: m)
            initial.qd[0] = 1
            let gpu = try SteelMetalSolver(model: m, options: newton)
            gpu.upload(initial)
            try gpu.run(steps: 1, dt: 0.01)
            var gpuState = initial
            gpu.download(into: &gpuState)
            XCTAssertEqual(gpuState.qd[0], 0.5, accuracy: 1e-4)
            XCTAssertEqual(gpuState.qd[0], cpuState.qd[0], accuracy: 1e-5)

            // Reused mass factor (massMatrixInterval = 4) keeps dt * c on the diagonal across 4 steps: 0.5^4 = 0.0625.
            var reused = newton
            reused.massMatrixInterval = 4
            var cpuReused = SteelState(model: m)
            cpuReused.qd[0] = 1
            let cpuR = SteelCPUSolver(model: m, options: reused)
            for _ in 0..<4 { try cpuR.stepChecked(&cpuReused, dt: 0.01) }
            XCTAssertEqual(cpuReused.qd[0], 0.0625, accuracy: 1e-4)
            let gpuR = try SteelMetalSolver(model: m, options: reused)
            gpuR.upload(initial)
            try gpuR.run(steps: 4, dt: 0.01)
            var gpuReused = initial
            gpuR.download(into: &gpuReused)
            XCTAssertEqual(gpuReused.qd[0], 0.0625, accuracy: 1e-4)
            XCTAssertEqual(gpuReused.qd[0], cpuReused.qd[0], accuracy: 1e-5)

            // Stiff damping (dt * c / M = 5 > 2, unstable under explicit damping): v_new = 1 / 6.
            var stiffModel = SteelModel(
                articulations: [
                    SteelArticulation(
                        bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
                        joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, passiveDamping: 500)])
                ], worlds: 1, gravity: .zero)
            stiffModel.groundEnabled = false
            var stiffInit = SteelState(model: stiffModel)
            stiffInit.qd[0] = 1
            let gpuStiff = try SteelMetalSolver(model: stiffModel, options: newton)
            gpuStiff.upload(stiffInit)
            try gpuStiff.run(steps: 2, dt: 0.01)
            var stiffOut = stiffInit
            gpuStiff.download(into: &stiffOut)
            XCTAssertEqual(stiffOut.qd[0], Float(1.0 / 36.0), accuracy: 1e-4)
        }
    }

    func testMaterialDynamicsCost() throws {
        guard let path = ProcessInfo.processInfo.environment["STEEL_PASSIVE_COST_OUTPUT"] else {
            throw XCTSkip("opt-in passive rope dynamics cost")
        }
        try skipUnlessPerformanceReady()
        var records: [[String: Any]] = []
        for worlds in [1, 1024] {
            for (name, c) in [("free", Float(0)), ("damped", 0.1)] {
                try autoreleasepool {
                    let m = rope(c: c, worlds: worlds)
                    let gpu = try SteelMetalSolver(
                        model: m, options: options,
                        capacity: SteelCapacity(maxRowsPerWorld: 16, maxContactPairsPerWorld: 1))
                    var initial = SteelState(model: m)
                    let tilt = Quat(angle: 0.7, axis: simd_normalize(F3(1, 1, 0))).vector
                    for w in 0..<worlds {
                        for i in 0..<4 { initial.q[w * 32 + i] = tilt[i] }
                    }
                    var times: [Double] = []
                    for repeatIndex in 0..<5 {
                        gpu.upload(initial, resetSolverHistory: true)
                        try gpu.run(steps: 60, dt: 1 / 240)
                        if repeatIndex > 0 { times.append(gpu.lastGPUTime / 60) }
                    }
                    var result = initial
                    gpu.download(into: &result)
                    XCTAssertTrue(result.q.allSatisfy(\.isFinite) && result.qd.allSatisfy(\.isFinite))
                    for w in 1..<worlds {
                        XCTAssertEqual(Array(result.q[(w * 32)..<(w * 32 + 32)]), Array(result.q.prefix(32)))
                    }
                    let seconds = times.sorted()[times.count / 2]
                    records.append([
                        "material": name, "worlds": worlds, "gpuSecondsPerStep": seconds,
                        "worldStepsPerGPUSecond": Double(worlds) / seconds,
                        "scope": "eight ball links and 20x payload; dynamics only; different material physics",
                    ])
                    print("PASSIVE_COST \(worlds) \(name): \(seconds*1000) ms/step")
                }
            }
        }
        try JSONSerialization.data(withJSONObject: records, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: path))
    }
}

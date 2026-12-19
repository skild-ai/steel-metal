// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Scene
@testable import Solver
import Collision
import Darwin

final class SteelFrictionLawTests: XCTestCase {
    func testNewtonFrictionUsesFactorRowsWithoutDormantContactTrees() throws {
        // Keep the anchor geometry away from Newton's isotropic-footprint
        // threshold, where CPU/GPU float32 rounding may select different anchors.
        let half = F3(0.15, 0.1, 0.07)
        let inertia = F3(half.y * half.y + half.z * half.z,
                         half.x * half.x + half.z * half.z,
                         half.x * half.x + half.y * half.y) / 3
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: inertia, shape: .box(half))],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        let model = SteelModel(articulations: [art, art], worlds: 33, gravity: F3(0, 0, -10))
        for mode in [SteelFrictionModel.point, .patch] {
            var options = SteelOptions()
            options.frictionModel = mode
            options.iterations = 8
            options.velocityIterations = 1
            options.angularDamping = 0
            func makeSolver(dense: Bool) throws -> SteelMetalSolver {
                let original = ProcessInfo.processInfo.environment["STEEL_ROWS"]
                if dense { setenv("STEEL_ROWS", "dense", 1) }
                else { unsetenv("STEEL_ROWS") }
                defer {
                    if let original { setenv("STEEL_ROWS", original, 1) }
                    else { unsetenv("STEEL_ROWS") }
                }
                return try SteelMetalSolver(model: model, options: options)
            }
            let gpu = try makeSolver(dense: false)
            let dense = try makeSolver(dense: true)
            XCTAssertTrue(gpu.factorRows)
            XCTAssertFalse(dense.factorRows)
            var denseState = SteelState(model: model)
            for w in 0..<model.worldCount {
                denseState.q[w * 14 + 2] = half.z
                denseState.q[w * 14 + 7] = 3
                denseState.q[w * 14 + 9] = half.z
                denseState.qd[w * 12] = 0.03
                denseState.appliedTau[w * 12] = 1
            }
            var gpuState = denseState
            gpu.upload(gpuState)
            dense.upload(denseState)
            for frame in 0..<8 {
                try dense.run(steps: 1, dt: 1 / 240)
                dense.download(into: &denseState)
                try gpu.run(steps: 1, dt: 1 / 240)
                gpu.download(into: &gpuState)
                let actual: [Float] = gpuState.q + gpuState.qd, expected: [Float] = denseState.q + denseState.qd
                let difference = zip(actual, expected).map { abs($0 - $1) }.max() ?? 0
                XCTAssertLessThanOrEqual(difference, 2e-4, "mode=\(mode), frame=\(frame)")
            }
        }
    }

    func testFactorSnapshotSkipsZeroDofArticulationAtSameStart() throws {
        let fixed = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none)],
            joints: [SteelJoint(type: .fixed, parent: -1, child: 0)])
        let free = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none)],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [fixed, free, free], worlds: 1)
        model.groundEnabled = false
        model.contactBodyOfShape = [1, -1]
        let gpu = try SteelMetalSolver(model: model, options: SteelOptions())
        gpu.upload(SteelState(model: model))
        var contacts = RigidContactStream(capacity: 1)
        contacts.append(
            RigidContactRecord(
                shapeA: 0, shapeB: 1, worldIndex: 0,
                pointA: .zero, thicknessA: 0, pointB: .zero, thicknessB: 0,
                normal: F3(0, 0, -1), friction: 0.5),
            material: RigidContactMaterial(restitution: 0, staticFriction: 0.5))
        try gpu.run(steps: 1, dt: 1 / 240, contacts: contacts)
        let snapshot = gpu.debugSnapshot()
        XCTAssertGreaterThan(snapshot.rowCount, 0)
        XCTAssertTrue(snapshot.response.allSatisfy(\.isFinite))
    }

    func testEccentricSlidingContactConvergesAtOddAndEvenSweepCounts() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.02))
        let joint = SteelJoint(type: .free, parent: -1, child: 0, armature: 0)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [joint])], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        var initial = SteelState(model: model)
        initial.q[2] = 0.4
        initial.qd[0] = 12
        initial.qd[2] = -1

        var contacts = RigidContactStream(capacity: 1)
        contacts.append(
            .init(shapeA: 0, shapeB: 1, worldIndex: 0, pointA: F3(-0.1, 0, -0.4), thicknessA: 0,
                  pointB: F3(-0.1, 0, 0), thicknessB: 0, normal: F3(0, 0, -1), friction: 1),
            material: .init(restitution: 0, staticFriction: 1))

        // For a normal impulse N the sliding impulse is -N in x. Both
        // contribute to the normal speed through the off-center contact.
        let normal: Float = 1 / (1 + 0.1 * 0.1 / 0.02 + 0.1 * 0.4 / 0.02)
        for sweeps in [32, 33] {
            var options = SteelOptions()
            options.iterations = sweeps
            options.velocityIterations = 0
            options.frictionModel = .point
            options.angularDamping = 0
            var cpuState = initial
            let cpu = SteelCPUSolver(model: model, options: options)
            try cpu.step(&cpuState, contacts: contacts, dt: 0.01)
            let gpu = try SteelMetalSolver(model: model, options: options)
            gpu.upload(initial)
            try gpu.run(steps: 1, dt: 0.01, contacts: contacts)
            for snapshot in [cpu.debugSnapshot(state: cpuState), gpu.debugSnapshot()] {
                XCTAssertEqual(snapshot.rowCount, 3)
                XCTAssertEqual(snapshot.positionImpulses[0], normal, accuracy: 2e-4)
                XCTAssertEqual(length(SIMD2(snapshot.positionImpulses[1], snapshot.positionImpulses[2])),
                               normal, accuracy: 2e-4)
            }
        }
    }

    func testFrictionDiskMatchesKnownKKTStatesAcrossBasisAndUnits() {
        for scale: Float in [0.001, 1, 1000] {
            for ratio: Float in [1, 10, 1000] {
                for angle: Float in [0, 0.3, 1.1, 2.4] {
                    let c = cos(angle), s = sin(angle)
                    let k00 = scale * (c * c + ratio * s * s)
                    let k11 = scale * (s * s + ratio * c * c)
                    let k01 = scale * (1 - ratio) * s * c
                    for radius: Float in [0.01, 1, 100] {
                        for sliding in [false, true] {
                            let expected: SIMD2<Float> =
                                SIMD2<Float>(0.6, -0.8) * (radius * (sliding ? Float(1) : Float(0.4)))
                            let eta = sliding ? scale * 2 : 0
                            let b = -SIMD2<Float>(
                                (k00 + eta) * expected.x + k01 * expected.y,
                                k01 * expected.x + (k11 + eta) * expected.y)
                            let actual = steelFrictionDisk(
                                k00: k00, k11: k11, k01: k01,
                                b: b, radius: radius)
                            XCTAssertLessThanOrEqual(length(actual), radius * (1 + 1e-6))
                            XCTAssertLessThan(
                                length(actual - expected) / radius, 2e-4,
                                "scale=\(scale) ratio=\(ratio) angle=\(angle) slide=\(sliding)")
                        }
                    }
                }
            }
        }
        XCTAssertEqual(
            steelFrictionDisk(
                k00: 1, k11: 1, k01: 0,
                b: SIMD2(2, 3), radius: 0), .zero)
    }

    func testFrictionDiskResolvesNearlyBlockedTangent() {
        // Construct the constrained minimizer independently from KKT:
        // b = -(K + eta I)p, eta > 0, |p| = radius. A weak/blocked tangent
        // puts the multiplier far below the spectral upper bracket; starting
        // there with a norm residual can exhaust the iteration budget.
        for scale: Float in [0.001, 1, 1000] {
            for response: Float in [0, 1e-6, 1e-4, 0.01] {
                for radius: Float in [0.001, 1, 1000] {
                    let expected = SIMD2<Float>(-sqrt(0.99), -0.1) * radius
                    let k00 = response * scale, k11 = scale, eta = 1e-4 * scale
                    let b = -SIMD2((k00 + eta) * expected.x, (k11 + eta) * expected.y)
                    let actual = steelFrictionDisk(
                        k00: k00, k11: k11, k01: 0,
                        b: b, radius: radius)
                    XCTAssertLessThanOrEqual(length(actual), radius * (1 + 1e-6))
                    XCTAssertLessThan(
                        length(actual - expected) / radius, 2e-5,
                        "scale=\(scale) response=\(response) radius=\(radius)")
                }
            }
        }
    }

    func testSlidingImpulseOpposesActualSlipForAnisotropicPointResponse() throws {
        for articulated in [false, true] {
            var art = SteelSystemTests.freeBox(
                half: F3(0.5, 0.12, 0.08), mass: 1, at: F3(0, 0, 0.1))
            if articulated {
                art.bodies.append(SteelBody(mass: 1, inertia: F3(0.002, 0.06, 0.07)))
                art.joints.append(
                    SteelJoint(
                        type: .revolute, parent: 0, child: 1,
                        parentAnchor: Transform(position: F3(0.3, 0.2, 0), rotation: Quat(real: 1, imag: .zero)),
                        axis: F3(0, 1, 0)))
            }
            var model = SteelModel(
                articulations: [art],
                worlds: 1, gravity: .zero)
            model.groundEnabled = false
            model.contactBodyOfShape = [articulated ? 1 : 0, -1]
            var options = SteelOptions()
            options.iterations = 1
            options.velocityIterations = 0
            options.angularDamping = 0
            options.contactRegularization = 0
            for backend in ["cpu", "serial"] {
                var state = SteelState(model: model)
                state.qd[0] = 3
                state.qd[1] = 2
                state.qd[2] = -1
                var contacts = RigidContactStream(capacity: 1)
                contacts.append(
                    RigidContactRecord(
                        shapeA: 0, shapeB: 1, worldIndex: 0,
                        feature: 0, pointA: F3(0.4, 0.1, -0.1), thicknessA: 0,
                        pointB: articulated ? F3(0.7, 0.3, 0) : F3(0.4, 0.1, 0), thicknessB: 0,
                        normal: F3(0, 0, -1), friction: 0.7),
                    material: RigidContactMaterial(restitution: 0, staticFriction: 0.7))
                let snapshot: SteelDebugSnapshot
                if backend == "cpu" {
                    let cpu = SteelCPUSolver(model: model, options: options)
                    try cpu.step(&state, contacts: contacts, dt: 0.01)
                    snapshot = cpu.debugSnapshot(state: state)
                } else {
                    let gpu = try SteelMetalSolver(model: model, options: options)

                    gpu.upload(state)
                    try gpu.run(steps: 1, dt: 0.01, contacts: contacts)
                    gpu.download(into: &state)
                    snapshot = gpu.debugSnapshot()
                }
                XCTAssertEqual(snapshot.rowCount, 3)
                let p = SIMD2(snapshot.positionImpulses[1], snapshot.positionImpulses[2])
                var slip = SIMD2<Float>.zero
                let n = snapshot.dofCount
                for d in 0..<n {
                    slip.x += snapshot.jacobian[n + d] * snapshot.constraintVelocities[d]
                    slip.y += snapshot.jacobian[2 * n + d] * snapshot.constraintVelocities[d]
                }
                let normalizedCross = (p.x * slip.y - p.y * slip.x) / (length(p) * length(slip))
                print("FRICTION_LAW \(backend): impulse \(p), slip \(slip), direction error \(normalizedCross)")
                XCTAssertGreaterThan(length(slip), 1, "fixture must slide")
                XCTAssertLessThan(dot(p, slip), 0, "friction must dissipate")
                XCTAssertEqual(length(p), 0.7 * snapshot.positionImpulses[0], accuracy: 2e-5)
                XCTAssertEqual(normalizedCross, 0, accuracy: 2e-5, backend)
                if !articulated {
                    // Newton solves velocities at the step's starting pose (the identity here) and
                    // only then updates the orientation, so the angular momentum the contact
                    // delivered is I omega in that frame.
                    let omega = F3(state.qd[3], state.qd[4], state.qd[5])
                    let momentum = model.bodyInertia[0] * omega
                    var impulse = F3.zero
                    for row in 0..<3 {
                        for k in 0..<3 {
                            impulse[k] += snapshot.jacobian[row * n + 3 + k] * snapshot.positionImpulses[row]
                        }
                    }
                    XCTAssertLessThan(length(momentum - impulse), 3e-5, backend)
                }
            }
        }
    }
}

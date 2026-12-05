// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Metal
import Scene
@testable import Solver

final class SteelImpactTests: XCTestCase {
    func testUniformPlasticArrivalsKeepCoupledPatchAndAnalyticTargets() throws {
        for rate: Float in [120, 240] {
            for acceleration: Float in [-9.81, 0] {
                for phase: Float in [0.25, 0.75] {
                    let dt = 1 / rate, arrival = phase * dt
                    let gap = arrival - 0.5 * acceleration * arrival * arrival
                    var model = SteelModel(
                        articulations: [
                            SteelSystemTests.freeBox(
                                half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1 + gap))
                        ],
                        worlds: 1, gravity: F3(0, 0, acceleration))
                    model.contactBodyOfShape = [0]
                    var contacts = RigidContactStream(capacity: 4)
                    for (i, p) in [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(0.1, 0.1, 0), F3(-0.1, 0.1, 0)].enumerated()
                    {
                        contacts.append(
                            RigidContactRecord(
                                shapeA: 0, shapeB: -1, worldIndex: 0,
                                feature: Int32(i), pointA: p - F3(0, 0, 0.1), thicknessA: 0,
                                pointB: p, thicknessB: 0, normal: F3(0, 0, -1), friction: 0),
                            material: RigidContactMaterial(restitution: 0))
                    }
                    var options = SteelOptions.steelNative
                    options.contactRegularization = 0
                    options.angularDamping = 0
                    for backend in ["cpu", "serial"] {
                        var state = SteelState(model: model)
                        state.qd[2] = -1
                        let rows: Int
                        if backend == "cpu" {
                            let cpu = SteelCPUSolver(model: model, options: options)
                            try cpu.step(&state, contacts: contacts, dt: dt)
                            rows = cpu.rows[0].count
                        } else {
                            let gpu = try SteelMetalSolver(model: model, options: options)
                            gpu.upload(state)
                            try gpu.run(steps: 1, dt: dt, contacts: contacts)
                            gpu.download(into: &state)
                            rows = gpu.debugSnapshot().rowCount
                        }
                        XCTAssertEqual(rows, 6, "uniform plastic targets retain the coupled patch: \(backend)")
                        XCTAssertEqual(state.q[2], 0.1, accuracy: 2e-6, backend)
                        XCTAssertLessThan(state.qd.map(abs).max()!, 2e-5, backend)
                    }
                }
            }
        }
    }

    /// The default (Newton) friction patches on a hand-built model: no patch
    /// leaf table, ground contacts on shape -1. Both backends must step it.
    func testDefaultFrictionPatchesStepHandBuiltGroundContacts() throws {
        let dt: Float = 1 / 120, gap: Float = 0.002
        var model = SteelModel(
            articulations: [SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1 + gap))],
            worlds: 1, gravity: F3(0, 0, -9.81))
        model.contactBodyOfShape = [0]
        var contacts = RigidContactStream(capacity: 4)
        for (i, p) in [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(0.1, 0.1, 0), F3(-0.1, 0.1, 0)].enumerated() {
            contacts.append(
                RigidContactRecord(
                    shapeA: 0, shapeB: -1, worldIndex: 0, feature: Int32(i), pointA: p - F3(0, 0, 0.1), thicknessA: 0,
                    pointB: p, thicknessB: 0, normal: F3(0, 0, -1), friction: 0.5),
                material: RigidContactMaterial(restitution: 0))
        }
        var heights: [Float] = []
        for backend in ["cpu", "serial"] {
            var state = SteelState(model: model)
            state.qd[2] = -1
            if backend == "cpu" {
                try SteelCPUSolver(model: model, options: SteelOptions()).step(&state, contacts: contacts, dt: dt)
            } else {
                let gpu = try SteelMetalSolver(model: model, options: SteelOptions())
                gpu.upload(state)
                try gpu.run(steps: 1, dt: dt, contacts: contacts)
                gpu.download(into: &state)
            }
            XCTAssertTrue((state.q + state.qd).allSatisfy(\.isFinite), backend)
            XCTAssertGreaterThan(state.q[2], 0.1 - 1e-4, "no penetration: \(backend)")
            XCTAssertLessThan(state.q[2], 0.1 + gap, "the speculative contact caught the box: \(backend)")
            heights.append(state.q[2])
        }
        XCTAssertEqual(heights[0], heights[1], accuracy: 1e-5)
    }

    func testPackedRotatingImpactsKeepWorldsIndependent() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let box = SteelSystemTests.freeBox(
            half: F3(repeating: 0.1), mass: 1,
            friction: 0, restitution: 1, at: F3(0, 0, 0.1))
        let dummy = SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(4, 0, 3))
        var model = SteelModel(articulations: [box, dummy], worlds: 33, gravity: .zero)
        model.groundRestitution = 1
        model.groundFriction = 0
        var options = SteelOptions.steelNative
        options.angularDamping = 0
        options.contactRegularization = 0
        options.velocityIterations = 0
        options.frictionEnabled = false
        let gpu = try SteelMetalSolver(
            model: model, options: options,
            capacity: SteelCapacity(maxRowsPerWorld: 64))
        XCTAssertGreaterThan(gpu.serialWorldDofs, 0)
        var state = SteelState(model: model)
        for w in 0..<33 {
            state.q[w * 14 + 2] += Float(w % 3) / 3 / 240
            state.qd[w * 12 + 3] = w.isMultiple(of: 2) ? 10 : -10
        }
        gpu.upload(state)
        try gpu.run(steps: 1, dt: 1 / 240)
        gpu.download(into: &state)
        for w in 0..<33 {
            XCTAssertEqual(state.qd[w * 12 + 2], 0.8, accuracy: 2e-4, "world=\(w)")
            XCTAssertEqual(
                state.qd[w * 12 + 3], w.isMultiple(of: 2) ? -2 : 2,
                accuracy: 2e-3, "world=\(w)")
            XCTAssertEqual(state.qd[w * 12 + 8], 0, accuracy: 1e-6, "dummy world=\(w)")
        }
    }

    func testRotatingFaceImpactPreservesWitnessRestitution() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        // The patch center is stationary but one edge arrives at 1 m/s.
        // Its two equal impulses have the analytic response 1/m + r²/I.
        for articulated in [false, true] {
            for mass: Float in [0.01, 1, 100] {
                for restitution: Float in [0, 0.5, 1] {
                    var box = SteelSystemTests.freeBox(
                        half: F3(repeating: 0.1),
                        mass: mass, friction: 0, restitution: restitution, at: F3(0, 0, 0.1))
                    if articulated {
                        // A free hinge on the spin axis shares translation but
                        // leaves its child's absolute spin unchanged by impact.
                        box.bodies.append(SteelBody(mass: mass * 0.25, inertia: box.bodies[0].inertia * 0.25))
                        box.joints.append(
                            SteelJoint(
                                type: .revolute, parent: 0, child: 1,
                                parentAnchor: Transform(position: F3(0.2, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                                axis: F3(1, 0, 0), armature: 0))
                    }
                    let dummy = SteelSystemTests.freeBox(
                        half: F3(repeating: 0.1),
                        mass: 1, friction: 0, at: F3(4, 0, 3))
                    var model = SteelModel(articulations: [box, dummy], worlds: 1, gravity: .zero)
                    model.groundRestitution = restitution
                    model.groundFriction = 0
                    var options = SteelOptions.steelNative
                    options.angularDamping = 0
                    options.frictionEnabled = false
                    options.contactRegularization = 0
                    options.velocityIterations = 0
                    let inertia = box.bodies[0].inertia.x
                    let totalMass = mass * (articulated ? 1.25 : 1)
                    let response = 1 / totalMass + 0.01 / inertia
                    let impulse = (1 + restitution) / response
                    let expectedLinear = impulse / totalMass
                    let expectedAngular = 10 - 0.1 * impulse / inertia
                    let childEnergy: Float = articulated ? 0.5 * inertia * 0.25 * 100 : 0
                    let initialEnergy = 0.5 * inertia * 100 + childEnergy
                    let expectedEnergy = initialEnergy - 0.5 * (1 - restitution * restitution) / response
                    for rate: Float in [120, 240] {
                        for fraction: Float in [0, 0.25, 0.75] {
                            for metal in [false, true] {
                                var state = SteelState(model: model)
                                state.qd[3] = 10
                                state.q[2] += fraction / rate
                                if metal {
                                    let gpu = try SteelMetalSolver(
                                        model: model, options: options,
                                        capacity: SteelCapacity(maxRowsPerWorld: 64))
                                    gpu.upload(state)
                                    try gpu.run(steps: 1, dt: 1 / rate)
                                    gpu.download(into: &state)
                                } else {
                                    try SteelCPUSolver(model: model, options: options).stepChecked(&state, dt: 1 / rate)
                                }
                                let context =
                                    "\(metal ? "metal" : "cpu") articulated=\(articulated) mass=\(mass) e=\(restitution) rate=\(rate) phase=\(fraction)"
                                XCTAssertEqual(state.qd[2], expectedLinear, accuracy: 2e-4, context)
                                XCTAssertEqual(state.qd[3], expectedAngular, accuracy: 2e-3, context)
                                let v = F3(state.qd[0], state.qd[1], state.qd[2])
                                let omega = F3(state.qd[3], state.qd[4], state.qd[5])
                                var energy = 0.5 * mass * length_squared(v) + 0.5 * inertia * length_squared(omega)
                                if articulated {
                                    XCTAssertEqual(state.qd[3] + state.qd[6], 10, accuracy: 2e-3, context)
                                    XCTAssertLessThan(abs(state.qd[4]) + abs(state.qd[5]), 2e-3, context)
                                    let rotation = Quat(real: state.q[6], imag: F3(state.q[3], state.q[4], state.q[5]))
                                    let axis = rotation.act(F3(1, 0, 0))
                                    energy +=
                                        0.5 * mass * 0.25 * length_squared(v + cross(omega, axis * 0.2))
                                        + 0.5 * inertia * 0.25 * length_squared(omega + axis * state.qd[6])
                                }
                                XCTAssertEqual(
                                    energy / initialEnergy, expectedEnergy / initialEnergy, accuracy: 2e-4, context)
                            }
                        }
                    }
                }
            }
        }
    }

    func testPlasticImpactsStoreTerminalVelocityWithoutOptionalRelaxation() throws {
        // Restitution thresholds suppress rebound, not the collision itself.
        try checkPlasticImpacts([(0, 3, 0), (0, 0.1, 0), (1, 0.1, 0), (0, 3, -9.81)])
    }

    func testSeparatingAccelerationImpactAccuracy() throws {
        guard ProcessInfo.processInfo.environment["STEEL_IMPACT_ACCURACY"] == "1" else {
            throw XCTSkip("H02: strict force/position-clock acceptance")
        }
        try checkPlasticImpacts([(0, 3, 10)])
    }

    func testImpactDoesNotChangeOrthogonalDriveEquation() throws {
        let h: Float = 1 / 60, arrival: Float = 0.99 * h
        let gap = 3 * arrival - 5 * arrival * arrival
        for cap: Float in [1000, .infinity] {
            let art = SteelArticulation(
                bodies: [
                    SteelBody(mass: 1, inertia: F3(repeating: 0.1)),
                    SteelBody(
                        mass: 1, inertia: F3(repeating: 0.004), shape: .sphere(radius: 0.1), friction: 0, restitution: 0
                    ),
                ],
                joints: [
                    SteelJoint(
                        type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0),
                        targetKe: 200, targetKd: 20, effortLimit: cap),
                    SteelJoint(
                        type: .prismatic, parent: 0, child: 1,
                        parentAnchor: Transform(position: F3(0, 0, 0.1 + gap), rotation: Quat(real: 1, imag: .zero)),
                        axis: F3(0, 0, 1)),
                ])
            var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(10, 0, 10))
            model.groundFriction = 0
            var options = SteelOptions.steelNative
            options.contactRegularization = 0
            options.angularDamping = 0
            options.velocityIterations = 0
            options.contactMargin = 0.1
            for metal in [false, true] {
                var state = SteelState(model: model)
                state.qd[1] = -3
                if metal {
                    let solver = try SteelMetalSolver(
                        model: model, options: options,
                        capacity: SteelCapacity(maxRowsPerWorld: 32))
                    solver.upload(state)
                    try solver.run(steps: 1, dt: h)
                    solver.download(into: &state)
                } else {
                    try SteelCPUSolver(model: model, options: options).stepChecked(&state, dt: h)
                }
                // The z collision cannot affect the independent x-axis drive.
                // Check the authored endpoint PD equation against its actual
                // completed pose and velocity, including the 10 ppm mass load.
                let impulse = 2 * 1.00001 * state.qd[0] - 20 * h
                let authored = h * (-200 * state.q[0] - 20 * state.qd[0])
                XCTAssertEqual(
                    impulse, authored, accuracy: 2e-5,
                    "cap=\(cap) mode=\(metal ? "metal" : "cpu")")
            }
        }
    }

    private func checkPlasticImpacts(_ cases: [(Float, Float, Float)]) throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let phases: [Float] = [0, 0.1, 0.5, 0.9, 0.99]
        for (restitution, speed, acceleration) in cases {
            let ball = SteelSystemTests.freeSphere(
                radius: 0.1, mass: 1,
                friction: 0, restitution: restitution, at: F3(0, 0, 0.1))
            let dummy = SteelArticulation(
                bodies: [
                    SteelBody(
                        mass: 1,
                        inertia: F3(repeating: 0.1))
                ],
                joints: [
                    SteelJoint(
                        type: .free,
                        parent: -1, child: 0, armature: 0)
                ])
            var model = SteelModel(
                articulations: [ball, dummy], worlds: phases.count,
                gravity: F3(0, 0, acceleration))
            model.groundRestitution = restitution
            model.groundFriction = 0
            for rate: Float in [60, 120, 240] {
                let h = 1 / rate
                var initial = SteelState(model: model)
                for w in phases.indices {
                    let time = h * phases[w]
                    initial.q[w * 14 + 2] += speed * time - 0.5 * acceleration * time * time
                    initial.qd[w * 12 + 2] = -speed
                }
                for metal in [false, true] {
                    var options = SteelOptions.steelNative
                    options.angularDamping = 0
                    options.velocityIterations = 0
                    options.contactMargin = 0.1
                    options.contactRegularization = 0
                    var state = initial
                    if metal {
                        let gpu = try SteelMetalSolver(
                            model: model, options: options,
                            capacity: SteelCapacity(maxRowsPerWorld: 32))
                        gpu.upload(initial)
                        try gpu.run(steps: 1, dt: h)
                        gpu.download(into: &state)
                    } else {
                        try SteelCPUSolver(model: model, options: options).stepChecked(&state, dt: h)
                    }
                    for w in phases.indices {
                        let context =
                            "\(metal ? "metal" : "cpu") rate=\(rate) e=\(restitution) speed=\(speed) acceleration=\(acceleration) phase=\(phases[w])"
                        let remaining = h * (1 - phases[w])
                        let separatingAcceleration = max(acceleration, 0)
                        XCTAssertEqual(
                            state.q[w * 14 + 2], 0.1 + 0.5 * separatingAcceleration * remaining * remaining,
                            accuracy: 3e-6, context)
                        XCTAssertEqual(
                            state.qd[w * 12 + 2], separatingAcceleration * remaining,
                            accuracy: 3e-5, context)
                    }
                }
            }
        }
    }

    func testFiniteMotorArrivalsCompleteWithoutFreeFlightPrediction() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        for jointStop in [false, true] {
            let body = SteelBody(
                mass: 1, inertia: F3(repeating: 0.004),
                shape: jointStop ? .none : .sphere(radius: 0.1), friction: 0, restitution: 0)
            let driven = SteelArticulation(
                bodies: [body],
                joints: [
                    SteelJoint(
                        type: .prismatic,
                        parent: -1, child: 0,
                        parentAnchor: Transform(position: F3(0, 0, 0.1), rotation: Quat(real: 1, imag: .zero)),
                        axis: F3(0, 0, 1), armature: 0, targetKe: 1000, targetKd: 0, effortLimit: 1000,
                        limitLower: jointStop ? 0 : -.infinity)
                ])
            let dummy = SteelArticulation(
                bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
                joints: [SteelJoint(type: .free, parent: -1, child: 0, armature: 0)])
            let gaps: [Float] = [0.001, 0.003, 0.006]
            var model = SteelModel(articulations: [driven, dummy], worlds: gaps.count, gravity: .zero)
            model.groundEnabled = !jointStop
            var initial = SteelState(model: model)
            for w in gaps.indices {
                initial.q[w * 8] = gaps[w]
                initial.targetPos[w * 7] = -1
            }
            for rate: Float in [60, 120, 240] {
                for relaxation in [0, 1] {
                    for metal in [false, true] {
                        var options = SteelOptions.steelNative
                        options.angularDamping = 0
                        options.contactRegularization = 0
                        options.contactMargin = 0.1
                        options.velocityIterations = relaxation
                        var state = initial
                        if metal {
                            let gpu = try SteelMetalSolver(
                                model: model, options: options,
                                capacity: SteelCapacity(maxRowsPerWorld: 32))

                            gpu.upload(initial)
                            try gpu.run(steps: 1, dt: 1 / rate)
                            gpu.download(into: &state)
                        } else {
                            try SteelCPUSolver(model: model, options: options).stepChecked(&state, dt: 1 / rate)
                        }
                        for w in gaps.indices {
                            let context =
                                "jointStop=\(jointStop) \(metal ? "metal" : "cpu") rate=\(rate) relaxation=\(relaxation) gap=\(gaps[w])"
                            XCTAssertEqual(state.q[w * 8], 0, accuracy: 3e-6, context)
                            XCTAssertEqual(state.qd[w * 7], 0, accuracy: 3e-5, context)
                        }
                    }
                }
            }
        }
    }

    func testJointStopsStoreTerminalVelocityAtAllEventPhases() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let phases: [Float] = [0, 0.1, 0.49, 0.5, 0.9, 0.99]
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let dummy = SteelArticulation(
            bodies: [body], joints: [SteelJoint(type: .free, parent: -1, child: 0, armature: 0)])
        for type: SteelJointType in [.prismatic, .revolute] {
            for side: Float in [-1, 1] {
                let joint = SteelJoint(
                    type: type, parent: -1, child: 0, axis: F3(0, 0, 1), armature: 0,
                    limitLower: side < 0 ? 0 : -.infinity, limitUpper: side > 0 ? 0 : .infinity)
                var model = SteelModel(
                    articulations: [SteelArticulation(bodies: [body], joints: [joint]), dummy],
                    worlds: phases.count, gravity: .zero)
                model.groundEnabled = false
                for rate: Float in [60, 120, 240] {
                    let h = 1 / rate
                    var initial = SteelState(model: model)
                    for w in phases.indices {
                        initial.q[w * 8] = -side * 3 * phases[w] * h
                        initial.qd[w * 7] = side * 3
                    }
                    for relaxation in [0, 1] {
                        var options = SteelOptions.steelNative
                        options.angularDamping = 0
                        options.velocityIterations = relaxation
                        for metal in [false, true] {
                            var state = initial
                            if metal {
                                let gpu = try SteelMetalSolver(
                                    model: model, options: options,
                                    capacity: SteelCapacity(maxRowsPerWorld: 16))

                                gpu.upload(initial)
                                try gpu.run(steps: 1, dt: h)
                                gpu.download(into: &state)
                            } else {
                                try SteelCPUSolver(model: model, options: options).stepChecked(&state, dt: h)
                            }
                            for w in phases.indices {
                                let context =
                                    "\(type) side=\(side) \(metal ? "metal" : "cpu") rate=\(rate) relaxation=\(relaxation) phase=\(phases[w])"
                                XCTAssertEqual(state.q[w * 8], 0, accuracy: 3e-6, context)
                                XCTAssertEqual(state.qd[w * 7], 0, accuracy: 3e-5, context)
                            }
                        }
                    }
                }
            }
        }
    }

    func testSimultaneousThreeBodyImpactPreservesMomentumEnergyAndEventPosition() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let h: Float = 0.01
        var model = SteelModel(
            articulations: (-1...1).map {
                SteelSystemTests.freeSphere(
                    radius: 0.1, mass: 1, friction: 0,
                    restitution: 1, at: F3(Float($0) * 0.2, 0, 0))
            }, worlds: 3, gravity: .zero)
        model.groundEnabled = false
        var initial = SteelState(model: model)
        for (w, fraction) in [Float(-0.3), 0.3, 0.9].enumerated() {
            initial.q[w * 21] -= fraction * h
            initial.q[w * 21 + 14] += fraction * h
            initial.qd[w * 18] = 1
            initial.qd[w * 18 + 12] = -1
        }
        for metal in [false, true] {
            var options = SteelOptions.steelNative
            options.angularDamping = 0
            var state = initial
            if metal {
                let gpu = try SteelMetalSolver(
                    model: model, options: options,
                    capacity: SteelCapacity(maxRowsPerWorld: 64))
                gpu.upload(initial)
                try gpu.run(steps: 1, dt: h)
                gpu.download(into: &state)
            } else {
                try SteelCPUSolver(model: model, options: options).stepChecked(&state, dt: h)
            }
            for (w, fraction) in [Float(-0.3), 0.3, 0.9].enumerated() {
                let v = (0..<3).map { state.qd[w * 18 + $0 * 6] }
                XCTAssertEqual(v.reduce(0, +), 0, accuracy: 3e-5)
                XCTAssertEqual(v.reduce(0) { $0 + 0.5 * $1 * $1 }, 1, accuracy: 5e-5)
                XCTAssertEqual(v[0], -1, accuracy: 3e-5)
                XCTAssertEqual(v[2], 1, accuracy: 3e-5)
                XCTAssertEqual(state.q[w * 21], -0.2 - (1 - fraction) * h, accuracy: 3e-6)
                XCTAssertEqual(state.q[w * 21 + 7], 0, accuracy: 3e-6)
                XCTAssertEqual(state.q[w * 21 + 14], 0.2 + (1 - fraction) * h, accuracy: 3e-6)
            }
        }
    }

    func testMetalImpactPhasesAndIndependentWorlds() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let h: Float = 1 / 120, a: Float = -9.81
        for e: Float in [0.01, 0.05, 0.5, 1] {
            let ball = SteelSystemTests.freeSphere(
                radius: 0.1, mass: 1,
                friction: 0, restitution: e, at: F3(0, 0, 0.1))
            // A second, independent body that never touches the ball.
            let dummy = SteelArticulation(
                bodies: [
                    SteelBody(
                        mass: 1,
                        inertia: F3(repeating: 0.1))
                ],
                joints: [
                    SteelJoint(
                        type: .free,
                        parent: -1, child: 0,
                        parentAnchor: Transform(
                            position: F3(10, 0, 3),
                            rotation: Quat(real: 1, imag: .zero)), armature: 0)
                ])
            var model = SteelModel(articulations: [ball, dummy], worlds: 18)
            model.groundRestitution = e
            model.groundFriction = 0
            var initial = SteelState(model: model)
            for w in 0..<18 {
                let time = Float(w - 2) / 16 * h
                initial.q[w * 14 + 2] = w == 0 ? 0.6 : (w == 1 ? 0.1 : 0.1 + 3 * time - 0.5 * a * time * time)
                initial.qd[w * 12 + 2] = w < 2 ? 0 : -3
            }
            var options = SteelOptions.steelNative
            options.angularDamping = 0
            options.contactMargin = 0.1
            let gpu = try SteelMetalSolver(
                model: model, options: options,
                capacity: SteelCapacity(maxRowsPerWorld: 32))
            for velocityIterations in [0, 1] {
                options.velocityIterations = velocityIterations
                gpu.options = options
                let cpu = SteelCPUSolver(model: model, options: options)
                var expected = initial, actual = initial
                try cpu.stepChecked(&expected, dt: h)
                gpu.upload(initial, resetSolverHistory: true)
                try gpu.run(steps: 1, dt: h)
                gpu.download(into: &actual)
                for i in expected.q.indices {
                    XCTAssertEqual(actual.q[i], expected.q[i], accuracy: 3e-6, "q[\(i)]")
                }
                for i in expected.qd.indices {
                    XCTAssertEqual(actual.qd[i], expected.qd[i], accuracy: 3e-5, "qd[\(i)]")
                }
                for w in 2..<18 {
                    let phi = initial.q[w * 14 + 2] - 0.1
                    let targets = try XCTUnwrap(
                        steelImpactTargets(
                            gap: phi,
                            start: -3, predicted: -3 + a * h, restitution: e, dt: h, threshold: 0.5))
                    XCTAssertEqual(actual.q[w * 14 + 2], 0.1 + phi + h * targets.velocity.x, accuracy: 3e-6)
                    XCTAssertEqual(actual.qd[w * 12 + 2], targets.velocity.y, accuracy: 3e-5)
                    let energy = 0.5 * actual.qd[w * 12 + 2] * actual.qd[w * 12 + 2] - a * (actual.q[w * 14 + 2] - 0.1)
                    XCTAssertLessThanOrEqual(energy, 4.5 - a * phi + 1e-4)
                }
            }
        }
    }

    func testConstantAccelerationImpactTargetsAcrossEventPhase() throws {
        for rate: Float in [60, 120, 240] {
            let h = 1 / rate
            for fraction: Float in [-0.5, 0, 0.01, 0.25, 0.5, 0.99] {
                for e: Float in [0.05, 0.5, 1] {
                    let acceleration: Float = -9.81, incoming: Float = -3
                    let time = fraction * h
                    let gap = -(incoming * time + 0.5 * acceleration * time * time)
                    let atImpact = incoming + acceleration * time
                    let remaining = h - time
                    let targets = try XCTUnwrap(
                        steelImpactTargets(
                            gap: gap,
                            start: incoming, predicted: incoming + acceleration * h,
                            restitution: e, dt: h, threshold: 0.5))
                    XCTAssertEqual(
                        gap + h * targets.velocity.x,
                        -e * atImpact * remaining + 0.5 * acceleration * remaining * remaining,
                        accuracy: 2e-7)
                    XCTAssertEqual(targets.velocity.y, -e * atImpact + acceleration * remaining, accuracy: 2e-6)
                    let before = 0.5 * incoming * incoming - acceleration * gap
                    let after =
                        0.5 * targets.velocity.y * targets.velocity.y - acceleration * (gap + h * targets.velocity.x)
                    XCTAssertLessThanOrEqual(after, before + 1e-5)
                }
            }
        }
        XCTAssertNil(
            steelImpactTargets(
                gap: 1, start: -3, predicted: -3.1,
                restitution: 1, dt: 0.01, threshold: 0.5))
        XCTAssertNil(
            steelImpactTargets(
                gap: 0, start: 1, predicted: 1,
                restitution: 1, dt: 0.01, threshold: 0.5))
        XCTAssertNil(
            steelImpactTargets(
                gap: -1, start: -1, predicted: -1,
                restitution: 1, dt: 0.01, threshold: 0.5))
        XCTAssertNil(
            steelImpactTargets(
                gap: -0.001, start: 1, predicted: 1,
                restitution: 1, dt: 0.01, threshold: 0.5))
    }

    func testRepeatedNormalBouncesHaveBoundedAnalyticAdvance() throws {
        let targets = try XCTUnwrap(
            steelImpactTargets(
                gap: 0, start: -1,
                predicted: -2, restitution: 0.01, dt: 0.1, threshold: 0.5))
        XCTAssertEqual(targets.velocity, .zero, "the geometric flight-time sum ends before this substep")
        let elastic = try XCTUnwrap(
            steelImpactTargets(
                gap: 0, start: -1,
                predicted: -101, restitution: 1, dt: 10, threshold: 0.5))
        XCTAssertEqual(
            0.5 * elastic.velocity.y * elastic.velocity.y + 10 * elastic.velocity.x * 10, 0.5, accuracy: 1e-4)
    }

    func testCPUReboundDoesNotCreateEnergyWithOrWithoutRelaxation() throws {
        for rate in [60, 120, 240] {
            for offset: Float in [0, 0.004, 0.011, 0.02] {
                for velocityIterations in [0, 1] {
                    let z: Float = 0.6 + offset
                    let art = SteelArticulation(
                        bodies: [
                            SteelBody(
                                mass: 1,
                                inertia: F3(repeating: 0.004), shape: .sphere(radius: 0.1), friction: 0, restitution: 1)
                        ],
                        joints: [
                            SteelJoint(
                                type: .free, parent: -1, child: 0,
                                parentAnchor: Transform(position: F3(0, 0, z), rotation: Quat(real: 1, imag: .zero)),
                                armature: 0)
                        ])
                    var model = SteelModel(articulations: [art], worlds: 1)
                    model.groundRestitution = 1
                    model.groundFriction = 0
                    var options = SteelOptions.steelNative
                    options.angularDamping = 0
                    options.velocityIterations = velocityIterations
                    let cpu = SteelCPUSolver(model: model, options: options)
                    var state = SteelState(model: model)
                    let initialEnergy = 9.81 * (z - 0.1)
                    var peakRebound: Float = 0
                    for _ in 0..<rate {
                        try cpu.stepChecked(&state, dt: 1 / Float(rate))
                        let energy = 0.5 * state.qd[2] * state.qd[2] + 9.81 * (state.q[2] - 0.1)
                        XCTAssertLessThanOrEqual(
                            energy, initialEnergy + 0.001,
                            "rate=\(rate), offset=\(offset), relax=\(velocityIterations)")
                        XCTAssertGreaterThanOrEqual(state.q[2], 0.09999)
                        peakRebound = max(peakRebound, state.qd[2])
                    }
                    // Semi-implicit free flight and sampling after impact can
                    // each lose up to one gravity increment of peak speed.
                    XCTAssertGreaterThan(
                        peakRebound, sqrt(2 * initialEnergy) - 2 * 9.81 / Float(rate),
                        "rate=\(rate), offset=\(offset), relax=\(velocityIterations)")
                }
            }
        }
    }
}

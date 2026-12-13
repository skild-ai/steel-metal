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
        XCTAssertTrue(steelSupportsContactTreeLayout(model))
        for anchorBeta: Float in [0, 0.2] {
            var options = SteelOptions()
            options.frictionAnchorBeta = anchorBeta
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
            XCTAssertNil(gpu.contactTrees)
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
                XCTAssertLessThanOrEqual(difference, 2e-4, "anchorBeta=\(anchorBeta), frame=\(frame)")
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

    func testOpposingForceOnCPU() throws { try checkOpposingForce(backends: ["cpu"]) }
    func testOpposingForceOnMetal() throws { try checkOpposingForce(backends: ["serial"]) }

    private func checkOpposingForce(backends: [String]) throws {
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none)],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        let starts: [Float] = [-0.1, -0.01, 0, 0.01]
        let directions = [F3(1, 0, 0), F3(0, 1, 0), normalize(F3(1, -2, 0))]
        let worlds = starts.count * directions.count
        var model = SteelModel(articulations: [art], worlds: worlds, gravity: F3(0, 0, -10))
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        var options = SteelOptions()
        options.frictionModel = .steelMetal  // steel-metal's friction law (Newton's default is fixed_normal)
        options.iterations = 2
        options.velocityIterations = 1
        options.contactRegularization = 0
        options.angularDamping = 0
        for patch in [false, true] {
            options.patchWrenchContacts = patch
            let points: [F3] =
                patch ? [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(0.1, 0.1, 0), F3(-0.1, 0.1, 0)] : [.zero]
            for backend in backends {
                for force: Float in [5, 9] {
                    for hz: Float in [120, 480] {
                        var state = SteelState(model: model)
                        for w in 0..<worlds {
                            let direction = directions[w / starts.count], speed = starts[w % starts.count]
                            for a in 0..<3 {
                                state.qd[w * 6 + a] = direction[a] * speed
                                state.appliedTau[w * 6 + a] = direction[a] * force
                            }
                        }
                        let cpu = SteelCPUSolver(model: model, options: options)
                        let gpu = backend == "cpu" ? nil : try SteelMetalSolver(model: model, options: options)
                        gpu?.upload(state)
                        for step in 1...Int(hz / 10) {
                            var contacts = RigidContactStream(capacity: worlds * points.count)
                            for w in 0..<worlds {
                                for (feature, p) in points.enumerated() {
                                    contacts.append(
                                        RigidContactRecord(
                                            shapeA: 0, shapeB: 1, worldIndex: Int32(w), feature: Int32(feature),
                                            pointA: p, thicknessA: 0,
                                            pointB: p + F3(state.q[w * 7], state.q[w * 7 + 1], 0), thicknessB: 0,
                                            normal: F3(0, 0, -1), friction: 0.25),
                                        material: RigidContactMaterial(restitution: 0, staticFriction: 0.75))
                                }
                            }
                            if let gpu {
                                try gpu.run(steps: 1, dt: 1 / hz, contacts: contacts)
                                gpu.download(into: &state)
                            } else {
                                try cpu.step(&state, contacts: contacts, dt: 1 / hz)
                            }
                            // Integrate the independent scalar Coulomb law through
                            // stopping: hold below 7.5 N, restart above that threshold.
                            for w in 0..<worlds {
                                let start = starts[w % starts.count], time = Float(step) / hz
                                let stop = start < 0 ? -start / (force + 2.5) : 0
                                let expected: Float
                                if start < 0 && time < stop {
                                    expected = start + (force + 2.5) * time
                                } else if start <= 0 {
                                    expected = force < 7.5 ? 0 : (force - 2.5) * (time - stop)
                                } else {
                                    expected = start + (force - 2.5) * time
                                }
                                let velocity = F3(state.qd[w * 6], state.qd[w * 6 + 1], state.qd[w * 6 + 2])
                                let target = directions[w / starts.count] * expected
                                XCTAssertLessThan(
                                    length(velocity - target), 3e-5,
                                    "\(backend) patch=\(patch) force=\(force) hz=\(hz) step=\(step) world=\(w) got=\(velocity) expected=\(target)"
                                )
                            }
                        }
                    }
                }
            }
        }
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
            options.frictionAnchorBeta = 0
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

    func testStoppingWithOneBlockedTangent() throws {
        // An X slide on a Z slide has a rank-one tangent response. The
        // supporting contact carries both 1 kg bodies, while X moves only one.
        let art = SteelArticulation(
            bodies: (0..<2).map { _ in
                SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none)
            },
            joints: [
                SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1)),
                SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(1, 0, 0)),
            ])
        var model = SteelModel(articulations: [art], worlds: 33, gravity: F3(0, 0, -10))
        model.groundEnabled = false
        model.contactBodyOfShape = [1, -1]
        var options = SteelOptions()
        options.frictionModel = .steelMetal  // steel-metal's friction law (Newton's default is fixed_normal)
        options.iterations = 2
        options.velocityIterations = 1
        options.contactRegularization = 0
        options.angularDamping = 0
        for backend in ["cpu", "serial"] {
            var state = SteelState(model: model)
            for w in 0..<33 {
                state.qd[w * 2 + 1] = -0.01
                state.appliedTau[w * 2 + 1] = 5
            }
            let cpu = SteelCPUSolver(model: model, options: options)
            let gpu = backend == "cpu" ? nil : try SteelMetalSolver(model: model, options: options)
            gpu?.upload(state)
            for step in 1...4 {
                var contacts = RigidContactStream(capacity: 33)
                for w in 0..<33 {
                    contacts.append(
                        RigidContactRecord(
                            shapeA: 0, shapeB: 1, worldIndex: Int32(w),
                            pointA: .zero, thicknessA: 0, pointB: F3(state.q[w * 2 + 1], 0, 0), thicknessB: 0,
                            normal: F3(0, 0, -1), friction: 0.125),
                        material: RigidContactMaterial(restitution: 0, staticFriction: 0.375))
                }
                if let gpu {
                    try gpu.run(steps: 1, dt: 1 / 240, contacts: contacts)
                    gpu.download(into: &state)
                } else {
                    try cpu.step(&state, contacts: contacts, dt: 1 / 240)
                }
                for w in 0..<33 {
                    XCTAssertEqual(state.qd[w * 2 + 1], 0, accuracy: 2e-5, "\(backend) step=\(step) world=\(w)")
                }
            }
        }
    }

    func testMaterialThresholdDoesNotDependOnRelaxation() throws {
        for mass: Float in [0.001, 1, 1000] {
            let art = SteelArticulation(
                bodies: [SteelBody(mass: mass, inertia: F3(repeating: mass), shape: .none)],
                joints: [SteelJoint(type: .free, parent: -1, child: 0)])
            var model = SteelModel(articulations: [art], worlds: 2, gravity: F3(0, 0, -10))
            model.groundEnabled = false
            model.contactBodyOfShape = [0, -1]
            var options = SteelOptions()
            options.frictionModel = .steelMetal  // steel-metal's friction law (Newton's default is fixed_normal)
            options.iterations = 16
            options.velocityIterations = 1
            options.contactRegularization = 0
            options.angularDamping = 0
            for patch in [false, true] {
                options.patchWrenchContacts = patch
                let points: [F3] =
                    patch ? [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(0.1, 0.1, 0), F3(-0.1, 0.1, 0)] : [.zero]
                var contacts = RigidContactStream(capacity: 2 * points.count)
                for w in 0..<2 {
                    for (feature, p) in points.enumerated() {
                        contacts.append(
                            RigidContactRecord(
                                shapeA: 0, shapeB: 1, worldIndex: Int32(w), feature: Int32(feature),
                                pointA: p, thicknessA: 0, pointB: p, thicknessB: 0, normal: F3(0, 0, -1), friction: 0.25
                            ),
                            material: RigidContactMaterial(restitution: 0, staticFriction: 0.75))
                    }
                }
                for omega: Float in [0.7, 1, 1.3] {
                    for backend in ["cpu", "serial"] {
                        options.omega = omega
                        var state = SteelState(model: model)
                        state.appliedTau[0] = 7.4 * mass
                        state.appliedTau[6] = 7.6 * mass
                        if backend == "cpu" {
                            try SteelCPUSolver(model: model, options: options).step(
                                &state, contacts: contacts, dt: 1 / 240)
                        } else {
                            let gpu = try SteelMetalSolver(model: model, options: options)
                            gpu.upload(state)
                            try gpu.run(steps: 1, dt: 1 / 240, contacts: contacts)
                            gpu.download(into: &state)
                        }
                        let context = "\(backend) patch=\(patch) omega=\(omega) mass=\(mass)"
                        XCTAssertEqual(state.qd[0], 0, accuracy: 2e-5, context)
                        XCTAssertEqual(state.qd[6], (7.6 - 2.5) / 240, accuracy: 2e-5, context)
                    }
                }
            }
        }
    }

    func testIncomingSlipCannotUseStaticTreeCertificate() throws {
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none)],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art, art], worlds: 1, gravity: F3(0, 0, -10))
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        XCTAssertTrue(steelSupportsContactTreeLayout(model))
        var options = SteelOptions()
        options.frictionModel = .steelMetal  // steel-metal's friction law (Newton's default is fixed_normal)
        options.iterations = 12
        options.velocityIterations = 1
        options.contactRegularization = 0
        options.angularDamping = 0
        for patch in [false, true] {
            options.patchWrenchContacts = patch
            let points: [F3] =
                patch ? [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(0.1, 0.1, 0), F3(-0.1, 0.1, 0)] : [.zero]
            var contacts = RigidContactStream(capacity: points.count)
            for (feature, p) in points.enumerated() {
                contacts.append(
                    RigidContactRecord(
                        shapeA: 0, shapeB: 1, worldIndex: 0, feature: Int32(feature),
                        pointA: p, thicknessA: 0, pointB: p, thicknessB: 0, normal: F3(0, 0, -1), friction: 0.25),
                    material: RigidContactMaterial(restitution: 0, staticFriction: 0.75))
            }
            for backend in ["cpu", "serial"] {
                var state = SteelState(model: model)
                // The free predictor is exactly at rest, admitting a zero
                // net tangential impulse. Physical motion nevertheless stops
                // early and restarts: 9 N exceeds the 7.5 N static capacity.
                state.qd[0] = -9 / 240
                state.appliedTau[0] = 9
                if backend == "cpu" {
                    try SteelCPUSolver(model: model, options: options).step(&state, contacts: contacts, dt: 1 / 240)
                } else {
                    let gpu = try SteelMetalSolver(model: model, options: options)
                    XCTAssertNotNil(gpu.contactTrees)
                    gpu.upload(state)
                    try gpu.run(steps: 1, dt: 1 / 240, contacts: contacts)
                    gpu.download(into: &state)
                }
                XCTAssertEqual(
                    state.qd[0], (9 - 2.5) / 240 * 2.5 / (9 + 2.5), accuracy: 2e-5, "\(backend) patch=\(patch)")
            }
        }
    }

    func testPointContactPreservesAuthoredStaticAndDynamicFriction() throws {
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: 1)
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        var options = SteelOptions()
        options.frictionModel = .steelMetal  // steel-metal's friction law (Newton's default is fixed_normal)
        options.iterations = 1
        options.contactRegularization = 0
        var contacts = RigidContactStream(capacity: 1)
        contacts.append(
            RigidContactRecord(
                shapeA: 0, shapeB: 1, worldIndex: 0,
                feature: 0, pointA: .zero, thicknessA: 0, pointB: .zero, thicknessB: 0,
                normal: F3(0, 0, -1), friction: 0.25),
            material: RigidContactMaterial(restitution: 0, staticFriction: 0.75))
        for load: Float in [0.5, 0.9] {
            let expected: Float = load < 0.75 ? 0 : (load - 0.25) * 9.81 * 0.01
            for backend in ["cpu", "serial"] {
                var state = SteelState(model: model)
                state.appliedTau[0] = load * 9.81
                if backend == "cpu" {
                    let cpu = SteelCPUSolver(model: model, options: options)
                    try cpu.step(&state, contacts: contacts, dt: 0.01)
                } else {
                    let gpu = try SteelMetalSolver(model: model, options: options)

                    gpu.upload(state)
                    try gpu.run(steps: 1, dt: 0.01, contacts: contacts)
                    gpu.download(into: &state)
                }
                XCTAssertEqual(state.qd[0], expected, accuracy: 1e-5, "\(backend) load=\(load)")
            }
        }
    }

    func testPointSlipDoesNotReverseWithinSubstep() throws {
        guard ProcessInfo.processInfo.environment["STEEL_POINT_STATIC_AUDIT"] == "1" else {
            throw XCTSkip("R35: opt-in coupled static/dynamic friction audit")
        }
        try checkPointForce()
    }

    private func checkPointForce() throws {
        // Coincident point masses remove lever-arm/tipping effects. Their
        // common translation has exactly the summed mass, independently of
        // how the constraint forest and contact solver are implemented.
        for count in [3, 20] {
            let arts = (0..<count).map { _ in
                SteelArticulation(
                    bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none)],
                    joints: [SteelJoint(type: .free, parent: -1, child: 0)])
            }
            var m = SteelModel(
                articulations: arts, worlds: 1, gravity: F3(0, 0, -10),
                closures: (0..<count - 1).map {
                    SteelLoopClosure(
                        bodyA: Int32($0), bodyB: Int32($0 + 1),
                        rA: .zero, rB: .zero, lockRotation: false)
                })
            m.groundEnabled = false
            m.contactBodyOfShape = [0, -1]
            var contacts = RigidContactStream(capacity: 1)
            contacts.append(
                RigidContactRecord(
                    shapeA: 0, shapeB: 1, worldIndex: 0,
                    pointA: .zero, thicknessA: 0, pointB: .zero, thicknessB: 0,
                    normal: F3(0, 0, -1), friction: 0.25),
                material: RigidContactMaterial(restitution: 0, staticFriction: 0.75))
            var options = SteelOptions()
            options.iterations = 2048
            options.velocityIterations = 1
            options.angularDamping = 0
            options.contactRegularization = 0
            options.closureCompliance = 0
            options.closureComplianceSoft = 0
            let h: Float = 1 / 240
            for load: Float in [0.5, 0.9] {
                for distribution in ["uniform", "support", "end"] {
                    for backend in ["cpu", "serial"] {
                        var state = SteelState(model: m)
                        if distribution == "uniform" {
                            for b in 0..<count { state.appliedTau[b * 6] = 10 * load }
                        } else {
                            state.appliedTau[(distribution == "support" ? 0 : count - 1) * 6] = Float(count) * 10 * load
                        }
                        let expected = load < 0.75 ? 0 : (load - 0.25) * 10 * h
                        let support: Float

                        if backend == "cpu" {
                            let cpu = SteelCPUSolver(model: m, options: options)
                            try cpu.step(&state, contacts: contacts, dt: h)
                            let rows = cpu.rows[0]
                            support = (0..<rows.count).filter { rows.type[$0] == .contact }.reduce(Float(0)) {
                                $0 + rows.lambda[$1]
                            }
                        } else {
                            let gpu = try SteelMetalSolver(model: m, options: options)

                            gpu.upload(state)
                            try gpu.run(steps: 1, dt: h, contacts: contacts)
                            gpu.download(into: &state)
                            let snap = gpu.debugSnapshot()
                            let impulses = gpu.bRowLambda.contents().assumingMemoryBound(to: Float.self)
                            support = (0..<snap.rowCount).filter { snap.rowTypes[$0] == 0 }.reduce(Float(0)) {
                                $0 + impulses[$1]
                            }

                        }
                        let context = "\(backend), \(distribution), \(count) bodies, load \(load)"
                        XCTAssertEqual(support, Float(count) * 10 * h, accuracy: 2e-5, context)
                        for b in 0..<count {
                            XCTAssertEqual(state.qd[b * 6], expected, accuracy: 2e-5, context)
                            XCTAssertEqual(state.qd[b * 6 + 2], 0, accuracy: 2e-5, context)
                        }
                    }
                }
            }
        }
    }

    func testSlidingUsesDynamicFrictionOnCPU() throws {
        try checkSlidingUntilStopping(backends: ["cpu"])
        try checkSlidingUntilStopping(backends: ["cpu"], spin: true)
        try checkSlidingUntilStopping(backends: ["cpu"], spin: true, dynamicFriction: 0)
        try checkSlidingUntilStopping(backends: ["cpu"], articulated: true)
    }

    func testSlidingUsesDynamicFrictionOnMetal() throws {
        try checkSlidingUntilStopping(backends: ["serial"])
        try checkSlidingUntilStopping(backends: ["serial"], spin: true)
        try checkSlidingUntilStopping(backends: ["serial"], spin: true, dynamicFriction: 0)
        try checkSlidingUntilStopping(backends: ["serial"], worlds: 33, articulated: true)
        try checkSlidingUntilStopping(backends: ["serial"], spin: true, worlds: 33)
    }

    private func checkSlidingUntilStopping(
        backends: [String], spin: Bool = false,
        dynamicFriction: Float = 0.25, worlds: Int = 3,
        articulated: Bool = false
    ) throws {
        var art = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none)],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        if articulated {
            // Coincident COMs isolate the shared translation of two masses;
            // the contact is on a ball-jointed link with no position anchor.
            art.bodies.append(SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none))
            art.joints.append(SteelJoint(type: .ball, parent: 0, child: 1))
        }
        var model = SteelModel(articulations: [art], worlds: worlds, gravity: F3(0, 0, -10))
        model.groundEnabled = false
        model.contactBodyOfShape = [articulated ? 1 : 0, -1]
        let dofs = model.dofCount / worlds
        var options = SteelOptions()
        options.frictionModel = .steelMetal  // steel-metal's friction law (Newton's default is fixed_normal)
        options.iterations = 2
        options.velocityIterations = 1
        options.contactRegularization = 0
        options.angularDamping = 0
        let h: Float = 1 / 240
        let coordinate = spin ? 5 : 0
        // For a square centered pressure, pure spin saturates the four
        // circular disks: torque = mu*N*sqrt(.1^2+.1^2), with unit inertia.
        let lever: Float = spin ? sqrt(0.02) : 1
        let slow: Float = spin ? 0.002 : 0.02
        for patch in (spin ? [true] : [false, true]) {
            options.patchWrenchContacts = patch
            let points: [F3] =
                patch ? [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(0.1, 0.1, 0), F3(-0.1, 0.1, 0)] : [.zero]
            for backend in backends {
                var state = SteelState(model: model)
                let coordinates = state.q.count / worlds
                for w in 0..<worlds { state.qd[w * dofs + coordinate] = w % 3 == 0 ? 1 : w % 3 == 1 ? slow : 0 }
                let cpu = SteelCPUSolver(model: model, options: options)
                let gpu = backend == "cpu" ? nil : try SteelMetalSolver(model: model, options: options)

                gpu?.upload(state)
                for step in 1...6 {
                    var contacts = RigidContactStream(capacity: worlds * points.count)
                    for w in 0..<worlds {
                        let q = w * coordinates
                        let translation = F3(state.q[q], state.q[q + 1], state.q[q + 2])
                        let rotation = Quat(
                            ix: state.q[q + 3], iy: state.q[q + 4], iz: state.q[q + 5], r: state.q[q + 6])
                        for (feature, point) in points.enumerated() {
                            contacts.append(
                                RigidContactRecord(
                                    shapeA: 0, shapeB: 1, worldIndex: Int32(w), feature: Int32(feature),
                                    pointA: point, thicknessA: 0, pointB: rotation.act(point) + translation,
                                    thicknessB: 0,
                                    normal: F3(0, 0, -1), friction: dynamicFriction),
                                material: RigidContactMaterial(restitution: 0, staticFriction: 0.75))
                        }
                    }
                    // The first two worlds coast to rest under kinetic friction.
                    // The third alternates subthreshold force without moving.
                    for w in 0..<worlds where w % 3 == 2 {
                        state.appliedTau[w * dofs + coordinate] =
                            (step.isMultiple(of: 2) ? -5 : 5) * lever * (articulated ? 2 : 1)
                    }
                    if let gpu {
                        gpu.uploadControls(state)
                        try gpu.run(steps: 1, dt: h, contacts: contacts)
                        gpu.download(into: &state)
                    } else {
                        try cpu.step(&state, contacts: contacts, dt: h)
                    }
                    let decay = Float(step) * 10 * dynamicFriction * h * lever
                    let expected: [Float] = [max(1 - decay, 0), max(slow - decay, 0), 0]
                    for w in 0..<worlds {
                        let context = "\(backend), patch=\(patch), spin=\(spin), articulated=\(articulated), world \(w) of \(worlds), step \(step)"
                        XCTAssertEqual(state.qd[w * dofs + coordinate], expected[w % 3], accuracy: 2e-5, context)
                        XCTAssertEqual(state.qd[w * dofs + 2], 0, accuracy: 2e-5, context)
                    }
                }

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

    func testNativeInclineDistinguishesRestFromIncomingSlip() throws {
        var scene = PhysicsScene(name: "static and kinetic incline")
        scene.settings.rigidLinearDamping = 0
        scene.settings.rigidAngularDamping = 0
        let rotation = Quat(angle: atan(Float(0.5)), axis: F3(0, 1, 0)), origin = F3(0, 0, 3)
        _ = scene.addBody(size: F3(12, 4, 0.2), density: 0, friction: 0.75, dynamicFriction: 0.25,
                          position: origin, rotation: rotation)
        for (i, speed) in [Float(0), 0.002, 0.15].enumerated() {
            _ = scene.addBody(size: F3(0.3, 0.2, 0.05), density: 100, friction: 0.75, dynamicFriction: 0.25,
                              position: origin + rotation.act(F3(-3, Float(i) - 1, 0.125 - 0.000005)),
                              rotation: rotation, velocity: rotation.act(F3(speed, 0, 0)))
        }
        let compiled = try SteelSceneCompiler.compile(
            from: scene,
            gravity: F3(0, 0, scene.settings.gravity), budget: .cpu)
        let capacity = SteelCapacity(maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        let down = Quat(angle: atan(Float(0.5)), axis: F3(0, 1, 0)).act(F3(1, 0, 0))
        let acceleration = abs(scene.settings.gravity) * (0.5 - 0.25) / sqrt(1.25)
        var options = SteelOptions()
        options.frictionModel = .steelMetal  // steel-metal's friction law (Newton's default is fixed_normal)
        options.patchWrenchContacts = true
        options.iterations = 12
        options.velocityIterations = 1
        options.contactRegularization = 0
        options.angularDamping = 0
        for backend in ["cpu", "serial"] {
            let cpu = SteelCPUSolver(model: compiled.model, options: options, capacity: capacity)
            let gpu =
                backend == "cpu"
                ? nil
                : try SteelMetalSolver(
                    model: compiled.model,
                    options: options, capacity: capacity)
            let producer = try RigidContactCPUProducer(scene: scene)
            var state = compiled.initialState
            gpu?.upload(state)
            for step in 0..<240 {
                let poses = cpu.bodyPoseStream(
                    state,
                    sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody)
                let contacts = try producer.detect(poses: poses, capacity: capacity.maxContactPairsPerWorld * 8)
                if step == 0 {
                    for pad in 0..<3 {
                        XCTAssertTrue(
                            contacts.records.prefix(contacts.count).contains {
                                $0.shapeA == pad + 1 || $0.shapeB == pad + 1
                            }, "fixture needs initial support for pad \(pad)")
                    }
                }
                if let gpu {
                    try gpu.run(steps: 1, dt: 1 / 240, contacts: contacts)
                    gpu.download(into: &state)
                } else {
                    try cpu.step(&state, contacts: contacts, dt: 1 / 240)
                }
            }
            let poses = cpu.bodyPoseStream(
                state,
                sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody)
            for pad in 0..<3 {
                let body = pad + 1
                let pose = try XCTUnwrap(poses.records.first { $0.body == body })
                let initialSpeed = dot(scene.bodies[body].velocity, down)
                let expectedSpeed = pad == 0 ? 0 : initialSpeed + acceleration
                let expectedDistance = pad == 0 ? 0 : initialSpeed + 0.5 * acceleration
                let speed = dot(pose.linearVelocity, down)
                let distance = dot(pose.position - scene.bodies[body].position, down)
                print("STICK_SLIP_INCLINE \(backend) pad=\(pad) speed=\(speed) distance=\(distance)")
                XCTAssertEqual(speed, expectedSpeed, accuracy: 0.01, "\(backend) pad=\(pad)")
                XCTAssertEqual(distance, expectedDistance, accuracy: 0.01, "\(backend) pad=\(pad)")
            }
        }
    }
}

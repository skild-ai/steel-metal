import Metal
import SteelCore
import XCTest
import simd
@testable import SteelMetal

final class SteelContactParityTests: XCTestCase {
    private let dt: Float = 1 / 120

    private func freeBody(position: F3 = .zero, gravity: F3 = .zero, sphere: Bool = false) -> SteelModel {
        let body = SteelBody(mass: 1, inertia: F3(1, 2, 3), shape: sphere ? .sphere(radius: 0.01) : .none, friction: 0.5)
        let joint = SteelJoint(
            type: .free, parent: -1, child: 0,
            parentAnchor: Transform(position: position, rotation: Quat(real: 1, imag: .zero)), armature: 0)
        var model = SteelModel(articulations: [SteelArticulation(bodies: [body], joints: [joint])], worlds: 1, gravity: gravity)
        model.groundEnabled = sphere
        model.groundFriction = 0.5
        return model
    }

    private func pointContact(bodyPoint: F3, worldPoint: F3) -> RigidContactStream {
        var stream = RigidContactStream(capacity: 1)
        stream.append(RigidContactRecord(
            shapeA: 0, shapeB: 1, worldIndex: 0, feature: 0,
            pointA: bodyPoint, thicknessA: 0, pointB: worldPoint, thicknessB: 0,
            normal: F3(0, 0, -1), friction: 0.5),
            material: RigidContactMaterial(restitution: 0, staticFriction: 0.5))
        return stream
    }

    func testGeometricContactMatchingIgnoresProducerSubkeysAndResolvesClosestClaim() throws {
        var model = freeBody()
        model.contactBodyOfShape = [0, -1]
        var options = SteelOptions.newtonSteel
        options.contactMatching = .latest
        options.contactWarmStart = true
        options.frictionAnchorBeta = 0
        let gpu = try SteelMetalSolver(model: model, options: options, contactStorage: .externalOnly)
        let cpu = SteelCPUSolver(model: model, options: options, contactStorage: .externalOnly)
        var reference = SteelState(model: model)
        gpu.upload(reference)
        func detect(_ points: [(Float, Int32)]) throws -> SteelContactMatchReport {
            var stream = RigidContactStream(capacity: points.count)
            for (x, feature) in points {
                stream.append(RigidContactRecord(shapeA: 0, shapeB: 1, worldIndex: 0, feature: feature,
                    pointA: F3(x, 0, 0), thicknessA: 0, pointB: F3(x, 0, 0), thicknessB: 0,
                    normal: F3(0,0,-1), friction: 0), material: .init(restitution: 0, staticFriction: 0))
            }
            try gpu.run(steps: 1, dt: dt, contacts: stream)
            try cpu.step(&reference, contacts: stream, dt: dt)
            let report = try gpu.contactMatchReport()
            XCTAssertEqual(try cpu.contactMatchReport().current.map(\.previousIndex), report.current.map(\.previousIndex))
            return report
        }
        let first = try detect([(0, 2), (0.02, 8), (0.1, 11)])
        XCTAssertEqual(first.newIndices, [0, 1, 2])
        // Pinned Newton's ContactMatcher on CPU yields the same previous-index array.
        let second = try detect([(0.0002, 5), (0.0004, 10), (0.0201, 15), (0.07, 23)])
        XCTAssertEqual(second.current.map(\.previousIndex), [0, -2, 1, -2])
        XCTAssertEqual(second.newIndices, [1, 3])
        XCTAssertEqual(second.broken.map(\.feature), [11])
        gpu.resetHistory()
        cpu.resetHistory()
        XCTAssertEqual(try detect([(0.0002, 5)]).current.map(\.previousIndex), [-1])
    }

    func testContactMatchingUsesLiveDistanceAndRejectsChangingAllocation() throws {
        var model = freeBody()
        model.contactBodyOfShape = [0, -1]
        var options = SteelOptions.newtonSteel
        options.contactMatching = .latest
        let solver = try SteelMetalSolver(model: model, options: options, contactStorage: .externalOnly)
        solver.upload(SteelState(model: model))
        func detect(at x: Float) throws -> [Int] {
            let point = F3(x, 0, 0)
            try solver.run(steps: 1, dt: dt, contacts: pointContact(bodyPoint: point, worldPoint: point))
            return try solver.contactMatchReport().current.map(\.previousIndex)
        }
        XCTAssertEqual(try detect(at: 0), [-1])
        XCTAssertEqual(try detect(at: 0.002), [-2])
        solver.options.matchPositionThreshold = 0.003
        XCTAssertEqual(try detect(at: 0.004), [0])
        solver.options.matchPositionThreshold = SteelContactMatching.defaultPositionThreshold
        solver.options.contactMatching = .disabled
        XCTAssertThrowsError(try detect(at: 0.004)) {
            XCTAssertTrue(String(describing: $0).contains("at solver construction"))
        }
    }

    func testStickyReplaysBothBodyWitnessesOnlyOnTouchingContacts() throws {
        var model = freeBody()
        model.contactBodyOfShape = [0, -1]
        for mode in [SteelContactMatching.latest, .sticky] {
            var options = SteelOptions.newtonSteel
            options.contactMatching = mode
            options.observables = [.contactForce]
            let gpu = try SteelMetalSolver(model: model, options: options, contactStorage: .externalOnly)
            gpu.upload(SteelState(model: model))
            try gpu.run(steps: 1, dt: dt, contacts: pointContact(bodyPoint: .zero, worldPoint: .zero))
            let slid = F3(0.0004,0,0)
            try gpu.run(steps: 1, dt: dt, contacts: pointContact(bodyPoint: slid, worldPoint: slid))
            XCTAssertEqual(try gpu.contactMatchReport().current.map(\.previousIndex), [0])
            XCTAssertEqual(try XCTUnwrap(gpu.contactForces().first).point.x, mode == .sticky ? 0 : slid.x, accuracy: 1e-6)
        }
    }

    func testFrictionGapAndPositionScheduleKeepTheNormalConstraint() throws {
        var model = freeBody()
        model.contactBodyOfShape = [0, -1]
        let stream = pointContact(bodyPoint: .zero, worldPoint: .zero)
        func check(_ k: Int, _ velocities: Int, _ gap: Float, _ expectedX: Float, _ rowCount: Int) throws {
            var options = SteelOptions.newtonSteel
            options.iterations = 2
            options.velocityIterations = velocities
            options.angularDamping = 0
            options.frictionAnchorBeta = 0
            options.contactFrictionPositionIterations = k
            options.contactFrictionGapMax = gap
            let cpu = SteelCPUSolver(model: model, options: options)
            var initial = SteelState(model: model)
            initial.qd.replaceSubrange(0..<3, with: [1, 0, -1])
            var reference = initial
            try cpu.step(&reference, contacts: stream, dt: dt)
            XCTAssertEqual(reference.qd[0], expectedX, accuracy: 2e-5)
            XCTAssertEqual(reference.qd[2], 0, accuracy: 2e-5)
            XCTAssertEqual(cpu.rowCapacityUsage[0].emitted, rowCount)
            for response in [SteelArticulatedContactResponse.immediate, .propagation] {
                let gpu = try SteelMetalSolver(model: model, options: options, contactStorage: .externalOnly,
                                               articulatedContactResponse: response)
                gpu.upload(initial)
                try gpu.run(steps: 1, dt: dt, contacts: stream)
                var observed = initial
                gpu.download(into: &observed)
                XCTAssertEqual(observed.qd[0], expectedX, accuracy: 2e-5)
                XCTAssertEqual(observed.qd[2], 0, accuracy: 2e-5)
                XCTAssertEqual(gpu.rowCapacityUsage[0].emitted, rowCount)
            }
        }
        try check(0, 0, 0, 1, 3)
        try check(0, 1, 0, 0.5, 3)
        try check(1, 0, 0, 0.5, 3)
        try check(-1, 1, -.infinity, 1, 1)
    }

    func testPatchWarmStartTransportsLocalImpulseAndScalesByStepDuration() throws {
        var model = freeBody(gravity: F3(2, 0, -10))
        model.contactBodyOfShape = [0, -1]
        let stream = pointContact(bodyPoint: .zero, worldPoint: .zero)
        var options = SteelOptions.newtonSteel
        options.iterations = 2
        options.velocityIterations = 0
        options.contactWarmStart = true
        options.contactWarmStartDecay = 0.5
        options.angularDamping = 0
        options.frictionAnchorBeta = 0.2
        let cpu = SteelCPUSolver(model: model, options: options)
        let gpu = try SteelMetalSolver(model: model, options: options, contactStorage: .externalOnly)
        var state = SteelState(model: model)
        gpu.upload(state)
        try cpu.step(&state, contacts: stream, dt: dt)
        try gpu.run(steps: 1, dt: dt, contacts: stream)
        XCTAssertEqual(state.qd[0], 0, accuracy: 1e-6)
        XCTAssertEqual(state.qd[2], 0, accuracy: 1e-6)
        // Turn the body's frame at the centered witness. The point-keyed seed
        // remains along world x and the body-local patch seed rotates to y.
        let turn = Quat(angle: .pi / 2, axis: F3(0, 0, 1)).vector
        var observed = state
        gpu.download(into: &observed)
        for axis in 0..<4 {
            state.q[3 + axis] = turn[axis]
            observed.q[3 + axis] = turn[axis]
        }
        gpu.upload(observed)
        cpu.options.iterations = 0
        gpu.options.iterations = 0
        let nextDt = dt / 2
        try cpu.step(&state, contacts: stream, dt: nextDt)
        try gpu.run(steps: 1, dt: nextDt, contacts: stream)
        gpu.download(into: &observed)
        for (backend, result) in [("CPU", state), ("Metal", observed)] {
            XCTAssertEqual(result.qd[0], 2 * nextDt, accuracy: 2e-6, backend)
            XCTAssertEqual(result.qd[1], -options.contactWarmStartDecay * 2 * nextDt, accuracy: 2e-6, backend)
            XCTAssertEqual(result.qd[2], -10 * nextDt * (1 - options.contactWarmStartDecay), accuracy: 2e-6, backend)
        }
    }

    func testSerialCoupledModesSolveThePointCone() throws {
        var model = freeBody()
        model.contactBodyOfShape = [0, -1]
        let arm = F3(0.6, 0.35, -0.45)
        let stream = pointContact(bodyPoint: arm, worldPoint: arm)
        let incoming = F3(3, -1, -0.7)
        let normal = F3(0, 0, 1)
        let normalResponse = normal + simd_cross(simd_cross(arm, normal) / F3(1, 2, 3), arm)
        let afterNormal = incoming - (incoming.z / normalResponse.z) * normalResponse
        var impulses: [F3] = []
        for mode in [SteelFrictionModel.newtonBisection, .newtonBisectionDeSaxce, .newtonCoulombNewton] {
            var settings = SteelOptions.newtonSteel
            settings.iterations = 1
            settings.velocityIterations = 0
            settings.angularDamping = 0
            settings.restitutionVelocityThreshold = .infinity
            settings.frictionModel = mode
            let solver = try SteelMetalSolver(model: model, options: settings, contactStorage: .externalOnly)
            var state = SteelState(model: model)
            state.qd.replaceSubrange(0..<3, with: [incoming.x, incoming.y, incoming.z])
            solver.upload(state)
            try solver.run(steps: 1, dt: dt, contacts: stream)
            solver.download(into: &state)

            let linear = F3(state.qd[0], state.qd[1], state.qd[2])
            let angular = F3(state.qd[3], state.qd[4], state.qd[5])
            let witness = linear + simd_cross(angular, arm)
            let impulse = linear - incoming
            let tangent = SIMD2(impulse.x, impulse.y)
            let expectedNormalSpeed = mode == .newtonBisectionDeSaxce ? simd_length(SIMD2(afterNormal.x, afterNormal.y)) / 2 : 0
            XCTAssertEqual(witness.z, expectedNormalSpeed, accuracy: 5e-5, mode.rawValue)
            XCTAssertGreaterThan(impulse.z, 0, mode.rawValue)
            XCTAssertEqual(simd_length(tangent), 0.5 * impulse.z, accuracy: 5e-5, mode.rawValue)
            if mode == .newtonCoulombNewton {
                // Sliding impulse opposes the solved tangential velocity on the disk.
                let slip = SIMD2(witness.x, witness.y)
                XCTAssertLessThan(simd_dot(tangent, slip), 0)
                XCTAssertEqual(tangent.x * slip.y - tangent.y * slip.x, 0, accuracy: 5e-5)
            }
            impulses.append(impulse)
        }
        XCTAssertGreaterThan(simd_length(impulses[0] - impulses[1]), 0.1)
        XCTAssertGreaterThan(simd_length(impulses[0] - impulses[2]), 0.002)
    }

    func testSixAxisD6UsesDenseContactLaw() throws {
        let axes = [F3(1, 0, 0), F3(0, 1, 0), F3(0, 0, 1)]
        let joint = SteelJoint(type: .d6, parent: -1, child: 0, armature: 0, d6Axes: axes + axes, d6LinearDofCount: 3)
        let body = SteelBody(mass: 1, inertia: F3(1, 2, 3), shape: .none, friction: 0.5)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [joint])], worlds: 1, gravity: .zero)
        model.contactBodyOfShape = [0, -1]
        let point = F3(0.6, 0.35, -0.45)
        let stream = pointContact(bodyPoint: point, worldPoint: point)
        func velocity(_ mode: SteelFrictionModel) throws -> [Float] {
            var options = SteelOptions.newtonSteel
            options.iterations = 1
            options.frictionModel = mode
            options.frictionAnchorBeta = 0
            options.angularDamping = 0
            let solver = try SteelMetalSolver(model: model, options: options, contactStorage: .externalOnly)
            var state = SteelState(model: model)
            state.qd = [3, -1, -0.7, 0, 0, 0]
            solver.upload(state)
            try solver.run(steps: 1, dt: dt, contacts: stream)
            solver.download(into: &state)
            return state.qd
        }
        let fixed = try velocity(.newtonFixedNormal)
        XCTAssertGreaterThan(fixed[2], -0.6)
        // Newton's Coulomb-Newton mode uses fixed-normal friction on dense articulations.
        for (a, b) in zip(try velocity(.newtonCoulombNewton), fixed) { XCTAssertEqual(a, b, accuracy: 1e-5) }
    }

    func testCPUReportsMetalContactLawsBeforeStepping() throws {
        let model = freeBody()
        var options = SteelOptions.newtonSteel
        options.frictionModel = .newtonBisection
        XCTAssertThrowsError(try SteelCPUSolver(model: model, options: options, configuration: .immediate))
        let solver = SteelCPUSolver(model: model)
        solver.options = options
        var state = SteelState(model: model)
        XCTAssertThrowsError(try solver.stepChecked(&state, dt: dt))
        XCTAssertEqual(state.qd, Array(repeating: 0, count: 6))

        var adhesive = model
        adhesive.groundAdhesion = 2
        XCTAssertThrowsError(try SteelCPUSolver(model: adhesive, options: .newtonSteel, configuration: .immediate))
    }

    func testContactLawRejectsIncompatibleSolverSettings() throws {
        var serial = SteelOptions.newtonSteel
        serial.sleepEnabled = true
        XCTAssertThrowsError(try SteelMetalSolver(
            model: freeBody(), options: serial, articulatedContactResponse: .propagation)
        ) {
            XCTAssertTrue(String(describing: $0).contains("sleeping with propagation"))
        }
        serial.sleepEnabled = false
        serial.frictionModel = .newtonBisection
        XCTAssertEqual(serial.frictionAnchorBeta, 0)
        serial.frictionAnchorBeta = 0.2
        XCTAssertThrowsError(try SteelMetalSolver(model: freeBody(), options: serial)) {
            XCTAssertTrue(String(describing: $0).contains("point friction"))
        }

        let model = freeBody(sphere: true)
        let state = SteelState(model: model)
        var colored = try ColoredSceneInput(
            name: "incompatible contact laws", model: model, state: state,
            options: .newtonSteel, frameDuration: Double(dt), substeps: 1)
        colored.options.frictionMode = .bisection
        colored.options.frictionAnchorBeta = nil
        colored.options.regularization = 0.02
        XCTAssertThrowsError(try ColoredScenePacker.pack(colored)) {
            XCTAssertTrue(String(describing: $0).contains("zero regularization"))
        }
        colored.options.regularization = 0
        colored.options.freeRollingFriction = 0
        XCTAssertThrowsError(try ColoredScenePacker.pack(colored)) {
            XCTAssertTrue(String(describing: $0).contains("rolling friction"))
        }
        colored.options.freeRollingFriction = -1
        colored.options.warmStart = true
        colored.options.frictionPositionIterations = 0
        XCTAssertThrowsError(try ColoredScenePacker.pack(colored)) {
            XCTAssertTrue(String(describing: $0).contains("warm starting"))
        }
    }

    func testColoredSameArticulationUsesDenseBisection() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var scene = ColoredSceneInput(name: "same-articulation cone")
        scene.framesPerSecond = 1 / Double(dt)
        scene.gravity = .zero
        scene.iterations = 1
        scene.options.frictionAnchorBeta = 0
        scene.options.observables = [.contactForce]
        let inertia = [1.0, 0, 0, 0, 2, 0, 0, 0, 3]
        let childOrigin = SIMD3(-0.6, -0.35, 0.55)
        scene.bodies = [
            .init(mass: 100, inertia: inertia, centreOfMass: .zero, pose: .init()),
            .init(mass: 1, inertia: inertia, centreOfMass: .zero, pose: .init(position: childOrigin)),
        ]
        var slide = ColoredSceneInput.Joint(
            kind: .prismatic, parent: -1, child: 0, articulation: 0, parentFrame: .init(), childFrame: .init())
        slide.dofs = [.init(axis: SIMD3(0, 0, 1))]
        slide.coordinates = [0]
        var free = ColoredSceneInput.Joint(
            kind: .free, parent: 0, child: 1, articulation: 0, parentFrame: .init(), childFrame: .init())
        let axes = [SIMD3<Double>(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)]
        free.dofs = (axes + axes).map { .init(axis: $0) }
        free.coordinates = [childOrigin.x, childOrigin.y, childOrigin.z, 0, 0, 0, 1]
        free.rates = [3, -1, -0.7, 0, 0, 0]
        scene.joints = [slide, free]
        var lower = scene.sphere(body: 0, pose: .init(), radius: 0.1, friction: 0.5)
        var upper = scene.sphere(
            body: 1, pose: .init(position: SIMD3(0.6, 0.35, -0.35)), radius: 0.1, friction: 0.5)
        lower.group = 1
        upper.group = 1
        scene.shapes = [lower, upper]

        var forces: [F3] = []
        for mode in [ColoredSceneInput.FrictionMode.fixedNormal, .bisection, .bisectionDeSaxce] {
            scene.options.frictionMode = mode
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(scene), device: device, keepsGPUWarm: false)
            let command = try solver.step()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            try solver.checkCapacity()
            XCTAssertEqual(solver.statistics.peakDenseRows, 1)
            let contact = try XCTUnwrap(solver.contactForces().first)
            let force = contact.wrench.force
            let normalForce = -simd_dot(force, contact.normal)
            XCTAssertGreaterThan(normalForce, 0)
            XCTAssertEqual(simd_length(force + normalForce * contact.normal), 0.5 * normalForce, accuracy: 1e-3)
            forces.append(force)
        }
        XCTAssertGreaterThan(simd_length(forces[1] - forces[0]), 1)
        XCTAssertLessThan(simd_length(forces[1] - forces[2]), 1e-5)
    }

    func testSerialAdhesivePointHoldsInTensionAndReleasesOutsidePairGap() throws {
        var settings = SteelOptions.newtonSteel
        settings.iterations = 4
        settings.velocityIterations = 0
        settings.contactWarmStart = true
        settings.frictionAnchorBeta = 0
        settings.observables = [.contactForce]
        func check(x: Float, gap: Float, expectedX: Float, expectedZ: Float) throws {
            var model = freeBody(position: F3(0, 0, gap), gravity: F3(x, 0, 10))
            model.contactBodyOfShape = [0, -1]
            model.contactShapeAdhesion = [SIMD2(9, 0.001), SIMD2(13, 0.003)]
            let solver = try SteelMetalSolver(model: model, options: settings, contactStorage: .externalOnly)
            var state = SteelState(model: model)
            solver.upload(state)
            let stream = pointContact(bodyPoint: .zero, worldPoint: .zero)
            try solver.run(steps: 1, dt: dt, contacts: stream)
            solver.download(into: &state)
            XCTAssertEqual(state.qd[0], expectedX * dt, accuracy: 5e-6)
            XCTAssertEqual(state.qd[2], expectedZ * dt, accuracy: 5e-6)
            let contact = try XCTUnwrap(solver.contactForces().first)
            XCTAssertEqual(contact.shapeA, 0)
            XCTAssertEqual(contact.shapeB, 1)
            XCTAssertEqual(contact.wrench.force.z, expectedZ - 10, accuracy: 5e-4)
            XCTAssertEqual(contact.wrench.force.x, expectedX - x, accuracy: 5e-4)
            if gap == 0 {
                try solver.run(steps: 1, dt: dt, contacts: stream)
                solver.download(into: &state)
                XCTAssertEqual(state.qd[0], expectedX * 2 * dt, accuracy: 5e-6)
                XCTAssertEqual(state.qd[2], 0, accuracy: 5e-6)
            }
        }
        try check(x: 4, gap: 0, expectedX: 0, expectedZ: 0)
        try check(x: 8, gap: 0, expectedX: 2, expectedZ: 0)
        try check(x: 4, gap: 0.003, expectedX: 4, expectedZ: -12)
        try check(x: 4, gap: 0.005, expectedX: 4, expectedZ: 10)
    }

    func testNativeAndColoredAdhesionAgreeOnHoldingAndPullOff() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for (gap, expectedChange) in [(Float(0), Float(0)), (0.003, -12 * dt * dt), (0.005, 10 * dt * dt)] {
            var model = freeBody(position: F3(0, 0, 0.01 + gap), gravity: F3(4, 0, 10), sphere: true)
            model.bodyAdhesion = [9]
            model.groundAdhesion = 13
            var options = SteelOptions.newtonSteel
            options.contactMargin = 0.004
            options.iterations = 8
            options.velocityIterations = 0
            options.contactWarmStart = true
            options.frictionAnchorBeta = 0
            var state = SteelState(model: model)

            let coloredInput = try ColoredSceneInput(
                name: "adhesive sphere", model: model, state: state, options: options,
                frameDuration: Double(dt), substeps: 1)
            XCTAssertEqual(coloredInput.shapes.map(\.adhesion), [9, 13])
            let colored = try ColoredSolver(scene: ColoredScenePacker.pack(coloredInput), device: device, keepsGPUWarm: false)
            let command = try colored.step()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            try colored.checkCapacity()
            let coloredPosition = colored.bodyFrame(0).position
            XCTAssertEqual(coloredPosition.z, 0.01 + gap + expectedChange, accuracy: 5e-6)

            let serial = try SteelMetalSolver(model: model, options: options, device: device)
            serial.upload(state)
            try serial.run(steps: 1, dt: dt)
            serial.download(into: &state)
            XCTAssertEqual(state.q[2], 0.01 + gap + expectedChange, accuracy: 5e-6)
            XCTAssertEqual(coloredPosition.x, state.q[0], accuracy: 5e-6)
            if gap == 0 {
                XCTAssertEqual(coloredPosition.x, 0, accuracy: 5e-6)
                for _ in 0..<3 {
                    let command = try colored.step()
                    command.waitUntilCompleted()
                    if let error = command.error { throw error }
                }
                XCTAssertEqual(colored.bodyFrame(0).position.z, 0.01, accuracy: 5e-6)
            }
        }
    }
}

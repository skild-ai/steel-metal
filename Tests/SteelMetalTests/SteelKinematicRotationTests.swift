import XCTest
import simd
import SteelCore
import SteelDemos
@testable import SteelMetal
import SteelCollision

final class SteelKinematicRotationTests: XCTestCase {
    func fixture(omega: F3, gravity: F3 = F3(0, 0, -10), articulated: Bool = false) -> SteelModel {
        var bodies = [SteelBody(mass: 1, inertia: F3(repeating: 0.01))]
        var joints = [SteelJoint(type: .free, parent: -1, child: 0)]
        if articulated {
            bodies.append(SteelBody(mass: 1, inertia: F3(repeating: 0.01)))
            joints.append(SteelJoint(type: .ball, parent: 0, child: 1))
        }
        let art = SteelArticulation(bodies: bodies, joints: joints)
        var m = SteelModel(articulations: [art], worlds: 1, gravity: gravity)
        m.groundEnabled = false
        m.initialQ[0] = 1
        m.contactBodyOfShape = [articulated ? 1 : 0, -1]
        m.kinematicRotations = [
            SteelKinematicRotation(
                sceneBody: 1,
                initialPose: .identity, angularVelocity: omega)
        ]
        m.kinematicRotationOfShape = [-1, 0]
        return m
    }

    func contacts(
        patch: Bool = false, reversed: Bool = false,
        friction: Float = 0.25, staticFriction: Float = 3,
        restitution: Float = 0
    ) -> RigidContactStream {
        let points: [F3] =
            patch
            ? [F3(-0.1, -0.1, 0), F3(0.1, -0.1, 0), F3(0.1, 0.1, 0), F3(-0.1, 0.1, 0)] : [.zero]
        var stream = RigidContactStream(capacity: points.count)
        for (index, p) in points.enumerated() {
            stream.append(
                RigidContactRecord(
                    shapeA: reversed ? 1 : 0,
                    shapeB: reversed ? 0 : 1, worldIndex: 0, feature: Int32(index),
                    pointA: reversed ? p + F3(1, 0, 0) : p, thicknessA: 0,
                    pointB: reversed ? p : p + F3(1, 0, 0), thicknessB: 0,
                    normal: F3(0, 0, reversed ? 1 : -1), friction: friction),
                material: RigidContactMaterial(restitution: restitution, staticFriction: staticFriction))
        }
        return stream
    }

    func run(
        _ model: SteelModel, state initial: SteelState? = nil,
        contacts: RigidContactStream, dt: Float, backend: String
    ) throws -> SteelState {
        var o = SteelOptions()
        o.iterations = 8
        o.velocityIterations = 2
        o.contactRegularization = 0
        var state = initial ?? SteelState(model: model)
        if backend == "cpu" {
            try SteelCPUSolver(model: model, options: o).step(&state, contacts: contacts, dt: dt)
        } else {
            let gpu = try SteelMetalSolver(model: model, options: o)
            gpu.upload(state)
            try gpu.run(steps: 1, dt: dt, contacts: contacts)
            gpu.download(into: &state)
        }
        return state
    }

    func testMovingSurfaceStickSlipAndImpact() throws {
        for backend in ["cpu", "serial"] {
            for reversed in [false, true] {
                for speed: Float in [2, 5] {
                    let m = fixture(omega: F3(0, 0, speed))
                    let s = try run(m, contacts: contacts(reversed: reversed), dt: 0.1, backend: backend)
                    // Existing relative slip spends the kinetic budget even
                    // when the larger static budget could stop it sooner.
                    XCTAssertEqual(
                        s.qd[1], 0.25, accuracy: 1e-4,
                        "\(backend) reverse=\(reversed) speed=\(speed)")
                    XCTAssertEqual(s.qd[2], 0, accuracy: 1e-4)
                    var comoving = SteelState(model: m)
                    comoving.qd[1] = speed
                    comoving.appliedTau[1] = 5
                    let stuck = try run(
                        m, state: comoving,
                        contacts: contacts(reversed: reversed), dt: 0.1, backend: backend)
                    XCTAssertEqual(
                        stuck.qd[1], speed, accuracy: 1e-4,
                        "\(backend) reverse=\(reversed) comoving=\(speed)")
                }
                let m = fixture(omega: F3(0, -2, 0), gravity: .zero)
                var initial = SteelState(model: m)
                initial.qd[2] = -1
                let s = try run(
                    m, state: initial,
                    contacts: contacts(reversed: reversed, friction: 0, staticFriction: 0, restitution: 0.5),
                    dt: 0.01, backend: backend)
                // v_out = wallSpeed - e*(v_in-wallSpeed) = 2 - .5*(-3).
                XCTAssertEqual(s.qd[2], 3.5, accuracy: 1e-4, backend)
            }
        }
    }

    func testPatchTracksSurfaceTranslationAndSpin() throws {
        for backend in ["cpu", "serial"] {
            for reversed in [false, true] {
                let m = fixture(omega: F3(0, 0, 2))
                let s = try run(
                    m,
                    contacts: contacts(
                        patch: true, reversed: reversed,
                        friction: 50, staticFriction: 100), dt: 0.1, backend: backend)
                XCTAssertEqual(s.qd[1], 2, accuracy: 1e-4, backend)
                XCTAssertEqual(s.qd[5], 2, accuracy: 1e-4, backend)
                XCTAssertEqual(s.qd[2], 0, accuracy: 1e-4, backend)
            }
        }
    }

    func testRotatingSurfaceReboundAccountsForExternalWork() throws {
        // One edge of the moving surface arrives at 1 m/s while its center
        // stays still. A unit mass with Ixx=.01 has edge response 2/kg.
        let model = fixture(omega: F3(10, 0, 0), gravity: .zero)
        for restitution: Float in [0, 0.5, 1] {
            let impulse = (1 + restitution) / 2
            for backend in ["cpu", "serial"] {
                for reversed in [false, true] {
                    let state = try run(
                        model,
                        contacts: contacts(
                            patch: true, reversed: reversed,
                            friction: 0, staticFriction: 0, restitution: restitution), dt: 0.01, backend: backend)
                    let context = "\(backend) reverse=\(reversed) e=\(restitution)"
                    XCTAssertEqual(state.qd[2], impulse, accuracy: 2e-4, context)
                    XCTAssertEqual(state.qd[3], 10 * impulse, accuracy: 2e-3, context)
                    let v = F3(state.qd[0], state.qd[1], state.qd[2])
                    let omega = F3(state.qd[3], state.qd[4], state.qd[5])
                    let energy = 0.5 * length_squared(v) + 0.005 * length_squared(omega)
                    let work = impulse  // incoming edge surface speed is 1 m/s
                    XCTAssertEqual(energy, work - (1 - restitution * restitution) / 4, accuracy: 2e-4, context)
                }
            }
        }
    }

    func testMovingPatchPropagatesThroughBallJoint() throws {
        // Coincident COMs isolate the translational constraint from the ball's
        // free relative rotation. Both masses translate; only the touched body spins.
        let m = fixture(omega: F3(0, 0, 2), articulated: true)
        let reader = SteelCPUSolver(model: m)
        for backend in ["cpu", "serial"] {
            let state = try run(
                m,
                contacts: contacts(
                    patch: true,
                    friction: 50, staticFriction: 100), dt: 0.1, backend: backend)
            let bodies = reader.worldBodyStates(state)
            for b in bodies {
                XCTAssertLessThan(length(b.linearVelocity - F3(0, 2, 0)), 1e-4, backend)
            }
            XCTAssertLessThan(length(bodies[0].angularVelocity), 1e-4, backend)
            XCTAssertLessThan(length(bodies[1].angularVelocity - F3(0, 0, 2)), 1e-4, backend)
        }
    }

    func testFixedGroundSentinelInMovingModel() throws {
        let m = fixture(omega: F3(0, 0, 2))
        var c = contacts(friction: 3, staticFriction: 3)
        c.records[0].shapeB = -1
        var initial = SteelState(model: m)
        initial.qd[1] = 2
        for backend in ["cpu", "serial"] {
            let state = try run(m, state: initial, contacts: c, dt: 0.1, backend: backend)
            XCTAssertEqual(state.qd[1], 0, accuracy: 1e-4, backend)
        }
    }

    func testClockPosePublicationAndReset() throws {
        let m = fixture(omega: F3(0, 0, 2), gravity: .zero)
        let reader = SteelCPUSolver(model: m)
        let gpu = try SteelMetalSolver(model: m)
        var state = SteelState(model: m)
        state.time = 0.4
        gpu.upload(state)
        for h: Float in [0.01, 0.02, 0.005] {
            try gpu.run(steps: 1, dt: h, contacts: RigidContactStream(capacity: 0))
            gpu.download(into: &state)
        }
        XCTAssertEqual(
            state.time, 0.4 + Double(Float(0.01)) + Double(Float(0.02)) + Double(Float(0.005)), accuracy: 1e-14)
        let pose = try XCTUnwrap(reader.bodyPoseStream(state, sceneBodyOfSteelBody: [0]).records.last)
        XCTAssertEqual(pose.body, 1)
        XCTAssertLessThan(
            length(pose.rotation.act(F3(1, 0, 0)) - F3(cos(Float(2 * state.time)), sin(Float(2 * state.time)), 0)), 1e-6
        )
        gpu.upload(SteelState(model: m), resetSolverHistory: true)
        gpu.download(into: &state)
        XCTAssertEqual(state.time, 0)
        XCTAssertThrowsError(try gpu.run(steps: 1, dt: 0.01))
        XCTAssertThrowsError(try reader.stepChecked(&state, dt: 0.01))
    }

    func testPatchAnchorAdvancesWithRotatingMaterial() throws {

        let m = fixture(omega: F3(0, 0, 2))
        let h: Float = 0.01
        let expected = F3(cos(2 * h), sin(2 * h), 0)
        var options = SteelOptions()
        options.contactRegularization = 0
        let c = contacts(patch: true, friction: 50, staticFriction: 100)
        let cpu = SteelCPUSolver(model: m, options: options)
        var state = SteelState(model: m)
        try cpu.step(&state, contacts: c, dt: h)
        XCTAssertTrue(cpu.patchFrictionAnchors[0].hasPositionAnchor)
        XCTAssertLessThan(length(cpu.patchFrictionAnchors[0].localB - expected), 1e-6)
        let gpu = try SteelMetalSolver(model: m, options: options)

        gpu.upload(SteelState(model: m))
        try gpu.run(steps: 1, dt: h, contacts: c)
        let anchor = gpu.bPatchFrictionAnchor.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        XCTAssertLessThan(length(F3(anchor[1].x, anchor[1].y, anchor[1].z) - expected), 1e-6)
    }

    func testCompilerPreservesTreadmillMotionAndRejectsMovingJointAnchor() throws {
        var scene = Demos.treadmill()
        XCTAssertTrue(SteelSceneCompiler.supports(scene))
        let compiled = try SteelSceneCompiler.compile(from: scene)
        XCTAssertEqual(compiled.model.kinematicRotations.count, 8)
        for motion in compiled.model.kinematicRotations {
            XCTAssertEqual(motion.angularVelocity, F3(0, 1.2, 0))
        }
        scene.spinners[0].body = scene.bodies.firstIndex(where: \.isDynamic)!
        XCTAssertFalse(SteelSceneCompiler.supports(scene))
    }

    func testRotatingGeometryReachesBothContactProducers() throws {
        var scene = PhysicsScene(name: "moving collision fixture")
        let bar = scene.addBody(size: F3(2, 0.1, 0.1), density: 0, friction: 0.5, position: .zero)
        scene.addSpinner(SceneSpinner(body: bar, axis: F3(0, 0, 1), omega: 1))
        _ = scene.addBody(size: F3(repeating: 0.2), density: 1, friction: 0.5, position: F3(0, 0.7, 0))
        let compiled = try SteelSceneCompiler.compile(from: scene)
        let reader = SteelCPUSolver(model: compiled.model)
        let cpu = try RigidContactCPUProducer(scene: scene)
        let gpu = try RigidContactGPUProducer(scene: scene)
        for time in [0.0, Double.pi / 2, 0.0] {
            var state = compiled.initialState
            state.time = time
            let poses = reader.bodyPoseStream(
                state,
                sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody)
            let cpuContacts = try cpu.detect(poses: poses, capacity: 64)
            gpu.setDrivenBodyStates(poses.records)
            let gpuContacts = try gpu.detectRigidContacts(capacity: 64)
            if time == 0 {
                XCTAssertEqual(cpuContacts.count, 0)
                XCTAssertEqual(gpuContacts.count, 0)
            } else {
                XCTAssertGreaterThan(cpuContacts.count, 0)
                XCTAssertGreaterThan(gpuContacts.count, 0)
            }
        }
    }

    func testResidentPublishesPrescribedMotionEachSubstep() throws {
        var scene = PhysicsScene(name: "resident rotating bar")
        let bar = scene.addBody(size: F3(2, 0.1, 0.1), density: 0, friction: 0.5, position: .zero)
        scene.addSpinner(SceneSpinner(body: bar, axis: F3(0, 0, 1), omega: 1))
        _ = scene.addBody(size: F3(repeating: 0.2), density: 1, friction: 0.5, position: F3(0, 0.7, 0))
        let compiled = try SteelSceneCompiler.compile(from: scene)
        let producer = try RigidContactGPUProducer(scene: scene)
        var state = compiled.initialState
        state.time = Double.pi / 2 - 0.01
        let solver = try SteelResidentSolver(
            model: compiled.model, initialState: state, producer: producer,
            bodyTargets: compiled.bodyMap.sceneBodyOfSteelBody, worldOrigins: [.zero],
            options: SteelOptions(), capacity: SteelCapacity(maxRowsPerWorld: 64))
        let snapshot = try solver.snapshot()
        try solver.run(steps: 2, dt: 0.01)
        let target = try producer.prepareRigidMotionTarget()
        let orientation = target.rotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)[bar]
        let expected = compiled.model.kinematicRotations[0].pose(at: state.time + 2 * Double(Float(0.01)))
        XCTAssertLessThan(simd_length(orientation - expected.rotation.vector), 1e-6)
        XCTAssertGreaterThan(solver.lastRunContactPairDemand[0], 0)
        let position = solver.state.coordinates.contents().assumingMemoryBound(to: Float.self)[1]
        try solver.restore(snapshot)
        try solver.run(steps: 2, dt: 0.01)
        XCTAssertEqual(solver.state.coordinates.contents().assumingMemoryBound(to: Float.self)[1], position)
    }

    func testTreadmillTransport() throws {
        let env = ProcessInfo.processInfo.environment
        guard let output = env["STEEL_TREADMILL_TRANSPORT_OUTPUT"] else {
            throw XCTSkip("opt-in driven conveyor qualification")
        }
        try checkTreadmillTransport(options: SteelOptions(), output: output)
    }

    func testNewtonTreadmillTransport() throws {
        let output = ProcessInfo.processInfo.environment["STEEL_NEWTON_TREADMILL_OUTPUT"]
        try checkTreadmillTransport(options: .newtonSteel, output: output)
    }

    private func checkTreadmillTransport(options: SteelOptions, output: String?) throws {
        let env = ProcessInfo.processInfo.environment
        var results: [[String: Any]] = []
        let steps = max(720, env["STEEL_TREADMILL_STEPS"].flatMap(Int.init) ?? 720)
        let boxes = max(0, env["STEEL_TREADMILL_BOXES"].flatMap(Int.init) ?? 8)

        let forceDt: Float = 1 / 240
        let speeds: [Float] = env["STEEL_TREADMILL_SPEED"].flatMap(Float.init).map { [$0] } ?? [0, 1.2, -1.2]
        do {
            for speed in speeds {
                var scene = Demos.treadmill(boxes: boxes)
                for i in scene.spinners.indices { scene.spinners[i].omega = speed }
                let compiled = try SteelSceneCompiler.compile(
                    from: scene,
                    gravity: F3(0, 0, scene.settings.gravity))
                let m = compiled.model
                let bodyMap = compiled.bodyMap.steelBodyOfSceneBody
                let authoredPins = try scene.joints.map { joint in
                    (a: try XCTUnwrap(bodyMap[joint.bodyA]), b: try XCTUnwrap(bodyMap[joint.bodyB]),
                     atA: joint.rA, atB: joint.rB)
                }
                let planks = Set(scene.joints.flatMap { [$0.bodyA, $0.bodyB] })
                    .compactMap { compiled.bodyMap.steelBodyOfSceneBody[$0] }.sorted()
                let capacity = SteelCapacity(maxRowsPerWorld: compiled.recommendedRowsPerWorld)
                var options = options
                options.iterations = 2
                options.velocityIterations = 1
                if let value = env["STEEL_TREADMILL_CLOSURE_GAMMA"] {
                    options.closureCompliance = try XCTUnwrap(Float(value))
                }
                let gpu = try SteelMetalSolver(model: m, options: options, capacity: capacity)

                let reader = SteelCPUSolver(model: m, options: options, capacity: capacity)
                let collision = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: 48)
                var state = compiled.initialState
                gpu.upload(state)
                var circulation: Double = 0, samples = 0
                var peakGap: Float = 0, peakSpeed: Float = 0
                var fullPeakGap: Float = 0, maxAuthoredPinGap: Float = 0
                var peakStep = 0, peakLinearizedGap: Float = 0
                var peakPreviousGap: Float = 0, peakRecoveryError: Float = 0
                for step in 0..<steps {
                    var previous = state
                    do {
                        previous = state
                        collision.setDrivenBodyStates(
                            reader.bodyPoseStream(
                                state,
                                sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody
                            ).records)
                        let contacts = try collision.detectRigidContactsMetal()
                        try gpu.run(steps: 1, dt: forceDt, metalContacts: contacts)
                        gpu.download(into: &state)
                    } catch {
                        results.append([
                            "speed": speed,
                            "step": step, "time": state.time, "failure": String(describing: error),

                            "fullPeakClosureGap": fullPeakGap, "peakCOMSpeed": peakSpeed,
                        ])
                        if let output {
                            try JSONSerialization.data(withJSONObject: results, options: [.prettyPrinted, .sortedKeys])
                                .write(to: URL(fileURLWithPath: output))
                        }
                        throw error
                    }
                    let bodies = reader.worldBodyStates(state)
                    for pin in authoredPins {
                        let gap = length(bodies[pin.a].pose.point(pin.atA) - bodies[pin.b].pose.point(pin.atB))
                        maxAuthoredPinGap = max(maxAuthoredPinGap, gap)
                    }
                    for b in bodies { peakSpeed = max(peakSpeed, length(b.linearVelocity)) }
                    for c in m.closureBodyA.indices {
                        let a = Int(m.closureBodyA[c]), b = Int(m.closureBodyB[c])
                        let pA = a < 0 ? m.closureRA[c] : bodies[a].pose.point(m.closureRA[c])
                        let gap = length(pA - bodies[b].pose.point(m.closureRB[c]))
                        if gap > fullPeakGap {
                            fullPeakGap = gap
                            peakStep = step
                            // Separate the frozen constraint-stage prediction
                            // from the actual nonlinear configuration update.
                            var frozen = previous
                            frozen.qd = Array(
                                UnsafeBufferPointer(
                                    start:
                                        gpu.bVSnap.contents().assumingMemoryBound(to: Float.self), count: m.dofCount))
                            let before = reader.worldBodyStates(frozen)
                            let xA = a < 0 ? m.closureRA[c] : before[a].pose.point(m.closureRA[c])
                            let xB = before[b].pose.point(m.closureRB[c])
                            let vA =
                                a < 0
                                ? F3.zero
                                : before[a].linearVelocity
                                    + cross(before[a].angularVelocity, before[a].pose.rotation.act(m.closureRA[c]))
                            let vB =
                                before[b].linearVelocity
                                + cross(before[b].angularVelocity, before[b].pose.rotation.act(m.closureRB[c]))
                            let oldGap = xA - xB, predicted = oldGap + (vA - vB) / 240
                            peakPreviousGap = length(oldGap)
                            peakLinearizedGap = length(predicted)
                            peakRecoveryError = length(predicted - (1 - options.beta) * oldGap)
                        }
                    }
                    if step >= steps - 240 {
                        circulation +=
                            Double(
                                planks.reduce(Float(0)) {
                                    $0 + dot(bodies[$1].linearVelocity, bodies[$1].pose.rotation.act(F3(1, 0, 0)))
                                }) / Double(planks.count)
                        samples += 1
                        for c in m.closureBodyA.indices {
                            let a = Int(m.closureBodyA[c]), b = Int(m.closureBodyB[c])
                            let pA = a < 0 ? m.closureRA[c] : bodies[a].pose.point(m.closureRA[c])
                            peakGap = max(peakGap, length(pA - bodies[b].pose.point(m.closureRB[c])))
                        }
                    }
                }
                circulation /= Double(samples)
                XCTAssertEqual(state.time, Double(steps) * Double(Float(1) / 240), accuracy: 1e-9)
                results.append([
                    "speed": speed,
                    "steps": steps, "boxes": boxes, "time": state.time,

                    "closureGamma": options.closureCompliance,
                    "circulation": circulation, "peakClosureGap": peakGap,
                    "maxAuthoredPinGap": maxAuthoredPinGap, "authoredPins": authoredPins.count,
                    "fullPeakClosureGap": fullPeakGap, "peakCOMSpeed": peakSpeed,
                    "peakStep": peakStep,
                    "peakLinearizedClosureGap": peakLinearizedGap,
                    "peakPreviousClosureGap": peakPreviousGap,
                    "peakRecoveryError": peakRecoveryError,
                ])
                if let output {
                    try JSONSerialization.data(withJSONObject: results, options: [.prettyPrinted, .sortedKeys])
                        .write(to: URL(fileURLWithPath: output))
                }
                XCTAssertLessThan(maxAuthoredPinGap, 0.02, "authored hinge endpoints, speed=\(speed)")
                XCTAssertLessThan(peakGap, 0.02, "speed=\(speed)")
                XCTAssertLessThan(fullPeakGap, 0.02, "full trajectory speed=\(speed)")
                if speed != 0 {
                    XCTAssertGreaterThan(
                        circulation * Double(speed.sign == .minus ? -1 : 1), 0.1,
                        "roller speed=\(speed)")
                } else {
                    XCTAssertLessThan(abs(circulation), 0.1, "unpowered belt should not self-drive")
                }
            }
        }
    }
}

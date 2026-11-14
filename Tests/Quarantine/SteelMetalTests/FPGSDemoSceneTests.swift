import XCTest
import Metal
import simd
import SteelCore
import PhysicsAVBD
import GPUSimDemos
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSDemoSceneTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSDemoSceneTests {
    func testArticulatedCapsuleDragDoesNotCreateRunawaySpin() throws {
        var scene = PhysicsScene(name: "capsule-drag")
        scene.settings.gravity = 0
        let sceneBody = scene.addCapsule(
            length: 2, radius: 0.1, density: 500, friction: 0,
            position: .zero)
        scene.addJoint(SceneJoint(
            bodyA: -1, bodyB: sceneBody,
            rA: F3(0, 0, 1), rB: F3(0, 0, 1)))
        let proxy = try GPUSolver(scene: scene)
        let picked = try XCTUnwrap(proxy.pick(
            origin: F3(3, 0, 0), dir: F3(-1, 0, 0)))
        XCTAssertEqual(picked.body, sceneBody)

        let compiled = try FPGSSceneCompiler.compile(
            from: scene, gravity: .zero, budget: .cpu)
        let fpgsBody = try XCTUnwrap(
            compiled.bodyMap.fpgsBodyOfSceneBody[sceneBody])
        var options = FPGSOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let solver = FPGSCPUSolver(model: compiled.model, options: options)
        var state = compiled.initialState
        let contacts = RigidContactStream(capacity: 0)
        let dt: Float = 1.0 / 240.0
        let mass = compiled.model.bodyMass[fpgsBody]
        let stiffness = min(50 * max(1, mass), 0.2 * mass / (dt * dt))
        let damping = min(8 * max(1, mass), 0.5 * mass / dt)
        var peakAngularSpeed: Float = 0

        for step in 0..<480 {
            for i in state.appliedTau.indices { state.appliedTau[i] = 0 }
            let angle = 0.8 * min(1, Float(step) / 120)
            let target = F3(picked.local.x, sin(angle), 1 - cos(angle))
            solver.applyPointSpring(
                body: fpgsBody, localAnchor: picked.local,
                worldTarget: target,
                stiffness: stiffness, damping: damping, state: &state)
            try solver.step(&state, contacts: contacts, dt: dt)
            let body = solver.worldBodyStates(state)[fpgsBody]
            guard body.pose.position.x.isFinite,
                  body.pose.rotation.real.isFinite,
                  body.linearVelocity.x.isFinite,
                  body.angularVelocity.x.isFinite else {
                return XCTFail("capsule drag diverged at step \(step)")
            }
            peakAngularSpeed = max(peakAngularSpeed,
                                   simd_length(body.angularVelocity))
        }

        let finalBody = solver.worldBodyStates(state)[fpgsBody]
        let finalPoint = finalBody.pose.point(picked.local)
        let finalTarget = F3(picked.local.x, sin(0.8), 1 - cos(0.8))
        XCTAssertLessThan(peakAngularSpeed, 20)
        XCTAssertLessThan(simd_length(finalPoint - finalTarget), 0.05)
    }

    func testSlopeFrictionTrajectoryAgainstAnalyticProjection() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("no Metal device")
        }
        let scene = Demos.slopefriction(count: 8)
        let firstBox = 2
        let tilt = Float.pi / 6
        let downSlope = Quat(angle: tilt, axis: F3(0, 1, 0))
            .act(F3(1, 0, 0))
        let gravity = abs(scene.settings.gravity)
        let initial = scene.bodies.map(\.position)

        // Match the app presets: AVBD is 10 iterations at 60 Hz; FPGS is
        // 2 position + 1 velocity iteration over four 240 Hz substeps.
        let avbd = try GPUSolver(scene: scene)
        avbd.settings.dt = 1.0 / 60.0
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, gravity: F3(0, 0, scene.settings.gravity),
            budget: .cpu)
        let capacity = FPGSCapacity(
            maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        var options = FPGSOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let fpgs = FPGSCPUSolver(
            model: compiled.model, options: options, capacity: capacity)
        let producer = try RigidContactCPUProducer(scene: scene)
        var fpgsState = compiled.initialState

        struct Sample {
            let positions: [F3]
            let velocities: [F3]
        }
        struct Metrics {
            var positionError: Float = 0
            var velocityError: Float = 0
            var staticDrift: Float = 0
        }

        func avbdSample() throws -> Sample {
            try avbd.synchronize()
            return Sample(
                positions: scene.bodies.indices.map(avbd.bodyPosition),
                velocities: scene.bodies.indices.map(avbd.bodyVelocity))
        }
        func fpgsSample() -> Sample {
            let stream = fpgs.bodyPoseStream(
                fpgsState,
                sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
            var positions = initial
            var velocities = Array(repeating: F3.zero,
                                   count: scene.bodies.count)
            for record in stream.records {
                positions[record.body] = record.position
                velocities[record.body] = record.linearVelocity
            }
            return Sample(positions: positions, velocities: velocities)
        }
        func projected(_ sample: Sample, body: Int)
            -> (position: Float, velocity: Float) {
            (dot(sample.positions[body] - initial[body], downSlope),
             dot(sample.velocities[body], downSlope))
        }
        func metrics(_ sample: Sample, time: Float) -> Metrics {
            var result = Metrics()
            // The first four coefficients are safely below tan(30°).
            // The fifth is intentionally excluded: it is only 0.5% below
            // the exact threshold, so the authored startup gap dominates.
            for k in 0..<4 {
                let mu = 0.30 + 0.48 * Float(k) / 7
                let acceleration = gravity
                    * (sin(tilt) - mu * cos(tilt))
                let expectedPosition = 0.5 * acceleration * time * time
                let expectedVelocity = acceleration * time
                let actual = projected(sample, body: firstBox + k)
                result.positionError += abs(
                    actual.position - expectedPosition) / 4
                result.velocityError += abs(
                    actual.velocity - expectedVelocity) / 4
            }
            // These three coefficients are safely above tan(30°).
            for k in 5..<8 {
                result.staticDrift = max(
                    result.staticDrift,
                    abs(projected(sample, body: firstBox + k).position))
            }
            return result
        }
        func accelerationError(from quarter: Sample, to final: Sample)
            -> Float {
            let duration: Float = 0.75
            var error: Float = 0
            for k in 0..<4 {
                let mu = 0.30 + 0.48 * Float(k) / 7
                let expected = gravity * (sin(tilt) - mu * cos(tilt))
                let v0 = projected(quarter, body: firstBox + k).velocity
                let v1 = projected(final, body: firstBox + k).velocity
                error += abs((v1 - v0) / duration - expected) / 4
            }
            return error
        }

        var avbdQuarter: Sample?
        var fpgsQuarter: Sample?
        var avbdFinal: Sample?
        var fpgsFinal: Sample?
        for frame in 1...60 {
            try avbd.submitStep()
            for _ in 0..<4 {
                let poses = fpgs.bodyPoseStream(
                    fpgsState,
                    sceneBodyOfFPGSBody:
                        compiled.bodyMap.sceneBodyOfFPGSBody)
                let contacts = try producer.detect(
                    poses: poses,
                    capacity: capacity.maxContactPairsPerWorld * 8)
                try fpgs.step(&fpgsState, contacts: contacts,
                              dt: 1.0 / 240.0)
            }
            if frame == 15 {
                avbdQuarter = try avbdSample()
                fpgsQuarter = fpgsSample()
            } else if frame == 60 {
                avbdFinal = try avbdSample()
                fpgsFinal = fpgsSample()
            }
        }

        let aq = try XCTUnwrap(avbdQuarter)
        let fq = try XCTUnwrap(fpgsQuarter)
        let af = try XCTUnwrap(avbdFinal)
        let ff = try XCTUnwrap(fpgsFinal)
        let avbdMetrics = metrics(af, time: 1)
        let fpgsMetrics = metrics(ff, time: 1)
        let avbdAcceleration = accelerationError(from: aq, to: af)
        let fpgsAcceleration = accelerationError(from: fq, to: ff)

        print(String(format:
            "analytic friction @1s | AVBD ds=%.5f dv=%.5f da=%.5f stick=%.5f | FPGS ds=%.5f dv=%.5f da=%.5f stick=%.5f",
            avbdMetrics.positionError, avbdMetrics.velocityError,
            avbdAcceleration, avbdMetrics.staticDrift,
            fpgsMetrics.positionError, fpgsMetrics.velocityError,
            fpgsAcceleration, fpgsMetrics.staticDrift))

        XCTAssertLessThan(avbdMetrics.positionError, 0.07)
        XCTAssertLessThan(avbdMetrics.velocityError, 0.18)
        XCTAssertLessThan(avbdAcceleration, 0.20)
        XCTAssertLessThan(avbdMetrics.staticDrift, 0.01)
        XCTAssertLessThan(fpgsMetrics.positionError, 0.02)
        XCTAssertLessThan(fpgsMetrics.velocityError, 0.015)
        XCTAssertLessThan(fpgsAcceleration, 0.005)
        XCTAssertLessThan(fpgsMetrics.staticDrift, 0.015)
    }
}

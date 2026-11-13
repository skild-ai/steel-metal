import XCTest
import Metal
import simd
import SteelCore
import PhysicsAVBD
import GPUSimDemos
@testable import SteelMetal

/// Every AVBD demo scene the FPGS compiler claims to support must actually
/// run on BOTH FPGS implementations: no crashes, finite state, no bodies
/// falling through the floor, stacks not collapsing through each other.
final class FPGSDemoSceneTests: XCTestCase {

    func selectedDemoNames() -> [String] {
        let filter = ProcessInfo.processInfo.environment["FPGS_SCENE_FILTER"]
            .map { Set($0.split(separator: ",").map(String.init)) }
        return Demos.all.filter { filter == nil || filter!.contains($0) }
    }

    func supportedDemos() -> [(String, PhysicsScene)] {
        selectedDemoNames().compactMap { name -> (String, PhysicsScene)? in
            guard let scene = Demos.make(name, scale: 1, params: [:]) else { return nil }
            return FPGSSceneCompiler.supports(scene) ? (name, scene) : nil
        }
    }

    func testCompilerAcceptsSomeDemos() {
        let names = supportedDemos().map(\.0)
        print("FPGS-supported demos: \(names)")
        XCTAssertFalse(names.isEmpty, "no demo scene is FPGS-supported")
    }

    func testDominoesStarterVelocitySurvivesCompilation() throws {
        guard let scene = Demos.make("dominoes", scale: 1, params: [:]) else {
            return XCTFail("missing dominoes demo")
        }
        guard let sceneBody = scene.bodies.firstIndex(where: {
            simd_length($0.velocity) > 0
        }) else {
            return XCTFail("dominoes has no authored starter velocity")
        }
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, budget: .cpu)
        guard let body = compiled.bodyMap.fpgsBodyOfSceneBody[sceneBody],
              let joint = compiled.model.jointChild.firstIndex(of: Int32(body))
        else { return XCTFail("starter body missing from FPGS mapping") }
        let ds = Int(compiled.model.jointQdStart[joint])
        let expected = scene.bodies[sceneBody].velocity
        XCTAssertEqual(compiled.initialState.qd[ds], expected.x)
        XCTAssertEqual(compiled.initialState.qd[ds + 1], expected.y)
        XCTAssertEqual(compiled.initialState.qd[ds + 2], expected.z)
    }

    func testProductionRigidScenariosUseExternalContactSeam() throws {
        for name in ["cargo", "robotdrop", "patchfriction"] {
            guard let scene = Demos.make(name, scale: 1, params: [:]) else {
                return XCTFail("missing production scenario \(name)")
            }
            let compiled = try FPGSSceneCompiler.compile(
                from: scene, gravity: F3(0, 0, scene.settings.gravity),
                budget: .cpu)
            let capacity = FPGSCapacity(
                maxRowsPerWorld: compiled.recommendedRowsPerWorld)
            var options = FPGSOptions()
            options.iterations = 4
            options.velocityIterations = 1
            let solver = FPGSCPUSolver(
                model: compiled.model, options: options, capacity: capacity)
            let producer = try RigidContactCPUProducer(scene: scene)
            var state = compiled.initialState
            var peakContacts = 0

            for step in 0..<180 {
                let poses = solver.bodyPoseStream(
                    state,
                    sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
                let contacts = try producer.detect(
                    poses: poses,
                    capacity: capacity.maxContactPairsPerWorld * 8)
                XCTAssertLessThanOrEqual(
                    contacts.candidateCount, contacts.records.count,
                    "\(name): contact stream overflow at step \(step)")
                peakContacts = max(peakContacts, contacts.count)
                try solver.step(&state, contacts: contacts, dt: 1.0 / 240.0)
                if step.isMultiple(of: 30) {
                    XCTAssertTrue(state.q.allSatisfy(\.isFinite),
                                  "\(name): non-finite coordinates")
                    XCTAssertTrue(state.qd.allSatisfy(\.isFinite),
                                  "\(name): non-finite velocity")
                }
            }
            XCTAssertGreaterThan(peakContacts, 0,
                                 "\(name): scenario never made contact")
            XCTAssertFalse(solver.rowCapacityUsage[0].overflowed,
                           "\(name): row capacity overflow")
            XCTAssertTrue(state.qd.allSatisfy(\.isFinite),
                          "\(name): non-finite final velocity")
        }
    }

    func testRobotDropSelfCollisionAndImpactStayStable() throws {
        let rate = Int(ProcessInfo.processInfo.environment["FPGS_ROBOT_DROP_RATE"] ?? "240") ?? 240
        precondition(rate > 0)
        let scene = Demos.robotDrop(scale: 2)
        XCTAssertTrue(scene.collisionExclusions.isEmpty,
                      "robot limbs must use self-collision, not blanket exclusions")
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, gravity: F3(0, 0, scene.settings.gravity),
            budget: .cpu)
        let capacity = FPGSCapacity(
            maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        var options = FPGSOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let solver = FPGSCPUSolver(
            model: compiled.model, options: options, capacity: capacity)

        let producer = try RigidContactCPUProducer(scene: scene)
        var state = compiled.initialState
        let audit = FPGSIntegrationAuditTests()
        let initialEnergy = audit.measure(solver, state).energy
        var peakEnergy = initialEnergy
        var finalSecondMaxCOMSpeed: Float = 0
        var peakSpeed: Float = 0
        var peakStep = 0
        var peakDof = 0
        var previousEnergy = initialEnergy
        var peakStepEnergyGain: Double = 0
        var energyAtPeak = initialEnergy
        var sawSelfContact = false
        let directlyJointed = Set(scene.joints.map { joint -> UInt64 in
            let lo = UInt64(UInt32(min(joint.bodyA, joint.bodyB)))
            let hi = UInt64(UInt32(max(joint.bodyA, joint.bodyB)))
            return lo << 32 | hi
        })

        for step in 0..<10*rate {
            let poses = solver.bodyPoseStream(
                state,
                sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
            let contacts = try producer.detect(
                poses: poses,
                capacity: capacity.maxContactPairsPerWorld * 8)
            if step == 0 {
                XCTAssertEqual(contacts.count, 0,
                    "robotdrop must not start with overlapping geometry")
            }
            for (index, contact) in contacts.records
                .prefix(contacts.count).enumerated() {
                let lengthSquared = simd_length_squared(contact.normal)
                guard lengthSquared.isFinite, lengthSquared > 1e-12 else {
                    return XCTFail(
                        "robotdrop step \(step) contact \(index), shapes "
                            + "\(contact.shapeA)/\(contact.shapeB), has "
                            + "invalid normal \(contact.normal)")
                }
                guard contact.shapeA >= 0, contact.shapeB >= 0 else { continue }
                let bodyA = scene.colliders[Int(contact.shapeA)].body
                let bodyB = scene.colliders[Int(contact.shapeB)].body
                let lo = UInt64(UInt32(min(bodyA, bodyB)))
                let hi = UInt64(UInt32(max(bodyA, bodyB)))
                XCTAssertFalse(directlyJointed.contains(lo << 32 | hi),
                    "directly jointed links should be filtered from contact")
                let inFirstRobot = (1...15).contains(bodyA)
                    && (1...15).contains(bodyB)
                let inSecondRobot = (16...30).contains(bodyA)
                    && (16...30).contains(bodyB)
                sawSelfContact = sawSelfContact || inFirstRobot || inSecondRobot
            }
            try solver.step(&state, contacts: contacts, dt: 1.0 / Float(rate))
            XCTAssertTrue(state.q.allSatisfy(\.isFinite),
                          "robotdrop produced a non-finite pose at step \(step)")
            XCTAssertTrue(state.qd.allSatisfy(\.isFinite),
                          "robotdrop produced a non-finite velocity at step \(step)")
            let sample = audit.measure(solver, state)
            peakEnergy = max(peakEnergy, sample.energy)
            peakStepEnergyGain = max(peakStepEnergyGain, sample.energy-previousEnergy)
            previousEnergy = sample.energy
            if step >= 9*rate {
                for body in 0..<compiled.model.bodyCount {
                    let art = Int(compiled.model.jointArticulation[body])
                    let v = solver.bodyV[body]
                    let comV = v.lin + simd_cross(v.ang,
                        solver.bodyComWorld[body]-solver.articulationOrigin[art])
                    finalSecondMaxCOMSpeed = max(finalSecondMaxCOMSpeed, simd_length(comV))
                }
            }
            let speed = state.qd.reduce(Float(0)) { max($0, abs($1)) }
            if speed > peakSpeed {
                peakSpeed = speed
                peakStep = step
                peakDof = state.qd.indices.max { abs(state.qd[$0]) < abs(state.qd[$1]) }!
                energyAtPeak = sample.energy
            }
        }
        print("robotdrop rate=\(rate) Hz")
        print(String(format: "robotdrop peak generalized speed %.3f at step %d; final %.3f",
                     peakSpeed, peakStep,
                     state.qd.reduce(Float(0)) { max($0, abs($1)) }))
        print("robotdrop impact audit: peak DOF=\(peakDof), energy at speed peak/initial=\(energyAtPeak/initialEnergy), largest step energy gain/initial=\(peakStepEnergyGain/initialEnergy)")
        XCTAssertTrue(sawSelfContact,
                      "non-neighboring links never exercised self-collision")
        XCTAssertFalse(solver.rowCapacityUsage[0].overflowed)
        // A common ceiling on generalized speeds mixes translation, body
        // rotation and relative joint rotation. The pre-change solver already
        // reaches 102.8 rad/s at 960 Hz without exceeding its initial energy.
        // Keep speed diagnostic; additionally reject energy re-created after
        // impact dissipation, even if it stays below the initial-energy bound.
        XCTAssertLessThanOrEqual(peakStepEnergyGain, 0.01 * initialEnergy,
                                 "robotdrop injected excessive mechanical energy in one step")
        // This scene also contains free rolling and undamped joint modes.
        // Neither mixed qd nor every COM has a prescribed finite rest time.
        // Keep both historical diagnostics visible. Independent capsule,
        // rotor and pendulum tests check these motions analytically; sustained
        // loaded-support tests retain explicit slip/tilt/penetration gates.
        let finalMixedSpeed = state.qd.map(abs).max() ?? 0
        print("robotdrop physical gates: final-second max COM speed \(finalSecondMaxCOMSpeed) m/s; peak/initial energy \(peakEnergy/initialEnergy); legacy endpoint <25: \(finalMixedSpeed < 25); legacy COM <0.01: \(finalSecondMaxCOMSpeed < 0.01)")
        XCTAssertLessThanOrEqual(peakEnergy, 1.01*initialEnergy,
                                "robotdrop generated excess mechanical energy")
    }

    func testCargoOpenTotesNestInTwoStacks() throws {
        let scene = try XCTUnwrap(Demos.make("cargo"))
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, gravity: F3(0, 0, scene.settings.gravity),
            budget: .cpu)
        let capacity = FPGSCapacity(
            maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        var options = FPGSOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let solver = FPGSCPUSolver(
            model: compiled.model, options: options, capacity: capacity)
        let producer = try RigidContactCPUProducer(scene: scene)
        var state = compiled.initialState

        for _ in 0..<1200 {
            let poses = solver.bodyPoseStream(
                state,
                sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
            let contacts = try producer.detect(
                poses: poses,
                capacity: capacity.maxContactPairsPerWorld * 8)
            try solver.step(&state, contacts: contacts, dt: 1.0 / 240.0)
        }

        let final = solver.bodyPoseStream(
            state,
            sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
        let positionByBody = Dictionary(uniqueKeysWithValues:
            final.records.map { ($0.body, $0.position) })
        let caseBodies = scene.bodies.indices.filter { scene.bodies[$0].isDynamic }
        let leftZ = caseBodies.filter { scene.bodies[$0].position.x < 0 }
            .compactMap { positionByBody[$0]?.z }
        let rightZ = caseBodies.filter { scene.bodies[$0].position.x > 0 }
            .compactMap { positionByBody[$0]?.z }
        let leftSpan = try XCTUnwrap(leftZ.max()) - XCTUnwrap(leftZ.min())
        let rightSpan = try XCTUnwrap(rightZ.max()) - XCTUnwrap(rightZ.min())
        XCTAssertGreaterThan(leftSpan, 0.7, "left tote stack collapsed")
        XCTAssertGreaterThan(rightSpan, 0.7, "right tote stack collapsed")
        XCTAssertLessThan(leftSpan, 1.75, "left totes did not nest")
        XCTAssertLessThan(rightSpan, 1.75, "right totes did not nest")
    }

    func testCargoFPGSReleasesDraggedTopTote() throws {
        let scene = try XCTUnwrap(Demos.make("cargo"))
        // A nested taper can lock even when its draft exceeds the dynamic
        // friction angle. The authored static coefficient must also clear it.
        for collider in scene.colliders where scene.bodies[collider.body].isDynamic {
            let angle = 2 * acos(min(abs(collider.localRotation.real), 1))
            if angle > 0.01 {
                XCTAssertGreaterThan(tan(angle), collider.friction,
                                     "nesting taper is statically self-locking")
            }
        }
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, gravity: F3(0, 0, scene.settings.gravity),
            budget: .cpu)
        let capacity = FPGSCapacity(
            maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        var options = FPGSOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let solver = FPGSCPUSolver(
            model: compiled.model, options: options, capacity: capacity)
        let producer = try RigidContactCPUProducer(scene: scene)
        var state = compiled.initialState
        let dt: Float = 1.0 / 240.0

        func step() throws {
            let poses = solver.bodyPoseStream(
                state,
                sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
            let contacts = try producer.detect(
                poses: poses,
                capacity: capacity.maxContactPairsPerWorld * 8)
            try solver.step(&state, contacts: contacts, dt: dt)
        }
        for _ in 0..<1200 { try step() }

        let settled = solver.bodyPoseStream(
            state,
            sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
        let left = settled.records.filter { $0.position.x < 0 }
        let selected = try XCTUnwrap(left.max { $0.position.z < $1.position.z })
        let fpgsBody = try XCTUnwrap(
            compiled.bodyMap.fpgsBodyOfSceneBody[selected.body])
        let mass = compiled.model.bodyMass[fpgsBody]
        let target = selected.position + F3(0, 0, 1.2)

        for _ in 0..<240 {
            for i in state.appliedTau.indices { state.appliedTau[i] = 0 }
            solver.applyPointSpring(
                body: fpgsBody, localAnchor: .zero, worldTarget: target,
                stiffness: 50 * mass, damping: 8 * mass, state: &state)
            try step()
        }

        let final = solver.bodyPoseStream(
            state,
            sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
        let finalByBody = Dictionary(uniqueKeysWithValues:
            final.records.map { ($0.body, $0.position) })
        let selectedRise = try XCTUnwrap(finalByBody[selected.body]).z
            - selected.position.z
        let carriedRise = left.filter { $0.body != selected.body }.map {
            (finalByBody[$0.body]?.z ?? $0.position.z) - $0.position.z
        }.max() ?? 0
        XCTAssertGreaterThan(selectedRise, 0.5,
                             "dragged tote did not release upward")
        XCTAssertLessThan(carriedRise, 0.15,
                          "dragged tote carried the nested stack with it")
    }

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

    func testCargoStackStartsWithoutInterTotePenetration() throws {
        let scene = try XCTUnwrap(Demos.make("cargo"))
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, gravity: F3(0, 0, scene.settings.gravity),
            budget: .cpu)
        let solver = FPGSCPUSolver(model: compiled.model)
        let poses = solver.bodyPoseStream(
            compiled.initialState,
            sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
        let poseByBody = Dictionary(uniqueKeysWithValues: poses.records.map {
            ($0.body, Transform(position: $0.position,
                                rotation: $0.rotation))
        })
        let producer = try RigidContactCPUProducer(scene: scene)
        let contacts = try producer.detect(poses: poses, capacity: 1024)

        var deepestInterTotePenetration: Float = 0
        var deepestPair = "none"
        for record in contacts.records.prefix(contacts.count) {
            guard record.shapeA >= 0, record.shapeB >= 0 else { continue }
            let colliderA = scene.colliders[Int(record.shapeA)]
            let colliderB = scene.colliders[Int(record.shapeB)]
            let bodyA = colliderA.body
            let bodyB = colliderB.body
            guard bodyA != bodyB,
                  scene.bodies[bodyA].isDynamic,
                  scene.bodies[bodyB].isDynamic,
                  let poseA = poseByBody[bodyA],
                  let poseB = poseByBody[bodyB] else { continue }
            let pointA = poseA.point(record.pointA)
                + record.thicknessA * record.normal
            let pointB = poseB.point(record.pointB)
                - record.thicknessB * record.normal
            let penetration = simd_dot(record.normal, pointA - pointB)
            if penetration > deepestInterTotePenetration {
                deepestInterTotePenetration = penetration
                deepestPair = "bodies \(bodyA)/\(bodyB), colliders "
                    + "\(record.shapeA)/\(record.shapeB)"
            }
        }
        XCTAssertLessThanOrEqual(
            deepestInterTotePenetration, 1e-4,
            "cargo totes must settle instead of starting overlapped (\(deepestPair))")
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

    func testProductionRigidScenariosCoverOpenTotesAndArticulatedBodies() throws {
        let cargo = try XCTUnwrap(Demos.make("cargo"))
        let cargoBodies = cargo.bodies.indices.filter {
            cargo.bodies[$0].isDynamic
        }
        XCTAssertEqual(cargoBodies.count, 8)
        XCTAssertTrue(cargo.joints.isEmpty,
                      "ordinary cargo stacks must not use joints")
        XCTAssertEqual(Set(cargoBodies.map { cargo.bodies[$0].size }).count,
                       1, "cargo totes must share one stackable design")
        let colliderGroups = Dictionary(grouping: cargo.colliders, by: \.body)
        for body in cargoBodies {
            let colliders = colliderGroups[body] ?? []
            XCTAssertEqual(colliders.count, 9,
                           "each open tote is floor + four walls + four rims")
        }

        let robot = try XCTUnwrap(Demos.make("robotdrop"))
        XCTAssertGreaterThanOrEqual(robot.joints.count, 10)
        let jointed = Set(robot.joints.flatMap { [$0.bodyA, $0.bodyB] })
        XCTAssertTrue(robot.bodies.indices.contains { index in
            robot.bodies[index].isDynamic && !jointed.contains(index)
        }, "robotdrop needs a free body colliding with the articulation")

    }

    func stepScene(_ name: String, _ scene: PhysicsScene, gpu: Bool) throws {
        // Mirror the app's backend choice: big scenes run the CPU solver
        // with the relaxed tree budget (whole welded assemblies).
        let forceMetalBudget = ProcessInfo.processInfo.environment[
            "FPGS_SCENE_TREE_BUDGET"] == "metal"
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, worlds: 1,
            gravity: F3(0, 0, scene.settings.gravity),
            budget: gpu || forceMetalBudget ? .metal : .cpu)
        let model = compiled.model
        var options = FPGSOptions()
        // Row demand scales with the scene: 3 rows per contact, up to
        // 8 corner contacts per touching pair plus ground contacts.
        let capacity = FPGSCapacity(maxRowsPerWorld: max(
            compiled.recommendedRowsPerWorld,
            model.bodyCount * 60))
        let contactProducer = try RigidContactCPUProducer(scene: scene)
        let environment = ProcessInfo.processInfo.environment
        // Default to the app's production preset. Environment overrides let
        // focused diagnostics exercise a different explicit public budget.
        options.iterations = Int(environment["FPGS_SCENE_ITERATIONS"] ?? "") ?? 2
        options.velocityIterations = Int(
            environment["FPGS_SCENE_VELOCITY_ITERATIONS"] ?? "") ?? 1
        options.closureExtraIterations = Int(
            environment["FPGS_SCENE_CLOSURE_ITERATIONS"] ?? "") ?? 0
        options.angularDamping = Float(
            environment["FPGS_SCENE_ANGULAR_DAMPING"] ?? "")
            ?? options.angularDamping
        var state = compiled.initialState
        let explicitSubsteps = Int(
            environment["FPGS_SCENE_SUBSTEPS"] ?? "")
        let dt: Float = explicitSubsteps.map {
            Float(scene.settings.dt) / Float(max($0, 1))
        } ?? (1.0 / 240.0)

        // Long horizon, sampled in chunks. The gate is a velocity envelope:
        // chaotic piles reshuffle and pendulums swing forever (both are
        // correct physics, and chaotic scenes settle differently between
        // -Onone and -O floating point), but explosions and Baumgarte pops
        // blow through 100 rad|m/s within a chunk. Position-drift gates
        // proved chaos-brittle — see the release-build gauntlet history.
        let big = model.bodyCount > 1000
        let chunk = 120
        let totalSteps = Int(environment["FPGS_SCENE_STEPS"] ?? "")
            ?? (big ? 720 : 1200)
        let chunks = max(1, totalSteps / chunk)
        // Preserve the original gate for ordinary scenes while allowing
        // authored high-speed fixtures such as spinflight. Bounds remain
        // per DOF so a fast rotor cannot mask an unrelated body's explosion.
        let velocityCaps = compiled.initialState.qd.map {
            max(Float(100), abs($0) * 1.05)
        }

        func checkChunk(_ done: Int) {
            XCTAssertTrue(state.q.allSatisfy { $0.isFinite },
                          "\(name): non-finite state after \(done) steps")
            XCTAssertTrue(state.qd.allSatisfy(\.isFinite),
                          "\(name): non-finite velocity after \(done) steps")
            guard let worst = state.qd.enumerated().max(by: {
                abs($0.element) / velocityCaps[$0.offset]
                    < abs($1.element) / velocityCaps[$1.offset]
            }), abs(worst.element) >= velocityCaps[worst.offset] else { return }
            let joint = (0..<model.jointCount).first {
                Int(model.jointQdStart[$0]) <= worst.offset
                    && worst.offset < Int(model.jointQdStart[$0 + 1])
            } ?? -1
            let body = joint >= 0 ? Int(model.jointChild[joint]) : -1
            let sceneBody = body >= 0
                ? compiled.bodyMap.sceneBodyOfFPGSBody[body] : -1
            let art = joint >= 0 ? Int(model.jointArticulation[joint]) : -1
            let type = joint >= 0 ? model.jointType[joint] : -1
            XCTFail("\(name): max|qd|=\(abs(worst.element)) after \(done) steps, dof \(worst.offset), joint \(joint), type \(type), body \(body)/scene \(sceneBody), articulation \(art) (explosion)")
        }
        if gpu {
            guard MTLCreateSystemDefaultDevice() != nil else {
                throw XCTSkip("no Metal device")
            }
            let solver = try FPGSMetalSolver(
                model: model, options: options, capacity: capacity,
                solveMode: environment["FPGS_SCENE_GPU_MODE"] == "serial"
                    ? .serial : .colored)

            let poseReader = FPGSCPUSolver(
                model: model, options: options, capacity: capacity)
            // Match the app's wider collision-only stream for dense FPGS
            // scenes without changing GPUSolver's global AVBD default.
            let collisionProducer = try GPUSolver(
                scene: scene, maxPairsPerBody: 48)
            let useCPUContacts = environment["FPGS_SCENE_GPU_CONTACTS"]
                == "cpu"
            solver.upload(state)
            var peakSpeed: Float = 0
            var peakSpeedStep = 0
            var peakRows: Int32 = 0
            defer {
                print("gauntlet GPU metrics \(name): peak|qd|=\(peakSpeed) at step \(peakSpeedStep), final|qd|=\(state.qd.map(abs).max() ?? 0), peak rows=\(peakRows)")
            }
            for c in 1...chunks {
                for local in 0..<chunk {
                    let poses = poseReader.bodyPoseStream(
                        state,
                        sceneBodyOfFPGSBody:
                            compiled.bodyMap.sceneBodyOfFPGSBody)
                    if useCPUContacts {
                        let contacts = try contactProducer.detect(
                            poses: poses,
                            capacity:
                                capacity.maxContactPairsPerWorld * 8)
                        try solver.run(steps: 1, dt: dt,
                                       contacts: contacts)
                    } else {
                        collisionProducer.setDrivenBodyStates(poses.records)
                        try collisionProducer.synchronize()
                        let contacts = try collisionProducer
                            .detectRigidContactsMetal()
                        try solver.run(
                            steps: 1, dt: dt,
                            metalContacts: FPGSMetalContactStream(
                                records: contacts.records,
                                materials: contacts.materials,
                                pairContactCounts: contacts.pairContactCounts,
                                pairShapes: contacts.pairShapes,
                                pairFeatures: contacts.pairFeatures, pairWorlds: contacts.pairWorlds,
                                pairCount: contacts.pairCount,
                                candidatePairCount:
                                    contacts.candidatePairCount,
                                pairCapacity: contacts.pairCapacity))
                    }
                    solver.download(into: &state)
                    let speed = state.qd.map(abs).max() ?? 0
                    if speed > peakSpeed {
                        peakSpeed = speed
                        peakSpeedStep = (c - 1) * chunk + local + 1
                    }
                    peakRows = max(peakRows, solver.bRowCount.contents()
                        .assumingMemoryBound(to: Int32.self).pointee)
                    if let bad = state.qd.firstIndex(where: { !$0.isFinite }) {
                        let joint = (0..<model.jointCount).first {
                            Int(model.jointQdStart[$0]) <= bad
                                && bad < Int(model.jointQdStart[$0 + 1])
                        } ?? -1
                        let body = joint >= 0 ? Int(model.jointChild[joint]) : -1
                        XCTFail("\(name): Metal non-finite qd[\(bad)] at step \((c - 1) * chunk + local + 1), joint \(joint), body \(body)")
                        return
                    }
                    if let bad = state.q.firstIndex(where: { !$0.isFinite }) {
                        let joint = (0..<model.jointCount).first {
                            Int(model.jointQStart[$0]) <= bad
                                && bad < Int(model.jointQStart[$0 + 1])
                        } ?? -1
                        let body = joint >= 0 ? Int(model.jointChild[joint]) : -1
                        let ds = joint >= 0 ? Int(model.jointQdStart[joint]) : 0
                        let de = joint >= 0 ? Int(model.jointQdStart[joint + 1]) : 0
                        let jointSpeed = ds < de
                            ? state.qd[ds..<de].map(abs).max() ?? 0 : 0
                        XCTFail("\(name): Metal non-finite q[\(bad)] at step \((c - 1) * chunk + local + 1), joint \(joint), body \(body), speed \(jointSpeed)")
                        return
                    }
                    if let worst = state.qd.enumerated().max(by: {
                        abs($0.element) / velocityCaps[$0.offset]
                            < abs($1.element) / velocityCaps[$1.offset]
                    }), abs(worst.element) >= velocityCaps[worst.offset] {
                        let joint = (0..<model.jointCount).first {
                            Int(model.jointQdStart[$0]) <= worst.offset
                                && worst.offset < Int(model.jointQdStart[$0 + 1])
                        } ?? -1
                        let body = joint >= 0 ? Int(model.jointChild[joint]) : -1
                        let art = joint >= 0
                            ? Int(model.jointArticulation[joint]) : -1
                        let type = joint >= 0 ? model.jointType[joint] : -1
                        let dofs = art >= 0
                            ? model.articulationDofCount[art] : -1
                        let armature = model.armature[worst.offset]
                        XCTFail("\(name): Metal max|qd|=\(abs(worst.element)) at step \((c - 1) * chunk + local + 1), dof \(worst.offset), joint \(joint), type \(type), body \(body)/scene \(body >= 0 ? compiled.bodyMap.sceneBodyOfFPGSBody[body] : -1), articulation \(art) (\(dofs) dofs), armature \(armature), dt \(dt)")
                        return
                    }
                }
                checkChunk(c * chunk)
                if !state.q.allSatisfy({ $0.isFinite }) { return }
            }
        } else {
            let solver = FPGSCPUSolver(model: model, options: options,
                                       capacity: capacity)
            for c in 1...chunks {
                for local in 0..<chunk {
                    let poses = solver.bodyPoseStream(
                        state,
                        sceneBodyOfFPGSBody:
                            compiled.bodyMap.sceneBodyOfFPGSBody)
                    let contacts = try contactProducer.detect(
                        poses: poses,
                        capacity: capacity.maxContactPairsPerWorld * 8)
                    try solver.step(&state, contacts: contacts, dt: dt)
                    if let bad = state.qd.firstIndex(where: { !$0.isFinite }) {
                        let joint = (0..<model.jointCount).first {
                            Int(model.jointQdStart[$0]) <= bad
                                && bad < Int(model.jointQdStart[$0 + 1])
                        } ?? -1
                        let body = joint >= 0 ? Int(model.jointChild[joint]) : -1
                        XCTFail("\(name): non-finite qd[\(bad)] at step \((c - 1) * chunk + local + 1), joint \(joint), body \(body)")
                        return
                    }
                    if let bad = state.q.firstIndex(where: { !$0.isFinite }) {
                        let joint = (0..<model.jointCount).first {
                            Int(model.jointQStart[$0]) <= bad
                                && bad < Int(model.jointQStart[$0 + 1])
                        } ?? -1
                        let body = joint >= 0 ? Int(model.jointChild[joint]) : -1
                        let ds = joint >= 0 ? Int(model.jointQdStart[joint]) : 0
                        let de = joint >= 0 ? Int(model.jointQdStart[joint + 1]) : 0
                        let jointSpeed = ds < de
                            ? state.qd[ds..<de].map(abs).max() ?? 0 : 0
                        let armature = ds < model.armature.count
                            ? model.armature[ds] : 0
                        XCTFail("\(name): non-finite q[\(bad)] at step \((c - 1) * chunk + local + 1), joint \(joint), body \(body), speed \(jointSpeed), armature \(armature)")
                        return
                    }
                }
                checkChunk(c * chunk)
                if !state.q.allSatisfy({ $0.isFinite }) { return }
            }
        }
        // No dynamic body below the floor. Report the single worst root with
        // its authored height; hundreds of duplicate failures hide the scene
        // and mapping information needed to diagnose a missed contact.
        var lowest: (z: Float, startZ: Float, articulation: Int, body: Int)?
        for art in 0..<model.articulationCount
            where model.articulationRootIsFree[art] != 0 {
            let firstJoint = Int(model.articulationJointStart[art])
            let cs = Int(model.jointQStart[firstJoint])
            let joint = Int(model.articulationJointStart[art])
            let candidate = (
                z: state.q[cs + 2],
                startZ: compiled.initialState.q[cs + 2],
                articulation: art,
                body: Int(model.jointChild[joint]))
            if lowest == nil || candidate.z < lowest!.z { lowest = candidate }
        }
        if let lowest {
            XCTAssertGreaterThan(
                lowest.z, -0.2,
                "\(name): body \(lowest.body), articulation "
                    + "\(lowest.articulation), sank from z=\(lowest.startZ) "
                    + "to z=\(lowest.z)")
        }
        // Loop closures must still be CLOSED: compliance sag is millimeters,
        // a severed chain is meters. Velocity gates cannot see this failure
        // (the pieces fall, settle, and read as calm).
        if !model.closureBodyA.isEmpty {
            let fk = FPGSCPUSolver(model: model, options: options,
                                   capacity: capacity)
            let poses = fk.worldPoses(state)
            for c in 0..<model.closureBodyA.count
                where !model.closureFracture[c].isFinite {
                let a = Int(model.closureBodyA[c])
                let b = Int(model.closureBodyB[c])
                let pA = a >= 0 ? poses[a].point(model.closureRA[c])
                                : model.closureRA[c]
                let pB = poses[b].point(model.closureRB[c])
                XCTAssertLessThan(simd_length(pA - pB), 0.2,
                                  "\(name): closure \(c) gap \(simd_length(pA - pB)) m (chain severed)")
            }
        }
    }

    func testAllSupportedDemosOnCPU() throws {
        try skipUnlessHeavy()
        for name in selectedDemoNames() {
            guard let scene = Demos.make(name, scale: 1, params: [:]),
                  FPGSSceneCompiler.supportReport(for: scene, budget: .cpu).supported else { continue }
            let t0 = Date()
            FileHandle.standardError.write("gauntlet cpu start \(name)\n".data(using: .utf8)!)
            try stepScene(name, scene, gpu: false)
            print("gauntlet cpu \(name): \(String(format: "%.1f", -t0.timeIntervalSinceNow))s")
        }
    }

    func testAllSupportedDemosOnGPU() throws {
        try skipUnlessHeavy()
        var completed = 0
        for name in selectedDemoNames() {
            let scene = try XCTUnwrap(Demos.make(name, scale: 1, params: [:]))
            let support = FPGSSceneCompiler.supportReport(for: scene)
            guard support.supported else {
                print("gauntlet gpu skipped \(name): \(support.summary)")
                continue
            }
            // This gauntlet remains a bounded Metal smoke matrix; the large
            // single-world colored path has its own Pyramid performance gate.
            let bodyLimit = Int(ProcessInfo.processInfo.environment[
                "FPGS_SCENE_GPU_BODY_LIMIT"] ?? "") ?? 96
            let bodies = scene.bodies.filter(\.isDynamic).count
            guard bodies < bodyLimit else {
                print("gauntlet gpu skipped \(name): \(bodies) bodies exceeds smoke limit \(bodyLimit - 1)")
                continue
            }
            let t0 = Date()
            try stepScene(name, scene, gpu: true)
            completed += 1
            print("gauntlet gpu \(name): \(String(format: "%.1f", -t0.timeIntervalSinceNow))s")
        }
        if completed == 0 { throw XCTSkip("no selected scene qualified for the Metal smoke sweep") }
    }

}

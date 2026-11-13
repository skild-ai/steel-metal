import XCTest
import simd
import SteelCore
import PhysicsAVBD
import GPUSimDemos
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSSceneCompilerTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSSceneCompilerTests {
    func testCPUContactRefreshUsesPairMotionClearanceAndFilters() throws {
        var scene = PhysicsScene(name:"contact-refresh")
        _ = scene.addBody(size:F3(repeating:1),density:1,friction:0.5,position:.zero)
        _ = scene.addBody(size:F3(repeating:1),density:1,friction:0.5,position:F3(1.02,0,0))
        let producer = try RigidContactCPUProducer(scene:scene)
        func poses(_ a: F3, _ b: F3, spin: Float = 0, separation: Float = 1.02) -> BodyPoseStream {
            BodyPoseStream(records:[
                BodyPoseRecord(body:0,position:.zero,rotation:Quat(angle:0,axis:F3(0,0,1)),
                    linearVelocity:a,angularVelocity:F3(0,0,spin)),
                BodyPoseRecord(body:1,position:F3(separation,0,0),rotation:Quat(angle:0,axis:F3(0,0,1)),
                    linearVelocity:b)])
        }
        let approaching = try producer.detect(poses:poses(.zero,F3(-10,0,0)),capacity:16,maximumTimeStep:0.1)
        XCTAssertEqual(approaching.timeStep,0.001,accuracy:1e-6)
        let boosted = try producer.detect(poses:poses(F3(100,0,0),F3(100,0,0)),capacity:16,maximumTimeStep:0.1)
        XCTAssertEqual(boosted.timeStep,0.1,"common translation needs no extra refreshes")
        let distant = try producer.detect(poses:poses(.zero,F3(-10,0,0),separation:10),capacity:16,maximumTimeStep:0.1)
        XCTAssertEqual(distant.timeStep,0.1,"distant pairs do not dictate the contact rate")
        let rotating = try producer.detect(poses:poses(.zero,.zero,spin:2),capacity:16,maximumTimeStep:0.1)
        XCTAssertEqual(rotating.timeStep,0.01/(2*sqrt(0.75)),accuracy:1e-6)
        scene.collisionExclusions.append(SceneCollisionExclusion(bodyA:0,bodyB:1))
        let excluded = try RigidContactCPUProducer(scene:scene).detect(
            poses:poses(.zero,F3(-10,0,0)),capacity:16,maximumTimeStep:0.1)
        XCTAssertEqual(excluded.timeStep,0.1)
        XCTAssertThrowsError(try producer.detect(poses:poses(.zero,.zero),capacity:16,maximumTimeStep:0))
    }

    func testRigidDemoSupportCatalog() throws {
        let deformable: SceneFeatures = [.particles, .cloth, .softBodies,
                                         .springs]
        // These graphs author rotor inertia on unavoidable loop edges.
        let rotorLoops: Set<String> = ["gaudifunicular", "bridge", "tensegrity"]
        for name in Demos.all {
            let scene = try XCTUnwrap(Demos.make(name, scale: 1), name)
            guard scene.requiredFeatures.intersection(deformable).isEmpty
            else { continue }
            let report = FPGSSceneCompiler.supportReport(for: scene)
            if !scene.spinners.isEmpty {
                XCTAssertTrue(report.supported, report.summary)
                let compiled = try FPGSSceneCompiler.compile(from: scene)
                XCTAssertEqual(compiled.model.kinematicRotations.count, scene.spinners.count)
                continue
            }
            if rotorLoops.contains(name) {
                for budget in [FPGSSceneCompiler.TreeBudget.metal, .cpu] {
                    let compiled = try FPGSSceneCompiler.compile(from: scene, budget: budget)
                    XCTAssertTrue(compiled.model.closureArmature.contains { $0 > 0 }, name)
                    let source = try FPGSSceneCompiler.compilation(from: scene, budget: budget)
                    XCTAssertEqual(compiled.model.closureArmature, source.closures.map(\.armature))
                }
            }
            if !report.supported {
                print("FPGS rigid catalog: \(name): \(report.summary)")
            }
            XCTAssertTrue(report.supported,
                          "rigid demo \(name): \(report.summary)")
        }
    }

    func testExternalContactStreamCarriesStaticAndDynamicFriction() throws {
        var scene = PhysicsScene(name: "split-friction-stream")
        _ = scene.addBody(
            size: F3(10, 10, 0.2), density: 0, friction: 0.9,
            dynamicFriction: 0.2, position: F3(0, 0, -0.1))
        _ = scene.addBody(
            size: F3(repeating: 0.2), density: 1, friction: 0.4,
            dynamicFriction: 0.05, position: F3(0, 0, 0.1))
        let compiled = try FPGSSceneCompiler.compile(from: scene)
        let poseReader = FPGSCPUSolver(model: compiled.model)
        let poses = poseReader.bodyPoseStream(
            compiled.initialState,
            sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
        let stream = try RigidContactCPUProducer(scene: scene).detect(
            poses: poses, capacity: 8)

        XCTAssertGreaterThan(stream.count, 0)
        XCTAssertEqual(stream.records[0].friction,
                       sqrt(0.2 * 0.05), accuracy: 1e-6)
        XCTAssertEqual(stream.materials[0].staticFriction,
                       sqrt(0.9 * 0.4), accuracy: 1e-6)
    }

    func testColliderFrictionOverrideSurvivesContactExport() throws {
        var scene = PhysicsScene(name: "collider-friction-override")
        let floor = scene.addBody(size: F3(10,10,0.2),density: 0,friction: 0,
            position: F3(0,0,-0.1),collisionEnabled: false)
        let box = scene.addBody(size: F3(repeating: 0.2),density: 1,friction: 0,
            position: F3(0,0,0.1),collisionEnabled: false)
        scene.addCollider(body: floor,size: F3(10,10,0.2),friction: 0.9)
        scene.addCollider(body: box,size: F3(repeating: 0.2),friction: 0.4)
        let compiled = try FPGSSceneCompiler.compile(from: scene)
        let reader = FPGSCPUSolver(model: compiled.model)
        let cpu = try RigidContactCPUProducer(scene: scene).detect(
            poses: reader.bodyPoseStream(compiled.initialState,
                sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody),capacity: 8)
        XCTAssertGreaterThan(cpu.count,0)
        for i in 0..<cpu.count {
            XCTAssertEqual(cpu.records[i].friction,0.6,accuracy: 1e-6)
            XCTAssertEqual(cpu.materials[i].staticFriction,0.6,accuracy: 1e-6)
        }
        let producer = try GPUSolver(scene: scene)
        let host = try producer.detectRigidContacts(capacity: 8)
        XCTAssertGreaterThan(host.count,0)
        for i in 0..<host.count {
            XCTAssertEqual(host.records[i].friction,0.6,accuracy: 1e-6)
            XCTAssertEqual(host.materials[i].staticFriction,0.6,accuracy: 1e-6)
        }
        let device = try producer.detectRigidContactsMetal()
        let counts = device.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)
        let records = device.records.contents().assumingMemoryBound(to: RigidContactRecord.self)
        let materials = device.materials.contents().assumingMemoryBound(to: RigidContactMaterial.self)
        var checked = 0
        for pair in 0..<device.pairCount {
            for contact in 0..<Int(counts[pair]) {
                let index = pair*8+contact
                XCTAssertEqual(records[index].friction,0.6,accuracy: 1e-6)
                XCTAssertEqual(materials[index].staticFriction,0.6,accuracy: 1e-6)
                checked += 1
            }
        }
        XCTAssertGreaterThan(checked,0)
    }

    func testStaticFrictionHoldsThenYieldsOnCPUAndMetal() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let dt: Float = 1.0 / 240.0
        let steps = 120

      for restitution: Float in [0,1] {

        func setup(horizontalGravity: Float) throws
            -> (PhysicsScene, FPGSCompiledScene, FPGSCapacity) {
            var scene = PhysicsScene(name: "static-friction-anchor")
            _ = scene.addBody(
                size: F3(10, 10, 0.2), density: 0, friction: 0.8,
                dynamicFriction: 0.1, restitution: restitution, position: F3(0, 0, -0.1))
            _ = scene.addBody(
                size: F3(repeating: 0.2), density: 1, friction: 0.8,
                dynamicFriction: 0.1, restitution: restitution, position: F3(0, 0, 0.1))
            let compiled = try FPGSSceneCompiler.compile(
                from: scene, gravity: F3(horizontalGravity, 0, -9.81),
                budget: .cpu)
            let capacity = FPGSCapacity(
                maxRowsPerWorld:
                    compiled.recommendedRowsPerWorld)
            return (scene, compiled, capacity)
        }

        func runCPU(horizontalGravity: Float, nudge: Bool = false) throws
            -> Float {
            let (scene, compiled, capacity) = try setup(
                horizontalGravity: horizontalGravity)
            var options = FPGSOptions()
            options.iterations = 1
            options.velocityIterations = 0
            let solver = FPGSCPUSolver(
                model: compiled.model, options: options, capacity: capacity)
            let producer = try RigidContactCPUProducer(scene: scene)
            var state = compiled.initialState
            for step in 0..<steps {
                if nudge && step == 20 { state.q[0] += 0.01 }
                let poses = solver.bodyPoseStream(
                    state,
                    sceneBodyOfFPGSBody:
                        compiled.bodyMap.sceneBodyOfFPGSBody)
                let contacts = try producer.detect(
                    poses: poses,
                    capacity: capacity.maxContactPairsPerWorld * 8)
                try solver.step(&state, contacts: contacts, dt: dt)
            }
            return state.q[0]
        }

        func runMetal(horizontalGravity: Float, nudge: Bool = false) throws
            -> Float {
            let (scene, compiled, capacity) = try setup(
                horizontalGravity: horizontalGravity)
            var options = FPGSOptions()
            options.iterations = 1
            options.velocityIterations = 0
            let solver = try FPGSMetalSolver(
                model: compiled.model, options: options,
                capacity: capacity, device: device)
            let poseReader = FPGSCPUSolver(
                model: compiled.model, capacity: capacity)
            let producer = try RigidContactCPUProducer(scene: scene)
            var state = compiled.initialState
            solver.upload(state)
            for step in 0..<steps {
                if nudge && step == 20 {
                    state.q[0] += 0.01
                    solver.upload(state)
                }
                let poses = poseReader.bodyPoseStream(
                    state,
                    sceneBodyOfFPGSBody:
                        compiled.bodyMap.sceneBodyOfFPGSBody)
                let contacts = try producer.detect(
                    poses: poses,
                    capacity: capacity.maxContactPairsPerWorld * 8)
                try solver.run(steps: 1, dt: dt, contacts: contacts)
                solver.download(into: &state)
            }
            return state.q[0]
        }

        // 3 m/s² lies above the dynamic cone (0.1g) but inside the static
        // cone (0.8g). 12 m/s² exceeds both and must release to sliding.
        let cpuStick = try runCPU(horizontalGravity: 3)
        let metalStick = try runMetal(horizontalGravity: 3)
        let cpuSlide = try runCPU(horizontalGravity: 12)
        let metalSlide = try runMetal(horizontalGravity: 12)
        let cpuRecovered = try runCPU(horizontalGravity: 0, nudge: true)
        let metalRecovered = try runMetal(horizontalGravity: 0, nudge: true)

        XCTAssertEqual(cpuStick, 0, accuracy: 0.005)
        XCTAssertEqual(metalStick, 0, accuracy: 0.005)
        XCTAssertGreaterThan(cpuSlide, 0.2)
        XCTAssertGreaterThan(metalSlide, 0.2)
        XCTAssertEqual(metalStick, cpuStick, accuracy: 0.002)
        XCTAssertEqual(metalSlide, cpuSlide, accuracy: 0.03)
        XCTAssertEqual(cpuRecovered, 0, accuracy: 0.002)
        XCTAssertEqual(metalRecovered, 0, accuracy: 0.002)
      }
    }

    func testTorusUsesExternalContactsAndCorrectInertiaOnBothSolvers() throws {
        let major: Float = 0.45
        let minor: Float = 0.15
        let density: Float = 1.2
        var scene = PhysicsScene(name: "fpgs-torus")
        _ = scene.addBody(size: F3(20, 20, 2), density: 0, friction: 0.6,
                          position: F3(0, 0, -1))
        _ = scene.addTorus(major: major, minor: minor, density: density,
                           friction: 0.5, position: F3(0, 0, minor))
        XCTAssertTrue(FPGSSceneCompiler.supports(scene))
        XCTAssertTrue(FPGSSceneCompiler.supports(
            Demos.chainmail(rings: 3, drops: 0)))

        let compiled = try FPGSSceneCompiler.compile(from: scene)
        let mass = 2 * Float.pi * Float.pi * major * minor * minor * density
        let diameter = mass * (major * major / 2 + 5 * minor * minor / 8)
        let axis = mass * (major * major + 3 * minor * minor / 4)
        XCTAssertEqual(compiled.model.bodyMass[0], mass, accuracy: 1e-6)
        XCTAssertEqual(compiled.model.bodyInertia[0].x, diameter, accuracy: 1e-6)
        XCTAssertEqual(compiled.model.bodyInertia[0].y, diameter, accuracy: 1e-6)
        XCTAssertEqual(compiled.model.bodyInertia[0].z, axis, accuracy: 1e-6)
        XCTAssertEqual(compiled.model.bodyShape[0], .none,
            "torus collision belongs to the external contact producer")

        let cpu = FPGSCPUSolver(model: compiled.model)
        let producer = try RigidContactCPUProducer(scene: scene)
        let poses = cpu.bodyPoseStream(
            compiled.initialState,
            sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
        let contacts = try producer.detect(poses: poses, capacity: 32)
        XCTAssertGreaterThanOrEqual(contacts.count, 2)

        var cpuState = compiled.initialState
        try cpu.step(&cpuState, contacts: contacts, dt: 0.005)
        XCTAssertTrue(cpuState.q.allSatisfy(\.isFinite))

        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let metal = try FPGSMetalSolver(model: compiled.model, device: device)
        var metalState = compiled.initialState
        metal.upload(metalState)
        try metal.run(steps: 1, dt: 0.005, contacts: contacts)
        metal.download(into: &metalState)
        for i in cpuState.q.indices {
            XCTAssertEqual(cpuState.q[i], metalState.q[i],
                           accuracy: 2e-5, "q[\(i)]")
        }
        for i in cpuState.qd.indices {
            XCTAssertEqual(cpuState.qd[i], metalState.qd[i],
                           accuracy: 2e-5, "qd[\(i)]")
        }
    }

    func testChainmailStartsOnFPGSCPUAndMetal() throws {
        let scene = try XCTUnwrap(Demos.make("chainmail", scale: 1))
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, budget: .metal)
        let capacity = FPGSCapacity(
            maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        let cpu = FPGSCPUSolver(model: compiled.model, capacity: capacity)
        let producer = try RigidContactCPUProducer(scene: scene)
        let poses = cpu.bodyPoseStream(
            compiled.initialState,
            sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
        let contacts = try producer.detect(
            poses: poses,
            capacity: capacity.maxContactPairsPerWorld * 8)
        XCTAssertGreaterThan(contacts.count, 0)

        var cpuState = compiled.initialState
        try cpu.step(&cpuState, contacts: contacts, dt: scene.settings.dt)
        XCTAssertTrue(cpuState.q.allSatisfy(\.isFinite))
        XCTAssertTrue(cpuState.qd.allSatisfy(\.isFinite))

        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let metal = try FPGSMetalSolver(
            model: compiled.model, capacity: capacity, device: device)
        var metalState = compiled.initialState
        metal.upload(metalState)
        try metal.run(steps: 1, dt: scene.settings.dt, contacts: contacts)
        metal.download(into: &metalState)
        XCTAssertTrue(metalState.q.allSatisfy(\.isFinite))
        XCTAssertTrue(metalState.qd.allSatisfy(\.isFinite))
    }

    func testDeviceContactStreamMatchesCPUStreamWithoutBulkCopy() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        var scene = PhysicsScene(name: "device-contact")
        _ = scene.addBody(size: F3(20, 20, 2), density: 0,
                          friction: 0.8, position: F3(0, 0, -1))
        _ = scene.addBody(size: F3(0.2, 0, 0), density: 500,
                          friction: 0.6, position: F3(0, 0, 0.1),
                          shape: .sphere)
        let compiled = try FPGSSceneCompiler.compile(from: scene)

        let hostProducer = try GPUSolver(scene: scene, device: device)
        let hostContacts = try hostProducer.detectRigidContacts(capacity: 8)
        let hostRecord = hostContacts.records[0]
        let hostBodyA = scene.colliders[Int(hostRecord.shapeA)].body
        let hostBodyB = scene.colliders[Int(hostRecord.shapeB)].body
        let expectedNormalZ: Float = scene.bodies[hostBodyA].isDynamic
            && !scene.bodies[hostBodyB].isDynamic ? -1 : 1
        XCTAssertEqual(hostRecord.normal.z, expectedNormalZ, accuracy: 1e-5,
                       "GPU producer must export shape A→B normals")
        let referenceContacts = try RigidContactCPUProducer(scene: scene)
            .detect(poses: BodyPoseStream(records: [BodyPoseRecord(
                body: 1, position: scene.bodies[1].position,
                rotation: scene.bodies[1].rotation)]), capacity: 8)
        let cpu = FPGSCPUSolver(model: compiled.model)
        var cpuState = compiled.initialState
        try cpu.step(&cpuState, contacts: referenceContacts, dt: 0.005)

        let deviceProducer = try GPUSolver(scene: scene, device: device)
        let source = try deviceProducer.detectRigidContactsMetal()
        let metal = try FPGSMetalSolver(model: compiled.model, device: device)
        var metalState = compiled.initialState
        metal.upload(metalState)
        try metal.run(
            steps: 1, dt: 0.005,
            metalContacts: FPGSMetalContactStream(
                records: source.records,
                materials: source.materials,
                pairContactCounts: source.pairContactCounts,
                pairShapes: source.pairShapes,
                pairFeatures: source.pairFeatures, pairWorlds: source.pairWorlds,
                pairCount: source.pairCount,
                candidatePairCount: source.candidatePairCount,
                pairCapacity: source.pairCapacity))
        metal.download(into: &metalState)

        for i in cpuState.q.indices {
            XCTAssertEqual(cpuState.q[i], metalState.q[i], accuracy: 2e-5,
                           "device stream q[\(i)]")
        }
        for i in cpuState.qd.indices {
            XCTAssertEqual(cpuState.qd[i], metalState.qd[i], accuracy: 2e-5,
                           "device stream qd[\(i)]")
        }
    }

    func testCompoundOffsetCollidersUseExternalCPUContactProducer() throws {
        var scene = PhysicsScene(name: "compound-dynamic")
        _ = scene.addBody(size: F3(10, 10, 0.2), density: 0,
                          friction: 0.5, position: F3(0, 0, -0.1))
        let body = scene.addBody(
            size: F3(repeating: 0.2), density: 1, friction: 0.5,
            position: F3(0, 0, 0.1), collisionEnabled: false)
        _ = scene.addCollider(body: body, size: F3(repeating: 0.2))
        _ = scene.addCollider(body: body, size: F3(repeating: 0.1),
                              localPosition: F3(0.2, 0, -0.05))

        let report = FPGSSceneCompiler.supportReport(for: scene)
        XCTAssertTrue(report.supported)
        let compiled = try FPGSSceneCompiler.compile(from: scene)
        let solver = FPGSCPUSolver(model: compiled.model)
        let poses = solver.bodyPoseStream(
            compiled.initialState,
            sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
        let producer = try RigidContactCPUProducer(scene: scene)
        let contacts = try producer.detect(poses: poses, capacity: 32)
        XCTAssertGreaterThanOrEqual(contacts.count, 2)
        XCTAssertEqual(contacts.records.count, contacts.count,
                       "CPU streams should allocate only emitted contacts")
        XCTAssertEqual(Set(contacts.records.prefix(contacts.count).map(\.shapeA)),
                       Set([Int32(0)]))
        XCTAssertEqual(Set(contacts.records.prefix(contacts.count).map(\.shapeB)),
                       Set([Int32(1), Int32(2)]))

        let clipped = try producer.detect(poses: poses, capacity: 1)
        XCTAssertEqual(clipped.count, 1)
        XCTAssertEqual(clipped.records.count, 1)
        XCTAssertGreaterThan(clipped.candidateCount, clipped.count)

        var state = compiled.initialState
        try solver.step(&state, contacts: contacts, dt: 0.005)
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
    }
}

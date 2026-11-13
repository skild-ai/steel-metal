import XCTest
import simd
import SteelCore
import GPUSimDemos
import PhysicsAVBD
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSReleaseReadinessTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSReleaseReadinessTests {
    func testGiantPyramidUsesColoredMetalWithProductionContacts() throws {
        try skipUnlessHeavy()
        let scene = try XCTUnwrap(Demos.make("pyramid", scale: 8))
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, gravity: F3(0, 0, scene.settings.gravity), budget: .metal)
        XCTAssertEqual(compiled.model.dofCount, 12_480)
        let capacity = FPGSCapacity(maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        var options = FPGSOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let gpu = try FPGSMetalSolver(
            model: compiled.model, options: options, capacity: capacity,
            solveMode: .colored, contactStorage: .externalOnly)
        XCTAssertFalse(gpu.supportsSerialSolve)
        let poses = FPGSCPUSolver(model: compiled.model, options: options,
                                 capacity: capacity, contactStorage: .externalOnly)
        let collision = try GPUSolver(scene: scene, maxPairsPerBody: 48)
        var state = compiled.initialState
        gpu.upload(state)
        var peakRows = 0
        for _ in 0..<120 {
            collision.setDrivenBodyStates(poses.bodyPoseStream(
                state, sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody).records)
            try collision.synchronize()
            let contacts = try collision.detectRigidContactsMetal()
            try gpu.run(steps: 1, dt: 1.0 / 240.0,
                        metalContacts: FPGSMetalContactStream(
                            records: contacts.records, materials: contacts.materials,
                            pairContactCounts: contacts.pairContactCounts,
                            pairShapes: contacts.pairShapes, pairFeatures: contacts.pairFeatures, pairWorlds: contacts.pairWorlds,
                            pairCount: contacts.pairCount,
                            candidatePairCount: contacts.candidatePairCount,
                            pairCapacity: contacts.pairCapacity))
            gpu.download(into: &state)
            peakRows = max(peakRows, gpu.rowCapacityUsage[0].emitted)
            XCTAssertTrue(state.q.allSatisfy(\.isFinite))
            XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
            XCTAssertFalse(gpu.rowCapacityUsage[0].overflowed)
        }
        XCTAssertGreaterThan(peakRows, 0)
        XCTAssertLessThan(state.qd.map(abs).max() ?? 0, 100)
        XCTAssertGreaterThan(poses.worldPoses(state).map { $0.position.z }.min() ?? 0, -0.2)
        print("Giant pyramid: 12,480 DOFs, colored Metal, 120 production steps, peak rows \(peakRows)")
    }

    func testLoadedServosRespectEffortAndSettleByLoad() throws {
        let scene = Demos.actuatorLoad()
        let compiled = try FPGSSceneCompiler.compile(from: scene)
        let cpu = FPGSCPUSolver(model: compiled.model)
        var state = compiled.initialState
        let dt: Float = 1.0 / 240
        for _ in 0..<1200 { try cpu.stepChecked(&state, dt: dt) }
        XCTAssertLessThan(state.q[0], 0.12)
        XCTAssertGreaterThan(state.q[1], state.q[0] + 0.2)
        XCTAssertGreaterThan(state.q[2], state.q[1] + 0.1)
        let snapshot = cpu.debugSnapshot(state: state)
        let efforts = zip(snapshot.rowTypes, snapshot.positionImpulses)
            .filter { $0.0 == 8 }.map { abs($0.1 / dt) }
        XCTAssertEqual(efforts.count, 3)
        for (effort, limit) in zip(efforts, [Float(5), 40, 100]) {
            XCTAssertLessThanOrEqual(effort, limit + 1e-4)
        }
        for mode in FPGSGPUSolveMode.allCases {
            let gpu = try FPGSMetalSolver(model: compiled.model, solveMode: mode)
            gpu.upload(compiled.initialState)
            try gpu.run(steps: 1200, dt: dt)
            var gpuState = compiled.initialState
            gpu.download(into: &gpuState)
            for dof in state.qd.indices {
                XCTAssertEqual(gpuState.q[dof], state.q[dof], accuracy: 1e-3)
            }
        }
    }

    func testExternalOnlyStorageIsBoundedAndMatchesCompatibleContacts() throws {
        var scene = PhysicsScene(name: "external-capacity")
        Demos.addGround(&scene)
        for index in 0..<128 {
            _ = scene.addBody(size: F3(repeating: 0.2), density: 1000,
                friction: 0.5, position: F3(Float(index) * 0.4, 0, 0.1))
        }
        let compiled = try FPGSSceneCompiler.compile(from: scene, worlds: 4)
        let capacity = FPGSCapacity(maxRowsPerWorld: 64,
                                    maxContactPairsPerWorld: 16)
        let cpu = FPGSCPUSolver(model: compiled.model, capacity: capacity,
                                contactStorage: .externalOnly)
        let metal = try FPGSMetalSolver(model: compiled.model, capacity: capacity,
                                        contactStorage: .externalOnly)
        XCTAssertTrue(cpu.pairBodyA.isEmpty)
        XCTAssertEqual(cpu.contactPairWarmCapacity, 64)
        XCTAssertEqual(metal.pairCount, 0)
        XCTAssertEqual(metal.warmPairCapacity, 64)
        XCTAssertEqual(metal.bStaged.length, 64 * 8 * 64)
        XCTAssertThrowsError(try metal.run(steps: 1, dt: 0.004))

        let small = try FPGSSceneCompiler.compile(
            from: FPGSSceneCompilerTests.demoScene())
        let fixture = FPGSCPUSolver(model: small.model)
        let production = FPGSCPUSolver(model: small.model,
                                       contactStorage: .externalOnly)
        let gpu = try FPGSMetalSolver(model: small.model,
                                       contactStorage: .externalOnly)
        var expected = small.initialState
        var actual = expected
        gpu.upload(actual)
        for _ in 0..<20 {
            let contacts = fixture.rigidContacts(for: expected, dt: 0.004)
            try fixture.step(&expected, contacts: contacts, dt: 0.004)
            try production.step(&actual, contacts: contacts, dt: 0.004)
            XCTAssertEqual(actual.q, expected.q)
            XCTAssertEqual(actual.qd, expected.qd)
            try gpu.run(steps: 1, dt: 0.004, contacts: contacts)
        }
        gpu.download(into: &actual)
        for dof in actual.qd.indices {
            XCTAssertEqual(actual.qd[dof], expected.qd[dof], accuracy: 5e-3)
        }
    }

    func testSpinFlightPreservesAuthoredSpinAndBallisticMotion() throws {
        let scene = Demos.spinFlight()
        let compiled = try FPGSSceneCompiler.compile(from: scene, worlds: 2)
        let cpu = FPGSCPUSolver(model: compiled.model)
        var state = compiled.initialState
        for world in 0..<2 {
            for lane in 0..<3 {
                XCTAssertEqual(state.qd[world * 18 + lane * 6 + 4],
                               Float(lane) * 50)
            }
        }
        for _ in 0..<120 { cpu.step(&state, dt: 1.0 / 240) }
        let poses = cpu.worldPoses(state)
        for body in 0..<6 {
            XCTAssertEqual(poses[body].position.x, 0, accuracy: 1e-3)
            XCTAssertEqual(poses[body].position.z, poses[0].position.z,
                           accuracy: 1e-3)
        }
        let avbd = try GPUSolver(scene: scene)
        XCTAssertEqual(avbd.bodyAngularVelocity(3), F3(0, 100, 0))
    }
}

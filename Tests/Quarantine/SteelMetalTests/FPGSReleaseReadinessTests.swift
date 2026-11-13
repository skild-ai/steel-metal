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

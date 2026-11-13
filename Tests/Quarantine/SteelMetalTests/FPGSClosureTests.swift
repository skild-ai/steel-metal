import XCTest
import Metal
import simd
import SteelCore
import PhysicsAVBD
import GPUSimDemos
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSClosureTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSClosureTests {
    func testFractureDemoCompilesFiniteJointsAsClosures() throws {
        let scene = Demos.fractureWall(width: 3, height: 2)
        let finiteJoints = scene.joints.filter {
            FPGSSceneCompiler.isConstraining($0) && $0.fracture.isFinite
        }.count
        XCTAssertGreaterThan(finiteJoints, 0)
        let compiled = try FPGSSceneCompiler.compile(from: scene)
        XCTAssertTrue(compiled.support.supported)
        XCTAssertEqual(compiled.model.closureFracture.filter(\.isFinite).count,
                       finiteJoints)
    }

    func testFractureWallImpactBreaksClosuresOnCPUAndMetal() throws {
        let scene = Demos.fractureWall(width: 3, height: 2)
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, gravity: F3(0, 0, scene.settings.gravity),
            budget: .metal)
        let capacity = FPGSCapacity(
            maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        let producer = try RigidContactCPUProducer(scene: scene)
        var options = FPGSOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let dt: Float = 1.0 / 240.0

        func contacts(_ state: FPGSState, reader: FPGSCPUSolver) throws
            -> RigidContactStream {
            let poses = reader.bodyPoseStream(
                state,
                sceneBodyOfFPGSBody:
                    compiled.bodyMap.sceneBodyOfFPGSBody)
            return try producer.detect(
                poses: poses,
                capacity: capacity.maxContactPairsPerWorld * 8)
        }

        let cpu = FPGSCPUSolver(
            model: compiled.model, options: options, capacity: capacity)
        var cpuState = compiled.initialState
        for _ in 0..<240 {
            try cpu.step(&cpuState,
                         contacts: contacts(cpuState, reader: cpu), dt: dt)
        }
        XCTAssertTrue(cpuState.qd.allSatisfy(\.isFinite))
        XCTAssertGreaterThan(cpu.brokenClosureCount, 0,
                             "the projectile did not fracture the CPU wall")

        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let reader = FPGSCPUSolver(
            model: compiled.model, options: options, capacity: capacity)
        for mode in FPGSGPUSolveMode.allCases {
            let metal = try FPGSMetalSolver(
                model: compiled.model, options: options, capacity: capacity,
                solveMode: mode)
            var metalState = compiled.initialState
            metal.upload(metalState)
            for _ in 0..<240 {
                try metal.run(steps: 1, dt: dt,
                              contacts: contacts(metalState, reader: reader))
                metal.download(into: &metalState)
            }
            XCTAssertTrue(metalState.qd.allSatisfy(\.isFinite), mode.rawValue)
            XCTAssertGreaterThan(
                metal.brokenClosureCount, 0,
                "the projectile did not fracture the Metal wall (\(mode))")
        }
    }
}

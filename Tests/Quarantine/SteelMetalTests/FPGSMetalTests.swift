import XCTest
import Metal
import simd
import SteelCore
import PhysicsAVBD
import GPUSimDemos
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSMetalTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSMetalTests {
    func testColoredLargePyramidSolveThroughput() throws {
        try skipUnlessPerformanceReady()
        let scene = Demos.pyramid(base: 32) // App's Large preset.
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, worlds: 1,
            gravity: F3(0, 0, scene.settings.gravity), budget: .metal)
        let capacity = FPGSCapacity(
            maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        var options = FPGSOptions()
        options.iterations = 2
        options.velocityIterations = 1

        func measure(_ mode: FPGSGPUSolveMode)
            throws -> (seconds: Double, gpu: Double, colors: Int, rows: Int) {
            let solver = try FPGSMetalSolver(
                model: compiled.model, options: options, capacity: capacity,
                solveMode: mode)
            let poses = FPGSCPUSolver(
                model: compiled.model, options: options, capacity: capacity)
            let collision = try GPUSolver(scene: scene, maxPairsPerBody: 48)
            var state = compiled.initialState
            solver.upload(state)
            var elapsed = 0.0
            var gpuElapsed = 0.0
            for step in 0..<181 {
                collision.setBodyStates(poses.bodyPoseStream(
                    state,
                    sceneBodyOfFPGSBody:
                        compiled.bodyMap.sceneBodyOfFPGSBody))
                try collision.synchronize()
                let contacts = try collision.detectRigidContactsMetal()
                let stream = FPGSMetalContactStream(
                    records: contacts.records,
                    materials: contacts.materials,
                    pairContactCounts: contacts.pairContactCounts,
                    pairShapes: contacts.pairShapes,
                    pairFeatures: contacts.pairFeatures, pairWorlds: contacts.pairWorlds,
                    pairCount: contacts.pairCount,
                    candidatePairCount: contacts.candidatePairCount,
                    pairCapacity: contacts.pairCapacity)
                if step == 180 {
                    let timing = try solver.runProfiled(
                        dt: 1.0 / 240.0, metalContacts: stream)
                    print(String(format:
                        "%@ stages ms: dynamics %.3f, contacts %.3f, rows %.3f, response %.3f, warm %.3f, position %.3f, store %.3f, velocity %.3f, integrate %.3f, total %.3f",
                        String(describing: mode),
                        timing.fusedDynamicsMassFactor * 1000,
                        timing.contactProduction * 1000,
                        timing.contactRowAssembly * 1000,
                        timing.responseSolve * 1000,
                        timing.warmStart * 1000,
                        timing.positionPGS * 1000,
                        timing.warmPersistence * 1000,
                        timing.velocityPGS * 1000,
                        timing.integration * 1000,
                        timing.total * 1000))
                    solver.download(into: &state)
                    continue
                }
                let start = Date()
                try solver.run(
                    steps: 1, dt: 1.0 / 240.0,
                    metalContacts: stream)
                solver.download(into: &state)
                if step >= 120 {
                    elapsed += Date().timeIntervalSince(start)
                    gpuElapsed += solver.lastGPUTime
                }
            }
            let meta = solver.bColorMeta.contents()
                .assumingMemoryBound(to: Int32.self)
            let rows = solver.bRowCount.contents()
                .assumingMemoryBound(to: Int32.self)
            return (elapsed, gpuElapsed, Int(meta[0]), Int(rows[0]))
        }

        let serial = try measure(.serial)
        let colored = try measure(.colored)

        // AVBD is the production scheduling oracle for one large world. Give
        // it the same 1/240 s step and three visible solver iterations as
        // FPGS's 2 position + 1 velocity passes, including its collision work.
        var avbdScene = scene
        avbdScene.settings.dt = 1.0 / 240.0
        avbdScene.settings.iterations = 3
        let avbd = try GPUSolver(scene: avbdScene, maxPairsPerBody: 48)
        for _ in 0..<120 { try avbd.submitStep() }
        try avbd.synchronize()
        let avbdStart = Date()
        for _ in 0..<60 { try avbd.submitStep() }
        try avbd.synchronize()
        let avbdSeconds = Date().timeIntervalSince(avbdStart)
        let avbdLatencySolver = try GPUSolver(
            scene: avbdScene, maxPairsPerBody: 48)
        for _ in 0..<120 {
            try avbdLatencySolver.submitStep()
            try avbdLatencySolver.synchronize()
        }
        let avbdLatencyStart = Date()
        for _ in 0..<60 {
            try avbdLatencySolver.submitStep()
            try avbdLatencySolver.synchronize()
        }
        let avbdLatencySeconds = Date().timeIntervalSince(avbdLatencyStart)
        print(String(format:
            "Large pyramid: FPGS serial %.2f ms, colored %.2f ms (GPU %.2f), AVBD throughput %.2f ms, latency %.2f ms; colored %.2fx serial, %.2fx AVBD latency; %d colors, %d rows",
            serial.seconds * 1000 / 60, colored.seconds * 1000 / 60,
            colored.gpu * 1000 / 60,
            avbdSeconds * 1000 / 60,
            avbdLatencySeconds * 1000 / 60,
            serial.seconds / colored.seconds,
            colored.seconds / avbdLatencySeconds,
            colored.colors, colored.rows))
        XCTAssertGreaterThan(colored.colors, 1)
        XCTAssertLessThanOrEqual(colored.seconds, serial.seconds * 1.05)
        XCTAssertLessThan(
            colored.seconds, avbdLatencySeconds * 4,
            "colored FPGS fell out of AVBD's synchronized latency class")
    }
}

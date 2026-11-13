import XCTest
import simd
import SteelCore
import PhysicsAVBD
import GPUSimDemos
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSJengaJitter.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSJengaJitter {
    /// Mirrors the app's FPGS CPU path: rebuild the backend-neutral contact
    /// stream at every substep, then feed it to the impulse solver.
    func testProductionJengaBudgetSurface() throws {
        try skipUnlessHeavy()
        let scene = try XCTUnwrap(Demos.make("jenga", scale: 1, params: [:]))
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, worlds: 1,
            gravity: F3(0, 0, scene.settings.gravity), budget: .cpu)
        let capacity = FPGSCapacity(
            maxRowsPerWorld: compiled.recommendedRowsPerWorld)

        func measure(substeps: Int, iterations: Int,
                     authoredFrames: Int = 600) throws
            -> (topZ: Float, drift: Float) {
            var options = FPGSOptions()
            options.iterations = iterations
            options.velocityIterations = 1
            let solver = FPGSCPUSolver(
                model: compiled.model, options: options, capacity: capacity)
            let producer = try RigidContactCPUProducer(scene: scene)
            var state = compiled.initialState
            var peakContacts = 0
            var peakSpeed: Float = 0
            var lastContactFeatures: [UInt64: Set<Int32>] = [:]
            var changedPairFrames = 0
            let dt = Float(scene.settings.dt) / Float(substeps)

            for _ in 0..<authoredFrames {
                for _ in 0..<substeps {
                    let poses = solver.bodyPoseStream(
                        state,
                        sceneBodyOfFPGSBody:
                            compiled.bodyMap.sceneBodyOfFPGSBody)
                    let stream = try producer.detect(
                        poses: poses,
                        capacity: capacity.maxContactPairsPerWorld * 8)
                    peakContacts = max(peakContacts, stream.count)
                    var current: [UInt64: Set<Int32>] = [:]
                    for record in stream.records.prefix(stream.count) {
                        let key = UInt64(UInt32(bitPattern: record.shapeA)) << 32
                            | UInt64(UInt32(bitPattern: record.shapeB))
                        current[key, default: []].insert(record.feature)
                    }
                    changedPairFrames += current.reduce(into: 0) { count, pair in
                        if let previous = lastContactFeatures[pair.key],
                           previous != pair.value { count += 1 }
                    }
                    lastContactFeatures = current
                    try solver.step(&state, contacts: stream, dt: dt)
                    for velocity in solver.bodyV {
                        peakSpeed = max(
                            peakSpeed,
                            simd_length(velocity.lin)
                                + 0.5 * simd_length(velocity.ang))
                    }
                }
            }

            let poses = solver.bodyPoseStream(
                state,
                sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
            var topZ: Float = 0
            var maxHorizontalDrift: Float = 0
            for pose in poses.records {
                topZ = max(topZ, pose.position.z)
                let authored = scene.bodies[pose.body].position
                maxHorizontalDrift = max(
                    maxHorizontalDrift,
                    simd_length(SIMD2<Float>(
                        pose.position.x - authored.x,
                        pose.position.y - authored.y)))
            }
            print(String(format:
                "production jenga %dx%d: topZ=%.3f drift=%.3f peakSpeed=%.3f contacts=%d changedPairFrames=%d",
                substeps, iterations, topZ, maxHorizontalDrift, peakSpeed,
                peakContacts, changedPairFrames))
            XCTAssertTrue(state.q.allSatisfy(\.isFinite))
            XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
            return (topZ, maxHorizontalDrift)
        }

        for (substeps, iterations) in [(1, 16), (2, 16), (4, 10)] {
            let result = try measure(
                substeps: substeps, iterations: iterations)
            XCTAssertGreaterThan(
                result.topZ, 9.5,
                "jenga collapsed at \(substeps)x\(iterations)")
            XCTAssertLessThan(
                result.drift, 0.15,
                "jenga blocks walked at \(substeps)x\(iterations)")
        }
    }
}

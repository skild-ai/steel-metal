import XCTest
import simd
import SteelCore
import SteelDemos
@testable import SteelMetal
import SteelCollision

/// Jenga stability across solver budgets — the acceptance harness for the
/// contact-stability arc (see STEEL_PATCH_WRENCH_HANDOFF.md). The production
/// contact-stream case gates tower integrity; the older beta=0 experiment
/// remains a measurement of static-indeterminacy flutter.
final class SteelJengaJitter: XCTestCase {
    func testJengaJitterSource() throws {
        try skipUnlessHeavy()
        guard let scene = Demos.make("jenga", scale: 1, params: [:]) else { return }
        let model = try SteelSceneCompiler.model(
            from: scene, worlds: 1, gravity: F3(0, 0, scene.settings.gravity),
            budget: .cpu)

        func measure(
            iters: Int, vel: Int, dt: Float, steps: Int,
            betaOffAfterSettle: Bool = false
        ) throws -> (Float, Float) {
            var o = SteelOptions()
            let capacity = SteelCapacity(
                maxRowsPerWorld: max(64, model.bodyCount * 60))
            o.iterations = iters
            o.velocityIterations = vel
            let cpu = SteelCPUSolver(
                model: model, options: o,
                capacity: capacity)
            var st = SteelState(model: model)
            for _ in 0..<steps { cpu.step(&st, dt: dt) }  // settle
            if betaOffAfterSettle { cpu.options.beta = 0 }
            // Measure jitter over one second: max and mean body point speed.
            var peak: Float = 0
            var mean: Float = 0
            let window = Int(1.0 / dt)
            for _ in 0..<window {
                cpu.step(&st, dt: dt)
                var frame: Float = 0
                for b in 0..<model.bodyCount {
                    let v = cpu.bodyV[b]
                    frame = max(frame, simd_length(v.lin) + simd_length(v.ang) * 0.5)
                }
                peak = max(peak, frame)
                mean += frame
            }
            let poses = cpu.worldPoses(st)
            var maxR: Float = 0
            var topZ: Float = 0
            for p in poses {
                maxR = max(maxR, simd_length(F3(p.position.x, p.position.y, 0)))
                topZ = max(topZ, p.position.z)
            }
            print(
                String(
                    format: "    end: maxHorizR=%.2f m  topZ=%.2f m (authored top ~10.5)",
                    maxR, topZ))
            return (peak * 1000, mean / Float(window) * 1000)
        }

        let cases: [(String, Int, Int, Float, Bool)] = [
            ("8 it, 0 vel, 1/60      ", 8, 0, 1.0 / 60, false),
            ("8 it, 4 vel, 1/60      ", 8, 4, 1.0 / 60, false),
            ("8 it, 16 vel, 1/60     ", 8, 16, 1.0 / 60, false),
            ("16 it, 4 vel, 1/60     ", 16, 4, 1.0 / 60, false),
            ("8 it, 0 vel, 1/240     ", 8, 0, 1.0 / 240, false),
            ("8 it, 0 vel, 1/60, b=0 ", 8, 0, 1.0 / 60, true),
        ]
        for (label, it, vel, dt, betaOff) in cases {
            let steps = dt < 1.0 / 100 ? 1200 : 300
            let (peak, mean) = try measure(
                iters: it, vel: vel, dt: dt,
                steps: steps,
                betaOffAfterSettle: betaOff)
            print(
                String(
                    format: "%@ peak=%8.2f mm/s  mean=%8.2f mm/s",
                    label, peak, mean))
        }
    }

    /// Mirrors the app's Steel CPU path: rebuild the backend-neutral contact
    /// stream at every substep, then feed it to the impulse solver.
    func testProductionJengaBudgetSurface() throws {
        try skipUnlessHeavy()
        let scene = try XCTUnwrap(Demos.make("jenga", scale: 1, params: [:]))
        let compiled = try SteelSceneCompiler.compile(
            from: scene, worlds: 1,
            gravity: F3(0, 0, scene.settings.gravity), budget: .cpu)
        let capacity = SteelCapacity(
            maxRowsPerWorld: compiled.recommendedRowsPerWorld)

        func measure(
            substeps: Int, iterations: Int,
            authoredFrames: Int = 600
        ) throws
            -> (topZ: Float, drift: Float)
        {
            var options = SteelOptions()
            options.iterations = iterations
            options.velocityIterations = 1
            let solver = SteelCPUSolver(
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
                        sceneBodyOfSteelBody:
                            compiled.bodyMap.sceneBodyOfSteelBody)
                    let stream = try producer.detect(
                        poses: poses,
                        capacity: capacity.maxContactPairsPerWorld * 8)
                    peakContacts = max(peakContacts, stream.count)
                    var current: [UInt64: Set<Int32>] = [:]
                    for record in stream.records.prefix(stream.count) {
                        let key =
                            UInt64(UInt32(bitPattern: record.shapeA)) << 32
                            | UInt64(UInt32(bitPattern: record.shapeB))
                        current[key, default: []].insert(record.feature)
                    }
                    changedPairFrames += current.reduce(into: 0) { count, pair in
                        if let previous = lastContactFeatures[pair.key],
                            previous != pair.value
                        {
                            count += 1
                        }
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
                sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody)
            var topZ: Float = 0
            var maxHorizontalDrift: Float = 0
            for pose in poses.records {
                topZ = max(topZ, pose.position.z)
                let authored = scene.bodies[pose.body].position
                maxHorizontalDrift = max(
                    maxHorizontalDrift,
                    simd_length(
                        SIMD2<Float>(
                            pose.position.x - authored.x,
                            pose.position.y - authored.y)))
            }
            print(
                String(
                    format:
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

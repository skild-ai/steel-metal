import XCTest
import simd
import SteelCore
import SteelDemos
import SteelCollision
@testable import SteelMetal

final class SteelColorChurnTests: XCTestCase {
    func testPyramidCollapsePhaseDiagnostics() throws {
        guard let output = ProcessInfo.processInfo.environment["STEEL_COLOR_CHURN_OUTPUT"] else {
            throw XCTSkip("Set STEEL_COLOR_CHURN_OUTPUT for the collapse trace")
        }
        try skipUnlessPerformanceReady()
        let env = ProcessInfo.processInfo.environment
        let base = Int(env["STEEL_COLOR_CHURN_BASE"] ?? "32") ?? 32
        let steps = Int(env["STEEL_COLOR_CHURN_STEPS"] ?? "1800") ?? 1800
        let scene = Demos.pyramid(base: base)
        let compiled = try SteelSceneCompiler.compile(from: scene,
            gravity: F3(0, 0, scene.settings.gravity), budget: .metal)
        let capacity = SteelCapacity(maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        var options = SteelOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let gpu = try SteelMetalSolver(model: compiled.model, options: options,
            capacity: capacity, solveMode: .colored, contactStorage: .externalOnly)
        gpu.collectContactPreparationTimings = true
        let poses = SteelCPUSolver(model: compiled.model, options: options,
                                 capacity: capacity, contactStorage: .externalOnly)
        let producer = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: 48)
        var state = compiled.initialState
        gpu.upload(state)
        var previous = Set<SteelMetalSolver.ExternalPairKey>()
        var records: [[String: Any]] = []
        var metadataFrames: [[String: Any]] = []
        for step in 0..<steps {
            if step == 240 {
                for b in 0..<compiled.model.bodyCount where initialHeight(b, compiled.initialState) < 0.6 {
                    state.qd[b * 6 + 1] = b.isMultiple(of: 2) ? 4 : -4
                }
                gpu.upload(state)
            }
            let start = Date()
            producer.setDrivenBodyStates(poses.bodyPoseStream(state,
                sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody).records)
            try producer.synchronize()
            let contacts = try producer.detectRigidContactsMetal()
            let produced = Date()
            let stream = SteelMetalContactStream(records: contacts.records,
                materials: contacts.materials, pairContactCounts: contacts.pairContactCounts,
                pairShapes: contacts.pairShapes, pairFeatures: contacts.pairFeatures, pairWorlds: contacts.pairWorlds,
                pairCount: contacts.pairCount, candidatePairCount: contacts.candidatePairCount,
                pairCapacity: contacts.pairCapacity)
            var stages: SteelStageTimings?
            if step.isMultiple(of: 120) {
                stages = try gpu.runProfiled(dt: 1.0 / 240, metalContacts: stream)
            } else {
                try gpu.run(steps: 1, dt: 1.0 / 240, metalContacts: stream)
            }
            let solved = Date()
            gpu.download(into: &state)
            // Compare the complete evolving trajectory between revisions,
            // not only row counts or a low final speed after collapse.
            var stateHash: UInt64 = 14695981039346656037
            for values in [state.q, state.qd] {
                for value in values {
                    stateHash = (stateHash ^ UInt64(value.bitPattern)) &* 1099511628211
                }
            }
            let keys = Set(gpu.externalPairIdentities.keys)
            let counts = gpu.bColorCounts.contents().assumingMemoryBound(to: UInt32.self)
            let histogram = (0..<SteelMetalSolver.colorBucketCount).map { Int(counts[$0]) }
            let speed = state.qd.map(abs).max() ?? 0
            XCTAssertTrue(state.q.allSatisfy(\.isFinite))
            XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
            XCTAssertLessThan(speed, 100)
            var record: [String: Any] = [
                "step": step, "phase": step < 240 ? "initial" : (step < 1200 ? "collapse" : "late"),
                "producerSeconds": produced.timeIntervalSince(start),
                "solverWallSeconds": solved.timeIntervalSince(produced),
                "hostColorSeconds": gpu.externalColoringSeconds,
                "hostPreparationSeconds": gpu.externalPreparationSeconds,
                "scheduledWaves": gpu.externalColoredWaveCount,
                "pairs": keys.count, "newPairs": keys.subtracting(previous).count,
                "retiredPairs": previous.subtracting(keys).count,
                "rows": gpu.rowCapacityUsage[0].emitted,
                "colorHistogram": histogram, "overflowUnits": histogram.last!,
                "maxSpeed": speed, "profiled": stages != nil,
                "stateHash": String(stateHash, radix: 16)]
            if let stages {
                record["gpuStages"] = ["dynamics": stages.fusedDynamicsMassFactor,
                    "contacts": stages.contactProduction, "rows": stages.contactRowAssembly,
                    "responseAndColor": stages.responseSolve, "warm": stages.warmStart,
                    "position": stages.positionPGS, "persistence": stages.warmPersistence,
                    "velocity": stages.velocityPGS, "integration": stages.integration,
                    "total": stages.total]
            }
            records.append(record)
            // Optional immutable input for host-preparation replay. Capture
            // outside the measured region; these runs are not latency samples.
            if env["STEEL_COLOR_CAPTURE_METADATA"] == "1", step % 120 < 4 {
                let counts = contacts.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)
                let shapes = contacts.pairShapes.contents().assumingMemoryBound(to: SIMD2<Int32>.self)
                let features = contacts.pairFeatures.contents().assumingMemoryBound(to: Int32.self)
                var words: [Int32] = []
                for pair in 0..<contacts.pairCount where counts[pair] > 0 {
                    words += [Int32(pair), Int32(counts[pair]), shapes[pair].x, shapes[pair].y]
                    for contact in 0..<Int(counts[pair]) { words.append(features[pair*8+contact]) }
                }
                metadataFrames.append(["step": step, "pairCount": contacts.pairCount, "words": words])
            }
            previous = keys
            if step.isMultiple(of: 240) {
                print("collapse phase step \(step): \(keys.count) pairs, \(histogram.last!) serial-tail units, peak speed \(speed)")
            }
        }
        try JSONSerialization.data(withJSONObject: ["schema": 1, "dt": 1.0 / 240,
            "kickStep": 240, "kickBottomVelocityY": 4, "base": base, "samples": records,
            "metadataFrames": metadataFrames],
            options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: output))
    }

    private func initialHeight(_ body: Int, _ state: SteelState) -> Float {
        state.q[body * 7 + 2]
    }
}

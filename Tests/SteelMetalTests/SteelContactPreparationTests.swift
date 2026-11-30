import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

final class SteelContactPreparationTests: XCTestCase {
    /// Replay recorded production pair metadata, preserving contact churn but
    /// removing collision nondeterminism from a before/after comparison.
    func testReplayCapturedPreparation() throws {
        let env = ProcessInfo.processInfo.environment
        guard let input = env["STEEL_PREPARATION_INPUT"], let output = env["STEEL_PREPARATION_OUTPUT"] else {
            throw XCTSkip("Set STEEL_PREPARATION_INPUT/OUTPUT for matched-input timing")
        }
        try skipUnlessPerformanceReady()
        let capture = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: Data(
                    contentsOf:
                        URL(fileURLWithPath: input))) as? [String: Any])
        let frames = try XCTUnwrap(capture["metadataFrames"] as? [[String: Any]])
        XCTAssertFalse(frames.isEmpty)
        // Pair preparation needs the captured shape indices and body count, without running dynamics.
        let base = try XCTUnwrap(capture["base"] as? Int)
        var scene = PhysicsScene(name: "captured pair layout")
        _ = scene.addBody(size: F3(200, 200, 2), density: 0, friction: 0, position: F3(0, 0, -1))
        for body in 0..<(base * (base + 1) / 2) {
            _ = scene.addBody(size: F3(repeating: 0.95), density: 1, friction: 0, position: F3(Float(body), 0, 1))
        }
        let compiled = try SteelSceneCompiler.compile(
            from: scene,
            gravity: F3(0, 0, scene.settings.gravity), budget: .metal)
        let gpu = try SteelMetalSolver(
            model: compiled.model,
            capacity: SteelCapacity(maxRowsPerWorld: compiled.recommendedRowsPerWorld),
            contactStorage: .externalOnly)
        let device = gpu.device
        func buffer<T>(_ values: [T]) -> MTLBuffer {
            values.withUnsafeBytes {
                device.makeBuffer(
                    bytes: $0.baseAddress!, length: $0.count,
                    options: .storageModeShared)!
            }
        }
        let maxPairs = frames.compactMap { $0["pairCount"] as? Int }.max()!
        let records = device.makeBuffer(length: max(maxPairs * 8 * 64, 16), options: .storageModeShared)!
        let materials = device.makeBuffer(
            length: max(maxPairs * 8 * MemoryLayout<RigidContactMaterial>.stride, 16),
            options: .storageModeShared)!
        // Host preparation does not consume the geometric payload. No physics
        // kernel is run with these placeholder record/material allocations.
        var streams: [SteelMetalContactStream] = []
        for frame in frames {
            let pairCount = try XCTUnwrap(frame["pairCount"] as? Int)
            let words = try XCTUnwrap(frame["words"] as? [Int])
            var counts = [UInt32](repeating: 0, count: max(pairCount, 1))
            var shapes = [SIMD2<Int32>](repeating: SIMD2(-1, -1), count: counts.count)
            var features = [Int32](repeating: 0, count: counts.count * 8)
            var cursor = 0
            while cursor < words.count {
                let pair = words[cursor], count = words[cursor + 1]
                counts[pair] = UInt32(count)
                shapes[pair] = SIMD2(Int32(words[cursor + 2]), Int32(words[cursor + 3]))
                for k in 0..<count { features[pair * 8 + k] = Int32(words[cursor + 4 + k]) }
                cursor += 4 + count
            }
            streams.append(
                SteelMetalContactStream(
                    records: records, materials: materials,
                    pairContactCounts: buffer(counts), pairShapes: buffer(shapes), pairFeatures: buffer(features),
                    pairCount: pairCount, candidatePairCount: pairCount, pairCapacity: maxPairs))
        }
        var samples: [[String: Any]] = []
        for repeatIndex in 0..<7 {
            gpu.upload(compiled.initialState, resetSolverHistory: true)
            for (frame, stream) in streams.enumerated() {
                let start = DispatchTime.now().uptimeNanoseconds
                let active = try gpu.prepareExternalContacts(stream)
                let seconds = Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-9
                var hash: UInt64 = 14695981039346656037
                for (buffer, count) in [
                    (gpu.bExternalPairBodyA, active), (gpu.bExternalPairBodyB, active),
                    (gpu.bExternalPairIdentity, active), (gpu.bExternalSourcePair, active),
                    (gpu.bExternalContactSlot, active * 8), (gpu.bWarmStore, gpu.bWarmStore.length / 4),
                ] {
                    let values = buffer.contents().assumingMemoryBound(to: UInt32.self)
                    for i in 0..<count { hash = (hash ^ UInt64(values[i])) &* 1099511628211 }
                }
                samples.append([
                    "repeat": repeatIndex, "frame": frame, "activePairs": active,
                    "seconds": seconds, "hash": String(hash, radix: 16),
                ])
                // Nonzero previous impulses expose erroneous history clearing
                // and reuse; hashing/seeding happens outside the timed region.
                let warm = gpu.bWarmStore.contents().assumingMemoryBound(to: Float.self)
                for i in 0..<(gpu.bWarmStore.length / 4) { warm[i] = Float(i % 31 + 1) }
            }
        }
        try JSONSerialization.data(
            withJSONObject: ["schema": 1, "samples": samples],
            options: [.prettyPrinted, .sortedKeys]
        ).write(to: URL(fileURLWithPath: output))
    }
}

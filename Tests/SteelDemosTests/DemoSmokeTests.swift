import Foundation
import Metal
import XCTest
import simd
import SteelCore
import SteelMetal
@testable import SteelDemos

/// Every catalogued demo compiles and steps briefly on the CPU oracle and on
/// Metal, without solver errors or non-finite
/// state. Sized to stay fast in a debug build: a couple of frames of two
/// substeps each. `STEEL_DEMO_SMOKE_FRAMES` raises the frame count.
final class DemoSmokeTests: XCTestCase {
    static var frames: Int {
        Int(ProcessInfo.processInfo.environment["STEEL_DEMO_SMOKE_FRAMES"] ?? "") ?? 2
    }

    static func configuration(_ backend: DemoBackend) -> DemoRunConfiguration {
        var config = DemoRunConfiguration()
        config.backend = backend
        config.frames = frames
        config.substeps = 2
        return config
    }

    func testCatalogueIsConsistentWithTheDemoBuilders() {
        let names = DemoCatalog.names
        XCTAssertEqual(Set(names).count, names.count, "duplicate catalogue names")
        XCTAssertFalse(names.isEmpty)
        for entry in DemoCatalog.entries {
            XCTAssertTrue(Demos.all.contains(entry.name), entry.name)
            XCTAssertNotNil(Demos.make(entry.name), entry.name)
            XCTAssertFalse(entry.summary.isEmpty, entry.name)
            XCTAssertFalse(entry.tags.isEmpty, entry.name)
        }
        for (name, _) in DemoCatalog.unavailable {
            XCTAssertNil(DemoCatalog.entry(named: name))
            XCTAssertTrue(Demos.all.contains(name), name)
        }
        // Everything in the ported list is either runnable or explained.
        XCTAssertEqual(Set(Demos.all), Set(names).union(DemoCatalog.unavailable.map(\.name)))
    }

    func testRowGrowthPreservesIndependentContactCapacity() {
        for pairs in [24, 128] {
            let initial = SteelCapacity(maxRowsPerWorld: 64, maxContactPairsPerWorld: pairs)
            let grown = DemoSetup.grown(initial, demanded: 65)
            XCTAssertEqual(grown, SteelCapacity(maxRowsPerWorld: 96, maxContactPairsPerWorld: pairs))
            XCTAssertEqual(
                DemoSetup.grown(grown, demanded: 200),
                SteelCapacity(maxRowsPerWorld: 200, maxContactPairsPerWorld: pairs))
        }
        let coupled = DemoSetup.grown(SteelCapacity(maxRowsPerWorld: 64), demanded: 65)
        XCTAssertEqual(coupled, SteelCapacity(maxRowsPerWorld: 96))
        XCTAssertEqual(DemoSetup.grown(coupled, demanded: 200), SteelCapacity(maxRowsPerWorld: 200))
    }

    func testBackendNamesRoundTrip() {
        XCTAssertEqual(DemoBackend.all, [.cpu, .metal])
        XCTAssertNil(DemoBackend(name: "colored"), "colored is a solve mode, not a backend")
        for backend in DemoBackend.all {
            XCTAssertEqual(DemoBackend(name: backend.description), backend)
        }
        XCTAssertNil(DemoBackend(name: "metal-nonsense"))
    }

    func testUnavailableDemosAreRejectedWithTheirReason() {
        for (name, _) in DemoCatalog.unavailable {
            let scene = Demos.make(name)!
            guard case .requiresExternalContacts = DemoContactSupport.classify(scene) else {
                return XCTFail("\(name) should need external contacts")
            }
            XCTAssertThrowsError(
                try DemoRunner.run(
                    scene: scene, name: name,
                    configuration: Self.configuration(.cpu)))
        }
    }

    func testEveryDemoCompilesForBothTreeBudgets() throws {
        for entry in DemoCatalog.entries {
            let scene = entry.makeScene()
            for budget in [SteelSceneCompiler.TreeBudget.cpu, .metal] {
                let compiled = try SteelSceneCompiler.compile(
                    from: scene, gravity: F3(0, 0, scene.settings.gravity), budget: budget)
                XCTAssertTrue(compiled.support.supported, entry.name)
                XCTAssertGreaterThan(compiled.model.bodyCount, 0, entry.name)
            }
        }
    }

    func testEveryDemoRunsOnTheCPUOracle() throws {
        try runAll(.cpu)
    }

    func testEveryDemoRunsOnMetal() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        try runAll(.metal)
    }

    /// Every demo runs on the colored step, packed from its compiled model, except the ones that
    /// need what the step does not have, which are refused with the reason.
    func testEveryDemoRunsOnTheColoredStep() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let refused = ["gaudifunicular": "articulations"]
        for entry in DemoCatalog.entries {
            var config = Self.configuration(.metal)
            config.mode = .colored
            let result = try DemoRunner.run(entry, configuration: config)
            if let reason = refused[entry.name] {
                XCTAssertTrue("\(result.error ?? "")".contains(reason), "\(entry.name): \(result.error ?? "ran")")
                continue
            }
            XCTAssertNil(result.error, "\(entry.name) on the colored step")
            XCTAssertEqual(result.framesCompleted, Self.frames, entry.name)
            XCTAssertTrue(try XCTUnwrap(result.summary, entry.name).finite, "\(entry.name): non-finite state")
        }
    }

    func runAll(_ backend: DemoBackend) throws {
        for entry in DemoCatalog.entries {
            let result = try DemoRunner.run(entry, configuration: Self.configuration(backend))
            if case .metalModelLimit(let message) = result.failure, backend == .metal {
                // A documented Metal kernel limit, not a solver error.
                print("\(entry.name) on \(backend): \(message)")
                continue
            }
            XCTAssertNil(result.error, "\(entry.name) on \(backend)")
            XCTAssertEqual(result.framesCompleted, Self.frames, "\(entry.name) on \(backend)")
            let summary = try XCTUnwrap(result.summary, entry.name)
            XCTAssertTrue(summary.finite, "\(entry.name) on \(backend): non-finite state")
            XCTAssertGreaterThan(summary.time, 0, "\(entry.name) on \(backend)")
        }
    }

    func testBatchedWorldsStayIndependentAndIdentical() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        var config = Self.configuration(.metal)
        config.worlds = 3
        config.frames = 10
        let entry = try XCTUnwrap(DemoCatalog.entry(named: "stack"))
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-demo-worlds-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        config.recordEvery = 10
        let result = try DemoRunner.run(
            entry, configuration: config,
            recorder: DemoTrajectoryRecorder(directory: directory))
        XCTAssertNil(result.error)
        let poses = try readPoses(directory)
        let perWorld = result.bodiesPerWorld * 7
        let last = Array(poses.suffix(3 * perWorld))
        for world in 1..<3 {
            for i in 0..<perWorld {
                XCTAssertEqual(last[world * perWorld + i], last[i], accuracy: 1e-4)
            }
        }
    }

    func testTrajectoryFileMatchesItsIndex() throws {
        var config = Self.configuration(.cpu)
        config.frames = 6
        config.recordEvery = 2
        let entry = try XCTUnwrap(DemoCatalog.entry(named: "pendulum"))
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-demo-trajectory-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let result = try DemoRunner.run(
            entry, configuration: config,
            recorder: DemoTrajectoryRecorder(directory: directory))
        XCTAssertNil(result.error)
        let index = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: Data(
                    contentsOf:
                        directory.appendingPathComponent(DemoTrajectoryRecorder.indexName))) as? [String: Any])
        XCTAssertEqual(index["format"] as? String, DemoTrajectoryRecorder.format)
        XCTAssertEqual(index["version"] as? Int, DemoTrajectoryRecorder.version)
        XCTAssertEqual(index["frameIndices"] as? [Int], [0, 2, 4, 6])
        let bodies = try XCTUnwrap(index["bodies"] as? [[String: Any]])
        XCTAssertEqual(bodies.count, result.bodiesPerWorld)
        let poses = try readPoses(directory)
        XCTAssertEqual(poses.count, 4 * bodies.count * 7)
        XCTAssertTrue(poses.allSatisfy(\.isFinite))
        // Frame 0 is the authored pose of every dynamic scene body.
        let scene = entry.makeScene()
        for (k, body) in bodies.enumerated() {
            let authored = scene.bodies[try XCTUnwrap(body["sceneBody"] as? Int)].position
            for axis in 0..<3 {
                XCTAssertEqual(poses[k * 7 + axis], authored[axis], accuracy: 1e-4)
            }
            let q = SIMD4(poses[k * 7 + 3], poses[k * 7 + 4], poses[k * 7 + 5], poses[k * 7 + 6])
            XCTAssertEqual(simd_length(q), 1, accuracy: 1e-4)
        }
    }

    func readPoses(_ directory: URL) throws -> [Float] {
        let data = try Data(contentsOf: directory.appendingPathComponent(DemoTrajectoryRecorder.dataName))
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
}

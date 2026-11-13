import XCTest
import Metal
import simd
import SteelCore
import PhysicsAVBD
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSCrossBackendQualificationTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSCrossBackendQualificationTests {
    func testPhysicalQualificationMatrix() throws {
        let env = ProcessInfo.processInfo.environment
        guard let output = env["FPGS_QUALIFICATION_OUTPUT"] else {
            throw XCTSkip("Set FPGS_QUALIFICATION_OUTPUT to run the physical audit")
        }
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal unavailable")
        let rates = (env["FPGS_QUALIFICATION_RATES"] ?? "120,240").split(separator: ",").compactMap { Int($0) }
        let backends = (env["FPGS_QUALIFICATION_BACKENDS"] ?? "serial,colored,avbd").split(separator: ",").map(String.init)
        let variants = (env["FPGS_QUALIFICATION_VARIANTS"] ?? "baseline").split(separator: ",").map(String.init)
        let selected = env["FPGS_QUALIFICATION_CASES"]?.split(separator: ",").map(String.init)
        let iterations = Int(env["FPGS_QUALIFICATION_ITERATIONS"] ?? "12") ?? 12
        guard !rates.isEmpty, rates.allSatisfy({ $0 > 0 }), iterations > 0,
              !backends.isEmpty, backends.allSatisfy({ ["serial", "colored", "avbd"].contains($0) }),
              !variants.isEmpty, variants.allSatisfy({ Self.variants.contains($0) }) else {
            throw NSError(domain: "invalid qualification configuration", code: 1)
        }
        var results: [Result] = []
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        for fixture in Self.fixtures() where selected == nil || selected!.contains(fixture.name) {
            for rate in rates {
                for backend in backends {
                    for variant in variants where backend != "avbd" || variant == "baseline" {
                        let result: Result = autoreleasepool {
                            do {
                                return try run(fixture, backend: backend, variant: variant, rate: rate, iterations: iterations)
                            } catch {
                                return Result(fixture: fixture.name, backend: backend, variant: variant,
                                    rate: rate, iterations: iterations, steps: 0, gates: [], metrics: [:],
                                    failure: String(describing: error), passed: false)
                            }
                        }
                        results.append(result)
                        try encoder.encode(results).write(to: URL(fileURLWithPath: output), options: .atomic)
                        let failures = result.gates.filter { !$0.passed }.map { "\($0.name)=\($0.value)>\($0.limit)" }
                        print("PHYSICS \(fixture.name) \(backend)/\(variant) \(rate)Hz \(result.passed ? "PASS" : "FAIL") \(failures) \(result.failure ?? "")")
                        XCTAssertNil(result.failure, "physical run must complete and produce finite measurements")
                        if env["FPGS_QUALIFICATION_STRICT"] == "1" {
                            XCTAssertTrue(result.passed, "\(fixture.name) \(backend) \(failures)")
                        }
                    }
                }
            }
        }
        XCTAssertFalse(results.isEmpty)
    }

    func run(_ fixture: Fixture, backend: String, variant: String,
                     rate: Int, iterations: Int) throws -> Result {
        var scene = fixture.scene
        let dt = 1 / Float(rate)
        scene.settings.dt = dt
        scene.settings.iterations = iterations
        let steps = Int(round(fixture.duration * Float(rate)))
        let producer = try GPUSolver(scene: scene, maxPairsPerBody: 48)
        var samples = [Sample(time: 0, bodies: fixture.bodies.map { b in
            let p = scene.bodies[b]
            return BodyPoseRecord(body: b, position: p.position, rotation: p.rotation,
                                  linearVelocity: p.velocity, angularVelocity: p.angularVelocity)
        })]
        if backend == "avbd" {
            for step in 1...steps {
                try producer.submitStep()
                try producer.synchronize()
                let poses = zip(fixture.bodies, producer.bodyStates(fixture.bodies)).map { b, p in
                    BodyPoseRecord(body: b, position: p.position, rotation: p.rotation,
                                   linearVelocity: p.linearVelocity, angularVelocity: p.angularVelocity)
                }
                samples.append(Sample(time: Float(step)*dt, bodies: poses))
            }
        } else {
            guard ["serial", "colored"].contains(backend), Self.variants.contains(variant) else {
                throw NSError(domain: "qualification configuration", code: 1)
            }
            let compiled = try FPGSSceneCompiler.compile(from: scene, gravity: F3(0, 0, scene.settings.gravity), budget: .metal)
            var options = FPGSOptions()
            options.angularDamping = 0
            options.iterations = iterations
            options.velocityIterations = 1
            if variant.hasPrefix("hard") { options.contactRegularization = 0 }
            if variant.hasSuffix("relax12") { options.velocityIterations = 12 }
            if variant == "hard-no-relax" { options.velocityIterations = 0 }
            if variant == "points" { options.patchWrenchContacts = false }
            let capacity = FPGSCapacity(maxRowsPerWorld: max(128, compiled.recommendedRowsPerWorld))
            let gpu = try FPGSMetalSolver(model: compiled.model, options: options, capacity: capacity,
                solveMode: backend == "serial" ? .serial : .colored, contactStorage: .externalOnly)

            XCTAssertGreaterThan(compiled.model.bodyCount, compiled.model.worldCount,
                                 "must not select the one-body serial shortcut")
            let reader = FPGSCPUSolver(model: compiled.model, options: options, capacity: capacity, contactStorage: .externalOnly)
            var state = compiled.initialState
            var normalTrace = NormalTrace()
            let normalDirectory = ProcessInfo.processInfo.environment["FPGS_QUALIFICATION_NORMALS"]
            try gpu.uploadChecked(state)
            for step in 1...steps {
                let poses = reader.bodyPoseStream(state, sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
                producer.setDrivenBodyStates(poses.records)
                try producer.synchronize()
                let contacts = try producer.detectRigidContactsMetal()
                try gpu.run(steps: 1, dt: dt, metalContacts: FPGSMetalContactStream(
                    records: contacts.records, materials: contacts.materials,
                    pairContactCounts: contacts.pairContactCounts, pairShapes: contacts.pairShapes,
                    pairFeatures: contacts.pairFeatures, pairWorlds: contacts.pairWorlds, pairCount: contacts.pairCount,
                    candidatePairCount: contacts.candidatePairCount, pairCapacity: contacts.pairCapacity))
                gpu.download(into: &state)
                if normalDirectory != nil { normalTrace.append(gpu, time: Float(step)*dt) }
                let records = reader.bodyPoseStream(state, sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody).records
                let byBody = Dictionary(uniqueKeysWithValues: records.map { ($0.body, $0) })
                samples.append(Sample(time: Float(step)*dt, bodies: fixture.bodies.map { byBody[$0]! }))
            }
            if let directory = normalDirectory {
                let url = URL(fileURLWithPath: directory)
                try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
                try JSONEncoder().encode(normalTrace).write(to: url.appendingPathComponent(
                    "\(fixture.name)-\(backend)-\(variant)-\(rate)-\(iterations).json"), options: .atomic)
            }
        }
        guard samples.allSatisfy({ $0.bodies.allSatisfy { p in
            [p.position, p.linearVelocity, p.angularVelocity, p.rotation.imag].allSatisfy {
                $0.x.isFinite && $0.y.isFinite && $0.z.isFinite
            } && p.rotation.real.isFinite
        } }) else { throw NSError(domain: "nonfinite trajectory", code: 2) }
        if let directory = ProcessInfo.processInfo.environment["FPGS_QUALIFICATION_TRACES"] {
            let url = URL(fileURLWithPath: directory)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            let trace = Trace(rows: samples.flatMap { s in s.bodies.map { p in
                [s.time, Float(p.body), p.position.x, p.position.y, p.position.z,
                 p.rotation.imag.x, p.rotation.imag.y, p.rotation.imag.z, p.rotation.real,
                 p.linearVelocity.x, p.linearVelocity.y, p.linearVelocity.z,
                 p.angularVelocity.x, p.angularVelocity.y, p.angularVelocity.z]
            } })
            try JSONEncoder().encode(trace).write(to: url.appendingPathComponent(
                "\(fixture.name)-\(backend)-\(variant)-\(rate)-\(iterations).json"), options: .atomic)
        }
        let (gates, metrics) = evaluate(fixture, samples)
        return Result(fixture: fixture.name, backend: backend, variant: variant, rate: rate,
                      iterations: iterations, steps: steps, gates: gates, metrics: metrics,
                      failure: nil, passed: gates.allSatisfy(\.passed))
    }
}

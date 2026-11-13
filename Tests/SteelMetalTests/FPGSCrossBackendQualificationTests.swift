import XCTest
import Metal
import simd
import SteelCore
import PhysicsAVBD
@testable import SteelMetal

/// An opt-in physical audit, not a timing benchmark. Failed physical gates
/// remain explicit in the JSON; STRICT=1 makes them XCTest failures as well.
/// Each backend receives the same authored scene and fresh GPU narrowphase.
final class FPGSCrossBackendQualificationTests: XCTestCase {
    static let variants = ["baseline", "hard", "points", "hard-relax12", "hard-no-relax", "relax12"]
    struct Gate: Codable {
        let name: String
        let value: Double
        let limit: Double
        var passed: Bool { value.isFinite && value <= limit }
    }
    struct Result: Codable {
        let fixture: String
        let backend: String
        let variant: String
        let rate: Int
        let iterations: Int
        let steps: Int
        let gates: [Gate]
        let metrics: [String: Double]
        let failure: String?
        let passed: Bool
    }
    struct Fixture {
        let name: String
        var scene: PhysicsScene
        let duration: Float
        let bodies: [Int]
        let kind: String
        var parameter: Float = 0
    }
    struct Sample {
        let time: Float
        let bodies: [BodyPoseRecord]
    }
    struct Trace: Encodable {
        let columns = ["time_s", "body", "x", "y", "z", "qx", "qy", "qz", "qw",
                       "vx", "vy", "vz", "wx", "wy", "wz"]
        let rows: [[Float]]
    }
    /// Non-restituting normal-row convergence diagnostics for support studies.
    struct NormalTrace: Encodable {
        let columns = ["time_s", "row", "history_id", "gap_m", "position_impulse",
            "final_impulse", "position_Jv", "final_Jv", "position_rhs", "velocity_rhs",
            "diagonal", "alpha", "position_projected_residual_m_s", "velocity_projected_residual_m_s",
            "gap_invalidates_history"]
        var rows: [[Float]] = []

        mutating func append(_ gpu: FPGSMetalSolver, time: Float) {
            let s = gpu.debugSnapshot()
            let phi = gpu.bRowPhi.contents().assumingMemoryBound(to: Float.self)
            let lambda = gpu.bRowLambda.contents().assumingMemoryBound(to: Float.self)
            let meta = gpu.bRowBlockMeta.contents().assumingMemoryBound(to: Int32.self)
            let counts = gpu.bRowCount.contents().assumingMemoryBound(to: Int32.self)
            let hasVelocityPass = gpu.options.velocityIterations > 0 || counts[2*gpu.model.worldCount] != 0
            let position = (hasVelocityPass ? gpu.bVSnap : gpu.bVOut)
                .contents().assumingMemoryBound(to: Float.self)
            let final = gpu.bVOut.contents().assumingMemoryBound(to: Float.self)
            let rest = gpu.bRowRest.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<s.rowCount where s.rowTypes[i] == 0 && rest[i] == 0 {
                let jv = (0..<s.dofCount).reduce(Float(0)) { $0+s.jacobian[i*s.dofCount+$1]*position[$1] }
                let fv = (0..<s.dofCount).reduce(Float(0)) { $0+s.jacobian[i*s.dofCount+$1]*final[$1] }
                let diag = s.diagonal[i], l = s.positionImpulses[i]
                let alpha = phi[i] <= 0 ? gpu.options.contactRegularization*max(0, diag-gpu.options.cfm) : 0
                let residual = jv+s.positionRHS[i]+alpha*l
                let vr = fv+s.velocityRHS[i]
                rows.append([time, Float(i), Float(meta[i*8+4]), phi[i], l, lambda[i], jv, fv,
                    s.positionRHS[i], s.velocityRHS[i], diag, alpha,
                    (l-max(0, l-residual/(diag+alpha)))*(diag+alpha),
                    (lambda[i]-max(0, lambda[i]-vr/diag))*diag,
                    phi[i] > FPGSOptions.contactEndGapSlop ? 1 : 0])
            }
        }
    }

    static func fixtures() -> [Fixture] {
        var result: [Fixture] = []
        func scene(_ name: String, gravity: Float = -9.81) -> PhysicsScene {
            var s = PhysicsScene(name: name)
            s.settings.gravity = gravity
            s.settings.collisionMargin = 0.0001
            s.settings.rigidAngularDamping = 0
            s.settings.rigidLinearDamping = 0
            return s
        }
        func box(_ s: inout PhysicsScene, _ p: F3, size: F3 = F3(0.4, 0.3, 0.2),
                 mass: Float = 1, mu: Float = 0.5, velocity: F3 = .zero,
                 rotation: Quat = Quat(real: 1, imag: .zero)) -> Int {
            s.addBody(size: size, density: mass / (size.x*size.y*size.z),
                      friction: mu, position: p, rotation: rotation, velocity: velocity)
        }
        func floor(_ s: inout PhysicsScene, mu: Float = 0.5, restitution: Float = 0,
                   width: Float = 8, rotation: Quat = Quat(real: 1, imag: .zero)) {
            s.addBody(size: F3(width, 4, 0.1), density: 0, friction: mu,
                      restitution: restitution, position: rotation.act(F3(0, 0, -0.05)), rotation: rotation)
        }
        var s = scene("ballistic")
        var b = box(&s, F3(0, 0, 3), velocity: F3(1, 0.2, 0))
        result.append(Fixture(name: s.name, scene: s, duration: 0.5, bodies: [b], kind: "ballistic"))
        s = scene("asymmetric-free-rotor", gravity: 0)
        b = box(&s, .zero, size: F3(0.6, 0.4, 0.2))
        s.bodies[b].angularVelocity = F3(1, 2, 3)
        result.append(Fixture(name: s.name, scene: s, duration: 2, bodies: [b], kind: "rotor"))
        for e: Float in [0, 0.5, 1] {
            s = scene("impact-e\(e)")
            floor(&s, mu: 0, restitution: e)
            b = s.addBody(size: F3(repeating: 0.2), density: 1000, friction: 0,
                          restitution: e, position: F3(0, 0, 0.6), shape: .sphere)
            result.append(Fixture(name: s.name, scene: s, duration: 0.65, bodies: [b], kind: "impact", parameter: e))
        }
        for e: Float in [0, 1] {
            s = scene("pair-impact-e\(e)", gravity: 0)
            var ids: [Int] = []
            for i in 0..<2 {
                let mass: Float = i == 0 ? 1 : 3
                ids.append(s.addBody(size: F3(repeating: 0.2), density: 1000, friction: 0,
                    restitution: e, position: F3(i == 0 ? -0.3 : 0.3, 0, 0),
                    velocity: F3(i == 0 ? 1 : 0, 0, 0), shape: .sphere,
                    mass: mass, diagonalInertia: F3(repeating: 0.4*mass*0.1*0.1)))
            }
            result.append(Fixture(name: s.name, scene: s, duration: 0.7, bodies: ids, kind: "pair-impact", parameter: e))
        }
        s = scene("sliding-stop")
        floor(&s, mu: 0.3)
        b = box(&s, F3(0, 0, 0.1), mu: 0.3, velocity: F3(1, 0, 0))
        result.append(Fixture(name: s.name, scene: s, duration: 0.7, bodies: [b], kind: "slide"))
        s = scene("sliding-stop-seam")
        for x: Float in [-2, 2] {
            s.addBody(size: F3(4, 4, 0.1), density: 0, friction: 0.3, position: F3(x, 0, -0.05))
        }
        b = box(&s, F3(0, 0, 0.1), mu: 0.3, velocity: F3(1, 0, 0))
        result.append(Fixture(name: s.name, scene: s, duration: 0.7, bodies: [b], kind: "slide"))
        for moving in [false, true] {
            let theta = atan(Float(moving ? 0.8 : 0.3))
            let q = Quat(angle: theta, axis: F3(0, 1, 0))
            let mu: Float = moving ? 0.3 : 0.5
            s = scene(moving ? "slope-sliding" : "slope-static")
            floor(&s, mu: mu, rotation: q)
            b = box(&s, q.act(F3(0, 0, 0.1)), mu: mu, rotation: q)
            result.append(Fixture(name: s.name, scene: s, duration: 0.7, bodies: [b],
                                  kind: moving ? "slope-slide" : "slope-static", parameter: theta))
        }
        for payload: Float in [1, 50] {
            s = scene("stack-payload-\(payload)")
            floor(&s)
            var ids: [Int] = []
            for i in 0..<5 {
                ids.append(box(&s, F3(0, 0, 0.1+Float(i)*0.2), size: F3(repeating: 0.2),
                               mass: i == 4 ? payload : 1))
            }
            result.append(Fixture(name: s.name, scene: s, duration: 2, bodies: ids, kind: "stack"))
        }
        for offset: Float in [0.08, 0.16] {
            s = scene("ledge-offset-\(offset)")
            floor(&s, width: 0.2)
            b = box(&s, F3(offset, 0, 0.1), size: F3(0.3, 0.3, 0.2), mu: 0.5)
            result.append(Fixture(name: s.name, scene: s, duration: 1, bodies: [b],
                                  kind: offset < 0.1 ? "ledge-supported" : "ledge-tip"))
        }
        s = scene("small-angle-pendulum")
        let q = Quat(angle: 0.05, axis: F3(0, 1, 0))
        b = box(&s, q.act(F3(0, 0, -1)), size: F3(repeating: 0.2), rotation: q)
        s.addJoint(SceneJoint(bodyA: -1, bodyB: b, rA: .zero, rB: F3(0, 0, 1),
                             stiffnessAng: .infinity, hingeAxis: F3(0, 1, 0)))
        result.append(Fixture(name: s.name, scene: s, duration: 2, bodies: [b], kind: "pendulum"))
        s = scene("effort-limited-rotor", gravity: 0)
        b = box(&s, .zero, size: F3(repeating: 0.2))
        s.addJoint(SceneJoint(bodyA: -1, bodyB: b, rA: .zero, rB: .zero,
                             stiffnessAng: .infinity, hingeAxis: F3(0, 0, 1), motorTarget: 1, motorTorque: 0.01,
                             motorStiffness: 1, motorDamping: 0, motorMode: .implicitPositionPD, armature: 0.02))
        result.append(Fixture(name: s.name, scene: s, duration: 1, bodies: [b], kind: "motor"))
        for count in [1, 5] { for payload: Float in [1, 50] { for tiles in [1, 16] {
            s = scene("\(count == 1 ? "solo" : "loaded")-slide-\(payload)-tiles-\(tiles)")
            let width:Float = 8 / Float(tiles)
            for i in 0..<tiles {
                s.addBody(size:F3(width,4,0.1),density:0,friction:0.3,
                    position:F3(-4+width*(Float(i)+0.5),0,-0.05))
            }
            var ids:[Int]=[]
            for i in 0..<count {
                ids.append(box(&s,F3(0,0,0.05+Float(i)*0.1),size:F3(1,0.6,0.1),
                    mass:i==count-1 ? payload:1,mu:0.3,velocity:F3(1,0,0)))
            }
            result.append(Fixture(name:s.name,scene:s,duration:2,bodies:ids,kind:"loaded-slide"))
        } } }
        // A second independent dynamic body prevents the colored adapter's
        // one-body serial shortcut. It has no collider and cannot interact
        // with the measured fixture; every backend receives it identically.
        for index in result.indices where result[index].scene.bodies.filter(\.isDynamic).count == 1 {
            result[index].scene.addBody(size: F3(repeating: 0.2), density: 125,
                friction: 0, position: F3(100, 0, 10), collisionEnabled: false)
        }
        return result
    }

    func testReferenceContracts() {
        let fixtures = Self.fixtures()
        XCTAssertEqual(Set(fixtures.map(\.name)).count, 25)
        XCTAssertEqual(1 / (2 * 0.3 * 9.81), 0.1698946653, accuracy: 1e-9)
        XCTAssertEqual(sqrt(2 * 9.81 * 0.5), 3.13209195, accuracy: 1e-7)
        for f in fixtures {
            XCTAssertFalse(f.bodies.isEmpty)
            XCTAssertTrue(FPGSSceneCompiler.supportReport(for: f.scene).supported, f.name)
            for b in f.scene.bodies {
                XCTAssertEqual(simd_length_squared(b.rotation.vector), 1, accuracy: 1e-6)
            }
        }
    }

    func testVelocityMotorImportLimitationIsExplicit() {
        var scene = Self.fixtures().first { $0.kind == "motor" }!.scene
        scene.joints[0].motorMode = .velocity
        scene.joints[0].motorStiffness = 0
        scene.joints[0].motorDamping = 1
        XCTAssertTrue(FPGSSceneCompiler.supportReport(for: scene).errors.contains { $0.code == .motorSemantics })
    }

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

    private func evaluate(_ f: Fixture, _ samples: [Sample]) -> ([Gate], [String: Double]) {
        var gates: [Gate] = [], metrics: [String: Double] = [:]
        func check(_ name: String, _ value: Float, _ limit: Float) {
            gates.append(Gate(name: name, value: Double(value), limit: Double(limit)))
        }
        func maxOver(_ body: (Sample) -> Float) -> Float { samples.map(body).max() ?? 0 }
        let p0 = samples[0].bodies[0], end = samples.last!.bodies[0], t = samples.last!.time
        let up = F3(0, 0, 1)
        func inertia(_ index: Int) -> F3 {
            let b = f.scene.bodies[index], a = b.size
            let m = b.mass ?? b.density*a.x*a.y*a.z
            return b.diagonalInertia ?? F3(a.y*a.y+a.z*a.z, a.x*a.x+a.z*a.z, a.x*a.x+a.y*a.y)*(m/12)
        }
        func momentum(_ p: BodyPoseRecord) -> F3 {
            p.rotation.act(inertia(p.body)*p.rotation.inverse.act(p.angularVelocity))
        }
        func tilt(_ p: BodyPoseRecord) -> Float { simd_length(p.rotation.act(up)-p0.rotation.act(up)) }
        switch f.kind {
        case "ballistic":
            check("position_error_m", maxOver { s in
                simd_length(s.bodies[0].position - (p0.position+p0.linearVelocity*s.time+F3(0,0,-4.905*s.time*s.time)))
            }, 0.025)
            check("velocity_error_m_s", maxOver { s in
                simd_length(s.bodies[0].linearVelocity-(p0.linearVelocity+F3(0,0,-9.81*s.time)))
            }, 0.002)
        case "rotor":
            let l0 = momentum(p0), e0 = 0.5*simd_dot(l0, p0.angularVelocity)
            check("angular_momentum_relative_error", maxOver { simd_length(momentum($0.bodies[0])-l0)/simd_length(l0) }, 0.02)
            check("energy_relative_error", maxOver { abs(0.5*simd_dot(momentum($0.bodies[0]), $0.bodies[0].angularVelocity)/e0-1) }, 0.02)
        case "impact":
            let rebound = maxOver { max(0, $0.bodies[0].linearVelocity.z) }
            let measured = rebound/sqrt(2*9.81*0.5)
            metrics["measured_restitution"] = Double(measured)
            check("restitution_absolute_error", abs(measured-f.parameter), 0.05)
            check("penetration_m", maxOver { max(0, 0.1-$0.bodies[0].position.z) }, 0.002)
            check("energy_gain_relative", maxOver { s in
                let p = s.bodies[0]
                return max(0, (0.5*simd_length_squared(p.linearVelocity)+9.81*(p.position.z-0.1))/(9.81*0.5)-1)
            }, 0.02)
        case "pair-impact":
            let a = samples.last!.bodies[0], b = samples.last!.bodies[1]
            let va: Float = (1-3*f.parameter)/4, vb: Float = (1+f.parameter)/4
            check("momentum_relative_error", maxOver { s in
                simd_length(s.bodies[0].linearVelocity+3*s.bodies[1].linearVelocity-F3(1,0,0))
            }, 0.001)
            check("velocity_error_m_s", max(abs(a.linearVelocity.x-va), abs(b.linearVelocity.x-vb)), 0.01)
            check("final_position_error_m", max(abs(a.position.x-(0.1+va*(t-0.4))),
                                                abs(b.position.x-(0.3+vb*(t-0.4)))), 0.01)
            check("energy_gain_relative", maxOver { s in
                max(0, simd_length_squared(s.bodies[0].linearVelocity)+3*simd_length_squared(s.bodies[1].linearVelocity)-1)
            }, 0.02)
        case "slide":
            let expected: Float = 1/(2*0.3*9.81)
            metrics["stop_distance_m"] = Double(end.position.x-p0.position.x)
            check("stop_distance_error_m", abs(end.position.x-p0.position.x-expected), 0.01)
            check("final_speed_m_s", simd_length(end.linearVelocity), 0.01)
            check("tilt", maxOver { tilt($0.bodies[0]) }, 0.02)
        case "loaded-slide":
            let expected:Float=1/(2*0.3*9.81)
            check("stop_distance_error_m",samples.last!.bodies.map { abs($0.position.x-expected) }.max()!,0.01)
            check("height_loss_m",maxOver { sample in
                zip(samples[0].bodies,sample.bodies).map { max(0,$0.position.z-$1.position.z) }.max()!
            },0.005)
            check("relative_slide_m",maxOver { sample in
                sample.bodies.map { abs($0.position.x-sample.bodies[0].position.x) }.max()!
            },0.005)
            check("tilt",maxOver { $0.bodies.map { tilt($0) }.max()! },0.02)
            check("late_speed_m_s",samples.filter { $0.time>=1 }.flatMap(\.bodies).map { length($0.linearVelocity) }.max()!,0.02)
        case "slope-static", "slope-slide":
            let normal = p0.rotation.act(up), tangent = p0.rotation.act(F3(1, 0, 0))
            let travel = simd_dot(end.position-p0.position, tangent)
            metrics["travel_m"] = Double(travel)
            if f.kind == "slope-static" {
                check("slip_m", maxOver { abs(simd_dot($0.bodies[0].position-p0.position, tangent)) }, 0.005)
            } else {
                let a: Float = 9.81*(sin(f.parameter)-0.3*cos(f.parameter))
                check("travel_error_m", abs(travel-0.5*a*t*t), 0.02)
                check("speed_error_m_s", abs(simd_dot(end.linearVelocity,tangent)-a*t), 0.03)
            }
            check("normal_position_error_m", maxOver { abs(simd_dot($0.bodies[0].position, normal)-0.1) }, 0.002)
            check("tilt", maxOver { tilt($0.bodies[0]) }, 0.02)
        case "stack":
            check("height_loss_m", maxOver { s in zip(samples[0].bodies, s.bodies).map { max(0, $0.position.z-$1.position.z) }.max()! }, 0.005)
            check("horizontal_drift_m", maxOver { s in
                zip(samples[0].bodies, s.bodies).map {
                    hypot($1.position.x-$0.position.x, $1.position.y-$0.position.y)
                }.max()!
            }, 0.01)
            check("tilt", maxOver { $0.bodies.map { tilt($0) }.max()! }, 0.02)
            check("late_speed_m_s", samples.filter { $0.time >= 1 }.flatMap(\.bodies).map { simd_length($0.linearVelocity) }.max()!, 0.02)
        case "ledge-supported":
            check("height_loss_m", maxOver { max(0, p0.position.z-$0.bodies[0].position.z) }, 0.002)
            check("tilt", maxOver { tilt($0.bodies[0]) }, 0.02)
        case "ledge-tip":
            metrics["final_tilt"] = Double(tilt(end))
            check("missing_tilt", max(0, 0.2-tilt(end)), 0)
            check("missing_fall_m", max(0, 0.05-(p0.position.z-end.position.z)), 0)
        case "pendulum":
            // Small-angle approximation differs from the nonlinear analytic
            // pendulum by far less than the declared 2 mrad budget at 0.05 rad.
            let frequency = sqrt(9.81/(1+inertia(end.body).y))
            check("angle_error_rad", maxOver { s in
                let p = s.bodies[0]
                return abs(atan2(-p.position.x, -p.position.z)-0.05*cos(frequency*s.time))
            }, 0.002)
            check("anchor_error_m", maxOver { simd_length($0.bodies[0].position+$0.bodies[0].rotation.act(F3(0,0,1))) }, 0.001)
        case "motor":
            let totalInertia = inertia(end.body).z+0.02
            check("speed_error_rad_s", maxOver { abs($0.bodies[0].angularVelocity.z-0.01*$0.time/totalInertia) }, 0.005)
            check("anchor_error_m", maxOver { simd_length($0.bodies[0].position) }, 0.001)
            metrics["effective_effort_Nm"] = Double(totalInertia*end.angularVelocity.z/t)
        default: preconditionFailure("unknown qualification fixture")
        }
        metrics["peak_linear_speed_m_s"] = Double(maxOver { $0.bodies.map { simd_length($0.linearVelocity) }.max()! })
        return (gates, metrics)
    }
}

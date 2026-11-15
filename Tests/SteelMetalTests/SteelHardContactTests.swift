import XCTest
import simd
import SteelCore
@testable import SteelMetal

/// Export the production solvers on the exact explicit witnesses consumed by
/// the independent double-precision oracle. Numerical tuning is recorded.
final class SteelHardContactTests: XCTestCase {
    struct Body: Decodable {
        let position: [Float]
        let mass: Float
        let inertia: [Float]
        let velocity: [Float]
        let force: [Float]
    }
    struct Contact: Decodable {
        let a: Int
        let b: Int
        let point: [Float]
        let normal: [Float]
        let mu: Float
        let patch: String
        let restitution: Float?
    }
    struct Fixture: Decodable {
        let name: String
        let dt: Float
        let bodies: [Body]
        let contacts: [Contact]
        let closurePairs: [[Int]]?
    }
    struct Fixtures: Decodable { let cases: [Fixture] }

    static func make(_ fixture: Fixture, worlds: Int = 1) -> (SteelModel, RigidContactStream, SteelState) {
        func f3(_ v: [Float]) -> F3 { F3(v[0], v[1], v[2]) }
        let bodies = fixture.bodies.map { b in
            SteelArticulation(
                bodies: [
                    SteelBody(
                        mass: b.mass, inertia: f3(b.inertia))
                ],
                joints: [
                    SteelJoint(
                        type: .free, parent: -1, child: 0,
                        parentAnchor: Transform(
                            position: f3(b.position),
                            rotation: Quat(real: 1, imag: .zero)), armature: 0)
                ])
        }
        let closurePairs: [[Int]] = fixture.closurePairs ?? []
        let closures: [SteelLoopClosure] = closurePairs.map { pair in
            SteelLoopClosure(
                bodyA: Int32(pair[0]), bodyB: Int32(pair[1]),
                rA: .zero, rB: .zero, lockRotation: true)
        }
        var model = SteelModel(
            articulations: bodies, worlds: worlds,
            gravity: .zero, closures: closures)
        model.groundEnabled = false
        var shapes: [Int32] = []
        var pairShapes: [String: (Int32, Int32)] = [:]
        for contact in fixture.contacts where pairShapes[contact.patch] == nil {
            pairShapes[contact.patch] = (Int32(shapes.count), Int32(shapes.count + 1))
            shapes += [Int32(contact.a), Int32(contact.b)]
        }
        model.contactBodyOfShape = shapes
        var stream = RigidContactStream(capacity: fixture.contacts.count * worlds)
        for world in 0..<worlds {
            var features: [String: Int32] = [:]
            for contact in fixture.contacts {
                let ids = pairShapes[contact.patch]!
                let feature = features[contact.patch, default: 0]
                features[contact.patch] = feature + 1
                let point = f3(contact.point)
                let a = contact.a >= 0 ? f3(fixture.bodies[contact.a].position) : .zero
                let b = contact.b >= 0 ? f3(fixture.bodies[contact.b].position) : .zero
                stream.append(
                    RigidContactRecord(
                        shapeA: ids.0, shapeB: ids.1, worldIndex: Int32(world), feature: feature,
                        pointA: point - a, thicknessA: 0, pointB: point - b, thicknessB: 0,
                        normal: -f3(contact.normal), friction: contact.mu),
                    material: RigidContactMaterial(
                        restitution: contact.restitution ?? 0,
                        staticFriction: contact.mu))
            }
        }
        var initial = SteelState(model: model)
        for world in 0..<worlds {
            for (body, input) in fixture.bodies.enumerated() {
                for d in 0..<6 {
                    initial.qd[(world * fixture.bodies.count + body) * 6 + d] = input.velocity[d]
                    initial.appliedTau[(world * fixture.bodies.count + body) * 6 + d] = input.force[d]
                }
            }
        }
        return (model, stream, initial)
    }

    func testExportProductionHardContactComparison() throws {
        guard let path = ProcessInfo.processInfo.environment["STEEL_HARD_EXPORT"] else {
            throw XCTSkip("Set STEEL_HARD_EXPORT to write the production comparison")
        }
        try skipUnlessPerformanceReady()
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let fixtureData = try Data(
            contentsOf: root.appendingPathComponent(
                "Tools/Fixtures/steel-hard-contact.json"))
        let fixtures = try JSONDecoder().decode(Fixtures.self, from: fixtureData)
        var outputs: [[String: Any]] = []
        for fixture in fixtures.cases {
            let (model, stream, initial) = Self.make(fixture)
            for (label, patch, penalty, sweeps) in [
                ("baseline-patch-12", true, Float(0.0125), 12),
                ("baseline-patch-192", true, Float(0.0125), 192),
                ("hard-point-12", false, Float(0), 12),
                ("hard-point-192", false, Float(0), 192),
                ("hard-point-2048", false, Float(0), 2048),
                ("hard-patch-12", true, Float(0), 12),
                ("hard-patch-192", true, Float(0), 192),
            ] {
                var options = SteelOptions()
                options.iterations = sweeps
                options.velocityIterations = 0
                options.patchWrenchContacts = patch
                options.contactRegularization = penalty
                options.angularDamping = 0
                options.cfm = 1e-9
                options.beta = 0
                options.closureCompliance = 0
                options.closureComplianceSoft = 0
                options.closureSingularDiag = 1e-9
                options.restitutionVelocityThreshold = 0
                for backend in ["cpu", "serial"] {
                    var state = initial
                    let capacity = SteelCapacity(maxRowsPerWorld: 256)
                    let elapsed: TimeInterval
                    if backend == "cpu" {
                        let cpu = SteelCPUSolver(
                            model: model, options: options,
                            capacity: capacity, contactStorage: .externalOnly)
                        let start = Date()
                        try cpu.step(&state, contacts: stream, dt: fixture.dt)
                        elapsed = Date().timeIntervalSince(start)
                    } else {
                        let gpu = try SteelMetalSolver(
                            model: model, options: options,
                            capacity: capacity,
                            contactStorage: .externalOnly)
                        gpu.upload(state)
                        let start = Date()
                        try gpu.run(steps: 1, dt: fixture.dt, contacts: stream)
                        elapsed = Date().timeIntervalSince(start)
                        gpu.download(into: &state)
                    }
                    XCTAssertTrue(state.qd.allSatisfy(\.isFinite), fixture.name)
                    outputs.append([
                        "fixture": fixture.name, "variant": label,
                        "backend": backend, "seconds": elapsed,
                        "velocity": state.qd,
                    ])
                }
            }
        }
        let data = try JSONSerialization.data(
            withJSONObject: [
                "schema": 1, "fixtureDocument": String(decoding: fixtureData, as: UTF8.self),
                "results": outputs,
            ], options: [.prettyPrinted, .sortedKeys])
        try data.write(to: URL(fileURLWithPath: path))
        print("Exported \(outputs.count) production hard-contact comparisons to \(path)")
    }
}

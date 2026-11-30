import XCTest
import simd
import SteelCore
@testable import SteelCollision

/// CPU (oracle) and Metal producers on every supported shape pair.
///
/// The two narrow phases are related but not identical algorithms, so the
/// test compares what both must agree on: for a penetrating pair, contact
/// exists, the normals agree, and the deepest penetration agrees; for a
/// separated pair beyond every band, neither reports contact. Analytic pairs
/// whose CPU and Metal routines are the same algorithm must also agree on the
/// contact count and points (`exactPairs`).
final class ProducerParityTests: XCTestCase {
    enum Kind: String, CaseIterable {
        case box, sphere, capsule, torus, hull
    }

    /// Half extent along z of each test shape (all axes along z).
    static func halfHeight(_ kind: Kind) -> Float {
        switch kind {
        case .box, .sphere, .hull: return 0.2
        case .capsule: return 0.2 + 0.12
        case .torus: return 0.07
        }
    }

    @discardableResult
    static func addShape(
        _ kind: Kind, to scene: inout PhysicsScene, at position: F3,
        rotation: Quat = CollisionTestSupport.identity, dynamic: Bool
    ) -> Int {
        let density: Float = dynamic ? 500 : 0
        switch kind {
        case .box:
            return scene.addBody(
                size: F3(repeating: 0.4), density: density, friction: 0.5,
                position: position, rotation: rotation)
        case .sphere:
            return scene.addBody(
                size: F3(repeating: 0.4), density: density, friction: 0.5,
                position: position, rotation: rotation, shape: .sphere)
        case .capsule:
            return scene.addBody(
                size: F3(0.4, 0.12, 0.12), density: density, friction: 0.5,
                position: position, rotation: rotation, shape: .capsule)
        case .torus:
            return scene.addBody(
                size: F3(0.3, 0.07, 0.07), density: density, friction: 0.5,
                position: position, rotation: rotation, shape: .torus)
        case .hull:
            let body = scene.addBody(
                size: F3(repeating: 0.4), density: density, friction: 0.5,
                position: position, rotation: rotation, collisionEnabled: false)
            scene.addConvexCollider(
                body: body,
                vertices: CollisionTestSupport.prismHull(
                    sides: 8, radius: 0.2, halfHeight: 0.2))
            return body
        }
    }

    /// Torus pairs are left out: torus removed, as in Newton (the Metal narrow phase gives them
    /// no contacts).
    static func supported(_ a: Kind, _ b: Kind) -> Bool {
        a != .torus && b != .torus
    }

    /// A above B along z with `gap` between their z extents (negative =
    /// overlap). A torus partner is offset so the other shape meets its ring.
    static func pairScene(_ a: Kind, _ b: Kind, gap: Float, staticB: Bool = false) -> PhysicsScene {
        var scene = PhysicsScene(name: "\(a)-\(b)")
        scene.settings.collisionMargin = 0.01
        let offset: Float = (a == .torus) != (b == .torus) ? 0.3 : 0
        addShape(b, to: &scene, at: .zero, dynamic: !staticB)
        addShape(a, to: &scene, at: F3(offset, 0, halfHeight(a) + halfHeight(b) + gap), dynamic: true)
        return scene
    }

    func testPenetratingPairsAgreeOnNormalAndDepth() throws {
        try CollisionTestSupport.requireMetal()
        var failures: [String] = []
        for a in Kind.allCases {
            for b in Kind.allCases where Self.supported(a, b) {
                let scene = Self.pairScene(a, b, gap: -0.01)
                let cpu = CollisionTestSupport.world(try CollisionTestSupport.cpuContacts(scene), scene: scene)
                let gpu = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
                guard let c = cpu.max(by: { $0.depth < $1.depth }), let g = gpu.max(by: { $0.depth < $1.depth }) else {
                    failures.append("\(a)-\(b): cpu \(cpu.count) gpu \(gpu.count) contacts")
                    continue
                }
                let normalAgreement = dot(c.normal, g.normal)
                if normalAgreement < 0.99 { failures.append("\(a)-\(b): normals \(c.normal) vs \(g.normal)") }
                // The CPU torus-capsule routine samples the spine without the
                // Metal kernel's projection refinement, so its depth is coarse.
                let coarse = Set([a, b]) == [.torus, .capsule]
                if !coarse && abs(c.depth - g.depth) > 2e-3 {
                    failures.append("\(a)-\(b): depth \(c.depth) vs \(g.depth)")
                }
                // The overlap is 1 cm along z.
                if abs(g.depth - 0.01) > 2e-3 { failures.append("\(a)-\(b): metal depth \(g.depth)") }
                if Self.exactPairs.contains("\(a)-\(b)") {
                    if cpu.count != gpu.count {
                        failures.append("\(a)-\(b): contact count cpu \(cpu.count) metal \(gpu.count)")
                    } else {
                        // The same witnesses; the two narrow phases list a face's corners in
                        // different orders.
                        for x in cpu where !gpu.contains(where: {
                            simd_length(x.pointA - $0.pointA) <= 1e-4 && simd_length(x.pointB - $0.pointB) <= 1e-4
                        }) {
                            failures.append("\(a)-\(b): cpu witness \(x.pointA)/\(x.pointB) not in metal \(gpu)")
                        }
                    }
                }
            }
        }
        XCTAssertTrue(failures.isEmpty, "\n" + failures.joined(separator: "\n"))
    }

    /// Analytic pairs whose CPU routine and the shared Metal narrow phase find
    /// the same witnesses (in any order).
    static let exactPairs: Set<String> = [
        "box-box", "sphere-sphere", "sphere-box", "box-sphere",
        "capsule-sphere", "sphere-capsule", "capsule-capsule",
    ]

    func testTransformedInfinitePlaneUsesEachShapesReach() throws {
        try CollisionTestSupport.requireMetal()
        // The plane is X = 2, and all the shapes are far outside a finite ground box.
        var scene = PhysicsScene(name: "wall")
        let local = Quat(angle: .pi / 2, axis: F3(0, 1, 0))
        scene.addBody(size: F3(repeating: 1), density: 0, friction: 0.5,
                      position: F3(2, 0, 0), rotation: local)
        scene.colliders[0].isInfinitePlane = true
        scene.colliders[0].contactGap = 0.003
        for (i, gap) in [Float(0.02), 0.002].enumerated() {
            Self.addShape(.sphere, to: &scene, at: F3(2.218, 33_000, Float(i)), dynamic: true)
            scene.colliders[i + 1].contactGap = gap
        }
        for records in [try CollisionTestSupport.cpuContacts(scene), try CollisionTestSupport.gpuContacts(scene)] {
            let hits = CollisionTestSupport.world(records, scene: scene)
            XCTAssertEqual(hits.count, 1)
            guard let hit = hits.first else { continue }
            XCTAssertEqual(Set([hit.shapeA, hit.shapeB]), [0, 1])
            XCTAssertEqual(hit.depth, -0.018, accuracy: 2e-4)
            XCTAssertEqual(abs(hit.normal.x), 1, accuracy: 1e-5)
        }
    }

    func testRectangularPlaneMeetsHullOnlyInsideItsExtent() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "bounded sheet")
        let owner = scene.addBody(size: F3(repeating: 1), density: 0, friction: 0.5,
                                  position: .zero, collisionEnabled: false)
        scene.addCollider(body: owner, size: F3(1.2, 1, 0), friction: 0.5, shape: .box, convexAssetID: nil)
        Self.addShape(.hull, to: &scene, at: F3(0, 0, 0.19), dynamic: true)
        Self.addShape(.hull, to: &scene, at: F3(2, 0, 0.19), dynamic: true)
        for records in [try CollisionTestSupport.cpuContacts(scene), try CollisionTestSupport.gpuContacts(scene)] {
            let hits = CollisionTestSupport.world(records, scene: scene)
            XCTAssertFalse(hits.isEmpty)
            for hit in hits {
                XCTAssertEqual(Set([hit.shapeA, hit.shapeB]), [0, 1])
                XCTAssertEqual(hit.depth, 0.01, accuracy: 0.001)
            }
        }
    }

    func testSeparatedBoxesUseTheSumOfTheirGaps() throws {
        try CollisionTestSupport.requireMetal()
        var scene = Self.pairScene(.box, .box, gap: 0.03)
        scene.colliders[0].contactGap = 0.01
        scene.colliders[1].contactGap = 0.021
        for records in [try CollisionTestSupport.cpuContacts(scene), try CollisionTestSupport.gpuContacts(scene)] {
            let hits = CollisionTestSupport.world(records, scene: scene)
            XCTAssertEqual(hits.count, 4)
            for hit in hits { XCTAssertEqual(hit.depth, -0.03, accuracy: 1e-5) }
        }
        scene.colliders[1].contactGap = 0.019
        XCTAssertEqual(try CollisionTestSupport.cpuContacts(scene).count, 0)
        XCTAssertEqual(try CollisionTestSupport.gpuContacts(scene).count, 0)
    }

    func testCurvedPrimitivesRestOnUnboundedPlane() throws {
        try CollisionTestSupport.requireMetal()
        // Contacts on the CPU and on Metal: Newton's plane routine (the Metal narrow phase) holds a
        // flat cap by three rim points, the CPU routine by four.
        let cases: [(BodyShape, F3, Float, [Int])] = [
            (.cylinder, F3(0.1, 0.2, 0), 0.2, [4, 3]), (.cylinder, F3(0.1, 0.2, 0.3), 0.2, [4, 3]),
            (.cone, F3(0.1, 0.2, 0), 0.2, [4, 3]), (.ellipsoid, F3(0.2, 0.3, 0.4), 0.4, [1, 1]),
        ]
        for (shape, size, height, counts) in cases {
            var scene = PhysicsScene(name: "curved plane footprints")
            scene.addBody(size: F3(repeating: 1), density: 0, friction: 0.5, position: .zero)
            scene.colliders[0].isInfinitePlane = true
            let owner = scene.addBody(size: F3(repeating: 0.2), density: 500, friction: 0.5,
                                      position: F3(0, 320, height - 0.01), collisionEnabled: false)
            scene.addCollider(body: owner, size: size, friction: 0.5, shape: shape, convexAssetID: nil)
            for (records, count) in zip([try CollisionTestSupport.cpuContacts(scene), try CollisionTestSupport.gpuContacts(scene)], counts) {
                let hits = CollisionTestSupport.world(records, scene: scene)
                XCTAssertEqual(hits.count, count, "\(shape) \(size)")
                for hit in hits { XCTAssertEqual(hit.depth, 0.01, accuracy: 1e-5) }
            }
        }
    }

    func testUnrelatedColliderDoesNotWidenDefaultPairGap() throws {
        try CollisionTestSupport.requireMetal()
        var scene = Self.pairScene(.sphere, .sphere, gap: 0.03)
        Self.addShape(.sphere, to: &scene, at: F3(0, 5, 0), dynamic: true)
        scene.colliders[2].contactGap = 0.2
        XCTAssertEqual(try CollisionTestSupport.cpuContacts(scene).count, 0)
        XCTAssertEqual(try CollisionTestSupport.gpuContacts(scene).count, 0)
    }

    func testSeparatedPairsProduceNoContacts() throws {
        try CollisionTestSupport.requireMetal()
        for a in Kind.allCases {
            for b in Kind.allCases where Self.supported(a, b) {
                // Beyond the margin and every speculative cap (0.25 m).
                let scene = Self.pairScene(a, b, gap: 0.3)
                XCTAssertEqual(try CollisionTestSupport.cpuContacts(scene).count, 0, "\(a)-\(b) cpu")
                XCTAssertEqual(try CollisionTestSupport.gpuContacts(scene).count, 0, "\(a)-\(b) metal")
            }
        }
    }

    func testStaticPartnersExportWorldWitnesses() throws {
        try CollisionTestSupport.requireMetal()
        for a in Kind.allCases {
            for b in Kind.allCases where Self.supported(a, b) {
                let scene = Self.pairScene(a, b, gap: -0.01, staticB: true)
                let cpu = CollisionTestSupport.world(try CollisionTestSupport.cpuContacts(scene), scene: scene)
                let gpu = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
                XCTAssertFalse(gpu.isEmpty, "\(a)-\(b)")
                XCTAssertFalse(cpu.isEmpty, "\(a)-\(b)")
                XCTAssertEqual(gpu.map(\.depth).max() ?? 0, 0.01, accuracy: 2e-3, "\(a)-\(b) static partner")
            }
        }
    }

    /// Offset colliders and several colliders per body (a compound "dumbbell"
    /// of two offset boxes) against the ground, on both producers.
    func testCompoundOffsetCollidersMatch() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "compound")
        CollisionTestSupport.addGround(&scene)
        let tilt = CollisionTestSupport.rotation(0.3, F3(0, 0, 1))
        let body = scene.addBody(
            size: F3(repeating: 1), density: 300, friction: 0.5,
            position: F3(0.1, 0.2, 0.095), rotation: tilt, collisionEnabled: false)
        scene.addCollider(body: body, size: F3(0.2, 0.2, 0.2), localPosition: F3(-0.3, 0, 0))
        scene.addCollider(
            body: body, size: F3(0.2, 0.2, 0.2), localPosition: F3(0.3, 0, 0),
            localRotation: CollisionTestSupport.rotation(0.2, F3(1, 0, 0)))
        scene.addCollider(body: body, size: F3(0.1, 0.1, 0.1), localPosition: F3(0, 0, 0.3), shape: .sphere)
        let cpu = CollisionTestSupport.world(try CollisionTestSupport.cpuContacts(scene), scene: scene)
        let gpu = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
        XCTAssertEqual(Set(cpu.map(\.shapeB)), [1, 2])
        XCTAssertEqual(Set(gpu.map(\.shapeB)), [1, 2])
        XCTAssertEqual(cpu.count, gpu.count)
        // The same witnesses; feature ids and the order of a face's corners are each narrow
        // phase's own.
        for c in cpu {
            XCTAssertTrue(gpu.contains {
                $0.shapeB == c.shapeB && simd_length(c.pointA - $0.pointA) <= 1e-4 && simd_length(c.pointB - $0.pointB) <= 1e-4
            }, "cpu witness \(c.pointA)/\(c.pointB) not in metal")
        }
        // The first box sinks 5 mm; the second, tilted 0.2 rad about x,
        // reaches 0.1 (cos 0.2 + sin 0.2) - 0.095 below its centre.
        let tilted: Float = 0.1 * (cos(0.2) + sin(0.2)) - 0.095
        XCTAssertEqual(gpu.map(\.depth).max() ?? 0, tilted, accuracy: 1e-4)
        XCTAssertEqual(cpu.map(\.depth).max() ?? 0, tilted, accuracy: 1e-4)
    }

    /// Material travels with each contact: combined dynamic friction in the
    /// record, static friction and restitution in the material.
    func testMaterialsTravelWithContacts() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "materials")
        scene.settings.frictionCombineMode = .average
        scene.settings.restitutionCombineMode = .maximum
        scene.addBody(
            size: F3(8, 8, 0.4), density: 0, friction: 0.8, dynamicFriction: 0.6,
            restitution: 0.2, position: F3(0, 0, -0.2))
        scene.addBody(
            size: F3(repeating: 0.2), density: 100, friction: 0.4, dynamicFriction: 0.2,
            restitution: 0.5, position: F3(0, 0, 0.099))
        for stream in [try CollisionTestSupport.cpuContacts(scene), try CollisionTestSupport.gpuContacts(scene)] {
            XCTAssertEqual(stream.count, 4)
            for index in 0..<stream.count {
                XCTAssertEqual(stream.records[index].friction, 0.4, accuracy: 1e-6)
                XCTAssertEqual(stream.materials[index].staticFriction, 0.6, accuracy: 1e-6)
                XCTAssertEqual(stream.materials[index].restitution, 0.5, accuracy: 1e-6)
            }
        }
    }
}

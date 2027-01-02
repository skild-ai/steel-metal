// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Geometry
import Scene
@testable import Collision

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
        case box, sphere, capsule, hull
    }

    /// Half extent along z of each test shape (all axes along z).
    static func halfHeight(_ kind: Kind) -> Float {
        switch kind {
        case .box, .sphere, .hull: return 0.2
        case .capsule: return 0.2 + 0.12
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

    /// A above B along z with `gap` between their z extents (negative =
    /// overlap).
    static func pairScene(_ a: Kind, _ b: Kind, gap: Float, staticB: Bool = false) -> PhysicsScene {
        var scene = PhysicsScene(name: "\(a)-\(b)")
        scene.settings.collisionMargin = 0.01
        addShape(b, to: &scene, at: .zero, dynamic: !staticB)
        addShape(a, to: &scene, at: F3(0, 0, halfHeight(a) + halfHeight(b) + gap), dynamic: true)
        return scene
    }

    func testPenetratingPairsAgreeOnNormalAndDepth() throws {
        try CollisionTestSupport.requireMetal()
        var failures: [String] = []
        for a in Kind.allCases {
            for b in Kind.allCases {
                let scene = Self.pairScene(a, b, gap: -0.01)
                let cpu = CollisionTestSupport.world(try CollisionTestSupport.cpuContacts(scene), scene: scene)
                let gpu = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
                guard let c = cpu.max(by: { $0.depth < $1.depth }), let g = gpu.max(by: { $0.depth < $1.depth }) else {
                    failures.append("\(a)-\(b): cpu \(cpu.count) gpu \(gpu.count) contacts")
                    continue
                }
                let normalAgreement = dot(c.normal, g.normal)
                if normalAgreement < 0.99 { failures.append("\(a)-\(b): normals \(c.normal) vs \(g.normal)") }
                if abs(c.depth - g.depth) > 2e-3 {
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
            for b in Kind.allCases {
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
            for b in Kind.allCases {
                let scene = Self.pairScene(a, b, gap: -0.01, staticB: true)
                let cpu = CollisionTestSupport.world(try CollisionTestSupport.cpuContacts(scene), scene: scene)
                let gpu = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
                XCTAssertFalse(gpu.isEmpty, "\(a)-\(b)")
                XCTAssertFalse(cpu.isEmpty, "\(a)-\(b)")
                XCTAssertEqual(gpu.map(\.depth).max() ?? 0, 0.01, accuracy: 2e-3, "\(a)-\(b) static partner")
            }
        }
    }

    /// A capsule penetrating the flat cap of a thin wide cylinder (like a bowl bottom) near its
    /// center-to-center plane must escape vertically along the cap normal, not sideways out the rim,
    /// on both the Metal and CPU collision producers.
    func testCapsulePenetratingFlatCylinderCapReturnsAxialNormalNotRimRaycast() throws {
        try CollisionTestSupport.requireMetal()
        let capsuleTilt = CollisionTestSupport.rotation(.pi / 2, F3(0, 1, 0))
        // Test both deep penetration (z = 10 mm, capsule centerline inside the cylinder -> certified
        // cap witness, 5.36 mm depth) and shallow penetration (z = 14 mm, centerline above the cap ->
        // analytic round-cylinder witness, 1.36 mm depth), in both collider orders.
        let cases: [(z: Float, depth: Float, label: String)] = [
            (0.010, 0.00536, "z=10mm (centerline inside cap)"),
            (0.014, 0.00136, "z=14mm (centerline outside cap)"),
        ]
        for (z, expectedDepth, label) in cases {
            for reversed in [false, true] {
                var scene = PhysicsScene(name: "flat_cylinder_capsule_\(label)\(reversed ? "_rev" : "")")
                scene.settings.collisionMargin = 0.0004
                func addDisc() {
                    _ = scene.addBody(
                        size: F3(0.073, 0.006, 0), density: 0, friction: 0.35,
                        position: F3(0, 0, 0.006), rotation: CollisionTestSupport.identity,
                        shape: .cylinder)
                }
                func addCapsule() {
                    _ = scene.addBody(
                        size: F3(0.01584, 0.00336, 0), density: 500, friction: 0.35,
                        position: F3(0.045, 0, z), rotation: capsuleTilt,
                        shape: .capsule)
                }
                if reversed {
                    addCapsule()
                    addDisc()
                } else {
                    addDisc()
                    addCapsule()
                }

                let cpu = CollisionTestSupport.world(try CollisionTestSupport.cpuContacts(scene), scene: scene)
                let gpu = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)
                let expectedNormalZ: Float = reversed ? -1 : 1
                for (producer, contacts) in [("cpu", cpu), ("gpu", gpu)] {
                    XCTAssertFalse(contacts.isEmpty, "\(producer) \(label) rev=\(reversed) must produce contacts")
                    for c in contacts {
                        XCTAssertGreaterThan(
                            c.normal.z * expectedNormalZ, 0.99,
                            "\(producer) \(label) rev=\(reversed): expected axial cap normal (\(expectedNormalZ)Z), got \(c.normal)")
                        XCTAssertEqual(
                            c.depth, expectedDepth, accuracy: 1e-3,
                            "\(producer) \(label) rev=\(reversed): expected \(expectedDepth) m depth, got \(c.depth)")
                    }
                }
                let cpuDeepest = try XCTUnwrap(cpu.max(by: { $0.depth < $1.depth }))
                let gpuDeepest = try XCTUnwrap(gpu.max(by: { $0.depth < $1.depth }))
                XCTAssertGreaterThan(
                    dot(cpuDeepest.normal, gpuDeepest.normal), 0.99,
                    "\(label) rev=\(reversed): CPU normal \(cpuDeepest.normal) vs GPU normal \(gpuDeepest.normal)")
                XCTAssertEqual(
                    cpuDeepest.depth, gpuDeepest.depth, accuracy: 2e-4,
                    "\(label) rev=\(reversed): CPU depth \(cpuDeepest.depth) vs GPU depth \(gpuDeepest.depth)")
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

/// Mesh-mesh pairs: the CPU and Metal narrow phases run the same contact rules (contact edges,
/// edge search, endpoint ownership, two-tier reduction), so they must agree on every contact, not
/// only the deepest: the same feature keys, and per key the same witnesses and normal.
extension ProducerParityTests {
    private struct EdgeFixture: Decodable {
        struct Mesh: Decodable {
            let name: String
            let vertices: [[Float]]
            let triangles: [[Int]]
        }
        let meshes: [Mesh]
    }

    /// The contact-edge reference meshes of the geometry tests (star prism, grooved bar, split box).
    private static func edgeFixtureMeshes() throws -> [String: SurfaceMesh] {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("GeometryTests/Fixtures/contact-edges.json")
        let fixture = try JSONDecoder().decode(EdgeFixture.self, from: Data(contentsOf: url))
        return Dictionary(uniqueKeysWithValues: fixture.meshes.map { mesh in
            (mesh.name, SurfaceMesh(vertices: mesh.vertices.map { F3($0[0], $0[1], $0[2]) }, normals: [],
                                    triangles: mesh.triangles.map { ($0[0], $0[1], $0[2]) }))
        })
    }

    private static func boxMesh(_ h: F3) -> SurfaceMesh {
        let corners = (0..<8).map { i in F3(i & 1 == 0 ? -h.x : h.x, i & 2 == 0 ? -h.y : h.y, i & 4 == 0 ? -h.z : h.z) }
        let quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
        return SurfaceMesh(vertices: corners, normals: [],
                           triangles: quads.flatMap { [($0.0, $0.1, $0.2), ($0.0, $0.2, $0.3)] })
    }

    /// A square tube along z: outer half width 0.04, a 0.015 square hole, z in [-0.02, 0.02].
    private static func tubeMesh() -> SurfaceMesh {
        let rings: [[F3]] = [-0.02 as Float, 0.02].flatMap { z in
            [0.04 as Float, 0.015].map { r in [F3(-r, -r, z), F3(r, -r, z), F3(r, r, z), F3(-r, r, z)] }
        }
        var triangles: [(Int, Int, Int)] = []
        func quad(_ a: Int, _ b: Int, _ c: Int, _ d: Int) { triangles += [(a, b, c), (a, c, d)] }
        for i in 0..<4 {
            let j = (i + 1) % 4
            quad(i, j, j + 8, i + 8)
            quad(j + 4, i + 4, i + 12, j + 12)
            quad(i + 8, j + 8, j + 12, i + 12)
            quad(j, i, i + 4, j + 4)
        }
        return SurfaceMesh(vertices: rings.flatMap { $0 }, normals: [], triangles: triangles)
    }

    /// A closed n-sided prism along z (a disc for small heights): rim, caps fanned from their centres.
    private static func discMesh(sides: Int, radius: Float, halfHeight: Float) -> SurfaceMesh {
        var vertices = [F3(0, 0, -halfHeight), F3(0, 0, halfHeight)]
        for i in 0..<sides {
            let angle = Float(i) / Float(sides) * 2 * .pi
            vertices += [F3(radius * cos(angle), radius * sin(angle), -halfHeight),
                         F3(radius * cos(angle), radius * sin(angle), halfHeight)]
        }
        var triangles: [(Int, Int, Int)] = []
        for i in 0..<sides {
            let b0 = 2 + 2 * i, t0 = b0 + 1, b1 = 2 + 2 * ((i + 1) % sides), t1 = b1 + 1
            triangles += [(b0, b1, t1), (b0, t1, t0), (0, b1, b0), (1, t0, t1)]
        }
        return SurfaceMesh(vertices: vertices, normals: [], triangles: triangles)
    }

    /// Two mesh colliders: `a` static at its pose, `b` dynamic at its pose.
    private static func meshPair(
        _ name: String, _ a: MeshSDF, _ poseA: (F3, Quat), _ b: MeshSDF, _ poseB: (F3, Quat),
        surfaceMargin: Float = 0, margin: Float = 0.0005, velocityB: (linear: F3, angular: F3) = (.zero, .zero),
        speculativeGapMax: Float? = nil
    ) -> PhysicsScene {
        var scene = PhysicsScene(name: name)
        scene.settings.collisionMargin = margin
        scene.settings.speculativeContactGapMax = speculativeGapMax
        for (field, pose, density) in [(a, poseA, Float(0)), (b, poseB, Float(1))] {
            let body = scene.addBody(size: field.size, density: density, friction: 0.5, position: pose.0,
                                     rotation: pose.1, collisionEnabled: false)
            var collider = SceneCollider(body: body, meshSDF: field, friction: 0.5)
            collider.surfaceMargin = surfaceMargin
            scene.colliders.append(collider)
        }
        scene.bodies[1].velocity = velocityB.linear
        scene.bodies[1].angularVelocity = velocityB.angular
        return scene
    }

    static func meshPairScenes() throws -> [PhysicsScene] {
        let rotation: (Float, F3) -> Quat = CollisionTestSupport.rotation
        let meshes = try edgeFixtureMeshes()
        let star = try MeshSDF(mesh: XCTUnwrap(meshes["star_prism"]), maxResolution: 48, margin: 0.002)
        let bar = try MeshSDF(mesh: XCTUnwrap(meshes["grooved_bar"]), maxResolution: 40, margin: 0.002)
        let splitBox = try MeshSDF(mesh: XCTUnwrap(meshes["split_box"]), resolution: 32, padding: 0.003)
        let slab = try MeshSDF(mesh: boxMesh(F3(0.05, 0.05, 0.005)), maxResolution: 64, margin: 0.003)
        let cube = try MeshSDF(mesh: boxMesh(F3(repeating: 0.01)), maxResolution: 32, margin: 0.002)
        let tube = try MeshSDF(mesh: tubeMesh(), resolution: 40, padding: 0.01)
        let peg = try MeshSDF(mesh: boxMesh(F3(0.0147, 0.0146, 0.03)), maxResolution: 48, margin: 0.002)
        let fineSlab = try MeshSDF(mesh: boxMesh(F3(0.05, 0.05, 0.005)), maxResolution: 128, margin: 0.003)
        let disc = try MeshSDF(mesh: discMesh(sides: 64, radius: 0.02, halfHeight: 0.004), maxResolution: 64, margin: 0.003)
        let coarseSlab = try MeshSDF(mesh: boxMesh(F3(0.05, 0.05, 0.005)), maxResolution: 16, margin: 0.003)
        let smallDisc = try MeshSDF(mesh: discMesh(sides: 64, radius: 0.005, halfHeight: 0.002), maxResolution: 32, margin: 0.002)
        let finePeg = try MeshSDF(mesh: boxMesh(F3(0.0147, 0.0146, 0.03)), maxResolution: 96, margin: 0.005)
        let identity = CollisionTestSupport.identity
        // A cube's diagonal points down: the corner sits 0.4 mm into the slab's top face (z = 0).
        let cornerDown = (rotation(0.031, F3(0.2, 1, 0.1)) * Quat(from: normalize(F3(1, 1, 1)), to: F3(0, 0, -1)))
            .normalized
        let lowest = (0..<8).map { i in
            cornerDown.act(F3(i & 1 == 0 ? -0.01 : 0.01, i & 2 == 0 ? -0.01 : 0.01, i & 4 == 0 ? -0.01 : 0.01)).z
        }.min()!
        return [
            // The star prism (z in [0, 0.01]) pressed 0.4 mm into the grooved bar's top (z = 0.03).
            meshPair("star on grooved bar", bar, (F3(0, 0, -0.015), identity),
                     star, (F3(0.0013, -0.0007, 0.0096 - 0.005), rotation(0.021, F3(1, 0.4, 0)))),
            // The split box lying on the star prism's top face (z = 0.01) with a tilt, 0.3 mm deep.
            meshPair("split box on star", star, (F3(0, 0, -0.005), identity),
                     splitBox, (F3(0.0011, 0.0006, 0.015), rotation(0.043, F3(0.3, -1, 0))), surfaceMargin: 0.0002),
            meshPair("tilted box on a corner", slab, (F3(0, 0, -0.005), identity),
                     cube, (F3(0.0007, -0.0004, -0.0004 - lowest), cornerDown)),
            // Two tubes crossed at a quarter turn: deep interpenetration on both sides of each opening.
            meshPair("interpenetrating tubes", tube, (.zero, identity),
                     tube, (F3(0.0009, -0.0012, 0.0004), (rotation(.pi / 2, F3(0, 1, 0)) * rotation(0.05, F3(1, 0, 1))).normalized),
                     margin: 0.001),
            // A square peg in the tube's hole, tilted against opposite walls.
            meshPair("peg in a hole", tube, (.zero, identity),
                     peg, (F3(0.0002, 0.0001, 0.012), rotation(0.012, F3(1, 0.3, 0))), surfaceMargin: 0.0001),
            // A finely divided disc tilted on a finely cooked slab: many rim candidates in one normal
            // bin, and a reach past the slab's voxel radius, so the slot ranks decide the winners.
            meshPair("tilted disc on a slab", fineSlab, (F3(0, 0, -0.005), identity),
                     disc, (F3(0.0004, -0.0003, 0.004 - 0.0003 + 0.02 * sin(0.04)), rotation(0.04, F3(0.2, 1, 0))),
                     surfaceMargin: 0.00005, margin: 0.002),
            // A small 64-sided disc 0.2 mm above the tube's top, across the rim of its hole. The rim
            // edges (0.5 mm) are short against the search precision (the 2 mm surface margins, at
            // most the tube's voxel radius), so they take the search without the golden pair, which
            // would pick other points where they cross the hole's rim.
            meshPair("small disc, short rim edges", tube, (.zero, identity),
                     smallDisc, (F3(0.013, 0.0013, 0.022 + 0.0002 + 0.005 * sin(0.05)), rotation(0.05, F3(1, 0.3, 0))),
                     surfaceMargin: 0.001),
            // A predicted pair: the disc falls and spins, so the reach is its closing bound over the
            // step (relative speed plus spin times bounding radius), between the gaps and the cap.
            // On the slab's coarse field the rim edges within a wider reach would be inner and take
            // spatial slots from the contacts kept, so the winners change with the reach.
            meshPair("tilted disc, predicted", coarseSlab, (F3(0, 0, -0.005), identity),
                     disc, (F3(0.0004, -0.0003, 0.004 - 0.0003 + 0.02 * sin(0.07)), rotation(0.07, F3(0.2, 1, 0))),
                     velocityB: (F3(0.003, 0, -0.07), F3(0.3, -0.2, 0.1)), speculativeGapMax: 0.006),
            // A reach past the tube's voxel radius: candidates beyond it compete only for spatial slots.
            meshPair("peg in a hole, wide reach", tube, (.zero, identity),
                     finePeg, (F3(-0.0003, 0.0002, 0.011), rotation(0.009, F3(0.4, -1, 0))), margin: 0.004),
        ]
    }

    func testMeshPairsAgreeOnEveryContact() throws {
        try CollisionTestSupport.requireMetal()
        var failures: [String] = []
        for authored in try Self.meshPairScenes() {
            for reversed in [false, true] {
                var scene = authored
                if reversed { scene.colliders.reverse() }
                let name = "\(scene.name)\(reversed ? " (reversed)" : "")"
                let cpu = CollisionTestSupport.world(try CollisionTestSupport.cpuContacts(scene, capacity: 1024), scene: scene)
                let gpu = CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene, capacity: 1024), scene: scene)
                func key(_ c: WorldContact) -> SIMD3<Int32> { SIMD3(c.shapeA, c.shapeB, c.feature) }
                let cpuKeys = Dictionary(cpu.map { (key($0), $0) }, uniquingKeysWith: { a, _ in a })
                let gpuKeys = Dictionary(gpu.map { (key($0), $0) }, uniquingKeysWith: { a, _ in a })
                if gpu.isEmpty { failures.append("\(name): no Metal contacts") }
                if cpuKeys.count != cpu.count || gpuKeys.count != gpu.count {
                    failures.append("\(name): repeated feature keys (cpu \(cpu.count), metal \(gpu.count))")
                }
                let onlyCPU = Set(cpuKeys.keys).subtracting(gpuKeys.keys).map(\.z).sorted()
                let onlyGPU = Set(gpuKeys.keys).subtracting(cpuKeys.keys).map(\.z).sorted()
                if !onlyCPU.isEmpty || !onlyGPU.isEmpty {
                    failures.append("\(name): \(cpu.count) cpu / \(gpu.count) metal contacts; only cpu \(onlyCPU), only metal \(onlyGPU)")
                }
                var point: Float = 0, normal: Float = 0
                for (k, c) in cpuKeys {
                    guard let g = gpuKeys[k] else { continue }
                    point = max(point, simd_distance(c.pointA, g.pointA), simd_distance(c.pointB, g.pointB))
                    normal = max(normal, simd_length(c.normal - g.normal))
                }
                if point > 2e-5 { failures.append("\(name): witnesses differ by \(point) m") }
                if normal > 1e-3 { failures.append("\(name): normals differ by \(normal)") }
            }
        }
        XCTAssertTrue(failures.isEmpty, "\n" + failures.joined(separator: "\n"))
    }

    func testZeroGapCylinderOnPlaneAndBoxFaceSpreadsSupportContacts() throws {
        try CollisionTestSupport.requireMetal()
        let radius: Float = 0.05
        let halfHeight: Float = 0.05
        let cylinderVertices = CollisionTestSupport.prismHull(
            sides: 24, radius: radius, halfHeight: halfHeight)

        for tiltDegrees in [Float(0.05), 0.2] {
            let tilt = tiltDegrees * .pi / 180
            let rotation = Quat(angle: tilt, axis: F3(0, 1, 0))
            // Sink slightly so every bottom rim vertex lies at or below z = 0 with gap == 0.
            let centerZ = halfHeight * cos(tilt) - radius * sin(tilt) - 5e-4

            // Infinite plane support (both CPU and GPU must spread contacts around the rim).
            var planeScene = PhysicsScene(name: "zero-gap-cylinder-plane-\(tiltDegrees)")
            planeScene.settings.collisionMargin = 0
            planeScene.addBody(size: F3(1, 1, 0.1), density: 0, friction: 0.5, position: .zero)
            planeScene.colliders[0].isInfinitePlane = true
            planeScene.colliders[0].contactGap = 0
            let planeBody = planeScene.addBody(
                size: F3(repeating: 2 * radius), density: 500, friction: 0.5,
                position: F3(0, 0, centerZ), rotation: rotation, collisionEnabled: false)
            planeScene.addConvexCollider(body: planeBody, vertices: cylinderVertices)
            planeScene.colliders[1].contactGap = 0

            for (label, records) in [
                ("cpu-plane", try CollisionTestSupport.cpuContacts(planeScene)),
                ("gpu-plane", try CollisionTestSupport.gpuContacts(planeScene)),
            ] {
                let contacts = CollisionTestSupport.world(records, scene: planeScene)
                XCTAssertEqual(contacts.count, 4, "\(label) tilt \(tiltDegrees) deg")
                let xs = contacts.map { 0.5 * ($0.pointA.x + $0.pointB.x) }
                let ys = contacts.map { 0.5 * ($0.pointA.y + $0.pointB.y) }
                XCTAssertLessThan(xs.min() ?? 0, -0.5 * radius, "\(label) tilt \(tiltDegrees) deg clustered on +x")
                XCTAssertGreaterThan(xs.max() ?? 0, 0.5 * radius, "\(label) tilt \(tiltDegrees) deg clustered on -x")
                XCTAssertLessThan(ys.min() ?? 0, -0.5 * radius, "\(label) tilt \(tiltDegrees) deg clustered on +y")
                XCTAssertGreaterThan(ys.max() ?? 0, 0.5 * radius, "\(label) tilt \(tiltDegrees) deg clustered on -y")
            }

            // Static box face support (GPU hull_on_plane path with gravity opposing the face normal).
            var boxScene = PhysicsScene(name: "zero-gap-cylinder-box-\(tiltDegrees)")
            boxScene.settings.collisionMargin = 0
            boxScene.addBody(size: F3(2, 2, 0.2), density: 0, friction: 0.5, position: F3(0, 0, -0.1))
            boxScene.colliders[0].contactGap = 0
            let boxBody = boxScene.addBody(
                size: F3(repeating: 2 * radius), density: 500, friction: 0.5,
                position: F3(0, 0, centerZ), rotation: rotation, collisionEnabled: false)
            boxScene.addConvexCollider(body: boxBody, vertices: cylinderVertices)
            boxScene.colliders[1].contactGap = 0

            let boxContacts = CollisionTestSupport.world(
                try CollisionTestSupport.gpuContacts(boxScene), scene: boxScene)
            XCTAssertEqual(boxContacts.count, 4, "gpu-box tilt \(tiltDegrees) deg")
            let xs = boxContacts.map { 0.5 * ($0.pointA.x + $0.pointB.x) }
            let ys = boxContacts.map { 0.5 * ($0.pointA.y + $0.pointB.y) }
            XCTAssertLessThan(xs.min() ?? 0, -0.5 * radius, "gpu-box tilt \(tiltDegrees) deg clustered on +x")
            XCTAssertGreaterThan(xs.max() ?? 0, 0.5 * radius, "gpu-box tilt \(tiltDegrees) deg clustered on -x")
            XCTAssertLessThan(ys.min() ?? 0, -0.5 * radius, "gpu-box tilt \(tiltDegrees) deg clustered on +y")
            XCTAssertGreaterThan(ys.max() ?? 0, 0.5 * radius, "gpu-box tilt \(tiltDegrees) deg clustered on -y")
        }

        // Strongly tilted rim must still keep contacts near the deepest edge.
        let steepTilt: Float = 15 * .pi / 180
        let steepRotation = Quat(angle: steepTilt, axis: F3(0, 1, 0))
        let lowestZ = -(halfHeight * cos(steepTilt) + radius * sin(steepTilt))
        var steepScene = PhysicsScene(name: "steep-cylinder-plane")
        steepScene.settings.collisionMargin = 0.01
        steepScene.addBody(size: F3(1, 1, 0.1), density: 0, friction: 0.5, position: .zero)
        steepScene.colliders[0].isInfinitePlane = true
        steepScene.colliders[0].contactGap = 0.005
        let steepBody = steepScene.addBody(
            size: F3(repeating: 2 * radius), density: 500, friction: 0.5,
            position: F3(0, 0, -lowestZ - 5e-4), rotation: steepRotation, collisionEnabled: false)
        steepScene.addConvexCollider(body: steepBody, vertices: cylinderVertices)
        steepScene.colliders[1].contactGap = 0.005

        for (label, records) in [
            ("cpu-steep", try CollisionTestSupport.cpuContacts(steepScene)),
            ("gpu-steep", try CollisionTestSupport.gpuContacts(steepScene)),
        ] {
            let contacts = CollisionTestSupport.world(records, scene: steepScene)
            XCTAssertFalse(contacts.isEmpty, label)
            let deepest = try XCTUnwrap(contacts.max(by: { $0.depth < $1.depth }))
            XCTAssertEqual(deepest.depth, 5e-4, accuracy: 2e-4, label)
            // Rotating +15 deg about +Y tilts the +x rim downward; every contact must stay there.
            for c in contacts {
                let midX = 0.5 * (c.pointA.x + c.pointB.x)
                XCTAssertGreaterThan(midX, 0, "\(label) contact jumped to raised rim: x=\(midX)")
            }
        }
    }
}

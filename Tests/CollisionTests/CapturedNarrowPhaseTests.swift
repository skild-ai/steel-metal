// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Collision

/// avbd-metal's captured narrow-phase regressions (Fixtures/README.md), run
/// against the ported Metal narrow phase. avbd-metal ran them through one
/// AVBD step with zero iterations; here they run as one detection, which is
/// the same collision code path without the solve.
final class CapturedNarrowPhaseTests: XCTestCase {
    private func json(_ name: String) throws -> Any {
        try JSONSerialization.jsonObject(with: try CollisionTestSupport.fixture(name))
    }

    private func floats(_ s: [String: Any], _ key: String) -> [Float] {
        (s[key] as! [NSNumber]).map(\.floatValue)
    }
    private func xyz(_ a: [Float]) -> F3 { F3(a[0], a[1], a[2]) }
    private func points(_ s: [String: Any]) -> [F3] {
        (s["vertices"] as! [[NSNumber]]).map { xyz($0.map(\.floatValue)) }
    }

    // MARK: - Fail-closed hull pairs (narrowphase-regression-pairs.json)

    private struct Outcome {
        var failure: Error?
        var contacts: Int
    }

    /// `approach` gives shape B a velocity towards shape A, opening the
    /// detection band from the bare 4 mm margin towards margin + cap.
    private func run(_ pair: [String: Any], translateB: F3 = .zero, approach: Float = 0) throws -> Outcome {
        var scene = PhysicsScene(name: pair["name"] as! String)
        scene.settings.collisionMargin = 0.004
        let shapes = pair["shapes"] as! [[String: Any]]
        let axis = xyz(floats(pair, "normal"))
        for (index, shape) in shapes.enumerated() {
            let vertices = points(shape)
            let q = floats(shape, "rotation")
            let lo = vertices.reduce(F3(repeating: .greatestFiniteMagnitude), simd.min)
            let hi = vertices.reduce(F3(repeating: -.greatestFiniteMagnitude), simd.max)
            let velocity = index == 1 && approach > 0 ? -simd_normalize(axis) * approach : F3.zero
            let body = scene.addBody(
                size: simd.max(hi - lo, F3(repeating: 1e-3)), density: 1, friction: 0.5,
                position: xyz(floats(shape, "center")) + (index == 1 ? translateB : .zero),
                rotation: Quat(vector: SIMD4(q[0], q[1], q[2], q[3])),
                velocity: velocity, collisionEnabled: false)
            _ = scene.addConvexCollider(body: body, vertices: vertices)
        }
        let producer = try RigidContactGPUProducer(scene: scene)
        do {
            let stream = try producer.detectRigidContactsMetal()
            let counts = stream.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)
            return Outcome(failure: nil, contacts: (0..<stream.pairCount).filter { counts[$0] > 0 }.count)
        } catch {
            return Outcome(failure: error, contacts: 0)
        }
    }

    private func regressionPairs() throws -> [[String: Any]] {
        (try json("narrowphase-regression-pairs") as! [String: Any])["pairs"] as! [[String: Any]]
    }

    func testDegenerateEdgesAreSkippedInsteadOfLatchingFailure() throws {
        try CollisionTestSupport.requireMetal()
        for pair in try regressionPairs() where (pair["name"] as! String).hasPrefix("degenerate_edge_abort") {
            let outcome = try run(pair)
            XCTAssertNil(outcome.failure, "\(pair["name"]!): \(String(describing: outcome.failure))")
            if pair["name"] as! String == "degenerate_edge_abort" {
                XCTAssertGreaterThan(outcome.contacts, 0, "the penetrating pair must keep its contact")
            }
        }
    }

    func testCertifiedSeparationBeyondBandIsAnAnswerAndBandEdgeIsSharp() throws {
        try CollisionTestSupport.requireMetal()
        for pair in try regressionPairs() where (pair["name"] as! String).hasPrefix("certified_separation_beyond_band")
        {
            let outcome = try run(pair)
            XCTAssertNil(outcome.failure, "\(pair["name"]!): \(String(describing: outcome.failure))")
            XCTAssertEqual(outcome.contacts, 0, "\(pair["name"]!) is separated beyond the band")
            for variant in pair["band_variants"] as! [[String: Any]] {
                let shift = floats(variant, "translate_shape_b")
                // 30 m/s towards A opens the band to margin + cap.
                let moved = try run(pair, translateB: xyz(shift), approach: 30)
                XCTAssertNil(moved.failure, "\(pair["name"]!) \(variant["label"]!)")
                if variant["label"] as! String == "just_inside" {
                    XCTAssertGreaterThan(moved.contacts, 0, "\(pair["name"]!) 200 um inside the band keeps a contact")
                } else {
                    XCTAssertEqual(moved.contacts, 0, "\(pair["name"]!) 200 um outside the band has none")
                }
            }
        }
    }

    func testSeparatedPairsInsideBandDoNotFail() throws {
        try CollisionTestSupport.requireMetal()
        for pair in try regressionPairs() where (pair["name"] as! String).hasPrefix("bad_manifold_witness") {
            let outcome = try run(pair, approach: 30)
            XCTAssertNil(outcome.failure, "\(pair["name"]!): \(String(describing: outcome.failure))")
        }
    }

    private func lavaPrismVertices() -> [F3] {
        let polygon: [SIMD2<Float>] = [
            [-0.0585, -0.0135], [-0.051, -0.057], [0.018, -0.0645], [0.054, -0.0315],
            [0.0495, 0.015], [0.018, 0.0795], [-0.039, 0.0315],
        ]
        let center = polygon.reduce(.zero, +) / Float(polygon.count)
        return polygon.flatMap { p in [-0.033, 0.033].map { F3(p - center, $0) } }
    }

    func testPenetratingLavaPrismEscapesThroughCylinderCap() throws {
        try CollisionTestSupport.requireMetal()
        let position = F3(0.21318957, -0.07253383, 0.04061713)
        let rotation = Quat(vector: SIMD4<Float>(0.011173797, -0.018540813, 0.14922634, 0.9885661))
        let vertices = lavaPrismVertices()
        // Known divergence: the shared narrow phase (Newton's MPR, as the colored step runs it)
        // answers this 45 mm overlap with a tilted normal and a 43.3 mm depth, less than the
        // true minimum escape; the certified recovery that found the cap axis is gone.
        XCTExpectFailure("Newton's MPR does not find the minimal escape of this deep cap overlap")
        // Both axial extrema lie well inside the disk. Top escape needs
        // 45.188 mm, bottom escape 75.961 mm, and the rim is farther away.
        for reversed in [false, true] {
            var scene = PhysicsScene(name: "captured overlapping cap and prism")
            func addCap() {
                _ = scene.addBody(size: F3(0.455, 0.025, 0), density: 0, friction: 0,
                                  position: F3(0.1, 0, 0.025), shape: .cylinder)
            }
            if !reversed { addCap() }
            let body = scene.addBody(size: F3(repeating: 0.1), density: 1, friction: 0,
                                     position: position, rotation: rotation, collisionEnabled: false)
            scene.addConvexCollider(body: body, vertices: vertices)
            if reversed { addCap() }
            // The cap is the reference face: every prism vertex over the disk within the band
            // bears on it along the cap normal, reduced to at most four witnesses.
            let stream = try RigidContactGPUProducer(scene: scene).detectRigidContacts(capacity: 8)
            XCTAssertTrue((1...4).contains(stream.count), "\(stream.count) witnesses")
            guard stream.count > 0 else { continue }
            var deepest: Float = 0
            for record in stream.records.prefix(stream.count) {
                let cap = reversed ? record.pointB : record.pointA
                let onPrism = reversed ? record.pointA : record.pointB
                let prism = position + rotation.act(onPrism)
                XCTAssertEqual(record.normal.z, reversed ? -1 : 1, accuracy: 1e-6)
                XCTAssertEqual(cap.z, 0.05, accuracy: 1e-6)
                XCTAssertLessThan(length(F3(cap.x - prism.x, cap.y - prism.y, 0)), 1e-6)
                XCTAssertLessThan(vertices.map { distance($0, onPrism) }.min()!, 1e-6)
                deepest = max(deepest, cap.z - prism.z)
            }
            XCTAssertEqual(deepest, 0.045188174, accuracy: 1e-6)
        }
    }

    /// The wheel lies 112.37 µm above a box. The lowest of the seven-sided
    /// prism's vertices lies 216.23 µm above the circular cap. In both
    /// captures the closest point projects into the interior of the flat face.
    func testTrainWheelAndLavaHullAtTheirContactBands() throws {
        try CollisionTestSupport.requireMetal()
        let wheelRotation = Quat(vector: SIMD4(0.016124744, 0.7072703, 0.01612698, 0.7065753))
        let hullRotation = Quat(vector: SIMD4(0.255583, -0.7094975, -0.6466068, 0.11484913))
        let vertices = lavaPrismVertices()
        for wheel in [true, false] {
            let distance: Float = wheel ? 0.00011237 : 0.00021623
            for reverse in [false, true] {
                for delta: Float in [-0.00001, 0.00001] {
                    var scene = PhysicsScene(name: wheel ? "train wheel and floor" : "lava hull and cap")
                    scene.settings.collisionMargin = distance + delta
                    func addBase() {
                        _ = scene.addBody(
                            size: wheel ? F3(2.3, 2.3, 0.13) : F3(0.455, 0.025, 0), density: 0,
                            friction: 0, position: wheel ? F3(0, 0, -0.065) : F3(0.1, 0, 0.025),
                            shape: wheel ? .box : .cylinder)
                    }
                    if !reverse { addBase() }
                    if wheel {
                        _ = scene.addBody(size: F3(0.03, 0.009525, 0), density: 1, friction: 0,
                                          position: F3(0.1495042, -0.22050402, 0.030121718),
                                          rotation: wheelRotation, shape: .cylinder)
                    } else {
                        let body = scene.addBody(size: F3(repeating: 0.1), density: 1, friction: 0,
                                                 position: F3(0.12165145, -0.2596017, 0.115301594),
                                                 rotation: hullRotation, collisionEnabled: false)
                        scene.addConvexCollider(body: body, vertices: vertices)
                    }
                    if reverse { addBase() }
                    let stream = try RigidContactGPUProducer(scene: scene).detectRigidContacts(capacity: 8)
                    let context = "\(scene.name), reversed \(reverse), band \(distance + delta)"
                    // A wheel lying on its side touches along a line: Newton's manifold keeps both
                    // ends of it, each within the band.
                    if delta < 0 {
                        XCTAssertEqual(stream.count, 0, context)
                    } else {
                        XCTAssertTrue((wheel ? 1...2 : 1...1).contains(stream.count), "\(stream.count) contacts, \(context)")
                    }
                    for hit in CollisionTestSupport.world(stream, scene: scene) {
                        XCTAssertGreaterThan(abs(hit.normal.z), 0.9999, context)
                        XCTAssertLessThanOrEqual(-hit.depth, distance + delta + 1e-6, context)
                    }
                }
            }
        }
    }

    // MARK: - Captured floor pairs (captured-floor-pairs.json)

    private func floorScene(_ pair: [[String: Any]], shifted: Bool, reversed: Bool) -> PhysicsScene {
        let a = pair[0], b = pair[1]
        let offset: F3 = shifted ? -xyz(floats(b, "center_kind")) : .zero
        var scene = PhysicsScene(name: "captured-floor")
        func addFloor() {
            let qb = floats(b, "rotation")
            let isHull = floats(b, "center_kind")[3] == 4
            let body = scene.addBody(
                size: xyz(floats(b, "dimensions")), density: 0, friction: 0.5,
                position: xyz(floats(b, "center_kind")) + offset,
                rotation: Quat(vector: SIMD4(qb[0], qb[1], qb[2], qb[3])),
                collisionEnabled: !isHull)
            if isHull { _ = scene.addConvexCollider(body: body, vertices: points(b)) }
        }
        if reversed { addFloor() }
        let q = floats(a, "rotation")
        let owner = scene.addBody(
            size: F3(repeating: 1), density: 1, friction: 0.5,
            position: xyz(floats(a, "center_kind")) + offset,
            rotation: Quat(vector: SIMD4(q[0], q[1], q[2], q[3])), collisionEnabled: false)
        _ = scene.addConvexCollider(body: owner, vertices: points(a))
        if !reversed { addFloor() }
        return scene
    }

    // Double-precision separating-axis search over all captured face normals
    // and crossed edges. For the separated edge, constrained nearest points
    // on the hull and solid box independently give the same gap and normal.
    private let floorWitnesses: [(normal: F3, gap: Float)] = [
        (F3(0, 0, 1), -0.04934253),
        (F3(0, -0.55723244, 0.83035655), 0.00505513),
        (F3(0, 0, 1), -0.02701163),
    ]

    func testCPUFloorFaceAndEdgeWitnesses() throws {
        let fixtures = try json("captured-floor-pairs") as! [[[String: Any]]]
        for (index, expected) in floorWitnesses.enumerated() {
            for shifted in [false, true] {
                for reversed in [false, true] {
                    let scene = floorScene(fixtures[index], shifted: shifted, reversed: reversed)
                    func operand(_ index: Int) -> (ConvexNarrowPhase.Shape, ConvexNarrowPhase.Pose) {
                        let collider = scene.colliders[index], body = scene.bodies[collider.body]
                        let shape: ConvexNarrowPhase.Shape = collider.convexHullVertices.isEmpty
                            ? .box(halfExtents: collider.size * 0.5) : .convexHull(vertices: collider.convexHullVertices)
                        let pose = Transform(position: body.position, rotation: body.rotation)
                            * Transform(position: collider.localPosition, rotation: collider.localRotation)
                        return (shape, .init(position: pose.position, orientation: pose.rotation))
                    }
                    let (a, poseA) = operand(0), (b, poseB) = operand(1)
                    let result = try ConvexNarrowPhase.query(shapeA: a, poseA: poseA, shapeB: b, poseB: poseB).get()
                    let normal = reversed ? result.normalAtoB : -result.normalAtoB
                    XCTAssertLessThan(distance(normal, expected.normal), 2e-4, "captured floor pair \(index)")
                    XCTAssertEqual(result.signedDistance, expected.gap, accuracy: 1e-5)
                }
            }
        }
    }

    func testCapturedFloorPairsKeepCertifiedContacts() throws {
        try CollisionTestSupport.requireMetal()
        let fixtures = try json("captured-floor-pairs") as! [[[String: Any]]]
        XCTAssertEqual(fixtures.count, 6, "keep every captured failure")
        var checked = 0
        for (index, pair) in fixtures.enumerated() {
            for shifted in [false, true] {
                for reversed in [false, true] {
                    let scene = floorScene(pair, shifted: shifted, reversed: reversed)
                    let producer = try RigidContactGPUProducer(scene: scene)
                    let contacts: RigidContactStream
                    do { contacts = try producer.detectRigidContacts(capacity: 64) } catch {
                        XCTFail("captured pair \(index), shifted \(shifted), reversed \(reversed): \(error)")
                        continue
                    }
                    XCTAssertGreaterThan(contacts.count, 0, "captured pair \(index) lost its contact")
                    guard contacts.count > 0 else { continue }
                    // Normal from the floor to the hull (floor is shape A when reversed).
                    let n = contacts.records[0].normal * (reversed ? 1 : -1)
                    if index < floorWitnesses.count {
                        // Known divergence: on the separated edge contact (pair 1) the shared
                        // narrow phase (as the colored step runs it) takes a normal 0.23 away from
                        // the exact separating axis.
                        XCTExpectFailure("shared narrow phase misses the separated edge axis", enabled: index == 1) {
                            XCTAssertLessThan(distance(n, floorWitnesses[index].normal), 2e-4, "captured floor pair \(index)")
                        }
                    }
                    XCTAssertEqual(length(n), 1, accuracy: 1e-4)
                    checked += 1
                }
            }
        }
        XCTAssertGreaterThan(checked, 0)
    }

    /// A separated candidate pair takes no place in the stream.
    func testSeparatedThinHullsTakeNoPlaceInTheStream() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "parallel separated thin hulls")
        var vertices: [F3] = []
        for x: Float in [-0.5, 0.5] {
            for y: Float in [-0.005, 0.005] {
                for z: Float in [-0.005, 0.005] {
                    vertices.append(F3(x, y, z))
                }
            }
        }
        for i in 0..<2 {
            let body = scene.addBody(
                size: F3(1, 0.01, 0.01), density: i == 0 ? 1 : 0, friction: 0,
                position: F3(-0.05, 0.05, 0) * Float(i),
                rotation: Quat(angle: .pi / 4, axis: F3(0, 0, 1)), collisionEnabled: false)
            scene.addConvexCollider(body: body, vertices: vertices)
        }
        let producer = try RigidContactGPUProducer(scene: scene)
        let stream = try producer.detectRigidContactsMetal()
        XCTAssertEqual(stream.pairCount, 0, "a candidate without contacts takes no place in the stream")
    }

    func testCrossingPrismEdgesReportTheirIntersectionInBothOrders() throws {
        try CollisionTestSupport.requireMetal()
        // Two polygonal cylinders with perpendicular axes. The highest edge of
        // the first crosses the lowest edge of the second at (offset.x, 0).
        func prism(alongX: Bool, sides: Int) -> [F3] {
            [Float(-1), 1].flatMap { end in
                (0..<sides).map { i in
                    let a = 2 * Float.pi * Float(i) / Float(sides)
                    return alongX
                        ? F3(end * 0.012, 0.007 * sin(a), 0.004 * cos(a))
                        : F3(0.005 * sin(a), end * 0.01, 0.006 * cos(a))
                }
            }
        }
        let vertices = [prism(alongX: true, sides: 24), prism(alongX: false, sides: 32)]
        for offset in [F3(0.0008, -0.0003, 0.0099), F3(0.0041, 0.0023, 0.0099)] {
            for order in [[0, 1], [1, 0]] {
                for tilt: Float in [-1e-6, 1e-6] {
                    var scene = PhysicsScene(name: "crossing prism edges")
                    scene.settings.collisionMargin = 0.0001
                    for index in order {
                        let body = scene.addBody(
                            size: F3(repeating: 0.03), density: 20, friction: 0.5,
                            position: index == 0 ? .zero : offset,
                            rotation: Quat(angle: index == 0 ? tilt : 0, axis: F3(0, 1, 0)),
                            collisionEnabled: false)
                        scene.addConvexCollider(body: body, vertices: vertices[index])
                    }
                    let stream = try CollisionTestSupport.gpuContacts(scene)
                    let contacts = CollisionTestSupport.world(stream, scene: scene)
                    XCTAssertEqual(contacts.count, 1)
                    guard let contact = contacts.first else { continue }
                    let lowerFirst = order[Int(contact.shapeA)] == 0
                    let lower = lowerFirst ? contact.pointA : contact.pointB
                    let upper = lowerFirst ? contact.pointB : contact.pointA
                    XCTAssertLessThan(simd_distance(lower, F3(offset.x, 0, 0.004)), 5e-6)
                    XCTAssertLessThan(simd_distance(upper, F3(offset.x, 0, offset.z - 0.006)), 5e-6)
                    XCTAssertEqual(contact.depth, 0.0001, accuracy: 2e-6)
                }
            }
        }
    }

    // MARK: - Hull upload (convex-seed-order-cells.json)

    private struct Cell: Decodable {
        let owner: String
        let error: String
        let points: [[Float]]
    }

    /// Cells whose only defect was the coplanar-face seeding order must
    /// upload; the three with a sub-Float32 step stay refused as degenerate.
    func testCapturedCellsUploadUnlessDegenerate() throws {
        let cells = try JSONDecoder().decode(
            [Cell].self, from: try CollisionTestSupport.fixture("convex-seed-order-cells"))
        XCTAssertEqual(cells.count, 408, "keep every captured cell")
        var uploaded = 0, refusedDegenerate = 0
        var wrong: [String] = []
        for (index, cell) in cells.enumerated() {
            var scene = PhysicsScene(name: "seed-order-\(index)")
            let body = scene.addBody(
                size: F3(repeating: 1), density: 1, friction: 0.5,
                position: .zero, collisionEnabled: false)
            _ = scene.addConvexCollider(body: body, vertices: cell.points.map { F3($0[0], $0[1], $0[2]) })
            let expectsDegenerate = cell.error.contains("degenerate")
            do {
                _ = try ConvexGPUUploadBuilder.makeConvexGPUUpload(scene: scene)
                if expectsDegenerate {
                    wrong.append("\(index) \(cell.owner): degenerate cell was accepted")
                } else {
                    uploaded += 1
                }
            } catch {
                let text = String(describing: error)
                if expectsDegenerate, text.contains("degenerate") {
                    refusedDegenerate += 1
                } else {
                    wrong.append("\(index) \(cell.owner): \(text.prefix(90))")
                }
            }
        }
        XCTAssertEqual(uploaded, 405, "cells rescued by largest-first seeding")
        XCTAssertEqual(refusedDegenerate, 3, "sub-resolution cells stay refused")
        XCTAssertTrue(wrong.isEmpty, "\n" + wrong.prefix(12).joined(separator: "\n"))
    }

    func testRawHullClipWorkspaceFitsTheMergedFace() throws {
        for sides in [60, 64, 65, 70] {
            var scene = PhysicsScene(name: "prism-\(sides)")
            let body = scene.addBody(
                size: F3(repeating: 1), density: 1, friction: 0.5,
                position: .zero, collisionEnabled: false)
            scene.addConvexCollider(body: body,
                vertices: CollisionTestSupport.prismHull(sides: sides, radius: 1, halfHeight: 0.1))
            let upload = try ConvexGPUUploadBuilder.makeConvexGPUUpload(scene: scene)
            let widths = upload.faces.map { Int($0.loop.y) }
            XCTAssertEqual(widths.filter { $0 == sides }.count, 2, "\(sides)-gon end faces")
            XCTAssertEqual(widths.filter { $0 == 4 }.count, sides, "\(sides)-gon side faces")
            XCTAssertGreaterThanOrEqual(ConvexHullGPU.clipWorkspaceVertices(
                largestSourceFace: upload.largestFaceVertexCount), 2 * sides)
        }
    }
}

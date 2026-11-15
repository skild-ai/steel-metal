import XCTest
import Metal
import simd
import SteelCore
@testable import SteelCollision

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

    func testCapturedFloorPairsKeepCertifiedContacts() throws {
        try CollisionTestSupport.requireMetal()
        let fixtures = try json("captured-floor-pairs") as! [[[String: Any]]]
        XCTAssertEqual(fixtures.count, 6, "keep every captured failure")
        var searched = 0, pruned = 0, tested = 0, checked = 0
        for (index, pair) in fixtures.enumerated() {
            let vertexCounts = pair.map { ($0["vertices"] as! [[NSNumber]]).count }
            // Like avbd-metal, pairs above the runtime hull limit are skipped.
            if vertexCounts.contains(where: { $0 > ConvexAssetLimits.maximumVerticesPerHull }) { continue }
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
                    if index < 3 { XCTAssertGreaterThan(n.z, 0.6, "the floor pushes the hull upward") }
                    XCTAssertEqual(length(n), 1, accuracy: 1e-4)
                    let stats = producer.lastConvexQueryStatistics
                    XCTAssertEqual(stats.failures, 0, "captured pair \(index)")
                    XCTAssertEqual(
                        stats.mprAccepted + stats.gjkSeparated + stats.boundsSeparated + stats.recovered,
                        1, "the single hull pair resolves at exactly one stage: \(stats)")
                    if !shifted && !reversed {
                        searched += stats.satQueries
                        pruned += stats.satEdgePairsPruned
                        tested += stats.satEdgeAxesTested
                    }
                    checked += 1
                }
            }
        }
        XCTAssertGreaterThan(checked, 0)
        // Gauss-map pruning removes most edge pairs of the complete search.
        if searched > 0 {
            XCTAssertGreaterThan(pruned, 0)
            XCTAssertLessThan(tested, pruned, "tested \(tested), pruned \(pruned)")
        }
    }

    /// Oriented-bounds rejection counts in the resolution statistics.
    func testOrientedBoundsRejectionRemainsInCandidateAccounting() throws {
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
        XCTAssertEqual(stream.pairCount, 1, "world AABBs overlap and must reach the narrow phase")
        let stats = producer.lastConvexQueryStatistics
        XCTAssertEqual(stats.boundsSeparated, 1)
        XCTAssertEqual(stats.mprAccepted + stats.gjkSeparated + stats.boundsSeparated + stats.recovered, 1)
        XCTAssertEqual(stream.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)[0], 0)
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

    /// The face-size limit applies to merged faces: a 64-gon prism top
    /// uploads, a 65-gon top is refused.
    func testMergedFaceLimitIsEvaluatedOnMergedFaces() throws {
        for (sides, shouldUpload) in [(60, true), (64, true), (65, false), (70, false)] {
            var scene = PhysicsScene(name: "prism-\(sides)")
            let body = scene.addBody(
                size: F3(repeating: 1), density: 1, friction: 0.5,
                position: .zero, collisionEnabled: false)
            _ = scene.addConvexCollider(
                body: body,
                vertices: CollisionTestSupport.prismHull(
                    sides: sides, radius: 1, halfHeight: 0.1))
            let uploaded = (try? ConvexGPUUploadBuilder.makeConvexGPUUpload(scene: scene)) != nil
            XCTAssertEqual(uploaded, shouldUpload, "\(sides)-gon prism")
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import SteelCore
@testable import SteelCollision

/// Closed-form checks of the narrow phase, each run on both producers.
final class AnalyticContactTests: XCTestCase {
    private func both(_ scene: PhysicsScene) throws -> [(String, [WorldContact])] {
        try CollisionTestSupport.requireMetal()
        return [
            ("cpu", CollisionTestSupport.world(try CollisionTestSupport.cpuContacts(scene), scene: scene)),
            ("metal", CollisionTestSupport.world(try CollisionTestSupport.gpuContacts(scene), scene: scene)),
        ]
    }

    func testRoundSupportsAndSignedMarginsInBothShapeOrders() throws {
        try CollisionTestSupport.requireMetal()
        for shape in [BodyShape.sphere, .capsule] {
            for roundFirst in [false, true] {
                let halfSegment: Float = shape == .capsule ? 0.2 : 0
                let radius: Float = 0.1
                let offset = F3(0.07, -0.02, 0)
                var scene = PhysicsScene(name: "round-support")
                if !roundFirst { CollisionTestSupport.addGround(&scene) }
                let round = scene.addBody(
                    size: shape == .capsule ? F3(2 * halfSegment, radius, radius) : F3(repeating: 2 * radius),
                    density: 100, friction: 0.5, position: F3(0, 0, halfSegment + radius + 0.003),
                    rotation: CollisionTestSupport.rotation(.pi / 2, F3(0, 0, 1)), shape: shape)
                if roundFirst { CollisionTestSupport.addGround(&scene) }
                scene.colliders[round].localPosition = offset
                let roundMargin: Float = roundFirst ? 0.02 : -0.01
                let groundMargin: Float = roundFirst ? -0.01 : 0.02
                scene.colliders[round].surfaceMargin = roundMargin
                scene.colliders[1 - round].surfaceMargin = groundMargin
                scene.colliders[1 - round].contactGap = 0.01
                let streams = [try CollisionTestSupport.cpuContacts(scene), try CollisionTestSupport.gpuContacts(scene)]
                for stream in streams {
                    XCTAssertEqual(stream.count, 1)
                    guard stream.count == 1 else { continue }
                    let record = stream.records[0]
                    let roundIsA = record.shapeA == Int32(round)
                    let core = roundIsA ? record.pointA : record.pointB
                    XCTAssertLessThan(simd_distance(core, offset - F3(0, 0, halfSegment)), 1e-5)
                    XCTAssertEqual(roundIsA ? record.thicknessA : record.thicknessB, radius + roundMargin, accuracy: 1e-6)
                    XCTAssertEqual(roundIsA ? record.thicknessB : record.thicknessA, groundMargin, accuracy: 1e-6)
                    let physical = CollisionTestSupport.world(stream, scene: scene)[0]
                    XCTAssertEqual(physical.depth, 0.007, accuracy: 1e-5)
                    XCTAssertEqual((roundIsA ? physical.pointA : physical.pointB).z, 0.003 - roundMargin, accuracy: 1e-5)
                }
            }
        }
    }

    /// Sphere resting 3 mm into the ground plane (a static box top at z = 0).
    func testSphereOnGroundDepthAndNormal() throws {
        var scene = PhysicsScene(name: "sphere-plane")
        CollisionTestSupport.addGround(&scene)
        scene.addBody(
            size: F3(repeating: 0.5), density: 100, friction: 0.5,
            position: F3(0.3, -0.2, 0.247), shape: .sphere)
        for (name, contacts) in try both(scene) {
            XCTAssertEqual(contacts.count, 1, name)
            guard let contact = contacts.first else { continue }
            // Ground is shape 0 (A), sphere shape 1 (B): normal ground -> sphere.
            XCTAssertEqual(simd_length(contact.normal - F3(0, 0, 1)), 0, accuracy: 1e-6, name)
            XCTAssertEqual(contact.depth, 0.003, accuracy: 1e-5, name)
            XCTAssertEqual(simd_length(contact.pointB - F3(0.3, -0.2, -0.003)), 0, accuracy: 1e-5, name)
            XCTAssertEqual(simd_length(contact.pointA - F3(0.3, -0.2, 0)), 0, accuracy: 1e-5, name)
        }
    }

    /// Box face on box face: four corner contacts, face normal, uniform depth.
    func testBoxFaceContact() throws {
        var scene = PhysicsScene(name: "box-face")
        scene.addBody(size: F3(1, 1, 0.2), density: 100, friction: 0.5, position: .zero)
        scene.addBody(
            size: F3(repeating: 0.2), density: 100, friction: 0.5,
            position: F3(0.1, 0.05, 0.198),
            rotation: CollisionTestSupport.rotation(0.4, F3(0, 0, 1)))
        for (name, contacts) in try both(scene) {
            XCTAssertEqual(contacts.count, 4, name)
            for contact in contacts {
                XCTAssertEqual(simd_length(contact.normal - F3(0, 0, 1)), 0, accuracy: 1e-5, name)
                XCTAssertEqual(contact.depth, 0.002, accuracy: 1e-5, name)
            }
            XCTAssertEqual(Set(contacts.map(\.feature)).count, 4, "\(name): distinct feature ids")
        }
    }

    /// Box edge on box face: a box rotated 45 degrees about x rests on an
    /// edge, giving the two edge endpoints as contacts.
    func testBoxEdgeContact() throws {
        var scene = PhysicsScene(name: "box-edge")
        CollisionTestSupport.addGround(&scene)
        let half = 0.1 * Float(2).squareRoot()
        scene.addBody(
            size: F3(repeating: 0.2), density: 100, friction: 0.5,
            position: F3(0, 0, half - 0.002),
            rotation: CollisionTestSupport.rotation(.pi / 4, F3(1, 0, 0)))
        for (name, contacts) in try both(scene) {
            XCTAssertEqual(contacts.count, 2, name)
            for contact in contacts {
                XCTAssertEqual(contact.depth, 0.002, accuracy: 1e-4, name)
                XCTAssertEqual(abs(contact.pointB.x), 0.1, accuracy: 1e-4, name)
                XCTAssertEqual(contact.pointB.y, 0, accuracy: 1e-4, name)
            }
        }
    }

    /// Box vertex on box face: a box balanced on one corner.
    func testBoxVertexContact() throws {
        var scene = PhysicsScene(name: "box-vertex")
        CollisionTestSupport.addGround(&scene)
        // Rotate the body diagonal (1,1,1) onto -z.
        let diagonal = normalize(F3(1, 1, 1))
        let q = Quat(from: -diagonal, to: F3(0, 0, -1))
        let corner = 0.1 * Float(3).squareRoot()
        scene.addBody(
            size: F3(repeating: 0.2), density: 100, friction: 0.5,
            position: F3(0, 0, corner - 0.002), rotation: q)
        for (name, contacts) in try both(scene) {
            XCTAssertEqual(contacts.count, 1, name)
            guard let contact = contacts.first else { continue }
            XCTAssertEqual(contact.depth, 0.002, accuracy: 1e-4, name)
            XCTAssertEqual(simd_length(F3(contact.pointB.x, contact.pointB.y, 0)), 0, accuracy: 1e-4, name)
        }
    }

    /// Box edge crossing box edge: two boxes rotated 45 degrees about
    /// perpendicular horizontal axes meet edge to edge.
    func testBoxEdgeEdgeContact() throws {
        var scene = PhysicsScene(name: "box-edge-edge")
        let half = 0.1 * Float(2).squareRoot()
        scene.addBody(
            size: F3(repeating: 0.2), density: 100, friction: 0.5, position: .zero,
            rotation: CollisionTestSupport.rotation(.pi / 4, F3(1, 0, 0)))
        scene.addBody(
            size: F3(repeating: 0.2), density: 100, friction: 0.5,
            position: F3(0, 0, 2 * half - 0.004),
            rotation: CollisionTestSupport.rotation(.pi / 4, F3(0, 1, 0)))
        for (name, contacts) in try both(scene) {
            XCTAssertEqual(contacts.count, 1, name)
            guard let contact = contacts.first else { continue }
            XCTAssertEqual(simd_length(contact.normal - F3(0, 0, 1)), 0, accuracy: 1e-4, name)
            XCTAssertEqual(contact.depth, 0.004, accuracy: 1e-4, name)
        }
    }

    /// Capsule lying on the ground: a line contact (two or three samples) at
    /// the right depth; capsule standing on its cap: one contact.
    func testCapsuleCases() throws {
        var lying = PhysicsScene(name: "capsule-lying")
        CollisionTestSupport.addGround(&lying)
        lying.addBody(
            size: F3(0.6, 0.1, 0.1), density: 100, friction: 0.5, position: F3(0, 0, 0.098),
            rotation: CollisionTestSupport.rotation(.pi / 2, F3(0, 1, 0)), shape: .capsule)
        for (name, contacts) in try both(lying) {
            XCTAssertGreaterThanOrEqual(contacts.count, 2, name)
            for contact in contacts { XCTAssertEqual(contact.depth, 0.002, accuracy: 1e-4, name) }
            let xs = contacts.map(\.pointB.x)
            XCTAssertEqual(xs.max() ?? 0, 0.3, accuracy: 1e-3, "\(name): contact at the far end")
            XCTAssertEqual(xs.min() ?? 0, -0.3, accuracy: 1e-3, "\(name): contact at the near end")
        }
        var standing = PhysicsScene(name: "capsule-standing")
        CollisionTestSupport.addGround(&standing)
        standing.addBody(
            size: F3(0.6, 0.1, 0.1), density: 100, friction: 0.5, position: F3(0, 0, 0.398),
            shape: .capsule)
        for (name, contacts) in try both(standing) {
            XCTAssertEqual(contacts.count, 1, name)
            XCTAssertEqual(contacts.first?.depth ?? 0, 0.002, accuracy: 1e-4, name)
        }
        // Crossed capsules: closest points of the two axes.
        var crossed = PhysicsScene(name: "capsule-capsule")
        crossed.addBody(
            size: F3(0.6, 0.1, 0.1), density: 100, friction: 0.5, position: .zero,
            rotation: CollisionTestSupport.rotation(.pi / 2, F3(0, 1, 0)), shape: .capsule)
        crossed.addBody(
            size: F3(0.6, 0.1, 0.1), density: 100, friction: 0.5, position: F3(0, 0, 0.197),
            rotation: CollisionTestSupport.rotation(.pi / 2, F3(1, 0, 0)), shape: .capsule)
        for (name, contacts) in try both(crossed) {
            XCTAssertEqual(contacts.count, 1, name)
            XCTAssertEqual(contacts.first?.depth ?? 0, 0.003, accuracy: 1e-4, name)
        }
    }

    /// Two cube hulls, face on face: Metal clips a four-point manifold, the
    /// CPU oracle samples up to five; both report the 2 mm overlap along z.
    func testHullHullFaceContact() throws {
        var scene = PhysicsScene(name: "hull-hull")
        let hull = CollisionTestSupport.boxHull(F3(repeating: 0.1))
        let lower = scene.addBody(
            size: F3(repeating: 0.2), density: 100, friction: 0.5, position: .zero,
            collisionEnabled: false)
        scene.addConvexCollider(body: lower, vertices: hull)
        let upper = scene.addBody(
            size: F3(repeating: 0.2), density: 100, friction: 0.5,
            position: F3(0.03, 0, 0.198),
            rotation: CollisionTestSupport.rotation(0.3, F3(0, 0, 1)),
            collisionEnabled: false)
        scene.addConvexCollider(body: upper, vertices: hull)
        let results = try both(scene)
        for (name, contacts) in results {
            XCTAssertFalse(contacts.isEmpty, name)
            for contact in contacts {
                XCTAssertEqual(simd_length(contact.normal - F3(0, 0, 1)), 0, accuracy: 1e-4, name)
                XCTAssertEqual(contact.depth, 0.002, accuracy: 2e-4, name)
            }
        }
        XCTAssertGreaterThanOrEqual(results[1].1.count, 4, "Metal keeps a broad face manifold")
    }
}

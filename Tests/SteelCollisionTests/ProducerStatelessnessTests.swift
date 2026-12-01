// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import SteelCore
@testable import SteelCollision

/// The Metal producer keeps no state from one query to the next: the
/// resident loop's branching, snapshots and resets rely on this (the contact
/// identity history lives in the solver, which copies it). Also: torus/hull
/// validation follows the export worlds.
final class ProducerStatelessnessTests: XCTestCase {
    /// Boxes, a sphere, a hull and a torus on a ground; `phase` moves them.
    private func poses(_ scene: PhysicsScene, phase: Float) -> [BodyPoseRecord] {
        scene.bodies.indices.filter { scene.bodies[$0].isDynamic }.map { body in
            let base = scene.bodies[body].position
            let offset = F3(0.03 * sin(phase + Float(body)), 0.02 * cos(phase * 1.3 + Float(body)), -0.015 * phase)
            return BodyPoseRecord(
                body: body, position: base + offset,
                rotation: Quat(angle: 0.3 * phase + 0.1 * Float(body), axis: normalize(F3(1, 2, 3))),
                linearVelocity: F3(0, 0, -0.5 * phase), angularVelocity: F3(0.2, 0, phase))
        }
    }

    private func scene() -> PhysicsScene {
        var scene = PhysicsScene(name: "stateless")
        CollisionTestSupport.addGround(&scene)
        for i in 0..<4 {
            scene.addBody(
                size: F3(repeating: 0.2), density: 100, friction: 0.5,
                position: F3(Float(i % 2) * 0.19, Float(i / 2) * 0.19, 0.1 + 0.19 * Float(i / 2)))
        }
        scene.addBody(
            size: F3(repeating: 0.16), density: 100, friction: 0.5, position: F3(0.4, 0, 0.08), shape: .sphere)
        let hull = scene.addBody(
            size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(-0.3, 0, 0.1),
            collisionEnabled: false)
        scene.addConvexCollider(body: hull, vertices: CollisionTestSupport.boxHull(F3(0.1, 0.08, 0.1)))
        let torus = scene.addTorus(major: 0.15, minor: 0.04, density: 100, friction: 0.5, position: F3(0, 0.45, 0.04))
        scene.addCollisionExclusion(bodyA: hull, bodyB: torus)
        return scene
    }

    /// The exported stream: header counts, pair metadata and the used
    /// contact slots (unused slots of a pair are never read).
    private func raw(_ producer: RigidContactGPUProducer) throws -> [UInt8] {
        let stream = try producer.detectRigidContactsMetal()
        var bytes: [UInt8] = []
        func append(_ buffer: MTLBuffer, _ offset: Int, _ count: Int) {
            bytes += Array(UnsafeRawBufferPointer(start: buffer.contents() + offset, count: count))
        }
        let counts = stream.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)
        for pair in 0..<stream.pairCount {
            let used = Int(counts[pair])
            append(stream.pairContactCounts, pair * 4, 4)
            guard used > 0 else { continue }
            append(stream.pairShapes, pair * 8, 8)
            append(stream.records, pair * 8 * 64, used * 64)
            append(stream.materials, pair * 8 * 8, used * 8)
            append(stream.pairFeatures, pair * 8 * 4, used * 4)
        }
        return bytes
    }

    /// A query at poses A gives the same bytes whether the producer is fresh
    /// or has just answered queries at other poses.
    func testDetectionDependsOnlyOnPublishedPoses() throws {
        try CollisionTestSupport.requireMetal()
        let scene = scene()
        let fresh = try RigidContactGPUProducer(scene: scene)
        try fresh.setBodyStates(poses(scene, phase: 0.4))
        let expected = try raw(fresh)
        XCTAssertFalse(expected.isEmpty)
        let used = try RigidContactGPUProducer(scene: scene)
        for phase: Float in [0, 1.1, 0.4, 2.0, -0.7] {
            try used.setBodyStates(poses(scene, phase: phase))
            _ = try raw(used)
        }
        try used.setBodyStates(poses(scene, phase: 0.4))
        XCTAssertEqual(try raw(used), expected)
        // The look-ahead is a parameter, not state: back to the same value,
        // the same bytes.
        used.setRigidContactTimeStep(1.0 / 30.0)
        _ = try raw(used)
        used.setRigidContactTimeStep(fresh.timeStep)
        XCTAssertEqual(try raw(used), expected)
    }

    /// A hull and a torus in different worlds of one batched scene never
    /// meet, so the scene is accepted; in the same world it is rejected.
    func testTorusHullValidationFollowsExportWorlds() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "torus-hull-worlds")
        CollisionTestSupport.addGround(&scene)
        let hull = scene.addBody(
            size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(0, 0, 0.1),
            collisionEnabled: false)
        scene.addConvexCollider(body: hull, vertices: CollisionTestSupport.boxHull(F3(repeating: 0.1)))
        scene.addTorus(major: 0.15, minor: 0.04, density: 100, friction: 0.5, position: F3(0, 0, 0.1))
        let apart: [RigidContactShapeIdentity] = [
            .init(shape: 0, world: -1), .init(shape: 1, world: 0),
            .init(shape: 1, world: 1),
        ]
        let together: [RigidContactShapeIdentity] = [
            .init(shape: 0, world: -1), .init(shape: 1, world: 0),
            .init(shape: 2, world: 0),
        ]
        let origins = [F3](repeating: .zero, count: 2)
        let gpu = try RigidContactGPUProducer(scene: scene)
        try gpu.configureRigidContactExport(shapes: apart, worldOrigins: origins)
        _ = try gpu.detectRigidContactsMetal()
        XCTAssertThrowsError(try gpu.configureRigidContactExport(shapes: together, worldOrigins: origins)) {
            XCTAssertEqual($0 as? CollisionSceneError, .unsupportedTorusHull(colliderA: 1, colliderB: 2))
        }
        // Unconfigured, the producer is one world: rejected at the first query.
        let single = try RigidContactGPUProducer(scene: scene)
        XCTAssertThrowsError(try single.detectRigidContactsMetal())
        let cpu = try RigidContactCPUProducer(scene: scene)
        try cpu.configureRigidContactExport(shapes: apart, worldOrigins: origins)
        _ = try cpu.detect(poses: CollisionTestSupport.poses(scene), capacity: 64)
        XCTAssertThrowsError(
            try RigidContactCPUProducer(scene: scene).detect(
                poses: CollisionTestSupport.poses(scene),
                capacity: 64))
    }
}

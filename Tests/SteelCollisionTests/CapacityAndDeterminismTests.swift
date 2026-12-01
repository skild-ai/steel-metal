// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import SteelCore
@testable import SteelCollision

final class CapacityAndDeterminismTests: XCTestCase {
    /// `count` spheres stacked in one place: every pair overlaps.
    static func clump(_ count: Int) -> PhysicsScene {
        var scene = PhysicsScene(name: "clump")
        for index in 0..<count {
            scene.addBody(
                size: F3(repeating: 0.2), density: 100, friction: 0.5,
                position: F3(Float(index) * 1e-3, 0, 0), shape: .sphere)
        }
        return scene
    }

    /// 100 coincident spheres demand 4950 pairs against a 4096-pair floor.
    func testPairOverflowFailsClosedAndReportsDemand() throws {
        try CollisionTestSupport.requireMetal()
        let scene = Self.clump(100)
        let gpu = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: 1)
        XCTAssertEqual(gpu.pairCapacity, 4096)
        XCTAssertThrowsError(try gpu.detectRigidContactsMetal()) { error in
            XCTAssertEqual(
                error as? RigidContactGPUProducer.ProducerError,
                .pairCapacity(required: 4950, capacity: 4096))
        }
        // The device header carries the failure for a resident consumer: the candidates bit, and
        // of the 4096 candidates kept more pairs with contacts than the stream's 1200.
        let command = try XCTUnwrap(gpu.queue.makeCommandBuffer())
        let batch = try gpu.encodeRigidContacts(into: command)
        command.commit()
        command.waitUntilCompleted()
        let header = batch.header.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual(gpu.contactPairCapacity, 1200)
        XCTAssertEqual(header[0], 1200)
        XCTAssertEqual(header[1], 4096)
        XCTAssertEqual(
            header[2] & RigidContactBatchFailure.candidates.rawValue, RigidContactBatchFailure.candidates.rawValue)
        // Room for every candidate, not for every pair with contacts: that capacity is named.
        let narrow = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: 50)
        XCTAssertThrowsError(try narrow.detectRigidContactsMetal()) { error in
            XCTAssertEqual(
                error as? RigidContactGPUProducer.ProducerError,
                .contactPairCapacity(required: 4950, capacity: 1200))
        }
        // With room for every pair the same scene succeeds.
        let roomy = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: 50, maxContactPairsPerBody: 50)
        let stream = try roomy.detectRigidContactsMetal()
        XCTAssertEqual(stream.pairCount, 4950)
        XCTAssertEqual(stream.candidatePairCount, 4950)
    }

    /// The host streams keep whole leading contacts and count the demand.
    func testContactStreamOverflowKeepsDemand() throws {
        try CollisionTestSupport.requireMetal()
        let scene = Self.clump(4)
        let cpu = try RigidContactCPUProducer(scene: scene).detect(
            poses: CollisionTestSupport.poses(scene), capacity: 3)
        let gpu = try RigidContactGPUProducer(scene: scene).detectRigidContacts(capacity: 3)
        for stream in [cpu, gpu] {
            XCTAssertEqual(stream.count, 3)
            XCTAssertEqual(stream.candidateCount, 6)
        }
    }

    /// Identical inputs give bitwise identical streams, across repeated
    /// detections and across producers.
    func testDetectionIsDeterministic() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "pile")
        CollisionTestSupport.addGround(&scene)
        var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
        func next() -> Float {
            seed = seed &* 6364136223846793005 &+ 1442695040888963407
            return Float(seed >> 40) / Float(1 << 24)
        }
        let hull = CollisionTestSupport.prismHull(sides: 6, radius: 0.1, halfHeight: 0.08)
        for index in 0..<150 {
            let position = F3(next() - 0.5, next() - 0.5, 0.05 + 0.5 * next())
            let rotation = CollisionTestSupport.rotation(next() * 6, F3(next(), next(), next() + 0.1))
            switch index % 4 {
            case 0:
                scene.addBody(
                    size: F3(repeating: 0.15), density: 100, friction: 0.5,
                    position: position, rotation: rotation)
            case 1:
                scene.addBody(
                    size: F3(repeating: 0.15), density: 100, friction: 0.5,
                    position: position, shape: .sphere)
            case 2:
                scene.addBody(
                    size: F3(0.15, 0.05, 0.05), density: 100, friction: 0.5,
                    position: position, rotation: rotation, shape: .capsule)
            default:
                let body = scene.addBody(
                    size: F3(repeating: 0.2), density: 100, friction: 0.5,
                    position: position, rotation: rotation, collisionEnabled: false)
                scene.addConvexCollider(body: body, vertices: hull)
            }
        }
        func bytes(_ stream: RigidContactStream) -> [UInt8] {
            var out: [UInt8] = []
            for index in 0..<stream.count {
                var record = stream.records[index]
                withUnsafeBytes(of: &record) { out += $0 }
                var material = stream.materials[index]
                withUnsafeBytes(of: &material) { out += $0 }
            }
            return out
        }
        let first = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: 32)
        let reference = try first.detectRigidContacts(capacity: 8192)
        XCTAssertGreaterThan(reference.count, 50)
        for _ in 0..<5 {
            XCTAssertEqual(bytes(try first.detectRigidContacts(capacity: 8192)), bytes(reference))
        }
        let second = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: 32)
        XCTAssertEqual(bytes(try second.detectRigidContacts(capacity: 8192)), bytes(reference))
        // The device stream itself is in deterministic pair order.
        let a = try first.detectRigidContactsMetal()
        let shapesA = Array(
            UnsafeBufferPointer(
                start: a.pairShapes.contents().assumingMemoryBound(to: SIMD2<Int32>.self), count: a.pairCount))
        let b = try second.detectRigidContactsMetal()
        let shapesB = Array(
            UnsafeBufferPointer(
                start: b.pairShapes.contents().assumingMemoryBound(to: SIMD2<Int32>.self), count: b.pairCount))
        XCTAssertEqual(shapesA, shapesB)
        let cpu = try RigidContactCPUProducer(scene: scene)
        let poses = CollisionTestSupport.poses(scene)
        XCTAssertEqual(
            bytes(try cpu.detect(poses: poses, capacity: 8192)),
            bytes(try cpu.detect(poses: poses, capacity: 8192)))
    }
}

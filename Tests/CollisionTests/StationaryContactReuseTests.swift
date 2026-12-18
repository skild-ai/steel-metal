// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Collision

final class StationaryContactReuseTests: XCTestCase {
    /// Serializes the active exported contact stream bytes for exact bitwise comparison.
    private func streamBytes(_ producer: RigidContactGPUProducer) throws -> [UInt8] {
        let stream = try producer.detectRigidContactsMetal()
        let device = stream.records.device
        let queue = device.makeCommandQueue()
        var bytes: [UInt8] = []
        func append(_ buffer: MTLBuffer, _ offset: Int, _ count: Int) {
            guard count > 0 else { return }
            if buffer.storageMode == .private {
                guard let staging = device.makeBuffer(length: count, options: .storageModeShared),
                      let cmd = queue?.makeCommandBuffer(),
                      let blit = cmd.makeBlitCommandEncoder()
                else { return }
                producer.syncRigidSparseMappings(to: cmd)
                blit.copy(from: buffer, sourceOffset: offset, to: staging, destinationOffset: 0, size: count)
                blit.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                bytes += Array(UnsafeRawBufferPointer(start: staging.contents(), count: count))
            } else {
                bytes += Array(UnsafeRawBufferPointer(start: buffer.contents() + offset, count: count))
            }
        }
        let counts = stream.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)
        var pairCountWord = UInt32(stream.pairCount)
        withUnsafeBytes(of: &pairCountWord) { bytes += $0 }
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

    private func mixedScene() -> (PhysicsScene, movingBody: Int, hullA: Int, hullB: Int) {
        var scene = PhysicsScene(name: "stationary_reuse_mixed")
        CollisionTestSupport.addGround(&scene)

        // Two stacked boxes (touching)
        scene.addBody(size: F3(0.2, 0.2, 0.2), density: 100, friction: 0.5, position: F3(0.0, 0.0, 0.095))
        scene.addBody(size: F3(0.2, 0.2, 0.2), density: 100, friction: 0.5, position: F3(0.0, 0.0, 0.29))

        // Sphere resting on ground
        scene.addBody(size: F3(repeating: 0.16), density: 100, friction: 0.4, position: F3(0.45, 0.0, 0.075), shape: .sphere)

        // Two touching convex hulls + a nearby separated convex hull (within broad-phase AABB, outside contact margin)
        let hullVerts = CollisionTestSupport.boxHull(F3(0.1, 0.09, 0.1))
        let hullA = scene.addBody(size: F3(0.2, 0.18, 0.2), density: 100, friction: 0.6, position: F3(-0.35, 0.0, 0.095), collisionEnabled: false)
        scene.addConvexCollider(body: hullA, vertices: hullVerts)
        let hullB = scene.addBody(size: F3(0.2, 0.18, 0.2), density: 100, friction: 0.6, position: F3(-0.35, 0.0, 0.29), collisionEnabled: false)
        scene.addConvexCollider(body: hullB, vertices: hullVerts)
        let hullNear = scene.addBody(size: F3(0.2, 0.18, 0.2), density: 100, friction: 0.6, position: F3(-0.12, 0.0, 0.29), collisionEnabled: false)
        scene.addConvexCollider(body: hullNear, vertices: hullVerts)

        // A dynamic box we will move on later frames
        let moving = scene.addBody(size: F3(0.18, 0.18, 0.18), density: 100, friction: 0.5, position: F3(0.9, 0.0, 0.085))
        return (scene, moving, hullA, hullB)
    }

    func testExactParityAcrossStationaryMovingAndRestCycles() throws {
        try CollisionTestSupport.requireMetal()
        let (scene, movingBody, _, _) = mixedScene()
        let fresh = try RigidContactGPUProducer(scene: scene, reuseStationaryContacts: false)
        let cached = try RigidContactGPUProducer(scene: scene, reuseStationaryContacts: true)

        // Frame 0: cold start, nothing reused yet.
        let f0Fresh = try streamBytes(fresh)
        let f0Cached = try streamBytes(cached)
        XCTAssertFalse(f0Fresh.isEmpty)
        XCTAssertEqual(f0Cached, f0Fresh)
        XCTAssertEqual(cached.lastStationaryReuseStats.reusedPairs, 0)

        // Frame 1: all bodies stationary with zero velocity -> pairs reused and match byte-for-byte.
        let f1Fresh = try streamBytes(fresh)
        let f1Cached = try streamBytes(cached)
        XCTAssertEqual(f1Cached, f1Fresh)
        let stats1 = cached.lastStationaryReuseStats
        XCTAssertGreaterThan(stats1.reusedPairs, 0, "expected touching stationary pairs to be reused")

        // Frame 2: give movingBody velocity and move it slightly; untouched pairs still reuse.
        let movingPose = [BodyPoseRecord(
            body: movingBody,
            position: F3(0.9, 0.02, 0.08),
            rotation: Quat(angle: 0.12, axis: F3(0, 0, 1)),
            linearVelocity: F3(0.0, 0.5, -0.2),
            angularVelocity: F3(0, 0, 0.3))]
        try fresh.setBodyStates(movingPose)
        try cached.setBodyStates(movingPose)
        XCTAssertEqual(try streamBytes(cached), try streamBytes(fresh))
        let stats2 = cached.lastStationaryReuseStats
        XCTAssertGreaterThan(stats2.reusedPairs, 0)
        XCTAssertLessThan(stats2.reusedPairs, stats1.reusedPairs, "moving body pair must not be reused")

        // Frame 3: movingBody stops at new pose -> one fresh pass (prev was -1), still exact match.
        let stoppedPose = [BodyPoseRecord(
            body: movingBody,
            position: F3(0.9, 0.02, 0.08),
            rotation: Quat(angle: 0.12, axis: F3(0, 0, 1)),
            linearVelocity: .zero,
            angularVelocity: .zero)]
        try fresh.setBodyStates(stoppedPose)
        try cached.setBodyStates(stoppedPose)
        XCTAssertEqual(try streamBytes(cached), try streamBytes(fresh))
        XCTAssertLessThan(cached.lastStationaryReuseStats.reusedPairs, stats1.reusedPairs)

        // Frame 4: movingBody stayed at rest -> all pairs back in cache and exact match.
        XCTAssertEqual(try streamBytes(cached), try streamBytes(fresh))
        XCTAssertEqual(cached.lastStationaryReuseStats.reusedPairs, stats1.reusedPairs)
    }

    func testMaterialChangeAndResetInvalidateCache() throws {
        try CollisionTestSupport.requireMetal()
        let (scene, _, _, _) = mixedScene()
        let fresh = try RigidContactGPUProducer(scene: scene, reuseStationaryContacts: false)
        let cached = try RigidContactGPUProducer(scene: scene, reuseStationaryContacts: true)

        // Prime cache
        _ = try streamBytes(fresh)
        _ = try streamBytes(cached)
        _ = try streamBytes(fresh)
        _ = try streamBytes(cached)
        XCTAssertGreaterThan(cached.lastStationaryReuseStats.reusedPairs, 0)

        // Update friction on collider 0 (ground) and verify cached producer immediately reflects it.
        try fresh.setRigidContactMaterial(shapes: [0], worlds: nil, friction: 0.95, restitution: 0.4)
        try cached.setRigidContactMaterial(shapes: [0], worlds: nil, friction: 0.95, restitution: 0.4)
        XCTAssertEqual(try streamBytes(cached), try streamBytes(fresh))
        XCTAssertEqual(cached.lastStationaryReuseStats.reusedPairs, 0)

        // Second detection after material update re-warms and reuses again.
        XCTAssertEqual(try streamBytes(cached), try streamBytes(fresh))
        XCTAssertGreaterThan(cached.lastStationaryReuseStats.reusedPairs, 0)

        // Explicit reset invalidates history cleanly.
        cached.resetStationaryContactHistory()
        XCTAssertEqual(try streamBytes(cached), try streamBytes(fresh))
        XCTAssertEqual(cached.lastStationaryReuseStats.reusedPairs, 0)
    }

    func testSeparatedStationaryPairsAreSkippedAndWakeOnApproach() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "stationary_empty_pairs")
        let hullVerts = CollisionTestSupport.boxHull(F3(0.1, 0.1, 0.1))
        // Two hulls close enough to overlap broad-phase bounds (cell/sphere) but clearly separated.
        let a = scene.addBody(size: F3(0.2, 0.2, 0.2), density: 100, friction: 0.5, position: F3(0, 0, 0.5), collisionEnabled: false)
        scene.addConvexCollider(body: a, vertices: hullVerts)
        let b = scene.addBody(size: F3(0.2, 0.2, 0.2), density: 100, friction: 0.5, position: F3(0.23, 0, 0.5), collisionEnabled: false)
        scene.addConvexCollider(body: b, vertices: hullVerts)

        let fresh = try RigidContactGPUProducer(scene: scene, reuseStationaryContacts: false)
        let cached = try RigidContactGPUProducer(scene: scene, reuseStationaryContacts: true)

        XCTAssertEqual(try streamBytes(cached), try streamBytes(fresh))
        XCTAssertEqual(try streamBytes(cached), try streamBytes(fresh))
        XCTAssertGreaterThan(cached.lastStationaryReuseStats.skippedEmptyPairs, 0,
                             "expected separated overlapping-AABB stationary pair to be skipped without narrow phase")

        // Move hull B into contact with hull A -> must immediately produce contacts.
        let touching = [BodyPoseRecord(body: b, position: F3(0.19, 0, 0.5), rotation: Quat(ix: 0, iy: 0, iz: 0, r: 1))]
        try fresh.setBodyStates(touching)
        try cached.setBodyStates(touching)
        let contactsFresh = try fresh.detectRigidContacts(capacity: 32)
        let contactsCached = try cached.detectRigidContacts(capacity: 32)
        XCTAssertGreaterThan(contactsFresh.count, 0)
        XCTAssertEqual(contactsCached.count, contactsFresh.count)
    }

    func testMultiDetectionSingleCommandBufferPingPong() throws {
        try CollisionTestSupport.requireMetal()
        let (scene, _, _, _) = mixedScene()
        let fresh = try RigidContactGPUProducer(scene: scene, reuseStationaryContacts: false)
        let cached = try RigidContactGPUProducer(scene: scene, reuseStationaryContacts: true)

        let expected = try streamBytes(fresh)
        guard let queue = cached.device.makeCommandQueue(),
              let cmd = queue.makeCommandBuffer()
        else { return XCTFail("failed to create Metal command buffer") }
        // Encode 3 consecutive detections into a single command buffer to test ping-pong ordering.
        _ = try cached.encodeRigidContacts(into: cmd)
        _ = try cached.encodeRigidContacts(into: cmd)
        _ = try cached.encodeRigidContacts(into: cmd)
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertEqual(cmd.status, .completed)
        XCTAssertGreaterThan(cached.lastStationaryReuseStats.reusedPairs, 0)
        // Follow-up synchronous detection must still match fresh byte-for-byte.
        XCTAssertEqual(try streamBytes(cached), expected)
    }

    func testMeshPairsAlwaysRunFreshAlongsideStationaryHulls() throws {
        try CollisionTestSupport.requireMetal()
        let vertices: [F3] = [
            F3(-0.08, -0.08, -0.02), F3(0.08, -0.08, -0.02), F3(0.08, 0.08, -0.02), F3(-0.08, 0.08, -0.02),
            F3(-0.08, -0.08, 0.02), F3(0.08, -0.08, 0.02), F3(0.08, 0.08, 0.02), F3(-0.08, 0.08, 0.02),
        ]
        let triangles: [(Int, Int, Int)] = [
            (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
            (1, 2, 6), (1, 6, 5), (3, 0, 4), (3, 4, 7),
        ]
        let sdf = try MeshSDF(mesh: SurfaceMesh(vertices: vertices, normals: [], triangles: triangles),
                              resolution: 16, padding: 0.01)

        var scene = PhysicsScene(name: "stationary_mesh_and_hulls")
        CollisionTestSupport.addGround(&scene)
        let meshBody = scene.addBody(size: F3(0.16, 0.16, 0.04), density: 100, friction: 0.5,
                                     position: F3(0.0, 0.0, 0.02), collisionEnabled: false)
        scene.colliders.append(SceneCollider(body: meshBody, meshSDF: sdf, friction: 0.5))
        let boxOnMesh = scene.addBody(size: F3(0.1, 0.1, 0.1), density: 100, friction: 0.5,
                                      position: F3(0.0, 0.0, 0.085))
        let hullVerts = CollisionTestSupport.boxHull(F3(0.08, 0.08, 0.08))
        let hullA = scene.addBody(size: F3(0.16, 0.16, 0.16), density: 100, friction: 0.5,
                                  position: F3(0.5, 0.0, 0.075), collisionEnabled: false)
        scene.addConvexCollider(body: hullA, vertices: hullVerts)
        let hullB = scene.addBody(size: F3(0.16, 0.16, 0.16), density: 100, friction: 0.5,
                                  position: F3(0.5, 0.0, 0.23), collisionEnabled: false)
        scene.addConvexCollider(body: hullB, vertices: hullVerts)
        _ = boxOnMesh

        let fresh = try RigidContactGPUProducer(scene: scene, reuseStationaryContacts: false)
        let cached = try RigidContactGPUProducer(scene: scene, reuseStationaryContacts: true)

        let expected0 = try fresh.detectRigidContacts(capacity: 128)
        let actual0 = try cached.detectRigidContacts(capacity: 128)
        XCTAssertGreaterThan(expected0.count, 0)
        XCTAssertEqual(actual0.count, expected0.count)

        let expected1 = try fresh.detectRigidContacts(capacity: 128)
        let actual1 = try cached.detectRigidContacts(capacity: 128)
        XCTAssertEqual(actual1.count, expected1.count)
        for i in 0..<expected1.count {
            XCTAssertEqual(actual1.records[i], expected1.records[i])
            XCTAssertEqual(actual1.materials[i], expected1.materials[i])
        }
        // Hull pairs were reused, while mesh pairs stayed fresh.
        XCTAssertGreaterThan(cached.lastStationaryReuseStats.reusedPairs, 0)
    }

    func testToggleReuseAndPredictionGapInvalidation() throws {
        try CollisionTestSupport.requireMetal()
        let (scene, _, _, _) = mixedScene()
        let fresh = try RigidContactGPUProducer(scene: scene, reuseStationaryContacts: false)
        let producer = try RigidContactGPUProducer(scene: scene, reuseStationaryContacts: false)

        // Start disabled, then enable dynamically.
        XCTAssertFalse(producer.reuseStationaryContacts)
        XCTAssertEqual(try streamBytes(producer), try streamBytes(fresh))
        try producer.setReuseStationaryContacts(true)
        XCTAssertTrue(producer.reuseStationaryContacts)
        XCTAssertEqual(try streamBytes(producer), try streamBytes(fresh))
        XCTAssertEqual(producer.lastStationaryReuseStats.reusedPairs, 0)
        XCTAssertEqual(try streamBytes(producer), try streamBytes(fresh))
        XCTAssertGreaterThan(producer.lastStationaryReuseStats.reusedPairs, 0)

        // Changing prediction gap invalidates stationary history.
        try fresh.setRigidPredictionGap(0.05)
        try producer.setRigidPredictionGap(0.05)
        XCTAssertEqual(try streamBytes(producer), try streamBytes(fresh))
        XCTAssertEqual(producer.lastStationaryReuseStats.reusedPairs, 0)
        XCTAssertEqual(try streamBytes(producer), try streamBytes(fresh))
        XCTAssertGreaterThan(producer.lastStationaryReuseStats.reusedPairs, 0)

        // Disabling clears stats and stays exact.
        try producer.setReuseStationaryContacts(false)
        XCTAssertEqual(try streamBytes(producer), try streamBytes(fresh))
        XCTAssertEqual(producer.lastStationaryReuseStats.reusedPairs, 0)
    }
}

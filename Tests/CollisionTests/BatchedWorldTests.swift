// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Collision

/// W worlds in one producer: no cross-world pairs, each world's contacts equal
/// to the same world run alone, per-world demand and capacity reporting.
final class BatchedWorldTests: XCTestCase {
    /// Per-world pose of the world's single cube (all worlds overlap in space).
    static let heights: [Float] = [0.098, 0.5, 0.099, 0.0995]
    static let shifts: [F3] = [.zero, F3(0.05, 0, 0), F3(-0.1, 0.1, 0), F3(0, 0, 0)]

    /// One shared static ground (shape 0, world -1), then one cube and one
    /// sphere per world, all at the same place: only the world filter keeps
    /// them apart.
    static func batchedScene() -> (PhysicsScene, [RigidContactShapeIdentity]) {
        var scene = PhysicsScene(name: "batched")
        CollisionTestSupport.addGround(&scene)
        var identities = [RigidContactShapeIdentity(shape: 0, world: -1)]
        for (world, height) in heights.enumerated() {
            scene.addBody(
                size: F3(repeating: 0.2), density: 100, friction: 0.5,
                position: F3(0, 0, height) + shifts[world])
            scene.addBody(
                size: F3(repeating: 0.2), density: 100, friction: 0.5,
                position: F3(0.3, 0, 0.099) + shifts[world], shape: .sphere)
            identities.append(RigidContactShapeIdentity(shape: 1, world: Int32(world)))
            identities.append(RigidContactShapeIdentity(shape: 2, world: Int32(world)))
        }
        return (scene, identities)
    }

    static func singleScene(world: Int) -> PhysicsScene {
        var scene = PhysicsScene(name: "single-\(world)")
        CollisionTestSupport.addGround(&scene)
        scene.addBody(
            size: F3(repeating: 0.2), density: 100, friction: 0.5,
            position: F3(0, 0, heights[world]) + shifts[world])
        scene.addBody(
            size: F3(repeating: 0.2), density: 100, friction: 0.5,
            position: F3(0.3, 0, 0.099) + shifts[world], shape: .sphere)
        return scene
    }

    private func records(_ stream: RigidContactStream, world: Int32) -> [RigidContactRecord] {
        (0..<stream.count).map { stream.records[$0] }.filter { $0.worldIndex == world }
    }

    func testWorldsAreIndependentOnBothProducers() throws {
        try CollisionTestSupport.requireMetal()
        let (scene, identities) = Self.batchedScene()
        let origins = [F3](repeating: .zero, count: Self.heights.count)
        let gpu = try RigidContactGPUProducer(scene: scene)
        try gpu.configureRigidContactExport(shapes: identities, worldOrigins: origins)
        let cpu = try RigidContactCPUProducer(scene: scene)
        try cpu.configureRigidContactExport(shapes: identities, worldOrigins: origins)
        let batchedGPU = try gpu.detectRigidContacts(capacity: 256)
        let batchedCPU = try cpu.detect(poses: CollisionTestSupport.poses(scene), capacity: 256)
        for world in Self.heights.indices {
            let single = Self.singleScene(world: world)
            for (name, batched, alone) in [
                ("metal", batchedGPU, try CollisionTestSupport.gpuContacts(single)),
                ("cpu", batchedCPU, try CollisionTestSupport.cpuContacts(single)),
            ] {
                let mine = records(batched, world: Int32(world))
                XCTAssertEqual(mine.count, alone.count, "\(name) world \(world)")
                for (a, b) in zip(mine, (0..<alone.count).map { alone.records[$0] }) {
                    XCTAssertEqual(a.shapeA, b.shapeA, "\(name) world \(world)")
                    XCTAssertEqual(a.shapeB, b.shapeB, "\(name) world \(world)")
                    XCTAssertEqual(a.feature, b.feature, "\(name) world \(world)")
                    XCTAssertEqual(simd_length(a.pointA - b.pointA), 0, accuracy: 1e-6)
                    XCTAssertEqual(simd_length(a.pointB - b.pointB), 0, accuracy: 1e-6)
                    XCTAssertEqual(simd_length(a.normal - b.normal), 0, accuracy: 1e-6)
                }
            }
        }
        // No contact joins two worlds: every pair is (shared ground, world k)
        // or within world k, never cube k against cube j.
        XCTAssertEqual(gpu.lastBatchFailure, [])
        XCTAssertEqual(gpu.lastWorldPairDemand, [2, 1, 2, 2])
        XCTAssertEqual(
            cpu.lastWorldContactDemand,
            (0..<Self.heights.count).map {
                records(batchedCPU, world: Int32($0)).count
            })
    }

    func testSingleWorldHonorsExplicitPrecomputedBroadPhase() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "single world")
        CollisionTestSupport.addGround(&scene)
        scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(0, 0, 0.099))
        let binding = try RigidContactBinding(template: scene, bodyOfSolverBody: [1], worlds: 1)
        let automatic = try binding.makeGPUProducer(maxPairsPerBody: 4)
        let listed = try binding.makeGPUProducer(maxPairsPerBody: 4, broadPhase: .precomputed)
        XCTAssertNil(automatic.precomputedPairCount)
        XCTAssertEqual(listed.precomputedPairCount, 1)
        let contacts = records(try listed.detectRigidContacts(capacity: 16), world: 0)
        XCTAssertEqual(contacts.count, 4)
        XCTAssertTrue(contacts.allSatisfy { Set([$0.shapeA, $0.shapeB]) == [0, 1] })
    }

    func testEveryReplicaHonorsExclusionsAgainstSharedFloors() throws {
        try CollisionTestSupport.requireMetal()
        var template = PhysicsScene(name: "filtered floor")
        CollisionTestSupport.addGround(&template)
        CollisionTestSupport.addGround(&template)
        template.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(0, 0, 0.099))
        let binding = try RigidContactBinding(
            template: template, bodyOfSolverBody: [2], worlds: 3,
            filter: RigidCollisionFilter(excludedShapePairs: [SIMD2(0, 2)]))
        let cpu = try binding.makeCPUProducer()
        let grid = try binding.makeGPUProducer(maxPairsPerBody: 4)
        let listed = try binding.makeGPUProducer(maxPairsPerBody: 4, broadPhase: .precomputed)
        XCTAssertNil(grid.precomputedPairCount)
        XCTAssertEqual(listed.precomputedPairCount, 3)
        let streams = [
            try cpu.detect(poses: CollisionTestSupport.poses(binding.scene), capacity: 256),
            try grid.detectRigidContacts(capacity: 256),
            try listed.detectRigidContacts(capacity: 256),
        ]
        for stream in streams {
            for w: Int32 in 0..<3 {
                let contacts = records(stream, world: w)
                XCTAssertEqual(contacts.count, 4)
                XCTAssertTrue(contacts.allSatisfy { Set([$0.shapeA, $0.shapeB]) == [1, 2] })
            }
        }
    }

    func testPlaneScheduleMatchesGridOrderAcrossCompoundReplicas() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "compound on plane")
        var ids: [RigidContactShapeIdentity] = []
        var movers: [Int] = []
        // Exercise multiple scan tiles and deliberately author feet out of BVH order.
        let worlds = 40
        for world in 0..<worlds {
            scene.addBody(size: F3(1, 1, 0), density: 0, friction: 1, position: .zero)
            scene.colliders[scene.colliders.count - 1].isInfinitePlane = true
            let body = scene.addBody(size: F3(repeating: 0.1), density: 200, friction: 1,
                                     position: F3(0, 0, 0.049), shape: .sphere)
            movers.append(body)
            for x: Float in [0.3, -0.2, 0.1] {
                scene.addCollider(body: body, size: F3(repeating: 0.1), localPosition: F3(x, 0, 0), shape: .sphere)
            }
            for shape in 0..<5 { ids.append(.init(shape: Int32(shape), world: Int32(world))) }
        }
        let grid = try RigidContactGPUProducer(scene: scene)
        let automatic = try RigidContactGPUProducer(scene: scene)
        let origins = [F3](repeating: .zero, count: worlds)
        try grid.configureRigidContactExport(shapes: ids, worldOrigins: origins, broadPhase: .spatialGrid)
        try automatic.configureRigidContactExport(shapes: ids, worldOrigins: origins)
        for height: Float in [0.04, 1, 0.049] {
            let poses = movers.enumerated().map { w, body in
                BodyPoseRecord(body: body, position: F3(0, 0, w.isMultiple(of: 3) ? 1 : height),
                               rotation: CollisionTestSupport.identity)
            }
            try grid.setBodyStates(poses)
            try automatic.setBodyStates(poses)
            let a = try grid.detectRigidContactsMetal(), b = try automatic.detectRigidContactsMetal()
            XCTAssertEqual(a.pairCount, height == 1 ? 0 : 4 * (worlds - 14))
            XCTAssertEqual(a.pairCount, b.pairCount)
            XCTAssertEqual(a.candidatePairCount, b.candidatePairCount)
            func shapeOrder(_ buffer: MTLBuffer, _ count: Int) -> [SIMD2<Int32>] {
                Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: SIMD2<Int32>.self),
                                          count: count))
            }
            XCTAssertEqual(shapeOrder(a.pairShapes, a.pairCount), shapeOrder(b.pairShapes, b.pairCount))
            let expected = try grid.detectRigidContacts(capacity: 512)
            let actual = try automatic.detectRigidContacts(capacity: 512)
            XCTAssertEqual(actual.records.prefix(actual.count), expected.records.prefix(expected.count))
        }
    }

    func testPrecomputedPairsFollowPoseChangesAndRespectFilters() throws {
        try CollisionTestSupport.requireMetal()
        let (scene, ids) = Self.batchedScene()
        let origins = [F3](repeating: .zero, count: Self.heights.count)
        // The sphere in world zero cannot hit the shared floor.
        let filter = RigidCollisionFilter(excludedShapePairs: [SIMD2(0, 2)])
        let grid = try RigidContactGPUProducer(scene: scene, filter: filter)
        let listed = try RigidContactGPUProducer(scene: scene, filter: filter)
        try grid.configureRigidContactExport(shapes: ids, worldOrigins: origins)
        try listed.configureRigidContactExport(shapes: ids, worldOrigins: origins, broadPhase: .precomputed)
        XCTAssertEqual(listed.precomputedPairCount, 3 * origins.count - 1)
        for z: Float in [0.3, 0.099, 0.5, 0.1] {
            let pose = BodyPoseRecord(body: 1, position: F3(0, 0, z), rotation: CollisionTestSupport.identity)
            try grid.setBodyStates([pose])
            try listed.setBodyStates([pose])
            let expected = try grid.detectRigidContacts(capacity: 256)
            let actual = try listed.detectRigidContacts(capacity: 256)
            XCTAssertEqual(actual.count, expected.count)
            for i in 0..<expected.count {
                let e = expected.records[i]
                let matched = (0..<actual.count).contains { j in
                    let a = actual.records[j]
                    guard a.worldIndex == e.worldIndex else { return false }
                    if a.shapeA == e.shapeA && a.shapeB == e.shapeB {
                        return simd_distance(a.pointA, e.pointA) < 1e-6 && simd_distance(a.pointB, e.pointB) < 1e-6
                            && simd_distance(a.normal, e.normal) < 1e-6
                    }
                    return a.shapeA == e.shapeB && a.shapeB == e.shapeA
                        && simd_distance(a.pointB, e.pointA) < 1e-6 && simd_distance(a.pointA, e.pointB) < 1e-6
                        && simd_length(a.normal + e.normal) < 1e-6
                }
                XCTAssertTrue(matched, "missing contact at height \(z), world \(e.worldIndex)")
            }
        }
        try listed.configureRigidContactExport(shapes: ids, worldOrigins: origins)
        XCTAssertNil(listed.precomputedPairCount)
        XCTAssertEqual(try listed.detectRigidContacts(capacity: 256).count, try grid.detectRigidContacts(capacity: 256).count)
    }

    /// Spatially separated worlds with origins: static witnesses come back in
    /// each world's local coordinates.
    func testWorldOriginsLocalizeStaticWitnesses() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "origins")
        let origins = [F3(0, 0, 0), F3(5, 0, 0), F3(10, 0, 0)]
        var identities: [RigidContactShapeIdentity] = []
        for (world, origin) in origins.enumerated() {
            scene.addBody(size: F3(2, 2, 0.4), density: 0, friction: 0.5, position: origin + F3(0, 0, -0.2))
            scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: origin + F3(0, 0, 0.099))
            identities.append(RigidContactShapeIdentity(shape: 0, world: Int32(world)))
            identities.append(RigidContactShapeIdentity(shape: 1, world: Int32(world)))
        }
        let gpu = try RigidContactGPUProducer(scene: scene)
        try gpu.configureRigidContactExport(shapes: identities, worldOrigins: origins)
        let cpu = try RigidContactCPUProducer(scene: scene)
        try cpu.configureRigidContactExport(shapes: identities, worldOrigins: origins)
        for stream in [
            try gpu.detectRigidContacts(capacity: 64),
            try cpu.detect(poses: CollisionTestSupport.poses(scene), capacity: 64),
        ] {
            XCTAssertEqual(stream.count, 12)
            for index in 0..<stream.count {
                let r = stream.records[index]
                XCTAssertEqual(abs(r.pointA.x), 0.1, accuracy: 1e-5, "ground witness is replica-local")
                XCTAssertEqual(r.pointA.z, 0, accuracy: 1e-5)
            }
        }
    }

    func testWorldPairCapacityIsReported() throws {
        try CollisionTestSupport.requireMetal()
        let (scene, identities) = Self.batchedScene()
        let gpu = try RigidContactGPUProducer(scene: scene)
        try gpu.configureRigidContactExport(
            shapes: identities,
            worldOrigins: [F3](repeating: .zero, count: Self.heights.count))
        gpu.worldPairCapacity = 1
        XCTAssertThrowsError(try gpu.detectRigidContactsMetal()) { error in
            guard case RigidContactGPUProducer.ProducerError.worldPairCapacity(let world, let demand, 1) = error else {
                return XCTFail("\(error)")
            }
            XCTAssertEqual(world, 0)
            XCTAssertEqual(demand, 2)
        }
        XCTAssertTrue(gpu.lastBatchFailure.contains(.worldCapacity))
        gpu.worldPairCapacity = 2
        XCTAssertNoThrow(try gpu.detectRigidContactsMetal())
        XCTAssertEqual(gpu.lastBatchFailure, [])
    }

    func testCrossWorldIdentityValidation() throws {
        try CollisionTestSupport.requireMetal()
        let (scene, identities) = Self.batchedScene()
        let gpu = try RigidContactGPUProducer(scene: scene)
        let origins = [F3](repeating: .zero, count: Self.heights.count)
        var dynamicShared = identities
        dynamicShared[1] = RigidContactShapeIdentity(shape: 9, world: -1)
        XCTAssertThrowsError(
            try gpu.configureRigidContactExport(shapes: dynamicShared, worldOrigins: origins),
            "a dynamic body cannot be shared by every world")
        var duplicate = identities
        duplicate[3] = identities[1]
        XCTAssertThrowsError(try gpu.configureRigidContactExport(shapes: duplicate, worldOrigins: origins))
        XCTAssertThrowsError(
            try gpu.configureRigidContactExport(
                shapes: Array(identities.dropLast()),
                worldOrigins: origins))
    }
}

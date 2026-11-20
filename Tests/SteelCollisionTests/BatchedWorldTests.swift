import XCTest
import Metal
import simd
import SteelCore
@testable import SteelCollision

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

    func testLiveGeometryUpdatesCompoundBoundsAndSelectsTheDonorInEachWorld() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "live compound variants")
        CollisionTestSupport.addGround(&scene)
        let moving = scene.addBody(size: F3(repeating: 0.08), density: 100, friction: 0.3,
                                   position: F3(0, 0, 0.20), shape: .sphere)
        // Offset vertices exercise the cooked hull's source-center correction at the new pose.
        scene.colliders.append(SceneCollider(body: moving, size: F3(0.2, 0.2, 0.44), friction: 0.8,
            localPosition: F3(2, 0, 2), convexHullVertices: CollisionTestSupport.boxHull(F3(0.1, 0.1, 0.22)).map { $0 + F3(0.03, 0, 0) },
            convexAssetID: nil))
        let binding = try RigidContactBinding(template: scene, bodyOfSolverBody: [moving], worlds: 2)
        let gpu = try RigidContactGPUProducer(scene: binding.scene, filter: binding.filter)
        try gpu.configureRigidContactExport(shapes: XCTUnwrap(binding.identities), worldOrigins: binding.worldOrigins,
                                            broadPhase: .spatialGrid)
        func worldsTouching(_ shape: Int32) throws -> Set<Int32> {
            let stream = try gpu.detectRigidContacts(capacity: 256)
            return Set(stream.records.prefix(stream.count).filter { $0.shapeA == shape || $0.shapeB == shape }.map(\.worldIndex))
        }
        XCTAssertEqual(try worldsTouching(1), [])
        try gpu.setRigidContactGeometry(shape: 1, source: 2, pose: nil, worlds: [0])
        XCTAssertEqual(try worldsTouching(1), [0])
        let high = Transform(position: F3(0, 0, 0.5), rotation: CollisionTestSupport.identity)
        try gpu.setRigidContactGeometry(shape: 1, source: nil, pose: high, worlds: [0])
        XCTAssertEqual(try worldsTouching(1), [])
        // Body's second collider now copies its first: a hull in world zero, a sphere in one.
        try gpu.setRigidContactGeometry(shape: 2, source: 1, pose: .identity, worlds: nil)
        XCTAssertEqual(try worldsTouching(2), [0])
        XCTAssertThrowsError(try gpu.setRigidContactGeometry(shape: 2, source: 99, pose: high, worlds: [0]))
        XCTAssertEqual(try worldsTouching(2), [0])
        XCTAssertThrowsError(try gpu.setRigidContactGeometry(shape: 0, source: nil, pose: high, staticPose: true, worlds: [1]))
        // Ground owner was at -0.2. An absolute ground transform at z=0 places the slab's top at +0.2.
        try gpu.setRigidContactGeometry(shape: 0, source: nil, pose: .identity, staticPose: true, worlds: nil)
        XCTAssertEqual(try worldsTouching(2), [0, 1])
    }

    func testRawHullDonorKeepsItsAuthoredOriginWhenCopiedAndMoved() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "off-origin raw hull")
        CollisionTestSupport.addGround(&scene)
        let body = scene.addBody(size: F3(repeating: 0.04), density: 100, friction: 0.5,
                                 position: F3(0, 0, 0.2), shape: .sphere)
        let leaf = scene.addConvexCollider(body: body,
            vertices: CollisionTestSupport.boxHull(F3(repeating: 0.05)).map { $0 - F3(0, 0, 0.16) },
            localPosition: F3(0, 0, 1))
        let gpu = try RigidContactGPUProducer(scene: scene)
        func touchesGround() throws -> Bool {
            let stream = try gpu.detectRigidContacts(capacity: 32)
            return stream.records.prefix(stream.count).contains { ($0.shapeA == 0 && $0.shapeB == 1) || ($0.shapeA == 1 && $0.shapeB == 0) }
        }
        XCTAssertFalse(try touchesGround())
        try gpu.setRigidContactGeometry(shape: 1, source: leaf, pose: nil, worlds: nil)
        XCTAssertTrue(try touchesGround())
        let raised = Transform(position: F3(0, 0, 0.2), rotation: CollisionTestSupport.identity)
        try gpu.setRigidContactGeometry(shape: 1, source: nil, pose: raised, worlds: nil)
        XCTAssertFalse(try touchesGround())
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

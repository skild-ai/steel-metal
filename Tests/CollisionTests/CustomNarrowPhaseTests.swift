// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest
import simd
@testable import Collision

/// Tests for `RigidContactCustomNarrowPhase` injection inside `RigidContactGPUProducer`:
/// - Custom Metal analytic narrow-phase matching generic GPU contacts
/// - Solo 1-thread-per-pair routing for convex hulls even when `hasPrimitiveColliders == false`
/// - Runtime `setCustomNarrowPhase(_:)` hot-swap, clearing to `nil`, and compile-error rollback
/// - `RigidContactBinding.makeGPUProducer(customNarrowPhase:)` integration
final class CustomNarrowPhaseTests: XCTestCase {
    private static let sphereCustomFeatureKey: UInt32 = 0x51EE_7001
    private static let hullCustomFeatureKey: UInt32 = 0x51EE_7002

    /// Analytic sphere-sphere specialization claiming `SHAPE_SPHERE` pairs with a distinctive feature key.
    private static let analyticSpherePair = RigidContactCustomNarrowPhase(
        id: "test-analytic-sphere-sphere",
        metalSource: """
            inline bool steel_custom_is_pair(
                uint2 pair, uint stA, uint stB,
                device const float4* records,
                device const uint* colliderHulls,
                device const uint4* hulls
            ) {
                (void)pair; (void)records; (void)colliderHulls; (void)hulls;
                return stA == SHAPE_SPHERE && stB == SHAPE_SPHERE;
            }

            inline void steel_custom_collide_pair(
                thread SerialPairScene& scene,
                uint2 pair, uint stA, uint stB,
                thread const NPPair& p,
                device const float4* records,
                device const uint* colliderHulls,
                device const uint4* hulls,
                device const float4* vertices
            ) {
                (void)stA; (void)stB; (void)records; (void)colliderHulls; (void)hulls; (void)vertices;
                const float rA = 0.5f * p.shapeA.x;
                const float rB = 0.5f * p.shapeB.x;
                const float3 delta = p.centerB - p.centerA;
                const float d2 = dot(delta, delta);
                const float d = sqrt(max(d2, 1e-12f));
                const float3 n = d2 > 1e-12f ? (delta / d) : float3(0.0f, 0.0f, 1.0f);
                const float phi = d - (rA + rB);
                const float3 mid = 0.5f * ((p.centerA + n * rA) + (p.centerB - n * rB));
                scene.emit(pair.x, pair.y, mid, n, phi, 0x51EE7001u);
            }
            """)

    /// Analytic hull-hull specialization claiming `SHAPE_HULL` pairs and routing them through
    /// `np_collide_pairs_solo` (1 thread per pair) while skipping `np_collide_pairs`.
    private static let analyticHullSphereProxy = RigidContactCustomNarrowPhase(
        id: "test-analytic-hull-pair",
        metalSource: """
            inline bool steel_custom_is_pair(
                uint2 pair, uint stA, uint stB,
                device const float4* records,
                device const uint* colliderHulls,
                device const uint4* hulls
            ) {
                (void)pair; (void)records; (void)colliderHulls; (void)hulls;
                return stA == SHAPE_HULL && stB == SHAPE_HULL;
            }

            inline void steel_custom_collide_pair(
                thread SerialPairScene& scene,
                uint2 pair, uint stA, uint stB,
                thread const NPPair& p,
                device const float4* records,
                device const uint* colliderHulls,
                device const uint4* hulls,
                device const float4* vertices
            ) {
                (void)stA; (void)stB; (void)records; (void)colliderHulls; (void)hulls; (void)vertices;
                // Each test hull is an axis-aligned 0.4m cube (half-extent 0.2m) stacked along Z.
                const float halfZ = 0.2f;
                const float3 delta = p.centerB - p.centerA;
                const float3 n = delta.z >= 0.0f ? float3(0.0f, 0.0f, 1.0f) : float3(0.0f, 0.0f, -1.0f);
                const float phi = fabs(delta.z) - 2.0f * halfZ;
                const float3 mid = 0.5f * (p.centerA + p.centerB);
                scene.emit(pair.x, pair.y, mid, n, phi, 0x51EE7002u);
            }
            """)

    func testCustomSphereNarrowPhaseMatchesGenericGPU() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "custom-sphere-pair")
        _ = scene.addSphere(diameter: 0.4, density: 100, friction: 0.5, position: F3(0, 0, 0.20))
        _ = scene.addSphere(diameter: 0.4, density: 100, friction: 0.5, position: F3(0.10, 0.05, 0.56))

        let genericProducer = try RigidContactGPUProducer(scene: scene)
        let customProducer = try RigidContactGPUProducer(
            scene: scene, customNarrowPhase: Self.analyticSpherePair)
        XCTAssertEqual(customProducer.customNarrowPhase, Self.analyticSpherePair)

        let genericStream = try genericProducer.detectRigidContacts(capacity: 64)
        let customStream = try customProducer.detectRigidContacts(capacity: 64)
        let genericWorld = CollisionTestSupport.world(genericStream, scene: scene)
        let customWorld = CollisionTestSupport.world(customStream, scene: scene)

        XCTAssertEqual(genericWorld.count, 1)
        XCTAssertEqual(customWorld.count, 1)
        let g = genericWorld[0]
        let c = customWorld[0]
        XCTAssertEqual(c.shapeA, g.shapeA)
        XCTAssertEqual(c.shapeB, g.shapeB)
        XCTAssertEqual(UInt32(bitPattern: c.feature), Self.sphereCustomFeatureKey,
                       "custom narrow-phase kernel should emit its specialized feature key")
        XCTAssertEqual(simd_length(c.normal - g.normal), 0, accuracy: 1e-5)
        XCTAssertEqual(c.depth, g.depth, accuracy: 1e-5)
        XCTAssertEqual(simd_length(c.pointA - g.pointA), 0, accuracy: 1e-5)
        XCTAssertEqual(simd_length(c.pointB - g.pointB), 0, accuracy: 1e-5)
    }

    func testCustomHullNarrowPhaseRoutesSoloWithoutDuplicatesWhenNoPrimitivesExist() throws {
        try CollisionTestSupport.requireMetal()
        // Hull-only scene: `hasPrimitiveColliders == false`, exercising the solo dispatch guard.
        var scene = PhysicsScene(name: "custom-hull-only")
        let a = scene.addBody(size: F3(0.4, 0.4, 0.4), density: 100, friction: 0.5, position: F3(0, 0, 0.2), collisionEnabled: false)
        let b = scene.addBody(size: F3(0.4, 0.4, 0.4), density: 100, friction: 0.5, position: F3(0, 0, 0.58), collisionEnabled: false)
        let cube = CollisionTestSupport.boxHull(F3(0.2, 0.2, 0.2))
        _ = scene.addConvexCollider(body: a, vertices: cube)
        _ = scene.addConvexCollider(body: b, vertices: cube)

        let producer = try RigidContactGPUProducer(
            scene: scene, customNarrowPhase: Self.analyticHullSphereProxy)
        let stream = try producer.detectRigidContacts(capacity: 64)
        let contacts = CollisionTestSupport.world(stream, scene: scene)

        // Exactly 1 contact from solo custom narrowphase, NOT duplicated by np_collide_pairs.
        XCTAssertEqual(contacts.count, 1)
        let c = contacts[0]
        XCTAssertEqual(UInt32(bitPattern: c.feature), Self.hullCustomFeatureKey)
        XCTAssertEqual(c.depth, 0.02, accuracy: 1e-4)
        XCTAssertEqual(abs(c.normal.z), 1.0, accuracy: 1e-5)
    }

    func testHotSwapAndClearCustomNarrowPhaseAndInvalidShaderPreservesState() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "custom-hotswap")
        _ = scene.addSphere(diameter: 0.4, density: 100, friction: 0.5, position: F3(0, 0, 0.20))
        _ = scene.addSphere(diameter: 0.4, density: 100, friction: 0.5, position: F3(0, 0, 0.57))

        let producer = try RigidContactGPUProducer(scene: scene)
        XCTAssertNil(producer.customNarrowPhase)
        let initial = CollisionTestSupport.world(try producer.detectRigidContacts(capacity: 64), scene: scene)
        XCTAssertEqual(initial.count, 1)
        XCTAssertNotEqual(UInt32(bitPattern: initial[0].feature), Self.sphereCustomFeatureKey)

        // Hot-swap custom narrow phase on live producer.
        try producer.setCustomNarrowPhase(Self.analyticSpherePair)
        XCTAssertEqual(producer.customNarrowPhase, Self.analyticSpherePair)
        let specialized = CollisionTestSupport.world(try producer.detectRigidContacts(capacity: 64), scene: scene)
        XCTAssertEqual(specialized.count, 1)
        XCTAssertEqual(UInt32(bitPattern: specialized[0].feature), Self.sphereCustomFeatureKey)
        XCTAssertEqual(specialized[0].depth, initial[0].depth, accuracy: 1e-5)

        // Invalid Metal source must throw `ProducerError.shaderCompile` without corrupting live state.
        let broken = RigidContactCustomNarrowPhase(id: "broken", metalSource: "this is not valid metal {{{")
        XCTAssertThrowsError(try producer.setCustomNarrowPhase(broken))
        XCTAssertEqual(producer.customNarrowPhase, Self.analyticSpherePair)
        let stillWorking = CollisionTestSupport.world(try producer.detectRigidContacts(capacity: 64), scene: scene)
        XCTAssertEqual(stillWorking.count, 1)
        XCTAssertEqual(UInt32(bitPattern: stillWorking[0].feature), Self.sphereCustomFeatureKey)

        // Clearing to `nil` restores generic narrow phase.
        try producer.setCustomNarrowPhase(nil)
        XCTAssertNil(producer.customNarrowPhase)
        let restored = CollisionTestSupport.world(try producer.detectRigidContacts(capacity: 64), scene: scene)
        XCTAssertEqual(restored.count, 1)
        XCTAssertEqual(restored[0].feature, initial[0].feature)
        XCTAssertEqual(restored[0].depth, initial[0].depth, accuracy: 1e-5)
    }

    func testRigidContactBindingForwardsCustomNarrowPhase() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "custom-binding")
        let s0 = scene.addSphere(diameter: 0.4, density: 100, friction: 0.5, position: F3(0, 0, 0.20))
        let s1 = scene.addSphere(diameter: 0.4, density: 100, friction: 0.5, position: F3(0, 0, 0.58))

        let binding = try RigidContactBinding(template: scene, bodyOfSolverBody: [s0, s1], worlds: 2)
        let producer = try binding.makeGPUProducer(customNarrowPhase: Self.analyticSpherePair)
        XCTAssertEqual(producer.customNarrowPhase, Self.analyticSpherePair)

        let stream = try producer.detectRigidContacts(capacity: 64)
        XCTAssertEqual(stream.count, 2, "one custom sphere contact per world")
        for i in 0..<stream.count {
            XCTAssertEqual(UInt32(bitPattern: stream.records[i].feature), Self.sphereCustomFeatureKey)
        }
    }

    func testCustomNarrowPhaseSanitizesMultilineIDAndClearsStationaryCacheOnSwap() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "custom-stationary-swap")
        _ = scene.addSphere(diameter: 0.4, density: 100, friction: 0.5, position: F3(0, 0, 0.20))
        _ = scene.addSphere(diameter: 0.4, density: 100, friction: 0.5, position: F3(0.05, 0, 0.57))

        // Stationary reuse enabled: hot-swapping custom narrow phase must clear cached manifolds.
        let producer = try RigidContactGPUProducer(scene: scene, reuseStationaryContacts: true)
        _ = try producer.detectRigidContacts(capacity: 64)
        let cachedGeneric = CollisionTestSupport.world(try producer.detectRigidContacts(capacity: 64), scene: scene)
        XCTAssertEqual(cachedGeneric.count, 1)
        XCTAssertNotEqual(UInt32(bitPattern: cachedGeneric[0].feature), Self.sphereCustomFeatureKey)

        let multiline = RigidContactCustomNarrowPhase(
            id: "line1\n#error should_be_sanitized\r\nline3",
            metalSource: Self.analyticSpherePair.metalSource)
        try producer.setCustomNarrowPhase(multiline)
        let afterSwap = CollisionTestSupport.world(try producer.detectRigidContacts(capacity: 64), scene: scene)
        XCTAssertEqual(afterSwap.count, 1)
        XCTAssertEqual(UInt32(bitPattern: afterSwap[0].feature), Self.sphereCustomFeatureKey)
    }
}

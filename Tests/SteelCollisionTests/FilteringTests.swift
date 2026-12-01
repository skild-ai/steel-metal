// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import SteelCore
@testable import SteelCollision

/// Collision filtering on both producers: SteelCore and Newton group rules,
/// explicit shape-pair filters, joint (parent-child) and authored exclusions.
final class FilteringTests: XCTestCase {
    /// Ground (collider 0) and three overlapping cubes (colliders 1, 2, 3)
    /// resting on it, all within contact of each other.
    static func row(groups: [UInt32] = [0, 0, 0, 0]) -> PhysicsScene {
        var scene = PhysicsScene(name: "row")
        scene.addBody(
            size: F3(8, 8, 0.4), density: 0, friction: 0.5, position: F3(0, 0, -0.2),
            collisionGroup: groups[0])
        for index in 0..<3 {
            scene.addBody(
                size: F3(repeating: 0.2), density: 100, friction: 0.5,
                position: F3(Float(index) * 0.199, 0, 0.099), collisionGroup: groups[index + 1])
        }
        return scene
    }

    private func pairs(
        _ scene: PhysicsScene, filter: RigidCollisionFilter = RigidCollisionFilter()
    ) throws
        -> [Set<Set<Int32>>]
    {
        try CollisionTestSupport.requireMetal()
        let cpu = try RigidContactCPUProducer(scene: scene, filter: filter)
            .detect(poses: CollisionTestSupport.poses(scene), capacity: 256)
        let gpu = try RigidContactGPUProducer(scene: scene, filter: filter).detectRigidContacts(capacity: 256)
        return [cpu, gpu].map { stream in
            Set((0..<stream.count).map { Set([stream.records[$0].shapeA, stream.records[$0].shapeB]) })
        }
    }

    func testUnfilteredRowTouchesEverything() throws {
        for found in try pairs(Self.row()) {
            XCTAssertEqual(found, [[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]])
        }
    }

    /// SteelCore rule: group 0 is shared; two different nonzero groups never meet.
    func testSceneGroups() throws {
        for found in try pairs(Self.row(groups: [0, 1, 2, 2])) {
            XCTAssertEqual(found, [[0, 1], [0, 2], [0, 3], [2, 3]])
        }
    }

    /// Newton's rule: 0 meets nothing, positive meets itself and negatives,
    /// negative meets every group but itself.
    func testNewtonGroups() throws {
        let newton = RigidCollisionFilter(groupRule: .newton(groups: [-1, 1, 2, 0]))
        for found in try pairs(Self.row(), filter: newton) {
            // Cube 3 (group 0) is gone; cubes 1 and 2 are in different
            // positive groups; the ground (-1) meets both.
            XCTAssertEqual(found, [[0, 1], [0, 2]])
        }
        let sameNegative = RigidCollisionFilter(groupRule: .newton(groups: [-1, -1, -2, 1]))
        for found in try pairs(Self.row(), filter: sameNegative) {
            XCTAssertEqual(found, [[0, 2], [0, 3], [1, 2], [2, 3]])
        }
    }

    func testShapePairFilters() throws {
        let filter = RigidCollisionFilter(excludedShapePairs: [SIMD2(2, 1), SIMD2(0, 3)])
        for found in try pairs(Self.row(), filter: filter) {
            XCTAssertEqual(found, [[0, 1], [0, 2], [2, 3]])
        }
    }

    /// A joint excludes its parent-child pair unless it opts into
    /// `collideConnected`; authored exclusions remove body pairs.
    func testJointAndAuthoredExclusions() throws {
        var jointed = Self.row()
        jointed.addJoint(SceneJoint(bodyA: 1, bodyB: 2, rA: F3(0.1, 0, 0), rB: F3(-0.1, 0, 0)))
        jointed.addCollisionExclusion(bodyA: 3, bodyB: 2)
        for found in try pairs(jointed) {
            XCTAssertEqual(found, [[0, 1], [0, 2], [0, 3]])
        }
        var connected = Self.row()
        var joint = SceneJoint(bodyA: 1, bodyB: 2, rA: F3(0.1, 0, 0), rB: F3(-0.1, 0, 0))
        joint.collideConnected = true
        connected.addJoint(joint)
        for found in try pairs(connected) {
            XCTAssertEqual(found, [[0, 1], [0, 2], [0, 3], [1, 2], [2, 3]])
        }
    }

    /// Shape-pair filters inside compound bodies go through the hierarchy
    /// broad phase, which filters leaves on expansion.
    func testShapePairFiltersOnCompoundBodies() throws {
        var scene = PhysicsScene(name: "compound-filter")
        CollisionTestSupport.addGround(&scene)
        let body = scene.addBody(
            size: F3(repeating: 1), density: 100, friction: 0.5,
            position: F3(0, 0, 0.099), collisionEnabled: false)
        scene.addCollider(body: body, size: F3(repeating: 0.2), localPosition: F3(-0.2, 0, 0))
        scene.addCollider(body: body, size: F3(repeating: 0.2), localPosition: F3(0.2, 0, 0))
        let filter = RigidCollisionFilter(excludedShapePairs: [SIMD2(0, 2)])
        for found in try pairs(scene, filter: filter) {
            XCTAssertEqual(found, [[0, 1]])
        }
    }
}

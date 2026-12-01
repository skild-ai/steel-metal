// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import SteelCore
@testable import SteelCollision

final class ActivePairScanTests: XCTestCase {
    /// Reuse one producer across growing/shrinking prefixes, including an empty
    /// query and both sides of the 1024-element scan-block boundary. Compound
    /// bodies also exercise the proxy-pair scan before contact compaction.
    func testActivePairScanGrowShrinkZeroGrow() throws {
        try CollisionTestSupport.requireMetal()
        for compound in [false, true] {
            var scene = PhysicsScene(name: "active pair scan")
            for index in 0..<48 {
                let body = scene.addBody(
                    size: F3(repeating: 0.2), density: 100, friction: 0.5,
                    position: F3(Float(index) * 0.001, 0, 0), shape: .sphere)
                if compound {
                    scene.addCollider(
                        body: body, size: F3(repeating: 0.2), localPosition: .zero, shape: .sphere)
                }
            }
            let producer = try RigidContactGPUProducer(
                scene: scene, maxPairsPerBody: 64, maxContactPairsPerBody: 64)
            var firstFull: [SIMD2<Int32>]?
            for active in [2, 48, 45, 0, 48] {
                let poses = scene.bodies.indices.map { body in
                    BodyPoseRecord(
                        body: body,
                        position: F3(body < active ? Float(body) * 0.001 : 10 + Float(body) * 2, 0, 0),
                        rotation: scene.bodies[body].rotation,
                        linearVelocity: .zero, angularVelocity: .zero)
                }
                try producer.setBodyStates(poses)
                let stream = try producer.detectRigidContactsMetal()
                let expected = active * max(active - 1, 0) / 2 * (compound ? 4 : 1)
                XCTAssertEqual(stream.pairCount, expected, "compound=\(compound), active=\(active)")
                XCTAssertEqual(stream.candidatePairCount, expected)
                let shapes = Array(UnsafeBufferPointer(
                    start: stream.pairShapes.contents().assumingMemoryBound(to: SIMD2<Int32>.self),
                    count: stream.pairCount))
                XCTAssertEqual(Set(shapes).count, expected)
                if active == 48 {
                    if let firstFull { XCTAssertEqual(shapes, firstFull) }
                    else { firstFull = shapes }
                }
            }
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import XCTest
import Scene
@testable import Collision

final class PortalDifferentialTests: XCTestCase {
    func testCrossingPrismEdgesFollowTheMovingMaterialWitness() throws {
        try CollisionTestSupport.requireMetal()
        var scene = PhysicsScene(name: "crossing prism edges")
        let points = CollisionTestSupport.prismHull(sides: 16, radius: 0.1, halfHeight: 0.25)
        let axis = Quat(angle: .pi / 2, axis: F3(0, 1, 0))
        let skew = Quat(angle: 0.83, axis: F3(0, 0, 1))
        for (p, q) in [(F3.zero, axis), (F3(0.03, -0.012, 0.193), skew * axis)] {
            let b = scene.addBody(
                size: F3(0.2, 0.2, 0.5), density: 1, friction: 0.5,
                position: p, rotation: q, collisionEnabled: false)
            scene.addConvexCollider(body: b, vertices: points)
        }
        let producer = try RigidContactGPUProducer(scene: scene)
        let device = producer.device
        let queue = try XCTUnwrap(device.makeCommandQueue())
        func sample(_ s: PhysicsScene) throws -> [WorldContact] {
            try producer.setBodyStates(CollisionTestSupport.poses(s))
            return try CollisionTestSupport.world(producer.detectRigidContacts(capacity: 8), scene: s)
        }
        let nominal = try sample(scene)
        XCTAssertEqual(nominal.count, 1)
        let site = try XCTUnwrap(nominal.first)
        var request = SIMD2<Int32>(0, site.feature)
        let ids = try XCTUnwrap(device.makeBuffer(bytes: &request, length: 8))
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        let differential = try producer.recordPortalDifferentials(ids, rows: 1, into: encoder)
        encoder.endEncoding()
        let host = try XCTUnwrap(device.makeBuffer(length: differential.length, options: .storageModeShared))
        let copy = try XCTUnwrap(command.makeBlitCommandEncoder())
        copy.copy(from: differential, sourceOffset: 0, to: host, destinationOffset: 0, size: host.length)
        copy.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
        let raw = host.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        XCTAssertNotEqual(raw[0].w, 0)
        let movingShape = raw[0].w < 0 ? site.shapeA : site.shapeB
        let body = scene.colliders[Int(movingShape)].body
        let h: Float = 0.001
        for column in 0..<6 {
            var direction = F3.zero
            direction[column % 3] = 1
            func shifted(_ step: Float) throws -> WorldContact {
                var s = scene
                if column < 3 {
                    s.bodies[body].position += step * direction
                } else {
                    s.bodies[body].rotation = Quat(angle: step, axis: direction) * s.bodies[body].rotation
                }
                return try XCTUnwrap(sample(s).first { $0.feature == site.feature })
            }
            let plus = try shifted(h), minus = try shifted(-h)
            // Solver normals point from B to A.
            let change = [minus.normal - plus.normal, plus.pointA - minus.pointA, plus.pointB - minus.pointB]
            for output in 0..<3 {
                let v = raw[5 + 3 * column + output]
                let analytic = F3(v.x, v.y, v.z)
                let measured = change[output] / (2 * h)
                XCTAssertLessThan(
                    length(analytic - measured), 0.002 + 0.012 * length(measured),
                    "column \(column), output \(output): analytic \(analytic), measured \(measured)")
            }
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import XCTest
import simd
import SteelCore
@testable import SteelCollision

/// A contact with both witnesses in world space.
struct WorldContact {
    var shapeA: Int32, shapeB: Int32, world: Int32, feature: Int32
    var pointA: F3, pointB: F3
    var normal: F3  // A -> B
    var friction: Float
    var staticFriction: Float
    var restitution: Float
    /// Penetration depth along the normal (positive = overlap).
    var depth: Float { dot(normal, pointA - pointB) }
}

enum CollisionTestSupport {
    static func requireMetal() throws {
        if MTLCreateSystemDefaultDevice() == nil { throw XCTSkip("Metal is unavailable") }
    }

    static func fixture(_ name: String) throws -> Data {
        guard let url = Bundle.module.url(forResource: name, withExtension: "json", subdirectory: "Fixtures") else {
            throw XCTSkip("missing fixture \(name)")
        }
        return try Data(contentsOf: url)
    }

    /// Every body at its authored pose and velocity.
    static func poses(_ scene: PhysicsScene) -> BodyPoseStream {
        BodyPoseStream(
            records: scene.bodies.indices.map {
                BodyPoseRecord(
                    body: $0, position: scene.bodies[$0].position,
                    rotation: scene.bodies[$0].rotation,
                    linearVelocity: scene.bodies[$0].velocity,
                    angularVelocity: scene.bodies[$0].angularVelocity)
            })
    }

    /// Convert a stream to world witnesses using the authored poses.
    /// `bodyOfShape` maps the stream's shape ids to scene bodies (the identity
    /// layout uses scene collider ids); `origins` are the export origins.
    static func world(
        _ stream: RigidContactStream, scene: PhysicsScene,
        bodyOfShape: ((Int32, Int32) -> Int)? = nil, origins: [F3] = [.zero]
    ) -> [WorldContact] {
        (0..<stream.count).map { index in
            let r = stream.records[index], m = stream.materials[index]
            func point(_ local: F3, shape: Int32) -> F3 {
                let body = bodyOfShape?(shape, r.worldIndex) ?? scene.colliders[Int(shape)].body
                let b = scene.bodies[body]
                return b.isDynamic ? b.position + b.rotation.act(local) : local + origins[Int(r.worldIndex)]
            }
            return WorldContact(
                shapeA: r.shapeA, shapeB: r.shapeB, world: r.worldIndex, feature: r.feature,
                pointA: point(r.pointA, shape: r.shapeA) + r.normal * r.thicknessA,
                pointB: point(r.pointB, shape: r.shapeB) - r.normal * r.thicknessB,
                normal: r.normal, friction: r.friction, staticFriction: m.staticFriction,
                restitution: m.restitution)
        }
    }

    static func cpuContacts(_ scene: PhysicsScene, capacity: Int = 256) throws -> RigidContactStream {
        try RigidContactCPUProducer(scene: scene).detect(poses: poses(scene), capacity: capacity)
    }

    static func gpuContacts(_ scene: PhysicsScene, capacity: Int = 256) throws -> RigidContactStream {
        try RigidContactGPUProducer(scene: scene).detectRigidContacts(capacity: capacity)
    }

    static let identity = Quat(real: 1, imag: .zero)

    static func rotation(_ angle: Float, _ axis: F3) -> Quat { Quat(angle: angle, axis: normalize(axis)) }

    /// A static ground slab whose top face is the plane z = 0.
    @discardableResult
    static func addGround(_ scene: inout PhysicsScene, friction: Float = 0.5) -> Int {
        scene.addBody(size: F3(8, 8, 0.4), density: 0, friction: friction, position: F3(0, 0, -0.2))
    }

    /// Eight corners of a box, as an inline convex hull.
    static func boxHull(_ half: F3) -> [F3] {
        var vertices: [F3] = []
        for x in [-half.x, half.x] {
            for y in [-half.y, half.y] {
                for z in [-half.z, half.z] {
                    vertices.append(F3(x, y, z))
                }
            }
        }
        return vertices
    }

    /// A regular n-gon prism (axis z), as an inline convex hull.
    static func prismHull(sides: Int, radius: Float, halfHeight: Float) -> [F3] {
        (0..<sides).flatMap { i -> [F3] in
            let a = Float(i) / Float(sides) * 2 * .pi
            return [
                F3(radius * cos(a), radius * sin(a), -halfHeight),
                F3(radius * cos(a), radius * sin(a), halfHeight),
            ]
        }
    }
}

extension MeshSDF {
    /// Probe points on the mesh surface for tests: the vertices and a grid over each
    /// triangle at about the old cooked sample spacing.
    var probePoints: [F3] {
        let spacing = max(2 * voxelSize, size.max() / 48)
        var points = supportVertexIndices.map { vertices[$0] }
        for face in triangles {
            let a = vertices[Int(face.x)], b = vertices[Int(face.y)], c = vertices[Int(face.z)]
            let steps = Int(ceilf(max(simd_length(b - a), simd_length(c - b), simd_length(a - c)) / spacing))
            guard steps > 1 else { continue }
            for i in 0...steps {
                for j in 0...(steps - i) {
                    points.append(a + (Float(i) / Float(steps)) * (b - a) + (Float(j) / Float(steps)) * (c - a))
                }
            }
        }
        return points
    }
}

/// Why a mesh fixture can miss the bound it was written for: its bound was set by the swept and
/// flank-retention mesh contacts this code no longer has. Mesh contacts are speculative only, as
/// in Newton (sdf_contact.py), so these cases are expected failures against the original bound.
let speculativeMeshReason = "mesh contacts are speculative only, as in Newton; the original bound came from the removed swept and flank-retention contacts, and Newton finds the same deepest overlap for these poses (Tools comparison in PR #8)"

/// Records an expected failure, with its measured value in the message, for a fixture that misses
/// a bound speculative mesh contacts do not meet.
func expectSpeculativeMiss(_ message: String, reason: String = speculativeMeshReason,
                           file: StaticString = #filePath, line: UInt = #line) {
    XCTExpectFailure(reason) { XCTFail(message, file: file, line: line) }
}

/// Asserts a relaxed bound that speculative mesh contacts meet. Missing the original, stricter
/// bound is an expected failure that reports the measured value.
func checkSpeculative(_ name: String, _ measured: Float, original: ClosedRange<Float>, relaxed: ClosedRange<Float>,
                      reason: String = speculativeMeshReason, file: StaticString = #filePath, line: UInt = #line) {
    if !original.contains(measured) {
        expectSpeculativeMiss("\(name): measured \(measured), original bound \(original)", reason: reason, file: file, line: line)
    }
    XCTAssertTrue(relaxed.contains(measured), "\(name): \(measured) outside \(relaxed)", file: file, line: line)
}

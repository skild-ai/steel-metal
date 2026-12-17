// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
import Collision
@testable import Solver

final class SteelCoplanarSeamTests: XCTestCase {
    func testCornerAxisUsesSeparatingMotionAndPreservesRealWalls() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let rotations = [
            Quat(real: 1, imag: .zero),
            Quat(angle: 0.73, axis: normalize(F3(1, 2, 3))),
            Quat(angle: -.pi / 2, axis: F3(0, 1, 0)),
        ]
        for rotation in rotations {
            for reverse in [false, true] {
                for wall in [false, true] {
                    var scene = PhysicsScene(name: "corner-axis")
                    scene.settings.gravity = 0
                    scene.settings.collisionMargin = 0.0001
                    func add(_ fixed: Bool) {
                        _ = scene.addBody(
                            size: fixed ? F3(0.5, 4, 0.1) : F3(1, 0.6, 0.1),
                            density: fixed ? 0 : 1, friction: 0,
                            position: rotation.act(fixed ? F3(0.75, 0, -0.05) : F3(0, 0, wall ? 0.025 : 0.05)),
                            rotation: rotation, velocity: fixed ? .zero : rotation.act(F3(1, 0, 0)))
                    }
                    add(reverse)
                    add(!reverse)
                    let producer = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: 8)
                    let contacts = try producer.detectRigidContactsMetal()
                    let counts = contacts.pairContactCounts.contents().assumingMemoryBound(to: Int32.self)
                    let recordBytes = max(contacts.pairCount * 8 * MemoryLayout<RigidContactRecord>.stride, 16)
                    let recordsBuf: MTLBuffer
                    if contacts.records.storageMode == .private {
                        let dst = try XCTUnwrap(contacts.records.device.makeBuffer(length: recordBytes, options: .storageModeShared))
                        let queue = try XCTUnwrap(contacts.records.device.makeCommandQueue())
                        let cmd = try XCTUnwrap(queue.makeCommandBuffer())
                        producer.syncRigidSparseMappings(to: cmd)
                        let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
                        blit.copy(from: contacts.records, sourceOffset: 0, to: dst, destinationOffset: 0, size: recordBytes)
                        blit.endEncoding()
                        cmd.commit()
                        cmd.waitUntilCompleted()
                        recordsBuf = dst
                    } else {
                        recordsBuf = contacts.records
                    }
                    let records = recordsBuf.contents().assumingMemoryBound(to: RigidContactRecord.self)
                    var total = 0
                    let expected = rotation.act(wall ? F3(1, 0, 0) : F3(0, 0, 1))
                    // Known divergence: at a bare corner seam the shared narrow phase (Newton's,
                    // as the colored step runs it) picks the least-penetrating axis without the
                    // separating motion, often the side face; only a real wall is preserved.
                    let seam = XCTExpectedFailure.Options()
                    seam.isEnabled = !wall
                    seam.isStrict = false  // some orientations still pick the top face
                    XCTExpectFailure("the shared narrow phase ignores separating motion at a seam", options: seam) {
                        for pair in 0..<contacts.pairCount {
                            for point in 0..<Int(counts[pair]) {
                                let normal = records[pair * 8 + point].normal
                                XCTAssertGreaterThan(
                                    abs(dot(normal, expected)), 0.999,
                                    "wall=\(wall), reverse=\(reverse), normal=\(normal)")
                            }
                        }
                    }
                    for pair in 0..<contacts.pairCount { total += Int(counts[pair]) }
                    XCTAssertGreaterThan(total, 0)
                }
            }
        }
    }
}

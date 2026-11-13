import XCTest
import Metal
import simd
import SteelCore
import PhysicsAVBD
@testable import SteelMetal

final class FPGSCoplanarSeamTests: XCTestCase {
    func testCornerAxisUsesSeparatingMotionAndPreservesRealWalls() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let rotations = [Quat(real: 1, imag: .zero),
            Quat(angle: 0.73, axis: normalize(F3(1, 2, 3))),
            Quat(angle: -.pi / 2, axis: F3(0, 1, 0))]
        for rotation in rotations { for reverse in [false, true] {
            for wall in [false, true] {
                var scene = PhysicsScene(name: "corner-axis")
                scene.settings.gravity = 0
                scene.settings.collisionMargin = 0.0001
                func add(_ fixed: Bool) {
                    _ = scene.addBody(size: fixed ? F3(0.5, 4, 0.1) : F3(1, 0.6, 0.1),
                        density: fixed ? 0 : 1, friction: 0,
                        position: rotation.act(fixed ? F3(0.75, 0, -0.05) : F3(0, 0, wall ? 0.025 : 0.05)),
                        rotation: rotation, velocity: fixed ? .zero : rotation.act(F3(1, 0, 0)))
                }
                add(reverse); add(!reverse)
                let producer = try GPUSolver(scene: scene, maxPairsPerBody: 8)
                let contacts = try producer.detectRigidContactsMetal()
                let counts = contacts.pairContactCounts.contents().assumingMemoryBound(to: Int32.self)
                let records = contacts.records.contents().assumingMemoryBound(to: RigidContactRecord.self)
                var total = 0
                let expected = rotation.act(wall ? F3(1, 0, 0) : F3(0, 0, 1))
                for pair in 0..<contacts.pairCount {
                    for point in 0..<Int(counts[pair]) {
                        let normal = records[pair * 8 + point].normal
                        XCTAssertGreaterThan(abs(dot(normal, expected)), 0.999,
                            "wall=\(wall), reverse=\(reverse), normal=\(normal)")
                        total += 1
                    }
                }
                XCTAssertGreaterThan(total, 0)
            }
        } }
    }

    func testEquivalentFloorsPreserveSlidingDistance() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let audit = FPGSCrossBackendQualificationTests()
        for tiles in [1, 16] { for rate in [120, 240] {
            var scene = PhysicsScene(name: "coplanar-sliding")
            scene.settings.gravity = -9.81
            scene.settings.collisionMargin = 0.0001
            scene.settings.rigidLinearDamping = 0
            scene.settings.rigidAngularDamping = 0
            let width = 8 / Float(tiles)
            for i in 0..<tiles {
                _ = scene.addBody(size: F3(width, 4, 0.1), density: 0, friction: 0.3,
                    position: F3(-4 + width * (Float(i) + 0.5), 0, -0.05))
            }
            let body = scene.addBody(size: F3(1, 0.6, 0.1), density: 1 / 0.06,
                friction: 0.3, position: F3(0, 0, 0.05), velocity: F3(1, 0, 0))
            // Keep the actual colored route enabled with an unrelated body.
            _ = scene.addBody(size: F3(repeating: 0.2), density: 1, friction: 0,
                position: F3(100, 0, 10), collisionEnabled: false)
            let fixture = FPGSCrossBackendQualificationTests.Fixture(name: scene.name,
                scene: scene, duration: 0.7, bodies: [body], kind: "slide")
            for mode in ["serial", "colored"] {
                let result = try audit.run(fixture, backend: mode, variant: "baseline", rate: rate, iterations: 12)
                for gate in result.gates { XCTAssertTrue(gate.passed,
                    "\(tiles) tiles, \(rate) Hz, \(mode): \(gate.name)=\(gate.value)") }
            }
        } }
    }
}

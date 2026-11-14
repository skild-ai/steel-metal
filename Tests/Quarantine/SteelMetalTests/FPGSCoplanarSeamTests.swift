import XCTest
import Metal
import simd
import SteelCore
import PhysicsAVBD
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSCoplanarSeamTests.swift: this member needs
// FPGSCrossBackendQualificationTests.run, which steps the AVBD solver (see Tests/Quarantine/README.md).
// To restore, move it back into the type in the kept file.

extension FPGSCoplanarSeamTests {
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

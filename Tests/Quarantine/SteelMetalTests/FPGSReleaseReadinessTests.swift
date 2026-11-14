import XCTest
import simd
import SteelCore
import GPUSimDemos
import PhysicsAVBD
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSReleaseReadinessTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSReleaseReadinessTests {
    func testSpinFlightPreservesAuthoredSpinAndBallisticMotion() throws {
        let scene = Demos.spinFlight()
        let compiled = try FPGSSceneCompiler.compile(from: scene, worlds: 2)
        let cpu = FPGSCPUSolver(model: compiled.model)
        var state = compiled.initialState
        for world in 0..<2 {
            for lane in 0..<3 {
                XCTAssertEqual(state.qd[world * 18 + lane * 6 + 4],
                               Float(lane) * 50)
            }
        }
        for _ in 0..<120 { cpu.step(&state, dt: 1.0 / 240) }
        let poses = cpu.worldPoses(state)
        for body in 0..<6 {
            XCTAssertEqual(poses[body].position.x, 0, accuracy: 1e-3)
            XCTAssertEqual(poses[body].position.z, poses[0].position.z,
                           accuracy: 1e-3)
        }
        let avbd = try GPUSolver(scene: scene)
        XCTAssertEqual(avbd.bodyAngularVelocity(3), F3(0, 100, 0))
    }
}

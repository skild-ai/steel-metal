import XCTest
import Metal
import simd
import SteelCore
import GPUSimDemos
import PhysicsAVBD
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSSceneDampingTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSSceneDampingTests {
    func testSharedBallDampingOnAVBD() throws {
        var scene = PhysicsScene(name: "joint-damper")
        scene.settings.dt = 0.01; scene.settings.gravity = 0; scene.settings.iterations = 20
        for speed: Float in [2, -2] {
            let b = scene.addBody(size: F3(repeating: 0.2), density: 1, friction: 0,
                position: F3(0,0,5), mass: 2, diagonalInertia: F3(repeating: 2), collisionEnabled: false)
            scene.bodies[b].angularVelocity = F3(0,0,speed)
        }
        scene.addJoint(SceneJoint(bodyA: 0, bodyB: 1, rA: .zero, rB: .zero, passiveDamping: 6))
        let cpu = try scene.makeCPUSolverChecked()
        let gpu = try GPUSolver(scene: scene)
        for _ in 0..<20 { cpu.step(); try gpu.submitStep() }
        try gpu.synchronize()
        let expected: Float = -4 / pow(1.06, 20)
        let states = gpu.bodyStates([0,1])
        XCTAssertEqual(states[1].angularVelocity.z-states[0].angularVelocity.z, expected, accuracy: 0.003)
        XCTAssertEqual(states[1].angularVelocity.z+states[0].angularVelocity.z, 0, accuracy: 0.003)
        XCTAssertEqual(cpu.bodies[1].velocityAng.z-cpu.bodies[0].velocityAng.z, expected, accuracy: 0.003)
    }
}

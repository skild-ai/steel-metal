// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import SteelCore
@testable import SteelMetal

final class SteelGravityTests: XCTestCase {
    private func advance(
        _ compiled: SteelCompiledScene, backend: String,
        gravity: F3, steps: Int = 1, forceX: Float = 0
    ) throws -> SteelState {
        var options = SteelOptions()
        options.angularDamping = 0
        options.iterations = 0
        options.velocityIterations = 0
        var state = compiled.initialState
        if forceX != 0 {
            for body in 0..<compiled.model.bodyCount { state.appliedTau[body * 6] = forceX }
        }
        if backend == "cpu" {
            let solver = SteelCPUSolver(model: compiled.model, options: options)
            solver.gravity = gravity
            for _ in 0..<steps { try solver.stepChecked(&state, dt: 0.001) }
        } else {
            let solver = try SteelMetalSolver(model: compiled.model, options: options)
            solver.gravity = gravity
            solver.upload(state)
            try solver.run(steps: steps, dt: 0.001)
            solver.download(into: &state)
        }
        return state
    }

    func testMixedGravityAndExternalForcesAcrossWorlds() throws {
        var scene = PhysicsScene(name: "mixed-gravity")
        let scales: [Float] = [0, 0.25, 1, 2]
        for (i, scale) in scales.enumerated() {
            _ = scene.addBody(
                size: F3(repeating: 0.2), density: 0, friction: 0,
                position: F3(Float(i), 0, 10), mass: 2,
                diagonalInertia: F3(repeating: 0.1), gravityScale: scale, collisionEnabled: false)
        }
        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 3, budget: .metal)
        for gravity in [F3(0, 0, -10), F3(0, -5, 0)] {
            for backend in ["cpu", "serial"] {
                let state = try advance(compiled, backend: backend, gravity: gravity, steps: 10, forceX: 4)
                for body in 0..<compiled.model.bodyCount {
                    let local = body % scales.count
                    let sceneBody = compiled.bodyMap.sceneBodyOfSteelBody[local]
                    let expected = (gravity * scales[sceneBody] + F3(2, 0, 0)) * 0.01
                    let actual = F3(state.qd[body * 6], state.qd[body * 6 + 1], state.qd[body * 6 + 2])
                    XCTAssertLessThan(length(actual - expected), 2e-6, backend)
                }
            }
        }
    }

    func testDifferentGravityDirectionsPerWorldOnCPUAndSerialMetal() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let joint = SteelJoint(type: .free, parent: -1, child: 0, armature: 0)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [joint])], worlds: 3)
        model.groundEnabled = false
        let gravity = [F3(0, -4, 0), F3(0, 0, 9), F3(-3, 0, 0)]
        try model.setWorldGravity(gravity)
        let dt: Float = 0.01
        let cpu = SteelCPUSolver(model: model, options: .newtonSteel)
        var host = SteelState(model: model), device = host
        let gpu = try SteelMetalSolver(model: model, options: .newtonSteel)
        gpu.upload(device)
        try cpu.stepChecked(&host, dt: dt)
        try gpu.run(steps: 1, dt: dt)
        gpu.download(into: &device)
        for world in gravity.indices {
            for k in 0..<3 {
                XCTAssertEqual(host.qd[world * 6 + k], gravity[world][k] * dt, accuracy: 1e-6)
                XCTAssertEqual(device.qd[world * 6 + k], host.qd[world * 6 + k], accuracy: 1e-6)
            }
        }
        XCTAssertThrowsError(try model.setWorldGravity([.zero, .zero]))
        XCTAssertThrowsError(try cpu.setWorldGravity([F3(.infinity, 0, 0)]))
    }

    func testGravityOnWeldedDescendantPropagatesThroughHinge() throws {
        var scene = PhysicsScene(name: "gravity-through-arm")
        let upper = scene.addBody(
            size: F3(repeating: 0.2), density: 0, friction: 0,
            position: F3(1, 0, 0), mass: 2, diagonalInertia: F3(repeating: 1),
            gravityScale: 0, collisionEnabled: false)
        let payload = scene.addBody(
            size: F3(repeating: 0.2), density: 0, friction: 0,
            position: F3(2, 0, 0), mass: 3, diagonalInertia: F3(repeating: 1),
            gravityScale: 1, collisionEnabled: false)
        scene.addJoint(
            SceneJoint(
                bodyA: -1, bodyB: upper, rA: .zero,
                rB: F3(-1, 0, 0), stiffnessLin: .infinity, stiffnessAng: .infinity,
                hingeAxis: F3(0, 1, 0)))
        scene.addJoint(
            SceneJoint(
                bodyA: upper, bodyB: payload,
                rA: F3(1, 0, 0), rB: .zero,
                stiffnessLin: .infinity, stiffnessAng: .infinity))
        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 3, budget: .metal)
        XCTAssertEqual(compiled.model.dofCount, 3)
        // Torque = 3 kg * 10 m/s² * 2 m; I = 1+2*1² + 1+3*2².
        // The gravity-disabled upper body still contributes all of its inertia.
        for backend in ["cpu", "serial"] {
            let state = try advance(compiled, backend: backend, gravity: F3(0, 0, -10))
            for value in state.qd { XCTAssertEqual(value, 60 / 16 * 0.001, accuracy: 2e-7, backend) }
        }
    }

    func testInvalidAuthoredGravityIsRejected() {
        for scale: Float in [-1, .nan, .infinity, -.infinity] {
            var scene = PhysicsScene(name: "invalid-gravity")
            _ = scene.addBody(
                size: F3(repeating: 1), density: 1, friction: 0,
                position: .zero)
            scene.bodies[0].gravityScale = scale
            XCTAssertTrue(
                SteelSceneCompiler.supportReport(for: scene).errors.contains {
                    $0.code == .perBodyGravity
                })
            XCTAssertThrowsError(try SteelSceneCompiler.compile(from: scene))
        }
    }
}

import XCTest
import simd
import Metal
import SteelCore
import PhysicsAVBD
import GPUSimDemos
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSSpinEdgeTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSSpinEdgeTests {
    func testAuthoredPendulumAtAppRate() throws {
        let scene = try XCTUnwrap(Demos.make("pendulum", scale: 1, params: [:]))
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, worlds: 1, gravity: F3(0, 0, scene.settings.gravity),
            budget: .cpu)
        var options = FPGSOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let cpu = FPGSCPUSolver(
            model: compiled.model, options: options,
            capacity: FPGSCapacity(maxRowsPerWorld: max(64, compiled.model.bodyCount * 60)))
        var state = compiled.initialState
        let dt: Float = 1 / 240
        var firstBad: Int?
        var peak: Float = 0
        for step in 0..<(10 * 240) {
            cpu.step(&state, dt: dt)
            let maximum = state.qd.reduce(Float(0)) {
                $1.isFinite ? max($0, abs($1)) : .infinity
            }
            peak = max(peak, maximum)
            if firstBad == nil, maximum > 100 || !maximum.isFinite {
                firstBad = step
                break
            }
        }
        XCTAssertNil(firstBad, "pendulum became unstable; peak |qd|=\(peak)")
    }

    func testAuthoredPendulumFitsOneExactMetalTree() throws {
        let scene = try XCTUnwrap(Demos.make("pendulum", scale: 1, params: [:]))
        XCTAssertTrue(scene.joints.allSatisfy {
            $0.hingeAxis != nil && $0.stiffnessAng == .infinity
        }, "the planar pendulum must be authored as hard revolute joints")

        let compiled = try FPGSSceneCompiler.compile(
            from: scene, worlds: 1, gravity: F3(0, 0, scene.settings.gravity),
            budget: .metal)
        XCTAssertEqual(compiled.model.articulationCount, 1)
        XCTAssertEqual(compiled.model.closureBodyA.count, 0,
                       "a split closure can visibly stretch the chain")
        XCTAssertEqual(compiled.model.dofCount, scene.joints.count,
                       "each planar hinge should contribute exactly one DOF")
    }

    func testAuthoredPendulumMetalTopologyStaysFinite() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let scene = try XCTUnwrap(Demos.make("pendulum", scale: 1, params: [:]))
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, worlds: 1, gravity: F3(0, 0, scene.settings.gravity),
            budget: .metal)
        var options = FPGSOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let capacity = FPGSCapacity(
            maxRowsPerWorld: max(64, compiled.model.bodyCount * 60))
        let metal = try FPGSMetalSolver(
            model: compiled.model, options: options, capacity: capacity)
        metal.upload(compiled.initialState)
        try metal.run(steps: 10 * 240, dt: 1 / 240)
        var state = compiled.initialState
        metal.download(into: &state)
        let maximum = state.qd.reduce(Float(0)) {
            $1.isFinite ? max($0, abs($1)) : .infinity
        }
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        XCTAssertLessThan(maximum, 100, "Metal pendulum exploded: |qd|=\(maximum)")
    }
}

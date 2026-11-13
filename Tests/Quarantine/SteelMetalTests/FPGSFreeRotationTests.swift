import XCTest
import simd
import SteelCore
import GPUSimDemos
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSFreeRotationTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSFreeRotationTests {
    func testGyroFlightSceneKeepsStationaryCentersAndEnergy() throws {
        let scene = Demos.gyroFlight()
        let compiled = try FPGSSceneCompiler.compile(from: scene, worlds: 2,
            gravity: F3(0, 0, scene.settings.gravity))
        let model = compiled.model
        XCTAssertEqual(model.freeRotationFlows.filter { $0 }.count, 6)
        var options = FPGSOptions(); options.angularDamping = 0
        let oracle = FPGSCPUSolver(model: model, options: options)
        let before = oracle.worldBodyStates(compiled.initialState)
        for mode in ["cpu", "serial", "colored"] {
            var state = compiled.initialState
            if mode == "cpu" {
                for _ in 0..<1000 { try oracle.stepChecked(&state, dt: scene.settings.dt) }
            } else {
                let gpu = try FPGSMetalSolver(model: model, options: options,
                    solveMode: mode == "serial" ? .serial : .colored)
                gpu.upload(state); try gpu.run(steps: 1000, dt: scene.settings.dt)
                gpu.download(into: &state)
            }
            let after = oracle.worldBodyStates(state)
            for b in before.indices {
                func energy(_ body: FPGSBodyState) -> Float {
                    let w = body.pose.rotation.inverse.act(body.angularVelocity)
                    return dot(w, model.bodyInertia[b]*w)/2
                }
                XCTAssertLessThan(abs(energy(after[b])/energy(before[b])-1), 0.001, mode)
                XCTAssertLessThan(length(after[b].pose.position-before[b].pose.position), 1e-5, mode)
            }
        }
    }
}

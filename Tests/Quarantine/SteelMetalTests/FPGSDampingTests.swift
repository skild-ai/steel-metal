import XCTest
import Metal
import simd
import SteelCore
import GPUSimDemos
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSDampingTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSDampingTests {
    func testScalarKineticKickUsesDampedMassResponse() throws {
        let compiled = try FPGSSceneCompiler.compile(from:Demos.pendulum(links:2,massRatio:1),budget:.cpu)
        var model = compiled.model
        model.gravity = .zero
        model.authoredLinearDamping = 30
        model.authoredAngularDamping = 60
        var state = compiled.initialState
        state.qd = [7,-3,4]
        let cpu = FPGSCPUSolver(model:model)
        let h: Float = 0.02
        cpu.prepareStep(state,dt:h)
        let actual = cpu.vHat
        let reference = FPGSCPUSolver(model:model)
        func acceleration(_ velocity:[Float]) -> [Float] {
            var sample = state; sample.qd = velocity
            reference.qdWork = velocity
            reference.forwardKinematics(sample)
            reference.inverseDynamics(sample,dt:h)
            reference.computeTau(sample,dt:h)
            reference.massMatrix(); reference.factorize()
            reference.solveInPlace(art:0,&reference.tau,base:0)
            return reference.tau
        }
        // Velocity reversal cancels quadratic inertial terms while retaining
        // the odd drag force, providing an independent force-kick target.
        let plus = acceleration(state.qd), minus = acceleration(state.qd.map { -$0 })
        for d in actual.indices {
            XCTAssertEqual(actual[d],state.qd[d]+0.5*h*(plus[d]-minus[d]),accuracy:1e-5)
        }
    }

    func testDragPayloadDemoStartsWithStationaryCOM() throws {
        for scale in [1, 4] {
            let scene = try XCTUnwrap(Demos.make("dragpayload", scale: scale))
            let compiled = try FPGSSceneCompiler.compile(from: scene, gravity: .zero)
            let model = compiled.model
            XCTAssertEqual(model.articulationCount, scale)
            XCTAssertEqual(model.dofCount, 7*scale)
            XCTAssertEqual(model.authoredAngularDamping, 3)
            let reader = FPGSCPUSolver(model: model)
            reader.updateBodyMotion(compiled.initialState)
            for art in 0..<scale {
                var momentum = F3.zero
                for b in 2*art..<2*art+2 {
                    let motion = reader.bodyV[b]
                    let v = motion.lin + cross(motion.ang, reader.bodyComWorld[b]-reader.articulationOrigin[art])
                    momentum += model.bodyMass[b]*v
                }
                XCTAssertLessThan(length(momentum), 1e-5)
            }
        }
    }

    func testDragPayloadDemoRetainsCOMWhileSpinDecays() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let compiled = try FPGSSceneCompiler.compile(from: Demos.dragPayload(scale: 2), gravity: .zero)
        let model = compiled.model
        let reader = FPGSCPUSolver(model: model)
        func centers(_ state: FPGSState) -> [F3] {
            reader.updateBodyMotion(state)
            return (0..<2).map { art in
                let a = 2*art, b = a+1
                return (model.bodyMass[a]*reader.bodyComWorld[a]+model.bodyMass[b]*reader.bodyComWorld[b])
                    / (model.bodyMass[a]+model.bodyMass[b])
            }
        }
        let initial = compiled.initialState, start = centers(initial)
        for mode: FPGSGPUSolveMode? in [nil, .serial, .colored] {
            var state = initial, maximumDrift: Float = 0
            let gpu = try mode.map { try FPGSMetalSolver(model: model,
                capacity: FPGSCapacity(maxRowsPerWorld: 16), solveMode: $0) }

            let cpu = gpu == nil ? FPGSCPUSolver(model: model) : nil
            gpu?.upload(state)
            for _ in 0..<480 {
                if let gpu {
                    try gpu.run(steps: 1, dt: 1/240)
                    gpu.download(into: &state)
                } else { try cpu!.stepChecked(&state, dt: 1/240) }
                let now = centers(state)
                for a in start.indices { maximumDrift = max(maximumDrift, length(now[a]-start[a])) }
            }
            print("DRAG_PAYLOAD mode=\(String(describing: mode)) maxCOMDrift=\(maximumDrift)")
            XCTAssertLessThan(maximumDrift, 0.001)
            for b in 0..<model.bodyCount { XCTAssertLessThan(length(reader.bodyV[b].ang), 0.2) }
        }
    }
}

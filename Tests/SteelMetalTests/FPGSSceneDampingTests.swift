import XCTest
import Metal
import simd
import SteelCore
import SteelDemos
@testable import SteelMetal

final class FPGSSceneDampingTests: XCTestCase {
    func testClosureDamperAndRotorMatchAnalyticRelativeDecay() throws {
        for inertia: Float in [0, 0.4] {
            let body = FPGSBody(mass: 2, inertia: F3(repeating: 2))
            let art = FPGSArticulation(bodies: [body], joints: [FPGSJoint(type: .free, parent: -1, child: 0)])
            var m = FPGSModel(articulations: [art, art], worlds: 1, gravity: .zero,
                closures: [FPGSLoopClosure(bodyA: 0, bodyB: 1, rA: .zero, rB: .zero,
                    lockRotation: false, armature: inertia, passiveDamping: 6)])
            m.groundEnabled = false
            var o = FPGSOptions(); o.iterations = 4; o.velocityIterations = 1; o.angularDamping = 0
            var initial = FPGSState(model: m)
            initial.qd[5] = 2; initial.qd[11] = -2
            let expected: Float = -4 / pow(1 + 0.06/(1+inertia), 20)
            for mode in [nil, FPGSGPUSolveMode.serial, .colored] {
                var state = initial
                if let mode {
                    let gpu = try FPGSMetalSolver(model: m, options: o, solveMode: mode)
                    gpu.upload(initial); try gpu.run(steps: 20, dt: 0.01); gpu.download(into: &state)
                } else {
                    let cpu = FPGSCPUSolver(model: m, options: o)
                    for _ in 0..<20 { try cpu.stepChecked(&state, dt: 0.01) }
                }
                XCTAssertEqual(state.qd[11]-state.qd[5], expected, accuracy: 5e-4)
                XCTAssertEqual(state.qd[11]+state.qd[5], 0, accuracy: 2e-4)
            }
        }
    }


    func testDampingSurvivesArticulationCutsAndDemoCompilation() throws {
        for scene in [Demos.chain(links: 60), Demos.wreckingball(floors: 3), Demos.wreckingball(floors: 6)] {
            let m = try FPGSSceneCompiler.compile(from: scene).model
            let authored = scene.joints.filter { $0.passiveDamping > 0 }.count
            XCTAssertGreaterThan(authored, 0)
            XCTAssertEqual(m.passiveDamping.filter { $0 > 0 }.count/3
                + m.closureDamping.filter { $0 > 0 }.count, authored)
            if scene.name == "chain" { XCTAssertTrue(m.closureDamping.contains { $0 > 0 }) }
        }
    }
}

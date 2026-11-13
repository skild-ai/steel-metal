import XCTest
import Metal
import simd
import SteelCore
import GPUSimDemos
import PhysicsAVBD
@testable import SteelMetal

final class FPGSSceneDampingTests: XCTestCase {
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

    func testDemoDampingQualification() throws {
        guard let path = ProcessInfo.processInfo.environment["FPGS_SCENE_DAMPING_OUTPUT"] else {
            throw XCTSkip("opt-in six-second scene damping comparison")
        }
        try skipUnlessPerformanceReady()
        var records: [[String: Any]] = []
        for name in ["chain", "wreckingball"] {
            var baselinePath: [F3] = []
            for enabled in [false, true] {
                var scene = name == "chain" ? Demos.chain(links: 32) : Demos.wreckingball(floors: 3)
                if !enabled { for j in scene.joints.indices { scene.joints[j].passiveDamping = 0 } }
                let compiled = try FPGSSceneCompiler.compile(from: scene, gravity: F3(0,0,scene.settings.gravity))
                let m = compiled.model
                let collision = try GPUSolver(scene: scene, maxPairsPerBody: 48)
                var o = FPGSOptions(); o.iterations = 4; o.velocityIterations = 1
                o.patchWrenchContacts = false; o.contactRegularization = 0; o.angularDamping = 0
                let gpu = try FPGSMetalSolver(model: m, options: o,
                    capacity: FPGSCapacity(maxRowsPerWorld: compiled.recommendedRowsPerWorld),
                    solveMode: .colored, contactStorage: .externalOnly)
                let reader = FPGSCPUSolver(model: m, options: o)
                var state = compiled.initialState
                let balls = (0..<m.jointCount).filter { m.jointType[$0] == FPGSJointType.ball.rawValue }
                if name == "chain", let j = balls.last {
                    let d = Int(m.jointQdStart[j]); state.qd[d+1] = 1; state.qd[d+2] = 20
                }
                let payload = m.bodyMass.indices.max { m.bodyMass[$0] < m.bodyMass[$1] }!
                gpu.upload(state)
                var sumSpeed: Double = 0, peakSpeed: Float = 0, maxPathError: Float = 0
                var totalTime: Double = 0
                for frame in 0..<360 {
                    let start = Date()
                    for _ in 0..<4 {
                        collision.setDrivenBodyStates(reader.bodyPoseStream(state,
                            sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody).records)
                        let c = try collision.detectRigidContactsMetal()
                        try gpu.run(steps: 1, dt: 1/240, metalContacts: FPGSMetalContactStream(
                            records: c.records, materials: c.materials, pairContactCounts: c.pairContactCounts,
                            pairShapes: c.pairShapes, pairFeatures: c.pairFeatures, pairWorlds: c.pairWorlds,
                            pairCount: c.pairCount, candidatePairCount: c.candidatePairCount, pairCapacity: c.pairCapacity))
                        gpu.download(into: &state)
                    }
                    if frame >= 30 { totalTime += Date().timeIntervalSince(start) }
                    XCTAssertTrue(state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite))
                    for j in balls {
                        let d = Int(m.jointQdStart[j])
                        let speed = simd_length(F3(state.qd[d],state.qd[d+1],state.qd[d+2]))
                        peakSpeed = max(peakSpeed, speed)
                        if frame >= 60 { sumSpeed += Double(speed*speed) }
                    }
                    if name == "wreckingball" && frame < 120 {
                        let position = reader.worldPoses(state)[payload].position
                        if !enabled { baselinePath.append(position) }
                        else { maxPathError = max(maxPathError, simd_length(position-baselinePath[frame])) }
                    }
                }
                let rms = sqrt(sumSpeed / Double(300*max(1,balls.count)))
                if name == "wreckingball" && enabled { XCTAssertLessThan(maxPathError, 0.03) }
                records.append(["scene": name, "damping": enabled, "seconds": 6,
                    "meanFrameMs": totalTime*1000/330, "jointSpeedRMS": rms,
                    "peakJointSpeed": peakSpeed, "firstTwoSecondsPayloadPathDifference": maxPathError])
                print("SCENE_DAMPING \(name) \(enabled): RMS \(rms), peak \(peakSpeed), path \(maxPathError), ms \(totalTime*1000/330)")
            }
        }
        try JSONSerialization.data(withJSONObject: records, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: path))
    }
}

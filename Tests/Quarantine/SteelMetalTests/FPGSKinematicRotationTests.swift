import XCTest
import simd
import SteelCore
import PhysicsAVBD
import GPUSimDemos
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSKinematicRotationTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSKinematicRotationTests {
    func testRotatingGeometryReachesBothContactProducers() throws {
        var scene = PhysicsScene(name: "moving collision fixture")
        let bar = scene.addBody(size: F3(2,0.1,0.1), density: 0, friction: 0.5, position: .zero)
        scene.addSpinner(SceneSpinner(body: bar, axis: F3(0,0,1), omega: 1))
        _ = scene.addBody(size: F3(repeating: 0.2), density: 1, friction: 0.5, position: F3(0,0.7,0))
        let compiled = try FPGSSceneCompiler.compile(from: scene)
        let reader = FPGSCPUSolver(model: compiled.model)
        let cpu = try RigidContactCPUProducer(scene: scene)
        let gpu = try GPUSolver(scene: scene)
        for time in [0.0, Double.pi/2, 0.0] {
            var state = compiled.initialState; state.time = time
            let poses = reader.bodyPoseStream(state,
                sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
            let cpuContacts = try cpu.detect(poses: poses, capacity: 64)
            gpu.setDrivenBodyStates(poses.records)
            let gpuContacts = try gpu.detectRigidContacts(capacity: 64)
            if time == 0 {
                XCTAssertEqual(cpuContacts.count, 0)
                XCTAssertEqual(gpuContacts.count, 0)
            } else {
                XCTAssertGreaterThan(cpuContacts.count, 0)
                XCTAssertGreaterThan(gpuContacts.count, 0)
            }
        }
    }

    func testCompilerPreservesTreadmillMotionAndRejectsMovingJointAnchor() throws {
        var scene = Demos.treadmill()
        XCTAssertTrue(FPGSSceneCompiler.supports(scene))
        let compiled = try FPGSSceneCompiler.compile(from: scene)
        XCTAssertEqual(compiled.model.kinematicRotations.count, 8)
        for motion in compiled.model.kinematicRotations {
            XCTAssertEqual(motion.angularVelocity, F3(0,1.2,0))
        }
        scene.spinners[0].body = scene.bodies.firstIndex(where: \.isDynamic)!
        XCTAssertFalse(FPGSSceneCompiler.supports(scene))
    }

    func testTreadmillTransport() throws {
        let env = ProcessInfo.processInfo.environment
        guard let output = env["FPGS_TREADMILL_TRANSPORT_OUTPUT"] else {
            throw XCTSkip("opt-in driven conveyor qualification")
        }
        var results: [[String: Any]] = []
        let steps = max(720, env["FPGS_TREADMILL_STEPS"].flatMap(Int.init) ?? 720)
        let boxes = max(0, env["FPGS_TREADMILL_BOXES"].flatMap(Int.init) ?? 8)

        let forceDt: Float = 1/240
        let modes = FPGSGPUSolveMode.allCases.filter {
            env["FPGS_TREADMILL_MODE"] == nil || $0.rawValue == env["FPGS_TREADMILL_MODE"]
        }
        let speeds: [Float] = env["FPGS_TREADMILL_SPEED"].flatMap(Float.init).map { [$0] } ?? [0,1.2,-1.2]
        XCTAssertFalse(modes.isEmpty)
        for mode in modes {
            for speed in speeds {
                var scene = Demos.treadmill(boxes: boxes)
                for i in scene.spinners.indices { scene.spinners[i].omega = speed }
                let compiled = try FPGSSceneCompiler.compile(from: scene,
                    gravity: F3(0,0,scene.settings.gravity))
                let m = compiled.model
                let planks = Set(scene.joints.flatMap { [$0.bodyA,$0.bodyB] })
                    .compactMap { compiled.bodyMap.fpgsBodyOfSceneBody[$0] }.sorted()
                let capacity = FPGSCapacity(maxRowsPerWorld: compiled.recommendedRowsPerWorld)
                var options = FPGSOptions(); options.iterations = 2; options.velocityIterations = 1
                if let value = env["FPGS_TREADMILL_CLOSURE_GAMMA"] {
                    options.closureCompliance = try XCTUnwrap(Float(value))
                }
                let gpu = try FPGSMetalSolver(model: m, options: options, capacity: capacity, solveMode: mode)

                let reader = FPGSCPUSolver(model: m, options: options, capacity: capacity)
                let collision = try GPUSolver(scene: scene, maxPairsPerBody: 48)
                var state = compiled.initialState
                gpu.upload(state)
                var circulation: Double = 0, samples = 0
                var peakGap: Float = 0, peakSpeed: Float = 0
                var fullPeakGap: Float = 0
                var peakStep = 0, peakLinearizedGap: Float = 0
                var peakPreviousGap: Float = 0, peakRecoveryError: Float = 0
                for step in 0..<steps {
                    var previous = state
                    do {
                    previous = state
                    collision.setDrivenBodyStates(reader.bodyPoseStream(state,
                        sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody).records)
                    let contacts = try collision.detectRigidContactsMetal()
                    try gpu.run(steps: 1, dt: forceDt, metalContacts: contacts)
                    gpu.download(into: &state)
                    } catch {
                        results.append(["mode": mode.rawValue, "speed": speed,
                            "step": step, "time": state.time, "failure": String(describing: error),

                            "fullPeakClosureGap": fullPeakGap, "peakCOMSpeed": peakSpeed])
                        try JSONSerialization.data(withJSONObject: results, options: [.prettyPrinted,.sortedKeys])
                            .write(to: URL(fileURLWithPath: output))
                        throw error
                    }
                    let bodies = reader.worldBodyStates(state)
                    for b in bodies { peakSpeed = max(peakSpeed,length(b.linearVelocity)) }
                    for c in m.closureBodyA.indices {
                        let a = Int(m.closureBodyA[c]), b = Int(m.closureBodyB[c])
                        let pA = a < 0 ? m.closureRA[c] : bodies[a].pose.point(m.closureRA[c])
                        let gap = length(pA-bodies[b].pose.point(m.closureRB[c]))
                        if gap > fullPeakGap {
                            fullPeakGap = gap; peakStep = step
                            // Separate the frozen constraint-stage prediction
                            // from the actual nonlinear configuration update.
                            var frozen = previous
                            frozen.qd = Array(UnsafeBufferPointer(start:
                                gpu.bVSnap.contents().assumingMemoryBound(to: Float.self), count: m.dofCount))
                            let before = reader.worldBodyStates(frozen)
                            let xA = a < 0 ? m.closureRA[c] : before[a].pose.point(m.closureRA[c])
                            let xB = before[b].pose.point(m.closureRB[c])
                            let vA = a < 0 ? F3.zero : before[a].linearVelocity
                                + cross(before[a].angularVelocity, before[a].pose.rotation.act(m.closureRA[c]))
                            let vB = before[b].linearVelocity
                                + cross(before[b].angularVelocity, before[b].pose.rotation.act(m.closureRB[c]))
                            let oldGap = xA-xB, predicted = oldGap+(vA-vB)/240
                            peakPreviousGap = length(oldGap)
                            peakLinearizedGap = length(predicted)
                            peakRecoveryError = length(predicted-(1-options.beta)*oldGap)
                        }
                    }
                    if step >= steps - 240 {
                        circulation += Double(planks.reduce(Float(0)) {
                            $0 + dot(bodies[$1].linearVelocity,bodies[$1].pose.rotation.act(F3(1,0,0)))
                        }) / Double(planks.count)
                        samples += 1
                        for c in m.closureBodyA.indices {
                            let a = Int(m.closureBodyA[c]), b = Int(m.closureBodyB[c])
                            let pA = a < 0 ? m.closureRA[c] : bodies[a].pose.point(m.closureRA[c])
                            peakGap = max(peakGap,length(pA-bodies[b].pose.point(m.closureRB[c])))
                        }
                    }
                }
                circulation /= Double(samples)
                XCTAssertEqual(state.time, Double(steps)*Double(Float(1)/240), accuracy: 1e-9)
                results.append(["mode": mode.rawValue, "speed": speed,
                    "steps": steps, "boxes": boxes, "time": state.time,

                    "closureGamma": options.closureCompliance,
                    "circulation": circulation, "peakClosureGap": peakGap,
                    "fullPeakClosureGap": fullPeakGap, "peakCOMSpeed": peakSpeed,
                    "peakStep": peakStep,
                    "peakLinearizedClosureGap": peakLinearizedGap,
                    "peakPreviousClosureGap": peakPreviousGap,
                    "peakRecoveryError": peakRecoveryError])
                try JSONSerialization.data(withJSONObject: results, options: [.prettyPrinted,.sortedKeys])
                    .write(to: URL(fileURLWithPath: output))
                XCTAssertLessThan(peakGap, 0.02, "\(mode) speed=\(speed)")
                XCTAssertLessThan(fullPeakGap, 0.02, "full trajectory \(mode) speed=\(speed)")
                if speed != 0 {
                    XCTAssertGreaterThan(circulation * Double(speed.sign == .minus ? -1 : 1), 0.1,
                        "\(mode) roller speed=\(speed)")
                } else {
                    XCTAssertLessThan(abs(circulation), 0.1, "unpowered belt should not self-drive")
                }
            }
        }
    }
}

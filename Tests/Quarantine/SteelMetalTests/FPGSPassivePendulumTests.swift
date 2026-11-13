import XCTest
import Metal
import simd
import SteelCore
import GPUSimDemos
import PhysicsAVBD
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSPassivePendulumTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSPassivePendulumTests {
    func testCPUProductionPendulumEnergy() throws {
        try checkCPUProductionPendulum(scale:1)
    }

    func testCPUProductionLargePendulumEnergy() throws {
        try checkCPUProductionPendulum(scale:4)
    }

    private func checkCPUProductionPendulum(scale:Int) throws {
        let duration = 60.0
        let scene = try XCTUnwrap(Demos.make("pendulum", scale: scale, params: [:]))
        let compiled = try FPGSSceneCompiler.compile(from: scene, gravity: F3(0,0,scene.settings.gravity), budget: .cpu)
        var options = FPGSOptions(); options.iterations = 4; options.velocityIterations = 1
        options.patchWrenchContacts = false
        let cpu = FPGSCPUSolver(model: compiled.model, options: options, capacity: FPGSCapacity(maxRowsPerWorld: compiled.recommendedRowsPerWorld), contactStorage: .externalOnly)
        let producer = try RigidContactCPUProducer(scene: scene)
        var state = compiled.initialState
        let audit = FPGSIntegrationAuditTests()
        let sample = audit.measure(cpu, state)
        let initial = sample.energy
        let anchor = scene.joints[0].rA
        let energyScale = compiled.model.bodyMass.indices.reduce(0.0) { sum, b in
            let p = sample.positions[b]
            let radius = length(F3(Float(p[0]), Float(p[1]), Float(p[2])) - anchor)
            return sum + Double(compiled.model.bodyMass[b] * length(compiled.model.gravity) * radius)
        }
        let completedPenetration = penetrationSampler(scene: scene, compiled: compiled)
        var peak = initial, peakPenetration = 0.0
        var timings: [Double] = []
        let interval = Double(Float(1.0/240))
        var remaining = interval
        var elapsed = 0.0, nextAudit = 0.5, nextPenetration = 0.1
        var step = 0
        while elapsed < duration {
            let start = DispatchTime.now().uptimeNanoseconds
            let poses = cpu.bodyPoseStream(state,sceneBodyOfFPGSBody:compiled.bodyMap.sceneBodyOfFPGSBody)
            let maximum = min(Float(remaining),Float(duration-elapsed))
            let (contacts,h) = try producer.detect(poses:poses,capacity:compiled.recommendedRowsPerWorld*8,
                maximumTimeStep:maximum)
            do { try cpu.step(&state,contacts:contacts,dt:h) }
            catch { return XCTFail("CPU pendulum scale \(scale) failed at \(elapsed) seconds: \(error)") }
            elapsed += Double(h); step += 1
            remaining -= Double(h)
            if remaining <= 0 { remaining = interval }
            timings.append(Double(DispatchTime.now().uptimeNanoseconds-start)*1e-6)
            if elapsed >= nextPenetration {
                peakPenetration = max(peakPenetration,completedPenetration(cpu.worldPoses(state)))
                nextPenetration += 0.1
            }
            if elapsed >= nextAudit {
                let energy = audit.measure(cpu,state).energy
                peak = max(peak,energy)
                XCTAssertTrue(energy.isFinite)
                if !energy.isFinite || energy > initial + energyScale*0.02 {
                    return XCTFail("CPU pendulum generated excessive energy at substep \(step): \(energy) vs \(initial)")
                }
                nextAudit += 0.5
            }
        }
        timings.sort()
        print("CPU_PENDULUM_COST_MS", scale, "mean", timings.reduce(0,+)/Double(timings.count),
              "p99", timings[Int(Double(timings.count-1)*0.99)], "max", timings.last!,
              "penetration", peakPenetration,"peakEnergy",peak,"initialEnergy",initial,"steps",step,"frameMs",timings.reduce(0,+)/(duration*60))
        XCTAssertLessThanOrEqual(peakPenetration, 0.01, "completed-pose self penetration")
    }

    func testTwentySecondEnergyAndContactBounds() throws {
        guard let output = ProcessInfo.processInfo.environment["FPGS_PASSIVE_PENDULUM_OUTPUT"] else {
            throw XCTSkip("opt-in twenty-second passive-articulation scene gate")
        }
        let scene = Demos.pendulum(links: 20, massRatio: 100)
        let compiled = try FPGSSceneCompiler.compile(from: scene, gravity: F3(0, 0, -10))
        let model = compiled.model
        var options = FPGSOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let capacity = FPGSCapacity(maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        let reader = FPGSCPUSolver(model: model, options: options, capacity: capacity)
        let audit = FPGSIntegrationAuditTests()
        let initial = audit.measure(reader, compiled.initialState)
        let completedPenetration = penetrationSampler(scene: scene, compiled: compiled)

        // Available gravitational swing energy about the fixed anchor, not
        // absolute potential energy (which depends on the coordinate origin).
        let anchor = scene.joints[0].rA
        let energyScale = initial.kinetic + model.bodyMass.indices.reduce(0.0) { sum, b in
            let p = initial.positions[b]
            let radius = length(F3(Float(p[0]), Float(p[1]), Float(p[2])) - anchor)
            return sum + Double(model.bodyMass[b] * length(model.gravity) * radius)
        }
        let thickness = scene.colliders.map { min($0.size.x, min($0.size.y, $0.size.z)) }.min()!
        let penetrationBound = min(0.01, Double(thickness) * 0.1)
        let energyBound = energyScale * 0.02
        let rate = 240, steps = 20 * rate
        var records: [[String: Any]] = []
        for mode in FPGSGPUSolveMode.allCases {
            let gpu = try FPGSMetalSolver(model: model, options: options,
                capacity: capacity, solveMode: mode)
            let collision = try GPUSolver(scene: scene, maxPairsPerBody: 48)
            var state = compiled.initialState
            gpu.upload(state)
            var peakEnergy = initial.energy
            var peakFresh: Float = 0, peakCarried: Float = 0, peakSpeed: Float = 0
            var peakCompleted = 0.0, overlapAtWorstTransport = 0.0
            var worstTransportStep = 0
            var completed = 0
            var checkpoints: [[String: Any]] = []
            for step in 1...steps {
                let before = reader.worldPoses(state)
                collision.setDrivenBodyStates(reader.bodyPoseStream(state,
                    sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody).records)
                try collision.synchronize()
                let contacts = try collision.detectRigidContactsMetal()
                try gpu.run(steps: 1, dt: 1 / Float(rate), metalContacts: FPGSMetalContactStream(
                    records: contacts.records, materials: contacts.materials,
                    pairContactCounts: contacts.pairContactCounts, pairShapes: contacts.pairShapes,
                    pairFeatures: contacts.pairFeatures, pairWorlds: contacts.pairWorlds,
                    pairCount: contacts.pairCount, candidatePairCount: contacts.candidatePairCount,
                    pairCapacity: contacts.pairCapacity))
                gpu.download(into: &state)
                XCTAssertTrue(state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite))
                let sample = audit.measure(reader, state)
                peakEnergy = max(peakEnergy, sample.energy)
                peakSpeed = max(peakSpeed, state.qd.map(abs).max() ?? 0)
                let after = reader.worldPoses(state)
                let completedDepth = completedPenetration(after)
                peakCompleted = max(peakCompleted, completedDepth)
                let priorCarried = peakCarried
                let counts = contacts.pairContactCounts.contents().assumingMemoryBound(to: Int32.self)
                let witnesses = contacts.records.contents().assumingMemoryBound(to: RigidContactRecord.self)
                func point(_ shape: Int32, _ local: F3, _ poses: [Transform]) -> F3 {
                    guard shape >= 0,
                          let body = compiled.bodyMap.fpgsBodyOfSceneBody[scene.colliders[Int(shape)].body]
                    else { return local }
                    return poses[body].point(local)
                }
                for pair in 0..<contacts.pairCount {
                    for slot in 0..<min(8, max(0, Int(counts[pair]))) {
                        let w = witnesses[pair * 8 + slot]
                        func depth(_ poses: [Transform]) -> Float {
                            dot(w.normal, point(w.shapeA, w.pointA, poses) - point(w.shapeB, w.pointB, poses))
                                + w.thicknessA + w.thicknessB
                        }
                        peakFresh = max(peakFresh, depth(before))
                        peakCarried = max(peakCarried, depth(after))
                    }
                }
                if peakCarried > priorCarried { overlapAtWorstTransport = completedDepth; worstTransportStep = step }
                completed = step
                if step.isMultiple(of: rate) {
                    checkpoints.append(["step": step, "energy": sample.energy,
                        "peakEnergy": peakEnergy, "peakFreshPenetration": peakFresh,
                        "peakCarriedPenetration": peakCarried, "peakCompletedPenetration": peakCompleted])
                }
                // Abort an obviously failed experiment without producing
                // thousands of duplicate assertions or an oversized trace.
                if peakEnergy - initial.energy > 10 * energyBound || peakFresh > thickness { break }
            }
            let record: [String: Any] = ["mode": mode.rawValue, "steps": completed,
                "expectedSteps": steps, "rate": rate, "iterations": options.iterations,
                "velocityIterations": options.velocityIterations,
                "contactRegularization": options.contactRegularization,
                "initialEnergy": initial.energy, "peakEnergyIncrease": peakEnergy - initial.energy,
                "energyScale": energyScale, "energyBound": energyBound,
                "peakFreshPenetration": peakFresh, "peakCarriedPenetration": peakCarried,
                "peakCompletedPenetration": peakCompleted, "overlapAtWorstTransport": overlapAtWorstTransport,
                "worstTransportStep": worstTransportStep,
                "penetrationBound": penetrationBound, "peakJointSpeed": peakSpeed,
                "checkpoints": checkpoints]
            records.append(record)
            try JSONSerialization.data(withJSONObject: records, options: [.sortedKeys])
                .write(to: URL(fileURLWithPath: output), options: .atomic)
            print("PASSIVE_PENDULUM \(mode): \(record)")
            XCTAssertEqual(completed, steps)
            XCTAssertLessThanOrEqual(peakEnergy - initial.energy, energyBound, "\(mode) artificial energy growth")
            XCTAssertLessThanOrEqual(Double(peakFresh), penetrationBound, "\(mode) fresh contact depth")
            XCTAssertLessThanOrEqual(peakCompleted, penetrationBound, "\(mode) independently measured completed overlap")
        }
    }
}

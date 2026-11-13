import XCTest
import Metal
import simd
import SteelCore
import GPUSimDemos
import PhysicsAVBD
@testable import SteelMetal

// Quarantined from Tests/SteelMetalTests/FPGSClosureArmatureTests.swift: these members need modules or
// scenes that are not in this repository (see Tests/Quarantine/README.md).
// To restore, move them back into the type in the kept file.

extension FPGSClosureArmatureTests {
    func testLiveRotorSceneEnergyAudit() throws {
        let env = ProcessInfo.processInfo.environment
        guard let output = env["FPGS_ROTOR_AUDIT_OUTPUT"] else {
            throw XCTSkip("opt-in long-horizon rotor scene diagnostics")
        }
        let name = env["FPGS_ROTOR_AUDIT_SCENE"] ?? "bridge"
        let steps = max(1, env["FPGS_ROTOR_AUDIT_STEPS"].flatMap(Int.init) ?? 2400)
        let rate = try XCTUnwrap(Float(env["FPGS_ROTOR_AUDIT_RATE"] ?? "240"))
        guard rate.isFinite && rate > 0 else { return XCTFail("audit rate must be positive and finite") }
        let compact = env["FPGS_ROTOR_AUDIT_COMPACT"] == "1"
        let scale = max(1,env["FPGS_ROTOR_AUDIT_SCALE"].flatMap(Int.init) ?? 1)
        let trigger = env["FPGS_ROTOR_AUDIT_TRIGGER"].flatMap(Float.init)
        let externalOnly = env["FPGS_ROTOR_AUDIT_STORAGE"] == "external"
        let mode = try XCTUnwrap(FPGSGPUSolveMode(rawValue: env["FPGS_ROTOR_AUDIT_MODE"] ?? "colored"))
        // Optional interaction qualification: grab the heaviest dynamic body
        // at one second, move it sideways, then release at two seconds.
        let drag = env["FPGS_ROTOR_AUDIT_DRAG"] == "1"
        let dragCadence = max(1, env["FPGS_ROTOR_AUDIT_DRAG_CADENCE"].flatMap(Int.init) ?? 1)
        let scene = try XCTUnwrap(Demos.make(name, scale: scale))
        let compiled = try FPGSSceneCompiler.compile(from: scene,
            gravity: F3(0, 0, scene.settings.gravity))
        let m = compiled.model
        let schedule = FPGSClosureSchedule(m)
        let waves = (0..<schedule.waveStart.count-1).map {
            schedule.waveStart[$0+1]-schedule.waveStart[$0]
        }
        let capacity = FPGSCapacity(maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        var o = FPGSOptions(); o.iterations = 2; o.velocityIterations = 1
        o.closureExtraIterations = max(0, env["FPGS_ROTOR_AUDIT_CLOSURE_ITERATIONS"].flatMap(Int.init) ?? 0)
        let reader = FPGSCPUSolver(model: m, options: o, capacity: capacity)
        let gpu = try FPGSMetalSolver(model: m, options: o, capacity: capacity, solveMode: mode,
            contactStorage: externalOnly ? .externalOnly : .compatible)

        let collision = try GPUSolver(scene: scene, maxPairsPerBody: 48)
        var state = compiled.initialState
        gpu.upload(state)
        let audit = FPGSIntegrationAuditTests()
        var samples: [[String: Any]] = []
        var peak: Float = 0
        var failure = "none"
        let h: Float = 1/rate
        let dragBody = m.bodyMass.indices.max { m.bodyMass[$0] < m.bodyMass[$1] }!
        var dragTarget: F3?
        func energy(_ s: FPGSState) -> [String: Any] {
            let e = audit.measure(reader, s)
            var result: [String: Any] = ["kinetic": e.kinetic, "potential": e.potential,
                                        "energy": e.energy]
            var comSpeed: Float = 0, angularSpeed: Float = 0
            for b in 0..<m.bodyCount {
                let art = Int(m.jointArticulation[reader.jointOfBody(b)])
                let v = reader.bodyV[b]
                comSpeed = max(comSpeed,length(v.lin + cross(v.ang,
                    reader.bodyComWorld[b]-reader.articulationOrigin[art])))
                angularSpeed = max(angularSpeed,length(v.ang))
            }
            result["maxCOMSpeed"] = comSpeed; result["maxAngularSpeed"] = angularSpeed
            if !compact { result["bodyKinetic"] = e.bodyKinetic }
            return result
        }
        func saveAudit(complete: Bool) throws {
            try JSONSerialization.data(withJSONObject: ["scene": name, "scale": scale,
                "mode": mode.rawValue, "drag": drag, "dragCadence": dragCadence,
                "storage": externalOnly ? "external" : "compatible", "dt": h, "steps": steps,
                "closureExtraIterations": o.closureExtraIterations,
                "orderedClosureWaveWidths": waves,

                "failure": complete ? failure : "incomplete checkpoint", "peakSpeed": peak, "samples": samples], options: [.sortedKeys])
                .write(to: URL(fileURLWithPath: output),options: .atomic)
        }
        samples.append(["step": 0, "integrated": energy(state)])
        for step in 1...steps {
            if drag {
                if step > Int(rate) && step <= 2 * Int(rate) {
                    if dragTarget == nil {
                        dragTarget = reader.worldPoses(state)[dragBody].position + F3(0.4, 0.3, 0)
                    }
                    if (step - Int(rate) - 1).isMultiple(of: dragCadence) {
                        state.appliedTau = Array(repeating: 0, count: m.dofCount)
                        let mass = m.bodyMass[dragBody]
                        reader.applyPointSpring(body: dragBody, localAnchor: .zero, worldTarget: dragTarget!,
                            stiffness: min(50 * max(1, mass), 0.2 * mass / (h * h)),
                            damping: min(8 * max(1, mass), 0.5 * mass / h), state: &state)
                        gpu.uploadControls(state)
                    }
                } else if state.appliedTau.contains(where: { $0 != 0 }) {
                    state.appliedTau = Array(repeating: 0, count: m.dofCount)
                    gpu.uploadControls(state)
                }
            }
            let previous = state
            collision.setDrivenBodyStates(reader.bodyPoseStream(state,
                sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody).records)
            try collision.synchronize()
            let c = try collision.detectRigidContactsMetal()
            try gpu.run(steps: 1, dt: h, metalContacts: FPGSMetalContactStream(
                records: c.records, materials: c.materials, pairContactCounts: c.pairContactCounts,
                pairShapes: c.pairShapes, pairFeatures: c.pairFeatures, pairWorlds: c.pairWorlds,
                pairCount: c.pairCount, candidatePairCount: c.candidatePairCount, pairCapacity: c.pairCapacity))
            gpu.download(into: &state)
            guard state.q.allSatisfy(\.isFinite), state.qd.allSatisfy(\.isFinite) else {
                failure = "non-finite state at \(step)"; XCTFail(failure); break
            }
            let speed = state.qd.map(abs).max() ?? 0
            peak = max(peak, speed)
            if let trigger, speed < trigger {
                if step.isMultiple(of: 120) {
                    FileHandle.standardError.write(Data("trigger audit \(name): step \(step), peak speed \(peak)\n".utf8))
                }
                continue
            }
            var record: [String: Any] = ["step": step, "speed": speed, "integrated": energy(state)]
            for (label, buffer) in [("predictor", gpu.bVHat), ("position", gpu.bVSnap), ("relaxed", gpu.bVOut)] {
                var frozen = previous
                frozen.qd = Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self), count: m.dofCount))
                record[label] = energy(frozen)
            }
            if trigger != nil {
                record["before"] = energy(previous)
                record["previousQ"] = previous.q; record["previousQd"] = previous.qd
                record["q"] = state.q; record["qd"] = state.qd
                record["sceneBodyOfFPGSBody"] = compiled.bodyMap.sceneBodyOfFPGSBody
                let rows = gpu.debugSnapshot().rowCount
                record["rowCount"] = rows; record["rowStride"] = gpu.rowBlockDofs*2
                var buffers: [String:String] = [:]
                for (key,buffer,count) in [
                    ("predictorVelocity",gpu.bVHat,m.dofCount),
                    ("positionVelocity",gpu.bVSnap,m.dofCount),
                    ("terminalVelocity",gpu.bVOut,m.dofCount),
                    ("rowMeta",gpu.bRowBlockMeta,rows*8),
                    ("rowJ",gpu.bRowJ,rows*gpu.rowBlockDofs*2),
                    ("rowY",gpu.bRowY,rows*gpu.rowBlockDofs*2),
                    ("rowRhs",gpu.bRowRhs,rows),("rowRhsU",gpu.bRowRhsU,rows),
                    ("rowType",gpu.bRowType,rows),("rowMu",gpu.bRowMu,rows),
                    ("positionLambda",gpu.bPositionLambda,rows),("terminalLambda",gpu.bRowLambda,rows)] {
                    buffers[key] = Data(bytes:buffer.contents(),count:count*4).base64EncodedString()
                }
                record["buffersLittleEndian32"] = buffers
            }
            let poses = reader.worldPoses(state)
            let previousPoses = reader.worldPoses(previous)
            func witnessPenetration(_ bodyPoses: [Transform]) -> Float {
                let counts = c.pairContactCounts.contents().assumingMemoryBound(to: Int32.self)
                let records = c.records.contents().assumingMemoryBound(to: RigidContactRecord.self)
                func point(_ shape: Int32,_ local: F3) -> F3 {
                    guard shape >= 0 else { return local }
                    let sceneBody = scene.colliders[Int(shape)].body
                    guard scene.bodies[sceneBody].isDynamic,
                          let body = compiled.bodyMap.fpgsBodyOfSceneBody[sceneBody] else { return local }
                    return bodyPoses[body].point(local)
                }
                var peak: Float = 0
                for pair in 0..<c.pairCount {
                    for i in 0..<min(8,max(0,Int(counts[pair]))) {
                        let r = records[pair*8+i]
                        let depth = simd_dot(r.normal,point(r.shapeA,r.pointA)-point(r.shapeB,r.pointB))
                            + r.thicknessA+r.thicknessB
                        peak = max(peak,depth)
                    }
                }
                return peak
            }
            // The first value uses fresh collision witnesses. The second
            // transports those same witnesses; it cannot detect a new feature.
            record["freshWitnessPenetration"] = witnessPenetration(previousPoses)
            record["carriedWitnessPenetration"] = witnessPenetration(poses)
            let closureGap: Float = m.closureBodyA.indices.map { c in
                let a = Int(m.closureBodyA[c]), b = Int(m.closureBodyB[c])
                return simd_length((a < 0 ? m.closureRA[c] : poses[a].point(m.closureRA[c])) - poses[b].point(m.closureRB[c]))
            }.max() ?? 0
            record["closureGap"] = closureGap
            if !compact { record["qd"] = state.qd }
            samples.append(record)
            if trigger != nil { failure = "speed trigger at step \(step)"; break }
            if step.isMultiple(of: 60) {
                FileHandle.standardError.write(Data("rotor audit \(name): step \(step), peak speed \(peak), gap \(closureGap)\n".utf8))
                try saveAudit(complete: false)
            }
            if speed > 1000 { failure = "severe velocity growth at \(step)"; break }
        }
        if peak >= 100 && failure == "none" { failure = "original scene speed gate exceeded" }
        try saveAudit(complete: true)
        XCTAssertLessThan(peak, 100, "original scene speed gate; audit continues to locate the energy source")
    }

    func testRestoredScenesProduceValidInitialContacts() throws {
        for name in ["gaudifunicular", "bridge", "tensegrity"] {
            let scene = try XCTUnwrap(Demos.make(name, scale: 1))
            let compiled = try FPGSSceneCompiler.compile(from: scene)
            let reader = FPGSCPUSolver(model: compiled.model)
            let producer = try GPUSolver(scene: scene, maxPairsPerBody: 48)
            producer.setDrivenBodyStates(reader.bodyPoseStream(compiled.initialState,
                sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody).records)
            try producer.synchronize()
            let contacts = try producer.detectRigidContactsMetal()
            let count = contacts.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)
            let records = contacts.records.contents().assumingMemoryBound(to: RigidContactRecord.self)
            for p in 0..<contacts.pairCount { for k in 0..<Int(count[p]) {
                let r = records[p*8+k]
                let length = simd_length(r.normal)
                XCTAssertTrue(length.isFinite && abs(length-1) < 1e-4,
                    "\(name) pair \(p) shapes \(r.shapeA)/\(r.shapeB): \(r)")
            } }
        }
    }
}

import Foundation
import XCTest
import Metal
import simd
import SteelCore
import GPUSimDemos
import PhysicsAVBD
@testable import SteelMetal

/// Compare completed interactive frames: same scene, timestep, substeps and
/// configured full-row passes. FPGS's conditional correction work is reported
/// separately; iterations are not equivalent numerical operations across solvers.
final class FPGSBackendLatencyTests: XCTestCase {
    func testMatchedFrameLatency() throws {
        let env = ProcessInfo.processInfo.environment
        guard let output = env["FPGS_BACKEND_LATENCY_OUTPUT"] else {
            throw XCTSkip("opt-in matched backend frame benchmark")
        }
        try skipUnlessPerformanceReady()
        let backend = env["FPGS_BACKEND_LATENCY_BACKEND"] ?? "colored"
        guard ["avbd", "colored", "serial", "resident"].contains(backend) else {
            return XCTFail("invalid benchmark backend")
        }
        let name = env["FPGS_BACKEND_LATENCY_SCENE"] ?? "robotdrop"
        let scale = Int(env["FPGS_BACKEND_LATENCY_SCALE"] ?? "2") ?? 0
        let frames = Int(env["FPGS_BACKEND_LATENCY_FRAMES"] ?? "180") ?? 0
        let substeps = Int(env["FPGS_BACKEND_LATENCY_SUBSTEPS"] ?? "4") ?? 0
        let passes = Int(env["FPGS_BACKEND_LATENCY_PASSES"] ?? "3") ?? 0
        let publication = env["FPGS_BACKEND_LATENCY_FRAME_PUBLICATION"] ?? "continuous"
        guard ["none", "continuous", "teleport"].contains(publication) else {
            return XCTFail("invalid frame publication mode")
        }
        guard frames > 15, substeps > 0, passes >= 2 else { return XCTFail("invalid benchmark budget") }
        var scene = try XCTUnwrap(Demos.make(name, scale: scale, params: [:]))
        let frameDt = scene.settings.dt
        scene.settings.dt = frameDt / Float(substeps)
        scene.settings.iterations = passes
        let collision = try GPUSolver(scene: scene, maxPairsPerBody: 48)
        collision.profiling = backend == "avbd" && env["FPGS_BACKEND_LATENCY_PROFILE"] == "1"
        var options = FPGSOptions()
        options.iterations = passes - 1
        options.velocityIterations = 1
        options.patchWrenchContacts = env["FPGS_BACKEND_LATENCY_PATCH"] != "0"
        options.contactRegularization = Float(env["FPGS_BACKEND_LATENCY_REGULARIZATION"] ?? "0") ?? 0
        options.angularDamping = 0 // Both use only the authored scene damping.
        options.impactCompletionIterations = env["FPGS_BACKEND_LATENCY_COMPLETION"].flatMap { Int($0) }
        if let omega = env["FPGS_BACKEND_LATENCY_OMEGA"].flatMap({ Float($0) }) { options.omega = omega }
        options.concurrentContactsPerBody = env["FPGS_BACKEND_LATENCY_CONCURRENCY"].flatMap { Int($0) } ?? 1
        options.contactMargin = scene.settings.collisionMargin
        var compiled: FPGSCompiledScene?
        var state: FPGSState?
        var gpu: FPGSMetalSolver?
        var resident: FPGSResidentSolver?
        var reader: FPGSCPUSolver?
        if backend == "resident" {
            // One command per frame: device poses, collision, device contact
            // preparation and coloring, and all substeps, with one wait.
            let c = try FPGSSceneCompiler.compile(from: scene,
                gravity: F3(0, 0, scene.settings.gravity), budget: .metal)
            compiled = c; state = c.initialState
            resident = try FPGSResidentSolver(model: c.model, initialState: c.initialState,
                producer: collision, bodyTargets: c.bodyMap.sceneBodyOfFPGSBody,
                worldOrigins: [.zero], options: options,
                capacity: FPGSCapacity(maxRowsPerWorld: Int(env["FPGS_BACKEND_LATENCY_ROWS"] ?? "") ?? c.recommendedRowsPerWorld),
                solveMode: .colored)
            reader = FPGSCPUSolver(model: c.model, options: options, contactStorage: .externalOnly)
        } else if backend != "avbd" {
            let c = try FPGSSceneCompiler.compile(from: scene,
                gravity: F3(0, 0, scene.settings.gravity), budget: .metal)
            compiled = c; state = c.initialState
            gpu = try FPGSMetalSolver(model: c.model, options: options,
                capacity: FPGSCapacity(maxRowsPerWorld: Int(env["FPGS_BACKEND_LATENCY_ROWS"] ?? "") ?? c.recommendedRowsPerWorld),
                solveMode: try XCTUnwrap(FPGSGPUSolveMode(rawValue: backend)), contactStorage: .externalOnly)
            reader = FPGSCPUSolver(model: c.model, options: options, contactStorage: .externalOnly)
            gpu!.upload(c.initialState)
        }
        var samples: [[String: Any]] = []
        var maximumLinearSpeed: Float = 0, maximumAngularSpeed: Float = 0
        var maximumAnchorSeparation: Float = 0
        // Physical quality of the same frames: kinetic energy of dynamic
        // bodies and the deepest box-corner penetration below the floor.
        let dynamicBodies = scene.bodies.indices.filter { scene.bodies[$0].density > 0 }
        let bodyMass = scene.bodies.map { $0.density * $0.size.x * $0.size.y * $0.size.z }
        var groundPenetrationMax: Float = 0
        var popTraced = false
        let popTrace = env["FPGS_BACKEND_LATENCY_POP_TRACE"]
        for frame in 0..<frames {
            let start = DispatchTime.now().uptimeNanoseconds
            if let resident {
                resident.profileNextStep = env["FPGS_BACKEND_LATENCY_PROFILE"] == "1"
                try resident.run(steps: substeps, dt: scene.settings.dt)
                try resident.download(into: &state!)
            } else if let gpu, let reader, let compiled {
                for _ in 0..<substeps {
                    collision.setDrivenBodyStates(reader.bodyPoseStream(state!,
                        sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody).records)
                    let contacts = try collision.detectRigidContactsMetal()
                    try gpu.run(steps: 1, dt: scene.settings.dt,
                        metalContacts: FPGSMetalContactStream(records: contacts.records,
                            materials: contacts.materials, pairContactCounts: contacts.pairContactCounts,
                            pairShapes: contacts.pairShapes, pairFeatures: contacts.pairFeatures,
                            pairWorlds: contacts.pairWorlds, pairCount: contacts.pairCount,
                            candidatePairCount: contacts.candidatePairCount, pairCapacity: contacts.pairCapacity))
                    gpu.download(into: &state!)
                }
            } else {
                for _ in 0..<substeps { try collision.submitStep() }
                try collision.synchronize()
            }
            if publication != "none", resident == nil, let reader, let compiled, let state {
                let poses = reader.bodyPoseStream(state,
                    sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
                if publication == "teleport" { collision.setBodyStates(poses) }
                else { collision.setDrivenBodyStates(poses.records) }
            }
            let milliseconds = Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-6
            // Read-only diagnostics after the timed boundary. Do not run an
            // extra collision pass: it would alter producer history/kinematics.
            var poses = scene.bodies.map { Transform(position: $0.position, rotation: $0.rotation) }
            var kinetic: Float = 0
            func account(_ body: Int, _ linear: F3, _ angular: F3) {
                let size = scene.bodies[body].size, m = bodyMass[body]
                let inertia = m / 12 * F3(size.y*size.y + size.z*size.z, size.x*size.x + size.z*size.z, size.x*size.x + size.y*size.y)
                kinetic += 0.5 * m * simd_length_squared(linear) + 0.5 * simd_dot(inertia, angular * angular)
            }
            if let reader, let compiled {
                let stream = reader.bodyPoseStream(state!, sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
                for body in stream.records {
                    poses[body.body] = Transform(position: body.position, rotation: body.rotation)
                    maximumLinearSpeed = max(maximumLinearSpeed, length(body.linearVelocity))
                    maximumAngularSpeed = max(maximumAngularSpeed, length(body.angularVelocity))
                    account(body.body, body.linearVelocity, body.angularVelocity)
                }
                XCTAssertTrue(state!.q.allSatisfy(\.isFinite) && state!.qd.allSatisfy(\.isFinite))
            } else {
                for (i, body) in collision.bodyStates(Array(scene.bodies.indices)).enumerated() {
                    poses[i] = Transform(position: body.position, rotation: body.rotation)
                    maximumLinearSpeed = max(maximumLinearSpeed, length(body.linearVelocity))
                    maximumAngularSpeed = max(maximumAngularSpeed, length(body.angularVelocity))
                    if scene.bodies[i].density > 0 { account(i, body.linearVelocity, body.angularVelocity) }
                    XCTAssertTrue([body.position.x, body.position.y, body.position.z,
                        body.rotation.vector.x, body.rotation.vector.y, body.rotation.vector.z, body.rotation.vector.w,
                        body.linearVelocity.x, body.linearVelocity.y, body.linearVelocity.z,
                        body.angularVelocity.x, body.angularVelocity.y, body.angularVelocity.z].allSatisfy(\.isFinite))
                }
            }
            // Separation is descriptive, not a constraint residual: distance,
            // prismatic and breakable joints need not keep their anchors coincident.
            for joint in scene.joints where joint.bodyB >= 0 {
                let a = joint.bodyA < 0 ? joint.rA : poses[joint.bodyA].point(joint.rA)
                let b = poses[joint.bodyB].point(joint.rB)
                maximumAnchorSeparation = max(maximumAnchorSeparation, length(a-b))
            }
            var penetration: Float = 0
            for body in dynamicBodies {
                let half = scene.bodies[body].size / 2, pose = poses[body]
                for corner in 0..<8 {
                    let local = F3(corner & 1 == 0 ? -half.x : half.x, corner & 2 == 0 ? -half.y : half.y, corner & 4 == 0 ? -half.z : half.z)
                    penetration = max(penetration, -pose.point(local).z)
                }
            }
            groundPenetrationMax = max(groundPenetrationMax, penetration)
            // First ejection: dump every contact row on the fastest body.
            if let popTrace, !popTraced, let gpu, let reader, let compiled, let state {
                let stream = reader.bodyPoseStream(state, sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody)
                if let fastest = stream.records.max(by: { length($0.linearVelocity) < length($1.linearVelocity) }),
                   length(fastest.linearVelocity) > 1 {
                    popTraced = true
                    let fpgsBody = compiled.bodyMap.sceneBodyOfFPGSBody.firstIndex(of: fastest.body) ?? -1
                    let count = gpu.rowCapacityUsage.first?.emitted ?? 0
                    let types = gpu.bRowType.contents().assumingMemoryBound(to: Int32.self)
                    let parents = gpu.bRowParent.contents().assumingMemoryBound(to: Int32.self)
                    let bodyJ = gpu.bBodyRowJ.contents().assumingMemoryBound(to: Float.self)
                    let phi = gpu.bRowPhi.contents().assumingMemoryBound(to: Float.self)
                    let lambda = gpu.bRowLambda.contents().assumingMemoryBound(to: Float.self)
                    let rhs = gpu.bRowRhs.contents().assumingMemoryBound(to: Float.self)
                    let rhsU = gpu.bRowRhsU.contents().assumingMemoryBound(to: Float.self)
                    let diag = gpu.bRowDiag.contents().assumingMemoryBound(to: Float.self)
                    let aux = gpu.bRowSolveAux.contents().assumingMemoryBound(to: UInt32.self)
                    let mu = gpu.bRowMu.contents().assumingMemoryBound(to: Float.self)
                    let rest = gpu.bRowRest.contents().assumingMemoryBound(to: Float.self)
                    var rows: [[String: Any]] = []
                    for row in 0..<count {
                        let a = Int(bodyJ.advanced(by: row * gpu.rowStride + gpu.rowStride - 2).withMemoryRebound(to: Int32.self, capacity: 1) { $0.pointee })
                        let b = Int(bodyJ.advanced(by: row * gpu.rowStride + gpu.rowStride - 1).withMemoryRebound(to: Int32.self, capacity: 1) { $0.pointee })
                        guard a == fpgsBody || b == fpgsBody else { continue }
                        let meta = gpu.bRowBlockMeta.contents().assumingMemoryBound(to: Int32.self)
                        let warm = Int(meta[row * 8 + 4])
                        var entry: [String: Any] = ["row": row, "type": types[row], "parent": parents[row], "bodyA": a, "bodyB": b,
                            "phi": phi[row], "lambda": lambda[row], "rhs": rhs[row], "rhsU": rhsU[row], "diag": diag[row],
                            "flags": aux[row], "mu": mu[row], "rest": rest[row], "warm": warm]
                        if warm >= 0 {
                            let stride = FPGSMetalSolver.patchFrictionAnchorStride / 4
                            let words = gpu.bPatchFrictionAnchor.contents().assumingMemoryBound(to: UInt32.self)
                            let anchor = words.advanced(by: (warm / FPGSWarmLayout.rowsPerPair) * stride + stride - 4)
                            entry["anchorMeta"] = [anchor[0], anchor[1], anchor[2], anchor[3]]
                        }
                        var j: [Float] = []
                        for k in 0..<16 { j.append(bodyJ[row * gpu.rowStride + k]) }
                        entry["J"] = j
                        rows.append(entry)
                    }
                    let record: [String: Any] = ["frame": frame, "sceneBody": fastest.body, "fpgsBody": fpgsBody,
                        "position": [fastest.position.x, fastest.position.y, fastest.position.z],
                        "linearVelocity": [fastest.linearVelocity.x, fastest.linearVelocity.y, fastest.linearVelocity.z],
                        "angularVelocity": [fastest.angularVelocity.x, fastest.angularVelocity.y, fastest.angularVelocity.z],
                        "rows": rows, "history": samples.suffix(6).map { ["frame": $0["frame"]!, "kineticEnergy": $0["kineticEnergy"]!, "maxSpeed": $0["maxSpeed"] ?? 0] }]
                    try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys, .prettyPrinted]).write(to: URL(fileURLWithPath: popTrace))
                    print("POP_TRACE frame \(frame) body \(fastest.body) speed \(length(fastest.linearVelocity))")
                }
            }
            var sample: [String: Any] = ["frame": frame, "wallMs": milliseconds]
            sample["kineticEnergy"] = kinetic
            sample["maxSpeed"] = maximumLinearSpeed
            // Pile creep diagnostics: largest body tilt from vertical, and how
            // many active point manifolds retain a positional friction anchor.
            var maxTilt: Float = 0
            for body in dynamicBodies {
                let up = poses[body].rotation.act(F3(0, 0, 1))
                maxTilt = max(maxTilt, acos(min(1, max(-1, up.z))))
            }
            sample["maxTiltDegrees"] = maxTilt * 180 / .pi
            if let gpu {
                let stride = FPGSMetalSolver.patchFrictionAnchorStride / 4
                let words = gpu.bPatchFrictionAnchor.contents().assumingMemoryBound(to: UInt32.self)
                var planar = 0, retained = 0, active = 0
                for identity in gpu.externalActiveIdentities where identity >= 0 {
                    active += 1
                    let meta = words.advanced(by: Int(identity) * stride + stride - 4)
                    if meta[3] & 2 != 0 {
                        planar += 1
                        let loaded = meta[1] >> 8
                        if loaded != 0 && meta[1] & 255 == loaded { retained += 1 }
                    }
                }
                sample["anchorActivePairs"] = active
                sample["anchorPlanarPairs"] = planar
                sample["anchorStickingPairs"] = retained
            }
            sample["groundPenetration"] = penetration
            sample["maximumHeight"] = poses.map(\.position.z).max() ?? 0
            if let gpu {
                sample["rows"] = gpu.rowCapacityUsage.first?.emitted ?? 0
                sample["lastSubmissionGPUMs"] = gpu.lastGPUTime * 1000
            }
            if let resident {
                sample["lastSubmissionGPUMs"] = resident.lastGPUTime * 1000
                if let stages = resident.lastStageTimings { sample["residentStagesMs"] = stages }
                sample["rows"] = resident.solver.rowCapacityUsage.first?.emitted ?? 0
            }
            samples.append(sample)
        }
        let measured = samples.dropFirst(15).map { $0["wallMs"] as! Double }.sorted()
        var record: [String: Any] = ["scene": name, "scale": scale, "backend": backend,
            "framePublication": backend == "avbd" || backend == "resident" ? "owned GPU state" : publication,
            "frames": frames, "warmupFrames": 15, "frameDt": frameDt, "substeps": substeps,
            "configuredPasses": passes, "fpgsPositionPasses": options.iterations,
            "patchWrenchContacts": options.patchWrenchContacts,
            "contactRegularization": options.contactRegularization,
            "fpgsVelocityPasses": options.velocityIterations,
            "fpgsImpactCompletion": options.impactCompletionIterations ?? options.iterations,
            "fpgsMaximumPasses": options.iterationBudget.maximumFullRowIterationsPerSubstep,
            "meanFrameMs": measured.reduce(0,+)/Double(measured.count),
            "p50FrameMs": measured[measured.count/2], "p95FrameMs": measured[Int(Double(measured.count-1)*0.95)],
            "maximumLinearSpeed": maximumLinearSpeed, "maximumAngularSpeed": maximumAngularSpeed,
            "maximumAnchorSeparation": maximumAnchorSeparation, "bodies": scene.bodies.count, "samples": samples,
            "groundPenetrationMax": groundPenetrationMax,
            "settledKineticEnergy": samples.suffix(30).map { $0["kineticEnergy"] as! Float }.reduce(0, +) / Float(max(1, min(30, samples.count))),
            "scope": "completed frame with collision-pose publication; authored damping; no rendering; anchor/speed diagnostics are not a complete physical qualification"]
        if collision.profiling {
            record["profiledSubsteps"] = collision.profileFrames
            record["meanGPUStageMsPerSubstep"] = collision.profileNS.mapValues {
                $0 / Double(max(1,collision.profileFrames)) / 1e6
            }
            record["profileScope"] = "encoder timestamps across all substeps including warmup; profiling perturbs wall timing"
        }
        try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
            .write(to: URL(fileURLWithPath: output))
        print("BACKEND_LATENCY", backend, name, record["meanFrameMs"]!, "ms/frame", "anchor separation", maximumAnchorSeparation)
    }
}

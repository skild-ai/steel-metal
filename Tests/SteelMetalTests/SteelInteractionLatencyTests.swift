import XCTest
import SteelCore
import SteelDemos
import SteelCollision
@testable import SteelMetal

/// One world, fresh production collisions and a completion wait every substep,
/// matching the playground. Keep this separate from resident training throughput.
final class SteelInteractionLatencyTests: XCTestCase {
    func testLiveSceneLatency() throws {
        try skipUnlessPerformanceReady()
        let env = ProcessInfo.processInfo.environment
        let output = try XCTUnwrap(env["STEEL_LATENCY_OUTPUT"])
        let name = env["STEEL_LATENCY_SCENE"] ?? "chainmail"
        let scale = Int(env["STEEL_LATENCY_SCALE"] ?? "4") ?? 4
        let steps = Int(env["STEEL_LATENCY_STEPS"] ?? "480") ?? 480
        let mode = try XCTUnwrap(SteelGPUSolveMode(rawValue: env["STEEL_LATENCY_MODE"] ?? "colored"))
        let scene = try XCTUnwrap(Demos.make(name, scale: scale, params: [:]))
        let compiled = try SteelSceneCompiler.compile(from: scene,
            gravity: F3(0, 0, scene.settings.gravity), budget: .metal)
        let capacity = SteelCapacity(maxRowsPerWorld: Int(env["STEEL_LATENCY_ROWS"] ?? "") ?? compiled.recommendedRowsPerWorld)
        var options = SteelOptions()
        // Match the completed-frame comparison: preserve authored damping and
        // collision margins rather than silently profiling different physics.
        options.angularDamping = 0
        options.contactMargin = scene.settings.collisionMargin
        options.iterations = Int(env["STEEL_LATENCY_ITERATIONS"] ?? "4") ?? 4
        options.patchWrenchContacts = env["STEEL_LATENCY_PATCH"] != "0"
        options.velocityIterations = 1
        if env["STEEL_LATENCY_HARD_CONTACT"] == "1" { options.contactRegularization = 0 }
        options.closureExtraIterations = max(0,Int(env["STEEL_LATENCY_CLOSURE_ITERATIONS"] ?? "0") ?? 0)
        let gpu = try SteelMetalSolver(model: compiled.model, options: options,
            capacity: capacity, solveMode: mode, contactStorage: .externalOnly)

        let poses = SteelCPUSolver(model: compiled.model, options: options,
            capacity: capacity, contactStorage: .externalOnly)
        let collision = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: 48)
        var state = compiled.initialState
        gpu.upload(state)
        var samples: [[String: Any]] = []
        var failure: String?
        let timeline = env["STEEL_LATENCY_TIMELINE"] == "1"
        for step in 0..<steps {
            let start = Date()
            let posesStream = poses.bodyPoseStream(state,
                sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody).records
            let posed = Date()
            collision.setDrivenBodyStates(posesStream)
            let driven = Date()
            try collision.synchronize()
            let synced = Date()
            let contacts = try collision.detectRigidContactsMetal()
            let produced = Date()
            let stream = SteelMetalContactStream(records: contacts.records,
                materials: contacts.materials, pairContactCounts: contacts.pairContactCounts,
                pairShapes: contacts.pairShapes, pairFeatures: contacts.pairFeatures,
                pairCount: contacts.pairCount, candidatePairCount: contacts.candidatePairCount,
                pairCapacity: contacts.pairCapacity)
            let profileEvery = max(1,Int(env["STEEL_LATENCY_PROFILE_EVERY"] ?? "120") ?? 120)
            let profiled = step % profileEvery == profileEvery-1
            gpu.collectContactPreparationTimings = profiled || timeline
            var stages: SteelStageTimings?
            if profiled {
                stages = try gpu.runProfiled(dt: Float(scene.settings.dt) / 4, metalContacts: stream)
            } else {
                try gpu.run(steps: 1, dt: Float(scene.settings.dt) / 4, metalContacts: stream)
            }
            let ran = Date()
            gpu.download(into: &state)
            let finish = Date()
            var hash: UInt64 = 14695981039346656037
            for values in [state.q, state.qd] {
                for value in values { hash = (hash ^ UInt64(value.bitPattern)) &* 1099511628211 }
            }
            guard state.q.allSatisfy(\.isFinite), state.qd.allSatisfy(\.isFinite) else {
                failure = "non-finite state at substep \(step)"
                XCTFail(failure!)
                break
            }
            let speed = state.qd.reduce(Float(0)) { max($0,abs($1)) }
            var sample: [String: Any] = ["step": step, "profiled": profiled,
                "totalMs": finish.timeIntervalSince(start) * 1000,
                "collisionMs": produced.timeIntervalSince(start) * 1000,
                "solveMs": finish.timeIntervalSince(produced) * 1000,
                "gpuMs": gpu.lastGPUTime * 1000, "pairs": contacts.pairCount,
                "rows": gpu.rowCapacityUsage[0].emitted,
                "colorHistogram": (0..<SteelMetalSolver.colorBucketCount).map {
                    Int(gpu.bColorCounts.contents().assumingMemoryBound(to: UInt32.self)[$0])
                },
                "speed": speed,
                "stateHash": String(hash, radix: 16)]
            if timeline {
                sample["poseStreamMs"] = posed.timeIntervalSince(start) * 1000
                sample["drivenMs"] = driven.timeIntervalSince(posed) * 1000
                sample["syncMs"] = synced.timeIntervalSince(driven) * 1000
                sample["detectMs"] = produced.timeIntervalSince(synced) * 1000
                sample["prepareMs"] = gpu.externalPreparationSeconds * 1000
                sample["encodeMs"] = gpu.lastEncodeSeconds * 1000
                sample["waitMs"] = gpu.lastWaitSeconds * 1000
                sample["runMs"] = ran.timeIntervalSince(produced) * 1000
                sample["downloadMs"] = finish.timeIntervalSince(ran) * 1000
            }
            if let stages {
                sample["hostContactPreparationMs"] = gpu.externalPreparationSeconds * 1000
                sample["hostColoringMs"] = gpu.externalColoringSeconds * 1000
                sample["impactCompletionActive"] = gpu.bRowCount.contents()
                    .assumingMemoryBound(to: Int32.self)[2 * compiled.model.worldCount] != 0
                sample["profileTotalMs"] = stages.total * 1000
                let types=gpu.bRowType.contents().assumingMemoryBound(to:Int32.self)
                let parents=gpu.bRowParent.contents().assumingMemoryBound(to:Int32.self)
                let count=gpu.rowCapacityUsage[0].emitted
                var patches=0,selected=0
                for row in 0..<count {
                    if row+5<count && types[row]==SteelCPUSolver.RowType.contact.rawValue
                        && parents[row+5]==row
                        && (types[row+3]==SteelCPUSolver.RowType.patchMoment.rawValue || types[row+3]==SteelCPUSolver.RowType.patchTipping.rawValue) { patches+=1 }
                    if gpu.contactTrees != nil && gpu.bTreeRows.contents().assumingMemoryBound(to:UInt32.self)[row] != 0 { selected+=1 }
                }
                // Read only completed rows; classify why terminal work differs
                // from the displacement solve without changing its schedule.
                let gaps=gpu.bRowPhi.contents().assumingMemoryBound(to:Float.self)
                let positionRhs=gpu.bRowRhs.contents().assumingMemoryBound(to:Float.self)
                let terminalRhs=gpu.bRowRhsU.contents().assumingMemoryBound(to:Float.self)
                let flags=gpu.bRowSolveAux.contents().assumingMemoryBound(to:UInt32.self)
                var timed=0,hardTimed=0,separated=0,unilateral=0
                var targetChanges:[Float]=[]
                var timedChanges:[Float]=[]
                for row in 0..<count where types[row]==SteelCPUSolver.RowType.contact.rawValue {
                    unilateral+=1
                    if gaps[row]>1e-6 { separated+=1 }
                    if flags[row]&4 != 0 {
                        timed+=1
                        if flags[row]&1 != 0 {
                            hardTimed+=1
                            timedChanges.append(abs(positionRhs[row]-terminalRhs[row]))
                        }
                    }
                    targetChanges.append(abs(positionRhs[row]-terminalRhs[row]))
                }
                let jacobian=gpu.bRowJ.contents().assumingMemoryBound(to:Float.self)
                let meta=gpu.bRowBlockMeta.contents().assumingMemoryBound(to:Int32.self)
                let velocity=gpu.bVOut.contents().assumingMemoryBound(to:Float.self)
                let diagonal=gpu.bRowDiag.contents().assumingMemoryBound(to:Float.self)
                let impulses=gpu.bRowLambda.contents().assumingMemoryBound(to:Float.self)
                var normalResiduals:[Float]=[]
                let displacementVelocity=gpu.bVSnap.contents().assumingMemoryBound(to:Float.self)
                let surfaceVelocity=gpu.bRowTargetVel.contents().assumingMemoryBound(to:Float.self)
                var solverCreatedArrivals=0,largeSolverCreatedArrivals=0
                var maximumSolverCreatedTargetChange:Float=0
                for row in 0..<count where types[row]==SteelCPUSolver.RowType.contact.rawValue
                    && diagonal[row]>4*options.cfm {
                    // A coupled pressure wrench has a support-polygon cone,
                    // not an independent scalar normal complementarity test.
                    if row+5<count && parents[row+5]==row
                        && (types[row+3]==SteelCPUSolver.RowType.patchMoment.rawValue
                            || types[row+3]==SteelCPUSolver.RowType.patchTipping.rawValue) { continue }
                    var residual=terminalRhs[row]
                    var displacementSpeed:Float=0
                    for slot in 0..<2 {
                        let start=Int(meta[row*8+slot*2]),width=Int(meta[row*8+slot*2+1])
                        for d in 0..<width {
                            let j=jacobian[row*gpu.rowStride+slot*gpu.rowBlockDofs+d]
                            residual += j*velocity[start+d]
                            displacementSpeed += j*displacementVelocity[start+d]
                        }
                    }
                    let dt=Float(scene.settings.dt)/4
                    if flags[row]&4 == 0 && gaps[row]>SteelOptions.contactEndGapSlop
                        && gaps[row]+dt*(displacementSpeed-surfaceVelocity[row])<=SteelOptions.contactEndGapSlop {
                        solverCreatedArrivals+=1
                        maximumSolverCreatedTargetChange=max(maximumSolverCreatedTargetChange,gaps[row]/dt)
                        if gaps[row]/dt>0.01 { largeSolverCreatedArrivals+=1 }
                    }
                    // Velocity sweeps have no normal regularization. The
                    // projected update, scaled back by its diagonal, is m/s.
                    normalResiduals.append(abs(min(residual,diagonal[row]*impulses[row])))
                }
                sample["solverCreatedArrivals"]=["rows":solverCreatedArrivals,
                    "rowsAbove1cmPerSecond":largeSolverCreatedArrivals,
                    "maximumTargetChangeMetersPerSecond":maximumSolverCreatedTargetChange] as [String:Any]
                normalResiduals.sort()
                sample["terminalNormalProjectedResidual"]=[
                    "maximumMetersPerSecond":normalResiduals.max() ?? Float(0),
                    "p95MetersPerSecond":normalResiduals.isEmpty ? Float(0):normalResiduals[Int(Float(normalResiduals.count-1)*0.95)],
                    "rowsAbove1cmPerSecond":normalResiduals.filter{$0>0.01}.count] as [String:Any]
                targetChanges.sort()
                sample["terminalTargets"]=["normalRows":unilateral,"timedRows":timed,
                    "hardTimedRows":hardTimed,"positiveGapRows":separated,
                    "changedOver1mmPerSecond":targetChanges.filter{$0>0.001}.count,
                    "hardTimedOver1cmPerSecond":timedChanges.filter{$0>0.01}.count,
                    "maximumHardTimedDeltaVelocity":timedChanges.max() ?? Float(0),
                    "maxDeltaVelocity":targetChanges.isEmpty ? Float(0):targetChanges[targetChanges.count-1],
                    "medianDeltaVelocity":targetChanges.isEmpty ? 0:targetChanges[targetChanges.count/2]] as [String:Any]
                sample["fullPatches"]=patches;sample["directRows"]=selected
                sample["stagesMs"] = ["dynamics": stages.fusedDynamicsMassFactor * 1000,
                    "contactProduction": stages.contactProduction * 1000,
                    "rows": stages.contactRowAssembly * 1000,
                    "response": stages.responseSolve * 1000,
                    "warm": stages.warmStart * 1000,
                    "warmPersistence": stages.warmPersistence * 1000,
                    "position": stages.positionPGS * 1000,
                    "velocity": stages.velocityPGS * 1000,
                    "integration": stages.integration * 1000]
                print("interaction \(name) step \(step): \(sample)")
            }
            samples.append(sample)
            if speed >= 100 {
                failure = "scene speed gate exceeded at substep \(step)"
                XCTFail(failure!); break
            }
        }
        try JSONSerialization.data(withJSONObject: ["scene": name, "scale": scale,
            "mode": mode.rawValue, "finalQ": state.q, "finalQd": state.qd,
            "substeps": 4, "iterations": options.iterations, "velocityIterations": options.velocityIterations,
            "patchWrenchContacts": options.patchWrenchContacts,
            "closureExtraIterations": options.closureExtraIterations,
            "contactRegularization": options.contactRegularization,
            "contactMargin": options.contactMargin,
            "angularDamping": options.angularDamping,
            "rowCapacity": capacity.maxRowsPerWorld,
            "residualScope": "terminal scalar-normal complementarity with frozen contact Jacobians; excludes coupled pressure wrenches, friction, joints and closures",

            "bodies": compiled.model.bodyCount, "failure": failure ?? "none", "samples": samples],
            options: [.sortedKeys]).write(to: URL(fileURLWithPath: output))
    }
}

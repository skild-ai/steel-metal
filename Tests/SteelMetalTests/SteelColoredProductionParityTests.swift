import XCTest
import Metal
import simd
import SteelCore
import SteelCollision
import SteelDemos
@testable import SteelMetal

final class SteelColoredProductionParityTests: XCTestCase {
    func testRobotDropFrozenStepParity() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let scene = Demos.robotDrop()
        let compiled = try SteelSceneCompiler.compile(from: scene,
            gravity: F3(0, 0, scene.settings.gravity), budget: .metal)
        let model = compiled.model
        let capacity = SteelCapacity(maxRowsPerWorld:
            max(compiled.recommendedRowsPerWorld, model.bodyCount * 60))
        var options = SteelOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let colored = try SteelMetalSolver(model: model, options: options,
            capacity: capacity, solveMode: .colored)
        let serial = try SteelMetalSolver(model: model, options: options,
            capacity: capacity, solveMode: .serial)
        let poseReader = SteelCPUSolver(model: model)
        let collision = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: 48)
        var state = SteelState(model: model)
        colored.upload(state)
        func values(_ b: MTLBuffer, _ n: Int) -> [Float] {
            Array(UnsafeBufferPointer(start: b.contents()
                .assumingMemoryBound(to: Float.self), count: n))
        }
        func difference(_ a: [Float], _ b: [Float]) -> Float {
            zip(a, b).map { abs($0-$1) }.max() ?? 0
        }
        var peakError: Float = 0
        let auditOutput = ProcessInfo.processInfo.environment["STEEL_ROBOT_IMPACT_AUDIT_OUTPUT"]
        let steps = auditOutput == nil ? 240 : 2400
        let energyAudit = SteelIntegrationAuditTests()
        var samples: [[String: Any]] = []
        var speedGateBreaches: [Int] = []
        func energy(_ state: SteelState) -> [String: Any] {
            let e = energyAudit.measure(poseReader, state)
            return ["kinetic": e.kinetic, "potential": e.potential,
                "energy": e.energy, "bodyKinetic": e.bodyKinetic,
                "momentum": [e.momentum.x, e.momentum.y, e.momentum.z],
                "angularMomentum": [e.angularMomentum.x, e.angularMomentum.y, e.angularMomentum.z]]
        }
        if auditOutput != nil {
            samples.append(["step": 0, "integrated": energy(state)])
        }
        for step in 1...steps {
            let previous = state
            serial.upload(state)
            // Both solvers consume the same geometry each step, so their pair
            // identities agree. Copy impulse and geometric/anchor history too.
            for (source, target) in [
                (colored.bWarmStore, serial.bWarmStore),
                (colored.bPairWrench, serial.bPairWrench),
                (colored.bPatchFrictionAnchor, serial.bPatchFrictionAnchor)
            ] {
                XCTAssertEqual(source.length, target.length)
                target.contents().copyMemory(from: source.contents(), byteCount: source.length)
            }
            collision.setDrivenBodyStates(poseReader.bodyPoseStream(state,
                sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody).records)
            try collision.synchronize()
            let contacts = try collision.detectRigidContactsMetal()
            let stream = SteelMetalContactStream(records: contacts.records,
                materials: contacts.materials, pairContactCounts: contacts.pairContactCounts,
                pairShapes: contacts.pairShapes, pairFeatures: contacts.pairFeatures, pairWorlds: contacts.pairWorlds,
                pairCount: contacts.pairCount, candidatePairCount: contacts.candidatePairCount,
                pairCapacity: contacts.pairCapacity)
            try serial.run(steps: 1, dt: 1.0/240, metalContacts: stream)
            try colored.run(steps: 1, dt: 1.0/240, metalContacts: stream)
            colored.download(into: &state)
            var reference = state
            serial.download(into: &reference)
            let error = difference(state.qd, reference.qd)
            peakError = max(peakError, error)
            if auditOutput != nil {
                XCTAssertTrue(state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite))
                let speed = state.qd.map(abs).max() ?? 0
                if speed >= 100 { speedGateBreaches.append(step) }
                var record: [String: Any] = ["step": step, "speed": speed,
                    "qd": state.qd, "serialVelocityDifference": error, "integrated": energy(state)]
                for (label, buffer) in [("predictor", colored.bVHat),
                    ("position", colored.bVSnap), ("relaxed", colored.bVOut)] {
                    var frozen = previous
                    frozen.qd = values(buffer, model.dofCount)
                    record[label] = energy(frozen)
                }
                let snapshot = colored.debugSnapshot()
                record["rows"] = snapshot.rowCount
                let phi = values(colored.bRowPhi, snapshot.rowCount)
                let minimumPhi: Float = phi.indices.filter {
                    snapshot.rowTypes[$0] == SteelCPUSolver.RowType.contact.rawValue
                }.map { phi[$0] }.min() ?? 0
                record["minimumContactPhi"] = minimumPhi
                let poses = poseReader.worldPoses(state)
                let closureGap: Float = model.closureBodyA.indices.map { c in
                    let a = Int(model.closureBodyA[c]), b = Int(model.closureBodyB[c])
                    let pA = a < 0 ? model.closureRA[c] : poses[a].point(model.closureRA[c])
                    return simd_length(pA - poses[b].point(model.closureRB[c]))
                }.max() ?? 0
                record["maximumClosureGap"] = closureGap
                samples.append(record)
            }
            // Coloring deliberately reorders independent articulation edges.
            // Finite-sweep velocities need not equal serial row order. The
            // geometry, physical equations and complete impulse response must.
            let c = colored.debugSnapshot(), s = serial.debugSnapshot()
            XCTAssertEqual(c.rowCount, s.rowCount)
            for (label, a, b) in [("J", c.jacobian, s.jacobian),
                ("Y", c.response, s.response), ("diagonal", c.diagonal, s.diagonal),
                ("contact gap", values(colored.bRowPhi, c.rowCount),
                                values(serial.bRowPhi, s.rowCount)),
                ("authored target", values(colored.bRowTargetVel, c.rowCount),
                                    values(serial.bRowTargetVel, s.rowCount)),
                ("predictor", values(colored.bVHat, model.dofCount),
                              values(serial.bVHat, model.dofCount))] {
                // Geometry remains identical. Separately compiled dynamics
                // can round factors, predictors and velocity-dependent targets
                // differently; the independent equations below still apply.
                let scale = max(a.map(abs).max() ?? 0, b.map(abs).max() ?? 0)
                let tolerance: Float = label == "J"
                    ? 1e-6 : 1e-6 + 64 * Float.ulpOfOne * scale
                XCTAssertLessThanOrEqual(difference(a, b), tolerance,
                    "step \(step): same-input \(label) differs between schedules")
            }
            // Final position RHS includes J*curvature corrections predicted
            // from each schedule's own iterate. It is not a same-input quantity;
            // compare the frozen gaps/targets above, not these corrected values.
            XCTAssertTrue(c.positionRHS.allSatisfy(\.isFinite))
            XCTAssertTrue(s.positionRHS.allSatisfy(\.isFinite))
            // Independently reconstruct the reference configured mass in
            // Double. Both schedules must solve H*Y=J, not merely agree with
            // each other. Use the normwise backward error ||H*Y-J||/(||H||*||Y||+||J||).
            let factor = values(serial.bL, serial.bL.length / 4)
            var factorOffset = 0
            for art in 0..<model.articulationCount {
                let n = Int(model.articulationDofCount[art])
                let base = Int(model.articulationDofStart[art])
                var mass = [Double](repeating: 0, count: n*n)
                for i in 0..<n {
                    for j in 0..<n {
                        for k in 0...min(i,j) {
                            mass[i*n+j] += Double(factor[factorOffset+i*n+k])
                                * Double(factor[factorOffset+j*n+k])
                        }
                    }
                }
                let matrixNorm = (0..<n).map { i in
                    (0..<n).reduce(0.0) { $0 + abs(mass[i*n+$1]) }
                }.max() ?? 0
                for snapshot in [c,s] {
                    for row in 0..<snapshot.rowCount {
                        var residualNorm = 0.0, responseNorm = 0.0, rhsNorm = 0.0
                        for i in 0..<n {
                            let rhs = Double(snapshot.jacobian[row*model.dofCount+base+i])
                            rhsNorm = max(rhsNorm, abs(rhs))
                            responseNorm = max(responseNorm,
                                abs(Double(snapshot.response[row*model.dofCount+base+i])))
                            var sum = 0.0
                            for j in 0..<n {
                                sum += mass[i*n+j]
                                    * Double(snapshot.response[row*model.dofCount+base+j])
                            }
                            residualNorm = max(residualNorm, abs(sum-rhs))
                        }
                        XCTAssertLessThanOrEqual(residualNorm,
                            1e-5 * (matrixNorm*responseNorm + rhsNorm),
                            "step \(step), art \(art), row \(row): response equation")
                    }
                }
                factorOffset += n*n
            }
            for (gpu, snapshot) in [(colored, c), (serial, s)] {
                let predictor = values(gpu.bVHat, model.dofCount)
                let impulses = values(gpu.bRowLambda, snapshot.rowCount)
                for dof in 0..<model.dofCount {
                    var expected = Double(predictor[dof])
                    var absoluteSum = abs(expected)
                    for row in 0..<snapshot.rowCount {
                        let term = Double(snapshot.response[row * model.dofCount + dof])
                            * Double(impulses[row])
                        expected += term
                        absoluteSum += abs(term)
                    }
                    // Bound Float accumulation roundoff using the absolute
                    // response sum; the reference sum itself uses Double.
                    let roundoff = Double(Float.ulpOfOne)
                        * Double(4 * snapshot.rowCount + 16) * absoluteSum + 1e-6
                    XCTAssertEqual(Double(snapshot.constraintVelocities[dof]), expected,
                        accuracy: roundoff,
                        "step \(step) \(gpu.solveMode) DOF \(dof): incomplete impulse response")
                }
            }
        }
        print("RobotDrop reordered-sweep maximum qd difference (diagnostic): \(peakError)")
        if let auditOutput {
            // Continue past the original speed gate only in this opt-in audit.
            // Record every breach; a parity pass does not qualify scene stability.
            let result: [String: Any] = ["schema": 2, "dt": Float(1.0/240),
                "positionIterations": 2, "velocityIterations": 1,
                "sceneBodyOfSteelBody": compiled.bodyMap.sceneBodyOfSteelBody,
                "bodyMass": model.bodyMass, "bodyInertia": model.bodyInertia.map { [$0.x,$0.y,$0.z] },
                "speedGate": 100, "speedGatePassed": speedGateBreaches.isEmpty,
                "speedGateBreaches": speedGateBreaches, "samples": samples]
            try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys])
                .write(to: URL(fileURLWithPath: auditOutput))
            print("RobotDrop audit: \(steps) steps, original speed gate breaches \(speedGateBreaches.count), output \(auditOutput)")
        }
    }
}

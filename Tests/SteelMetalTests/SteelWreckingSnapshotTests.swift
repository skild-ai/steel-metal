import XCTest
import simd
import SteelCore
import SteelDemos
@testable import SteelMetal

final class SteelWreckingSnapshotTests: XCTestCase {
    /// Preserve the pre-fix diagnostic instead of silently changing its input
    /// when the showcase declares the real static parent of the chain root.
    func legacyWorldAnchorScene() -> PhysicsScene {
        var scene = Demos.wreckingball()
        var restored = 0
        for i in scene.joints.indices {
            let joint = scene.joints[i]
            guard joint.bodyA >= 0, !scene.bodies[joint.bodyA].isDynamic,
                scene.bodies[joint.bodyB].isDynamic
            else { continue }
            let parent = scene.bodies[joint.bodyA]
            scene.joints[i].rA = parent.position + parent.rotation.act(joint.rA)
            scene.joints[i].bodyA = -1
            restored += 1
        }
        XCTAssertEqual(restored, 1)
        return scene
    }

    func testJibParentPreservesDynamicsAndExcludesOnlyTheConnectedPair() throws {
        let scene = Demos.wreckingball(), legacy = legacyWorldAnchorScene()
        for budget in [SteelSceneCompiler.TreeBudget.cpu, .metal] {
            let current = try SteelSceneCompiler.model(from: scene, worlds: 1, budget: budget)
            let old = try SteelSceneCompiler.model(from: legacy, worlds: 1, budget: budget)
            XCTAssertEqual(current.initialQ, old.initialQ)
            XCTAssertEqual(current.jointParent, old.jointParent)
            XCTAssertEqual(current.bodyMass, old.bodyMass)
            XCTAssertEqual(current.bodyInertia, old.bodyInertia)
            XCTAssertEqual(current.armature, old.armature)
            XCTAssertEqual(current.collisionExcluded, old.collisionExcluded)
            XCTAssertTrue(old.collisionExcludedStatic.isSubset(of: current.collisionExcludedStatic))
            XCTAssertEqual(current.collisionExcludedStatic.count, old.collisionExcludedStatic.count + 1)
            let a = SteelCPUSolver(model: current), b = SteelCPUSolver(model: old)
            var state = SteelState(model: current)
            for d in state.qd.indices { state.qd[d] = Float(d % 7 - 3) * 0.2 }
            a.prepareStep(state, dt: 1.0 / 240)
            b.prepareStep(state, dt: 1.0 / 240)
            XCTAssertEqual(a.bodyComWorld, b.bodyComWorld)
            XCTAssertEqual(a.vHat, b.vHat)
        }
    }
    struct Isolated {
        let model: SteelModel
        let coordinates: Range<Int>
        let velocities: Range<Int>
        let bodies: Range<Int>
        func state(from full: SteelState) -> SteelState {
            var result = SteelState(model: model)
            result.q = Array(full.q[coordinates])
            result.qd = Array(full.qd[velocities])
            result.targetPos = Array(full.targetPos[velocities])
            result.targetVel = Array(full.targetVel[velocities])
            result.appliedTau = Array(full.appliedTau[velocities])
            return result
        }
    }

    func isolate(_ model: SteelModel, articulation art: Int) -> Isolated {
        let start = Int(model.articulationJointStart[art])
        let end = Int(model.articulationJointStart[art + 1])
        let bodies = (start..<end).map { b in
            SteelBody(mass: model.bodyMass[b], inertia: model.bodyInertia[b], com: model.bodyCom[b])
        }
        let joints = (start..<end).map { j -> SteelJoint in
            let d = Int(model.jointQdStart[j]), de = Int(model.jointQdStart[j + 1])
            return SteelJoint(
                type: SteelJointType(rawValue: model.jointType[j])!,
                parent: model.jointParent[j] < 0 ? -1 : model.jointParent[j] - Int32(start),
                child: Int32(j - start), parentAnchor: model.jointXp[j], childAnchor: model.jointXc[j],
                axis: model.jointAxis[j], armature: de > d ? model.armature[d] : 0,
                passiveStiffness: de > d ? model.passiveStiffness[d] : 0,
                passiveDamping: de > d ? model.passiveDamping[d] : 0)
        }
        var isolated = SteelModel(
            articulations: [SteelArticulation(bodies: bodies, joints: joints)],
            worlds: 1, gravity: model.gravity)
        isolated.groundEnabled = false
        return Isolated(
            model: isolated,
            coordinates: Int(model.jointQStart[start])..<Int(model.jointQStart[end]),
            velocities: Int(model.jointQdStart[start])..<Int(model.jointQdStart[end]),
            bodies: start..<end)
    }

    func testIsolatedChainPreservesPoseAndUnconstrainedResponse() throws {
        let scene = legacyWorldAnchorScene()
        var model = try SteelSceneCompiler.model(
            from: scene, worlds: 1, gravity: F3(0, 0, scene.settings.gravity), budget: .cpu)
        model.authoredLinearDamping = 0
        model.authoredAngularDamping = 0
        let art = model.articulationDofCount.indices.max {
            model.articulationDofCount[$0] < model.articulationDofCount[$1]
        }!
        let isolated = isolate(model, articulation: art)
        XCTAssertEqual(isolated.model.dofCount, 39)
        var options = SteelOptions()
        options.angularDamping = 0
        let full = SteelCPUSolver(model: model, options: options)
        let sub = SteelCPUSolver(model: isolated.model, options: options, contactStorage: .externalOnly)
        var state = SteelState(model: model)
        for d in isolated.velocities { state.qd[d] = Float(d % 7 - 3) * 0.2 }
        let subset = isolated.state(from: state)
        full.prepareStep(state, dt: 1.0 / 240)
        sub.prepareStep(subset, dt: 1.0 / 240)
        for (local, global) in isolated.bodies.enumerated() {
            XCTAssertLessThan(simd_length(full.bodyComWorld[global] - sub.bodyComWorld[local]), 1e-5)
        }
        for (local, global) in isolated.velocities.enumerated() {
            XCTAssertEqual(full.vHat[global], sub.vHat[local], accuracy: 1e-5)
            XCTAssertEqual(model.armature[global], isolated.model.armature[local])
        }
    }

    func testExportContactDrivenSnapshotsAndFreeContinuations() throws {
        guard let output = ProcessInfo.processInfo.environment["STEEL_WRECK_SNAPSHOT_OUTPUT"] else {
            throw XCTSkip("Set STEEL_WRECK_SNAPSHOT_OUTPUT for contact-driven isolation")
        }
        try skipUnlessHeavy()
        let scene = legacyWorldAnchorScene()
        let model = try SteelSceneCompiler.model(
            from: scene, worlds: 1,
            gravity: F3(0, 0, scene.settings.gravity), budget: .cpu)
        let art = model.articulationDofCount.indices.max {
            model.articulationDofCount[$0] < model.articulationDofCount[$1]
        }!
        let isolated = isolate(model, articulation: art)
        let auditor = SteelIntegrationAuditTests()
        var auditOptions = SteelOptions()
        auditOptions.angularDamping = 0
        let measure = SteelCPUSolver(model: isolated.model, options: auditOptions, contactStorage: .externalOnly)
        var allRuns: [[String: Any]] = []
        var firstJump: [[String: Any]] = []
        for rate in [240, 480] {
            var options = SteelOptions()
            options.iterations = 16
            options.velocityIterations = 4
            let cpu = SteelCPUSolver(
                model: model, options: options,
                capacity: SteelCapacity(maxRowsPerWorld: max(64, model.bodyCount * 60)))
            var state = SteelState(model: model)
            var trace: [[String: Any]] = []
            var snapshots: [(String, Int, SteelState)] = []
            var thresholds: [Float] = [20, 50, 100, 250, 1000]
            let dt = Float(1) / Float(rate)
            for step in 0..<(rate * 10) {
                let fullBefore = state
                let before = isolated.state(from: state)
                let beforeEnergy = auditor.measure(measure, before).energy
                cpu.prepareStep(state, dt: dt)
                var predictor = before
                predictor.qd = Array(cpu.vHat[isolated.velocities])
                let predictedEnergy = auditor.measure(measure, predictor).energy
                let points = cpu.collide(state, dt: dt)
                let chainContacts = points.filter {
                    isolated.bodies.contains($0.bodyA) || isolated.bodies.contains($0.bodyB)
                }
                cpu.solveConstraints(&state, contacts: points, dt: dt)
                let after = isolated.state(from: state)
                guard after.q.allSatisfy(\.isFinite), after.qd.allSatisfy(\.isFinite) else {
                    trace.append(["step": step, "nonfinite": true])
                    break
                }
                let afterEnergy = auditor.measure(measure, after).energy
                if rate == 480 && firstJump.isEmpty && afterEnergy > 3 * beforeEnergy {
                    func record(_ label: String, _ solver: SteelCPUSolver, _ end: SteelState) {
                        var frozen = before
                        frozen.qd = Array(solver.vOut[isolated.velocities])
                        let r = solver.rows[0]
                        let chainRows = (0..<r.count).filter { i in
                            (0..<2).contains { slot in
                                r.blockWidth[i][slot] > 0 && isolated.velocities.contains(Int(r.blockStart[i][slot]))
                            }
                        }
                        firstJump.append([
                            "variant": label, "step": step,
                            "beforeEnergy": beforeEnergy,
                            "frozenPoseEnergy": auditor.measure(measure, frozen).energy,
                            "afterEnergy": auditor.measure(measure, isolated.state(from: end)).energy,
                            "maxSpeed": end.qd[isolated.velocities].map(abs).max() ?? 0,
                            "rows": chainRows.map { i in
                                [
                                    "type": r.type[i].rawValue,
                                    "phi": r.phi[i], "diag": r.diag[i], "lambda": r.lambda[i],
                                    "rhs": r.rhs[i], "rhsUnbiased": r.rhsUnbiased[i],
                                    "incident": solver.rowDotVelocity(0, i, solver.vHat),
                                ] as [String: Any]
                            },
                            "contacts": chainContacts.map { c in
                                [
                                    "a": c.bodyA, "b": c.bodyB,
                                    "normal": [c.normal.x, c.normal.y, c.normal.z],
                                    "pointA": [c.pointA.x, c.pointA.y, c.pointA.z],
                                    "pointB": [c.pointB.x, c.pointB.y, c.pointB.z],
                                ] as [String: Any]
                            },
                        ])
                    }
                    record("baseline-history", cpu, state)
                    for label in ["cold", "cold-no-bias", "cold-point", "cold-no-friction", "cold-192", "cold-hard"] {
                        var o = options
                        if label == "cold-no-bias" { o.beta = 0 }
                        if label == "cold-point" { o.patchWrenchContacts = false }
                        if label == "cold-no-friction" { o.frictionEnabled = false }
                        if label == "cold-192" {
                            o.iterations = 192
                            o.velocityIterations = 192
                        }
                        if label == "cold-hard" { o.contactRegularization = 0 }
                        let trial = SteelCPUSolver(
                            model: model, options: o,
                            capacity: SteelCapacity(maxRowsPerWorld: max(64, model.bodyCount * 60)))
                        var end = fullBefore
                        trial.prepareStep(end, dt: dt)
                        trial.solveConstraints(&end, contacts: points, dt: dt)
                        record(label, trial, end)
                    }
                }
                let speed = after.qd.map(abs).max() ?? 0
                if beforeEnergy.isFinite && predictedEnergy.isFinite && afterEnergy.isFinite {
                    var record: [String: Any] = [
                        "step": step, "time": Double(step + 1) / Double(rate),
                        "beforeEnergy": beforeEnergy, "predictorEnergy": predictedEnergy,
                        "afterEnergy": afterEnergy, "maxChainSpeed": speed,
                        "chainContacts": chainContacts.count,
                        "rows": cpu.rowCapacityUsage[0].emitted,
                    ]
                    if let next = thresholds.first, speed > next {
                        snapshots.append(("before-\(Int(next))", step, before))
                        snapshots.append(("after-\(Int(next))", step + 1, after))
                        record["snapshotThreshold"] = next
                        thresholds.removeFirst()
                        print(
                            "wreck snapshot 1/\(rate) step \(step): |qd|=\(speed), E \(beforeEnergy) -> \(predictedEnergy) -> \(afterEnergy), chain contacts \(chainContacts.count)"
                        )
                    }
                    trace.append(record)
                }
                if speed > 1000 { break }
            }
            XCTAssertFalse(snapshots.isEmpty, "the release reproduction changed; inspect trace")
            var continuations: [[String: Any]] = []
            for (label, step, snapshot) in snapshots {
                let first = auditor.measure(measure, snapshot)
                for refinement in [1, 2, 4, 8, 16] {
                    var o = SteelOptions()
                    o.iterations = 0
                    o.velocityIterations = 0
                    o.angularDamping = 0
                    let free = SteelCPUSolver(model: isolated.model, options: o, contactStorage: .externalOnly)
                    var replay = snapshot
                    let subdt = dt / Float(refinement)
                    var maximum = first.energy, last = first.energy, peak = replay.qd.map(abs).max() ?? 0
                    var completed = 0, failure = ""
                    // 0.25 seconds from the identical contact-driven state.
                    for index in 0..<(rate * refinement / 4) {
                        do { try free.step(&replay, contacts: RigidContactStream(capacity: 0), dt: subdt) } catch {
                            failure = String(describing: error)
                            break
                        }
                        let value = auditor.measure(measure, replay).energy
                        guard value.isFinite else {
                            failure = "nonfinite energy"
                            break
                        }
                        last = value
                        maximum = max(maximum, value)
                        peak = max(peak, replay.qd.map(abs).max() ?? 0)
                        completed = index + 1
                        if value > 100 * max(first.kinetic + abs(first.potential), 1) {
                            failure = "energy divergence (>100x); no clipping"
                            break
                        }
                    }
                    continuations.append([
                        "snapshot": label, "step": step, "refinement": refinement,
                        "dt": subdt, "initialQ": snapshot.q, "initialQd": snapshot.qd,
                        "initialEnergy": first.energy, "initialEnergyScale": first.kinetic + abs(first.potential),
                        "finalEnergy": last, "maximumEnergy": maximum, "peakSpeed": peak,
                        "completed": completed, "failure": failure,
                        "finalQ": replay.q.allSatisfy(\.isFinite) ? replay.q : [],
                        "finalQd": replay.qd.allSatisfy(\.isFinite) ? replay.qd : [],
                    ])
                }
            }
            allRuns.append([
                "rate": rate, "chainArticulation": art,
                "trace": trace, "continuations": continuations,
            ])
        }
        try JSONSerialization.data(
            withJSONObject: [
                "schema": 1, "producer": "built-in release canary",
                "contactFreeDamping": 0, "contactFreeControls": 0, "runs": allRuns,
                "firstJump": firstJump,
            ],
            options: [.prettyPrinted, .sortedKeys]
        ).write(to: URL(fileURLWithPath: output))
    }
}

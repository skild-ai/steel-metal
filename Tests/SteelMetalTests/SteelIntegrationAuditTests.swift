import XCTest
import simd
import SteelCore
@testable import SteelMetal

/// Contact-free diagnostics. Failed rates are recorded, never made to pass
/// through damping, impulse regularization or velocity clipping.
final class SteelIntegrationAuditTests: XCTestCase {
    struct Sample {
        var kinetic: Double = 0
        var potential: Double = 0
        var momentum = SIMD3<Double>.zero
        var angularMomentum = SIMD3<Double>.zero
        var bodyKinetic: [Double] = []
        var positions: [[Double]] = []
        var rotations: [[Double]] = []
        var energy: Double { kinetic + potential }
    }

    func measure(_ cpu: SteelCPUSolver, _ state: SteelState) -> Sample {
        cpu.qdWork = state.qd
        cpu.forwardKinematics(state)
        cpu.inverseDynamics(state)
        let model = cpu.model
        func d(_ v: F3) -> SIMD3<Double> { SIMD3(Double(v.x), Double(v.y), Double(v.z)) }
        var result = Sample()
        for b in 0..<model.bodyCount {
            let art = Int(model.jointArticulation[b])
            let center = d(cpu.bodyComWorld[b])
            let w = d(cpu.bodyV[b].ang)
            let v = d(cpu.bodyV[b].lin) + simd_cross(w, center - d(cpu.articulationOrigin[art]))
            let mass = Double(model.bodyMass[b])
            let rotation = cpu.bodyQ[b].rotation
            let localW = d(rotation.inverse.act(cpu.bodyV[b].ang))
            let localAngularMomentum = d(model.bodyInertia[b]) * localW
            let kinetic = 0.5 * (mass * simd_dot(v, v) + simd_dot(localW, localAngularMomentum))
            result.bodyKinetic.append(kinetic)
            result.kinetic += kinetic
            result.potential -= mass * simd_dot(d(model.gravity), center)
            result.momentum += mass * v
            let spinMomentum = d(
                rotation.act(
                    F3(
                        Float(localAngularMomentum.x),
                        Float(localAngularMomentum.y), Float(localAngularMomentum.z))))
            result.angularMomentum += spinMomentum + simd_cross(center, mass * v)
            result.positions.append([center.x, center.y, center.z])
            result.rotations.append([
                Double(rotation.imag.x), Double(rotation.imag.y),
                Double(rotation.imag.z), Double(rotation.real),
            ])
        }
        // Authored rotor inertia belongs to energy; world momentum above is
        // rigid-body momentum only (anchored mechanisms exchange reactions).
        for i in state.qd.indices {
            result.kinetic += 0.5 * Double(model.armature[i]) * pow(Double(state.qd[i]), 2)
        }
        for c in model.closureArmature.indices where !cpu.closureBroken[c] {
            let a = Int(model.closureBodyA[c]), b = Int(model.closureBodyB[c])
            let relative = d(cpu.bodyV[b].ang - (a >= 0 ? cpu.bodyV[a].ang : .zero))
            result.kinetic += 0.5 * Double(model.closureArmature[c]) * simd_dot(relative, relative)
        }
        return result
    }

    func testEnergyMeasurementMatchesFreeBodyAnalytic() {
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 2, inertia: F3(repeating: 0.2))],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        let model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        var state = SteelState(model: model)
        state.qd = [3, 0, 0, 0, 0, 2]
        let sample = measure(SteelCPUSolver(model: model), state)
        XCTAssertEqual(sample.energy, 9.4, accuracy: 1e-7)
        XCTAssertEqual(sample.momentum.x, 6, accuracy: 1e-7)
        XCTAssertEqual(sample.angularMomentum.z, 0.4, accuracy: 1e-7)
    }

    /// Preserve all authored chain bodies, inertias, anchors and armatures.
    /// Other building bodies cannot affect this experiment with contacts off.
    func isolatedChain() throws -> SteelCompiledScene {
        let source = SteelCompilerJointSemanticsTests.anchoredChain()
        var remaining = Set(source.bodies.indices.filter { source.bodies[$0].isDynamic })
        let edges = source.joints.filter { SteelSceneCompiler.isConstraining($0) }
        var largest: [Int] = []
        while let seed = remaining.min() {
            var component = Set([seed]), queue = [seed]
            remaining.remove(seed)
            while let b = queue.popLast() {
                for joint in edges {
                    let next = joint.bodyA == b ? joint.bodyB : (joint.bodyB == b ? joint.bodyA : -1)
                    if remaining.remove(next) != nil {
                        component.insert(next)
                        queue.append(next)
                    }
                }
            }
            if component.count > largest.count { largest = component.sorted() }
        }
        let map = Dictionary(uniqueKeysWithValues: largest.enumerated().map { ($0.element, $0.offset) })
        var scene = PhysicsScene(name: "contact-free chain")
        scene.settings = source.settings
        scene.bodies = largest.map { source.bodies[$0] }
        scene.colliders = source.colliders.compactMap { collider in
            guard let b = map[collider.body] else { return nil }
            var value = collider
            value.body = b
            return value
        }
        scene.joints = edges.compactMap { joint in
            guard let b = map[joint.bodyB] else { return nil }
            var value = joint
            value.bodyB = b
            if let a = map[joint.bodyA] {
                value.bodyA = a
            } else if joint.bodyA == -1 {
                value.bodyA = -1
            } else {
                let parent = source.bodies[joint.bodyA]
                guard !parent.isDynamic else { return nil }
                // The jib is outside the extracted dynamic component. Keep
                // its root constraint by expressing the anchor in world space.
                value.rA = parent.position + parent.rotation.act(joint.rA)
                value.bodyA = -1
            }
            return value
        }
        let result = try SteelSceneCompiler.compile(
            from: scene,
            gravity: F3(0, 0, source.settings.gravity), budget: .cpu)
        XCTAssertEqual(result.model.articulationCount, 1)
        XCTAssertTrue(result.model.closureBodyA.isEmpty)
        XCTAssertGreaterThan(result.model.bodyCount, 8)
        return result
    }

    func testExtractedChainRetainsItsStaticAnchor() throws {
        let extracted = try isolatedChain()
        let source = SteelCompilerJointSemanticsTests.anchoredChain()
        let fullModel = try SteelSceneCompiler.model(
            from: source, worlds: 1,
            gravity: F3(0, 0, source.settings.gravity), budget: .cpu)
        let art = try XCTUnwrap(
            fullModel.articulationDofCount.indices.max {
                fullModel.articulationDofCount[$0] < fullModel.articulationDofCount[$1]
            })
        let reference = SteelWreckingSnapshotTests().isolate(fullModel, articulation: art)
        XCTAssertEqual(extracted.model.dofCount, 39)
        XCTAssertEqual(extracted.model.articulationRootIsFree, [0])
        XCTAssertEqual(extracted.model.initialQ, reference.model.initialQ)
        XCTAssertEqual(extracted.model.armature, reference.model.armature)
        var fullState = SteelState(model: fullModel)
        for (i, d) in reference.velocities.enumerated() {
            fullState.qd[d] = Float(i % 7 - 3) * 0.2
        }
        let subset = reference.state(from: fullState)
        let full = SteelCPUSolver(model: fullModel)
        let chain = SteelCPUSolver(model: extracted.model)
        full.prepareStep(fullState, dt: 1.0 / 240)
        chain.prepareStep(subset, dt: 1.0 / 240)
        for (local, global) in reference.bodies.enumerated() {
            XCTAssertLessThan(
                simd_length(
                    full.bodyComWorld[global]
                        - chain.bodyComWorld[local]), 1e-5)
        }
        for (local, global) in reference.velocities.enumerated() {
            XCTAssertEqual(full.vHat[global], chain.vHat[local], accuracy: 1e-5)
        }
    }

    func testExportContactFreeTimestepAudit() throws {
        guard let output = ProcessInfo.processInfo.environment["STEEL_INTEGRATION_AUDIT_OUTPUT"] else {
            throw XCTSkip("Set STEEL_INTEGRATION_AUDIT_OUTPUT for the timestep study")
        }
        try skipUnlessPerformanceReady()
        let wreck = try isolatedChain()
        let deep = SteelModel(
            articulations: [SteelSpinEdgeTests.ballChain(links: 12)],
            worlds: 1, gravity: .zero)
        var spinning = SteelState(model: deep)
        spinning.qd[0] = 12
        for j in 1..<12 { spinning.qd[3 * j + j % 2] = 0.24 }
        var records: [[String: Any]] = []
        for (name, authored, initial, duration) in [
            ("anchored-chain", wreck.model, wreck.initialState, 10),
            ("deep-spin-12", deep, spinning, 1),
        ] {
            var model = authored
            model.groundEnabled = false
            model.authoredLinearDamping = 0
            model.authoredAngularDamping = 0
            model.targetKe = model.targetKe.map { _ in 0 }
            model.targetKd = model.targetKd.map { _ in 0 }
            XCTAssertTrue(model.velocityLimit.allSatisfy { !$0.isFinite })
            for rate in [60, 240, 480, 960, 1920, 3840] {
                var options = SteelOptions()
                options.iterations = 0
                options.velocityIterations = 0
                options.angularDamping = 0
                let cpu = SteelCPUSolver(
                    model: model, options: options,
                    capacity: SteelCapacity(maxRowsPerWorld: 8), contactStorage: .externalOnly)
                var state = initial
                state.appliedTau = state.appliedTau.map { _ in 0 }
                let first = measure(cpu, state)
                var last = first
                var minimum = first.energy, maximum = first.energy
                var failure: String?, completed = 0
                var peakSpeed: Float = 0
                let start = Date()
                let dt = Float(1) / Float(rate)
                for step in 0..<(duration * rate) {
                    do { try cpu.step(&state, contacts: RigidContactStream(capacity: 0), dt: dt) } catch {
                        failure = String(describing: error)
                        break
                    }
                    guard state.q.allSatisfy(\.isFinite), state.qd.allSatisfy(\.isFinite) else {
                        failure = "nonfinite state"
                        break
                    }
                    let value = measure(cpu, state)
                    guard value.energy.isFinite else {
                        failure = "nonfinite measured energy"
                        break
                    }
                    completed = step + 1
                    last = value
                    minimum = min(minimum, value.energy)
                    maximum = max(maximum, value.energy)
                    peakSpeed = max(peakSpeed, state.qd.map(abs).max() ?? 0)
                    if value.energy > 1000 * max(first.kinetic + abs(first.potential), 1) {
                        failure = "energy divergence (>1000x initial energy scale); experiment stopped without clipping"
                        break
                    }
                }
                let scale = max(first.kinetic + abs(first.potential), 1)
                records.append([
                    "fixture": name, "rate": rate, "dt": dt,
                    "duration": duration, "completedSteps": completed, "failed": failure != nil,
                    "failure": failure ?? "", "seconds": Date().timeIntervalSince(start),
                    "bodyCount": model.bodyCount, "dofCount": model.dofCount,
                    "armature": model.armature, "externalNonconservativeWork": 0,
                    "initialKinetic": first.kinetic, "initialPotential": first.potential,
                    "finalEnergy": last.energy, "minimumEnergy": minimum, "maximumEnergy": maximum,
                    "relativeEnergyChange": (last.energy - first.energy) / scale,
                    "peakGeneralizedSpeed": peakSpeed,
                    "initialBodyMomentum": [first.momentum.x, first.momentum.y, first.momentum.z],
                    "finalBodyMomentum": [last.momentum.x, last.momentum.y, last.momentum.z],
                    "initialBodyAngularMomentum": [
                        first.angularMomentum.x, first.angularMomentum.y, first.angularMomentum.z,
                    ],
                    "finalBodyAngularMomentum": [
                        last.angularMomentum.x, last.angularMomentum.y, last.angularMomentum.z,
                    ],
                    "momentumConserved": false,
                    "momentumNote": "anchored; support reaction and rotor momentum are not measured",
                    "finalBodyPositions": last.positions, "finalBodyRotations": last.rotations,
                ])
                print(
                    "integration audit \(name) 1/\(rate): \(completed) steps, dE/scale=\((last.energy-first.energy)/scale), failure=\(failure ?? "none")"
                )
            }
        }
        try JSONSerialization.data(
            withJSONObject: ["schema": 1, "records": records],
            options: [.prettyPrinted, .sortedKeys]
        ).write(to: URL(fileURLWithPath: output))
    }
}

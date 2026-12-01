// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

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
}

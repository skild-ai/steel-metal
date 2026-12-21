// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
@testable import Solver
import XCTest
import simd

final class SteelCableTests: XCTestCase {

    // MARK: - 1. Exact Jacobian finite-difference test (Newton test_material_jacobian)

    func testMaterialJacobianFiniteDifference() {
        let poses: [Quat] = [
            Quat(real: 1, imag: .zero),
            Quat(angle: 0.4, axis: simd_normalize(F3(1, 0.3, 0.2))),
            Quat(angle: 1.2, axis: simd_normalize(F3(-0.5, 0.8, 0.4))),
            Quat(angle: 2.1, axis: simd_normalize(F3(0.2, -0.9, 0.6))),
            Quat(angle: 2.7, axis: simd_normalize(F3(0.7, 0.7, -0.1))),
            Quat(angle: 1.5, axis: F3(0, 0, 1)),
            // Near-fold regime (> 168.6 deg, exercises capped bend Jacobian)
            Quat(angle: 3.05, axis: simd_normalize(F3(0.6, 0.8, 0.0))),
        ]
        let eps: Float = 1e-3
        for (idx, q) in poses.enumerated() {
            let (_, Jw) = SteelRodMaterial.angularMeasure(q)
            for axis in 0..<3 {
                var e = F3.zero
                e[axis] = 1
                let qp = (Quat(angle: eps, axis: e) * q).normalized
                let qm = (Quat(angle: -eps, axis: e) * q).normalized
                let (ap, _) = SteelRodMaterial.angularMeasure(qp)
                let (am, _) = SteelRodMaterial.angularMeasure(qm)
                let fd = SteelRodMaterial.angleDelta(ap, am) / (2 * eps)
                let col = Jw[axis]
                let err = simd_length(fd - col)
                let scale = max(simd_length(fd), 1.0)
                XCTAssertLessThan(
                    err / scale, 5e-3,
                    "pose \(idx) axis \(axis): fd=\(fd) analytic=\(col)")
            }
        }
    }

    // MARK: - 2. Analytic 1-step axial impulse (Newton test_axial_impulse)

    func testAnalyticAxialImpulseCPUAndMetal() throws {
        // m=2, k=2000, c=5, x0=0.05, F=2.5, h=0.01
        // Exact backward-Euler velocity: v = h * (F - k * x0) / (m + h * c + h^2 * k)
        let m: Float = 2.0
        let k: Float = 2000.0
        let c: Float = 5.0
        let x0: Float = 0.05
        let F: Float = 2.5
        let dt: Float = 0.01

        let expectedV = dt * (F - k * x0) / (m + dt * c + dt * dt * k)
        let expectedX = x0 + expectedV * dt

        var joint = SteelJoint(
            type: .cable, parent: -1, child: 0,
            parentAnchor: .identity, childAnchor: .identity)
        joint.cableInextensible = false
        joint.cableStiffness = [k, k, k, 0, 0, 0]
        joint.cableDamping = [c, c, c, 0, 0, 0]

        let body = SteelBody(mass: m, inertia: F3(1, 1, 1), com: .zero, shape: .none)
        let model = SteelModel(
            articulations: [SteelArticulation(bodies: [body], joints: [joint])],
            worlds: 1, gravity: .zero)

        var options = SteelOptions()
        options.iterations = 8
        let cpu = SteelCPUSolver(model: model, options: options)
        var sCPU = SteelState(model: model)
        sCPU.q[2] = x0
        sCPU.appliedTau[2] = F
        try cpu.stepChecked(&sCPU, dt: dt)

        XCTAssertEqual(sCPU.qd[2], expectedV, accuracy: 1e-5, "CPU axial velocity mismatch")
        XCTAssertEqual(sCPU.q[2], expectedX, accuracy: 1e-5, "CPU axial position mismatch")

        if let gpu = try? SteelMetalSolver(model: model, options: options) {
            var sGPU = SteelState(model: model)
            sGPU.q[2] = x0
            sGPU.appliedTau[2] = F
            gpu.upload(sGPU)
            try gpu.run(steps: 1, dt: dt)
            gpu.download(into: &sGPU)
            XCTAssertEqual(sGPU.qd[2], expectedV, accuracy: 1e-5, "Metal axial velocity mismatch")
            XCTAssertEqual(sGPU.q[2], expectedX, accuracy: 1e-5, "Metal axial position mismatch")
            XCTAssertEqual(sGPU.q[2], sCPU.q[2], accuracy: 1e-6)
            XCTAssertEqual(sGPU.qd[2], sCPU.qd[2], accuracy: 1e-6)
        }
    }

    // MARK: - 3. Cantilever bend & twist: extensible + inextensible, CPU vs Metal, immediate + propagation

    func testCantileverBendAndTwistParity() throws {
        for inextensible in [false, true] {
            for response in [SteelArticulatedContactResponse.immediate, .propagation] {
                var desc = SceneDescription(name: "cantilever_\(inextensible)")
                desc.gravity = SIMD3(0, 0, -9.81)
                let pts = (0...6).map { i in SIMD3<Double>(Double(i) * 0.1, 0, 1.0) }
                let mat = SceneDescription.CableMaterial.elastic(
                    radius: 0.015, youngsModulus: 5e6, poissonsRatio: 0.3,
                    stretchDamping: 0.05, bendDamping: 1e-4)
                desc.addCable(
                    name: "rod", points: pts, inextensible: inextensible, pinStart: true,
                    radius: 0.015, density: 1200, material: mat)

                let compiled = try SceneCompiler.compile(desc)
                var options = SteelOptions()
        options.iterations = 16
                let cpu = SteelCPUSolver(
                    model: compiled.model, options: options,
                    capacity: compiled.capacity, articulatedContactResponse: response)
                var sCPU = compiled.initialState

                let gpu = try SteelMetalSolver(
                    model: compiled.model, options: options,
                    capacity: compiled.capacity, articulatedContactResponse: response)
                var sGPU = compiled.initialState

                let dt: Float = 1.0 / 240.0
                gpu.upload(sGPU)
                for _ in 0..<24 {
                    try cpu.stepChecked(&sCPU, dt: dt)
                }
                try gpu.run(steps: 24, dt: dt)
                gpu.download(into: &sGPU)

                XCTAssertEqual(sCPU.q.count, sGPU.q.count)
                for i in sCPU.q.indices {
                    XCTAssertEqual(
                        sCPU.q[i], sGPU.q[i], accuracy: 2e-4,
                        "inext=\(inextensible) resp=\(response) q[\(i)] mismatch")
                }
                for i in sCPU.qd.indices {
                    XCTAssertEqual(
                        sCPU.qd[i], sGPU.qd[i], accuracy: 2e-3,
                        "inext=\(inextensible) resp=\(response) qd[\(i)] mismatch")
                }
                // Verify cantilever actually sagged under gravity (didn't stay frozen)
                let qDiff = zip(compiled.initialState.q, sCPU.q).map { abs($0 - $1) }.max() ?? 0
                XCTAssertGreaterThan(qDiff, 1e-3, "cantilever should deflect under gravity")
            }
        }
    }

    // MARK: - 4. Closed elastic ring rigid translation (Newton test_closed_ring_rigid_translation)

    func testClosedRingRigidTranslation() throws {
        let segs = 10
        let R = 0.25
        let pts = (0..<segs).map { i -> SIMD3<Double> in
            let theta = 2.0 * Double.pi * Double(i) / Double(segs)
            return SIMD3(R * cos(theta), R * sin(theta), 0.5)
        }
        var desc = SceneDescription(name: "closed_ring")
        desc.gravity = .zero
        let mat = SceneDescription.CableMaterial.elastic(
            radius: 0.012, youngsModulus: 1e6, poissonsRatio: 0.3,
            stretchDamping: 0.1, bendDamping: 1e-4)
        desc.addCable(
            name: "ring", points: pts, closed: true, inextensible: false, pinStart: false,
            radius: 0.012, density: 1000, material: mat)

        let compiled = try SceneCompiler.compile(desc)
        var options = SteelOptions()
        options.iterations = 24
        let cpu = SteelCPUSolver(model: compiled.model, options: options, capacity: compiled.capacity)
        let gpu = try SteelMetalSolver(model: compiled.model, options: options, capacity: compiled.capacity)

        var sCPU = compiled.initialState
        var sGPU = compiled.initialState
        // Give root segment initial translational velocity 0.2 m/s along world X
        let vx: Float = 0.2
        sCPU.qd[0] = vx
        sGPU.qd[0] = vx

        let dt: Float = 1.0 / 480.0
        gpu.upload(sGPU)
        for _ in 0..<48 {
            try cpu.stepChecked(&sCPU, dt: dt)
        }
        try gpu.run(steps: 48, dt: dt)
        gpu.download(into: &sGPU)

        // Ring should translate rigidly without distorting and CPU/Metal should match closely.
        for i in sCPU.q.indices {
            XCTAssertEqual(sCPU.q[i], sGPU.q[i], accuracy: 5e-4, "ring q[\(i)] CPU/Metal mismatch")
        }
        // Check root moved ~0.2 * (48/480) = 0.02 m
        let moved = simd_length(
            F3(sCPU.q[0] - compiled.initialState.q[0],
               sCPU.q[1] - compiled.initialState.q[1],
               sCPU.q[2] - compiled.initialState.q[2]))
        XCTAssertEqual(moved, 0.02, accuracy: 2e-3)
    }

    // MARK: - 5. Dahl hysteresis exact first step & CPU/Metal parity

    func testDahlHysteresisParityAndReset() throws {
        var desc = SceneDescription(name: "dahl_rod")
        desc.gravity = SIMD3(0, 0, -9.81)
        let pts = (0...4).map { i in SIMD3<Double>(Double(i) * 0.1, 0, 1.0) }
        let mat = SceneDescription.CableMaterial.elastic(
            radius: 0.015, youngsModulus: 2e6, poissonsRatio: 0.3,
            bendDamping: 1e-4, dahlEpsMax: 0.25, dahlTau: 0.05)
        desc.addCable(
            name: "dahl", points: pts, inextensible: false, pinStart: true,
            radius: 0.015, density: 1200, material: mat)

        let compiled = try SceneCompiler.compile(desc)
        var options = SteelOptions()
        options.iterations = 16
        let cpu = SteelCPUSolver(model: compiled.model, options: options, capacity: compiled.capacity)
        let gpu = try SteelMetalSolver(model: compiled.model, options: options, capacity: compiled.capacity)

        var sCPU = compiled.initialState
        var sGPU = compiled.initialState
        let dt: Float = 1.0 / 240.0
        gpu.upload(sGPU)
        for _ in 0..<20 {
            try cpu.stepChecked(&sCPU, dt: dt)
        }
        try gpu.run(steps: 20, dt: dt)
        gpu.download(into: &sGPU)
        for i in sCPU.q.indices {
            XCTAssertEqual(sCPU.q[i], sGPU.q[i], accuracy: 2e-4, "Dahl q[\(i)] mismatch")
        }

        // Exact replay after resetHistory()
        cpu.resetHistory()
        gpu.resetHistory()
        var sCPU2 = compiled.initialState
        var sGPU2 = compiled.initialState
        gpu.upload(sGPU2)
        for _ in 0..<20 {
            try cpu.stepChecked(&sCPU2, dt: dt)
        }
        try gpu.run(steps: 20, dt: dt)
        gpu.download(into: &sGPU2)
        for i in sCPU.q.indices {
            XCTAssertEqual(sCPU.q[i], sCPU2[q: i], accuracy: 1e-6)
            XCTAssertEqual(sGPU.q[i], sGPU2[q: i], accuracy: 1e-5)
        }
    }

    // MARK: - 6. Inextensible whip stability (carried momenta) & reset replay

    func testInextensibleWhipStabilityAndReplay() throws {
        var desc = SceneDescription(name: "inext_whip")
        desc.gravity = SIMD3(0, 0, -9.81)
        let pts = (0...16).map { i in SIMD3<Double>(Double(i) * 0.05, 0, 2.0) }
        let mat = SceneDescription.CableMaterial.elastic(
            radius: 0.01, youngsModulus: 1e6, poissonsRatio: 0.3,
            bendDamping: 1e-4)
        desc.addCable(
            name: "whip", points: pts, inextensible: true, pinStart: true,
            radius: 0.01, density: 1000, material: mat)

        let compiled = try SceneCompiler.compile(desc)
        var options = SteelOptions()
        options.iterations = 16
        let cpu = SteelCPUSolver(model: compiled.model, options: options, capacity: compiled.capacity)
        let gpu = try SteelMetalSolver(model: compiled.model, options: options, capacity: compiled.capacity)

        var sCPU = compiled.initialState
        var sGPU = compiled.initialState
        let dt: Float = 1.0 / 240.0
        gpu.upload(sGPU)
        for _ in 0..<40 {
            try cpu.stepChecked(&sCPU, dt: dt)
        }
        try gpu.run(steps: 40, dt: dt)
        gpu.download(into: &sGPU)
        XCTAssertTrue(sCPU.q.allSatisfy(\.isFinite))
        XCTAssertTrue(sGPU.q.allSatisfy(\.isFinite))
        let maxSpeed = sCPU.qd.map(abs).max() ?? 0
        XCTAssertLessThan(maxSpeed, 200.0, "inextensible whip blew up: max |qd|=\(maxSpeed)")

        for i in sCPU.q.indices {
            XCTAssertEqual(sCPU.q[i], sGPU.q[i], accuracy: 1e-3, "whip q[\(i)] CPU/Metal mismatch")
        }
    }

    // MARK: - 7. Ground contact settling & mixed revolute arm + cable articulation

    func testGroundContactAndArmPlusCable() throws {
        var desc = SceneDescription(name: "ground_cable")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.shapes.append(.ground(friction: 0.6))
        let pts = (0...5).map { i in SIMD3<Double>(Double(i) * 0.08, 0, 0.06) }
        let mat = SceneDescription.CableMaterial.elastic(
            radius: 0.015, youngsModulus: 2e6, poissonsRatio: 0.3,
            stretchDamping: 0.05, bendDamping: 1e-4)
        desc.addCable(
            name: "cable", points: pts, inextensible: false, pinStart: false,
            radius: 0.015, density: 1000, material: mat, friction: 0.6)

        let compiled = try SceneCompiler.compile(desc)
        var options = SteelOptions()
        options.iterations = 20
        let cpu = SteelCPUSolver(
            model: compiled.model, options: options, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)
        let gpu = try SteelMetalSolver(
            model: compiled.model, options: options, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)

        var sCPU = compiled.initialState
        var sGPU = compiled.initialState
        let dt: Float = 1.0 / 240.0
        gpu.upload(sGPU)
        for _ in 0..<40 {
            try cpu.stepChecked(&sCPU, dt: dt)
        }
        try gpu.run(steps: 40, dt: dt)
        gpu.download(into: &sGPU)
        // Cable should settle above the ground plane (z >= radius - small penetration)
        XCTAssertGreaterThan(sCPU.q[2], 0.010, "cable fell through ground")
        XCTAssertGreaterThan(sGPU.q[2], 0.010, "Metal cable fell through ground")
        for i in sCPU.q.indices {
            XCTAssertEqual(sCPU.q[i], sGPU.q[i], accuracy: 2e-3, "ground cable q[\(i)] mismatch")
        }
    }

    // MARK: - 8. RodTree closed ring & contact warmstart on Metal propagation

    func testRodTreeClosedRingAndWarmstart() throws {
        // Closed cable ring under gravity on Metal propagation (RodTree.metal loop closures).
        let nSeg = 12
        let radius = 0.25
        let pts = (0..<nSeg).map { i -> SIMD3<Double> in
            let theta = 2.0 * .pi * Double(i) / Double(nSeg)
            return SIMD3(radius * cos(theta), radius * sin(theta), 0.5)
        }
        var desc = SceneDescription(name: "rod_tree_ring")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.solver.articulatedContactResponse = .propagation
        desc.solver.options.iterations = 12
        desc.solver.options.contactRegularization = 0
        _ = desc.addCable(
            name: "ring", points: pts, closed: true, radius: 0.01, density: 1000,
            material: .init(stretchRigidity: 1e4, bendRigidity: 10.0, twistRigidity: 10.0,
                            stretchDamping: 0.2, bendDamping: 0.05, twistDamping: 0.05)
        )
        let compiled = try SceneCompiler.compile(desc)
        let gpu = try SteelMetalSolver(
            model: compiled.model, options: compiled.options,
            articulatedContactResponse: .propagation)
        XCTAssertNotNil(gpu.rodTree, "Closed cable ring should use the O(N) RodTree fast path")
        var s = compiled.initialState
        gpu.upload(s)
        try gpu.run(steps: 30, dt: 1.0 / 120.0)
        gpu.download(into: &s)
        XCTAssertTrue(s.q.allSatisfy(\.isFinite), "Closed ring state must stay finite")
        // Verify rigid-body free-fall Z displacement (~ 0.5 * g * t^2 = 0.306m from z=0.5 -> z~0.194)
        let t = 30.0 / 120.0
        let expectedZ = Float(0.5 - 0.5 * 9.81 * t * t)
        XCTAssertEqual(s.q[2], expectedZ, accuracy: 0.03, "Closed ring should free-fall cleanly under gravity")

        // Ground-resting cable with contactWarmStart = true on Metal propagation (RodTree.metal).
        var gDesc = SceneDescription(name: "rod_tree_warm")
        gDesc.gravity = SIMD3(0, 0, -9.81)
        gDesc.solver.articulatedContactResponse = .propagation
        gDesc.solver.options.iterations = 12
        gDesc.solver.options.contactWarmStart = true
        gDesc.solver.options.contactWarmStartDecay = 0.85
        gDesc.solver.options.contactRegularization = 0
        gDesc.shapes.append(.ground(friction: 0.6))
        let gPts = (0...10).map { i in SIMD3<Double>(Double(i) * 0.05, 0, 0.05) }
        _ = gDesc.addCable(
            name: "warm_cable", points: gPts, radius: 0.015, density: 1000,
            material: .init(stretchRigidity: 1e5, bendRigidity: 20.0, twistRigidity: 20.0,
                            stretchDamping: 1.0, bendDamping: 0.1, twistDamping: 0.1)
        )
        let gCompiled = try SceneCompiler.compile(gDesc)
        let gGpu = try SteelMetalSolver(
            model: gCompiled.model, options: gCompiled.options,
            articulatedContactResponse: .propagation)
        XCTAssertNotNil(gGpu.rodTree)
        var gs = gCompiled.initialState
        gGpu.upload(gs)
        try gGpu.run(steps: 60, dt: 1.0 / 120.0)
        gGpu.download(into: &gs)
        XCTAssertTrue(gs.q.allSatisfy(\.isFinite))
        XCTAssertGreaterThan(gs.q[2], 0.012, "Warm-started cable should rest cleanly above floor")
    }

    func testRodTreeNonzeroMassMatrixLoadMatchesCPU() throws {
        var desc = SceneDescription(name: "rod_tree_mass_load")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.solver.articulatedContactResponse = .propagation
        desc.solver.options.iterations = 8
        desc.solver.options.contactRegularization = 0
        let pts = (0...8).map { i in SIMD3<Double>(Double(i) * 0.06, 0, 0.5) }
        _ = desc.addCable(
            name: "cantilever", points: pts, pinStart: true, radius: 0.012, density: 1000,
            material: .init(stretchRigidity: 1e4, bendRigidity: 8.0, twistRigidity: 8.0,
                            stretchDamping: 0.2, bendDamping: 0.05, twistDamping: 0.05)
        )
        desc.solver.options.massMatrixRelativeLoad = 0.5
        let compiled = try SceneCompiler.compile(desc)
        let cpu = SteelCPUSolver(
            model: compiled.model, options: compiled.options,
            articulatedContactResponse: .propagation)
        let gpu = try SteelMetalSolver(
            model: compiled.model, options: compiled.options,
            articulatedContactResponse: .propagation)
        XCTAssertNotNil(gpu.rodTree)
        var sCPU = compiled.initialState
        var sGPU = compiled.initialState
        gpu.upload(sGPU)
        let dt: Float = 1.0 / 120.0
        for _ in 0..<25 {
            try cpu.stepChecked(&sCPU, dt: dt)
        }
        try gpu.run(steps: 25, dt: dt)
        gpu.download(into: &sGPU)
        for i in sCPU.q.indices {
            XCTAssertEqual(sGPU.q[i], sCPU.q[i], accuracy: 2e-3, "massLoad cantilever q[\(i)] mismatch")
        }
    }

    func testMaskedResetClearsDahlHistoryAndRodTreeWarmStart() throws {
        func makeDesc() -> SceneDescription {
            var desc = SceneDescription(name: "dahl_warm_masked_reset")
            desc.gravity = SIMD3(0, 0, -9.81)
            desc.solver.articulatedContactResponse = .propagation
            desc.solver.options.iterations = 10
            desc.solver.options.contactWarmStart = true
            desc.solver.options.contactWarmStartDecay = 0.85
            desc.solver.options.contactRegularization = 0
            desc.shapes.append(.ground(friction: 0.6))
            let pts = (0...6).map { i in SIMD3<Double>(Double(i) * 0.05, 0, 0.05) }
            _ = desc.addCable(
                name: "cable", points: pts, pinStart: true, radius: 0.015, density: 1000,
                material: .init(stretchRigidity: 1e4, bendRigidity: 6.0, twistRigidity: 6.0,
                                stretchDamping: 0.2, bendDamping: 0.05, twistDamping: 0.05,
                                dahlEpsMax: 0.25, dahlTau: 0.05)
            )
            return desc
        }
        let freshCompiled = try SceneCompiler.compile(makeDesc())
        let pairCompiled = try SceneCompiler.compile(makeDesc().replicated(worlds: 2))
        let dt: Float = 1.0 / 120.0
        let nq = freshCompiled.model.coordCount
        let nd = freshCompiled.model.dofCount

        // CPU masked reset parity
        let cpuFresh = SteelCPUSolver(
            model: freshCompiled.model, options: freshCompiled.options,
            articulatedContactResponse: .propagation)
        let cpuPair = SteelCPUSolver(
            model: pairCompiled.model, options: pairCompiled.options,
            articulatedContactResponse: .propagation)
        var sFreshCPU = freshCompiled.initialState
        for _ in 0..<20 { try cpuFresh.stepChecked(&sFreshCPU, dt: dt) }

        var sPairCPU = pairCompiled.initialState
        for _ in 0..<30 { try cpuPair.stepChecked(&sPairCPU, dt: dt) }
        try cpuPair.resetHistory(worldMask: [false, true])
        for i in 0..<nq { sPairCPU.q[nq + i] = pairCompiled.initialState.q[nq + i] }
        for i in 0..<nd { sPairCPU.qd[nd + i] = pairCompiled.initialState.qd[nd + i] }
        for _ in 0..<20 { try cpuPair.stepChecked(&sPairCPU, dt: dt) }
        for i in 0..<nq {
            XCTAssertEqual(sPairCPU.q[nq + i], sFreshCPU.q[i], accuracy: 1e-5, "CPU masked reset q[\(i)]")
        }

        // Metal RodTree masked reset parity (covers both Dahl history and bWarmImpulses)
        let gpuFresh = try SteelMetalSolver(
            model: freshCompiled.model, options: freshCompiled.options,
            articulatedContactResponse: .propagation)
        let gpuPair = try SteelMetalSolver(
            model: pairCompiled.model, options: pairCompiled.options,
            articulatedContactResponse: .propagation)
        XCTAssertNotNil(gpuPair.rodTree)
        var sFreshGPU = freshCompiled.initialState
        gpuFresh.upload(sFreshGPU)
        try gpuFresh.run(steps: 20, dt: dt)
        gpuFresh.download(into: &sFreshGPU)

        var sPairGPU = pairCompiled.initialState
        gpuPair.upload(sPairGPU)
        try gpuPair.run(steps: 30, dt: dt)
        gpuPair.download(into: &sPairGPU)
        try gpuPair.resetHistory(worldMask: [false, true])
        for i in 0..<nq { sPairGPU.q[nq + i] = pairCompiled.initialState.q[nq + i] }
        for i in 0..<nd { sPairGPU.qd[nd + i] = pairCompiled.initialState.qd[nd + i] }
        gpuPair.upload(sPairGPU)
        try gpuPair.run(steps: 20, dt: dt)
        gpuPair.download(into: &sPairGPU)
        for i in 0..<nq {
            XCTAssertEqual(sPairGPU.q[nq + i], sFreshGPU.q[i], accuracy: 1e-4, "Metal masked reset q[\(i)]")
        }
    }

    // MARK: - 11. RodTree friction release on contact unload (warm start on and off)

    func testRodTreeUnloadingContactReleasesFriction() throws {
        let dt: Float = 1.0 / 120.0
        for warmStart in [false, true] {
            var desc = SceneDescription(name: "rod_unload_\(warmStart)")
            desc.gravity = SIMD3(0, 0, -9.81)
            desc.solver.articulatedContactResponse = .propagation
            desc.solver.options.iterations = 16
            desc.solver.options.contactRegularization = 0
            desc.solver.options.contactWarmStart = warmStart
            desc.solver.options.contactWarmStartDecay = 0.9
            desc.shapes.append(.ground(friction: 0.8))
            let pts = (0...4).map { i in SIMD3<Double>(Double(i) * 0.05, 0, 0.015) }
            _ = desc.addCable(
                name: "slider", points: pts, radius: 0.015, density: 1000,
                material: .init(stretchRigidity: 1e5, bendRigidity: 20.0, twistRigidity: 20.0,
                                stretchDamping: 0.5, bendDamping: 0.1, twistDamping: 0.1),
                friction: 0.8
            )
            let compiled = try SceneCompiler.compile(desc)
            var model = compiled.model
            model.contactBodyOfShape = [0, 1, 2, -1]
            let gpu = try SteelMetalSolver(
                model: model, options: compiled.options,
                articulatedContactResponse: .propagation)
            XCTAssertNotNil(gpu.rodTree)
            var s = compiled.initialState
            // Give initial horizontal sliding velocity along +X so friction builds up on the floor.
            s.qd[0] = 2.0
            gpu.upload(s)
            try gpu.run(steps: 5, dt: dt)
            gpu.download(into: &s)
            let vxBeforeLift = s.qd[0]
            XCTAssertGreaterThan(vxBeforeLift, 0.5, "cable should still be sliding before lift")

            // Now apply an upward velocity (+2.0 m/s in Z) so the contact unloads (lamN -> 0) while still
            // inside the speculative contact list on the very next substep.
            s.qd[2] = 2.0
            gpu.upload(s)
            try gpu.run(steps: 1, dt: dt)
            gpu.download(into: &s)

            // With lamN == 0, tangential friction must be released (zero braking on vx).
            XCTAssertEqual(s.qd[0], vxBeforeLift, accuracy: 2e-2,
                           "unloaded contact (warmStart=\(warmStart)) should release friction cleanly")
            // Also verify RodTree's stored contact units have lamT1 == lamT2 == 0 wherever lamN == 0
            // (when bUnits is CPU-readable; placement sparse buffers are GPU-private).
            let rodTree = try XCTUnwrap(gpu.rodTree)
            if rodTree.bUnits.storageMode == .shared {
                let unitCount = Int(gpu.bRowCount.contents().assumingMemoryBound(to: Int32.self)[0])
                let unitPtr = rodTree.bUnits.contents().assumingMemoryBound(to: SIMD4<Float>.self)
                for u in 0..<unitCount {
                    let solve = unitPtr[u * 7 + 6] // solve = (diagT2, lamN, lamT1, lamT2)
                    if solve.y == 0 {
                        XCTAssertEqual(solve.z, 0, accuracy: 1e-7, "lamT1 must be 0 when lamN == 0")
                        XCTAssertEqual(solve.w, 0, accuracy: 1e-7, "lamT2 must be 0 when lamN == 0")
                    }
                }
            }
        }
    }

    // MARK: - 12. RodTree contact warm-start permutation invariance

    func testRodTreeWarmStartInvariantToContactPermutation() throws {
        let dt: Float = 1.0 / 120.0
        func makeStream(_ order: [(shapeA: Int32, x: Float)]) -> RigidContactStream {
            var stream = RigidContactStream(capacity: order.count)
            for (idx, item) in order.enumerated() {
                stream.append(
                    RigidContactRecord(
                        shapeA: item.shapeA, shapeB: 3, worldIndex: 0, feature: Int32(idx),
                        pointA: F3(item.x, 0, 0.0), thicknessA: 0,
                        pointB: F3(item.x, 0, 0.001), thicknessB: 0,
                        normal: F3(0, 0, -1), friction: 0.6),
                    material: RigidContactMaterial(restitution: 0, staticFriction: 0.6))
            }
            return stream
        }
        // Shape 0 = seg0 (body 0), shape 2 = seg2 (body 2), shape 3 = ground (body -1).
        func makeSolverWithGround() throws -> (CompiledScene, SteelMetalSolver) {
            var desc = SceneDescription(name: "rod_warm_perm")
            desc.gravity = SIMD3(0, 0, -9.81)
            desc.solver.articulatedContactResponse = .propagation
            desc.solver.options.iterations = 8
            desc.solver.options.contactRegularization = 0
            desc.solver.options.contactWarmStart = true
            desc.solver.options.contactWarmStartDecay = 0.85
            let pts = (0...3).map { i in SIMD3<Double>(Double(i) * 0.08, 0, 0.015) }
            _ = desc.addCable(
                name: "perm_cable", points: pts, radius: 0.015, density: 1000,
                material: .init(stretchRigidity: 1e5, bendRigidity: 20.0, twistRigidity: 20.0,
                                stretchDamping: 0.5, bendDamping: 0.1, twistDamping: 0.1),
                friction: 0.6
            )
            desc.shapes.append(.ground(friction: 0.6))
            let compiled = try SceneCompiler.compile(desc)
            var model = compiled.model
            model.contactBodyOfShape = [0, 1, 2, -1]
            let gpu = try SteelMetalSolver(
                model: model, options: compiled.options,
                articulatedContactResponse: .propagation)
            XCTAssertNotNil(gpu.rodTree)
            return (compiled, gpu)
        }

        let s01 = makeStream([(0, 0.04), (2, 0.20)])
        let s10 = makeStream([(2, 0.20), (0, 0.04)])

        // Run A: same contact order on steps 1 and 2.
        let (compA, gpuA) = try makeSolverWithGround()
        var sA = compA.initialState
        sA.qd[0] = 0.4
        gpuA.upload(sA)
        try gpuA.run(steps: 1, dt: dt, contacts: s01)
        try gpuA.run(steps: 1, dt: dt, contacts: s01)
        gpuA.download(into: &sA)

        // Run B: permuted contact order on step 2.
        let (compB, gpuB) = try makeSolverWithGround()
        var sB = compB.initialState
        sB.qd[0] = 0.4
        gpuB.upload(sB)
        try gpuB.run(steps: 1, dt: dt, contacts: s01)
        try gpuB.run(steps: 1, dt: dt, contacts: s10)
        gpuB.download(into: &sB)

        for i in sA.q.indices {
            XCTAssertEqual(sA.q[i], sB.q[i], accuracy: 1e-5, "permuted warm-start q[\(i)] mismatch")
        }
        for i in sA.qd.indices {
            XCTAssertEqual(sA.qd[i], sB.qd[i], accuracy: 1e-4, "permuted warm-start qd[\(i)] mismatch")
        }
    }

    // MARK: - 13. RodTree contact overflow reporting

    func testRodTreeContactOverflowReported() throws {
        var desc = SceneDescription(name: "rod_overflow")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.solver.articulatedContactResponse = .propagation
        desc.solver.options.iterations = 8
        desc.solver.options.contactRegularization = 0
        desc.shapes.append(.ground(friction: 0.6))
        let pts = (0...8).map { i in SIMD3<Double>(Double(i) * 0.05, 0, 0.014) }
        _ = desc.addCable(
            name: "long_cable", points: pts, radius: 0.015, density: 1000,
            material: .init(stretchRigidity: 1e5, bendRigidity: 20.0, twistRigidity: 20.0)
        )
        let compiled = try SceneCompiler.compile(desc)
        // Deliberately undersized row capacity (2 units for 8 ground-touching segments).
        let cap = SteelCapacity(maxRowsPerWorld: 2, maxContactPairsPerWorld: 64)
        let gpu = try SteelMetalSolver(
            model: compiled.model, options: compiled.options, capacity: cap,
            articulatedContactResponse: .propagation)
        XCTAssertNotNil(gpu.rodTree)
        gpu.upload(compiled.initialState)
        var didOverflow = false
        do {
            try gpu.run(steps: 1, dt: 1.0 / 120.0)
        } catch SteelMetalRunError.rowCapacityExceeded(let usage) {
            didOverflow = true
            XCTAssertTrue(usage[0].overflowed)
            XCTAssertEqual(usage[0].capacity, 2)
            XCTAssertGreaterThan(usage[0].demanded, 2)
        }
        XCTAssertTrue(didOverflow, "Undersized RodTree buffer should report rowCapacityOverflow")
    }

    // MARK: - 14. RodTree unsupported options fall back or reject explicitly

    func testRodTreeUnsupportedOptionsFallBackOrReject() throws {
        var desc = SceneDescription(name: "rod_opts")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.solver.articulatedContactResponse = .propagation
        desc.solver.options.iterations = 8
        desc.shapes.append(.ground(friction: 0.6))
        let pts = (0...3).map { i in SIMD3<Double>(Double(i) * 0.05, 0, 0.1) }
        _ = desc.addCable(
            name: "c", points: pts, radius: 0.015, density: 1000,
            material: .init(stretchRigidity: 1e5, bendRigidity: 10.0, twistRigidity: 10.0)
        )
        let compiled = try SceneCompiler.compile(desc)

        // Construction with contactRegularization > 0 now uses RodTree natively.
        var regOpts = compiled.options
        regOpts.contactRegularization = 0.05
        let regSolver = try SteelMetalSolver(
            model: compiled.model, options: regOpts, articulatedContactResponse: .propagation)
        XCTAssertNotNil(regSolver.rodTree, "contactRegularization > 0 should use RodTree fast path")

        // Construction with velocityIterations > 0 still falls back off RodTree.
        var velOpts = compiled.options
        velOpts.velocityIterations = 2
        let velSolver = try SteelMetalSolver(
            model: compiled.model, options: velOpts, articulatedContactResponse: .propagation)
        XCTAssertNil(velSolver.rodTree, "velocityIterations > 0 should fall back to general solver")

        // Mutating an active RodTree solver to contactRegularization > 0 succeeds, while
        // mutating to an unsupported runtime option (velocityIterations > 0) throws explicitly.
        let rodSolver = try SteelMetalSolver(
            model: compiled.model, options: compiled.options, articulatedContactResponse: .propagation)
        XCTAssertNotNil(rodSolver.rodTree)
        rodSolver.options.contactRegularization = 0.05
        rodSolver.upload(compiled.initialState)
        XCTAssertNoThrow(try rodSolver.run(steps: 1, dt: 1.0 / 120.0))
        rodSolver.options.velocityIterations = 2
        XCTAssertThrowsError(try rodSolver.run(steps: 1, dt: 1.0 / 120.0))
    }

    // MARK: - 15. RodTree Metal 4 placement sparse row buffers (grow & replay)

    func testRodTreeSparseRowBuffersGrowAndReplay() throws {
        let worldCount = 16
        var desc = SceneDescription(name: "rod_sparse")
        desc.worldCount = worldCount
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.solver.articulatedContactResponse = .propagation
        desc.solver.options.iterations = 12
        desc.solver.options.contactRegularization = 0
        desc.solver.options.contactWarmStart = true
        desc.shapes.append(.ground(friction: 0.6))
        let pts = (0...16).map { i in SIMD3<Double>(Double(i) * 0.05, 0, 0.015) }
        for w in 0..<worldCount {
            let cable = desc.addCable(
                name: "sparse_cable_w\(w)", points: pts, radius: 0.015, density: 1000,
                material: .init(stretchRigidity: 1e5, bendRigidity: 20.0, twistRigidity: 20.0,
                                stretchDamping: 0.5, bendDamping: 0.1, twistDamping: 0.1)
            )
            for b in cable.bodyIndices { desc.bodies[b].world = w }
        }
        let compiled = try SceneCompiler.compile(desc)
        // Large virtual row budget (2048) with 16 worlds so Metal 4 placement sparse buffers activate.
        let cap = SteelCapacity(maxRowsPerWorld: 2048, maxContactPairsPerWorld: 128)
        let gpu = try SteelMetalSolver(
            model: compiled.model, options: compiled.options, capacity: cap,
            articulatedContactResponse: .propagation)
        XCTAssertNotNil(gpu.rodTree)
        let initialMapped = gpu.mappedRowCapacity
        var state = compiled.initialState
        gpu.upload(state)
        try gpu.run(steps: 10, dt: 1.0 / 120.0)
        gpu.download(into: &state)
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        if gpu.usesSparseRowBuffers {
            XCTAssertGreaterThan(gpu.sparseRowVirtualBytes, 0)
            XCTAssertGreaterThan(gpu.sparseRowResidentBytes, 0)
            XCTAssertLessThan(gpu.sparseRowResidentBytes, gpu.sparseRowVirtualBytes,
                              "RodTree sparse buffers should keep physical memory well below virtual budget")
            XCTAssertGreaterThanOrEqual(gpu.mappedRowCapacity, initialMapped)
        }
    }

    // MARK: - 16. Serial backward tape finite-difference verification (extensible & inextensible cables)

    func testCableBackwardTapeMatchesFiniteDifferences() throws {
        let dt: Float = 0.002
        for inextensible in [true, false] {
            var desc = SceneDescription(name: "cable_bw_\(inextensible)")
            desc.gravity = SIMD3(0, 0, -9.81)
            desc.solver.articulatedContactResponse = .immediate
            desc.solver.options.iterations = 8
            desc.solver.options.contactRegularization = 0
            // 2-segment pinned cantilever (1 active cable joint: 3 DOFs inextensible or 6 DOFs extensible)
            let pts: [SIMD3<Double>] = [
                SIMD3(0.0, 0.0, 0.5),
                SIMD3(0.2, 0.0, 0.5),
                SIMD3(0.38, 0.06, 0.44),
            ]
            let mat = SceneDescription.CableMaterial(
                stretchRigidity: 200.0, shearRigidity: 120.0,
                bendRigidity: 1.5, twistRigidity: 1.0,
                stretchDamping: 0.2, shearDamping: 0.15,
                bendDamping: 0.02, twistDamping: 0.015
            )
            _ = desc.addCable(
                name: "bw_cable", points: pts, inextensible: inextensible, pinStart: true,
                radius: 0.015, density: 1000, material: mat
            )
            let compiled = try SceneCompiler.compile(desc)
            var s0 = compiled.initialState
            let n = compiled.model.dofCount
            for i in 0..<n { s0.qd[i] = 0.25 * Float(i + 1) - 0.3 }
            let tau0 = (0..<n).map { Float($0 + 1) * 0.1 }
            s0.appliedTau = tau0

            let resident = try SteelResidentSolver(
                model: compiled.model, initialState: s0, options: compiled.options)
            let tape = try SteelBackwardTape(resident: resident)
            try tape.record(substeps: 1, dt: dt) {
                try resident.run(steps: 1, dt: dt)
            }

            // Seed dL/dq_next = 0 and dL/dqd_next = seedV to check velocity & torque & pose gradients,
            // and also seed dL/dq_next = seedQ!
            let seedQ = (0..<n).map { Float($0 % 3 + 1) * 0.4 }
            let seedV = (0..<n).map { Float(($0 + 1) % 3 + 1) * 0.7 }
            let dev = resident.solver.device
            let seedBuf = dev.makeBuffer(length: 8 * n, options: .storageModeShared)!
            let gradBuf = dev.makeBuffer(length: 20 * n, options: .storageModeShared)!
            let sp = seedBuf.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<n {
                sp[i] = seedQ[i]
                sp[n + i] = seedV[i]
            }
            let cmd = resident.solver.queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            try tape.encodeBackward(into: enc, stateSeeds: seedBuf, gradients: gradBuf)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            let gp = gradBuf.contents().assumingMemoryBound(to: Float.self)
            let gradQ = (0..<n).map { gp[$0] }
            let gradV = (0..<n).map { gp[n + $0] }
            let gradTau = (0..<n).map { gp[4 * n + $0] }

            // Forward loss helper: L = sum_i seedQ[i] * delta_q_tangent[i] + sum_i seedV[i] * qd_next[i]
            // where delta_q_tangent for quaternion q_1 relative to baseline q_base is 2 * (q_1 * conj(q_base)).xyz.
            resident.solver.upload(s0, resetSolverHistory: true)
            try resident.run(steps: 1, dt: dt)
            var baseOut = compiled.initialState
            resident.solver.download(into: &baseOut)

            func evalLoss(_ st: SteelState) throws -> Double {
                resident.solver.upload(st, resetSolverHistory: true)
                try resident.run(steps: 1, dt: dt)
                var out = compiled.initialState
                resident.solver.download(into: &out)
                var loss = 0.0
                for i in 0..<n { loss += Double(seedV[i]) * Double(out.qd[i]) }
                let angOff = inextensible ? 0 : 3
                if !inextensible {
                    for i in 0..<3 {
                        loss += Double(seedQ[i]) * Double(out.q[i] - baseOut.q[i])
                    }
                }
                let qBase = simd_quatf(ix: baseOut.q[angOff], iy: baseOut.q[angOff + 1], iz: baseOut.q[angOff + 2], r: baseOut.q[angOff + 3])
                let qOut = simd_quatf(ix: out.q[angOff], iy: out.q[angOff + 1], iz: out.q[angOff + 2], r: out.q[angOff + 3])
                var dq = qOut * qBase.inverse
                if dq.real < 0 { dq = -dq }
                let rot = 2.0 * dq.imag
                loss += Double(seedQ[angOff + 0]) * Double(rot.x)
                    + Double(seedQ[angOff + 1]) * Double(rot.y)
                    + Double(seedQ[angOff + 2]) * Double(rot.z)
                return loss
            }

            let eps: Float = 1e-3
            for i in 0..<n {
                // dL / dtau[i]
                var spT = s0; spT.appliedTau[i] += eps
                var smT = s0; smT.appliedTau[i] -= eps
                let lpT = try evalLoss(spT), lmT = try evalLoss(smT)
                let fdTau = Float((lpT - lmT) / Double(2 * eps))
                XCTAssertEqual(gradTau[i], fdTau, accuracy: max(5e-3, abs(fdTau) * 2e-2),
                               "inext=\(inextensible) dL/dtau[\(i)] mismatch (tape=\(gradTau[i]), fd=\(fdTau))")

                // dL / dqd[i]
                var spV = s0; spV.qd[i] += eps
                var smV = s0; smV.qd[i] -= eps
                let lpV = try evalLoss(spV), lmV = try evalLoss(smV)
                let fdV = Float((lpV - lmV) / Double(2 * eps))
                XCTAssertEqual(gradV[i], fdV, accuracy: max(5e-3, abs(fdV) * 2e-2),
                               "inext=\(inextensible) dL/dqd[\(i)] mismatch (tape=\(gradV[i]), fd=\(fdV))")

                // dL / dq[i] (pose tangent)
                var spQ = s0; var smQ = s0
                let angOff = inextensible ? 0 : 3
                if !inextensible && i < 3 {
                    spQ.q[i] += eps
                    smQ.q[i] -= eps
                } else {
                    let axisIdx = i - angOff
                    let axis = SIMD3<Float>(axisIdx == 0 ? 1 : 0, axisIdx == 1 ? 1 : 0, axisIdx == 2 ? 1 : 0)
                    let q0 = simd_quatf(ix: s0.q[angOff], iy: s0.q[angOff + 1], iz: s0.q[angOff + 2], r: s0.q[angOff + 3])
                    let qp = (simd_quatf(angle: eps, axis: axis) * q0).normalized
                    let qm = (simd_quatf(angle: -eps, axis: axis) * q0).normalized
                    spQ.q[angOff] = qp.imag.x; spQ.q[angOff + 1] = qp.imag.y; spQ.q[angOff + 2] = qp.imag.z; spQ.q[angOff + 3] = qp.real
                    smQ.q[angOff] = qm.imag.x; smQ.q[angOff + 1] = qm.imag.y; smQ.q[angOff + 2] = qm.imag.z; smQ.q[angOff + 3] = qm.real
                }
                let lpQ = try evalLoss(spQ), lmQ = try evalLoss(smQ)
                let fdQ = Float((lpQ - lmQ) / Double(2 * eps))
                XCTAssertEqual(gradQ[i], fdQ, accuracy: max(5e-2, abs(fdQ) * 5e-2),
                               "inext=\(inextensible) dL/dq[\(i)] mismatch (tape=\(gradQ[i]), fd=\(fdQ))")
            }
        }

        // Verify Dahl hysteresis is explicitly rejected by SteelBackwardTape.
        var dahlDesc = SceneDescription(name: "cable_bw_dahl")
        dahlDesc.gravity = SIMD3(0, 0, -9.81)
        dahlDesc.solver.articulatedContactResponse = .immediate
        _ = dahlDesc.addCable(
            name: "dahl", points: [SIMD3(0, 0, 0.5), SIMD3(0.2, 0, 0.5), SIMD3(0.4, 0, 0.5)],
            pinStart: true, radius: 0.015, density: 1000,
            material: .init(stretchRigidity: 1e4, bendRigidity: 5.0, twistRigidity: 5.0, dahlEpsMax: 0.2, dahlTau: 0.05)
        )
        let dahlComp = try SceneCompiler.compile(dahlDesc)
        let dahlRes = try SteelResidentSolver(
            model: dahlComp.model, initialState: dahlComp.initialState, options: dahlComp.options)
        XCTAssertThrowsError(try SteelBackwardTape(resident: dahlRes))
    }

    func testRodTreeResidentSnapshotBranchRestoreAndReset() throws {
        var desc = SceneDescription(name: "rod_resident_history")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.shapes.append(.ground(friction: 0.6))
        desc.solver.articulatedContactResponse = .propagation
        _ = desc.addCable(
            name: "cable",
            points: [SIMD3(0, 0, 0.04), SIMD3(0.15, 0, 0.04), SIMD3(0.30, 0, 0.04), SIMD3(0.45, 0, 0.04)],
            pinStart: true,
            radius: 0.015,
            density: 1200,
            material: .init(
                stretchRigidity: 2e4,
                bendRigidity: 2.0,
                twistRigidity: 2.0,
                dahlEpsMax: 0.15,
                dahlTau: 0.05
            )
        )
        let twoWorlds = try desc.replicated(worlds: 2)
        let compiled = try SceneCompiler.compile(twoWorlds)
        var opts = compiled.options
        opts.contactRegularization = 0
        let resident = try SteelResidentSolver(
            model: compiled.model,
            initialState: compiled.initialState,
            options: opts,
            capacity: compiled.capacity,
            configuration: SteelSolverConfiguration(articulatedContactResponse: .propagation)
        )
        XCTAssertNotNil(resident.solver.rodTree, "Expected RodTree fast path for Dahl cable scene")

        let dt: Float = 1.0 / 240.0
        // Advance both worlds into ground contact + plastic Dahl deformation.
        try resident.run(steps: 15, dt: dt)
        let snap = try resident.snapshot(worlds: [0])

        // Reference continuation from snapshot: advance 5 steps (odd delta) and record world 0.
        try resident.run(steps: 5, dt: dt)
        var expectedAfter5 = compiled.initialState
        resident.solver.download(into: &expectedAfter5)

        // Advance 3 more steps so restore happens at an odd step offset from the snapshot.
        try resident.run(steps: 3, dt: dt)
        try resident.restore(snap, worlds: [0])
        try resident.run(steps: 5, dt: dt)
        var restoredAfter5 = compiled.initialState
        resident.solver.download(into: &restoredAfter5)

        let nqPerWorld = compiled.model.coordCount / 2
        let ndPerWorld = compiled.model.dofCount / 2
        for i in 0..<nqPerWorld {
            XCTAssertEqual(restoredAfter5.q[i], expectedAfter5.q[i], accuracy: 1e-5,
                           "Restored world 0 q[\(i)] diverged from reference trajectory")
        }
        for i in 0..<ndPerWorld {
            XCTAssertEqual(restoredAfter5.qd[i], expectedAfter5.qd[i], accuracy: 1e-4,
                           "Restored world 0 qd[\(i)] diverged from reference trajectory")
        }

        // Branch world 0 -> world 1 and verify identical continuation.
        try resident.branch(from: 0, to: [1])
        try resident.run(steps: 4, dt: dt)
        var branched = compiled.initialState
        resident.solver.download(into: &branched)
        for i in 0..<nqPerWorld {
            XCTAssertEqual(branched.q[nqPerWorld + i], branched.q[i], accuracy: 1e-6,
                           "Branched world 1 q[\(i)] diverged from world 0")
        }

        // Resident masked reset on world 0 only: world 0 clears Dahl + warmstart history, world 1 is untouched.
        let world1Before = Array(branched.q[nqPerWorld..<(2 * nqPerWorld)])
        try resident.reset(worldMask: [true, false])
        // Step a fresh 1-world reference from initial state for 10 steps, compare against reset world 0.
        let singleCompiled = try SceneCompiler.compile(desc)
        var singleOpts = singleCompiled.options
        singleOpts.contactRegularization = 0
        let singleResident = try SteelResidentSolver(
            model: singleCompiled.model,
            initialState: singleCompiled.initialState,
            options: singleOpts,
            capacity: singleCompiled.capacity,
            configuration: SteelSolverConfiguration(articulatedContactResponse: .propagation)
        )
        try resident.run(steps: 10, dt: dt)
        try singleResident.run(steps: 10, dt: dt)
        var afterReset = compiled.initialState
        var freshRef = singleCompiled.initialState
        resident.solver.download(into: &afterReset)
        singleResident.solver.download(into: &freshRef)
        for i in 0..<nqPerWorld {
            XCTAssertEqual(afterReset.q[i], freshRef.q[i], accuracy: 1e-5,
                           "Resident-reset world 0 q[\(i)] retained stale cable/Dahl history")
        }
        // Confirm world 1 did not jump back to initial pose.
        let world1Diff = zip(world1Before, Array(afterReset.q[nqPerWorld..<(2 * nqPerWorld)])).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(world1Diff, 0.2, "World 1 should continue smoothly while world 0 resets")
    }

    func testMixedArticulationRodTreeEligibilityAndParity() throws {
        func makeMixedBase(name: String) -> SceneDescription {
            var d = SceneDescription(name: name)
            d.gravity = SIMD3(0, 0, -9.81)
            d.solver.articulatedContactResponse = .propagation
            _ = d.addCable(
                name: "cable",
                points: [SIMD3(0, 0, 0.5), SIMD3(0.2, 0, 0.5), SIMD3(0.4, 0, 0.5)],
                pinStart: true,
                radius: 0.012,
                density: 1000,
                material: .init(stretchRigidity: 1e4, bendRigidity: 1.0, twistRigidity: 1.0)
            )
            return d
        }
        func appendBody(_ d: inout SceneDescription, name: String, mass: Double = 1.0, inertia: Double = 0.01) -> Int {
            let idx = d.bodies.count
            d.bodies.append(.init(name: name, mass: mass, inertia: [inertia, 0, 0, 0, inertia, 0, 0, 0, inertia]))
            return idx
        }

        // 1. Mixed cable + revolute with joint friction -> must fall back from RodTree & match CPU.
        do {
            var d = makeMixedBase(name: "mixed_joint_friction")
            let link = appendBody(&d, name: "pendulum")
            var j = SceneDescription.Joint(
                name: "hinge", kind: .revolute, parent: nil, child: link,
                parentFrame: .init(position: SIMD3(1, 0, 1)),
                childFrame: .init(position: SIMD3(-0.3, 0, 0)))
            j.dofs[0].axis = SIMD3(0, 1, 0)
            j.dofs[0].friction = 0.8
            d.joints.append(j)
            let compiled = try SceneCompiler.compile(d)
            var opts = compiled.options
            opts.contactRegularization = 0
            let gpu = try SteelMetalSolver(
                model: compiled.model, options: opts, capacity: compiled.capacity,
                articulatedContactResponse: .propagation)
            XCTAssertNil(gpu.rodTree, "RodTree must reject models with jointFriction > 0")
            let cpu = SteelCPUSolver(
                model: compiled.model, options: opts, capacity: compiled.capacity,
                articulatedContactResponse: .propagation)
            var sCpu = compiled.initialState
            var sGpu = compiled.initialState
            gpu.upload(sGpu, resetSolverHistory: true)
            for _ in 0..<20 {
                cpu.step(&sCpu, dt: 1.0 / 240.0)
            }
            try gpu.run(steps: 20, dt: 1.0 / 240.0)
            gpu.download(into: &sGpu)
            for i in 0..<sCpu.q.count {
                XCTAssertEqual(sGpu.q[i], sCpu.q[i], accuracy: 1e-4)
            }
        }

        // 2. Mixed cable + revolute with load-dependent friction -> must fall back from RodTree.
        do {
            var d = makeMixedBase(name: "mixed_load_friction")
            let link = appendBody(&d, name: "pendulum")
            var j = SceneDescription.Joint(
                name: "hinge", kind: .revolute, parent: nil, child: link,
                parentFrame: .init(position: SIMD3(1, 0, 1)),
                childFrame: .init(position: SIMD3(-0.3, 0, 0)))
            j.dofs[0].axis = SIMD3(0, 1, 0)
            j.dofs[0].frictionLoadCoefficient = 0.25
            d.joints.append(j)
            let compiled = try SceneCompiler.compile(d)
            var opts = compiled.options
            opts.contactRegularization = 0
            let gpu = try SteelMetalSolver(
                model: compiled.model, options: opts, capacity: compiled.capacity,
                articulatedContactResponse: .propagation)
            XCTAssertNil(gpu.rodTree, "RodTree must reject models with jointFrictionLoadCoefficient > 0")
        }

        // 3. Mixed cable + ball joint with passive damping -> must fall back from RodTree & match CPU.
        do {
            var d = makeMixedBase(name: "mixed_ball_damping")
            let link = appendBody(&d, name: "ball_link")
            var j = SceneDescription.Joint(
                name: "ball", kind: .ball, parent: nil, child: link,
                parentFrame: .init(position: SIMD3(1, 0, 1)),
                childFrame: .init(position: SIMD3(-0.3, 0, 0)))
            for k in 0..<3 { j.dofs[k].passiveDamping = 0.5 }
            d.joints.append(j)
            let compiled = try SceneCompiler.compile(d)
            var opts = compiled.options
            opts.contactRegularization = 0
            let gpu = try SteelMetalSolver(
                model: compiled.model, options: opts, capacity: compiled.capacity,
                articulatedContactResponse: .propagation)
            XCTAssertNil(gpu.rodTree, "RodTree must reject ball joints with passiveDamping > 0")
        }

        // 4. Mixed cable + revolute (hinge) loop closure -> must fall back from RodTree & preserve hinge constraint.
        do {
            var d = makeMixedBase(name: "mixed_hinge_closure")
            let b0 = appendBody(&d, name: "a", inertia: 0.02)
            let b1 = appendBody(&d, name: "b", inertia: 0.02)
            var j0 = SceneDescription.Joint(
                name: "root0", kind: .revolute, parent: nil, child: b0,
                parentFrame: .init(position: SIMD3(1, 0, 1)),
                childFrame: .init(position: SIMD3(-0.2, 0, 0)))
            j0.dofs[0].axis = SIMD3(0, 1, 0)
            var j1 = SceneDescription.Joint(
                name: "j01", kind: .revolute, parent: b0, child: b1,
                parentFrame: .init(position: SIMD3(0.2, 0, 0)),
                childFrame: .init(position: SIMD3(-0.2, 0, 0)))
            j1.dofs[0].axis = SIMD3(0, 1, 0)
            var jClose = SceneDescription.Joint(
                name: "hinge_close", kind: .revolute, parent: nil, child: b1,
                parentFrame: .init(position: SIMD3(1.8, 0, 1)),
                childFrame: .init(position: SIMD3(0.2, 0, 0)))
            jClose.dofs[0].axis = SIMD3(0, 1, 0)
            jClose.isLoopClosure = true
            d.joints.append(contentsOf: [j0, j1, jClose])
            let compiled = try SceneCompiler.compile(d)
            var opts = compiled.options
            opts.contactRegularization = 0
            XCTAssertFalse(
                SteelMetalRodTree.isEligible(
                    model: compiled.model, options: opts, response: .propagation, observables: []),
                "RodTree must reject revolute (hinge) loop closures")
            XCTAssertThrowsError(
                try SteelMetalSolver(
                    model: compiled.model, options: opts, capacity: compiled.capacity,
                    articulatedContactResponse: .propagation),
                "Dense propagation solver rejects non-RodTree loop closures")
            let gpuImm = try SteelMetalSolver(
                model: compiled.model, options: opts, capacity: compiled.capacity,
                articulatedContactResponse: .immediate)
            XCTAssertNil(gpuImm.rodTree)
            let cpuImm = SteelCPUSolver(
                model: compiled.model, options: opts, capacity: compiled.capacity,
                articulatedContactResponse: .immediate)
            var sCpu = compiled.initialState
            var sGpu = compiled.initialState
            gpuImm.upload(sGpu, resetSolverHistory: true)
            for _ in 0..<20 { cpuImm.step(&sCpu, dt: 1.0 / 240.0) }
            try gpuImm.run(steps: 20, dt: 1.0 / 240.0)
            gpuImm.download(into: &sGpu)
            for i in 0..<sCpu.q.count {
                XCTAssertEqual(sGpu.q[i], sCpu.q[i], accuracy: 1e-4)
            }
        }

        // 5. Clean mixed cable + revolute joint (no friction/damping gaps) -> uses RodTree & matches CPU.
        do {
            var d = makeMixedBase(name: "mixed_clean_rod_tree")
            let link = appendBody(&d, name: "pendulum")
            var j = SceneDescription.Joint(
                name: "hinge", kind: .revolute, parent: nil, child: link,
                parentFrame: .init(position: SIMD3(1, 0, 1)),
                childFrame: .init(position: SIMD3(-0.3, 0, 0)))
            j.dofs[0].axis = SIMD3(0, 1, 0)
            j.dofs[0].passiveStiffness = 2.0
            j.dofs[0].passiveDamping = 0.1
            d.joints.append(j)
            let compiled = try SceneCompiler.compile(d)
            var opts = compiled.options
            opts.contactRegularization = 0
            let gpu = try SteelMetalSolver(
                model: compiled.model, options: opts, capacity: compiled.capacity,
                articulatedContactResponse: .propagation)
            XCTAssertNotNil(gpu.rodTree, "Clean mixed cable + revolute scene should use RodTree")
            let cpu = SteelCPUSolver(
                model: compiled.model, options: opts, capacity: compiled.capacity,
                articulatedContactResponse: .propagation)
            var sCpu = compiled.initialState
            var sGpu = compiled.initialState
            gpu.upload(sGpu, resetSolverHistory: true)
            for _ in 0..<20 {
                cpu.step(&sCpu, dt: 1.0 / 240.0)
            }
            try gpu.run(steps: 20, dt: 1.0 / 240.0)
            gpu.download(into: &sGpu)
            for i in 0..<sCpu.q.count {
                XCTAssertEqual(sGpu.q[i], sCpu.q[i], accuracy: 2e-3)
            }
        }
    }

    func testExtensibleCableRejectsNonzeroTranslationalRestPosition() throws {
        func makeScene(rest: [Double], loopClosure: Bool) -> SceneDescription {
            var d = SceneDescription(name: "cable_rest_check")
            d.bodies.append(.init(name: "b0", mass: 0.1, inertia: [1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4]))
            d.bodies.append(.init(name: "b1", mass: 0.1, inertia: [1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4]))
            d.joints.append(.init(
                name: "root", kind: .fixed, parent: nil, child: 0,
                parentFrame: .identity, childFrame: .identity))
            var seg = SceneDescription.Joint(
                name: "seg", kind: .cable(linear: 3, angular: 3), parent: 0, child: 1,
                parentFrame: .init(position: SIMD3(0.1, 0, 0)),
                childFrame: .init(position: SIMD3(-0.1, 0, 0)))
            for k in 0..<6 {
                seg.dofs[k].passiveStiffness = 100
                seg.dofs[k].passiveDamping = 1
            }
            if !loopClosure { seg.restPosition = rest }
            d.joints.append(seg)
            if loopClosure {
                var close = SceneDescription.Joint(
                    name: "close", kind: .cable(linear: 3, angular: 3), parent: 1, child: 0,
                    parentFrame: .init(position: SIMD3(0.1, 0, 0)),
                    childFrame: .init(position: SIMD3(-0.1, 0, 0)))
                for k in 0..<6 {
                    close.dofs[k].passiveStiffness = 100
                    close.dofs[k].passiveDamping = 1
                }
                close.restPosition = rest
                close.isLoopClosure = true
                d.joints.append(close)
            }
            return d
        }

        // Zero translation + unit quaternion succeeds.
        XCTAssertNoThrow(try SceneCompiler.compile(makeScene(rest: [0, 0, 0, 0, 0, 0, 1], loopClosure: false)))
        XCTAssertNoThrow(try SceneCompiler.compile(makeScene(rest: [0, 0, 0, 0, 0, 0, 1], loopClosure: true)))

        // Nonzero translation throws loudly.
        XCTAssertThrowsError(try SceneCompiler.compile(makeScene(rest: [0.05, 0, 0, 0, 0, 0, 1], loopClosure: false)))
        XCTAssertThrowsError(try SceneCompiler.compile(makeScene(rest: [0, 0.02, 0, 0, 0, 0, 1], loopClosure: true)))
    }

    func testRodTreeRejectsIncompatibleLiveEditsAndBallClosureDamping() throws {
        // 1. Live edit enabling joint friction or nonzero restitution on an active RodTree must throw without mutating model.
        var d = SceneDescription(name: "rod_live_edit_guard")
        d.gravity = SIMD3(0, 0, -9.81)
        d.shapes.append(.ground(friction: 0.6))
        d.solver.articulatedContactResponse = .propagation
        _ = d.addCable(
            name: "cable",
            points: [SIMD3(0, 0, 0.5), SIMD3(0.2, 0, 0.5), SIMD3(0.4, 0, 0.5)],
            pinStart: true, radius: 0.012, density: 1000,
            material: .init(stretchRigidity: 1e4, bendRigidity: 1.0, twistRigidity: 1.0)
        )
        let link = d.bodies.count
        d.bodies.append(.init(name: "pendulum", mass: 1.0, inertia: [0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01]))
        var rev = SceneDescription.Joint(
            name: "hinge", kind: .revolute, parent: nil, child: link,
            parentFrame: .init(position: SIMD3(1, 0, 1)),
            childFrame: .init(position: SIMD3(-0.3, 0, 0)))
        rev.dofs[0].axis = SIMD3(0, 1, 0)
        d.joints.append(rev)
        let compiled = try SceneCompiler.compile(d)
        var opts = compiled.options
        opts.contactRegularization = 0
        let gpu = try SteelMetalSolver(
            model: compiled.model, options: opts, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)
        XCTAssertNotNil(gpu.rodTree)
        let revDof = compiled.model.dofCount - 1
        XCTAssertThrowsError(try gpu.updateJointDOFs([revDof], SteelJointDOFUpdate(friction: 0.5)))
        XCTAssertEqual(gpu.model.jointFriction[revDof], 0, "Failed live edit must not mutate model")
        XCTAssertThrowsError(try gpu.updateShapeMaterial(body: 0, restitution: 0.4))
        XCTAssertEqual(gpu.model.bodyRestitution[0], 0, "Failed restitution edit must not mutate model")

        // 2. Ball loop closure with nonzero closure damping or armature must be rejected from RodTree,
        //    while an undamped, zero-armature ball closure on the same cable scene remains eligible.
        func makeBallClosureScene(damping: Double, armature: Double) throws -> (SteelModel, SteelOptions) {
            var ballLoop = SceneDescription(name: "rod_ball_closure_damping")
            ballLoop.gravity = SIMD3(0, 0, -9.81)
            _ = ballLoop.addCable(
                name: "cable",
                points: [SIMD3(0, 0, 0.5), SIMD3(0.2, 0, 0.5), SIMD3(0.4, 0, 0.5)],
                pinStart: true, radius: 0.012, density: 1000,
                material: .init(stretchRigidity: 1e4, bendRigidity: 1.0, twistRigidity: 1.0)
            )
            let a = ballLoop.bodies.count
            ballLoop.bodies.append(.init(name: "a", mass: 1.0, inertia: [0.02, 0, 0, 0, 0.02, 0, 0, 0, 0.02]))
            ballLoop.joints.append(.init(
                name: "freeA", kind: .free, parent: nil, child: a,
                parentFrame: .init(position: SIMD3(1, 0, 1)), childFrame: .identity))
            var close = SceneDescription.Joint(
                name: "ballClose", kind: .ball, parent: nil, child: a,
                parentFrame: .init(position: SIMD3(1, 0, 1)), childFrame: .identity)
            for k in 0..<3 {
                close.dofs[k].passiveDamping = damping
                close.dofs[k].armature = armature
            }
            close.isLoopClosure = true
            ballLoop.joints.append(close)
            let ballCompiled = try SceneCompiler.compile(ballLoop)
            var ballOpts = ballCompiled.options
            ballOpts.contactRegularization = 0
            return (ballCompiled.model, ballOpts)
        }
        let (cleanModel, cleanOpts) = try makeBallClosureScene(damping: 0, armature: 0)
        XCTAssertTrue(
            SteelMetalRodTree.isEligible(
                model: cleanModel, options: cleanOpts, response: .propagation, observables: []),
            "Undamped zero-armature ball closure with a real cable joint should be RodTree-eligible")
        let (dampedModel, dampedOpts) = try makeBallClosureScene(damping: 0.2, armature: 0)
        XCTAssertFalse(
            SteelMetalRodTree.isEligible(
                model: dampedModel, options: dampedOpts, response: .propagation, observables: []),
            "RodTree must reject ball loop closures with nonzero closure damping")
        let (armModel, armOpts) = try makeBallClosureScene(damping: 0, armature: 0.05)
        XCTAssertFalse(
            SteelMetalRodTree.isEligible(
                model: armModel, options: armOpts, response: .propagation, observables: []),
            "RodTree must reject ball loop closures with nonzero closure armature")
    }

    func testCableSleepsAtRestAndWakesOnTorque() throws {
        var desc = SceneDescription(name: "cable_sleep_test")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.shapes.append(.ground(friction: 0.8))
        desc.solver.articulatedContactResponse = .propagation
        let pts = (0...3).map { i in SIMD3<Double>(Double(i) * 0.12, 0, 0.016) }
        _ = desc.addCable(
            name: "resting_cable", points: pts, pinStart: false, radius: 0.015, density: 1200,
            material: .init(
                stretchRigidity: 1e4, bendRigidity: 1.0, twistRigidity: 1.0,
                stretchDamping: 2.0, bendDamping: 0.5, twistDamping: 0.5
            ),
            friction: 0.8
        )
        let compiled = try SceneCompiler.compile(desc)
        var opts = compiled.options
        opts.contactRegularization = 0
        opts.sleepEnabled = true
        opts.sleepQuietTime = nil
        opts.sleepSteps = 10
        opts.sleepLinearSpeed = 0.05
        opts.sleepAngularSpeed = 0.25
        let gpu = try SteelMetalSolver(
            model: compiled.model, options: opts, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)
        XCTAssertNotNil(gpu.rodTree, "Expected RodTree fast path for sleeping cable")
        XCTAssertEqual(compiled.model.sleepNodes[0].x, 1, "Cable articulation must be sleep-eligible")

        gpu.upload(compiled.initialState, resetSolverHistory: true)
        try gpu.run(steps: 120, dt: 1.0 / 240.0)

        let asleepPtr = gpu.bArtAsleep.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual(asleepPtr[0], 1, "Settled cable on ground should enter sleep")
        let unitCount = gpu.bRowCount.contents().assumingMemoryBound(to: Int32.self)[0]
        XCTAssertEqual(unitCount, 0, "Sleeping cable should skip contact constraints in RodTree")

        var frozenBefore = compiled.initialState
        gpu.download(into: &frozenBefore)
        try gpu.run(steps: 10, dt: 1.0 / 240.0)
        var frozenAfter = compiled.initialState
        gpu.download(into: &frozenAfter)
        XCTAssertEqual(frozenBefore.q, frozenAfter.q, "Sleeping cable pose must stay bit-for-bit frozen")

        // Apply an external torque to wake the sleeping cable.
        var wakeState = frozenAfter
        wakeState.appliedTau[0] = 5.0
        gpu.upload(wakeState)
        try gpu.run(steps: 5, dt: 1.0 / 240.0)
        XCTAssertEqual(asleepPtr[0], 0, "External torque must wake sleeping cable")
        var woke = compiled.initialState
        gpu.download(into: &woke)
        XCTAssertGreaterThan(abs(woke.q[0] - frozenAfter.q[0]), 1e-4, "Woken cable should respond to torque")
    }

    func testColoredSolverCableParity() throws {
        for inextensible in [false, true] {
            var desc = SceneDescription(name: "colored_cable_\(inextensible ? "inext" : "ext")")
            desc.gravity = SIMD3(0, 0, -9.81)
            desc.shapes.append(.ground(friction: 0.6))
            _ = desc.addCable(
                name: "cable",
                points: [SIMD3(0, 0, 0.35), SIMD3(0.15, 0, 0.35), SIMD3(0.30, 0, 0.35), SIMD3(0.45, 0, 0.35)],
                inextensible: inextensible,
                pinStart: true,
                radius: 0.012,
                density: 1000,
                material: .init(
                    stretchRigidity: 1e4,
                    bendRigidity: 1.5,
                    twistRigidity: 1.5,
                    stretchDamping: 0.2,
                    bendDamping: 0.05,
                    twistDamping: 0.05,
                    dahlEpsMax: inextensible ? 0 : 0.15,
                    dahlTau: inextensible ? 0 : 0.05
                )
            )
            let compiled = try SceneCompiler.compile(desc)
            var opts = compiled.options
            opts.contactRegularization = 0
            opts.iterations = 12
            let dt: Float = 1.0 / 240.0
            let cpu = SteelCPUSolver(
                model: compiled.model, options: opts, capacity: compiled.capacity,
                articulatedContactResponse: .propagation)
            var sCpu = compiled.initialState
            for _ in 0..<25 {
                cpu.step(&sCpu, dt: dt)
            }

            let coloredInput = try ColoredSceneInput(
                name: desc.name, model: compiled.model, state: compiled.initialState,
                options: opts, frameDuration: Double(dt), substeps: 1)
            let packed = try ColoredScenePacker.pack(coloredInput)
            let colored = try ColoredSolver(scene: packed, device: MTLCreateSystemDefaultDevice()!, keepsGPUWarm: false)
            for _ in 0..<25 {
                let cmd = try colored.step()
                cmd.waitUntilCompleted()
                XCTAssertNil(cmd.error)
            }
            var sColored = compiled.initialState
            colored.readJointState(coordinates: &sColored.q, rates: &sColored.qd)
            let gpuStates = cpu.worldBodyStates(sColored)
            let cpuStates = cpu.worldBodyStates(sCpu)
            XCTAssertEqual(gpuStates.count, cpuStates.count)
            for b in 0..<gpuStates.count {
                let pGpu = gpuStates[b].pose.position
                let pCpu = cpuStates[b].pose.position
                XCTAssertEqual(pGpu.x, pCpu.x, accuracy: 3e-3, "inext=\(inextensible) body \(b) x mismatch")
                XCTAssertEqual(pGpu.y, pCpu.y, accuracy: 3e-3, "inext=\(inextensible) body \(b) y mismatch")
                XCTAssertEqual(pGpu.z, pCpu.z, accuracy: 3e-3, "inext=\(inextensible) body \(b) z mismatch")
            }
        }
    }

    func testColoredDahlNegativeRateAndReversalParity() throws {
        var desc = SceneDescription(name: "colored_dahl_reversal")
        desc.gravity = SIMD3(0, 0, -9.81)
        _ = desc.addCable(
            name: "cable",
            points: [SIMD3(0, 0, 0.5), SIMD3(0.15, 0, 0.5), SIMD3(0.30, 0, 0.5)],
            inextensible: true,
            pinStart: true,
            radius: 0.012,
            density: 1000,
            material: .init(
                stretchRigidity: 1e4,
                bendRigidity: 4.0,
                twistRigidity: 2.0,
                bendDamping: 0.05,
                twistDamping: 0.05,
                dahlEpsMax: 0.2,
                dahlTau: 0.04
            )
        )
        let compiled = try SceneCompiler.compile(desc)
        var opts = compiled.options
        opts.contactRegularization = 0
        opts.iterations = 12
        let dt: Float = 1.0 / 240.0
        let cpu = SteelCPUSolver(
            model: compiled.model, options: opts, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)

        // Start with negative bending angular rate so Dahl loads negatively, then reverses under gravity.
        var initial = compiled.initialState
        for d in 0..<initial.qd.count {
            initial.qd[d] = (d % 3 == 1) ? -4.0 : 0.0
        }
        var sCpu = initial
        for _ in 0..<40 {
            cpu.step(&sCpu, dt: dt)
        }

        let coloredInput = try ColoredSceneInput(
            name: desc.name, model: compiled.model, state: initial,
            options: opts, frameDuration: Double(dt), substeps: 1)
        let packed = try ColoredScenePacker.pack(coloredInput)
        let colored = try ColoredSolver(scene: packed, device: MTLCreateSystemDefaultDevice()!, keepsGPUWarm: false)
        for _ in 0..<40 {
            let cmd = try colored.step()
            cmd.waitUntilCompleted()
            XCTAssertNil(cmd.error)
        }
        var sColored = initial
        colored.readJointState(coordinates: &sColored.q, rates: &sColored.qd)
        for d in 0..<sCpu.qd.count {
            XCTAssertEqual(sColored.qd[d], sCpu.qd[d], accuracy: 5e-2, "Dahl reversal qd[\(d)] mismatch")
        }
        let gpuStates = cpu.worldBodyStates(sColored)
        let cpuStates = cpu.worldBodyStates(sCpu)
        for b in 0..<gpuStates.count {
            XCTAssertEqual(simd_length(gpuStates[b].pose.position - cpuStates[b].pose.position), 0, accuracy: 2e-3)
        }
    }

    func testColoredHistoryResetClearsDahlState() throws {
        var desc = SceneDescription(name: "colored_dahl_reset")
        desc.gravity = SIMD3(0, 0, -9.81)
        _ = desc.addCable(
            name: "cable",
            points: [SIMD3(0, 0, 0.5), SIMD3(0.15, 0, 0.5), SIMD3(0.30, 0, 0.5)],
            inextensible: true,
            pinStart: true,
            radius: 0.012,
            density: 1000,
            material: .init(
                stretchRigidity: 1e4,
                bendRigidity: 2.0,
                twistRigidity: 2.0,
                bendDamping: 0.02,
                twistDamping: 0.02,
                dahlEpsMax: 0.25,
                dahlTau: 0.04
            )
        )
        let compiled = try SceneCompiler.compile(desc)
        var opts = compiled.options
        opts.contactRegularization = 0
        opts.iterations = 8
        let dt: Float = 1.0 / 240.0
        let input = try ColoredSceneInput(
            name: desc.name, model: compiled.model, state: compiled.initialState,
            options: opts, frameDuration: Double(dt), substeps: 1)
        let packed = try ColoredScenePacker.pack(input)
        let device = MTLCreateSystemDefaultDevice()!

        let fresh = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        for _ in 0..<20 {
            let cmd = try fresh.step()
            cmd.waitUntilCompleted()
            XCTAssertNil(cmd.error)
        }
        var qFresh = compiled.initialState.q, qdFresh = compiled.initialState.qd
        fresh.readJointState(coordinates: &qFresh, rates: &qdFresh)

        // Step 30 times to build Dahl hysteresis, then resetState(from:worldMask:) + resetHistory().
        let resettable = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)
        for _ in 0..<30 {
            let cmd = try resettable.step()
            cmd.waitUntilCompleted()
            XCTAssertNil(cmd.error)
        }
        try resettable.resetState(from: packed, worldMask: [true])
        try resettable.resetHistory()
        for _ in 0..<20 {
            let cmd = try resettable.step()
            cmd.waitUntilCompleted()
            XCTAssertNil(cmd.error)
        }
        var qReset = compiled.initialState.q, qdReset = compiled.initialState.qd
        resettable.readJointState(coordinates: &qReset, rates: &qdReset)

        for i in 0..<qFresh.count {
            XCTAssertEqual(qReset[i], qFresh[i], accuracy: 1e-5, "colored resetState/resetHistory must clear Dahl state (q[\(i)])")
        }
        for i in 0..<qdFresh.count {
            XCTAssertEqual(qdReset[i], qdFresh[i], accuracy: 1e-4, "colored resetState/resetHistory must clear Dahl state (qd[\(i)])")
        }
    }

    func testColoredExtensibleCableOffsetCOMRateParity() throws {
        // 6-DOF extensible cable with offset child joint frame (COM != child joint origin) and
        // nonzero initial bending angular rate: verifies COM <-> joint-origin rate conversion on
        // both import and readJointState.
        var desc = SceneDescription(name: "colored_ext_cable_com_rate")
        desc.gravity = .zero
        _ = desc.addCable(
            name: "cable",
            points: [SIMD3(0, 0, 0.5), SIMD3(0.2, 0, 0.5), SIMD3(0.4, 0, 0.5)],
            inextensible: false,
            pinStart: true,
            radius: 0.012,
            density: 1000,
            material: .init(
                stretchRigidity: 1e4,
                bendRigidity: 1.5,
                twistRigidity: 1.5,
                stretchDamping: 0.1,
                bendDamping: 0.05,
                twistDamping: 0.05
            )
        )
        let compiled = try SceneCompiler.compile(desc)
        var opts = compiled.options
        opts.contactRegularization = 0
        opts.iterations = 8
        let dt: Float = 1.0 / 240.0
        let cpu = SteelCPUSolver(
            model: compiled.model, options: opts, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)

        // Set nonzero bending angular velocity on the extensible 6-DOF cable joint (dofs 3..5).
        var initial = compiled.initialState
        // First joint is fixed (0 dofs); second joint is 6-DOF extensible cable (dofs 0..5).
        initial.qd[4] = 3.0 // bend about Y (perpendicular to segment axis X -> lever != 0)
        initial.qd[0] = 0.2

        var sCpu = initial
        for _ in 0..<10 {
            cpu.step(&sCpu, dt: dt)
        }

        let input = try ColoredSceneInput(
            name: desc.name, model: compiled.model, state: initial,
            options: opts, frameDuration: Double(dt), substeps: 1)
        let packed = try ColoredScenePacker.pack(input)
        let colored = try ColoredSolver(scene: packed, device: MTLCreateSystemDefaultDevice()!, keepsGPUWarm: false)
        for _ in 0..<10 {
            let cmd = try colored.step()
            cmd.waitUntilCompleted()
            XCTAssertNil(cmd.error)
        }
        var sColored = initial
        colored.readJointState(coordinates: &sColored.q, rates: &sColored.qd)
        for i in 0..<sCpu.qd.count {
            XCTAssertEqual(sColored.qd[i], sCpu.qd[i], accuracy: 5e-3, "extensible cable rate qd[\(i)] mismatch")
        }
        let cpuBodies = cpu.worldBodyStates(sCpu)
        let coloredBodies = cpu.worldBodyStates(sColored)
        for b in 0..<cpuBodies.count {
            XCTAssertEqual(
                simd_length(coloredBodies[b].linearVelocity - cpuBodies[b].linearVelocity), 0, accuracy: 5e-3,
                "extensible cable body \(b) linearVelocity mismatch")
            XCTAssertEqual(
                simd_length(coloredBodies[b].angularVelocity - cpuBodies[b].angularVelocity), 0, accuracy: 5e-3,
                "extensible cable body \(b) angularVelocity mismatch")
        }
    }

    func testRodTreeAngularFrictionEligibilityAndLiveOverrides() throws {
        // 1. Cable + independent free sphere in an otherwise RodTree-eligible propagation world,
        //    with rolling friction set ONLY on the ground (bodyAngularFriction stays zero).
        //    RodTree must not be selected; fallback must preserve rolling resistance and match CPU.
        var desc = SceneDescription(name: "cable_plus_rolling_sphere")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.shapes.append(.ground(friction: 0.8))
        desc.solver.articulatedContactResponse = .propagation
        _ = desc.addCable(
            name: "cable",
            points: [SIMD3(0, 1.0, 0.5), SIMD3(0.2, 1.0, 0.5), SIMD3(0.4, 1.0, 0.5)],
            pinStart: true, radius: 0.012, density: 1000,
            material: .init(stretchRigidity: 1e4, bendRigidity: 1.0, twistRigidity: 1.0)
        )
        let radius = 0.1
        let mass = 1.0
        let inertia = 0.4 * mass * radius * radius
        let sphereBody = desc.bodies.count
        desc.bodies.append(.init(name: "sphere", mass: mass, inertia: [inertia, 0, 0, 0, inertia, 0, 0, 0, inertia]))
        desc.joints.append(.init(
            name: "sphere_free", kind: .free, parent: nil, child: sphereBody,
            parentFrame: .init(position: SIMD3(0, 0, radius)), childFrame: .identity))
        var sphereShape = SceneDescription.Shape(
            name: "sphere_geom", body: sphereBody, geometry: .sphere(radius: radius))
        sphereShape.material.friction = 0.8
        sphereShape.material.restitution = 0
        desc.shapes.append(sphereShape)

        let compiled = try SceneCompiler.compile(desc)
        var opts = compiled.options
        opts.contactRegularization = 0
        opts.angularDamping = 0
        opts.iterations = 10
        let dt: Float = 1.0 / 240.0

        // Baseline without any angular friction uses RodTree.
        let cleanGpu = try SteelMetalSolver(
            model: compiled.model, options: opts, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)
        XCTAssertNotNil(cleanGpu.rodTree, "Cable + free sphere without angular friction should use RodTree")

        // Ground-only rolling friction (bodyAngularFriction all zero) must fall back from RodTree
        // and decelerate the rolling sphere identically to CPU.
        var groundRollModel = compiled.model
        XCTAssertTrue(groundRollModel.bodyAngularFriction.allSatisfy { $0 == .zero })
        groundRollModel.groundAngularFriction = SIMD2<Float>(0, 0.25)

        let gpuRoll = try SteelMetalSolver(
            model: groundRollModel, options: opts, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)
        XCTAssertNil(gpuRoll.rodTree, "Ground-only rolling friction must disqualify RodTree")
        let cpuRoll = SteelCPUSolver(
            model: groundRollModel, options: opts, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)

        // Start sphere rolling along +X without slip (vx = omega_y * R).
        let sphereDofStart = Int(groundRollModel.jointQdStart[sphereBody])
        var initial = compiled.initialState
        initial.qd[sphereDofStart + 0] = 1.0
        initial.qd[sphereDofStart + 4] = 1.0 / Float(radius)

        var sClean = initial
        cleanGpu.upload(sClean, resetSolverHistory: true)
        try cleanGpu.run(steps: 40, dt: dt)
        cleanGpu.download(into: &sClean)

        var sGpuRoll = initial
        gpuRoll.upload(sGpuRoll, resetSolverHistory: true)
        try gpuRoll.run(steps: 40, dt: dt)
        gpuRoll.download(into: &sGpuRoll)

        var sCpuRoll = initial
        for _ in 0..<40 {
            try cpuRoll.stepChecked(&sCpuRoll, dt: dt)
        }

        XCTAssertLessThan(
            sGpuRoll.qd[sphereDofStart + 0], sClean.qd[sphereDofStart + 0] - 0.1,
            "Ground-only rolling friction must visibly slow the free sphere on the fallback path")
        XCTAssertEqual(
            sGpuRoll.qd[sphereDofStart + 0], sCpuRoll.qd[sphereDofStart + 0], accuracy: 5e-3,
            "Ground-only rolling friction fallback must match CPU")
        XCTAssertEqual(
            sGpuRoll.qd[sphereDofStart + 4], sCpuRoll.qd[sphereDofStart + 4], accuracy: 5e-2,
            "Ground-only rolling angular velocity must match CPU")

        // Static-shape angular friction must also disqualify RodTree.
        var staticRollModel = compiled.model
        staticRollModel.staticAngularFriction = [SIMD2<Float>(0, 0.2)]
        XCTAssertFalse(
            SteelMetalRodTree.isEligible(
                model: staticRollModel, options: opts, response: .propagation, observables: []))
    }

    func testRodTreeContactRegularizationParity() throws {
        // Two crossing cables dropping onto ground and each other: exercises both single-body
        // (ground) and two-body (cable-cable) contacts, both loaded (phi <= 0) and speculative (phi > 0),
        // with contactRegularization = 0.06 matching CPU propagation solver.
        var desc = SceneDescription(name: "rod_contact_reg_parity")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.shapes.append(.ground(friction: 0.7))
        desc.solver.articulatedContactResponse = .propagation
        let mat = SceneDescription.CableMaterial(
            stretchRigidity: 2e4, bendRigidity: 2.0, twistRigidity: 2.0,
            stretchDamping: 0.5, bendDamping: 0.08, twistDamping: 0.08
        )
        let ptsA = (0...4).map { i in SIMD3<Double>((Double(i) - 2.0) * 0.08, 0.0, 0.014) }
        let ptsB = (0...4).map { i in SIMD3<Double>(0.0, (Double(i) - 2.0) * 0.08, 0.048) }
        _ = desc.addCable(name: "bottom", points: ptsA, pinStart: false, radius: 0.015, density: 1200, material: mat, friction: 0.7)
        _ = desc.addCable(name: "top", points: ptsB, pinStart: false, radius: 0.015, density: 1200, material: mat, friction: 0.7)

        let compiled = try SceneCompiler.compile(desc)
        var opts = compiled.options
        opts.iterations = 12
        opts.contactRegularization = 0.06
        opts.contactWarmStart = false
        let dt: Float = 1.0 / 240.0

        let gpu = try SteelMetalSolver(
            model: compiled.model, options: opts, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)
        XCTAssertNotNil(gpu.rodTree, "RodTree must accept contactRegularization = 0.06")
        let cpu = SteelCPUSolver(
            model: compiled.model, options: opts, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)

        var sGpu = compiled.initialState
        var sCpu = compiled.initialState
        gpu.upload(sGpu, resetSolverHistory: true)
        try gpu.run(steps: 40, dt: dt)
        gpu.download(into: &sGpu)
        for _ in 0..<40 {
            try cpu.stepChecked(&sCpu, dt: dt)
        }

        XCTAssertTrue(sGpu.q.allSatisfy(\.isFinite) && sGpu.qd.allSatisfy(\.isFinite))
        let gpuBodies = cpu.worldBodyStates(sGpu)
        let cpuBodies = cpu.worldBodyStates(sCpu)
        for b in 0..<gpuBodies.count {
            let dp = simd_length(gpuBodies[b].pose.position - cpuBodies[b].pose.position)
            XCTAssertLessThan(dp, 3e-3, "body \(b) position mismatch under contactRegularization=0.06: \(dp)")
        }

        // Verify contactRegularization actually softens resting contact compared to reg=0.
        var hardOpts = opts
        hardOpts.contactRegularization = 0
        let gpuHard = try SteelMetalSolver(
            model: compiled.model, options: hardOpts, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)
        var sHard = compiled.initialState
        gpuHard.upload(sHard, resetSolverHistory: true)
        try gpuHard.run(steps: 40, dt: dt)
        gpuHard.download(into: &sHard)
        let maxDiff = zip(sGpu.q, sHard.q).map { abs($0 - $1) }.max() ?? 0
        XCTAssertGreaterThan(maxDiff, 1e-5, "contactRegularization=0.06 should differ measurably from reg=0")
    }

    func testRodTreeSleepWakeOnImpactAndWrench() throws {
        // Bottom cable settles and enters sleep on ground; a second free cable drops onto it
        // from above and must wake the sleeping cable cleanly without losing the impact impulse.
        var desc = SceneDescription(name: "rod_sleep_impact_wake")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.shapes.append(.ground(friction: 0.8))
        desc.solver.articulatedContactResponse = .propagation
        let mat = SceneDescription.CableMaterial(
            stretchRigidity: 1e4, bendRigidity: 2.0, twistRigidity: 2.0,
            stretchDamping: 2.0, bendDamping: 0.5, twistDamping: 0.5
        )
        let ptsBot = (0...3).map { i in SIMD3<Double>((Double(i) - 1.5) * 0.1, 0.0, 0.0155) }
        let ptsTop = (0...3).map { i in SIMD3<Double>(0.0, (Double(i) - 1.5) * 0.1, 0.55) }
        _ = desc.addCable(name: "bot", points: ptsBot, pinStart: false, radius: 0.015, density: 1200, material: mat, friction: 0.8)
        _ = desc.addCable(name: "top", points: ptsTop, pinStart: false, radius: 0.015, density: 1200, material: mat, friction: 0.8)

        let compiled = try SceneCompiler.compile(desc)
        var opts = compiled.options
        opts.contactRegularization = 0.06
        opts.sleepEnabled = true
        opts.sleepQuietTime = nil
        opts.sleepSteps = 8
        opts.sleepLinearSpeed = 0.05
        opts.sleepAngularSpeed = 0.25
        let dt: Float = 1.0 / 240.0

        let gpu = try SteelMetalSolver(
            model: compiled.model, options: opts, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)
        XCTAssertNotNil(gpu.rodTree)
        gpu.upload(compiled.initialState, resetSolverHistory: true)
        let asleepPtr = gpu.bArtAsleep.contents().assumingMemoryBound(to: UInt32.self)

        // Step while top cable is still falling: bottom cable should enter sleep while top stays awake.
        try gpu.run(steps: 40, dt: dt)
        XCTAssertEqual(asleepPtr[0], 1, "Bottom cable should enter sleep before top cable hits")
        XCTAssertEqual(asleepPtr[1], 0, "Falling top cable must remain awake")

        // Continue stepping until impact: top cable hits bottom cable and wakes it.
        var wokeByImpact = false
        for _ in 0..<80 {
            try gpu.run(steps: 2, dt: dt)
            if asleepPtr[0] == 0 {
                wokeByImpact = true
                break
            }
        }
        XCTAssertTrue(wokeByImpact, "Falling cable impact must wake sleeping bottom cable cleanly")
        var afterImpact = compiled.initialState
        gpu.download(into: &afterImpact)
        XCTAssertTrue(afterImpact.q.allSatisfy(\.isFinite) && afterImpact.qd.allSatisfy(\.isFinite))
    }

    func testRodTreeMultiTileCollectContactsAlternatingTilesParity() throws {
        // Build 16 independent 2-segment cables (32 capsule bodies -> 32 ground + 480 body-body =
        // 512 candidate pairs across 4 tiles of 128 pairs):
        //   Tile 0 [0..<128]:   ground + body-body contacts (cables 0 & 1 crossing on ground)
        //   Tile 1 [128..<256]: completely empty (zero contacts -> exercises empty-tile `continue`)
        //   Tile 2 [256..<384]: contacts in all 4 SIMD groups (pairs (8,18)/(9,19), (10,20), (12,22), (13,23)/(14,24))
        //   Tile 3 [384..<512]: contacts in pair (16,26)
        // Verifies exact contact count, exact ascending (pair, slot) compaction order in RodTree.bUnits,
        // and multi-step CPU/Metal parity (both cold and warm-started) across repeated steps.
        let radius = 0.015
        let segLen = 0.16
        let mat = SceneDescription.CableMaterial(
            stretchRigidity: 2e4, bendRigidity: 2.0, twistRigidity: 2.0,
            stretchDamping: 0.5, bendDamping: 0.08, twistDamping: 0.08
        )

        var desc = SceneDescription(name: "rod_multi_tile_collect_regression")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.shapes.append(.ground(friction: 0.7))
        desc.solver.articulatedContactResponse = .propagation

        func addHorizontalCable(_ name: String, center: SIMD3<Double>, alongY: Bool) {
            let half = segLen
            let pts: [SIMD3<Double>] = alongY
                ? [center + SIMD3(0, -half, 0), center, center + SIMD3(0, half, 0)]
                : [center + SIMD3(-half, 0, 0), center, center + SIMD3(half, 0, 0)]
            _ = desc.addCable(
                name: name, points: pts, pinStart: false,
                radius: radius, density: 1200, material: mat, friction: 0.7)
        }

        // Cables 0, 1 (bodies 0..3): touching ground and crossing each other -> Tile 0 contacts.
        addHorizontalCable("c0", center: SIMD3(0.0, 0.0, 0.014), alongY: false)
        addHorizontalCable("c1", center: SIMD3(0.0, 0.0, 0.042), alongY: true)

        // Cables 2, 3 (bodies 4..7): isolated far away -> keep Tile 1 completely empty.
        addHorizontalCable("c2", center: SIMD3(10.0, 0.0, 2.0), alongY: false)
        addHorizontalCable("c3", center: SIMD3(12.0, 0.0, 2.0), alongY: false)

        // Cables 4..8 (bodies 8..17): bottom members of mid-air crossing clusters at x = 20, 22, 24, 26, 28.
        addHorizontalCable("c4", center: SIMD3(20.0, 0.0, 2.0), alongY: false)
        addHorizontalCable("c5", center: SIMD3(22.0, 0.0, 2.0), alongY: false)
        addHorizontalCable("c6", center: SIMD3(24.0, 0.0, 2.0), alongY: false)
        addHorizontalCable("c7", center: SIMD3(26.0, 0.0, 2.0), alongY: false)
        addHorizontalCable("c8", center: SIMD3(28.0, 0.0, 2.0), alongY: false)

        // Cables 9..13 (bodies 18..27): top crossing partners for cables 4..8 (offset by 1.9*radius in Z
        // so both segments engage immediately in Tile 2 SIMD groups 0, 1, 2, 3 and Tile 3).
        let dz = 1.9 * radius
        addHorizontalCable("c9", center: SIMD3(20.0, 0.0, 2.0 + dz), alongY: true)
        addHorizontalCable("c10", center: SIMD3(22.0, 0.0, 2.0 + dz), alongY: true)
        addHorizontalCable("c11", center: SIMD3(24.0, 0.0, 2.0 + dz), alongY: true)
        addHorizontalCable("c12", center: SIMD3(26.0, 0.0, 2.0 + dz), alongY: true)
        addHorizontalCable("c13", center: SIMD3(28.0, 0.0, 2.0 + dz), alongY: true)

        // Cables 14, 15 (bodies 28..31): isolated far away.
        addHorizontalCable("c14", center: SIMD3(32.0, 0.0, 2.0), alongY: false)
        addHorizontalCable("c15", center: SIMD3(34.0, 0.0, 2.0), alongY: false)

        let compiled = try SceneCompiler.compile(desc, options: SceneCompileOptions(contacts: .builtIn))
        let dt: Float = 1.0 / 240.0

        func readBufferBytes(_ buf: MTLBuffer, length: Int, device: MTLDevice, queue: MTLCommandQueue) throws -> Data {
            let staging = try XCTUnwrap(device.makeBuffer(length: length, options: .storageModeShared))
            let cmd = try XCTUnwrap(queue.makeCommandBuffer())
            let blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
            blit.copy(from: buf, sourceOffset: 0, to: staging, destinationOffset: 0, size: length)
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            XCTAssertNil(cmd.error)
            return Data(bytes: staging.contents(), count: length)
        }

        for warmStart in [false, true] {
            var opts = compiled.options
            opts.iterations = 12
            opts.contactWarmStart = warmStart
            opts.contactRegularization = 0.0

            let cap = SteelCapacity(maxRowsPerWorld: 512, maxContactPairsPerWorld: 512)
            let gpu = try SteelMetalSolver(
                model: compiled.model, options: opts, capacity: cap,
                articulatedContactResponse: .propagation)
            let rodTree = try XCTUnwrap(gpu.rodTree, "Expected RodTree fast path for multi-tile cable scene")
            XCTAssertGreaterThan(gpu.pairCount, 300, "Must exercise >= 3 tiles of 128 pairs")

            let cpu = SteelCPUSolver(
                model: compiled.model, options: opts, capacity: cap,
                articulatedContactResponse: .propagation)

            var sGpu = compiled.initialState
            var sCpu = compiled.initialState
            gpu.upload(sGpu, resetSolverHistory: true)

            let pairBodyAPtr = gpu.bModel["pairBodyA"]!.contents().assumingMemoryBound(to: Int32.self)
            let pairBodyBPtr = gpu.bModel["pairBodyB"]!.contents().assumingMemoryBound(to: Int32.self)
            let pairCount = gpu.pairCount
            let slotsPerPair = 8
            let stagedBytesPerPair = 64 * slotsPerPair

            // Check exact per-step contact compaction order across 12 steps (stresses alternating tiles + warm-start).
            for step in 0..<12 {
                try gpu.run(steps: 1, dt: dt)
                try cpu.stepChecked(&sCpu, dt: dt)

                let stagedData = try readBufferBytes(
                    gpu.bStaged, length: pairCount * stagedBytesPerPair,
                    device: gpu.device, queue: gpu.queue)
                var expected: [(bodyA: Int32, bodyB: Int32, pairSlot: Int32)] = []
                var tileCounts = [Int](repeating: 0, count: (pairCount + 127) / 128)
                var tile2SimdCounts = [Int](repeating: 0, count: 4)

                stagedData.withUnsafeBytes { raw in
                    let floats = raw.bindMemory(to: Float.self)
                    for pair in 0..<pairCount {
                        let bA = pairBodyAPtr[pair]
                        let bB = pairBodyBPtr[pair]
                        let tile = pair / 128
                        let simdGroup = (pair % 128) / 32
                        for s in 0..<slotsPerPair {
                            // StagedContact: pointA(4), pointB(4), normal(4 -> .w at +11), material(4)
                            let normalW = floats[(pair * slotsPerPair + s) * 16 + 11]
                            if normalW != 0 {
                                expected.append((bA, bB, Int32(pair * slotsPerPair + s)))
                                tileCounts[tile] += 1
                                if tile == 2 {
                                    tile2SimdCounts[simdGroup] += 1
                                }
                            }
                        }
                    }
                }

                if step == 0 {
                    XCTAssertGreaterThan(tileCounts[0], 0, "Tile 0 must have contacts")
                    XCTAssertEqual(tileCounts[1], 0, "Tile 1 must be empty to exercise empty-tile continue")
                    XCTAssertGreaterThan(tileCounts[2], 0, "Tile 2 must have contacts")
                    XCTAssertGreaterThan(tileCounts[3], 0, "Tile 3 must have contacts")
                    let populatedTile2Simds = tile2SimdCounts.filter { $0 > 0 }.count
                    XCTAssertGreaterThanOrEqual(
                        populatedTile2Simds, 3,
                        "Tile 2 must span multiple SIMD groups, got \(tile2SimdCounts)")
                }

                let rcPtr = gpu.bRowCount.contents().assumingMemoryBound(to: Int32.self)
                let emitted = Int(rcPtr[0])
                let demanded = Int(rcPtr[1])
                XCTAssertEqual(emitted, expected.count, "warm=\(warmStart) step=\(step): emitted contact count mismatch")
                XCTAssertEqual(demanded, expected.count, "warm=\(warmStart) step=\(step): demanded contact count mismatch")

                let unitStride = 112 // 7 * float4
                let unitsData = try readBufferBytes(
                    rodTree.bUnits, length: max(emitted, 1) * unitStride,
                    device: gpu.device, queue: gpu.queue)
                unitsData.withUnsafeBytes { raw in
                    for idx in 0..<emitted {
                        let bodies = raw.load(fromByteOffset: idx * unitStride, as: SIMD4<Int32>.self)
                        XCTAssertEqual(
                            bodies.x, expected[idx].bodyA,
                            "warm=\(warmStart) step=\(step) unit \(idx): bodyA order mismatch")
                        XCTAssertEqual(
                            bodies.y, expected[idx].bodyB,
                            "warm=\(warmStart) step=\(step) unit \(idx): bodyB order mismatch")
                        XCTAssertEqual(
                            bodies.z, expected[idx].pairSlot,
                            "warm=\(warmStart) step=\(step) unit \(idx): pairSlot order mismatch")
                    }
                }
            }

            gpu.download(into: &sGpu)
            XCTAssertTrue(sGpu.q.allSatisfy(\.isFinite) && sGpu.qd.allSatisfy(\.isFinite))
            if !warmStart {
                let gpuBodies = cpu.worldBodyStates(sGpu)
                let cpuBodies = cpu.worldBodyStates(sCpu)
                for b in 0..<gpuBodies.count {
                    let dp = simd_length(gpuBodies[b].pose.position - cpuBodies[b].pose.position)
                    XCTAssertLessThan(dp, 3e-3, "body \(b) position parity mismatch: \(dp)")
                }
            }
        }
    }

    func testPropagationIntervalBehaviorAndParity() throws {
        let dt: Float = 1.0 / 240.0

        // Part A: RodTree path — multi-link cable dropping onto ground with propagationInterval = 1 vs 5.
        do {
            var desc = SceneDescription(name: "rod_prop_interval")
            desc.gravity = SIMD3(0, 0, -9.81)
            desc.shapes.append(.ground(friction: 0.7))
            desc.solver.articulatedContactResponse = .propagation
            let mat = SceneDescription.CableMaterial(
                stretchRigidity: 2e4, bendRigidity: 2.0, twistRigidity: 2.0,
                stretchDamping: 0.5, bendDamping: 0.08, twistDamping: 0.08
            )
            // Tilted cable so segments impact sequentially and share ancestor joints heavily.
            let pts = (0...5).map { i in SIMD3<Double>(Double(i) * 0.08, 0.0, 0.014 + Double(i) * 0.002) }
            _ = desc.addCable(name: "rod", points: pts, pinStart: false, radius: 0.015, density: 1200, material: mat, friction: 0.7)

            let compiled = try SceneCompiler.compile(desc, options: SceneCompileOptions(contacts: .builtIn))
            var opts1 = compiled.options
            opts1.iterations = 6
            opts1.propagationInterval = 1
            var opts5 = opts1
            opts5.propagationInterval = 5

            let gpu1 = try SteelMetalSolver(
                model: compiled.model, options: opts1, capacity: compiled.capacity,
                articulatedContactResponse: .propagation)
            let gpu5 = try SteelMetalSolver(
                model: compiled.model, options: opts5, capacity: compiled.capacity,
                articulatedContactResponse: .propagation)
            XCTAssertNotNil(gpu1.rodTree)
            XCTAssertNotNil(gpu5.rodTree)
            let cpu5 = SteelCPUSolver(
                model: compiled.model, options: opts5, capacity: compiled.capacity,
                articulatedContactResponse: .propagation)

            var sGpu1 = compiled.initialState
            var sGpu5 = compiled.initialState
            var sCpu5 = compiled.initialState
            gpu1.upload(sGpu1, resetSolverHistory: true)
            gpu5.upload(sGpu5, resetSolverHistory: true)
            try gpu1.run(steps: 20, dt: dt)
            try gpu5.run(steps: 20, dt: dt)
            gpu1.download(into: &sGpu1)
            gpu5.download(into: &sGpu5)
            for _ in 0..<20 { try cpu5.stepChecked(&sCpu5, dt: dt) }

            XCTAssertTrue(sGpu5.q.allSatisfy(\.isFinite) && sGpu5.qd.allSatisfy(\.isFinite))
            let diff1vs5 = zip(sGpu1.qd, sGpu5.qd).map { abs($0 - $1) }.max() ?? 0
            XCTAssertGreaterThan(diff1vs5, 1e-4, "RodTree propagationInterval=5 must differ from interval=1")

            let gpuBodies = cpu5.worldBodyStates(sGpu5)
            let cpuBodies = cpu5.worldBodyStates(sCpu5)
            for b in 0..<gpuBodies.count {
                let dp = simd_length(gpuBodies[b].pose.position - cpuBodies[b].pose.position)
                XCTAssertLessThan(dp, 3e-3, "RodTree propagationInterval=5 CPU/Metal mismatch on body \(b): \(dp)")
            }

            // Validation: immediate response rejects propagationInterval > 1, and out-of-range values
            // (< 1 or > UInt32.max, e.g. 4294967296) are rejected cleanly without trapping.
            XCTAssertThrowsError(try SteelMetalSolver(
                model: compiled.model, options: opts5, capacity: compiled.capacity,
                articulatedContactResponse: .immediate))
            for invalid in [0, Int(UInt32.max) + 1] {
                var badOpts = opts1
                badOpts.propagationInterval = invalid
                XCTAssertThrowsError(try SteelMetalSolver(
                    model: compiled.model, options: badOpts, capacity: compiled.capacity,
                    articulatedContactResponse: .propagation), "expected rejection for propagationInterval=\(invalid)")
            }
            // Boundary UInt32.max executes cleanly without signed overflow in RodTree.metal.
            var maxOpts = opts1
            maxOpts.propagationInterval = Int(UInt32.max)
            let gpuMax = try SteelMetalSolver(
                model: compiled.model, options: maxOpts, capacity: compiled.capacity,
                articulatedContactResponse: .propagation)
            var sGpuMax = compiled.initialState
            gpuMax.upload(sGpuMax, resetSolverHistory: true)
            try gpuMax.run(steps: 5, dt: dt)
            gpuMax.download(into: &sGpuMax)
            XCTAssertTrue(sGpuMax.q.allSatisfy(\.isFinite), "RodTree propagationInterval=UInt32.max produced non-finite q")
        }

        // Part B: Non-RodTree Propagation.metal path — 4-link revolute chain hitting ground.
        do {
            let link = SteelBody(mass: 1.0, inertia: F3(repeating: 0.01), shape: .sphere(radius: 0.05), friction: 0.7)
            let j0 = SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: Transform(position: F3(0, 0, 0.048), rotation: Quat(real: 1, imag: .zero)))
            let j1 = SteelJoint(type: .revolute, parent: 0, child: 1, parentAnchor: Transform(position: F3(0.15, 0, 0), rotation: Quat(real: 1, imag: .zero)), childAnchor: .identity, axis: F3(0, 1, 0))
            let j2 = SteelJoint(type: .revolute, parent: 1, child: 2, parentAnchor: Transform(position: F3(0.15, 0, 0), rotation: Quat(real: 1, imag: .zero)), childAnchor: .identity, axis: F3(0, 1, 0))
            let j3 = SteelJoint(type: .revolute, parent: 2, child: 3, parentAnchor: Transform(position: F3(0.15, 0, 0), rotation: Quat(real: 1, imag: .zero)), childAnchor: .identity, axis: F3(0, 1, 0))
            let model = SteelModel(
                articulations: [SteelArticulation(bodies: [link, link, link, link], joints: [j0, j1, j2, j3])],
                worlds: 1, gravity: F3(0, 0, -9.81))

            var opts1 = SteelOptions()
            opts1.iterations = 6
            opts1.propagationInterval = 1
            var opts5 = opts1
            opts5.propagationInterval = 5
            let cap = SteelCapacity(maxRowsPerWorld: 128, maxContactPairsPerWorld: 32)

            let gpu1 = try SteelMetalSolver(model: model, options: opts1, capacity: cap, articulatedContactResponse: .propagation)
            let gpu5 = try SteelMetalSolver(model: model, options: opts5, capacity: cap, articulatedContactResponse: .propagation)
            XCTAssertNil(gpu1.rodTree)
            XCTAssertNil(gpu5.rodTree)
            let cpu5 = SteelCPUSolver(model: model, options: opts5, capacity: cap, articulatedContactResponse: .propagation)

            var sGpu1 = SteelState(model: model)
            var sGpu5 = SteelState(model: model)
            var sCpu5 = SteelState(model: model)
            // Initial slight bend so links strike ground with coupled impulses across shared joints.
            sGpu1.q[7] = -0.02; sGpu1.q[8] = 0.04; sGpu1.q[9] = -0.02
            sGpu5.q = sGpu1.q; sCpu5.q = sGpu1.q

            gpu1.upload(sGpu1, resetSolverHistory: true)
            gpu5.upload(sGpu5, resetSolverHistory: true)
            try gpu1.run(steps: 15, dt: dt)
            try gpu5.run(steps: 15, dt: dt)
            gpu1.download(into: &sGpu1)
            gpu5.download(into: &sGpu5)
            for _ in 0..<15 { try cpu5.stepChecked(&sCpu5, dt: dt) }

            // Non-RodTree articulations always propagate every sweep (matching Newton, which defers
            // propagation only on rod trees), so propagationInterval = 5 matches interval = 1 and CPU.
            let diff1vs5 = zip(sGpu1.qd, sGpu5.qd).map { abs($0 - $1) }.max() ?? 0
            XCTAssertLessThan(diff1vs5, 1e-6, "Non-RodTree Propagation.metal must propagate every sweep regardless of propagationInterval")

            for i in sCpu5.q.indices {
                XCTAssertEqual(sGpu5.q[i], sCpu5.q[i], accuracy: 5e-4, "Propagation.metal q[\(i)] parity mismatch")
            }
            for i in sCpu5.qd.indices {
                XCTAssertEqual(sGpu5.qd[i], sCpu5.qd[i], accuracy: 5e-3, "Propagation.metal qd[\(i)] parity mismatch")
            }
        }
    }

    /// Inside a RodTree model `propagationInterval` defers only the articulations that hold a cable: an arm
    /// beside the cable takes the same steps at any interval, on Metal and on the CPU.
    func testPropagationIntervalDefersOnlyRodsInMixedRodTreeModel() throws {
        var desc = SceneDescription(name: "rod_and_arm_prop_interval")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.shapes.append(.ground(friction: 0.7))
        desc.solver.articulatedContactResponse = .propagation
        let mat = SceneDescription.CableMaterial(
            stretchRigidity: 2e4, bendRigidity: 2.0, twistRigidity: 2.0,
            stretchDamping: 0.5, bendDamping: 0.08, twistDamping: 0.08)
        let pts = (0...5).map { i in SIMD3<Double>(Double(i) * 0.08, 0.0, 0.014 + Double(i) * 0.002) }
        _ = desc.addCable(name: "rod", points: pts, pinStart: false, radius: 0.015, density: 1200, material: mat, friction: 0.7)
        // A four-link chain whose spheres all strike the ground, well clear of the cable.
        var chain: [Int] = []
        for i in 0..<4 {
            let body = desc.bodies.count
            desc.bodies.append(.init(name: "link\(i)", mass: 1, inertia: [0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01]))
            desc.shapes.append(SceneDescription.Shape(
                name: "sphere\(i)", body: body, geometry: .sphere(radius: 0.05), material: .init(friction: 0.7)))
            var joint = SceneDescription.Joint(
                name: "hinge\(i)", kind: .revolute, parent: chain.last, child: body,
                parentFrame: .init(position: i == 0 ? SIMD3(0, 1, 0.052) : SIMD3(0.15, 0, 0)),
                childFrame: .init(position: i == 0 ? SIMD3(-0.15, 0, 0) : .zero))
            joint.dofs[0].axis = SIMD3(0, 1, 0)
            desc.joints.append(joint)
            chain.append(body)
        }

        let compiled = try SceneCompiler.compile(desc, options: SceneCompileOptions(contacts: .builtIn))
        let model = compiled.model
        let arm = try XCTUnwrap((0..<model.articulationCount).first { !model.articulationHoldsCable($0) })
        let armDofs = Int(model.articulationDofStart[arm])..<Int(model.articulationDofStart[arm] + model.articulationDofCount[arm])
        XCTAssertEqual(armDofs.count, 4)
        let rodDofs = (0..<model.dofCount).filter { !armDofs.contains($0) }
        let dt: Float = 1.0 / 240.0, steps = 20

        func run(interval: Int, metal: Bool) throws -> [[Float]] {
            var options = compiled.options
            options.iterations = 6
            options.propagationInterval = interval
            var state = compiled.initialState
            var trace: [[Float]] = []
            if metal {
                let gpu = try SteelMetalSolver(
                    model: model, options: options, capacity: compiled.capacity, articulatedContactResponse: .propagation)
                XCTAssertNotNil(gpu.rodTree)
                gpu.upload(state, resetSolverHistory: true)
                for _ in 0..<steps {
                    try gpu.run(steps: 1, dt: dt)
                    gpu.download(into: &state)
                    trace.append(state.qd)
                }
            } else {
                let cpu = SteelCPUSolver(
                    model: model, options: options, capacity: compiled.capacity, articulatedContactResponse: .propagation)
                for _ in 0..<steps {
                    try cpu.stepChecked(&state, dt: dt)
                    trace.append(state.qd)
                }
            }
            return trace
        }
        func difference(_ a: [[Float]], _ b: [[Float]], _ dofs: some Sequence<Int>) -> Float {
            let dofs = Array(dofs)
            return zip(a, b).flatMap { x, y in dofs.map { abs(x[$0] - y[$0]) } }.max() ?? 0
        }
        for metal in [true, false] {
            let every = try run(interval: 1, metal: metal), deferred = try run(interval: 5, metal: metal)
            XCTAssertTrue(deferred.joined().allSatisfy(\.isFinite))
            XCTAssertGreaterThan(every.flatMap { q in armDofs.map { abs(q[$0]) } }.max() ?? 0, 0.01, "the arm must move")
            XCTAssertLessThan(difference(every, deferred, armDofs), 1e-6, "arm deferred, metal=\(metal)")
            XCTAssertGreaterThan(difference(every, deferred, rodDofs), 1e-4, "cable not deferred, metal=\(metal)")
        }
    }

    /// A free box resting on the cable shares contact rows with it, so at an interval above one only the box's
    /// side of each row propagates every sweep. Metal and the CPU must agree on that split.
    func testPropagationIntervalWithBodyRestingOnRodMatchesCPU() throws {
        var desc = SceneDescription(name: "box_on_rod_prop_interval")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.shapes.append(.ground(friction: 0.7))
        desc.solver.articulatedContactResponse = .propagation
        let mat = SceneDescription.CableMaterial(
            stretchRigidity: 2e4, bendRigidity: 2.0, twistRigidity: 2.0,
            stretchDamping: 0.5, bendDamping: 0.08, twistDamping: 0.08)
        let pts = (0...5).map { i in SIMD3<Double>(Double(i) * 0.08, 0.0, 0.0149) }
        _ = desc.addCable(name: "rod", points: pts, pinStart: false, radius: 0.015, density: 1200, material: mat, friction: 0.7)
        let box = desc.bodies.count
        desc.bodies.append(.init(name: "box", mass: 0.2, inertia: [2e-4, 0, 0, 0, 2e-4, 0, 0, 0, 2e-4]))
        desc.shapes.append(SceneDescription.Shape(
            name: "box", body: box, geometry: .box(halfExtents: SIMD3(0.06, 0.05, 0.02)), material: .init(friction: 0.7)))
        desc.joints.append(SceneDescription.Joint(
            name: "box_free", kind: .free, parent: nil, child: box,
            parentFrame: .init(position: SIMD3(0.2, 0, 0.0498)), childFrame: .identity))

        let compiled = try SceneCompiler.compile(desc, options: SceneCompileOptions(contacts: .builtIn))
        let dt: Float = 1.0 / 240.0
        for interval in [1, 5] {
            var options = compiled.options
            options.iterations = 10
            options.propagationInterval = interval
            let gpu = try SteelMetalSolver(
                model: compiled.model, options: options, capacity: compiled.capacity, articulatedContactResponse: .propagation)
            XCTAssertNotNil(gpu.rodTree)
            let cpu = SteelCPUSolver(
                model: compiled.model, options: options, capacity: compiled.capacity, articulatedContactResponse: .propagation)
            var sGpu = compiled.initialState, sCpu = compiled.initialState
            gpu.upload(sGpu, resetSolverHistory: true)
            try gpu.run(steps: 20, dt: dt)
            gpu.download(into: &sGpu)
            for _ in 0..<20 { try cpu.stepChecked(&sCpu, dt: dt) }
            let gpuBodies = cpu.worldBodyStates(sGpu), cpuBodies = cpu.worldBodyStates(sCpu)
            XCTAssertTrue(sGpu.q.allSatisfy(\.isFinite) && sGpu.qd.allSatisfy(\.isFinite))
            var worst: Float = 0
            for b in gpuBodies.indices {
                worst = max(worst, simd_length(gpuBodies[b].pose.position - cpuBodies[b].pose.position))
            }
            XCTAssertLessThan(worst, 3e-3, "interval \(interval): CPU/Metal position mismatch")
            // Free fall over these steps would drop the box 34 mm, through the cable.
            let heights = gpuBodies.map(\.pose.position.z)
            XCTAssertGreaterThan(heights.max() ?? 0, 0.045, "interval \(interval): the box must rest on the cable")
        }
    }

    /// Regression test for deterministic RodTree warm-start seeding when multiple contact pairs share
    /// the same `(localA, localB)` key (e.g. cable segments touching both the ground plane and a
    /// flush static box, so both pairs map to `(-1, b)`). Repeated Metal GPU runs must produce
    /// bit-identical trajectories and match CPU.
    func testRodTreeWarmStartDeterministicUnderSharedBodyKeys() throws {
        var desc = SceneDescription(name: "rod_warm_shared_keys")
        desc.gravity = SIMD3(0, 0, -9.81)
        desc.shapes.append(.ground(friction: 0.7))
        // Add a second static box flush with the ground plane so every resting segment produces
        // two distinct contact pairs sharing key (-1, b) in the same collect tile.
        desc.shapes.append(SceneDescription.Shape(
            name: "flush_box",
            body: nil,
            pose: ScenePose(position: SIMD3(0.2, 0.0, -0.05)),
            geometry: .box(halfExtents: SIMD3(1.0, 1.0, 0.05)),
            material: .init(friction: 0.7)))
        desc.solver.articulatedContactResponse = .propagation
        let mat = SceneDescription.CableMaterial(
            stretchRigidity: 2e4, bendRigidity: 2.0, twistRigidity: 2.0,
            stretchDamping: 0.5, bendDamping: 0.08, twistDamping: 0.08
        )
        let pts = (0...6).map { i in SIMD3<Double>(Double(i) * 0.07, 0.0, 0.014) }
        _ = desc.addCable(name: "rod", points: pts, pinStart: false, radius: 0.015, density: 1200, material: mat, friction: 0.7)

        let compiled = try SceneCompiler.compile(desc, options: SceneCompileOptions(contacts: .builtIn))
        var opts = compiled.options
        opts.iterations = 8
        opts.contactWarmStart = true
        opts.contactWarmStartDecay = 0.85

        let dt: Float = 1.0 / 240.0
        func runMetal() throws -> SteelState {
            let gpu = try SteelMetalSolver(
                model: compiled.model, options: opts, capacity: compiled.capacity,
                articulatedContactResponse: .propagation)
            XCTAssertNotNil(gpu.rodTree)
            var s = compiled.initialState
            gpu.upload(s, resetSolverHistory: true)
            try gpu.run(steps: 25, dt: dt)
            gpu.download(into: &s)
            return s
        }

        let run1 = try runMetal()
        let run2 = try runMetal()
        let run3 = try runMetal()
        XCTAssertEqual(run1.q, run2.q, "RodTree warm-start with shared (-1, b) keys must be bit-deterministic across runs")
        XCTAssertEqual(run1.qd, run2.qd, "RodTree warm-start qd must be bit-deterministic across runs")
        XCTAssertEqual(run1.q, run3.q, "RodTree warm-start q must be bit-deterministic across runs (3rd run)")

        let cpu = SteelCPUSolver(
            model: compiled.model, options: opts, capacity: compiled.capacity,
            articulatedContactResponse: .propagation)
        var sCpu = compiled.initialState
        for _ in 0..<25 { try cpu.stepChecked(&sCpu, dt: dt) }
        let gpuBodies = cpu.worldBodyStates(run1)
        let cpuBodies = cpu.worldBodyStates(sCpu)
        for b in 0..<gpuBodies.count {
            let dp = simd_length(gpuBodies[b].pose.position - cpuBodies[b].pose.position)
            XCTAssertLessThan(dp, 2e-3, "RodTree warm-start CPU/Metal mismatch on body \(b): \(dp)")
        }
    }
}

private extension SteelState {
    subscript(q index: Int) -> Float { q[index] }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
@testable import Solver
import XCTest
import simd

final class SteelClosureDirectTests: XCTestCase {
    // MARK: - Helpers

    private func tr(_ p: F3) -> Transform {
        Transform(position: p, rotation: Quat(real: 1, imag: .zero))
    }

    /// Build a planar 4-bar linkage (3 revolute links in a tree + 1 revolute/ball closure to the world)
    /// optionally shifted by `worldOffset`, optionally with a ground plane and a free rigid box.
    private func makeFourBarModel(
        worlds: Int = 1,
        worldOffset: F3 = .zero,
        includeFreeBox: Bool = false,
        driven: Bool = false,
        lockRotation: Bool = false,
        hingeClosure: Bool = false,
        linkLength: Float = 0.5,
        mass: Float = 1.0
    ) -> SteelModel {
        let L = linkLength
        let I = F3(mass * L * L / 12, mass * L * L / 12, mass * L * L / 12)
        let linkBody = SteelBody(
            mass: mass, inertia: I, com: .zero,
            shape: .none, friction: 0.5, restitution: 0)
        var j0 = SteelJoint(
            type: .revolute, parent: -1, child: 0,
            parentAnchor: tr(worldOffset),
            childAnchor: tr(F3(-L * 0.5, 0, 0)),
            axis: F3(0, 1, 0))
        if driven {
            j0.targetKe = 2
            j0.targetKd = 0.1
            j0.targetPosition = -0.5
            j0.effortLimit = 2
        }
        let j1 = SteelJoint(
            type: .revolute, parent: 0, child: 1,
            parentAnchor: tr(F3(L * 0.5, 0, 0)),
            childAnchor: tr(F3(-L * 0.5, 0, 0)),
            axis: F3(0, 1, 0))
        let j2 = SteelJoint(
            type: .revolute, parent: 1, child: 2,
            parentAnchor: tr(F3(L * 0.5, 0, 0)),
            childAnchor: tr(F3(-L * 0.5, 0, 0)),
            axis: F3(0, 1, 0))
        var arts: [SteelArticulation] = [
            SteelArticulation(bodies: [linkBody, linkBody, linkBody], joints: [j0, j1, j2])
        ]
        if includeFreeBox {
            let boxBody = SteelBody(
                mass: 2.0, inertia: F3(0.02, 0.02, 0.02), com: .zero,
                shape: .box(F3(0.1, 0.1, 0.1)), friction: 0.6, restitution: 0)
            let boxJoint = SteelJoint(
                type: .free, parent: -1, child: 0,
                parentAnchor: tr(worldOffset + F3(0, 0.8, 0.4)),
                childAnchor: .identity)
            arts.append(SteelArticulation(bodies: [boxBody], joints: [boxJoint]))
        }
        let closure = SteelLoopClosure(
            bodyA: -1, bodyB: 2,
            rA: worldOffset + F3(L, 0, 0),
            rB: F3(L * 0.5, 0, 0),
            lockRotation: lockRotation,
            hingeAxes: hingeClosure ? (parent: F3(0, 1, 0), child: F3(0, 1, 0)) : nil)

        return SteelModel(
            articulations: arts,
            worlds: worlds,
            gravity: F3(0, 0, -9.81),
            closures: [closure])
    }

    /// Build a double-loop 5-link ladder mechanism (two coupled loops sharing links 0 and 1).
    private func makeDoubleLoopModel() -> SteelModel {
        let L: Float = 0.4
        let m: Float = 1.0
        let I = F3(m * L * L / 12, m * L * L / 12, m * L * L / 12)
        let body = SteelBody(mass: m, inertia: I, com: .zero, shape: .none, friction: 0, restitution: 0)
        let j0 = SteelJoint(
            type: .revolute, parent: -1, child: 0,
            parentAnchor: tr(F3(0, 0, 1.0)),
            childAnchor: tr(F3(-L * 0.5, 0, 0)),
            axis: F3(0, 1, 0))
        let j1 = SteelJoint(
            type: .revolute, parent: 0, child: 1,
            parentAnchor: tr(F3(L * 0.5, 0, 0)),
            childAnchor: tr(F3(-L * 0.5, 0, 0)),
            axis: F3(0, 1, 0))
        let j2 = SteelJoint(
            type: .revolute, parent: 1, child: 2,
            parentAnchor: tr(F3(L * 0.5, 0, 0)),
            childAnchor: tr(F3(-L * 0.5, 0, 0)),
            axis: F3(0, 1, 0))
        let j3 = SteelJoint(
            type: .revolute, parent: 1, child: 3,
            parentAnchor: tr(.zero),
            childAnchor: tr(F3(-L * 0.5, 0, 0)),
            axis: F3(0, 1, 0))
        let j4 = SteelJoint(
            type: .revolute, parent: 3, child: 4,
            parentAnchor: tr(F3(L * 0.5, 0, 0)),
            childAnchor: tr(F3(-L * 0.5, 0, 0)),
            axis: F3(0, 1, 0))
        let art = SteelArticulation(bodies: Array(repeating: body, count: 5), joints: [j0, j1, j2, j3, j4])
        let c0 = SteelLoopClosure(bodyA: -1, bodyB: 2, rA: F3(L, 0, 1.0), rB: F3(L * 0.5, 0, 0), lockRotation: false)
        let c1 = SteelLoopClosure(bodyA: 0, bodyB: 4, rA: .zero, rB: F3(L * 0.5, 0, 0), lockRotation: false)
        return SteelModel(articulations: [art], worlds: 1, gravity: F3(0, 0, -9.81), closures: [c0, c1])
    }

    private func closureGap(model: SteelModel, state: SteelState, closure: Int = 0) -> Float {
        let cpu = SteelCPUSolver(model: model)
        let poses = cpu.worldPoses(state)
        let bA = Int(model.closureBodyA[closure])
        let bB = Int(model.closureBodyB[closure])
        let pA = bA >= 0 ? poses[bA].point(model.closureRA[closure]) : model.closureRA[closure]
        let pB = poses[bB].point(model.closureRB[closure])
        return simd_length(pA - pB)
    }

    // MARK: - Tests

    func testSymbolicPlanSupernodalCholeskyMatchesDenseReference() {
        let parent = [-1, 0, 1, 2, 3, 1, 5, 6, 3, 8]
        let supports = [[0, 1, 2, 3, 4], [1, 2, 3, 5, 6, 7, 8, 9]]
        let plan = SteelClosureDirectPlan(parent: parent, supports: supports)
        let n = plan.n

        var denseH = [Float](repeating: 0, count: n * n)
        for d in 0..<n {
            denseH[d * n + d] = Float(4.0 + Double(d) * 0.3)
            var p = parent[d]
            var scale: Float = 0.25
            while p >= 0 {
                denseH[d * n + p] = scale
                denseH[p * n + d] = scale
                scale *= 0.5
                p = parent[p]
            }
        }
        let ha = plan.extractAncestorH(from: denseH)

        var scaledJ: [[Float]] = []
        var denseK = denseH
        for (k, sup) in supports.enumerated() {
            let ns = sup.count
            var Jk = [Float](repeating: 0, count: 3 * ns)
            for r in 0..<3 {
                for a in 0..<ns {
                    let v = Float(((k + 1) * 7 + (r + 1) * 3 + (a + 1)) % 11) * 0.2
                    Jk[r * ns + a] = v
                }
            }
            scaledJ.append(Jk)
            for r in 0..<3 {
                for a in 0..<ns {
                    for b in 0..<ns {
                        denseK[sup[a] * n + sup[b]] += Jk[r * ns + a] * Jk[r * ns + b]
                    }
                }
            }
        }

        let assembled = plan.assemble(ha: ha, scaledJ: scaledJ, rowCounts: [3, 3])
        let (L, _, shifted) = plan.factor(assembledK: assembled, pivotFloor: 1e-6, pivotShift: 1e-4)
        XCTAssertFalse(shifted)

        let bOrig: [Float] = (0..<n).map { Float($0 + 1) * 0.37 - 1.2 }
        var xPerm = (0..<n).map { bOrig[Int(plan.perm[$0])] }
        plan.trisolve(L: L, x: &xPerm)
        var xOrig = [Float](repeating: 0, count: n)
        for i in 0..<n { xOrig[Int(plan.perm[i])] = xPerm[i] }

        var maxErr: Float = 0
        for i in 0..<n {
            var kx: Float = 0
            for j in 0..<n { kx += denseK[i * n + j] * xOrig[j] }
            maxErr = max(maxErr, abs(kx - bOrig[i]))
        }
        XCTAssertLessThan(maxErr, 1e-4)
    }

    func testRootRelativeClosureGapPrecisionFarFromOrigin() throws {
        // Place the 4-bar 10 km from the world origin (Newton PR #41) and compare against origin.
        let modelFar = makeFourBarModel(worlds: 1, worldOffset: F3(10_000, -5_000, 2_000))
        let modelOrigin = makeFourBarModel(worlds: 1, worldOffset: F3(0, 0, 2.0))
        var state = SteelState(model: modelFar)
        // Non-singular closed trapezoid: tip lands cleanly at worldOffset + (L, 0, 0).
        state.q = [-.pi / 3, .pi / 3, 2 * .pi / 3]
        state.appliedTau = [2.0, 0, 0]
        XCTAssertLessThan(closureGap(model: modelFar, state: state), 1e-3)

        var options = SteelOptions()
        options.closureDirectSolve = true
        options.iterations = 4

        let cpuOrigin = SteelCPUSolver(model: modelOrigin, options: options)
        let cpuFar = SteelCPUSolver(model: modelFar, options: options)
        var sOrigin = state
        var sCPU = state
        for _ in 0..<20 {
            try cpuOrigin.stepChecked(&sOrigin, dt: 1.0 / 240.0)
            try cpuFar.stepChecked(&sCPU, dt: 1.0 / 240.0)
        }
        XCTAssertTrue(sCPU.q.allSatisfy(\.isFinite) && sCPU.qd.allSatisfy(\.isFinite))
        XCTAssertLessThan(closureGap(model: modelFar, state: sCPU), 2e-3)
        for i in 0..<sOrigin.q.count {
            XCTAssertEqual(sCPU.q[i], sOrigin.q[i], accuracy: 5e-3)
        }

        if MTLCreateSystemDefaultDevice() != nil {
            let gpu = try SteelMetalSolver(model: modelFar, options: options)
            gpu.upload(state)
            try gpu.run(steps: 20, dt: 1.0 / 240.0)
            var sGPU = state
            gpu.download(into: &sGPU)
            XCTAssertTrue(sGPU.q.allSatisfy(\.isFinite) && sGPU.qd.allSatisfy(\.isFinite))
            XCTAssertLessThan(closureGap(model: modelFar, state: sGPU), 2e-3)
            for i in 0..<sCPU.q.count {
                XCTAssertEqual(sGPU.q[i], sCPU.q[i], accuracy: 5e-3)
            }
        }
    }

    func testEigenbasisAndSingularGapClampStayFinite() throws {
        // Straight fully-extended chain with a large singular gap along +X (Newton PRs #84, #98, #101).
        let model = makeFourBarModel(worlds: 1, worldOffset: .zero, hingeClosure: true)
        var state = SteelState(model: model)
        state.q = [0, 0, 0]

        var options = SteelOptions()
        options.closureEigenbasis = true
        options.closureDirectSolve = true
        options.iterations = 4

        let cpu = SteelCPUSolver(model: model, options: options)
        var sCPU = state
        for _ in 0..<10 { try cpu.stepChecked(&sCPU, dt: 1.0 / 240.0) }
        XCTAssertTrue(sCPU.q.allSatisfy(\.isFinite) && sCPU.qd.allSatisfy(\.isFinite))

        if MTLCreateSystemDefaultDevice() != nil {
            let gpu = try SteelMetalSolver(model: model, options: options)
            gpu.upload(state)
            try gpu.run(steps: 10, dt: 1.0 / 240.0)
            var sGPU = state
            gpu.download(into: &sGPU)
            XCTAssertTrue(sGPU.q.allSatisfy(\.isFinite) && sGPU.qd.allSatisfy(\.isFinite))
            for i in 0..<sCPU.q.count {
                XCTAssertEqual(sGPU.q[i], sCPU.q[i], accuracy: 5e-2)
            }
        }
    }

    func testFourBarDirectSolveCPUAndMetalParityAndTighterThanPGS() throws {
        let model = makeFourBarModel(worlds: 1, worldOffset: F3(0, 0, 1.0))
        var state = SteelState(model: model)
        state.q = [-.pi / 2, .pi / 2, .pi / 2]
        state.appliedTau = [3.0, 0, 0]

        var directOpts = SteelOptions()
        directOpts.closureDirectSolve = true
        directOpts.iterations = 4

        var pgsOpts = SteelOptions()
        pgsOpts.closureDirectSolve = false
        pgsOpts.iterations = 4

        let cpuDirect = SteelCPUSolver(model: model, options: directOpts)
        let cpuPGS = SteelCPUSolver(model: model, options: pgsOpts)
        var sDirect = state
        var sPGS = state
        for _ in 0..<40 {
            try cpuDirect.stepChecked(&sDirect, dt: 1.0 / 240.0)
            try cpuPGS.stepChecked(&sPGS, dt: 1.0 / 240.0)
        }
        let gapDirect = closureGap(model: model, state: sDirect)
        let gapPGS = closureGap(model: model, state: sPGS)
        XCTAssertLessThan(gapDirect, 5e-4, "direct solve should keep 4-bar closure tight")
        XCTAssertLessThan(gapDirect, gapPGS, "direct solve should be tighter than 4-iter PGS")

        if MTLCreateSystemDefaultDevice() != nil {
            let gpu = try SteelMetalSolver(model: model, options: directOpts)
            gpu.upload(state)
            try gpu.run(steps: 40, dt: 1.0 / 240.0)
            var sGPU = state
            gpu.download(into: &sGPU)
            XCTAssertLessThan(closureGap(model: model, state: sGPU), 5e-4)
            for i in 0..<sDirect.q.count {
                XCTAssertEqual(sGPU.q[i], sDirect.q[i], accuracy: 5e-3)
                XCTAssertEqual(sGPU.qd[i], sDirect.qd[i], accuracy: 5e-2)
            }
        }
    }

    func testDoubleLoopCoupledMechanismCPUAndMetalParity() throws {
        let model = makeDoubleLoopModel()
        var state = SteelState(model: model)
        state.q = [-.pi / 2, .pi / 2, .pi / 2, -.pi / 2, .pi / 2]
        state.appliedTau = [2.0, 0, 0, 0, 0]

        var options = SteelOptions()
        options.closureDirectSolve = true
        options.iterations = 4

        let cpu = SteelCPUSolver(model: model, options: options)
        var sCPU = state
        for _ in 0..<30 { try cpu.stepChecked(&sCPU, dt: 1.0 / 240.0) }
        XCTAssertTrue(sCPU.q.allSatisfy(\.isFinite) && sCPU.qd.allSatisfy(\.isFinite))
        XCTAssertLessThan(closureGap(model: model, state: sCPU, closure: 0), 1e-3)

        if MTLCreateSystemDefaultDevice() != nil {
            let gpu = try SteelMetalSolver(model: model, options: options)
            gpu.upload(state)
            try gpu.run(steps: 30, dt: 1.0 / 240.0)
            var sGPU = state
            gpu.download(into: &sGPU)
            XCTAssertTrue(sGPU.q.allSatisfy(\.isFinite) && sGPU.qd.allSatisfy(\.isFinite))
            for i in 0..<sCPU.q.count {
                XCTAssertEqual(sGPU.q[i], sCPU.q[i], accuracy: 2e-3)
            }
        }
    }

    func testDirectSweepCouplingWithGroundContactAndFreeBodyMultiWorld() throws {
        let worlds = 4
        let model = makeFourBarModel(worlds: worlds, worldOffset: F3(0, 0, 0.3), includeFreeBox: true)
        var state = SteelState(model: model)
        let qPerWorld = state.q.count / worlds
        let dofPerWorld = model.dofCount / worlds
        for w in 0..<worlds {
            state.q[w * qPerWorld + 0] = -.pi / 2
            state.q[w * qPerWorld + 1] = .pi / 2
            state.q[w * qPerWorld + 2] = .pi / 2
            state.appliedTau[w * dofPerWorld + 0] = 1.5
        }

        var options = SteelOptions()
        options.closureDirectSolve = true
        options.closureDirectResponseRefinements = 1
        options.iterations = 8

        let cap = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 64)
        let cpu = SteelCPUSolver(model: model, options: options, capacity: cap)
        var sCPU = state
        for _ in 0..<60 { try cpu.stepChecked(&sCPU, dt: 1.0 / 240.0) }
        XCTAssertTrue(sCPU.q.allSatisfy(\.isFinite) && sCPU.qd.allSatisfy(\.isFinite))
        XCTAssertLessThan(closureGap(model: model, state: sCPU, closure: 0), 1e-3)

        if MTLCreateSystemDefaultDevice() != nil {
            let gpu = try SteelMetalSolver(model: model, options: options, capacity: cap)
            gpu.upload(state)
            try gpu.run(steps: 60, dt: 1.0 / 240.0)
            var sGPU = state
            gpu.download(into: &sGPU)
            XCTAssertTrue(sGPU.q.allSatisfy(\.isFinite) && sGPU.qd.allSatisfy(\.isFinite))
            for w in 0..<worlds {
                XCTAssertLessThan(closureGap(model: model, state: sGPU, closure: w), 1e-3)
                for k in 0..<qPerWorld {
                    XCTAssertEqual(sGPU.q[w * qPerWorld + k], sGPU.q[k], accuracy: 1e-6)
                    XCTAssertEqual(sGPU.q[w * qPerWorld + k], sCPU.q[w * qPerWorld + k], accuracy: 5e-3)
                }
            }
        }
    }

    func testColoredImmediateKeepsDirectClosureAndSweep() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal required") }
        let model = makeFourBarModel(worlds: 1, worldOffset: F3(0, 0, 0.3), includeFreeBox: true, driven: true)
        var initial = SteelState(model: model)
        initial.q[0] = -.pi / 2
        initial.q[1] = .pi / 2
        initial.q[2] = .pi / 2
        initial.targetPos[0] = -0.5
        var options = SteelOptions()
        options.closureDirectSolve = true
        options.closureDirectResponseRefinements = 1
        options.iterations = 4
        options.nesterovMomentum = true
        let serial = try SteelMetalSolver(model: model, options: options)
        let colored = try SteelMetalSolver(
            model: model, options: options,
            configuration: .init(solveMode: .colored, articulatedContactResponse: .immediate))
        XCTAssertNotNil(colored.closureDirect)
        if colored.serialWorldDofs == 0 && colored.worldLanes == 32 {
            XCTAssertEqual(colored.colorGroups, 2)
            XCTAssertTrue(colored.worldLayout.contains("2 SIMD groups"))
        }
        serial.upload(initial)
        colored.upload(initial)
        for _ in 0..<12 {
            try serial.run(steps: 12, dt: 1.0 / 720)
            try colored.run(steps: 12, dt: 1.0 / 720)
            var a = initial, b = initial
            serial.download(into: &a)
            colored.download(into: &b)
            // Three pin rows plus the bounded drive on that same articulation.
            XCTAssertGreaterThan(colored.rowCapacityUsage[0].emitted, 3)
            XCTAssertGreaterThan(abs(b.qd[0]), 1e-6)
            XCTAssertEqual(a.q, b.q)
            XCTAssertEqual(a.qd, b.qd)
            XCTAssertLessThan(closureGap(model: model, state: b, closure: 0), 1e-3)
        }
    }

    func testWorldCableKeepsItsImpedanceAlongsideDirectPin() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.1))
        let slider = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
        let tree = SteelArticulation(bodies: [body], joints: [slider])
        let dt: Float = 1.0 / 120
        for stiffness: Float in [1, 4000] {
            let cable = SteelCableClosure(
                stiffness: [0, 0, stiffness, 0, 0, 0], damping: Array(repeating: 0, count: 6))
            let model = SteelModel(
                articulations: [tree, tree], worlds: 1, gravity: .zero, closures: [
                    SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: true, cable: cable),
                    SteelLoopClosure(bodyA: -1, bodyB: 1, rA: .zero, rB: .zero, lockRotation: false),
                ])
            let plan = try XCTUnwrap(SteelClosureDirectModelPlan.build(for: model))
            XCTAssertEqual(plan.isFactoredClosure, [false, true])
            var initial = SteelState(model: model)
            initial.qd = [1, 1]
            var options = SteelOptions()
            options.iterations = 4
            options.closureDirectSolve = true
            // Backward Euler for a unit mass at zero displacement and no damping.
            let expected = 1 / (1 + stiffness * dt * dt)
            let cpu = SteelCPUSolver(model: model, options: options)
            var reference = initial
            try cpu.stepChecked(&reference, dt: dt)
            XCTAssertEqual(reference.qd[0], expected, accuracy: 1e-5)
            if MTLCreateSystemDefaultDevice() == nil { continue }
            for configuration in [SteelSolverConfiguration.immediate, .coloredImmediate] {
                let gpu = try SteelMetalSolver(model: model, options: options, configuration: configuration)
                gpu.upload(initial)
                try gpu.run(steps: 1, dt: dt)
                var result = initial
                gpu.download(into: &result)
                XCTAssertEqual(result.qd[0], expected, accuracy: 1e-5)
                XCTAssertLessThan(abs(result.qd[1]), 0.01)
            }
        }
    }

    func testOrderedCableColorsIncludeEndpointsWithZeroShear() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal required") }
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.1))
        let slider = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
        let tree = SteelArticulation(bodies: [body], joints: [slider])
        let axial = SteelCableClosure(stiffness: [0, 0, 4000, 0, 0, 0], damping: Array(repeating: 0, count: 6))
        // The first two blocks share body 1. The third can run with the
        // first. Only row 2 carries force, so row 0 has an empty Jacobian.
        let closures = [(0, 1), (1, 2), (3, 4)].map { a, b in
            SteelLoopClosure(bodyA: a, bodyB: b, rA: .zero, rB: .zero, lockRotation: true, cable: axial)
        }
        let model = SteelModel(articulations: Array(repeating: tree, count: 5),
                               worlds: 1, gravity: .zero, closures: closures)
        var initial = SteelState(model: model)
        initial.qd = [1, 0, 0, -1, 0]
        var options = SteelOptions()
        options.iterations = 4
        let serial = try SteelMetalSolver(model: model, options: options)
        let colored = try SteelMetalSolver(model: model, options: options, configuration: .coloredImmediate)
        serial.upload(initial)
        colored.upload(initial)
        try serial.run(steps: 1, dt: 1.0 / 120)
        try colored.run(steps: 1, dt: 1.0 / 120)
        var a = initial, b = initial
        serial.download(into: &a)
        colored.download(into: &b)
        XCTAssertEqual(a.qd, b.qd)
        XCTAssertGreaterThan(b.qd[2], 0)
        XCTAssertLessThan(b.qd[4], 0)
        XCTAssertEqual(b.qd[0] + b.qd[1] + b.qd[2], 1, accuracy: 1e-5)
        XCTAssertEqual(b.qd[3] + b.qd[4], -1, accuracy: 1e-5)
        if colored.colorGroups > 1 {
            let counts = colored.bSolveUnitCount.contents().assumingMemoryBound(to: Int32.self)
            XCTAssertEqual(counts[model.worldCount + 2] - counts[0], 2)
        }
    }

    func testIndependentOffCenterClosureBlocksMatchSerial() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal required") }
        let link = SteelBody(mass: 1, inertia: F3(0.1, 0.12, 0.14))
        let free = SteelJoint(type: .free, parent: -1, child: 0)
        let tree = SteelArticulation(bodies: [link], joints: [free])
        let arms = [F3(0.24, 0.12, -0.05), F3(-0.18, 0.23, 0.11)]
        let closures = arms.enumerated().map { i, arm in
            SteelLoopClosure(bodyA: Int32(2 * i), bodyB: Int32(2 * i + 1), rA: arm, rB: -arm, lockRotation: false)
        }
        let model = SteelModel(
            articulations: Array(repeating: tree, count: 4), worlds: 1, gravity: .zero, closures: closures)
        var initial = SteelState(model: model)
        for (i, arm) in arms.enumerated() {
            for axis in 0..<3 { initial.q[(2 * i + 1) * 7 + axis] = 2 * arm[axis] }
        }
        for i in initial.qd.indices { initial.qd[i] = Float((i * 7) % 17 - 8) / 10 }
        var options = SteelOptions()
        options.iterations = 4
        let serial = try SteelMetalSolver(model: model, options: options)
        let colored = try SteelMetalSolver(model: model, options: options, configuration: .coloredImmediate)
        serial.upload(initial)
        colored.upload(initial)
        for _ in 0..<8 {
            try serial.run(steps: 3, dt: 1.0 / 720)
            try colored.run(steps: 3, dt: 1.0 / 720)
            var a = initial, b = initial
            serial.download(into: &a)
            colored.download(into: &b)
            XCTAssertEqual(a.q, b.q)
            XCTAssertEqual(a.qd, b.qd)
            XCTAssertNotEqual(b.qd, initial.qd)
        }
    }

    func testOrderedClosureColorsExcludeFactoredPins() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal required") }
        let link = SteelBody(mass: 1, inertia: F3(repeating: 0.1))
        let joint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
        let slider = SteelArticulation(bodies: [link], joints: [joint])
        // Independent pairs (0,1) and (2,3) can run together. The last
        // block must see the updated velocity of *both* pairs.
        let closures = [(-1, 0), (0, 1), (2, 3), (1, 2)].map { a, b in
            SteelLoopClosure(bodyA: a, bodyB: b, rA: .zero, rB: .zero, lockRotation: false)
        }
        let model = SteelModel(articulations: Array(repeating: slider, count: 4),
                               worlds: 1, gravity: .zero, closures: closures)
        var initial = SteelState(model: model)
        initial.qd = [0, 1, -1, 2]
        var options = SteelOptions()
        options.closureDirectSolve = true
        options.iterations = 4
        options.closureExtraIterations = 1
        options.convergenceEpsilon = 1e-6
        options.nesterovMomentum = true
        let serial = try SteelMetalSolver(model: model, options: options)
        let colored = try SteelMetalSolver(model: model, options: options, configuration: .coloredImmediate)
        serial.upload(initial)
        colored.upload(initial)
        try serial.run(steps: 1, dt: 1.0 / 720)
        try colored.run(steps: 1, dt: 1.0 / 720)
        var a = initial, b = initial
        serial.download(into: &a)
        colored.download(into: &b)
        XCTAssertEqual(a.q, b.q)
        XCTAssertEqual(a.qd, b.qd)
        XCTAssertNotEqual(b.qd, initial.qd)
        if colored.colorGroups > 1 {
            let counts = colored.bSolveUnitCount.contents().assumingMemoryBound(to: Int32.self)
            XCTAssertEqual(counts[model.worldCount + 2] - counts[0], 2)
        }
    }

    func testDirectSweepCouplingLatencyAndThroughputPathParity() throws {
        // worlds = 4 exercises the latency-oriented parallel row-sweep path (<= 16 instances),
        // while worlds = 20 exercises the throughput-oriented fused inline Step 7 path (> 16).
        // A PD drive on j0 guarantees an active non-closure row touching the linkage so Step 7 runs.
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        func makeDrivenFourBar(worlds: Int) -> SteelModel {
            let body = SteelBody(
                mass: 1, inertia: F3(0.02, 0.02, 0.02), com: .zero,
                shape: .none, friction: 0.5, restitution: 0)
            let offset = F3(0, 0, 0.3)
            var j0 = SteelJoint(
                type: .revolute, parent: -1, child: 0,
                parentAnchor: tr(offset + F3(0, 0, 0)), childAnchor: tr(F3(-0.25, 0, 0)),
                axis: F3(0, 1, 0))
            j0.targetKe = 2.0
            j0.targetKd = 0.1
            j0.targetPosition = -0.5
            j0.effortLimit = 2.0
            let j1 = SteelJoint(
                type: .revolute, parent: 0, child: 1,
                parentAnchor: tr(F3(0.25, 0, 0)), childAnchor: tr(F3(-0.25, 0, 0)),
                axis: F3(0, 1, 0))
            let j2 = SteelJoint(
                type: .revolute, parent: 1, child: 2,
                parentAnchor: tr(F3(0.25, 0, 0)), childAnchor: tr(F3(-0.25, 0, 0)),
                axis: F3(0, 1, 0))
            let art = SteelArticulation(bodies: [body, body, body], joints: [j0, j1, j2])
            let closure = SteelLoopClosure(
                bodyA: -1, bodyB: 2,
                rA: offset + F3(0.5, 0, 0), rB: F3(0.25, 0, 0),
                lockRotation: false)
            return SteelModel(
                articulations: [art], worlds: worlds,
                gravity: F3(0, 0, -9.81), closures: [closure])
        }
        func runGPU(worlds: Int) throws -> (q: [Float], qd: [Float]) {
            let model = makeDrivenFourBar(worlds: worlds)
            var state = SteelState(model: model)
            let qPerWorld = state.q.count / worlds
            let dofPerWorld = model.dofCount / worlds
            for w in 0..<worlds {
                state.q[w * qPerWorld + 0] = -.pi / 2
                state.q[w * qPerWorld + 1] = .pi / 2
                state.q[w * qPerWorld + 2] = .pi / 2
            }
            var options = SteelOptions()
            options.closureDirectSolve = true
            options.closureDirectResponseRefinements = 1
            options.iterations = 8
            let cap = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 64)
            let gpu = try SteelMetalSolver(model: model, options: options, capacity: cap)
            gpu.upload(state)
            try gpu.run(steps: 40, dt: 1.0 / 240.0)
            // Verify Step 7 actually executed on an active non-closure row (> 3 closure rows) in every world.
            XCTAssertTrue(gpu.rowCapacityUsage.allSatisfy { $0.emitted > 3 })
            var out = state
            gpu.download(into: &out)
            XCTAssertTrue(out.q.allSatisfy(\.isFinite) && out.qd.allSatisfy(\.isFinite))
            for w in 0..<worlds {
                XCTAssertLessThan(closureGap(model: model, state: out, closure: w), 1e-3)
                for k in 0..<qPerWorld {
                    XCTAssertEqual(out.q[w * qPerWorld + k], out.q[k], accuracy: 1e-5)
                }
                for k in 0..<dofPerWorld {
                    XCTAssertEqual(out.qd[w * dofPerWorld + k], out.qd[k], accuracy: 1e-4)
                }
            }
            return (Array(out.q.prefix(qPerWorld)), Array(out.qd.prefix(dofPerWorld)))
        }

        let latency = try runGPU(worlds: 4)
        let throughput = try runGPU(worlds: 20)
        XCTAssertEqual(latency.q.count, throughput.q.count)
        for i in 0..<latency.q.count {
            XCTAssertEqual(latency.q[i], throughput.q[i], accuracy: 1e-5)
        }
        for i in 0..<latency.qd.count {
            XCTAssertEqual(latency.qd[i], throughput.qd[i], accuracy: 1e-4)
        }
    }

    func testTiltedHingedFourBarRestAndRotationInvariance() throws {
        // Stationary closed hinged 4-bar rotated about X to (0, 0.6, 0.8) must stay at rest
        // across ordinary sweep, eigenbasis sweep, and direct solve (small thread kernel path).
        func makeTiltedFourBar(_ axis: F3) -> SteelModel {
            let body = SteelBody(
                mass: 1, inertia: F3(repeating: 1.0 / 48), com: .zero,
                shape: .none, friction: 0, restitution: 0)
            let joints: [SteelJoint] = (0..<3).map { (i: Int) -> SteelJoint in
                let px: Float = i == 0 ? 0 : 0.25
                return SteelJoint(
                    type: .revolute, parent: Int32(i - 1), child: Int32(i),
                    parentAnchor: tr(F3(px, 0, 0)),
                    childAnchor: tr(F3(-0.25, 0, 0)),
                    axis: axis)
            }
            let c = SteelLoopClosure(
                bodyA: -1, bodyB: 2, rA: F3(0.5, 0, 0), rB: F3(0.25, 0, 0),
                lockRotation: false, hingeAxes: (parent: axis, child: axis))
            return SteelModel(
                articulations: [SteelArticulation(bodies: [body, body, body], joints: joints)],
                worlds: 1, gravity: .zero, closures: [c])
        }

        let dt: Float = 1.0 / 1200.0
        for axis in [F3(0, 1, 0), F3(0, 0.6, 0.8)] {
            let model = makeTiltedFourBar(axis)
            var initial = SteelState(model: model)
            initial.q = [-.pi / 2, .pi / 2, .pi / 2]
            XCTAssertLessThan(closureGap(model: model, state: initial), 1e-5)

            for mode in 0...2 {
                var options = SteelOptions()
                options.iterations = 16
                options.closureEigenbasis = mode == 1
                options.closureDirectSolve = mode == 2

                var sCPU = initial
                try SteelCPUSolver(model: model, options: options).stepChecked(&sCPU, dt: dt)
                let maxCPU = sCPU.qd.map(abs).max() ?? 0
                XCTAssertTrue(sCPU.qd.allSatisfy(\.isFinite))
                XCTAssertLessThan(maxCPU, 1e-3, "CPU axis=\(axis) mode=\(mode) peak |qd|=\(maxCPU)")

                if MTLCreateSystemDefaultDevice() != nil {
                    let gpu = try SteelMetalSolver(model: model, options: options)
                    gpu.upload(initial)
                    try gpu.run(steps: 1, dt: dt)
                    var sGPU = initial
                    gpu.download(into: &sGPU)
                    let maxGPU = sGPU.qd.map(abs).max() ?? 0
                    XCTAssertTrue(sGPU.qd.allSatisfy(\.isFinite))
                    XCTAssertLessThan(maxGPU, 1e-3, "Metal axis=\(axis) mode=\(mode) peak |qd|=\(maxGPU)")
                }
            }
        }
    }

    func testTiltedHingedLargeMultiLoopRestCooperativeKernel() throws {
        // 15-DOF mechanism (5 coupled hinged 4-bar bays along +X, n = 15 > 8 -> cooperative
        // 32-lane SIMD-group TG-SRAM kernel) tilted to axis (0, 0.6, 0.8) must stay at rest.
        let axis = F3(0, 0.6, 0.8)
        let bays = 5
        let nBodies = bays * 3
        let body = SteelBody(
            mass: 1, inertia: F3(repeating: 1.0 / 48), com: .zero,
            shape: .none, friction: 0, restitution: 0)
        var joints: [SteelJoint] = []
        var closures: [SteelLoopClosure] = []
        var qInit: [Float] = []
        for bay in 0..<bays {
            let base = bay * 3
            if bay == 0 {
                joints.append(SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    parentAnchor: tr(F3(0, 0, 0)), childAnchor: tr(F3(-0.25, 0, 0)), axis: axis))
                qInit.append(-.pi / 2)
            } else {
                // Attach next bay's crank at the tip of the previous bay's last link (which sits at (0.5*bay, 0, 0)).
                joints.append(SteelJoint(
                    type: .revolute, parent: Int32(base - 1), child: Int32(base),
                    parentAnchor: tr(F3(0.25, 0, 0)), childAnchor: tr(F3(-0.25, 0, 0)), axis: axis))
                qInit.append(-.pi)
            }
            joints.append(SteelJoint(
                type: .revolute, parent: Int32(base), child: Int32(base + 1),
                parentAnchor: tr(F3(0.25, 0, 0)), childAnchor: tr(F3(-0.25, 0, 0)), axis: axis))
            qInit.append(.pi / 2)
            joints.append(SteelJoint(
                type: .revolute, parent: Int32(base + 1), child: Int32(base + 2),
                parentAnchor: tr(F3(0.25, 0, 0)), childAnchor: tr(F3(-0.25, 0, 0)), axis: axis))
            qInit.append(.pi / 2)
            closures.append(SteelLoopClosure(
                bodyA: -1, bodyB: Int32(base + 2),
                rA: F3(Float(bay + 1) * 0.5, 0, 0), rB: F3(0.25, 0, 0),
                lockRotation: false, hingeAxes: (parent: axis, child: axis)))
        }
        let model = SteelModel(
            articulations: [SteelArticulation(bodies: Array(repeating: body, count: nBodies), joints: joints)],
            worlds: 1, gravity: .zero, closures: closures)
        var initial = SteelState(model: model)
        initial.q = qInit
        for c in 0..<closures.count {
            XCTAssertLessThan(closureGap(model: model, state: initial, closure: c), 1e-4)
        }

        let dt: Float = 1.0 / 1200.0
        for direct in [false, true] {
            var options = SteelOptions()
            options.iterations = 16
            options.closureEigenbasis = true
            options.closureDirectSolve = direct

            var sCPU = initial
            try SteelCPUSolver(model: model, options: options).stepChecked(&sCPU, dt: dt)
            let maxCPU = sCPU.qd.map(abs).max() ?? 0
            XCTAssertTrue(sCPU.qd.allSatisfy(\.isFinite))
            XCTAssertLessThan(maxCPU, 1e-3, "CPU 15-DOF direct=\(direct) peak |qd|=\(maxCPU)")

            if MTLCreateSystemDefaultDevice() != nil {
                let gpu = try SteelMetalSolver(model: model, options: options)
                gpu.upload(initial)
                try gpu.run(steps: 1, dt: dt)
                var sGPU = initial
                gpu.download(into: &sGPU)
                let maxGPU = sGPU.qd.map(abs).max() ?? 0
                XCTAssertTrue(sGPU.qd.allSatisfy(\.isFinite))
                XCTAssertLessThan(maxGPU, 1e-3, "Metal 15-DOF direct=\(direct) peak |qd|=\(maxGPU)")
            }
        }
    }

    func testSingleWorldClosureFillMatchesBatchedWithDisabledMiddlePin() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("Metal unavailable") }
        let body = SteelBody(
            mass: 1, inertia: F3(repeating: 0.1), com: .zero,
            shape: .none, friction: 0, restitution: 0)
        let joint = SteelJoint(
            type: .prismatic, parent: -1, child: 0,
            parentAnchor: tr(.zero), childAnchor: tr(.zero), axis: F3(0, 0, 1))
        let slider = SteelArticulation(bodies: [body], joints: [joint])
        var pins = (0..<3).map {
            SteelLoopClosure(bodyA: -1, bodyB: Int32($0), rA: .zero, rB: .zero, lockRotation: false)
        }
        // The skipped block has no row range. The final pin must still be written.
        pins[1].enabled = false
        func run(worlds: Int, direct: Bool) throws -> [Float] {
            let model = SteelModel(
                articulations: [slider, slider, slider], worlds: worlds, gravity: .zero, closures: pins)
            var options = SteelOptions()
            options.closureDirectSolve = direct
            options.closureEigenbasis = true
            options.closureCompliance = 0
            options.closureComplianceSoft = 0
            let gpu = try SteelMetalSolver(model: model, options: options)
            var state = SteelState(model: model)
            for w in 0..<worlds {
                state.qd[3 * w] = 1
                state.qd[3 * w + 1] = 2
                state.qd[3 * w + 2] = -3
            }
            gpu.upload(state)
            try gpu.run(steps: 4, dt: 1.0 / 600.0)
            gpu.download(into: &state)
            return Array(state.q.prefix(3)) + Array(state.qd.prefix(3))
        }
        for direct in [false, true] {
            let single = try run(worlds: 1, direct: direct)
            let batch = try run(worlds: 2, direct: direct)
            XCTAssertEqual(single, batch)
            XCTAssertEqual(single[3], 0, accuracy: 1e-4)
            XCTAssertEqual(single[4], 2, accuracy: 1e-4)
            XCTAssertEqual(single[5], 0, accuracy: 1e-4)
        }
    }

    func testMixedDirectAndIterativeClosuresKeepPinFixedOnCPUAndMetal() throws {
        // Two separate unit-mass Z sliders at the origin: slider 0 has a world point pin
        // (factored by closureDirect), and an unfactored cross-articulation point closure
        // connects slider 0 to slider 1. The cross-articulation closure must see slider 0's
        // constrained response (and refreshed block factor) so the pin stays fixed.
        let body = SteelBody(
            mass: 1, inertia: F3(0.1, 0.1, 0.1), com: .zero,
            shape: .none, friction: 0, restitution: 0)
        let j = SteelJoint(
            type: .prismatic, parent: -1, child: 0,
            parentAnchor: tr(.zero), childAnchor: tr(.zero), axis: F3(0, 0, 1))
        let art0 = SteelArticulation(bodies: [body], joints: [j])
        let art1 = SteelArticulation(bodies: [body], joints: [j])
        let pin0 = SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: false)
        let link01 = SteelLoopClosure(bodyA: 0, bodyB: 1, rA: .zero, rB: .zero, lockRotation: false)

        var options = SteelOptions()
        options.closureDirectSolve = true
        options.closureCompliance = 0
        options.closureComplianceSoft = 0
        options.iterations = 32
        let dt: Float = 1.0 / 240.0

        // Cover both latency parallel sweep (worlds = 1) and throughput fused sweep (worlds = 20).
        for worlds in [1, 20] {
            let model = SteelModel(
                articulations: [art0, art1], worlds: worlds, gravity: .zero,
                closures: [pin0, link01])
            var initial = SteelState(model: model)
            for w in 0..<worlds {
                initial.qd[w * 2 + 0] = 0
                initial.qd[w * 2 + 1] = 1
            }

            if worlds == 1 {
                var sCPU = initial
                try SteelCPUSolver(model: model, options: options).stepChecked(&sCPU, dt: dt)
                XCTAssertLessThan(abs(sCPU.qd[0]), 1e-3, "CPU pin velocity \(sCPU.qd[0])")
                XCTAssertLessThan(abs(sCPU.qd[1]), 1e-3, "CPU coupled slider velocity \(sCPU.qd[1])")
                XCTAssertLessThan(abs(sCPU.q[0]), 1e-5, "CPU pin displacement \(sCPU.q[0])")
            }

            if MTLCreateSystemDefaultDevice() != nil {
                let gpu = try SteelMetalSolver(model: model, options: options)
                gpu.upload(initial)
                try gpu.run(steps: 1, dt: dt)
                var sGPU = initial
                gpu.download(into: &sGPU)
                for w in 0..<worlds {
                    XCTAssertLessThan(abs(sGPU.qd[w * 2 + 0]), 1e-3, "Metal W=\(worlds) pin vel \(sGPU.qd[w * 2])")
                    XCTAssertLessThan(abs(sGPU.qd[w * 2 + 1]), 1e-3, "Metal W=\(worlds) slider1 vel \(sGPU.qd[w * 2 + 1])")
                    XCTAssertLessThan(abs(sGPU.q[w * 2 + 0]), 1e-5, "Metal W=\(worlds) pin disp \(sGPU.q[w * 2])")
                }
            }
        }
    }

    func testNormalizedClosureFractureRespectsPhysicalForceThreshold() throws {
        // Revolute Z joint with world point pin at (L, 0, 0) and applied 10 N*m torque carries
        // physical force 10 / L regardless of row normalization:
        // - L = 2.0 m -> 5 N must survive a 7.5 N threshold.
        // - L = 0.5 m -> 20 N must break a 15 N threshold.
        let cases: [(lever: Float, threshold: Float, shouldBreak: Bool)] = [
            (2.0, 7.5, false),
            (0.5, 15.0, true),
        ]
        let modes: [(eigen: Bool, direct: Bool)] = [
            (true, false),
            (true, true),
        ]
        let dt: Float = 1.0 / 240.0
        for (lever, threshold, shouldBreak) in cases {
            let body = SteelBody(
                mass: 1, inertia: F3(0.1, 0.1, 0.1), com: .zero,
                shape: .none, friction: 0, restitution: 0)
            let j = SteelJoint(
                type: .revolute, parent: -1, child: 0,
                parentAnchor: tr(.zero), childAnchor: tr(.zero), axis: F3(0, 0, 1))
            let pin = SteelLoopClosure(
                bodyA: -1, bodyB: 0,
                rA: F3(lever, 0, 0), rB: F3(lever, 0, 0),
                lockRotation: false,
                fracture: threshold, fractureLinear: true)
            let model = SteelModel(
                articulations: [SteelArticulation(bodies: [body], joints: [j])],
                worlds: 1, gravity: .zero, closures: [pin])
            var initial = SteelState(model: model)
            initial.appliedTau[0] = 10.0

            for (eigen, direct) in modes {
                var options = SteelOptions()
                options.closureEigenbasis = eigen
                options.closureDirectSolve = direct
                options.closureCompliance = 0
                options.closureComplianceSoft = 0
                options.iterations = 32

                let cpu = SteelCPUSolver(model: model, options: options)
                var sCPU = initial
                try cpu.stepChecked(&sCPU, dt: dt)
                XCTAssertEqual(
                    cpu.brokenClosureCount > 0, shouldBreak,
                    "CPU L=\(lever) thr=\(threshold) eigen=\(eigen) direct=\(direct)")

                if MTLCreateSystemDefaultDevice() != nil {
                    let gpu = try SteelMetalSolver(model: model, options: options)
                    gpu.upload(initial)
                    try gpu.run(steps: 1, dt: dt)
                    XCTAssertEqual(
                        gpu.brokenClosureCount > 0, shouldBreak,
                        "Metal L=\(lever) thr=\(threshold) eigen=\(eigen) direct=\(direct)")
                }
            }
        }
    }

    func testDirectClosureVelocityPassRemovesPositionalRecoveryVelocity() throws {
        // Unit-mass Z slider pinned to origin with initial position error q = 0.01 m, qd = 0.
        // With velocityIterations = 4, position correction is integrated from the position pass
        // while the unbiased velocity pass removes artificial positional recovery velocity (qd ~ 0).
        let body = SteelBody(
            mass: 1, inertia: F3(0.1, 0.1, 0.1), com: .zero,
            shape: .none, friction: 0, restitution: 0)
        let j = SteelJoint(
            type: .prismatic, parent: -1, child: 0,
            parentAnchor: tr(.zero), childAnchor: tr(.zero), axis: F3(0, 0, 1))
        let pin = SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: false)
        let model = SteelModel(
            articulations: [SteelArticulation(bodies: [body], joints: [j])],
            worlds: 1, gravity: .zero, closures: [pin])
        var initial = SteelState(model: model)
        initial.q[0] = 0.01

        var options = SteelOptions()
        options.closureDirectSolve = true
        options.closureCompliance = 0
        options.closureComplianceSoft = 0
        options.iterations = 32
        options.velocityIterations = 4
        let dt: Float = 1.0 / 240.0

        var sCPU = initial
        try SteelCPUSolver(model: model, options: options).stepChecked(&sCPU, dt: dt)
        XCTAssertLessThan(sCPU.q[0], 0.009, "CPU position correction not integrated: q=\(sCPU.q[0])")
        XCTAssertLessThan(abs(sCPU.qd[0]), 1e-3, "CPU recovery velocity retained: qd=\(sCPU.qd[0])")

        if MTLCreateSystemDefaultDevice() != nil {
            let gpu = try SteelMetalSolver(model: model, options: options)
            gpu.upload(initial)
            try gpu.run(steps: 1, dt: dt)
            var sGPU = initial
            gpu.download(into: &sGPU)
            XCTAssertLessThan(sGPU.q[0], 0.009, "Metal position correction not integrated: q=\(sGPU.q[0])")
            XCTAssertLessThan(abs(sGPU.qd[0]), 1e-3, "Metal recovery velocity retained: qd=\(sGPU.qd[0])")
            XCTAssertEqual(sGPU.q[0], sCPU.q[0], accuracy: 1e-5)
            XCTAssertEqual(sGPU.qd[0], sCPU.qd[0], accuracy: 1e-4)
        }
    }

    func testPassiveClosedLoopFourBarSleepsAndWakesOnTorque() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let model = makeFourBarModel(worlds: 1, worldOffset: F3(0, 0, 1.0))
        var initial = SteelState(model: model)
        initial.q = [-.pi / 2, .pi / 2, .pi / 2]

        for direct in [false, true] {
            var options = SteelOptions()
            options.closureDirectSolve = direct
            options.sleepEnabled = true
            options.sleepSteps = 8
            options.iterations = 16

            let gpu = try SteelMetalSolver(model: model, options: options)
            gpu.upload(initial)
            try gpu.run(steps: 20, dt: 1.0 / 240.0)
            XCTAssertEqual(gpu.sleepingArticulationCount, 1, "direct=\(direct): passive 4-bar should sleep")
            XCTAssertEqual(gpu.rowCapacityUsage[0].emitted, 0, "direct=\(direct): sleeping closure rows should be skipped")

            // Apply a torque to wake the sleeping closed-loop mechanism.
            var awakeState = initial
            gpu.download(into: &awakeState)
            awakeState.appliedTau[0] = 2.0
            gpu.upload(awakeState)
            try gpu.run(steps: 5, dt: 1.0 / 240.0)
            XCTAssertEqual(gpu.sleepingArticulationCount, 0, "direct=\(direct): 4-bar should wake on applied torque")
            XCTAssertGreaterThanOrEqual(gpu.rowCapacityUsage[0].emitted, 3, "direct=\(direct): closure rows must resume on wake")
            gpu.download(into: &awakeState)
            XCTAssertLessThan(closureGap(model: model, state: awakeState, closure: 0), 1e-3)
        }
    }

    func testCrossArticulationClosureSleepsAndWakesAsSingleIsland() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let body = SteelBody(
            mass: 1, inertia: F3(0.1, 0.1, 0.1), com: .zero,
            shape: .none, friction: 0, restitution: 0)
        let j = SteelJoint(
            type: .prismatic, parent: -1, child: 0,
            parentAnchor: tr(.zero), childAnchor: tr(.zero), axis: F3(0, 0, 1))
        let art0 = SteelArticulation(bodies: [body], joints: [j])
        let art1 = SteelArticulation(bodies: [body], joints: [j])
        let pin0 = SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: false)
        let link01 = SteelLoopClosure(bodyA: 0, bodyB: 1, rA: .zero, rB: .zero, lockRotation: false)
        let model = SteelModel(
            articulations: [art0, art1], worlds: 1, gravity: .zero, closures: [pin0, link01])

        var options = SteelOptions()
        options.closureDirectSolve = true
        options.closureCompliance = 0
        options.closureComplianceSoft = 0
        options.sleepEnabled = true
        options.sleepSteps = 8
        options.iterations = 32

        let gpu = try SteelMetalSolver(model: model, options: options)
        let rest = SteelState(model: model)
        gpu.upload(rest)
        try gpu.run(steps: 20, dt: 1.0 / 240.0)
        XCTAssertEqual(gpu.sleepingArticulationCount, 2, "Both linked sliders should sleep together")
        XCTAssertEqual(gpu.rowCapacityUsage[0].emitted, 0, "Sleeping closures should emit zero rows")

        // Apply force only to slider 1; cross-articulation closure must wake slider 0 too and keep pin fixed.
        var kicked = rest
        kicked.appliedTau[1] = 5.0
        gpu.upload(kicked)
        try gpu.run(steps: 5, dt: 1.0 / 240.0)
        XCTAssertEqual(gpu.sleepingArticulationCount, 0, "Both sliders in closure island must wake together")
        gpu.download(into: &kicked)
        XCTAssertLessThan(abs(kicked.q[0]), 1e-4, "World pin must remain fixed when island wakes")
    }

    func testMisalignedClosureStaysAwakeUntilGapCloses() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let body = SteelBody(
            mass: 1, inertia: F3(0.1, 0.1, 0.1), com: .zero,
            shape: .none, friction: 0, restitution: 0)
        let freeJoint = SteelJoint(
            type: .free, parent: -1, child: 0,
            parentAnchor: tr(.zero), childAnchor: tr(.zero), axis: F3(0, 0, 1))

        // 1. Positional misalignment on a world pin with sleepSteps = 1.
        let pin = SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: false)
        let pinModel = SteelModel(
            articulations: [SteelArticulation(bodies: [body], joints: [freeJoint])],
            worlds: 1, gravity: .zero, closures: [pin])
        var pinInit = SteelState(model: pinModel)
        pinInit.q[0] = 0.05  // 5 cm offset at rest

        // 2. Orientation misalignment on a world weld with sleepSteps = 1.
        let weld = SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: true)
        let weldModel = SteelModel(
            articulations: [SteelArticulation(bodies: [body], joints: [freeJoint])],
            worlds: 1, gravity: .zero, closures: [weld])
        var weldInit = SteelState(model: weldModel)
        let halfAngle: Float = 0.1  // 0.2 rad about Z
        weldInit.q[5] = sin(halfAngle)
        weldInit.q[6] = cos(halfAngle)

        for direct in [false, true] {
            var options = SteelOptions()
            options.closureDirectSolve = direct
            options.closureCompliance = 0
            options.closureComplianceSoft = 0
            options.sleepEnabled = true
            options.sleepSteps = 1
            options.iterations = 32
            options.velocityIterations = 4

            // Pin positional gap must stay awake and shrink on step 1, then eventually sleep.
            let pinGPU = try SteelMetalSolver(model: pinModel, options: options)
            pinGPU.upload(pinInit)
            try pinGPU.run(steps: 1, dt: 1.0 / 240.0)
            XCTAssertEqual(pinGPU.sleepingArticulationCount, 0, "direct=\(direct): misaligned pin must not sleep on step 1")
            XCTAssertGreaterThanOrEqual(pinGPU.rowCapacityUsage[0].emitted, 3)
            var after1 = pinInit
            pinGPU.download(into: &after1)
            XCTAssertLessThan(closureGap(model: pinModel, state: after1, closure: 0), 0.049,
                              "direct=\(direct): pin gap must decrease on step 1")

            try pinGPU.run(steps: 80, dt: 1.0 / 240.0)
            var settled = pinInit
            pinGPU.download(into: &settled)
            XCTAssertLessThan(closureGap(model: pinModel, state: settled, closure: 0), 1e-3)
            XCTAssertEqual(pinGPU.sleepingArticulationCount, 1, "direct=\(direct): aligned pin should sleep once settled")
            XCTAssertEqual(pinGPU.rowCapacityUsage[0].emitted, 0)

            // Weld orientation error must also veto sleep on step 1 and decrease.
            let weldGPU = try SteelMetalSolver(model: weldModel, options: options)
            weldGPU.upload(weldInit)
            try weldGPU.run(steps: 1, dt: 1.0 / 240.0)
            XCTAssertEqual(weldGPU.sleepingArticulationCount, 0, "direct=\(direct): misaligned weld must not sleep on step 1")
            var weldAfter1 = weldInit
            weldGPU.download(into: &weldAfter1)
            XCTAssertLessThan(abs(weldAfter1.q[5]), sin(halfAngle) * 0.99,
                              "direct=\(direct): weld orientation error must decrease on step 1")
        }
    }

    func testClosureAgainstStationaryFixedBoundarySkipsRowsWhenAsleepAndResumesOnWake() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let body = SteelBody(
            mass: 1, inertia: F3(0.1, 0.1, 0.1), com: .zero,
            shape: .none, friction: 0, restitution: 0)
        let fixedJoint = SteelJoint(
            type: .fixed, parent: -1, child: 0,
            parentAnchor: tr(.zero), childAnchor: tr(.zero), axis: F3(0, 0, 1))
        let sliderJoint = SteelJoint(
            type: .prismatic, parent: -1, child: 0,
            parentAnchor: tr(.zero), childAnchor: tr(.zero), axis: F3(0, 0, 1))
        let fixedArt = SteelArticulation(bodies: [body], joints: [fixedJoint])
        let dynArt = SteelArticulation(bodies: [body], joints: [sliderJoint])
        let pin = SteelLoopClosure(bodyA: 0, bodyB: 1, rA: .zero, rB: .zero, lockRotation: false)
        let model = SteelModel(
            articulations: [fixedArt, dynArt], worlds: 1, gravity: .zero, closures: [pin])

        for direct in [false, true] {
            var options = SteelOptions()
            options.closureDirectSolve = direct
            options.closureCompliance = 0
            options.closureComplianceSoft = 0
            options.sleepEnabled = true
            options.sleepSteps = 8
            options.iterations = 32

            let gpu = try SteelMetalSolver(model: model, options: options)
            let rest = SteelState(model: model)
            gpu.upload(rest)
            try gpu.run(steps: 20, dt: 1.0 / 240.0)
            XCTAssertEqual(gpu.sleepingArticulationCount, 1, "direct=\(direct): dynamic endpoint should sleep")
            XCTAssertEqual(gpu.rowCapacityUsage[0].emitted, 0,
                           "direct=\(direct): closure against stationary fixed boundary should skip rows when asleep")

            var kicked = rest
            kicked.appliedTau[0] = 5.0
            gpu.upload(kicked)
            try gpu.run(steps: 5, dt: 1.0 / 240.0)
            XCTAssertEqual(gpu.sleepingArticulationCount, 0, "direct=\(direct): dynamic endpoint should wake on torque")
            XCTAssertGreaterThanOrEqual(gpu.rowCapacityUsage[0].emitted, 3,
                                        "direct=\(direct): closure rows must resume on wake")
            gpu.download(into: &kicked)
            XCTAssertLessThan(closureGap(model: model, state: kicked, closure: 0), 1e-3)
        }
    }

    func testDrivenSpeedLimitOnLoopedArticulationMatchesCPUAndMetal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        for worlds in [1, 20] {
            var model = makeFourBarModel(worlds: worlds)
            for w in 0..<worlds {
                let d0 = w * 3
                model.targetKe[d0] = 200
                model.targetKd[d0] = 5
                model.effortLimit[d0] = 50
                model.velocityLimit[d0] = 0.5
            }
            var initial = SteelState(model: model)
            for w in 0..<worlds {
                let d0 = w * 3
                initial.q[d0] = -.pi / 3
                initial.q[d0 + 1] = .pi / 3
                initial.q[d0 + 2] = 2 * .pi / 3
                initial.targetPos[d0] = -.pi / 3 + 0.5
            }
            var options = SteelOptions()
            options.closureDirectSolve = true
            options.fuseJointVelocityLimits = true
            options.iterations = 1
            options.velocityIterations = 0
            options.closureExtraIterations = 0

            let dt: Float = 1.0 / 240.0
            let cpu = SteelCPUSolver(model: model, options: options)
            var cpuState = initial
            try cpu.stepChecked(&cpuState, dt: dt)

            let gpu = try SteelMetalSolver(model: model, options: options)
            gpu.upload(initial)
            try gpu.run(steps: 1, dt: dt)
            var gpuState = initial
            gpu.download(into: &gpuState)

            for w in 0..<worlds {
                let d0 = w * 3
                XCTAssertLessThanOrEqual(abs(cpuState.qd[d0]), 0.52, "CPU drive speed exceeded limit (W=\(worlds))")
                XCTAssertLessThanOrEqual(abs(gpuState.qd[d0]), 0.52, "Metal drive speed exceeded limit (W=\(worlds))")
                for k in 0..<3 {
                    XCTAssertEqual(
                        gpuState.qd[d0 + k], cpuState.qd[d0 + k], accuracy: 2e-3,
                        "CPU vs Metal qd mismatch at world \(w) dof \(k) (W=\(worlds))")
                }
            }
        }
    }

    func testRetargetedGraspSlotWorksWithClosureDirectSolve() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let body = SteelBody(
            mass: 1, inertia: F3(0.02, 0.02, 0.02), com: .zero,
            shape: .none, friction: 0, restitution: 0)
        let free0 = SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: tr(.zero), childAnchor: tr(.zero), axis: F3(0, 0, 1))
        let free1 = SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: tr(.zero), childAnchor: tr(.zero), axis: F3(0, 0, 1))
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: [body], joints: [free0]),
                            SteelArticulation(bodies: [body], joints: [free1])],
            worlds: 1, gravity: F3(0, 0, -9.81))
        let slots = model.reserveGraspSlots(1, placeholder: 0)
        let slot = slots.lowerBound
        XCTAssertNil(SteelClosureDirectModelPlan.build(for: model),
                     "retargetable grasp slots must stay on the iterative path")

        var options = SteelOptions()
        options.closureDirectSolve = true
        options.iterations = 16
        let gpu = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        state.q[2] = 1.0
        state.q[9] = 1.0
        gpu.upload(state)

        // Bind to body 1 (not the placeholder body 0) and verify hold is enforced.
        gpu.setGrasp(slot: slot, body: 1, localAnchor: .zero, worldAnchor: F3(0, 0, 1.0),
                     restRotation: Quat(real: 1, imag: .zero))
        try gpu.run(steps: 10, dt: 1.0 / 240.0)
        gpu.download(into: &state)
        XCTAssertEqual(state.q[9], 1.0, accuracy: 2e-2, "body 1 should be held at z=1.0")
        XCTAssertLessThan(state.q[2], 0.995, "unheld body 0 should fall under gravity")

        // Release and rebind to body 0 at its current height.
        gpu.releaseGrasp(slot: slot)
        let z0 = state.q[2]
        gpu.setGrasp(slot: slot, body: 0, localAnchor: .zero, worldAnchor: F3(0, 0, z0),
                     restRotation: Quat(real: 1, imag: .zero))
        try gpu.run(steps: 10, dt: 1.0 / 240.0)
        gpu.download(into: &state)
        XCTAssertEqual(state.q[2], z0, accuracy: 2e-2, "retargeted body 0 should be held")
    }

    func testBackwardTapeRejectsEigenbasisAndCrossArticulationDirectClosures() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let body = SteelBody(mass: 1, inertia: F3(0.1, 0.1, 0.1), com: .zero, shape: .none, friction: 0, restitution: 0)
        let j0 = SteelJoint(type: .prismatic, parent: -1, child: 0, parentAnchor: tr(.zero), childAnchor: tr(.zero), axis: F3(0, 0, 1))
        let j1 = SteelJoint(type: .prismatic, parent: -1, child: 0, parentAnchor: tr(.zero), childAnchor: tr(.zero), axis: F3(0, 0, 1))
        let pin = SteelLoopClosure(bodyA: 0, bodyB: 1, rA: .zero, rB: .zero, lockRotation: false)
        let model = SteelModel(
            articulations: [SteelArticulation(bodies: [body], joints: [j0]),
                            SteelArticulation(bodies: [body], joints: [j1])],
            worlds: 1, gravity: .zero, closures: [pin])

        for (eigen, direct) in [(true, false), (false, true)] {
            var options = SteelOptions()
            options.closureEigenbasis = eigen
            options.closureDirectSolve = direct
            options.iterations = 4
            let resident = try SteelResidentSolver(
                model: model, initialState: SteelState(model: model), options: options)
            XCTAssertThrowsError(try SteelBackwardTape(resident: resident)) { error in
                XCTAssertTrue(error is SteelConfigurationError, "expected SteelConfigurationError, got \(error)")
            }
        }
    }

    func testMixedDirectAndIterativeClosuresLowIterationsCPUParity() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1.0 / 48), com: .zero, shape: .none, friction: 0, restitution: 0)
        let fourBarJoints = (0..<3).map { i in
            SteelJoint(type: .revolute, parent: i - 1, child: i,
                       parentAnchor: tr(F3(i == 0 ? 0 : 0.25, 0, 0)),
                       childAnchor: tr(F3(-0.25, 0, 0)), axis: F3(0, 1, 0))
        }
        let sliderJoint = SteelJoint(
            type: .prismatic, parent: -1, child: 0,
            parentAnchor: tr(F3(0.25, 0, 0)), childAnchor: tr(.zero), axis: F3(1, 0, 0))
        let loopClosure = SteelLoopClosure(bodyA: -1, bodyB: 2, rA: F3(0.5, 0, 0), rB: F3(0.25, 0, 0), lockRotation: false)
        let crossClosure = SteelLoopClosure(bodyA: 0, bodyB: 3, rA: F3(0.25, 0, 0), rB: .zero, lockRotation: false)
        let model = SteelModel(
            articulations: [SteelArticulation(bodies: [body, body, body], joints: fourBarJoints),
                            SteelArticulation(bodies: [body], joints: [sliderJoint])],
            worlds: 1, gravity: .zero, closures: [loopClosure, crossClosure])

        var initial = SteelState(model: model)
        initial.q = [-.pi / 2, .pi / 2, .pi / 2, 0]
        initial.appliedTau = [0, 0, 0, 2.0]

        var options = SteelOptions()
        options.closureDirectSolve = true
        options.iterations = 2
        options.velocityIterations = 0
        options.closureExtraIterations = 0

        let dt: Float = 1.0 / 240.0
        let cpu = SteelCPUSolver(model: model, options: options)
        var cpuState = initial
        try cpu.stepChecked(&cpuState, dt: dt)

        let gpu = try SteelMetalSolver(model: model, options: options)
        gpu.upload(initial)
        try gpu.run(steps: 1, dt: dt)
        var gpuState = initial
        gpu.download(into: &gpuState)

        for d in 0..<model.dofCount {
            XCTAssertEqual(gpuState.qd[d], cpuState.qd[d], accuracy: 5e-3,
                           "mixed closure low-iteration CPU vs Metal mismatch at dof \(d)")
        }
    }

    func testShiftedFactorizationOnNearSingularSystem() throws {
        // 2x2 near-singular K = [[1, 0.99999], [0.99999, 1]] (second pivot ~2e-5 < 1e-4 floor).
        let plan = SteelClosureDirectPlan(parent: [-1, 0], supports: [[0, 1]])
        let k00: Float = 1.0, k10: Float = 0.99999, k11: Float = 1.0
        let ha = plan.extractAncestorH(from: [k00, k10, k10, k11])
        let assembled = plan.assemble(ha: ha, scaledJ: [[]], rowCounts: [0])
        let shift: Float = 1e-3
        let (L, _, shifted) = plan.factor(assembledK: assembled, pivotFloor: 1e-4, pivotShift: shift)
        XCTAssertTrue(shifted, "near-singular 2x2 matrix must trigger shifted refactorization")

        let bOrig: [Float] = [1.0, -0.5]
        var xPerm = (0..<2).map { bOrig[Int(plan.perm[$0])] }
        plan.trisolve(L: L, x: &xPerm)
        var xOrig = [Float](repeating: 0, count: 2)
        for i in 0..<2 { xOrig[Int(plan.perm[i])] = xPerm[i] }

        // Residual against shifted matrix (K + shift * diag(K)) * x == b (cond ~ 1e3 in float32).
        let r0 = (k00 * (1 + shift)) * xOrig[0] + k10 * xOrig[1] - bOrig[0]
        let r1 = k10 * xOrig[0] + (k11 * (1 + shift)) * xOrig[1] - bOrig[1]
        XCTAssertLessThan(max(abs(r0), abs(r1)), 5e-4)
    }

    func testPrescribedBodyWithWorldClosureExcludedFromDirectPlan() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        var body = SteelBody(mass: 1, inertia: F3(0.1, 0.1, 0.1), com: .zero, shape: .none, friction: 0, restitution: 0)
        body.kinematic = true
        let joint = SteelJoint(type: .prismatic, parent: -1, child: 0, parentAnchor: tr(.zero), childAnchor: tr(.zero), axis: F3(1, 0, 0))
        let closure = SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: false)
        let model = SteelModel(
            articulations: [SteelArticulation(bodies: [body], joints: [joint])],
            worlds: 1, gravity: .zero, closures: [closure])
        XCTAssertNil(SteelClosureDirectModelPlan.build(for: model),
                     "prescribed/kinematic articulations must be excluded from direct closure plan")

        var options = SteelOptions()
        options.closureDirectSolve = true
        options.iterations = 8
        var initial = SteelState(model: model)
        initial.qd = [0.25]

        let cpu = SteelCPUSolver(model: model, options: options)
        var cpuState = initial
        try cpu.stepChecked(&cpuState, dt: 1.0 / 240.0)
        XCTAssertEqual(cpuState.qd[0], 0.25, accuracy: 1e-5)

        let gpu = try SteelMetalSolver(model: model, options: options)
        gpu.upload(initial)
        try gpu.run(steps: 1, dt: 1.0 / 240.0)
        var gpuState = initial
        gpu.download(into: &gpuState)
        XCTAssertEqual(gpuState.qd[0], 0.25, accuracy: 1e-5)
    }

    func testCableClosuresExcludedFromDirectPlanAndPreserveCompliance() throws {
        // Both world-anchored and same-articulation cable closures carry physical compliance;
        // direct closure factorization must skip them (while still factoring rigid closures on
        // other articulations) so enabling closureDirectSolve preserves authored cable stiffness.
        let L: Float = 0.2
        let m: Float = 0.5
        let I = F3(repeating: 0.005)
        let body = SteelBody(mass: m, inertia: I, com: .zero, shape: .none, friction: 0, restitution: 0)

        // Articulation 0: single body on a vertical prismatic joint tethered to the world by a soft cable closure.
        let slider = SteelArticulation(
            bodies: [body],
            joints: [SteelJoint(
                type: .prismatic, parent: -1, child: 0,
                parentAnchor: tr(F3(0, 0, 1.0)), childAnchor: tr(.zero), axis: F3(0, 0, 1))])
        var worldCableClosure = SteelLoopClosure(
            bodyA: -1, bodyB: 0, rA: F3(0, 0, 1.0), rB: .zero, lockRotation: true)
        worldCableClosure.cable = SteelCableClosure(
            stiffness: [40, 40, 40, 10, 10, 10],
            damping: [1, 1, 1, 0.2, 0.2, 0.2])

        // Articulation 1: 2-link chain closed back to its own root link by a same-articulation compliant cable closure.
        let j10 = SteelJoint(
            type: .revolute, parent: -1, child: 0,
            parentAnchor: tr(F3(1.0, 0, 1.0)), childAnchor: tr(F3(-L * 0.5, 0, 0)), axis: F3(0, 1, 0))
        let j11 = SteelJoint(
            type: .revolute, parent: 0, child: 1,
            parentAnchor: tr(F3(L * 0.5, 0, 0)), childAnchor: tr(F3(-L * 0.5, 0, 0)), axis: F3(0, 1, 0))
        let ringArt = SteelArticulation(bodies: [body, body], joints: [j10, j11])
        var sameArtCableClosure = SteelLoopClosure(
            bodyA: 1, bodyB: 2, rA: F3(-L * 0.5, 0, 0), rB: F3(L * 0.5, 0, 0), lockRotation: true)
        sameArtCableClosure.cable = SteelCableClosure(
            stiffness: [40, 40, 40, 10, 10, 10],
            damping: [1, 1, 1, 0.2, 0.2, 0.2])

        let cableOnlyModel = SteelModel(
            articulations: [slider, ringArt],
            worlds: 1,
            gravity: F3(0, 0, -9.81),
            closures: [worldCableClosure, sameArtCableClosure])
        XCTAssertNil(
            SteelClosureDirectModelPlan.build(for: cableOnlyModel),
            "World-anchored and same-articulation cable closures must be excluded from direct closure plans")

        // Also check mixed model (cable closures + rigid world-anchored 4-bar closure):
        // rigid closure is factored, cable closures stay on the iterative block path.
        let rigidArt = SteelArticulation(
            bodies: Array(repeating: SteelBody(mass: 1, inertia: F3(repeating: 1.0 / 48), com: .zero, shape: .none, friction: 0, restitution: 0), count: 3),
            joints: [
                SteelJoint(type: .revolute, parent: -1, child: 0, parentAnchor: tr(F3(2.5, 0, 1.0)), childAnchor: tr(F3(-0.25, 0, 0)), axis: F3(0, 1, 0)),
                SteelJoint(type: .revolute, parent: 0, child: 1, parentAnchor: tr(F3(0.25, 0, 0)), childAnchor: tr(F3(-0.25, 0, 0)), axis: F3(0, 1, 0)),
                SteelJoint(type: .revolute, parent: 1, child: 2, parentAnchor: tr(F3(0.25, 0, 0)), childAnchor: tr(F3(-0.25, 0, 0)), axis: F3(0, 1, 0)),
            ])
        let rigidClosure = SteelLoopClosure(bodyA: -1, bodyB: 5, rA: F3(3.0, 0, 1.0), rB: F3(0.25, 0, 0), lockRotation: false)
        let mixedModel = SteelModel(
            articulations: [slider, ringArt, rigidArt],
            worlds: 1,
            gravity: F3(0, 0, -9.81),
            closures: [worldCableClosure, sameArtCableClosure, rigidClosure])
        let mixedPlan = try XCTUnwrap(SteelClosureDirectModelPlan.build(for: mixedModel))
        XCTAssertEqual(mixedPlan.isFactoredClosure, [false, false, true])

        // Step the compliant cable model with closureDirectSolve = false vs true on CPU and Metal:
        // both must agree and visibly sag under gravity (~m*g/k = 0.5*9.81/40 ~= 0.12 m, not rigid 0).
        var initial = SteelState(model: cableOnlyModel)
        initial.q = [0, 0, 0]
        let dt: Float = 1.0 / 240.0
        var optDirect = SteelOptions()
        optDirect.closureDirectSolve = true
        optDirect.iterations = 10
        var optIter = optDirect
        optIter.closureDirectSolve = false

        let cpuIter = SteelCPUSolver(model: cableOnlyModel, options: optIter)
        let cpuDirect = SteelCPUSolver(model: cableOnlyModel, options: optDirect)
        var sCpuIter = initial
        var sCpuDirect = initial
        for _ in 0..<40 {
            try cpuIter.stepChecked(&sCpuIter, dt: dt)
            try cpuDirect.stepChecked(&sCpuDirect, dt: dt)
        }
        // Slider should visibly sag downward under gravity rather than lock rigidly near 0.
        XCTAssertLessThan(sCpuDirect.q[0], -0.02, "Compliant cable closure must preserve authored stiffness")
        for i in 0..<sCpuIter.q.count {
            XCTAssertEqual(sCpuDirect.q[i], sCpuIter.q[i], accuracy: 1e-5)
        }

        if MTLCreateSystemDefaultDevice() != nil {
            let gpuDirect = try SteelMetalSolver(model: cableOnlyModel, options: optDirect)
            XCTAssertNil(gpuDirect.closureDirect)
            gpuDirect.upload(initial)
            try gpuDirect.run(steps: 40, dt: dt)
            var sGpuDirect = initial
            gpuDirect.download(into: &sGpuDirect)
            XCTAssertLessThan(sGpuDirect.q[0], -0.02)
            for i in 0..<sCpuDirect.q.count {
                XCTAssertEqual(sGpuDirect.q[i], sCpuDirect.q[i], accuracy: 1e-4)
            }
        }
    }

    func testClosureDirectPivotFloorControlsShiftedRefactorizationCPUAndMetal() throws {
        // In a 3-DOF 4-bar linkage with 2 active planar closure rows, K = H + J_c^T W J_c has a 1-DOF
        // unconstrained nullspace mode whose Schur-complement pivot ratio against diag(K) scales with
        // closureDirectEps. With eps = 1e-3, the unconstrained pivot ratio sits well above 1e-5 and
        // well below 5e-2, so varying closureDirectPivotFloor crosses the shift threshold cleanly on
        // BOTH CPU and Metal.
        let model = makeFourBarModel(worlds: 1, worldOffset: F3(0, 0, 1.0))
        var initial = SteelState(model: model)
        // Closed square pose: Gram matrix eigenvalues are well-separated (0.75 vs 0.25) so CPU/Metal eigenbases match.
        initial.q = [-.pi / 2, .pi / 2, .pi / 2]
        initial.appliedTau = [2.5, 0, 0]

        var optsLow = SteelOptions()
        optsLow.closureDirectSolve = true
        optsLow.closureDirectEps = 1.0e-3
        optsLow.closureDirectRefinements = 0 // single solve makes shifted K + shift*diag(K) unmistakably distinct
        optsLow.closureDirectPivotShift = 0.2
        optsLow.closureDirectPivotFloor = 1.0e-5
        optsLow.iterations = 4

        var optsHigh = optsLow
        optsHigh.closureDirectPivotFloor = 0.05

        let dt: Float = 1.0 / 240.0
        let cpuLow = SteelCPUSolver(model: model, options: optsLow)
        let cpuHigh = SteelCPUSolver(model: model, options: optsHigh)
        var sCpuLow = initial
        var sCpuHigh = initial
        try cpuLow.stepChecked(&sCpuLow, dt: dt)
        try cpuHigh.stepChecked(&sCpuHigh, dt: dt)

        let cpuDiff = zip(sCpuLow.qd, sCpuHigh.qd).map { abs($0 - $1) }.max() ?? 0
        XCTAssertGreaterThan(
            cpuDiff, 1e-3,
            "Raising closureDirectPivotFloor past the nullspace pivot ratio must trigger shifted refactorization on CPU")

        if MTLCreateSystemDefaultDevice() != nil {
            let gpuLow = try SteelMetalSolver(model: model, options: optsLow)
            let gpuHigh = try SteelMetalSolver(model: model, options: optsHigh)
            var sGpuLow = initial
            var sGpuHigh = initial
            gpuLow.upload(sGpuLow)
            gpuHigh.upload(sGpuHigh)
            try gpuLow.run(steps: 1, dt: dt)
            try gpuHigh.run(steps: 1, dt: dt)
            gpuLow.download(into: &sGpuLow)
            gpuHigh.download(into: &sGpuHigh)

            let gpuDiff = zip(sGpuLow.qd, sGpuHigh.qd).map { abs($0 - $1) }.max() ?? 0
            XCTAssertGreaterThan(
                gpuDiff, 1e-3,
                "Raising closureDirectPivotFloor past the nullspace pivot ratio must trigger shifted refactorization on Metal")

            for d in 0..<model.dofCount {
                XCTAssertEqual(sGpuLow.qd[d], sCpuLow.qd[d], accuracy: 1e-4, "low floor CPU/Metal mismatch at dof \(d)")
                XCTAssertEqual(sGpuHigh.qd[d], sCpuHigh.qd[d], accuracy: 1e-4, "high floor CPU/Metal mismatch at dof \(d)")
            }

            // Validation: floor >= shift and negative floor must be rejected.
            var badEqual = optsLow
            badEqual.closureDirectPivotFloor = badEqual.closureDirectPivotShift
            XCTAssertThrowsError(try SteelMetalSolver(model: model, options: badEqual))

            var badNeg = optsLow
            badNeg.closureDirectPivotFloor = -1e-4
            XCTAssertThrowsError(try SteelMetalSolver(model: model, options: badNeg))
        }
    }
}

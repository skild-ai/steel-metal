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
        let j0 = SteelJoint(
            type: .revolute, parent: -1, child: 0,
            parentAnchor: tr(worldOffset),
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
            cpuOrigin.step(&sOrigin, dt: 1.0 / 240.0)
            cpuFar.step(&sCPU, dt: 1.0 / 240.0)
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
        for _ in 0..<10 { cpu.step(&sCPU, dt: 1.0 / 240.0) }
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
            cpuDirect.step(&sDirect, dt: 1.0 / 240.0)
            cpuPGS.step(&sPGS, dt: 1.0 / 240.0)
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
        for _ in 0..<30 { cpu.step(&sCPU, dt: 1.0 / 240.0) }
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
        for _ in 0..<60 { cpu.step(&sCPU, dt: 1.0 / 240.0) }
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
}

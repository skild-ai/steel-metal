// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Collision
import Foundation
import Metal
import Scene
@testable import Solver
import XCTest
import simd

/// Targeted GPU regression tests covering the Pass 1-4 solver and collision optimizations:
/// - RodTree DFS pre-order flag (`FC_ROD_HAS_DFS_ORDER` vs BFS-interleaved branched tree),
///   chunked propagation, colored 2-body PGS, and parallel integration.
/// - RodTree twisted self-contacting cable stability with Nesterov momentum (plectoneme regime).
/// - ClosureDirect TG-SRAM staging (`useTG` bit 4), 2D root supernode Cholesky, level-parallel
///   supernodal trisolve, `steel_response` `artClosureRep` skip + `firstTangent` sparse back-solve,
///   `steel_dynamics_tg` level-parallel RNEA/CRBA + 1-joint fast path, and `steel_publish_motion`
///   sparse-group depth fix.
/// - Parallel tiled `steel_solve_plan` (`colorGroups == 8` across the 256-row tile boundary)
///   and `steel_gs_solve` parallel warm-start / `STEEL_SOLVE_FENCE`.
/// - BroadPhase cheap-before-exclusion filtering (`bpPairAllowedCheap` + `bpPairExcluded`) and
///   32-thread `np_collide_pairs_solo` dispatch.
/// - Batched frame controller stepping in `ResidentStepper.advanceFrame`.
final class SteelPerfPass4RegressionTests: XCTestCase {
    private func tr(_ p: F3) -> Transform {
        Transform(position: p, rotation: Quat(real: 1, imag: .zero))
    }

    // MARK: - 1. RodTree DFS vs BFS-interleaved branched tree equivalence

    func testRodTreeBFSInterleavedBranchMatchesDFSAndCPU() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }

        // Build a 7-segment Y-junction cable in two equivalent topological orders:
        //   stem: 0 -> 1 -> 2, left branch: 2 -> 3 -> 4, right branch: 2 -> 5 -> 6.
        // DFS order (0,1,2,3,4,5,6) satisfies FC_ROD_HAS_DFS_ORDER == 1;
        // BFS-interleaved order (0,1,2,3,5,4,6) interleaves branch nodes so FC_ROD_HAS_DFS_ORDER == 0.
        let segLen: Float = 0.08
        let radius: Float = 0.012
        let mass: Float = 0.04
        let I = F3(1e-4, 1e-4, 1e-4)

        func makeBranchModel(bfsInterleaved: Bool) -> (model: SteelModel, perm: [Int]) {
            // Canonical node list: 0(root), 1(stem), 2(junction), 3(L0), 4(L1), 5(R0), 6(R1)
            let order = bfsInterleaved ? [0, 1, 2, 3, 5, 4, 6] : [0, 1, 2, 3, 4, 5, 6]
            var indexOf = [Int: Int]()
            for (newIdx, oldIdx) in order.enumerated() { indexOf[oldIdx] = newIdx }

            let canonicalParents = [-1, 0, 1, 2, 3, 2, 5]
            let canonicalChildOffsets: [F3] = [
                F3(0, 0, 0.35),
                F3(segLen, 0, 0),
                F3(segLen, 0, 0),
                F3(segLen * 0.7, segLen * 0.7, 0),
                F3(segLen, 0, 0),
                F3(segLen * 0.7, -segLen * 0.7, 0),
                F3(segLen, 0, 0),
            ]

            var bodies: [SteelBody] = []
            var joints: [SteelJoint] = []
            for (newIdx, oldIdx) in order.enumerated() {
                let b = SteelBody(
                    mass: mass, inertia: I, com: .zero,
                    shape: .capsule(radius: radius, halfLength: segLen * 0.45),
                    friction: 0.5, restitution: 0)
                bodies.append(b)
                let oldParent = canonicalParents[oldIdx]
                let newParent: Int32 = oldParent < 0 ? -1 : Int32(indexOf[oldParent]!)
                var j = SteelJoint(
                    type: oldParent < 0 ? .fixed : .cable,
                    parent: newParent, child: Int32(newIdx),
                    parentAnchor: tr(canonicalChildOffsets[oldIdx]),
                    childAnchor: .identity)
                if oldParent >= 0 {
                    j.cableInextensible = true
                    j.cableStiffness = [0, 0, 0, 0.08, 0.08, 0.06]
                    j.cableDamping = [0, 0, 0, 0.004, 0.004, 0.003]
                }
                joints.append(j)
            }
            var model = SteelModel(
                articulations: [SteelArticulation(bodies: bodies, joints: joints)],
                worlds: 1, gravity: F3(0, 0, -9.81))
            model.groundFriction = 0.5
            return (model, order)
        }

        var options = SteelOptions()
        options.iterations = 8
        options.contactWarmStart = true
        let config = SteelSolverConfiguration(solveMode: .serial, articulatedContactResponse: .propagation)
        let dt: Float = 1.0 / 120.0
        let steps = 40

        let (dfsModel, _) = makeBranchModel(bfsInterleaved: false)
        let (bfsModel, bfsOrder) = makeBranchModel(bfsInterleaved: true)

        let dfsGPU = try SteelMetalSolver(
            model: dfsModel, options: options, configuration: config,
            capacity: SteelCapacity(maxRowsPerWorld: 512, maxContactPairsPerWorld: 128))
        let bfsGPU = try SteelMetalSolver(
            model: bfsModel, options: options, configuration: config,
            capacity: SteelCapacity(maxRowsPerWorld: 512, maxContactPairsPerWorld: 128))
        let dfsCPU = try SteelCPUSolver(
            model: dfsModel, options: options, configuration: config,
            capacity: SteelCapacity(maxRowsPerWorld: 512, maxContactPairsPerWorld: 128))

        XCTAssertNotNil(dfsGPU.rodTree, "DFS cable Y-junction should engage SteelMetalRodTree")
        XCTAssertNotNil(bfsGPU.rodTree, "BFS-interleaved cable Y-junction should engage SteelMetalRodTree")

        var sDFS = SteelState(model: dfsModel)
        var sBFS = SteelState(model: bfsModel)
        var sCPU = SteelState(model: dfsModel)
        dfsGPU.upload(sDFS)
        bfsGPU.upload(sBFS)
        try dfsGPU.run(steps: steps, dt: dt)
        try bfsGPU.run(steps: steps, dt: dt)
        for _ in 0..<steps { try dfsCPU.stepChecked(&sCPU, dt: dt) }
        dfsGPU.download(into: &sDFS)
        bfsGPU.download(into: &sBFS)

        let pDFS = dfsCPU.worldBodyStates(sDFS)
        let pCPU = dfsCPU.worldBodyStates(sCPU)
        let bfsCPU = try SteelCPUSolver(model: bfsModel, options: options, configuration: config)
        let pBFS = bfsCPU.worldBodyStates(sBFS)

        // Ensure cable actually drooped under gravity
        XCTAssertLessThan(pDFS[4].pose.position.z, 0.30, "DFS branch tip should droop under gravity")
        for (newIdx, oldIdx) in bfsOrder.enumerated() {
            let posDFS = pDFS[oldIdx].pose.position
            let posBFS = pBFS[newIdx].pose.position
            let posCPU = pCPU[oldIdx].pose.position
            XCTAssertTrue(posDFS.x.isFinite && posDFS.y.isFinite && posDFS.z.isFinite)
            XCTAssertTrue(posBFS.x.isFinite && posBFS.y.isFinite && posBFS.z.isFinite)
            XCTAssertLessThan(
                simd_distance(posDFS, posBFS), 1e-4,
                "BFS-interleaved RodTree node \(newIdx) (canonical \(oldIdx)) diverged from DFS order")
            XCTAssertLessThan(
                simd_distance(posDFS, posCPU), 2e-3,
                "RodTree GPU node \(oldIdx) diverged from CPU propagation reference")
        }
    }

    // MARK: - 2. RodTree twisted cable self-contact + Nesterov stability

    func testRodTreeTwistedCableNesterovSelfContactStable() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }
        let nSeg = 18
        let segLen: Float = 0.04
        let radius: Float = 0.008
        let mass: Float = 0.015
        let I = F3(2e-5, 2e-5, 2e-5)

        var bodies: [SteelBody] = []
        var joints: [SteelJoint] = []
        for i in 0..<nSeg {
            bodies.append(SteelBody(
                mass: mass, inertia: I, com: .zero,
                shape: .capsule(radius: radius, halfLength: segLen * 0.45),
                friction: 0.4, restitution: 0))
            if i == 0 {
                var j = SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    parentAnchor: tr(F3(0, 0, 0.4)), childAnchor: .identity,
                    axis: F3(1, 0, 0))
                j.targetKe = 20
                j.targetKd = 0.5
                joints.append(j)
            } else {
                var j = SteelJoint(
                    type: .cable, parent: Int32(i - 1), child: Int32(i),
                    parentAnchor: tr(F3(segLen, 0, 0)), childAnchor: .identity)
                j.cableInextensible = true
                j.cableStiffness = [0, 0, 0, 0.15, 0.15, 0.25]
                j.cableDamping = [0, 0, 0, 0.002, 0.002, 0.003]
                joints.append(j)
            }
        }
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: bodies, joints: joints)],
            worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundFriction = 0.4

        var options = SteelOptions()
        options.iterations = 12
        options.nesterovMomentum = true
        options.contactWarmStart = true
        let config = SteelSolverConfiguration(solveMode: .serial, articulatedContactResponse: .propagation)

        let gpu = try SteelMetalSolver(
            model: model, options: options, configuration: config,
            capacity: SteelCapacity(maxRowsPerWorld: 1024, maxContactPairsPerWorld: 256))
        XCTAssertNotNil(gpu.rodTree, "Cable with Nesterov + propagation should engage SteelMetalRodTree")

        var state = SteelState(model: model)
        let dt: Float = 1.0 / 240.0
        for step in 0..<60 {
            state.targetPos[0] = Float(step) * 0.08
            if step == 0 {
                gpu.upload(state)
            } else {
                gpu.uploadControls(state)
            }
            try gpu.run(steps: 1, dt: dt)
        }
        gpu.download(into: &state)

        for v in state.q { XCTAssertTrue(v.isFinite, "Non-finite coordinate in twisted cable") }
        for v in state.qd {
            XCTAssertTrue(v.isFinite, "Non-finite velocity in twisted cable")
            XCTAssertLessThan(abs(v), 200.0, "Exploding velocity in twisted cable")
        }
    }

    // MARK: - 3. ClosureDirect TG-SRAM staging + response skip + steel_dynamics_tg + 8 color groups

    func testClosureDirectTGStagingDynamicsTGAndColored8MatchCPU() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }
        // Double-loop 8-body articulated linkage (exercises steel_dynamics_tg level-parallel RNEA/CRBA,
        // steel_publish_motion sparse-group depth fix, ClosureDirect TG-SRAM useTG=7, 2D root supernode
        // Cholesky, steel_response artClosureRep skip + firstTangent sparse back-solve, and
        // STEEL_DEFER_SINGLE_WORLD_CLOSURES + CLOS_FOR_EACH_DOF bitmask), plus 8 free rigid boxes
        // (exercises lane-0 fast path in steel_dynamics_tg and colorGroups == 8 in steel_gs_solve).
        let L: Float = 0.25
        let m: Float = 0.8
        let I = F3(m * L * L / 12, m * L * L / 12, m * L * L / 12)
        let linkBody = SteelBody(mass: m, inertia: I, com: .zero, shape: .none, friction: 0.6, restitution: 0)
        // Put non-overlapping collision spheres on the top horizontal links (links 1 & 4) so the
        // falling boxes collide and slide with friction on the ClosureDirect-swept articulation
        // without parent-child hinge overlap.
        let topLinkBody = SteelBody(mass: m, inertia: I, com: .zero, shape: .sphere(radius: 0.03), friction: 0.6, restitution: 0)

        var j0 = SteelJoint(
            type: .revolute, parent: -1, child: 0,
            parentAnchor: tr(F3(0, 0, 0.6)), childAnchor: tr(F3(-L * 0.5, 0, 0)),
            axis: F3(0, 1, 0))
        j0.targetKe = 15
        j0.targetKd = 1.0
        j0.targetPosition = -Float.pi / 3 + 0.15
        let j1 = SteelJoint(type: .revolute, parent: 0, child: 1, parentAnchor: tr(F3(L * 0.5, 0, 0)), childAnchor: tr(F3(-L * 0.5, 0, 0)), axis: F3(0, 1, 0))
        let j2 = SteelJoint(type: .revolute, parent: 1, child: 2, parentAnchor: tr(F3(L * 0.5, 0, 0)), childAnchor: tr(F3(-L * 0.5, 0, 0)), axis: F3(0, 1, 0))
        let j3 = SteelJoint(type: .revolute, parent: 0, child: 3, parentAnchor: tr(F3(0, 0.20, 0)), childAnchor: .identity, axis: F3(0, 1, 0))
        let j4 = SteelJoint(type: .revolute, parent: 3, child: 4, parentAnchor: tr(F3(L * 0.5, 0, 0)), childAnchor: tr(F3(-L * 0.5, 0, 0)), axis: F3(0, 1, 0))
        let j5 = SteelJoint(type: .revolute, parent: 4, child: 5, parentAnchor: tr(F3(L * 0.5, 0, 0)), childAnchor: tr(F3(-L * 0.5, 0, 0)), axis: F3(0, 1, 0))

        var arts: [SteelArticulation] = [
            SteelArticulation(
                bodies: [linkBody, topLinkBody, linkBody, linkBody, topLinkBody, linkBody],
                joints: [j0, j1, j2, j3, j4, j5]),
        ]
        // Add 8 free boxes (6 sliding on the ground + 2 landing on top of links 1 & 4) -> 9 articulations, colorGroups == 8
        let boxBody = SteelBody(
            mass: 0.4, inertia: F3(0.001, 0.001, 0.001), com: .zero,
            shape: .box(F3(0.04, 0.04, 0.04)), friction: 0.6, restitution: 0)
        for i in 0..<8 {
            let pos: F3 = i < 6
                ? F3(Float(i % 3) * 0.20 - 0.20, Float(i / 3) * 0.20 - 0.55, 0.041)
                : F3(L, i == 6 ? 0.0 : 0.20, 0.895)
            let bj = SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: tr(pos), childAnchor: .identity)
            arts.append(SteelArticulation(bodies: [boxBody], joints: [bj]))
        }

        let closures = [
            SteelLoopClosure(bodyA: -1, bodyB: 2, rA: F3(L, 0, 0.6), rB: F3(L * 0.5, 0, 0), lockRotation: false, hingeAxes: (F3(0, 1, 0), F3(0, 1, 0))),
            SteelLoopClosure(bodyA: -1, bodyB: 5, rA: F3(L, 0.20, 0.6), rB: F3(L * 0.5, 0, 0), lockRotation: false, hingeAxes: (F3(0, 1, 0), F3(0, 1, 0))),
            SteelLoopClosure(bodyA: 1, bodyB: 4, rA: F3(0, 0.10, 0), rB: F3(0, -0.10, 0), lockRotation: false, hingeAxes: (F3(0, 1, 0), F3(0, 1, 0))),
        ]
        var model = SteelModel(articulations: arts, worlds: 1, gravity: F3(0, 0, -9.81), closures: closures)
        model.groundFriction = 0.6

        var options = SteelOptions()
        options.iterations = 8
        options.closureDirectSolve = true
        options.closureEigenbasis = true
        options.contactWarmStart = true

        let cap = SteelCapacity(maxRowsPerWorld: 1024, maxContactPairsPerWorld: 256)
        let coloredCfg = SteelSolverConfiguration(solveMode: .colored, articulatedContactResponse: .immediate)
        let serialCfg = SteelSolverConfiguration(solveMode: .serial, articulatedContactResponse: .immediate)

        let gpuColored = try SteelMetalSolver(model: model, options: options, configuration: coloredCfg, capacity: cap)
        let gpuSerial = try SteelMetalSolver(model: model, options: options, configuration: serialCfg, capacity: cap)
        let cpu = try SteelCPUSolver(model: model, options: options, configuration: serialCfg, capacity: cap)

        XCTAssertEqual(gpuColored.colorGroups, 8, "9 articulations in 1 world should activate 8 SIMD color groups")
        XCTAssertNotNil(gpuColored.closureDirect, "Multi-loop mechanism should engage ClosureDirect")

        let dt: Float = 1.0 / 240.0
        let steps = 40
        var initial = SteelState(model: model)
        // Fold both parallel 4-bar loops into exact zero-gap trapezoids.
        initial.q[0] = -Float.pi / 3
        initial.q[1] = Float.pi / 3
        initial.q[2] = 2 * Float.pi / 3
        initial.q[3] = 0
        initial.q[4] = Float.pi / 3
        initial.q[5] = 2 * Float.pi / 3
        // Verify all 3 closures start closed to < 1e-4 m
        let initPoses = cpu.worldPoses(initial)
        for ci in 0..<3 {
            let bA = Int(model.closureBodyA[ci]), bB = Int(model.closureBodyB[ci])
            let pA = bA >= 0 ? initPoses[bA].point(model.closureRA[ci]) : model.closureRA[ci]
            let pB = initPoses[bB].point(model.closureRB[ci])
            XCTAssertLessThan(simd_length(pA - pB), 1e-4, "Initial closure \(ci) gap should be zero")
        }
        // Give the landing boxes slight tangential velocity to exercise firstTangent tangentCross on the linkage
        for i in 0..<8 {
            initial.qd[6 + i * 6 + 0] = 0.2
        }

        var sCol = initial
        var sSer = initial
        var sCPU = initial
        gpuColored.upload(sCol)
        gpuSerial.upload(sSer)
        try gpuColored.run(steps: steps, dt: dt)
        try gpuSerial.run(steps: steps, dt: dt)
        for _ in 0..<steps { try cpu.stepChecked(&sCPU, dt: dt) }
        gpuColored.download(into: &sCol)
        gpuSerial.download(into: &sSer)

        var maxColVsSer: Float = 0
        var maxLinkageVsCPU: Float = 0
        var maxGpuVsCPU: Float = 0
        for i in sCol.q.indices {
            XCTAssertTrue(sCol.q[i].isFinite && sSer.q[i].isFinite)
            maxColVsSer = max(maxColVsSer, abs(sCol.q[i] - sSer.q[i]))
            if i < 6 { maxLinkageVsCPU = max(maxLinkageVsCPU, abs(sCol.q[i] - sCPU.q[i])) }
            maxGpuVsCPU = max(maxGpuVsCPU, abs(sCol.q[i] - sCPU.q[i]))
        }
        XCTAssertLessThan(maxColVsSer, 1e-5, "Colored-immediate (8 SIMD groups) diverged from serial-immediate")
        XCTAssertLessThan(maxLinkageVsCPU, 5e-4, "GPU ClosureDirect+dynamics_tg linkage DOFs diverged from CPU")
        XCTAssertLessThan(maxGpuVsCPU, 5e-3, "GPU ClosureDirect+dynamics_tg boxes diverged from CPU reference")
        // Verify all 3 closures stay tightly closed on GPU after dynamic impact
        let finalPoses = cpu.worldPoses(sCol)
        for ci in 0..<3 {
            let bA = Int(model.closureBodyA[ci]), bB = Int(model.closureBodyB[ci])
            let pA = bA >= 0 ? finalPoses[bA].point(model.closureRA[ci]) : model.closureRA[ci]
            let pB = finalPoses[bB].point(model.closureRB[ci])
            XCTAssertLessThan(simd_length(pA - pB), 1e-3, "Final GPU closure \(ci) gap drifted open")
        }
    }

    // MARK: - 4. Parallel tiled steel_solve_plan (> 256 active rows, 8 color groups)

    func testParallelSolvePlan8ColorGroupsAcross256RowTileMatchesSerial() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }
        // 36 free boxes resting in a 6x6 grid on a ground plane (each box produces 4 contacts x 3 rows = 12 rows,
        // so 36 * 12 = 432 active rows > 256, crossing the parallel tile boundary in steel_solve_plan!).
        let boxBody = SteelBody(
            mass: 1.0, inertia: F3(0.01, 0.01, 0.01), com: .zero,
            shape: .box(F3(0.08, 0.08, 0.08)), friction: 0.7, restitution: 0)
        var arts: [SteelArticulation] = []
        for r in 0..<6 {
            for c in 0..<6 {
                let pos = F3(Float(c) * 0.22, Float(r) * 0.22, 0.079)
                let j = SteelJoint(type: .free, parent: -1, child: 0, parentAnchor: tr(pos), childAnchor: .identity)
                arts.append(SteelArticulation(bodies: [boxBody], joints: [j]))
            }
        }
        var model = SteelModel(articulations: arts, worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundFriction = 0.7

        var options = SteelOptions()
        options.iterations = 8
        options.contactWarmStart = true
        let cap = SteelCapacity(maxRowsPerWorld: 1024, maxContactPairsPerWorld: 256)
        let coloredCfg = SteelSolverConfiguration(solveMode: .colored, articulatedContactResponse: .immediate)
        let serialCfg = SteelSolverConfiguration(solveMode: .serial, articulatedContactResponse: .immediate)

        let gpuCol = try SteelMetalSolver(model: model, options: options, configuration: coloredCfg, capacity: cap)
        let gpuSer = try SteelMetalSolver(model: model, options: options, configuration: serialCfg, capacity: cap)
        XCTAssertEqual(gpuCol.colorGroups, 8)

        var sCol = SteelState(model: model)
        var sSer = SteelState(model: model)
        // Give each box a slight horizontal slide so friction + warm-start rows are all active
        for i in 0..<36 {
            sCol.qd[i * 6 + 0] = 0.25 * (i % 2 == 0 ? 1 : -1)
            sSer.qd[i * 6 + 0] = sCol.qd[i * 6 + 0]
        }
        gpuCol.upload(sCol)
        gpuSer.upload(sSer)
        try gpuCol.run(steps: 20, dt: 1.0 / 120.0)
        try gpuSer.run(steps: 20, dt: 1.0 / 120.0)

        let demanded = gpuCol.rowCapacityUsage.first?.demanded ?? 0
        XCTAssertGreaterThan(demanded, 256, "Expected > 256 active rows to exercise multi-tile steel_solve_plan")

        gpuCol.download(into: &sCol)
        gpuSer.download(into: &sSer)

        var maxQDiff: Float = 0
        var maxQdDiff: Float = 0
        for i in sCol.q.indices { maxQDiff = max(maxQDiff, abs(sCol.q[i] - sSer.q[i])) }
        for i in sCol.qd.indices { maxQdDiff = max(maxQdDiff, abs(sCol.qd[i] - sSer.qd[i])) }
        XCTAssertLessThan(maxQDiff, 1e-5, "8-group tiled colored immediate diverged from serial in q")
        XCTAssertLessThan(maxQdDiff, 1e-4, "8-group tiled colored immediate diverged from serial in qd")
    }

    // MARK: - 5. BroadPhase cheap-before-exclusion filter + 32-thread np_collide_pairs_solo

    func testBroadPhaseExclusionsAndSolo32PrimitiveNarrowPhase() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }
        // Build a primitive scene with a ground slab, 64+ small non-overlapping boxes (to exercise
        // multi-threadgroup 32-thread np_collide_pairs_solo), plus one overlapping excluded pair
        // and one overlapping non-excluded pair.
        var scene = PhysicsScene(name: "bp-exclusion-solo32")
        _ = scene.addBody(size: F3(20, 20, 0.2), density: 0, friction: 0.5, position: F3(0, 0, -0.1))

        // Pair A (excluded): two overlapping boxes stacked in mid-air with zero gravity -> must NOT repel!
        let exclA = scene.addBody(size: F3(0.2, 0.2, 0.2), density: 200, friction: 0.5, position: F3(-3, 0, 1.0))
        let exclB = scene.addBody(size: F3(0.2, 0.2, 0.2), density: 200, friction: 0.5, position: F3(-3, 0, 1.15))
        scene.addCollisionExclusion(bodyA: exclA, bodyB: exclB)

        // Pair B (non-excluded): identical overlap at x = +3 -> MUST repel via np_collide_pairs_solo!
        let hitA = scene.addBody(size: F3(0.2, 0.2, 0.2), density: 200, friction: 0.5, position: F3(3, 0, 1.0))
        let hitB = scene.addBody(size: F3(0.2, 0.2, 0.2), density: 200, friction: 0.5, position: F3(3, 0, 1.15))

        // Add 64 boxes resting on ground so > 64 primitive pairs dispatch multiple 32-thread solo TGs.
        for r in 0..<8 {
            for c in 0..<8 {
                _ = scene.addBody(
                    size: F3(0.14, 0.14, 0.14), density: 200, friction: 0.5,
                    position: F3(Float(c) * 0.35 - 1.2, Float(r) * 0.35 + 1.5, 0.068))
            }
        }

        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 1)
        var model = compiled.model
        model.gravity = .zero
        let bodyTargets = compiled.bodyMap.sceneBodyOfSteelBody
        let identities = scene.colliders.indices.map {
            RigidContactShapeIdentity(shape: Int32($0), world: 0)
        }
        let producer = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: 32)
        try producer.configureRigidContactExport(shapes: identities, worldOrigins: [.zero])

        let resident = try SteelResidentSolver(
            model: model, initialState: compiled.initialState,
            producer: producer, bodyTargets: bodyTargets,
            worldOrigins: [.zero],
            options: SteelOptions(),
            capacity: SteelCapacity(maxRowsPerWorld: 2048, maxContactPairsPerWorld: 512),
            configuration: SteelSolverConfiguration(solveMode: .colored, articulatedContactResponse: .immediate))

        try resident.run(steps: 10, dt: 1.0 / 120.0)
        var state = compiled.initialState
        try resident.download(into: &state)

        let steelOfScene = Dictionary(uniqueKeysWithValues: bodyTargets.enumerated().map { ($0.element, $0.offset) })
        let cpu = SteelCPUSolver(model: model, options: SteelOptions())
        let poses = cpu.worldBodyStates(state)

        let exclSep = abs(poses[steelOfScene[exclB]!].pose.position.z - poses[steelOfScene[exclA]!].pose.position.z)
        let hitSep = abs(poses[steelOfScene[hitB]!].pose.position.z - poses[steelOfScene[hitA]!].pose.position.z)

        XCTAssertEqual(exclSep, 0.15, accuracy: 1e-4, "Excluded body pair must not generate contacts")
        XCTAssertGreaterThan(hitSep, 0.19, "Non-excluded overlapping boxes must separate via 32-thread np_collide_pairs_solo")
    }

    // MARK: - 6. Batched ResidentStepper.advanceFrame controller parity

    func testResidentStepperBatchedAdvanceFrameMatchesPerSubstep() throws {
        guard MTLCreateSystemDefaultDevice() != nil else {
            throw XCTSkip("Metal device unavailable")
        }
        var scene = SceneDescription(name: "batched-advance-frame")
        scene.bodies = [
            .init(name: "link0", mass: 1.0, principalInertia: .init(0.05, 0.05, 0.05)),
            .init(name: "link1", mass: 0.8, principalInertia: .init(0.04, 0.04, 0.04)),
        ]
        var d0 = SceneDescription.Dof(axis: .init(0, 1, 0))
        d0.drive = .init(stiffness: 40, damping: 2, targetPosition: 0, maxForce: 50)
        var d1 = SceneDescription.Dof(axis: .init(0, 1, 0))
        d1.drive = .init(stiffness: 30, damping: 1.5, targetPosition: 0, maxForce: 50)
        scene.joints = [
            .init(name: "j0", kind: .revolute, parent: nil, child: 0, parentFrame: .translation(0, 0, 1), dofs: [d0]),
            .init(name: "j1", kind: .revolute, parent: 0, child: 1, parentFrame: .translation(0.3, 0, 0), dofs: [d1]),
        ]
        scene.shapes = [
            .init(body: nil, geometry: .plane),
            .init(body: 0, geometry: .box(halfExtents: .init(0.11, 0.04, 0.04))),
            .init(body: 1, geometry: .box(halfExtents: .init(0.11, 0.04, 0.04))),
        ]
        let compiled = try SceneCompiler.compile(scene, options: SceneCompileOptions(contacts: .producer))
        let binding = try XCTUnwrap(compiled.contacts)
        var options = SteelOptions()
        options.iterations = 8
        let cap = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 64)

        let batched = try SteelBackend.metal.makeSolver(
            model: compiled.model, state: compiled.initialState, options: options,
            capacity: cap, mode: .serial, contacts: binding,
            articulatedContactResponse: .immediate)
        let perStep = try SteelBackend.metal.makeSolver(
            model: compiled.model, state: compiled.initialState, options: options,
            capacity: cap, mode: .serial, contacts: binding,
            articulatedContactResponse: .immediate)
        XCTAssertTrue(batched.supportsBatchedFrameControls, "ResidentStepper should support batched frame controls")

        var sBatched = compiled.initialState
        var sPerStep = compiled.initialState
        let dt: Float = 1.0 / 240.0
        let substeps = 4
        for frame in 0..<8 {
            try batched.advanceFrame(substeps: substeps, dt: dt, state: &sBatched) { sub, st in
                let idx = Float(frame * substeps + sub)
                st.targetPos[0] = 0.5 * sin(idx * 0.15)
                st.targetPos[1] = -0.4 * cos(idx * 0.12)
                st.targetVel[0] = 0.1 * cos(idx * 0.15)
                st.appliedTau[1] = 0.25 * sin(idx * 0.2)
                return true
            }
            batched.download(into: &sBatched)

            for sub in 0..<substeps {
                let idx = Float(frame * substeps + sub)
                sPerStep.targetPos[0] = 0.5 * sin(idx * 0.15)
                sPerStep.targetPos[1] = -0.4 * cos(idx * 0.12)
                sPerStep.targetVel[0] = 0.1 * cos(idx * 0.15)
                sPerStep.appliedTau[1] = 0.25 * sin(idx * 0.2)
                try perStep.uploadControls(sPerStep)
                try perStep.advance(frames: 1, substeps: 1, dt: dt)
                perStep.download(into: &sPerStep)
            }
        }

        for i in sBatched.q.indices {
            XCTAssertEqual(sBatched.q[i], sPerStep.q[i], accuracy: 1e-6, "Batched advanceFrame q[\(i)] mismatch")
        }
        for i in sBatched.qd.indices {
            XCTAssertEqual(sBatched.qd[i], sPerStep.qd[i], accuracy: 1e-5, "Batched advanceFrame qd[\(i)] mismatch")
        }
    }
}

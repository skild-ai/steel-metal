// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Collision
import Metal
import Scene
@testable import Solver
import Utils
import XCTest
import simd

final class HeterogeneousBatchingTests: XCTestCase {

    // MARK: - Scene Builders

    private func freeBoxScene(
        name: String = "free_box",
        halfExtents: SIMD3<Double> = SIMD3(0.1, 0.1, 0.1),
        mass: Double = 1.0,
        height: Double = 0.35,
        friction: Double = 0.6,
        velocity: [Double] = [0.25, -0.1, 0, 0.5, 0.3, -0.4]
    ) -> SceneDescription {
        var d = SceneDescription(name: name)
        d.bodies = [.box(name: "box", mass: mass, halfExtents: halfExtents)]
        var j = SceneDescription.Joint.free("root", child: 0, pose: .translation(0, 0, height))
        j.velocity = velocity
        d.joints = [j]
        var shape = SceneDescription.Shape(body: 0, pose: .identity, geometry: .box(halfExtents: halfExtents))
        shape.material.friction = friction
        d.shapes = [.ground(), shape]
        d.solver.options = SteelOptions()
        return d
    }

    private func stackedBoxesScene(
        name: String = "stack",
        count: Int,
        half: Double = 0.08
    ) -> SceneDescription {
        var d = SceneDescription(name: name)
        d.shapes = [.ground()]
        for i in 0..<count {
            let h = SIMD3<Double>(repeating: half)
            d.bodies.append(.box(name: "b\(i)", mass: 0.8 + 0.1 * Double(i), halfExtents: h))
            let z = half + Double(i) * (2.0 * half + 0.005) + 0.02
            d.joints.append(.free("j\(i)", child: i, pose: .translation(0.01 * Double(i % 2), 0, z)))
            var shape = SceneDescription.Shape(body: i, pose: .identity, geometry: .box(halfExtents: h))
            shape.material.friction = 0.7
            d.shapes.append(shape)
        }
        d.solver.options = SteelOptions()
        return d
    }

    private func revoluteChainScene(
        name: String = "chain",
        links: Int,
        linkLength: Double = 0.25,
        mass: Double = 1.0,
        withDrive: Bool = false,
        withLimits: Bool = false
    ) -> SceneDescription {
        var d = SceneDescription(name: name)
        d.shapes = [.ground()]
        for i in 0..<links {
            d.bodies.append(.box(name: "link\(i)", mass: mass, halfExtents: SIMD3(linkLength * 0.5, 0.03, 0.03)))
            var dof = SceneDescription.Dof(axis: SIMD3(0, 1, 0))
            if withLimits {
                dof.lower = -0.8
                dof.upper = 0.8
            }
            if withDrive {
                dof.drive = SceneDescription.Drive(stiffness: 20.0, damping: 2.0, targetPosition: 0.4, maxForce: 50.0)
            }
            let parent: Int? = i == 0 ? nil : (i - 1)
            let parentPose: ScenePose = i == 0 ? .translation(0, 0, 1.2) : .translation(linkLength * 0.5, 0, 0)
            let childPose: ScenePose = .translation(-linkLength * 0.5, 0, 0)
            var j = SceneDescription.Joint(
                name: "j\(i)",
                kind: .revolute,
                parent: parent,
                child: i,
                parentFrame: parentPose,
                childFrame: childPose,
                dofs: [dof]
            )
            j.position = [0.2 * Double(i + 1)]
            j.velocity = [0.1 * Double(links - i)]
            d.joints.append(j)
            var s = SceneDescription.Shape(
                body: i,
                pose: .identity,
                geometry: .box(halfExtents: SIMD3(linkLength * 0.5, 0.03, 0.03))
            )
            s.material.friction = 0.5
            d.shapes.append(s)
        }
        d.solver.options = SteelOptions()
        return d
    }

    private func convexTetraScene(
        name: String = "tetra",
        scale: Float = 0.12,
        height: Double = 0.35
    ) throws -> SceneDescription {
        let verts: [F3] = [
            F3(-scale, -scale, -scale),
            F3(scale, -scale, -scale),
            F3(0, scale, -scale),
            F3(0, 0, scale),
        ]
        let hull = try ConvexHull(points: verts)
        var d = SceneDescription(name: name)
        d.bodies = [.box(name: "tetra", mass: 1.2, halfExtents: SIMD3(repeating: Double(scale)))]
        d.joints = [.free("root", child: 0, pose: .translation(0, 0, height))]
        var shape = SceneDescription.Shape(
            body: 0,
            pose: .identity,
            geometry: .convexHull(hull)
        )
        shape.material.friction = 0.65
        d.shapes = [.ground(), shape]
        d.solver.options = SteelOptions()
        return d
    }

    private func runIsolated(
        _ scene: SceneDescription,
        steps: Int,
        dt: Float,
        contacts: SceneContactSource = .producer,
        configuration: SteelSolverConfiguration = .newtonDefault,
        capacity: SteelCapacity = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 64),
        contactCadence: SteelContactCadence = .perRun(),
        appliedTau: [Float]? = nil
    ) throws -> (q: [Float], qd: [Float], bodyPositions: [SIMD4<Float>], bodyRotations: [SIMD4<Float>]) {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let opts = SceneCompileOptions(contacts: contacts)
        let compiled = try SceneCompiler.compile(scene, options: opts)
        let resident: SteelResidentSolver
        if let binding = compiled.contacts {
            let producer = try binding.makeGPUProducer(device: device)
            resident = try SteelResidentSolver(
                model: compiled.model,
                initialState: compiled.initialState,
                producer: producer,
                bodyTargets: binding.bodyTargets,
                worldOrigins: binding.worldOrigins,
                options: compiled.options,
                capacity: capacity,
                configuration: configuration
            )
        } else {
            resident = try SteelResidentSolver(
                model: compiled.model,
                initialState: compiled.initialState,
                options: compiled.options,
                capacity: capacity,
                configuration: configuration,
                device: device
            )
        }
        resident.contactCadence = contactCadence
        try resident.setLinkFrames(compiled.principalRotation)
        if let appliedTau {
            let nd = compiled.model.dofCount
            let ptr = resident.state.controls.contents().assumingMemoryBound(to: Float.self)
            for k in 0..<nd { ptr[2 * nd + k] = appliedTau[k] }
        }
        try resident.run(steps: steps, dt: dt)
        let s = resident.state
        let nq = compiled.model.coordCount
        let nd = compiled.model.dofCount
        let nb = compiled.model.bodyCount
        return (
            Array(UnsafeBufferPointer(start: s.coordinates.contents().assumingMemoryBound(to: Float.self), count: nq)),
            Array(UnsafeBufferPointer(start: s.velocities.contents().assumingMemoryBound(to: Float.self), count: nd)),
            Array(UnsafeBufferPointer(start: s.bodyPositions.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: nb)),
            Array(UnsafeBufferPointer(start: s.bodyRotations.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: nb))
        )
    }

    private func assertStatesMatch(
        _ actual: (q: [Float], qd: [Float], bodyPositions: [SIMD4<Float>], bodyRotations: [SIMD4<Float>]),
        _ expected: (q: [Float], qd: [Float], bodyPositions: [SIMD4<Float>], bodyRotations: [SIMD4<Float>]),
        accuracy: Float = 1e-4,
        label: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(actual.q.count, expected.q.count, "\(label): q length mismatch", file: file, line: line)
        XCTAssertEqual(actual.qd.count, expected.qd.count, "\(label): qd length mismatch", file: file, line: line)
        XCTAssertEqual(actual.bodyPositions.count, expected.bodyPositions.count, "\(label): bodyPositions length mismatch", file: file, line: line)
        for i in 0..<min(actual.q.count, expected.q.count) {
            XCTAssertEqual(actual.q[i], expected.q[i], accuracy: accuracy, "\(label): q[\(i)]", file: file, line: line)
        }
        for i in 0..<min(actual.qd.count, expected.qd.count) {
            XCTAssertEqual(actual.qd[i], expected.qd[i], accuracy: accuracy, "\(label): qd[\(i)]", file: file, line: line)
        }
        for i in 0..<min(actual.bodyPositions.count, expected.bodyPositions.count) {
            for c in 0..<3 {
                XCTAssertEqual(actual.bodyPositions[i][c], expected.bodyPositions[i][c], accuracy: accuracy, "\(label): pos[\(i)][\(c)]", file: file, line: line)
            }
        }
    }

    // MARK: - Test 1: World Isolation Oracle (Multi-Bucket + Single Heterogeneous CSR + Order Invariance)

    func testHeterogeneousWorldIsolationOracleAndCompactRows() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let scenes: [SceneDescription] = [
            freeBoxScene(name: "box1", height: 0.30),
            revoluteChainScene(name: "pend2", links: 2, withDrive: true),
            revoluteChainScene(name: "chain4", links: 4, withLimits: true),
            stackedBoxesScene(name: "stack2", count: 2),
            try convexTetraScene(name: "tetra", scale: 0.11, height: 0.32),
            revoluteChainScene(name: "chain3_both", links: 3, withDrive: true, withLimits: true),
        ]
        let steps = 25
        let dt: Float = 1.0 / 120.0
        let cap = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 64)

        // Compute isolated ground truth for each scene.
        let taus: [[Float]] = [
            [0, 0, 0, 0, 0, 0],
            [0.8, -0.5],
            [0.2, -0.3, 0.4, -0.1],
            [Float](repeating: 0, count: 12),
            [0, 0, 0, 0, 0, 0],
            [0.5, 0.25, -0.6],
        ]
        var oracle: [(q: [Float], qd: [Float], bodyPositions: [SIMD4<Float>], bodyRotations: [SIMD4<Float>])] = []
        for (i, s) in scenes.enumerated() {
            oracle.append(try runIsolated(s, steps: steps, dt: dt, contacts: .producer, capacity: cap, appliedTau: taus[i]))
        }

        // 1a. Forced single heterogeneous CSR bucket (usesCompactRows == true!).
        let combined = try SceneDescription.combining(scenes, name: "hetero_csr")
        let compileOpts = SceneCompileOptions(contacts: .producer)
        let csrBatchOpts = SteelBatchOptions(pureBucketThreshold: 1000, maxBuckets: 1, scaleTierSplitRatio: 100.0, allowHeterogeneousCSR: true)
        let csrCompiled = try SceneCompiler.compileBatched(combined, options: compileOpts, batchOptions: csrBatchOpts)
        XCTAssertEqual(csrCompiled.buckets.count, 1)
        XCTAssertFalse(csrCompiled.buckets[0].isPureHomogeneous)
        let csrSolver = try csrCompiled.makeResidentSolver(device: device, capacity: cap)
        XCTAssertTrue(csrSolver.buckets[0].residentSolver.solver.isHeterogeneousWorlds)
        XCTAssertTrue(csrSolver.buckets[0].residentSolver.solver.usesCompactRows)

        for (w, tau) in taus.enumerated() {
            try csrSolver.setControls(world: w, appliedTau: tau)
        }
        try csrSolver.run(steps: steps, dt: dt)

        // Verify both per-world download AND unified CSR flat buffers!
        let unifiedAll = csrSolver.downloadAll()
        for w in 0..<scenes.count {
            let actual = csrSolver.download(world: w)
            assertStatesMatch(actual, oracle[w], accuracy: 2e-4, label: "CSR world \(w) (\(scenes[w].name))")
            let q0 = csrCompiled.worldCoordStart[w], q1 = csrCompiled.worldCoordStart[w + 1]
            let d0 = csrCompiled.worldDofStart[w], d1 = csrCompiled.worldDofStart[w + 1]
            XCTAssertEqual(Array(unifiedAll.q[q0..<q1]), actual.q)
            XCTAssertEqual(Array(unifiedAll.qd[d0..<d1]), actual.qd)
        }

        // 1b. Multi-bucket (pureBucketThreshold: 1 -> freeBox and convexTetra share one L1 pure bucket
        //     under .producer, so 6 scenes cleanly group into 5 pure buckets!) + Shuffled world order invariance!
        let perm = [4, 1, 5, 0, 3, 2]
        let permutedScenes = perm.map { scenes[$0] }
        let permCombined = try SceneDescription.combining(permutedScenes, name: "hetero_multi_perm")
        let multiOpts = SteelBatchOptions(pureBucketThreshold: 1, maxBuckets: 16, allowHeterogeneousCSR: true)
        let multiCompiled = try SceneCompiler.compileBatched(permCombined, options: compileOpts, batchOptions: multiOpts)
        XCTAssertEqual(multiCompiled.buckets.count, 5)
        let multiSolver = try multiCompiled.makeResidentSolver(device: device, capacity: cap)
        for (newW, origW) in perm.enumerated() {
            try multiSolver.setControls(world: newW, appliedTau: taus[origW])
        }
        try multiSolver.run(steps: steps, dt: dt)
        for (newW, origW) in perm.enumerated() {
            let actual = multiSolver.download(world: newW)
            assertStatesMatch(actual, oracle[origW], accuracy: 2e-4, label: "Multi-bucket perm world \(newW)->\(origW)")
        }
    }

    // MARK: - Test 2: Heterogeneous CSR Propagation & Colored Immediate Parity

    func testHeterogeneousCSRPropagationAndColoredImmediateParity() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let scenes: [SceneDescription] = [
            freeBoxScene(name: "box1", height: 0.28),
            revoluteChainScene(name: "chain3", links: 3, withLimits: true),
            stackedBoxesScene(name: "stack2", count: 2),
        ]
        let combined = try SceneDescription.combining(scenes, name: "hetero_modes")
        let steps = 20
        let dt: Float = 1.0 / 120.0
        let cap = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 64)
        let compileOpts = SceneCompileOptions(contacts: .producer)
        let csrBatchOpts = SteelBatchOptions(pureBucketThreshold: 1000, maxBuckets: 1, scaleTierSplitRatio: 100.0, allowHeterogeneousCSR: true)
        let compiled = try SceneCompiler.compileBatched(combined, options: compileOpts, batchOptions: csrBatchOpts)
        XCTAssertEqual(compiled.buckets.count, 1)

        for config in [
            SteelSolverConfiguration(solveMode: .serial, articulatedContactResponse: .propagation),
            SteelSolverConfiguration(solveMode: .colored, articulatedContactResponse: .immediate),
        ] {
            let batched = try compiled.makeResidentSolver(device: device, configuration: config, capacity: cap)
            try batched.run(steps: steps, dt: dt)
            for (w, s) in scenes.enumerated() {
                let expected = try runIsolated(s, steps: steps, dt: dt, contacts: .producer, configuration: config, capacity: cap)
                // Isolated 1-articulation worlds compile colorGroups=1 (lane-0 sequential dot) while
                // the multi-world CSR bucket compiles colorGroups=2 (32-lane simd_sum), which differs
                // by ~1 ULP/step in float32 reduction order.
                let tol: Float = config.solveMode == .colored ? 1e-3 : 2e-4
                assertStatesMatch(
                    batched.download(world: w),
                    expected,
                    accuracy: tol,
                    label: "CSR mode \(config.solveMode)/\(config.articulatedContactResponse) world \(w)"
                )
            }
        }
    }

    // MARK: - Test 3: L1 Parametric & Multi-Object Asset Decoupling (Single Pure Bucket!)

    func testL1ParametricAndMultiObjectAssetDecoupling() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // 4 distinct convex hulls reused across 16 worlds, plus randomized masses, friction,
        // and variable compound leaf counts (1, 2, or 3 shapes on the same single free body!).
        let hulls: [ConvexHull] = try (0..<4).map { idx in
            let s = Float(0.08 + 0.02 * Double(idx))
            return try ConvexHull(points: [
                F3(-s, -s, -s), F3(s, -s, -s), F3(0, s, -s), F3(0, 0, s),
            ])
        }
        var scenes: [SceneDescription] = []
        for w in 0..<16 {
            var d = SceneDescription(name: "w\(w)")
            let mass = 0.7 + 0.15 * Double(w % 5)
            d.bodies = [.box(name: "obj", mass: mass, halfExtents: SIMD3(0.1, 0.1, 0.1))]
            var j = SceneDescription.Joint.free("root", child: 0, pose: .translation(0, 0, 0.25 + 0.02 * Double(w % 4)))
            j.velocity = [0.2 * Double((w % 3) - 1), 0.1, 0, 0, 0.5, 0]
            d.joints = [j]
            var shapes: [SceneDescription.Shape] = [.ground()]
            // Primary shape: one of the 4 shared convex hulls!
            var mainShape = SceneDescription.Shape(
                body: 0,
                pose: .identity,
                geometry: .convexHull(hulls[w % hulls.count])
            )
            mainShape.material.friction = 0.3 + 0.05 * Double(w % 7)
            shapes.append(mainShape)
            // Variable compound leaf counts across worlds (0, 1, or 2 extra box leaves)!
            let extraLeaves = w % 3
            for k in 0..<extraLeaves {
                var leaf = SceneDescription.Shape(
                    body: 0,
                    pose: .translation(0.05 * Double(k + 1), 0, 0.04),
                    geometry: .box(halfExtents: SIMD3(0.03, 0.03, 0.03))
                )
                leaf.material.friction = 0.4 + 0.05 * Double(k)
                shapes.append(leaf)
            }
            d.shapes = shapes
            d.solver.options = SteelOptions()
            scenes.append(d)
        }

        let combined = try SceneDescription.combining(scenes, name: "l1_multi_object")
        let cap = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 64)
        let compileOpts = SceneCompileOptions(contacts: .producer)
        let compiled = try SceneCompiler.compileBatched(combined, options: compileOpts)

        // All 16 worlds have identical dynamics signature -> MUST collapse into ONE pure bucket!
        XCTAssertEqual(compiled.buckets.count, 1)
        XCTAssertTrue(compiled.buckets[0].isPureHomogeneous)

        let batched = try compiled.makeResidentSolver(device: device, capacity: cap)
        // SharedCollisionAssetStore deduplicates the 4 convex hulls (+ 1 unit box hull)!
        XCTAssertLessThanOrEqual(batched.sharedAssets?.distinctHullCount ?? 999, 6)

        let steps = 25
        let dt: Float = 1.0 / 120.0
        try batched.run(steps: steps, dt: dt)

        // Check parity on representative worlds covering all hull variants and compound leaf counts.
        for w in [0, 1, 2, 3, 5, 11, 15] {
            let expected = try runIsolated(scenes[w], steps: steps, dt: dt, contacts: .producer, capacity: cap)
            assertStatesMatch(batched.download(world: w), expected, accuracy: 2e-4, label: "L1 world \(w)")
        }
    }

    // MARK: - Test 4: Masked GPU Reset Across Heterogeneous CSR Worlds

    func testMaskedGPUResetInHeterogeneousCSRBucket() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let scenes: [SceneDescription] = [
            freeBoxScene(name: "boxA", height: 0.40),
            revoluteChainScene(name: "chain3", links: 3),
            stackedBoxesScene(name: "stack2", count: 2),
            revoluteChainScene(name: "chain5", links: 5, withLimits: true),
        ]
        let combined = try SceneDescription.combining(scenes, name: "hetero_reset")
        let cap = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 64)
        let compileOpts = SceneCompileOptions(contacts: .producer)
        let csrOpts = SteelBatchOptions(pureBucketThreshold: 1000, maxBuckets: 1, scaleTierSplitRatio: 100.0, allowHeterogeneousCSR: true)
        let compiled = try SceneCompiler.compileBatched(combined, options: compileOpts, batchOptions: csrOpts)
        XCTAssertEqual(compiled.buckets.count, 1)

        let batched = try compiled.makeResidentSolver(device: device, capacity: cap)
        batched.contactCadence = .everySubstep
        let dt: Float = 1.0 / 120.0
        try batched.run(steps: 15, dt: dt)

        // Reset odd worlds (1 and 3) via GPU resetMask and run 15 more steps.
        let maskBuf = try XCTUnwrap(device.makeBuffer(length: scenes.count * 4, options: .storageModeShared))
        let maskPtr = maskBuf.contents().assumingMemoryBound(to: UInt32.self)
        maskPtr[0] = 0
        maskPtr[1] = 1
        maskPtr[2] = 0
        maskPtr[3] = 1
        try batched.run(steps: 15, dt: dt, resetMask: maskBuf)

        // Even worlds should match 30 continuous steps; odd worlds should match 15 fresh steps!
        for w in 0..<scenes.count {
            let expectedSteps = (w % 2 == 1) ? 15 : 30
            let expected = try runIsolated(
                scenes[w], steps: expectedSteps, dt: dt, contacts: .producer,
                capacity: cap, contactCadence: .everySubstep)
            assertStatesMatch(batched.download(world: w), expected, accuracy: 2e-4, label: "Reset world \(w) (\(expectedSteps) steps)")
        }
    }

    // MARK: - Test 5: Compacted Sparse Row Arena Grow-and-Replay

    func testCompactedSparseRowArenaMemoryAndGrowReplay() throws {
        guard #available(macOS 26.0, iOS 26.0, *) else {
            throw XCTSkip("Metal 4 placement sparse buffers require macOS 26+")
        }
        guard let device = MTLCreateSystemDefaultDevice(), MetalSparseContext.isSupported(on: device) else {
            throw XCTSkip("Metal device does not support placement sparse buffers")
        }

        // Skewed workload inside one CSR bucket:
        // World 0 has 6 stacked boxes + 25 lightweight 1-link chains (total 26 worlds).
        var scenes: [SceneDescription] = [stackedBoxesScene(name: "heavy_stack6", count: 6, half: 0.06)]
        for i in 0..<25 {
            scenes.append(revoluteChainScene(name: "light_\(i)", links: 1 + (i % 2)))
        }
        let combined = try SceneDescription.combining(scenes, name: "skewed_compact")
        let cap = SteelCapacity(maxRowsPerWorld: 512, maxContactPairsPerWorld: 128)
        let compileOpts = SceneCompileOptions(contacts: .producer)
        let csrOpts = SteelBatchOptions(pureBucketThreshold: 1000, maxBuckets: 1, scaleTierSplitRatio: 1000.0, allowHeterogeneousCSR: true)
        let compiled = try SceneCompiler.compileBatched(combined, options: compileOpts, batchOptions: csrOpts)
        XCTAssertEqual(compiled.buckets.count, 1)

        let batched = try compiled.makeResidentSolver(device: device, capacity: cap)
        let metalSolver = batched.buckets[0].residentSolver.solver
        XCTAssertTrue(metalSolver.usesCompactRows)
        XCTAssertTrue(metalSolver.usesSparseRowBuffers)

        let steps = 20
        let dt: Float = 1.0 / 120.0
        try batched.run(steps: steps, dt: dt)

        // Compacted rowY should stay way below full virtual W * maxRows = 26 * 512 = 13,312 rows!
        XCTAssertLessThan(metalSolver.mappedCompactYRows, 26 * 512 / 4)
        XCTAssertLessThan(metalSolver.sparseRowResidentBytes * 2, metalSolver.sparseRowVirtualBytes)

        // Verify exact parity on both the heavy world and light worlds!
        for w in [0, 1, 2, 12, 25] {
            let expected = try runIsolated(scenes[w], steps: steps, dt: dt, contacts: .producer, capacity: cap)
            assertStatesMatch(batched.download(world: w), expected, accuracy: 3e-4, label: "Skewed compact world \(w)")
        }
    }

    // MARK: - Step 7: Multi-Topology SparseMassPlan & ColoredSolver Heterogeneous Batching

    /// Helper: builds a branching articulated robot with a floating free base (6 DOFs) plus
    /// `branchCount` limbs of `linksPerBranch` revolute joints each (`6 + branchCount * linksPerBranch` DOFs).
    private func branchingRobotScene(
        name: String,
        branchCount: Int,
        linksPerBranch: Int,
        rootHeight: Double = 0.85,
        massScale: Double = 1.0
    ) -> SceneDescription {
        var d = SceneDescription(name: name)
        d.timing = SceneDescription.Timing(frameDuration: 1.0 / 60.0, substeps: 4)
        d.bodies.append(.box(
            name: "torso", mass: 6.0 * massScale, halfExtents: SIMD3(0.22, 0.16, 0.08)))
        d.joints.append(.free("root", child: 0, pose: .translation(0, 0, rootHeight)))
        var torsoShape = SceneDescription.Shape(
            body: 0, pose: .identity, geometry: .box(halfExtents: SIMD3(0.22, 0.16, 0.08)))
        torsoShape.material.friction = 0.7
        d.shapes = [.ground(), torsoShape]

        for b in 0..<branchCount {
            let angle = (2.0 * Double.pi * Double(b)) / Double(branchCount)
            let mount = SIMD3(0.20 * cos(angle), 0.14 * sin(angle), -0.05)
            var parent = 0
            for l in 0..<linksPerBranch {
                let linkIdx = d.bodies.count
                let linkMass = max((0.8 - 0.06 * Double(l)) * massScale, 0.25)
                d.bodies.append(.box(
                    name: "b\(b)_l\(l)", mass: linkMass, halfExtents: SIMD3(0.035, 0.035, 0.09)))
                let axis: SIMD3<Double> = (l % 2 == 0) ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)
                let parentPos = l == 0 ? mount : SIMD3<Double>(0, 0, -0.18)
                var dof = SceneDescription.Dof(axis: axis)
                dof.drive = SceneDescription.Drive(
                    stiffness: 18.0, damping: 1.5, targetPosition: 0.0, maxForce: 40.0)
                var j = SceneDescription.Joint(
                    name: "j_\(b)_\(l)",
                    kind: .revolute,
                    parent: parent,
                    child: linkIdx,
                    parentFrame: .translation(parentPos.x, parentPos.y, parentPos.z),
                    childFrame: .translation(0, 0, 0.09),
                    dofs: [dof])
                j.position = [0.15 * Double((b + l) % 3 - 1)]
                d.joints.append(j)
                var s = SceneDescription.Shape(
                    body: linkIdx, pose: .identity,
                    geometry: .capsule(radius: 0.035, halfLength: 0.07))
                s.material.friction = 0.75
                d.shapes.append(s)
                parent = linkIdx
            }
        }
        d.solver.options = SteelOptions()
        return d
    }

    func testMultiTopologySparseMassFactorParity() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // Two distinct 24-64 DOF branching topologies in the same heterogeneous CSR bucket:
        // - World 0, 2: 26-DOF 4-limb robot (6 + 4*5 = 26 DOFs, 21 joints)
        // - World 1, 3: 36-DOF 5-limb robot (6 + 5*6 = 36 DOFs, 31 joints)
        let robot26a = branchingRobotScene(name: "quad26a", branchCount: 4, linksPerBranch: 5, rootHeight: 1.55, massScale: 1.0)
        let robot36a = branchingRobotScene(name: "pent36a", branchCount: 5, linksPerBranch: 6, rootHeight: 1.85, massScale: 1.1)
        let robot26b = branchingRobotScene(name: "quad26b", branchCount: 4, linksPerBranch: 5, rootHeight: 1.50, massScale: 0.9)
        let robot36b = branchingRobotScene(name: "pent36b", branchCount: 5, linksPerBranch: 6, rootHeight: 1.80, massScale: 1.2)
        let scenes = [robot26a, robot36a, robot26b, robot36b]
        let combined = try SceneDescription.combining(scenes, name: "multi_topo_sparse_mass")

        // Force all 4 into ONE heterogeneous CSR bucket so multi-topology SparseMassPlan activates.
        let batchOpts = SteelBatchOptions(pureBucketThreshold: 16, maxBuckets: 1, allowHeterogeneousCSR: true)
        let compiled = try SceneCompiler.compileBatched(
            combined,
            options: SceneCompileOptions(contacts: .producer),
            batchOptions: batchOpts)
        XCTAssertEqual(compiled.buckets.count, 1)
        XCTAssertFalse(compiled.buckets[0].isPureHomogeneous)

        let cap = SteelCapacity(maxRowsPerWorld: 512, maxContactPairsPerWorld: 128)
        let batched = try compiled.makeResidentSolver(device: device, capacity: cap)
        XCTAssertTrue(
            batched.buckets[0].residentSolver.solver.hasMultiTopologySparseMass,
            "Heterogeneous bucket with distinct 26-DOF and 36-DOF branching trees must use multi-topology SparseMassPlan")
        XCTAssertEqual(batched.buckets[0].residentSolver.solver.sparseMassGroupCount, 2)

        let dt: Float = 1.0 / 240.0
        let steps = 20
        try batched.run(steps: steps, dt: dt)

        for w in 0..<scenes.count {
            let expected = try runIsolated(scenes[w], steps: steps, dt: dt, contacts: .producer, capacity: cap)
            assertStatesMatch(
                batched.download(world: w), expected, accuracy: 3e-4,
                label: "Multi-topology SparseMassPlan world \(w)")
        }
    }

    func testColoredWorldHashedBroadphaseOverlappingWorldsAndGlobalObstacle() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // Build 12 overlapping heterogeneous worlds all centered at (0, 0, 0) with >= 64 total shapes
        // so PAIR_CELL_MASKS == 0 and world-isolated broadphase hashing runs, PLUS a small global
        // (world == -1) box obstacle at (0, 0, 0.15) AND a global ground plane.
        var localWorlds: [SceneDescription] = []
        for w in 0..<12 {
            var d = SceneDescription(name: "overlap_\(w)")
            d.timing = SceneDescription.Timing(frameDuration: 1.0 / 60.0, substeps: 4)
            let count = 5 + (w % 3) // 5..7 bodies per world -> 72+ local shapes total!
            for k in 0..<count {
                d.bodies.append(.box(
                    name: "b\(k)", mass: 1.0 + 0.1 * Double(w + k),
                    halfExtents: SIMD3(0.08, 0.08, 0.08)))
                let x = 0.04 * Double((w + k) % 3 - 1)
                let y = 0.04 * Double((w / 3 + k) % 3 - 1)
                let z = 0.65 + 0.24 * Double(k)
                d.joints.append(.free("j\(k)", child: k, pose: .translation(x, y, z)))
                var s = SceneDescription.Shape(
                    body: k,
                    pose: .identity,
                    geometry: k % 2 == 0
                        ? .box(halfExtents: SIMD3(0.08, 0.08, 0.08))
                        : .sphere(radius: 0.08))
                s.material.friction = 0.6
                d.shapes.append(s)
            }
            d.solver.options = SteelOptions()
            localWorlds.append(d)
        }
        var obstacle = SceneDescription.Shape(
            body: nil,
            pose: .translation(0, 0, 0.15),
            geometry: .box(halfExtents: SIMD3(0.25, 0.25, 0.15)))
        obstacle.material.friction = 0.7
        let sharedGlobals: [SceneDescription.Shape] = [.ground(friction: 0.7), obstacle]
        let combined = try SceneDescription.combining(
            localWorlds, name: "colored_overlap_hash", sharedStaticShapes: sharedGlobals)

        // Force all 12 overlapping worlds into ONE multi-world ColoredSolver bucket so
        // SPARSE_FILTERS == 1 && LOCAL_WORLDS == 12 && PAIR_CELL_MASKS == 0 exercises world-hashed broadphase.
        let batched = try ColoredBatchedSolver(
            description: combined,
            device: device,
            batchOptions: SteelBatchOptions(pureBucketThreshold: 32, maxBuckets: 1, allowHeterogeneousCSR: true))
        XCTAssertEqual(batched.buckets.count, 1)
        XCTAssertTrue(
            batched.bucketInfos[0].usesWorldHashedBroadphase,
            "Multi-world ColoredSolver bucket with >=64 shapes must use world-isolated hash broadphase")

        let frames = 12
        for _ in 0..<frames {
            let cb = try batched.step()
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
        }
        try batched.checkCapacity()

        // Compare every world against an isolated single-world ColoredSolver with the same global shapes.
        for w in 0..<localWorlds.count {
            var isoDesc = localWorlds[w]
            isoDesc.shapes.append(contentsOf: sharedGlobals)
            let isoPacked = try ColoredScenePacker.pack(try SceneCompiler.coloredInput(isoDesc))
            let iso = try ColoredSolver(scene: isoPacked, device: device, keepsGPUWarm: false)
            for _ in 0..<frames {
                let cb = try iso.step()
                cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
            }
            try iso.checkCapacity()
            let actual = batched.bodyPoses(world: w)
            let expected = iso.bodyPoses(world: 0)
            XCTAssertEqual(actual.count, expected.count, "Body count mismatch world \(w)")
            var maxDiff: Float = 0
            for i in actual.indices {
                XCTAssertTrue(actual[i].isFinite, "Non-finite pose world \(w)[\(i)]")
                maxDiff = max(maxDiff, abs(actual[i] - expected[i]))
            }
            XCTAssertLessThan(
                maxDiff, 2e-4,
                "Overlapping world \(w) deviated from isolated oracle (maxDiff=\(maxDiff))")
        }
    }

    func testColoredBatchedL1PerWorldFloatsWideAndSparseScratch() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // 1. Verify WIDE_BATCHED is enabled in ColoredScenePacker.packReplicas on a WIDE==1 scene.
        var wideDesc = SceneDescription(name: "wide_scene")
        wideDesc.timing = SceneDescription.Timing(frameDuration: 1.0 / 60.0, substeps: 2)
        wideDesc.shapes = [.ground(friction: 0.6)]
        for k in 0..<180 {
            wideDesc.bodies.append(.box(name: "b\(k)", mass: 1.0, halfExtents: SIMD3(0.08, 0.08, 0.08)))
            let gx = Double(k % 15) * 0.35
            let gy = Double(k / 15) * 0.35
            wideDesc.joints.append(.free("j\(k)", child: k, pose: .translation(gx, gy, 0.25)))
            var s = SceneDescription.Shape(body: k, pose: .identity, geometry: .sphere(radius: 0.08))
            s.material.friction = 0.5
            wideDesc.shapes.append(s)
        }
        wideDesc.solver.options = SteelOptions()
        var wideInput = try SceneCompiler.coloredInput(wideDesc)
        wideInput.options.sequenced = true
        let (widePacked, wideBatchWorlds) = try ColoredScenePacker.packReplicas(wideInput, worlds: 2)
        XCTAssertEqual(widePacked.constants["WIDE"], 1, "Expected sequenced scene to trigger WIDE == 1")
        XCTAssertEqual(wideBatchWorlds, 2, "packReplicas must enable WIDE_BATCHED independent planes for WIDE == 1")
        let wideSolver = try ColoredSolver(scene: widePacked, device: device, keepsGPUWarm: false, batchWorlds: wideBatchWorlds)
        if wideSolver.usesSparseScratch {
            XCTAssertEqual(wideSolver.sparseResidentBytes, 0, "Sparse scratch should map lazily (0 bytes before first step)")
            XCTAssertGreaterThan(wideSolver.sparseVirtualBytes, 0)
        }
        let wideCb = try wideSolver.step()
        wideCb.waitUntilCompleted()
        XCTAssertNil(wideCb.error)
        if wideSolver.usesSparseScratch {
            XCTAssertGreaterThan(wideSolver.sparseResidentBytes, 0, "Sparse scratch must map before first GPU step")
            wideSolver.releaseSparseScratch()
            XCTAssertEqual(wideSolver.sparseResidentBytes, 0, "releaseSparseScratch must return pages to pool")
            let cb2 = try wideSolver.step()
            cb2.waitUntilCompleted()
            XCTAssertNil(cb2.error)
            XCTAssertGreaterThan(wideSolver.sparseResidentBytes, 0, "Sparse scratch must re-map cleanly after release")
        }

        // 2. Verify ColoredBatchedSolver with 8 L1-varying pure worlds + 3 heterogeneous long-tail worlds.
        var worlds: [SceneDescription] = []
        for w in 0..<8 {
            worlds.append(freeBoxScene(
                name: "l1_box_\(w)",
                mass: 0.8 + 0.3 * Double(w),
                height: 0.35 + 0.05 * Double(w),
                friction: 0.3 + 0.08 * Double(w),
                velocity: [0.4 * Double(w % 3 - 1), 0.2, 0, 0.1, -0.2, 0.3]))
        }
        worlds.append(revoluteChainScene(name: "tail_chain", links: 3, mass: 1.1))
        worlds.append(stackedBoxesScene(name: "tail_stack", count: 3))
        worlds.append(try convexTetraScene(name: "tail_tetra", scale: 0.12, height: 0.45))

        let combined = try SceneDescription.combining(worlds, name: "colored_mixed_l1_and_tail")
        let batched = try ColoredBatchedSolver(
            description: combined,
            device: device,
            batchOptions: SteelBatchOptions(pureBucketThreshold: 4, maxBuckets: 8, allowHeterogeneousCSR: true))
        XCTAssertEqual(batched.buckets.count, 2, "Expected 1 L1 pure bucket (8 worlds) + 1 coalesced tail bucket (3 worlds)")
        let pureInfo = try XCTUnwrap(batched.bucketInfos.first { $0.batchWorlds == 8 })
        XCTAssertTrue(pureInfo.usesPerWorldSceneFloats, "L1-varying pure bucket must use perWorldSceneFloats while sharing sceneWords")
        if #available(macOS 26.0, iOS 26.0, *),
           MetalSparseContext.isSupported(on: device),
           ProcessInfo.processInfo.environment["STEEL_SPARSE_COLORED"] != "0"
        {
            XCTAssertTrue(
                batched.buckets.allSatisfy(\.usesSparseScratch),
                "ColoredBatchedSolver buckets must use shared Metal 4 placement sparse scratch on macOS 26+")
        }

        let frames = 10
        for _ in 0..<frames {
            let cb = try batched.step()
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
        }
        try batched.checkCapacity()

        for w in 0..<worlds.count {
            let isoPacked = try ColoredScenePacker.pack(try SceneCompiler.coloredInput(worlds[w]))
            let iso = try ColoredSolver(scene: isoPacked, device: device, keepsGPUWarm: false)
            for _ in 0..<frames {
                let cb = try iso.step()
                cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
            }
            try iso.checkCapacity()
            let actual = batched.bodyPoses(world: w)
            let expected = iso.bodyPoses(world: 0)
            XCTAssertEqual(actual.count, expected.count, "ColoredBatchedSolver world \(w) body count mismatch")
            var maxDiff: Float = 0
            for i in actual.indices {
                XCTAssertTrue(actual[i].isFinite, "Non-finite pose world \(w)[\(i)]")
                maxDiff = max(maxDiff, abs(actual[i] - expected[i]))
            }
            let tolerance: Float = w < 8 ? 1e-5 : 2e-3
            XCTAssertLessThan(
                maxDiff, tolerance,
                "ColoredBatchedSolver world \(w) deviated from isolated oracle (maxDiff=\(maxDiff))")
        }
    }

    // MARK: - Step 8: Global Entities (`world == -1`) & Heterogeneous Backward Tape

    func testGlobalEntitiesParityAcrossHeterogeneousBuckets() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // Build a 4-world heterogeneous scene containing ALL 3 categories of global (world == -1) entities:
        // 1. Global shared static shape (ground plane + raised shared step)
        // 2. Global mirrored kinematic body (moving platform pushing/supporting every world identically)
        // 3. Global responsive dynamic body (owned by world 0, matching Newton's world-0 ownership rule)
        var d = SceneDescription(name: "globals_heterogeneous")
        d.worldCount = 4
        d.solver.options = SteelOptions()
        d.shapes = [.ground(friction: 0.7)]
        var sharedStep = SceneDescription.Shape(
            name: "shared_step", body: nil, pose: .translation(0.5, 0, 0.05),
            geometry: .box(halfExtents: SIMD3(0.25, 0.25, 0.05)))
        sharedStep.material.friction = 0.7
        d.shapes.append(sharedStep)

        // Global kinematic body (world == -1, kinematic == true): mirrored into every world.
        var kinBody = SceneDescription.Body.box(
            name: "global_platform", mass: 10.0, halfExtents: SIMD3(0.3, 0.3, 0.04))
        kinBody.world = -1
        kinBody.kinematic = true
        let kinIdx = d.bodies.count
        d.bodies.append(kinBody)
        var kinJoint = SceneDescription.Joint.free("global_platform_j", child: kinIdx, pose: .translation(0, 0, 0.12))
        kinJoint.velocity = [0.25, 0, 0, 0, 0, 0]
        d.joints.append(kinJoint)
        var kinShape = SceneDescription.Shape(
            name: "global_platform_s", body: kinIdx, pose: .identity,
            geometry: .box(halfExtents: SIMD3(0.3, 0.3, 0.04)))
        kinShape.material.friction = 0.75
        d.shapes.append(kinShape)

        // Global responsive body (world == -1, kinematic == false): placed in world 0's bucket.
        var respBody = SceneDescription.Body.box(
            name: "global_dynamic", mass: 1.5, halfExtents: SIMD3(0.08, 0.08, 0.08))
        respBody.world = -1
        respBody.kinematic = false
        let respIdx = d.bodies.count
        d.bodies.append(respBody)
        d.joints.append(.free("global_dynamic_j", child: respIdx, pose: .translation(0.5, 0, 0.30)))
        var respShape = SceneDescription.Shape(
            name: "global_dynamic_s", body: respIdx, pose: .identity,
            geometry: .box(halfExtents: SIMD3(0.08, 0.08, 0.08)))
        respShape.material.friction = 0.6
        d.shapes.append(respShape)

        // Local worlds: 0, 2 are free boxes; 1, 3 are 2-link stacks -> 2 distinct topologies!
        for w in 0..<4 {
            let count = (w % 2 == 0) ? 1 : 2
            for k in 0..<count {
                var b = SceneDescription.Body.box(
                    name: "w\(w)_b\(k)", mass: 1.0 + 0.1 * Double(w), halfExtents: SIMD3(0.07, 0.07, 0.07))
                b.world = w
                let idx = d.bodies.count
                d.bodies.append(b)
                d.joints.append(.free("w\(w)_j\(k)", child: idx, pose: .translation(0, 0, 0.28 + 0.16 * Double(k))))
                var s = SceneDescription.Shape(
                    name: "w\(w)_s\(k)", body: idx, pose: .identity,
                    geometry: .box(halfExtents: SIMD3(0.07, 0.07, 0.07)))
                s.material.friction = 0.7
                d.shapes.append(s)
            }
        }

        let plan = try SteelWorldBatchPlanner.plan(
            d, compileOptions: SceneCompileOptions(contacts: .producer),
            batchOptions: SteelBatchOptions(pureBucketThreshold: 1, maxBuckets: 8, allowHeterogeneousCSR: false))
        XCTAssertEqual(plan.globalEntities.sharedStaticShapeIndices.count, 2)
        XCTAssertEqual(plan.globalEntities.mirroredKinematicBodyIndices, [kinIdx])
        XCTAssertEqual(plan.globalEntities.responsiveGlobalBodyIndices, [respIdx])

        let compiled = try SceneCompiler.compileBatched(
            d, options: SceneCompileOptions(contacts: .producer),
            batchOptions: SteelBatchOptions(pureBucketThreshold: 1, maxBuckets: 8, allowHeterogeneousCSR: false))
        let cap = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 64)
        let batched = try compiled.makeResidentSolver(device: device, capacity: cap)
        let dt: Float = 1.0 / 240.0
        let steps = 20
        try batched.run(steps: steps, dt: dt)

        // Compare every world against its subset(worlds: [w]) isolated oracle!
        for w in 0..<4 {
            let sub = try d.subset(worlds: [w])
            let expected = try runIsolated(sub, steps: steps, dt: dt, contacts: .producer, capacity: cap)
            assertStatesMatch(batched.download(world: w), expected, accuracy: 3e-4, label: "Global entities world \(w)")
        }
        // Verify every world has the mirrored global platform (body 0) supporting its local boxes above z=0.16,
        // and world 0 additionally holds the responsive global dynamic body (`global_dynamic`).
        XCTAssertEqual(batched.download(world: 0).bodyPositions.count, 3)
        XCTAssertEqual(batched.download(world: 1).bodyPositions.count, 3)
        XCTAssertEqual(batched.download(world: 2).bodyPositions.count, 2)
        XCTAssertEqual(batched.download(world: 3).bodyPositions.count, 3)
        for w in 0..<4 {
            let state = batched.download(world: w)
            // Mirrored kinematic platform stays at z = 0.12 (half-height 0.04 -> top surface at z = 0.16).
            XCTAssertEqual(state.bodyPositions[0].z, 0.12, accuracy: 1e-4, "Global kinematic platform in world \(w)")
            // Local dynamic box rests above the platform surface (z > 0.20, not fallen through to ground z=0.07).
            let localBoxIndex = (w == 0) ? 2 : 1
            XCTAssertGreaterThan(
                state.bodyPositions[localBoxIndex].z, 0.20,
                "Local box in world \(w) must be supported by mirrored global kinematic platform")
        }
    }

    func testHeterogeneousBatchedBackwardTapeGradientParity() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // 3 heterogeneous worlds: 2-link chain, free falling box, and 3-link chain (all pure buckets).
        // Use unbounded implicit PD drives so the forward step is smooth and matches central finite differences
        // to high precision across every DOF of every heterogeneous world.
        var s0 = revoluteChainScene(name: "chain2", links: 2, mass: 1.0, withDrive: false)
        for j in s0.joints.indices {
            s0.joints[j].dofs[0].drive = SceneDescription.Drive(stiffness: 15.0, damping: 1.5, targetPosition: 0.0, maxForce: nil)
        }
        let s1 = freeBoxScene(name: "box_bw", mass: 1.2, height: 0.45)
        var s2 = revoluteChainScene(name: "chain3", links: 3, mass: 0.9, withDrive: false)
        for j in s2.joints.indices {
            s2.joints[j].dofs[0].drive = SceneDescription.Drive(stiffness: 15.0, damping: 1.5, targetPosition: 0.0, maxForce: nil)
        }
        let scenes = [s0, s1, s2]
        let combined = try SceneDescription.combining(scenes, name: "hetero_backward")

        // Compile as pure buckets so every bucket supports SteelBackwardTape natively.
        let batchOpts = SteelBatchOptions(pureBucketThreshold: 1, maxBuckets: 8, allowHeterogeneousCSR: false)
        let compiled = try SceneCompiler.compileBatched(
            combined, options: SceneCompileOptions(contacts: .producer), batchOptions: batchOpts)
        XCTAssertEqual(compiled.buckets.count, 3)

        let cap = SteelCapacity(maxRowsPerWorld: 128, maxContactPairsPerWorld: 32)
        let batched = try compiled.makeResidentSolver(device: device, capacity: cap)
        let totalDofs = batched.unifiedState.totalDofs // 2 + 6 + 3 = 11
        XCTAssertEqual(totalDofs, 11)

        // Set non-zero joint torques so gradients wrt appliedTau are non-trivial.
        let baseTau: [[Float]] = [
            [1.5, -0.8],
            [0.4, -0.2, 0.5, 0.1, -0.3, 0.2],
            [-1.0, 0.7, 0.6],
        ]
        for w in 0..<3 {
            try batched.setControls(world: w, appliedTau: baseTau[w])
        }

        let dt: Float = 1.0 / 120.0
        let tape = try SteelBatchedBackwardTape(batched: batched)
        try SteelBatchedBackwardTape.recordSequence([tape], dt: dt)

        // Seed velocity output cotangent = [1, 2, ..., totalDofs] in user CSR order.
        var seeds = [Float](repeating: 0, count: 2 * totalDofs)
        for d in 0..<totalDofs {
            seeds[totalDofs + d] = Float(d + 1) * 0.25
        }
        let grads = try SteelBatchedBackwardTape.pullEndpoints([tape], seeds: seeds)
        XCTAssertEqual(grads.count, 1)
        // Slot 4 = d(loss)/d(appliedTau)
        let analyticalTauGrad = Array(grads[0][(4 * totalDofs)..<(5 * totalDofs)])

        // Verify every DOF's appliedTau gradient across all 3 heterogeneous worlds via central finite differences!
        let eps: Float = 1e-2
        let dofStart = batched.unifiedState.worldDofStart
        for w in 0..<3 {
            let nd = dofStart[w + 1] - dofStart[w]
            for localD in 0..<nd {
                let gIdx = dofStart[w] + localD
                func evalLoss(delta: Float) throws -> Float {
                    try batched.reset()
                    for ww in 0..<3 {
                        var tau = baseTau[ww]
                        if ww == w { tau[localD] += delta }
                        try batched.setControls(world: ww, appliedTau: tau)
                    }
                    try batched.run(steps: 1, dt: dt)
                    let st = batched.download(world: w)
                    var loss: Float = 0
                    for d in 0..<nd { loss += seeds[totalDofs + dofStart[w] + d] * st.qd[d] }
                    return loss
                }
                let lp = try evalLoss(delta: eps)
                let lm = try evalLoss(delta: -eps)
                let fd = (lp - lm) / (2 * eps)
                let tol = max(5e-3 * abs(fd), 5e-4)
                XCTAssertEqual(
                    analyticalTauGrad[gIdx], fd, accuracy: tol,
                    "Heterogeneous backward VJP dLoss/dTau mismatch at world \(w) dof \(localD): got \(analyticalTauGrad[gIdx]) vs fd \(fd)")
            }
        }
    }

    func testCrossSceneMeshSDFContentDeduplicationAndActiveMultiEmbodimentCSR() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal device available")
        }

        // 1. Two separately cooked MeshSDF instances with identical triangle geometry must deduplicate to 1!
        let verts: [F3] = [
            F3(-0.1, -0.1, -0.1), F3(0.1, -0.1, -0.1), F3(0.1, 0.1, -0.1), F3(-0.1, 0.1, -0.1),
            F3(-0.1, -0.1, 0.1), F3(0.1, -0.1, 0.1), F3(0.1, 0.1, 0.1), F3(-0.1, 0.1, 0.1),
        ]
        let tris: [(Int, Int, Int)] = [
            (0, 2, 1), (0, 3, 2),
            (4, 5, 6), (4, 6, 7),
            (0, 1, 5), (0, 5, 4),
            (2, 3, 7), (2, 7, 6),
            (0, 4, 7), (0, 7, 3),
            (1, 2, 6), (1, 6, 5),
        ]
        let meshA = SurfaceMesh(vertices: verts, normals: [], triangles: tris)
        let meshB = SurfaceMesh(vertices: verts, normals: [], triangles: tris)
        let sdfA = try MeshSDF(mesh: meshA, resolution: 16, padding: 0.02)
        let sdfB = try MeshSDF(mesh: meshB, resolution: 16, padding: 0.02)
        XCTAssertTrue(sdfA !== sdfB, "Distinct Swift MeshSDF instances required to test content hashing")

        func meshScene(name: String, sdf: MeshSDF, height: Double, extraBox: Bool) -> SceneDescription {
            var d = SceneDescription(name: name)
            d.shapes = [.ground(friction: 0.7)]
            d.bodies.append(.box(name: "m0", mass: 1.5, halfExtents: SIMD3(0.1, 0.1, 0.1)))
            d.joints.append(.free("jm0", child: 0, pose: .translation(0, 0, height)))
            var s = SceneDescription.Shape(body: 0, pose: .identity, geometry: .meshSDF(sdf))
            s.material.friction = 0.7
            d.shapes.append(s)
            if extraBox {
                d.bodies.append(.box(name: "b1", mass: 0.8, halfExtents: SIMD3(0.06, 0.06, 0.06)))
                d.joints.append(.free("jb1", child: 1, pose: .translation(0, 0, height + 0.22)))
                var s2 = SceneDescription.Shape(body: 1, pose: .identity, geometry: .box(halfExtents: SIMD3(0.06, 0.06, 0.06)))
                s2.material.friction = 0.7
                d.shapes.append(s2)
            }
            return d
        }

        // 2. Combine distinct MeshSDF worlds + two high-DOF branching embodiments (26-DOF + 36-DOF)
        //    under default SteelBatchOptions() — verify automatic CSR coalescing, multi-topology
        //    sparse mass, content-hashed MeshSDF dedup, AND active per-world sinusoidal action parity!
        let r26 = branchingRobotScene(name: "quad26", branchCount: 4, linksPerBranch: 5, rootHeight: 1.55)
        let r36 = branchingRobotScene(name: "pent36", branchCount: 5, linksPerBranch: 6, rootHeight: 1.85)
        let msA = meshScene(name: "meshA", sdf: sdfA, height: 0.25, extraBox: false)
        let msB = meshScene(name: "meshB", sdf: sdfB, height: 0.28, extraBox: true)

        let combined = try SceneDescription.combining([r26, r36, msA, msB, r26, r36], name: "active_multi_embodiment")
        let compiled = try SceneCompiler.compileBatched(
            combined,
            options: SceneCompileOptions(contacts: .producer),
            batchOptions: SteelBatchOptions())
        // Default pureBucketThreshold = 24 coalesces all 6 compatible worlds into 1 native CSR bucket!
        XCTAssertEqual(compiled.buckets.count, 1)
        XCTAssertFalse(compiled.buckets[0].isPureHomogeneous)

        let batched = try compiled.makeResidentSolver(device: device)
        XCTAssertEqual(batched.sharedAssets?.distinctMeshSDFCount, 1, "Identical separately-cooked MeshSDFs must deduplicate to 1")
        XCTAssertTrue(batched.buckets[0].usesCompactRows)
        XCTAssertTrue(batched.buckets[0].hasMultiTopologySparseMass)

        // Apply distinct active time-varying PD targets per world and step 16 substeps.
        let dt: Float = 1.0 / 240.0
        let dofStarts = batched.unifiedState.worldDofStart
        let ctrlPtr = batched.unifiedState.controls.contents().assumingMemoryBound(to: Float.self)
        func writeWorldAction(world w: Int, step: Int, dst: UnsafeMutablePointer<Float>, base: Int, count: Int) {
            let t = Float(step) * dt
            for d in 6..<count {
                dst[base + d] = 0.2 * sin(2.0 * .pi * 1.5 * t + Float(w) * 0.4 + Float(d) * 0.3)
            }
        }
        for frame in 0..<4 {
            for w in 0..<6 {
                let b = dofStarts[w], c = dofStarts[w + 1] - b
                writeWorldAction(world: w, step: frame * 4, dst: ctrlPtr, base: b, count: c)
            }
            try batched.run(steps: 4, dt: dt)
        }

        // Verify every world against a standalone single-world oracle with identical actions.
        for w in 0..<6 {
            let soloDesc = try combined.subset(worlds: [w])
            let soloCompiled = try SceneCompiler.compile(soloDesc, options: SceneCompileOptions(contacts: .producer))
            let soloProd = try soloCompiled.contacts?.makeGPUProducer(device: device)
            let solo = try SteelResidentSolver(
                model: soloCompiled.model, initialState: soloCompiled.initialState,
                producer: soloProd, bodyTargets: soloCompiled.contacts?.bodyTargets,
                worldOrigins: soloCompiled.contacts?.worldOrigins ?? [],
                options: soloCompiled.options, capacity: soloCompiled.capacity,
                device: device, configuration: soloCompiled.configuration,
                sharedQueue: nil, sharedSparseContext: nil)
            try solo.setLinkFrames(soloCompiled.principalRotation)
            let sCtrl = solo.state.controls.contents().assumingMemoryBound(to: Float.self)
            let nd = soloCompiled.model.dofCount
            for frame in 0..<4 {
                writeWorldAction(world: w, step: frame * 4, dst: sCtrl, base: 0, count: nd)
                try solo.run(steps: 4, dt: dt)
            }
            var oracle = soloCompiled.initialState
            try solo.download(into: &oracle)
            let got = batched.download(world: w)
            for i in oracle.q.indices {
                XCTAssertEqual(got.q[i], oracle.q[i], accuracy: 1e-4, "world \(w) q[\(i)]")
            }
            for i in oracle.qd.indices {
                XCTAssertEqual(got.qd[i], oracle.qd[i], accuracy: 5e-4, "world \(w) qd[\(i)]")
            }
        }
    }

    func testDebugSnapshotOnDefaultFactorRowsAndCompactRows() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // 1. Default homogeneous factorRows solver (box resting on ground) must not trap in debugSnapshot().
        let box = freeBoxScene(name: "snap_box", mass: 1.0, height: 0.082)
        let compiled = try SceneCompiler.compile(box, options: SceneCompileOptions(contacts: .producer))
        let prod = try compiled.contacts?.makeGPUProducer(device: device)
        let resident = try SteelResidentSolver(
            model: compiled.model, initialState: compiled.initialState,
            producer: prod, bodyTargets: compiled.contacts?.bodyTargets,
            worldOrigins: compiled.contacts?.worldOrigins ?? [],
            options: compiled.options, capacity: compiled.capacity,
            device: device, configuration: compiled.configuration,
            sharedQueue: nil, sharedSparseContext: nil)
        try resident.run(steps: 4, dt: 1.0 / 240.0)
        let defaultSnap = resident.debugSnapshot(world: 0)
        XCTAssertGreaterThan(defaultSnap.rowCount, 0, "Resting box must emit contact rows")
        XCTAssertEqual(defaultSnap.response.count, defaultSnap.rowCount * compiled.model.dofCount)
        XCTAssertTrue(defaultSnap.response.allSatisfy(\.isFinite))
        XCTAssertTrue(defaultSnap.jacobian.allSatisfy(\.isFinite))

        // 2. Heterogeneous CSR bucket with usesCompactRows == true must also decode response/jacobian cleanly.
        let combined = try SceneDescription.combining(
            [box, revoluteChainScene(name: "snap_chain", links: 2, mass: 1.0)],
            name: "snap_hetero")
        let batchCompiled = try SceneCompiler.compileBatched(
            combined,
            options: SceneCompileOptions(contacts: .producer),
            batchOptions: SteelBatchOptions(pureBucketThreshold: 16, maxBuckets: 1, allowHeterogeneousCSR: true))
        let batched = try batchCompiled.makeResidentSolver(device: device)
        XCTAssertTrue(batched.buckets[0].usesCompactRows)
        try batched.run(steps: 4, dt: 1.0 / 240.0)
        for w in 0..<2 {
            let snap = batched.buckets[0].residentSolver.debugSnapshot(world: w)
            XCTAssertTrue(snap.response.allSatisfy(\.isFinite))
            XCTAssertTrue(snap.jacobian.allSatisfy(\.isFinite))
            if w == 0 {
                XCTAssertGreaterThan(snap.rowCount, 0)
            }
        }
    }

    func testRuntimeActivationWithGlobalContactBodyOfShape() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        // Two identical-topology worlds with differing per-world shape friction trigger
        // `contactBodyOfShapeIsGlobal == true` in SteelModel.
        let s0 = freeBoxScene(name: "act_w0", mass: 1.0, height: 0.105, friction: 0.4)
        let s1 = freeBoxScene(name: "act_w1", mass: 1.0, height: 0.105, friction: 0.8)
        let combined = try SceneDescription.combining([s0, s1], name: "global_shape_activation")
        let compiled = try SceneCompiler.compile(combined, options: SceneCompileOptions(contacts: .producer))
        XCTAssertTrue(compiled.model.contactBodyOfShapeIsGlobal)
        let prod = try compiled.contacts?.makeGPUProducer(device: device)
        let resident = try SteelResidentSolver(
            model: compiled.model, initialState: compiled.initialState,
            producer: prod, bodyTargets: compiled.contacts?.bodyTargets,
            worldOrigins: compiled.contacts?.worldOrigins ?? [],
            options: compiled.options, capacity: compiled.capacity,
            device: device, configuration: compiled.configuration,
            sharedQueue: nil, sharedSparseContext: nil)
        try resident.run(steps: 4, dt: 1.0 / 240.0)
        // Deactivating/reactivating articulations must clear warm starts using global body indices without trapping.
        try resident.setArticulationActivity([false, true])
        try resident.run(steps: 2, dt: 1.0 / 240.0)
        try resident.setArticulationActivity([true, true])
        try resident.run(steps: 2, dt: 1.0 / 240.0)
        var st = compiled.initialState
        try resident.download(into: &st)
        XCTAssertTrue(st.q.allSatisfy(\.isFinite))
        XCTAssertTrue(st.qd.allSatisfy(\.isFinite))
    }

    func testColoredPureBucketPreservesPerWorldGravityInBothOrders() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var gBox = freeBoxScene(name: "grav_box", mass: 1.0, height: 2.0)
        gBox.gravity = SIMD3(0, 0, -9.81)
        gBox.timing = SceneDescription.Timing(frameDuration: 1.0 / 60.0, substeps: 4)
        var zBox = freeBoxScene(name: "zero_grav_box", mass: 1.0, height: 2.0)
        zBox.gravity = SIMD3(0, 0, 0)
        zBox.timing = SceneDescription.Timing(frameDuration: 1.0 / 60.0, substeps: 4)

        for (label, pair, gravIdx, zeroIdx) in [
            ("grav_first", [gBox, zBox], 0, 1),
            ("zero_first", [zBox, gBox], 1, 0),
        ] {
            let combined = try SceneDescription.combining(pair, name: "colored_grav_\(label)")
            let batched = try ColoredBatchedSolver(
                description: combined,
                device: device,
                batchOptions: SteelBatchOptions(pureBucketThreshold: 2, maxBuckets: 4, allowHeterogeneousCSR: true))
            XCTAssertEqual(batched.buckets.count, 1, "\(label): identical layouts must share one pure colored bucket")
            XCTAssertEqual(batched.bucketInfos[0].batchWorlds, 2)
            for _ in 0..<6 {
                let cb = try batched.step()
                cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
            }
            let gravPose = batched.bodyPoses(world: gravIdx)
            let zeroPose = batched.bodyPoses(world: zeroIdx)
            XCTAssertLessThan(gravPose[2], 1.96, "\(label): gravity world must fall")
            XCTAssertEqual(zeroPose[2], 2.0, accuracy: 1e-5, "\(label): zero-gravity world must stay at z=2.0")

            // Verify reset() preserves each world's gravity on subsequent steps too.
            batched.reset()
            for _ in 0..<6 {
                let cb = try batched.step()
                cb.waitUntilCompleted()
                XCTAssertNil(cb.error)
            }
            XCTAssertLessThan(batched.bodyPoses(world: gravIdx)[2], 1.96)
            XCTAssertEqual(batched.bodyPoses(world: zeroIdx)[2], 2.0, accuracy: 1e-5)
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Scene
import Collision
import XCTest
@testable import Solver

final class SteelSerialCompoundFrictionTests: XCTestCase {
    private let centers: [Float] = [-0.21, -0.11, -0.01, 0.32, 0.08]
    private func solver(limited: Bool = false) throws -> SteelMetalSolver {
        let foot = SteelBody(mass: 1, inertia: F3(repeating: 0.04), shape: .box(F3(repeating: 0.04)), friction: 0.6)
        let art = SteelArticulation(bodies: [foot], joints: [.init(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(0.8, 0, -9.81))
        model.contactBodyOfShape = [0, 0, 0, 0, 0, -1]
        model.contactPatchLeaves = centers.enumerated().map { leaf, x in
            .init(center: F3(x, 0, 0), radius: simd_length(F3(repeating: 0.04)), dynamicFriction: leaf == 4 ? 0.85 : 0.6)
        } + [.init(center: .zero, radius: 1e6, dynamicFriction: 0.6)]
        var options = SteelOptions()
        options.contactReductionPolicy = .allWitnesses
        options.frictionAnchorBeta = 0.2
        options.contactWarmStart = true
        options.iterations = 12
        if !limited { options.observables = [.contactForce] }
        let limits: SteelConstraintFamilyLimits? = limited ? .init(articulation: 1, freeBody: 1) : nil
        let solver = try SteelMetalSolver(model: model, options: options, capacity: .init(maxRowsPerWorld: 65, maxContactPairsPerWorld: 5,
            constraintFamilies: limits), contactStorage: .externalOnly)
        var initial = SteelState(model: model)
        initial.q[2] = 0.04
        solver.upload(initial)
        return solver
    }

    private func contacts(_ order: [Int], reverseCorners: Bool = false) -> RigidContactStream {
        var stream = RigidContactStream(capacity: centers.count * 4)
        for leaf in order {
            for k in 0..<4 {
                let corner = reverseCorners ? 3 - k : k
                let x = centers[leaf] + (corner & 1 == 0 ? -0.04 : 0.04)
                let y: Float = corner & 2 == 0 ? -0.04 : 0.04
                stream.append(.init(shapeA: Int32(leaf), shapeB: 5, worldIndex: 0, feature: Int32(corner),
                    pointA: F3(x, y, -0.04), thicknessA: 0, pointB: F3(x, y, 0), thicknessB: 0,
                    normal: F3(0, 0, -1), friction: 0.6), material: .init(restitution: 0, staticFriction: 0.6))
            }
        }
        return stream
    }

    private func readSavedHistoryWords(_ solver: SteelMetalSolver, world: Int) throws -> [UInt32] {
        let saved = try XCTUnwrap(solver.compoundPatches?.history)
        let stride = SteelMetalSolver.CompoundPatches.savedStride
        let words = stride / 4
        let slots = solver.usesSparsePairSlots ? solver.mappedPairSlots : solver.capacity.maxContactPairsPerWorld
        let worlds = solver.model.worldCount
        let totalBytes = worlds * slots * stride
        let allWords: [UInt32]
        if saved.storageMode == .private {
            guard let staging = solver.device.makeBuffer(length: totalBytes, options: .storageModeShared),
                  let cmd = solver.queue.makeCommandBuffer()
            else { return [] }
            solver.syncSparseMappings(to: cmd)
            guard let blit = cmd.makeBlitCommandEncoder() else { return [] }
            blit.copy(from: saved, sourceOffset: 0, to: staging, destinationOffset: 0, size: totalBytes)
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            let ptr = staging.contents().assumingMemoryBound(to: UInt32.self)
            allWords = Array(UnsafeBufferPointer(start: ptr, count: totalBytes / 4))
        } else {
            let ptr = saved.contents().assumingMemoryBound(to: UInt32.self)
            allWords = Array(UnsafeBufferPointer(start: ptr, count: totalBytes / 4))
        }
        var out = [UInt32](repeating: 0, count: slots * words)
        for i in 0..<slots {
            let srcBase = solver.usesSparsePairSlots ? (i * worlds + world) * words : (world * slots + i) * words
            out.replaceSubrange((i * words)..<((i + 1) * words), with: allWords[srcBase..<(srcBase + words)])
        }
        return out
    }

    private func anchors(_ solver: SteelMetalSolver) throws -> [(leaf: Int, row: Int, matched: Bool)] {
        let savedWords = try readSavedHistoryWords(solver, world: 0)
        return savedWords.withUnsafeBufferPointer { buf in
            let saved = UnsafeRawPointer(buf.baseAddress!).assumingMemoryBound(to: Int32.self)
            XCTAssertEqual(saved[10], 5)
            var result: [(Int, Int, Bool)] = []
            for i in 0..<min(5, max(0, Int(saved[10]))) {
                let pair = saved + i * SteelMetalSolver.CompoundPatches.savedStride / 4
                for slot in 0..<8 {
                    let record = pair + 12 + 24 + 28 * slot
                    if record[24] != 0 { result.append((Int(pair[2]), Int(record[26]), record[27] != 0)) }
                }
            }
            return result
        }
    }

    func testCompoundFeetPoolLoadsAcrossManifoldsAndRetainAnchorsOnReorder() throws {
        let engine = try solver()
        let cpu = SteelCPUSolver(model: engine.model, options: engine.options, contactStorage: .externalOnly)
        var cpuState = SteelState(model: engine.model)
        cpuState.q[2] = 0.04
        for step in 0..<4 {
            let stream = contacts(step % 2 == 0 ? [0, 1, 2, 3, 4] : [3, 2, 0, 4, 1], reverseCorners: step % 2 == 1)
            try engine.run(steps: 1, dt: 1/240, contacts: stream)
            try cpu.step(&cpuState, contacts: stream, dt: 1/240)
            let cpuRows = cpu.debugSnapshot(state: cpuState)
            XCTAssertEqual(cpuRows.rowCount, 32)
            let cpuAnchors = cpu.frictionPatchHistory.values.flatMap(\.records).filter { $0.row >= 0 }
            XCTAssertEqual(cpuAnchors.count, 6)
            if step > 0 { XCTAssertTrue(cpuAnchors.allSatisfy(\.matched)) }
            let stored = try anchors(engine)
            let rows = engine.debugSnapshot(world: 0)
            XCTAssertEqual(rows.rowCount, 32) // twenty normals plus two tangent rows at each of six anchors
            XCTAssertEqual(stored.count, 6)
            let forces = engine.contactForces()
            let expected = Set(centers.indices.flatMap { leaf in (0..<4).map { SIMD2(leaf, $0) } })
            XCTAssertEqual(Set(forces.map { SIMD2($0.shapeA, Int($0.feature)) }), expected)
            XCTAssertTrue(forces.allSatisfy { $0.world == 0 && $0.shapeB == 5 && $0.normal.z < -0.99 })
            XCTAssertGreaterThan(forces.reduce(Float(0)) { $0 - simd_dot($1.normal, $1.wrench.force) }, 1)
            let meta = engine.bRowBlockMeta.contents().assumingMemoryBound(to: Int32.self)
            let links = meta + engine.capacity.maxRowsPerWorld * 8
            for anchor in stored {
                guard anchor.row >= 0 else { XCTFail("missing allocated friction rows"); continue }
                var row = -1 - Int(meta[anchor.row * 8 + 5]), seen = Set<Int>()
                while row >= 0 && row < rows.rowCount && seen.insert(row).inserted { row = Int(links[row]) }
                XCTAssertEqual(row, -1)
                XCTAssertEqual(seen.count, anchor.leaf < 3 ? 12 : 4)
            }
            if step > 0 { XCTAssertTrue(stored.allSatisfy(\.matched)) }
        }
    }

    func testDisabledColliderContributesToTheFrictionEnvelope() throws {
        for (radius, rows): (Float, Int) in [(0.1, 4), (1, 6)] {
            var scene = PhysicsScene(name: "collision-disabled patch geometry")
            let body = scene.addBody(size: F3(repeating: 0.2), density: 0, friction: 0.5,
                position: F3(0, 0, 0.1), mass: 1, diagonalInertia: F3(repeating: 0.04), collisionEnabled: false)
            let active = scene.addCollider(body: body, size: F3(repeating: 0.2), shape: .sphere, convexAssetID: nil)
            let disabled = scene.addCollider(body: body, size: F3(repeating: 2 * radius), shape: .sphere,
                                             convexAssetID: nil, collisionEnabled: false)
            scene.addBody(size: F3(4, 4, 0.2), density: 0, friction: 0.5, position: F3(0, 0, -0.1))
            let model = try SteelSceneCompiler.compile(from: scene, worlds: 1).model
            let floor = scene.colliders.count - 1
            XCTAssertEqual(model.contactBodyOfShape[disabled], Int32.min)
            var options = SteelOptions()
            options.contactReductionPolicy = .allWitnesses
            options.frictionAnchorBeta = 0.2
            let gpu = try SteelMetalSolver(model: model, options: options, contactStorage: .externalOnly)
            let cpu = SteelCPUSolver(model: model, options: options, contactStorage: .externalOnly)
            var state = SteelState(model: model)
            state.q[2] = 0.1
            gpu.upload(state)
            var stream = RigidContactStream(capacity: 2)
            for (i, gap): (Int32, Float) in [(0, 0), (1, 0.005)] {
                let x: Float = i == 0 ? -0.04 : 0.04
                stream.append(.init(shapeA: Int32(active), shapeB: Int32(floor), worldIndex: 0, feature: i,
                    pointA: F3(x, 0, gap - 0.1), thicknessA: 0, pointB: F3(x, 0, 0), thicknessB: 0,
                    normal: F3(0, 0, -1), friction: 0.5), material: .init(restitution: 0, staticFriction: 0.5))
            }
            try gpu.run(steps: 1, dt: 1/240, contacts: stream)
            try cpu.step(&state, contacts: stream, dt: 1/240)
            XCTAssertEqual(gpu.debugSnapshot().rowCount, rows)
            XCTAssertEqual(cpu.debugSnapshot(state: state).rowCount, rows)
        }
    }

    func testSingleExternalLeafPoolsFrictionUsingItsOwnRadius() throws {
        let foot = SteelBody(mass: 1, inertia: F3(repeating: 0.04))
        let art = SteelArticulation(bodies: [foot], joints: [.init(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(0, 0, -9.81))
        model.contactBodyOfShape = [0, -1]
        model.contactPatchLeaves = [.init(center: .zero, radius: 0.1, dynamicFriction: 0.6),
                                    .init(center: .zero, radius: 1e6, dynamicFriction: 0.6)]
        let engine = try SteelMetalSolver(model: model, options: SteelOptions(), contactStorage: .externalOnly)
        var initial = SteelState(model: model)
        initial.q[2] = 0.04
        engine.upload(initial)
        var stream = RigidContactStream(capacity: 4)
        for i in 0..<4 {
            let x: Float = i & 1 == 0 ? -0.04 : 0.04
            let y: Float = i & 2 == 0 ? -0.04 : 0.04
            stream.append(.init(shapeA: 0, shapeB: 1, worldIndex: 0, feature: Int32(i),
                pointA: F3(x, y, -0.04), thicknessA: 0, pointB: F3(x, y, 0), thicknessB: 0,
                normal: F3(0, 0, -1), friction: 0.6), material: .init(restitution: 0, staticFriction: 0.6))
        }
        try engine.run(steps: 1, dt: 1/240, contacts: stream)
        XCTAssertNil(engine.compoundPatches)
        XCTAssertEqual(engine.debugSnapshot(world: 0).rowCount, 8) // four normals, two tangent pairs
    }

    func testLiveCompoundFrictionEditPreservesOtherLeavesAndWorlds() throws {
        var scene = PhysicsScene(name: "compound feet")
        let foot = scene.addBody(size: F3(repeating: 0.08), density: 0, friction: 0.6,
            position: F3(0, 0, 0.04), mass: 1, diagonalInertia: F3(repeating: 0.04), collisionEnabled: false)
        for (leaf, x) in centers.enumerated() {
            scene.addCollider(body: foot, size: F3(repeating: 0.08), friction: leaf == 4 ? 0.85 : 0.6,
                              localPosition: F3(x, 0, 0), convexAssetID: nil)
        }
        scene.addBody(size: F3(4, 4, 0.2), density: 0, friction: 0.6, position: F3(0, 0, -0.1))
        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 2)
        var model = compiled.model
        model.contactShapeSources = [10, 11, 12, 13, 14, 22]
        model.gravity = F3(0.8, 0, -9.81)
        let binding = try RigidContactBinding(template: scene, bodyOfSolverBody: [foot], worlds: 2)
        let producer = try RigidContactGPUProducer(scene: binding.scene, filter: binding.filter)
        try producer.configureRigidContactExport(shapes: XCTUnwrap(binding.identities), worldOrigins: binding.worldOrigins)
        var options = SteelOptions()
        options.contactWarmStart = true
        options.contactReductionPolicy = .allWitnesses
        let engine = try SteelResidentSolver(model: model, initialState: compiled.initialState,
            producer: producer, bodyTargets: binding.bodyTargets, worldOrigins: binding.worldOrigins, options: options,
            capacity: .init(maxRowsPerWorld: 128, maxContactPairsPerWorld: 16))
        let dt: Float = 1 / 240
        try engine.run(steps: 3, dt: dt)
        let words = SteelMetalSolver.CompoundPatches.savedStride / 4
        func histories(_ w: Int) -> [Int: [UInt32]] {
            let worldWords = (try? readSavedHistoryWords(engine.solver, world: w)) ?? []
            guard worldWords.count >= words else { return [:] }
            var result: [Int: [UInt32]] = [:]
            for i in 0..<Int(worldWords[10]) {
                let start = i * words
                result[Int(Int32(bitPattern: worldWords[start + 2]))] = Array(worldWords[start..<(start + words)])
            }
            return result
        }
        let unchanged = histories(0), old = histories(1), leaf = 3
        var expected = try XCTUnwrap(old[leaf])
        let records = (0..<8).map { 36 + 28 * $0 }
        XCTAssertTrue(records.contains { expected[$0 + 24] != 0 })
        let impulses = records.flatMap { [$0 + 7, $0 + 11, $0 + 15] }
        XCTAssertTrue(impulses.contains { Float(bitPattern: expected[$0]) != 0 })
        for i in impulses { expected[i] = 0 }
        try engine.updateShapeMaterial(body: 0, slot: leaf, world: 1, friction: 0.5)
        var edited = old
        edited[leaf] = expected
        XCTAssertEqual(histories(1), edited)
        XCTAssertEqual(histories(0), unchanged)
    }

    func testCompoundAnchorsSurviveCompleteRowRejection() throws {
        let engine = try solver(limited: true)
        for step in 0..<2 {
            try engine.run(steps: 1, dt: 1/240, contacts: contacts([0,1,2,3,4]))
            let stored = try anchors(engine)
            XCTAssertEqual(stored.count, 6)
            XCTAssertTrue(stored.allSatisfy { $0.row < 0 })
            if step == 1 { XCTAssertTrue(stored.allSatisfy(\.matched)) }
        }
    }
}

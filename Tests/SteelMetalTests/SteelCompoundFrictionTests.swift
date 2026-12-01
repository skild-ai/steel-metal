// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import SteelCore
import XCTest
@testable import SteelMetal

final class SteelCompoundFrictionTests: XCTestCase {
    private struct Record {
        var leaf, row, owner: Int
        var flags: UInt32
        var field: [UInt32]
    }

    private func input(order: [Int], sleeping: Bool = false, capacity: Int? = nil) throws -> ColoredSceneInput {
        let box = SteelBody(mass: 1, inertia: F3(repeating: 0.04), shape: .box(F3(0.04, 0.04, 0.04)), friction: 0.6)
        let art = SteelArticulation(bodies: [box], joints: [.init(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(0.8, 0, -9.81))
        model.groundEnabled = true
        var state = SteelState(model: model)
        state.q[2] = 0.04
        var options = SteelOptions.newtonSteel
        options.iterations = 12
        options.contactWarmStart = true
        options.frictionAnchorBeta = 0.2
        var scene = try ColoredSceneInput(name: "compound feet", model: model, state: state, options: options,
                                          frameDuration: 1.0 / 240, substeps: 1)
        scene.options.sleeping = sleeping
        scene.options.sleepQuietTime = 0.02
        scene.options.sleepLinearThreshold = 0.2
        scene.options.sleepAngularThreshold = 0.2
        scene.options.contactReductionPolicy = .allWitnesses
        if let capacity { scene.options.constraintFamilies = .init(propagation: capacity) }
        let foot = try XCTUnwrap(scene.shapes.first { $0.body == 0 })
        let floor = try XCTUnwrap(scene.shapes.first { $0.body < 0 })
        // The gap between consecutive feet 0/1/2 is below their combined enclosing radii.
        // The ends alone are too far apart. Foot 3 is a disconnected piece with equal friction;
        // foot 4 is adjacent but has a distinct coefficient.
        let xs = [-0.21, -0.11, -0.01, 0.32, 0.08]
        scene.shapes = order.map { j in
            var f = foot
            f.pose.position.x = xs[j]
            f.friction = j == 4 ? 0.85 : 0.6
            f.sourceShape = j
            return f
        } + [floor]
        return scene
    }

    private func records(_ packed: ColoredPackedScene, _ solver: ColoredSolver, generation: Int,
                         labels: [Int]) -> [Record] {
        let w = solver.frictionHistory.contents().assumingMemoryBound(to: UInt32.self)
        let hash = packed.capacity.anchorHash, keys = 10 * packed.capacity.warmStartHash
        let stride = Int(packed.constants["AVN"]!), count = Int(packed.constants["AVCOUNT"]!)
        let base = keys + 2 * hash + generation * count * stride
        var records: [Record] = []
        for slot in 0..<hash where w[keys + generation * hash + slot] > 0 {
            let first = Int(w[keys + generation * hash + slot]) - 1
            let end = Int(w[base + first * stride + 25])
            for row in first..<end {
                let o = base + stride * row, a = Int(w[o + 20]), b = Int(w[o + 21])
                guard w[o+1] & 4 != 0 else { continue }
                let leaf = a < labels.count ? a : b
                records.append(.init(leaf: labels[leaf], row: row, owner: Int(w[o+24]), flags: w[o+1],
                                     field: Array(UnsafeBufferPointer(start: w + o + 2, count: 18))))
            }
        }
        return records
    }

    func testCapsuleAgainstBoxStoresMaterialsAndLeavesInBodyOrder() throws {
        let box = SteelBody(mass: 0, inertia: F3(repeating: 0.05), shape: .box(F3(0.3, 0.3, 0.1)), friction: 0.2)
        let capsule = SteelBody(mass: 1, inertia: F3(repeating: 0.01),
                                shape: .capsule(radius: 0.04, halfLength: 0.02), friction: 0.8)
        let bodies = [box, capsule].map {
            SteelArticulation(bodies: [$0], joints: [.init(type: .free, parent: -1, child: 0)])
        }
        var model = SteelModel(articulations: bodies, worlds: 1, gravity: F3(2, 0, -9.81))
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.q[9] = 0.159
        var options = SteelOptions.newtonSteel
        options.iterations = 8
        options.contactWarmStart = true
        options.frictionAnchorBeta = 0.2
        let input = try ColoredSceneInput(name: "capsule and box", model: model, state: state, options: options,
                                          frameDuration: 1.0 / 240, substeps: 1)
        let packed = try ColoredScenePacker.pack(input)
        let solver = try ColoredSolver(scene: packed, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try solver.advance(frames: 1, substeps: 1, dt: 1.0 / 240)
        let warm = solver.frictionHistory.contents().assumingMemoryBound(to: UInt32.self)
        let hash = packed.capacity.anchorHash, keys = packed.capacity.warmStartHash * 10
        let stride = Int(try XCTUnwrap(packed.constants["AVN"]))
        let records = Int(try XCTUnwrap(packed.constants["AVCOUNT"]))
        let occupied = (0..<hash).filter { warm[keys + hash + $0] > 0 }
        XCTAssertEqual(occupied.count, 1)
        let entry = try XCTUnwrap(occupied.first)
        let row = Int(warm[keys + hash + entry]) - 1
        let record = keys + 2 * hash + (records + row) * stride
        XCTAssertEqual(warm[record + 1] & 1, 1)
        // The primitive query is capsule first. The solver pair applies forces to box then capsule.
        XCTAssertEqual([warm[record + 20], warm[record + 21]], [0, 1])
        XCTAssertEqual([Float(bitPattern: warm[record + 22]), Float(bitPattern: warm[record + 23])], [0.2, 0.8])
    }

    func testPatchScaleUsesShapeBoundsAboutTheBodyOriginIndependentlyOfCOM() throws {
        var scene = try input(order: [0, 1, 2, 3, 4])
        scene.bodies[0].centreOfMass.x = 0.5
        let packed = try ColoredScenePacker.pack(scene)
        let initial = try XCTUnwrap(packed.buffers[.sceneFloats]?.initial)
        let scale = try XCTUnwrap(packed.constants["SF_PATCH_RADIUS"]).rounded(.towardZero)
        let body = try XCTUnwrap(packed.constants["SF_BODY"]).rounded(.towardZero)
        initial.withUnsafeBytes { bytes in
            let values = bytes.bindMemory(to: Float.self)
            let radius = Float(3).squareRoot() * 0.04
            XCTAssertEqual(values[4 * Int(scale)], radius, accuracy: 1e-6)
            XCTAssertEqual(values[4 * Int(scale) + scene.shapes.count], 0.32 + radius, accuracy: 1e-6)
            XCTAssertEqual(values[4 * Int(body) + 11], 0.71 + radius, accuracy: 1e-6)
        }
    }

    func testTransitiveSeamDisconnectedFeetAndRawMaterialsAreOrderIndependent() throws {
        for order in [[0,1,2,3,4], [3,2,0,4,1]] {
            let packed = try ColoredScenePacker.pack(input(order: order))
            let solver = try ColoredSolver(scene: packed, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
            try solver.advance(frames: 1, substeps: 1, dt: 1/240)
            let contacts = records(packed, solver, generation: 1, labels: order)
            let members = Dictionary(grouping: contacts, by: \.owner).values.map { Set($0.map(\.leaf)) }
            XCTAssertEqual(Set(members), Set([Set([0,1,2]), Set([3]), Set([4])]))
            XCTAssertEqual(contacts.count, 20)
            XCTAssertTrue(contacts.allSatisfy { $0.owner < packed.capacity.contacts })
            for group in Dictionary(grouping: contacts, by: \.owner).values {
                XCTAssertLessThanOrEqual(group.filter { $0.flags & 1 != 0 }.count, 2)
            }
        }
    }

    func testRejectedRowsKeepGeometricAnchorsAndFrozenContactsKeepTheirSpringBits() throws {
        let labels = [0,1,2,3,4]
        let cap = try ColoredScenePacker.pack(input(order: labels, capacity: 1))
        let limited = try ColoredSolver(scene: cap, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try limited.advance(frames: 1, substeps: 1, dt: 1/240)
        let rejected = records(cap,limited,generation: 1,labels: labels)
        XCTAssertEqual(rejected.filter { $0.flags & 1 != 0 }.count, 6)
        XCTAssertTrue(rejected.filter { $0.flags & 1 != 0 }.allSatisfy { $0.field[6..<9].allSatisfy { $0 == 0 } })

        let packed = try ColoredScenePacker.pack(input(order: labels, sleeping: true))
        let solver = try ColoredSolver(scene: packed, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        var frame = 0
        repeat {
            try solver.advance(frames: 1, substeps: 1, dt: 1/240)
            frame += 1
        } while solver.statistics(world: 0).sleepingNodes == 0 && frame < 240
        XCTAssertGreaterThan(solver.statistics(world: 0).sleepingNodes,0)
        let previous = records(packed,solver,generation: frame % 2,labels: labels).filter { $0.flags & 1 != 0 }
        XCTAssertFalse(previous.isEmpty)
        XCTAssertTrue(previous.contains { $0.field[6..<9].contains { Float(bitPattern: $0) != 0 } })
        try solver.advance(frames: 1, substeps: 1, dt: 1/240)
        let next = records(packed,solver,generation: (frame + 1) % 2,labels: labels).filter { $0.flags & 1 != 0 }
        XCTAssertEqual(previous.map(\.leaf),next.map(\.leaf))
        XCTAssertEqual(previous.map(\.field),next.map(\.field))
    }
}

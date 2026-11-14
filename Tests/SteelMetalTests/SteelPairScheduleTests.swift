import XCTest
import simd
import SteelCore
@testable import SteelMetal

final class SteelPairScheduleTests: XCTestCase {
    func testUnequalGapPatchPreservesEachWitnessTarget() throws {
        let art = SteelSystemTests.freeBox(half: F3(repeating: 0.2), mass: 1, at: F3(0, 0, 0.2))
        var model = SteelModel(articulations: [art, art], worlds: 3, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        var options = SteelOptions()
        options.iterations = 32
        options.velocityIterations = 1
        options.contactRegularization = 0
        options.angularDamping = 0
        let cpu = SteelCPUSolver(model: model, options: options, contactStorage: .externalOnly)
        let serial = try SteelMetalSolver(model: model, options: options,
            solveMode: .serial, contactStorage: .externalOnly)
        let colored = try SteelMetalSolver(model: model, options: options,
            solveMode: .colored, contactStorage: .externalOnly)
        // Transition between equal-gap patches and tilted/speculative faces
        // while retaining the same pair/features and solver histories.
        for tilt: Float in [0, 0.01, 0, -0.02] {
            var initial = SteelState(model: model)
            let rotation = Quat(angle: tilt, axis: F3(0, 1, 0))
            var contacts = RigidContactStream(capacity: 12)
            for world in 0..<3 {
                let base = world*14
                initial.q[base+3] = rotation.imag.x
                initial.q[base+4] = rotation.imag.y
                initial.q[base+5] = rotation.imag.z
                initial.q[base+6] = rotation.real
                initial.qd[world*12+2] = -0.1
                for k in 0..<4 {
                    let local = F3(k&1 == 0 ? -0.1 : 0.1, k&2 == 0 ? -0.1 : 0.1, -0.2)
                    let p = F3(0, 0, 0.2) + rotation.act(local)
                    contacts.append(RigidContactRecord(shapeA: 0, shapeB: 1,
                        worldIndex: Int32(world), feature: Int32(k), pointA: local, thicknessA: 0,
                        pointB: F3(p.x, p.y, 0), thicknessB: 0, normal: F3(0, 0, -1), friction: 0.5),
                        material: RigidContactMaterial(restitution: 0, staticFriction: 0.5))
                }
            }
            var reference = initial
            try cpu.step(&reference, contacts: contacts, dt: 0.01)
            let expectedRows = tilt == 0 ? 6 : 12
            XCTAssertEqual(cpu.debugSnapshot(state: reference).rowCount, expectedRows)
            for gpu in [serial, colored] {
                gpu.upload(initial)
                try gpu.run(steps: 1, dt: 0.01, contacts: contacts)
                var actual = initial
                gpu.download(into: &actual)
                for world in 0..<3 {
                    let snapshot = gpu.debugSnapshot(world: world)
                    XCTAssertEqual(snapshot.rowCount, expectedRows)
                    if tilt != 0 {
                        XCTAssertEqual(snapshot.rowTypes.filter { $0 == 0 }.count, 4)
                    }
                }
                for i in actual.qd.indices {
                    XCTAssertEqual(actual.qd[i], reference.qd[i], accuracy: 2e-4)
                }
            }
        }
    }

    func testTrueColorOverflowRetainsEveryGroupedWitness() throws {
        let pairCount = SteelMetalSolver.maxColoredWaves + 1
        let art = SteelSystemTests.freeBox(half: F3(repeating: 0.2), mass: 1, at: F3(0, 0, 0.2))
        var model = SteelModel(articulations: [art, art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0] + Array(repeating: -1, count: pairCount)
        var options = SteelOptions()
        options.iterations = 64
        options.velocityIterations = 0
        options.frictionEnabled = false
        options.contactRegularization = 0
        let gpu = try SteelMetalSolver(model: model, options: options,
            capacity: SteelCapacity(maxRowsPerWorld: pairCount*8, maxContactPairsPerWorld: pairCount),
            solveMode: .colored, contactStorage: .externalOnly)
        var stream = RigidContactStream(capacity: pairCount*8)
        for pair in 1...pairCount {
            for k in 0..<8 {
                let theta = Float(k)*Float.pi/4
                let point = F3(cos(theta)*0.12, sin(theta)*0.12, k.isMultiple(of: 2) ? 0.03 : 0)
                stream.append(RigidContactRecord(shapeA: 0, shapeB: Int32(pair), worldIndex: 0,
                    feature: Int32(k), pointA: point-F3(0, 0, 0.2), thicknessA: 0,
                    pointB: point, thicknessB: 0, normal: F3(0, 0, -1), friction: 0),
                    material: RigidContactMaterial(restitution: 0, staticFriction: 0))
            }
        }
        var state = SteelState(model: model)
        state.qd[2] = -0.2
        gpu.upload(state)
        try gpu.run(steps: 1, dt: 1.0/240, contacts: stream)
        gpu.download(into: &state)
        let histogram = gpu.bColorCounts.contents().assumingMemoryBound(to: UInt32.self)
        XCTAssertEqual(histogram[SteelMetalSolver.maxColoredWaves], 1,
                       "only the final pair exceeds the parallel color budget")
        XCTAssertEqual(gpu.rowCapacityUsage[0].emitted, pairCount*8)
        XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
        XCTAssertLessThan(abs(state.qd[2]), 1e-4)
        XCTAssertLessThan(abs(state.qd[3])+abs(state.qd[4]), 1e-3)
    }

    func testArticulatedOverflowIgnoresUnusedCapacityAndEmptyWorlds() throws {
        let pairCount = SteelMetalSolver.maxColoredWaves + 1
        let box = SteelSystemTests.freeBox(half: F3(repeating: 0.2), mass: 1,
                                        at: F3(0, 0, 0.2))
        let hinge = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.1))],
            joints: [SteelJoint(type: .revolute, parent: -1, child: 0)])
        var model = SteelModel(articulations: [box, hinge], worlds: 3, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0] + Array(repeating: -1, count: pairCount)
        var options = SteelOptions()
        options.iterations = 4
        options.velocityIterations = 1
        options.frictionEnabled = false
        options.contactRegularization = 0
        var contacts = RigidContactStream(capacity: pairCount * 3)
        // Different active lengths, with an empty world between them. Both
        // populated worlds overflow the available parallel color budget.
        for world in [0, 2] {
            for pair in 1...pairCount {
                for witness in 0..<(world == 0 ? 2 : 1) {
                    let p = F3(Float(witness) * 0.1, 0, 0)
                    contacts.append(RigidContactRecord(shapeA: 0, shapeB: Int32(pair),
                        worldIndex: Int32(world), feature: Int32(witness),
                        pointA: p - F3(0, 0, 0.2), thicknessA: 0,
                        pointB: p, thicknessB: 0,
                        normal: witness == 0 ? F3(0, 0, -1) : normalize(F3(0.1, 0, -1)), friction: 0),
                        material: RigidContactMaterial(restitution: 0))
                }
            }
        }
        var initial = SteelState(model: model)
        for world in 0..<3 { initial.qd[world * 7 + 2] = -0.2 }
        var reference: SteelState?
        for rows in [pairCount*2, 4096] {
            let gpu = try SteelMetalSolver(model: model, options: options,
                capacity: SteelCapacity(maxRowsPerWorld: rows, maxContactPairsPerWorld: pairCount),
                solveMode: .colored, contactStorage: .externalOnly)
            XCTAssertFalse(gpu.coloredFreeRigidOnly)
            gpu.upload(initial)
            try gpu.run(steps: 1, dt: 1 / 240, contacts: contacts)
            var state = initial
            gpu.download(into: &state)
            XCTAssertEqual(gpu.rowCapacityUsage.map(\.emitted), [pairCount*2, 0, pairCount])
            let counts = gpu.bColorCounts.contents().assumingMemoryBound(to: UInt32.self)
            XCTAssertEqual(counts[SteelMetalSolver.maxColoredWaves], 2)
            XCTAssertEqual(state.qd[7 + 2], initial.qd[7 + 2], accuracy: 1e-6)
            XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
            if let reference {
                for (a, b) in zip(state.q, reference.q) { XCTAssertEqual(a, b, accuracy: 1e-6) }
                for (a, b) in zip(state.qd, reference.qd) { XCTAssertEqual(a, b, accuracy: 1e-6) }
            } else { reference = state }
        }
    }

    func testNoncoplanarPointFallbackRunsAsOnePairUnit() throws {
        let art = SteelSystemTests.freeBox(half: F3(repeating: 0.2), mass: 1,
                                        at: F3(0, 0, 0.2))
        // Two bodies per world force the actual colored path; one-body
        // worlds deliberately specialize to serial regardless of mode label.
        var model = SteelModel(articulations: [art, art], worlds: 32)
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        let capacity = SteelCapacity(maxRowsPerWorld: 64, maxContactPairsPerWorld: 1)
        let cases: [(friction: Bool, patches: Bool, regularization: Float)] = [
            (true, true, 0), (false, true, 0),
            (true, false, 0), (false, false, 0), (true, false, 0.01)
        ]
        for (friction, patches, regularization) in cases {
            var options = SteelOptions()
            options.iterations = 16
            options.velocityIterations = 1
            options.frictionEnabled = friction
            options.patchWrenchContacts = patches
            options.contactRegularization = regularization
            let serial = try SteelMetalSolver(model: model, options: options,
                capacity: capacity, solveMode: .serial, contactStorage: .externalOnly)
            let colored = try SteelMetalSolver(model: model, options: options,
                capacity: capacity, solveMode: .colored, contactStorage: .externalOnly)
            var a = SteelState(model: model), b = a
            for w in 0..<32 { a.qd[w*12] = 0.1; a.qd[w*12+2] = -0.2 }
            b = a
            serial.upload(a); colored.upload(b)
            // Alternate wrench and point layouts, change active witnesses,
            // reset history, and return to eight points. This catches stale
            // negative group endpoints as rows and warm identities change.
            for (step, count) in [8, 4, 1, 8, 4, 8].enumerated() {
                if step == 3 { serial.resetHistory(); colored.resetHistory() }
                var stream = RigidContactStream(capacity: 32*count)
                for w in 0..<32 {
                    for k in 0..<count {
                        let theta = Float(k) * 2 * Float.pi / Float(count)
                        // Eight witnesses alternate between two levels:
                        // valid normals, noncoplanar geometry, no wrench fit.
                        let z: Float = count == 8 && k.isMultiple(of: 2) ? 0.03 : 0
                        let point = F3(cos(theta)*0.12, sin(theta)*0.12, z)
                        stream.append(RigidContactRecord(shapeA: 0, shapeB: 1,
                            worldIndex: Int32(w), feature: Int32((k+step)%8),
                            pointA: point-F3(0, 0, 0.2), thicknessA: 0,
                            pointB: point, thicknessB: 0,
                            normal: F3(0, 0, -1), friction: 0.5),
                            material: RigidContactMaterial(restitution: 0, staticFriction: 0.5))
                    }
                }
                try serial.run(steps: 1, dt: 1.0/240, contacts: stream)
                try colored.run(steps: 1, dt: 1.0/240, contacts: stream)
                serial.download(into: &a); colored.download(into: &b)
                let histogram = colored.bColorCounts.contents().assumingMemoryBound(to: UInt32.self)
                XCTAssertEqual(histogram[0], 32, "one unit per independent pair")
                XCTAssertEqual(histogram[SteelMetalSolver.maxColoredWaves], 0)
                if count == 8 {
                    XCTAssertEqual(colored.rowCapacityUsage[0].emitted, friction ? 24 : 8,
                                   "all point witnesses must remain in the solve")
                }
                for i in a.qd.indices {
                    XCTAssertEqual(a.qd[i], b.qd[i], accuracy: 3e-5,
                                   "step \(step), friction \(friction), qd \(i)")
                }
            }
        }
    }
}

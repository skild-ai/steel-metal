import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

final class SteelColoredArticulationTests: XCTestCase {
    func testDenseExternalContactsRetainParallelColorsAndSafeOverflow() throws {
        // Two independent bodies contact many distinct static shapes. Contacts
        // on one body must stay ordered, but the bodies can solve in parallel.
        for (bodies, worlds) in [(1, 1), (2, 2)] {
            let count = 72
            var model = SteelModel(articulations: (0..<bodies).map { body in
                SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1,
                    at: F3(Float(body), 0, 0.1))
            } + [SteelArticulation(bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
                joints: [SteelJoint(type: .fixed, parent: -1, child: 0)])],
                worlds: worlds, gravity: .zero)
            model.groundEnabled = false
            model.contactBodyOfShape = (0..<bodies).map { Int32($0) } + [Int32](repeating: -1, count: count)
            var contacts = RigidContactStream(capacity: count * bodies * worlds)
            for world in 0..<worlds {
                for shape in 0..<count {
                    for body in 0..<bodies {
                        contacts.append(RigidContactRecord(shapeA: Int32(body),
                            shapeB: Int32(shape + bodies), worldIndex: Int32(world),
                            pointA: F3(0, 0, -0.1), thicknessA: 0,
                            pointB: F3(Float(body), 0, 0), thicknessB: 0,
                            normal: F3(0, 0, -1), friction: 0),
                            material: RigidContactMaterial(restitution: 0))
                    }
                }
            }
            var options = SteelOptions()
            options.patchWrenchContacts = false
            options.angularDamping = 0
            let capacity = SteelCapacity(maxRowsPerWorld: count * 6,
                                       maxContactPairsPerWorld: count * 2)
            var initial = SteelState(model: model)
            for body in 0..<(bodies * worlds) { initial.qd[body * 6 + 2] = -1 }
            func run(_ mode: SteelGPUSolveMode) throws -> SteelState {
                let gpu = try SteelMetalSolver(model: model, options: options,
                    capacity: capacity, solveMode: mode, contactStorage: .externalOnly)
                gpu.upload(initial)
                try gpu.run(steps: 1, dt: 1 / 240, contacts: contacts)
                var state = initial
                gpu.download(into: &state)
                if mode == .colored {
                    let counts = gpu.bColorCounts.contents().assumingMemoryBound(to: UInt32.self)
                    XCTAssertEqual(gpu.externalColoredWaveCount, 64)
                    for color in 0..<64 { XCTAssertEqual(Int(counts[color]), bodies * worlds) }
                    XCTAssertEqual(Int(counts[64]), 8 * bodies * worlds)
                    // Every color holds at most eight units, so the whole
                    // wave sequence fits one batched tail launch.
                    XCTAssertEqual(gpu.externalColoredTailStart, 0)
                }
                return state
            }
            let serial = try run(.serial), colored = try run(.colored)
            for i in serial.qd.indices {
                XCTAssertEqual(colored.qd[i], serial.qd[i], accuracy: 1e-5)
                XCTAssertTrue(colored.qd[i].isFinite)
            }
            for body in 0..<(bodies * worlds) {
                XCTAssertEqual(colored.qd[body * 6 + 2], 0, accuracy: 1e-4)
            }
        }
    }

    func testFrozenAssemblyContactsMatchGeneralizedResponse() throws {
        let free = SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1,
                                         at: F3(0, 0, 0.2))
        let fixed = SteelArticulation(bodies: [
            SteelBody(mass: 2, inertia: F3(repeating: 0.1)),
            SteelBody(mass: 3, inertia: F3(repeating: 0.1))
        ], joints: [SteelJoint(type: .fixed, parent: -1, child: 0),
                    SteelJoint(type: .fixed, parent: 0, child: 1)])
        // Zero-width articulations can share a DOF offset with the next moving
        // articulation. Exercise both topology and contact endpoint orders.
        for fixedFirst in [false, true] {
            for fixedIsA in [false, true] {
                var model = SteelModel(articulations: fixedFirst ? [fixed, free] : [free, fixed], worlds: 3)
                model.groundEnabled = false
                let moving: Int32 = fixedFirst ? 2 : 0
                let anchored: Int32 = fixedFirst ? 1 : 2
                model.contactBodyOfShape = fixedIsA ? [anchored, moving] : [moving, anchored]
                var contacts = RigidContactStream(capacity: 12)
                for w in 0..<3 {
                    for (feature, xy) in [F3(-0.05, -0.05, 0), F3(0.05, -0.05, 0),
                                           F3(0.05, 0.05, 0), F3(-0.05, 0.05, 0)].enumerated() {
                        let movingPoint = xy + F3(0, 0, -0.1)
                        let fixedPoint = xy + F3(0, 0, 0.1)
                        contacts.append(RigidContactRecord(shapeA: 0, shapeB: 1,
                            worldIndex: Int32(w), feature: Int32(feature),
                            pointA: fixedIsA ? fixedPoint : movingPoint, thicknessA: 0,
                            pointB: fixedIsA ? movingPoint : fixedPoint, thicknessB: 0,
                            normal: F3(0, 0, fixedIsA ? 1 : -1), friction: 0.5),
                            material: RigidContactMaterial(restitution: 0))
                    }
                }
                var options = SteelOptions()
                options.iterations = 4
                options.velocityIterations = 1
                options.contactRegularization = 0
                let cpu = SteelCPUSolver(model: model, options: options)
                let gpu = try SteelMetalSolver(model: model, options: options, solveMode: .colored)
                XCTAssertTrue(gpu.coloredFreeRigidOnly)
                var expected = SteelState(model: model)
                for w in 0..<3 { expected.qd[w * 6] = Float(w + 1) * 0.1 }
                var actual = expected
                gpu.upload(actual)
                for step in 0..<10 {
                    try cpu.step(&expected, contacts: contacts, dt: 1.0 / 240)
                    try gpu.run(steps: 1, dt: 1.0 / 240, contacts: contacts)
                    gpu.download(into: &actual)
                    let label = "fixedFirst=\(fixedFirst) fixedIsA=\(fixedIsA) step=\(step)"
                    for (a, b) in zip(actual.q, expected.q) { XCTAssertEqual(a, b, accuracy: 2e-5, label) }
                    for (a, b) in zip(actual.qd, expected.qd) { XCTAssertEqual(a, b, accuracy: 2e-5, label) }
                    // Frozen response identity is independent of contact convergence.
                    let rows = gpu.bRowCount.contents().assumingMemoryBound(to: Int32.self)
                    let meta = gpu.bRowBlockMeta.contents().assumingMemoryBound(to: Int32.self)
                    let y = gpu.bRowY.contents().assumingMemoryBound(to: Float.self)
                    let predictor = gpu.bVHat.contents().assumingMemoryBound(to: Float.self)
                    for (velocityBuffer, impulseBuffer) in [(gpu.bVSnap, gpu.bPositionLambda),
                                                           (gpu.bVOut, gpu.bRowLambda)] {
                        let velocity = velocityBuffer.contents().assumingMemoryBound(to: Float.self)
                        let lambda = impulseBuffer.contents().assumingMemoryBound(to: Float.self)
                        var reconstructed = (0..<model.dofCount).map { Double(predictor[$0]) }
                        for w in 0..<3 {
                            for r in 0..<Int(rows[w]) {
                                let row = w * gpu.capacity.maxRowsPerWorld + r
                                for side in 0..<2 {
                                    let base = Int(meta[row * 8 + side * 2])
                                    let width = Int(meta[row * 8 + side * 2 + 1])
                                    for d in 0..<width {
                                        reconstructed[base + d] += Double(lambda[row])
                                            * Double(y[row * gpu.rowBlockDofs * 2 + side * gpu.rowBlockDofs + d])
                                    }
                                }
                            }
                        }
                        for d in 0..<model.dofCount {
                            XCTAssertEqual(Double(velocity[d]), reconstructed[d], accuracy: 2e-5, label)
                        }
                    }
                }
            }
        }
    }

    func testLongContactChainReusesColorsAcrossArticulations() throws {
        let count = 64
        let arts = (0..<count).map { i in
            SteelArticulation(bodies: [
                SteelBody(mass: 1, inertia: F3(repeating: 0.1),
                         shape: .sphere(radius: 0.5), friction: 0),
                SteelBody(mass: 0.1, inertia: F3(repeating: 0.01))
            ], joints: [
                SteelJoint(type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(Float(i), 0, 1),
                                            rotation: Quat(real: 1, imag: .zero))),
                SteelJoint(type: .fixed, parent: 0, child: 1)
            ])
        }
        var model = SteelModel(articulations: arts, worlds: 3, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = (0..<count).map { Int32($0 * 2) }
        var contacts = RigidContactStream(capacity: 3 * (count - 1))
        for world in 0..<3 {
            for i in 0..<(count - 1) {
                contacts.append(RigidContactRecord(shapeA: Int32(i), shapeB: Int32(i + 1),
                    worldIndex: Int32(world), pointA: F3(0.5, 0, 0), thicknessA: 0,
                    pointB: F3(-0.5, 0, 0), thicknessB: 0,
                    normal: F3(1, 0, 0), friction: 0),
                    material: RigidContactMaterial(restitution: 0))
            }
        }
        var options = SteelOptions()
        options.iterations = 4
        options.velocityIterations = 1
        options.angularDamping = 0
        options.contactRegularization = 0
        let capacity = SteelCapacity(maxRowsPerWorld: 256, maxContactPairsPerWorld: 128)
        for external in [false, true] {
            let gpu = try SteelMetalSolver(model: model, options: options,
                capacity: capacity, solveMode: .colored)
            var state = SteelState(model: model)
            for world in 0..<3 { state.qd[world * count * 6] = Float(world + 1) }
            gpu.upload(state)
            if external { try gpu.run(steps: 1, dt: 0.001, contacts: contacts) }
            else { try gpu.run(steps: 1, dt: 0.001) }
            gpu.download(into: &state)
            let histogram = gpu.bColorCounts.contents().assumingMemoryBound(to: UInt32.self)
            XCTAssertEqual(histogram[SteelMetalSolver.maxColoredWaves], 0,
                "a degree-two contact graph must not serialize its long tail")
            XCTAssertEqual((0..<SteelMetalSolver.maxColoredWaves).filter { histogram[$0] > 0 }.count, 2)
            for world in 0..<3 {
                let velocities = (0..<count).map { state.qd[(world * count + $0) * 6] }
                XCTAssertEqual(velocities.reduce(0, +), Float(world + 1), accuracy: 1e-5)
                XCTAssertLessThanOrEqual(velocities.reduce(0) { $0 + $1 * $1 },
                                        Float((world + 1) * (world + 1)) * 1.00001)
            }
        }
    }

    // Distinct feet on one welded assembly share a generalized response.
    // A simultaneous endpoint update can apply the stopping impulse once per
    // foot and create energy. Box witnesses also exercise device color overflow
    // while the assembly remains within the supported articulation joint budget.
    func testWeldedContactEndpointsShareAnExactResponse() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        for count in [2, 24] {
            let bodies = (0..<count).map { _ in
                SteelBody(mass: 1, inertia: F3(repeating: 0.01),
                         shape: .box(F3(repeating: 0.1)), friction: 0)
            }
            var joints: [SteelJoint] = []
            for i in 0..<count {
                let position = i == 0 ? F3(0, 0, 0.1) : F3(Float(i) * 0.3, 0, 0)
                let anchor = Transform(position: position,
                    rotation: Quat(real: 1, imag: .zero))
                joints.append(SteelJoint(type: i == 0 ? .free : .fixed,
                    parent: i == 0 ? -1 : 0, child: Int32(i),
                    parentAnchor: anchor, armature: 0))
            }
            for worlds in [1, 3] {
                for external in [false, true] {
                    var model = SteelModel(articulations: [
                        SteelArticulation(bodies: bodies, joints: joints)
                    ], worlds: worlds, gravity: .zero)
                    model.groundEnabled = !external
                    model.contactBodyOfShape = (0..<count).map(Int32.init) + [-1]
                    var stream = RigidContactStream(capacity: count * worlds)
                    for world in 0..<worlds {
                        for i in 0..<count {
                            stream.append(RigidContactRecord(
                                shapeA: Int32(i), shapeB: Int32(count), worldIndex: Int32(world),
                                pointA: F3(0, 0, -0.1), thicknessA: 0,
                                pointB: F3(Float(i) * 0.3, 0, 0), thicknessB: 0,
                                normal: F3(0, 0, -1), friction: 0),
                                material: RigidContactMaterial(restitution: 0))
                        }
                    }
                    var options = SteelOptions()
                    options.iterations = 4
                    options.velocityIterations = 1
                    options.contactRegularization = 0
                    options.angularDamping = 0
                    options.patchWrenchContacts = false
                    var initial = SteelState(model: model)
                    for world in 0..<worlds { initial.qd[world * 6 + 2] = -Float(world + 1) }
                    let capacity = SteelCapacity(maxRowsPerWorld: max(128, count * 12),
                        maxContactPairsPerWorld: max(32, count))
                    let audit = SteelIntegrationAuditTests()
                    let cpu = SteelCPUSolver(model: model)
                    let initialEnergy = audit.measure(cpu, initial).energy
                    func run(_ mode: SteelGPUSolveMode) throws -> SteelState {
                        let solver = try SteelMetalSolver(model: model,
                            options: options, capacity: capacity, solveMode: mode)
                        solver.upload(initial)
                        var state = initial
                        for step in 0..<3 {
                            if external {
                                try solver.run(steps: 1, dt: 0.001, contacts: stream)
                            } else {
                                try solver.run(steps: 1, dt: 0.001)
                            }
                            solver.download(into: &state)
                            if mode == .colored {
                                let energy = audit.measure(cpu, state).energy
                                XCTAssertLessThanOrEqual(energy, initialEnergy * 1.001,
                                    "feet=\(count) worlds=\(worlds) external=\(external) step=\(step): energy \(energy)")
                                if step == 0 {
                                    print("welded first step feet=\(count) worlds=\(worlds) external=\(external): energy \(initialEnergy) -> \(energy)")
                                }
                                let offsets = solver.bColorOffsets.contents()
                                    .assumingMemoryBound(to: UInt32.self)
                                for c in 0..<SteelMetalSolver.maxColoredWaves {
                                    XCTAssertLessThanOrEqual(offsets[c+1] - offsets[c], UInt32(worlds),
                                        "one articulation cannot share color \(c)")
                                }
                                if !external && count * 4 > SteelMetalSolver.maxColoredWaves && step == 0 {
                                    let overflow = SteelMetalSolver.maxColoredWaves
                                    XCTAssertGreaterThan(offsets[overflow + 1] - offsets[overflow], 0)
                                }
                            }
                        }
                        return state
                    }
                    let serial = try run(.serial), colored = try run(.colored)
                    let finalEnergy = audit.measure(cpu, colored).energy
                    print("welded feet=\(count) worlds=\(worlds) external=\(external): energy \(initialEnergy) -> \(finalEnergy)")
                    XCTAssertLessThanOrEqual(finalEnergy, initialEnergy * 1.001,
                        "feet=\(count) external=\(external), energy \(initialEnergy) -> \(finalEnergy)")
                    for i in serial.qd.indices {
                        XCTAssertEqual(colored.qd[i], serial.qd[i], accuracy: 2e-5,
                            "feet=\(count) worlds=\(worlds) external=\(external) qd[\(i)]")
                    }
                }
            }
        }
    }
}

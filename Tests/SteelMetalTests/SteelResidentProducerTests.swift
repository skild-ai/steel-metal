import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal
import SteelCollision

/// The resident loop with SteelCollision's Metal producer: per-world state
/// operations that carry the contact identity history (branch, snapshot,
/// restore replay bitwise), per-world contact failure isolation and the
/// speculative time step.
final class SteelResidentProducerTests: XCTestCase {
    private static let dt: Float = 1.0 / 240.0

    /// A contact-rich world: boxes, spheres, a hull and a torus falling onto
    /// a static ground slab and onto each other.
    private static func pile(spheres: Int = 2, raised: Float = 0) -> PhysicsScene {
        var scene = PhysicsScene(name: "resident-producer-pile")
        _ = scene.addBody(size: F3(6, 6, 0.2), density: 0, friction: 0.6, position: F3(0, 0, -0.1))
        for i in 0..<4 {
            let x = Float(i % 2) * 0.25 - 0.12, y = Float(i / 2) * 0.25 - 0.12
            _ = scene.addBody(
                size: F3(0.2, 0.2, 0.2), density: 200, friction: 0.6,
                position: F3(x, y, 0.11 + raised + Float(i) * 0.21),
                rotation: Quat(angle: 0.2 * Float(i), axis: simd_normalize(F3(1, 1, 0))))
        }
        for i in 0..<spheres {
            _ = scene.addSphere(
                diameter: 0.16, density: 300, friction: 0.5,
                position: F3(0.5, Float(i) * 0.2 - 0.1, 0.1 + raised + Float(i) * 0.3))
        }
        let hull = scene.addBody(
            size: F3(0.2, 0.2, 0.2), density: 200, friction: 0.6,
            position: F3(-0.5, 0, 0.3 + raised), collisionEnabled: false)
        let tetra: [F3] = [
            F3(0.12, 0, -0.08), F3(-0.08, 0.1, -0.08), F3(-0.08, -0.1, -0.08), F3(0, 0, 0.12),
            F3(0.05, 0.05, 0.05),
        ]
        _ = scene.addConvexCollider(body: hull, vertices: tetra)
        let torus = scene.addTorus(
            major: 0.15, minor: 0.04, density: 300, friction: 0.5,
            position: F3(0, 0.55, 0.3 + raised))
        // A torus has no support map: hull-torus pairs must be filtered.
        scene.addCollisionExclusion(bodyA: hull, bodyB: torus)
        return scene
    }

    /// The scene replicated in place into `worlds` worlds (statics too), with
    /// the producer's (shape, world) identities and the Steel body targets.
    private struct Setup {
        let compiled: SteelCompiledScene
        let scene: PhysicsScene
        let identities: [RigidContactShapeIdentity]
        let bodyTargets: [Int]

        init(_ authored: PhysicsScene, worlds: Int) throws {
            compiled = try SteelSceneCompiler.compile(from: authored, worlds: worlds)
            let local = compiled.bodyMap.sceneBodyOfSteelBody
            let (replicated, replicas) = authored.replicated(count: worlds, spacing: .zero)
            scene = replicated
            bodyTargets = replicas.flatMap { replica in local.map { replica.body($0) } }
            identities = replicas.flatMap { replica in
                authored.colliders.indices.map {
                    RigidContactShapeIdentity(shape: Int32($0), world: Int32(replica.index))
                }
            }
        }

        func producer(worldPairCapacity: Int? = nil) throws -> RigidContactGPUProducer {
            let producer = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: 32)
            try producer.configureRigidContactExport(
                shapes: identities,
                worldOrigins: Array(repeating: .zero, count: compiled.model.worldCount))
            producer.worldPairCapacity = worldPairCapacity
            return producer
        }

        func resident(
            capacity: SteelCapacity? = nil, policy: SteelResidentFailurePolicy = .strict,
            worldPairCapacity: Int? = nil
        ) throws
            -> (SteelResidentSolver, RigidContactGPUProducer)
        {
            let producer = try producer(worldPairCapacity: worldPairCapacity)
            let capacity =
                capacity
                ?? SteelCapacity(
                    maxRowsPerWorld: max(compiled.recommendedRowsPerWorld, 256),
                    maxContactPairsPerWorld: 64)
            let resident = try SteelResidentSolver(
                model: compiled.model, initialState: compiled.initialState,
                producer: producer, bodyTargets: bodyTargets,
                worldOrigins: Array(repeating: .zero, count: compiled.model.worldCount),
                capacity: capacity, failurePolicy: policy)
            return (resident, producer)
        }
    }

    private func state(_ resident: SteelResidentSolver, _ compiled: SteelCompiledScene) throws -> SteelState {
        var state = compiled.initialState
        try resident.download(into: &state)
        return state
    }

    private func world(_ values: [Float], _ w: Int, _ width: Int) -> [Float] {
        Array(values[w * width..<(w + 1) * width])
    }

    func testFixedBaseArticulationSleepsAndWakesOnDistalTorque() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let chain = SteelArticulation(bodies: [body, body], joints: [
            SteelJoint(type: .revolute, parent: -1, child: 0),
            SteelJoint(type: .revolute, parent: 0, child: 1),
        ])
        var model = SteelModel(articulations: [chain], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = false
        var options = SteelOptions()
        options.sleepEnabled = true
        options.sleepSteps = 3
        let gpu = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        gpu.upload(state)
        try gpu.run(steps: 3, dt: Self.dt)
        XCTAssertEqual(gpu.sleepingArticulationCount, 1)
        state.appliedTau[1] = 10
        gpu.uploadControls(state)
        try gpu.run(steps: 1, dt: Self.dt)
        gpu.download(into: &state)
        XCTAssertEqual(gpu.sleepingArticulationCount, 0)
        XCTAssertGreaterThan(state.qd[1], 0)
    }

    func testSleepingStackWakesAsAnIslandAndResetsPerWorld() throws {
        var scene = PhysicsScene(name: "sleeping stack")
        _ = scene.addBody(size: F3(4, 4, 0.2), density: 0, friction: 0.5, position: F3(0, 0, -0.1))
        for z: Float in [0.1, 0.3] {
            _ = scene.addBody(size: F3(repeating: 0.2), density: 100, friction: 0.5, position: F3(0, 0, z))
        }
        let setup = try Setup(scene, worlds: 2)
        let producer = try setup.producer()
        var options = SteelOptions()
        options.sleepEnabled = true
        options.sleepSteps = 20
        let resident = try SteelResidentSolver(
            model: setup.compiled.model, initialState: setup.compiled.initialState, producer: producer,
            bodyTargets: setup.bodyTargets, worldOrigins: [.zero, .zero], options: options,
            capacity: SteelCapacity(maxRowsPerWorld: 128, maxContactPairsPerWorld: 16))
        try resident.run(steps: 180, dt: Self.dt)
        XCTAssertEqual(resident.sleepingArticulationCount, 4)
        let asleep = try resident.snapshot()

        var controls = setup.compiled.initialState
        controls.appliedTau[0] = 100
        try resident.uploadControls(controls)
        try resident.run(steps: 1, dt: Self.dt)
        XCTAssertEqual(resident.sleepingArticulationCount, 2)
        XCTAssertGreaterThan(abs(try state(resident, setup.compiled).qd[0]), 0)
        try resident.restore(asleep)
        XCTAssertEqual(resident.sleepingArticulationCount, 4)
        try resident.reset(worlds: [1])
        XCTAssertEqual(resident.sleepingArticulationCount, 2)
    }

    func testSnapshotRestoreReplaysBitwiseWithProducer() throws {
        let setup = try Setup(Self.pile(), worlds: 3)
        let (resident, _) = try setup.resident()
        try resident.run(steps: 40, dt: Self.dt)
        let snapshot = try resident.snapshot()
        try resident.run(steps: 60, dt: Self.dt)
        let expected = try state(resident, setup.compiled)
        XCTAssertGreaterThan(resident.lastRunContactPairDemand.max() ?? 0, 4, "the pile must be in contact")
        try resident.restore(snapshot)
        try resident.run(steps: 60, dt: Self.dt)
        let replayed = try state(resident, setup.compiled)
        XCTAssertEqual(replayed.q, expected.q)
        XCTAssertEqual(replayed.qd, expected.qd)
    }

    func testBranchCopiesContactHistoryBitwiseWithProducer() throws {
        let setup = try Setup(Self.pile(), worlds: 3)
        let (resident, _) = try setup.resident()
        // Detection every 10 substeps from each run's start: every run below
        // is a multiple of 10, so the split runs detect at the same absolute
        // substeps as the uninterrupted reference.
        resident.contactCadence = .perRun(maxSubsteps: 10)
        let model = setup.compiled.model
        let nq = model.coordCount / 3, nd = model.dofCount / 3
        // World 2 diverges: its own state and history.
        try resident.run(steps: 20, dt: Self.dt)
        var raised = try state(resident, setup.compiled)
        let row = world(raised.q, 0, nq)
        try resident.writeState(
            worlds: [2], coordinates: .host(row), velocities: .host(world(raised.qd, 1, nd).map { $0 * 0.5 }))
        try resident.run(steps: 30, dt: Self.dt)
        raised = try state(resident, setup.compiled)
        XCTAssertNotEqual(world(raised.q, 2, nq), world(raised.q, 0, nq))
        // A snapshot of world 0 restored into world 1, and a branch 0 -> 2:
        // all three step bitwise alike from here.
        let one = try resident.snapshot(worlds: [0])
        try resident.restore(one, worlds: [1])
        try resident.branch(from: 0, to: [2])
        try resident.run(steps: 80, dt: Self.dt)
        let after = try state(resident, setup.compiled)
        for w in 1..<3 {
            XCTAssertEqual(world(after.q, w, nq), world(after.q, 0, nq), "world \(w)")
            XCTAssertEqual(world(after.qd, w, nd), world(after.qd, 0, nd), "world \(w)")
        }
        // And equal to an uninterrupted single run of world 0's history.
        let (reference, _) = try setup.resident()
        reference.contactCadence = .perRun(maxSubsteps: 10)
        try reference.run(steps: 130, dt: Self.dt)
        let uninterrupted = try state(reference, setup.compiled)
        XCTAssertEqual(world(after.q, 0, nq), world(uninterrupted.q, 0, nq))
    }

    func testRunSetsProducerTimeStepToSubstep() throws {
        let setup = try Setup(Self.pile(spheres: 1), worlds: 1)
        let (resident, producer) = try setup.resident()
        XCTAssertEqual(producer.timeStep, setup.scene.settings.dt)
        // Detection before every substep anticipates one substep.
        resident.contactCadence = .everySubstep
        try resident.run(steps: 2, dt: 1.0 / 480.0)
        XCTAssertEqual(producer.timeStep, 1.0 / 480.0)
        // The default detects once per run and anticipates the whole run.
        resident.contactCadence = .perRun()
        try resident.run(steps: 2, dt: 1.0 / 480.0)
        XCTAssertEqual(producer.timeStep, 2.0 / 480.0)
    }

    /// World 1 starts with its bodies settled on the ground (one pair each);
    /// worlds 0 and 2 have two of them resting on the ground, apart, and the
    /// others 5 m up (fewer pairs for the length of the test).
    private func splitStart(_ setup: Setup) throws -> SteelState {
        let (settler, _) = try setup.resident()
        try settler.run(steps: 90, dt: Self.dt)
        var state = try self.state(settler, setup.compiled)
        let model = setup.compiled.model
        let nq = model.coordCount / model.worldCount, nd = model.dofCount / model.worldCount
        for w in 0..<model.worldCount {
            for i in 0..<nd { state.qd[w * nd + i] = 0 }
            guard w != 1 else { continue }
            var k = 0
            for j in 0..<(model.jointCount / model.worldCount) where model.jointType[j] == SteelJointType.free.rawValue
            {
                let start = w * nq + Int(model.jointQStart[j])
                state.q[start] = Float(k % 4) * 0.6 - 0.9
                state.q[start + 1] = Float(k / 4) * 0.6 - 0.6
                // Two bodies keep their settled height (resting on the
                // ground, as in world 1); the rest are far above it.
                if k >= 2 {
                    state.q[start + 2] = 5
                } else {
                    state.q[start + 2] = state.q[nq + Int(model.jointQStart[j]) + 2]
                }
                k += 1
            }
        }
        return state
    }

    func testContactPairCapacityFailsOnlyTheOverflowingWorld() throws {
        let setup = try Setup(Self.pile(), worlds: 3)
        let model = setup.compiled.model
        let nq = model.coordCount / 3, nd = model.dofCount / 3
        let initial = try splitStart(setup)
        let start = initial.q
        let rows = max(setup.compiled.recommendedRowsPerWorld, 256)
        let (ample, _) = try setup.resident(capacity: SteelCapacity(maxRowsPerWorld: rows, maxContactPairsPerWorld: 64))
        try ample.upload(initial)
        var spreadDemand = 0, pileDemand = 0
        for _ in 0..<4 {
            try ample.run(steps: 30, dt: Self.dt)
            spreadDemand = max(spreadDemand, ample.lastRunContactPairDemand[0], ample.lastRunContactPairDemand[2])
            pileDemand = max(pileDemand, ample.lastRunContactPairDemand[1])
        }
        XCTAssertGreaterThan(spreadDemand, 0, "two bodies of worlds 0 and 2 are in contact")
        XCTAssertGreaterThan(pileDemand, spreadDemand, "the pile needs more pairs than the spread bodies")
        let tight = SteelCapacity(maxRowsPerWorld: rows, maxContactPairsPerWorld: spreadDemand)

        // Strict: the run throws naming world 1 only.
        let (strict, _) = try setup.resident(capacity: tight)
        try strict.upload(initial)
        XCTAssertThrowsError(try strict.run(steps: 4, dt: Self.dt)) { error in
            guard case SteelResidentError.contactsIncomplete(let failures) = error else {
                return XCTFail("unexpected \(error)")
            }
            XCTAssertEqual(failures.map(\.world), [1])
            XCTAssertTrue(failures.first?.contactPairCapacityExceeded ?? false)
            XCTAssertGreaterThan(failures.first?.contactPairsDemanded ?? 0, spreadDemand)
        }
        XCTAssertEqual(strict.failedWorlds, [1])
        XCTAssertThrowsError(try strict.run(steps: 1, dt: Self.dt))
        try strict.reset(worlds: [1])
        XCTAssertEqual(strict.failedWorlds, [])

        // Isolate: worlds 0 and 2 are bitwise what an ample capacity gives.
        let (isolated, _) = try setup.resident(capacity: tight, policy: .isolate)
        try isolated.upload(initial)
        for _ in 0..<4 { try isolated.run(steps: 30, dt: Self.dt) }
        XCTAssertEqual(isolated.failedWorlds, [1])
        let a = try state(isolated, setup.compiled), b = try state(ample, setup.compiled)
        for w in [0, 2] {
            XCTAssertEqual(world(a.q, w, nq), world(b.q, w, nq), "world \(w)")
            XCTAssertEqual(world(a.qd, w, nd), world(b.qd, w, nd), "world \(w)")
        }
        XCTAssertNotEqual(world(a.q, 1, nq), world(b.q, 1, nq))

        // Auto-reset: world 1 is back at its reset state after the run.
        let (autoReset, _) = try setup.resident(capacity: tight, policy: .autoReset)
        try autoReset.upload(initial)
        try autoReset.run(steps: 2, dt: Self.dt)
        XCTAssertEqual(autoReset.lastRunFailures.map(\.world), [1])
        XCTAssertEqual(autoReset.failedWorlds, [])
        let reset = try state(autoReset, setup.compiled)
        XCTAssertEqual(world(reset.q, 1, nq), world(start, 1, nq))
    }

    func testProducerCapacityWithConstraintStatusKeepsOtherWorldsAndSnapshot() throws {
        let setup = try Setup(Self.pile(), worlds: 3)
        let initial = try splitStart(setup)
        let capacity = SteelCapacity(
            maxRowsPerWorld: 256, maxContactPairsPerWorld: 64,
            constraintFamilies: .init(articulation: 64, freeBody: 512, warnConstraintOverflow: false))
        let (resident, _) = try setup.resident(capacity: capacity, worldPairCapacity: 3)
        try resident.upload(initial)
        try resident.run(steps: 5, dt: Self.dt)
        XCTAssertEqual(try resident.constraintOverflow(), [0, 8, 0, 0])
        XCTAssertTrue(resident.failedWorlds.isEmpty)
        try resident.snapshotConstraintStatus()
        try resident.reset(worlds: [1])
        XCTAssertEqual(try resident.constraintOverflow(snapshot: true), [0, 8, 0, 0])
        XCTAssertEqual(try resident.constraintOverflow(), [0, 0, 0, 0])
    }

    func testProducerWorldPairCapacityIsIsolatedPerWorld() throws {
        let setup = try Setup(Self.pile(), worlds: 3)
        let model = setup.compiled.model
        let nq = model.coordCount / 3
        let initial = try splitStart(setup)
        let (isolated, producer) = try setup.resident(policy: .isolate, worldPairCapacity: 3)
        XCTAssertTrue(producer.isolatesWorldFailures)
        let (ample, _) = try setup.resident()
        for solver in [isolated, ample] { try solver.upload(initial) }
        try isolated.run(steps: 5, dt: Self.dt)
        try ample.run(steps: 5, dt: Self.dt)
        XCTAssertEqual(isolated.lastRunFailures.map(\.world), [1])
        XCTAssertTrue(isolated.lastRunFailures[0].producerFailure)
        XCTAssertFalse(isolated.lastRunFailures[0].contactPairCapacityExceeded)
        let a = try state(isolated, setup.compiled), b = try state(ample, setup.compiled)
        for w in [0, 2] { XCTAssertEqual(world(a.q, w, nq), world(b.q, w, nq), "world \(w)") }
    }

    /// Pipelined runs with a producer accumulate contact failures into the
    /// synchronization.
    func testPipelinedRunsReportContactFailuresAtSynchronize() throws {
        let setup = try Setup(Self.pile(), worlds: 3)
        let initial = try splitStart(setup)
        let rows = max(setup.compiled.recommendedRowsPerWorld, 256)
        let (resident, _) = try setup.resident(
            capacity: SteelCapacity(maxRowsPerWorld: rows, maxContactPairsPerWorld: 4),
            policy: .isolate)
        try resident.upload(initial)
        try resident.run(steps: 2, dt: Self.dt, waitUntilCompleted: false)
        try resident.run(steps: 2, dt: Self.dt, waitUntilCompleted: false)
        try resident.synchronize()
        XCTAssertEqual(resident.failedWorlds, [1])
    }
}

extension SteelResidentProducerTests {
    func testManualStreamPatchSupportUsesAvailablePrimitives() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1), com: F3(7, 0, 0), shape: .sphere(radius: 0.17), friction: 0.42)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [.init(type: .free, parent: -1, child: 0)])],
                               worlds: 1, gravity: .zero)
        model.contactBodyOfShape = [0, -1, -1]
        model.groundContactShape = 1
        model.contactShapeOfStatic = [2]
        model.staticShapes = [.box(F3(0.1, 0.2, 0.2))]
        model.staticPoses = [Transform(position: F3(5, 0, 0), rotation: .init(real: 1, imag: .zero))]
        model.staticFriction = [0.31]
        model.staticRestitution = [0]
        let solver = try SteelMetalSolver(model: model, options: .newtonSteel, contactStorage: .externalOnly)
        try solver.prepareExternalPatchLeafSupport()
        let p = try XCTUnwrap(solver.externalPatchLeafSupport).contents().assumingMemoryBound(to: SIMD4<Float>.self)
        XCTAssertEqual(p[0], SIMD4(0, 0, 0, 0.17))
        XCTAssertEqual(p[1].x, 0.42)
        XCTAssertEqual(p[1].y, 0.17)
        XCTAssertEqual(p[2].w, 1e6)
        XCTAssertEqual(p[4].x, 5)
        XCTAssertEqual(p[4].w, 0.3, accuracy: 1e-6)
        XCTAssertEqual(p[5].x, 0.31)
    }

    func testExternalPatchSupportFollowsPerWorldShapeEdits() throws {
        var scene = PhysicsScene(name: "compound patch support")
        let staticBody = scene.addBody(size: F3(2, 2, 0.1), density: 0, friction: 0.5, position: F3(0, 0, -0.05))
        let dynamic = scene.addBody(size: F3(repeating: 0.1), density: 100, friction: 0.8, position: F3(0, 0, 1), collisionEnabled: false)
        let sphere = scene.addCollider(body: dynamic, size: F3(repeating: 0.4), friction: 0.9, dynamicFriction: 0.3,
                                       localPosition: F3(1, 0, 0), shape: .sphere, convexAssetID: nil)
        let box = scene.addCollider(body: dynamic, size: F3(0.2, 0.4, 0.4), friction: 0.4,
                                    localPosition: F3(0, 0.1, 0), convexAssetID: nil)
        let hull = scene.addConvexCollider(body: dynamic, vertices: [F3(8, 0, 0), F3(8.2, 0, 0), F3(8, 0.4, 0), F3(8, 0, 0.4)],
                                           localPosition: F3(0.25, 0, 0))
        let setup = try Setup(scene, worlds: 2)
        var model = setup.compiled.model
        model.contactShapeSources = model.contactBodyOfShape.indices.map { 24 + $0 }
        func resident(beta: Float) throws -> SteelResidentSolver {
            var options = SteelOptions()
            options.frictionModel = .newtonFixedNormal
            options.frictionAnchorBeta = beta
            return try SteelResidentSolver(model: model, initialState: setup.compiled.initialState,
                producer: setup.producer(), bodyTargets: setup.bodyTargets, worldOrigins: [.zero, .zero], options: options)
        }
        let point = try resident(beta: 0)
        try point.run(steps: 1, dt: Self.dt)
        XCTAssertNil(point.solver.externalPatchLeafSupport)
        XCTAssertNil(point.solver.externalPatchBodyRadius)
        XCTAssertNil(point.solver.compoundPatches)

        let patch = try resident(beta: 0.2)
        try patch.updateShapeMaterial(body: 0, slot: 1, world: 1, friction: 0.7)
        try patch.run(steps: 1, dt: Self.dt)
        let buffer = try XCTUnwrap(patch.solver.externalPatchLeafSupport)
        let records = buffer.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        func at(_ w: Int, _ s: Int, _ field: Int) -> SIMD4<Float> {
            records[2 * (w * patch.solver.externalPatchLeafStride + s) + field]
        }
        XCTAssertEqual(at(0, staticBody, 0).z, -0.05)
        XCTAssertEqual(at(0, staticBody, 1).w, 0)
        XCTAssertEqual(at(0, hull, 0).x, 0.25, accuracy: 1e-6)
        XCTAssertEqual(at(0, hull, 0).w, 0.3, accuracy: 1e-6)
        XCTAssertEqual(at(0, sphere, 0), SIMD4(1, 0, 0, 0.2))
        XCTAssertEqual(at(0, sphere, 1).x, 0.3)
        XCTAssertEqual(at(0, box, 1).x, 0.4)
        XCTAssertEqual(at(1, box, 1).x, 0.7)
        XCTAssertEqual(Int(at(0, sphere, 1).z.bitPattern), 24 + sphere)
        XCTAssertEqual(at(0, box, 1).w, 1)
        XCTAssertEqual(at(0, box, 1).y, 1.2, accuracy: 1e-6)

        try patch.updateShapeGeometry(body: 0, slot: 0, pose: .identity, sourceBody: 0, sourceSlot: 1, world: 1)
        XCTAssertEqual(at(1, sphere, 0).x, 0)
        XCTAssertEqual(at(1, sphere, 0).w, 0.3, accuracy: 1e-6)
        XCTAssertEqual(at(1, sphere, 1).x, 0.3)
        XCTAssertEqual(at(1, box, 1).y, 0.55, accuracy: 1e-6)
        XCTAssertEqual(at(0, sphere, 0), SIMD4(1, 0, 0, 0.2))
        XCTAssertEqual(at(0, box, 1).y, 1.2, accuracy: 1e-6)
        try patch.updateShapeMaterial(body: 0, slot: 1, world: 1, friction: 0.5)
        XCTAssertEqual(at(1, box, 1).x, 0.5)
        XCTAssertEqual(at(0, box, 1).x, 0.4)
    }
}

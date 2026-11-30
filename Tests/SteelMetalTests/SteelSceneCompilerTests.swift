import XCTest
import simd
import SteelCore
import SteelDemos
@testable import SteelMetal
import SteelCollision

/// One backend-agnostic `PhysicsScene`, compiled and stepped on Steel —
/// the engine-level half of scene/backend switching.
final class SteelSceneCompilerTests: XCTestCase {
    func testMetalModelLimitIsTypedForCPUFallback() {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        // The serial kernel binds closure scratch even without active
        // closures; both model forms share the remaining velocity budget.
        let limit =
            (device.maxThreadgroupMemoryLength
                - 48 * MemoryLayout<Float>.stride)
            / MemoryLayout<Float>.stride
        let free = SteelSystemTests.freeBox(
            half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 1))
        let model = SteelModel(
            articulations: Array(repeating: free, count: limit / 6 + 1),
            worlds: 1)
        XCTAssertThrowsError(
            try SteelMetalSolver(
                model: model, device: device)
        ) { error in
            XCTAssertEqual(
                error as? SteelMetalModelError,
                .worldDofs(count: model.dofCount, limit: limit))
        }

        let closureModel = SteelModel(
            articulations: Array(
                repeating: free,
                count: limit / 6 + 1),
            worlds: 1,
            closures: [
                SteelLoopClosure(
                    bodyA: -1, bodyB: 0, rA: F3(0, 0, 1), rB: .zero,
                    lockRotation: false)
            ])
        XCTAssertThrowsError(
            try SteelMetalSolver(
                model: closureModel, device: device)
        ) { error in
            XCTAssertEqual(
                error as? SteelMetalModelError,
                .worldDofs(
                    count: closureModel.dofCount,
                    limit: limit))
        }
    }

    func testRigidContactRecordHasMetalStableLayout() {
        XCTAssertEqual(MemoryLayout<RigidContactRecord>.size, 64)
        XCTAssertEqual(MemoryLayout<RigidContactRecord>.stride, 64)
        XCTAssertEqual(MemoryLayout<RigidContactMaterial>.stride, 8)
        XCTAssertEqual(
            RigidContactMaterial(restitution: 0),
            RigidContactMaterial(restitution: 0))
    }

    func testAuthoredAngularDampingCoversJointDOFsOnCPUAndMetal() throws {
        var scene = PhysicsScene(name: "joint-angular-damping")
        scene.settings.rigidAngularDamping = 2
        let body = scene.addBody(
            size: F3(repeating: 0.2), density: 1, friction: 0,
            position: F3(0, 0, 1), collisionEnabled: false)
        scene.addJoint(
            SceneJoint(
                bodyA: -1, bodyB: body, rA: F3(0, 0, 1), rB: .zero))
        let compiled = try SteelSceneCompiler.compile(
            from: scene, gravity: .zero, budget: .metal)
        XCTAssertEqual(compiled.model.authoredAngularDamping, 2)

        var options = SteelOptions()
        options.iterations = 0
        options.velocityIterations = 0
        options.angularDamping = 0
        let dt: Float = 0.01
        let expected = 4 * exp(-2 * dt)

        let cpu = SteelCPUSolver(model: compiled.model, options: options)
        var cpuState = compiled.initialState
        cpuState.qd[0] = 4
        cpu.step(&cpuState, dt: dt)
        XCTAssertEqual(cpuState.qd[0], expected, accuracy: 2e-5)

        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let metal = try SteelMetalSolver(
            model: compiled.model, options: options)
        var metalState = compiled.initialState
        metalState.qd[0] = 4
        metal.upload(metalState)
        try metal.run(steps: 1, dt: dt)
        metal.download(into: &metalState)
        XCTAssertEqual(metalState.qd[0], expected, accuracy: 2e-5)
        XCTAssertEqual(metalState.qd[0], cpuState.qd[0], accuracy: 1e-6)
    }

    func testAuthoredLinearDampingCoversFreeTranslationOnCPUAndMetal() throws {
        var scene = PhysicsScene(name: "free-linear-damping")
        scene.settings.rigidLinearDamping = 3
        _ = scene.addBody(
            size: F3(repeating: 0.2), density: 1, friction: 0,
            position: F3(0, 0, 1), collisionEnabled: false)
        let compiled = try SteelSceneCompiler.compile(
            from: scene, gravity: .zero, budget: .metal)
        XCTAssertEqual(compiled.model.authoredLinearDamping, 3)

        var options = SteelOptions()
        options.iterations = 0
        options.velocityIterations = 0
        options.angularDamping = 0
        let dt: Float = 0.01
        let expected = 4 * exp(-3 * dt)

        let cpu = SteelCPUSolver(model: compiled.model, options: options)
        var cpuState = compiled.initialState
        cpuState.qd[0] = 4
        cpu.step(&cpuState, dt: dt)
        XCTAssertEqual(cpuState.qd[0], expected, accuracy: 2e-5)

        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let metal = try SteelMetalSolver(
            model: compiled.model, options: options)
        var metalState = compiled.initialState
        metalState.qd[0] = 4
        metal.upload(metalState)
        try metal.run(steps: 1, dt: dt)
        metal.download(into: &metalState)
        XCTAssertEqual(metalState.qd[0], expected, accuracy: 2e-5)
        XCTAssertEqual(metalState.qd[0], cpuState.qd[0], accuracy: 1e-6)
    }

    func testSceneHelpersPreserveAuthoredRestitution() {
        var scene = PhysicsScene(name: "restitution-authoring")
        let body = scene.addSphere(
            diameter: 0.4, density: 1, friction: 0.5,
            position: F3(0, 0, 1), restitution: 0.8)
        XCTAssertEqual(scene.bodies[body].restitution, 0.8)
        XCTAssertEqual(scene.colliders[0].restitution, 0.8)
        XCTAssertTrue(scene.requiredFeatures.contains(.restitution))
    }

    func testTorsionalFrictionIsNotSilentlyDropped() {
        var scene = PhysicsScene(name: "torsional-friction-support")
        let body = scene.addSphere(
            diameter: 0.4, density: 1, friction: 0.5,
            torsionalFriction: 0.1, position: F3(0, 0, 1))
        XCTAssertEqual(scene.bodies[body].torsionalFriction, 0.1)
        XCTAssertEqual(scene.colliders[0].torsionalFriction, 0.1)
        XCTAssertTrue(scene.requiredFeatures.contains(.torsionalFriction))
        XCTAssertFalse(SteelSceneCompiler.supports(scene))
    }

    func testPersistentFeatureSlotsSurviveReorderAndResetOnReplacement() {
        var cache = SteelContactFeatureSlots()
        func assign(
            _ values: [Int32]
        )
            -> (slots: [Int32], reset: UInt8)
        {
            var packed = SIMD8<Int32>(repeating: 0)
            for i in values.indices { packed[i] = values[i] }
            let result = cache.assign(packed, count: values.count)
            return (
                Array((0..<values.count).map { result.slots[$0] }),
                result.reset
            )
        }
        let first = assign([40, 20, 30])
        XCTAssertEqual(first.slots, [0, 1, 2])
        XCTAssertEqual(first.reset, 0)

        let reordered = assign([30, 40])
        XCTAssertEqual(reordered.slots, [2, 0])
        XCTAssertEqual(reordered.reset, 0)

        let full = assign([100, 101, 102, 103, 104, 105, 30, 40])
        XCTAssertEqual(Set(full.slots), Set((0..<8).map(Int32.init)))
        XCTAssertEqual(full.reset, 0)

        // Feature 100 disappears while every slot is occupied. Its slot is
        // reused for 999 and explicitly marked so its old impulse is cleared.
        let replaced = assign([101, 102, 103, 104, 105, 30, 40, 999])
        XCTAssertEqual(replaced.slots.last, full.slots.first)
        XCTAssertEqual(
            replaced.reset,
            UInt8(1 << Int(full.slots.first!)))
    }

    func testFeatureReplacementClearsWholePatchHistoryOnCPUAndMetal() throws {
        var scene = PhysicsScene(name: "patch-history-replacement")
        let body = scene.addBody(
            size: F3(0.2, 0, 0), density: 500, friction: 0.6,
            position: F3(0, 0, 0.1), shape: .sphere)
        let shape = scene.colliders.firstIndex { $0.body == body }!
        let compiled = try SteelSceneCompiler.compile(
            from: scene,
            gravity: .zero)
        func stream(_ features: Range<Int32>) -> RigidContactStream {
            var result = RigidContactStream(capacity: features.count)
            for feature in features {
                result.append(
                    RigidContactRecord(
                        shapeA: Int32(shape), shapeB: -1, worldIndex: 0,
                        feature: feature, pointA: .zero, thicknessA: 0,
                        pointB: .zero, thicknessB: 0,
                        normal: F3(0, 0, -1), friction: 0.5),
                    material: RigidContactMaterial(restitution: 0))
            }
            return result
        }
        let initial = stream(0..<8)
        let replacement = stream(8..<16)
        let capacity = SteelCapacity(
            maxRowsPerWorld: 64,
            maxContactPairsPerWorld: 1)

        let cpu = SteelCPUSolver(model: compiled.model, capacity: capacity)
        _ = try cpu.contactPoints(from: initial)
        let patchBase = SteelWarmLayout.patch(pair: 0, row: 0)
        for row in 0..<SteelWarmLayout.patchRowsPerPair {
            cpu.warmLambda[patchBase + row] = Float(row + 1)
        }
        cpu.patchFrictionAnchors[0].lastSeenStep = 7
        _ = try cpu.contactPoints(from: replacement)
        XCTAssertTrue(
            (0..<SteelWarmLayout.patchRowsPerPair).allSatisfy {
                cpu.warmLambda[patchBase + $0] == 0
            })
        XCTAssertEqual(cpu.patchFrictionAnchors[0].lastSeenStep, Int.min)

        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let metal = try SteelMetalSolver(
            model: compiled.model,
            capacity: capacity)
        _ = try metal.prepareExternalContacts(initial)
        let warm = metal.bWarmStore.contents()
            .assumingMemoryBound(to: Float.self)
        for row in 0..<SteelWarmLayout.patchRowsPerPair {
            warm[patchBase + row] = Float(row + 1)
        }
        memset(
            metal.bPatchFrictionAnchor.contents(), 0x7f,
            SteelMetalSolver.patchFrictionAnchorStride)
        _ = try metal.prepareExternalContacts(replacement)
        XCTAssertTrue(
            (0..<SteelWarmLayout.patchRowsPerPair).allSatisfy {
                warm[patchBase + $0] == 0
            })
        let anchor = metal.bPatchFrictionAnchor.contents()
            .assumingMemoryBound(to: UInt8.self)
        XCTAssertTrue(
            (0..<SteelMetalSolver.patchFrictionAnchorStride)
                .allSatisfy { anchor[$0] == 0 })
        warm[patchBase] = 3
        metal.upload(compiled.initialState, resetSolverHistory: true)
        XCTAssertEqual(warm[patchBase], 0)
        XCTAssertTrue(metal.externalPairIdentities.isEmpty)
    }

    func testPatchWarmRowsKeepLogicalIdentityWithoutFriction() {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1,
                    at: F3(0, 0, 0.1))
            ], worlds: 1, gravity: .zero)
        var options = SteelOptions()
        options.frictionEnabled = false
        let solver = SteelCPUSolver(model: model, options: options)
        let state = SteelState(model: model)
        let contacts = [F3(-0.08, 0, 0), F3(0.08, 0, 0)].enumerated().map {
            SteelCPUSolver.ContactPoint(
                world: 0, bodyA: 0, bodyB: -1,
                pointA: $0.element, pointB: $0.element,
                normal: F3(0, 0, -1), friction: 0.5, restitution: 0,
                identity: $0.offset)
        }
        solver.prepareStep(state, dt: 1.0 / 60.0)
        solver.buildRows(state, contacts: contacts, dt: 1.0 / 60.0)
        XCTAssertEqual(Array(solver.rowIdentity[0].prefix(4)), [24, 27, 28, 29])

        solver.warmLambda[24] = 4
        solver.resetHistory()
        XCTAssertEqual(solver.warmLambda[24], 0)
        XCTAssertTrue(solver.externalPairIdentity.isEmpty)
    }

    func testCPUExternalWarmIdentityFollowsFeatureNotStreamSlot() throws {
        var scene = PhysicsScene(name: "feature-warm-identity")
        let body = scene.addBody(
            size: F3(0.2, 0, 0), density: 500, friction: 0.6,
            position: F3(0, 0, 0.1), shape: .sphere)
        let shape = scene.colliders.firstIndex { $0.body == body }!
        let compiled = try SteelSceneCompiler.compile(
            from: scene,
            gravity: .zero)
        let solver = SteelCPUSolver(model: compiled.model)
        _ = solver.worldPoses(compiled.initialState)

        func contacts(_ features: [Int32]) -> RigidContactStream {
            var stream = RigidContactStream(capacity: features.count)
            for feature in features {
                stream.append(
                    RigidContactRecord(
                        shapeA: Int32(shape), shapeB: -1, worldIndex: 0,
                        feature: feature,
                        pointA: .zero, thicknessA: 0,
                        pointB: .zero, thicknessB: 0,
                        normal: F3(0, 0, -1), friction: 0.5),
                    material: RigidContactMaterial(restitution: 0))
            }
            return stream
        }

        let initial = try solver.contactPoints(from: contacts([10, 20]))
        let feature20Identity = initial[1].identity
        let reduced = try solver.contactPoints(from: contacts([20]))
        XCTAssertEqual(reduced[0].identity, feature20Identity)

        XCTAssertThrowsError(
            try solver.contactPoints(
                from: contacts([20, 20]))
        ) { error in
            XCTAssertEqual(
                error as? SteelContactStreamError,
                .duplicateFeature(
                    world: 0,
                    shapeA: Int32(shape), shapeB: -1,
                    feature: 20))
        }
        var mixed = contacts([10, 20])
        mixed.materials[1] = RigidContactMaterial(
            restitution: 0.2, staticFriction: 0.7)
        XCTAssertThrowsError(try solver.contactPoints(from: mixed)) { error in
            XCTAssertEqual(
                error as? SteelContactStreamError,
                .inconsistentMaterial(index: 1))
        }
    }

    func testCPUExternalPairCacheRecyclesInactiveIdentityCold() throws {
        var scene = PhysicsScene(name: "pair-cache-recycling")
        let a = scene.addBody(
            size: F3(0.2, 0, 0), density: 500, friction: 0.5,
            position: F3(-1, 0, 0.1), shape: .sphere)
        let b = scene.addBody(
            size: F3(0.2, 0, 0), density: 500, friction: 0.5,
            position: F3(1, 0, 0.1), shape: .sphere)
        let shapeA = scene.colliders.firstIndex { $0.body == a }!
        let shapeB = scene.colliders.firstIndex { $0.body == b }!
        let compiled = try SteelSceneCompiler.compile(
            from: scene,
            gravity: .zero)
        let solver = SteelCPUSolver(
            model: compiled.model,
            capacity: SteelCapacity(
                maxRowsPerWorld: 64,
                maxContactPairsPerWorld: 1))
        _ = solver.worldPoses(compiled.initialState)

        func contact(shape: Int, feature: Int32) -> RigidContactStream {
            var stream = RigidContactStream(capacity: 1)
            stream.append(
                RigidContactRecord(
                    shapeA: Int32(shape), shapeB: -1, worldIndex: 0,
                    feature: feature,
                    pointA: .zero, thicknessA: 0,
                    pointB: .zero, thicknessB: 0,
                    normal: F3(0, 0, -1), friction: 0.5),
                material: RigidContactMaterial(restitution: 0))
            return stream
        }

        let first = try solver.contactPoints(
            from: contact(
                shape: shapeA,
                feature: 10))
        XCTAssertEqual(first[0].identity, 0)
        solver.warmLambda[SteelWarmLayout.point(pair: 0, slot: 0, row: 0)] = 7

        let second = try solver.contactPoints(
            from: contact(
                shape: shapeB,
                feature: 20))
        XCTAssertEqual(second[0].identity, 0)
        XCTAssertEqual(solver.externalPairIdentity.count, 1)
        XCTAssertEqual(
            solver.warmLambda[
                SteelWarmLayout.point(pair: 0, slot: 0, row: 0)], 0)
    }

    func testInvalidCPUContactFrameDoesNotAdvanceOrRecycleHistory() throws {
        var scene = PhysicsScene(name: "transactional-contact-frame")
        let a = scene.addBody(
            size: F3(0.2, 0, 0), density: 500, friction: 0.5,
            position: F3(-1, 0, 0.1), shape: .sphere)
        let b = scene.addBody(
            size: F3(0.2, 0, 0), density: 500, friction: 0.5,
            position: F3(1, 0, 0.1), shape: .sphere)
        let shapeA = scene.colliders.firstIndex { $0.body == a }!
        let shapeB = scene.colliders.firstIndex { $0.body == b }!
        let compiled = try SteelSceneCompiler.compile(
            from: scene,
            gravity: .zero)
        let solver = SteelCPUSolver(
            model: compiled.model,
            capacity: SteelCapacity(
                maxRowsPerWorld: 64,
                maxContactPairsPerWorld: 1))
        var state = compiled.initialState
        _ = solver.worldPoses(state)

        func stream(shape: Int, normal: F3) -> RigidContactStream {
            var result = RigidContactStream(capacity: 1)
            result.append(
                RigidContactRecord(
                    shapeA: Int32(shape), shapeB: -1, worldIndex: 0,
                    feature: 10, pointA: .zero, thicknessA: 0,
                    pointB: .zero, thicknessB: 0,
                    normal: normal, friction: 0.5),
                material: RigidContactMaterial(restitution: 0))
            return result
        }

        _ = try solver.contactPoints(
            from: stream(
                shape: shapeA, normal: F3(0, 0, -1)))
        solver.warmLambda[0] = 7
        let qBefore = state.q
        let qdBefore = state.qd
        let identitiesBefore = solver.externalPairIdentity
        let warmBefore = solver.warmLambda

        XCTAssertThrowsError(
            try solver.step(
                &state, contacts: stream(shape: shapeB, normal: .zero),
                dt: 1.0 / 60.0)
        ) { error in
            XCTAssertEqual(
                error as? SteelContactStreamError,
                .invalidNormal(index: 0))
        }
        XCTAssertEqual(solver.stepCounter, 0)
        XCTAssertEqual(state.q, qBefore)
        XCTAssertEqual(state.qd, qdBefore)
        XCTAssertEqual(solver.externalPairIdentity, identitiesBefore)
        XCTAssertEqual(solver.warmLambda, warmBefore)
    }

    func testDeviceContactStreamReportsDegenerateNormalWithoutNaNs() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        var scene = PhysicsScene(name: "invalid-device-contact")
        _ = scene.addBody(
            size: F3(0.2, 0, 0), density: 1,
            friction: 0.5, position: F3(0, 0, 1),
            shape: .sphere)
        let compiled = try SteelSceneCompiler.compile(
            from: scene,
            gravity: .zero)
        let solver = try SteelMetalSolver(
            model: compiled.model,
            device: device)
        solver.upload(compiled.initialState)

        let invalid = RigidContactRecord(
            shapeA: 0, shapeB: -1, worldIndex: 0, feature: 7,
            pointA: .zero, thicknessA: 0,
            pointB: .zero, thicknessB: 0,
            normal: .zero, friction: 0.5)
        var records = Array(repeating: invalid, count: 8)
        var materials = Array(
            repeating: RigidContactMaterial(
                restitution: 0), count: 8)
        var counts: [UInt32] = [1]
        var shapes = [SIMD2<Int32>(0, -1)]
        var features = [Int32](repeating: 7, count: 8)
        func buffer<T>(_ values: inout [T]) -> MTLBuffer {
            values.withUnsafeBytes {
                device.makeBuffer(
                    bytes: $0.baseAddress!, length: $0.count,
                    options: .storageModeShared)!
            }
        }
        let stream = SteelMetalContactStream(
            records: buffer(&records), materials: buffer(&materials),
            pairContactCounts: buffer(&counts), pairShapes: buffer(&shapes),
            pairFeatures: buffer(&features), pairCount: 1,
            candidatePairCount: 1, pairCapacity: 1)

        XCTAssertThrowsError(
            try solver.run(
                steps: 1, dt: 1.0 / 60.0, metalContacts: stream)
        ) { error in
            guard case SteelMetalRunError.invalidDeviceContacts(1) = error else {
                return XCTFail("unexpected failure: \(error)")
            }
        }
        XCTAssertEqual(solver.lastInvalidDeviceContactCount, 1)
        var state = compiled.initialState
        solver.download(into: &state)
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
    }

    func testMetalPairReservationsPreserveSurvivorsAndRejectInvalidFrames() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        var scene = PhysicsScene(name: "pair-reservation-churn")
        for i in 0..<4 {
            _ = scene.addBody(
                size: F3(repeating: 0.2), density: 1,
                friction: 0.5, position: F3(Float(i), 0, 1))
        }
        let compiled = try SteelSceneCompiler.compile(from: scene, gravity: .zero)
        let capacity = SteelCapacity(maxRowsPerWorld: 64, maxContactPairsPerWorld: 3)
        for deviceStream in [false, true] {
            let solver = try SteelMetalSolver(
                model: compiled.model, capacity: capacity,
                contactStorage: .externalOnly)
            func prepare(_ shapes: [Int32]) throws {
                var stream = RigidContactStream(capacity: shapes.count)
                for shape in shapes {
                    stream.append(
                        RigidContactRecord(
                            shapeA: shape, shapeB: -1,
                            worldIndex: 0, feature: 7, pointA: .zero, thicknessA: 0,
                            pointB: .zero, thicknessB: 0, normal: F3(0, 0, -1), friction: 0.5),
                        material: RigidContactMaterial(restitution: 0))
                }
                if !deviceStream {
                    _ = try solver.prepareExternalContacts(stream)
                    return
                }
                func buffer<T>(_ values: [T]) -> MTLBuffer {
                    if values.isEmpty { return device.makeBuffer(length: 16, options: .storageModeShared)! }
                    return values.withUnsafeBytes {
                        device.makeBuffer(
                            bytes: $0.baseAddress!, length: $0.count,
                            options: .storageModeShared)!
                    }
                }
                let records = stream.records.flatMap { Array(repeating: $0, count: 8) }
                let materials = stream.materials.flatMap { Array(repeating: $0, count: 8) }
                _ = try solver.prepareExternalContacts(
                    SteelMetalContactStream(
                        records: buffer(records), materials: buffer(materials),
                        pairContactCounts: buffer(shapes.map { _ in UInt32(1) }),
                        pairShapes: buffer(shapes.map { SIMD2($0, -1) }),
                        pairFeatures: buffer([Int32](repeating: 7, count: shapes.count * 8)),
                        pairCount: shapes.count, candidatePairCount: shapes.count,
                        pairCapacity: shapes.count))
            }
            func identity(_ shape: Int32) -> Int32? {
                solver.externalPairIdentities[.init(world: 0, shapeA: shape, shapeB: -1)]
            }
            let warm = solver.bWarmStore.contents().assumingMemoryBound(to: Float.self)
            let stride = SteelWarmLayout.rowsPerPair
            try prepare([0, 1])
            warm[0] = 3
            warm[stride] = 7
            try prepare([2, 1])  // A new pair precedes a surviving pair.
            XCTAssertEqual(identity(2), 0)
            XCTAssertEqual(identity(1), 1)
            XCTAssertNil(identity(0))
            XCTAssertEqual(warm[0], 0)
            XCTAssertEqual(warm[stride], 7)
            let identities = solver.externalPairIdentities
            let saved = Array(UnsafeBufferPointer(start: warm, count: 3 * stride))
            XCTAssertThrowsError(try prepare([0, 3, 0]))  // Invalid late duplicate.
            XCTAssertEqual(solver.externalPairIdentities, identities)
            XCTAssertEqual(Array(UnsafeBufferPointer(start: warm, count: 3 * stride)), saved)
            try prepare([1])  // Retirement with no replacement must remove the old key.
            XCTAssertNil(identity(2))
            XCTAssertEqual(identity(1), 1)
            try prepare([])
            XCTAssertTrue(solver.externalPairIdentities.isEmpty)
            try prepare([1])
            XCTAssertEqual(identity(1), 0)
            XCTAssertEqual(warm[0], 0)
            solver.upload(compiled.initialState, resetSolverHistory: true)
            try prepare([3, 0])
            XCTAssertEqual(identity(3), 0)
            XCTAssertEqual(identity(0), 1)
        }
    }

    static func demoScene() -> PhysicsScene {
        var scene = PhysicsScene(name: "backend-demo")
        // Ground slab (top at z = 0 → not custom static geometry).
        scene.addBody(
            size: F3(20, 20, 2), density: 0, friction: 0.8,
            position: F3(0, 0, -1))
        // Two stacked boxes + a bouncy sphere.
        scene.addBody(
            size: F3(0.2, 0.2, 0.2), density: 500, friction: 0.6,
            position: F3(0, 0, 0.1))
        scene.addBody(
            size: F3(0.2, 0.2, 0.2), density: 500, friction: 0.6,
            position: F3(0, 0, 0.301))
        var sphere = SceneBody(
            size: F3(0.12, 0, 0), density: 400,
            friction: 0.5, position: F3(0.6, 0, 0.8),
            shape: .sphere)
        sphere.restitution = 0.5
        scene.bodies.append(sphere)
        scene.colliders.append(
            SceneCollider(
                body: 3, size: sphere.size, friction: sphere.friction,
                restitution: sphere.restitution, shape: .sphere,
                usesWorldSpaceRoundAnchor: true))
        // A world-rooted driven hinge pendulum.
        var pivot = SceneJoint(
            bodyA: -1, bodyB: 4, rA: F3(-0.6, 0, 0.8),
            rB: F3(0, 0, 0.2), stiffnessAng: .infinity)
        pivot.hingeAxis = F3(0, 1, 0)
        pivot.motorStiffness = 30
        pivot.motorDamping = 1
        pivot.motorTorque = 40
        scene.addBody(
            size: F3(0.05, 0.05, 0.4), density: 600, friction: 0.5,
            position: F3(-0.6, 0, 0.6))
        scene.joints.append(pivot)
        return scene
    }

    func testFeatureDetectionAndSupport() {
        let scene = Self.demoScene()
        let features = scene.requiredFeatures
        XCTAssertTrue(features.contains(.rigidBodies))
        XCTAssertTrue(features.contains(.hingeJoints))
        XCTAssertTrue(features.contains(.restitution))
        XCTAssertFalse(features.contains(.customStaticGeometry))
        XCTAssertTrue(SteelSceneCompiler.supports(scene))

        var clothy = scene
        clothy.tris.append(SceneTri(ids: (0, 1, 2)))
        XCTAssertFalse(SteelSceneCompiler.supports(clothy))
    }

    func testSupportRejectsSilentlyChangedJointAndMotorSemantics() throws {
        func scene(with joint: SceneJoint) -> PhysicsScene {
            var result = PhysicsScene(name: "joint-support-contract")
            _ = result.addBody(
                size: F3(repeating: 0.2), density: 1,
                friction: 0.5, position: F3(0, 0, 1))
            result.addJoint(joint)
            return result
        }

        let finiteBend = scene(
            with: SceneJoint(
                bodyA: -1, bodyB: 0, rA: F3(0, 0, 1), rB: .zero,
                stiffnessLin: .infinity, stiffnessAng: 80_000))
        XCTAssertTrue(
            SteelSceneCompiler.supportReport(for: finiteBend).errors
                .contains { $0.code == .jointSemantics })

        let negativeInfinite = scene(
            with: SceneJoint(
                bodyA: -1, bodyB: 0, rA: F3(0, 0, 1), rB: .zero,
                stiffnessLin: -.infinity, stiffnessAng: -.infinity))
        XCTAssertTrue(
            SteelSceneCompiler.supportReport(for: negativeInfinite).errors
                .contains { $0.code == .jointSemantics })

        let angularOnly = scene(
            with: SceneJoint(
                bodyA: -1, bodyB: 0, rA: F3(0, 0, 1), rB: .zero,
                stiffnessLin: 0, stiffnessAng: .infinity))
        XCTAssertTrue(
            SteelSceneCompiler.supportReport(for: angularOnly).errors
                .contains { $0.code == .jointSemantics })

        var slider = SceneJoint(
            bodyA: -1, bodyB: 0,
            rA: F3(0, 0, 1), rB: .zero,
            stiffnessLin: .infinity, stiffnessAng: .infinity)
        slider.prismaticAxis = F3(1, 0, 0)
        slider.translationLimits = -0.2...0.3
        let sliderScene = scene(with: slider)
        XCTAssertTrue(SteelSceneCompiler.supportReport(for: sliderScene).supported)
        let compiledSlider = try SteelSceneCompiler.compile(from: sliderScene)
        XCTAssertEqual(compiledSlider.model.dofCount, 1)
        XCTAssertEqual(compiledSlider.model.limitLower, [-0.2])
        XCTAssertEqual(compiledSlider.model.limitUpper, [0.3])
        slider.prismaticAxis = nil
        XCTAssertTrue(
            SteelSceneCompiler.supportReport(for: scene(with: slider)).errors
                .contains { $0.code == .jointSemantics })

        let velocityMotor = scene(
            with: SceneJoint(
                bodyA: -1, bodyB: 0, rA: F3(0, 0, 1), rB: .zero,
                stiffnessLin: .infinity, stiffnessAng: .infinity,
                hingeAxis: F3(0, 1, 0), motorTarget: 2,
                motorTorque: 10, motorStiffness: 0, motorDamping: 2,
                motorMode: .velocity))
        XCTAssertTrue(
            SteelSceneCompiler.supportReport(for: velocityMotor).errors
                .contains { $0.code == .motorSemantics })
    }

    func testPrismaticImportPreservesAbsoluteCoordinateAndDrive() throws {
        let rotation = Quat(angle: 0.7, axis: normalize(F3(1, 2, 3)))
        let axis = rotation.act(F3(1, 0, 0)), origin = F3(0.2, -0.3, 1)
        for reversed in [false, true] {
            var scene = PhysicsScene(name: "offset-slider")
            let base = scene.addBody(
                size: F3(repeating: 0.1), density: 0,
                friction: 0, position: origin, rotation: rotation, collisionEnabled: false)
            let body = scene.addBody(
                size: F3(repeating: 0.1), density: 1000,
                friction: 0, position: origin + axis * 0.12, rotation: rotation, collisionEnabled: false)
            scene.addJoint(
                SceneJoint(
                    bodyA: reversed ? body : base, bodyB: reversed ? base : body,
                    rA: .zero, rB: .zero, stiffnessAng: .infinity,
                    prismaticAxis: F3(reversed ? -1 : 1, 0, 0), translationLimits: -0.2...0.3,
                    motorTarget: 0.2, motorTorque: 6, motorStiffness: 100, motorDamping: 5))
            let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 3, gravity: .zero)
            let model = compiled.model
            for q in model.initialQ { XCTAssertEqual(q, 0.12, accuracy: 1e-6) }
            XCTAssertEqual(model.initialTargetPos, [0.2, 0.2, 0.2])
            let reader = SteelCPUSolver(model: model)
            let poses = reader.bodyPoseStream(
                compiled.initialState,
                sceneBodyOfSteelBody: Array(repeating: body, count: model.bodyCount))
            for pose in poses.records {
                XCTAssertLessThan(length(pose.position - scene.bodies[body].position), 1e-6)
            }
            let h: Float = 0.01
            // Saturated implicit drive: 6 N on a 1 kg body for 10 ms.
            let gpu = try SteelMetalSolver(model: model)
            var state = compiled.initialState
            gpu.upload(state)
            try gpu.run(steps: 1, dt: h, contacts: RigidContactStream(capacity: 1))
            gpu.download(into: &state)
            for v in state.qd { XCTAssertEqual(v, 0.06, accuracy: 2e-5) }
            for q in state.q { XCTAssertEqual(q, 0.1206, accuracy: 2e-5) }
        }
    }

    func testImplicitMotorTargetSeedsCompiledState() throws {
        var scene = PhysicsScene(name: "implicit-motor-target")
        _ = scene.addBody(
            size: F3(repeating: 0.2), density: 1,
            friction: 0.5, position: F3(0, 0, 1))
        scene.addJoint(
            SceneJoint(
                bodyA: -1, bodyB: 0, rA: F3(0, 0, 1), rB: .zero,
                stiffnessLin: .infinity, stiffnessAng: .infinity,
                hingeAxis: F3(0, 1, 0), motorTarget: 0.7,
                motorTorque: 20, motorStiffness: 30, motorDamping: 2))

        let compiled = try SteelSceneCompiler.compile(
            from: scene,
            gravity: .zero)
        XCTAssertEqual(compiled.initialState.targetPos, [0.7])
        var state = compiled.initialState
        let cpu = SteelCPUSolver(model: compiled.model)
        try cpu.stepChecked(&state, dt: 1.0 / 120.0)
        XCTAssertGreaterThan(state.qd[0], 0)

        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let metal = try SteelMetalSolver(model: compiled.model)
        metal.upload(state)
        try metal.run(steps: 1, dt: 1.0 / 120.0)
        metal.download(into: &state)
        XCTAssertGreaterThan(state.qd[0], 0)
    }

    func testDisabledMotorStaysPassiveAndRevoluteDriveUsesShortestAngle()
        throws
    {
        func scene(target: Float, torque: Float) -> PhysicsScene {
            var result = PhysicsScene(name: "motor-contract")
            _ = result.addBody(
                size: F3(repeating: 0.2), density: 1,
                friction: 0, position: F3(0, 0, 1))
            result.addJoint(
                SceneJoint(
                    bodyA: -1, bodyB: 0, rA: F3(0, 0, 1), rB: .zero,
                    stiffnessLin: .infinity, stiffnessAng: .infinity,
                    hingeAxis: F3(0, 1, 0), motorTarget: target,
                    motorTorque: torque, motorStiffness: 30, motorDamping: 2))
            return result
        }

        let passive = try SteelSceneCompiler.compile(
            from: scene(target: 1, torque: 0), gravity: .zero)
        XCTAssertEqual(passive.model.targetKe, [0])
        XCTAssertEqual(passive.model.targetKd, [0])
        XCTAssertEqual(passive.initialState.targetPos, [0])
        let passiveCPU = SteelCPUSolver(model: passive.model)
        passiveCPU.prepareStep(passive.initialState, dt: 1.0 / 120.0)
        XCTAssertEqual(passiveCPU.tau, [0])

        let driven = try SteelSceneCompiler.compile(
            from: scene(target: -.pi + 0.1, torque: 1_000), gravity: .zero)
        var state = driven.initialState
        state.q[0] = .pi - 0.1
        let cpu = SteelCPUSolver(model: driven.model)
        try cpu.stepChecked(&state, dt: 1.0 / 120.0)
        XCTAssertGreaterThan(
            state.qd[0], 0,
            "revolute drive must take the short path across ±π")

        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let metal = try SteelMetalSolver(model: driven.model)
        metal.upload(state)
        try metal.run(steps: 1, dt: 1.0 / 120.0)
        metal.download(into: &state)
        XCTAssertGreaterThan(state.qd[0], 0)
    }

    func testHostContactNumericValidationIsTransactionalOnCPUAndMetal()
        throws
    {
        var scene = PhysicsScene(name: "numeric-contact-contract")
        _ = scene.addBody(
            size: F3(0.2, 0, 0), density: 1,
            friction: 0.5, position: F3(0, 0, 1),
            shape: .sphere)
        let compiled = try SteelSceneCompiler.compile(
            from: scene,
            gravity: .zero)
        var contacts = RigidContactStream(capacity: 1)
        contacts.append(
            RigidContactRecord(
                shapeA: 0, shapeB: -1, worldIndex: 0, feature: 4,
                pointA: F3(.nan, 0, 0), thicknessA: 0,
                pointB: .zero, thicknessB: 0,
                normal: F3(0, 0, -1), friction: 0.5),
            material: RigidContactMaterial(restitution: 0))

        var cpuState = compiled.initialState
        let cpu = SteelCPUSolver(model: compiled.model)
        XCTAssertThrowsError(
            try cpu.step(
                &cpuState, contacts: contacts, dt: 1.0 / 60.0)
        ) { error in
            XCTAssertEqual(
                error as? SteelContactStreamError,
                .invalidNumeric(index: 0))
        }
        XCTAssertEqual(cpu.stepCounter, 0)
        XCTAssertEqual(cpuState.q, compiled.initialState.q)

        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let metal = try SteelMetalSolver(model: compiled.model)
        metal.upload(compiled.initialState)
        XCTAssertThrowsError(
            try metal.run(
                steps: 1, dt: 1.0 / 60.0, contacts: contacts)
        ) { error in
            XCTAssertEqual(
                error as? SteelContactStreamError,
                .invalidNumeric(index: 0))
        }
        XCTAssertEqual(metal.stepCounter, 0)
        var metalState = compiled.initialState
        metal.download(into: &metalState)
        XCTAssertEqual(metalState.q, compiled.initialState.q)
        XCTAssertTrue(metal.externalPairIdentities.isEmpty)
    }

    func testCompilerDoesNotInventStaticCollisionExclusions() throws {
        var scene = PhysicsScene(name: "nearby-static-is-not-parent")
        _ = scene.addBody(
            size: F3(repeating: 0.3), density: 0,
            friction: 0.5, position: F3(0, 0, 1))
        let body = scene.addBody(
            size: F3(repeating: 0.1), density: 1,
            friction: 0.5, position: F3(0, 0, 1.2))
        scene.addJoint(
            SceneJoint(
                bodyA: -1, bodyB: body, rA: F3(0, 0, 1.16), rB: .zero))

        let compiled = try SteelSceneCompiler.compile(
            from: scene,
            gravity: .zero)
        XCTAssertTrue(compiled.model.collisionExcludedStatic.isEmpty)
    }

    func testJointAuthoredFromDynamicBodyToStaticAnchorIsReoriented() throws {
        var scene = PhysicsScene(name: "static-child-joint")
        let dynamic = scene.addBody(
            size: F3(repeating: 0.2), density: 1, friction: 0,
            position: F3(0, 0, 1), collisionEnabled: false)
        let fixed = scene.addBody(
            size: F3(repeating: 0.2), density: 0, friction: 0,
            position: F3(2, 0, 1), collisionEnabled: false)
        scene.addJoint(
            SceneJoint(
                bodyA: dynamic, bodyB: fixed,
                rA: F3(1, 0, 0), rB: F3(-1, 0, 0)))

        let compiled = try SteelSceneCompiler.compile(
            from: scene, budget: .metal)
        XCTAssertEqual(
            compiled.bodyMap.sceneBodyOfSteelBody, [dynamic],
            "a static anchor must never become an Steel body")
        XCTAssertEqual(compiled.model.jointParent, [-1])
        XCTAssertEqual(
            compiled.model.jointType,
            [SteelJointType.ball.rawValue])
        XCTAssertEqual(compiled.model.jointXp[0].position, F3(1, 0, 1))
        XCTAssertEqual(compiled.model.jointXc[0].position, F3(1, 0, 0))

        let solver = SteelCPUSolver(model: compiled.model)
        var state = compiled.initialState
        for _ in 0..<120 { solver.step(&state, dt: 1.0 / 240.0) }
        let anchor = solver.worldPoses(state)[0].point(F3(1, 0, 0))
        XCTAssertEqual(anchor.x, 1, accuracy: 1e-4)
        XCTAssertEqual(anchor.y, 0, accuracy: 1e-4)
        XCTAssertEqual(anchor.z, 1, accuracy: 1e-4)
    }

    func testCompiledSceneRunsOnBothImplementations() throws {
        let scene = Self.demoScene()
        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 2)
        let model = compiled.model
        let cpu = SteelCPUSolver(model: model)
        var sc = SteelState(model: model)
        for _ in 0..<400 { cpu.step(&sc, dt: 0.005) }
        // Boxes rest stacked; sphere settled; pendulum finite.
        XCTAssertTrue(sc.q.allSatisfy { $0.isFinite })
        // World-rooted trees compile first: pendulum hinge q[0], then the
        // free rigids: box1 q[1..7], box2 q[8..14], sphere q[15..21].
        XCTAssertEqual(sc.q[3], 0.1, accuracy: 0.02)
        XCTAssertEqual(sc.q[10], 0.3, accuracy: 0.03)
        XCTAssertEqual(sc.q[17], 0.06, accuracy: 0.02)

        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let gpu = try SteelMetalSolver(model: model)
        var sg = SteelState(model: model)
        gpu.upload(sg)
        try gpu.run(steps: 400, dt: 0.005)
        gpu.download(into: &sg)
        for i in 0..<sc.q.count {
            XCTAssertEqual(sc.q[i], sg.q[i], accuracy: 3e-2, "q[\(i)]")
        }
    }

    func testCompiledArtifactPreservesAuthoredVelocityAndMapping() throws {
        var scene = PhysicsScene(name: "initial-velocity")
        let velocity = F3(1.25, -0.5, 0.75)
        let sceneBody = scene.addBody(
            size: F3(repeating: 0.2), density: 1, friction: 0.4,
            position: F3(0, 0, 2), velocity: velocity)

        let compiled = try SteelSceneCompiler.compile(
            from: scene, worlds: 2, gravity: .zero, budget: .metal)

        XCTAssertEqual(compiled.bodyMap.sceneBodyOfSteelBody, [sceneBody])
        XCTAssertEqual(compiled.bodyMap.steelBodyOfSceneBody[sceneBody], 0)
        XCTAssertEqual(compiled.initialState.qd[0], velocity.x)
        XCTAssertEqual(compiled.initialState.qd[1], velocity.y)
        XCTAssertEqual(compiled.initialState.qd[2], velocity.z)
        XCTAssertEqual(compiled.initialState.qd[6], velocity.x)
        XCTAssertEqual(compiled.recommendedRowsPerWorld, 64)
    }

    func testColliderTableAndAuthoredGroundAreRespected() throws {
        var scene = PhysicsScene(name: "collider-contract")
        let ground = scene.addBody(
            size: F3(20, 20, 2), density: 0, friction: 0.23,
            position: F3(0, 0, -1))
        scene.colliders[ground].restitution = 0.35
        let disabled = scene.addBody(
            size: F3(repeating: 0.2), density: 1, friction: 0.7,
            position: F3(0, 0, 1), collisionEnabled: false)

        let compiled = try SteelSceneCompiler.compile(from: scene)
        XCTAssertTrue(compiled.model.groundEnabled)
        XCTAssertEqual(compiled.model.groundFriction, 0.23)
        XCTAssertEqual(compiled.model.groundRestitution, 0.35)
        XCTAssertEqual(
            compiled.model.bodyShape[0], .none,
            "a body without an enabled collider must not collide")
        XCTAssertEqual(compiled.bodyMap.steelBodyOfSceneBody[disabled], 0)

        var noGround = PhysicsScene(name: "no-ground")
        _ = noGround.addBody(
            size: F3(repeating: 0.2), density: 1, friction: 0.7,
            position: F3(0, 0, 1))
        XCTAssertFalse(
            try SteelSceneCompiler.compile(from: noGround)
                .model.groundEnabled)
    }

    func testExternalContactStreamMatchesInternalSphereGroundStep() throws {
        var scene = PhysicsScene(name: "external-contact")
        _ = scene.addBody(
            size: F3(20, 20, 2), density: 0, friction: 0.8,
            position: F3(0, 0, -1))
        let sphereBody = scene.addBody(
            size: F3(0.2, 0, 0), density: 500, friction: 0.6,
            position: F3(0, 0, 0.1), shape: .sphere)
        let sphereShape = scene.colliders.firstIndex { $0.body == sphereBody }!
        let compiled = try SteelSceneCompiler.compile(from: scene)
        XCTAssertEqual(compiled.model.contactBodyOfShape, [-1, 0])

        let internalSolver = SteelCPUSolver(model: compiled.model)
        let externalSolver = SteelCPUSolver(model: compiled.model)
        var internalState = compiled.initialState
        var externalState = compiled.initialState
        let stream = externalSolver.rigidContacts(
            for: externalState, dt: 0.005)
        XCTAssertEqual(stream.count, 1)
        XCTAssertEqual(stream.records[0].shapeA, Int32(sphereShape))
        XCTAssertEqual(
            stream.records[0].shapeB, 0,
            "authored ground keeps its collider identity")
        internalSolver.step(&internalState, dt: 0.005)
        try externalSolver.step(&externalState, contacts: stream, dt: 0.005)

        XCTAssertEqual(internalState.q.count, externalState.q.count)
        for i in internalState.q.indices {
            XCTAssertEqual(
                internalState.q[i], externalState.q[i],
                accuracy: 1e-6, "q[\(i)]")
        }
        for i in internalState.qd.indices {
            XCTAssertEqual(
                internalState.qd[i], externalState.qd[i],
                accuracy: 1e-6, "qd[\(i)]")
        }

        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let metal = try SteelMetalSolver(model: compiled.model)
        var metalState = compiled.initialState
        metal.upload(metalState)
        try metal.run(steps: 1, dt: 0.005, contacts: stream)
        metal.download(into: &metalState)
        for i in externalState.q.indices {
            XCTAssertEqual(
                externalState.q[i], metalState.q[i],
                accuracy: 2e-5, "Metal external q[\(i)]")
        }
        for i in externalState.qd.indices {
            XCTAssertEqual(
                externalState.qd[i], metalState.qd[i],
                accuracy: 2e-5, "Metal external qd[\(i)]")
        }
    }

    func testMetalPatchWrenchKeepsCoPInsideTriangularSupport() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let supports = [F3(-1, -1, 0), F3(1, -1, 0), F3(-1, 1, 0)]
        let bodyPosition = F3(0.5, 0.5, 0.1)
        var scene = PhysicsScene(name: "triangular-patch-support")
        let body = scene.addBody(
            size: F3(2, 2, 0.2), density: 1, friction: 0,
            position: bodyPosition)
        let shape = scene.colliders.firstIndex { $0.body == body }!
        let compiled = try SteelSceneCompiler.compile(from: scene)

        var contacts = RigidContactStream(capacity: supports.count)
        for (feature, support) in supports.enumerated() {
            contacts.append(
                RigidContactRecord(
                    shapeA: Int32(shape), shapeB: -1, worldIndex: 0,
                    feature: Int32(feature),
                    pointA: support - bodyPosition, thicknessA: 0,
                    pointB: support, thicknessB: 0,
                    normal: F3(0, 0, -1), friction: 0),
                material: RigidContactMaterial(restitution: 0))
        }
        var options = SteelOptions()
        options.iterations = 32
        options.velocityIterations = 0
        options.frictionEnabled = false
        options.contactRegularization = 0
        let metal = try SteelMetalSolver(
            model: compiled.model, options: options, device: device)
        metal.upload(compiled.initialState)
        try metal.run(steps: 1, dt: 1.0 / 60.0, contacts: contacts)

        let rowCount = metal.bRowCount.contents()
            .bindMemory(to: Int32.self, capacity: 1)[0]
        XCTAssertEqual(rowCount, 4)
        let rowType = metal.bRowType.contents()
            .bindMemory(to: Int32.self, capacity: 4)
        XCTAssertEqual(
            rowType[1],
            SteelCPUSolver.RowType.patchTipping.rawValue)
        XCTAssertEqual(
            rowType[2],
            SteelCPUSolver.RowType.patchTipping.rawValue)
        let lambda = metal.bRowLambda.contents()
            .bindMemory(to: Float.self, capacity: 4)
        let normalImpulse = lambda[0]
        XCTAssertGreaterThan(normalImpulse, 0)
        let patchCenter = supports.reduce(F3.zero, +) / Float(supports.count)
        let t0 = F3(0, -1, 0)
        let t1 = F3(1, 0, 0)
        let cop =
            patchCenter
            + (-lambda[2] / normalImpulse) * t0
            + (lambda[1] / normalImpulse) * t1
        XCTAssertLessThanOrEqual(
            cop.x + cop.y, 0.02,
            "Metal patch wrench invented support at the empty corner: \(cop)")
    }

    func testDeviceContactStreamCompactsInactiveProducerPairs() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        var scene = PhysicsScene(name: "device-contact-compaction")
        let body = scene.addBody(
            size: F3(0.1, 0, 0), density: 500, friction: 0.5,
            position: F3(0, 0, 0.1), shape: .sphere)
        let shape = scene.colliders.firstIndex { $0.body == body }!
        let compiled = try SteelSceneCompiler.compile(
            from: scene, gravity: .zero, budget: .metal)
        let dummy = RigidContactRecord(
            shapeA: -1, shapeB: -1, worldIndex: 0,
            pointA: .zero, thicknessA: 0,
            pointB: .zero, thicknessB: 0,
            normal: F3(0, 0, -1), friction: 0.5)
        var records = [RigidContactRecord](
            repeating: dummy, count: 3 * SteelMetalSolver.slotsPerPair)
        records[SteelMetalSolver.slotsPerPair] = RigidContactRecord(
            shapeA: Int32(shape), shapeB: -1, worldIndex: 0,
            feature: 42,
            pointA: F3(0, 0, -0.1), thicknessA: 0,
            pointB: .zero, thicknessB: 0,
            normal: F3(0, 0, -1), friction: 0.5)
        let materials = [RigidContactMaterial](
            repeating: RigidContactMaterial(restitution: 0),
            count: records.count)
        let counts: [UInt32] = [0, 1, 0]
        let shapes: [SIMD2<Int32>] = [
            SIMD2(-1, -1), SIMD2(Int32(shape), -1), SIMD2(-1, -1),
        ]
        var features = [Int32](repeating: 0, count: records.count)
        features[SteelMetalSolver.slotsPerPair] = 42
        func buffer<T>(_ values: [T]) -> MTLBuffer {
            values.withUnsafeBytes { bytes in
                device.makeBuffer(
                    bytes: bytes.baseAddress!,
                    length: bytes.count,
                    options: .storageModeShared)!
            }
        }
        let stream = SteelMetalContactStream(
            records: buffer(records), materials: buffer(materials),
            pairContactCounts: buffer(counts), pairShapes: buffer(shapes),
            pairFeatures: buffer(features), pairCount: 3,
            candidatePairCount: 3, pairCapacity: 3)
        let solver = try SteelMetalSolver(
            model: compiled.model,
            capacity: SteelCapacity(
                maxRowsPerWorld: 16,
                maxContactPairsPerWorld: 1),
            device: device)
        solver.upload(compiled.initialState)
        try solver.run(
            steps: 1, dt: 1.0 / 240.0,
            metalContacts: stream)

        let sourcePair = solver.bExternalSourcePair.contents()
            .bindMemory(to: Int32.self, capacity: 1)[0]
        XCTAssertEqual(sourcePair, 1)
        XCTAssertGreaterThan(solver.rowCapacityUsage[0].demanded, 0)
    }

    func testExternalContactOverflowIsReported() throws {
        var scene = PhysicsScene(name: "external-overflow")
        let body = scene.addBody(
            size: F3(0.2, 0, 0), density: 500, friction: 0.6,
            position: F3(0, 0, 0.1), shape: .sphere)
        let shape = scene.colliders.firstIndex { $0.body == body }!
        let compiled = try SteelSceneCompiler.compile(
            from: scene,
            gravity: .zero)
        var stream = RigidContactStream(capacity: 0)
        stream.append(
            RigidContactRecord(
                shapeA: Int32(shape), shapeB: -1, worldIndex: 0,
                pointA: .zero, thicknessA: 0,
                pointB: .zero, thicknessB: 0,
                normal: F3(0, 0, -1), friction: 0),
            material: RigidContactMaterial(restitution: 0))

        let solver = SteelCPUSolver(model: compiled.model)
        var state = compiled.initialState
        XCTAssertThrowsError(
            try solver.step(
                &state, contacts: stream, dt: 0.005)
        ) { error in
            XCTAssertEqual(
                error as? SteelContactStreamError,
                .capacityExceeded(demanded: 1, emitted: 0))
        }
    }

    func testRuntimeGravityUpdatesBothSteelImplementations() throws {
        var scene = PhysicsScene(name: "runtime-gravity")
        _ = scene.addBody(
            size: F3(0.2, 0, 0), density: 500,
            friction: 0, position: F3(0, 0, 1),
            shape: .sphere)
        let compiled = try SteelSceneCompiler.compile(
            from: scene,
            gravity: .zero)
        let cpu = SteelCPUSolver(model: compiled.model)
        cpu.gravity = F3(0, 0, -2)
        var cpuState = compiled.initialState
        cpu.step(&cpuState, dt: 0.01)
        XCTAssertEqual(cpuState.qd[2], -0.02, accuracy: 1e-5)

        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let metal = try SteelMetalSolver(model: compiled.model)
        metal.gravity = cpu.gravity
        var metalState = compiled.initialState
        metal.upload(metalState)
        try metal.run(steps: 1, dt: 0.01)
        metal.download(into: &metalState)
        XCTAssertEqual(metalState.qd[2], cpuState.qd[2], accuracy: 1e-5)
    }

    func testRigidDemoSupportCatalog() throws {
        let deformable: SceneFeatures = [
            .particles, .cloth, .softBodies,
            .springs,
        ]
        // These graphs author rotor inertia on unavoidable loop edges.
        let rotorLoops: Set<String> = ["gaudifunicular", "bridge", "tensegrity"]
        for name in Demos.all {
            let scene = try XCTUnwrap(Demos.make(name, scale: 1), name)
            guard scene.requiredFeatures.intersection(deformable).isEmpty
            else { continue }
            let report = SteelSceneCompiler.supportReport(for: scene)
            if !scene.spinners.isEmpty {
                XCTAssertTrue(report.supported, report.summary)
                let compiled = try SteelSceneCompiler.compile(from: scene)
                XCTAssertEqual(compiled.model.kinematicRotations.count, scene.spinners.count)
                continue
            }
            if rotorLoops.contains(name) {
                for budget in [SteelSceneCompiler.TreeBudget.metal, .cpu] {
                    let compiled = try SteelSceneCompiler.compile(from: scene, budget: budget)
                    XCTAssertTrue(compiled.model.closureArmature.contains { $0 > 0 }, name)
                    let source = try SteelSceneCompiler.compilation(from: scene, budget: budget)
                    XCTAssertEqual(compiled.model.closureArmature, source.closures.map(\.armature))
                }
            }
            if !report.supported {
                print("Steel rigid catalog: \(name): \(report.summary)")
            }
            XCTAssertTrue(
                report.supported,
                "rigid demo \(name): \(report.summary)")
        }
    }

    func testCPUContactRefreshUsesPairMotionClearanceAndFilters() throws {
        var scene = PhysicsScene(name: "contact-refresh")
        _ = scene.addBody(size: F3(repeating: 1), density: 1, friction: 0.5, position: .zero)
        _ = scene.addBody(size: F3(repeating: 1), density: 1, friction: 0.5, position: F3(1.02, 0, 0))
        let producer = try RigidContactCPUProducer(scene: scene)
        func poses(_ a: F3, _ b: F3, spin: Float = 0, separation: Float = 1.02) -> BodyPoseStream {
            BodyPoseStream(records: [
                BodyPoseRecord(
                    body: 0, position: .zero, rotation: Quat(angle: 0, axis: F3(0, 0, 1)),
                    linearVelocity: a, angularVelocity: F3(0, 0, spin)),
                BodyPoseRecord(
                    body: 1, position: F3(separation, 0, 0), rotation: Quat(angle: 0, axis: F3(0, 0, 1)),
                    linearVelocity: b),
            ])
        }
        let approaching = try producer.detect(poses: poses(.zero, F3(-10, 0, 0)), capacity: 16, maximumTimeStep: 0.1)
        XCTAssertEqual(approaching.timeStep, 0.001, accuracy: 1e-6)
        let boosted = try producer.detect(
            poses: poses(F3(100, 0, 0), F3(100, 0, 0)), capacity: 16, maximumTimeStep: 0.1)
        XCTAssertEqual(boosted.timeStep, 0.1, "common translation needs no extra refreshes")
        let distant = try producer.detect(
            poses: poses(.zero, F3(-10, 0, 0), separation: 10), capacity: 16, maximumTimeStep: 0.1)
        XCTAssertEqual(distant.timeStep, 0.1, "distant pairs do not dictate the contact rate")
        let rotating = try producer.detect(poses: poses(.zero, .zero, spin: 2), capacity: 16, maximumTimeStep: 0.1)
        XCTAssertEqual(rotating.timeStep, 0.01 / (2 * sqrt(0.75)), accuracy: 1e-6)
        scene.collisionExclusions.append(SceneCollisionExclusion(bodyA: 0, bodyB: 1))
        let excluded = try RigidContactCPUProducer(scene: scene).detect(
            poses: poses(.zero, F3(-10, 0, 0)), capacity: 16, maximumTimeStep: 0.1)
        XCTAssertEqual(excluded.timeStep, 0.1)
        XCTAssertThrowsError(try producer.detect(poses: poses(.zero, .zero), capacity: 16, maximumTimeStep: 0))
    }

    func testExternalContactStreamCarriesStaticAndDynamicFriction() throws {
        var scene = PhysicsScene(name: "split-friction-stream")
        _ = scene.addBody(
            size: F3(10, 10, 0.2), density: 0, friction: 0.9,
            dynamicFriction: 0.2, position: F3(0, 0, -0.1))
        _ = scene.addBody(
            size: F3(repeating: 0.2), density: 1, friction: 0.4,
            dynamicFriction: 0.05, position: F3(0, 0, 0.1))
        let compiled = try SteelSceneCompiler.compile(from: scene)
        let poseReader = SteelCPUSolver(model: compiled.model)
        let poses = poseReader.bodyPoseStream(
            compiled.initialState,
            sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody)
        let stream = try RigidContactCPUProducer(scene: scene).detect(
            poses: poses, capacity: 8)

        XCTAssertGreaterThan(stream.count, 0)
        XCTAssertEqual(
            stream.records[0].friction,
            sqrt(0.2 * 0.05), accuracy: 1e-6)
        XCTAssertEqual(
            stream.materials[0].staticFriction,
            sqrt(0.9 * 0.4), accuracy: 1e-6)
    }

    func testColliderFrictionOverrideSurvivesContactExport() throws {
        var scene = PhysicsScene(name: "collider-friction-override")
        let floor = scene.addBody(
            size: F3(10, 10, 0.2), density: 0, friction: 0,
            position: F3(0, 0, -0.1), collisionEnabled: false)
        let box = scene.addBody(
            size: F3(repeating: 0.2), density: 1, friction: 0,
            position: F3(0, 0, 0.1), collisionEnabled: false)
        scene.addCollider(body: floor, size: F3(10, 10, 0.2), friction: 0.9)
        scene.addCollider(body: box, size: F3(repeating: 0.2), friction: 0.4)
        let compiled = try SteelSceneCompiler.compile(from: scene)
        let reader = SteelCPUSolver(model: compiled.model)
        let cpu = try RigidContactCPUProducer(scene: scene).detect(
            poses: reader.bodyPoseStream(
                compiled.initialState,
                sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody), capacity: 8)
        XCTAssertGreaterThan(cpu.count, 0)
        for i in 0..<cpu.count {
            XCTAssertEqual(cpu.records[i].friction, 0.6, accuracy: 1e-6)
            XCTAssertEqual(cpu.materials[i].staticFriction, 0.6, accuracy: 1e-6)
        }
        let producer = try RigidContactGPUProducer(scene: scene)
        let host = try producer.detectRigidContacts(capacity: 8)
        XCTAssertGreaterThan(host.count, 0)
        for i in 0..<host.count {
            XCTAssertEqual(host.records[i].friction, 0.6, accuracy: 1e-6)
            XCTAssertEqual(host.materials[i].staticFriction, 0.6, accuracy: 1e-6)
        }
        let device = try producer.detectRigidContactsMetal()
        let counts = device.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)
        let records = device.records.contents().assumingMemoryBound(to: RigidContactRecord.self)
        let materials = device.materials.contents().assumingMemoryBound(to: RigidContactMaterial.self)
        var checked = 0
        for pair in 0..<device.pairCount {
            for contact in 0..<Int(counts[pair]) {
                let index = pair * 8 + contact
                XCTAssertEqual(records[index].friction, 0.6, accuracy: 1e-6)
                XCTAssertEqual(materials[index].staticFriction, 0.6, accuracy: 1e-6)
                checked += 1
            }
        }
        XCTAssertGreaterThan(checked, 0)
    }

    func testStaticFrictionHoldsThenYieldsOnCPUAndMetal() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let dt: Float = 1.0 / 240.0
        let steps = 120

        for restitution: Float in [0, 1] {

            func setup(
                horizontalGravity: Float
            ) throws
                -> (PhysicsScene, SteelCompiledScene, SteelCapacity)
            {
                var scene = PhysicsScene(name: "static-friction-anchor")
                _ = scene.addBody(
                    size: F3(10, 10, 0.2), density: 0, friction: 0.8,
                    dynamicFriction: 0.1, restitution: restitution, position: F3(0, 0, -0.1))
                _ = scene.addBody(
                    size: F3(repeating: 0.2), density: 1, friction: 0.8,
                    dynamicFriction: 0.1, restitution: restitution, position: F3(0, 0, 0.1))
                let compiled = try SteelSceneCompiler.compile(
                    from: scene, gravity: F3(horizontalGravity, 0, -9.81),
                    budget: .cpu)
                let capacity = SteelCapacity(
                    maxRowsPerWorld:
                        compiled.recommendedRowsPerWorld)
                return (scene, compiled, capacity)
            }

            func runCPU(
                horizontalGravity: Float, nudge: Bool = false
            ) throws
                -> Float
            {
                let (scene, compiled, capacity) = try setup(
                    horizontalGravity: horizontalGravity)
                var options = SteelOptions()
                options.iterations = 1
                options.velocityIterations = 0
                let solver = SteelCPUSolver(
                    model: compiled.model, options: options, capacity: capacity)
                let producer = try RigidContactCPUProducer(scene: scene)
                var state = compiled.initialState
                for step in 0..<steps {
                    if nudge && step == 20 { state.q[0] += 0.01 }
                    let poses = solver.bodyPoseStream(
                        state,
                        sceneBodyOfSteelBody:
                            compiled.bodyMap.sceneBodyOfSteelBody)
                    let contacts = try producer.detect(
                        poses: poses,
                        capacity: capacity.maxContactPairsPerWorld * 8)
                    try solver.step(&state, contacts: contacts, dt: dt)
                }
                return state.q[0]
            }

            func runMetal(
                horizontalGravity: Float, nudge: Bool = false
            ) throws
                -> Float
            {
                let (scene, compiled, capacity) = try setup(
                    horizontalGravity: horizontalGravity)
                var options = SteelOptions()
                options.iterations = 1
                options.velocityIterations = 0
                let solver = try SteelMetalSolver(
                    model: compiled.model, options: options,
                    capacity: capacity, device: device)
                let poseReader = SteelCPUSolver(
                    model: compiled.model, capacity: capacity)
                let producer = try RigidContactCPUProducer(scene: scene)
                var state = compiled.initialState
                solver.upload(state)
                for step in 0..<steps {
                    if nudge && step == 20 {
                        state.q[0] += 0.01
                        solver.upload(state)
                    }
                    let poses = poseReader.bodyPoseStream(
                        state,
                        sceneBodyOfSteelBody:
                            compiled.bodyMap.sceneBodyOfSteelBody)
                    let contacts = try producer.detect(
                        poses: poses,
                        capacity: capacity.maxContactPairsPerWorld * 8)
                    try solver.run(steps: 1, dt: dt, contacts: contacts)
                    solver.download(into: &state)
                }
                return state.q[0]
            }

            // 3 m/s² lies above the dynamic cone (0.1g) but inside the static
            // cone (0.8g). 12 m/s² exceeds both and must release to sliding.
            let cpuStick = try runCPU(horizontalGravity: 3)
            let metalStick = try runMetal(horizontalGravity: 3)
            let cpuSlide = try runCPU(horizontalGravity: 12)
            let metalSlide = try runMetal(horizontalGravity: 12)
            let cpuRecovered = try runCPU(horizontalGravity: 0, nudge: true)
            let metalRecovered = try runMetal(horizontalGravity: 0, nudge: true)

            XCTAssertEqual(cpuStick, 0, accuracy: 0.005)
            XCTAssertEqual(metalStick, 0, accuracy: 0.005)
            XCTAssertGreaterThan(cpuSlide, 0.2)
            XCTAssertGreaterThan(metalSlide, 0.2)
            XCTAssertEqual(metalStick, cpuStick, accuracy: 0.002)
            XCTAssertEqual(metalSlide, cpuSlide, accuracy: 0.03)
            XCTAssertEqual(cpuRecovered, 0, accuracy: 0.002)
            XCTAssertEqual(metalRecovered, 0, accuracy: 0.002)
        }
    }

    func testTorusUsesExternalContactsAndCorrectInertiaOnBothSolvers() throws {
        let major: Float = 0.45
        let minor: Float = 0.15
        let density: Float = 1.2
        var scene = PhysicsScene(name: "steel-torus")
        _ = scene.addBody(
            size: F3(20, 20, 2), density: 0, friction: 0.6,
            position: F3(0, 0, -1))
        _ = scene.addTorus(
            major: major, minor: minor, density: density,
            friction: 0.5, position: F3(0, 0, minor))
        XCTAssertTrue(SteelSceneCompiler.supports(scene))
        XCTAssertTrue(
            SteelSceneCompiler.supports(
                Demos.chainmail(rings: 3, drops: 0)))

        let compiled = try SteelSceneCompiler.compile(from: scene)
        let mass = 2 * Float.pi * Float.pi * major * minor * minor * density
        let diameter = mass * (major * major / 2 + 5 * minor * minor / 8)
        let axis = mass * (major * major + 3 * minor * minor / 4)
        XCTAssertEqual(compiled.model.bodyMass[0], mass, accuracy: 1e-6)
        XCTAssertEqual(compiled.model.bodyInertia[0].x, diameter, accuracy: 1e-6)
        XCTAssertEqual(compiled.model.bodyInertia[0].y, diameter, accuracy: 1e-6)
        XCTAssertEqual(compiled.model.bodyInertia[0].z, axis, accuracy: 1e-6)
        XCTAssertEqual(
            compiled.model.bodyShape[0], .none,
            "torus collision belongs to the external contact producer")

        let cpu = SteelCPUSolver(model: compiled.model)
        let producer = try RigidContactCPUProducer(scene: scene)
        let poses = cpu.bodyPoseStream(
            compiled.initialState,
            sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody)
        let contacts = try producer.detect(poses: poses, capacity: 32)
        XCTAssertGreaterThanOrEqual(contacts.count, 2)

        var cpuState = compiled.initialState
        try cpu.step(&cpuState, contacts: contacts, dt: 0.005)
        XCTAssertTrue(cpuState.q.allSatisfy(\.isFinite))

        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let metal = try SteelMetalSolver(model: compiled.model, device: device)
        var metalState = compiled.initialState
        metal.upload(metalState)
        try metal.run(steps: 1, dt: 0.005, contacts: contacts)
        metal.download(into: &metalState)
        for i in cpuState.q.indices {
            XCTAssertEqual(
                cpuState.q[i], metalState.q[i],
                accuracy: 2e-5, "q[\(i)]")
        }
        for i in cpuState.qd.indices {
            XCTAssertEqual(
                cpuState.qd[i], metalState.qd[i],
                accuracy: 2e-5, "qd[\(i)]")
        }
    }

    func testChainmailStartsOnSteelCPUAndMetal() throws {
        let scene = try XCTUnwrap(Demos.make("chainmail", scale: 1))
        let compiled = try SteelSceneCompiler.compile(
            from: scene, budget: .metal)
        let capacity = SteelCapacity(
            maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        let cpu = SteelCPUSolver(model: compiled.model, capacity: capacity)
        let producer = try RigidContactCPUProducer(scene: scene)
        let poses = cpu.bodyPoseStream(
            compiled.initialState,
            sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody)
        let contacts = try producer.detect(
            poses: poses,
            capacity: capacity.maxContactPairsPerWorld * 8)
        XCTAssertGreaterThan(contacts.count, 0)

        var cpuState = compiled.initialState
        try cpu.step(&cpuState, contacts: contacts, dt: scene.settings.dt)
        XCTAssertTrue(cpuState.q.allSatisfy(\.isFinite))
        XCTAssertTrue(cpuState.qd.allSatisfy(\.isFinite))

        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let metal = try SteelMetalSolver(
            model: compiled.model, capacity: capacity, device: device)
        var metalState = compiled.initialState
        metal.upload(metalState)
        try metal.run(steps: 1, dt: scene.settings.dt, contacts: contacts)
        metal.download(into: &metalState)
        XCTAssertTrue(metalState.q.allSatisfy(\.isFinite))
        XCTAssertTrue(metalState.qd.allSatisfy(\.isFinite))
    }

    func testDeviceContactStreamMatchesCPUStreamWithoutBulkCopy() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        var scene = PhysicsScene(name: "device-contact")
        _ = scene.addBody(
            size: F3(20, 20, 2), density: 0,
            friction: 0.8, position: F3(0, 0, -1))
        // 0.1 mm into the ground: an exactly touching sphere sits on the solver's gap-sign
        // boundary, where the CPU producer's exact zero and the GPU's 7 nm part the two steps.
        _ = scene.addBody(
            size: F3(0.2, 0, 0), density: 500,
            friction: 0.6, position: F3(0, 0, 0.0999),
            shape: .sphere)
        let compiled = try SteelSceneCompiler.compile(from: scene)

        let hostProducer = try RigidContactGPUProducer(scene: scene, device: device)
        let hostContacts = try hostProducer.detectRigidContacts(capacity: 8)
        let hostRecord = hostContacts.records[0]
        let hostBodyA = scene.colliders[Int(hostRecord.shapeA)].body
        let hostBodyB = scene.colliders[Int(hostRecord.shapeB)].body
        let expectedNormalZ: Float =
            scene.bodies[hostBodyA].isDynamic
                && !scene.bodies[hostBodyB].isDynamic ? -1 : 1
        XCTAssertEqual(
            hostRecord.normal.z, expectedNormalZ, accuracy: 1e-5,
            "GPU producer must export shape A→B normals")
        let referenceContacts = try RigidContactCPUProducer(scene: scene)
            .detect(
                poses: BodyPoseStream(records: [
                    BodyPoseRecord(
                        body: 1, position: scene.bodies[1].position,
                        rotation: scene.bodies[1].rotation)
                ]), capacity: 8)
        let cpu = SteelCPUSolver(model: compiled.model)
        var cpuState = compiled.initialState
        try cpu.step(&cpuState, contacts: referenceContacts, dt: 0.005)

        let deviceProducer = try RigidContactGPUProducer(scene: scene, device: device)
        let source = try deviceProducer.detectRigidContactsMetal()
        let metal = try SteelMetalSolver(model: compiled.model, device: device)
        var metalState = compiled.initialState
        metal.upload(metalState)
        try metal.run(
            steps: 1, dt: 0.005,
            metalContacts: SteelMetalContactStream(
                records: source.records,
                materials: source.materials,
                pairContactCounts: source.pairContactCounts,
                pairShapes: source.pairShapes,
                pairFeatures: source.pairFeatures, pairWorlds: source.pairWorlds,
                pairCount: source.pairCount,
                candidatePairCount: source.candidatePairCount,
                pairCapacity: source.pairCapacity))
        metal.download(into: &metalState)

        for i in cpuState.q.indices {
            XCTAssertEqual(
                cpuState.q[i], metalState.q[i], accuracy: 2e-5,
                "device stream q[\(i)]")
        }
        for i in cpuState.qd.indices {
            XCTAssertEqual(
                cpuState.qd[i], metalState.qd[i], accuracy: 2e-5,
                "device stream qd[\(i)]")
        }
    }

    func testColoredBridgePreservesNativeHullAndSharedGroupFilter() throws {
        var scene = PhysicsScene(name: "grouped-hull")
        _ = scene.addBody(size: F3(4, 4, 0.1), density: 0, friction: 0.8, position: F3(0, 0, -0.05))
        let body = scene.addBody(size: F3(repeating: 0.2), density: 1, friction: 0.8,
                                 position: F3(0, 0, 0.099), collisionEnabled: false)
        let points = (0..<8).map { i in F3(i & 1 == 0 ? -0.1 : 0.1, i & 2 == 0 ? -0.1 : 0.1, i & 4 == 0 ? -0.1 : 0.1) }
        let index = scene.addConvexCollider(body: body, vertices: points, collisionGroup: .max)
        let compiled = try SteelSceneCompiler.compile(from: scene)
        for enabled in [true, false] {
            scene.colliders[index].collidesWithSharedGeometry = enabled
            let input = try ColoredSceneInput(name: scene.name, model: compiled.model, state: compiled.initialState,
                options: .newtonSteel, frameDuration: 1 / 240, substeps: 1,
                colliders: (scene, compiled.bodyMap.sceneBodyOfSteelBody))
            let shape = try XCTUnwrap(input.shapes.last)
            XCTAssertEqual(input.hulls[try XCTUnwrap(shape.hull)].faceStart.count, 7)
            let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input),
                device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
            try solver.step().waitUntilCompleted()
            XCTAssertEqual(solver.statistics.peakDetectedContacts > 0, enabled)
        }
    }

    func testCompoundOffsetCollidersUseExternalCPUContactProducer() throws {
        var scene = PhysicsScene(name: "compound-dynamic")
        _ = scene.addBody(
            size: F3(10, 10, 0.2), density: 0,
            friction: 0.5, position: F3(0, 0, -0.1))
        let body = scene.addBody(
            size: F3(repeating: 0.2), density: 1, friction: 0.5,
            position: F3(0, 0, 0.1), collisionEnabled: false)
        _ = scene.addCollider(body: body, size: F3(repeating: 0.2))
        _ = scene.addCollider(
            body: body, size: F3(repeating: 0.1),
            localPosition: F3(0.2, 0, -0.05))

        let report = SteelSceneCompiler.supportReport(for: scene)
        XCTAssertTrue(report.supported)
        let compiled = try SteelSceneCompiler.compile(from: scene)
        let solver = SteelCPUSolver(model: compiled.model)
        let poses = solver.bodyPoseStream(
            compiled.initialState,
            sceneBodyOfSteelBody: compiled.bodyMap.sceneBodyOfSteelBody)
        let producer = try RigidContactCPUProducer(scene: scene)
        let contacts = try producer.detect(poses: poses, capacity: 32)
        XCTAssertGreaterThanOrEqual(contacts.count, 2)
        XCTAssertEqual(
            contacts.records.count, contacts.count,
            "CPU streams should allocate only emitted contacts")
        XCTAssertEqual(
            Set(contacts.records.prefix(contacts.count).map(\.shapeA)),
            Set([Int32(0)]))
        XCTAssertEqual(
            Set(contacts.records.prefix(contacts.count).map(\.shapeB)),
            Set([Int32(1), Int32(2)]))

        let clipped = try producer.detect(poses: poses, capacity: 1)
        XCTAssertEqual(clipped.count, 1)
        XCTAssertEqual(clipped.records.count, 1)
        XCTAssertGreaterThan(clipped.candidateCount, clipped.count)

        var state = compiled.initialState
        try solver.step(&state, contacts: contacts, dt: 0.005)
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
    }
}

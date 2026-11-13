import XCTest
import simd
import SteelCore
import GPUSimDemos
import PhysicsAVBD
@testable import SteelMetal

final class FPGSReleaseReadinessTests: XCTestCase {
    func testGiantPyramidUsesColoredMetalWithProductionContacts() throws {
        try skipUnlessHeavy()
        let scene = try XCTUnwrap(Demos.make("pyramid", scale: 8))
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, gravity: F3(0, 0, scene.settings.gravity), budget: .metal)
        XCTAssertEqual(compiled.model.dofCount, 12_480)
        let capacity = FPGSCapacity(maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        var options = FPGSOptions()
        options.iterations = 2
        options.velocityIterations = 1
        let gpu = try FPGSMetalSolver(
            model: compiled.model, options: options, capacity: capacity,
            solveMode: .colored, contactStorage: .externalOnly)
        XCTAssertFalse(gpu.supportsSerialSolve)
        let poses = FPGSCPUSolver(model: compiled.model, options: options,
                                 capacity: capacity, contactStorage: .externalOnly)
        let collision = try GPUSolver(scene: scene, maxPairsPerBody: 48)
        var state = compiled.initialState
        gpu.upload(state)
        var peakRows = 0
        for _ in 0..<120 {
            collision.setDrivenBodyStates(poses.bodyPoseStream(
                state, sceneBodyOfFPGSBody: compiled.bodyMap.sceneBodyOfFPGSBody).records)
            try collision.synchronize()
            let contacts = try collision.detectRigidContactsMetal()
            try gpu.run(steps: 1, dt: 1.0 / 240.0,
                        metalContacts: FPGSMetalContactStream(
                            records: contacts.records, materials: contacts.materials,
                            pairContactCounts: contacts.pairContactCounts,
                            pairShapes: contacts.pairShapes, pairFeatures: contacts.pairFeatures, pairWorlds: contacts.pairWorlds,
                            pairCount: contacts.pairCount,
                            candidatePairCount: contacts.candidatePairCount,
                            pairCapacity: contacts.pairCapacity))
            gpu.download(into: &state)
            peakRows = max(peakRows, gpu.rowCapacityUsage[0].emitted)
            XCTAssertTrue(state.q.allSatisfy(\.isFinite))
            XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
            XCTAssertFalse(gpu.rowCapacityUsage[0].overflowed)
        }
        XCTAssertGreaterThan(peakRows, 0)
        XCTAssertLessThan(state.qd.map(abs).max() ?? 0, 100)
        XCTAssertGreaterThan(poses.worldPoses(state).map { $0.position.z }.min() ?? 0, -0.2)
        print("Giant pyramid: 12,480 DOFs, colored Metal, 120 production steps, peak rows \(peakRows)")
    }

    func testUnanchoredPatchWarmStartPreservesWorldWrench() throws {
        var model = FPGSModel(articulations: [FPGSSystemTests.freeBox(
            half: F3(0.3, 0.3, 0.1), mass: 1, at: F3(0, 0, 1)),
            FPGSSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1,
                                   at: F3(3, 0, 1))],
            worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        var options = FPGSOptions()
        options.iterations = 0
        options.velocityIterations = 0
        options.angularDamping = 0
        func contacts(angle: Float) -> RigidContactStream {
            var stream = RigidContactStream(capacity: 4)
            for (feature, xy) in [SIMD2<Float>(-0.2, -0.05), SIMD2(0.2, -0.05),
                                  SIMD2(0.2, 0.05), SIMD2(-0.2, 0.05)].enumerated() {
                let point = F3(cos(angle) * xy.x - sin(angle) * xy.y,
                               sin(angle) * xy.x + cos(angle) * xy.y, -0.1)
                stream.append(RigidContactRecord(
                    shapeA: 0, shapeB: 1, worldIndex: 0, feature: Int32(feature),
                    pointA: point, thicknessA: 0,
                    pointB: point + F3(0, 0, 1), thicknessB: 0,
                    normal: F3(0, 0, -1), friction: 1),
                    material: RigidContactMaterial(restitution: 0, staticFriction: 1))
            }
            return stream
        }
        let initial = FPGSState(model: model)
        let cpu = FPGSCPUSolver(model: model, options: options)
        var state = initial
        try cpu.step(&state, contacts: contacts(angle: 0), dt: 0.004)
        XCTAssertEqual(cpu.rows[0].count, 6)
        let worldFriction = F3(0.3, 0.1, 0)
        let worldMoment = F3(0.004, 0.006, 0)
        let base = FPGSWarmLayout.pointRowsPerPair
        cpu.warmLambda[base] = 1
        for axis in 1...2 {
            let j = cpu.rows[0].J + axis * cpu.rowStride
            let impulse = simd_dot(F3(j[0], j[1], j[2]), worldFriction)
            cpu.warmLambda[base + axis] = impulse
        }
        for axis in 3...4 {
            let j = cpu.rows[0].J + axis * cpu.rowStride
            let impulse = simd_dot(F3(j[3], j[4], j[5]), worldMoment)
            cpu.warmLambda[base + axis] = impulse
        }
        let expectedAngular = (simd_cross(F3(0, 0, -0.1), worldFriction)
            + worldMoment) / model.bodyInertia[0]
        // Only the patch's coordinates change, so warm friction must retain
        // its world direction. Zero iterations isolates the cached impulse.
        try cpu.step(&state, contacts: contacts(angle: .pi / 3), dt: 0.004)
        XCTAssertEqual(state.qd[0], worldFriction.x, accuracy: 2e-5)
        XCTAssertEqual(state.qd[1], worldFriction.y, accuracy: 2e-5)
        for axis in 0..<3 {
            XCTAssertEqual(state.qd[3 + axis], expectedAngular[axis], accuracy: 2e-5)
        }
        for mode in FPGSGPUSolveMode.allCases {
            let gpu = try FPGSMetalSolver(model: model, options: options, solveMode: mode)
            gpu.upload(initial)
            try gpu.run(steps: 1, dt: 0.004, contacts: contacts(angle: 0))
            let warm = gpu.bWarmStore.contents().assumingMemoryBound(to: Float.self)
            warm[base] = 1
            // Eigenvector sign can differ between compilers. Seed the same
            // physical wrench using this backend's actual initial basis.
            let jacobians = gpu.bRowJ.contents().assumingMemoryBound(to: Float.self)
            for axis in 1...4 {
                let j = jacobians + axis * gpu.rowStride
                warm[base + axis] = axis < 3
                    ? simd_dot(F3(j[0], j[1], j[2]), worldFriction)
                    : simd_dot(F3(j[3], j[4], j[5]), worldMoment)
            }
            try gpu.run(steps: 1, dt: 0.004, contacts: contacts(angle: .pi / 3))
            var actual = initial
            gpu.download(into: &actual)
            XCTAssertEqual(actual.qd[0], worldFriction.x, accuracy: 2e-5, mode.rawValue)
            XCTAssertEqual(actual.qd[1], worldFriction.y, accuracy: 2e-5, mode.rawValue)
            for axis in 0..<3 {
                XCTAssertEqual(actual.qd[3 + axis], expectedAngular[axis],
                               accuracy: 2e-5, mode.rawValue)
            }
        }
    }

    func testSerialSkipsColoredScratchAndModeChangesPreserveContacts() throws {
        let bodies = [Float(0), 0.5].map { x in
            FPGSSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1,
                                   at: F3(x, 0, 0.1))
        }
        let model = FPGSModel(articulations: bodies, worlds: 2)
        let gpu = try FPGSMetalSolver(model: model)
        let cpu = FPGSCPUSolver(model: model)
        var expected = FPGSState(model: model)
        gpu.upload(expected)
        XCTAssertEqual(gpu.bBodyRowJ.length, 16)
        for mode in [FPGSGPUSolveMode.serial, .colored, .serial, .colored] {
            gpu.solveMode = mode
            for _ in 0..<20 { try cpu.stepChecked(&expected, dt: 0.004) }
            try gpu.run(steps: 20, dt: 0.004)
            var actual = expected
            gpu.download(into: &actual)
            for d in actual.qd.indices {
                XCTAssertEqual(actual.qd[d], expected.qd[d], accuracy: 1e-3)
            }
            for q in actual.q.indices {
                XCTAssertEqual(actual.q[q], expected.q[q], accuracy: 1e-3)
            }
        }
        XCTAssertEqual(gpu.rowBlockDofs, 8)
        XCTAssertEqual(gpu.bRowJ.length, 2 * 64 * 16 * 4)
        XCTAssertEqual(gpu.bBodyRowJ.length, 2 * 64 * 16 * 4)
    }

    func testCompositeMassMatchesIndependentBodyEnergy() {
        var art = FPGSChainTests.freeBaseBiped()
        for j in art.joints.indices {
            art.joints[j].targetKe = 0
            art.joints[j].targetKd = 0
            art.joints[j].armature = 0
        }
        // Exercise branches, rotated anisotropic inertia, large offsets and
        // unequal masses. The independent reference sums body COM energies.
        art.bodies[3].mass = 700
        art.bodies[3].inertia = F3(2, 3, 4)
        art.joints[3].parentAnchor.position.x = 10
        var model = FPGSModel(articulations: [art], worlds: 1, gravity: .zero)
        model.authoredLinearDamping = 0.7
        var state = FPGSState(model: model)
        for d in state.qd.indices { state.qd[d] = sin(Float(d + 1)) * 3 }
        for q in 7..<state.q.count { state.q[q] = cos(Float(q)) }
        let cpu = FPGSCPUSolver(model: model)
        cpu.options.angularDamping = 0
        cpu.updateBodyMotion(state)
        for dt: Float in [0, 0.004] {
        cpu.inverseDynamics(state, dt: dt)
        cpu.computeTau(state, dt: dt)
        cpu.massMatrix()
        // dt=0 checks physical kinetic energy. With drag, the solver uses an
        // effective mass metric; derive its coefficient independently in Double.
        let x = Double(model.authoredLinearDamping) * Double(dt)
        let effectiveMass = Float(x == 0 ? 1 : x / -expm1(-x))
        var expected: Float = 0
        for b in model.bodyMass.indices {
            let v = cpu.bodyV[b]
            let vCom = v.lin + simd_cross(v.ang,
                cpu.bodyComWorld[b] - cpu.articulationOrigin[0])
            let wLocal = cpu.bodyQ[b].rotation.inverse.act(v.ang)
            expected += 0.5 * model.bodyMass[b] * effectiveMass
                * simd_length_squared(vCom)
                + 0.5 * simd_dot(wLocal, model.bodyInertia[b] * wLocal)
        }
        var actual: Float = 0
        for i in state.qd.indices {
            for j in state.qd.indices {
                actual += 0.5 * state.qd[i] * cpu.H[0][i * model.dofCount + j] * state.qd[j]
            }
        }
        XCTAssertEqual(actual, expected, accuracy: expected * 2e-5)
        }
    }

    func testRemoteSphericalRotorHasNoSpuriousGyroscopicTorque() throws {
        // The rotor spins about its own COM at the end of a massless fixed
        // offset. Offset length cannot change its force-free spin law.
        for offset: Float in [1, 10, 100] {
            let art = FPGSArticulation(
                bodies: [FPGSBody(mass: 1, inertia: F3(repeating: 1)),
                         FPGSBody(mass: 10, inertia: F3(repeating: 0.2))],
                joints: [FPGSJoint(type: .fixed, parent: -1, child: 0),
                         FPGSJoint(type: .ball, parent: 0, child: 1,
                            parentAnchor: Transform(position: F3(offset, 2 * offset, -offset),
                                                    rotation: Quat(real: 1, imag: .zero)))])
            let model = FPGSModel(articulations: [art], worlds: 1, gravity: .zero)
            var options = FPGSOptions()
            options.angularDamping = 0
            var initial = FPGSState(model: model)
            initial.qd = [50, -70, 100]
            var state = initial
            try FPGSCPUSolver(model: model, options: options).stepChecked(&state, dt: 0.004)
            for d in state.qd.indices {
                XCTAssertEqual(state.qd[d], initial.qd[d], accuracy: 1e-3, "CPU offset \(offset)")
            }
            let gpu = try FPGSMetalSolver(model: model, options: options)
            XCTAssertEqual(gpu.bBodyIs.length, model.bodyCount * 64)
            gpu.upload(initial)
            try gpu.run(steps: 1, dt: 0.004)
            gpu.download(into: &state)
            for d in state.qd.indices {
                XCTAssertEqual(state.qd[d], initial.qd[d], accuracy: 1e-3, "Metal offset \(offset)")
            }
            initial.qd = [0, 0, 0]
            initial.appliedTau[0] = 1
            state = initial
            try FPGSCPUSolver(model: model, options: options).stepChecked(&state, dt: 0.004)
            XCTAssertEqual(state.qd[0], 0.02, accuracy: 1e-5, "CPU torque at offset \(offset)")
            gpu.upload(initial)
            try gpu.run(steps: 1, dt: 0.004)
            gpu.download(into: &state)
            XCTAssertEqual(state.qd[0], 0.02, accuracy: 1e-5, "Metal torque at offset \(offset)")
        }
    }

    func testBoundedMotorRespectsVelocityLimitOnFirstKick() throws {
        let art = FPGSArticulation(
            bodies: [FPGSBody(mass: 1, inertia: F3(repeating: 0.2))],
            joints: [FPGSJoint(type: .prismatic, parent: -1, child: 0,
                targetKe: 10_000, targetKd: 100,
                effortLimit: 1000, velocityLimit: 0.2)])
        let model = FPGSModel(articulations: [art, art], worlds: 2, gravity: .zero)
        var initial = FPGSState(model: model)
        initial.targetPos = [1, -1, -1, 1]
        var state = initial
        try FPGSCPUSolver(model: model).stepChecked(&state, dt: 0.02)
        for dof in state.qd.indices {
            XCTAssertEqual(state.qd[dof], 0.2 * initial.targetPos[dof], accuracy: 1e-5)
        }
        for mode in FPGSGPUSolveMode.allCases {
            let gpu = try FPGSMetalSolver(model: model, solveMode: mode)
            gpu.upload(initial)
            try gpu.run(steps: 1, dt: 0.02)
            gpu.download(into: &state)
            for dof in state.qd.indices {
                XCTAssertEqual(state.qd[dof], 0.2 * initial.targetPos[dof], accuracy: 1e-5)
            }
        }
    }

    func testLoadedServosRespectEffortAndSettleByLoad() throws {
        let scene = Demos.actuatorLoad()
        let compiled = try FPGSSceneCompiler.compile(from: scene)
        let cpu = FPGSCPUSolver(model: compiled.model)
        var state = compiled.initialState
        let dt: Float = 1.0 / 240
        for _ in 0..<1200 { try cpu.stepChecked(&state, dt: dt) }
        XCTAssertLessThan(state.q[0], 0.12)
        XCTAssertGreaterThan(state.q[1], state.q[0] + 0.2)
        XCTAssertGreaterThan(state.q[2], state.q[1] + 0.1)
        let snapshot = cpu.debugSnapshot(state: state)
        let efforts = zip(snapshot.rowTypes, snapshot.positionImpulses)
            .filter { $0.0 == 8 }.map { abs($0.1 / dt) }
        XCTAssertEqual(efforts.count, 3)
        for (effort, limit) in zip(efforts, [Float(5), 40, 100]) {
            XCTAssertLessThanOrEqual(effort, limit + 1e-4)
        }
        for mode in FPGSGPUSolveMode.allCases {
            let gpu = try FPGSMetalSolver(model: compiled.model, solveMode: mode)
            gpu.upload(compiled.initialState)
            try gpu.run(steps: 1200, dt: dt)
            var gpuState = compiled.initialState
            gpu.download(into: &gpuState)
            for dof in state.qd.indices {
                XCTAssertEqual(gpuState.q[dof], state.q[dof], accuracy: 1e-3)
            }
        }
    }

    func testUnsaturatedBoundedDriveMatchesImplicitDrive() throws {
        func model(cap: Float) -> FPGSModel {
            FPGSModel(articulations: [FPGSArticulation(
                bodies: [FPGSBody(mass: 2, inertia: F3(repeating: 0.2))],
                joints: [FPGSJoint(type: .prismatic, parent: -1, child: 0,
                    targetKe: 20, targetKd: 2, effortLimit: cap)])],
                worlds: 1, gravity: .zero)
        }
        let bounded = model(cap: 100), unbounded = model(cap: .infinity)
        let cpu = FPGSCPUSolver(model: bounded)
        let reference = FPGSCPUSolver(model: unbounded)
        var state = FPGSState(model: bounded)
        state.targetPos[0] = 0.1
        state.targetVel[0] = 0.2
        var expected = state
        for _ in 0..<100 {
            try cpu.stepChecked(&state, dt: 0.004)
            reference.step(&expected, dt: 0.004)
        }
        XCTAssertEqual(state.q[0], expected.q[0], accuracy: 1e-5)
        XCTAssertEqual(state.qd[0], expected.qd[0], accuracy: 1e-5)
    }
    func testFiniteDriveEffortBoundsResistanceToExternalLoad() throws {
        for cap: Float in [0, 2] {
            let art = FPGSArticulation(
                bodies: [FPGSBody(mass: 2, inertia: F3(repeating: 0.2))],
                joints: [FPGSJoint(type: .prismatic, parent: -1, child: 0,
                    targetKe: 10_000, targetKd: 100, effortLimit: cap)])
            let model = FPGSModel(articulations: [art], worlds: 1, gravity: .zero)
            var initial = FPGSState(model: model)
            initial.appliedTau[0] = 100
            let dt: Float = 0.02
            let expectedVelocity = (100 - cap) * dt / 2
            var state = initial
            let cpu = FPGSCPUSolver(model: model)
            try cpu.stepChecked(&state, dt: dt)
            XCTAssertEqual(state.qd[0], expectedVelocity, accuracy: 1e-5)
            for mode in FPGSGPUSolveMode.allCases {
                let gpu = try FPGSMetalSolver(model: model, solveMode: mode)
                gpu.upload(initial)
                try gpu.run(steps: 1, dt: dt)
                gpu.download(into: &state)
                XCTAssertEqual(state.qd[0], expectedVelocity, accuracy: 1e-5)
            }
        }
    }
    func testExternalOnlyStorageIsBoundedAndMatchesCompatibleContacts() throws {
        var scene = PhysicsScene(name: "external-capacity")
        Demos.addGround(&scene)
        for index in 0..<128 {
            _ = scene.addBody(size: F3(repeating: 0.2), density: 1000,
                friction: 0.5, position: F3(Float(index) * 0.4, 0, 0.1))
        }
        let compiled = try FPGSSceneCompiler.compile(from: scene, worlds: 4)
        let capacity = FPGSCapacity(maxRowsPerWorld: 64,
                                    maxContactPairsPerWorld: 16)
        let cpu = FPGSCPUSolver(model: compiled.model, capacity: capacity,
                                contactStorage: .externalOnly)
        let metal = try FPGSMetalSolver(model: compiled.model, capacity: capacity,
                                        contactStorage: .externalOnly)
        XCTAssertTrue(cpu.pairBodyA.isEmpty)
        XCTAssertEqual(cpu.contactPairWarmCapacity, 64)
        XCTAssertEqual(metal.pairCount, 0)
        XCTAssertEqual(metal.warmPairCapacity, 64)
        XCTAssertEqual(metal.bStaged.length, 64 * 8 * 64)
        XCTAssertThrowsError(try metal.run(steps: 1, dt: 0.004))

        let small = try FPGSSceneCompiler.compile(
            from: FPGSSceneCompilerTests.demoScene())
        let fixture = FPGSCPUSolver(model: small.model)
        let production = FPGSCPUSolver(model: small.model,
                                       contactStorage: .externalOnly)
        let gpu = try FPGSMetalSolver(model: small.model,
                                       contactStorage: .externalOnly)
        var expected = small.initialState
        var actual = expected
        gpu.upload(actual)
        for _ in 0..<20 {
            let contacts = fixture.rigidContacts(for: expected, dt: 0.004)
            try fixture.step(&expected, contacts: contacts, dt: 0.004)
            try production.step(&actual, contacts: contacts, dt: 0.004)
            XCTAssertEqual(actual.q, expected.q)
            XCTAssertEqual(actual.qd, expected.qd)
            try gpu.run(steps: 1, dt: 0.004, contacts: contacts)
        }
        gpu.download(into: &actual)
        for dof in actual.qd.indices {
            XCTAssertEqual(actual.qd[dof], expected.qd[dof], accuracy: 5e-3)
        }
    }
    func testCheckedCPURejectsOverflowBeforeIntegrating() throws {
        let model = FPGSModel(articulations: [FPGSSystemTests.freeBox(
            half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1))], worlds: 1)
        var options = FPGSOptions()
        options.patchWrenchContacts = false
        let cpu = FPGSCPUSolver(model: model, options: options,
            capacity: FPGSCapacity(maxRowsPerWorld: 4))
        var state = FPGSState(model: model)
        let initial = state
        XCTAssertThrowsError(try cpu.stepChecked(&state, dt: 1.0 / 240)) { error in
            guard case FPGSStepError.rowCapacityExceeded = error else {
                return XCTFail("unexpected failure: \(error)")
            }
        }
        XCTAssertEqual(state.q, initial.q)
        XCTAssertEqual(state.qd, initial.qd)
    }

    func testMetalReportsEarlyOverflowEvenWhenFinalStepFits() throws {
        let model = FPGSModel(articulations: [FPGSSystemTests.freeBox(
            half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1))],
            worlds: 2, gravity: .zero)
        var options = FPGSOptions()
        options.patchWrenchContacts = false
        let metal = try FPGSMetalSolver(model: model, options: options,
            capacity: FPGSCapacity(maxRowsPerWorld: 4))
        var state = FPGSState(model: model)
        state.qd[2] = 10
        state.qd[8] = 10
        metal.upload(state)
        XCTAssertThrowsError(try metal.run(steps: 20, dt: 0.004)) { error in
            guard case FPGSMetalRunError.rowCapacityExceeded(let usage) = error else {
                return XCTFail("unexpected failure: \(error)")
            }
            XCTAssertTrue(usage.allSatisfy(\.overflowed))
        }
        XCTAssertTrue(metal.rowCapacityUsage.allSatisfy { !$0.overflowed },
                      "the final step must no longer expose the early overflow")
    }

    func testMetalReportsNonFiniteStateInRelease() throws {
        let model = FPGSModel(articulations: [FPGSSystemTests.freeBox(
            half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 1))], worlds: 1)
        let metal = try FPGSMetalSolver(model: model)
        var state = FPGSState(model: model)
        state.appliedTau[0] = .nan
        metal.upload(state)
        XCTAssertThrowsError(try metal.run(steps: 1, dt: 0.004)) { error in
            guard case FPGSMetalRunError.nonFiniteState(let worlds) = error else {
                return XCTFail("unexpected failure: \(error)")
            }
            XCTAssertEqual(worlds, [0])
        }
    }
    func testMassReuseRefreshesForChangedTimeStepAndStateUpload() throws {
        let art = FPGSArticulation(
            bodies: [FPGSBody(mass: 2, inertia: F3(repeating: 0.2))],
            joints: [FPGSJoint(type: .prismatic, parent: -1, child: 0,
                              targetKe: 1000, targetKd: 50)])
        var model = FPGSModel(articulations: [art], worlds: 1, gravity: .zero)
        model.authoredLinearDamping = 3
        var options = FPGSOptions()
        options.massMatrixInterval = 100
        let cpu = FPGSCPUSolver(model: model, options: options)
        let metal = try FPGSMetalSolver(model: model, options: options)
        var state = FPGSState(model: model)
        state.targetPos[0] = 1
        metal.upload(state)
        cpu.step(&state, dt: 0.001)
        try metal.run(steps: 1, dt: 0.001)
        var reference = state
        let fresh = FPGSCPUSolver(model: model)
        fresh.step(&reference, dt: 0.02)
        cpu.step(&state, dt: 0.02)
        XCTAssertEqual(state.qd[0], reference.qd[0], accuracy: 1e-5)
        try metal.run(steps: 1, dt: 0.02)
        metal.download(into: &state)
        XCTAssertEqual(state.qd[0], reference.qd[0], accuracy: 1e-5)

        // A pose upload changes the world inertia even if dt is unchanged.
        let body = FPGSBody(mass: 1, inertia: F3(0.1, 0.2, 0.3))
        let free = FPGSArticulation(bodies: [body],
            joints: [FPGSJoint(type: .free, parent: -1, child: 0)])
        let freeModel = FPGSModel(articulations: [free], worlds: 1, gravity: .zero)
        let gpu = try FPGSMetalSolver(model: freeModel, options: options)
        var edited = FPGSState(model: freeModel)
        gpu.upload(edited)
        try gpu.run(steps: 1, dt: 0.004)
        let rotation = Quat(angle: .pi / 2, axis: F3(0, 0, 1))
        for axis in 0..<4 { edited.q[3 + axis] = rotation.vector[axis] }
        edited.appliedTau[3] = 1
        var expected = edited
        FPGSCPUSolver(model: freeModel).step(&expected, dt: 0.004)
        gpu.upload(edited)
        try gpu.run(steps: 1, dt: 0.004)
        gpu.download(into: &edited)
        for dof in edited.qd.indices {
            XCTAssertEqual(edited.qd[dof], expected.qd[dof], accuracy: 1e-5)
        }
    }
    func testSpinFlightPreservesAuthoredSpinAndBallisticMotion() throws {
        let scene = Demos.spinFlight()
        let compiled = try FPGSSceneCompiler.compile(from: scene, worlds: 2)
        let cpu = FPGSCPUSolver(model: compiled.model)
        var state = compiled.initialState
        for world in 0..<2 {
            for lane in 0..<3 {
                XCTAssertEqual(state.qd[world * 18 + lane * 6 + 4],
                               Float(lane) * 50)
            }
        }
        for _ in 0..<120 { cpu.step(&state, dt: 1.0 / 240) }
        let poses = cpu.worldPoses(state)
        for body in 0..<6 {
            XCTAssertEqual(poses[body].position.x, 0, accuracy: 1e-3)
            XCTAssertEqual(poses[body].position.z, poses[0].position.z,
                           accuracy: 1e-3)
        }
        let avbd = try GPUSolver(scene: scene)
        XCTAssertEqual(avbd.bodyAngularVelocity(3), F3(0, 100, 0))
    }
    /// A spherical free body has no gyroscopic torque. Spin must neither
    /// bend its ballistic trajectory nor change its linear momentum.
    func testSpinningProjectilePreservesLinearMomentum() throws {
        let art = FPGSArticulation(
            bodies: [FPGSBody(mass: 2, inertia: F3(repeating: 0.2))],
            joints: [FPGSJoint(type: .free, parent: -1, child: 0)])
        var model = FPGSModel(articulations: [art], worlds: 1,
                              gravity: .zero)
        model.groundEnabled = false
        var options = FPGSOptions()
        options.angularDamping = 0
        var state = FPGSState(model: model)
        state.qd = [10, 2, -1, 0, 0, 100]
        let initial = state
        let dt: Float = 1.0 / 240
        let cpu = FPGSCPUSolver(model: model, options: options)
        for _ in 0..<240 { cpu.step(&state, dt: dt) }
        for axis in 0..<3 {
            XCTAssertEqual(state.qd[axis], initial.qd[axis], accuracy: 1e-3)
            XCTAssertEqual(state.q[axis], initial.qd[axis], accuracy: 1e-3)
        }
        let metal = try FPGSMetalSolver(model: model, options: options)
        metal.upload(initial)
        try metal.run(steps: 240, dt: dt)
        metal.download(into: &state)
        for axis in 0..<3 {
            XCTAssertEqual(state.qd[axis], initial.qd[axis], accuracy: 1e-3)
            XCTAssertEqual(state.q[axis], initial.qd[axis], accuracy: 1e-3)
        }
    }
}

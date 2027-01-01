// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Collision
import Metal
import Scene
@testable import Solver
import SolverTools
import XCTest
import simd

/// Tests for Metal pipeline specialization seams (`SteelMetalDynamicsEncoder`,
/// `SteelMetalFullStepEncoder`), automated `SolverTools` Metal codegen (`injectCompiledDynamics`,
/// `injectCompiledFullStep`), live-edit invalidation, and `RigidContactCustomNarrowPhase`
/// end-to-end integration with `SteelResidentSolver`.
final class MetalSpecializationTests: XCTestCase {
    private static let dt: Float = 1.0 / 120.0

    private final class FallbackDynamicsEncoder: SteelMetalDynamicsEncoder {
        let label = "fallback-dynamics"
        var callCount = 0
        func encodeDynamics(into encoder: MTLComputeCommandEncoder, context: SteelMetalDynamicsContext) throws -> Bool {
            _ = (encoder, context)
            callCount += 1
            return false
        }
    }

    private final class FallbackFullStepEncoder: SteelMetalFullStepEncoder {
        let label = "fallback-full-step"
        var callCount = 0
        func encodeFullStep(into command: MTLCommandBuffer, context: SteelMetalFullStepContext) throws -> Bool {
            _ = (command, context)
            callCount += 1
            return false
        }
    }

    private static func requireDevice() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal is unavailable")
        }
        return device
    }

    /// 2-link driven revolute arm + free box colliding with ground (contacts + PGS + drives).
    private static func contactArmAndBoxModel(worlds: Int) -> SteelModel {
        let arm = SteelArticulation(
            bodies: [
                SteelBody(mass: 1.5, inertia: F3(0.05, 0.06, 0.04), shape: .sphere(radius: 0.12), friction: 0.6),
                SteelBody(mass: 1.0, inertia: F3(0.03, 0.04, 0.03), shape: .sphere(radius: 0.12), friction: 0.6),
            ],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(0, 0, 0.55), rotation: Quat(real: 1, imag: .zero)),
                    childAnchor: Transform(position: F3(0, 0, 0.15), rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 1, 0), armature: 0.05, targetKe: 35, targetKd: 3.5),
                SteelJoint(
                    type: .revolute, parent: 0, child: 1,
                    parentAnchor: Transform(position: F3(0, 0, -0.20), rotation: Quat(real: 1, imag: .zero)),
                    childAnchor: Transform(position: F3(0, 0, 0.15), rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 1, 0), armature: 0.03, targetKe: 25, targetKd: 2.5),
            ])
        let box = SteelArticulation(
            bodies: [
                SteelBody(mass: 2.0, inertia: F3(0.02, 0.03, 0.04), shape: .box(F3(0.12, 0.10, 0.08)), friction: 0.6),
            ],
            joints: [
                SteelJoint(
                    type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(1.0, 0, 0.10), rotation: Quat(real: 1, imag: .zero)))
            ])
        return SteelModel(articulations: [arm, box], worlds: worlds)
    }

    /// Unconstrained model: 2-link driven pendulum + anisotropic spinning free rigid body.
    private static func unconstrainedModel(worlds: Int) -> SteelModel {
        let arm = SteelArticulation(
            bodies: [
                SteelBody(mass: 1.4, inertia: F3(0.05, 0.06, 0.04), shape: .none),
                SteelBody(mass: 0.9, inertia: F3(0.03, 0.04, 0.02), shape: .none),
            ],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(0, 0, 1.0), rotation: Quat(real: 1, imag: .zero)),
                    childAnchor: Transform(position: F3(0, 0, 0.2), rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 1, 0), armature: 0.04, targetKe: 30, targetKd: 2.0),
                SteelJoint(
                    type: .revolute, parent: 0, child: 1,
                    parentAnchor: Transform(position: F3(0, 0, -0.25), rotation: Quat(real: 1, imag: .zero)),
                    childAnchor: Transform(position: F3(0, 0, 0.15), rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 1, 0), armature: 0.02, targetKe: 18, targetKd: 1.5),
            ])
        let freeBody = SteelArticulation(
            bodies: [
                SteelBody(mass: 1.8, inertia: F3(0.02, 0.05, 0.09), shape: .none),
            ],
            joints: [
                SteelJoint(
                    type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(1.5, 0, 2.0), rotation: Quat(real: 1, imag: .zero)))
            ])
        var model = SteelModel(articulations: [arm, freeBody], worlds: worlds)
        model.groundEnabled = false
        return model
    }

    private static func diverseInitialState(_ model: SteelModel) -> SteelState {
        var state = SteelState(model: model)
        let nq = model.coordCount / model.worldCount
        let nd = model.dofCount / model.worldCount
        for w in 0..<model.worldCount {
            let phase = Float(w) * 0.15
            state.q[w * nq + 0] = 0.25 + 0.05 * sin(phase)
            state.q[w * nq + 1] = -0.35 + 0.06 * cos(phase)
            state.qd[w * nd + 0] = 0.4 * cos(phase)
            state.qd[w * nd + 1] = -0.3 * sin(phase)
            state.targetPos[w * nd + 0] = -0.2 + 0.05 * Float(w % 3)
            state.targetPos[w * nd + 1] = 0.35
            state.appliedTau[w * nd + 0] = 0.5
            // Free body initial linear + angular velocity (anisotropic spin exercises gyroscopic step).
            if nd >= 8 {
                state.qd[w * nd + 2] = 0.6 + 0.04 * Float(w)
                state.qd[w * nd + 5] = 2.0
                state.qd[w * nd + 6] = -1.5 + 0.1 * Float(w)
                state.qd[w * nd + 7] = 1.2
            }
        }
        return state
    }

    private static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var worst: Float = 0
        for i in a.indices {
            worst = max(worst, abs(a[i] - b[i]))
        }
        return worst
    }

    private static func readFloats(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let ptr = buffer.contents().assumingMemoryBound(to: Float.self)
        return (0..<count).map { ptr[$0] }
    }

    // MARK: - 1. Hook fallback & lifecycle

    func testCustomHooksReturningFalseFallBackCleanly() throws {
        _ = try Self.requireDevice()
        let model = Self.unconstrainedModel(worlds: 2)
        let initState = Self.diverseInitialState(model)

        let ref = try SteelResidentSolver(model: model, initialState: initState)
        let sim = try SteelResidentSolver(model: model, initialState: initState)

        let dynHook = FallbackDynamicsEncoder()
        let fullHook = FallbackFullStepEncoder()
        try sim.setSpecializationHooks(SteelMetalSpecializationHooks(
            dynamicsEncoder: dynHook,
            fullStepEncoder: fullHook,
            expectedModelRevision: sim.modelRevision,
            expectedDynamicsOptions: SteelMetalDynamicsOptionsStamp(options: sim.options)))

        try ref.run(steps: 5, dt: Self.dt)
        try sim.run(steps: 5, dt: Self.dt)

        XCTAssertEqual(fullHook.callCount, 1)
        XCTAssertEqual(dynHook.callCount, 5)
        XCTAssertFalse(sim.lastRunUsedSpecializedFullStep)
        XCTAssertFalse(sim.lastStepUsedSpecializedDynamics)

        var refOut = SteelState(model: model)
        var simOut = SteelState(model: model)
        try ref.download(into: &refOut)
        try sim.download(into: &simOut)
        XCTAssertEqual(refOut.q, simOut.q)
        XCTAssertEqual(refOut.qd, simOut.qd)

        try sim.setSpecializationHooks(nil)
        XCTAssertNil(sim.specializationHooks)
    }

    // MARK: - 2. Compiled dynamics parity with contacts, PGS, drives, and per-world gravity

    func testCompiledDynamicsParityWithContactsPGSAndPerWorldGravity() throws {
        _ = try Self.requireDevice()
        let worlds = 8
        let model = Self.contactArmAndBoxModel(worlds: worlds)
        let initState = Self.diverseInitialState(model)

        var options = SteelOptions()
        options.iterations = 12

        let ref = try SteelResidentSolver(model: model, initialState: initState, options: options)
        let spec = try SteelResidentSolver(model: model, initialState: initState, options: options)
        let cpu = SteelCPUSolver(model: model, options: options)
        var cpuState = initState

        let compiled = try spec.injectCompiledDynamics()
        XCTAssertGreaterThan(compiled.nodeCount, 0)
        XCTAssertTrue(compiled.metalSource.contains("kernel void steel_baked_dynamics"))

        // Apply distinct per-world gravities to verify runtime worldGravity buffer handling.
        let gravities = (0..<worlds).map { w in F3(0.2 * Float(w), -0.1 * Float(w), -9.81 + 0.3 * Float(w)) }
        try ref.setWorldGravity(gravities)
        try spec.setWorldGravity(gravities)
        try cpu.setWorldGravity(gravities)

        for _ in 0..<40 {
            try ref.run(steps: 1, dt: Self.dt)
            try spec.run(steps: 1, dt: Self.dt)
            try cpu.stepChecked(&cpuState, dt: Self.dt)
            XCTAssertTrue(spec.lastStepUsedSpecializedDynamics)
            XCTAssertFalse(spec.lastRunUsedSpecializedFullStep)
        }

        var refState = SteelState(model: model)
        var specState = SteelState(model: model)
        try ref.download(into: &refState)
        try spec.download(into: &specState)

        let gpuQDiff = Self.maxAbsDiff(refState.q, specState.q)
        let gpuQdDiff = Self.maxAbsDiff(refState.qd, specState.qd)
        XCTAssertLessThan(gpuQDiff, 1e-4, "compiled dynamics q must match generic Metal solver")
        XCTAssertLessThan(gpuQdDiff, 2e-4, "compiled dynamics qd must match generic Metal solver")

        let cpuQDiff = Self.maxAbsDiff(cpuState.q, specState.q)
        XCTAssertLessThan(cpuQDiff, 5e-4, "compiled dynamics q must match CPU reference")

        let refPos = Self.readFloats(ref.state.bodyPositions, count: model.bodyCount * 4)
        let specPos = Self.readFloats(spec.state.bodyPositions, count: model.bodyCount * 4)
        XCTAssertLessThan(Self.maxAbsDiff(refPos, specPos), 1e-4)
    }

    // MARK: - 3. Live model edit invalidation (no stale baked mass or joint parameters)

    func testCompiledDynamicsInvalidatesOnLiveMassAndJointEdits() throws {
        _ = try Self.requireDevice()
        let model = Self.contactArmAndBoxModel(worlds: 2)
        let initState = Self.diverseInitialState(model)

        let ref = try SteelResidentSolver(model: model, initialState: initState)
        let spec = try SteelResidentSolver(model: model, initialState: initState)

        _ = try spec.injectCompiledDynamics()
        try ref.run(steps: 5, dt: Self.dt)
        try spec.run(steps: 5, dt: Self.dt)
        XCTAssertTrue(spec.lastStepUsedSpecializedDynamics)

        // Live edit: double the free box's mass and inertia in world 0 & 1.
        let boxBodies = [2, 5]
        let revBefore = spec.modelRevision
        try ref.setBodyInertia(boxBodies, mass: 4.0, inertia: F3(0.04, 0.06, 0.08))
        try spec.setBodyInertia(boxBodies, mass: 4.0, inertia: F3(0.04, 0.06, 0.08))
        XCTAssertGreaterThan(spec.modelRevision, revBefore)

        // Stepping without re-injecting must automatically fall back to generic Metal dynamics.
        try ref.run(steps: 10, dt: Self.dt)
        try spec.run(steps: 10, dt: Self.dt)
        XCTAssertFalse(spec.lastStepUsedSpecializedDynamics,
                       "stale compiled dynamics must automatically invalidate after live inertia edit")

        var refState = SteelState(model: model)
        var specState = SteelState(model: model)
        try ref.download(into: &refState)
        try spec.download(into: &specState)
        XCTAssertLessThan(Self.maxAbsDiff(refState.q, specState.q), 1e-4)
        XCTAssertLessThan(Self.maxAbsDiff(refState.qd, specState.qd), 2.5e-4)

        // Re-injecting compiles the updated mass properties and resumes specialized execution.
        _ = try spec.injectCompiledDynamics()
        try ref.run(steps: 10, dt: Self.dt)
        try spec.run(steps: 10, dt: Self.dt)
        XCTAssertTrue(spec.lastStepUsedSpecializedDynamics)
        try ref.download(into: &refState)
        try spec.download(into: &specState)
        XCTAssertLessThan(Self.maxAbsDiff(refState.q, specState.q), 1e-4)
        XCTAssertLessThan(Self.maxAbsDiff(refState.qd, specState.qd), 2e-4)

        // Live joint DOF stiffness edit also invalidates automatically.
        let update = SteelJointDOFUpdate(stiffness: 60.0, damping: 5.0)
        try ref.updateJointDOFs([0, 8], update)
        try spec.updateJointDOFs([0, 8], update)
        try ref.run(steps: 5, dt: Self.dt)
        try spec.run(steps: 5, dt: Self.dt)
        XCTAssertFalse(spec.lastStepUsedSpecializedDynamics)
        try ref.download(into: &refState)
        try spec.download(into: &specState)
        XCTAssertLessThan(Self.maxAbsDiff(refState.q, specState.q), 1e-4)
    }

    // MARK: - 4. Compiled full-step multi-substep rollout parity, callbacks, poses, and invalidation

    func testCompiledFullStepMultiSubstepParityAndCallbacks() throws {
        let device = try Self.requireDevice()
        let worlds = 16
        let model = Self.unconstrainedModel(worlds: worlds)
        let initState = Self.diverseInitialState(model)

        let ref = try SteelResidentSolver(model: model, initialState: initState)
        let spec = try SteelResidentSolver(model: model, initialState: initState)

        let compiled = try spec.injectCompiledFullStep()
        XCTAssertGreaterThan(compiled.nodeCount, 0)
        XCTAssertTrue(compiled.metalSource.contains("kernel void steel_baked_full_step"))

        // Multi-substep fused rollout (4 substeps per GPU dispatch, 10 runs = 40 substeps).
        for _ in 0..<10 {
            try ref.run(steps: 4, dt: Self.dt)
            try spec.run(steps: 4, dt: Self.dt)
            XCTAssertTrue(spec.lastRunUsedSpecializedFullStep)
        }
        XCTAssertEqual(spec.stepCount, ref.stepCount)

        var refState = SteelState(model: model)
        var specState = SteelState(model: model)
        try ref.download(into: &refState)
        try spec.download(into: &specState)
        XCTAssertLessThan(Self.maxAbsDiff(refState.q, specState.q), 1e-4)
        XCTAssertLessThan(Self.maxAbsDiff(refState.qd, specState.qd), 2e-4)

        // Verify bodyTransforms, bodyPositions, bodyRotations, linkRotations are refreshed after full-step run.
        XCTAssertLessThan(
            Self.maxAbsDiff(
                Self.readFloats(ref.state.bodyTransforms, count: model.bodyCount * 8),
                Self.readFloats(spec.state.bodyTransforms, count: model.bodyCount * 8)),
            1e-4)
        XCTAssertLessThan(
            Self.maxAbsDiff(
                Self.readFloats(ref.state.bodyPositions, count: model.bodyCount * 4),
                Self.readFloats(spec.state.bodyPositions, count: model.bodyCount * 4)),
            1e-4)
        XCTAssertLessThan(
            Self.maxAbsDiff(
                Self.readFloats(ref.state.bodyRotations, count: model.bodyCount * 4),
                Self.readFloats(spec.state.bodyRotations, count: model.bodyCount * 4)),
            1e-4)

        // Verify per-step callbacks + resetMask work with compiled full-step encoder.
        var maskWords = [UInt32](repeating: 0, count: worlds)
        maskWords[3] = 1
        let maskRef = device.makeBuffer(bytes: maskWords, length: worlds * 4, options: .storageModeShared)!
        let maskSpec = device.makeBuffer(bytes: maskWords, length: worlds * 4, options: .storageModeShared)!
        var afterCalls = 0
        try ref.run(steps: 3, dt: Self.dt, resetMask: maskRef, afterStep: { _, _, _ in })
        try spec.run(steps: 3, dt: Self.dt, resetMask: maskSpec, afterStep: { _, _, _ in afterCalls += 1 })
        XCTAssertEqual(afterCalls, 3)
        XCTAssertTrue(spec.lastRunUsedSpecializedFullStep)
        try ref.download(into: &refState)
        try spec.download(into: &specState)
        XCTAssertLessThan(Self.maxAbsDiff(refState.q, specState.q), 1e-4)
        XCTAssertLessThan(Self.maxAbsDiff(refState.qd, specState.qd), 2e-4)

        // Live edit automatically invalidates compiled full-step kernel.
        try ref.setBodyInertia(Array(stride(from: 2, to: model.bodyCount, by: 3)), mass: 3.6, inertia: F3(0.04, 0.10, 0.18))
        try spec.setBodyInertia(Array(stride(from: 2, to: model.bodyCount, by: 3)), mass: 3.6, inertia: F3(0.04, 0.10, 0.18))
        try ref.run(steps: 4, dt: Self.dt)
        try spec.run(steps: 4, dt: Self.dt)
        XCTAssertFalse(spec.lastRunUsedSpecializedFullStep)
        try ref.download(into: &refState)
        try spec.download(into: &specState)
        XCTAssertLessThan(Self.maxAbsDiff(refState.q, specState.q), 1e-4)
    }

    // MARK: - 5. Full-step codegen rejects constrained models cleanly

    func testCompiledFullStepRejectsConstrainedModels() throws {
        let device = try Self.requireDevice()
        let groundModel = Self.contactArmAndBoxModel(worlds: 1)
        XCTAssertThrowsError(try SteelMetalCodegen.compileFullStepEncoder(for: groundModel, device: device))

        var limited = Self.unconstrainedModel(worlds: 1)
        limited.limitLower[0] = -0.5
        limited.limitUpper[0] = 0.5
        XCTAssertThrowsError(try SteelMetalCodegen.compileFullStepEncoder(for: limited, device: device))
    }

    // MARK: - 6. End-to-end RigidContactCustomNarrowPhase inside SteelResidentSolver

    func testCustomNarrowPhaseEndToEndWithSteelResidentSolver() throws {
        _ = try Self.requireDevice()
        var scene = PhysicsScene(name: "custom-narrowphase-resident")
        _ = scene.addBody(size: F3(4, 4, 0.2), density: 0, friction: 0.5, position: F3(0, 0, -0.1))
        _ = scene.addSphere(diameter: 0.3, density: 200, friction: 0.5, position: F3(0, 0, 0.17))
        _ = scene.addSphere(diameter: 0.3, density: 200, friction: 0.5, position: F3(0.02, 0, 0.49))

        let compiled = try SteelSceneCompiler.compile(from: scene, worlds: 2)
        let binding = try RigidContactBinding(
            template: scene, bodyOfSolverBody: compiled.bodyMap.sceneBodyOfSteelBody, worlds: 2)

        let customSphere = RigidContactCustomNarrowPhase(
            id: "resident-analytic-sphere-sphere",
            metalSource: """
                inline bool steel_custom_is_pair(
                    uint2 pair, uint stA, uint stB,
                    device const float4* records,
                    device const uint* colliderHulls,
                    device const uint4* hulls
                ) {
                    (void)pair; (void)records; (void)colliderHulls; (void)hulls;
                    return stA == SHAPE_SPHERE && stB == SHAPE_SPHERE;
                }

                inline void steel_custom_collide_pair(
                    thread SerialPairScene& scene,
                    uint2 pair, uint stA, uint stB,
                    thread const NPPair& p,
                    device const float4* records,
                    device const uint* colliderHulls,
                    device const uint4* hulls,
                    device const float4* vertices
                ) {
                    (void)stA; (void)stB; (void)records; (void)colliderHulls; (void)hulls; (void)vertices;
                    const float rA = 0.5f * p.shapeA.x;
                    const float rB = 0.5f * p.shapeB.x;
                    const float3 delta = p.centerB - p.centerA;
                    const float d2 = dot(delta, delta);
                    const float d = sqrt(max(d2, 1e-12f));
                    const float3 n = d2 > 1e-12f ? (delta / d) : float3(0.0f, 0.0f, 1.0f);
                    const float phi = d - (rA + rB);
                    const float3 mid = 0.5f * ((p.centerA + n * rA) + (p.centerB - n * rB));
                    scene.emit(pair.x, pair.y, mid, n, phi, 0x51EE7009u);
                }
                """)

        let genericProducer = try binding.makeGPUProducer()
        let customProducer = try binding.makeGPUProducer(customNarrowPhase: customSphere)

        let capacity = SteelCapacity(maxRowsPerWorld: 128, maxContactPairsPerWorld: 32)
        let ref = try SteelResidentSolver(
            model: compiled.model, initialState: compiled.initialState,
            producer: genericProducer, bodyTargets: binding.bodyTargets,
            worldOrigins: binding.worldOrigins, capacity: capacity)
        let spec = try SteelResidentSolver(
            model: compiled.model, initialState: compiled.initialState,
            producer: customProducer, bodyTargets: binding.bodyTargets,
            worldOrigins: binding.worldOrigins, capacity: capacity)

        try ref.run(steps: 60, dt: Self.dt)
        try spec.run(steps: 60, dt: Self.dt)

        var refState = SteelState(model: compiled.model)
        var specState = SteelState(model: compiled.model)
        try ref.download(into: &refState)
        try spec.download(into: &specState)
        XCTAssertLessThan(Self.maxAbsDiff(refState.q, specState.q), 1e-4)
        XCTAssertLessThan(Self.maxAbsDiff(refState.qd, specState.qd), 2e-4)
    }

    // MARK: - 7. Review regression tests: resetMask fallback, body wrenches, observables, & multi-world validation

    func testFullStepFallbackPreservesResetMaskWithoutDoubleReset() throws {
        let device = try Self.requireDevice()
        let worlds = 4
        let model = Self.unconstrainedModel(worlds: worlds)
        let initState = Self.diverseInitialState(model)

        let ref = try SteelResidentSolver(model: model, initialState: initState)
        let spec = try SteelResidentSolver(model: model, initialState: initState)

        // Advance both solvers away from initial state first.
        try ref.run(steps: 10, dt: Self.dt)
        try spec.run(steps: 10, dt: Self.dt)

        let fullHook = FallbackFullStepEncoder()
        try spec.setSpecializationHooks(SteelMetalSpecializationHooks(
            fullStepEncoder: fullHook,
            expectedModelRevision: spec.modelRevision,
            expectedDynamicsOptions: SteelMetalDynamicsOptionsStamp(options: spec.options)))

        // Reset world 1 via resetMask while full-step hook declines (returns false).
        var maskWords: [UInt32] = [0, 1, 0, 0]
        let maskRef = device.makeBuffer(bytes: &maskWords, length: worlds * 4, options: .storageModeShared)!
        let maskSpec = device.makeBuffer(bytes: &maskWords, length: worlds * 4, options: .storageModeShared)!

        try ref.run(steps: 1, dt: Self.dt, resetMask: maskRef)
        try spec.run(steps: 1, dt: Self.dt, resetMask: maskSpec)

        // 1-step fallback must not invoke the same full-step hook twice.
        XCTAssertEqual(fullHook.callCount, 1)
        XCTAssertFalse(spec.lastRunUsedSpecializedFullStep)

        var refState = SteelState(model: model)
        var specState = SteelState(model: model)
        try ref.download(into: &refState)
        try spec.download(into: &specState)
        XCTAssertEqual(refState.q, specState.q)
        XCTAssertEqual(refState.qd, specState.qd)
    }

    func testFullStepFallsBackWhenBodyWrenchesActive() throws {
        _ = try Self.requireDevice()
        let model = Self.unconstrainedModel(worlds: 2)
        let initState = Self.diverseInitialState(model)

        let ref = try SteelResidentSolver(model: model, initialState: initState)
        let spec = try SteelResidentSolver(model: model, initialState: initState)
        _ = try spec.injectCompiledFullStep()

        // Sanity: without wrenches, compiled full step runs.
        try ref.run(steps: 2, dt: Self.dt)
        try spec.run(steps: 2, dt: Self.dt)
        XCTAssertTrue(spec.lastRunUsedSpecializedFullStep)

        // Apply external body force via bodyWrenchControl -> full-step must fall back cleanly.
        let (refBuf, refOff) = ref.bodyWrenchControl()
        let (specBuf, specOff) = spec.bodyWrenchControl()
        let refPtr = refBuf.contents().advanced(by: refOff).assumingMemoryBound(to: Float.self)
        let specPtr = specBuf.contents().advanced(by: specOff).assumingMemoryBound(to: Float.self)
        // Free body is body 2 (world 0) and body 5 (world 1).
        for b in [2, 5] {
            refPtr[b * 6 + 0] = 25.0
            refPtr[b * 6 + 4] = 3.0
            specPtr[b * 6 + 0] = 25.0
            specPtr[b * 6 + 4] = 3.0
        }

        try ref.run(steps: 10, dt: Self.dt)
        try spec.run(steps: 10, dt: Self.dt)
        XCTAssertFalse(spec.lastRunUsedSpecializedFullStep,
                       "compiled full-step must fall back when external body wrenches are active")

        var refState = SteelState(model: model)
        var specState = SteelState(model: model)
        try ref.download(into: &refState)
        try spec.download(into: &specState)
        XCTAssertLessThan(Self.maxAbsDiff(refState.q, specState.q), 1e-4)
        XCTAssertLessThan(Self.maxAbsDiff(refState.qd, specState.qd), 2e-4)
    }

    func testCodegenValidationCoversAllWorldsAndPerArticulationGravity() throws {
        let device = try Self.requireDevice()

        // 1. Single-world scene with distinct per-articulation gravities must be rejected.
        var mixedArtGrav = Self.unconstrainedModel(worlds: 1)
        mixedArtGrav.articulationGravities = [F3(0, 0, -9.81), F3(0, 0, -1.62)]
        XCTAssertThrowsError(try SteelMetalCodegen.compileDynamicsEncoder(for: mixedArtGrav, device: device))

        // 2. When tracing world 1, differences in world 0 must still be caught.
        var diffWorld0 = Self.unconstrainedModel(worlds: 2)
        diffWorld0.bodyMass[0] *= 2.0
        XCTAssertThrowsError(
            try SteelMetalCodegen.compileDynamicsEncoder(for: diffWorld0, device: device, world: 1))

        // 3. Full-step validation must reject a joint limit that exists only in world 1.
        var limitWorld1 = Self.unconstrainedModel(worlds: 2)
        let nd = limitWorld1.dofCount / 2
        limitWorld1.limitLower[nd] = -0.5
        limitWorld1.limitUpper[nd] = 0.5
        XCTAssertThrowsError(
            try SteelMetalCodegen.compileFullStepEncoder(for: limitWorld1, device: device, world: 0))

        // 4. Compiled dynamics with contact-force observables matches generic Metal.
        let contactModel = Self.contactArmAndBoxModel(worlds: 2)
        let contactInit = Self.diverseInitialState(contactModel)
        var obsOptions = SteelOptions()
        obsOptions.observables = [.contactForce]
        let refObs = try SteelResidentSolver(
            model: contactModel, initialState: contactInit, options: obsOptions)
        let specObs = try SteelResidentSolver(
            model: contactModel, initialState: contactInit, options: obsOptions)
        _ = try specObs.injectCompiledDynamics()
        try refObs.run(steps: 10, dt: Self.dt)
        try specObs.run(steps: 10, dt: Self.dt)
        XCTAssertTrue(specObs.lastStepUsedSpecializedDynamics)
        let refContacts = try refObs.contactForces()
        let specContacts = try specObs.contactForces()
        XCTAssertEqual(refContacts.count, specContacts.count)
        XCTAssertGreaterThan(refContacts.count, 0)
        for (a, b) in zip(refContacts, specContacts) {
            XCTAssertLessThan(simd_length(a.wrench.force - b.wrench.force), 5e-2)
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
@testable import Solver
@testable import SolverTools
import XCTest
import simd

final class SteelMetalCompilerTests: XCTestCase {
    private func makeConstrainedChainModel(worlds: Int, groundEnabled: Bool) -> SteelModel {
        let nb = 4
        var bodies: [SteelBody] = []
        var joints: [SteelJoint] = []
        for i in 0..<nb {
            let radius: Float = groundEnabled ? 0.08 : 0
            bodies.append(SteelBody(
                mass: 1.2 - Float(i) * 0.15,
                inertia: F3(0.05, 0.06, 0.04),
                com: F3(0, 0, -0.15),
                shape: groundEnabled ? .sphere(radius: radius) : .none))
            var j = SteelJoint(
                type: .revolute,
                parent: Int32(i == 0 ? -1 : i - 1),
                child: Int32(i),
                parentAnchor: Transform(
                    position: i == 0 ? F3(0, 0, 1.5) : F3(0, 0, -0.32),
                    rotation: Quat(real: 1, imag: .zero)),
                axis: i % 2 == 0 ? F3(0, 1, 0) : F3(1, 0, 0),
                armature: 0.02)
            j.targetKe = 120
            j.targetKd = 12
            j.effortLimit = 8.0
            j.velocityLimit = 4.0
            j.limitLower = -1.2
            j.limitUpper = 1.2
            j.passiveDamping = 0.2
            joints.append(j)
        }
        let art = SteelArticulation(bodies: bodies, joints: joints)
        var model = SteelModel(articulations: [art], worlds: worlds, gravity: F3(0, 0, -9.81))
        model.groundEnabled = groundEnabled
        for w in 0..<worlds {
            let q0 = Int(model.worldCoordStart[w])
            let d0 = Int(model.worldDofStart[w])
            for k in 0..<nb {
                let phase = Float(w + 1) * 0.07 + Float(k) * 0.15
                model.initialQ[q0 + k] = 0.25 * sin(phase)
                model.initialQd[d0 + k] = 0.4 * cos(phase)
                model.initialTargetPos[d0 + k] = -0.2 * sin(phase)
            }
        }
        return model
    }

    private func makeFreeBipedModel(worlds: Int, groundEnabled: Bool) -> SteelModel {
        // 12-DOF free-base biped (6 free root + 2 legs x 3 revolute) with non-overlapping shapes
        // so ground impact exercises real multi-contact articulated response without initial self-penetration.
        let bodies: [SteelBody] = [
            SteelBody(mass: 4.0, inertia: F3(0.08, 0.06, 0.05), shape: .box(F3(0.10, 0.08, 0.06))),
            SteelBody(mass: 1.4, inertia: F3(0.03, 0.03, 0.01), com: F3(0, 0, -0.18), shape: .none),
            SteelBody(mass: 1.0, inertia: F3(0.02, 0.02, 0.01), com: F3(0, 0, -0.16), shape: .sphere(radius: 0.045)),
            SteelBody(mass: 0.5, inertia: F3(0.008, 0.008, 0.005), shape: .sphere(radius: 0.06)),
            SteelBody(mass: 1.4, inertia: F3(0.03, 0.03, 0.01), com: F3(0, 0, -0.18), shape: .none),
            SteelBody(mass: 1.0, inertia: F3(0.02, 0.02, 0.01), com: F3(0, 0, -0.16), shape: .sphere(radius: 0.045)),
            SteelBody(mass: 0.5, inertia: F3(0.008, 0.008, 0.005), shape: .sphere(radius: 0.06)),
        ]
        func rev(_ parent: Int32, _ child: Int32, _ pos: F3, _ axis: F3) -> SteelJoint {
            var j = SteelJoint(
                type: .revolute,
                parent: parent,
                child: child,
                parentAnchor: Transform(position: pos, rotation: Quat(real: 1, imag: .zero)),
                axis: axis,
                armature: 0.02)
            j.targetKe = 80
            j.targetKd = 6
            j.effortLimit = 25
            j.limitLower = -1.4
            j.limitUpper = 1.4
            return j
        }
        let joints: [SteelJoint] = [
            SteelJoint(type: .free, parent: -1, child: 0),
            rev(0, 1, F3(0, 0.10, -0.12), F3(0, 1, 0)),
            rev(1, 2, F3(0, 0, -0.35), F3(0, 1, 0)),
            rev(2, 3, F3(0, 0, -0.32), F3(0, 1, 0)),
            rev(0, 4, F3(0, -0.10, -0.12), F3(0, 1, 0)),
            rev(4, 5, F3(0, 0, -0.35), F3(0, 1, 0)),
            rev(5, 6, F3(0, 0, -0.32), F3(0, 1, 0)),
        ]
        var model = SteelModel(articulations: [SteelArticulation(bodies: bodies, joints: joints)], worlds: worlds)
        model.groundEnabled = groundEnabled
        for w in 0..<worlds {
            let q0 = Int(model.worldCoordStart[w])
            let d0 = Int(model.worldDofStart[w])
            model.initialQ[q0 + 2] = 0.88 + Float(w % 4) * 0.03
            model.initialQ[q0 + 7] = 0.15 * sin(Float(w + 1))
            model.initialQ[q0 + 8] = -0.30
            model.initialQ[q0 + 10] = -0.15 * sin(Float(w + 1))
            model.initialQ[q0 + 11] = -0.25
            model.initialQd[d0 + 0] = 0.15 * Float(w % 3)
        }
        return model
    }

    private func make30DofBranchedTreeModel() -> SteelModel {
        // 6-DOF free base + 4 limbs x 6 revolute joints = 30 DOFs
        var bodies: [SteelBody] = [
            SteelBody(mass: 5.0, inertia: F3(0.12, 0.10, 0.08), shape: .none),
        ]
        var joints: [SteelJoint] = [
            SteelJoint(type: .free, parent: -1, child: 0),
        ]
        let anchors: [F3] = [
            F3(0.15, 0.15, 0), F3(0.15, -0.15, 0), F3(-0.15, 0.15, 0), F3(-0.15, -0.15, 0),
        ]
        for limb in 0..<4 {
            var parent: Int32 = 0
            for seg in 0..<6 {
                let child = Int32(bodies.count)
                bodies.append(SteelBody(
                    mass: 0.7,
                    inertia: F3(0.015, 0.015, 0.01),
                    com: F3(0, 0, -0.12),
                    shape: .none))
                var j = SteelJoint(
                    type: .revolute,
                    parent: parent,
                    child: child,
                    parentAnchor: Transform(
                        position: seg == 0 ? anchors[limb] : F3(0, 0, -0.22),
                        rotation: Quat(real: 1, imag: .zero)),
                    axis: seg % 2 == 0 ? F3(0, 1, 0) : F3(1, 0, 0),
                    armature: 0.01)
                j.passiveDamping = 0.1
                joints.append(j)
                parent = child
            }
        }
        var model = SteelModel(articulations: [SteelArticulation(bodies: bodies, joints: joints)], worlds: 1)
        model.groundEnabled = false
        model.initialQ[2] = 1.5
        return model
    }

    private func maxDiff(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).reduce(0) { max($0, abs($1.0 - $1.1)) }
    }

    func testFullStepCompileParityAndRolledPGS() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let model = makeConstrainedChainModel(worlds: 16, groundEnabled: false)
        var opt = SteelOptions()
        opt.iterations = 10

        let refSolver = try SteelMetalSolver(model: model, options: opt)
        let compiledSolver = try SteelMetalSolver(model: model, options: opt)
        let cpuSolver = SteelCPUSolver(model: model, options: opt)

        let cache = SteelMetalBinaryCache()
        let report = try compiledSolver.compile(options: SteelCompilationOptions(
            mode: .automatic,
            verifyOnFirstBake: true,
            verifyTolerance: 1e-3,
            verifySteps: 2,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            useLoopRolledPGS: true,
            binaryCache: cache))

        XCTAssertEqual(report.strategy, .fullStep1TPerWorld)
        XCTAssertTrue(report.injected)
        XCTAssertEqual(report.verificationPassed, true)
        XCTAssertLessThan(report.verificationMaxError ?? 1, 1e-4)
        XCTAssertGreaterThanOrEqual(report.stats?.loopCount ?? 0, 1, "Expected rolled TraceLoop for PGS sweeps")

        let dt: Float = 1.0 / 240.0
        var cpuState = SteelState(model: model)
        refSolver.upload(cpuState, resetSolverHistory: true)
        compiledSolver.upload(cpuState, resetSolverHistory: true)

        for _ in 0..<10 {
            try refSolver.run(steps: 4, dt: dt)
            try compiledSolver.run(steps: 4, dt: dt)
            XCTAssertTrue(compiledSolver.lastRunUsedSpecializedFullStep)
            XCTAssertFalse(compiledSolver.lastStepUsedSpecializedDynamics)
            for _ in 0..<4 { try cpuSolver.stepChecked(&cpuState, dt: dt) }
        }

        var refState = SteelState(model: model)
        var compState = SteelState(model: model)
        refSolver.download(into: &refState)
        compiledSolver.download(into: &compState)

        let qDiffMetal = maxDiff(compState.q, refState.q)
        let qdDiffMetal = maxDiff(compState.qd, refState.qd)
        let qDiffCPU = maxDiff(compState.q, cpuState.q)
        let qdDiffCPU = maxDiff(compState.qd, cpuState.qd)
        XCTAssertLessThan(qDiffMetal, 2e-4, "Compiled full-step q diverged from SteelMetalSolver: \(qDiffMetal)")
        XCTAssertLessThan(qdDiffMetal, 5e-4, "Compiled full-step qd diverged from SteelMetalSolver: \(qdDiffMetal)")
        XCTAssertLessThan(qDiffCPU, 2e-4, "Compiled full-step q diverged from SteelCPUSolver: \(qDiffCPU)")
        XCTAssertLessThan(qdDiffCPU, 5e-4, "Compiled full-step qd diverged from SteelCPUSolver: \(qdDiffCPU)")
    }

    func testDynamicsStageDropInWithGroundContacts() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-dyn-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let model = makeFreeBipedModel(worlds: 16, groundEnabled: true)
        var opt = SteelOptions()
        opt.iterations = 8

        let refSolver = try SteelMetalSolver(model: model, options: opt)
        let compiledSolver = try SteelMetalSolver(model: model, options: opt)

        let cache = SteelMetalBinaryCache()
        let report = try compiledSolver.compile(options: SteelCompilationOptions(
            mode: .automatic,
            verifyOnFirstBake: true,
            verifyTolerance: 1e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))

        XCTAssertEqual(report.strategy, .dynamicsStage1TPerWorld)
        XCTAssertTrue(report.injected)
        XCTAssertEqual(report.verificationPassed, true)
        XCTAssertLessThan(report.verificationMaxError ?? 1, 1e-4)

        let st0 = SteelState(model: model)
        refSolver.upload(st0, resetSolverHistory: true)
        compiledSolver.upload(st0, resetSolverHistory: true)

        let dt: Float = 1.0 / 240.0
        for _ in 0..<15 {
            try refSolver.run(steps: 4, dt: dt)
            try compiledSolver.run(steps: 4, dt: dt)
            XCTAssertTrue(compiledSolver.lastStepUsedSpecializedDynamics)
            XCTAssertFalse(compiledSolver.lastRunUsedSpecializedFullStep)
        }

        var refState = SteelState(model: model)
        var compState = SteelState(model: model)
        refSolver.download(into: &refState)
        compiledSolver.download(into: &compState)

        let qDiff = maxDiff(compState.q, refState.q)
        let qdDiff = maxDiff(compState.qd, refState.qd)
        XCTAssertLessThan(qDiff, 2e-3, "Drop-in dynamics q diverged under ground impact: \(qDiff)")
        XCTAssertLessThan(qdDiff, 5e-3, "Drop-in dynamics qd diverged under ground impact: \(qdDiff)")
    }

    func testMTLBinaryArchivePersistentCacheHit() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-cache-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let model = makeConstrainedChainModel(worlds: 8, groundEnabled: false)
        let solver = try SteelMetalSolver(model: model, options: SteelOptions())

        // 1. Cold compile populates both memory cache and on-disk MTLBinaryArchive.
        let cache1 = SteelMetalBinaryCache()
        let r1 = try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep, verifyOnFirstBake: false, cacheDirectory: tempDir, binaryCache: cache1))
        XCTAssertTrue(r1.injected)
        XCTAssertFalse(r1.fromMemoryCache)
        XCTAssertFalse(r1.fromBinaryArchive)
        XCTAssertEqual(cache1.coldCompiles, 1)

        // 2. Second compile on same cache hits in-memory PSO (~microseconds).
        let r2 = try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep, verifyOnFirstBake: false, cacheDirectory: tempDir, binaryCache: cache1))
        XCTAssertTrue(r2.fromMemoryCache)
        XCTAssertEqual(cache1.memoryHits, 1)

        // 3. Fresh cache instance (simulating new process) loads compiled GPU ISA from MTLBinaryArchive.
        let cache2 = SteelMetalBinaryCache()
        let r3 = try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep, verifyOnFirstBake: false, cacheDirectory: tempDir, binaryCache: cache2))
        XCTAssertFalse(r3.fromMemoryCache)
        XCTAssertTrue(r3.fromBinaryArchive, "Expected MTLBinaryArchive disk cache hit on fresh cache instance")
        XCTAssertEqual(cache2.archiveHits, 1)
    }

    func testLiveModelEditInvalidatesCompiledHook() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-inval-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        var model = SteelModel(
            articulations: [SteelArticulation(
                bodies: [SteelBody(mass: 1.0, inertia: F3(0.02, 0.02, 0.02), shape: .none)],
                joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))])],
            worlds: 4,
            gravity: .zero)
        model.groundEnabled = false

        let solver = try SteelMetalSolver(model: model, options: SteelOptions())
        let cache = SteelMetalBinaryCache()
        let report = try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep, verifyOnFirstBake: true, cacheDirectory: tempDir, binaryCache: cache))
        XCTAssertTrue(report.injected)

        // Double body mass live on the GPU solver -> modelRevision increments -> compiled hook falls back!
        let diagI = simd_float3x3(diagonal: F3(0.04, 0.04, 0.04))
        try solver.setBodyMassProperties(
            Array(0..<4),
            SteelMassPropertiesUpdate(mass: 2.0, com: .zero, inertia: diagI))

        var st = SteelState(model: solver.model)
        for w in 0..<4 { st.appliedTau[w] = 10.0 }
        solver.upload(st, resetSolverHistory: true)
        try solver.run(steps: 1, dt: 0.01)
        solver.download(into: &st)

        // F = 10 N, m = 2 kg, dt = 0.01 s -> v = 0.05 m/s (stale baked m=1 kg would give 0.10 m/s!)
        for w in 0..<4 {
            XCTAssertEqual(st.qd[w], 0.05, accuracy: 1e-4, "Stale baked mass was used after live model edit!")
        }
    }

    func testDifferentialVerificationGateRejectsFailure() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-gate-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let model = makeConstrainedChainModel(worlds: 4, groundEnabled: false)
        let solver = try SteelMetalSolver(model: model, options: SteelOptions())
        let cache = SteelMetalBinaryCache()

        // Impossible negative tolerance forces verification gate failure -> safe fallback.
        let rFallback = try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            verifyOnFirstBake: true,
            verifyTolerance: -1.0,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: true,
            binaryCache: cache))
        XCTAssertFalse(rFallback.injected)
        XCTAssertEqual(rFallback.verificationPassed, false)
        XCTAssertNil(solver.compiledFullStepHook)

        // With fallback disabled, verification failure throws SteelCompilationError.verificationFailed.
        XCTAssertThrowsError(try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            verifyOnFirstBake: true,
            verifyTolerance: -1.0,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache)))

        // Transactional swap: a throwing compile() must preserve an existing active compiled hook.
        let rGood = try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            verifyOnFirstBake: true,
            verifyTolerance: 1e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertTrue(rGood.injected)
        XCTAssertNotNil(solver.compiledFullStepHook)
        XCTAssertThrowsError(try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            verifyOnFirstBake: true,
            verifyTolerance: -1.0,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache)))
        XCTAssertNotNil(solver.compiledFullStepHook, "Throwing compile() must not clear prior active hook")
    }

    func testFullStepWithMassMatrixIntervalFallbackDoesNotExplode() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-mmi-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let model = makeConstrainedChainModel(worlds: 4, groundEnabled: false)
        let cache = SteelMetalBinaryCache()

        // 1. Models constructed with massMatrixInterval > 1 are rejected uniformly across both
        //    .fullStep and .dynamicsStage (falling back cleanly in .automatic).
        var deferredOpt = SteelOptions()
        deferredOpt.iterations = 10
        deferredOpt.massMatrixInterval = 4
        let deferredSolver = try SteelMetalSolver(model: model, options: deferredOpt)
        let deferredAuto = try deferredSolver.compile(options: SteelCompilationOptions(
            mode: .automatic, cacheDirectory: tempDir, binaryCache: cache))
        XCTAssertEqual(deferredAuto.strategy, .fallbackGeneral)
        XCTAssertFalse(deferredAuto.injected)
        XCTAssertThrowsError(try deferredSolver.compile(options: SteelCompilationOptions(
            mode: .fullStep, cacheDirectory: tempDir, binaryCache: cache)))
        XCTAssertThrowsError(try deferredSolver.compile(options: SteelCompilationOptions(
            mode: .dynamicsStage, cacheDirectory: tempDir, binaryCache: cache)))

        // 2. Compiling with massMatrixInterval == 1, running 1 compiled full-step, then mutating
        //    massMatrixInterval = 4 invalidates the hook; massFactorTimeStep = nil ensures the
        //    general solver refreshes bL cleanly instead of dividing by zero on uninitialized bL.
        var opt = SteelOptions()
        opt.iterations = 10
        opt.massMatrixInterval = 1
        let refSolver = try SteelMetalSolver(model: model, options: opt)
        let compiledSolver = try SteelMetalSolver(model: model, options: opt)

        let report = try compiledSolver.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            verifyOnFirstBake: true,
            verifyTolerance: 1e-3,
            verifySteps: 2,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertEqual(report.strategy, .fullStep1TPerWorld)
        XCTAssertTrue(report.injected)
        XCTAssertEqual(report.verificationPassed, true)

        let dt: Float = 1.0 / 240.0
        let st0 = SteelState(model: model)
        refSolver.upload(st0, resetSolverHistory: true)
        compiledSolver.upload(st0, resetSolverHistory: true)

        try refSolver.run(steps: 1, dt: dt)
        try compiledSolver.run(steps: 1, dt: dt)
        XCTAssertTrue(compiledSolver.lastRunUsedSpecializedFullStep)

        refSolver.options.massMatrixInterval = 4
        compiledSolver.options.massMatrixInterval = 4
        try refSolver.run(steps: 3, dt: dt)
        try compiledSolver.run(steps: 3, dt: dt)
        XCTAssertFalse(compiledSolver.lastRunUsedSpecializedFullStep)

        var refOut = SteelState(model: model)
        var compOut = SteelState(model: model)
        refSolver.download(into: &refOut)
        compiledSolver.download(into: &compOut)
        XCTAssertTrue(compOut.q.allSatisfy(\.isFinite))
        XCTAssertTrue(compOut.qd.allSatisfy(\.isFinite))
        XCTAssertLessThan(maxDiff(compOut.q, refOut.q), 5e-3)
        XCTAssertLessThan(maxDiff(compOut.qd, refOut.qd), 2e-2)
    }

    func testRuntimeOptionsMutationInvalidatesCompiledFullStepHook() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-optmut-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        var model = makeConstrainedChainModel(worlds: 4, groundEnabled: false)
        // Push joint 0 past its upper limit so beta and iteration count directly affect step output.
        for w in 0..<4 {
            let q0 = Int(model.worldCoordStart[w])
            model.initialQ[q0] = 1.35
        }
        var opt = SteelOptions()
        opt.iterations = 8
        opt.beta = 0.2

        let refSolver = try SteelMetalSolver(model: model, options: opt)
        let compiledSolver = try SteelMetalSolver(model: model, options: opt)
        let cache = SteelMetalBinaryCache()
        let report = try compiledSolver.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            verifyOnFirstBake: true,
            verifyTolerance: 1e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertTrue(report.injected)

        let dt: Float = 1.0 / 240.0
        let st0 = SteelState(model: model)
        refSolver.upload(st0, resetSolverHistory: true)
        compiledSolver.upload(st0, resetSolverHistory: true)

        try refSolver.run(steps: 2, dt: dt)
        try compiledSolver.run(steps: 2, dt: dt)
        XCTAssertTrue(compiledSolver.lastRunUsedSpecializedFullStep)

        // Mutating iterations invalidates the compiled hook and matches the general solver.
        refSolver.options.iterations = 2
        compiledSolver.options.iterations = 2
        try refSolver.run(steps: 4, dt: dt)
        try compiledSolver.run(steps: 4, dt: dt)
        XCTAssertFalse(compiledSolver.lastRunUsedSpecializedFullStep)

        var refState = SteelState(model: model)
        var compState = SteelState(model: model)
        refSolver.download(into: &refState)
        compiledSolver.download(into: &compState)
        XCTAssertLessThan(maxDiff(compState.q, refState.q), 2e-4)
        XCTAssertLessThan(maxDiff(compState.qd, refState.qd), 5e-4)

        // Restoring iterations and mutating beta also invalidates the compiled hook.
        refSolver.options.iterations = 8
        compiledSolver.options.iterations = 8
        refSolver.options.beta = 0.55
        compiledSolver.options.beta = 0.55
        try refSolver.run(steps: 4, dt: dt)
        try compiledSolver.run(steps: 4, dt: dt)
        XCTAssertFalse(compiledSolver.lastRunUsedSpecializedFullStep)

        refSolver.download(into: &refState)
        compiledSolver.download(into: &compState)
        XCTAssertLessThan(maxDiff(compState.q, refState.q), 2e-4)
        XCTAssertLessThan(maxDiff(compState.qd, refState.qd), 5e-4)
    }

    func testMultiWorldNonUniformRejectedAndAuthoredDampingPreserved() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-mw-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        // 1. Non-uniform mass/inertia across worlds must be rejected rather than corrupting worlds 1..3.
        var nonUniform = makeConstrainedChainModel(worlds: 4, groundEnabled: false)
        nonUniform.bodyMass[2 * 4] *= 3.0
        nonUniform.bodyInertia[2 * 4] *= 2.0

        let refNU = try SteelMetalSolver(model: nonUniform, options: SteelOptions())
        let compNU = try SteelMetalSolver(model: nonUniform, options: SteelOptions())
        let cache = SteelMetalBinaryCache()

        let autoReport = try compNU.compile(options: SteelCompilationOptions(
            mode: .automatic, cacheDirectory: tempDir, binaryCache: cache))
        XCTAssertEqual(autoReport.strategy, .fallbackGeneral)
        XCTAssertFalse(autoReport.injected)

        XCTAssertThrowsError(try compNU.compile(options: SteelCompilationOptions(
            mode: .fullStep, cacheDirectory: tempDir, binaryCache: cache)))
        XCTAssertThrowsError(try compNU.compile(options: SteelCompilationOptions(
            mode: .dynamicsStage, cacheDirectory: tempDir, binaryCache: cache)))

        let dt: Float = 1.0 / 240.0
        let stNU = SteelState(model: nonUniform)
        refNU.upload(stNU, resetSolverHistory: true)
        compNU.upload(stNU, resetSolverHistory: true)
        try refNU.run(steps: 8, dt: dt)
        try compNU.run(steps: 8, dt: dt)
        XCTAssertFalse(compNU.lastRunUsedSpecializedFullStep)

        var refNUOut = SteelState(model: nonUniform)
        var compNUOut = SteelState(model: nonUniform)
        refNU.download(into: &refNUOut)
        compNU.download(into: &compNUOut)
        XCTAssertEqual(compNUOut.q, refNUOut.q)
        XCTAssertEqual(compNUOut.qd, refNUOut.qd)

        // 2. Uniform W=4 model with authoredLinearDamping > 0 must preserve damping through extractWorldZeroModel.
        var damped = makeConstrainedChainModel(worlds: 4, groundEnabled: false)
        damped.authoredLinearDamping = 2.5
        damped.authoredAngularDamping = 1.5

        let refDamped = try SteelMetalSolver(model: damped, options: SteelOptions())
        let compDamped = try SteelMetalSolver(model: damped, options: SteelOptions())
        let dampReport = try compDamped.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            verifyOnFirstBake: true,
            verifyTolerance: 1e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertTrue(dampReport.injected)
        XCTAssertEqual(dampReport.verificationPassed, true)

        let stDamp = SteelState(model: damped)
        refDamped.upload(stDamp, resetSolverHistory: true)
        compDamped.upload(stDamp, resetSolverHistory: true)
        for _ in 0..<5 {
            try refDamped.run(steps: 4, dt: dt)
            try compDamped.run(steps: 4, dt: dt)
            XCTAssertTrue(compDamped.lastRunUsedSpecializedFullStep)
        }

        var refDampOut = SteelState(model: damped)
        var compDampOut = SteelState(model: damped)
        refDamped.download(into: &refDampOut)
        compDamped.download(into: &compDampOut)
        XCTAssertLessThan(maxDiff(compDampOut.q, refDampOut.q), 2e-4)
        XCTAssertLessThan(maxDiff(compDampOut.qd, refDampOut.qd), 5e-4)
    }

    func testUnsupportedFullStepPhysicsAndSleepFallbackInAutomaticMode() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-elig-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let cache = SteelMetalBinaryCache()

        // 1. Dry joint friction > 0: falls back in .automatic, rejected in explicit .fullStep.
        var frictionModel = makeConstrainedChainModel(worlds: 4, groundEnabled: false)
        frictionModel.jointFriction = Array(repeating: 0.8, count: frictionModel.dofCount)
        let frictionSolver = try SteelMetalSolver(model: frictionModel, options: SteelOptions())
        let rFriction = try frictionSolver.compile(options: SteelCompilationOptions(
            mode: .automatic, cacheDirectory: tempDir, binaryCache: cache))
        XCTAssertEqual(rFriction.strategy, .fallbackGeneral)
        XCTAssertFalse(rFriction.injected)
        XCTAssertThrowsError(try frictionSolver.compile(options: SteelCompilationOptions(
            mode: .fullStep, cacheDirectory: tempDir, binaryCache: cache)))

        // 2. velocityIterations > 0: falls back in .automatic, rejected in explicit .fullStep.
        var velOpt = SteelOptions()
        velOpt.velocityIterations = 4
        let velSolver = try SteelMetalSolver(
            model: makeConstrainedChainModel(worlds: 4, groundEnabled: false),
            options: velOpt)
        let rVel = try velSolver.compile(options: SteelCompilationOptions(
            mode: .automatic, cacheDirectory: tempDir, binaryCache: cache))
        XCTAssertEqual(rVel.strategy, .fallbackGeneral)
        XCTAssertFalse(rVel.injected)
        XCTAssertThrowsError(try velSolver.compile(options: SteelCompilationOptions(
            mode: .fullStep, cacheDirectory: tempDir, binaryCache: cache)))

        // 3. sleepEnabled = true on ground-contact biped: falls back cleanly in .automatic without throwing traceFailed.
        var sleepOpt = SteelOptions()
        sleepOpt.sleepEnabled = true
        let sleepSolver = try SteelMetalSolver(
            model: makeFreeBipedModel(worlds: 8, groundEnabled: true),
            options: sleepOpt)
        let rSleep = try sleepSolver.compile(options: SteelCompilationOptions(
            mode: .automatic, cacheDirectory: tempDir, binaryCache: cache))
        XCTAssertEqual(rSleep.strategy, .fallbackGeneral)
        XCTAssertFalse(rSleep.injected)
        XCTAssertThrowsError(try sleepSolver.compile(options: SteelCompilationOptions(
            mode: .dynamicsStage, cacheDirectory: tempDir, binaryCache: cache)))
    }

    func testDynamicBakeMaskCleanlyRejected() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-dynmask-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let model = makeConstrainedChainModel(worlds: 4, groundEnabled: false)
        let solver = try SteelMetalSolver(model: model, options: SteelOptions())
        let cache = SteelMetalBinaryCache()
        let dynMask = SteelBakeDynamicMask.massInertia.rawValue

        let rAuto = try solver.compile(options: SteelCompilationOptions(
            mode: .automatic, cacheDirectory: tempDir, dynamicParamMask: dynMask, binaryCache: cache))
        XCTAssertEqual(rAuto.strategy, .fallbackGeneral)
        XCTAssertFalse(rAuto.injected)

        do {
            _ = try solver.compile(options: SteelCompilationOptions(
                mode: .fullStep, cacheDirectory: tempDir, dynamicParamMask: dynMask, binaryCache: cache))
            XCTFail("Expected SteelCompilationError.unsupportedModel for dynamicMask in .fullStep mode")
        } catch SteelCompilationError.unsupportedModel {
            // expected
        }

        do {
            _ = try solver.compile(options: SteelCompilationOptions(
                mode: .dynamicsStage, cacheDirectory: tempDir, dynamicParamMask: dynMask, binaryCache: cache))
            XCTFail("Expected SteelCompilationError.unsupportedModel for dynamicMask in .dynamicsStage mode")
        } catch SteelCompilationError.unsupportedModel {
            // expected
        }
    }

    func testBinaryCacheSelfHealsCorruptSourceAndArchive() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-heal-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let fnName = "steel_cache_self_heal_add"
        let validSource = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void \(fnName)(device float* buf [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
            buf[tid] = buf[tid] + 1.0f;
        }
        """

        // 1. Cold compile creates both .metal and .metalarchive and returns source.
        let cache1 = SteelMetalBinaryCache()
        let r1 = try cache1.pipeline(
            device: device,
            cacheHash: 0x0123_4567_89ab_cdef,
            functionName: fnName,
            source: { validSource },
            cacheDirectory: tempDir)
        XCTAssertFalse(r1.fromMemoryCache)
        XCTAssertFalse(r1.fromBinaryArchive)
        XCTAssertEqual(r1.source, validSource)
        XCTAssertEqual(cache1.coldCompiles, 1)

        let archiveURL = try XCTUnwrap(r1.archiveURL)
        let sourceURL = archiveURL.deletingPathExtension().appendingPathExtension("metal")
        XCTAssertTrue(FileManager.default.fileExists(atPath: archiveURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: sourceURL.path))

        // 2. Memory cache hit retains cached MSL source without invoking the source closure.
        let rMem = try cache1.pipeline(
            device: device,
            cacheHash: 0x0123_4567_89ab_cdef,
            functionName: fnName,
            source: {
                XCTFail("Memory cache hit should not re-invoke source generator")
                return ""
            },
            cacheDirectory: tempDir)
        XCTAssertTrue(rMem.fromMemoryCache)
        XCTAssertEqual(rMem.source, validSource)
        XCTAssertEqual(cache1.memoryHits, 1)

        // 3. Corrupt .metalarchive -> fresh cache self-heals via cold compile and rewrites valid archive.
        try Data("corrupt-metal-archive-bytes".utf8).write(to: archiveURL, options: .atomic)
        let cache2 = SteelMetalBinaryCache()
        let rHealArchive = try cache2.pipeline(
            device: device,
            cacheHash: 0x0123_4567_89ab_cdef,
            functionName: fnName,
            source: { validSource },
            cacheDirectory: tempDir)
        XCTAssertFalse(rHealArchive.fromBinaryArchive)
        XCTAssertEqual(rHealArchive.source, validSource)
        XCTAssertEqual(cache2.coldCompiles, 1)

        let cache3 = SteelMetalBinaryCache()
        let rAfterArchiveHeal = try cache3.pipeline(
            device: device,
            cacheHash: 0x0123_4567_89ab_cdef,
            functionName: fnName,
            source: { validSource },
            cacheDirectory: tempDir)
        XCTAssertTrue(rAfterArchiveHeal.fromBinaryArchive, "Healed .metalarchive should produce an archive hit")
        XCTAssertEqual(rAfterArchiveHeal.source, validSource)

        // 4. Corrupt .metal source with invalid syntax -> self-heals by removing corrupt files and regenerating.
        try "<<< invalid metal source >>>".write(to: sourceURL, atomically: true, encoding: .utf8)
        let cache4 = SteelMetalBinaryCache()
        let rHealSource = try cache4.pipeline(
            device: device,
            cacheHash: 0x0123_4567_89ab_cdef,
            functionName: fnName,
            source: { validSource },
            cacheDirectory: tempDir)
        XCTAssertFalse(rHealSource.fromBinaryArchive)
        XCTAssertEqual(rHealSource.source, validSource)

        // 5. Corrupt .metal source with valid MSL missing the target function -> self-heals cleanly.
        try "#include <metal_stdlib>\nkernel void unrelated_fn() {}\n"
            .write(to: sourceURL, atomically: true, encoding: .utf8)
        let cache5 = SteelMetalBinaryCache()
        let rHealMissingFn = try cache5.pipeline(
            device: device,
            cacheHash: 0x0123_4567_89ab_cdef,
            functionName: fnName,
            source: { validSource },
            cacheDirectory: tempDir)
        XCTAssertEqual(rHealMissingFn.source, validSource)
        XCTAssertGreaterThan(rHealMissingFn.pipeline.maxTotalThreadsPerThreadgroup, 0)
    }

    func testCompiledFullStepDetectsNonFiniteState() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-nonfinite-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        var model = SteelModel(
            articulations: [SteelArticulation(
                bodies: [SteelBody(mass: 0.01, inertia: F3(0.01, 0.01, 0.01), shape: .none)],
                joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))])],
            worlds: 4,
            gravity: .zero)
        model.groundEnabled = false

        let solver = try SteelMetalSolver(model: model, options: SteelOptions())
        let cache = SteelMetalBinaryCache()
        let report = try solver.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            verifyOnFirstBake: true,
            verifyTolerance: 1e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertTrue(report.injected)
        XCTAssertEqual(report.verificationPassed, true)

        var st = SteelState(model: model)
        // World 2 gets a finite force that overflows float32 on (tau / mass) * dt = 1e39 -> +Inf.
        st.appliedTau[2] = 1e38
        solver.upload(st, resetSolverHistory: true)

        do {
            try solver.run(steps: 2, dt: 0.1)
            XCTFail("Expected SteelMetalRunError.nonFiniteState when compiled full-step diverges")
        } catch let SteelMetalRunError.nonFiniteState(worlds) {
            XCTAssertTrue(solver.lastRunUsedSpecializedFullStep)
            XCTAssertEqual(worlds, [2])
        }
    }

    func testStagedArticulationFissionAndMultiKernelBinaryArchive() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-staged-art-archive-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let model = make30DofBranchedTreeModel()
        let cpu = SteelCPUSolver(model: model, options: SteelOptions())

        let decision = cpu.chooseCompilationPlan(
            worldCount: 128,
            hasDynamicContacts: true,
            config: SteelBakeConfig(fissionDofThreshold: 28))
        XCTAssertEqual(decision.strategy, .stagedDynamics)

        guard let staged = cpu.traceArticulationMetalStagedDynamics(art: 0) else {
            return XCTFail("traceArticulationMetalStagedDynamics returned nil")
        }
        let summary = staged.summary
        XCTAssertGreaterThan(summary.stage0.totalNodes, 0)
        XCTAssertGreaterThan(summary.stage1.totalNodes, 0)
        XCTAssertGreaterThan(summary.hnzCount, 0)

        let pfx = "tree30_art"
        let fn0 = "\(pfx)_stage0"
        let fn1 = "\(pfx)_stage1"
        let lStride = model.dofCount * model.dofCount
        let cache1 = SteelMetalBinaryCache()
        let bundleCold = try cache1.pipelines(
            device: device,
            cacheHash: 0x1122_3344_5566_7788,
            functionNames: [fn0, fn1],
            source: {
                staged.emitMetal(
                    prefix: pfx,
                    coordCountWorld: model.coordCount,
                    dofCountWorld: model.dofCount,
                    bodyCountWorld: model.bodyCount,
                    artCountWorld: model.articulationCount,
                    lStrideWorld: lStride)
            },
            cacheDirectory: tempDir)
        let c0 = try XCTUnwrap(bundleCold[fn0])
        let c1 = try XCTUnwrap(bundleCold[fn1])
        XCTAssertFalse(c0.fromMemoryCache)
        XCTAssertFalse(c0.fromBinaryArchive)
        XCTAssertEqual(c0.archiveURL, c1.archiveURL, "Both staged kernels must share one .metalarchive")
        XCTAssertTrue(c0.source.contains("kernel void \(fn0)("))
        XCTAssertTrue(c0.source.contains("kernel void \(fn1)("))
        XCTAssertGreaterThan(c0.pipeline.maxTotalThreadsPerThreadgroup, 0)
        XCTAssertGreaterThan(c1.pipeline.maxTotalThreadsPerThreadgroup, 0)
        XCTAssertEqual(cache1.coldCompiles, 1)

        // Verify disk directory contains exactly ONE .metal and ONE .metalarchive for both stages.
        let diskFiles = try FileManager.default.contentsOfDirectory(atPath: tempDir.path)
        XCTAssertEqual(diskFiles.filter { $0.hasSuffix(".metal") }.count, 1)
        XCTAssertEqual(diskFiles.filter { $0.hasSuffix(".metalarchive") }.count, 1)

        // Memory cache hit serves both stages without re-invoking source emission.
        let bundleMem = try cache1.pipelines(
            device: device,
            cacheHash: 0x1122_3344_5566_7788,
            functionNames: [fn0, fn1],
            source: {
                XCTFail("Memory hit should not re-emit staged MSL")
                return ""
            },
            cacheDirectory: tempDir)
        XCTAssertEqual(bundleMem[fn0]?.fromMemoryCache, true)
        XCTAssertEqual(bundleMem[fn1]?.fromMemoryCache, true)
        XCTAssertEqual(cache1.memoryHits, 1)

        // Fresh cache instance loads both stages from the single shared .metalarchive.
        let cache2 = SteelMetalBinaryCache()
        let bundleArchive = try cache2.pipelines(
            device: device,
            cacheHash: 0x1122_3344_5566_7788,
            functionNames: [fn0, fn1],
            source: { "" },
            cacheDirectory: tempDir)
        XCTAssertEqual(bundleArchive[fn0]?.fromBinaryArchive, true)
        XCTAssertEqual(bundleArchive[fn1]?.fromBinaryArchive, true)
        XCTAssertEqual(cache2.archiveHits, 1)
    }

    func testResidentSolverFullStepCompileResetMaskInvalidationAndClear() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-resident-fullstep-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let worlds = 8
        var model = makeConstrainedChainModel(worlds: worlds, groundEnabled: false)
        // Push joint 0 past its upper limit so iteration count visibly affects the solve.
        for w in 0..<worlds {
            let q0 = Int(model.worldCoordStart[w])
            model.initialQ[q0] = 1.35
        }
        var opt = SteelOptions()
        opt.iterations = 10

        let st0 = SteelState(model: model)
        let ref = try SteelResidentSolver(model: model, initialState: st0, options: opt, device: device)
        let comp = try SteelResidentSolver(model: model, initialState: st0, options: opt, device: device)
        let cache = SteelMetalBinaryCache()

        let report = try comp.compile(options: SteelCompilationOptions(
            mode: .automatic,
            verifyOnFirstBake: true,
            verifyTolerance: 1e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertEqual(report.strategy, .fullStep1TPerWorld)
        XCTAssertTrue(report.injected)
        XCTAssertEqual(report.verificationPassed, true)
        XCTAssertNotNil(comp.specializationHooks?.fullStepEncoder)
        XCTAssertNotNil(comp.specializationHooks?.expectedFullStepOptions)

        let dt: Float = 1.0 / 240.0
        for _ in 0..<6 {
            try ref.run(steps: 4, dt: dt)
            try comp.run(steps: 4, dt: dt)
            XCTAssertTrue(comp.lastRunUsedSpecializedFullStep)
            XCTAssertFalse(comp.lastStepUsedSpecializedDynamics)
        }

        var refOut = SteelState(model: model)
        var compOut = SteelState(model: model)
        try ref.download(into: &refOut)
        try comp.download(into: &compOut)
        XCTAssertLessThan(maxDiff(compOut.q, refOut.q), 2e-4)
        XCTAssertLessThan(maxDiff(compOut.qd, refOut.qd), 5e-4)

        // resetMask support during compiled full-step rollout.
        var maskWords = [UInt32](repeating: 0, count: worlds)
        maskWords[3] = 1
        let maskRef = try XCTUnwrap(device.makeBuffer(
            bytes: maskWords, length: worlds * MemoryLayout<UInt32>.stride, options: .storageModeShared))
        let maskComp = try XCTUnwrap(device.makeBuffer(
            bytes: maskWords, length: worlds * MemoryLayout<UInt32>.stride, options: .storageModeShared))
        try ref.run(steps: 3, dt: dt, resetMask: maskRef)
        try comp.run(steps: 3, dt: dt, resetMask: maskComp)
        XCTAssertTrue(comp.lastRunUsedSpecializedFullStep)
        XCTAssertFalse(comp.lastStepUsedSpecializedDynamics)
        try ref.download(into: &refOut)
        try comp.download(into: &compOut)
        XCTAssertLessThan(maxDiff(compOut.q, refOut.q), 2e-4)
        XCTAssertLessThan(maxDiff(compOut.qd, refOut.qd), 5e-4)

        // Transactional compile failure must preserve active resident specialization hooks.
        XCTAssertThrowsError(try comp.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            verifyOnFirstBake: true,
            verifyTolerance: -1.0,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache)))
        XCTAssertNotNil(comp.specializationHooks?.fullStepEncoder)

        // setIterations invalidation: changing iterations bypasses the stale compiled full-step hook.
        try ref.setIterations(2)
        try comp.setIterations(2)
        try ref.run(steps: 4, dt: dt)
        try comp.run(steps: 4, dt: dt)
        XCTAssertFalse(comp.lastRunUsedSpecializedFullStep)
        try ref.download(into: &refOut)
        try comp.download(into: &compOut)
        XCTAssertLessThan(maxDiff(compOut.q, refOut.q), 2e-4)
        XCTAssertLessThan(maxDiff(compOut.qd, refOut.qd), 5e-4)

        // clearCompiledHooks removes hooks and restores the general path even when iterations match again.
        try comp.setIterations(10)
        try comp.clearCompiledHooks()
        XCTAssertNil(comp.specializationHooks)
        try comp.run(steps: 2, dt: dt)
        XCTAssertFalse(comp.lastRunUsedSpecializedFullStep)
        XCTAssertFalse(comp.lastStepUsedSpecializedDynamics)

        // setBodyMassProperties invalidation: live mass change must never use stale baked mass.
        var massModel = SteelModel(
            articulations: [SteelArticulation(
                bodies: [SteelBody(mass: 1.0, inertia: F3(0.02, 0.02, 0.02), shape: .none)],
                joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))])],
            worlds: 4,
            gravity: .zero)
        massModel.groundEnabled = false
        var massState = SteelState(model: massModel)
        for w in 0..<4 { massState.appliedTau[w] = 10.0 }
        let massRes = try SteelResidentSolver(model: massModel, initialState: massState, device: device)
        let massRep = try massRes.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            verifyOnFirstBake: true,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertTrue(massRep.injected)

        let diagI = simd_float3x3(diagonal: F3(0.04, 0.04, 0.04))
        try massRes.setBodyMassProperties(
            Array(0..<4),
            SteelMassPropertiesUpdate(mass: 2.0, com: .zero, inertia: diagI))
        try massRes.upload(massState)
        try massRes.run(steps: 1, dt: 0.01)
        XCTAssertFalse(massRes.lastRunUsedSpecializedFullStep)
        var massOut = SteelState(model: massModel)
        try massRes.download(into: &massOut)
        for w in 0..<4 {
            XCTAssertEqual(massOut.qd[w], 0.05, accuracy: 1e-4, "Stale baked mass used after setBodyMassProperties")
        }
    }

    func testResidentSolverCompiledFullStepDetectsNonFiniteStateBlockingAndAsync() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-resident-nonfinite-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        var model = SteelModel(
            articulations: [SteelArticulation(
                bodies: [SteelBody(mass: 0.01, inertia: F3(0.01, 0.01, 0.01), shape: .none)],
                joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))])],
            worlds: 4,
            gravity: .zero)
        model.groundEnabled = false

        var st = SteelState(model: model)
        st.appliedTau[2] = 1e38

        let resident = try SteelResidentSolver(model: model, initialState: st, device: device)
        let cache = SteelMetalBinaryCache()
        let report = try resident.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            verifyOnFirstBake: true,
            verifyTolerance: 1e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertTrue(report.injected)

        // 1. Blocking run detects non-finite world 2.
        do {
            try resident.run(steps: 2, dt: 0.1)
            XCTFail("Expected SteelMetalRunError.nonFiniteState on blocking resident full-step run")
        } catch let SteelMetalRunError.nonFiniteState(worlds) {
            XCTAssertTrue(resident.lastRunUsedSpecializedFullStep)
            XCTAssertEqual(worlds, [2])
        }

        // 2. Async run + synchronize also detects non-finite world 2.
        try resident.upload(st)
        try resident.run(steps: 2, dt: 0.1, waitUntilCompleted: false)
        do {
            try resident.synchronize()
            XCTFail("Expected SteelMetalRunError.nonFiniteState on async resident full-step synchronize")
        } catch let SteelMetalRunError.nonFiniteState(worlds) {
            XCTAssertTrue(resident.lastRunUsedSpecializedFullStep)
            XCTAssertEqual(worlds, [2])
        }
    }

    func testResidentSolverDynamicsStageCompileWithGroundContacts() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-resident-dyn-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let model = makeFreeBipedModel(worlds: 16, groundEnabled: true)
        var opt = SteelOptions()
        opt.iterations = 8
        let st0 = SteelState(model: model)

        let ref = try SteelResidentSolver(model: model, initialState: st0, options: opt, device: device)
        let comp = try SteelResidentSolver(model: model, initialState: st0, options: opt, device: device)
        let cache = SteelMetalBinaryCache()

        let report = try comp.compile(options: SteelCompilationOptions(
            mode: .automatic,
            verifyOnFirstBake: true,
            verifyTolerance: 1e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertEqual(report.strategy, .dynamicsStage1TPerWorld)
        XCTAssertTrue(report.injected)
        XCTAssertEqual(report.verificationPassed, true)
        XCTAssertLessThan(report.verificationMaxError ?? 1, 1e-4)

        // Explicit full-step must reject ground-contact model without clearing existing dynamics hook.
        XCTAssertThrowsError(try comp.compile(options: SteelCompilationOptions(
            mode: .fullStep,
            cacheDirectory: tempDir,
            binaryCache: cache)))
        XCTAssertNotNil(comp.specializationHooks?.dynamicsEncoder)

        let dt: Float = 1.0 / 240.0
        for _ in 0..<15 {
            try ref.run(steps: 4, dt: dt)
            try comp.run(steps: 4, dt: dt)
            XCTAssertTrue(comp.lastStepUsedSpecializedDynamics)
            XCTAssertFalse(comp.lastRunUsedSpecializedFullStep)
        }

        var refOut = SteelState(model: model)
        var compOut = SteelState(model: model)
        try ref.download(into: &refOut)
        try comp.download(into: &compOut)
        XCTAssertLessThan(maxDiff(compOut.q, refOut.q), 2e-3)
        XCTAssertLessThan(maxDiff(compOut.qd, refOut.qd), 5e-3)

        try comp.clearCompiledHooks()
        XCTAssertNil(comp.specializationHooks)
        try comp.run(steps: 1, dt: dt)
        XCTAssertFalse(comp.lastStepUsedSpecializedDynamics)
        XCTAssertFalse(comp.lastRunUsedSpecializedFullStep)
    }

    func testCPUSolverCompileParityInvalidationVerificationAndClear() throws {
        let model = makeConstrainedChainModel(worlds: 4, groundEnabled: false)
        var opt = SteelOptions()
        opt.iterations = 10

        let refCPU = SteelCPUSolver(model: model, options: opt)
        let compCPU = SteelCPUSolver(model: model, options: opt)
        XCTAssertFalse(compCPU.hasCompiledHooks)

        let report = try compCPU.compile(
            dt: 1.0 / 240.0,
            verify: true,
            verifyTolerance: 2e-3,
            verifySteps: 2,
            allowFallbackOnVerificationFailure: false)
        XCTAssertEqual(report.bakedArticulations, model.articulationCount)
        XCTAssertEqual(report.totalArticulations, model.articulationCount)
        XCTAssertGreaterThan(report.bakedArticulations, 0)
        XCTAssertTrue(report.injected)
        XCTAssertEqual(report.verificationPassed, true)
        XCTAssertLessThan(report.maxError, 1e-4)
        XCTAssertTrue(compCPU.hasCompiledHooks)

        // verify: false must report verificationPassed == nil (not true).
        let unverifiedReport = try compCPU.compile(verify: false)
        XCTAssertTrue(unverifiedReport.injected)
        XCTAssertNil(unverifiedReport.verificationPassed)

        // Ineligible model (.bodyParentForce) returns nil verificationPassed on fallback and throws
        // SteelCompilationError.unsupportedModel when allowFallbackOnIneligibility == false.
        var obsOpt = opt
        obsOpt.observables = [.bodyParentForce]
        let ineligibleCPU = SteelCPUSolver(model: model, options: obsOpt)
        let ineligFallback = try ineligibleCPU.compile(allowFallbackOnIneligibility: true)
        XCTAssertFalse(ineligFallback.injected)
        XCTAssertNil(ineligFallback.verificationPassed)
        XCTAssertThrowsError(try ineligibleCPU.compile(allowFallbackOnIneligibility: false)) { error in
            guard case SteelCompilationError.unsupportedModel = error else {
                return XCTFail("Expected SteelCompilationError.unsupportedModel, got \(error)")
            }
        }

        // Per-world worldGravities must be preserved during CPU compile verification.
        var wgModel = makeConstrainedChainModel(worlds: 2, groundEnabled: false)
        try wgModel.setWorldGravity([F3(0, 0, -9.81), F3(0, 0, -1.62)])
        let wgCPU = SteelCPUSolver(model: wgModel, options: opt)
        let wgReport = try wgCPU.compile(
            dt: 1.0 / 120.0,
            verify: true,
            verifyTolerance: 2e-3,
            verifySteps: 2,
            allowFallbackOnVerificationFailure: false)
        XCTAssertTrue(wgReport.injected)
        XCTAssertEqual(wgReport.verificationPassed, true)

        let dt: Float = 1.0 / 240.0
        var refState = SteelState(model: model)
        var compState = SteelState(model: model)
        for _ in 0..<20 {
            try refCPU.stepChecked(&refState, dt: dt)
            try compCPU.stepChecked(&compState, dt: dt)
        }
        XCTAssertLessThan(maxDiff(compState.q, refState.q), 1e-4)
        XCTAssertLessThan(maxDiff(compState.qd, refState.qd), 5e-4)

        // Throwing verification failure preserves existing compiled hooks (transactional).
        XCTAssertThrowsError(try compCPU.compile(
            verify: true,
            verifyTolerance: -1.0,
            verifySteps: 2,
            allowFallbackOnVerificationFailure: false))
        XCTAssertTrue(compCPU.hasCompiledHooks)

        // Fallback verification failure clears compiled hooks cleanly.
        let fallbackReport = try compCPU.compile(
            verify: true,
            verifyTolerance: -1.0,
            verifySteps: 2,
            allowFallbackOnVerificationFailure: true)
        XCTAssertFalse(fallbackReport.injected)
        XCTAssertEqual(fallbackReport.verificationPassed, false)
        XCTAssertFalse(compCPU.hasCompiledHooks)

        // Re-compile succeeds repeatedly without leaking, and clearCompiledHooks resets state cleanly.
        let recompiled = try compCPU.compile(
            verify: true,
            verifyTolerance: 2e-3,
            verifySteps: 2,
            allowFallbackOnVerificationFailure: false)
        XCTAssertTrue(recompiled.injected)
        XCTAssertEqual(recompiled.verificationPassed, true)
        XCTAssertTrue(compCPU.hasCompiledHooks)

        compCPU.clearCompiledHooks()
        XCTAssertFalse(compCPU.hasCompiledHooks)
        compCPU.clearCompiledHooks()
        XCTAssertFalse(compCPU.hasCompiledHooks)

        refState = SteelState(model: model)
        compState = SteelState(model: model)
        refCPU.resetHistory()
        compCPU.resetHistory()
        for _ in 0..<10 {
            try refCPU.stepChecked(&refState, dt: dt)
            try compCPU.stepChecked(&compState, dt: dt)
        }
        XCTAssertEqual(compState.q, refState.q)
        XCTAssertEqual(compState.qd, refState.qd)
    }

    func testCompiledThroughputBenchmark() throws {
        guard ProcessInfo.processInfo.environment["STEEL_HEAVY"] == "1" else {
            throw XCTSkip("heavy tier: STEEL_HEAVY=1")
        }
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-bench-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let worlds = 1024
        let dt: Float = 1.0 / 240.0

        // 1. Contact-free 4-DOF constrained chain (16 PGS iters): rolled vs unrolled compile + W=1024 throughput
        do {
            let model = makeConstrainedChainModel(worlds: worlds, groundEnabled: false)
            var opt = SteelOptions()
            opt.iterations = 16
            let baseSolver = try SteelMetalSolver(model: model, options: opt)
            let compSolver = try SteelMetalSolver(model: model, options: opt)

            let cacheCold = SteelMetalBinaryCache()
            let rUnrolled = try compSolver.compile(options: SteelCompilationOptions(
                mode: .fullStep,
                verifyOnFirstBake: false,
                cacheDirectory: tempDir,
                useLoopRolledPGS: false,
                binaryCache: SteelMetalBinaryCache()))
            let rRolledCold = try compSolver.compile(options: SteelCompilationOptions(
                mode: .fullStep,
                verifyOnFirstBake: true,
                cacheDirectory: tempDir,
                useLoopRolledPGS: true,
                binaryCache: cacheCold))
            let rRolledArchive = try compSolver.compile(options: SteelCompilationOptions(
                mode: .fullStep,
                verifyOnFirstBake: false,
                cacheDirectory: tempDir,
                useLoopRolledPGS: true,
                binaryCache: SteelMetalBinaryCache()))
            let rRolledMem = try compSolver.compile(options: SteelCompilationOptions(
                mode: .fullStep,
                verifyOnFirstBake: false,
                cacheDirectory: tempDir,
                useLoopRolledPGS: true,
                binaryCache: cacheCold))

            let st0 = SteelState(model: model)
            baseSolver.upload(st0, resetSolverHistory: true)
            compSolver.upload(st0, resetSolverHistory: true)
            for _ in 0..<5 {
                try baseSolver.run(steps: 4, dt: dt)
                try compSolver.run(steps: 4, dt: dt)
            }
            let batches = 50
            let t0 = CFAbsoluteTimeGetCurrent()
            for _ in 0..<batches { try baseSolver.run(steps: 4, dt: dt) }
            let baseSec = CFAbsoluteTimeGetCurrent() - t0
            let t1 = CFAbsoluteTimeGetCurrent()
            for _ in 0..<batches { try compSolver.run(steps: 4, dt: dt) }
            let compSec = CFAbsoluteTimeGetCurrent() - t1

            let totalWorldSteps = Double(worlds * batches * 4)
            print(String(format: "BENCH_CHAIN4_COMPILE unrolled=%.1fms rolled_cold=%.1fms archive=%.1fms mem=%.3fms",
                         rUnrolled.compileSeconds * 1e3, rRolledCold.compileSeconds * 1e3,
                         rRolledArchive.compileSeconds * 1e3, rRolledMem.compileSeconds * 1e3))
            print(String(format: "BENCH_CHAIN4_THROUGHPUT W=%d base=%.2fM/s compiled=%.2fM/s speedup=%.2fx",
                         worlds, totalWorldSteps / baseSec / 1e6, totalWorldSteps / compSec / 1e6, baseSec / compSec))
        }

        // 2. Ground-contact 12-DOF biped: drop-in dynamics hook W=1024 throughput + archive cache
        do {
            let model = makeFreeBipedModel(worlds: worlds, groundEnabled: true)
            var opt = SteelOptions()
            opt.iterations = 8
            let baseSolver = try SteelMetalSolver(model: model, options: opt)
            let compSolver = try SteelMetalSolver(model: model, options: opt)

            let cacheCold = SteelMetalBinaryCache()
            let rCold = try compSolver.compile(options: SteelCompilationOptions(
                mode: .automatic,
                verifyOnFirstBake: true,
                cacheDirectory: tempDir,
                binaryCache: cacheCold))
            let rArchive = try compSolver.compile(options: SteelCompilationOptions(
                mode: .automatic,
                verifyOnFirstBake: false,
                cacheDirectory: tempDir,
                binaryCache: SteelMetalBinaryCache()))
            let rMem = try compSolver.compile(options: SteelCompilationOptions(
                mode: .automatic,
                verifyOnFirstBake: false,
                cacheDirectory: tempDir,
                binaryCache: cacheCold))

            let st0 = SteelState(model: model)
            baseSolver.upload(st0, resetSolverHistory: true)
            compSolver.upload(st0, resetSolverHistory: true)
            for _ in 0..<5 {
                try baseSolver.run(steps: 4, dt: dt)
                try compSolver.run(steps: 4, dt: dt)
            }
            let batches = 30
            let t0 = CFAbsoluteTimeGetCurrent()
            for _ in 0..<batches { try baseSolver.run(steps: 4, dt: dt) }
            let baseSec = CFAbsoluteTimeGetCurrent() - t0
            let t1 = CFAbsoluteTimeGetCurrent()
            for _ in 0..<batches { try compSolver.run(steps: 4, dt: dt) }
            let compSec = CFAbsoluteTimeGetCurrent() - t1

            let totalWorldSteps = Double(worlds * batches * 4)
            print(String(format: "BENCH_BIPED12_COMPILE cold=%.1fms archive=%.1fms mem=%.3fms nodes=%d peak=%d->%d",
                         rCold.compileSeconds * 1e3, rArchive.compileSeconds * 1e3, rMem.compileSeconds * 1e3,
                         rCold.stats?.totalNodes ?? 0,
                         rCold.stats?.peakLiveValues ?? 0, rCold.stats?.scheduledPeakLiveValues ?? 0))
            print(String(format: "BENCH_BIPED12_THROUGHPUT W=%d base=%.2fM/s compiled=%.2fM/s speedup=%.2fx",
                         worlds, totalWorldSteps / baseSec / 1e6, totalWorldSteps / compSec / 1e6, baseSec / compSec))
        }
    }

    func testMimicFullStepAndLoopClosureDynamicsParity() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-mimic-closure-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let cache = SteelMetalBinaryCache()
        let dt: Float = 1.0 / 240.0

        // 1. Multi-world contact-free chain with same-articulation mimic compiles to full-step.
        var mimicModel = makeConstrainedChainModel(worlds: 4, groundEnabled: false)
        let ndPerW = mimicModel.dofCount / mimicModel.worldCount
        let nqPerW = mimicModel.coordCount / mimicModel.worldCount
        for w in 0..<mimicModel.worldCount {
            mimicModel.mimicConstraints.append(SteelMimicConstraint(
                followerDof: w * ndPerW + 3,
                leaderDof: w * ndPerW + 2,
                followerCoordinate: w * nqPerW + 3,
                leaderCoordinate: w * nqPerW + 2,
                offset: 0.05,
                scale: -0.8,
                enabled: true))
        }
        var opt = SteelOptions()
        opt.iterations = 12
        let refMimic = try SteelMetalSolver(model: mimicModel, options: opt)
        let compMimic = try SteelMetalSolver(model: mimicModel, options: opt)
        let repMimic = try compMimic.compile(options: SteelCompilationOptions(
            mode: .automatic,
            verifyOnFirstBake: true,
            verifyTolerance: 2e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertEqual(repMimic.strategy, .fullStep1TPerWorld)
        XCTAssertTrue(repMimic.injected)
        XCTAssertEqual(repMimic.verificationPassed, true)

        let stMimic = SteelState(model: mimicModel)
        refMimic.upload(stMimic, resetSolverHistory: true)
        compMimic.upload(stMimic, resetSolverHistory: true)
        for _ in 0..<5 {
            try refMimic.run(steps: 4, dt: dt)
            try compMimic.run(steps: 4, dt: dt)
            XCTAssertTrue(compMimic.lastRunUsedSpecializedFullStep)
        }
        var refMimicOut = SteelState(model: mimicModel)
        var compMimicOut = SteelState(model: mimicModel)
        refMimic.download(into: &refMimicOut)
        compMimic.download(into: &compMimicOut)
        XCTAssertLessThan(maxDiff(compMimicOut.q, refMimicOut.q), 2e-4)
        XCTAssertLessThan(maxDiff(compMimicOut.qd, refMimicOut.qd), 5e-4)

        // 2. Multi-world model with loop closure compiles to dynamics-stage and rejects explicit full-step.
        var closureModel = makeConstrainedChainModel(worlds: 8, groundEnabled: false)
        let nbPerW = closureModel.bodyCount / closureModel.worldCount
        closureModel.closureWorldStart = [0]
        for w in 0..<closureModel.worldCount {
            closureModel.closureBodyA.append(Int32(w * nbPerW + 0))
            closureModel.closureBodyB.append(Int32(w * nbPerW + 3))
            closureModel.closureRA.append(F3(0, 0, -0.1))
            closureModel.closureRB.append(F3(0, 0, 0.1))
            closureModel.closureRestRotation.append(Quat(ix: 0, iy: 0, iz: 0, r: 1))
            closureModel.closureLockRotation.append(0)
            closureModel.closureEnabled.append(true)
            closureModel.closureHingeAxisA.append(F3(0, 0, 0))
            closureModel.closureHingeAxisB.append(F3(0, 0, 0))
            closureModel.closureArmature.append(0)
            closureModel.closureDamping.append(0)
            closureModel.closureFracture.append(0)
            closureModel.closureFractureLinear.append(0)
            closureModel.closureStartsReleased.append(0)
            closureModel.closureWorldStart.append(Int32(w + 1))
        }
        let refClosure = try SteelMetalSolver(model: closureModel, options: opt)
        let compClosure = try SteelMetalSolver(model: closureModel, options: opt)
        XCTAssertThrowsError(try compClosure.compile(options: SteelCompilationOptions(
            mode: .fullStep, cacheDirectory: tempDir, binaryCache: cache)))
        let repClosure = try compClosure.compile(options: SteelCompilationOptions(
            mode: .automatic,
            verifyOnFirstBake: true,
            verifyTolerance: 2e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertEqual(repClosure.strategy, .dynamicsStage1TPerWorld)
        XCTAssertTrue(repClosure.injected)
        XCTAssertEqual(repClosure.verificationPassed, true)

        let stClosure = SteelState(model: closureModel)
        refClosure.upload(stClosure, resetSolverHistory: true)
        compClosure.upload(stClosure, resetSolverHistory: true)
        for _ in 0..<4 {
            try refClosure.run(steps: 4, dt: dt)
            try compClosure.run(steps: 4, dt: dt)
            XCTAssertTrue(compClosure.lastStepUsedSpecializedDynamics)
        }
        var refClosureOut = SteelState(model: closureModel)
        var compClosureOut = SteelState(model: closureModel)
        refClosure.download(into: &refClosureOut)
        compClosure.download(into: &compClosureOut)
        XCTAssertLessThan(maxDiff(compClosureOut.q, refClosureOut.q), 5e-4)
        XCTAssertLessThan(maxDiff(compClosureOut.qd, refClosureOut.qd), 2e-3)
    }

    func testMultiArticulationClassDynamicsAndSparseResponseGsSolveParity() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-multiart-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let cache = SteelMetalBinaryCache()
        let dt: Float = 1.0 / 240.0

        // 1. Multi-articulation world (6 identical 6-DOF free boxes = 36 DOFs > 28) auto-compiles
        //    via per-articulation-class parallel dynamics and optimal-lane steel_gs_solve!
        var boxArts: [SteelArticulation] = []
        for i in 0..<6 {
            let body = SteelBody(
                mass: 1.0,
                inertia: F3(0.02, 0.02, 0.02),
                com: .zero,
                shape: .box(F3(0.1, 0.1, 0.1)),
                friction: 0.6,
                restitution: 0.1)
            let joint = SteelJoint(
                type: .free,
                parent: -1,
                child: 0,
                parentAnchor: .identity,
                childAnchor: .identity,
                axis: F3(0, 0, 1))
            boxArts.append(SteelArticulation(bodies: [body], joints: [joint]))
            _ = i
        }
        var boxModel = SteelModel(
            articulations: boxArts,
            worlds: 32,
            gravity: F3(0, 0, -9.81),
            allowWorldRootForest: true)
        boxModel.groundEnabled = true
        for w in 0..<32 {
            let qBase = w * (6 * 7)
            for i in 0..<6 {
                boxModel.initialQ[qBase + i * 7 + 2] = 0.12 + Float(i) * 0.22
                boxModel.initialQ[qBase + i * 7 + 6] = 1.0
            }
        }
        var opt = SteelOptions()
        opt.iterations = 10
        let refBoxes = try SteelMetalSolver(model: boxModel, options: opt)
        let compBoxes = try SteelMetalSolver(model: boxModel, options: opt)
        let repBoxes = try compBoxes.compile(options: SteelCompilationOptions(
            mode: .automatic,
            verifyOnFirstBake: true,
            verifyTolerance: 2e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertEqual(repBoxes.strategy, .dynamicsStage1TPerWorld)
        XCTAssertTrue(repBoxes.injected)
        XCTAssertEqual(repBoxes.verificationPassed, true)

        let stBoxes = SteelState(model: boxModel)
        refBoxes.upload(stBoxes, resetSolverHistory: true)
        compBoxes.upload(stBoxes, resetSolverHistory: true)
        try refBoxes.run(steps: 12, dt: dt)
        try compBoxes.run(steps: 12, dt: dt)
        XCTAssertTrue(compBoxes.lastStepUsedSpecializedDynamics)
        XCTAssertTrue(compBoxes.lastStepUsedSpecializedGsSolve)

        var refBoxOut = SteelState(model: boxModel)
        var compBoxOut = SteelState(model: boxModel)
        refBoxes.download(into: &refBoxOut)
        compBoxes.download(into: &compBoxOut)
        XCTAssertLessThan(maxDiff(compBoxOut.q, refBoxOut.q), 5e-4)
        XCTAssertLessThan(maxDiff(compBoxOut.qd, refBoxOut.qd), 2e-3)

        // 2. Branched 12-DOF biped (W=32, ground contacts) activates compiled dynamics + sparse steel_response.
        let biped = makeFreeBipedModel(worlds: 32, groundEnabled: true)
        let refBiped = try SteelMetalSolver(model: biped, options: opt)
        let compBiped = try SteelMetalSolver(model: biped, options: opt)
        let repBiped = try compBiped.compile(options: SteelCompilationOptions(
            mode: .automatic,
            verifyOnFirstBake: true,
            verifyTolerance: 2e-3,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertEqual(repBiped.strategy, .dynamicsStage1TPerWorld)
        XCTAssertTrue(repBiped.injected)
        XCTAssertEqual(repBiped.verificationPassed, true)

        let stBiped = SteelState(model: biped)
        refBiped.upload(stBiped, resetSolverHistory: true)
        compBiped.upload(stBiped, resetSolverHistory: true)
        try refBiped.run(steps: 12, dt: dt)
        try compBiped.run(steps: 12, dt: dt)
        XCTAssertTrue(compBiped.lastStepUsedSpecializedDynamics)
        XCTAssertTrue(compBiped.lastStepUsedSpecializedResponse)

        var refBipedOut = SteelState(model: biped)
        var compBipedOut = SteelState(model: biped)
        refBiped.download(into: &refBipedOut)
        compBiped.download(into: &compBipedOut)
        XCTAssertLessThan(maxDiff(compBipedOut.q, refBipedOut.q), 5e-4)
        XCTAssertLessThan(maxDiff(compBipedOut.qd, refBipedOut.qd), 2e-3)
    }

    // MARK: - Review Regression Tests

    func testMultiWorldLoopClosureExtractionAndVelocityLimitedDriveParity() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-closure-extract-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let cache = SteelMetalBinaryCache()
        let dt: Float = 1.0 / 240.0

        var closureModel = makeConstrainedChainModel(worlds: 8, groundEnabled: false)
        // Velocity-limited drives on every DOF + loop closures connecting body 0 and body 3.
        for d in 0..<closureModel.dofCount {
            closureModel.targetKe[d] = 90
            closureModel.targetKd[d] = 8
            closureModel.velocityLimit[d] = 3.0
        }
        let nbPerW = closureModel.bodyCount / closureModel.worldCount
        closureModel.closureWorldStart = [0]
        for w in 0..<closureModel.worldCount {
            closureModel.closureBodyA.append(Int32(w * nbPerW + 0))
            closureModel.closureBodyB.append(Int32(w * nbPerW + 3))
            closureModel.closureRA.append(F3(0, 0, -0.12))
            closureModel.closureRB.append(F3(0, 0, 0.12))
            closureModel.closureRestRotation.append(Quat(ix: 0, iy: 0, iz: 0, r: 1))
            closureModel.closureLockRotation.append(1)
            closureModel.closureEnabled.append(true)
            closureModel.closureHingeAxisA.append(F3(0, 1, 0))
            closureModel.closureHingeAxisB.append(F3(0, 1, 0))
            closureModel.closureArmature.append(0.0)
            closureModel.closureDamping.append(0.0)
            closureModel.closureFracture.append(.infinity)
            closureModel.closureFractureLinear.append(0)
            closureModel.closureStartsReleased.append(0)
            closureModel.closureWorldStart.append(Int32(w + 1))
        }

        // Verify steelExtractWorldZeroModel preserves world-0 loop closures cleanly.
        let single = try XCTUnwrap(steelExtractWorldZeroModel(from: closureModel))
        XCTAssertEqual(single.closureBodyA, [0])
        XCTAssertEqual(single.closureBodyB, [3])
        XCTAssertEqual(single.closureWorldStart, [0, 1])
        XCTAssertEqual(single.closureLockRotation, [1])
        XCTAssertEqual(single.closureEnabled, [true])
        XCTAssertEqual(single.closureRA, [F3(0, 0, -0.12)])
        XCTAssertEqual(single.closureRB, [F3(0, 0, 0.12)])

        // Non-uniform closure parameters across worlds must be rejected.
        var nonUniformClosure = closureModel
        nonUniformClosure.closureRA[3] = F3(0, 0, -0.25)
        XCTAssertNotNil(steelValidateUniformWorldParameters(model: nonUniformClosure))

        var opt = SteelOptions()
        opt.iterations = 12
        let ref = try SteelMetalSolver(model: closureModel, options: opt)
        let comp = try SteelMetalSolver(model: closureModel, options: opt)
        let report = try comp.compile(options: SteelCompilationOptions(
            mode: .automatic,
            verifyOnFirstBake: true,
            verifyTolerance: 2e-3,
            verifySteps: 2,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertEqual(report.strategy, .dynamicsStage1TPerWorld)
        XCTAssertTrue(report.injected)
        XCTAssertEqual(report.verificationPassed, true)

        let st0 = SteelState(model: closureModel)
        ref.upload(st0, resetSolverHistory: true)
        comp.upload(st0, resetSolverHistory: true)
        try ref.run(steps: 12, dt: dt)
        try comp.run(steps: 12, dt: dt)
        XCTAssertTrue(comp.lastStepUsedSpecializedDynamics)

        var refOut = SteelState(model: closureModel)
        var compOut = SteelState(model: closureModel)
        ref.download(into: &refOut)
        comp.download(into: &compOut)
        XCTAssertLessThan(maxDiff(compOut.q, refOut.q), 5e-4)
        XCTAssertLessThan(maxDiff(compOut.qd, refOut.qd), 2e-3)
    }

    func testConstraintOptionMutationAndPredictiveContactOverflowSafety() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-opt-inval-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let cache = SteelMetalBinaryCache()
        let dt: Float = 1.0 / 240.0

        // 1. Mutating frictionModel (.patch <-> .point) must invalidate specialized steel_gs_solve.
        var boxArts: [SteelArticulation] = []
        for _ in 0..<6 {
            let body = SteelBody(
                mass: 1.0, inertia: F3(0.02, 0.02, 0.02),
                shape: .box(F3(0.1, 0.1, 0.1)), friction: 0.6)
            let joint = SteelJoint(type: .free, parent: -1, child: 0)
            boxArts.append(SteelArticulation(bodies: [body], joints: [joint]))
        }
        var boxModel = SteelModel(articulations: boxArts, worlds: 32, allowWorldRootForest: true)
        boxModel.groundEnabled = true
        for w in 0..<32 {
            for i in 0..<6 {
                boxModel.initialQ[w * 42 + i * 7 + 2] = 0.12 + Float(i) * 0.22
                boxModel.initialQ[w * 42 + i * 7 + 6] = 1.0
            }
        }
        var opt = SteelOptions()
        opt.iterations = 8
        opt.frictionModel = .patch
        let ref = try SteelMetalSolver(model: boxModel, options: opt, device: device)
        let comp = try SteelMetalSolver(model: boxModel, options: opt, device: device)
        let rep = try comp.compile(options: SteelCompilationOptions(
            mode: .automatic,
            verifyOnFirstBake: true,
            verifyTolerance: 2e-3,
            verifySteps: 2,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertTrue(rep.injected)
        XCTAssertEqual(rep.verificationPassed, true)
        // Constraint pipeline cold-compiled -> report must not falsely claim memory cache hit.
        XCTAssertFalse(rep.fromMemoryCache)

        let st0 = SteelState(model: boxModel)
        ref.upload(st0, resetSolverHistory: true)
        comp.upload(st0, resetSolverHistory: true)
        try ref.run(steps: 2, dt: dt)
        try comp.run(steps: 2, dt: dt)
        XCTAssertTrue(comp.lastStepUsedSpecializedGsSolve)

        // Mutating .patch -> .point must invalidate specialized steel_gs_solve.
        ref.options.frictionModel = .point
        comp.options.frictionModel = .point
        try ref.run(steps: 4, dt: dt)
        try comp.run(steps: 4, dt: dt)
        XCTAssertFalse(
            comp.lastStepUsedSpecializedGsSolve,
            "Mutating frictionModel .patch -> .point must invalidate specialized steel_gs_solve")
        var refOut = SteelState(model: boxModel)
        var compOut = SteelState(model: boxModel)
        ref.download(into: &refOut)
        comp.download(into: &compOut)
        XCTAssertLessThan(maxDiff(compOut.q, refOut.q), 5e-4)

        // 2. Mutating speculativeContactGapMax on a solver allocated without predictive contacts
        //    must invalidate stamped hooks AND keep context.predictsContacts == false (no bBodySpeed OOB).
        let biped = makeFreeBipedModel(worlds: 4, groundEnabled: true)
        var nonPredOpt = SteelOptions()
        nonPredOpt.speculativeContactGapMax = nil
        let solver = try SteelMetalSolver(model: biped, options: nonPredOpt, device: device)
        XCTAssertFalse(solver.compilationProfile.predictsContacts)
        let dynEncoder = try SteelMetalCodegen.compileDynamicsEncoder(
            for: biped, options: nonPredOpt, device: device)
        // Install WITHOUT expectedDynamicsOptions to verify buffer-length guard directly.
        solver.specializationHooks = SteelMetalSpecializationHooks(
            dynamicsEncoder: dynEncoder,
            expectedModelRevision: solver.currentModelRevision)
        solver.options.speculativeContactGapMax = 0.05
        XCTAssertFalse(solver.compilationProfile.predictsContacts)
        try solver.run(steps: 2, dt: dt)
        XCTAssertTrue(solver.lastStepUsedSpecializedDynamics)
        var out = SteelState(model: biped)
        solver.download(into: &out)
        XCTAssertTrue(out.q.allSatisfy(\.isFinite))
        XCTAssertTrue(out.qd.allSatisfy(\.isFinite))
    }

    func testSparseLFactorBufferGpuZeroFillAfterGeneralFallback() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-gpuzero-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let cache = SteelMetalBinaryCache()
        let dt: Float = 1.0 / 240.0

        // 12-DOF branched biped has non-ancestor off-diagonal entries in bL skipped by sparse-L kernels.
        let model = makeFreeBipedModel(worlds: 4, groundEnabled: true)
        let ref = try SteelMetalSolver(model: model, options: SteelOptions(), device: device)
        let comp = try SteelMetalSolver(model: model, options: SteelOptions(), device: device)

        let rep = try comp.compile(options: SteelCompilationOptions(
            mode: .dynamicsStage,
            verifyOnFirstBake: true,
            verifyTolerance: 2e-3,
            verifySteps: 2,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertTrue(rep.injected)
        let savedHooks = comp.specializationHooks

        let st0 = SteelState(model: model)
        ref.upload(st0, resetSolverHistory: true)
        comp.upload(st0, resetSolverHistory: true)

        // Step 1: run compiled dynamics.
        try ref.run(steps: 2, dt: dt)
        try comp.run(steps: 2, dt: dt)
        XCTAssertTrue(comp.lastStepUsedSpecializedDynamics)

        // Step 2: fall back to general dynamics, then poison bL with garbage values to simulate
        // stale off-ancestor data before re-enabling compiled dynamics without CPU zeroing.
        comp.clearCompiledHooks()
        try ref.run(steps: 1, dt: dt)
        try comp.run(steps: 1, dt: dt)
        XCTAssertFalse(comp.lastStepUsedSpecializedDynamics)

        let lCount = comp.bL.length / MemoryLayout<Float>.stride
        let lPtr = comp.bL.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<lCount { lPtr[i] = 1234.5 }

        // Step 3: re-install compiled hooks -> GPU fillZero must clear stale bL before sparse-L runs.
        comp.specializationHooks = savedHooks
        try ref.run(steps: 4, dt: dt)
        try comp.run(steps: 4, dt: dt)
        XCTAssertTrue(comp.lastStepUsedSpecializedDynamics)

        var refOut = SteelState(model: model)
        var compOut = SteelState(model: model)
        ref.download(into: &refOut)
        comp.download(into: &compOut)
        XCTAssertLessThan(maxDiff(compOut.q, refOut.q), 5e-4)
        XCTAssertLessThan(maxDiff(compOut.qd, refOut.qd), 2e-3)
        // Verify off-ancestor entry (leg 1 DOF 9 vs leg 0 DOF 6) was actually zeroed on GPU.
        XCTAssertEqual(lPtr[9 * 12 + 6], 0.0, accuracy: 1e-6)
    }

    func testMultiWorldGsSolveVerificationParity() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal device") }
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-compiler-gssolve-ver-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let cache = SteelMetalBinaryCache()
        let dt: Float = 1.0 / 240.0

        // 64 worlds x 10 identical 4-DOF revolute chains (40 DOFs/world, longestFactorRow = 8)
        // -> selects L=8 (4 worlds/SIMDgroup) and verifies cross-lane isolation on a 4-world
        // verification batch with distinct per-world perturbed states!
        var chainArts: [SteelArticulation] = []
        for idx in 0..<10 {
            let xOff = Float(idx) * 0.6
            var bodies: [SteelBody] = []
            var joints: [SteelJoint] = []
            for seg in 0..<4 {
                bodies.append(SteelBody(
                    mass: 1.0, inertia: F3(0.02, 0.02, 0.02),
                    com: F3(0, 0, -0.1),
                    shape: seg == 3 ? .sphere(radius: 0.08) : .none,
                    friction: 0.6))
                var j = SteelJoint(
                    type: .revolute,
                    parent: Int32(seg == 0 ? -1 : seg - 1),
                    child: Int32(seg),
                    parentAnchor: Transform(
                        position: seg == 0 ? F3(xOff, 0, 0.65) : F3(0, 0, -0.18),
                        rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 1, 0),
                    armature: 0.02)
                j.targetKe = 60
                j.targetKd = 5
                j.limitLower = -1.2
                j.limitUpper = 1.2
                joints.append(j)
            }
            chainArts.append(SteelArticulation(bodies: bodies, joints: joints))
        }
        var model = SteelModel(articulations: chainArts, worlds: 64, allowWorldRootForest: true)
        model.groundEnabled = true
        for w in 0..<64 {
            let qBase = w * 40
            for d in 0..<40 {
                model.initialQ[qBase + d] = 0.2 * sin(Float(w + 1) * 0.13 + Float(d) * 0.17)
            }
        }
        var opt = SteelOptions()
        opt.iterations = 10
        let ref = try SteelMetalSolver(model: model, options: opt, device: device)
        let comp = try SteelMetalSolver(model: model, options: opt, device: device)
        let report = try comp.compile(options: SteelCompilationOptions(
            mode: .automatic,
            verifyOnFirstBake: true,
            verifyTolerance: 2e-3,
            verifySteps: 2,
            cacheDirectory: tempDir,
            allowFallbackOnVerificationFailure: false,
            binaryCache: cache))
        XCTAssertTrue(report.injected)
        XCTAssertEqual(report.verificationPassed, true)
        XCTAssertFalse(report.fromMemoryCache, "Constraint-only cold compile must not report fromMemoryCache == true")
        XCTAssertNil(comp.specializationHooks?.dynamicsEncoder)
        XCTAssertNotNil(comp.specializationHooks?.gsSolveSpecialization)
        XCTAssertEqual(comp.specializationHooks?.gsSolveSpecialization?.worldLanes, 8)

        let st0 = SteelState(model: model)
        ref.upload(st0, resetSolverHistory: true)
        comp.upload(st0, resetSolverHistory: true)
        try ref.run(steps: 10, dt: dt)
        try comp.run(steps: 10, dt: dt)
        XCTAssertTrue(comp.lastStepUsedSpecializedGsSolve)

        var refOut = SteelState(model: model)
        var compOut = SteelState(model: model)
        ref.download(into: &refOut)
        comp.download(into: &compOut)
        XCTAssertLessThan(maxDiff(compOut.q, refOut.q), 5e-4)
        XCTAssertLessThan(maxDiff(compOut.qd, refOut.qd), 2e-3)
    }
}

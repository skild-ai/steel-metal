// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import Solver
import SteelRefBase
import SteelRefSolver
import SteelRefTools

@inline(__always)
private func codegenTargetToCRef(_ target: SteelCodegenTarget) -> Int32 {
    switch target {
    case .cpp20: return Int32(STEEL_REF_CODEGEN_CPP20.rawValue)
    case .metalSL: return Int32(STEEL_REF_CODEGEN_METAL_SL.rawValue)
    case .cuda: return Int32(STEEL_REF_CODEGEN_CUDA.rawValue)
    case .cpp20Simd: return Int32(STEEL_REF_CODEGEN_CPP20_SIMD.rawValue)
    }
}

private func readCString(_ query: (UnsafeMutablePointer<CChar>?, Int) -> Int) -> String {
    let needed = query(nil, 0)
    guard needed > 0 else { return "" }
    var buf = [CChar](repeating: 0, count: needed + 1)
    _ = buf.withUnsafeMutableBufferPointer { pBuf in
        query(pBuf.baseAddress, needed + 1)
    }
    return String(cString: buf)
}

/// Target language for emitting baked articulation kernels from `SteelTraceTape`.
public enum SteelCodegenTarget: Int32, Sendable, Hashable {
    case cpp20 = 0
    case metalSL = 1
    case cuda = 2
    case cpp20Simd = 3
}

/// Bitmask selecting physical parameters kept as runtime symbolic inputs instead of baked literals.
public struct SteelBakeDynamicMask: OptionSet, Sendable, Hashable {
    public let rawValue: UInt32
    public init(rawValue: UInt32) { self.rawValue = rawValue }

    public static let none        = SteelBakeDynamicMask([])
    public static let massInertia = SteelBakeDynamicMask(rawValue: UInt32(STEEL_REF_BAKE_DYNAMIC_MASS_INERTIA.rawValue))
    public static let drives      = SteelBakeDynamicMask(rawValue: UInt32(STEEL_REF_BAKE_DYNAMIC_DRIVES.rawValue))
    public static let limits      = SteelBakeDynamicMask(rawValue: UInt32(STEEL_REF_BAKE_DYNAMIC_LIMITS.rawValue))
    public static let damping     = SteelBakeDynamicMask(rawValue: UInt32(STEEL_REF_BAKE_DYNAMIC_DAMPING.rawValue))
}

/// Configuration controlling symbolic tracing, loop rolling, scheduling, fission, and domain randomization.
public struct SteelBakeConfig: Sendable, Hashable {
    public var useReverseCholesky: Bool
    public var loopRolledPGS: Bool
    public var scheduleLiveRange: Bool
    public var dynamicMask: SteelBakeDynamicMask
    public var fissionDofThreshold: Int
    public var fissionLiveThreshold: Int

    public init(
        useReverseCholesky: Bool = true,
        loopRolledPGS: Bool = true,
        scheduleLiveRange: Bool = true,
        dynamicMask: SteelBakeDynamicMask = .none,
        fissionDofThreshold: Int = 28,
        fissionLiveThreshold: Int = 420
    ) {
        self.useReverseCholesky = useReverseCholesky
        self.loopRolledPGS = loopRolledPGS
        self.scheduleLiveRange = scheduleLiveRange
        self.dynamicMask = dynamicMask
        self.fissionDofThreshold = fissionDofThreshold
        self.fissionLiveThreshold = fissionLiveThreshold
    }

    func toC() -> steel_ref_bake_config {
        steel_ref_bake_config(
            use_reverse_cholesky: useReverseCholesky,
            loop_rolled_pgs: loopRolledPGS,
            schedule_live_range: scheduleLiveRange,
            dynamic_mask: dynamicMask.rawValue,
            fission_dof_threshold: Int32(fissionDofThreshold),
            fission_live_threshold: Int32(fissionLiveThreshold)
        )
    }
}

/// Summary statistics and live-range register pressure metrics for a `SteelTraceTape`.
public struct SteelTraceTapeStats: Sendable, Equatable {
    public let totalNodes: Int
    public let arithNodes: Int
    public let transNodes: Int
    public let selectNodes: Int
    public let inputNodes: Int
    public let constNodes: Int
    public let outputCount: Int
    public let loopCount: Int
    public let callCount: Int
    public let loopBodyNodes: Int
    public let peakLiveValues: Int
    public let scheduledPeakLiveValues: Int

    init(_ c: steel_ref_tape_stats) {
        totalNodes = Int(c.total_nodes)
        arithNodes = Int(c.arith_nodes)
        transNodes = Int(c.trans_nodes)
        selectNodes = Int(c.select_nodes)
        inputNodes = Int(c.input_nodes)
        constNodes = Int(c.const_nodes)
        outputCount = Int(c.output_count)
        loopCount = Int(c.loop_count)
        callCount = Int(c.call_count)
        loopBodyNodes = Int(c.loop_body_nodes)
        peakLiveValues = Int(c.peak_live_values)
        scheduledPeakLiveValues = Int(c.scheduled_peak_live_values)
    }

    init(
        totalNodes: Int,
        inputNodes: Int = 0,
        outputCount: Int = 0,
        peakLiveValues: Int = 0,
        scheduledPeakLiveValues: Int = 0
    ) {
        self.totalNodes = totalNodes
        self.arithNodes = 0
        self.transNodes = 0
        self.selectNodes = 0
        self.inputNodes = inputNodes
        self.constNodes = 0
        self.outputCount = outputCount
        self.loopCount = 0
        self.callCount = 0
        self.loopBodyNodes = 0
        self.peakLiveValues = peakLiveValues
        self.scheduledPeakLiveValues = scheduledPeakLiveValues
    }
}

/// Strategy chosen by the deterministic compilation profitability model.
public enum SteelCompilationStrategy: Int32, Sendable, Hashable {
    case fallbackGeneral = 0
    case fullStep1TPerWorld = 1
    case dynamicsStage1TPerWorld = 2
    case stagedDynamics = 3
}

/// Output of `chooseCompilationPlan`.
public struct SteelCompilationDecision: Sendable, Equatable {
    public let strategy: SteelCompilationStrategy
    public let dofsPerWorld: Int
    public let worldCount: Int
    public let estimatedNodes: Int
    public let estimatedPeakLive: Int

    init(_ c: steel_ref_compilation_decision) {
        strategy = SteelCompilationStrategy(rawValue: c.strategy) ?? .fallbackGeneral
        dofsPerWorld = Int(c.dofs_per_world)
        worldCount = Int(c.world_count)
        estimatedNodes = Int(c.estimated_nodes)
        estimatedPeakLive = Int(c.estimated_peak_live)
    }
}

/// Recorded structured SSA DAG of an articulation or world's kinematics, dynamics, or full step.
public final class SteelTraceTape {
    let ptr: OpaquePointer

    init(_ ptr: OpaquePointer) {
        self.ptr = ptr
    }

    deinit {
        steel_ref_tape_destroy(ptr)
    }

    public var nodeCount: Int {
        Int(steel_ref_tape_node_count(ptr))
    }

    public var outputCount: Int {
        Int(steel_ref_tape_output_count(ptr))
    }

    public var stats: SteelTraceTapeStats {
        var st = steel_ref_tape_stats()
        steel_ref_tape_get_stats(ptr, &st)
        return SteelTraceTapeStats(st)
    }

    public func emitCode(
        functionName: String = "baked_kernel",
        target: SteelCodegenTarget = .cpp20,
        singlePrecision: Bool = true
    ) -> String {
        let cTarget = codegenTargetToCRef(target)
        return functionName.withCString { namePtr in
            readCString { buf, cap in
                steel_ref_tape_emit_code(ptr, namePtr, cTarget, singlePrecision, buf, cap)
            }
        }
    }

    /// Emit batched Metal full-step kernels (`<prefix>_substep_aos`, `<prefix>_frame_aos`,
    /// `<prefix>_substep_soa`, `<prefix>_frame_soa`, and `<prefix>_solver_full_step`).
    public func emitMetalWorldStep(
        prefix: String = "baked_world",
        coordCount: Int,
        dofCount: Int,
        scheduleLiveRange: Bool = true
    ) -> String {
        prefix.withCString { pfxPtr in
            readCString { buf, cap in
                steel_ref_tape_emit_metal_world_step(
                    ptr, pfxPtr, Int32(coordCount), Int32(dofCount), scheduleLiveRange, buf, cap)
            }
        }
    }

    /// Emit a standalone 1-thread-per-world Metal compute kernel implementing
    /// `SteelMetalDynamicsEncoder` from a tape produced by `traceWorldMetalDynamics(world:)`.
    public func emitMetalDynamicsKernel(kernelName: String = "steel_baked_dynamics") -> String {
        kernelName.withCString { namePtr in
            readCString { buf, cap in
                steel_ref_tape_emit_metal_dynamics_kernel(ptr, namePtr, buf, cap)
            }
        }
    }

    /// Emit a standalone 1-thread-per-world Metal compute kernel implementing an unconstrained
    /// full-step rollout from a tape produced by `traceWorldMetalFullStep(world:)`.
    public func emitMetalFullStepKernel(kernelName: String = "steel_baked_full_step") -> String {
        kernelName.withCString { namePtr in
            readCString { buf, cap in
                steel_ref_tape_emit_metal_full_step_kernel(ptr, namePtr, buf, cap)
            }
        }
    }

    /// Emit a per-articulation-class parallel Metal dynamics kernel (`buffer(0..15)` ABI).
    public func emitMetalArticulationDynamicsKernel(
        kernelName: String = "steel_baked_art_dyn",
        coordCountWorld: Int,
        dofCountWorld: Int,
        bodyCountWorld: Int,
        artCountWorld: Int,
        lStrideWorld: Int
    ) -> String {
        kernelName.withCString { namePtr in
            readCString { buf, cap in
                steel_ref_tape_emit_metal_articulation_dynamics_kernel(
                    ptr, namePtr,
                    UInt32(coordCountWorld), UInt32(dofCountWorld),
                    UInt32(bodyCountWorld), UInt32(artCountWorld),
                    UInt32(lStrideWorld), buf, cap)
            }
        }
    }
}

/// 2-stage in-place fissioned Metal dynamics plan for a single articulation class
/// (`stage0: FK+ID+Tau+CRBA -> H_nz in L, tau in vHat`, `stage1: SparseReverseChol+Predictor`).
public final class SteelStagedArticulationMetalPlan {
    let ptr: OpaquePointer

    init(_ ptr: OpaquePointer) {
        self.ptr = ptr
    }

    deinit {
        steel_ref_staged_art_metal_destroy(ptr)
    }

    public var summary: (stage0: SteelTraceTapeStats, stage1: SteelTraceTapeStats, hnzCount: Int) {
        var s0 = steel_ref_tape_stats()
        var s1 = steel_ref_tape_stats()
        var hnz: Int32 = 0
        steel_ref_staged_art_metal_stats(ptr, &s0, &s1, &hnz)
        return (SteelTraceTapeStats(s0), SteelTraceTapeStats(s1), Int(hnz))
    }

    public func emitMetal(
        prefix: String = "steel_staged_art",
        coordCountWorld: Int,
        dofCountWorld: Int,
        bodyCountWorld: Int,
        artCountWorld: Int,
        lStrideWorld: Int
    ) -> String {
        prefix.withCString { pfxPtr in
            readCString { buf, cap in
                steel_ref_staged_art_metal_emit(
                    ptr, pfxPtr,
                    UInt32(coordCountWorld), UInt32(dofCountWorld),
                    UInt32(bodyCountWorld), UInt32(artCountWorld),
                    UInt32(lStrideWorld), buf, cap)
            }
        }
    }
}

/// Optional symbolic tracing, kernel codegen, articulation baking, and differential verification
/// extensions on `SteelCPUSolver`. Kept in `SolverTools` so core `Solver` builds and links
/// without any dependency on `SteelRefTools`.
extension SteelCPUSolver {
    /// Trace forward kinematics of articulation `art` directly from the solver's live authoritative model.
    public func traceArticulationFK(art: Int) -> SteelTraceTape? {
        steel_ref_trace_solver_articulation_fk(refSolver, Int32(art)).map(SteelTraceTape.init)
    }

    /// Trace fused FK -> ID -> Tau -> CRBA -> Cholesky -> Predictor dynamics of articulation `art`
    /// directly from the solver's live authoritative model and options.
    public func traceArticulationDynamics(art: Int, dt: Float = 0) -> SteelTraceTape? {
        _ = dt
        return steel_ref_trace_solver_articulation_dynamics(refSolver, Int32(art)).map(SteelTraceTape.init)
    }

    /// Trace a full world's Metal-ABI fused dynamics stage directly from this solver's live model and options.
    public func traceWorldMetalDynamics(world: Int = 0) -> SteelTraceTape? {
        steel_ref_trace_solver_world_metal_dynamics(refSolver, Int32(world)).map(SteelTraceTape.init)
    }

    /// Trace a full world's unconstrained fused substep (dynamics + integration) directly from
    /// this solver's live authoritative model and options.
    public func traceWorldMetalFullStep(world: Int = 0) -> SteelTraceTape? {
        steel_ref_trace_solver_world_metal_full_step(refSolver, Int32(world)).map(SteelTraceTape.init)
    }

    /// Trace one complete contact-free substep of `world` (prescale -> FK -> ID -> Tau -> CRBA ->
    /// Cholesky -> Predictor -> Joint Limits/Drives/VelLimits PGS -> Integrate).
    public func traceWorldFullStep(
        world: Int = 0,
        config: SteelBakeConfig = SteelBakeConfig()
    ) -> SteelTraceTape? {
        var c = config.toC()
        return steel_ref_trace_solver_world_full_step(refSolver, Int32(world), &c).map(SteelTraceTape.init)
    }

    /// Deterministic 64-bit cache key for compiled kernels of `world`.
    public func worldCompilationHash(
        world: Int = 0,
        config: SteelBakeConfig = SteelBakeConfig()
    ) -> UInt64 {
        var c = config.toC()
        return steel_ref_solver_world_compilation_hash(refSolver, Int32(world), &c)
    }

    /// Deterministic 64-bit morphology & dynamics hash for a single articulation `art`.
    public func articulationMetalHash(art: Int) -> UInt64 {
        steel_ref_solver_articulation_metal_hash(refSolver, Int32(art))
    }

    /// Trace single articulation `art`'s Metal dynamics stage (1 thread per articulation instance).
    public func traceArticulationMetalDynamics(art: Int) -> SteelTraceTape? {
        steel_ref_solver_trace_articulation_metal_dynamics(refSolver, Int32(art))
            .map(SteelTraceTape.init)
    }

    /// Trace single articulation `art`'s in-place 2-stage fissioned Metal dynamics plan.
    public func traceArticulationMetalStagedDynamics(art: Int) -> SteelStagedArticulationMetalPlan? {
        steel_ref_solver_trace_articulation_metal_staged_dynamics(refSolver, Int32(art))
            .map(SteelStagedArticulationMetalPlan.init)
    }

    /// Emit static ancestor-tree sparse solve helpers for `Solver.metal`'s `steel_response`.
    public func emitMetalSparseResponseHelpers(world: Int = 0) -> String {
        readCString { buf, cap in
            steel_ref_solver_emit_metal_sparse_response_helpers(refSolver, Int32(world), buf, cap)
        }
    }

    /// Evaluate the deterministic compilation profitability model for this solver.
    public func chooseCompilationPlan(
        worldCount: Int? = nil,
        hasDynamicContacts: Bool = false,
        config: SteelBakeConfig = SteelBakeConfig()
    ) -> SteelCompilationDecision {
        var c = config.toC()
        let dec = steel_ref_solver_choose_compilation_plan(
            refSolver, Int32(worldCount ?? model.worldCount), hasDynamicContacts, &c)
        return SteelCompilationDecision(dec)
    }

    /// Emit a standalone C++20, C++20 SIMD, MetalSL, or CUDA kernel from a traced articulation tape.
    public func emitBakedKernel(
        tape: SteelTraceTape,
        functionName: String = "baked_kernel",
        target: SteelCodegenTarget = .cpp20,
        singlePrecision: Bool = true
    ) -> String {
        tape.emitCode(functionName: functionName, target: target, singlePrecision: singlePrecision)
    }

    /// Bake articulation `art`'s dynamics from the solver's live authoritative model and options
    /// into a `TraceTape`-backed specialization kernel and inject it into this solver's
    /// `SpecializationRegistry`.
    public func injectBakedArticulation(
        art: Int,
        dt: Float = 0,
        byMorphologyHash: Bool = false,
        verify: Bool = false,
        absTol: Double = 1e-4,
        relTol: Double = 1e-3,
        abortOnFailure: Bool = false
    ) throws {
        _ = dt
        let createdNew = (refRegistry == nil)
        if refRegistry == nil {
            guard let reg = steel_ref_registry_create() else {
                throw SteelConfigurationError.unsupported("failed to allocate SteelRef specialization registry")
            }
            refRegistry = reg
            steel_ref_solver_set_registry(refSolver, reg)
        }
        guard let reg = refRegistry else { return }
        let rc = steel_ref_registry_register_baked_solver_articulation(
            reg, refSolver, Int32(art), byMorphologyHash)
        guard rc == Int32(STEEL_REF_OK.rawValue) else {
            if createdNew {
                clearCompiledHooks()
            }
            throw SteelConfigurationError.unsupported("failed to bake articulation \(art) (status \(rc))")
        }
        steel_ref_registry_enable_verifier(reg, verify, absTol, relTol, abortOnFailure)
    }

    /// Trace, bake, differentially verify, and inject specialized articulation dynamics kernels
    /// into this `SteelCPUSolver`.
    ///
    /// Live model edits and runtime dynamics-option changes automatically invalidate stale baked
    /// kernels via `SpecializationRegistry` morphology and options hashes. Throwing errors leave
    /// any previously installed hooks intact.
    @discardableResult
    public func compile(
        dt: Float = 1.0 / 240.0,
        verify: Bool = true,
        verifyTolerance: Float = 2e-3,
        verifySteps: Int = 2,
        allowFallbackOnVerificationFailure: Bool = true,
        allowFallbackOnIneligibility: Bool = true
    ) throws -> SteelCPUCompilationReport {
        let t0 = CFAbsoluteTimeGetCurrent()
        let totalArticulations = model.articulationCount

        func handleIneligible(_ reason: String) throws -> SteelCPUCompilationReport {
            if !allowFallbackOnIneligibility {
                throw SteelCompilationError.unsupportedModel(reason)
            }
            clearCompiledHooks()
            return SteelCPUCompilationReport(
                bakedArticulations: 0,
                totalArticulations: totalArticulations,
                compileMs: (CFAbsoluteTimeGetCurrent() - t0) * 1000.0,
                verificationPassed: nil,
                maxError: 0,
                injected: false)
        }

        if totalArticulations <= 0 {
            return try handleIneligible("model has no articulations to compile")
        }
        if model.hasDahlHysteresis {
            return try handleIneligible("CPU compilation does not support Dahl joint hysteresis")
        }
        if options.observables.contains(.bodyParentForce) {
            return try handleIneligible("CPU compilation does not support .bodyParentForce observables")
        }

        guard let newReg = steel_ref_registry_create() else {
            throw SteelConfigurationError.unsupported("failed to allocate SteelRef specialization registry")
        }
        var ownsNewReg = true
        defer {
            if ownsNewReg {
                steel_ref_registry_destroy(newReg)
            }
        }

        // For uniform multi-world models, bake world 0's articulations once by morphology hash so
        // every replica shares the compiled tape while still auto-invalidating per-world on live
        // mass/inertia/DOF/frame edits.
        let isUniformMultiWorld = model.worldCount > 1
            && steelValidateUniformWorldParameters(model: model) == nil
        let artsToBake: Range<Int>
        let registerByMorphology: Bool
        let coverageMultiplier: Int
        if isUniformMultiWorld {
            let artsPerWorld = totalArticulations / model.worldCount
            artsToBake = 0..<artsPerWorld
            registerByMorphology = true
            coverageMultiplier = model.worldCount
        } else {
            artsToBake = 0..<totalArticulations
            registerByMorphology = false
            coverageMultiplier = 1
        }

        var bakedArticulations = 0
        for art in artsToBake {
            let jStart = Int(model.articulationJointStart[art])
            let jEnd = Int(model.articulationJointStart[art + 1])
            guard jEnd > jStart, model.articulationDofCount[art] > 0 else { continue }
            let rc = steel_ref_registry_register_baked_solver_articulation(
                newReg, refSolver, Int32(art), registerByMorphology)
            if rc == Int32(STEEL_REF_OK.rawValue) {
                bakedArticulations += coverageMultiplier
            }
        }

        guard bakedArticulations > 0 else {
            return try handleIneligible("no eligible articulations could be baked for CPU specialization")
        }

        var maxError: Float = 0
        var verificationPassed: Bool? = nil

        if verify {
            let steps = max(1, verifySteps)
            let verifyDT: Float = (dt.isFinite && dt > 0) ? dt : (1.0 / 240.0)
            let canVerifySingleWorld = isUniformMultiWorld
                && model.mimicConstraints.isEmpty
                && !model.hasCableJoints
                && model.kinematicRotations.isEmpty
            let verifyModel: SteelModel
            if canVerifySingleWorld, let single = steelExtractWorldZeroModel(from: model) {
                verifyModel = single
            } else {
                verifyModel = model
            }
            let verifyConfig = SteelSolverConfiguration(
                articulatedContactResponse: articulatedContactResponse)
            let refCopy = try SteelCPUSolver(
                model: verifyModel,
                options: options,
                configuration: verifyConfig,
                capacity: capacity,
                contactStorage: .compatible)
            let bakedCopy = try SteelCPUSolver(
                model: verifyModel,
                options: options,
                configuration: verifyConfig,
                capacity: capacity,
                contactStorage: .compatible)

            // Preserve per-world authored gravities when copying `model` for verification; only
            // override with uniform `self.gravity` when no authored per-world table applies or the
            // caller explicitly overrode runtime uniform gravity away from `model.gravity`.
            if verifyModel.initialArticulationGravities.isEmpty {
                if model.initialArticulationGravities.isEmpty || gravity != model.gravity {
                    refCopy.gravity = gravity
                    bakedCopy.gravity = gravity
                }
            } else if !verifyModel.worldGravities.isEmpty && gravity != model.gravity {
                refCopy.gravity = gravity
                bakedCopy.gravity = gravity
            }

            steel_ref_solver_set_registry(bakedCopy.refSolver, newReg)
            defer {
                steel_ref_solver_set_registry(bakedCopy.refSolver, nil)
            }

            let testStates: [SteelState] = [
                SteelState(model: verifyModel),
                steelMakePerturbedState(model: verifyModel),
            ]
            let emptyContacts = RigidContactStream(capacity: 0)
            var worst: Float = 0
            for st0 in testStates {
                refCopy.resetHistory()
                bakedCopy.resetHistory()
                var refState = st0
                var bakedState = st0
                for _ in 0..<steps {
                    if verifyModel.kinematicRotations.isEmpty {
                        try refCopy.stepChecked(&refState, dt: verifyDT)
                        try bakedCopy.stepChecked(&bakedState, dt: verifyDT)
                    } else {
                        try refCopy.step(&refState, contacts: emptyContacts, dt: verifyDT)
                        try bakedCopy.step(&bakedState, contacts: emptyContacts, dt: verifyDT)
                    }
                    worst = max(
                        worst,
                        steelMaxAbsDiff(bakedState.q, refState.q),
                        steelMaxAbsDiff(bakedState.qd, refState.qd))
                }
            }
            maxError = worst
            let passed = worst.isFinite && worst <= verifyTolerance
            verificationPassed = passed

            if !passed {
                let compileMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
                if allowFallbackOnVerificationFailure {
                    clearCompiledHooks()
                    return SteelCPUCompilationReport(
                        bakedArticulations: 0,
                        totalArticulations: totalArticulations,
                        compileMs: compileMs,
                        verificationPassed: false,
                        maxError: maxError,
                        injected: false)
                }
                throw SteelCompilationError.verificationFailed(
                    maxError: maxError, tolerance: verifyTolerance)
            }
        }

        // Transactional swap: attach newReg first, then destroy any prior registry without leaking.
        let previousReg = refRegistry
        steel_ref_solver_set_registry(refSolver, newReg)
        refRegistry = newReg
        ownsNewReg = false
        if let previousReg {
            steel_ref_registry_destroy(previousReg)
        }

        return SteelCPUCompilationReport(
            bakedArticulations: bakedArticulations,
            totalArticulations: totalArticulations,
            compileMs: (CFAbsoluteTimeGetCurrent() - t0) * 1000.0,
            verificationPassed: verificationPassed,
            maxError: maxError,
            injected: true)
    }

    /// Detach and destroy any compiled specialization registry on this solver,
    /// restoring the general `SteelRef` execution path.
    public func clearCompiledHooks() {
        steel_ref_solver_set_registry(refSolver, nil)
        if let reg = refRegistry {
            steel_ref_registry_destroy(reg)
            refRegistry = nil
        }
    }

    /// True when this solver currently has compiled articulation hooks installed.
    public var hasCompiledHooks: Bool {
        refRegistry != nil
    }

    /// Total differential verification reports collected by the attached `SpecializationRegistry`.
    public var verifierReportCount: Int {
        guard let reg = refRegistry else { return 0 }
        return Int(steel_ref_registry_verifier_report_count(reg))
    }

    /// Number of failed differential verification reports in the attached `SpecializationRegistry`.
    public var verifierFailureCount: Int {
        guard let reg = refRegistry else { return 0 }
        return Int(steel_ref_registry_verifier_failure_count(reg))
    }
}

/// Diagnostic report returned by `SteelCPUSolver.compile(...)`.
public struct SteelCPUCompilationReport: Sendable {
    public let bakedArticulations: Int
    public let totalArticulations: Int
    public let compileMs: Double
    public let verificationPassed: Bool?
    public let maxError: Float
    public let injected: Bool

    public init(
        bakedArticulations: Int,
        totalArticulations: Int,
        compileMs: Double,
        verificationPassed: Bool?,
        maxError: Float,
        injected: Bool
    ) {
        self.bakedArticulations = bakedArticulations
        self.totalArticulations = totalArticulations
        self.compileMs = compileMs
        self.verificationPassed = verificationPassed
        self.maxError = maxError
        self.injected = injected
    }
}

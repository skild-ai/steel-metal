// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import Solver

// MARK: - SteelMetalSolver Compilation Orchestrator

extension SteelMetalSolver {
    /// Remove any compiled Metal hooks and restore the general solver path.
    public func clearCompiledHooks() {
        compiledFullStepHook = nil
        specializationHooks = nil
    }

    /// Symbolically trace, compile (with persistent `MTLBinaryArchive` caching), differentially
    /// verify against `SteelRef` / `SteelMetalSolver`, and automatically wire the resulting Metal
    /// kernel into this `SteelMetalSolver`.
    ///
    /// Live model edits and `SteelOptions` mutations automatically invalidate the installed hook
    /// and transparently fall back to the general solver until `compile()` is called again.
    @discardableResult
    public func compile(
        options opts: SteelCompilationOptions = SteelCompilationOptions()
    ) throws -> SteelCompilationReport {
        try compileInternal(options: opts, hasExternalProducer: false, installOnResident: nil)
    }

    private func fallbackReport(
        installOnResident: ((SteelMetalSpecializationHooks?) throws -> Void)?,
        cacheHash: UInt64 = 0,
        fromMemoryCache: Bool = false,
        fromBinaryArchive: Bool = false,
        traceSeconds: Double = 0,
        compileSeconds: Double = 0,
        stats: SteelTraceTapeStats? = nil,
        verificationPassed: Bool? = nil,
        verificationMaxError: Float? = nil,
        rationale: String
    ) throws -> SteelCompilationReport {
        if let installOnResident { try installOnResident(nil) }
        clearCompiledHooks()
        return SteelCompilationReport(
            strategy: .fallbackGeneral,
            injected: false,
            cacheHash: cacheHash,
            fromMemoryCache: fromMemoryCache,
            fromBinaryArchive: fromBinaryArchive,
            traceSeconds: traceSeconds,
            compileSeconds: compileSeconds,
            stats: stats,
            verificationPassed: verificationPassed,
            verificationMaxError: verificationMaxError,
            rationale: rationale)
    }

    func compileInternal(
        options opts: SteelCompilationOptions,
        hasExternalProducer: Bool,
        installOnResident: ((SteelMetalSpecializationHooks?) throws -> Void)?
    ) throws -> SteelCompilationReport {
        if opts.mode == .disabled {
            return try fallbackReport(
                installOnResident: installOnResident, rationale: "compilation disabled by options")
        }

        let allowAutoFallback = (opts.mode == .automatic) && opts.allowFallbackOnVerificationFailure

        let bakeConfig = opts.bakeConfig
        if bakeConfig.dynamicMask != .none {
            let msg = "BakeConfig.dynamicMask is not yet supported for drop-in Metal compilation; use SteelTraceTape directly for CPU/custom Metal codegen"
            if allowAutoFallback {
                return try fallbackReport(installOnResident: installOnResident, rationale: msg)
            }
            throw SteelCompilationError.unsupportedModel(msg)
        }

        let profile = compilationProfile
        let allActive = articulationActive.allSatisfy({ $0 }) && bodyActive.allSatisfy({ $0 })
        if let reason = steelCommonIneligibilityReason(
            model: model, options: self.options, profile: profile,
            isHeterogeneousWorlds: isHeterogeneousWorlds, allActive: allActive)
        {
            if allowAutoFallback {
                return try fallbackReport(installOnResident: installOnResident, rationale: reason)
            }
            throw SteelCompilationError.unsupportedModel(reason)
        }

        guard let singleModel = steelExtractWorldZeroModel(from: model) else {
            let reason = "unable to extract uniform world-0 prototype"
            if allowAutoFallback {
                return try fallbackReport(installOnResident: installOnResident, rationale: reason)
            }
            throw SteelCompilationError.unsupportedModel(reason)
        }

        let cpuRef = SteelCPUSolver(model: singleModel, options: self.options)
        cpuRef.gravity = self.gravity
        let hasContacts = hasExternalProducer || model.groundEnabled || !model.staticShapes.isEmpty
            || builtInPairCount > 0 || contactStorage != .compatible
        let cacheHash = cpuRef.worldCompilationHash(world: 0, config: bakeConfig)
        let fullStepReason = steelFullStepIneligibilityReason(
            model: model, singleModel: singleModel, options: self.options, profile: profile,
            hasContacts: hasContacts, hasExternalProducer: hasExternalProducer, observables: observables)
        let dynReason = steelDynamicsStageIneligibilityReason(observables: observables)

        let chosenStrategy: SteelCompilationStrategy
        let rationale: String
        switch opts.mode {
        case .automatic:
            let decision = cpuRef.chooseCompilationPlan(
                worldCount: model.worldCount,
                hasDynamicContacts: hasContacts || !model.closureBodyA.isEmpty,
                config: bakeConfig)
            let maxArtNd = singleModel.articulationDofCount.map(Int.init).max() ?? 0
            switch decision.strategy {
            case .fullStep1TPerWorld:
                if let reason = fullStepReason {
                    if dynReason == nil {
                        chosenStrategy = .dynamicsStage1TPerWorld
                        rationale = "\(reason); fell back to dynamicsStage1TPerWorld"
                    } else if allowAutoFallback {
                        return try fallbackReport(
                            installOnResident: installOnResident, cacheHash: cacheHash,
                            rationale: "\(reason); falling back to general solver")
                    } else {
                        throw SteelCompilationError.unsupportedModel(reason)
                    }
                } else {
                    chosenStrategy = .fullStep1TPerWorld
                    rationale = "automatic profitability model selected \(decision.strategy)"
                }
            case .dynamicsStage1TPerWorld:
                if let reason = dynReason {
                    if allowAutoFallback {
                        return try fallbackReport(
                            installOnResident: installOnResident, cacheHash: cacheHash,
                            rationale: "\(reason); falling back to general solver")
                    }
                    throw SteelCompilationError.unsupportedModel(reason)
                }
                chosenStrategy = .dynamicsStage1TPerWorld
                rationale = "automatic profitability model selected \(decision.strategy)"
            case .stagedDynamics:
                if maxArtNd > 0 && maxArtNd <= 48, model.worldCount >= 8, dynReason == nil {
                    chosenStrategy = .dynamicsStage1TPerWorld
                    rationale = "automatic profitability model selected compiled dynamics/constraint specialization (maxArtDof=\(maxArtNd))"
                } else {
                    let msg = "high-DOF articulation (\(maxArtNd) DOFs) exceeds specialization budget; falling back to general cooperative Metal solver"
                    if allowAutoFallback {
                        return try fallbackReport(
                            installOnResident: installOnResident, cacheHash: cacheHash, rationale: msg)
                    }
                    throw SteelCompilationError.unsupportedModel(msg)
                }
            case .fallbackGeneral:
                if maxArtNd > 0 && maxArtNd <= 48,
                   (singleModel.articulationCount > 1 || maxArtNd > bakeConfig.fissionDofThreshold),
                   model.worldCount >= 8, dynReason == nil
                {
                    chosenStrategy = .dynamicsStage1TPerWorld
                    rationale = "automatic profitability model selected per-articulation / constraint specialization (\(singleModel.articulationCount) arts, maxArtDof=\(maxArtNd))"
                } else {
                    let msg = "automatic profitability model selected \(decision.strategy)"
                    if allowAutoFallback {
                        return try fallbackReport(
                            installOnResident: installOnResident, cacheHash: cacheHash, rationale: msg)
                    }
                    throw SteelCompilationError.unsupportedModel(msg)
                }
            }
        case .fullStep:
            if let reason = fullStepReason { throw SteelCompilationError.unsupportedModel(reason) }
            chosenStrategy = .fullStep1TPerWorld
            rationale = "fullStep compilation forced by options"
        case .dynamicsStage:
            if let reason = dynReason { throw SteelCompilationError.unsupportedModel(reason) }
            chosenStrategy = .dynamicsStage1TPerWorld
            rationale = "dynamicsStage compilation forced by options"
        case .disabled:
            return try fallbackReport(installOnResident: installOnResident, cacheHash: cacheHash, rationale: "disabled")
        }

        let cache = opts.binaryCache ?? SteelMetalBinaryCache.shared
        let bakedRevision = self.currentModelRevision
        if chosenStrategy == .fullStep1TPerWorld {
            return try compileFullStepStrategy(
                opts: opts, bakeConfig: bakeConfig, singleModel: singleModel, cpuRef: cpuRef,
                cache: cache, cacheHash: cacheHash, bakedRevision: bakedRevision,
                rationale: rationale, installOnResident: installOnResident)
        }
        return try compileDynamicsAndConstraintStrategy(
            opts: opts, profile: profile, singleModel: singleModel, cpuRef: cpuRef,
            cache: cache, cacheHash: cacheHash, bakedRevision: bakedRevision,
            rationale: rationale, installOnResident: installOnResident)
    }

    private func compileFullStepStrategy(
        opts: SteelCompilationOptions,
        bakeConfig: SteelBakeConfig,
        singleModel: SteelModel,
        cpuRef: SteelCPUSolver,
        cache: SteelMetalBinaryCache,
        cacheHash: UInt64,
        bakedRevision: Int,
        rationale: String,
        installOnResident: ((SteelMetalSpecializationHooks?) throws -> Void)?
    ) throws -> SteelCompilationReport {
        let (nq, nd) = (singleModel.coordCount, singleModel.dofCount)
        let tTrace0 = CFAbsoluteTimeGetCurrent()
        guard let tape = cpuRef.traceWorldFullStep(world: 0, config: bakeConfig), tape.outputCount > 0 else {
            if opts.mode == .automatic && opts.allowFallbackOnVerificationFailure {
                return try fallbackReport(
                    installOnResident: installOnResident, cacheHash: cacheHash,
                    rationale: "traceWorldFullStep declined model; falling back to general solver")
            }
            throw SteelCompilationError.traceFailed("traceWorldFullStep returned nil or empty tape")
        }
        let traceSec = CFAbsoluteTimeGetCurrent() - tTrace0
        let stats = tape.stats
        let fnPrefix = "compiled_step_\(String(format: "%08llx", cacheHash & 0xffff_ffff))"
        let fnName = "\(fnPrefix)_solver_full_step"
        let cached = try cache.pipeline(
            device: device,
            cacheHash: cacheHash ^ 0x1111_2222_3333_4444,
            functionName: fnName,
            source: {
                tape.emitMetalWorldStep(
                    prefix: fnPrefix, coordCount: nq, dofCount: nd,
                    scheduleLiveRange: bakeConfig.scheduleLiveRange)
            },
            cacheDirectory: opts.cacheDirectory)

        var verPassed: Bool? = nil
        var verErr: Float? = nil
        if opts.verifyOnFirstBake {
            let err = try steelVerifyCompiledFullStep(
                device: device, queue: queue, pipeline: cached.pipeline,
                singleModel: singleModel, cpuRef: cpuRef, dt: opts.verifyDT, steps: opts.verifySteps)
            verErr = err
            verPassed = err.isFinite && err <= opts.verifyTolerance
            if verPassed == false {
                if opts.allowFallbackOnVerificationFailure {
                    return try fallbackReport(
                        installOnResident: installOnResident, cacheHash: cacheHash,
                        fromMemoryCache: cached.fromMemoryCache, fromBinaryArchive: cached.fromBinaryArchive,
                        traceSeconds: traceSec, compileSeconds: cached.compileSeconds, stats: stats,
                        verificationPassed: false, verificationMaxError: err,
                        rationale: "differential verification failed (maxError=\(err) > \(opts.verifyTolerance)); kept general solver")
                }
                throw SteelCompilationError.verificationFailed(maxError: err, tolerance: opts.verifyTolerance)
            }
        }

        let pso = cached.pipeline
        let bakedOptionsStamp = SteelMetalFullStepOptionsStamp(options: self.options)
        if let installOnResident {
            let encoder = SteelMetalCompiledSolverFullStepEncoder(
                label: fnName, pipeline: pso, coordsPerWorld: nq, dofsPerWorld: nd,
                bakedRevision: bakedRevision, bakedOptionsStamp: bakedOptionsStamp,
                metalSource: cached.source, nodeCount: stats.totalNodes, rolledPGS: stats.loopCount > 0)
            try installOnResident(SteelMetalSpecializationHooks(
                fullStepEncoder: encoder, expectedModelRevision: bakedRevision,
                expectedFullStepOptions: bakedOptionsStamp))
            self.compiledFullStepHook = nil
        } else {
            self.specializationHooks = nil
            self.compiledFullStepHook = { ctx in
                guard ctx.modelRevision == bakedRevision, ctx.optionsStamp == bakedOptionsStamp else { return false }
                var params = SteelBakedStepParamsGPU(
                    worldCount: UInt32(ctx.worldCount), substeps: UInt32(ctx.steps), ctrlPerWorld: 1,
                    dt: ctx.dt, gx: ctx.gravity.x, gy: ctx.gravity.y, gz: ctx.gravity.z,
                    iterations: UInt32(ctx.iterations), lamStride: UInt32(ctx.maxRowsPerWorld))
                ctx.encoder.setComputePipelineState(pso)
                ctx.encoder.setBytes(&params, length: MemoryLayout<SteelBakedStepParamsGPU>.stride, index: 0)
                ctx.encoder.setBuffer(ctx.bQ, offset: 0, index: 1)
                ctx.encoder.setBuffer(ctx.bQd, offset: 0, index: 2)
                ctx.encoder.setBuffer(ctx.bControls, offset: 0, index: 3)
                ctx.encoder.setBuffer(ctx.bPositionLambda, offset: 0, index: 4)
                let tg = max(1, min(pso.maxTotalThreadsPerThreadgroup, min(256, ctx.worldCount)))
                ctx.encoder.dispatchThreads(
                    MTLSize(width: ctx.worldCount, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
                return true
            }
        }

        return SteelCompilationReport(
            strategy: .fullStep1TPerWorld, injected: true, cacheHash: cacheHash,
            fromMemoryCache: cached.fromMemoryCache, fromBinaryArchive: cached.fromBinaryArchive,
            traceSeconds: traceSec, compileSeconds: cached.compileSeconds, stats: stats,
            verificationPassed: verPassed, verificationMaxError: verErr, rationale: rationale)
    }

    private func compileDynamicsAndConstraintStrategy(
        opts: SteelCompilationOptions,
        profile: SteelMetalCompilationProfile,
        singleModel: SteelModel,
        cpuRef: SteelCPUSolver,
        cache: SteelMetalBinaryCache,
        cacheHash: UInt64,
        bakedRevision: Int,
        rationale: String,
        installOnResident: ((SteelMetalSpecializationHooks?) throws -> Void)?
    ) throws -> SteelCompilationReport {
        let (nq, nd) = (singleModel.coordCount, singleModel.dofCount)
        let (naPerWorld, nbPerWorld) = (singleModel.articulationCount, singleModel.bodyCount)
        let maxArtNd = singleModel.articulationDofCount.map(Int.init).max() ?? 0
        let compileDynamicsStage = (maxArtNd <= 28) || (opts.mode == .dynamicsStage)
        let useArtClasses = compileDynamicsStage && ((nd > 28) || (naPerWorld >= 4))

        var dynamicsEncoder: (any SteelMetalDynamicsEncoder)? = nil
        var stats = SteelTraceTapeStats(totalNodes: 0)
        var traceSec: Double = 0
        var compileSec: Double = 0
        var dynamicsFromMemoryCache = false
        var fromBinaryArchive = false

        if useArtClasses {
            let built = try buildArticulationClassDynamics(
                opts: opts, singleModel: singleModel, cpuRef: cpuRef, cache: cache)
            if let failure = built.declineReason {
                if opts.mode == .automatic && opts.allowFallbackOnVerificationFailure {
                    return try fallbackReport(
                        installOnResident: installOnResident, cacheHash: cacheHash, rationale: failure)
                }
                throw SteelCompilationError.traceFailed(failure)
            }
            dynamicsEncoder = built.encoder
            stats = built.stats
            traceSec = built.traceSeconds
            compileSec = built.compileSeconds
            dynamicsFromMemoryCache = built.fromMemoryCache
            fromBinaryArchive = built.fromBinaryArchive
        } else if compileDynamicsStage {
            let tTrace0 = CFAbsoluteTimeGetCurrent()
            guard let dynTape = cpuRef.traceWorldMetalDynamics(world: 0), dynTape.outputCount > 0 else {
                if opts.mode == .automatic && opts.allowFallbackOnVerificationFailure {
                    return try fallbackReport(
                        installOnResident: installOnResident, cacheHash: cacheHash,
                        rationale: "traceWorldMetalDynamics declined model; falling back to general solver")
                }
                throw SteelCompilationError.traceFailed("traceWorldMetalDynamics returned nil")
            }
            traceSec = CFAbsoluteTimeGetCurrent() - tTrace0
            stats = dynTape.stats
            let fnName = "steel_compiled_dyn_\(String(format: "%08llx", cacheHash & 0xffff_ffff))"
            let cached = try cache.pipeline(
                device: device, cacheHash: cacheHash ^ 0x5555_6666_7777_8888, functionName: fnName,
                source: { dynTape.emitMetalDynamicsKernel(kernelName: fnName) },
                cacheDirectory: opts.cacheDirectory)
            compileSec = cached.compileSeconds
            dynamicsFromMemoryCache = cached.fromMemoryCache
            fromBinaryArchive = cached.fromBinaryArchive
            dynamicsEncoder = SteelMetalCompiledDynamicsEncoder(
                label: fnName, metalSource: cached.source, nodeCount: stats.totalNodes,
                articulationsPerWorld: naPerWorld, bodiesPerWorld: nbPerWorld,
                coordsPerWorld: nq, dofsPerWorld: nd, pipeline: cached.pipeline)
        }

        let constraintSpec = steelCompileConstraintSpecializations(
            solver: self, profile: profile, singleModel: singleModel, cpuRef: cpuRef)
        compileSec += constraintSpec.compileSeconds
        let fromMemoryCache = (dynamicsEncoder != nil) && dynamicsFromMemoryCache && !constraintSpec.coldCompiled

        if dynamicsEncoder == nil && constraintSpec.responsePipeline == nil && constraintSpec.gsSolve == nil {
            let msg = "no profitable dynamics or constraint specialization available; falling back to general solver"
            if opts.mode == .automatic && opts.allowFallbackOnVerificationFailure {
                return try fallbackReport(
                    installOnResident: installOnResident, cacheHash: cacheHash,
                    traceSeconds: traceSec, compileSeconds: compileSec,
                    rationale: msg)
            }
            throw SteelCompilationError.unsupportedModel(msg)
        }

        var verPassed: Bool? = nil
        var verErr: Float? = nil
        if opts.verifyOnFirstBake {
            let err = try steelVerifyCompiledDynamicsAndConstraints(
                solver: self, singleModel: singleModel, dt: opts.verifyDT, steps: opts.verifySteps,
                encoder: dynamicsEncoder, sparseResponseHeader: constraintSpec.sparseResponseHeader,
                gsSolveSpec: constraintSpec.gsSolve)
            verErr = err
            verPassed = err.isFinite && err <= opts.verifyTolerance
            if verPassed == false {
                if opts.allowFallbackOnVerificationFailure {
                    return try fallbackReport(
                        installOnResident: installOnResident, cacheHash: cacheHash,
                        fromMemoryCache: fromMemoryCache, fromBinaryArchive: fromBinaryArchive,
                        traceSeconds: traceSec, compileSeconds: compileSec, stats: stats,
                        verificationPassed: false, verificationMaxError: err,
                        rationale: "dynamics/constraint differential verification failed (maxError=\(err) > \(opts.verifyTolerance)); kept general solver")
                }
                throw SteelCompilationError.verificationFailed(maxError: err, tolerance: opts.verifyTolerance)
            }
        }

        let hooks = SteelMetalSpecializationHooks(
            dynamicsEncoder: dynamicsEncoder,
            responsePipeline: constraintSpec.responsePipeline,
            gsSolveSpecialization: constraintSpec.gsSolve,
            expectedModelRevision: bakedRevision,
            expectedDynamicsOptions: SteelMetalDynamicsOptionsStamp(options: self.options),
            expectedConstraintOptions: SteelMetalConstraintOptionsStamp(options: self.options))
        if let installOnResident {
            try installOnResident(hooks)
            self.compiledFullStepHook = nil
        } else {
            self.compiledFullStepHook = nil
            self.specializationHooks = hooks
            self.invalidateMassMatrix()
        }

        return SteelCompilationReport(
            strategy: .dynamicsStage1TPerWorld, injected: true, cacheHash: cacheHash,
            fromMemoryCache: fromMemoryCache, fromBinaryArchive: fromBinaryArchive,
            traceSeconds: traceSec, compileSeconds: compileSec, stats: stats,
            verificationPassed: verPassed, verificationMaxError: verErr, rationale: rationale)
    }

    private struct ArtClassBuildResult {
        var encoder: (any SteelMetalDynamicsEncoder)? = nil
        var stats = SteelTraceTapeStats(totalNodes: 0)
        var traceSeconds: Double = 0
        var compileSeconds: Double = 0
        var fromMemoryCache = false
        var fromBinaryArchive = false
        var declineReason: String? = nil
    }

    private func buildArticulationClassDynamics(
        opts: SteelCompilationOptions,
        singleModel: SteelModel,
        cpuRef: SteelCPUSolver,
        cache: SteelMetalBinaryCache
    ) throws -> ArtClassBuildResult {
        let (nq, nd, nb, na) = (
            singleModel.coordCount, singleModel.dofCount,
            singleModel.bodyCount, singleModel.articulationCount)
        let tTrace0 = CFAbsoluteTimeGetCurrent()
        var lStrideWorld = 0
        var artLStart = [Int](repeating: 0, count: na)
        for a in 0..<na {
            artLStart[a] = lStrideWorld
            let ndA = Int(singleModel.articulationDofCount[a])
            lStrideWorld += ndA * ndA
        }

        var classOrder: [UInt64] = []
        var classRepArt: [UInt64: Int] = [:]
        var classOffsets: [UInt64: [SteelArtInstanceOffsetsGPU]] = [:]
        for a in 0..<na {
            let h = cpuRef.articulationMetalHash(art: a)
            guard h != 0 else {
                return ArtClassBuildResult(declineReason: "articulation \(a) ineligible for per-articulation dynamics")
            }
            let (j0, j1) = (Int(singleModel.articulationJointStart[a]), Int(singleModel.articulationJointStart[a + 1]))
            var (bMin, bMax) = (Int.max, Int.min)
            for j in j0..<j1 {
                let c = Int(singleModel.jointChild[j])
                bMin = min(bMin, c); bMax = max(bMax, c)
            }
            guard bMin >= 0, (bMax - bMin + 1) == (j1 - j0) else {
                return ArtClassBuildResult(declineReason: "non-contiguous articulation body layout")
            }
            let off = SteelArtInstanceOffsetsGPU(
                qOff: UInt32(singleModel.jointQStart[j0]), dOff: UInt32(singleModel.articulationDofStart[a]),
                bOff: UInt32(bMin), aOff: UInt32(a), lOff: UInt32(artLStart[a]))
            if classRepArt[h] == nil {
                classOrder.append(h); classRepArt[h] = a; classOffsets[h] = [off]
            } else {
                classOffsets[h]?.append(off)
            }
        }

        if opts.mode == .automatic && classOrder.count > 6 {
            return ArtClassBuildResult(traceSeconds: CFAbsoluteTimeGetCurrent() - tTrace0)
        }

        var worldLayoutSalt: UInt64 = 14695981039346656037
        for v in [nq, nd, nb, na, lStrideWorld] {
            worldLayoutSalt ^= UInt64(v); worldLayoutSalt &*= 1099511628211
        }

        var kernels: [SteelMetalCompiledArticulationDynamicsEncoder.ClassKernel] = []
        var (nodesSum, inputsSum, outputsSum, maxLive, maxSchedLive) = (0, 0, 0, 0, 0)
        var (compileSec, allFromMem, anyFromArchive) = (0.0, true, false)

        for h in classOrder {
            guard let repArt = classRepArt[h], let offs = classOffsets[h] else { continue }
            let ndA = Int(singleModel.articulationDofCount[repArt])
            guard let offBuf = device.makeBuffer(
                bytes: offs, length: max(offs.count * MemoryLayout<SteelArtInstanceOffsetsGPU>.stride, 16),
                options: .storageModeShared)
            else { throw SteelCompilationError.traceFailed("failed to allocate articulation offset table") }
            let combinedHash = h ^ worldLayoutSalt

            if ndA > 28 {
                guard let plan = cpuRef.traceArticulationMetalStagedDynamics(art: repArt) else {
                    return ArtClassBuildResult(
                        declineReason: "traceArticulationMetalStagedDynamics declined articulation \(repArt)")
                }
                let sum = plan.summary
                nodesSum += sum.stage0.totalNodes + sum.stage1.totalNodes
                inputsSum += sum.stage0.inputNodes
                outputsSum += sum.stage0.outputCount + sum.stage1.outputCount
                maxLive = max(maxLive, sum.stage0.peakLiveValues, sum.stage1.peakLiveValues)
                maxSchedLive = max(maxSchedLive, sum.stage0.scheduledPeakLiveValues, sum.stage1.scheduledPeakLiveValues)

                let pfx = "steel_staged_art_\(String(format: "%08llx", combinedHash & 0xffff_ffff))"
                let (fn0, fn1) = ("\(pfx)_stage0", "\(pfx)_stage1")
                let bundle = try cache.pipelines(
                    device: device, cacheHash: combinedHash ^ 0x6162_6364_0000_0001,
                    functionNames: [fn0, fn1],
                    source: {
                        plan.emitMetal(
                            prefix: pfx, coordCountWorld: nq, dofCountWorld: nd,
                            bodyCountWorld: nb, artCountWorld: na, lStrideWorld: lStrideWorld)
                    },
                    cacheDirectory: opts.cacheDirectory)
                guard let c0 = bundle[fn0], let c1 = bundle[fn1] else {
                    throw SteelCompilationError.traceFailed("staged articulation kernel bundle missing stage function")
                }
                compileSec += c0.compileSeconds
                allFromMem = allFromMem && c0.fromMemoryCache && c1.fromMemoryCache
                anyFromArchive = anyFromArchive || c0.fromBinaryArchive || c1.fromBinaryArchive
                kernels.append(.init(
                    label: pfx, stage0: c0.pipeline, stage1: c1.pipeline,
                    offsetsBuffer: offBuf, instanceCount: offs.count, dofsPerArt: ndA))
            } else {
                guard let artTape = cpuRef.traceArticulationMetalDynamics(art: repArt), artTape.outputCount > 0 else {
                    return ArtClassBuildResult(
                        declineReason: "traceArticulationMetalDynamics declined articulation \(repArt)")
                }
                let st = artTape.stats
                nodesSum += st.totalNodes; inputsSum += st.inputNodes; outputsSum += st.outputCount
                maxLive = max(maxLive, st.peakLiveValues); maxSchedLive = max(maxSchedLive, st.scheduledPeakLiveValues)

                let fnName = "steel_art_dyn_\(String(format: "%08llx", combinedHash & 0xffff_ffff))"
                let c0 = try cache.pipeline(
                    device: device, cacheHash: combinedHash ^ 0x7172_7374_0000_0001, functionName: fnName,
                    source: {
                        artTape.emitMetalArticulationDynamicsKernel(
                            kernelName: fnName, coordCountWorld: nq, dofCountWorld: nd,
                            bodyCountWorld: nb, artCountWorld: na, lStrideWorld: lStrideWorld)
                    },
                    cacheDirectory: opts.cacheDirectory)
                compileSec += c0.compileSeconds
                allFromMem = allFromMem && c0.fromMemoryCache
                anyFromArchive = anyFromArchive || c0.fromBinaryArchive
                kernels.append(.init(
                    label: fnName, stage0: c0.pipeline, stage1: nil,
                    offsetsBuffer: offBuf, instanceCount: offs.count, dofsPerArt: ndA))
            }
        }

        let stats = SteelTraceTapeStats(
            totalNodes: nodesSum, inputNodes: inputsSum, outputCount: outputsSum,
            peakLiveValues: maxLive, scheduledPeakLiveValues: maxSchedLive)
        let encoder: (any SteelMetalDynamicsEncoder)? = kernels.isEmpty ? nil
            : SteelMetalCompiledArticulationDynamicsEncoder(
                label: "steel_art_dyn_classes_\(kernels.count)",
                articulationsPerWorld: na, bodiesPerWorld: nb,
                coordsPerWorld: nq, dofsPerWorld: nd, classes: kernels)
        return ArtClassBuildResult(
            encoder: encoder, stats: stats, traceSeconds: CFAbsoluteTimeGetCurrent() - tTrace0,
            compileSeconds: compileSec, fromMemoryCache: encoder != nil && allFromMem,
            fromBinaryArchive: anyFromArchive)
    }
}

// MARK: - SteelResidentSolver Compilation Entrypoints

public extension SteelResidentSolver {
    /// Symbolically trace, compile (with persistent `MTLBinaryArchive` caching), differentially
    /// verify, and automatically wire the resulting specialized Metal kernel into this
    /// `SteelResidentSolver`.
    @discardableResult
    func compile(
        options: SteelCompilationOptions = SteelCompilationOptions()
    ) throws -> SteelCompilationReport {
        try synchronize()
        return try underlyingMetalSolver.compileInternal(
            options: options,
            hasExternalProducer: hasProducer,
            installOnResident: { [self] hooks in try self.setSpecializationHooks(hooks) })
    }

    /// Remove any compiled Metal hooks from this resident solver and restore the general Metal path.
    func clearCompiledHooks() throws {
        try synchronize()
        try setSpecializationHooks(nil)
        underlyingMetalSolver.clearCompiledHooks()
    }
}

// MARK: - Thin Compatibility Facade (SteelMetalCodegen & Direct Injection)

/// Direct symbolic trace -> Metal shader codegen -> pipeline compiler helpers delegating to
/// the shared uniformity, world-0 extraction, and binary cache infrastructure.
public enum SteelMetalCodegen {
    /// Compile a specialized fused-dynamics Metal encoder for a uniform-world `SteelModel`.
    public static func compileDynamicsEncoder(
        for model: SteelModel,
        options: SteelOptions = SteelOptions(),
        device: MTLDevice,
        world: Int = 0,
        kernelName: String = "steel_baked_dynamics"
    ) throws -> SteelMetalCompiledDynamicsEncoder {
        guard model.worldCount > 0, (0..<model.worldCount).contains(world) else {
            throw SteelConfigurationError.unsupported("world index \(world) out of range for Metal codegen")
        }
        if let reason = steelCommonIneligibilityReason(model: model, options: options) {
            throw SteelConfigurationError.unsupported(reason)
        }
        guard let single = steelExtractWorldZeroModel(from: model) else {
            throw SteelConfigurationError.unsupported("failed to extract uniform world-0 model for Metal codegen")
        }
        let cpu = SteelCPUSolver(model: single, options: options)
        guard let tape = cpu.traceWorldMetalDynamics(world: 0), tape.outputCount > 0 else {
            throw SteelConfigurationError.unsupported("failed to trace Metal world dynamics")
        }
        let hash = cpu.worldCompilationHash(world: 0, config: SteelBakeConfig())
        let cached = try SteelMetalBinaryCache.shared.pipeline(
            device: device, cacheHash: hash ^ 0x5555_6666_7777_8888, functionName: kernelName,
            source: { tape.emitMetalDynamicsKernel(kernelName: kernelName) })
        guard !cached.source.isEmpty else {
            throw SteelConfigurationError.unsupported("failed to emit Metal dynamics kernel source")
        }
        return SteelMetalCompiledDynamicsEncoder(
            label: kernelName, metalSource: cached.source, nodeCount: tape.nodeCount,
            articulationsPerWorld: single.articulationCount, bodiesPerWorld: single.bodyCount,
            coordsPerWorld: single.coordCount, dofsPerWorld: single.dofCount, pipeline: cached.pipeline)
    }

    /// Compile a specialized fused multi-substep unconstrained Metal rollout encoder for a
    /// uniform-world `SteelModel` without contacts, limits, closures, mimics, or explicit drive rows.
    public static func compileFullStepEncoder(
        for model: SteelModel,
        options: SteelOptions = SteelOptions(),
        device: MTLDevice,
        world: Int = 0,
        kernelName: String = "steel_baked_full_step"
    ) throws -> SteelMetalCompiledSolverFullStepEncoder {
        guard model.worldCount > 0, (0..<model.worldCount).contains(world) else {
            throw SteelConfigurationError.unsupported("world index \(world) out of range for Metal codegen")
        }
        if let reason = steelUnconstrainedFullStepIneligibilityReason(model: model, options: options) {
            throw SteelConfigurationError.unsupported(reason)
        }
        guard let single = steelExtractWorldZeroModel(from: model) else {
            throw SteelConfigurationError.unsupported("failed to extract uniform world-0 model for Metal codegen")
        }
        let cpu = SteelCPUSolver(model: single, options: options)
        let config = SteelBakeConfig()
        guard let tape = cpu.traceWorldFullStep(world: 0, config: config), tape.outputCount > 0 else {
            throw SteelConfigurationError.unsupported("failed to trace Metal full-step rollout")
        }
        let fnName = "\(kernelName)_solver_full_step"
        let hash = cpu.worldCompilationHash(world: 0, config: config)
        let cached = try SteelMetalBinaryCache.shared.pipeline(
            device: device, cacheHash: hash ^ 0x1111_2222_3333_4444, functionName: fnName,
            source: {
                tape.emitMetalWorldStep(
                    prefix: kernelName, coordCount: single.coordCount, dofCount: single.dofCount,
                    scheduleLiveRange: config.scheduleLiveRange)
            })
        guard !cached.source.isEmpty else {
            throw SteelConfigurationError.unsupported("failed to emit Metal full-step kernel source")
        }
        return SteelMetalCompiledSolverFullStepEncoder(
            label: fnName, pipeline: cached.pipeline,
            coordsPerWorld: single.coordCount, dofsPerWorld: single.dofCount,
            metalSource: cached.source, nodeCount: tape.nodeCount, rolledPGS: tape.stats.loopCount > 0)
    }
}

public extension SteelResidentSolver {
    /// Trace and JIT-compile a specialized 1-thread-per-world Metal dynamics kernel from this
    /// solver's live model and options, preserving any valid companion specialization hooks.
    @discardableResult
    func injectCompiledDynamics(
        world: Int = 0,
        kernelName: String = "steel_baked_dynamics"
    ) throws -> SteelMetalCompiledDynamicsEncoder {
        if let reason = steelDynamicsStageIneligibilityReason(observables: observables) {
            throw SteelConfigurationError.unsupported(reason)
        }
        let encoder = try SteelMetalCodegen.compileDynamicsEncoder(
            for: model, options: options, device: device, world: world, kernelName: kernelName)
        let existing = (specializationHooks?.expectedModelRevision == modelRevision) ? specializationHooks : nil
        try setSpecializationHooks(SteelMetalSpecializationHooks(
            dynamicsEncoder: encoder,
            fullStepEncoder: existing?.fullStepEncoder,
            responsePipeline: existing?.responsePipeline,
            gsSolveSpecialization: existing?.gsSolveSpecialization,
            expectedModelRevision: modelRevision,
            expectedDynamicsOptions: SteelMetalDynamicsOptionsStamp(options: options),
            expectedFullStepOptions: existing?.expectedFullStepOptions,
            expectedConstraintOptions: existing?.expectedConstraintOptions))
        return encoder
    }

    /// Trace and JIT-compile a specialized 1-thread-per-world Metal multi-substep rollout kernel
    /// for an unconstrained uniform-world model, preserving any valid companion specialization hooks.
    @discardableResult
    func injectCompiledFullStep(
        world: Int = 0,
        kernelName: String = "steel_baked_full_step"
    ) throws -> SteelMetalCompiledSolverFullStepEncoder {
        guard !hasExternalContactProducer else {
            throw SteelConfigurationError.unsupported(
                "Metal compiled full-step rollout does not support external contact producers; use injectCompiledDynamics() instead")
        }
        guard observables.isEmpty else {
            throw SteelConfigurationError.unsupported(
                "Metal compiled full-step rollout does not support solver observables; use injectCompiledDynamics() instead")
        }
        let encoder = try SteelMetalCodegen.compileFullStepEncoder(
            for: model, options: options, device: device, world: world, kernelName: kernelName)
        let existing = (specializationHooks?.expectedModelRevision == modelRevision) ? specializationHooks : nil
        try setSpecializationHooks(SteelMetalSpecializationHooks(
            dynamicsEncoder: existing?.dynamicsEncoder,
            fullStepEncoder: encoder,
            responsePipeline: existing?.responsePipeline,
            gsSolveSpecialization: existing?.gsSolveSpecialization,
            expectedModelRevision: modelRevision,
            expectedDynamicsOptions: existing?.expectedDynamicsOptions,
            expectedFullStepOptions: SteelMetalFullStepOptionsStamp(options: options),
            expectedConstraintOptions: existing?.expectedConstraintOptions))
        return encoder
    }
}

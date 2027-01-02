// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Collision
import Foundation
import Metal
import Scene
import Solver
import simd

/// Per-world action controller driving meaningful time-varying PD targets during heterogeneous
/// benchmarks and oracle parity verification.
private enum WorldActionSource {
    /// Plays back a real `steel-webgpu` scene's baked joint trajectory (`SceneTargets`),
    /// optionally shifted by `phaseOffset` seconds so each world executes a distinct motion phase.
    case baked(targets: SceneTargets, localDofs: [Int], phaseOffset: Double)
    /// Drives articulated joint DOFs with smooth phase-staggered sinusoidal gait/manipulation targets.
    case sinusoidal(localDofs: [Int], basePositions: [Float], amplitudes: [Float], freqHz: Double, phase: Double)
    /// Passive scene (e.g. ragdoll, stacks, nut-bolt gravity drop).
    case none

    func writeTargets(
        atTime time: Double,
        dst: UnsafeMutablePointer<Float>,
        worldDofBase: Int,
        worldDofCount: Int
    ) {
        switch self {
        case .none:
            return
        case .baked(let targets, let localDofs, let phaseOffset):
            guard targets.frames > 0, !localDofs.isEmpty else { return }
            let tSample = max(0.0, time + phaseOffset)
            let last = Double(targets.frames - 1)
            let rawIdx = targets.held
                ? (tSample * SceneTargets.sampleRate).rounded(.down)
                : tSample * SceneTargets.sampleRate - 0.5
            let f = min(max(rawIdx, 0), last)
            let a = Int(f), b = min(a + 1, targets.frames - 1)
            let alpha = Float(f - Double(a))
            for (col, localDof) in localDofs.enumerated() where localDof >= 0 && localDof < worldDofCount {
                let v = targets.value(frame: a, dof: col) * (1 - alpha) + targets.value(frame: b, dof: col) * alpha
                dst[worldDofBase + localDof] = v
            }
        case .sinusoidal(let localDofs, let basePositions, let amplitudes, let freqHz, let phase):
            let omega = 2.0 * Double.pi * freqHz
            for i in 0..<localDofs.count {
                let localDof = localDofs[i]
                guard localDof >= 0 && localDof < worldDofCount else { continue }
                let s = Float(sin(omega * time + phase + Double(i) * 0.65))
                dst[worldDofBase + localDof] = basePositions[i] + amplitudes[i] * s
            }
        }
    }
}

private struct HeteroTemplateSpec {
    var label: String
    var scene: SceneDescription
    var count: Int
    /// Per-world randomized/staggered variants (count entries) and their action sources.
    var worlds: [SceneDescription]
    var actions: [WorldActionSource]
}

/// Benchmarks heterogeneous multi-world batching (`SteelBatchedResidentSolver` and
/// `ColoredBatchedSolver`) on Apple Silicon Metal 4, reporting throughput (world-steps/sec),
/// GPU/wall latency, bucket partition structure, placement sparse VRAM savings, asset
/// deduplication, per-world oracle parity (`--verify`), and comparison against separate-solver
/// sequential execution.
func runHeterogeneousBench(
    _ rawArgs: [String],
    mode: SteelSolveMode,
    response: SteelArticulatedContactResponse
) -> Never {
    var args = rawArgs
    var preset = "procedural"
    var totalWorlds = 128
    var frames = 40
    var warmup = 10
    var repeats = 2
    var substepsPerFrame = 4
    var pureThreshold = 24
    var maxBuckets = 16
    var compareBaseline = true
    var verifyOracle = false
    var showBreakdown = false
    var json = false
    let repoRoot = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()  // steel-bench
        .deletingLastPathComponent()  // Tools
        .deletingLastPathComponent()  // steel-metal
    func firstExisting(_ candidates: [URL]) -> String {
        candidates.first { FileManager.default.fileExists(atPath: $0.path) }?.path ?? candidates[0].path
    }
    var webgpuRoot = ProcessInfo.processInfo.environment["STEEL_WEBGPU_SCENES"]
        ?? firstExisting([
            repoRoot.deletingLastPathComponent().appendingPathComponent("steel-webgpu/assets/scenes"),
            repoRoot.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("steel-webgpu/assets/scenes"),
        ])
    var newtonAssetsRoot = ProcessInfo.processInfo.environment["NEWTON_ASSETS_ROOT"]
        ?? firstExisting([
            repoRoot.deletingLastPathComponent().appendingPathComponent("newton/newton/examples/assets"),
            repoRoot.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("newton/newton/examples/assets"),
        ])
    var folderSpecs: [(path: String, count: Int)] = []

    while !args.isEmpty {
        let arg = args.removeFirst()
        func val() -> String {
            guard !args.isEmpty else { fail("\(arg) needs a value") }
            return args.removeFirst()
        }
        func intVal() -> Int {
            guard let n = Int(val()), n >= 0 else { fail("\(arg) needs a nonnegative integer") }
            return n
        }
        switch arg {
        case "procedural", "webgpu-franka", "multi-embodiment", "csr-sparse-mass", "exotic-features", "webgpu-colored":
            preset = arg
        case "--worlds": totalWorlds = max(4, intVal())
        case "--frames": frames = max(1, intVal())
        case "--warmup": warmup = intVal()
        case "--repeats": repeats = max(1, intVal())
        case "--substeps": substepsPerFrame = max(1, intVal())
        case "--pure-threshold": pureThreshold = max(1, intVal())
        case "--max-buckets": maxBuckets = max(1, intVal())
        case "--webgpu-scenes": webgpuRoot = val()
        case "--newton-assets": newtonAssetsRoot = val()
        case "--no-baseline": compareBaseline = false
        case "--verify": verifyOracle = true
        case "--breakdown": showBreakdown = true
        case "--json": json = true
        default:
            if arg.hasPrefix("-") {
                fail("unknown --heterogeneous option: \(arg)")
            }
            if let colon = arg.lastIndex(of: ":"), let n = Int(arg[arg.index(after: colon)...]), n >= 1 {
                folderSpecs.append((String(arg[..<colon]), n))
            } else {
                folderSpecs.append((arg, 1))
            }
        }
    }

    guard let device = MTLCreateSystemDefaultDevice() else {
        fail("no Metal device available")
    }

    let dt: Float = 1.0 / Float(60 * substepsPerFrame)

    do {
        let specs: [HeteroTemplateSpec]
        let suiteName: String
        if !folderSpecs.isEmpty {
            suiteName = "folders"
            var loaded: [HeteroTemplateSpec] = []
            for spec in folderSpecs {
                loaded.append(try loadWebGPUSceneSpec(
                    url: URL(fileURLWithPath: spec.path),
                    count: spec.count,
                    substeps: substepsPerFrame,
                    randomizeL1: false))
            }
            specs = loaded
        } else {
            suiteName = preset
            switch preset {
            case "procedural":
                specs = try buildProceduralHeterogeneousBenchmark(totalWorlds: totalWorlds, substeps: substepsPerFrame)
            case "webgpu-franka":
                specs = try buildWebGPUFrankaSuite(
                    root: URL(fileURLWithPath: webgpuRoot),
                    totalWorlds: totalWorlds,
                    substeps: substepsPerFrame)
            case "multi-embodiment":
                specs = try buildMultiEmbodimentSuite(
                    webgpuRoot: URL(fileURLWithPath: webgpuRoot),
                    newtonAssetsRoot: URL(fileURLWithPath: newtonAssetsRoot),
                    totalWorlds: totalWorlds,
                    substeps: substepsPerFrame)
            case "csr-sparse-mass":
                pureThreshold = max(pureThreshold, totalWorlds + 1)
                specs = try buildCSRSparseMassSuite(
                    webgpuRoot: URL(fileURLWithPath: webgpuRoot),
                    newtonAssetsRoot: URL(fileURLWithPath: newtonAssetsRoot),
                    totalWorlds: totalWorlds,
                    substeps: substepsPerFrame)
            case "exotic-features":
                specs = try buildExoticFeaturesSuite(
                    webgpuRoot: URL(fileURLWithPath: webgpuRoot),
                    totalWorlds: totalWorlds,
                    substeps: substepsPerFrame)
            case "webgpu-colored":
                specs = try buildWebGPUColoredSuite(
                    webgpuRoot: URL(fileURLWithPath: webgpuRoot),
                    totalWorlds: totalWorlds,
                    substeps: substepsPerFrame)
            default:
                fail("unknown preset: \(preset)")
            }
        }

        let allWorlds = specs.flatMap(\.worlds)
        let allActions = specs.flatMap(\.actions)
        let combined = try SceneDescription.combining(allWorlds, name: "heterogeneous_\(suiteName)_\(allWorlds.count)")

        let batchOptions = SteelBatchOptions(
            pureBucketThreshold: pureThreshold,
            maxBuckets: maxBuckets,
            allowHeterogeneousCSR: true)

        if (mode == .colored && response == .propagation) || preset == "webgpu-colored" {
            let tCompile0 = CFAbsoluteTimeGetCurrent()
            let batched = try ColoredBatchedSolver(
                description: combined,
                device: device,
                compileOptions: SceneCompileOptions(lenient: true),
                batchOptions: batchOptions)
            let compileMs = (CFAbsoluteTimeGetCurrent() - tCompile0) * 1000.0

            for _ in 0..<warmup {
                let cb = try batched.step()
                cb.waitUntilCompleted()
            }
            var frameMsList: [Double] = []
            var gpuMsList: [Double] = []
            for _ in 0..<repeats {
                for _ in 0..<frames {
                    let t0 = CFAbsoluteTimeGetCurrent()
                    let cb = try batched.step()
                    cb.waitUntilCompleted()
                    let t1 = CFAbsoluteTimeGetCurrent()
                    if let err = cb.error { fail("GPU error: \(err)") }
                    frameMsList.append((t1 - t0) * 1000.0)
                    let gpu = (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
                    if gpu > 0 { gpuMsList.append(gpu) }
                }
            }
            let medWallMs = median(frameMsList)
            let medGpuMs = gpuMsList.isEmpty ? medWallMs : median(gpuMsList)
            let substeps = max(combined.timing.substeps, 1)
            let worldStepsPerSec = Double(combined.worldCount * substeps) / (medWallMs / 1000.0)
            let sparseResMB = Double(batched.sparseResidentBytes) / (1024.0 * 1024.0)
            let sparseVirtMB = Double(batched.sparseVirtualBytes) / (1024.0 * 1024.0)
            print("=== Steel Heterogeneous Colored Benchmark [\(suiteName)] (\(device.name)) ===")
            print(String(
                format: "Worlds: %d across %d templates -> %d buckets | compile: %.1f ms",
                combined.worldCount, specs.count, batched.buckets.count, compileMs))
            print(String(
                format: "Batched Colored: wall %.3f ms/frame | GPU %.3f ms/frame | %.0f world-steps/s | sparse %.2f / %.2f MB",
                medWallMs, medGpuMs, worldStepsPerSec, sparseResMB, sparseVirtMB))
            print("MeshSDF uploads: \(batched.distinctMeshSDFUploads) distinct / \(batched.totalMeshSDFBucketRefs) refs")
            for b in batched.bucketInfos {
                print("  bucket[\(b.bucketIndex)]: worlds=\(b.worldIndices.count) batchWorlds=\(b.batchWorlds) logical=\(b.logicalWorlds) perWorldFloats=\(b.usesPerWorldSceneFloats) worldHash=\(b.usesWorldHashedBroadphase) sparse=\(b.usesSparseScratch)")
            }
            exit(0)
        }

        // Serial / colored-immediate heterogeneous resident benchmark.
        let tCompile0 = CFAbsoluteTimeGetCurrent()
        let compiled = try SceneCompiler.compileBatched(
            combined,
            options: SceneCompileOptions(lenient: true, contacts: .producer),
            batchOptions: batchOptions)
        let tCompile1 = CFAbsoluteTimeGetCurrent()
        let config = SteelSolverConfiguration(solveMode: mode, articulatedContactResponse: response)
        let batched = try compiled.makeResidentSolver(device: device, configuration: config)
        let tCompile2 = CFAbsoluteTimeGetCurrent()
        let compileSceneMs = (tCompile1 - tCompile0) * 1000.0
        let compileMetalMs = (tCompile2 - tCompile1) * 1000.0
        let compileMs = compileSceneMs + compileMetalMs

        // Helper to apply all per-world actions at simulated time `simTime` into unified controls.
        let unifiedControls = batched.unifiedState.controls.contents().assumingMemoryBound(to: Float.self)
        let worldDofStart = batched.unifiedState.worldDofStart
        let hasAnyActions = allActions.contains {
            if case .none = $0 { return false }
            return true
        }
        func applyActions(at simTime: Double) {
            guard hasAnyActions else { return }
            for w in 0..<allActions.count {
                let base = worldDofStart[w]
                let count = worldDofStart[w + 1] - base
                allActions[w].writeTargets(atTime: simTime, dst: unifiedControls, worldDofBase: base, worldDofCount: count)
            }
        }

        // Optional exact oracle parity verification BEFORE warmup (from clean t = 0 with real actions!).
        var oracleMaxQErr: Float = 0
        var oracleMaxQdErr: Float = 0
        var oracleCheckedWorlds = 0
        if verifyOracle {
            let verifyFrames = min(frames, 12)
            let verifyBatched = try compiled.makeResidentSolver(device: device, configuration: config)
            let vCtrl = verifyBatched.unifiedState.controls.contents().assumingMemoryBound(to: Float.self)
            for f in 0..<verifyFrames {
                let t = Double(f * substepsPerFrame) * Double(dt)
                for w in 0..<allActions.count {
                    let b = worldDofStart[w], c = worldDofStart[w + 1] - b
                    allActions[w].writeTargets(atTime: t, dst: vCtrl, worldDofBase: b, worldDofCount: c)
                }
                try verifyBatched.run(steps: substepsPerFrame, dt: dt, syncUnifiedInputs: hasAnyActions, syncUnifiedOutputs: true)
            }
            let bQ = verifyBatched.unifiedState.coordinates.contents().assumingMemoryBound(to: Float.self)
            let bQd = verifyBatched.unifiedState.velocities.contents().assumingMemoryBound(to: Float.self)

            // Sample first world of EVERY template class (covering both pure & CSR buckets!).
            var sampleWorlds: [(world: Int, label: String)] = []
            var cursor = 0
            for spec in specs {
                if spec.worlds.count > 0 {
                    sampleWorlds.append((cursor, spec.label))
                }
                cursor += spec.worlds.count
            }
            for sample in sampleWorlds {
                let w = sample.world
                let soloDesc = try combined.subset(worlds: [w])
                let soloCompiled = try SceneCompiler.compile(
                    soloDesc, options: SceneCompileOptions(lenient: true, contacts: .producer))
                let soloProd = try soloCompiled.contacts?.makeGPUProducer(device: device)
                let soloSolver = try SteelResidentSolver(
                    model: soloCompiled.model, initialState: soloCompiled.initialState,
                    producer: soloProd, bodyTargets: soloCompiled.contacts?.bodyTargets,
                    worldOrigins: soloCompiled.contacts?.worldOrigins ?? [],
                    options: soloCompiled.options, capacity: soloCompiled.capacity,
                    device: device, configuration: config,
                    sharedQueue: nil, sharedSparseContext: nil)
                try soloSolver.setLinkFrames(soloCompiled.principalRotation)
                let sCtrl = soloSolver.state.controls.contents().assumingMemoryBound(to: Float.self)
                let nd = soloCompiled.model.dofCount
                for f in 0..<verifyFrames {
                    let t = Double(f * substepsPerFrame) * Double(dt)
                    allActions[w].writeTargets(atTime: t, dst: sCtrl, worldDofBase: 0, worldDofCount: nd)
                    try soloSolver.run(steps: substepsPerFrame, dt: dt)
                }
                var soloState = soloCompiled.initialState
                try soloSolver.download(into: &soloState)
                let q0 = batched.unifiedState.worldCoordStart[w], q1 = batched.unifiedState.worldCoordStart[w + 1]
                let d0 = batched.unifiedState.worldDofStart[w], d1 = batched.unifiedState.worldDofStart[w + 1]
                var wqErr: Float = 0, wqdErr: Float = 0
                for i in 0..<(q1 - q0) {
                    let err = abs(bQ[q0 + i] - soloState.q[i])
                    if !err.isFinite { wqErr = .infinity } else { wqErr = max(wqErr, err) }
                }
                for i in 0..<(d1 - d0) {
                    let err = abs(bQd[d0 + i] - soloState.qd[i])
                    if !err.isFinite { wqdErr = .infinity } else { wqdErr = max(wqdErr, err) }
                }
                oracleMaxQErr = max(oracleMaxQErr, wqErr)
                oracleMaxQdErr = max(oracleMaxQdErr, wqdErr)
                oracleCheckedWorlds += 1
                if !json {
                    let bIdx = compiled.plan.bucketOfWorld[w].bucket
                    let padLabel = sample.label.padding(toLength: 24, withPad: " ", startingAt: 0)
                    print("  verify world[\(String(format: "%3d", w))] \(padLabel) (bucket \(bIdx)): max|dq|=\(String(format: "%.2e", wqErr)) max|dqd|=\(String(format: "%.2e", wqdErr))")
                }
            }
        }

        // Timed batched benchmark (with real per-world action playback!).
        var simFrame = 0
        for _ in 0..<warmup {
            applyActions(at: Double(simFrame * substepsPerFrame) * Double(dt))
            try batched.run(steps: substepsPerFrame, dt: dt, syncUnifiedInputs: hasAnyActions, syncUnifiedOutputs: true)
            simFrame += 1
        }
        var frameMsList: [Double] = []
        var gpuMsList: [Double] = []
        for _ in 0..<repeats {
            for _ in 0..<frames {
                let t0 = CFAbsoluteTimeGetCurrent()
                applyActions(at: Double(simFrame * substepsPerFrame) * Double(dt))
                try batched.run(steps: substepsPerFrame, dt: dt, syncUnifiedInputs: hasAnyActions, syncUnifiedOutputs: true)
                let t1 = CFAbsoluteTimeGetCurrent()
                frameMsList.append((t1 - t0) * 1000.0)
                if batched.lastGPUTime > 0 { gpuMsList.append(batched.lastGPUTime * 1000.0) }
                simFrame += 1
            }
        }
        let medWallMs = median(frameMsList)
        let medGpuMs = gpuMsList.isEmpty ? medWallMs : median(gpuMsList)
        let worldStepsPerSec = Double(combined.worldCount * substepsPerFrame) / (medWallMs / 1000.0)
        let sparseResMB = Double(batched.sparseTotalResidentBytes) / (1024.0 * 1024.0)
        let sparseVirtMB = Double(batched.sparseTotalVirtualBytes) / (1024.0 * 1024.0)
        let savingsPct = sparseVirtMB > 0 ? (1.0 - sparseResMB / sparseVirtMB) * 100.0 : 0.0

        // Optional per-bucket isolated timing breakdown (shows critical path max_k T_k vs sum_k T_k!).
        var bucketSoloMs: [Double] = []
        if showBreakdown {
            for b in batched.buckets {
                var times: [Double] = []
                for _ in 0..<min(frames, 15) {
                    let t0 = CFAbsoluteTimeGetCurrent()
                    try b.residentSolver.run(steps: substepsPerFrame, dt: dt)
                    let t1 = CFAbsoluteTimeGetCurrent()
                    times.append((t1 - t0) * 1000.0)
                }
                bucketSoloMs.append(median(times))
            }
        }

        // Baseline: sequential separate solvers (one solver + one command buffer per template class).
        var baselineWallMs: Double? = nil
        var separateCompileMs: Double = 0
        if compareBaseline {
            let tBaseC0 = CFAbsoluteTimeGetCurrent()
            var separateSolvers: [(solver: SteelResidentSolver, actions: [WorldActionSource], dofsPerWorld: Int)] = []
            for spec in specs where !spec.worlds.isEmpty {
                let rep = spec.worlds.count > 1
                    ? try SceneDescription.combining(spec.worlds, name: spec.label)
                    : spec.worlds[0]
                let c = try SceneCompiler.compile(rep, options: SceneCompileOptions(lenient: true, contacts: .producer))
                let producer: RigidContactGPUProducer? = try c.contacts.map { try $0.makeGPUProducer(device: device) }
                let solver = try SteelResidentSolver(
                    model: c.model, initialState: c.initialState,
                    producer: producer, bodyTargets: c.contacts?.bodyTargets,
                    worldOrigins: c.contacts?.worldOrigins ?? [],
                    options: c.options, capacity: c.capacity,
                    device: device, configuration: config,
                    sharedQueue: nil, sharedSparseContext: nil)
                try solver.setLinkFrames(c.principalRotation)
                separateSolvers.append((solver, spec.actions, c.model.dofCount / max(spec.worlds.count, 1)))
            }
            separateCompileMs = (CFAbsoluteTimeGetCurrent() - tBaseC0) * 1000.0
            var baseFrame = 0
            func runSeparateFrame() throws {
                let simTime = Double(baseFrame * substepsPerFrame) * Double(dt)
                for entry in separateSolvers {
                    if hasAnyActions {
                        let ptr = entry.solver.state.controls.contents().assumingMemoryBound(to: Float.self)
                        for w in 0..<entry.actions.count {
                            entry.actions[w].writeTargets(
                                atTime: simTime, dst: ptr,
                                worldDofBase: w * entry.dofsPerWorld, worldDofCount: entry.dofsPerWorld)
                        }
                    }
                    try entry.solver.run(steps: substepsPerFrame, dt: dt)
                }
                baseFrame += 1
            }
            for _ in 0..<warmup { try runSeparateFrame() }
            var baseList: [Double] = []
            for _ in 0..<repeats {
                for _ in 0..<frames {
                    let t0 = CFAbsoluteTimeGetCurrent()
                    try runSeparateFrame()
                    let t1 = CFAbsoluteTimeGetCurrent()
                    baseList.append((t1 - t0) * 1000.0)
                }
            }
            baselineWallMs = median(baseList)
        }

        if json {
            let speedup = baselineWallMs.map { $0 / medWallMs } ?? 1.0
            print(String(
                format: "{\"suite\":\"%@\",\"worlds\":%d,\"buckets\":%d,\"substeps\":%d,\"compile_ms\":%.2f,\"compile_scene_ms\":%.2f,\"compile_metal_ms\":%.2f,\"wall_ms\":%.3f,\"gpu_ms\":%.3f,\"world_steps_per_sec\":%.1f,\"sparse_resident_mb\":%.2f,\"sparse_virtual_mb\":%.2f,\"sparse_savings_pct\":%.1f,\"baseline_wall_ms\":%.3f,\"speedup\":%.2f,\"oracle_max_dq\":%.3e,\"oracle_max_dqd\":%.3e}",
                suiteName, combined.worldCount, batched.bucketCount, substepsPerFrame,
                compileMs, compileSceneMs, compileMetalMs, medWallMs, medGpuMs,
                worldStepsPerSec, sparseResMB, sparseVirtMB, savingsPct,
                baselineWallMs ?? 0, speedup, oracleMaxQErr, oracleMaxQdErr))
        } else {
            let pureCount = batched.buckets.filter(\.isPureHomogeneous).count
            let csrCount = batched.bucketCount - pureCount
            print("=== Steel Heterogeneous Benchmark [\(suiteName)] (\(device.name)) ===")
            print(String(
                format: "Worlds: %d across %d templates (actions=%@) -> %d buckets (%d pure, %d CSR)",
                combined.worldCount, specs.count, hasAnyActions ? "active" : "passive",
                batched.bucketCount, pureCount, csrCount))
            print(String(
                format: "Compile: %.1f ms total (scene=%.1f ms, metal=%.1f ms)%@",
                compileMs, compileSceneMs, compileMetalMs,
                compareBaseline ? String(format: " | separate=%.1f ms", separateCompileMs) : ""))
            print(String(
                format: "Batched:          wall %.3f ms/frame | GPU %.3f ms/frame (%d substeps) | %.0f world-steps/s",
                medWallMs, medGpuMs, substepsPerFrame, worldStepsPerSec))
            if let base = baselineWallMs {
                let baseWss = Double(combined.worldCount * substepsPerFrame) / (base / 1000.0)
                print(String(
                    format: "Separate solvers: wall %.3f ms/frame (%d substeps) | %.0f world-steps/s  (batched speedup: %.2fx)",
                    base, substepsPerFrame, baseWss, base / medWallMs))
            }
            if verifyOracle {
                print(String(
                    format: "Oracle Parity (%d sampled worlds across all templates): max|dq|=%.2e, max|dqd|=%.2e",
                    oracleCheckedWorlds, oracleMaxQErr, oracleMaxQdErr))
            }
            print(String(
                format: "Metal 4 Sparse Mem: %.2f MB resident / %.2f MB virtual (%.1f%% saved, %d active heaps)",
                sparseResMB, sparseVirtMB, savingsPct, batched.sparseActiveHeapCount))
            if let store = batched.sharedAssets {
                let geomMB = Double(store.sharedGeometryBytes) / (1024.0 * 1024.0)
                print(String(
                    format: "Shared Asset Store: %d distinct hulls, %d distinct MeshSDFs (%.2f MB shared GPU geom)",
                    store.distinctHullCount, store.distinctMeshSDFCount, geomMB))
            }
            if showBreakdown && !bucketSoloMs.isEmpty {
                let sumMs = bucketSoloMs.reduce(0, +)
                let maxMs = bucketSoloMs.max() ?? 0
                print(String(
                    format: "Bucket solo sum: %.3f ms | critical path max: %.3f ms (parallel ceiling: %.2fx)",
                    sumMs, maxMs, maxMs > 0 ? sumMs / maxMs : 1.0))
            }
            for (bi, b) in batched.buckets.enumerated() {
                let kind = b.isPureHomogeneous ? "pure" : "csr "
                let compact = b.usesCompactRows
                let multiMass = b.hasMultiTopologySparseMass
                let soloStr = bi < bucketSoloMs.count ? String(format: " solo=%.3fms", bucketSoloMs[bi]) : ""
                print("  bucket[\(b.index)] \(kind): worlds=\(b.worldCount) dofs=\(b.compiled.model.dofCount) bodies=\(b.compiled.model.bodyCount) compactRows=\(compact) multiSparseMass=\(multiMass)\(soloStr)")
            }
        }
        exit(0)
    } catch {
        fail("heterogeneous benchmark failed: \(error)")
    }
}

// MARK: - Real Scene & Multi-Embodiment Builders

private func randomizeSceneL1(_ base: SceneDescription, seed: Int, massJitter: Double = 0.15) -> SceneDescription {
    var d = base
    // Deterministic L1 mass/inertia/friction randomization that preserves topology identically.
    let s = Double((seed * 73 + 19) % 11) / 10.0 - 0.5  // [-0.5, +0.5]
    let mScale = 1.0 + 2.0 * massJitter * s
    for i in d.bodies.indices where !d.bodies[i].kinematic && d.bodies[i].mass > 0 {
        d.bodies[i].mass *= mScale
        d.bodies[i].inertia = d.bodies[i].inertia.map { $0 * mScale }
    }
    let fScale = 1.0 + 0.25 * s
    for i in d.shapes.indices where d.shapes[i].body != nil {
        d.shapes[i].material.friction = max(0.15, d.shapes[i].material.friction * fScale)
    }
    return d
}

private func loadWebGPUSceneSpec(
    url: URL,
    count: Int,
    substeps: Int,
    randomizeL1: Bool
) throws -> HeteroTemplateSpec {
    let scene = try SteelScene.load(from: url)
    try refuseDriveCycle(scene)
    var desc = try NewtonSceneConversion.description(of: scene, lenient: true, acceptsColoredSolveMode: true).description
    if desc.worldCount > 1 { desc = try desc.localWorld(0) }
    desc.timing.substeps = substeps
    desc.timing.frameDuration = 1.0 / 60.0

    // Discover real baked target driven DOFs once from a lightweight single-world compile.
    var drivenDofs: [Int] = []
    if !scene.targets.isEmpty {
        let singleCompiled = try SceneCompiler.compile(desc, options: SceneCompileOptions(lenient: true, contacts: .producer))
        drivenDofs = (try? BakedTargetPlayback.drivenDofs(scene: scene, compiled: singleCompiled)) ?? []
    }

    var worlds: [SceneDescription] = []
    var actions: [WorldActionSource] = []
    worlds.reserveCapacity(count)
    actions.reserveCapacity(count)
    for w in 0..<count {
        let variant = randomizeL1 ? randomizeSceneL1(desc, seed: w) : desc
        worlds.append(variant)
        if !scene.targets.isEmpty && !drivenDofs.isEmpty {
            // Stagger phase by 0.12s per world so every world plays a distinct part of the task trajectory!
            let maxOffset = max(0.0, Double(max(scene.targets.frames - 120, 0)) / SceneTargets.sampleRate)
            let offset = maxOffset > 0 ? (Double(w) * 0.12).truncatingRemainder(dividingBy: maxOffset) : 0.0
            actions.append(.baked(targets: scene.targets, localDofs: drivenDofs, phaseOffset: offset))
        } else {
            actions.append(.none)
        }
    }
    return HeteroTemplateSpec(label: url.lastPathComponent, scene: desc, count: count, worlds: worlds, actions: actions)
}

/// Builds a faithful 35-DOF Unitree G1-class humanoid (free pelvis 6 DOF + 2x6-DOF legs with
/// 4-point sole spheres + 3-DOF waist + 2x7-DOF arms, PD drives & joint limits matching G1Walking).
private func makeUnitreeG1Humanoid(name: String = "g1_35dof", massScale: Double = 1.0, substeps: Int = 4) -> SceneDescription {
    var d = SceneDescription(name: name)
    d.timing = SceneDescription.Timing(frameDuration: 1.0 / 60.0, substeps: substeps)
    d.shapes = [.ground(friction: 0.9)]
    d.solver.options = SteelOptions()
    d.solver.options.iterations = 8

    // Pelvis (body 0) on free joint at z = 0.80m (standing height).
    d.bodies.append(.box(name: "pelvis", mass: 3.8 * massScale, halfExtents: SIMD3(0.09, 0.12, 0.06)))
    d.joints.append(.free("root", child: 0, pose: .translation(0, 0, 0.80)))
    var pelvisShape = SceneDescription.Shape(body: 0, pose: .identity, geometry: .box(halfExtents: SIMD3(0.09, 0.12, 0.06)))
    pelvisShape.material.friction = 0.8
    pelvisShape.collisionGroup = -1
    d.shapes.append(pelvisShape)

    func addRevoluteLink(
        name: String, parent: Int, parentOffset: SIMD3<Double>, childOffset: SIMD3<Double>,
        axis: SIMD3<Double>, mass: Double, halfExtents: SIMD3<Double>,
        lower: Double, upper: Double, kp: Double, kv: Double, maxForce: Double,
        initQ: Double = 0.0, shape: SceneDescription.Geometry? = nil, solePoints: Bool = false
    ) -> Int {
        let idx = d.bodies.count
        d.bodies.append(.box(name: name, mass: mass * massScale, halfExtents: halfExtents))
        var dof = SceneDescription.Dof(axis: axis)
        dof.lower = lower
        dof.upper = upper
        dof.armature = 0.015
        dof.drive = SceneDescription.Drive(stiffness: kp, damping: kv, targetPosition: initQ, maxForce: maxForce)
        var j = SceneDescription.Joint(
            name: "j_\(name)", kind: .revolute, parent: parent, child: idx,
            parentFrame: .translation(parentOffset.x, parentOffset.y, parentOffset.z),
            childFrame: .translation(childOffset.x, childOffset.y, childOffset.z),
            dofs: [dof])
        j.position = [initQ]
        d.joints.append(j)
        if solePoints {
            // 4-point sole spheres like G1Walking/steel_scene.py (ground-only group -1).
            for (sx, sy) in [(-0.07, -0.03), (-0.07, 0.03), (0.11, -0.03), (0.11, 0.03)] {
                var s = SceneDescription.Shape(body: idx, pose: .translation(sx, sy, -0.025), geometry: .sphere(radius: 0.018))
                s.material.friction = 1.0
                s.collisionGroup = -1
                d.shapes.append(s)
            }
        } else {
            var s = SceneDescription.Shape(body: idx, pose: .identity, geometry: shape ?? .box(halfExtents: halfExtents))
            s.material.friction = 0.8
            s.collisionGroup = -1
            d.shapes.append(s)
        }
        return idx
    }

    // Two 6-DOF legs (hip pitch/roll/yaw, knee pitch, ankle pitch/roll) = 12 DOFs.
    for (side, sign) in [("l", 1.0), ("r", -1.0)] {
        let hipP = addRevoluteLink(
            name: "\(side)_hip_p", parent: 0, parentOffset: SIMD3(0, 0.095 * sign, -0.06), childOffset: .zero,
            axis: SIMD3(0, 1, 0), mass: 1.35, halfExtents: SIMD3(0.05, 0.05, 0.05),
            lower: -2.2, upper: 2.2, kp: 100, kv: 6, maxForce: 88, initQ: -0.15)
        let hipR = addRevoluteLink(
            name: "\(side)_hip_r", parent: hipP, parentOffset: .zero, childOffset: .zero,
            axis: SIMD3(1, 0, 0), mass: 1.30, halfExtents: SIMD3(0.05, 0.05, 0.05),
            lower: -0.8, upper: 0.8, kp: 100, kv: 6, maxForce: 88)
        let hipY = addRevoluteLink(
            name: "\(side)_hip_y", parent: hipR, parentOffset: SIMD3(0, 0, -0.15), childOffset: SIMD3(0, 0, 0.15),
            axis: SIMD3(0, 0, 1), mass: 1.70, halfExtents: SIMD3(0.045, 0.045, 0.15),
            lower: -1.5, upper: 1.5, kp: 100, kv: 6, maxForce: 88,
            shape: .capsule(radius: 0.048, halfLength: 0.13))
        let knee = addRevoluteLink(
            name: "\(side)_knee", parent: hipY, parentOffset: SIMD3(0, 0, -0.17), childOffset: SIMD3(0, 0, 0.16),
            axis: SIMD3(0, 1, 0), mass: 1.45, halfExtents: SIMD3(0.04, 0.04, 0.16),
            lower: -0.05, upper: 2.4, kp: 150, kv: 8, maxForce: 139, initQ: 0.30,
            shape: .capsule(radius: 0.042, halfLength: 0.14))
        let ankP = addRevoluteLink(
            name: "\(side)_ank_p", parent: knee, parentOffset: SIMD3(0, 0, -0.16), childOffset: .zero,
            axis: SIMD3(0, 1, 0), mass: 0.35, halfExtents: SIMD3(0.03, 0.03, 0.03),
            lower: -0.85, upper: 0.55, kp: 40, kv: 3, maxForce: 50, initQ: -0.15)
        _ = addRevoluteLink(
            name: "\(side)_ank_r", parent: ankP, parentOffset: SIMD3(0, 0, -0.02), childOffset: SIMD3(0, 0, 0.02),
            axis: SIMD3(1, 0, 0), mass: 0.65, halfExtents: SIMD3(0.10, 0.04, 0.025),
            lower: -0.45, upper: 0.45, kp: 40, kv: 3, maxForce: 50, solePoints: true)
    }

    // 3-DOF Waist + Torso = 3 DOFs.
    let wYaw = addRevoluteLink(
        name: "waist_y", parent: 0, parentOffset: SIMD3(0, 0, 0.07), childOffset: .zero,
        axis: SIMD3(0, 0, 1), mass: 0.9, halfExtents: SIMD3(0.06, 0.08, 0.04),
        lower: -1.2, upper: 1.2, kp: 120, kv: 6, maxForce: 88)
    let wRoll = addRevoluteLink(
        name: "waist_r", parent: wYaw, parentOffset: SIMD3(0, 0, 0.05), childOffset: .zero,
        axis: SIMD3(1, 0, 0), mass: 0.9, halfExtents: SIMD3(0.06, 0.08, 0.04),
        lower: -0.5, upper: 0.5, kp: 120, kv: 6, maxForce: 88)
    let torso = addRevoluteLink(
        name: "torso", parent: wRoll, parentOffset: SIMD3(0, 0, 0.14), childOffset: SIMD3(0, 0, -0.12),
        axis: SIMD3(0, 1, 0), mass: 6.2, halfExtents: SIMD3(0.10, 0.14, 0.15),
        lower: -0.6, upper: 0.6, kp: 150, kv: 8, maxForce: 88)

    // Two 7-DOF Arms (shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw) = 14 DOFs.
    // Total DOFs = 6 (free) + 12 (legs) + 3 (waist) + 14 (arms) = 35 DOFs!
    for (side, sign) in [("l", 1.0), ("r", -1.0)] {
        let shP = addRevoluteLink(
            name: "\(side)_sh_p", parent: torso, parentOffset: SIMD3(0, 0.17 * sign, 0.11), childOffset: .zero,
            axis: SIMD3(0, 1, 0), mass: 0.72, halfExtents: SIMD3(0.04, 0.04, 0.04),
            lower: -2.6, upper: 2.6, kp: 40, kv: 2.5, maxForce: 25)
        let shR = addRevoluteLink(
            name: "\(side)_sh_r", parent: shP, parentOffset: .zero, childOffset: .zero,
            axis: SIMD3(1, 0, 0), mass: 0.65, halfExtents: SIMD3(0.04, 0.04, 0.04),
            lower: -1.6, upper: 1.6, kp: 40, kv: 2.5, maxForce: 25, initQ: 0.25 * sign)
        let shY = addRevoluteLink(
            name: "\(side)_sh_y", parent: shR, parentOffset: SIMD3(0, 0, -0.11), childOffset: SIMD3(0, 0, 0.11),
            axis: SIMD3(0, 0, 1), mass: 0.65, halfExtents: SIMD3(0.032, 0.032, 0.11),
            lower: -2.0, upper: 2.0, kp: 40, kv: 2.5, maxForce: 25,
            shape: .capsule(radius: 0.032, halfLength: 0.09))
        let elb = addRevoluteLink(
            name: "\(side)_elbow", parent: shY, parentOffset: SIMD3(0, 0, -0.11), childOffset: SIMD3(0, 0, 0.10),
            axis: SIMD3(0, 1, 0), mass: 0.55, halfExtents: SIMD3(0.03, 0.03, 0.10),
            lower: -1.0, upper: 2.0, kp: 40, kv: 2.5, maxForce: 25, initQ: 0.55,
            shape: .capsule(radius: 0.028, halfLength: 0.08))
        let wrR = addRevoluteLink(
            name: "\(side)_wr_r", parent: elb, parentOffset: SIMD3(0, 0, -0.10), childOffset: .zero,
            axis: SIMD3(1, 0, 0), mass: 0.20, halfExtents: SIMD3(0.025, 0.025, 0.025),
            lower: -1.8, upper: 1.8, kp: 20, kv: 1.5, maxForce: 10)
        let wrP = addRevoluteLink(
            name: "\(side)_wr_p", parent: wrR, parentOffset: .zero, childOffset: .zero,
            axis: SIMD3(0, 1, 0), mass: 0.20, halfExtents: SIMD3(0.025, 0.025, 0.025),
            lower: -1.2, upper: 1.2, kp: 20, kv: 1.5, maxForce: 10)
        _ = addRevoluteLink(
            name: "\(side)_wr_y", parent: wrP, parentOffset: SIMD3(0, 0, -0.05), childOffset: SIMD3(0, 0, 0.04),
            axis: SIMD3(0, 0, 1), mass: 0.28, halfExtents: SIMD3(0.04, 0.025, 0.05),
            lower: -1.2, upper: 1.2, kp: 20, kv: 1.5, maxForce: 10)
    }
    return d
}

private func makeSinusoidalAction(
    for scene: SceneDescription,
    amplitude: Float,
    freqHz: Double,
    phase: Double
) throws -> WorldActionSource {
    let single = try SceneCompiler.compile(scene, options: SceneCompileOptions(lenient: true, contacts: .producer))
    let sceneDofStarts = scene.dofStarts
    var dofs: [Int] = []
    var bases: [Float] = []
    var amps: [Float] = []
    for (jIdx, j) in scene.joints.enumerated() where !j.isLoopClosure {
        guard j.kind == .revolute || j.kind == .prismatic else { continue }
        let baseSceneDof = sceneDofStarts[jIdx]
        for (k, dofSpec) in j.dofs.enumerated() {
            guard let drive = dofSpec.drive, drive.stiffness > 0 else { continue }
            let sDof = baseSceneDof + k
            guard sDof < single.steelDofOfSceneDof.count else { continue }
            let steelDof = single.steelDofOfSceneDof[sDof]
            guard steelDof >= 0 else { continue }
            let qInit = Float((j.position.flatMap { k < $0.count ? $0[k] : nil }) ?? drive.targetPosition)
            let lo = dofSpec.lower, hi = dofSpec.upper
            let safeAmp: Float
            if lo.isFinite && hi.isFinite && hi > lo {
                safeAmp = min(amplitude, Float(0.35 * (hi - lo)))
            } else {
                safeAmp = amplitude
            }
            dofs.append(steelDof)
            bases.append(qInit)
            amps.append(safeAmp)
        }
    }
    return dofs.isEmpty ? .none : .sinusoidal(localDofs: dofs, basePositions: bases, amplitudes: amps, freqHz: freqHz, phase: phase)
}

private func loadMJCFSpec(
    url: URL, label: String, count: Int, substeps: Int,
    rootHeight: Double? = nil, kp: Double = 45.0, kv: Double = 4.0, amp: Float = 0.28
) throws -> HeteroTemplateSpec {
    var impOpts = MJCFImporter.Options()
    impOpts.groundIfMissing = true
    var desc = try MJCFImporter(options: impOpts).load(url).scene
    desc.timing = SceneDescription.Timing(frameDuration: 1.0 / 60.0, substeps: substeps)
    desc.solver.options = SteelOptions()
    desc.solver.options.iterations = 8
    // Ensure a valid +Z ground plane and PD drives on actuated hinge joints.
    for i in desc.shapes.indices where desc.shapes[i].body == nil {
        if case .plane = desc.shapes[i].geometry {
            desc.shapes[i].pose = .identity
        }
    }
    if let rootHeight {
        for j in desc.joints.indices where desc.joints[j].kind == .free && desc.joints[j].parent == nil {
            desc.joints[j].parentFrame = .translation(0, 0, rootHeight)
        }
    }
    for j in desc.joints.indices where desc.joints[j].kind == .revolute {
        for k in desc.joints[j].dofs.indices {
            if desc.joints[j].dofs[k].drive == nil {
                let q0 = (desc.joints[j].position.flatMap { k < $0.count ? $0[k] : nil }) ?? 0.0
                desc.joints[j].dofs[k].drive = .init(stiffness: kp, damping: kv, targetPosition: q0, maxForce: 60.0)
            }
        }
    }
    var worlds: [SceneDescription] = []
    var actions: [WorldActionSource] = []
    for w in 0..<count {
        let variant = randomizeSceneL1(desc, seed: w, massJitter: 0.12)
        worlds.append(variant)
        actions.append(try makeSinusoidalAction(for: variant, amplitude: amp, freqHz: 1.4, phase: Double(w) * 0.35))
    }
    return HeteroTemplateSpec(label: label, scene: desc, count: count, worlds: worlds, actions: actions)
}

private func loadURDFSpec(
    url: URL, label: String, count: Int, substeps: Int,
    rootHeight: Double = 0.55, amp: Float = 0.25
) throws -> HeteroTemplateSpec {
    var opts = URDFImporter.Options()
    opts.base = .floating
    opts.basePose = .translation(0, 0, rootHeight)
    opts.drive = (stiffness: 60.0, damping: 4.0)
    opts.ground = true
    opts.selfCollisions = false
    var desc = try URDFImporter(options: opts).load(url).scene
    desc.timing = SceneDescription.Timing(frameDuration: 1.0 / 60.0, substeps: substeps)
    desc.solver.options = SteelOptions()
    desc.solver.options.iterations = 8
    var worlds: [SceneDescription] = []
    var actions: [WorldActionSource] = []
    for w in 0..<count {
        let variant = randomizeSceneL1(desc, seed: w, massJitter: 0.12)
        worlds.append(variant)
        actions.append(try makeSinusoidalAction(for: variant, amplitude: amp, freqHz: 1.6, phase: Double(w) * 0.4))
    }
    return HeteroTemplateSpec(label: label, scene: desc, count: count, worlds: worlds, actions: actions)
}

private func buildG1Spec(count: Int, substeps: Int) throws -> HeteroTemplateSpec {
    let base = makeUnitreeG1Humanoid(name: "g1_35dof", massScale: 1.0, substeps: substeps)
    var worlds: [SceneDescription] = []
    var actions: [WorldActionSource] = []
    for w in 0..<count {
        let variant = randomizeSceneL1(base, seed: w, massJitter: 0.15)
        worlds.append(variant)
        actions.append(try makeSinusoidalAction(for: variant, amplitude: 0.22, freqHz: 1.5, phase: Double(w) * 0.3))
    }
    return HeteroTemplateSpec(label: "unitree_g1_35dof", scene: base, count: count, worlds: worlds, actions: actions)
}

// MARK: - Benchmark Suites

private func buildWebGPUFrankaSuite(
    root: URL, totalWorlds: Int, substeps: Int
) throws -> [HeteroTemplateSpec] {
    // Weighted multi-task Franka manipulation fleet with real baked trajectories + L1 randomization.
    let weights: [(name: String, pct: Int)] = [
        ("plate_rack", 24),
        ("jenga", 20),
        ("drawer_fork", 18),
        ("franka_cable_pick_place", 14),
        ("balance_board", 10),
        ("toaster", 8),
        ("box_turn", 6),
    ]
    var specs: [HeteroTemplateSpec] = []
    var allocated = 0
    for (idx, w) in weights.enumerated() {
        let n = idx == weights.count - 1
            ? max(1, totalWorlds - allocated)
            : max(1, (totalWorlds * w.pct) / 100)
        allocated += n
        specs.append(try loadWebGPUSceneSpec(
            url: root.appendingPathComponent(w.name),
            count: n,
            substeps: substeps,
            randomizeL1: true))
    }
    return specs
}

private func buildMultiEmbodimentSuite(
    webgpuRoot: URL, newtonAssetsRoot: URL, totalWorlds: Int, substeps: Int
) throws -> [HeteroTemplateSpec] {
    // Real cross-embodiment RL mix: Unitree G1 + Franka tasks + Wuji Hand + UR5e+Wuji +
    // Robotiq closed-loop + MJCF Humanoid + MJCF Ant + URDF Quadruped + Ragdoll tail.
    let nG1 = max(2, (totalWorlds * 20) / 100)
    let nPlateRack = max(2, (totalWorlds * 14) / 100)
    let nHandStairs = max(2, (totalWorlds * 14) / 100)
    let nHumanoid = max(2, (totalWorlds * 12) / 100)
    let nQuad = max(2, (totalWorlds * 12) / 100)
    let nFrankaCable = max(2, (totalWorlds * 10) / 100)
    let nAnt = max(1, (totalWorlds * 6) / 100)
    let nRobotiq = max(1, (totalWorlds * 4) / 100)
    let nPiano = max(1, (totalWorlds * 4) / 100)
    let used = nG1 + nPlateRack + nHandStairs + nHumanoid + nQuad + nFrankaCable + nAnt + nRobotiq + nPiano
    let nRagdoll = max(1, totalWorlds - used)

    return [
        try buildG1Spec(count: nG1, substeps: substeps),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("plate_rack"), count: nPlateRack, substeps: substeps, randomizeL1: true),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("hand_stairs"), count: nHandStairs, substeps: substeps, randomizeL1: true),
        try loadMJCFSpec(url: newtonAssetsRoot.appendingPathComponent("nv_humanoid.xml"), label: "mjcf_humanoid_28dof", count: nHumanoid, substeps: substeps, rootHeight: 1.35),
        try loadURDFSpec(url: newtonAssetsRoot.appendingPathComponent("quadruped.urdf"), label: "urdf_quadruped_18dof", count: nQuad, substeps: substeps, rootHeight: 0.55),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("franka_cable_pick_place"), count: nFrankaCable, substeps: substeps, randomizeL1: true),
        try loadMJCFSpec(url: newtonAssetsRoot.appendingPathComponent("nv_ant.xml"), label: "mjcf_ant_14dof", count: nAnt, substeps: substeps, rootHeight: 0.65),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("loop_robotiq_curl"), count: nRobotiq, substeps: substeps, randomizeL1: false),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("toy_piano"), count: nPiano, substeps: substeps, randomizeL1: false),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("ragdoll"), count: nRagdoll, substeps: substeps, randomizeL1: true),
    ]
}

private func buildCSRSparseMassSuite(
    webgpuRoot: URL, newtonAssetsRoot: URL, totalWorlds: Int, substeps: Int
) throws -> [HeteroTemplateSpec] {
    // Forces multiple distinct 24-64 DOF embodiments into a single heterogeneous CSR bucket
    // to stress STEEL_SPARSE_MULTI == 1 + STEEL_HETEROGENEOUS_WORLDS == 1 + STEEL_COMPACT_ROWS == 1.
    let each = max(2, totalWorlds / 4)
    let rem = max(2, totalWorlds - each * 3)
    return [
        try buildG1Spec(count: each, substeps: substeps),
        try loadMJCFSpec(url: newtonAssetsRoot.appendingPathComponent("nv_humanoid.xml"), label: "mjcf_humanoid_28dof", count: each, substeps: substeps, rootHeight: 1.35),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("hand_stairs"), count: each, substeps: substeps, randomizeL1: true),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("toy_piano"), count: rem, substeps: substeps, randomizeL1: true),
    ]
}

private func buildExoticFeaturesSuite(
    webgpuRoot: URL, totalWorlds: Int, substeps: Int
) throws -> [HeteroTemplateSpec] {
    // Real MeshSDF + native cables + closed-loop linkages (tests SharedCollisionAssetStore MeshSDF dedup!).
    let nNutBolt = max(2, (totalWorlds * 25) / 100)
    let nRJ45 = max(2, (totalWorlds * 20) / 100)
    let nRobotiq = max(2, (totalWorlds * 20) / 100)
    let nFrankaCable = max(2, (totalWorlds * 20) / 100)
    let nStrand = max(1, totalWorlds - (nNutBolt + nRJ45 + nRobotiq + nFrankaCable))
    return [
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("nut_bolt_sdf"), count: nNutBolt, substeps: substeps, randomizeL1: false),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("contacts_rj45_plug"), count: nRJ45, substeps: substeps, randomizeL1: false),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("loop_robotiq_curl"), count: nRobotiq, substeps: substeps, randomizeL1: false),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("franka_cable_pick_place"), count: nFrankaCable, substeps: substeps, randomizeL1: false),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("loop_strandbeest_blocks"), count: nStrand, substeps: substeps, randomizeL1: false),
    ]
}

private func buildWebGPUColoredSuite(
    webgpuRoot: URL, totalWorlds: Int, substeps: Int
) throws -> [HeteroTemplateSpec] {
    let nJenga = max(2, (totalWorlds * 30) / 100)
    let nBalance = max(2, (totalWorlds * 25) / 100)
    let nDrawer = max(2, (totalWorlds * 20) / 100)
    let nBolt = max(2, (totalWorlds * 15) / 100)
    let nRagdoll = max(1, totalWorlds - (nJenga + nBalance + nDrawer + nBolt))
    return [
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("jenga"), count: nJenga, substeps: substeps, randomizeL1: true),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("balance_board"), count: nBalance, substeps: substeps, randomizeL1: true),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("drawer_fork"), count: nDrawer, substeps: substeps, randomizeL1: true),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("bolt_sweep"), count: nBolt, substeps: substeps, randomizeL1: false),
        try loadWebGPUSceneSpec(url: webgpuRoot.appendingPathComponent("ragdoll"), count: nRagdoll, substeps: substeps, randomizeL1: true),
    ]
}

private func buildProceduralHeterogeneousBenchmark(
    totalWorlds: Int, substeps: Int
) throws -> [HeteroTemplateSpec] {
    func makeBranchingRobot(name: String, branches: Int, links: Int, height: Double, massScale: Double) -> SceneDescription {
        var d = SceneDescription(name: name)
        d.timing = SceneDescription.Timing(frameDuration: 1.0 / 60.0, substeps: substeps)
        d.bodies.append(.box(name: "torso", mass: 6.0 * massScale, halfExtents: SIMD3(0.22, 0.16, 0.08)))
        d.joints.append(.free("root", child: 0, pose: .translation(0, 0, height)))
        var ts = SceneDescription.Shape(body: 0, pose: .identity, geometry: .box(halfExtents: SIMD3(0.22, 0.16, 0.08)))
        ts.material.friction = 0.7
        ts.collisionGroup = -1
        d.shapes = [.ground(friction: 0.8), ts]
        for b in 0..<branches {
            let angle = (2.0 * Double.pi * Double(b)) / Double(branches)
            let mount = SIMD3(0.20 * cos(angle), 0.14 * sin(angle), -0.05)
            var parent = 0
            for l in 0..<links {
                let idx = d.bodies.count
                let m = max((0.75 - 0.05 * Double(l)) * massScale, 0.25)
                d.bodies.append(.box(name: "b\(b)_l\(l)", mass: m, halfExtents: SIMD3(0.035, 0.035, 0.09)))
                let axis: SIMD3<Double> = (l % 2 == 0) ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)
                let pPos = l == 0 ? mount : SIMD3<Double>(0, 0, -0.18)
                var dof = SceneDescription.Dof(axis: axis)
                dof.lower = -1.2
                dof.upper = 1.2
                dof.drive = SceneDescription.Drive(stiffness: 18.0, damping: 2.0, targetPosition: 0, maxForce: 35.0)
                var j = SceneDescription.Joint(
                    name: "j\(b)_\(l)", kind: .revolute, parent: parent, child: idx,
                    parentFrame: .translation(pPos.x, pPos.y, pPos.z),
                    childFrame: .translation(0, 0, 0.09), dofs: [dof])
                j.position = [0.10 * Double((b + l) % 3 - 1)]
                d.joints.append(j)
                var s = SceneDescription.Shape(body: idx, pose: .identity, geometry: .capsule(radius: 0.035, halfLength: 0.07))
                s.material.friction = 0.75
                s.collisionGroup = -1
                d.shapes.append(s)
                parent = idx
            }
        }
        d.solver.options = SteelOptions()
        return d
    }

    func makeArm(name: String, links: Int, massScale: Double) -> SceneDescription {
        var d = SceneDescription(name: name)
        d.timing = SceneDescription.Timing(frameDuration: 1.0 / 60.0, substeps: substeps)
        d.shapes = [.ground(friction: 0.7)]
        for i in 0..<links {
            d.bodies.append(.box(name: "l\(i)", mass: 1.0 * massScale, halfExtents: SIMD3(0.11, 0.03, 0.03)))
            var dof = SceneDescription.Dof(axis: SIMD3(0, 1, 0))
            dof.lower = -1.2
            dof.upper = 1.2
            dof.drive = SceneDescription.Drive(stiffness: 20.0, damping: 2.5, targetPosition: 0.15 * sin(Double(i + 1)), maxForce: 30.0)
            var j = SceneDescription.Joint(
                name: "j\(i)", kind: .revolute, parent: i == 0 ? nil : i - 1, child: i,
                parentFrame: i == 0 ? .translation(0, 0, 1.55) : .translation(0.12, 0, 0),
                childFrame: .translation(-0.12, 0, 0), dofs: [dof])
            j.position = [0.15 * sin(Double(i + 1))]
            d.joints.append(j)
            var s = SceneDescription.Shape(body: i, pose: .identity, geometry: .box(halfExtents: SIMD3(0.11, 0.03, 0.03)))
            s.material.friction = 0.6
            s.collisionGroup = -1
            d.shapes.append(s)
        }
        d.solver.options = SteelOptions()
        return d
    }

    let sharedHull = try ConvexHull(points: [
        F3(-0.09, -0.09, -0.09), F3(0.09, -0.09, -0.09), F3(0.09, 0.09, -0.09), F3(-0.09, 0.09, -0.09),
        F3(-0.06, -0.06, 0.09), F3(0.06, -0.06, 0.09), F3(0.06, 0.06, 0.09), F3(-0.06, 0.06, 0.09),
    ])
    func makeStack(name: String, boxes: Int, useHull: Bool) -> SceneDescription {
        var d = SceneDescription(name: name)
        d.timing = SceneDescription.Timing(frameDuration: 1.0 / 60.0, substeps: substeps)
        d.shapes = [.ground(friction: 0.7)]
        for i in 0..<boxes {
            d.bodies.append(.box(name: "b\(i)", mass: 1.0 + 0.1 * Double(i), halfExtents: SIMD3(0.09, 0.09, 0.09)))
            d.joints.append(.free("j\(i)", child: i, pose: .translation(0, 0, 0.11 + Double(i) * 0.19)))
            var s = SceneDescription.Shape(
                body: i, pose: .identity,
                geometry: useHull ? .convexHull(sharedHull) : .box(halfExtents: SIMD3(0.09, 0.09, 0.09)))
            s.material.friction = 0.7
            d.shapes.append(s)
        }
        d.solver.options = SteelOptions()
        return d
    }

    let nQuad = max(1, (totalWorlds * 35) / 100)
    let nPent = max(1, (totalWorlds * 25) / 100)
    let nArm6 = max(1, (totalWorlds * 20) / 100)
    let nHullStack = max(1, (totalWorlds * 15) / 100)
    let nTail = max(0, totalWorlds - (nQuad + nPent + nArm6 + nHullStack))

    let quadBase = makeBranchingRobot(name: "quad26", branches: 4, links: 5, height: 1.55, massScale: 1.0)
    let pentBase = makeBranchingRobot(name: "pent36", branches: 5, links: 6, height: 1.85, massScale: 1.0)
    let arm6Base = makeArm(name: "arm6", links: 6, massScale: 1.0)
    let stack3Base = makeStack(name: "hull_stack3", boxes: 3, useHull: true)

    func makeSpec(_ label: String, count: Int, amp: Float, builder: (Int) -> SceneDescription) throws -> HeteroTemplateSpec {
        var ws: [SceneDescription] = []
        var acts: [WorldActionSource] = []
        for i in 0..<count {
            let s = builder(i)
            ws.append(s)
            acts.append(amp > 0 ? try makeSinusoidalAction(for: s, amplitude: amp, freqHz: 1.5, phase: Double(i) * 0.3) : .none)
        }
        return HeteroTemplateSpec(label: label, scene: builder(0), count: count, worlds: ws, actions: acts)
    }

    var specs: [HeteroTemplateSpec] = [
        try makeSpec("quad26", count: nQuad, amp: 0.25) { i in
            makeBranchingRobot(name: "quad26_\(i)", branches: 4, links: 5, height: 1.55, massScale: 0.85 + 0.30 * Double(i % 7) / 6.0)
        },
        try makeSpec("pent36", count: nPent, amp: 0.25) { i in
            makeBranchingRobot(name: "pent36_\(i)", branches: 5, links: 6, height: 1.85, massScale: 0.85 + 0.30 * Double(i % 7) / 6.0)
        },
        try makeSpec("arm6", count: nArm6, amp: 0.35) { i in
            makeArm(name: "arm6_\(i)", links: 6, massScale: 0.80 + 0.40 * Double(i % 5) / 4.0)
        },
        try makeSpec("hull_stack3", count: nHullStack, amp: 0) { i in
            makeStack(name: "hull_stack3_\(i)", boxes: 3, useHull: true)
        },
    ]

    let tailFactories: [(String, SceneDescription, Float)] = [
        ("tail_arm2", makeArm(name: "tail_arm2", links: 2, massScale: 1.0), 0.3),
        ("tail_arm4", makeArm(name: "tail_arm4", links: 4, massScale: 1.0), 0.3),
        ("tail_arm5", makeArm(name: "tail_arm5", links: 5, massScale: 1.0), 0.3),
        ("tail_stack2", makeStack(name: "tail_stack2", boxes: 2, useHull: false), 0),
        ("tail_stack4", makeStack(name: "tail_stack4", boxes: 4, useHull: true), 0),
    ]
    var tailCounts = [Int](repeating: 0, count: tailFactories.count)
    for t in 0..<nTail { tailCounts[t % tailFactories.count] += 1 }
    for (idx, count) in tailCounts.enumerated() where count > 0 {
        let (label, tmpl, amp) = tailFactories[idx]
        specs.append(try makeSpec(label, count: count, amp: amp) { _ in tmpl })
    }
    _ = (quadBase, pentBase, arm6Base, stack3Base)
    return specs
}

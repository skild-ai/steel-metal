// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import Collision
import Scene
import Utils

/// Unified user-order CSR flat GPU state surface across all worlds of a `SteelBatchedResidentSolver`.
///
/// Matches Newton's `*_world_start` convention: world `w` owns
/// - coordinates `[worldCoordStart[w], worldCoordStart[w + 1])` in `coordinates`,
/// - DOFs `[worldDofStart[w], worldDofStart[w + 1])` in `velocities` and each of the 3 DOF control planes
///   (`[targetPos(totalDofs), targetVel(totalDofs), appliedTau(totalDofs)]`) in `controls`,
/// - bodies `[worldBodyStart[w], worldBodyStart[w + 1])` in `bodyPositions`, `bodyRotations`, `linkRotations`,
///   and the trailing world-frame wrench plane (`bodyWrenches(6 * totalBodies)`) in `controls`.
///
/// When the batch collapses to a single identity bucket (`isZeroCopyAlias == true`), every `MTLBuffer`
/// here directly aliases the bucket's resident buffer with zero GPU copy overhead.
public struct SteelBatchedState {
    public let coordinates: MTLBuffer
    public let velocities: MTLBuffer
    public let controls: MTLBuffer
    public let bodyPositions: MTLBuffer
    public let bodyRotations: MTLBuffer
    public let linkRotations: MTLBuffer
    public let worldCoordStart: [Int]
    public let worldDofStart: [Int]
    public let worldBodyStart: [Int]
    public let worldCount: Int
    public let totalCoords: Int
    public let totalDofs: Int
    public let totalBodies: Int
    public let isZeroCopyAlias: Bool
}

/// GPU-resident heterogeneous multi-world batch orchestrator.
///
/// Key Apple Silicon / Metal architectural properties:
/// - **One shared `MTLCommandQueue`** and **one `MTLCommandBuffer`** per multi-substep `run` / `encodeStep`.
/// - **One shared Metal 4 `MetalSparseContext` & 64 KB `MetalSparseHeapPool`** across ALL buckets
///   and BOTH solver arenas and collision producers (one `MTLEvent` sync per command buffer; cross-bucket
///   page recycling).
/// - **One `SharedCollisionAssetStore`** deduplicating convex hulls and `MeshSDF` distance grids / BVHs
///   once across all buckets.
/// - **Concurrent stage encoding (`MTLDispatchType.concurrent`)** for independent multi-bucket stages
///   (control scatter, reset scatter, motion publication, pose publication, state gather) while keeping
///   each bucket's intra-substep solver dependencies race-free on the same command buffer.
/// - **Dual zero-copy state surfaces**:
///   1. `buckets[k].state` — zero-copy rectangular views `[W_k, nq_k]`, `[W_k, nd_k]`, `[W_k, nb_k, 4]`
///      for pure buckets (zero gather/scatter overhead for per-embodiment RL policies).
///   2. `unifiedState` — flat user-order CSR buffers updated via fused `BatchBridge.metal` kernels on
///      the same `MTLCommandBuffer` (zero host sync).
public final class SteelBatchedResidentSolver {
    /// Zero-copy view of one execution bucket inside the heterogeneous batch.
    public final class BucketView {
        public let index: Int
        public let planBucket: SteelBatchPlan.Bucket
        public let compiled: CompiledScene
        public let residentSolver: SteelResidentSolver
        /// Original user world indices mapped to bucket-local worlds `0..<worldCount`.
        public var sourceWorlds: [Int] { planBucket.sourceWorlds }
        public var worldCount: Int { planBucket.worldCount }
        public var isPureHomogeneous: Bool { planBucket.isPureHomogeneous }
        /// Whether this bucket's solver arena uses compacted sparse rows (`STEEL_COMPACT_ROWS == 1`).
        public var usesCompactRows: Bool { residentSolver.solver.usesCompactRows }
        /// Whether this bucket uses the multi-topology sparse mass factorization dispatch (`STEEL_SPARSE_MULTI == 1`).
        public var hasMultiTopologySparseMass: Bool { residentSolver.solver.hasMultiTopologySparseMass }
        /// Direct zero-copy resident buffers of this bucket.
        public var state: SteelResidentState { residentSolver.state }

        fileprivate let worldMapBuffer: MTLBuffer
        fileprivate let bucketResetMask: MTLBuffer
        fileprivate let maxWidth: Int
        fileprivate let maxDofs: Int
        fileprivate let maxStateWidth: Int

        fileprivate init(
            index: Int,
            planBucket: SteelBatchPlan.Bucket,
            compiled: CompiledScene,
            residentSolver: SteelResidentSolver,
            worldMapBuffer: MTLBuffer,
            bucketResetMask: MTLBuffer,
            maxWidth: Int,
            maxDofs: Int,
            maxStateWidth: Int
        ) {
            self.index = index
            self.planBucket = planBucket
            self.compiled = compiled
            self.residentSolver = residentSolver
            self.worldMapBuffer = worldMapBuffer
            self.bucketResetMask = bucketResetMask
            self.maxWidth = maxWidth
            self.maxDofs = maxDofs
            self.maxStateWidth = maxStateWidth
        }
    }

    private struct BatchWorldMapGPU {
        var userWorld: UInt32
        var userCoordBase: UInt32
        var bucketCoordBase: UInt32
        var coordCount: UInt32
        var userDofBase: UInt32
        var bucketDofBase: UInt32
        var dofCount: UInt32
        var userBodyBase: UInt32
        var bucketBodyBase: UInt32
        var bodyCount: UInt32
        var pad0: UInt32 = 0
        var pad1: UInt32 = 0
    }

    private struct BatchBridgeParamsGPU {
        var bucketWorlds: UInt32
        var userTotalDofs: UInt32
        var bucketTotalDofs: UInt32
        var maxWidth: UInt32
        var consumeMask: UInt32
        var scatterWrenches: UInt32 = 0
        var pad1: UInt32 = 0
        var pad2: UInt32 = 0
    }

    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let compiled: CompiledBatchScene
    public let buckets: [BucketView]
    public let unifiedState: SteelBatchedState
    public let sharedAssets: SharedCollisionAssetStore?
    public let failurePolicy: SteelResidentFailurePolicy

    private let sparseContextStorage: AnyObject?
    private let bucketQueues: [MTLCommandQueue]
    private let scatterEvent: MTLEvent?
    private let bucketDoneEvents: [MTLEvent]
    private var eventGeneration: UInt64 = 0
    private var bucketCostEMA: [Double]
    private let scatterControlsPipeline: MTLComputePipelineState?
    private let scatterResetMaskPipeline: MTLComputePipelineState?
    private let gatherStatePipeline: MTLComputePipelineState?
    private let scatterStatePipeline: MTLComputePipelineState?
    private var readsBodyWrenches: Bool = false
    private var pendingExternalCommands: [MTLCommandBuffer] = []

    /// Total GPU seconds of the last completed `run(...)`.
    public private(set) var lastGPUTime: Double = 0
    /// Per-world failures from the last completed run, remapped to original user world indices.
    public private(set) var lastRunFailures: [SteelResidentWorldFailure] = []

    public var worldCount: Int { compiled.worldCount }
    public var bucketCount: Int { buckets.count }

    /// Live physical resident bytes mapped across the single shared Metal 4 sparse heap pool.
    public var sparseLiveResidentBytes: Int {
        guard #available(macOS 26.0, iOS 26.0, *),
              let ctx = sparseContextStorage as? MetalSparseContext
        else { return 0 }
        return ctx.liveResidentBytes
    }

    /// Number of active 64 KB-paged placement `MTLHeap`s alive in the single shared pool.
    public var sparseActiveHeapCount: Int {
        guard #available(macOS 26.0, iOS 26.0, *),
              let ctx = sparseContextStorage as? MetalSparseContext
        else { return 0 }
        return ctx.activeHeapCount
    }

    public init(
        compiled: CompiledBatchScene,
        device: MTLDevice? = nil,
        configuration: SteelSolverConfiguration? = nil,
        capacity: SteelCapacity? = nil,
        failurePolicy: SteelResidentFailurePolicy = .strict,
        maxPairsPerBody: Int = RigidContactBinding.defaultMaxPairsPerBody,
        maxContactPairsPerBody: Int = 12,
        broadPhase: RigidBroadPhase = .automatic,
        reuseStationaryContacts: Bool = false
    ) throws {
        guard let dev = device ?? MTLCreateSystemDefaultDevice() else {
            throw SteelMetalRunError.executionFailed(status: 0, message: "no Metal device")
        }
        guard let queue = dev.makeCommandQueue() else {
            throw SteelMetalRunError.executionFailed(status: 0, message: "could not create Metal command queue")
        }
        queue.label = "steel heterogeneous batch queue"
        self.device = dev
        self.queue = queue
        self.compiled = compiled
        self.failurePolicy = failurePolicy

        // 1. One shared Metal 4 placement sparse context for ALL buckets (solver + collision).
        var sharedSparse: AnyObject? = nil
        if #available(macOS 26.0, iOS 26.0, *),
           ProcessInfo.processInfo.environment["STEEL_SPARSE_ROWS"] != "0"
               || ProcessInfo.processInfo.environment["STEEL_SPARSE_CONTACTS"] != "0",
           MetalSparseContext.isSupported(on: dev),
           let ctx = try? MetalSparseContext(device: dev, pageSize: .size64, pagesPerHeap: 16)
        {
            ctx.attach(to: queue)
            sharedSparse = ctx
        }
        self.sparseContextStorage = sharedSparse

        // 2. One SharedCollisionAssetStore deduplicating convex hulls & MeshSDFs across ALL buckets.
        let anyProducer = compiled.buckets.contains { $0.compiled.contacts != nil }
        let assetStore: SharedCollisionAssetStore? = anyProducer ? SharedCollisionAssetStore(device: dev) : nil
        var sceneTags = [Int?](repeating: nil, count: compiled.buckets.count)
        if let assetStore {
            for (idx, bucket) in compiled.buckets.enumerated() {
                if let binding = bucket.compiled.contacts {
                    sceneTags[idx] = try assetStore.register(scene: binding.scene)
                }
            }
            try assetStore.finalize()
        }
        self.sharedAssets = assetStore

        // 3. Compile BatchBridge kernels once when unified state needs GPU gather/scatter.
        let aliasDirect = compiled.isSingleIdentityBucket
        if !aliasDirect {
            let src = try SteelShaderResources.source("Serial/BatchBridge")
            let lib = try SteelShaderResources.library(device: dev, source: src, options: nil)
            func makePipe(_ name: String) throws -> MTLComputePipelineState {
                guard let fn = lib.makeFunction(name: name) else {
                    throw SteelConfigurationError.unsupported("missing batch bridge kernel \(name)")
                }
                return try dev.makeLabeledPipeline(fn)
            }
            scatterControlsPipeline = try makePipe("batch_scatter_controls")
            scatterResetMaskPipeline = try makePipe("batch_scatter_reset_mask")
            gatherStatePipeline = try makePipe("batch_gather_state")
            scatterStatePipeline = try makePipe("batch_scatter_state")
        } else {
            scatterControlsPipeline = nil
            scatterResetMaskPipeline = nil
            gatherStatePipeline = nil
            scatterStatePipeline = nil
        }

        // 4. Allocate worker command queue pool & sync events for multi-queue parallel bucket execution.
        let bucketCount = compiled.buckets.count
        let queuePoolSize = max(1, min(bucketCount, 8))
        var qPool: [MTLCommandQueue] = [queue]
        qPool.reserveCapacity(queuePoolSize)
        for qIdx in 1..<queuePoolSize {
            if let workerQueue = dev.makeCommandQueue() {
                workerQueue.label = "steel heterogeneous batch worker \(qIdx)"
                if #available(macOS 26.0, iOS 26.0, *), let ctx = sharedSparse as? MetalSparseContext {
                    ctx.attach(to: workerQueue)
                }
                qPool.append(workerQueue)
            }
        }
        self.bucketQueues = qPool
        if bucketCount > 1 {
            let sEvent = dev.makeEvent()
            sEvent?.label = "steel batch scatter event"
            self.scatterEvent = sEvent
            var doneEvs: [MTLEvent] = []
            doneEvs.reserveCapacity(bucketCount)
            for idx in 0..<bucketCount {
                guard let ev = dev.makeEvent() else {
                    throw SteelMetalRunError.executionFailed(status: 0, message: "could not create bucket sync event")
                }
                ev.label = "steel batch bucket \(idx) done"
                doneEvs.append(ev)
            }
            self.bucketDoneEvents = doneEvs
        } else {
            self.scatterEvent = nil
            self.bucketDoneEvents = []
        }

        // 5. Construct each bucket's producer + resident solver (in parallel across CPU cores when > 1 bucket),
        //    sharing sparse context & immutable collision assets.
        func makeSharedBuffer(_ bytes: Int, label: String) throws -> MTLBuffer {
            let len = max(bytes, 16)
            BufferLedger.record("batch \(label)", bytes: len)
            guard let buf = dev.makeBuffer(length: len, options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: label, bytes: len)
            }
            buf.label = "Steel batch \(label)"
            memset(buf.contents(), 0, len)
            return buf
        }

        func buildBucket(_ idx: Int) throws -> BucketView {
            let cb = compiled.buckets[idx]
            let scene = cb.compiled
            let workerQueue = qPool[idx % qPool.count]
            let resolvedCapacity = capacity ?? scene.capacity
            let hasActiveContacts = (scene.contacts?.scene.colliders.isEmpty == false)
                && resolvedCapacity.maxContactPairsPerWorld > 0
            let producer: RigidContactGPUProducer?
            if hasActiveContacts, let binding = scene.contacts {
                let assetsBinding = assetStore.flatMap { store in
                    sceneTags[idx].map { RigidContactGPUProducer.SharedAssetsBinding(store: store, sceneTag: $0) }
                }
                producer = try binding.makeGPUProducer(
                    maxPairsPerBody: maxPairsPerBody,
                    maxContactPairsPerBody: maxContactPairsPerBody,
                    device: dev,
                    broadPhase: broadPhase,
                    reuseStationaryContacts: reuseStationaryContacts,
                    sharedQueue: workerQueue,
                    sharedSparseContext: sharedSparse,
                    sharedAssets: assetsBinding)
            } else {
                producer = nil
            }
            let resident = try SteelResidentSolver(
                model: scene.model,
                initialState: scene.initialState,
                producer: producer,
                bodyTargets: hasActiveContacts ? scene.contacts?.bodyTargets : nil,
                worldOrigins: hasActiveContacts ? scene.contacts?.worldOrigins : nil,
                options: scene.options,
                capacity: resolvedCapacity,
                device: dev,
                configuration: configuration ?? scene.configuration,
                failurePolicy: failurePolicy,
                sharedQueue: workerQueue,
                sharedSparseContext: sharedSparse)
            try resident.setLinkFrames(scene.principalRotation)

            // Build per-bucket world map for GPU gather/scatter.
            let m = scene.model
            var maps: [BatchWorldMapGPU] = []
            maps.reserveCapacity(cb.worldCount)
            var maxDofs = 0, maxStateW = 0, maxAll = 0
            for (lw, uw) in cb.sourceWorlds.enumerated() {
                let bq0 = Int(m.worldCoordStart[lw]), bq1 = Int(m.worldCoordStart[lw + 1])
                let bd0 = Int(m.worldDofStart[lw]), bd1 = Int(m.worldDofStart[lw + 1])
                let bb0 = Int(m.worldBodyStart[lw]), bb1 = Int(m.worldBodyStart[lw + 1])
                let nc = bq1 - bq0, nd = bd1 - bd0, nb = bb1 - bb0
                maxDofs = max(maxDofs, nd)
                maxStateW = max(maxStateW, max(nc, nd))
                maxAll = max(maxAll, max(nc, nd, nb))
                maps.append(BatchWorldMapGPU(
                    userWorld: UInt32(uw),
                    userCoordBase: UInt32(compiled.worldCoordStart[uw]),
                    bucketCoordBase: UInt32(bq0),
                    coordCount: UInt32(nc),
                    userDofBase: UInt32(compiled.worldDofStart[uw]),
                    bucketDofBase: UInt32(bd0),
                    dofCount: UInt32(nd),
                    userBodyBase: UInt32(compiled.worldBodyStart[uw]),
                    bucketBodyBase: UInt32(bb0),
                    bodyCount: UInt32(nb)))
            }
            let mapBuf = try makeSharedBuffer(maps.count * MemoryLayout<BatchWorldMapGPU>.stride, label: "bucket \(idx) map")
            maps.withUnsafeBytes { raw in
                if let base = raw.baseAddress, !raw.isEmpty {
                    mapBuf.contents().copyMemory(from: base, byteCount: raw.count)
                }
            }
            let resetBuf = try makeSharedBuffer(cb.worldCount * 4, label: "bucket \(idx) resetMask")
            return BucketView(
                index: idx,
                planBucket: cb.planBucket,
                compiled: scene,
                residentSolver: resident,
                worldMapBuffer: mapBuf,
                bucketResetMask: resetBuf,
                maxWidth: max(maxAll, 1),
                maxDofs: max(maxDofs, 1),
                maxStateWidth: max(maxStateW, 1))
        }

        var builtBuckets: [BucketView] = []
        builtBuckets.reserveCapacity(bucketCount)
        if bucketCount <= 1 {
            for idx in 0..<bucketCount {
                builtBuckets.append(try buildBucket(idx))
            }
        } else {
            let results = UnsafeMutablePointer<Result<BucketView, Error>?>.allocate(capacity: bucketCount)
            results.initialize(repeating: nil, count: bucketCount)
            defer {
                results.deinitialize(count: bucketCount)
                results.deallocate()
            }
            DispatchQueue.concurrentPerform(iterations: bucketCount) { idx in
                do {
                    results[idx] = .success(try buildBucket(idx))
                } catch {
                    results[idx] = .failure(error)
                }
            }
            for idx in 0..<bucketCount {
                builtBuckets.append(try results[idx]!.get())
            }
        }
        self.buckets = builtBuckets
        // Seed adaptive LPT cost estimates by approximate bucket computational work (DOFs + shapes).
        self.bucketCostEMA = builtBuckets.map { b in
            let m = b.compiled.model
            let shapeWeight = Double(b.compiled.contacts?.scene.colliders.count ?? 0) * 0.25
            let cableBoost = b.planBucket.hasCables ? 3.0 : 1.0
            return max(1.0, (Double(m.dofCount) + Double(m.bodyCount) + shapeWeight) * cableBoost)
        }

        // 5. Build unified user-order CSR buffers (zero-copy alias when single identity bucket!).
        if aliasDirect, let b0 = builtBuckets.first {
            let s = b0.state
            self.unifiedState = SteelBatchedState(
                coordinates: s.coordinates,
                velocities: s.velocities,
                controls: s.controls,
                bodyPositions: s.bodyPositions,
                bodyRotations: s.bodyRotations,
                linkRotations: s.linkRotations,
                worldCoordStart: compiled.worldCoordStart,
                worldDofStart: compiled.worldDofStart,
                worldBodyStart: compiled.worldBodyStart,
                worldCount: compiled.worldCount,
                totalCoords: compiled.totalCoords,
                totalDofs: compiled.totalDofs,
                totalBodies: compiled.totalBodies,
                isZeroCopyAlias: true)
        } else {
            let uQ = try makeSharedBuffer(compiled.totalCoords * 4, label: "unified coordinates")
            let uQd = try makeSharedBuffer(compiled.totalDofs * 4, label: "unified velocities")
            let uCtrl = try makeSharedBuffer(
                (3 * compiled.totalDofs + 6 * compiled.totalBodies) * 4, label: "unified controls")
            let uPos = try makeSharedBuffer(compiled.totalBodies * 16, label: "unified bodyPositions")
            let uRot = try makeSharedBuffer(compiled.totalBodies * 16, label: "unified bodyRotations")
            let uLink = try makeSharedBuffer(compiled.totalBodies * 16, label: "unified linkRotations")
            self.unifiedState = SteelBatchedState(
                coordinates: uQ,
                velocities: uQd,
                controls: uCtrl,
                bodyPositions: uPos,
                bodyRotations: uRot,
                linkRotations: uLink,
                worldCoordStart: compiled.worldCoordStart,
                worldDofStart: compiled.worldDofStart,
                worldBodyStart: compiled.worldBodyStart,
                worldCount: compiled.worldCount,
                totalCoords: compiled.totalCoords,
                totalDofs: compiled.totalDofs,
                totalBodies: compiled.totalBodies,
                isZeroCopyAlias: false)
            // Populate initial unified state + controls on host immediately so host reads see initial poses.
            copyAllBucketsToUnifiedHost()
            copyInitialControlsToUnifiedHost()
        }
    }

    // MARK: - Stepping

    /// Enable world-frame body wrench inputs across all buckets and unified control scatter.
    public func enableBodyWrenches() {
        readsBodyWrenches = true
        for bucket in buckets {
            _ = bucket.residentSolver.bodyWrenchControl()
        }
    }

    /// Contact detection cadence applied across all buckets with an external collision producer.
    public var contactCadence: SteelContactCadence {
        get { buckets.first?.residentSolver.contactCadence ?? .perRun() }
        set {
            for bucket in buckets {
                bucket.residentSolver.contactCadence = newValue
            }
        }
    }

    /// Advance every world across all buckets by `steps` substeps of `dt` in ONE `MTLCommandBuffer`
    /// (replaying only buckets that triggered Metal 4 sparse capacity growth).
    ///
    /// - Parameters:
    ///   - syncUnifiedInputs: When true (default) and not aliased, scatters `unifiedState.controls`
    ///     into per-bucket control buffers on the GPU before stepping. Pass `false` when driving
    ///     per-bucket `buckets[k].state.controls` directly for zero bridge overhead.
    ///   - syncUnifiedOutputs: When true (default) and not aliased, gathers per-bucket state into
    ///     `unifiedState` on the GPU at the end of the same `MTLCommandBuffer`.
    ///   - concurrentStages: When true (default), encodes independent per-bucket stages (control scatter,
    ///     reset scatter, motion publication, pose publication, state gather) using
    ///     `MTLDispatchType.concurrent` encoders to saturate Apple Silicon shader cores.
    public func run(
        steps: Int,
        dt: Float,
        resetMask: MTLBuffer? = nil,
        syncUnifiedInputs: Bool = true,
        syncUnifiedOutputs: Bool = true,
        concurrentStages: Bool = true
    ) throws {
        try steelValidateTimeStep(dt)
        guard steps >= 0 else { throw SteelInputError.stepCount(steps) }
        guard steps > 0 else { return }
        try synchronize()
        if let resetMask {
            guard resetMask.device.registryID == device.registryID,
                  resetMask.length >= worldCount * 4
            else {
                throw SteelMetalRunError.invalidContactBuffers("batched resetMask device or capacity mismatch")
            }
        }

        // Single-bucket identity fast path delegates directly to `SteelResidentSolver.run`.
        if unifiedState.isZeroCopyAlias, let only = buckets.first {
            try only.residentSolver.run(steps: steps, dt: dt, resetMask: resetMask)
            lastGPUTime = only.residentSolver.lastGPUTime
            lastRunFailures = only.residentSolver.lastRunFailures
            return
        }

        try checkStrictFailedWorldsBeforeRun()
        var snapshots = try buckets.map {
            try $0.residentSolver.bucketPrepareRun(steps: steps, dt: dt, resetMask: resetMask)
        }

        var totalGPUSeconds = 0.0
        var activeIndices = Array(buckets.indices)
        var attempt = 0

        let allowParallelQueues =
            ProcessInfo.processInfo.environment["STEEL_BATCH_SERIAL_QUEUES"] != "1"
            && bucketQueues.count > 1
            && scatterEvent != nil
            && bucketDoneEvents.count == buckets.count

        while !activeIndices.isEmpty {
            defer { attempt += 1 }
            let scatterResetNow = resetMask != nil && attempt == 0
            let useParallelQueues = allowParallelQueues && activeIndices.count > 1

            if useParallelQueues, let scatterEv = scatterEvent {
                eventGeneration += 1
                let gen = eventGeneration

                // A. Scatter unified controls + resetMask once on primary queue, signaling scatterEv.
                let needScatter = syncUnifiedInputs || scatterResetNow
                var scatterCmd: MTLCommandBuffer? = nil
                if needScatter {
                    guard let sCmd = queue.makeCommandBuffer() else {
                        throw SteelMetalRunError.commandBufferUnavailable
                    }
                    if SteelGPUDebugLabels.enabled { sCmd.label = "steel batch scatter" }
                    let bridgeEnc = try makeEncoder(sCmd, concurrent: concurrentStages, label: "batch scatter inputs")
                    if syncUnifiedInputs {
                        for b in activeIndices {
                            encodeScatterControls(bucket: buckets[b], into: bridgeEnc)
                        }
                    }
                    if scatterResetNow, let resetMask {
                        for b in activeIndices {
                            encodeScatterResetMask(
                                bucket: buckets[b], userResetMask: resetMask, consume: true, into: bridgeEnc)
                        }
                    }
                    bridgeEnc.endEncoding()
                    sCmd.encodeSignalEvent(scatterEv, value: gen)
                    sCmd.commit()
                    scatterCmd = sCmd
                }

                // B. Flush Metal 4 sparse mappings ONCE so every parallel bucket command buffer waits on one signal.
                var sparseWaitVal: UInt64? = nil
                if #available(macOS 26.0, iOS 26.0, *),
                   let ctx = sparseContextStorage as? MetalSparseContext
                {
                    sparseWaitVal = ctx.flushPendingMappings()
                }

                // C. Longest-Processing-Time-First (LPT) list scheduling onto the worker queue pool:
                //    heaviest buckets launch immediately on dedicated queues while smaller buckets
                //    overlap concurrently across Apple Silicon compute cores.
                let orderedActive = activeIndices.sorted { bucketCostEMA[$0] > bucketCostEMA[$1] }
                var queueLoad = [Double](repeating: 0, count: bucketQueues.count)
                var bucketCmds: [(bucket: Int, cmd: MTLCommandBuffer)] = []
                bucketCmds.reserveCapacity(orderedActive.count)

                do {
                    for b in orderedActive {
                        let qIdx = queueLoad.indices.min(by: { queueLoad[$0] < queueLoad[$1] }) ?? 0
                        queueLoad[qIdx] += bucketCostEMA[b]
                        guard let cmd = bucketQueues[qIdx].makeCommandBuffer() else {
                            throw SteelMetalRunError.commandBufferUnavailable
                        }
                        if SteelGPUDebugLabels.enabled {
                            cmd.label = "steel batch bucket \(b) (\(steps) substeps)"
                        }
                        if needScatter {
                            cmd.encodeWaitForEvent(scatterEv, value: gen)
                        }
                        if #available(macOS 26.0, iOS 26.0, *),
                           let sv = sparseWaitVal,
                           let ctx = sparseContextStorage as? MetalSparseContext
                        {
                            cmd.encodeWaitForEvent(ctx.sparseEvent, value: sv)
                        } else {
                            buckets[b].residentSolver.solver.syncSparseMappings(to: cmd)
                            buckets[b].residentSolver.bucketProducer?.syncRigidSparseMappings(to: cmd)
                        }

                        var reservedThis = false
                        do {
                            try buckets[b].residentSolver.bucketBeginAttempt(
                                snapshot: snapshots[b], dt: dt, into: cmd)
                            reservedThis = true

                            guard let blit = cmd.makeBlitCommandEncoder() else {
                                throw SteelMetalRunError.commandEncoderUnavailable
                            }
                            buckets[b].residentSolver.bucketEncodeClearDiagnostics(into: blit)
                            blit.endEncoding()

                            for step in snapshots[b].nextStep..<steps {
                                if resetMask != nil, step == 0 {
                                    guard let rEnc = cmd.makeComputeCommandEncoder() else {
                                        throw SteelMetalRunError.commandEncoderUnavailable
                                    }
                                    buckets[b].residentSolver.bucketEncodeResetClear(
                                        buckets[b].bucketResetMask, into: rEnc)
                                    rEnc.endEncoding()
                                }
                                let interval = snapshots[b].contactInterval
                                let collides = buckets[b].residentSolver.bucketHasProducer && (step % interval == 0)
                                var batch: RigidContactMetalBatch? = nil
                                if collides {
                                    guard let pubEnc = cmd.makeComputeCommandEncoder() else {
                                        throw SteelMetalRunError.commandEncoderUnavailable
                                    }
                                    buckets[b].residentSolver.bucketEncodeMotionPublication(into: pubEnc)
                                    pubEnc.endEncoding()
                                    batch = try buckets[b].residentSolver.bucketEncodeCollision(into: cmd)
                                }
                                guard let enc = cmd.makeComputeCommandEncoder() else {
                                    throw SteelMetalRunError.commandEncoderUnavailable
                                }
                                if SteelGPUDebugLabels.enabled { enc.label = "bucket \(b) substep \(step + 1)" }
                                buckets[b].residentSolver.bucketUseSparseResources(on: enc)
                                do {
                                    try buckets[b].residentSolver.bucketEncodeSolveSubstep(
                                        into: enc,
                                        batch: batch,
                                        dt: dt,
                                        step: step,
                                        totalSteps: steps,
                                        hasResetMask: resetMask != nil && step == 0,
                                        collides: collides,
                                        snapshot: &snapshots[b])
                                    enc.endEncoding()
                                } catch {
                                    enc.endEncoding()
                                    throw error
                                }
                            }

                            guard let poseEnc = cmd.makeComputeCommandEncoder() else {
                                throw SteelMetalRunError.commandEncoderUnavailable
                            }
                            buckets[b].residentSolver.bucketEncodePublishPoses(into: poseEnc)
                            poseEnc.endEncoding()

                            if syncUnifiedOutputs {
                                cmd.encodeSignalEvent(bucketDoneEvents[b], value: gen)
                            }
                            cmd.commit()
                            bucketCmds.append((b, cmd))
                        } catch {
                            if reservedThis {
                                buckets[b].residentSolver.bucketCancelAttempt(snapshot: snapshots[b], command: cmd)
                            }
                            throw error
                        }
                    }
                } catch {
                    for (_, committed) in bucketCmds { committed.waitUntilCompleted() }
                    scatterCmd?.waitUntilCompleted()
                    throw error
                }

                // D. Gather unified outputs concurrently once all parallel bucket events complete.
                var gatherCmd: MTLCommandBuffer? = nil
                if syncUnifiedOutputs {
                    guard let gCmd = queue.makeCommandBuffer() else {
                        for (_, committed) in bucketCmds { committed.waitUntilCompleted() }
                        throw SteelMetalRunError.commandBufferUnavailable
                    }
                    if SteelGPUDebugLabels.enabled { gCmd.label = "steel batch gather" }
                    for b in orderedActive {
                        gCmd.encodeWaitForEvent(bucketDoneEvents[b], value: gen)
                    }
                    let gatherEnc = try makeEncoder(gCmd, concurrent: concurrentStages, label: "batch gather outputs")
                    for b in orderedActive {
                        encodeGatherState(bucket: buckets[b], into: gatherEnc)
                    }
                    gatherEnc.endEncoding()
                    gCmd.commit()
                    gatherCmd = gCmd
                }

                // Wait for completion and measure true overlapping GPU wall-span.
                if let gatherCmd { gatherCmd.waitUntilCompleted() }
                for (_, cmd) in bucketCmds { cmd.waitUntilCompleted() }
                scatterCmd?.waitUntilCompleted()

                if let sCmd = scatterCmd, (sCmd.status != .completed || sCmd.error != nil) {
                    throw SteelMetalRunError.executionFailed(
                        status: Int(sCmd.status.rawValue),
                        message: sCmd.error?.localizedDescription ?? "batched scatter failed")
                }
                if let gCmd = gatherCmd, (gCmd.status != .completed || gCmd.error != nil) {
                    throw SteelMetalRunError.executionFailed(
                        status: Int(gCmd.status.rawValue),
                        message: gCmd.error?.localizedDescription ?? "batched gather failed")
                }

                var minGPUStart = Double.greatestFiniteMagnitude
                var maxGPUEnd = 0.0
                if let sCmd = scatterCmd, sCmd.gpuStartTime > 0, sCmd.gpuEndTime >= sCmd.gpuStartTime {
                    minGPUStart = min(minGPUStart, sCmd.gpuStartTime)
                    maxGPUEnd = max(maxGPUEnd, sCmd.gpuEndTime)
                }
                for (b, cmd) in bucketCmds {
                    if cmd.status != .completed || cmd.error != nil {
                        throw SteelMetalRunError.executionFailed(
                            status: Int(cmd.status.rawValue),
                            message: cmd.error?.localizedDescription ?? "batched bucket \(b) failed")
                    }
                    if cmd.gpuStartTime > 0 && cmd.gpuEndTime >= cmd.gpuStartTime {
                        minGPUStart = min(minGPUStart, cmd.gpuStartTime)
                        maxGPUEnd = max(maxGPUEnd, cmd.gpuEndTime)
                        let durMs = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
                        if durMs > 0 {
                            // Smooth EMA for future LPT scheduling (scale ms cleanly once calibrated).
                            bucketCostEMA[b] = attempt == 0 && bucketCostEMA[b] > 10.0 && stepCount <= UInt64(steps)
                                ? durMs
                                : 0.7 * bucketCostEMA[b] + 0.3 * durMs
                        }
                    }
                }
                if let gCmd = gatherCmd, gCmd.gpuStartTime > 0, gCmd.gpuEndTime >= gCmd.gpuStartTime {
                    minGPUStart = min(minGPUStart, gCmd.gpuStartTime)
                    maxGPUEnd = max(maxGPUEnd, gCmd.gpuEndTime)
                }
                if maxGPUEnd > minGPUStart {
                    totalGPUSeconds += (maxGPUEnd - minGPUStart)
                }

                // Check Metal 4 sparse growth across active buckets; replay ONLY buckets that aborted!
                var nextActive: [Int] = []
                for b in activeIndices {
                    let grew = try buckets[b].residentSolver.bucketCheckSparseGrowAfterCommand(
                        snapshot: &snapshots[b], totalSteps: steps)
                    if grew && snapshots[b].nextStep < steps {
                        nextActive.append(b)
                    }
                }
                activeIndices = nextActive
                continue
            }

            guard let command = queue.makeCommandBuffer() else {
                throw SteelMetalRunError.commandBufferUnavailable
            }
            if SteelGPUDebugLabels.enabled {
                command.label = "steel batched run: \(buckets.count) buckets, \(steps) substeps"
            }

            // ONE sparse synchronization event for ALL buckets + collision producers!
            if #available(macOS 26.0, iOS 26.0, *),
               let ctx = sparseContextStorage as? MetalSparseContext
            {
                ctx.syncBeforeSubmit(to: command)
            } else {
                for b in activeIndices {
                    buckets[b].residentSolver.solver.syncSparseMappings(to: command)
                    buckets[b].residentSolver.bucketProducer?.syncRigidSparseMappings(to: command)
                }
            }

            var reserved: [Int] = []
            do {
                for b in activeIndices {
                    try buckets[b].residentSolver.bucketBeginAttempt(
                        snapshot: snapshots[b], dt: dt, into: command)
                    reserved.append(b)
                }

                // 1. Clear diagnostics for all active buckets in ONE blit encoder.
                guard let blit = command.makeBlitCommandEncoder() else {
                    throw SteelMetalRunError.commandEncoderUnavailable
                }
                for b in activeIndices {
                    buckets[b].residentSolver.bucketEncodeClearDiagnostics(into: blit)
                }
                blit.endEncoding()

                // 2. Scatter unified controls + resetMask once per run concurrently across active buckets.
                //    Only scatter & consume `userResetMask` on attempt 0 so a sparse grow-and-replay from
                //    step 0 still finds the original per-bucket mask intact in `bucket.bucketResetMask`.
                if syncUnifiedInputs || scatterResetNow {
                    let bridgeEnc = try makeEncoder(command, concurrent: concurrentStages, label: "batch scatter inputs")
                    if syncUnifiedInputs {
                        for b in activeIndices {
                            encodeScatterControls(bucket: buckets[b], into: bridgeEnc)
                        }
                    }
                    if scatterResetNow, let resetMask {
                        for b in activeIndices {
                            encodeScatterResetMask(
                                bucket: buckets[b], userResetMask: resetMask, consume: true, into: bridgeEnc)
                        }
                    }
                    bridgeEnc.endEncoding()
                }

                // 3. Step loop across active buckets (each bucket only runs from its `nextStep..<steps`).
                let minStart = activeIndices.map { snapshots[$0].nextStep }.min() ?? steps
                for step in minStart..<steps {
                    let stepBuckets = activeIndices.filter { step >= snapshots[$0].nextStep }
                    if stepBuckets.isEmpty { continue }

                    // 3a. Apply bucket reset masks on step == 0 (if provided).
                    //     Keep `bucketResetMask` intact across potential sparse replay of step 0;
                    //     it is overwritten on the next run with a reset mask.
                    if resetMask != nil, step == 0 {
                        let resetEnc = try makeEncoder(command, concurrent: concurrentStages, label: "batch reset worlds")
                        for b in stepBuckets {
                            buckets[b].residentSolver.bucketEncodeResetClear(
                                buckets[b].bucketResetMask, into: resetEnc)
                        }
                        resetEnc.endEncoding()
                    }

                    // 3b. Concurrent motion publication for all buckets that collide on this substep.
                    var collidesFlag = [Bool](repeating: false, count: buckets.count)
                    var collidingBuckets: [Int] = []
                    for b in stepBuckets {
                        let interval = snapshots[b].contactInterval
                        let collides = buckets[b].residentSolver.bucketHasProducer && (step % interval == 0)
                        collidesFlag[b] = collides
                        if collides { collidingBuckets.append(b) }
                    }
                    if !collidingBuckets.isEmpty {
                        let pubEnc = try makeEncoder(command, concurrent: concurrentStages, label: "batch motion publish")
                        for b in collidingBuckets {
                            buckets[b].residentSolver.bucketEncodeMotionPublication(into: pubEnc)
                        }
                        pubEnc.endEncoding()
                    }

                    // 3c. Collision producers encode onto the SAME command buffer.
                    var batches = [RigidContactMetalBatch?](repeating: nil, count: buckets.count)
                    for b in collidingBuckets {
                        batches[b] = try buckets[b].residentSolver.bucketEncodeCollision(into: command)
                    }

                    // 3d. Contact preparation + dynamics + rows + solve + integrate per bucket
                    //     (each bucket gets its own serial compute encoder on the shared command buffer).
                    for b in stepBuckets {
                        guard let enc = command.makeComputeCommandEncoder() else {
                            throw SteelMetalRunError.commandEncoderUnavailable
                        }
                        if SteelGPUDebugLabels.enabled { enc.label = "bucket \(b) substep \(step + 1)" }
                        buckets[b].residentSolver.bucketUseSparseResources(on: enc)
                        do {
                            try buckets[b].residentSolver.bucketEncodeSolveSubstep(
                                into: enc,
                                batch: batches[b],
                                dt: dt,
                                step: step,
                                totalSteps: steps,
                                hasResetMask: resetMask != nil && step == 0,
                                collides: collidesFlag[b],
                                snapshot: &snapshots[b])
                            enc.endEncoding()
                        } catch {
                            enc.endEncoding()
                            throw error
                        }
                    }
                }

                // 4. Concurrent final pose publication across active buckets.
                let poseEnc = try makeEncoder(command, concurrent: concurrentStages, label: "batch publish poses")
                for b in activeIndices {
                    buckets[b].residentSolver.bucketEncodePublishPoses(into: poseEnc)
                }
                if syncUnifiedOutputs {
                    if concurrentStages { poseEnc.memoryBarrier(scope: .buffers) }
                    for b in activeIndices {
                        encodeGatherState(bucket: buckets[b], into: poseEnc)
                    }
                }
                poseEnc.endEncoding()
            } catch {
                for b in reserved {
                    buckets[b].residentSolver.bucketCancelAttempt(snapshot: snapshots[b], command: command)
                }
                throw error
            }

            command.commit()
            command.waitUntilCompleted()
            if command.status != .completed || command.error != nil {
                throw SteelMetalRunError.executionFailed(
                    status: Int(command.status.rawValue),
                    message: command.error?.localizedDescription ?? "batched command failed")
            }
            totalGPUSeconds += max(command.gpuEndTime - command.gpuStartTime, 0)

            // 5. Check Metal 4 sparse growth across active buckets; replay ONLY buckets that aborted!
            var nextActive: [Int] = []
            for b in activeIndices {
                let grew = try buckets[b].residentSolver.bucketCheckSparseGrowAfterCommand(
                    snapshot: &snapshots[b], totalSteps: steps)
                if grew && snapshots[b].nextStep < steps {
                    nextActive.append(b)
                }
            }
            activeIndices = nextActive
        }

        // 6. Finalize diagnostics and remap per-bucket failures back to user world indices.
        try finalizeRunDiagnostics(gpuSeconds: totalGPUSeconds)
    }

    private func checkStrictFailedWorldsBeforeRun() throws {
        guard failurePolicy == .strict else { return }
        var failedUsers: [Int] = []
        for bucket in buckets {
            for lw in bucket.residentSolver.failedWorlds {
                failedUsers.append(bucket.sourceWorlds[lw])
            }
        }
        if !failedUsers.isEmpty {
            failedUsers.sort()
            throw SteelResidentError.failedWorlds(failedUsers)
        }
    }

    private func finalizeRunDiagnostics(gpuSeconds: Double) throws {
        lastGPUTime = gpuSeconds
        var remappedFailures: [SteelResidentWorldFailure] = []
        var rowCapacityExceeded = false
        var contactsIncomplete = false
        var nonFinite = false
        var remappedFailedWorlds: [Int] = []
        var firstFatalError: Error? = nil
        var unifiedRowUsage = [SteelRowCapacityUsage](
            repeating: SteelRowCapacityUsage(capacity: 0, demanded: 0, emitted: 0),
            count: worldCount)
        for bucket in buckets {
            let cap = bucket.residentSolver.maxRowsPerWorld
            for uw in bucket.sourceWorlds {
                unifiedRowUsage[uw] = SteelRowCapacityUsage(capacity: cap, demanded: 0, emitted: 0)
            }
        }

        for bucket in buckets {
            do {
                try bucket.residentSolver.bucketFinishRun(gpuSeconds: gpuSeconds)
            } catch let err as SteelMetalRunError {
                switch err {
                case .rowCapacityExceeded(let usage):
                    rowCapacityExceeded = true
                    for (lw, uw) in bucket.sourceWorlds.enumerated() where lw < usage.count {
                        unifiedRowUsage[uw] = usage[lw]
                    }
                case .nonFiniteState:
                    nonFinite = true
                case .torsionCapacityExceeded(let lw):
                    if firstFatalError == nil {
                        let uw = lw < bucket.sourceWorlds.count ? bucket.sourceWorlds[lw] : lw
                        firstFatalError = SteelMetalRunError.torsionCapacityExceeded(world: uw)
                    }
                default:
                    if firstFatalError == nil { firstFatalError = err }
                }
            } catch let err as SteelResidentError {
                switch err {
                case .contactsIncomplete:
                    contactsIncomplete = true
                case .failedWorlds(let localWorlds):
                    for lw in localWorlds {
                        remappedFailedWorlds.append(bucket.sourceWorlds[lw])
                    }
                default:
                    if firstFatalError == nil { firstFatalError = err }
                }
            } catch {
                if firstFatalError == nil { firstFatalError = error }
            }

            for f in bucket.residentSolver.lastRunFailures {
                let uw = bucket.sourceWorlds[f.world]
                remappedFailures.append(SteelResidentWorldFailure(
                    world: uw,
                    rowsDemanded: f.rowsDemanded,
                    rowsEmitted: f.rowsEmitted,
                    nonFinite: f.nonFinite,
                    contactPairsDemanded: f.contactPairsDemanded,
                    contactPairCapacityExceeded: f.contactPairCapacityExceeded,
                    producerFailure: f.producerFailure))
                if !unifiedState.isZeroCopyAlias && failurePolicy == .autoReset {
                    copyWorldToUnifiedHost(userWorld: uw)
                }
            }
        }

        remappedFailures.sort { $0.world < $1.world }
        lastRunFailures = remappedFailures

        if let firstFatalError { throw firstFatalError }
        if rowCapacityExceeded {
            throw SteelMetalRunError.rowCapacityExceeded(unifiedRowUsage)
        }
        if contactsIncomplete {
            throw SteelResidentError.contactsIncomplete(remappedFailures.filter(\.contactsIncomplete))
        }
        if nonFinite {
            throw SteelMetalRunError.nonFiniteState(worlds: remappedFailures.filter(\.nonFinite).map(\.world))
        }
        if !remappedFailedWorlds.isEmpty {
            remappedFailedWorlds.sort()
            throw SteelResidentError.failedWorlds(remappedFailedWorlds)
        }
    }

    /// Register a caller-committed command buffer encoded via `encodeStep(into:...)` or
    /// `encodeRollout(into:...)` so `synchronize()` (and subsequent runs or host reads)
    /// wait for completion and finalize per-bucket run diagnostics.
    public func trackExternalCommand(_ command: MTLCommandBuffer) {
        pendingExternalCommands.append(command)
    }

    /// Wait for a caller-committed command buffer encoded via `encodeStep(into:...)` or
    /// `encodeRollout(into:...)`, verify command completion, and finalize per-bucket run
    /// diagnostics (remapping failures to user worlds and enforcing `failurePolicy`).
    public func finalizeExternalCommand(_ command: MTLCommandBuffer) throws {
        command.waitUntilCompleted()
        if command.status != .completed || command.error != nil {
            throw SteelMetalRunError.executionFailed(
                status: Int(command.status.rawValue),
                message: command.error?.localizedDescription ?? "batched external command failed")
        }
        let gpuSeconds = max(command.gpuEndTime - command.gpuStartTime, 0)
        try finalizeRunDiagnostics(gpuSeconds: gpuSeconds)
    }

    /// Encode `steps` substeps of `dt` directly into a caller-owned `MTLCommandBuffer` (e.g., an
    /// MLX stream command buffer) with zero host synchronization. Pre-maps full sparse capacity
    /// upfront so the external command buffer can never abort for sparse replay.
    public func encodeStep(
        into command: MTLCommandBuffer,
        steps: Int,
        dt: Float,
        resetMask: MTLBuffer? = nil,
        syncUnifiedInputs: Bool = true,
        syncUnifiedOutputs: Bool = true,
        concurrentStages: Bool = true,
        clearDiagnostics: Bool = true
    ) throws {
        try steelValidateTimeStep(dt)
        guard steps > 0 else { return }
        if pendingExternalCommands.contains(where: { $0 !== command }) {
            try synchronize()
        }
        for bucket in buckets {
            try bucket.residentSolver.bucketEnsureFullSparseCapacity()
        }
        if #available(macOS 26.0, iOS 26.0, *),
           let ctx = sparseContextStorage as? MetalSparseContext
        {
            ctx.syncBeforeSubmit(to: command)
        } else {
            for bucket in buckets {
                bucket.residentSolver.solver.syncSparseMappings(to: command)
                bucket.residentSolver.bucketProducer?.syncRigidSparseMappings(to: command)
            }
        }
        try checkStrictFailedWorldsBeforeRun()
        var snapshots = try buckets.map {
            try $0.residentSolver.bucketPrepareRun(steps: steps, dt: dt, resetMask: resetMask)
        }
        var reserved: [Int] = []
        do {
            for b in buckets.indices {
                try buckets[b].residentSolver.bucketBeginAttempt(snapshot: snapshots[b], dt: dt, into: command)
                reserved.append(b)
            }
            if clearDiagnostics {
                guard let blit = command.makeBlitCommandEncoder() else {
                    throw SteelMetalRunError.commandEncoderUnavailable
                }
                for b in buckets.indices {
                    buckets[b].residentSolver.bucketEncodeClearDiagnostics(into: blit)
                }
                blit.endEncoding()
            }

            if !unifiedState.isZeroCopyAlias && (syncUnifiedInputs || resetMask != nil) {
                let bridgeEnc = try makeEncoder(command, concurrent: concurrentStages, label: "batch scatter inputs")
                if syncUnifiedInputs {
                    for bucket in buckets { encodeScatterControls(bucket: bucket, into: bridgeEnc) }
                }
                if let resetMask {
                    for bucket in buckets {
                        encodeScatterResetMask(bucket: bucket, userResetMask: resetMask, consume: true, into: bridgeEnc)
                    }
                }
                bridgeEnc.endEncoding()
            }

            for step in 0..<steps {
                if let resetMask, step == 0 {
                    let resetEnc = try makeEncoder(command, concurrent: concurrentStages, label: "batch reset worlds")
                    for bucket in buckets {
                        let mask = unifiedState.isZeroCopyAlias ? resetMask : bucket.bucketResetMask
                        bucket.residentSolver.bucketEncodeResetClear(mask, into: resetEnc)
                    }
                    if concurrentStages { resetEnc.memoryBarrier(scope: .buffers) }
                    for bucket in buckets {
                        let mask = unifiedState.isZeroCopyAlias ? resetMask : bucket.bucketResetMask
                        bucket.residentSolver.bucketEncodeResetConsume(mask, into: resetEnc)
                    }
                    resetEnc.endEncoding()
                }
                var colliding: [Int] = []
                for b in buckets.indices {
                    if buckets[b].residentSolver.bucketHasProducer && (step % snapshots[b].contactInterval == 0) {
                        colliding.append(b)
                    }
                }
                if !colliding.isEmpty {
                    let pubEnc = try makeEncoder(command, concurrent: concurrentStages, label: "batch motion publish")
                    for b in colliding { buckets[b].residentSolver.bucketEncodeMotionPublication(into: pubEnc) }
                    pubEnc.endEncoding()
                }
                var batches = [RigidContactMetalBatch?](repeating: nil, count: buckets.count)
                for b in colliding {
                    batches[b] = try buckets[b].residentSolver.bucketEncodeCollision(into: command)
                }
                for b in buckets.indices {
                    guard let enc = command.makeComputeCommandEncoder() else {
                        throw SteelMetalRunError.commandEncoderUnavailable
                    }
                    buckets[b].residentSolver.bucketUseSparseResources(on: enc)
                    do {
                        try buckets[b].residentSolver.bucketEncodeSolveSubstep(
                            into: enc,
                            batch: batches[b],
                            dt: dt,
                            step: step,
                            totalSteps: steps,
                            hasResetMask: resetMask != nil && step == 0,
                            collides: colliding.contains(b),
                            snapshot: &snapshots[b])
                        enc.endEncoding()
                    } catch {
                        enc.endEncoding()
                        throw error
                    }
                }
            }
            let poseEnc = try makeEncoder(command, concurrent: concurrentStages, label: "batch publish poses")
            for bucket in buckets { bucket.residentSolver.bucketEncodePublishPoses(into: poseEnc) }
            if !unifiedState.isZeroCopyAlias && syncUnifiedOutputs {
                if concurrentStages { poseEnc.memoryBarrier(scope: .buffers) }
                for bucket in buckets { encodeGatherState(bucket: bucket, into: poseEnc) }
            }
            poseEnc.endEncoding()
        } catch {
            for b in reserved {
                buckets[b].residentSolver.bucketCancelAttempt(snapshot: snapshots[b], command: command)
            }
            throw error
        }
    }

    /// Encode a multi-substep rollout with optional per-substep control and periodic observation
    /// callbacks into a caller-owned `MTLCommandBuffer`. Diagnostics are cleared once at the start
    /// of the rollout and all buckets roll back cleanly if any callback or encoding step throws.
    public func encodeRollout(
        into command: MTLCommandBuffer,
        steps: Int,
        dt: Float,
        observationInterval: Int? = nil,
        encodeControl: ((MTLCommandBuffer, Int) throws -> Void)? = nil,
        encodeObservation: ((MTLCommandBuffer, Int) throws -> Void)? = nil,
        syncUnifiedInputs: Bool = true,
        concurrentStages: Bool = true
    ) throws {
        try steelValidateTimeStep(dt)
        guard steps > 0 else { return }
        if pendingExternalCommands.contains(where: { $0 !== command }) {
            try synchronize()
        }
        for bucket in buckets {
            try bucket.residentSolver.bucketEnsureFullSparseCapacity()
        }
        if #available(macOS 26.0, iOS 26.0, *),
           let ctx = sparseContextStorage as? MetalSparseContext
        {
            ctx.syncBeforeSubmit(to: command)
        } else {
            for bucket in buckets {
                bucket.residentSolver.solver.syncSparseMappings(to: command)
                bucket.residentSolver.bucketProducer?.syncRigidSparseMappings(to: command)
            }
        }
        try checkStrictFailedWorldsBeforeRun()
        var snapshots = try buckets.map {
            try $0.residentSolver.bucketPrepareRun(steps: steps, dt: dt, resetMask: nil)
        }
        var reserved: [Int] = []
        do {
            for b in buckets.indices {
                try buckets[b].residentSolver.bucketBeginAttempt(snapshot: snapshots[b], dt: dt, into: command)
                reserved.append(b)
            }
            guard let blit = command.makeBlitCommandEncoder() else {
                throw SteelMetalRunError.commandEncoderUnavailable
            }
            for b in buckets.indices {
                buckets[b].residentSolver.bucketEncodeClearDiagnostics(into: blit)
            }
            blit.endEncoding()

            let interval = observationInterval ?? steps
            for stepIndex in 0..<steps {
                try encodeControl?(command, stepIndex)
                let syncIn = syncUnifiedInputs && ((stepIndex == 0) || (encodeControl != nil))
                let isBoundary = ((stepIndex + 1) % interval == 0) || (stepIndex + 1 == steps)
                let syncOut = isBoundary || (encodeControl != nil && stepIndex + 1 < steps)

                if !unifiedState.isZeroCopyAlias && syncIn {
                    let bridgeEnc = try makeEncoder(command, concurrent: concurrentStages, label: "batch scatter inputs")
                    for bucket in buckets { encodeScatterControls(bucket: bucket, into: bridgeEnc) }
                    bridgeEnc.endEncoding()
                }
                var colliding: [Int] = []
                for b in buckets.indices {
                    if buckets[b].residentSolver.bucketHasProducer && (stepIndex % snapshots[b].contactInterval == 0) {
                        colliding.append(b)
                    }
                }
                if !colliding.isEmpty {
                    let pubEnc = try makeEncoder(command, concurrent: concurrentStages, label: "batch motion publish")
                    for b in colliding { buckets[b].residentSolver.bucketEncodeMotionPublication(into: pubEnc) }
                    pubEnc.endEncoding()
                }
                var batches = [RigidContactMetalBatch?](repeating: nil, count: buckets.count)
                for b in colliding {
                    batches[b] = try buckets[b].residentSolver.bucketEncodeCollision(into: command)
                }
                for b in buckets.indices {
                    guard let enc = command.makeComputeCommandEncoder() else {
                        throw SteelMetalRunError.commandEncoderUnavailable
                    }
                    buckets[b].residentSolver.bucketUseSparseResources(on: enc)
                    do {
                        try buckets[b].residentSolver.bucketEncodeSolveSubstep(
                            into: enc,
                            batch: batches[b],
                            dt: dt,
                            step: stepIndex,
                            totalSteps: steps,
                            hasResetMask: false,
                            collides: colliding.contains(b),
                            snapshot: &snapshots[b])
                        enc.endEncoding()
                    } catch {
                        enc.endEncoding()
                        throw error
                    }
                }
                if syncOut {
                    let poseEnc = try makeEncoder(command, concurrent: concurrentStages, label: "batch publish poses")
                    for bucket in buckets { bucket.residentSolver.bucketEncodePublishPoses(into: poseEnc) }
                    if !unifiedState.isZeroCopyAlias {
                        if concurrentStages { poseEnc.memoryBarrier(scope: .buffers) }
                        for bucket in buckets { encodeGatherState(bucket: bucket, into: poseEnc) }
                    }
                    poseEnc.endEncoding()
                }
                if isBoundary {
                    try encodeObservation?(command, stepIndex)
                }
            }
        } catch {
            for b in reserved {
                buckets[b].residentSolver.bucketCancelAttempt(snapshot: snapshots[b], command: command)
            }
            throw error
        }
    }

    // MARK: - Host State & Reset Helpers

    /// Number of steps completed by this batched solver.
    public var stepCount: UInt64 {
        UInt64(buckets.first?.residentSolver.stepCount ?? 0)
    }

    /// Aggregate virtual bytes reserved across all buckets' sparse buffers.
    public var sparseTotalVirtualBytes: Int {
        buckets.reduce(0) { $0 + $1.residentSolver.sparseRowVirtualBytes }
    }

    /// Aggregate physically resident bytes across all buckets' sparse buffers.
    public var sparseTotalResidentBytes: Int {
        let poolLive = sparseLiveResidentBytes
        if poolLive > 0 { return poolLive }
        return buckets.reduce(0) { $0 + $1.residentSolver.sparseRowResidentBytes }
    }

    /// Wait for any in-flight GPU work across all buckets and tracked external commands to complete.
    public func synchronize() throws {
        let pending = pendingExternalCommands
        pendingExternalCommands = []
        var firstError: Error? = nil
        for command in pending {
            do {
                try finalizeExternalCommand(command)
            } catch {
                if firstError == nil { firstError = error }
            }
        }
        for bucket in buckets {
            do {
                try bucket.residentSolver.synchronize()
            } catch {
                if firstError == nil { firstError = error }
            }
        }
        if let firstError { throw firstError }
    }

    /// Reset selected user worlds via a Bool mask (length `worldCount` or `worldCount + 1`).
    public func reset(worldMask: [Bool]) throws {
        let selected = (0..<min(worldMask.count, worldCount)).filter { worldMask[$0] }
        guard !selected.isEmpty else { return }
        try reset(worlds: selected)
    }

    /// Clear solver history (warm starts, friction anchors, sleep) of selected user worlds without altering state.
    public func resetHistory(worldMask: [Bool]) throws {
        try synchronize()
        for bucket in buckets {
            var localMask = [Bool](repeating: false, count: bucket.worldCount)
            var anySelected = false
            for (localIdx, userWorld) in bucket.sourceWorlds.enumerated() {
                if userWorld < worldMask.count && worldMask[userWorld] {
                    localMask[localIdx] = true
                    anySelected = true
                }
            }
            if anySelected {
                try bucket.residentSolver.resetHistory(worldMask: localMask)
            }
        }
    }

    /// Update position iteration count across every bucket.
    public func setIterations(_ count: Int) throws {
        try synchronize()
        for bucket in buckets {
            try bucket.residentSolver.setIterations(count)
        }
    }

    /// Authored gravity vector per user world in original user order.
    public var authoredWorldGravities: [SIMD3<Float>] {
        var out = [SIMD3<Float>](repeating: SIMD3(0, 0, -9.81), count: worldCount)
        for bucket in buckets {
            let m = bucket.compiled.model
            for (lw, uw) in bucket.sourceWorlds.enumerated() {
                out[uw] = m.worldGravities.indices.contains(lw) ? m.worldGravities[lw] : m.gravity
            }
        }
        return out
    }

    /// Update per-world gravity vectors (either 1 broadcast vector or `worldCount` per-world vectors).
    public func setWorldGravity(_ vectors: [SIMD3<Float>]) throws {
        try synchronize()
        if vectors.count == 1 {
            for bucket in buckets {
                try bucket.residentSolver.setWorldGravity(vectors)
            }
        } else if vectors.count == worldCount {
            for bucket in buckets {
                let bucketGravity = bucket.sourceWorlds.map { vectors[$0] }
                try bucket.residentSolver.setWorldGravity(bucketGravity)
            }
        } else {
            throw SteelResidentError.invalidWorlds("gravity expects 1 or \(worldCount) vectors (got \(vectors.count))")
        }
    }

    /// Per-world failure/status flags in original user world order.
    public func worldStatusFlags() throws -> [(failed: Bool, rowCapacityExceeded: Bool, nonFinite: Bool, contactsIncomplete: Bool)] {
        try synchronize()
        var out = [(failed: Bool, rowCapacityExceeded: Bool, nonFinite: Bool, contactsIncomplete: Bool)](
            repeating: (false, false, false, false), count: worldCount)
        for bucket in buckets {
            for localW in bucket.residentSolver.failedWorlds {
                let uw = bucket.sourceWorlds[localW]
                out[uw].failed = true
            }
            for f in bucket.residentSolver.lastRunFailures {
                let uw = bucket.sourceWorlds[f.world]
                if f.rowCapacityExceeded { out[uw].rowCapacityExceeded = true }
                if f.nonFinite { out[uw].nonFinite = true }
                if f.contactsIncomplete { out[uw].contactsIncomplete = true }
            }
        }
        return out
    }

    /// Reset selected user worlds (or all worlds when `worlds == nil`) to their initial reset templates.
    public func reset(worlds: [Int]? = nil) throws {
        try synchronize()
        let targets = worlds ?? Array(0..<worldCount)
        var byBucket = [[Int]](repeating: [], count: buckets.count)
        for uw in targets {
            guard (0..<worldCount).contains(uw) else {
                throw SteelResidentError.invalidWorlds("world \(uw) out of range 0..<\(worldCount)")
            }
            let loc = compiled.plan.bucketOfWorld[uw]
            byBucket[loc.bucket].append(loc.localWorld)
        }
        for (bIdx, localWorlds) in byBucket.enumerated() where !localWorlds.isEmpty {
            try buckets[bIdx].residentSolver.reset(worlds: localWorlds)
        }
        if !unifiedState.isZeroCopyAlias {
            copyAllBucketsToUnifiedHost()
        }
    }

    /// Atomically validate and replace the full state of every world (current state AND reset
    /// templates, clearing solver history and failures while preserving caller-owned controls).
    public func setState(q: [Float], qd: [Float]) throws {
        try synchronize()
        guard q.count == unifiedState.totalCoords else {
            throw SteelResidentError.invalidState("q has \(q.count) values, expected \(unifiedState.totalCoords)")
        }
        guard qd.count == unifiedState.totalDofs else {
            throw SteelResidentError.invalidState("qd has \(qd.count) values, expected \(unifiedState.totalDofs)")
        }
        // Validate every bucket before mutating any GPU state so partial writes never occur.
        var bucketStates: [SteelState] = []
        bucketStates.reserveCapacity(buckets.count)
        for bucket in buckets {
            let m = bucket.compiled.model
            var st = SteelState(model: m)
            for (lw, uw) in bucket.sourceWorlds.enumerated() {
                let uq0 = compiled.worldCoordStart[uw], uq1 = compiled.worldCoordStart[uw + 1]
                let ud0 = compiled.worldDofStart[uw], ud1 = compiled.worldDofStart[uw + 1]
                let bq0 = Int(m.worldCoordStart[lw])
                let bd0 = Int(m.worldDofStart[lw])
                for k in 0..<(uq1 - uq0) { st.q[bq0 + k] = q[uq0 + k] }
                for k in 0..<(ud1 - ud0) { st.qd[bd0 + k] = qd[ud0 + k] }
            }
            try st.validateInput(for: m)
            for j in 0..<m.jointCount where m.jointType[j] == SteelJointType.cable.rawValue {
                let start = Int(m.jointQStart[j]) + (m.jointIsInextensibleCable(j) ? 0 : 3)
                let squared = (start..<(start + 4)).reduce(0.0) {
                    $0 + Double(st.q[$1]) * Double(st.q[$1])
                }
                guard abs(squared - 1.0) <= 0.001 else {
                    throw SteelInputError.quaternion(joint: j)
                }
            }
            bucketStates.append(st)
        }
        // Commit current state + reset templates across all buckets while preserving caller-owned controls.
        for (bucket, st) in zip(buckets, bucketStates) {
            let m = bucket.compiled.model
            let controls = bucket.state.controls
            let count = 3 * m.dofCount + 6 * m.bodyCount
            let saved = Array(
                UnsafeBufferPointer(
                    start: controls.contents().assumingMemoryBound(to: Float.self),
                    count: count))
            let result = Result { try bucket.residentSolver.upload(st) }
            saved.withUnsafeBufferPointer { values in
                guard let base = values.baseAddress, !values.isEmpty else { return }
                controls.contents().assumingMemoryBound(to: Float.self).update(from: base, count: values.count)
            }
            try result.get()
        }
        lastRunFailures = []
        if !unifiedState.isZeroCopyAlias {
            copyAllBucketsToUnifiedHost()
        }
    }

    /// Contact forces from the last completed substep across all buckets, with world IDs remapped
    /// to original user worlds and dynamic body IDs rebased to unified user-order body indices
    /// (preserving -1 for static sides).
    public func contactForces() throws -> [SteelContactForce] {
        try synchronize()
        var out: [SteelContactForce] = []
        let uBodyStart = unifiedState.worldBodyStart
        for bucket in buckets {
            let bm = bucket.compiled.model
            let bBodyStart = bm.worldBodyStart
            let rows = try bucket.residentSolver.contactForces()
            out.reserveCapacity(out.count + rows.count)
            for row in rows {
                let lw = row.world
                let uw = bucket.sourceWorlds[lw]
                let bBase = Int(bBodyStart[lw])
                let uBase = uBodyStart[uw]
                let bodyA = row.bodyA >= 0 ? (row.bodyA - bBase + uBase) : row.bodyA
                let bodyB = row.bodyB >= 0 ? (row.bodyB - bBase + uBase) : row.bodyB
                out.append(SteelContactForce(
                    world: uw, bodyA: bodyA, bodyB: bodyB,
                    shapeA: row.shapeA, shapeB: row.shapeB,
                    feature: row.feature, point: row.point, normal: row.normal, wrench: row.wrench))
            }
        }
        return out
    }

    /// Write coordinates (and optional velocities) for one user world `world`.
    public func writeState(world: Int, q: [Float], qd: [Float]? = nil) throws {
        try synchronize()
        guard (0..<worldCount).contains(world) else {
            throw SteelResidentError.invalidWorlds("world \(world) out of range 0..<\(worldCount)")
        }
        let loc = compiled.plan.bucketOfWorld[world]
        let bucket = buckets[loc.bucket]
        if bucket.compiled.model.isUniformWorldLayout {
            try bucket.residentSolver.writeState(
                worlds: [loc.localWorld],
                coordinates: .host(q),
                velocities: qd.map { .host($0) })
        } else {
            try bucket.residentSolver.writeWorldState(
                world: loc.localWorld,
                coordinates: q,
                velocities: qd)
        }
        if !unifiedState.isZeroCopyAlias {
            copyWorldToUnifiedHost(userWorld: world)
        }
    }

    /// Set drive targets and/or joint forces for one user world `world` (writes both unified & bucket buffers).
    public func setControls(
        world: Int,
        targetPos: [Float]? = nil,
        targetVel: [Float]? = nil,
        appliedTau: [Float]? = nil
    ) throws {
        try synchronize()
        guard (0..<worldCount).contains(world) else {
            throw SteelResidentError.invalidWorlds("world \(world) out of range 0..<\(worldCount)")
        }
        let u0 = compiled.worldDofStart[world]
        let nd = compiled.worldDofStart[world + 1] - u0
        let totalU = compiled.totalDofs
        let loc = compiled.plan.bucketOfWorld[world]
        let bucket = buckets[loc.bucket]
        let bm = bucket.compiled.model
        let b0 = Int(bm.worldDofStart[loc.localWorld])
        let totalB = bm.dofCount

        let uPtr = unifiedState.controls.contents().assumingMemoryBound(to: Float.self)
        let bPtr = bucket.state.controls.contents().assumingMemoryBound(to: Float.self)

        func writePlane(_ values: [Float]?, plane: Int) throws {
            guard let values else { return }
            guard values.count == nd else {
                throw SteelResidentError.invalidState("world \(world) controls length \(values.count) != \(nd)")
            }
            for k in 0..<nd {
                uPtr[plane * totalU + u0 + k] = values[k]
                if !unifiedState.isZeroCopyAlias {
                    bPtr[plane * totalB + b0 + k] = values[k]
                }
            }
        }
        try writePlane(targetPos, plane: 0)
        try writePlane(targetVel, plane: 1)
        try writePlane(appliedTau, plane: 2)
    }

    /// Download one user world's current `(q, qd, bodyPositions, bodyRotations)`.
    public func download(world: Int) -> (q: [Float], qd: [Float], bodyPositions: [SIMD4<Float>], bodyRotations: [SIMD4<Float>]) {
        try? synchronize()
        precondition((0..<worldCount).contains(world))
        let loc = compiled.plan.bucketOfWorld[world]
        let bucket = buckets[loc.bucket]
        let m = bucket.compiled.model
        let s = bucket.state
        let q0 = Int(m.worldCoordStart[loc.localWorld]), q1 = Int(m.worldCoordStart[loc.localWorld + 1])
        let d0 = Int(m.worldDofStart[loc.localWorld]), d1 = Int(m.worldDofStart[loc.localWorld + 1])
        let b0 = Int(m.worldBodyStart[loc.localWorld]), b1 = Int(m.worldBodyStart[loc.localWorld + 1])

        let qPtr = s.coordinates.contents().assumingMemoryBound(to: Float.self)
        let qdPtr = s.velocities.contents().assumingMemoryBound(to: Float.self)
        let pPtr = s.bodyPositions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let rPtr = s.bodyRotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)

        return (
            Array(UnsafeBufferPointer(start: qPtr + q0, count: q1 - q0)),
            Array(UnsafeBufferPointer(start: qdPtr + d0, count: d1 - d0)),
            Array(UnsafeBufferPointer(start: pPtr + b0, count: b1 - b0)),
            Array(UnsafeBufferPointer(start: rPtr + b0, count: b1 - b0))
        )
    }

    /// Download all worlds' current state in unified user-order flat CSR arrays.
    public func downloadAll() -> (q: [Float], qd: [Float], bodyPositions: [SIMD4<Float>], bodyRotations: [SIMD4<Float>]) {
        try? synchronize()
        let qPtr = unifiedState.coordinates.contents().assumingMemoryBound(to: Float.self)
        let qdPtr = unifiedState.velocities.contents().assumingMemoryBound(to: Float.self)
        let pPtr = unifiedState.bodyPositions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let rPtr = unifiedState.bodyRotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        return (
            Array(UnsafeBufferPointer(start: qPtr, count: unifiedState.totalCoords)),
            Array(UnsafeBufferPointer(start: qdPtr, count: unifiedState.totalDofs)),
            Array(UnsafeBufferPointer(start: pPtr, count: unifiedState.totalBodies)),
            Array(UnsafeBufferPointer(start: rPtr, count: unifiedState.totalBodies))
        )
    }

    // MARK: - Private Bridge Encoding

    private func makeEncoder(
        _ command: MTLCommandBuffer, concurrent: Bool, label: String
    ) throws -> MTLComputeCommandEncoder {
        let enc: MTLComputeCommandEncoder?
        if concurrent {
            enc = command.makeComputeCommandEncoder(dispatchType: .concurrent)
        } else {
            enc = command.makeComputeCommandEncoder()
        }
        guard let enc else { throw SteelMetalRunError.commandEncoderUnavailable }
        if SteelGPUDebugLabels.enabled { enc.label = label }
        return enc
    }

    private func encodeScatterControls(bucket: BucketView, into encoder: MTLComputeCommandEncoder) {
        guard let pipe = scatterControlsPipeline else { return }
        let scatterWrench = readsBodyWrenches || bucket.residentSolver.readsBodyWrenches
        let width = scatterWrench ? bucket.maxWidth : bucket.maxDofs
        var p = BatchBridgeParamsGPU(
            bucketWorlds: UInt32(bucket.worldCount),
            userTotalDofs: UInt32(unifiedState.totalDofs),
            bucketTotalDofs: UInt32(bucket.compiled.model.dofCount),
            maxWidth: UInt32(width),
            consumeMask: 0,
            scatterWrenches: scatterWrench ? 1 : 0)
        encoder.setComputePipelineState(pipe)
        encoder.setBuffer(bucket.worldMapBuffer, offset: 0, index: 0)
        encoder.setBuffer(unifiedState.controls, offset: 0, index: 1)
        encoder.setBuffer(bucket.state.controls, offset: 0, index: 2)
        encoder.setBytes(&p, length: MemoryLayout<BatchBridgeParamsGPU>.stride, index: 3)
        let tgW = min(width, pipe.threadExecutionWidth)
        let tgH = min(bucket.worldCount, max(pipe.maxTotalThreadsPerThreadgroup / max(tgW, 1), 1))
        encoder.dispatchThreads(
            MTLSize(width: width, height: bucket.worldCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgW, height: tgH, depth: 1))
    }

    private func encodeScatterResetMask(
        bucket: BucketView, userResetMask: MTLBuffer, consume: Bool, into encoder: MTLComputeCommandEncoder
    ) {
        guard let pipe = scatterResetMaskPipeline else { return }
        var p = BatchBridgeParamsGPU(
            bucketWorlds: UInt32(bucket.worldCount),
            userTotalDofs: UInt32(unifiedState.totalDofs),
            bucketTotalDofs: UInt32(bucket.compiled.model.dofCount),
            maxWidth: UInt32(bucket.worldCount),
            consumeMask: consume ? 1 : 0)
        encoder.setComputePipelineState(pipe)
        encoder.setBuffer(bucket.worldMapBuffer, offset: 0, index: 0)
        encoder.setBuffer(userResetMask, offset: 0, index: 1)
        encoder.setBuffer(bucket.bucketResetMask, offset: 0, index: 2)
        encoder.setBytes(&p, length: MemoryLayout<BatchBridgeParamsGPU>.stride, index: 3)
        encoder.dispatchThreads(
            MTLSize(width: bucket.worldCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(pipe.maxTotalThreadsPerThreadgroup, bucket.worldCount), height: 1, depth: 1))
    }

    private func encodeGatherState(bucket: BucketView, into encoder: MTLComputeCommandEncoder) {
        guard let pipe = gatherStatePipeline else { return }
        var p = BatchBridgeParamsGPU(
            bucketWorlds: UInt32(bucket.worldCount),
            userTotalDofs: UInt32(unifiedState.totalDofs),
            bucketTotalDofs: UInt32(bucket.compiled.model.dofCount),
            maxWidth: UInt32(bucket.maxWidth),
            consumeMask: 0)
        let s = bucket.state
        encoder.setComputePipelineState(pipe)
        encoder.setBuffer(bucket.worldMapBuffer, offset: 0, index: 0)
        encoder.setBuffer(s.coordinates, offset: 0, index: 1)
        encoder.setBuffer(s.velocities, offset: 0, index: 2)
        encoder.setBuffer(s.bodyPositions, offset: 0, index: 3)
        encoder.setBuffer(s.bodyRotations, offset: 0, index: 4)
        encoder.setBuffer(s.linkRotations, offset: 0, index: 5)
        encoder.setBuffer(unifiedState.coordinates, offset: 0, index: 6)
        encoder.setBuffer(unifiedState.velocities, offset: 0, index: 7)
        encoder.setBuffer(unifiedState.bodyPositions, offset: 0, index: 8)
        encoder.setBuffer(unifiedState.bodyRotations, offset: 0, index: 9)
        encoder.setBuffer(unifiedState.linkRotations, offset: 0, index: 10)
        encoder.setBytes(&p, length: MemoryLayout<BatchBridgeParamsGPU>.stride, index: 11)
        let tgW = min(bucket.maxWidth, pipe.threadExecutionWidth)
        let tgH = min(bucket.worldCount, max(pipe.maxTotalThreadsPerThreadgroup / max(tgW, 1), 1))
        encoder.dispatchThreads(
            MTLSize(width: bucket.maxWidth, height: bucket.worldCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tgW, height: tgH, depth: 1))
    }

    private func copyAllBucketsToUnifiedHost() {
        for uw in 0..<worldCount { copyWorldToUnifiedHost(userWorld: uw) }
    }

    private func copyWorldToUnifiedHost(userWorld uw: Int) {
        let loc = compiled.plan.bucketOfWorld[uw]
        let bucket = buckets[loc.bucket]
        let m = bucket.compiled.model
        let s = bucket.state

        let bq0 = Int(m.worldCoordStart[loc.localWorld]), nc = Int(m.worldCoordStart[loc.localWorld + 1]) - bq0
        let bd0 = Int(m.worldDofStart[loc.localWorld]), nd = Int(m.worldDofStart[loc.localWorld + 1]) - bd0
        let bb0 = Int(m.worldBodyStart[loc.localWorld]), nb = Int(m.worldBodyStart[loc.localWorld + 1]) - bb0

        let uq0 = compiled.worldCoordStart[uw]
        let ud0 = compiled.worldDofStart[uw]
        let ub0 = compiled.worldBodyStart[uw]

        if nc > 0 {
            let src = s.coordinates.contents().assumingMemoryBound(to: Float.self) + bq0
            let dst = unifiedState.coordinates.contents().assumingMemoryBound(to: Float.self) + uq0
            dst.update(from: src, count: nc)
        }
        if nd > 0 {
            let src = s.velocities.contents().assumingMemoryBound(to: Float.self) + bd0
            let dst = unifiedState.velocities.contents().assumingMemoryBound(to: Float.self) + ud0
            dst.update(from: src, count: nd)
        }
        if nb > 0 {
            let srcP = s.bodyPositions.contents().assumingMemoryBound(to: SIMD4<Float>.self) + bb0
            let dstP = unifiedState.bodyPositions.contents().assumingMemoryBound(to: SIMD4<Float>.self) + ub0
            dstP.update(from: srcP, count: nb)
            let srcR = s.bodyRotations.contents().assumingMemoryBound(to: SIMD4<Float>.self) + bb0
            let dstR = unifiedState.bodyRotations.contents().assumingMemoryBound(to: SIMD4<Float>.self) + ub0
            dstR.update(from: srcR, count: nb)
            let srcL = s.linkRotations.contents().assumingMemoryBound(to: SIMD4<Float>.self) + bb0
            let dstL = unifiedState.linkRotations.contents().assumingMemoryBound(to: SIMD4<Float>.self) + ub0
            dstL.update(from: srcL, count: nb)
        }
    }

    private func copyInitialControlsToUnifiedHost() {
        let totalU = compiled.totalDofs
        let dst = unifiedState.controls.contents().assumingMemoryBound(to: Float.self)
        for bucket in buckets {
            let m = bucket.compiled.model
            let totalB = m.dofCount
            let src = bucket.state.controls.contents().assumingMemoryBound(to: Float.self)
            for (lw, uw) in bucket.sourceWorlds.enumerated() {
                let bd0 = Int(m.worldDofStart[lw]), nd = Int(m.worldDofStart[lw + 1]) - bd0
                let ud0 = compiled.worldDofStart[uw]
                guard nd > 0 else { continue }
                for plane in 0..<3 {
                    (dst + plane * totalU + ud0).update(from: src + plane * totalB + bd0, count: nd)
                }
            }
        }
    }
}

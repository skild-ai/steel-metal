// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import Utils
import simd

/// Metadata describing one bucket inside a `ColoredBatchedSolver`.
public struct ColoredBucketInfo: Sendable, Equatable {
    public let bucketIndex: Int
    public let kind: SteelBatchPlan.BucketKind
    public let worldIndices: [Int]
    public let batchWorlds: Int
    public let logicalWorlds: Int
    public let usesPerWorldSceneFloats: Bool
    public let usesWorldHashedBroadphase: Bool
    public let usesSparseScratch: Bool
}

/// Multi-bucket heterogeneous `ColoredSolver` orchestrator.
///
/// Partitions a heterogeneous `SceneDescription` via `SteelWorldBatchPlanner` into:
/// - **Pure homogeneous buckets** (`batchWorlds > 1`) sharing `sceneWords`, with optional
///   packer-time L1 `perWorldSceneFloats` and per-world initial state buffers; and
/// - **World-hashed multi-world buckets** (`localWorldCount > 1`, `SPARSE_FILTERS == 1`)
///   whose broad-phase grid hashes `(cell_key, shape_world)` for zero cross-world bucket
///   collisions while routing shared global shapes (`world == -1`) through `grid_large`.
///
/// All buckets share a single `MTLCommandQueue`, a single Metal 4 `MetalSparseContext`
/// (when supported on macOS 26+), deduplicated `MeshSDF` GPU buffers, and encode their
/// frames into a single `MTLCommandBuffer`.
public final class ColoredBatchedSolver {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let plan: SteelBatchPlan
    public let buckets: [ColoredSolver]
    public let bucketInfos: [ColoredBucketInfo]
    public let worldCount: Int

    /// Maps original user world index -> `(bucketIndex, localWorldIndexInBucket)`.
    public let worldBucketMap: [(bucket: Int, localWorld: Int)]

    /// Number of distinct `MeshSDF` buffer sets uploaded across all buckets vs total bucket uses.
    public let distinctMeshSDFUploads: Int
    public let totalMeshSDFBucketRefs: Int

    private let sparseContext: AnyObject?
    private let bucketQueues: [MTLCommandQueue]
    private let bucketDoneEvents: [MTLEvent]
    private var stepEventGen: UInt64 = 0
    /// Per bucket, for each local world in `0..<bucketWorldCount`, the indices in `bucket.bodyPoses(world:)`
    /// belonging to that local world (`nil` when `batchWorlds == bucketWorldCount`, where each plane IS a world).
    private let bucketLocalBodyIndices: [[[Int]]?]

    public var sparseResidentBytes: Int {
        buckets.reduce(0) { $0 + $1.sparseResidentBytes }
    }

    public var sparseVirtualBytes: Int {
        buckets.reduce(0) { $0 + $1.sparseVirtualBytes }
    }

    public init(
        description: SceneDescription,
        device: MTLDevice,
        compileOptions: SceneCompileOptions = .init(),
        batchOptions: SteelBatchOptions = .init(),
        keepsGPUWarm: Bool = false
    ) throws {
        self.device = device
        self.worldCount = description.worldCount
        self.plan = try SteelWorldBatchPlanner.plan(
            description, compileOptions: compileOptions, batchOptions: batchOptions)
        guard let queue = device.makeCommandQueue() else {
            throw ColoredSolverError.device("no command queue")
        }
        queue.label = "steel colored batched"
        self.queue = queue

        var sharedSparse: AnyObject? = nil
        if ProcessInfo.processInfo.environment["STEEL_SPARSE_COLORED"] != "0",
           #available(macOS 26.0, iOS 26.0, *),
           MetalSparseContext.isSupported(on: device)
        {
            if let ctx = try? MetalSparseContext(device: device) {
                ctx.attach(to: queue)
                sharedSparse = ctx
            }
        }
        self.sparseContext = sharedSparse

        var meshCache: [(key: [ColoredPackedScene.MeshSDFBuffer], buffers: [MTLBuffer])] = []
        var meshRefs = 0
        func cachedMeshSDF(for packed: ColoredPackedScene) throws -> [MTLBuffer]? {
            guard !packed.meshSDFBuffers.isEmpty else { return nil }
            meshRefs += 1
            if let found = meshCache.first(where: { $0.key == packed.meshSDFBuffers }) {
                return found.buffers
            }
            let labels = ["SDF shape headers", "SDF distance grids", "SDF samples"]
            let uploaded: [MTLBuffer] = try zip(packed.meshSDFBuffers, labels).map { spec, label in
                let length = (max(spec.size, 1) + 255) / 256 * 256
                guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
                    throw ColoredSolverError.device("no memory for shared \(label) (\(length) bytes)")
                }
                buffer.label = "shared \(label)"
                memset(buffer.contents(), 0, length)
                spec.copy(to: UnsafeMutableRawBufferPointer(start: buffer.contents(), count: length))
                return buffer
            }
            meshCache.append((packed.meshSDFBuffers, uploaded))
            return uploaded
        }

        let layoutIndependent = Set(["F_GRID_CELL", "F_GRID_X", "F_GRID_Y", "F_GRID_Z", "PWG"])
        func layoutCompatible(_ lhs: ColoredPackedScene, _ rhs: ColoredPackedScene) -> Bool {
            lhs.constants.filter { !layoutIndependent.contains($0.key) }
                == rhs.constants.filter { !layoutIndependent.contains($0.key) }
                && lhs.buffers[.sceneWords] == rhs.buffers[.sceneWords]
                && lhs.meshSDFBuffers == rhs.meshSDFBuffers
                && lhs.buffers.allSatisfy { rhs.buffers[$0.key]?.size == $0.value.size }
        }

        // Stage 1: Pack every bucket's worlds (using parallel CPU packing for large pure classes)
        // and collect deferred build descriptors so Metal shader/pipeline compilation runs concurrently.
        struct BucketBuildSpec {
            let bucketIndex: Int
            let kind: SteelBatchPlan.BucketKind
            let worldIndices: [Int]
            let packedScene: ColoredPackedScene
            let batchWorlds: Int
            let sharedMeshSDF: [MTLBuffer]?
            let perWorldSceneFloats: [Data]?
            let perWorldInitialBuffers: [ColoredBuffer: [Data]]?
            let perWorldGravity: [SIMD3<Float>]?
            let localBodies: [[Int]]?
            let isMultiWorld: Bool
        }

        var buildSpecs: [BucketBuildSpec] = []
        var worldMap = [(bucket: Int, localWorld: Int)](repeating: (0, 0), count: description.worldCount)
        var coalescedWorlds: [Int] = []

        func appendMultiWorldSpec(worlds: [Int], kind: SteelBatchPlan.BucketKind) throws {
            guard !worlds.isEmpty else { return }
            let bucketIndex = buildSpecs.count
            for (localIdx, userWorld) in worlds.enumerated() {
                worldMap[userWorld] = (bucketIndex, localIdx)
            }
            let sub = try description.subset(worlds: worlds)
            let packed = try ColoredScenePacker.pack(try SceneCompiler.coloredInput(sub))
            let sharedSDF = try cachedMeshSDF(for: packed)
            let localBodies = worlds.count > 1
                ? Self.localBodyIndicesByWorld(packed: packed, worldCount: worlds.count)
                : nil
            buildSpecs.append(BucketBuildSpec(
                bucketIndex: bucketIndex,
                kind: kind,
                worldIndices: worlds,
                packedScene: packed,
                batchWorlds: 1,
                sharedMeshSDF: sharedSDF,
                perWorldSceneFloats: nil,
                perWorldInitialBuffers: nil,
                perWorldGravity: nil,
                localBodies: localBodies,
                isMultiWorld: true))
        }

        for bucket in plan.buckets {
            let worlds = bucket.sourceWorlds
            if bucket.isPureHomogeneous && worlds.count > 1 {
                // Pack each world (in parallel when >= 4 worlds) and group by colored layout compatibility.
                let packedList: [ColoredPackedScene]
                if worlds.count >= 4 {
                    let results = UnsafeMutablePointer<Result<ColoredPackedScene, Error>?>.allocate(capacity: worlds.count)
                    results.initialize(repeating: nil, count: worlds.count)
                    defer {
                        results.deinitialize(count: worlds.count)
                        results.deallocate()
                    }
                    DispatchQueue.concurrentPerform(iterations: worlds.count) { i in
                        do {
                            let sub = try description.subset(worlds: [worlds[i]])
                            let packed = try ColoredScenePacker.pack(try SceneCompiler.coloredInput(sub))
                            results[i] = .success(packed)
                        } catch {
                            results[i] = .failure(error)
                        }
                    }
                    var list: [ColoredPackedScene] = []
                    list.reserveCapacity(worlds.count)
                    for i in 0..<worlds.count { list.append(try results[i]!.get()) }
                    packedList = list
                } else {
                    packedList = try worlds.map { userWorld in
                        let sub = try description.subset(worlds: [userWorld])
                        return try ColoredScenePacker.pack(try SceneCompiler.coloredInput(sub))
                    }
                }

                var subgroups: [(representative: ColoredPackedScene, worlds: [Int], packed: [ColoredPackedScene])] = []
                for (wIdx, userWorld) in worlds.enumerated() {
                    let packed = packedList[wIdx]
                    if let idx = subgroups.firstIndex(where: { layoutCompatible($0.representative, packed) }) {
                        subgroups[idx].worlds.append(userWorld)
                        subgroups[idx].packed.append(packed)
                    } else {
                        subgroups.append((packed, [userWorld], [packed]))
                    }
                }
                for group in subgroups {
                    if group.worlds.count == 1 && batchOptions.allowHeterogeneousCSR {
                        coalescedWorlds.append(group.worlds[0])
                        continue
                    }
                    if group.worlds.count == 1 {
                        try appendMultiWorldSpec(worlds: group.worlds, kind: bucket.kind)
                        continue
                    }
                    let bucketIndex = buildSpecs.count
                    for (localIdx, userWorld) in group.worlds.enumerated() {
                        worldMap[userWorld] = (bucketIndex, localIdx)
                    }
                    let firstPacked = group.packed[0]
                    let floatsDiffer = group.packed.dropFirst().contains {
                        $0.buffers[.sceneFloats] != firstPacked.buffers[.sceneFloats]
                    }
                    let perWorldFloats: [Data]? = floatsDiffer
                        ? group.packed.map {
                            $0.buffers[.sceneFloats]?.initial ?? Data(count: $0.buffers[.sceneFloats]?.size ?? 0)
                        }
                        : nil
                    var perWorldInit: [ColoredBuffer: [Data]] = [:]
                    for key in [ColoredBuffer.poses, .twists, .articulations] {
                        let differs = group.packed.dropFirst().contains {
                            $0.buffers[key] != firstPacked.buffers[key]
                        }
                        if differs {
                            perWorldInit[key] = group.packed.map {
                                $0.buffers[key]?.initial ?? Data(count: $0.buffers[key]?.size ?? 0)
                            }
                        }
                    }
                    let sharedSDF = try cachedMeshSDF(for: firstPacked)
                    var mergedScene = firstPacked
                    if let maxCell = group.packed.compactMap({ $0.constants["F_GRID_CELL"] }).max() {
                        mergedScene.constants["F_GRID_CELL"] = maxCell
                    }
                    let countD = Double(group.packed.count)
                    for axis in ["F_GRID_X", "F_GRID_Y", "F_GRID_Z"] {
                        let sum = group.packed.reduce(0.0) { $0 + ($1.constants[axis] ?? 0.0) }
                        mergedScene.constants[axis] = sum / countD
                    }
                    let gravitiesDiffer = group.packed.dropFirst().contains { $0.gravity != firstPacked.gravity }
                    let perWorldGravity: [SIMD3<Float>]? = gravitiesDiffer ? group.packed.map(\.gravity) : nil
                    buildSpecs.append(BucketBuildSpec(
                        bucketIndex: bucketIndex,
                        kind: bucket.kind,
                        worldIndices: group.worlds,
                        packedScene: mergedScene,
                        batchWorlds: group.worlds.count,
                        sharedMeshSDF: sharedSDF,
                        perWorldSceneFloats: perWorldFloats,
                        perWorldInitialBuffers: perWorldInit.isEmpty ? nil : perWorldInit,
                        perWorldGravity: perWorldGravity,
                        localBodies: nil,
                        isMultiWorld: false))
                }
            } else if !bucket.isPureHomogeneous {
                coalescedWorlds.append(contentsOf: worlds)
            } else {
                try appendMultiWorldSpec(worlds: worlds, kind: bucket.kind)
            }
        }
        if !coalescedWorlds.isEmpty {
            try appendMultiWorldSpec(worlds: coalescedWorlds, kind: .heterogeneousCSR)
        }

        // Stage 2: Create parallel command queue pool & per-bucket done events.
        let poolSize = max(1, min(buildSpecs.count, 8))
        var qPool: [MTLCommandQueue] = [queue]
        for qIdx in 1..<poolSize {
            if let extra = device.makeCommandQueue() {
                extra.label = "steel colored batched worker \(qIdx)"
                if #available(macOS 26.0, iOS 26.0, *), let ctx = sharedSparse as? MetalSparseContext {
                    ctx.attach(to: extra)
                }
                qPool.append(extra)
            }
        }
        var doneEvents: [MTLEvent] = []
        doneEvents.reserveCapacity(buildSpecs.count)
        for i in 0..<buildSpecs.count {
            guard let ev = device.makeEvent() else {
                throw ColoredSolverError.device("no Metal event for colored bucket \(i)")
            }
            ev.label = "steel colored bucket \(i) done"
            doneEvents.append(ev)
        }
        self.bucketQueues = qPool
        self.bucketDoneEvents = doneEvents

        // Stage 3: Compile & allocate all ColoredSolver buckets in parallel across CPU cores!
        let bucketCount = buildSpecs.count
        let builtResults = UnsafeMutablePointer<Result<ColoredSolver, Error>?>.allocate(capacity: bucketCount)
        builtResults.initialize(repeating: nil, count: bucketCount)
        defer {
            builtResults.deinitialize(count: bucketCount)
            builtResults.deallocate()
        }
        if bucketCount <= 1 {
            for i in 0..<bucketCount {
                let spec = buildSpecs[i]
                do {
                    let solver = try ColoredSolver(
                        scene: spec.packedScene,
                        device: device,
                        keepsGPUWarm: keepsGPUWarm,
                        batchWorlds: spec.batchWorlds,
                        sharedQueue: qPool[i % qPool.count],
                        sharedSparseContext: sharedSparse,
                        sharedMeshSDFBuffers: spec.sharedMeshSDF,
                        perWorldSceneFloats: spec.perWorldSceneFloats,
                        perWorldInitialBuffers: spec.perWorldInitialBuffers)
                    if let gravities = spec.perWorldGravity {
                        try solver.setWorldGravity(gravities)
                    }
                    builtResults[i] = .success(solver)
                } catch {
                    builtResults[i] = .failure(error)
                }
            }
        } else {
            DispatchQueue.concurrentPerform(iterations: bucketCount) { i in
                let spec = buildSpecs[i]
                do {
                    let solver = try ColoredSolver(
                        scene: spec.packedScene,
                        device: device,
                        keepsGPUWarm: keepsGPUWarm,
                        batchWorlds: spec.batchWorlds,
                        sharedQueue: qPool[i % qPool.count],
                        sharedSparseContext: sharedSparse,
                        sharedMeshSDFBuffers: spec.sharedMeshSDF,
                        perWorldSceneFloats: spec.perWorldSceneFloats,
                        perWorldInitialBuffers: spec.perWorldInitialBuffers)
                    if let gravities = spec.perWorldGravity {
                        try solver.setWorldGravity(gravities)
                    }
                    builtResults[i] = .success(solver)
                } catch {
                    builtResults[i] = .failure(error)
                }
            }
        }

        var builtBuckets: [ColoredSolver] = []
        var builtInfos: [ColoredBucketInfo] = []
        var builtLocalBodyIndices: [[[Int]]?] = []
        builtBuckets.reserveCapacity(bucketCount)
        builtInfos.reserveCapacity(bucketCount)
        builtLocalBodyIndices.reserveCapacity(bucketCount)
        for i in 0..<bucketCount {
            let spec = buildSpecs[i]
            let solver = try builtResults[i]!.get()
            let usesWorldHash = spec.isMultiWorld
                && solver.scene.constants["SPARSE_FILTERS"] == 1
                && (solver.scene.constants["LOCAL_WORLDS"] ?? 1) > 1
                && solver.scene.constants["PAIR_CELL_MASKS"] == 0
            builtInfos.append(ColoredBucketInfo(
                bucketIndex: spec.bucketIndex,
                kind: spec.kind,
                worldIndices: spec.worldIndices,
                batchWorlds: solver.batchWorlds,
                logicalWorlds: solver.logicalWorlds,
                usesPerWorldSceneFloats: solver.perWorldSceneFloats,
                usesWorldHashedBroadphase: usesWorldHash,
                usesSparseScratch: solver.usesSparseScratch))
            builtBuckets.append(solver)
            builtLocalBodyIndices.append(spec.localBodies)
        }

        self.buckets = builtBuckets
        self.bucketInfos = builtInfos
        self.bucketLocalBodyIndices = builtLocalBodyIndices
        self.worldBucketMap = worldMap
        self.distinctMeshSDFUploads = meshCache.count
        self.totalMeshSDFBucketRefs = meshRefs
    }

    /// Encodes and commits one frame for every bucket. When multiple buckets exist, executes
    /// buckets concurrently across a pool of `MTLCommandQueue`s synchronized by `MTLEvent`s and
    /// returns a lightweight completion command buffer that completes once all buckets finish.
    @discardableResult
    public func step() throws -> MTLCommandBuffer {
        let useParallel = buckets.count > 1
            && bucketQueues.count > 1
            && ProcessInfo.processInfo.environment["STEEL_BATCH_SERIAL_QUEUES"] != "1"
        if !useParallel {
            guard let commandBuffer = queue.makeCommandBuffer() else {
                throw ColoredSolverError.device("no command buffer")
            }
            commandBuffer.label = "steel colored batched frame"
            for bucket in buckets {
                try bucket.ensureSparseScratchMapped(for: commandBuffer)
            }
            guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
                throw ColoredSolverError.device("no compute command encoder")
            }
            encoder.label = "steel colored batched"
            for (i, bucket) in buckets.enumerated() {
                encoder.pushDebugGroup("colored bucket \(i)")
                try bucket.encodeFrame(into: commandBuffer, encoder: encoder, syncSparseEvent: false)
                encoder.popDebugGroup()
            }
            encoder.endEncoding()
            commandBuffer.commit()
            return commandBuffer
        }

        // Map any lazy sparse scratch pages across all buckets, then flush ONE sparse event.
        for bucket in buckets {
            try bucket.ensureSparseScratchPagesMapped()
        }
        var sparseWaitVal: UInt64? = nil
        if #available(macOS 26.0, iOS 26.0, *), let ctx = sparseContext as? MetalSparseContext {
            sparseWaitVal = ctx.flushPendingMappings()
        }

        stepEventGen += 1
        let gen = stepEventGen
        for (i, bucket) in buckets.enumerated() {
            let q = bucketQueues[i % bucketQueues.count]
            guard let cmd = q.makeCommandBuffer() else {
                throw ColoredSolverError.device("no command buffer for colored bucket \(i)")
            }
            cmd.label = "steel colored bucket \(i)"
            if #available(macOS 26.0, iOS 26.0, *),
               let sv = sparseWaitVal,
               let ctx = sparseContext as? MetalSparseContext
            {
                cmd.encodeWaitForEvent(ctx.sparseEvent, value: sv)
            }
            try bucket.encodeFrame(into: cmd, encoder: nil, useExternalQueueHeaps: true, syncSparseEvent: false)
            cmd.encodeSignalEvent(bucketDoneEvents[i], value: gen)
            cmd.commit()
        }

        guard let joinCmd = queue.makeCommandBuffer() else {
            throw ColoredSolverError.device("no completion command buffer")
        }
        joinCmd.label = "steel colored batched join"
        for i in buckets.indices {
            joinCmd.encodeWaitForEvent(bucketDoneEvents[i], value: gen)
        }
        joinCmd.commit()
        return joinCmd
    }

    /// Waits for all in-flight work across buckets by syncing the shared queue.
    public func waitUntilIdle() {
        for bucket in buckets {
            bucket.waitUntilIdle()
        }
    }

    /// Checks capacity overflow on every bucket.
    public func checkCapacity() throws {
        for bucket in buckets {
            try bucket.checkCapacity()
        }
    }

    /// Resets every bucket back to its initial state.
    public func reset() {
        for bucket in buckets {
            bucket.reset()
        }
    }

    /// Releases physical sparse scratch pages across all buckets back to the shared heap pool.
    public func releaseSparseScratch() {
        for bucket in buckets {
            bucket.releaseSparseScratch()
        }
    }

    /// Returns the 8-float-per-body pose records `(com.xyz, _, q.xyzw)` for original user world `world`.
    public func bodyPoses(world userWorld: Int) -> [Float] {
        precondition((0..<worldCount).contains(userWorld))
        let mapping = worldBucketMap[userWorld]
        let bucket = buckets[mapping.bucket]
        if let localBodyMap = bucketLocalBodyIndices[mapping.bucket] {
            let all = bucket.bodyPoses(world: 0)
            let bodyIds = localBodyMap[mapping.localWorld]
            var out: [Float] = []
            out.reserveCapacity(bodyIds.count * 8)
            for b in bodyIds {
                let base = b * 8
                out.append(contentsOf: all[base..<(base + 8)])
            }
            return out
        }
        return bucket.bodyPoses(world: mapping.localWorld)
    }

    private static func localBodyIndicesByWorld(packed: ColoredPackedScene, worldCount: Int) -> [[Int]] {
        var result = [[Int]](repeating: [], count: worldCount)
        let owners = packed.bodyWorlds
        if owners.count == packed.bodyCount {
            for b in 0..<packed.bodyCount {
                let w = owners[b]
                if w >= 0 && w < worldCount {
                    result[w].append(b)
                }
            }
        } else if worldCount == 1 {
            result[0] = Array(0..<packed.bodyCount)
        }
        return result
    }
}

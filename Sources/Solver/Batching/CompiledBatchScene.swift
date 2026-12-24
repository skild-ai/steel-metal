// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Collision
import Scene
import Utils

/// A compiled heterogeneous multi-world batch partitioned into optimal execution buckets by
/// `SteelWorldBatchPlanner`:
/// - Pure homogeneous dynamics buckets (preserving all specialized Metal fast paths, including
///   L1 parametric variation and decoupled multi-asset convex/MeshSDF collision).
/// - Size/capability-tiered native heterogeneous CSR buckets for coalesced long-tail worlds.
public struct CompiledBatchScene {
    public struct CompiledBucket {
        public let planBucket: SteelBatchPlan.Bucket
        public var compiled: CompiledScene
        public var index: Int { planBucket.index }
        public var sourceWorlds: [Int] { planBucket.sourceWorlds }
        public var worldCount: Int { planBucket.worldCount }
        public var isPureHomogeneous: Bool { planBucket.isPureHomogeneous }
    }

    public let plan: SteelBatchPlan
    public var buckets: [CompiledBucket]
    public let dt: Double
    public let substeps: Int
    public let options: SteelOptions
    public let solveMode: SteelSolveMode
    public let articulatedContactResponse: SteelArticulatedContactResponse
    public let issues: [SceneCompileIssue]

    /// User-order per-world CSR offsets derived from the compiled Steel models (length `worldCount + 1`).
    public let worldCoordStart: [Int]
    public let worldDofStart: [Int]
    public let worldBodyStart: [Int]
    public let worldArticulationStart: [Int]

    public var worldCount: Int { plan.worldCount }
    public var totalCoords: Int { worldCoordStart[worldCount] }
    public var totalDofs: Int { worldDofStart[worldCount] }
    public var totalBodies: Int { worldBodyStart[worldCount] }
    public var totalArticulations: Int { worldArticulationStart[worldCount] }

    public var configuration: SteelSolverConfiguration {
        SteelSolverConfiguration(solveMode: solveMode, articulatedContactResponse: articulatedContactResponse)
    }

    /// True when all worlds sit in a single pure homogeneous bucket in identity order.
    public var isSingleIdentityBucket: Bool {
        plan.isSingleHomogeneousBucket && buckets.count == 1
    }

    /// Construct a GPU-resident batched solver sharing ONE `MTLCommandQueue`, ONE Metal 4
    /// `MetalSparseContext` / `MetalSparseHeapPool`, and ONE `SharedCollisionAssetStore` across
    /// all buckets.
    public func makeResidentSolver(
        device: MTLDevice? = nil,
        configuration: SteelSolverConfiguration? = nil,
        capacity: SteelCapacity? = nil,
        failurePolicy: SteelResidentFailurePolicy = .strict,
        maxPairsPerBody: Int = RigidContactBinding.defaultMaxPairsPerBody,
        maxContactPairsPerBody: Int = 12,
        broadPhase: RigidBroadPhase = .automatic,
        reuseStationaryContacts: Bool = false
    ) throws -> SteelBatchedResidentSolver {
        try SteelBatchedResidentSolver(
            compiled: self,
            device: device,
            configuration: configuration,
            capacity: capacity,
            failurePolicy: failurePolicy,
            maxPairsPerBody: maxPairsPerBody,
            maxContactPairsPerBody: maxContactPairsPerBody,
            broadPhase: broadPhase,
            reuseStationaryContacts: reuseStationaryContacts)
    }
}

extension SceneCompiler {
    /// Compile an arbitrary homogeneous or heterogeneous `SceneDescription` into an optimally
    /// grouped `CompiledBatchScene`.
    ///
    /// - Homogeneous scenes (and L1-parametric or multi-object scenes sharing one dynamics topology)
    ///   collapse into a single Pure Homogeneous Bucket with zero batching overhead.
    /// - Multi-prototype scenes (e.g., $K$ robots/tasks repeated $M_k$ times) form $K$ Pure Buckets
    ///   sharing geometry assets, Metal 4 sparse heaps, and one `MTLCommandBuffer`.
    /// - High-diversity long-tail worlds ($M_k < \text{pureBucketThreshold}$) coalesce into
    ///   size/capability-tiered native heterogeneous CSR buckets when `batchOptions.allowHeterogeneousCSR` is true.
    public static func compileBatched(
        _ description: SceneDescription,
        options: SceneCompileOptions = SceneCompileOptions(),
        batchOptions: SteelBatchOptions = SteelBatchOptions()
    ) throws -> CompiledBatchScene {
        let plan = try SteelWorldBatchPlanner.plan(
            description, compileOptions: options, batchOptions: batchOptions)
        var compiledBuckets: [CompiledBatchScene.CompiledBucket] = []
        var allIssues: [SceneCompileIssue] = []

        if plan.buckets.count <= 1 {
            compiledBuckets.reserveCapacity(plan.buckets.count)
            for bucket in plan.buckets {
                let subDescription = try description.subset(worlds: bucket.sourceWorlds)
                var bucketOptions = options
                bucketOptions.sourceWorld = nil
                bucketOptions.contacts = bucket.contactSource
                bucketOptions.allowPerWorldColliders = true
                bucketOptions.allowHeterogeneousWorlds = !bucket.isPureHomogeneous
                let compiled = try compile(subDescription, options: bucketOptions)
                allIssues.append(contentsOf: compiled.issues)
                compiledBuckets.append(.init(planBucket: bucket, compiled: compiled))
            }
        } else {
            let count = plan.buckets.count
            let results = UnsafeMutablePointer<Result<CompiledBatchScene.CompiledBucket, Error>?>.allocate(capacity: count)
            results.initialize(repeating: nil, count: count)
            defer {
                results.deinitialize(count: count)
                results.deallocate()
            }
            DispatchQueue.concurrentPerform(iterations: count) { i in
                let bucket = plan.buckets[i]
                do {
                    let subDescription = try description.subset(worlds: bucket.sourceWorlds)
                    var bucketOptions = options
                    bucketOptions.sourceWorld = nil
                    bucketOptions.contacts = bucket.contactSource
                    bucketOptions.allowPerWorldColliders = true
                    bucketOptions.allowHeterogeneousWorlds = !bucket.isPureHomogeneous
                    let compiled = try compile(subDescription, options: bucketOptions)
                    results[i] = .success(.init(planBucket: bucket, compiled: compiled))
                } catch {
                    results[i] = .failure(error)
                }
            }
            compiledBuckets.reserveCapacity(count)
            for i in 0..<count {
                let entry = try results[i]!.get()
                allIssues.append(contentsOf: entry.compiled.issues)
                compiledBuckets.append(entry)
            }
        }

        // Compute exact compiled user-order CSR starts from each bucket's SteelModel.
        let W = plan.worldCount
        var coordCounts = [Int](repeating: 0, count: W)
        var dofCounts = [Int](repeating: 0, count: W)
        var bodyCounts = [Int](repeating: 0, count: W)
        var artCounts = [Int](repeating: 0, count: W)
        for bucket in compiledBuckets {
            let m = bucket.compiled.model
            for (lw, uw) in bucket.sourceWorlds.enumerated() {
                coordCounts[uw] = Int(m.worldCoordStart[lw + 1] - m.worldCoordStart[lw])
                dofCounts[uw] = Int(m.worldDofStart[lw + 1] - m.worldDofStart[lw])
                bodyCounts[uw] = Int(m.worldBodyStart[lw + 1] - m.worldBodyStart[lw])
                artCounts[uw] = Int(m.worldArticulationStart[lw + 1] - m.worldArticulationStart[lw])
            }
        }
        var worldCoordStart = [0], worldDofStart = [0], worldBodyStart = [0], worldArtStart = [0]
        worldCoordStart.reserveCapacity(W + 1)
        worldDofStart.reserveCapacity(W + 1)
        worldBodyStart.reserveCapacity(W + 1)
        worldArtStart.reserveCapacity(W + 1)
        for w in 0..<W {
            worldCoordStart.append(worldCoordStart[w] + coordCounts[w])
            worldDofStart.append(worldDofStart[w] + dofCounts[w])
            worldBodyStart.append(worldBodyStart[w] + bodyCounts[w])
            worldArtStart.append(worldArtStart[w] + artCounts[w])
        }

        let first = compiledBuckets[0].compiled
        return CompiledBatchScene(
            plan: plan,
            buckets: compiledBuckets,
            dt: first.dt,
            substeps: first.substeps,
            options: first.options,
            solveMode: first.solveMode,
            articulatedContactResponse: first.articulatedContactResponse,
            issues: allIssues,
            worldCoordStart: worldCoordStart,
            worldDofStart: worldDofStart,
            worldBodyStart: worldBodyStart,
            worldArticulationStart: worldArtStart)
    }
}

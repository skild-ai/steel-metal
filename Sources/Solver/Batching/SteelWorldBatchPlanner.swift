// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Scene

/// Controls how `SteelWorldBatchPlanner` partitions heterogeneous worlds into pure homogeneous
/// dynamics buckets vs size/capability-tiered heterogeneous CSR buckets.
public struct SteelBatchOptions: Sendable, Equatable {
    /// Minimum multiplicity of an exact dynamics equivalence class to earn its own dedicated
    /// Pure Homogeneous Bucket. Below this threshold, long-tail worlds coalesce into
    /// compatibility-tiered native CSR buckets (`STEEL_HETEROGENEOUS_WORLDS` + `STEEL_COMPACT_ROWS`
    /// + `STEEL_SPARSE_MULTI`) when `allowHeterogeneousCSR` is true, avoiding fragmented GPU
    /// kernel-launch chains on Apple Silicon.
    public var pureBucketThreshold: Int = 24

    /// Soft upper bound on total execution buckets produced when coalescing long-tail worlds.
    public var maxBuckets: Int = 16

    /// When a pure dynamics equivalence class mixes worlds whose characteristic collider length
    /// scales differ by more than `scaleTierSplitRatio` (and each resulting sub-bucket still has
    /// at least `pureBucketThreshold` worlds), split by scale tier to keep broadphase cells tight.
    public var scaleTierSplitRatio: Double = 8.0

    /// When true, long-tail equivalence classes below `pureBucketThreshold` coalesce into
    /// size/capability-tiered native heterogeneous CSR buckets. When false, every equivalence
    /// class becomes its own pure homogeneous bucket.
    public var allowHeterogeneousCSR: Bool = true

    public init(
        pureBucketThreshold: Int = 24,
        maxBuckets: Int = 16,
        scaleTierSplitRatio: Double = 8.0,
        allowHeterogeneousCSR: Bool = true
    ) {
        self.pureBucketThreshold = max(1, pureBucketThreshold)
        self.maxBuckets = max(1, maxBuckets)
        self.scaleTierSplitRatio = max(2.0, scaleTierSplitRatio)
        self.allowHeterogeneousCSR = allowHeterogeneousCSR
    }
}

/// Canonical discrete fingerprint of one world's dynamics and constraint topology.
///
/// Strictly invariant to L1 domain-randomization parameters (masses, inertias, COMs, joint anchor
/// frames, axes, drive gains, effort/position/velocity limits, friction/restitution, gravity,
/// initial state) AND decoupled from producer collision geometry assets (convex hulls, MeshSDFs,
/// primitive sizes, and even variable compound-shape leaf counts).
public struct SteelWorldDynamicsSignature: Hashable, Sendable {
    /// Per articulation tree in the world:
    /// `[jointCount, dofCount, coordCount, isFreeRoot, isPrescribed, isCable, hasDahl, (jointType, parentLocal, linearDofs, jointDofs)...]`
    public let articulations: [[Int32]]
    /// Per loop closure in the world: `[localBodyA, localBodyB, closureKind, isCable, isBreakable, enabled]`
    public let closures: [[Int32]]
    /// Per mimic constraint in the world: `[followerLocalDof, leaderLocalDof]`
    public let mimics: [[Int32]]
    /// Shader-affecting feature flags (limits, friction, drives, cables, angular, adhesion, torsion, etc.).
    public let featureBits: UInt32
    /// Only populated when `contactSource == .builtIn` (shape kind per body + body exclusions).
    /// Empty under `.producer`, keeping multi-object hull/MeshSDF RL in one Pure Dynamics Bucket.
    public let builtInShapeKinds: [Int32]
    public let builtInExclusions: [UInt64]
    public let builtInStaticExclusions: [UInt64]
    /// Deterministic 64-bit FNV-1a hash of the canonical signature.
    public let hash64: UInt64

    public let totalBodies: Int
    public let totalJoints: Int
    public let totalCoords: Int
    public let totalDofs: Int
    public let maxArticulationDofs: Int

    public init(
        articulations: [[Int32]],
        closures: [[Int32]],
        mimics: [[Int32]],
        featureBits: UInt32,
        builtInShapeKinds: [Int32],
        builtInExclusions: [UInt64],
        builtInStaticExclusions: [UInt64],
        totalBodies: Int,
        totalJoints: Int,
        totalCoords: Int,
        totalDofs: Int,
        maxArticulationDofs: Int
    ) {
        self.articulations = articulations
        self.closures = closures
        self.mimics = mimics
        self.featureBits = featureBits
        self.builtInShapeKinds = builtInShapeKinds
        self.builtInExclusions = builtInExclusions
        self.builtInStaticExclusions = builtInStaticExclusions
        self.totalBodies = totalBodies
        self.totalJoints = totalJoints
        self.totalCoords = totalCoords
        self.totalDofs = totalDofs
        self.maxArticulationDofs = maxArticulationDofs

        var h: UInt64 = 1469598103934665603
        @inline(__always) func mix(_ v: UInt64) {
            h ^= v
            h &*= 1099511628211
        }
        mix(UInt64(articulations.count))
        for art in articulations {
            mix(UInt64(art.count))
            for w in art { mix(UInt64(UInt32(bitPattern: w))) }
        }
        mix(UInt64(closures.count))
        for c in closures {
            for w in c { mix(UInt64(UInt32(bitPattern: w))) }
        }
        mix(UInt64(mimics.count))
        for m in mimics {
            for w in m { mix(UInt64(UInt32(bitPattern: w))) }
        }
        mix(UInt64(featureBits))
        mix(UInt64(builtInShapeKinds.count))
        for s in builtInShapeKinds { mix(UInt64(UInt32(bitPattern: s))) }
        for e in builtInExclusions { mix(e) }
        for e in builtInStaticExclusions { mix(e) }
        self.hash64 = h
    }

    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.hash64 == rhs.hash64
            && lhs.featureBits == rhs.featureBits
            && lhs.totalDofs == rhs.totalDofs
            && lhs.totalBodies == rhs.totalBodies
            && lhs.articulations == rhs.articulations
            && lhs.closures == rhs.closures
            && lhs.mimics == rhs.mimics
            && lhs.builtInShapeKinds == rhs.builtInShapeKinds
            && lhs.builtInExclusions == rhs.builtInExclusions
            && lhs.builtInStaticExclusions == rhs.builtInStaticExclusions
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(hash64)
    }
}

/// Per-world collision characteristics used to decide shape-mapping mode and broadphase scale tiers.
public struct SteelWorldCollisionMeta: Sendable, Equatable {
    /// Local colliding shape count in this world (excluding global shared static shapes).
    public let localCollidingShapeCount: Int
    /// Local body owner index (`0..<worldBodies`, or `-1` for world-local static) per colliding shape.
    public let shapeOwnerLayout: [Int32]
    /// Collision groups per local colliding shape.
    public let shapeGroupLayout: [Int32]
    /// Normalized intra-world excluded collider pairs `(min, max)` in local colliding-shape numbering.
    public let localExcludedPairs: [UInt64]
    public let hasConvexHulls: Bool
    public let hasMeshSDF: Bool
    public let hasCompoundBodies: Bool
    public let hasInfinitePlane: Bool
    public let medianDynamicRadius: Double
    public let maxDynamicRadius: Double
    /// Coarse log-scale tier (`floor(log2(max(medianRadius, 1e-3)) / 2)`), ~4x per tier.
    public let scaleTier: Int

    /// True when two worlds share an identical colliding-shape-to-body ownership & filter layout,
    /// allowing compact template-local `contactBodyOfShape` even if hulls/MeshSDFs/sizes differ.
    public func hasCompatibleShapeTable(with other: Self) -> Bool {
        localCollidingShapeCount == other.localCollidingShapeCount
            && shapeOwnerLayout == other.shapeOwnerLayout
            && shapeGroupLayout == other.shapeGroupLayout
            && localExcludedPairs == other.localExcludedPairs
    }
}

/// Classification of global (`world == -1`) entities discovered in a multi-world `SceneDescription`.
public struct SteelGlobalEntitySummary: Sendable, Equatable {
    public let sharedStaticShapeIndices: [Int]
    public let mirroredKinematicBodyIndices: [Int]
    public let responsiveGlobalBodyIndices: [Int]
    public var hasResponsiveGlobals: Bool { !responsiveGlobalBodyIndices.isEmpty }
}

/// Complete heterogeneous batching plan partitioning `worldCount` worlds into optimal execution buckets.
public struct SteelBatchPlan: Sendable {
    public enum ShapeMappingMode: Sendable, Equatable {
        /// Compact replica-local `contactBodyOfShape` (`0..<shapesPerWorld`).
        case templateLocal
        /// Global per-collider `contactBodyOfShape` (`0..<totalColliders` -> global Steel body index),
        /// supporting variable compound-shape leaf counts across worlds inside a Pure Dynamics Bucket
        /// or a Heterogeneous CSR Bucket.
        case globalPerCollider
    }

    public enum BucketKind: Sendable, Equatable {
        /// Structurally identical dynamics worlds (L1 continuous parameters and multi-asset hulls/MeshSDFs allowed).
        case pureHomogeneous(shapeMapping: ShapeMappingMode)
        /// Coalesced long-tail worlds running on the native heterogeneous CSR solver + compacted sparse rows.
        case heterogeneousCSR
    }

    public struct Bucket: Sendable {
        public let index: Int
        public let kind: BucketKind
        /// Original user world indices belonging to this bucket, sorted for optimal SIMD/wave coherency.
        public let sourceWorlds: [Int]
        public let contactSource: SceneContactSource
        public let dynamicsSignature: SteelWorldDynamicsSignature?
        public let maxArticulationDofs: Int
        public let maxWorldDofs: Int
        public let scaleTier: Int
        public let hasCables: Bool
        public let hasClosures: Bool
        public let hasPrescribedMotion: Bool

        public var worldCount: Int { sourceWorlds.count }
        public var isPureHomogeneous: Bool {
            if case .pureHomogeneous = kind { return true }
            return false
        }
    }

    public let worldCount: Int
    public let buckets: [Bucket]
    /// `bucketOfWorld[userWorld] = (bucketIndex, localWorldIndexInsideBucket)`.
    public let bucketOfWorld: [(bucket: Int, localWorld: Int)]
    /// Per-world CSR offsets in original user world order (length `worldCount + 1`).
    public let worldBodyStart: [Int]
    public let worldJointStart: [Int]
    public let worldCoordStart: [Int]
    public let worldDofStart: [Int]
    public let worldArticulationStart: [Int]
    public let signatures: [SteelWorldDynamicsSignature]
    public let collisionMeta: [SteelWorldCollisionMeta]
    public let globalEntities: SteelGlobalEntitySummary
    public let resolvedContactSource: SceneContactSource

    /// True when all worlds collapsed into a single pure homogeneous bucket in identity order.
    public var isSingleHomogeneousBucket: Bool {
        buckets.count == 1
            && buckets[0].isPureHomogeneous
            && buckets[0].sourceWorlds.elementsEqual(0..<worldCount)
    }

    /// Number of distinct dynamics equivalence classes discovered before long-tail coalescing.
    public var distinctDynamicsClassCount: Int {
        Set(signatures).count
    }
}

/// First-principles heterogeneous world batch planner.
public enum SteelWorldBatchPlanner {
    private struct FeatureBits {
        static let scalarLimits: UInt32 = 1 << 0
        static let velocityLimits: UInt32 = 1 << 1
        static let jointFriction: UInt32 = 1 << 2
        static let jointFrictionLoad: UInt32 = 1 << 3
        static let activeDrives: UInt32 = 1 << 4
        static let passiveMaterial: UInt32 = 1 << 5
        static let scaledGravity: UInt32 = 1 << 6
        static let angularFriction: UInt32 = 1 << 7
        static let adhesion: UInt32 = 1 << 8
        static let torsion: UInt32 = 1 << 9
        static let cables: UInt32 = 1 << 10
        static let prescribed: UInt32 = 1 << 11
        static let mimicStar: UInt32 = 1 << 12
        static let generalD6: UInt32 = 1 << 13
        static let breakableClosure: UInt32 = 1 << 14
        static let closureRotors: UInt32 = 1 << 15
    }

    private struct CoalesceTierKey: Hashable {
        let contactSource: Int
        let hasCables: Bool
        let hasClosures: Bool
        let hasPrescribed: Bool
        /// Separates wide trees (`> 64` DOFs) from `<= 64`-DOF trees that share threadgroup
        /// Cholesky & multi-topology sparse mass factorization seamlessly inside one CSR bucket.
        let isWideArticulation: Bool
    }

    /// Analyze `description` and produce an optimal `SteelBatchPlan`.
    public static func plan(
        _ description: SceneDescription,
        compileOptions: SceneCompileOptions = SceneCompileOptions(),
        batchOptions: SteelBatchOptions = SteelBatchOptions()
    ) throws -> SteelBatchPlan {
        do { try description.validate() } catch let error as SceneDescriptionError {
            throw SceneCompileError.unsupported(.init(.malformed, error.path, error.message))
        }
        let d = description.resolvingPassthroughBodies()
        let W = d.worldCount
        guard W > 0 else {
            throw SceneCompileError.unsupported(.init(.worlds, "worldCount", "must be at least 1"))
        }

        // 1. Classify global (`world == -1`) entities.
        let globalBodies = Set(d.bodies.indices.filter { d.bodies[$0].world < 0 })
        let freeRoots = Set(d.joints.filter { $0.parent == nil && $0.kind == .free && !$0.isLoopClosure }.map(\.child))
        let interior = Set(d.joints.compactMap(\.parent))
        var mirroredGlobals = Set<Int>()
        var responsiveGlobals = Set<Int>()
        for b in globalBodies {
            let standalonePrescribed =
                d.bodies[b].passthrough != nil
                || (d.bodies[b].kinematic && freeRoots.contains(b) && !interior.contains(b))
            if standalonePrescribed {
                mirroredGlobals.insert(b)
            } else {
                responsiveGlobals.insert(b)
            }
        }
        if !responsiveGlobals.isEmpty {
            var changed = true
            while changed {
                changed = false
                for j in d.joints where !j.isLoopClosure {
                    if let p = j.parent {
                        let pr = responsiveGlobals.contains(p), cr = responsiveGlobals.contains(j.child)
                        if pr != cr {
                            if globalBodies.contains(p) { responsiveGlobals.insert(p); mirroredGlobals.remove(p); changed = true }
                            if globalBodies.contains(j.child) { responsiveGlobals.insert(j.child); mirroredGlobals.remove(j.child); changed = true }
                        }
                    }
                }
            }
        }
        let sharedStaticShapes = d.shapes.indices.filter { d.shapes[$0].body == nil && (d.shapes[$0].world ?? -1) < 0 }
        let globalSummary = SteelGlobalEntitySummary(
            sharedStaticShapeIndices: sharedStaticShapes,
            mirroredKinematicBodyIndices: mirroredGlobals.sorted(),
            responsiveGlobalBodyIndices: responsiveGlobals.sorted())

        // 2. Resolve contact source across the multi-world scene.
        let contactSource = resolveContactSource(d, options: compileOptions)

        // 3. Build per-world tree topology, signatures, and collision metadata in O(N).
        let (signatures, collisionMeta, worldArtCounts) = try analyzeWorlds(
            d,
            contactSource: contactSource,
            mirroredGlobals: mirroredGlobals,
            responsiveGlobals: responsiveGlobals)

        // 4. User-order CSR offsets.
        var worldBodyStart = [0], worldJointStart = [0], worldCoordStart = [0], worldDofStart = [0], worldArtStart = [0]
        worldBodyStart.reserveCapacity(W + 1)
        worldJointStart.reserveCapacity(W + 1)
        worldCoordStart.reserveCapacity(W + 1)
        worldDofStart.reserveCapacity(W + 1)
        worldArtStart.reserveCapacity(W + 1)
        for w in 0..<W {
            let sig = signatures[w]
            worldBodyStart.append(worldBodyStart[w] + sig.totalBodies)
            worldJointStart.append(worldJointStart[w] + sig.totalJoints)
            worldCoordStart.append(worldCoordStart[w] + sig.totalCoords)
            worldDofStart.append(worldDofStart[w] + sig.totalDofs)
            worldArtStart.append(worldArtStart[w] + worldArtCounts[w])
        }

        // 5. Group worlds into exact DynamicsSignature equivalence classes (preserving first-seen class order).
        var classOrder: [SteelWorldDynamicsSignature] = []
        var classMembers: [SteelWorldDynamicsSignature: [Int]] = [:]
        for w in 0..<W {
            let sig = signatures[w]
            if classMembers[sig] == nil {
                classOrder.append(sig)
                classMembers[sig] = [w]
            } else {
                classMembers[sig]!.append(w)
            }
        }

        // 6. Partition classes into Pure Homogeneous Buckets vs Long-Tail Coalesced CSR Buckets.
        var rawBuckets: [(kind: SteelBatchPlan.BucketKind, worlds: [Int], sig: SteelWorldDynamicsSignature?)] = []

        if classOrder.count == 1 {
            // Fast path: every world shares identical dynamics topology!
            let worlds = Array(0..<W)
            let mapping = shapeMappingMode(for: worlds, meta: collisionMeta, contactSource: contactSource)
            rawBuckets.append((.pureHomogeneous(shapeMapping: mapping), worlds, classOrder[0]))
        } else {
            let keepAllPure = !batchOptions.allowHeterogeneousCSR

            var longTailWorlds: [Int] = []
            for sig in classOrder {
                let members = classMembers[sig]!
                if keepAllPure || members.count >= batchOptions.pureBucketThreshold {
                    // Optionally split pure class by collider scale tier if length scales span > ratio.
                    let splits = splitByScaleTierIfBeneficial(
                        members, meta: collisionMeta, options: batchOptions)
                    for subWorlds in splits {
                        let mapping = shapeMappingMode(for: subWorlds, meta: collisionMeta, contactSource: contactSource)
                        rawBuckets.append((.pureHomogeneous(shapeMapping: mapping), subWorlds, sig))
                    }
                } else {
                    longTailWorlds.append(contentsOf: members)
                }
            }

            if !longTailWorlds.isEmpty {
                // Coalesce long-tail worlds into size- & capability-tiered Heterogeneous CSR Buckets.
                var tierOrder: [CoalesceTierKey] = []
                var tierWorlds: [CoalesceTierKey: [Int]] = [:]
                for w in longTailWorlds {
                    let sig = signatures[w]
                    let key = CoalesceTierKey(
                        contactSource: contactSource == .builtIn ? 0 : 1,
                        hasCables: (sig.featureBits & FeatureBits.cables) != 0,
                        hasClosures: !sig.closures.isEmpty,
                        hasPrescribed: (sig.featureBits & FeatureBits.prescribed) != 0,
                        isWideArticulation: sig.maxArticulationDofs > 64)
                    if tierWorlds[key] == nil {
                        tierOrder.append(key)
                        tierWorlds[key] = [w]
                    } else {
                        tierWorlds[key]!.append(w)
                    }
                }

                // Merge tiers if total bucket count exceeds maxBuckets.
                let budget = max(1, batchOptions.maxBuckets - rawBuckets.count)
                var mergedTiers: [(key: CoalesceTierKey, worlds: [Int])] = tierOrder.map { ($0, tierWorlds[$0]!) }
                while mergedTiers.count > budget {
                    // Merge the two smallest compatible tiers (same contactSource / cables / closures / prescribed).
                    var bestPair: (Int, Int)?
                    var bestScore = Int.max
                    for i in 0..<mergedTiers.count {
                        for j in (i + 1)..<mergedTiers.count {
                            let ki = mergedTiers[i].key, kj = mergedTiers[j].key
                            guard ki.contactSource == kj.contactSource,
                                  ki.hasCables == kj.hasCables,
                                  ki.hasClosures == kj.hasClosures,
                                  ki.hasPrescribed == kj.hasPrescribed
                            else { continue }
                            let wideDiff = (ki.isWideArticulation != kj.isWideArticulation) ? 16 : 0
                            let sizePenalty = mergedTiers[i].worlds.count + mergedTiers[j].worlds.count
                            let score = wideDiff * 1024 + sizePenalty
                            if score < bestScore {
                                bestScore = score
                                bestPair = (i, j)
                            }
                        }
                    }
                    guard let (i, j) = bestPair else { break }
                    mergedTiers[i].worlds.append(contentsOf: mergedTiers[j].worlds)
                    mergedTiers.remove(at: j)
                }

                for tier in mergedTiers {
                    // Check if a coalesced tier actually ended up with only 1 dynamics signature!
                    let firstSig = signatures[tier.worlds[0]]
                    if tier.worlds.allSatisfy({ signatures[$0] == firstSig }) {
                        let mapping = shapeMappingMode(for: tier.worlds, meta: collisionMeta, contactSource: contactSource)
                        rawBuckets.append((.pureHomogeneous(shapeMapping: mapping), tier.worlds, firstSig))
                    } else {
                        // Sort heterogeneous worlds by (signature hash, world DOFs descending, body count descending)
                        // to maximize SIMD-group & wave coherency on Apple Silicon.
                        let sorted = tier.worlds.sorted { a, b in
                            let sa = signatures[a], sb = signatures[b]
                            if sa.hash64 != sb.hash64 { return sa.hash64 < sb.hash64 }
                            if sa.totalDofs != sb.totalDofs { return sa.totalDofs > sb.totalDofs }
                            if sa.totalBodies != sb.totalBodies { return sa.totalBodies > sb.totalBodies }
                            return a < b
                        }
                        rawBuckets.append((.heterogeneousCSR, sorted, nil))
                    }
                }
            }
        }

        // 7. Assemble final buckets and bidirectional permutation maps.
        var buckets: [SteelBatchPlan.Bucket] = []
        buckets.reserveCapacity(rawBuckets.count)
        var bucketOfWorld = [(bucket: Int, localWorld: Int)](repeating: (-1, -1), count: W)
        for (bIdx, entry) in rawBuckets.enumerated() {
            var maxArtDofs = 0, maxWorldDofs = 0
            var hasCables = false, hasClosures = false, hasPrescribed = false
            for (localIdx, w) in entry.worlds.enumerated() {
                bucketOfWorld[w] = (bIdx, localIdx)
                let sig = signatures[w]
                maxArtDofs = max(maxArtDofs, sig.maxArticulationDofs)
                maxWorldDofs = max(maxWorldDofs, sig.totalDofs)
                if (sig.featureBits & FeatureBits.cables) != 0 { hasCables = true }
                if !sig.closures.isEmpty { hasClosures = true }
                if (sig.featureBits & FeatureBits.prescribed) != 0 { hasPrescribed = true }
            }
            let representativeScaleTier = collisionMeta[entry.worlds[0]].scaleTier
            buckets.append(SteelBatchPlan.Bucket(
                index: bIdx,
                kind: entry.kind,
                sourceWorlds: entry.worlds,
                contactSource: contactSource,
                dynamicsSignature: entry.sig,
                maxArticulationDofs: maxArtDofs,
                maxWorldDofs: maxWorldDofs,
                scaleTier: representativeScaleTier,
                hasCables: hasCables,
                hasClosures: hasClosures,
                hasPrescribedMotion: hasPrescribed))
        }

        return SteelBatchPlan(
            worldCount: W,
            buckets: buckets,
            bucketOfWorld: bucketOfWorld,
            worldBodyStart: worldBodyStart,
            worldJointStart: worldJointStart,
            worldCoordStart: worldCoordStart,
            worldDofStart: worldDofStart,
            worldArticulationStart: worldArtStart,
            signatures: signatures,
            collisionMeta: collisionMeta,
            globalEntities: globalSummary,
            resolvedContactSource: contactSource)
    }

    // MARK: - Helpers

    private static func blockDofsTier(_ maxArtDofs: Int) -> Int {
        var tier = 8
        while tier < maxArtDofs && tier < 256 { tier *= 2 }
        return tier
    }

    private static func worldDofsTier(_ worldDofs: Int) -> Int {
        if worldDofs <= 32 { return 32 }
        if worldDofs <= 64 { return 64 }
        if worldDofs <= 256 { return 256 }
        if worldDofs <= 1024 { return 1024 }
        return 4096
    }

    private static func shapeMappingMode(
        for worlds: [Int],
        meta: [SteelWorldCollisionMeta],
        contactSource: SceneContactSource
    ) -> SteelBatchPlan.ShapeMappingMode {
        guard contactSource == .producer, worlds.count > 1 else { return .templateLocal }
        let first = meta[worlds[0]]
        for w in worlds.dropFirst() {
            if !first.hasCompatibleShapeTable(with: meta[w]) {
                return .globalPerCollider
            }
        }
        return .templateLocal
    }

    private static func splitByScaleTierIfBeneficial(
        _ worlds: [Int],
        meta: [SteelWorldCollisionMeta],
        options: SteelBatchOptions
    ) -> [[Int]] {
        guard worlds.count >= 2 * options.pureBucketThreshold else { return [worlds] }
        let radii = worlds.map { meta[$0].medianDynamicRadius }.filter { $0 > 0 }
        guard let minR = radii.min(), let maxR = radii.max(), maxR > minR * options.scaleTierSplitRatio else {
            return [worlds]
        }
        var byTier: [Int: [Int]] = [:]
        var tierOrder: [Int] = []
        for w in worlds {
            let t = meta[w].scaleTier
            if byTier[t] == nil {
                tierOrder.append(t)
                byTier[t] = [w]
            } else {
                byTier[t]!.append(w)
            }
        }
        let groups = tierOrder.map { byTier[$0]! }
        guard groups.count > 1, groups.allSatisfy({ $0.count >= options.pureBucketThreshold }) else {
            return [worlds]
        }
        return groups
    }

    /// Resolve whether the scene uses `.builtIn` or `.producer` contacts without assuming uniform worlds.
    private static func resolveContactSource(
        _ d: SceneDescription, options: SceneCompileOptions
    ) -> SceneContactSource {
        switch options.contacts {
        case .builtIn: return .builtIn
        case .producer: return .producer
        case .automatic:
            var shapesPerBody = [Int: Int]()
            var shapedBodiesPerWorld = [Int](repeating: 0, count: d.worldCount)
            var activePlaneCountPerWorld = [Int](repeating: 0, count: d.worldCount)
            var sharedPlanes = 0
            var firstPlaneKey: (Double, Double, Double, Double, Double)? = nil
            for s in d.shapes where s.collisionGroup != 0 {
                if s.surfaceMargin != 0 || s.gap < 0 { return .producer }
                if let b = s.body {
                    shapesPerBody[b, default: 0] += 1
                    if shapesPerBody[b]! > 1 { return .producer }
                    let bw = d.bodies[b].world
                    if bw >= 0 { shapedBodiesPerWorld[bw] += 1 }
                    if s.pose != .identity { return .producer }
                    switch s.geometry {
                    case .sphere, .box, .capsule: break
                    default: return .producer
                    }
                } else {
                    switch s.geometry {
                    case .plane:
                        if s.pose != .identity { return .producer }
                        let planeKey = (
                            s.material.friction, s.material.restitution, s.gap,
                            s.adhesion, s.minTorsionalPatchRadius
                        )
                        if let first = firstPlaneKey, first != planeKey { return .producer }
                        firstPlaneKey = planeKey
                        if let sw = s.world, sw >= 0 {
                            activePlaneCountPerWorld[sw] += 1
                        } else {
                            sharedPlanes += 1
                        }
                    case .sphere, .box, .capsule:
                        // Static primitives are supported in built-in only when shared across worlds.
                        if let sw = s.world, sw >= 0 { return .producer }
                    default:
                        return .producer
                    }
                }
            }
            if shapedBodiesPerWorld.contains(where: { $0 > CompileBuilder.builtInMaxShapedBodies }) {
                return .producer
            }
            let planeCoverage = activePlaneCountPerWorld.map { $0 + sharedPlanes }
            if sharedPlanes > 1 || planeCoverage.contains(where: { $0 > 1 }) {
                return .producer
            }
            if let first = planeCoverage.first, planeCoverage.dropFirst().contains(where: { $0 != first }) {
                return .producer
            }
            if d.shapes.contains(where: { $0.collisionGroup != 1 && $0.collisionGroup != 0 }) {
                return .producer
            }
            if !d.excludedShapePairs.isEmpty {
                // Any shape filter involving a ground plane requires the producer.
                let planes = Set(d.shapes.indices.filter { d.shapes[$0].body == nil && d.shapes[$0].geometry == .plane })
                if d.excludedShapePairs.contains(where: { planes.contains($0.a) || planes.contains($0.b) }) {
                    return .producer
                }
            }
            return .builtIn
        }
    }

    private static func analyzeWorlds(
        _ d: SceneDescription,
        contactSource: SceneContactSource,
        mirroredGlobals: Set<Int>,
        responsiveGlobals: Set<Int>
    ) throws -> ([SteelWorldDynamicsSignature], [SteelWorldCollisionMeta], [Int]) {
        let W = d.worldCount

        // Map child body -> tree joint index; collect loops.
        var jointOfChild: [Int: Int] = [:]
        var loopsByWorld = [[Int]](repeating: [], count: W)
        for (j, joint) in d.joints.enumerated() {
            if joint.isLoopClosure {
                let bw = d.bodies[joint.child].world
                let targetWorld = bw < 0 ? 0 : bw
                if (0..<W).contains(targetWorld) { loopsByWorld[targetWorld].append(j) }
            } else {
                jointOfChild[joint.child] = j
            }
        }

        // Group non-loop joints into rooted trees (preserving description order just like CompileTopology).
        var rootOf: [Int: Int] = [:]
        func findRoot(_ j: Int) -> Int {
            if let r = rootOf[j] { return r }
            var chain: [Int] = []
            var cur = j
            while true {
                if let r = rootOf[cur] {
                    chain.forEach { rootOf[$0] = r }
                    return r
                }
                chain.append(cur)
                guard let parent = d.joints[cur].parent, let next = jointOfChild[parent] else {
                    chain.forEach { rootOf[$0] = cur }
                    return cur
                }
                if chain.contains(next) {
                    chain.forEach { rootOf[$0] = cur }
                    return cur
                }
                cur = next
            }
        }
        var treeMembers: [Int: [Int]] = [:]
        for j in d.joints.indices where !d.joints[j].isLoopClosure {
            treeMembers[findRoot(j), default: []].append(j)
        }
        var orderedTreesByWorld = [[[Int]]](repeating: [], count: W)
        for rootJoint in treeMembers.keys.sorted() {
            var pending = treeMembers[rootJoint] ?? []
            var placed = Set<Int>()
            var ordered: [Int] = []
            while !pending.isEmpty {
                let ready = pending.filter { j in d.joints[j].parent.map { placed.contains($0) } ?? true }
                guard !ready.isEmpty else { break }
                for j in ready {
                    ordered.append(j)
                    placed.insert(d.joints[j].child)
                }
                pending.removeAll { ready.contains($0) }
            }
            guard let first = ordered.first else { continue }
            let rootChild = d.joints[first].child
            let bw = d.bodies[rootChild].world
            if bw >= 0 {
                orderedTreesByWorld[bw].append(ordered)
            } else if mirroredGlobals.contains(rootChild) {
                for w in 0..<W { orderedTreesByWorld[w].append(ordered) }
            } else if responsiveGlobals.contains(rootChild) {
                orderedTreesByWorld[0].append(ordered)
            }
        }

        // Pre-index shapes by body and local static world.
        var shapesByBody = [[Int]](repeating: [], count: d.bodies.count)
        var localStaticShapesByWorld = [[Int]](repeating: [], count: W)
        for (si, s) in d.shapes.enumerated() {
            if let b = s.body {
                shapesByBody[b].append(si)
            } else if let sw = s.world, (0..<W).contains(sw) {
                localStaticShapesByWorld[sw].append(si)
            }
        }

        // Pre-index mimics by world.
        var mimicsByWorld = [[(follower: Int, leader: Int)]](repeating: [], count: W)
        for (j, joint) in d.joints.enumerated() {
            guard let m = joint.mimic else { continue }
            let bw = d.bodies[joint.child].world
            let tw = bw < 0 ? 0 : bw
            if (0..<W).contains(tw) { mimicsByWorld[tw].append((j, m.leader)) }
        }
        for m in d.mimicConstraints {
            let bw = d.bodies[d.joints[m.follower].child].world
            let tw = bw < 0 ? 0 : bw
            if (0..<W).contains(tw) { mimicsByWorld[tw].append((m.follower, m.relationship.leader)) }
        }

        var signatures: [SteelWorldDynamicsSignature] = []
        signatures.reserveCapacity(W)
        var metas: [SteelWorldCollisionMeta] = []
        metas.reserveCapacity(W)
        var artCounts = [Int](repeating: 0, count: W)

        for w in 0..<W {
            let trees = orderedTreesByWorld[w]
            artCounts[w] = trees.count
            var localBodyOfScene: [Int: Int32] = [:]
            var localDofStartOfJoint: [Int: Int32] = [:]
            var artSigs: [[Int32]] = []
            artSigs.reserveCapacity(trees.count)
            var featureBits: UInt32 = 0
            var totalBodies = 0
            var totalJoints = 0
            var totalCoords = 0
            var totalDofs = 0
            var maxArtDofs = 0

            for tree in trees {
                var treeBodyLocal: [Int: Int32] = [:]
                var artDofs = 0
                var artCoords = 0
                var artPrescribed = true
                var artIsCable = false
                var artHasDahl = false
                var isFreeRoot = false
                var jointsEncoded: [Int32] = []
                jointsEncoded.reserveCapacity(tree.count * 4)

                for (k, j) in tree.enumerated() {
                    let joint = d.joints[j]
                    let parentLocal: Int32 = joint.parent.flatMap { treeBodyLocal[$0] } ?? -1
                    treeBodyLocal[joint.child] = Int32(k)
                    let worldBodyIdx = Int32(totalBodies)
                    localBodyOfScene[joint.child] = worldBodyIdx
                    localDofStartOfJoint[j] = Int32(totalDofs)

                    let (typeCode, linearDofs) = canonicalJointType(joint.kind)
                    if k == 0 && typeCode == SteelJointType.free.rawValue { isFreeRoot = true }
                    if typeCode == SteelJointType.cable.rawValue {
                        artIsCable = true
                        featureBits |= FeatureBits.cables
                        if joint.dahlEpsMax > 0 && joint.dahlTau > 0 { artHasDahl = true }
                    }
                    if typeCode == SteelJointType.d6.rawValue {
                        featureBits |= FeatureBits.generalD6
                    }

                    let body = d.bodies[joint.child]
                    if !body.kinematic { artPrescribed = false }
                    if body.kinematic { featureBits |= FeatureBits.prescribed }
                    if !body.affectedByGravity { featureBits |= FeatureBits.scaledGravity }

                    let scalar = typeCode == SteelJointType.revolute.rawValue || typeCode == SteelJointType.prismatic.rawValue
                    for dof in joint.dofs {
                        if scalar && (dof.lower.isFinite || dof.upper.isFinite) { featureBits |= FeatureBits.scalarLimits }
                        if let vl = dof.velocityLimit, vl > 0 && vl.isFinite { featureBits |= FeatureBits.velocityLimits }
                        if dof.friction > 0 { featureBits |= FeatureBits.jointFriction }
                        if dof.frictionLoadCoefficient > 0 { featureBits |= FeatureBits.jointFrictionLoad }
                        if let drive = dof.drive, drive.stiffness > 0 || drive.damping > 0 { featureBits |= FeatureBits.activeDrives }
                        if dof.passiveStiffness > 0 || dof.passiveDamping > 0 { featureBits |= FeatureBits.passiveMaterial }
                    }

                    jointsEncoded.append(typeCode)
                    jointsEncoded.append(parentLocal)
                    jointsEncoded.append(Int32(linearDofs))
                    jointsEncoded.append(Int32(joint.dofs.count))

                    artDofs += joint.dofs.count
                    artCoords += joint.kind.coordinateCount
                    totalBodies += 1
                    totalJoints += 1
                    totalDofs += joint.dofs.count
                    totalCoords += joint.kind.coordinateCount
                }
                maxArtDofs = max(maxArtDofs, artDofs)
                var header: [Int32] = [
                    Int32(tree.count),
                    Int32(artDofs),
                    Int32(artCoords),
                    isFreeRoot ? 1 : 0,
                    artPrescribed ? 1 : 0,
                    artIsCable ? 1 : 0,
                    artHasDahl ? 1 : 0,
                ]
                header.append(contentsOf: jointsEncoded)
                artSigs.append(header)
            }

            // Closures in world w.
            var closureSigs: [[Int32]] = []
            for j in loopsByWorld[w] {
                let joint = d.joints[j]
                let a = joint.parent.flatMap { localBodyOfScene[$0] } ?? -1
                let b = localBodyOfScene[joint.child] ?? -1
                let (kindCode, _) = canonicalJointType(joint.kind)
                let isCable = kindCode == SteelJointType.cable.rawValue
                if isCable { featureBits |= FeatureBits.cables }
                if joint.dofs.contains(where: { $0.armature > 0 || $0.passiveDamping > 0 }) {
                    featureBits |= FeatureBits.closureRotors
                }
                closureSigs.append([a, b, kindCode, isCable ? 1 : 0, 0, joint.loopEnabled ? 1 : 0])
            }

            // Mimics in world w.
            var mimicSigs: [[Int32]] = []
            var dofDegree: [Int32: Int] = [:]
            for m in mimicsByWorld[w] {
                let fDof = localDofStartOfJoint[m.follower] ?? -1
                let lDof = localDofStartOfJoint[m.leader] ?? -1
                mimicSigs.append([fDof, lDof])
                if fDof >= 0 { dofDegree[fDof, default: 0] += 1 }
                if lDof >= 0 { dofDegree[lDof, default: 0] += 1 }
            }
            if dofDegree.values.contains(where: { $0 >= 3 }) {
                featureBits |= FeatureBits.mimicStar
            }

            // Shapes and collision metadata in world w.
            var worldShapeIndices: [Int] = []
            var shapeOwnerLayout: [Int32] = []
            var shapeGroupLayout: [Int32] = []
            var localShapeIdxOfScene: [Int: Int] = [:]
            var hasHulls = false, hasMeshSDF = false, hasCompound = false, hasPlane = false
            var dynamicRadii: [Double] = []
            var builtInShapeKinds = [Int32](repeating: 0, count: contactSource == .builtIn ? totalBodies : 0)

            for (sceneBody, localBody) in localBodyOfScene.sorted(by: { $0.value < $1.value }) {
                let bShapes = shapesByBody[sceneBody].filter { d.shapes[$0].collisionGroup != 0 }
                if bShapes.count > 1 { hasCompound = true }
                for si in bShapes {
                    let s = d.shapes[si]
                    localShapeIdxOfScene[si] = worldShapeIndices.count
                    worldShapeIndices.append(si)
                    shapeOwnerLayout.append(localBody)
                    shapeGroupLayout.append(Int32(clamping: s.collisionGroup))
                    if s.adhesion > 0 { featureBits |= FeatureBits.adhesion }
                    if s.minTorsionalPatchRadius != 0 { featureBits |= FeatureBits.torsion }
                    if s.material.torsionalFriction > 0 || s.material.rollingFriction > 0 || (s.material.contactDimension ?? 0) >= 4 {
                        featureBits |= FeatureBits.angularFriction
                    }
                    switch s.geometry {
                    case .convexHull: hasHulls = true
                    case .meshSDF: hasMeshSDF = true
                    case .plane: hasPlane = true
                    default: break
                    }
                    if !d.bodies[sceneBody].kinematic {
                        let r = s.geometry.patchRadius
                        if r.isFinite && r > 0 { dynamicRadii.append(r) }
                    }
                    if contactSource == .builtIn {
                        builtInShapeKinds[Int(localBody)] = builtInKindCode(s.geometry)
                    }
                }
            }
            for si in localStaticShapesByWorld[w] where d.shapes[si].collisionGroup != 0 {
                let s = d.shapes[si]
                localShapeIdxOfScene[si] = worldShapeIndices.count
                worldShapeIndices.append(si)
                shapeOwnerLayout.append(-1)
                shapeGroupLayout.append(Int32(clamping: s.collisionGroup))
                if s.adhesion > 0 { featureBits |= FeatureBits.adhesion }
                if s.minTorsionalPatchRadius != 0 { featureBits |= FeatureBits.torsion }
                switch s.geometry {
                case .convexHull: hasHulls = true
                case .meshSDF: hasMeshSDF = true
                case .plane: hasPlane = true
                default: break
                }
            }

            var localExcludedPairs: [UInt64] = []
            var builtInExclusions: [UInt64] = []
            if !d.excludedShapePairs.isEmpty {
                for pair in d.excludedShapePairs {
                    if let la = localShapeIdxOfScene[pair.a], let lb = localShapeIdxOfScene[pair.b] {
                        let lo = UInt64(min(la, lb)), hi = UInt64(max(la, lb))
                        localExcludedPairs.append((lo << 32) | hi)
                        if contactSource == .builtIn {
                            let ba = shapeOwnerLayout[la], bb = shapeOwnerLayout[lb]
                            if ba >= 0 && bb >= 0 && ba != bb {
                                let blo = UInt64(min(ba, bb)), bhi = UInt64(max(ba, bb))
                                builtInExclusions.append((blo << 32) | bhi)
                            }
                        }
                    }
                }
                localExcludedPairs.sort()
                builtInExclusions.sort()
            }

            let sortedRadii = dynamicRadii.sorted()
            let medianR = sortedRadii.isEmpty ? 0.25 : sortedRadii[sortedRadii.count / 2]
            let maxR = sortedRadii.last ?? 0.25
            let tier = Int(floor(log2(max(medianR, 1e-3)) / 2.0))

            signatures.append(SteelWorldDynamicsSignature(
                articulations: artSigs,
                closures: closureSigs,
                mimics: mimicSigs,
                featureBits: featureBits,
                builtInShapeKinds: builtInShapeKinds,
                builtInExclusions: builtInExclusions,
                builtInStaticExclusions: [],
                totalBodies: totalBodies,
                totalJoints: totalJoints,
                totalCoords: totalCoords,
                totalDofs: totalDofs,
                maxArticulationDofs: maxArtDofs))
            metas.append(SteelWorldCollisionMeta(
                localCollidingShapeCount: worldShapeIndices.count,
                shapeOwnerLayout: shapeOwnerLayout,
                shapeGroupLayout: shapeGroupLayout,
                localExcludedPairs: localExcludedPairs,
                hasConvexHulls: hasHulls,
                hasMeshSDF: hasMeshSDF,
                hasCompoundBodies: hasCompound,
                hasInfinitePlane: hasPlane,
                medianDynamicRadius: medianR,
                maxDynamicRadius: maxR,
                scaleTier: tier))
        }

        return (signatures, metas, artCounts)
    }

    private static func canonicalJointType(_ kind: SceneDescription.Joint.Kind) -> (Int32, Int) {
        switch kind {
        case .prismatic: return (SteelJointType.prismatic.rawValue, 0)
        case .revolute: return (SteelJointType.revolute.rawValue, 0)
        case .ball: return (SteelJointType.ball.rawValue, 0)
        case .fixed: return (SteelJointType.fixed.rawValue, 0)
        case .free: return (SteelJointType.free.rawValue, 0)
        case .distance: return (-1, 0)
        case let .d6(linear, angular):
            switch (linear, angular) {
            case (0, 0): return (SteelJointType.fixed.rawValue, 0)
            case (1, 0): return (SteelJointType.prismatic.rawValue, 0)
            case (0, 1): return (SteelJointType.revolute.rawValue, 0)
            default: return (SteelJointType.d6.rawValue, linear)
            }
        case let .cable(linear, _):
            return (SteelJointType.cable.rawValue, linear)
        }
    }

    private static func builtInKindCode(_ geometry: SceneDescription.Geometry) -> Int32 {
        switch geometry {
        case .sphere: return 1
        case .box: return 2
        case .capsule: return 3
        default: return 0
        }
    }
}

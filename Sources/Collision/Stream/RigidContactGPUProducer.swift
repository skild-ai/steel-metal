// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import Scene

/// Metal producer of the solver contact stream: spatial-hash broad phase
/// (with a hierarchy for compound bodies), analytic and support-mapped
/// narrow phase, and export to `RigidContactMetalBatch` /
/// `RigidContactMetalStream`, all on the GPU.
///
/// One producer holds one collision scene. Batched simulations put every
/// world's bodies in that scene and map colliders to `(shape, world)` with
/// `configureRigidContactExport`; colliders of different worlds never pair.
/// The producer keeps no temporal solver state (no warm starts, no
/// persistent manifolds): every detection is a pure function of the
/// published poses and velocities.
///
/// Ported from the collision-only path of avbd-metal's `GPUSolver`.
public final class RigidContactGPUProducer: RigidContactMetalProducer, RigidContactMaterialEditing, RigidPredictiveContactProducer {
    public enum ProducerError: Error, CustomStringConvertible, Equatable {
        case noDevice
        case allocationFailed(String)
        case shaderCompile(String)
        case kernelMissing(String)
        case commandBufferUnavailable
        case commandEncoderUnavailable
        case invalidEncoding(String)
        case commandFailed(String)
        /// More broad-phase pairs were demanded than the producer holds.
        case pairCapacity(required: Int, capacity: Int)
        /// More pairs have contacts than the stream holds (`maxContactPairsPerBody`).
        case contactPairCapacity(required: Int, capacity: Int)
        case crossWorldPair(Int)
        /// A world demanded more pairs than `worldPairCapacity`.
        case worldPairCapacity(world: Int, demand: Int, capacity: Int)
        case invalidBodyPose(index: Int)

        public var description: String {
            switch self {
            case .noDevice: return "no Metal device"
            case .allocationFailed(let what): return "Metal allocation failed: \(what)"
            case .shaderCompile(let message): return "collision shaders failed to compile: \(message)"
            case .kernelMissing(let name): return "collision kernel \(name) is missing"
            case .commandBufferUnavailable: return "could not create a command buffer"
            case .commandEncoderUnavailable: return "could not create a command encoder"
            case .invalidEncoding(let message): return "invalid contact encoding: \(message)"
            case .commandFailed(let message): return "contact detection failed on the GPU: \(message)"
            case let .pairCapacity(required, capacity):
                return "\(required) candidate pairs exceed the capacity \(capacity) (maxPairsPerBody)"
            case let .contactPairCapacity(required, capacity):
                return "\(required) pairs with contacts exceed the collision producer capacity \(capacity)"
            case .crossWorldPair(let pair): return "contact pair \(pair) joins two worlds"
            case let .worldPairCapacity(world, demand, capacity):
                return "world \(world) demanded \(demand) contact pairs, capacity \(capacity)"
            case .invalidBodyPose(let index): return "invalid pose for body \(index)"
            }
        }
    }

    public let device: MTLDevice
    let queue: MTLCommandQueue
    private let contactSlotsPerPair: Int
    private let overflowRowCapacity: Int
    private var library: CollisionShaderLibrary
    /// Active custom Metal narrow-phase specialization, if any.
    public private(set) var customNarrowPhase: RigidContactCustomNarrowPhase?
    private var scene: PhysicsScene
    private var policy: CollisionPairPolicy
    private var layout: ContactExportLayout
    package let hasPortalHulls: Bool
    private var convex: ConvexGPUUpload
    private var hierarchy: RigidBroadphaseHierarchy?

    public let bodyCount: Int
    public let colliderCount: Int
    /// Broad-phase pair (and exported pair) capacity.
    public let pairCapacity: Int
    /// Pairs with contacts the stream holds; `pairCapacity` is the broad phase's candidates.
    public let contactPairCapacity: Int
    /// Active mapped contact-pair prefix (`<= contactPairCapacity`) when backed by Metal 4 sparse buffers.
    public private(set) var mappedContactPairCapacity: Int
    /// Active mapped extra-contact-row prefix (`<= overflowRowCapacity`) when backed by Metal 4 sparse buffers.
    public private(set) var mappedOverflowRowCapacity: Int
    private var sparseContextStorage: AnyObject?
    /// Exposed for sharing one `MetalSparseContext` across solver and collision producers.
    package var sparseContext: AnyObject? { sparseContextStorage }
    /// Exposed for sharing one `MTLCommandQueue` across solver and collision producers.
    package var commandQueue: MTLCommandQueue { queue }

    /// Optional shared asset store + scene registration handle for zero-copy hull & MeshSDF sharing.
    package struct SharedAssetsBinding {
        package let store: SharedCollisionAssetStore
        package let sceneTag: Int
        package init(store: SharedCollisionAssetStore, sceneTag: Int) {
            self.store = store
            self.sceneTag = sceneTag
        }
    }
    private var sparseContactEntries: [(buffer: AnyObject, bytesPerPair: Int)] = []
    private var sparseOverflowEntry: AnyObject?
    private var sparseRowStreamEntries: [(buffer: AnyObject, bytesPerRow: Int)] = []
    /// Whether any pair with a cooked hull can collide; otherwise the convex
    /// narrow-phase kernel is never dispatched.
    public private(set) var hasPotentialHullPair: Bool
    /// Speculative look-ahead of the query, seconds: contacts are kept when
    /// the gap closes within this time at the published velocities (capped).
    public var timeStep: Float
    /// Optional per-world pair budget. A world exceeding it sets
    /// `RigidContactBatchFailure.worldCapacity` in the batch header (the
    /// solver then rejects the batch) and is reported by the host APIs.
    public var worldPairCapacity: Int?
    /// When true, a world over `worldPairCapacity` is flagged in the
    /// per-world failure buffer (`worldFailures`, one UInt32 per world)
    /// instead of failing the whole batch: the consumer drops that world's
    /// pairs and reports it (`SteelResidentSolver` does). Host APIs still
    /// throw `worldPairCapacity`. Enabled by
    /// `rigidContactWorldFailures(worlds:)`.
    public private(set) var isolatesWorldFailures = false

    // Body state (shared with the solver through prepareRigidMotionTarget).
    private let posLin, posAng, velLin, velAng: MTLBuffer
    // Colliders.
    private let colliderOwner, shapeType, shapeBuffer, colliderLocalPosition, colliderLocalRotation: MTLBuffer
    private let colliderFriction, colliderRestitution: MTLBuffer
    // The pair narrow phase's shapes and hulls (PairGeometryUpload).
    private let pairRecords, pairColliderHulls, pairHulls, pairHullBounds, pairHullEdges, pairVertices, pairPlanes,
        pairFaces, pairFaceVertices, pairEdges, pairVertAdjRanges, pairVertAdjNeighbors: MTLBuffer
    private let meshSDFBuffers: [MTLBuffer]
    private let meshChunkScratch: MTLBuffer?
    private let meshChunkMaxPairs: Int
    private let meshChunkCount: Int
    private let hasConvexHulls: Bool
    private let hasPrimitiveColliders: Bool
    // Broad phase.
    private var fixedPairHeader: MTLBuffer?
    // bp_plane_schedule compacts 128 candidates per tile in a single threadgroup.
    // Limit it to 32 tiles before falling back to the spatial grid.
    private static let maxPlaneSchedulePairs = 4096
    private var planeSchedule: (pairs: MTLBuffer, count: Int)?
    /// Number of topology-allowed pairs sent to the narrow phase when the
    /// configured replica layout fits the requested precomputed schedule.
    public var precomputedPairCount: Int? {
        fixedPairHeader.map { Int($0.contents().load(as: UInt32.self)) }
    }
    private var items: MTLBuffer
    private var itemCount: Int
    private var hashedIdx, globalIdx: MTLBuffer
    /// The globals again, the shared ones and then each world's, and where each list is.
    private var worldGlobals, globalRanges: MTLBuffer
    private var numHashed = 0, numGlobals = 0
    private var cellSize: Float = 1
    private let gridHashSize: Int
    private let cellCount, cellStart: MTLBuffer
    private var cellItems, cellItemsSorted, itemCellSlot, itemCellCoordinate: MTLBuffer
    private var pairScanCount, pairScanStart: MTLBuffer
    private let pairs: MTLBuffer
    private let bodyExclusions, shapeExclusions: MTLBuffer
    private var proxyPairs, bvhNodes, proxyLeaves: MTLBuffer
    private var proxyPairCapacity: Int
    private var scanBlockSums: MTLBuffer
    private let scanTotal, scanMetadata: MTLBuffer
    // Narrow phase and export.
    private let counters, dispatchArgs, manifoldOfPair: MTLBuffer
    private var manifolds: MTLBuffer
    private let manifoldOverflow, pairExtraStarts: MTLBuffer
    /// The extra contact rows' place in the stream: each candidate's rows and their scan in
    /// candidate order, so the order is a function of the state (nil without extra rows).
    private let orderedExtraRows: (count: MTLBuffer, start: MTLBuffer, total: MTLBuffer)?
    private let records, materials, pairContactCounts, pairShapes, pairFeatures, pairWorlds, header: MTLBuffer
    private var shapeIdentities, worldOrigins, worldPairDemand, worldFailures: MTLBuffer

    private struct StationaryCache {
        var prevManifolds: MTLBuffer
        var prevPosLin: MTLBuffer
        var prevPosAng: MTLBuffer
        var bodyStationary: MTLBuffer
        var state: MTLBuffer
        var hashKeyX: MTLBuffer
        var hashKeyY: MTLBuffer
        var hashSlots: MTLBuffer
        var hashSize: Int
        var lastGravity: SIMD3<Float>
        var needsReset: Bool
    }
    private var stationaryCache: StationaryCache?
    /// Whether primitive and convex pairs between stationary bodies reuse cached manifolds
    /// from the previous detection (meshes always run fresh).
    public private(set) var reuseStationaryContacts: Bool = false

    private var encodedCommand: MTLCommandBuffer?
    private var params = CollisionParamsGPU()

    // MARK: - Construction

    /// - Parameters:
    ///   - maxPairsPerBody: candidate pairs (overlapping bounds) per enabled collider, at least
    ///     4096 in all. Dense or elongated scenes need more.
    ///   - contactPairBudget: aggregate manifold and export budget across all worlds.
    ///     Exceeding it fails the batch. Nil selects the collider-based estimate.
    ///   - maxContactPairsPerBody: pairs with contacts per enabled collider, at least 1024 in
    ///     all and never more than the candidates. Each has room for eight contacts; a
    ///     candidate without contacts takes none.
    ///   - filter: group rule and shape-pair filters on top of the scene's
    ///     own body exclusions.
    public convenience init(
        scene: PhysicsScene, device: MTLDevice? = nil, maxPairsPerBody: Int = 16,
        maxContactPairsPerBody: Int = 12, contactPairBudget: Int? = nil, filter: RigidCollisionFilter = RigidCollisionFilter(),
        reuseStationaryContacts: Bool = false,
        customNarrowPhase: RigidContactCustomNarrowPhase? = nil
    ) throws {
        try self.init(scene: scene, device: device, maxPairsPerBody: maxPairsPerBody,
                      maxContactPairsPerBody: maxContactPairsPerBody, contactPairBudget: contactPairBudget, filter: filter,
                      exportLayout: nil, reuseStationaryContacts: reuseStationaryContacts,
                      customNarrowPhase: customNarrowPhase)
    }

    init(scene: PhysicsScene, device: MTLDevice?, maxPairsPerBody: Int,
         maxContactPairsPerBody: Int, contactPairBudget: Int? = nil, filter: RigidCollisionFilter,
         exportLayout: ContactExportLayout?, reuseStationaryContacts: Bool = false,
         sharedQueue: MTLCommandQueue? = nil, sharedSparseContext: AnyObject? = nil,
         sharedAssets: SharedAssetsBinding? = nil,
         customNarrowPhase: RigidContactCustomNarrowPhase? = nil) throws {
        precondition(maxPairsPerBody > 0, "maxPairsPerBody must be positive")
        precondition(maxContactPairsPerBody > 0, "maxContactPairsPerBody must be positive")
        if let contactPairBudget, contactPairBudget <= 0 {
            throw ProducerError.invalidEncoding("contactPairBudget must be positive")
        }
        precondition(
            scene.settings.collisionMargin >= 0 && scene.settings.collisionMargin.isFinite,
            "collision margin must be finite and nonnegative")
        guard let device = device ?? MTLCreateSystemDefaultDevice() else { throw ProducerError.noDevice }
        let queue: MTLCommandQueue
        if let sharedQueue, sharedQueue.device.registryID == device.registryID {
            queue = sharedQueue
        } else if let created = device.makeCommandQueue() {
            queue = created
        } else {
            throw ProducerError.noDevice
        }
        try scene.validateCollisionGeometry()
        self.device = device
        self.queue = queue
        self.scene = scene
        let policy = try CollisionPairPolicy(scene: scene, filter: filter)
        let layout = ContactExportLayout.identity(colliderCount: scene.colliders.count)
        let registeredAssets = sharedAssets.flatMap { $0.store.registeredScene($0.sceneTag) }
        let convex = try registeredAssets?.convex ?? ConvexGPUUploadBuilder.makeConvexGPUUpload(scene: scene)
        let hierarchy = RigidBroadphaseHierarchy(scene: scene, convex: convex, policy: policy)
        self.policy = policy
        self.layout = layout
        self.convex = convex
        self.hierarchy = hierarchy
        var allocationPolicy = policy
        if let exportLayout { allocationPolicy.worlds = exportLayout.identities.map(\.world) }
        let enabled = scene.colliders.indices.filter {
            scene.colliders[$0].collisionEnabled && policy.participates($0)
        }
        let meshEnabled = enabled.contains { scene.colliders[$0].meshSDF != nil }
        bodyCount = scene.bodies.count
        colliderCount = scene.colliders.count
        timeStep = scene.settings.dt

        hasPotentialHullPair = Self.potentialHullPair(in: scene, convex: convex, enabled: enabled, policy: policy)
        // Small scenes are cheap; a saturated pair list would silently drop a
        // scheduling-dependent subset of pairs, so overflow fails instead.
        pairCapacity = max(4096, enabled.count * maxPairsPerBody)
        // An unordered collider pair can publish at most one manifold. Keep a
        // single slot for an empty scene so all Metal bindings remain valid.
        let possiblePairs = max(1, enabled.count * (enabled.count - 1) / 2)
        let autoContactPairs = max(1024, enabled.count * maxContactPairsPerBody)
        contactPairCapacity = min(pairCapacity, possiblePairs, contactPairBudget ?? autoContactPairs)
        let overflow = Self.meshContactBudget(scene: scene, policy: allocationPolicy, pairCapacity: contactPairCapacity)
        contactSlotsPerPair = overflow.maxContacts
        overflowRowCapacity = overflow.rows
        guard overflowRowCapacity <= Int(Int32.max) - contactPairCapacity * collisionConvexMaxContacts else {
            throw ProducerError.invalidEncoding("contact row arena exceeds Metal indexing")
        }
        self.customNarrowPhase = customNarrowPhase
        library = try CollisionShaderLibrary.shared(
            device: device, contactSlots: contactSlotsPerPair, predictive: scene.settings.speculativeContactGapMax != nil,
            meshSDF: meshEnabled, customNarrowPhase: customNarrowPhase)
        if library.pipeline(CollisionShaderLibrary.pairKernel).threadExecutionWidth != 32 {
            throw ProducerError.invalidEncoding("the pair narrow phase requires a 32-lane SIMD group")
        }
        if meshEnabled,
            library.pipeline("np_collide_mesh_sdf").threadExecutionWidth != 32 {
            throw ProducerError.invalidEncoding("mesh SDF collision requires a 32-lane SIMD group")
        }
        itemCount = hierarchy?.proxies.count ?? scene.colliders.count
        let gridItems = hierarchy?.proxies.count ?? enabled.count
        gridHashSize = Self.nextPowerOfTwo(max(64, 2 * max(1, gridItems)))
        // Pair expansion scans one entry per proxy pair, bounded by the
        // number of distinct proxy pairs.
        let proxyProduct = itemCount.multipliedReportingOverflow(by: max(0, itemCount - 1))
        proxyPairCapacity = max(
            1,
            min(
                pairCapacity,
                proxyProduct.overflow ? pairCapacity : proxyProduct.partialValue / 2))

        func buffer(_ length: Int, _ label: String) throws -> MTLBuffer {
            BufferLedger.record("producer \(label)", bytes: max(length, 16))
            guard let buffer = device.makeBuffer(length: max(length, 16), options: .storageModeShared) else {
                throw ProducerError.allocationFailed(label)
            }
            buffer.label = label
            memset(buffer.contents(), 0, buffer.length)
            return buffer
        }
        func array<T>(_ values: [T], _ label: String) throws -> MTLBuffer {
            let result = try buffer(values.count * MemoryLayout<T>.stride, label)
            values.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress { result.contents().copyMemory(from: base, byteCount: bytes.count) }
            }
            return result
        }

        // Bodies: w carries the dynamic flag the kernels test (1 dynamic, 0
        // static). Motion publishers must preserve it.
        posLin = try array(scene.bodies.map { SIMD4($0.position, $0.isDynamic ? 1 : 0) }, "positions")
        posAng = try array(scene.bodies.map { SIMD4($0.rotation.imag, $0.rotation.real) }, "rotations")
        velLin = try array(scene.bodies.map { SIMD4($0.velocity, 0) }, "linearVelocities")
        velAng = try array(scene.bodies.map { SIMD4($0.angularVelocity, 0) }, "angularVelocities")

        // Colliders.
        let radii = scene.colliders.indices.map { Self.radius(scene.colliders[$0], index: $0, convex: convex) }
        colliderOwner = try array(scene.colliders.map { UInt32($0.body) }, "colliderOwner")
        let colliderKinds = scene.colliders.indices.map { index -> UInt32 in
            Self.colliderKind(scene.colliders[index], hull: convex.colliderAssetIDs[index] != UInt32.max)
        }
        hasConvexHulls = enabled.contains {
            (colliderKinds[$0] & ~ColliderKindGPU.worldRoundAnchor) == ColliderKindGPU.hull
        }
        hasPrimitiveColliders = enabled.contains {
            let kind = colliderKinds[$0] & ~ColliderKindGPU.worldRoundAnchor
            return kind != ColliderKindGPU.hull && kind != ColliderKindGPU.meshSDF
        }
        shapeType = try array(colliderKinds, "colliderShapeType")
        shapeBuffer = try array(
            scene.colliders.indices.map { SIMD4(scene.colliders[$0].size, radii[$0]) },
            "colliderShape")
        colliderLocalPosition = try array(zip(convex.colliderLocalPositions, scene.colliders).map {
            SIMD4($0.0, $0.1.contactGap ?? scene.settings.collisionMargin / 2)
        }, "colliderLocalPosition")
        colliderLocalRotation = try array(
            scene.colliders.map {
                SIMD4($0.localRotation.imag, $0.localRotation.real)
            }, "colliderLocalRotation")
        colliderFriction = try array(scene.colliders.map { SIMD4($0.friction, $0.dynamicFriction, $0.surfaceMargin, $0.contactGap == nil ? 0 : 1) }, "colliderFriction")
        colliderRestitution = try array(scene.colliders.map(\.restitution), "colliderRestitution")
        if let sharedAssets, let registeredAssets, let sharedHulls = sharedAssets.store.hullBuffers,
           sharedAssets.store.device.registryID == device.registryID
        {
            hasPortalHulls = sharedHulls.hasPortalHulls
            pairRecords = try array(registeredAssets.pairShapes, "pair shape records")
            pairColliderHulls = try array(registeredAssets.pairColliderHulls, "pair collider hulls")
            pairHulls = sharedHulls.hulls
            pairHullBounds = sharedHulls.hullBounds
            pairHullEdges = sharedHulls.hullEdges
            pairVertices = sharedHulls.vertices
            pairPlanes = sharedHulls.facePlanes
            pairFaces = sharedHulls.faces
            pairFaceVertices = sharedHulls.faceVertices
            pairEdges = sharedHulls.edges
            pairVertAdjRanges = sharedHulls.vertAdjRanges
            pairVertAdjNeighbors = sharedHulls.vertAdjNeighbors
        } else {
            let pairGeometry = PairGeometryUpload(scene: scene, convex: convex)
            hasPortalHulls = pairGeometry.hulls.contains { $0.y > 16 }
            pairRecords = try array(pairGeometry.shapes, "pair shape records")
            pairColliderHulls = try array(pairGeometry.colliderHulls, "pair collider hulls")
            pairHulls = try array(pairGeometry.hulls, "pair hulls")
            pairHullBounds = try array(pairGeometry.hullBounds, "pair hull bounds")
            pairHullEdges = try array(pairGeometry.hullEdges, "pair hull edges")
            pairVertices = try array(pairGeometry.vertices, "pair hull vertices")
            pairPlanes = try array(pairGeometry.facePlanes, "pair hull face planes")
            pairFaces = try array(pairGeometry.faces, "pair hull faces")
            pairFaceVertices = try array(pairGeometry.faceVertices, "pair hull face loops")
            pairEdges = try array(pairGeometry.edges, "pair hull edge list")
            pairVertAdjRanges = try array(pairGeometry.vertAdjRanges, "pair hull vertex adjacency ranges")
            pairVertAdjNeighbors = try array(pairGeometry.vertAdjNeighbors, "pair hull vertex adjacency neighbors")
        }
        if meshEnabled {
            if let sharedAssets, let registeredAssets,
               let sharedGrids = sharedAssets.store.meshSDFDistancesBuffer,
               let sharedSamples = sharedAssets.store.meshSDFSamplesBuffer,
               sharedAssets.store.device.registryID == device.registryID
            {
                meshSDFBuffers = [
                    try array(registeredAssets.meshSDFHeaders, "mesh SDF collider headers"),
                    sharedGrids,
                    sharedSamples,
                ]
            } else {
                let sdf = try MeshSDFUpload(scene: scene)
                let grids = try buffer(sdf.distances.byteCount, "mesh SDF distance grids")
                sdf.distances.copy(to: .init(start: grids.contents(), count: grids.length))
                meshSDFBuffers = [
                    try array(sdf.colliders, "mesh SDF collider headers"),
                    grids,
                    try array(sdf.samples, "mesh SDF vertices, edges and triangles"),
                ]
            }
            let meshColliderCount = enabled.filter { scene.colliders[$0].meshSDF != nil }.count
            if meshColliderCount >= 2 {
                meshChunkCount = possiblePairs <= 4 ? 64 : (possiblePairs <= 16 ? 32 : 16)
                meshChunkMaxPairs = min(possiblePairs, pairCapacity, meshChunkCount >= 64 ? 16 : 64)
                let entries = 1 + meshChunkMaxPairs * meshChunkCount * collisionMaxContacts
                let scratch = try buffer(entries * MemoryLayout<SIMD2<UInt32>>.stride, "mesh SDF chunk scratch")
                scratch.contents().storeBytes(
                    of: SIMD2<UInt32>(UInt32(meshChunkMaxPairs), UInt32(meshChunkCount)),
                    as: SIMD2<UInt32>.self)
                meshChunkScratch = scratch
            } else {
                meshChunkCount = 1
                meshChunkMaxPairs = 0
                let scratch = try buffer(MemoryLayout<SIMD2<UInt32>>.stride, "mesh SDF chunk scratch")
                scratch.contents().storeBytes(of: SIMD2<UInt32>(0, 1), as: SIMD2<UInt32>.self)
                meshChunkScratch = scratch
            }
        } else {
            meshSDFBuffers = []
            meshChunkScratch = nil
            meshChunkMaxPairs = 0
            meshChunkCount = 1
        }

        // Broad phase.
        items = try buffer(max(1, itemCount) * MemoryLayout<BroadphaseItemGPU>.stride, "broadphaseItems")
        hashedIdx = try buffer(max(1, itemCount) * 4, "hashedItems")
        globalIdx = try buffer(max(1, itemCount) * 4, "globalItems")
        worldGlobals = try buffer(max(1, itemCount) * 4, "globalItemsByWorld")
        // Reserve enough world range slots even when heterogeneous batches include empty worlds.
        let initialRangeSlots = max(1, itemCount, exportLayout?.worldOrigins.count ?? 1) + 1
        globalRanges = try buffer(initialRangeSlots * 8, "globalItemRanges")
        cellCount = try buffer(gridHashSize * 4, "cellCount")
        cellStart = try buffer(gridHashSize * 4, "cellStart")
        cellItems = try buffer(max(1, itemCount) * 4, "cellItems")
        cellItemsSorted = try buffer(max(1, itemCount) * 4, "cellItemsSorted")
        itemCellSlot = try buffer(max(1, itemCount) * 8, "itemCellSlot")
        itemCellCoordinate = try buffer(max(1, itemCount) * 16, "itemCellCoordinate")
        // The export scans a flag per candidate pair in the same buffers.
        let pairScanCapacity =
            max(pairCapacity, hierarchy != nil ? max(proxyPairCapacity, itemCount) : itemCount)
        pairScanCount = try buffer(pairScanCapacity * 4, "pairScanCount")
        pairScanStart = try buffer(pairScanCapacity * 4, "pairScanStart")
        pairs = try buffer(pairCapacity * 8, "pairs")
        bodyExclusions = try array(policy.excludedBodyPairs, "bodyExclusions")
        shapeExclusions = try array(policy.excludedShapePairs, "shapeExclusions")
        proxyPairs = try buffer(hierarchy != nil ? proxyPairCapacity * 8 : 16, "proxyPairs")
        bvhNodes = try array(hierarchy?.nodes ?? [], "bvhNodes")
        proxyLeaves = try array(hierarchy?.leaves ?? [], "proxyLeaves")
        let scanCount = max(gridHashSize, pairScanCapacity)
        scanBlockSums = try buffer(((scanCount + Self.scanBlock - 1) / Self.scanBlock + 1) * 4, "scanBlockSums")
        scanTotal = try buffer(4, "scanTotal")
        scanMetadata = try buffer(8 * 4, "active pair scan metadata")

        counters = try buffer(CollisionCounters.total * 4, "counters")
        dispatchArgs = try buffer(12 * 4, "dispatchArgs")
        // A manifold for each pair with contacts, and each candidate's place among them.
        var localSparseContext: AnyObject? = nil
        var localSparseEntries: [(buffer: AnyObject, bytesPerPair: Int)] = []
        var localSparseOverflow: AnyObject? = nil
        var localSparseRowStreamEntries: [(buffer: AnyObject, bytesPerRow: Int)] = []
        if #available(macOS 26.0, iOS 26.0, *),
           ProcessInfo.processInfo.environment["STEEL_SPARSE_CONTACTS"] != "0",
           MetalSparseContext.isSupported(on: device)
        {
            if let existing = sharedSparseContext as? MetalSparseContext,
               existing.device.registryID == device.registryID
            {
                existing.attach(to: queue)
                localSparseContext = existing
            } else if let ctx = try? MetalSparseContext(device: device, pageSize: .size64, pagesPerHeap: 16) {
                ctx.attach(to: queue)
                localSparseContext = ctx
            }
        }
        let contactCap = contactPairCapacity
        let overflowCap = overflowRowCapacity
        func sparseOrDenseContactBuffer(bytesPerPair: Int, _ label: String) throws -> MTLBuffer {
            let totalBytes = max(contactCap * bytesPerPair, 16)
            if #available(macOS 26.0, iOS 26.0, *),
               let ctx = localSparseContext as? MetalSparseContext
            {
                let sparse = try ctx.makeBuffer(capacity: totalBytes, label: "producer \(label)")
                localSparseEntries.append((sparse, bytesPerPair))
                return sparse.mtlBuffer
            }
            return try buffer(totalBytes, label)
        }
        func sparseOrDenseRowStreamBuffer(bytesPerRow: Int, _ label: String) throws -> MTLBuffer {
            let totalBytes = max((contactCap * collisionConvexMaxContacts + overflowCap) * bytesPerRow, 16)
            if #available(macOS 26.0, iOS 26.0, *),
               let ctx = localSparseContext as? MetalSparseContext
            {
                let sparse = try ctx.makeBuffer(capacity: totalBytes, label: "producer \(label)")
                localSparseRowStreamEntries.append((sparse, bytesPerRow))
                return sparse.mtlBuffer
            }
            return try buffer(totalBytes, label)
        }
        mappedContactPairCapacity = contactPairCapacity
        mappedOverflowRowCapacity = overflowRowCapacity
        manifolds = try sparseOrDenseContactBuffer(
            bytesPerPair: collisionManifoldStride(contactSlots: collisionConvexMaxContacts), "manifolds")
        if overflowRowCapacity > 0, #available(macOS 26.0, iOS 26.0, *),
           let ctx = localSparseContext as? MetalSparseContext
        {
            let sparse = try ctx.makeBuffer(capacity: overflowRowCapacity * 32, label: "producer extra manifold rows")
            localSparseOverflow = sparse
            manifoldOverflow = sparse.mtlBuffer
        } else {
            // Metal requires one complete ManifoldOverflowRow at the bound slot even when capacity is zero.
            manifoldOverflow = try buffer(max(overflowRowCapacity, 1) * 32, "extra manifold rows")
        }
        pairExtraStarts = try buffer(overflowRowCapacity > 0 ? contactPairCapacity * 4 : 0, "extra contact row starts")
        orderedExtraRows = overflowRowCapacity > 0
            ? (try buffer(pairCapacity * 4, "ordered extra row counts"),
               try buffer(pairCapacity * 4, "ordered extra row starts"),
               try buffer(4, "ordered extra row total"))
            : nil
        manifoldOfPair = try buffer(pairCapacity * 4, "manifoldOfPair")

        records = try sparseOrDenseRowStreamBuffer(
            bytesPerRow: MemoryLayout<RigidContactRecord>.stride,
            "rigidContactRecords")
        materials = try sparseOrDenseRowStreamBuffer(
            bytesPerRow: MemoryLayout<RigidContactMaterial>.stride,
            "rigidContactMaterials")
        pairFeatures = try sparseOrDenseRowStreamBuffer(
            bytesPerRow: 4,
            "rigidContactPairFeatures")
        pairContactCounts = try buffer(contactPairCapacity * 4, "rigidContactPairCounts")
        pairShapes = try buffer(contactPairCapacity * 8, "rigidContactPairShapes")
        pairWorlds = try buffer(contactPairCapacity * 4, "rigidContactPairWorlds")
        header = try buffer(16, "rigidContactBatchHeader")
        shapeIdentities = try array(layout.identities.map { SIMD2($0.shape, $0.world) }, "shapeIdentities")
        worldOrigins = try array(layout.worldOrigins.map { SIMD4($0, 0) }, "worldOrigins")
        worldPairDemand = try buffer(layout.worldOrigins.count * 4, "worldPairDemand")
        worldFailures = try buffer(layout.worldOrigins.count * 4, "worldFailures")

        if let cap = scene.settings.speculativeContactGapMax {
            guard cap.isFinite && cap >= 0 else { throw ProducerError.invalidEncoding("invalid speculative contact gap") }
            params.predictiveMax = cap
        }
        params.contactOverflowRows = UInt32(overflowRowCapacity)
        params.defaultShapeGap = scene.settings.collisionMargin / 2
        params.gridHashSize = UInt32(gridHashSize)
        params.maxPairs = UInt32(pairCapacity)
        params.frictionCombineMode = scene.settings.frictionCombineMode.rawValue
        params.restitutionCombineMode = scene.settings.restitutionCombineMode.rawValue
        params.newtonGroups = policy.newtonGroups ? 1 : 0
        params.numExcludedBodyPairs = UInt32(policy.excludedBodyPairs.count)
        params.numExcludedShapePairs = UInt32(policy.excludedShapePairs.count)
        params.gravityZ = scene.settings.gravity
        sparseContextStorage = localSparseContext
        sparseContactEntries = localSparseEntries
        sparseOverflowEntry = localSparseOverflow
        sparseRowStreamEntries = localSparseRowStreamEntries
        if !sparseContactEntries.isEmpty || !sparseRowStreamEntries.isEmpty {
            let initialPairs = min(contactPairCapacity, 1024)
            let initialOverflow = overflowRowCapacity > 0 ? min(overflowRowCapacity, 4096) : 0
            try ensureMappedContactCapacity(pairs: initialPairs, overflowRows: initialOverflow)
        }
        uploadBroadphase()
        if reuseStationaryContacts {
            try setReuseStationaryContacts(true)
        }
    }

    private func makeSharedBuffer(_ length: Int, _ label: String) throws -> MTLBuffer {
        let bytes = max(length, 16)
        BufferLedger.record("producer \(label)", bytes: bytes)
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw ProducerError.allocationFailed(label)
        }
        buffer.label = label
        memset(buffer.contents(), 0, buffer.length)
        return buffer
    }

    /// Enable or disable stationary contact reuse for primitive and convex pairs.
    /// Waits for pending GPU work and resets stationary history.
    public func setReuseStationaryContacts(_ enabled: Bool) throws {
        try synchronize()
        if !enabled {
            reuseStationaryContacts = false
            stationaryCache?.needsReset = true
            return
        }
        if stationaryCache == nil {
            let manifoldStride = collisionManifoldStride(contactSlots: collisionConvexMaxContacts)
            let prevManifolds: MTLBuffer
            if #available(macOS 26.0, iOS 26.0, *),
               let ctx = sparseContextStorage as? MetalSparseContext
            {
                let totalBytes = max(contactPairCapacity * manifoldStride, 16)
                let sparse = try ctx.makeBuffer(capacity: totalBytes, label: "producer prevManifolds")
                sparseContactEntries.append((sparse, manifoldStride))
                prevManifolds = sparse.mtlBuffer
                try ensureMappedContactCapacity(pairs: mappedContactPairCapacity, overflowRows: mappedOverflowRowCapacity)
            } else {
                prevManifolds = try makeSharedBuffer(contactPairCapacity * manifoldStride, "prevManifolds")
            }
            let hashSize = Self.nextPowerOfTwo(max(64, 2 * mappedContactPairCapacity))
            let cache = StationaryCache(
                prevManifolds: prevManifolds,
                prevPosLin: try makeSharedBuffer(max(1, bodyCount) * 16, "stationaryPrevPosLin"),
                prevPosAng: try makeSharedBuffer(max(1, bodyCount) * 16, "stationaryPrevPosAng"),
                bodyStationary: try makeSharedBuffer(max(1, bodyCount) * 4, "stationaryBodyState"),
                state: try makeSharedBuffer(6 * 4, "stationaryState"),
                hashKeyX: try makeSharedBuffer(hashSize * 4, "stationaryHashKeyX"),
                hashKeyY: try makeSharedBuffer(hashSize * 4, "stationaryHashKeyY"),
                hashSlots: try makeSharedBuffer(hashSize * 4, "stationaryHashSlots"),
                hashSize: hashSize,
                lastGravity: SIMD3(params.gravityX, params.gravityY, params.gravityZ),
                needsReset: true)
            stationaryCache = cache
        } else {
            stationaryCache?.needsReset = true
        }
        reuseStationaryContacts = true
    }

    /// Invalidate cached stationary manifolds and body pose history before the next detection.
    public func resetStationaryContactHistory() {
        stationaryCache?.needsReset = true
    }

    /// Pairs resolved from cache and stationary pairs proven empty in the last completed detection.
    public var lastStationaryReuseStats: (reusedPairs: Int, skippedEmptyPairs: Int) {
        guard reuseStationaryContacts, let state = stationaryCache?.state else { return (0, 0) }
        let words = state.contents().assumingMemoryBound(to: UInt32.self)
        return (Int(words[2]), Int(words[3]))
    }

    private func ensureMappedContactCapacity(pairs: Int, overflowRows: Int) throws {
        let clampedPairs = max(1, min(pairs, contactPairCapacity))
        let clampedOverflow = overflowRowCapacity > 0 ? max(8, min(overflowRows, overflowRowCapacity)) : 0
        guard #available(macOS 26.0, iOS 26.0, *),
              !sparseContactEntries.isEmpty || !sparseRowStreamEntries.isEmpty
        else {
            mappedContactPairCapacity = clampedPairs
            mappedOverflowRowCapacity = clampedOverflow
            return
        }
        var toZero: [(MTLBuffer, Range<Int>)] = []
        for entry in sparseContactEntries {
            if let sparse = entry.buffer as? MetalSparseBuffer {
                let oldResident = sparse.residentBytes
                try sparse.map(until: clampedPairs * entry.bytesPerPair)
                let newResident = sparse.residentBytes
                if newResident > oldResident {
                    toZero.append((sparse.mtlBuffer, oldResident..<newResident))
                }
            }
        }
        if let sparse = sparseOverflowEntry as? MetalSparseBuffer, clampedOverflow > 0 {
            let oldResident = sparse.residentBytes
            try sparse.map(until: clampedOverflow * 32)
            let newResident = sparse.residentBytes
            if newResident > oldResident {
                toZero.append((sparse.mtlBuffer, oldResident..<newResident))
            }
        }
        let mappedRows = clampedPairs * collisionConvexMaxContacts + clampedOverflow
        for entry in sparseRowStreamEntries {
            if let sparse = entry.buffer as? MetalSparseBuffer {
                let oldResident = sparse.residentBytes
                try sparse.map(until: mappedRows * entry.bytesPerRow)
                let newResident = sparse.residentBytes
                if newResident > oldResident {
                    toZero.append((sparse.mtlBuffer, oldResident..<newResident))
                }
            }
        }
        if !toZero.isEmpty, let cmd = queue.makeCommandBuffer() {
            syncRigidSparseMappings(to: cmd)
            if let blit = cmd.makeBlitCommandEncoder() {
                for (buf, range) in toZero { blit.fill(buffer: buf, range: range, value: 0) }
                blit.endEncoding()
            }
            cmd.commit()
            cmd.waitUntilCompleted()
        }
        mappedContactPairCapacity = clampedPairs
        mappedOverflowRowCapacity = clampedOverflow
    }

    public func syncRigidSparseMappings(to command: MTLCommandBuffer) {
        guard #available(macOS 26.0, iOS 26.0, *),
              let ctx = sparseContextStorage as? MetalSparseContext
        else { return }
        ctx.syncBeforeSubmit(to: command)
    }

    public func useRigidSparseResources(on encoder: MTLComputeCommandEncoder) {
        guard #available(macOS 26.0, iOS 26.0, *),
              !sparseContactEntries.isEmpty || !sparseRowStreamEntries.isEmpty
        else { return }
        for entry in sparseContactEntries {
            if let sparse = entry.buffer as? MetalSparseBuffer {
                encoder.useResource(sparse.mtlBuffer, usage: [.read, .write])
            }
        }
        if let sparse = sparseOverflowEntry as? MetalSparseBuffer {
            encoder.useResource(sparse.mtlBuffer, usage: [.read, .write])
        }
        for entry in sparseRowStreamEntries {
            if let sparse = entry.buffer as? MetalSparseBuffer {
                encoder.useResource(sparse.mtlBuffer, usage: [.read, .write])
            }
        }
        if let ctx = sparseContextStorage as? MetalSparseContext {
            ctx.useActiveHeaps(on: encoder)
        }
    }

    public var hasRigidSparseHeadroom: Bool {
        (!sparseContactEntries.isEmpty && mappedContactPairCapacity < contactPairCapacity)
            || (sparseOverflowEntry != nil && mappedOverflowRowCapacity < overflowRowCapacity)
    }

    public func rigidSparseGrowDemand() -> Int {
        let exported = header.contents().assumingMemoryBound(to: UInt32.self)
        let pairDemanded = Int(exported[1])
        let pairGrow = (mappedContactPairCapacity < contactPairCapacity && pairDemanded > mappedContactPairCapacity)
            ? pairDemanded : 0
        let overflowDemanded = Int(counters.contents().assumingMemoryBound(to: UInt32.self)[CollisionCounters.overflowRows])
        let overflowGrow = (mappedOverflowRowCapacity < overflowRowCapacity && overflowDemanded > mappedOverflowRowCapacity)
            ? overflowDemanded : 0
        return max(pairGrow, overflowGrow > 0 ? 1 : 0)
    }

    public func growRigidSparseCapacity(toAtLeast target: Int) throws {
        var nextPairs = mappedContactPairCapacity
        if target > mappedContactPairCapacity && mappedContactPairCapacity < contactPairCapacity {
            nextPairs = max(mappedContactPairCapacity, 1024)
            while nextPairs < target && nextPairs < contactPairCapacity { nextPairs *= 2 }
            nextPairs = min(nextPairs, contactPairCapacity)
        }
        var nextOverflow = mappedOverflowRowCapacity
        if overflowRowCapacity > 0 && mappedOverflowRowCapacity < overflowRowCapacity {
            let overflowDemanded = target == .max
                ? overflowRowCapacity
                : Int(counters.contents().assumingMemoryBound(to: UInt32.self)[CollisionCounters.overflowRows])
            if overflowDemanded > mappedOverflowRowCapacity {
                nextOverflow = max(mappedOverflowRowCapacity, 4096)
                while nextOverflow < overflowDemanded && nextOverflow < overflowRowCapacity { nextOverflow *= 2 }
                nextOverflow = min(nextOverflow, overflowRowCapacity)
            }
        }
        guard nextPairs != mappedContactPairCapacity || nextOverflow != mappedOverflowRowCapacity else { return }
        try ensureMappedContactCapacity(pairs: nextPairs, overflowRows: nextOverflow)
        if var cache = stationaryCache {
            let neededHashSize = Self.nextPowerOfTwo(max(64, 2 * mappedContactPairCapacity))
            if neededHashSize > cache.hashSize {
                cache.hashKeyX = try makeSharedBuffer(neededHashSize * 4, "stationaryHashKeyX")
                cache.hashKeyY = try makeSharedBuffer(neededHashSize * 4, "stationaryHashKeyY")
                cache.hashSlots = try makeSharedBuffer(neededHashSize * 4, "stationaryHashSlots")
                cache.hashSize = neededHashSize
            }
            cache.needsReset = true
            stationaryCache = cache
        }
    }

    private static func potentialHullPair(in scene: PhysicsScene, convex: ConvexGPUUpload, enabled: [Int],
                                          policy: CollisionPairPolicy) -> Bool {
        let hulls = enabled.filter { convex.colliderAssetIDs[$0] != UInt32.max || scene.colliders[$0].shape.isCurvedConvex }
        return hulls.contains { hull in
            enabled.contains { other in
                let a = scene.colliders[hull].body, b = scene.colliders[other].body
                return a != b && (scene.bodies[a].isDynamic || scene.bodies[b].isDynamic)
                    && policy.pairAllowed(colliderA: hull, colliderB: other, bodyA: a, bodyB: b)
            }
        }
    }

    static func colliderKind(_ collider: SceneCollider, hull: Bool) -> UInt32 {
        var kind: UInt32
        if collider.isInfinitePlane { kind = ColliderKindGPU.plane }
        else if collider.meshSDF != nil { kind = ColliderKindGPU.meshSDF }
        else if hull {
            kind = ColliderKindGPU.hull
        } else {
            switch collider.shape {
            case .box: kind = ColliderKindGPU.box
            case .sphere: kind = ColliderKindGPU.sphere
            case .cylinder: kind = ColliderKindGPU.cylinder
            case .cone: kind = ColliderKindGPU.cone
            case .ellipsoid: kind = ColliderKindGPU.ellipsoid
            case .capsule: kind = ColliderKindGPU.capsule
            }
        }
        let centeredRound = collider.usesWorldSpaceRoundAnchor && collider.localPosition == .zero
            && kind == ColliderKindGPU.sphere
        return kind | (centeredRound ? ColliderKindGPU.worldRoundAnchor : 0)
    }

    private static func meshContactBudget(scene: PhysicsScene, policy: CollisionPairPolicy,
                                          pairCapacity: Int) -> (maxContacts: Int, rows: Int) {
        let enabled = scene.colliders.indices.filter {
            scene.colliders[$0].collisionEnabled && policy.participates($0)
        }
        let meshes = enabled.filter { scene.colliders[$0].meshSDF != nil }
        guard !meshes.isEmpty else { return (collisionConvexMaxContacts, 0) }
        let byWorld = Dictionary(grouping: enabled, by: { policy.worlds[$0] })
        let shared = byWorld[-1, default: []]
        var meshPairs = 0, planePairs = 0, otherPairs = 0
        for a in meshes {
            let ownerA = scene.colliders[a].body
            let world = policy.worlds[a]
            let peers = world < 0 ? enabled : byWorld[world, default: []] + shared
            for b in peers {
                let other = scene.colliders[b]
                let ownerB = other.body
                if ownerA == ownerB || (other.meshSDF != nil && b < a)
                    || (!scene.bodies[ownerA].isDynamic && !scene.bodies[ownerB].isDynamic)
                    || !policy.pairAllowed(colliderA: a, colliderB: b, bodyA: ownerA, bodyB: ownerB) {
                    continue
                }
                if other.meshSDF != nil { meshPairs += 1 }
                else if other.isInfinitePlane { planePairs += 1 }
                else { otherPairs += 1 }
            }
            if meshPairs >= pairCapacity { break }
        }
        // A scene with a mesh compiles the mesh query, which stages one row per reduction slot,
        // so its manifolds keep the full slot width even before any mesh pair is possible. The
        // row arena below still grows only with the mesh pairs that can occur.
        let maxContacts = collisionMaxContacts
        let wide = min(pairCapacity, meshPairs > 0 ? meshPairs + planePairs : 0)
        let surface = min(pairCapacity - wide, otherPairs + (meshPairs == 0 ? planePairs : 0))
        return (maxContacts, wide * (maxContacts - collisionConvexMaxContacts)
                + surface * (collisionSurfacePatchContacts - collisionConvexMaxContacts))
    }

    private var contactOverflow: RigidContactMetalOverflow? {
        guard overflowRowCapacity > 0 else { return nil }
        return .init(pairOffsets: pairExtraStarts, rowCapacity: mappedOverflowRowCapacity,
                     maxContactsPerPair: contactSlotsPerPair)
    }

    // MARK: - Configuration

    /// Map producer colliders to the solver's replica-local shapes and
    /// worlds. Origins translate static witnesses into each world's
    /// coordinates; dynamic witnesses are body-local already. Colliders of two
    /// different worlds never pair; shared colliders (world -1) must be
    /// static and their shape ids must not alias a per-world shape. Waits for
    /// pending work and invalidates previously returned streams.
    public func configureRigidContactExport(
        shapes: [RigidContactShapeIdentity],
        worldOrigins origins: [F3], broadPhase: RigidBroadPhase = .automatic
    ) throws {
        try synchronize()
        let layout = try ContactExportLayout(identities: shapes, worldOrigins: origins, scene: scene)
        var configured = policy
        configured.worlds = layout.identities.map(\.world)
        let overflow = Self.meshContactBudget(scene: scene, policy: configured, pairCapacity: contactPairCapacity)
        guard overflow.rows <= overflowRowCapacity, overflow.maxContacts <= contactSlotsPerPair else {
            throw ProducerError.invalidEncoding("export layout requires more extra mesh contact rows than the producer allocated")
        }
        func array<T>(_ values: [T], _ label: String) throws -> MTLBuffer {
            let length = max(16, values.count * MemoryLayout<T>.stride)
            BufferLedger.record("producer \(label)", bytes: length)
            guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
                throw ProducerError.allocationFailed(label)
            }
            memset(buffer.contents(), 0, length)
            values.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress { buffer.contents().copyMemory(from: base, byteCount: bytes.count) }
            }
            buffer.label = label
            return buffer
        }
        shapeIdentities = try array(layout.identities.map { SIMD2($0.shape, $0.world) }, "shapeIdentities")
        worldOrigins = try array(layout.worldOrigins.map { SIMD4($0, 0) }, "worldOrigins")
        worldPairDemand = try array([UInt32](repeating: 0, count: layout.worldOrigins.count), "worldPairDemand")
        worldFailures = try array([UInt32](repeating: 0, count: layout.worldOrigins.count), "worldFailures")
        let neededRangeBytes = (layout.worldOrigins.count + 1) * 8
        if globalRanges.length < neededRangeBytes {
            globalRanges = try array([UInt32](repeating: 0, count: (layout.worldOrigins.count + 1) * 2), "globalItemRanges")
        }
        self.layout = layout
        policy.worlds = layout.identities.map(\.world)
        uploadBroadphase()
        resetStationaryContactHistory()
        fixedPairHeader = nil
        planeSchedule = nil
        if broadPhase == .automatic && origins.count < 1024,
            let candidates = precomputedPairs(limitDensity: true, planesOnly: true),
            let ordered = orderedPlaneCandidates(candidates)
        {
            planeSchedule = (try array(ordered, "ordered plane candidates"), ordered.count)
        } else if broadPhase == .precomputed || (broadPhase == .automatic && origins.count >= 1024),
            let schedule = precomputedPairs(limitDensity: broadPhase == .automatic)
        {
            schedule.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress { pairs.contents().copyMemory(from: base, byteCount: bytes.count) }
            }
            let n = UInt32(schedule.count)
            fixedPairHeader = try array([n, n, (n + 63) / 64, 1, 1, (n + 1) / 2, 1, 1, n, 1, 1, (n + 31) / 32, 1, 1], "precomputed pair dispatch")
        }
    }

    /// Grid producers visit hashed items first, then globals in index order.
    /// Within each plane pair the compound BVH visits leaves left to right.
    /// Preserve both orders because they determine the serial constraint order.
    private func orderedPlaneCandidates(_ pairs: [SIMD2<UInt32>]) -> [SIMD4<UInt32>]? {
        guard !pairs.isEmpty else { return nil }
        let hashed = UnsafeBufferPointer(start: hashedIdx.contents().assumingMemoryBound(to: UInt32.self), count: numHashed)
        let globals = UnsafeBufferPointer(start: globalIdx.contents().assumingMemoryBound(to: UInt32.self), count: numGlobals)
        let producers = Array(hashed) + Array(globals)
        // (item, grid producer index, leaf ordinal) indexed by collider.
        var locations = Array(repeating: SIMD3<UInt32>(repeating: .max), count: scene.colliders.count)
        for (rank, item) in producers.enumerated() {
            let width = hierarchy == nil ? 1 : RigidBroadphaseHierarchy.maxLeavesPerProxy
            for slot in 0..<width {
                let shape = hierarchy?.leaves[Int(item) * width + slot] ?? item
                if shape == .max { break }
                locations[Int(shape)] = SIMD3(item, UInt32(rank), UInt32(slot))
            }
        }
        var entries: [(rank: SIMD3<UInt32>, pair: SIMD4<UInt32>)] = []
        for pair in pairs {
            let aPlane = scene.colliders[Int(pair.x)].isInfinitePlane
            let bPlane = scene.colliders[Int(pair.y)].isInfinitePlane
            guard aPlane != bPlane else { return nil }
            let shape = locations[Int(aPlane ? pair.y : pair.x)]
            let plane = locations[Int(aPlane ? pair.x : pair.y)]
            guard shape.x != .max, plane.x != .max else { return nil }
            let other = shape.y < plane.y ? plane.x : shape.x
            entries.append((SIMD3(min(shape.y, plane.y), other, shape.z),
                            SIMD4(shape.x, plane.x, pair.x, pair.y)))
        }
        entries.sort {
            if $0.rank.x != $1.rank.x { return $0.rank.x < $1.rank.x }
            if $0.rank.y != $1.rank.y { return $0.rank.y < $1.rank.y }
            return $0.rank.z < $1.rank.z
        }
        return entries.map(\.pair)
    }

    /// Shared colliders are static. Each potential pair therefore belongs to
    /// exactly one local world. Preserve ascending collider orientation and
    /// enumerate every allowed pair independently of the current pose.
    private func precomputedPairs(limitDensity: Bool, planesOnly: Bool = false) -> [SIMD2<UInt32>]? {
        var locals = [[Int]](repeating: [], count: layout.worldOrigins.count)
        var shared: [Int] = []
        for c in scene.colliders.indices where scene.colliders[c].collisionEnabled && policy.participates(c) {
            let w = layout.identities[c].world
            if w < 0 { shared.append(c) } else { locals[Int(w)].append(c) }
        }
        // Large per-world shape sets use the spatial broad phase.
        guard locals.allSatisfy({ $0.count + shared.count <= 64 }) else { return nil }
        let pairLimit = planesOnly ? min(pairCapacity, Self.maxPlaneSchedulePairs) : pairCapacity
        var schedule: [SIMD2<UInt32>] = []
        for local in locals {
            let start = schedule.count
            let all = local + shared
            for (offset, a) in local.enumerated() {
                let bodyA = scene.colliders[a].body
                for b in all.dropFirst(offset + 1) {
                    let bodyB = scene.colliders[b].body
                    if bodyA != bodyB && (scene.bodies[bodyA].isDynamic || scene.bodies[bodyB].isDynamic)
                        && policy.pairAllowed(colliderA: a, colliderB: b, bodyA: bodyA, bodyB: bodyB) {
                        if planesOnly && !scene.colliders[a].isInfinitePlane && !scene.colliders[b].isInfinitePlane {
                            return nil
                        }
                        // Dense worlds benefit from spatial culling as bodies move.
                        guard schedule.count < pairLimit,
                            !limitDensity || schedule.count - start < 4 * all.count
                        else { return nil }
                        schedule.append(SIMD2(UInt32(min(a, b)), UInt32(max(a, b))))
                    }
                }
            }
        }
        return schedule
    }

    /// Item records, the hashed/global partition and the grid cell size.
    /// Depends on worlds, so it reruns on export configuration.
    private func uploadBroadphase() {
        // Broad phase also admits a pair predicted to reach the *offset* surfaces.
        // Narrow phase applies each pair's individual gap and closing-speed cap.
        let reach = scene.colliders.reduce(scene.settings.collisionMargin) { bound, collider in
            let gap = collider.contactGap ?? params.defaultShapeGap
            let predictive = params.predictiveMax >= 0 ? params.predictiveMax + 2 * collider.surfaceMargin : 0
            return max(bound, 2 * (gap + collider.surfaceMargin), predictive)
        }
        params.collisionMargin = reach
        params.queryMargin = reach
        let margin = reach
        func cellRadius(_ radius: Float, hull: Bool) -> Float {
            if params.predictiveMax >= 0 { return radius + max(margin, params.predictiveMax) }
            guard hull else { return radius + margin }
            return radius + margin + Self.speculativeCap(radius: radius, margin: margin)
        }
        let localWorlds = Set(policy.worlds.filter { $0 >= 0 })
        let worldCount = localWorlds.count
        let singleWorld = worldCount == 1 ? localWorlds.first : nil
        var records: [BroadphaseItemGPU] = []
        var active: [Bool] = []
        var dynamicRadii: [Float] = []
        func record(
            owner: Int, center: F3, radius: Float, hull: Bool, group: Int32,
            shared: Bool, world: Int32, node: UInt32
        ) -> BroadphaseItemGPU {
            var item = BroadphaseItemGPU()
            item.localCenterRadius = SIMD4(center, radius)
            item.owner = UInt32(owner)
            item.group = group
            item.world = world
            item.flags =
                (hull ? BroadphaseItemGPU.supportMapped : 0)
                | (shared ? BroadphaseItemGPU.sharedGeometry : 0)
            item.node = node
            // Items that may meet share a cell key: the group under the
            // scene rule (group-0 shared items become globals), nothing under
            // Newton's rule (negative groups meet every group), and the
            // world (shared items become globals).
            let groupKey = policy.newtonGroups ? 0 : UInt32(bitPattern: group)
            // In a single local world, small shared colliders stay in the spatial hash.
            // They must hash with its dynamic bodies. Multiple local worlds put shared
            // colliders in the global list below and hash each isolated world separately.
            let hashWorld = singleWorld ?? world
            item.cellKey = groupKey &+ UInt32(bitPattern: hashWorld &+ 1) &* Self.worldKeyMultiplier
            return item
        }
        if let hierarchy {
            for proxy in hierarchy.proxies {
                let leaf = Int(hierarchy.leaves[records.count * RigidBroadphaseHierarchy.maxLeavesPerProxy])
                records.append(
                    record(
                        owner: proxy.owner, center: proxy.localCenter, radius: proxy.radius,
                        hull: proxy.containsHull, group: proxy.group,
                        shared: proxy.sharedGeometry, world: policy.worlds[leaf], node: proxy.root))
                active.append(true)
                if scene.bodies[proxy.owner].isDynamic {
                    dynamicRadii.append(cellRadius(proxy.radius, hull: proxy.containsHull))
                }
            }
        } else {
            for (index, collider) in scene.colliders.enumerated() {
                let hull = convex.colliderAssetIDs[index] != UInt32.max || scene.colliders[index].shape.isCurvedConvex
                let radius = Self.radius(collider, index: index, convex: convex)
                records.append(
                    record(
                        owner: collider.body, center: convex.colliderLocalPositions[index],
                        radius: radius, hull: hull, group: policy.groups[index],
                        shared: policy.sharedGeometry[index], world: policy.worlds[index],
                        node: 0))
                let enabled = collider.collisionEnabled && policy.participates(index)
                active.append(enabled)
                if enabled && scene.bodies[collider.body].isDynamic {
                    dynamicRadii.append(cellRadius(radius, hull: hull))
                }
            }
        }

        // Globals: items far larger than the median dynamic item (keeps grid
        // cells tight), plus shared items whenever domains are isolated, so
        // that every domain's hashed items find them.
        let sorted = dynamicRadii.sorted()
        let medianRadius = sorted.isEmpty ? Self.defaultMedianRadius : sorted[sorted.count / 2]
        let threshold = medianRadius * Self.globalRadiusFactor
        for index in records.indices {
            let leaf = hierarchy.map { Int($0.leaves[index * RigidBroadphaseHierarchy.maxLeavesPerProxy]) } ?? index
            let collider = scene.colliders[leaf]
            if collider.isInfinitePlane {
                let normal = collider.localRotation.act(F3(0, 0, 1))
                records[index].flags |= BroadphaseItemGPU.infinitePlane
                records[index].reserved = SIMD2(normal.x.bitPattern, normal.y.bitPattern)
                records[index].localCenterRadius.w = normal.z
            }
        }
        let isolatedGroups =
            !policy.newtonGroups
            && records.indices.contains { active[$0] && records[$0].group != 0 }
        var hashed: [UInt32] = [], globals: [UInt32] = []
        var maxHashedRadius = Self.minimumCellRadius
        for (index, item) in records.enumerated() where active[index] {
            let radius = cellRadius(item.localCenterRadius.w, hull: item.flags & BroadphaseItemGPU.supportMapped != 0)
            if item.flags & BroadphaseItemGPU.infinitePlane != 0 || radius > threshold || (isolatedGroups && item.group == 0) || (worldCount > 1 && item.world < 0) {
                globals.append(UInt32(index))
            } else {
                hashed.append(UInt32(index))
                maxHashedRadius = max(maxHashedRadius, radius)
            }
        }
        records.withUnsafeBytes { bytes in
            if let base = bytes.baseAddress { items.contents().copyMemory(from: base, byteCount: bytes.count) }
        }
        hashed.withUnsafeBytes { bytes in
            if let base = bytes.baseAddress { hashedIdx.contents().copyMemory(from: base, byteCount: bytes.count) }
        }
        globals.withUnsafeBytes { bytes in
            if let base = bytes.baseAddress { globalIdx.contents().copyMemory(from: base, byteCount: bytes.count) }
        }
        numHashed = hashed.count
        numGlobals = globals.count
        // A world's item meets the shared globals and its own world's, which are a small part of
        // a batch's: the shared list, then each world's, each ascending like `globals`.
        let worldsListed = (records.map(\.world).max() ?? -1) + 1
        var byWorld = [[UInt32]](repeating: [], count: Int(worldsListed) + 1)
        for index in globals { byWorld[Int(records[Int(index)].world) + 1].append(index) }
        let lists = worldGlobals.contents().assumingMemoryBound(to: UInt32.self)
        let ranges = globalRanges.contents().assumingMemoryBound(to: UInt32.self)
        var next = 0
        for (list, members) in byWorld.enumerated() {
            ranges[2 * list] = UInt32(next)
            ranges[2 * list + 1] = UInt32(members.count)
            for index in members {
                lists[next] = index
                next += 1
            }
        }
        // Sphere-bound broad phase: a cell holds the largest hashed item.
        cellSize = maxHashedRadius * 2
        params.worldCount = UInt32(layout.worldOrigins.count)
    }

    // MARK: - Body state

    /// Write body poses and velocities (authored scene-body indices). Waits
    /// for pending work first.
    public func setBodyStates(_ updates: [BodyPoseRecord]) throws {
        try synchronize()
        let pl = posLin.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let pa = posAng.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let vl = velLin.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let va = velAng.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for update in updates {
            guard update.body >= 0, update.body < bodyCount else {
                throw ProducerError.invalidBodyPose(index: update.body)
            }
            pl[update.body] = SIMD4(update.position, pl[update.body].w)
            pa[update.body] = SIMD4(update.rotation.imag, update.rotation.real)
            vl[update.body] = SIMD4(update.linearVelocity, 0)
            va[update.body] = SIMD4(update.angularVelocity, 0)
        }
    }

    /// avbd-metal's name for publishing continuously driven bodies; with no
    /// temporal state in the producer it is `setBodyStates`.
    public func setDrivenBodyStates(_ updates: [BodyPoseRecord]) {
        do { try setBodyStates(updates) } catch {
            preconditionFailure("setDrivenBodyStates: \(error)")
        }
    }

    public func setBodyStates(_ stream: BodyPoseStream) throws {
        try setBodyStates(stream.records)
    }

    // MARK: - Host-synchronous detection

    /// Run broad and narrow phase at the current poses and return the device
    /// stream with host-known counts. Buffers stay owned by the producer and
    /// are valid until its next detection.
    public func detectRigidContactsMetal() throws -> RigidContactMetalStream {
        try synchronize()
        while true {
            guard let command = queue.makeCommandBuffer() else { throw ProducerError.commandBufferUnavailable }
            command.label = "rigid contact detection"
            syncRigidSparseMappings(to: command)
            try encodeDetection(into: command)
            command.commit()
            command.waitUntilCompleted()
            if command.status == .error {
                throw ProducerError.commandFailed(command.error.map { "\($0)" } ?? "unknown")
            }
            let growNeeded = rigidSparseGrowDemand()
            if growNeeded > mappedContactPairCapacity && mappedContactPairCapacity < contactPairCapacity {
                try growRigidSparseCapacity(toAtLeast: growNeeded)
                continue
            }
            try checkCompletedDetection()
            let values = header.contents().assumingMemoryBound(to: UInt32.self)
            return RigidContactMetalStream(
                records: records, materials: materials, pairContactCounts: pairContactCounts,
                pairShapes: pairShapes, pairFeatures: pairFeatures, pairWorlds: pairWorlds,
                pairCount: Int(values[0]), candidatePairCount: Int(values[1]),
                pairCapacity: mappedContactPairCapacity,
                contactStride: collisionConvexMaxContacts, overflow: contactOverflow)
        }
    }

    /// Updates material tables used by the next collision export, preserving the producer's
    /// geometry, body state and layout. A shared collider has a single material in every world.
    public func setRigidContactMaterial(shapes: Set<Int>, worlds: Set<Int>?, friction: Float?, restitution: Float?) throws {
        guard friction.map({ $0.isFinite && $0 >= 0 }) ?? true,
              restitution.map({ $0.isFinite && (0...1).contains($0) }) ?? true else {
            throw ProducerError.invalidEncoding("contact material is outside its range")
        }
        let all = layout.identities.indices.filter { shapes.contains(Int(layout.identities[$0].shape)) }
        guard !all.isEmpty, worlds == nil || layout.worldOrigins.count == 1
            || !all.contains(where: { layout.identities[$0].world < 0 }) else {
            throw ProducerError.invalidEncoding("a shared collider material must be changed for every world")
        }
        try synchronize()
        let mu = colliderFriction.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let bounce = colliderRestitution.contents().assumingMemoryBound(to: Float.self)
        for i in all where layout.identities[i].world < 0 || worlds?.contains(Int(layout.identities[i].world)) != false {
            if let friction { mu[i].x = friction; mu[i].y = friction }
            if let restitution { bounce[i] = restitution }
        }
        resetStationaryContactHistory()
    }

    /// Detect and copy the contacts to the host, sorted by (world, shapeA,
    /// shapeB, feature). Overflow beyond `capacity` follows
    /// `RigidContactStream.append`: trailing contacts are dropped and counted
    /// in `candidateCount`.
    public func detectRigidContacts(capacity: Int) throws -> RigidContactStream {
        precondition(capacity >= 0, "contact capacity must be nonnegative")
        let stream = try detectRigidContactsMetal()
        let totalSlots = stream.pairCount * collisionConvexMaxContacts
        let counts = pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)
        let offsets = pairExtraStarts.contents().assumingMemoryBound(to: UInt32.self)
        let inlineRows = mappedContactPairCapacity * collisionConvexMaxContacts
        var exported: [(RigidContactRecord, RigidContactMaterial)] = []
        if records.storageMode == .private {
            if totalSlots > 0 {
                let recStride = MemoryLayout<RigidContactRecord>.stride
                let matStride = MemoryLayout<RigidContactMaterial>.stride
                let recInlineBytes = totalSlots * recStride
                let matInlineBytes = totalSlots * matStride
                let recTailBytes = mappedOverflowRowCapacity * recStride
                let matTailBytes = mappedOverflowRowCapacity * matStride
                guard let recStaging = device.makeBuffer(length: recInlineBytes + recTailBytes, options: .storageModeShared),
                      let matStaging = device.makeBuffer(length: matInlineBytes + matTailBytes, options: .storageModeShared),
                      let cmd = queue.makeCommandBuffer()
                else { throw ProducerError.commandBufferUnavailable }
                syncRigidSparseMappings(to: cmd)
                guard let blit = cmd.makeBlitCommandEncoder() else {
                    throw ProducerError.commandBufferUnavailable
                }
                blit.copy(from: records, sourceOffset: 0, to: recStaging, destinationOffset: 0, size: recInlineBytes)
                blit.copy(from: materials, sourceOffset: 0, to: matStaging, destinationOffset: 0, size: matInlineBytes)
                if overflowRowCapacity > 0 {
                    blit.copy(
                        from: records, sourceOffset: inlineRows * recStride,
                        to: recStaging, destinationOffset: recInlineBytes, size: recTailBytes)
                    blit.copy(
                        from: materials, sourceOffset: inlineRows * matStride,
                        to: matStaging, destinationOffset: matInlineBytes, size: matTailBytes)
                }
                blit.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                let recordPointer = recStaging.contents().assumingMemoryBound(to: RigidContactRecord.self)
                let materialPointer = matStaging.contents().assumingMemoryBound(to: RigidContactMaterial.self)
                for pair in 0..<stream.pairCount {
                    for contact in 0..<Int(counts[pair]) {
                        let slot = contact < collisionConvexMaxContacts
                            ? pair * collisionConvexMaxContacts + contact
                            : totalSlots + Int(offsets[pair]) + contact - collisionConvexMaxContacts
                        exported.append((recordPointer[slot], materialPointer[slot]))
                    }
                }
            }
        } else {
            let recordPointer = records.contents().assumingMemoryBound(to: RigidContactRecord.self)
            let materialPointer = materials.contents().assumingMemoryBound(to: RigidContactMaterial.self)
            for pair in 0..<stream.pairCount {
                for contact in 0..<Int(counts[pair]) {
                    let slot = contact < collisionConvexMaxContacts
                        ? pair * collisionConvexMaxContacts + contact
                        : inlineRows + Int(offsets[pair]) + contact - collisionConvexMaxContacts
                    exported.append((recordPointer[slot], materialPointer[slot]))
                }
            }
        }
        exported.sort {
            let a = $0.0, b = $1.0
            if a.worldIndex != b.worldIndex { return a.worldIndex < b.worldIndex }
            if a.shapeA != b.shapeA { return a.shapeA < b.shapeA }
            if a.shapeB != b.shapeB { return a.shapeB < b.shapeB }
            return a.feature < b.feature
        }
        var result = RigidContactStream(capacity: capacity)
        for (record, material) in exported { result.append(record, material: material) }
        return result
    }

    /// Pair demand per world in the last completed detection (pairs with at
    /// least one contact).
    public var lastWorldPairDemand: [Int] {
        let values = worldPairDemand.contents().assumingMemoryBound(to: UInt32.self)
        return (0..<layout.worldOrigins.count).map { Int(values[$0]) }
    }

    /// Worlds flagged in the per-world failure buffer by the last completed
    /// detection (always empty unless `isolatesWorldFailures`).
    public var lastFailedWorlds: [Int] {
        let values = worldFailures.contents().assumingMemoryBound(to: UInt32.self)
        return (0..<layout.worldOrigins.count).filter { values[$0] != 0 }
    }

    /// Failure bits of the last completed detection's header.
    public var lastBatchFailure: RigidContactBatchFailure {
        RigidContactBatchFailure(rawValue: header.contents().assumingMemoryBound(to: UInt32.self)[2])
    }

    public func rigidContactFailure() -> Error? {
        do {
            try checkCompletedDetection()
            return nil
        } catch {
            return error
        }
    }

    private func checkCompletedDetection() throws {
        let c = counters.contents().assumingMemoryBound(to: UInt32.self)
        let demand = Int(c[CollisionCounters.pairCandidates])
        if demand > pairCapacity { throw ProducerError.pairCapacity(required: demand, capacity: pairCapacity) }
        let exported = header.contents().assumingMemoryBound(to: UInt32.self)
        if Int(exported[1]) > contactPairCapacity {
            throw ProducerError.contactPairCapacity(required: Int(exported[1]), capacity: contactPairCapacity)
        }
        let failure = lastBatchFailure
        if failure.contains(.contactRows) {
            throw ProducerError.invalidEncoding("mesh contacts exceeded the extra row arena")
        }
        if failure.contains(.crossWorld) {
            let worlds = pairWorlds.contents().assumingMemoryBound(to: Int32.self)
            let pair = (0..<Int(exported[0])).first { worlds[$0] == -2 } ?? -1
            throw ProducerError.crossWorldPair(pair)
        }
        if failure.contains(.worldCapacity) || !lastFailedWorlds.isEmpty, let capacity = worldPairCapacity {
            let demand = lastWorldPairDemand
            let world = demand.firstIndex { $0 > capacity } ?? -1
            throw ProducerError.worldPairCapacity(
                world: world, demand: world >= 0 ? demand[world] : 0,
                capacity: capacity)
        }
    }

    /// Wait for a submitted resident command that encoded detection.
    public func synchronize() throws {
        guard let command = encodedCommand else { return }
        guard command.status != .notEnqueued && command.status != .enqueued else {
            throw ProducerError.invalidEncoding("submit or cancel the encoded contact command before host access")
        }
        command.waitUntilCompleted()
        encodedCommand = nil
    }

    // MARK: - RigidContactMetalProducer

    public func prepareRigidMotionTarget() throws -> RigidBodyMetalMotionTarget {
        try synchronize()
        return RigidBodyMetalMotionTarget(
            positions: posLin, rotations: posAng,
            linearVelocities: velLin, angularVelocities: velAng,
            bodyCount: bodyCount)
    }

    public func reserveRigidEncoding(into command: MTLCommandBuffer) throws {
        guard command.device.registryID == device.registryID, command.status == .notEnqueued else {
            throw ProducerError.invalidEncoding("encoding requires an unsubmitted command on the producer's device")
        }
        if let previous = encodedCommand, previous !== command {
            guard previous.status == .completed || previous.status == .error else {
                throw ProducerError.invalidEncoding("contact storage is owned by another unfinished command")
            }
            encodedCommand = nil
        }
        encodedCommand = command
    }

    public func cancelRigidEncoding(_ command: MTLCommandBuffer) throws {
        guard command.status == .notEnqueued, encodedCommand === command else {
            throw ProducerError.invalidEncoding("only the owning unsubmitted command can cancel its reservation")
        }
        encodedCommand = nil
        resetStationaryContactHistory()
    }

    /// Install or clear a custom Metal narrow-phase specialization between completed queries.
    /// Reuses all allocated buffers and the base broadphase/export shader library; clears stationary contact history.
    public func setCustomNarrowPhase(_ specialization: RigidContactCustomNarrowPhase?) throws {
        guard specialization != customNarrowPhase else { return }
        try synchronize()
        let nextLibrary = try CollisionShaderLibrary.shared(
            device: device, contactSlots: contactSlotsPerPair, predictive: params.predictiveMax >= 0,
            meshSDF: !meshSDFBuffers.isEmpty, customNarrowPhase: specialization)
        if nextLibrary.pipeline(CollisionShaderLibrary.pairKernel).threadExecutionWidth != 32 {
            throw ProducerError.invalidEncoding("the pair narrow phase requires a 32-lane SIMD group")
        }
        library = nextLibrary
        customNarrowPhase = specialization
        resetStationaryContactHistory()
    }

    /// The speculative look-ahead follows the consumer's substep.
    public func setRigidPredictionGap(_ cap: Float) throws {
        guard cap.isFinite && cap >= 0 else { throw ProducerError.invalidEncoding("invalid speculative contact gap") }
        guard params.predictiveMax != cap else { return }
        try synchronize()
        library = try CollisionShaderLibrary.shared(device: device, contactSlots: contactSlotsPerPair, predictive: true,
                                                    meshSDF: !meshSDFBuffers.isEmpty,
                                                    customNarrowPhase: customNarrowPhase)
        params.predictiveMax = cap
        uploadBroadphase()
        resetStationaryContactHistory()
    }

    public func setRigidContactTimeStep(_ dt: Float) {
        timeStep = dt
    }

    /// Switch to per-world failure isolation and return the per-world
    /// failure buffer (cleared by every detection, written on the GPU).
    /// `worlds` must equal the configured export worlds.
    public func rigidContactWorldFailures(worlds: Int) throws -> MTLBuffer? {
        try synchronize()
        guard worlds == layout.worldOrigins.count else {
            throw ProducerError.invalidEncoding(
                "consumer has \(worlds) worlds; the contact export is configured for \(layout.worldOrigins.count)")
        }
        isolatesWorldFailures = true
        return worldFailures
    }

    public func encodeRigidContacts(into command: MTLCommandBuffer) throws -> RigidContactMetalBatch {
        try reserveRigidEncoding(into: command)
        try encodeDetection(into: command)
        return RigidContactMetalBatch(
            storage: RigidContactMetalStorage(
                records: records, materials: materials, pairContactCounts: pairContactCounts,
                pairShapes: pairShapes, pairFeatures: pairFeatures, pairWorlds: pairWorlds,
                pairCapacity: mappedContactPairCapacity, contactStride: collisionConvexMaxContacts,
                overflow: contactOverflow),
            header: header)
    }

    // MARK: - Encoding

    private static let scanThreadgroup = 256
    /// Elements per scan block: 256 threads x 4 grains (Scan.metal).
    private static let scanBlock = 1024
    /// Threads per group of the per-pair kernels (indirect dispatch args).
    private static let pairThreadgroup = 64

    private func encodeDetection(into command: MTLCommandBuffer) throws {
        var P = params
        P.dt = timeStep
        P.cellSize = cellSize
        P.numHashed = UInt32(numHashed)
        P.numGlobals = UInt32(numGlobals)
        P.worldPairCapacity = UInt32(worldPairCapacity ?? 0)
        P.worldFailureMode = isolatesWorldFailures ? 1 : 0
        P.contactOverflowRows = UInt32(mappedOverflowRowCapacity)
        let activeStationary = reuseStationaryContacts && stationaryCache != nil
        P.stationaryReuse = activeStationary ? 1 : 0
        if activeStationary, var cache = stationaryCache {
            swap(&manifolds, &cache.prevManifolds)
            let gravity = SIMD3(P.gravityX, P.gravityY, P.gravityZ)
            if gravity != cache.lastGravity {
                cache.lastGravity = gravity
                cache.needsReset = true
            }
            stationaryCache = cache
        }

        guard let clear = command.makeBlitCommandEncoder() else { throw ProducerError.commandEncoderUnavailable }
        clear.label = "collision clear"
        clear.fill(buffer: counters, range: 0..<counters.length, value: 0)
        if fixedPairHeader == nil && planeSchedule == nil { clear.fill(buffer: cellCount, range: 0..<(gridHashSize * 4), value: 0) }
        clear.fill(buffer: worldPairDemand, range: 0..<worldPairDemand.length, value: 0)
        clear.fill(buffer: worldFailures, range: 0..<worldFailures.length, value: 0)
        if activeStationary, var cache = stationaryCache, cache.needsReset {
            clear.fill(buffer: cache.state, range: 0..<cache.state.length, value: 0)
            clear.fill(buffer: cache.bodyStationary, range: 0..<cache.bodyStationary.length, value: 0xff)
            cache.needsReset = false
            stationaryCache = cache
        }
        if let fixedPairHeader {
            clear.copy(from: fixedPairHeader, sourceOffset: 0, to: counters, destinationOffset: 0, size: 8)
            clear.copy(from: fixedPairHeader, sourceOffset: 8, to: dispatchArgs, destinationOffset: 0, size: 48)
        }
        clear.endEncoding()

        // Encoder boundaries follow avbd-metal: a new encoder at every stage,
        // and always before an indirect dispatch whose arguments the previous
        // stage wrote.
        var encoder = try makeEncoder(command, "broad phase")
        if activeStationary, let cache = stationaryCache {
            var count = UInt32(bodyCount)
            dispatch(encoder, "np_mark_stationary", max(bodyCount, 1)) { e in
                e.setBuffers(
                    [
                        self.posLin, self.posAng, self.velLin, self.velAng,
                        cache.prevPosLin, cache.prevPosAng, cache.bodyStationary, cache.state,
                    ],
                    offsets: Array(repeating: 0, count: 8), range: 0..<8)
                e.setBytes(&count, length: 4, index: 8)
            }
        }
        func stage(_ label: String) throws {
            encoder.endEncoding()
            encoder = try makeEncoder(command, label)
        }
        func scanActivePairs(capacity: Int) throws {
            precondition(
                capacity <= pairScanCount.length / 4 && capacity <= pairScanStart.length / 4
                    && (capacity + Self.scanBlock - 1) / Self.scanBlock <= scanBlockSums.length / 4,
                "GPU active scan exceeds its buffers")
            var bound = UInt32(capacity)
            dispatch(encoder, "scan_prepare_pairs", 1) { e in
                e.setBuffers([self.counters, self.scanMetadata], offsets: [0, 0], range: 0..<2)
                e.setBytes(&bound, length: 4, index: 2)
            }
            // Complete metadata generation before consuming indirect arguments.
            try stage("active pair scan")
            encodeActivePairScan(encoder)
        }
        if let planeSchedule {
            encoder.setComputePipelineState(library.pipeline("bp_plane_schedule"))
            encoder.setBuffers([planeSchedule.pairs, items, posLin, posAng, pairs, counters, dispatchArgs],
                offsets: Array(repeating: 0, count: 7), range: 0..<7)
            var count = UInt32(planeSchedule.count)
            encoder.setBytes(&count, length: 4, index: 7)
            encoder.setBytes(&P, length: MemoryLayout<CollisionParamsGPU>.stride, index: 8)
            encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else if fixedPairHeader == nil {
            let gridItems = hierarchy != nil ? proxyPairs : pairs
            // Proxies are filtered by shape pair on expansion, not in the grid.
            var shapeExclusionCount: UInt32 = hierarchy != nil ? 0 : P.numExcludedShapePairs
            dispatch(encoder, "bp_count", numHashed) { e in
                e.setBuffers(
                    [self.posLin, self.posAng, self.items, self.hashedIdx, self.cellCount, self.itemCellSlot],
                    offsets: [0, 0, 0, 0, 0, 0], range: 0..<6)
                e.setBytes(&P, length: MemoryLayout<CollisionParamsGPU>.stride, index: 6)
                e.setBuffer(self.itemCellCoordinate, offset: 0, index: 7)
            }
            encodeScan(encoder, input: cellCount, output: cellStart, count: gridHashSize)
            dispatch(encoder, "bp_scatter", numHashed) { e in
                e.setBuffers(
                    [self.hashedIdx, self.itemCellSlot, self.cellStart, self.cellItems],
                    offsets: [0, 0, 0, 0], range: 0..<4)
                e.setBytes(&P, length: MemoryLayout<CollisionParamsGPU>.stride, index: 4)
            }
            dispatch(encoder, "bp_rank_cells", numHashed) { e in
                e.setBuffers(
                    [
                        self.hashedIdx, self.itemCellSlot, self.cellStart, self.cellCount,
                        self.cellItems, self.cellItemsSorted,
                    ], offsets: [0, 0, 0, 0, 0, 0], range: 0..<6)
                e.setBytes(&P, length: MemoryLayout<CollisionParamsGPU>.stride, index: 6)
            }
            let producers = numHashed + numGlobals
            func bindPairGeneration(_ e: MTLComputeCommandEncoder) {
                e.setBuffers(
                    [
                        self.posLin, self.posAng, self.items, self.hashedIdx, self.cellStart, self.cellCount,
                        self.cellItemsSorted, self.globalIdx, self.bodyExclusions, self.shapeExclusions,
                    ],
                    offsets: Array(repeating: 0, count: 10), range: 0..<10)
                e.setBytes(&shapeExclusionCount, length: 4, index: 10)
                e.setBuffer(gridItems, offset: 0, index: 12)
                e.setBytes(&P, length: MemoryLayout<CollisionParamsGPU>.stride, index: 13)
                e.setBuffer(self.itemCellCoordinate, offset: 0, index: 14)
                e.setBuffers([self.worldGlobals, self.globalRanges], offsets: [0, 0], range: 15..<17)
            }
            if producers > 0 {
                dispatch(encoder, "bp_count_pairs", producers) { e in
                    bindPairGeneration(e)
                    e.setBuffer(self.pairScanCount, offset: 0, index: 11)
                }
                encodeScan(encoder, input: pairScanCount, output: pairScanStart, count: producers)
                dispatch(encoder, "bp_emit_pairs", producers) { e in
                    bindPairGeneration(e)
                    e.setBuffer(self.pairScanStart, offset: 0, index: 11)
                }
            }
            dispatch(encoder, "bp_finalize_pairs", 1) { e in
                e.setBuffers(
                    [self.pairScanCount, self.pairScanStart, self.counters, self.dispatchArgs],
                    offsets: [0, 0, 0, 0], range: 0..<4)
                e.setBytes(&P, length: MemoryLayout<CollisionParamsGPU>.stride, index: 4)
            }
            if hierarchy != nil {
                var capacity = UInt32(proxyPairCapacity)
                // The proxy counts/starts are reused by the expansion; finish
                // their consumers before rebinding them.
                try stage("hierarchy expansion")
                dispatchIndirect(encoder, "bp_count_hierarchy_pairs") { e in
                    e.setBuffers(
                        [
                            self.proxyPairs, self.counters, self.pairScanCount, self.items, self.bvhNodes,
                            self.posLin, self.posAng,
                        ], offsets: Array(repeating: 0, count: 7),
                        range: 0..<7)
                    e.setBytes(&P, length: MemoryLayout<CollisionParamsGPU>.stride, index: 8)
                    e.setBytes(&capacity, length: 4, index: 9)
                    e.setBuffers([self.velLin, self.velAng, self.shapeExclusions], offsets: [0, 0, 0], range: 10..<13)
                }
                try scanActivePairs(capacity: proxyPairCapacity)
                try stage("hierarchy emission")
                dispatchIndirect(encoder, "bp_emit_hierarchy_pairs") { e in
                    e.setBuffers(
                        [
                            self.proxyPairs, self.counters, self.pairScanStart, self.pairScanCount,
                            self.proxyLeaves,
                        ], offsets: Array(repeating: 0, count: 5),
                        range: 0..<5)
                    e.setBuffer(self.pairs, offset: 0, index: 6)
                    e.setBytes(&P, length: MemoryLayout<CollisionParamsGPU>.stride, index: 7)
                    e.setBuffers(
                        [
                            self.items, self.bvhNodes, self.posLin, self.posAng, self.velLin, self.velAng,
                            self.shapeExclusions,
                        ], offsets: Array(repeating: 0, count: 7), range: 8..<15)
                }
                dispatch(encoder, "bp_finalize_hierarchy_pairs", 1) { e in
                    e.setBuffers(
                        [self.pairScanCount, self.pairScanStart, self.counters, self.dispatchArgs],
                        offsets: [0, 0, 0, 0], range: 0..<4)
                    e.setBytes(&P, length: MemoryLayout<CollisionParamsGPU>.stride, index: 4)
                }
            }

        }
        try stage("narrow phase")
        var candidateCapacity = UInt32(pairCapacity), contactCapacity = UInt32(mappedContactPairCapacity)
        if activeStationary, let cache = stationaryCache {
            var hashMask = UInt32(cache.hashSize - 1)
            dispatchIndirect(encoder, "np_reuse_stationary") { e in
                e.setBuffers(
                    [
                        self.pairs, self.counters, self.colliderOwner, self.shapeType,
                        cache.bodyStationary, cache.state, cache.hashKeyX, cache.hashKeyY, cache.hashSlots,
                        cache.prevManifolds, self.manifolds, self.manifoldOfPair,
                    ],
                    offsets: Array(repeating: 0, count: 12), range: 0..<12)
                e.setBytes(&P, length: MemoryLayout<CollisionParamsGPU>.stride, index: 12)
                e.setBytes(&contactCapacity, length: 4, index: 13)
                e.setBytes(&hashMask, length: 4, index: 14)
            }
        }
        func bindNarrowPhase(_ e: MTLComputeCommandEncoder) {
            e.setBuffers(
                [
                    self.posLin, self.posAng, self.velLin, self.velAng, self.pairs, self.counters,
                    self.manifolds,
                ], offsets: Array(repeating: 0, count: 7), range: 0..<7)
            e.setBytes(&P, length: MemoryLayout<CollisionParamsGPU>.stride, index: 7)
            e.setBuffers(
                [
                    self.colliderOwner, self.shapeType, self.shapeBuffer, self.colliderLocalPosition,
                    self.colliderLocalRotation, self.colliderFriction,
                ], offsets: Array(repeating: 0, count: 6), range: 8..<14)
            e.setBuffer(self.manifoldOfPair, offset: 0, index: 22)
            e.setBytes(&contactCapacity, length: 4, index: 23)
        }
        // Every pair but mesh SDF pairs: the shared pair narrow phase, one 32-thread threadgroup
        // per pair.
        // Primitive-only pairs (no convex hulls, no mesh SDFs) and pairs claimed by an injected
        // `RigidContactCustomNarrowPhase` run 1 thread per pair (32 pairs/threadgroup, 16 KB TG SRAM).
        if hasPrimitiveColliders || customNarrowPhase != nil {
            encoder.setComputePipelineState(library.pipeline(CollisionShaderLibrary.pairSoloKernel))
            bindNarrowPhase(encoder)
            encoder.setBuffers(
                [
                    pairRecords, pairColliderHulls, pairHulls, pairHullBounds, pairHullEdges, pairVertices, pairPlanes,
                    pairFaces,
                ], offsets: Array(repeating: 0, count: 8), range: 14..<22)
            encoder.setBuffers(
                [pairFaceVertices, pairEdges, pairVertAdjRanges, pairVertAdjNeighbors],
                offsets: [0, 0, 0, 0], range: 24..<28)
            encoder.dispatchThreadgroups(
                indirectBuffer: dispatchArgs, indirectBufferOffset: 36,
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        // Pairs involving a convex hull use one 32-thread SIMD group per pair.
        if hasConvexHulls {
            encoder.setComputePipelineState(library.pipeline(CollisionShaderLibrary.pairKernel))
            bindNarrowPhase(encoder)
            encoder.setBuffers(
                [
                    pairRecords, pairColliderHulls, pairHulls, pairHullBounds, pairHullEdges, pairVertices, pairPlanes,
                    pairFaces,
                ], offsets: Array(repeating: 0, count: 8), range: 14..<22)
            encoder.setBuffers(
                [pairFaceVertices, pairEdges, pairVertAdjRanges, pairVertAdjNeighbors],
                offsets: [0, 0, 0, 0], range: 24..<28)
            encoder.dispatchThreadgroups(
                indirectBuffer: dispatchArgs, indirectBufferOffset: 24,
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        if !meshSDFBuffers.isEmpty {
            // Pass 1 (when mesh-mesh pairs can exist): split up to `meshChunkMaxPairs` pairs across
            // `meshChunkCount` threadgroups each so single-pair scenes saturate the GPU.
            // Pass 2: one threadgroup per pair (indirect arguments at 24) merges chunk winners or
            // runs single-group queries for remaining/non-edge pairs.
            let mesh = library.pipeline("np_collide_mesh_sdf")
            encoder.setComputePipelineState(mesh)
            do {
                let e = encoder
                bindNarrowPhase(e)
                // The convex side of a mesh pair: the pair narrow phase's shapes and hulls.
                e.setBuffers(
                    [
                        self.pairRecords, self.pairColliderHulls, self.pairHulls, self.pairHullBounds, self.pairHullEdges,
                        self.pairVertices, self.pairPlanes, self.pairFaces,
                    ], offsets: Array(repeating: 0, count: 8), range: 14..<22)
                e.setBuffers([self.pairFaceVertices, self.pairEdges], offsets: [0, 0], range: 28..<30)
                e.setBuffers(self.meshSDFBuffers.map { Optional($0) }, offsets: [0, 0, 0], range: 24..<27)
                e.setBuffer(self.manifoldOverflow, offset: 0, index: 27)
                e.setBuffer(self.meshChunkScratch, offset: 0, index: 30)
            }
            let threads = min(256, mesh.maxTotalThreadsPerThreadgroup / 32 * 32)
            if meshChunkMaxPairs > 0 && meshChunkCount > 1 {
                encoder.dispatchThreadgroups(
                    MTLSize(width: meshChunkMaxPairs, height: meshChunkCount, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            }
            encoder.dispatchThreadgroups(
                indirectBuffer: dispatchArgs, indirectBufferOffset: 24,
                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        }

        try stage("contact export")
        // Which candidates have contacts, and each one's place among them.
        dispatchIndirect(encoder, "rigid_contact_flag_pairs") { e in
            e.setBuffers([self.manifoldOfPair, self.counters, self.pairScanCount], offsets: [0, 0, 0], range: 0..<3)
            e.setBytes(&candidateCapacity, length: 4, index: 3)
        }
        try scanActivePairs(capacity: pairCapacity)
        if let ordered = orderedExtraRows {
            // The narrow phase reserves extra rows in thread-arrival order; their place in the
            // stream comes from a scan in candidate order instead. The pair scan's metadata (the
            // active candidate prefix) serves this scan too; its own total keeps the pair total
            // for the header.
            dispatchIndirect(encoder, "rigid_contact_flag_extra_rows") { e in
                e.setBuffers([self.manifolds, self.manifoldOfPair, self.counters, ordered.count],
                             offsets: [0, 0, 0, 0], range: 0..<4)
                e.setBytes(&candidateCapacity, length: 4, index: 4)
            }
            encodeActivePairScan(encoder, input: ordered.count, output: ordered.start, total: ordered.total)
        }
        var extraCapacity = UInt32(mappedOverflowRowCapacity)
        dispatch(encoder, "rigid_contact_export_header", 1) { e in
            e.setBuffers([self.counters, self.header, self.scanTotal], offsets: [0, 0, 0], range: 0..<3)
            e.setBytes(&contactCapacity, length: 4, index: 3)
            e.setBytes(&extraCapacity, length: 4, index: 4)
        }
        dispatchIndirect(encoder, "rigid_contact_export") { e in
            e.setBuffers(
                [self.manifolds, self.counters, self.posLin, self.posAng, self.colliderRestitution],
                offsets: [0, 0, 0, 0, 0], range: 0..<5)
            e.setBytes(&P, length: MemoryLayout<CollisionParamsGPU>.stride, index: 5)
            e.setBuffers(
                [
                    self.records, self.materials, self.pairContactCounts, self.pairShapes,
                    self.pairFeatures, self.shapeIdentities, self.worldOrigins, self.pairWorlds,
                    self.header, self.worldPairDemand, self.worldFailures,
                ],
                offsets: Array(repeating: 0, count: 11), range: 6..<17)
            e.setBuffer(self.pairScanStart, offset: 0, index: 17)
            e.setBytes(&contactCapacity, length: 4, index: 18)
            e.setBuffer(self.manifoldOfPair, offset: 0, index: 19)
            e.setBuffer(self.manifoldOverflow, offset: 0, index: 20)
            e.setBuffer(self.pairExtraStarts, offset: 0, index: 21)
            // Read only when the producer has extra rows (then the scan above exists).
            e.setBuffer(self.orderedExtraRows?.start ?? self.pairExtraStarts, offset: 0, index: 22)
        }
        if activeStationary, let cache = stationaryCache {
            var hashSize = UInt32(cache.hashSize)
            var hashMask = UInt32(cache.hashSize - 1)
            dispatch(encoder, "np_clear_stationary_hash", cache.hashSize) { e in
                e.setBuffer(cache.hashKeyX, offset: 0, index: 0)
                e.setBytes(&hashSize, length: 4, index: 1)
            }
            dispatch(encoder, "np_build_stationary_hash", mappedContactPairCapacity) { e in
                e.setBuffers(
                    [
                        self.manifolds, self.counters, self.shapeType,
                        cache.hashKeyX, cache.hashKeyY, cache.hashSlots, cache.state,
                    ],
                    offsets: Array(repeating: 0, count: 7), range: 0..<7)
                e.setBytes(&contactCapacity, length: 4, index: 7)
                e.setBytes(&hashMask, length: 4, index: 8)
            }
            dispatch(encoder, "np_commit_stationary_cache", 1) { e in
                e.setBuffers([self.counters, self.header, cache.state], offsets: [0, 0, 0], range: 0..<3)
                e.setBytes(&contactCapacity, length: 4, index: 3)
                e.setBytes(&extraCapacity, length: 4, index: 4)
            }
        }
        encoder.endEncoding()
    }

    private func makeEncoder(_ command: MTLCommandBuffer, _ label: String) throws -> MTLComputeCommandEncoder {
        guard let encoder = command.makeComputeCommandEncoder() else { throw ProducerError.commandEncoderUnavailable }
        encoder.label = label
        useRigidSparseResources(on: encoder)
        return encoder
    }

    private func dispatch(
        _ encoder: MTLComputeCommandEncoder, _ name: String, _ count: Int,
        _ bind: (MTLComputeCommandEncoder) -> Void
    ) {
        guard count > 0 else { return }
        let pipeline = library.pipeline(name)
        encoder.setComputePipelineState(pipeline)
        bind(encoder)
        let width = min(pipeline.maxTotalThreadsPerThreadgroup, Self.scanThreadgroup)
        encoder.dispatchThreadgroups(
            MTLSize(width: (count + width - 1) / width, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
    }

    private func dispatchIndirect(
        _ encoder: MTLComputeCommandEncoder, _ name: String, argumentsOffset: Int = 0,
        _ bind: (MTLComputeCommandEncoder) -> Void
    ) {
        encoder.setComputePipelineState(library.pipeline(name))
        bind(encoder)
        encoder.dispatchThreadgroups(
            indirectBuffer: dispatchArgs, indirectBufferOffset: argumentsOffset,
            threadsPerThreadgroup: MTLSize(width: Self.pairThreadgroup, height: 1, depth: 1))
    }

    /// Exclusive scan of `count` uints (scan_blocks, scan_block_sums,
    /// scan_add_offsets).
    private func encodeScan(_ encoder: MTLComputeCommandEncoder, input: MTLBuffer, output: MTLBuffer, count: Int) {
        var c = UInt32(count)
        let blocks = (count + Self.scanBlock - 1) / Self.scanBlock
        precondition(
            count <= input.length / 4 && count <= output.length / 4
                && blocks <= scanBlockSums.length / 4, "GPU scan exceeds its buffers")
        guard blocks > 0 else { return }
        encoder.setComputePipelineState(library.pipeline("scan_blocks"))
        encoder.setBuffers([input, output, scanBlockSums], offsets: [0, 0, 0], range: 0..<3)
        encoder.setBytes(&c, length: 4, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: blocks, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.scanThreadgroup, height: 1, depth: 1))
        var blockCount = UInt32(blocks)
        encoder.setComputePipelineState(library.pipeline("scan_block_sums"))
        encoder.setBuffer(scanBlockSums, offset: 0, index: 0)
        encoder.setBytes(&blockCount, length: 4, index: 1)
        encoder.setBuffer(scanTotal, offset: 0, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: Self.scanThreadgroup, height: 1, depth: 1))
        dispatch(encoder, "scan_add_offsets", count) { e in
            e.setBuffers([output, self.scanBlockSums], offsets: [0, 0], range: 0..<2)
            e.setBytes(&c, length: 4, index: 2)
        }
    }

    /// Scan only the current device-counted candidate prefix. Stale tails are
    /// never read. The middle kernel always runs so an empty prefix clears total.
    private func encodeActivePairScan(_ encoder: MTLComputeCommandEncoder) {
        encodeActivePairScan(encoder, input: pairScanCount, output: pairScanStart, total: scanTotal)
    }

    private func encodeActivePairScan(
        _ encoder: MTLComputeCommandEncoder, input: MTLBuffer, output: MTLBuffer, total: MTLBuffer
    ) {
        let threads = MTLSize(width: Self.scanThreadgroup, height: 1, depth: 1)
        encoder.setComputePipelineState(library.pipeline("scan_blocks"))
        encoder.setBuffers([input, output, scanBlockSums], offsets: [0, 0, 0], range: 0..<3)
        encoder.setBuffer(scanMetadata, offset: 0, index: 3)
        encoder.dispatchThreadgroups(
            indirectBuffer: scanMetadata, indirectBufferOffset: 8, threadsPerThreadgroup: threads)
        encoder.setComputePipelineState(library.pipeline("scan_block_sums"))
        encoder.setBuffer(scanBlockSums, offset: 0, index: 0)
        encoder.setBuffer(scanMetadata, offset: 4, index: 1)
        encoder.setBuffer(total, offset: 0, index: 2)
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: threads)
        encoder.setComputePipelineState(library.pipeline("scan_add_offsets"))
        encoder.setBuffers([output, scanBlockSums], offsets: [0, 0], range: 0..<2)
        encoder.setBuffer(scanMetadata, offset: 0, index: 2)
        encoder.dispatchThreadgroups(
            indirectBuffer: scanMetadata, indirectBufferOffset: 20, threadsPerThreadgroup: threads)
    }

    // MARK: - Sizing rules (avbd-metal's)

    /// Floor of the hashed cell radius, metres.
    private static let minimumCellRadius: Float = 0.05
    /// Median radius assumed when no dynamic item exists, metres.
    private static let defaultMedianRadius: Float = 0.5
    /// Items larger than this multiple of the median dynamic radius are
    /// tested against everything instead of being hashed.
    private static let globalRadiusFactor: Float = 4
    /// Odd multiplier that spreads world indices over the cell-key space.
    private static let worldKeyMultiplier: UInt32 = 0x85EB_CA6B

    /// `bpSpeculativeCap` / `npSpeculativeCap` for one radius.
    static func speculativeCap(radius: Float, margin: Float) -> Float {
        min(0.25, max(4 * margin, 3 * radius))
    }

    static func radius(_ collider: SceneCollider, index: Int, convex: ConvexGPUUpload) -> Float {
        if convex.colliderAssetIDs[index] != UInt32.max { return convex.colliderRadii[index] }
        switch collider.shape {
        case .sphere: return collider.size.x / 2
        case .cylinder, .cone, .ellipsoid: return collider.shape.curvedBoundingRadius(size: collider.size)
        case .capsule: return collider.size.x / 2 + collider.size.y
        case .box: return length(collider.size * 0.5)
        }
    }

    static func nextPowerOfTwo(_ value: Int) -> Int {
        var result = 1
        while result < value { result <<= 1 }
        return result
    }
}

extension RigidContactGPUProducer {
    /// Capture the selected material witnesses of large convex hulls. Requests are
    /// (exported pair index, feature key) in solver row order, with -1 for an
    /// inactive row. Only the recording pass reads the producer's live buffers.
    package func recordPortalDifferentials(
        _ requests: MTLBuffer, rows: Int, into encoder: MTLComputeCommandEncoder
    ) throws -> MTLBuffer {
        let bytes = rows * 26 * MemoryLayout<SIMD4<Float>>.stride
        guard bytes <= device.maxBufferLength,
            let records = device.makeBuffer(length: bytes, options: .storageModePrivate),
            let indices = device.makeBuffer(length: 4 * contactPairCapacity, options: .storageModePrivate)
        else { throw ProducerError.allocationFailed("convex contact differential") }
        let (index, record) = try library.portalDifferentialPipelines()
        var bound = UInt32(contactPairCapacity)
        encoder.setComputePipelineState(index)
        encoder.setBuffers([manifoldOfPair, pairScanStart, counters], offsets: [0, 0, 0], range: 0..<3)
        encoder.setBytes(&bound, length: 4, index: 3)
        encoder.setBuffer(indices, offset: 0, index: 4)
        encoder.dispatchThreadgroups(
            indirectBuffer: dispatchArgs, indirectBufferOffset: 0,
            threadsPerThreadgroup: MTLSize(width: Self.pairThreadgroup, height: 1, depth: 1))
        encoder.setComputePipelineState(record)
        let tables = [
            requests, indices, manifolds, header, posLin, posAng, velLin, velAng,
            colliderOwner, shapeType, shapeBuffer, colliderLocalPosition, colliderLocalRotation,
            colliderFriction, pairRecords, pairColliderHulls, pairHulls, pairHullBounds, pairVertices,
        ]
        for (i, table) in tables.enumerated() { encoder.setBuffer(table, offset: 0, index: i) }
        var p = params
        p.dt = timeStep
        encoder.setBytes(&p, length: MemoryLayout<CollisionParamsGPU>.stride, index: 19)
        encoder.setBuffers([records, worldOrigins, pairWorlds], offsets: [0, 0, 0], range: 20..<23)
        encoder.dispatchThreadgroups(
            MTLSize(width: rows, height: 7, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        return records
    }

    /// Pose-independent capacity for recording compact adjoint tapes. The
    /// narrow phase's inline manifold limit bounds all other primitive pairs.
    package func backwardWitnessCapacity(upTo limit: Int) -> Int? {
        guard let pairs = precomputedPairs(limitDensity: false) else { return nil }
        let kinds = shapeType.contents().assumingMemoryBound(to: UInt32.self)
        let boundedKinds: Set<UInt32> = [
            ColliderKindGPU.box, ColliderKindGPU.sphere, ColliderKindGPU.capsule,
            ColliderKindGPU.cylinder, ColliderKindGPU.cone, ColliderKindGPU.ellipsoid,
            ColliderKindGPU.hull, ColliderKindGPU.plane,
        ]
        var counts = [Int](repeating: 0, count: layout.worldOrigins.count)
        for pair in pairs {
            let a = Int(pair.x), b = Int(pair.y)
            let w = max(layout.identities[a].world, layout.identities[b].world)
            let ka = kinds[a] & ~ColliderKindGPU.worldRoundAnchor
            let kb = kinds[b] & ~ColliderKindGPU.worldRoundAnchor
            guard boundedKinds.contains(ka), boundedKinds.contains(kb) else { return nil }
            let witnesses: Int
            if ka == ColliderKindGPU.plane || kb == ColliderKindGPU.plane {
                switch ka == ColliderKindGPU.plane ? kb : ka {
                case ColliderKindGPU.plane: witnesses = 0
                case ColliderKindGPU.sphere, ColliderKindGPU.ellipsoid: witnesses = 1
                case ColliderKindGPU.capsule: witnesses = 2
                case ColliderKindGPU.cylinder, ColliderKindGPU.cone: witnesses = 4
                default: witnesses = collisionMaxContacts
                }
            } else {
                witnesses = collisionMaxContacts
            }
            counts[Int(w)] += witnesses
            if counts[Int(w)] > limit { return nil }
        }
        return max(1, counts.max() ?? 0)
    }
}

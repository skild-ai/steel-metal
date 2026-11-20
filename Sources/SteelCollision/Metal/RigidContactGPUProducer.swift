import Foundation
import Metal
import simd
import SteelCore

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
public final class RigidContactGPUProducer: RigidContactMetalProducer, RigidContactMaterialEditing, RigidContactGeometryEditing, RigidPredictiveContactProducer {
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
        /// A support-mapped query found no certified witness.
        /// `shapes`: each collider's centre and kind, rotation, and dimensions with its support
        /// radius, twelve floats apiece, as the query had them. `stage` 1: no fallback of the
        /// recovery chain found a witness (`distances`: the failed GJK's distance and its valid and
        /// overlap bits); 2: a pair kept on its support gap alone found no surface witness
        /// (`distances`: the query's distance, the support gap, the last witness's distance).
        case convexQueryFailure(colliderA: Int, colliderB: Int, shapes: [Float], stage: Int, distances: [Float])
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
                return "\(required) pairs with contacts exceed the capacity \(capacity) (maxContactPairsPerBody)"
            case let .convexQueryFailure(a, b, shapes, stage, distances):
                return "convex query for colliders \(a)/\(b) found no certified witness "
                    + "(stage \(stage), distances \(distances), shapes \(shapes))"
            case .crossWorldPair(let pair): return "contact pair \(pair) joins two worlds"
            case let .worldPairCapacity(world, demand, capacity):
                return "world \(world) demanded \(demand) contact pairs, capacity \(capacity)"
            case .invalidBodyPose(let index): return "invalid pose for body \(index)"
            }
        }
    }

    public let device: MTLDevice
    let queue: MTLCommandQueue
    private var library: CollisionShaderLibrary
    private var scene: PhysicsScene
    private var policy: CollisionPairPolicy
    private var layout: ContactExportLayout
    private var convex: ConvexGPUUpload
    private var hierarchy: RigidBroadphaseHierarchy?

    public let bodyCount: Int
    public let colliderCount: Int
    /// Broad-phase pair (and exported pair) capacity.
    public let pairCapacity: Int
    /// Pairs with contacts the stream holds; `pairCapacity` is the broad phase's candidates.
    public let contactPairCapacity: Int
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
    private let hullRange, hullVertices, hullAssetID, hullHeaders, hullFaces, hullFaceIndices, hullEdges: MTLBuffer
    // Broad phase.
    private var fixedPairHeader: MTLBuffer?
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
    private let counters, dispatchArgs, manifolds, manifoldOfPair, poison: MTLBuffer
    private let records, materials, pairContactCounts, pairShapes, pairFeatures, pairWorlds, header: MTLBuffer
    private var shapeIdentities, worldOrigins, worldPairDemand, worldFailures: MTLBuffer

    private var encodedCommand: MTLCommandBuffer?
    /// Torus/hull pairs are validated once the export worlds are known
    /// (`configureRigidContactExport`), or before the first detection.
    private var torusHullPairsChecked = false
    private var params = CollisionParamsGPU()

    // MARK: - Construction

    /// - Parameters:
    ///   - maxPairsPerBody: candidate pairs (overlapping bounds) per enabled collider, at least
    ///     4096 in all. Dense or elongated scenes need more.
    ///   - maxContactPairsPerBody: pairs with contacts per enabled collider, at least 1024 in
    ///     all and never more than the candidates. Each has room for eight contacts; a
    ///     candidate without contacts takes none.
    ///   - filter: group rule and shape-pair filters on top of the scene's
    ///     own body exclusions.
    public init(
        scene: PhysicsScene, device: MTLDevice? = nil, maxPairsPerBody: Int = 16,
        maxContactPairsPerBody: Int = 12, filter: RigidCollisionFilter = RigidCollisionFilter()
    ) throws {
        precondition(maxPairsPerBody > 0, "maxPairsPerBody must be positive")
        precondition(maxContactPairsPerBody > 0, "maxContactPairsPerBody must be positive")
        precondition(
            scene.settings.collisionMargin >= 0 && scene.settings.collisionMargin.isFinite,
            "collision margin must be finite and nonnegative")
        guard let device = device ?? MTLCreateSystemDefaultDevice() else { throw ProducerError.noDevice }
        guard let queue = device.makeCommandQueue() else { throw ProducerError.noDevice }
        try scene.validateCollisionGeometry()
        self.device = device
        self.queue = queue
        self.scene = scene
        let policy = try CollisionPairPolicy(scene: scene, filter: filter)
        let layout = ContactExportLayout.identity(colliderCount: scene.colliders.count)
        let convex = try ConvexGPUUploadBuilder.makeConvexGPUUpload(scene: scene)
        let hierarchy = RigidBroadphaseHierarchy(scene: scene, convex: convex, policy: policy)
        self.policy = policy
        self.layout = layout
        self.convex = convex
        self.hierarchy = hierarchy
        library = try CollisionShaderLibrary.shared(
            device: device,
            clipWorkspaceVertices: ConvexHullGPU.clipWorkspaceVertices(
                largestSourceFace: convex.largestFaceVertexCount), wideEdgeIndices: convex.needsWideEdgeIndices, predictive: scene.settings.speculativeContactGapMax != nil)
        bodyCount = scene.bodies.count
        colliderCount = scene.colliders.count
        timeStep = scene.settings.dt

        let enabled = scene.colliders.indices.filter {
            scene.colliders[$0].collisionEnabled && policy.participates($0)
        }
        hasPotentialHullPair = Self.potentialHullPair(in: scene, convex: convex, enabled: enabled, policy: policy)
        // Small scenes are cheap; a saturated pair list would silently drop a
        // scheduling-dependent subset of pairs, so overflow fails instead.
        pairCapacity = max(4096, enabled.count * maxPairsPerBody)
        contactPairCapacity = min(pairCapacity, max(1024, enabled.count * maxContactPairsPerBody))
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
        shapeType = try array(
            scene.colliders.indices.map { index -> UInt32 in
                Self.colliderKind(scene.colliders[index], hull: convex.colliderAssetIDs[index] != UInt32.max)
            }, "colliderShapeType")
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
        hullRange = try array(convex.colliderRanges, "colliderHullRange")
        hullVertices = try array(convex.vertices, "convexHullVertices")
        hullAssetID = try array(convex.colliderAssetIDs, "colliderConvexAssetID")
        hullHeaders = try array(convex.hulls, "convexHulls")
        hullFaces = try array(convex.faces, "convexFaces")
        hullFaceIndices = try array(convex.faceVertexIndices, "convexFaceVertexIndices")
        hullEdges = try array(convex.edges, "convexEdges")

        // Broad phase.
        items = try buffer(max(1, itemCount) * MemoryLayout<BroadphaseItemGPU>.stride, "broadphaseItems")
        hashedIdx = try buffer(max(1, itemCount) * 4, "hashedItems")
        globalIdx = try buffer(max(1, itemCount) * 4, "globalItems")
        worldGlobals = try buffer(max(1, itemCount) * 4, "globalItemsByWorld")
        // A world has at least one item.
        globalRanges = try buffer((max(1, itemCount) + 1) * 8, "globalItemRanges")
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
        dispatchArgs = try buffer(3 * 4, "dispatchArgs")
        // A manifold for each pair with contacts, and each candidate's place among them.
        manifolds = try buffer(contactPairCapacity * MemoryLayout<ContactManifoldGPU>.stride, "manifolds")
        manifoldOfPair = try buffer(pairCapacity * 4, "manifoldOfPair")
        // Word 0: sticky failure flag; words 2-27: first failing pair.
        poison = try buffer(32 * 4, "convexQueryPoison")

        let slots = contactPairCapacity * collisionMaxContacts
        records = try buffer(slots * MemoryLayout<RigidContactRecord>.stride, "rigidContactRecords")
        materials = try buffer(slots * MemoryLayout<RigidContactMaterial>.stride, "rigidContactMaterials")
        pairContactCounts = try buffer(contactPairCapacity * 4, "rigidContactPairCounts")
        pairShapes = try buffer(contactPairCapacity * 8, "rigidContactPairShapes")
        pairFeatures = try buffer(slots * 4, "rigidContactPairFeatures")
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
        params.defaultShapeGap = scene.settings.collisionMargin / 2
        params.gridHashSize = UInt32(gridHashSize)
        params.maxPairs = UInt32(pairCapacity)
        params.frictionCombineMode = scene.settings.frictionCombineMode.rawValue
        params.restitutionCombineMode = scene.settings.restitutionCombineMode.rawValue
        params.newtonGroups = policy.newtonGroups ? 1 : 0
        params.numExcludedBodyPairs = UInt32(policy.excludedBodyPairs.count)
        params.numExcludedShapePairs = UInt32(policy.excludedShapePairs.count)
        uploadBroadphase()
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

    private static func colliderKind(_ collider: SceneCollider, hull: Bool) -> UInt32 {
        var kind: UInt32
        if collider.isInfinitePlane { kind = ColliderKindGPU.plane }
        else if hull {
            kind = ColliderKindGPU.hull
        } else {
            switch collider.shape {
            case .box: kind = ColliderKindGPU.box
            case .sphere: kind = ColliderKindGPU.sphere
            case .cylinder: kind = ColliderKindGPU.cylinder
            case .cone: kind = ColliderKindGPU.cone
            case .ellipsoid: kind = ColliderKindGPU.ellipsoid
            case .torus: kind = ColliderKindGPU.torus
            case .capsule: kind = ColliderKindGPU.capsule
            }
        }
        let centeredRound = collider.usesWorldSpaceRoundAnchor && collider.localPosition == .zero
            && (kind == ColliderKindGPU.sphere || kind == ColliderKindGPU.torus)
        return kind | (centeredRound ? ColliderKindGPU.worldRoundAnchor : 0)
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
        try scene.validateTorusHullPairs(policy: configured)
        torusHullPairsChecked = true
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
        self.layout = layout
        policy.worlds = layout.identities.map(\.world)
        uploadBroadphase()
        fixedPairHeader = nil
        if broadPhase == .precomputed || (broadPhase == .automatic && origins.count >= 1024),
            let schedule = precomputedPairs(limitDensity: broadPhase == .automatic)
        {
            schedule.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress { pairs.contents().copyMemory(from: base, byteCount: bytes.count) }
            }
            let n = UInt32(schedule.count)
            fixedPairHeader = try array([n, n, (n + 63) / 64, 1, 1], "precomputed pair dispatch")
        }
    }

    /// Shared colliders are static. Each potential pair therefore belongs to
    /// exactly one local world. Preserve ascending collider orientation and
    /// enumerate every allowed pair independently of the current pose.
    private func precomputedPairs(limitDensity: Bool) -> [SIMD2<UInt32>]? {
        var locals = [[Int]](repeating: [], count: layout.worldOrigins.count)
        var shared: [Int] = []
        for c in scene.colliders.indices where scene.colliders[c].collisionEnabled && policy.participates(c) {
            let w = layout.identities[c].world
            if w < 0 { shared.append(c) } else { locals[Int(w)].append(c) }
        }
        // Large per-world shape sets use the spatial broad phase.
        guard locals.allSatisfy({ $0.count + shared.count <= 64 }) else { return nil }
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
                        // Dense worlds benefit from spatial culling as bodies move.
                        guard schedule.count < pairCapacity,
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
        guard let command = queue.makeCommandBuffer() else { throw ProducerError.commandBufferUnavailable }
        command.label = "rigid contact detection"
        try encodeDetection(into: command)
        command.commit()
        command.waitUntilCompleted()
        if command.status == .error {
            throw ProducerError.commandFailed(command.error.map { "\($0)" } ?? "unknown")
        }
        try checkCompletedDetection()
        let values = header.contents().assumingMemoryBound(to: UInt32.self)
        return RigidContactMetalStream(
            records: records, materials: materials, pairContactCounts: pairContactCounts,
            pairShapes: pairShapes, pairFeatures: pairFeatures, pairWorlds: pairWorlds,
            pairCount: Int(values[0]), candidatePairCount: Int(values[1]), pairCapacity: contactPairCapacity)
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
    }

    public func setRigidContactGeometry(_ edits: [RigidContactGeometryEdit], worlds: Set<Int>?) throws {
        _ = try setRigidContactGeometryReportingChanges(edits, worlds: worlds)
    }

    public func setRigidContactGeometryReportingChanges(_ edits: [RigidContactGeometryEdit], worlds: Set<Int>?) throws -> Set<Int>? {
        guard !edits.isEmpty, worlds?.allSatisfy({ layout.worldOrigins.indices.contains($0) }) != false else {
            throw ProducerError.invalidEncoding("a geometry edit requires shapes and valid worlds")
        }
        try synchronize()
        let ids = layout.identities, byShape = Dictionary(grouping: ids.indices) { Int(ids[$0].shape) }
        let positions = posLin.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let rotations = posAng.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        func owner(_ body: Int, in world: Int) -> Transform {
            let p = positions[body], origin = layout.worldOrigins[world]
            return Transform(position: F3(p.x, p.y, p.z) - origin, rotation: Quat(vector: rotations[body]))
        }
        var updated = scene, upload = convex, targets = Set<Int>()
        // Shared targets have one physical collider. Check every world's donor before
        // publishing that collider, including when the caller asks to edit all worlds.
        let requests = edits.flatMap { edit -> [RigidContactGeometryEdit] in
            guard worlds == nil, edit.world == nil, layout.worldOrigins.count > 1,
                  byShape[edit.shape]?.contains(where: { ids[$0].world < 0 }) == true else { return [edit] }
            return layout.worldOrigins.indices.map { w in
                .init(shape: edit.shape, source: edit.source, world: w, pose: edit.pose, staticPose: edit.staticPose,
                      donorFrame: edit.donorFrame, donorStatic: edit.donorStatic, gap: edit.gap, margin: edit.margin)
            }
        }
        for edit in requests {
            guard edit.source != nil || edit.pose != nil || edit.gap != nil || edit.margin != nil,
                  [edit.gap, edit.margin].compactMap({ $0 }).allSatisfy({ $0.isFinite && abs($0) <= .greatestFiniteMagnitude / 4 }),
                  edit.world.map({ layout.worldOrigins.indices.contains($0) }) != false else {
                throw ProducerError.invalidEncoding("shape edit requires a source or pose and a valid world")
            }
            if let pose = edit.pose {
                guard pose.position.x.isFinite, pose.position.y.isFinite, pose.position.z.isFinite,
                      abs(simd_length_squared(pose.rotation.vector) - 1) < 1e-4 else {
                    throw ProducerError.invalidEncoding("shape pose needs a finite translation and unit rotation")
                }
            }
            guard let all = byShape[edit.shape], let donors = byShape[edit.source ?? edit.shape] else {
                throw ProducerError.invalidEncoding("shape or source does not exist")
            }
            let selected = all.filter { i in
                let w = Int(ids[i].world)
                return w < 0 || (worlds?.contains(w) != false && (edit.world == nil || edit.world == w))
            }
            guard !selected.isEmpty, worlds == nil || layout.worldOrigins.count == 1 || !selected.contains(where: { ids[$0].world < 0 }) else {
                throw ProducerError.invalidEncoding("a shared collider geometry must be changed for every world")
            }
            for i in selected {
                let identityWorld = Int(ids[i].world)
                let domain = identityWorld >= 0 ? identityWorld : edit.world ?? 0
                var dst = scene.colliders[i], j = i
                if edit.source != nil {
                    let native = donors.first { Int(ids[$0].world) == domain } ?? donors.first { ids[$0].world < 0 }
                    guard let native else { throw ProducerError.invalidEncoding("source geometry does not exist in the selected world") }
                    j = native
                    let src = scene.colliders[j]
                    let receiver = dst.sourceLocalPose
                    dst.inlineHullSourceCenter = src.inlineHullSourceCenter
                    dst.sourceLocalPose = receiver
                    dst.shape = src.shape
                    dst.size = src.size
                    dst.convexAssetID = src.convexAssetID
                    dst.convexHullVertices = src.convexHullVertices
                    dst.convexFaceLoops = src.convexFaceLoops
                    dst.isInfinitePlane = src.isInfinitePlane
                    guard !dst.isInfinitePlane || !scene.bodies[dst.body].isDynamic else {
                        throw ProducerError.invalidEncoding("an infinite plane requires a static owner")
                    }
                }
                if let gap = edit.gap { dst.contactGap = gap }
                if let margin = edit.margin { dst.surfaceMargin = margin }
                if var pose = edit.pose {
                    if let donorFrame = edit.donorFrame {
                        let src = scene.colliders[j]
                        var leaf = src.sourceLocalPose
                        if edit.donorStatic { leaf = owner(src.body, in: domain) * leaf }
                        pose = pose * donorFrame.inverse * leaf
                    }
                    if edit.staticPose { pose = owner(dst.body, in: domain).inverse * pose }
                    dst.sourceLocalPose = pose
                }
                let asset = convex.colliderAssetIDs[j]
                if !targets.insert(i).inserted {
                    let previous = updated.colliders[i]
                    guard previous.shape == dst.shape, previous.size == dst.size, previous.isInfinitePlane == dst.isInfinitePlane,
                          previous.inlineHullSourceCenter == dst.inlineHullSourceCenter,
                          previous.contactGap == dst.contactGap, previous.surfaceMargin == dst.surfaceMargin,
                          upload.colliderAssetIDs[i] == asset, simd_distance_squared(previous.localPosition, dst.localPosition) < 1e-12,
                          abs(simd_dot(previous.localRotation.vector, dst.localRotation.vector)) > 1 - 1e-6 else {
                        throw ProducerError.invalidEncoding("a shared collider cannot take different per-world geometries")
                    }
                    continue
                }
                upload.colliderAssetIDs[i] = asset
                upload.colliderRanges[i] = convex.colliderRanges[j]
                upload.colliderRadii[i] = convex.colliderRadii[j]
                let center = asset != UInt32.max ? upload.records[Int(asset)].sourceCenter : .zero
                upload.colliderLocalPositions[i] = dst.localPosition + dst.localRotation.act(center)
                updated.colliders[i] = dst
            }
        }
        var changedWorlds = Set<Int>()
        for i in targets {
            let old = scene.colliders[i], new = updated.colliders[i]
            guard old.shape != new.shape || old.size != new.size || old.isInfinitePlane != new.isInfinitePlane
                    || old.inlineHullSourceCenter != new.inlineHullSourceCenter
                    || old.contactGap != new.contactGap || old.surfaceMargin != new.surfaceMargin
                    || convex.colliderAssetIDs[i] != upload.colliderAssetIDs[i] || old.localPosition != new.localPosition
                    || (old.localRotation.vector != new.localRotation.vector && old.localRotation.vector != -new.localRotation.vector)
            else { continue }
            let w = Int(ids[i].world)
            if w < 0 { changedWorlds.formUnion(layout.worldOrigins.indices) } else { changedWorlds.insert(w) }
        }
        guard !changedWorlds.isEmpty else { return [] }
        try updated.validateTorusHullPairs(policy: policy)
        let tree = RigidBroadphaseHierarchy(scene: updated, convex: upload, policy: policy)
        let count = tree?.proxies.count ?? colliderCount
        let product = count.multipliedReportingOverflow(by: max(0, count - 1))
        let pairLimit = max(1, min(pairCapacity, product.overflow ? pairCapacity : product.partialValue / 2))
        // Switching a plane into or out of a compound can change its proxy count.
        // Allocate every larger work buffer before replacing any live geometry.
        let scan = max(pairCapacity, count)
        let requirements: [(ReferenceWritableKeyPath<RigidContactGPUProducer, MTLBuffer>, Int)] = [
            (\.items, count * MemoryLayout<BroadphaseItemGPU>.stride), (\.hashedIdx, count * 4),
            (\.globalIdx, count * 4), (\.worldGlobals, count * 4),
            (\.globalRanges, (max(count, layout.worldOrigins.count) + 1) * 8), (\.cellItems, count * 4),
            (\.cellItemsSorted, count * 4), (\.itemCellSlot, count * 8), (\.itemCellCoordinate, count * 16),
            (\.bvhNodes, (tree?.nodes.count ?? 0) * MemoryLayout<ColliderBVHNodeGPU>.stride),
            (\.proxyLeaves, (tree?.leaves.count ?? 0) * 4), (\.proxyPairs, tree == nil ? 0 : pairLimit * 8),
            (\.pairScanCount, scan * 4), (\.pairScanStart, scan * 4),
            (\.scanBlockSums, ((max(scan, gridHashSize) + Self.scanBlock - 1) / Self.scanBlock + 1) * 4),
        ]
        let growth = try requirements.compactMap { path, bytes -> (ReferenceWritableKeyPath<RigidContactGPUProducer, MTLBuffer>, MTLBuffer)? in
            let old = self[keyPath: path]
            guard bytes > old.length else { return nil }
            guard let b = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw ProducerError.allocationFailed(old.label ?? "edited broad phase")
            }
            b.label = old.label
            return (path, b)
        }
        for (path, b) in growth { self[keyPath: path] = b }
        scene = updated
        convex = upload
        hierarchy = tree
        itemCount = count
        proxyPairCapacity = pairLimit
        let enabled = updated.colliders.indices.filter { updated.colliders[$0].collisionEnabled && policy.participates($0) }
        hasPotentialHullPair = Self.potentialHullPair(in: updated, convex: upload, enabled: enabled, policy: policy)
        for i in targets {
            let c = updated.colliders[i], hull = upload.colliderAssetIDs[i]
            let coefficients = colliderFriction.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            coefficients[i].z = c.surfaceMargin
            coefficients[i].w = c.contactGap == nil ? 0 : 1
            shapeType.contents().assumingMemoryBound(to: UInt32.self)[i] = Self.colliderKind(c, hull: hull != UInt32.max)
            shapeBuffer.contents().assumingMemoryBound(to: SIMD4<Float>.self)[i] = SIMD4(c.size, Self.radius(c, index: i, convex: upload))
            colliderLocalPosition.contents().assumingMemoryBound(to: SIMD4<Float>.self)[i] = SIMD4(upload.colliderLocalPositions[i], c.contactGap ?? params.defaultShapeGap)
            colliderLocalRotation.contents().assumingMemoryBound(to: SIMD4<Float>.self)[i] = c.localRotation.vector
            hullAssetID.contents().assumingMemoryBound(to: UInt32.self)[i] = hull
            hullRange.contents().assumingMemoryBound(to: SIMD2<UInt32>.self)[i] = upload.colliderRanges[i]
        }
        if let tree {
            tree.nodes.withUnsafeBytes { if let p = $0.baseAddress { bvhNodes.contents().copyMemory(from: p, byteCount: $0.count) } }
            tree.leaves.withUnsafeBytes { if let p = $0.baseAddress { proxyLeaves.contents().copyMemory(from: p, byteCount: $0.count) } }
        }
        uploadBroadphase()
        return changedWorlds
    }

    /// Detect and copy the contacts to the host, sorted by (world, shapeA,
    /// shapeB, feature). Overflow beyond `capacity` follows
    /// `RigidContactStream.append`: trailing contacts are dropped and counted
    /// in `candidateCount`.
    public func detectRigidContacts(capacity: Int) throws -> RigidContactStream {
        precondition(capacity >= 0, "contact capacity must be nonnegative")
        let stream = try detectRigidContactsMetal()
        let recordPointer = records.contents().assumingMemoryBound(to: RigidContactRecord.self)
        let materialPointer = materials.contents().assumingMemoryBound(to: RigidContactMaterial.self)
        let counts = pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)
        var exported: [(RigidContactRecord, RigidContactMaterial)] = []
        for pair in 0..<stream.pairCount {
            for contact in 0..<Int(counts[pair]) {
                let slot = pair * collisionMaxContacts + contact
                exported.append((recordPointer[slot], materialPointer[slot]))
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

    /// Hull-query statistics of the last completed detection.
    public var lastConvexQueryStatistics: ConvexQueryStatistics {
        let c = counters.contents().assumingMemoryBound(to: UInt32.self)
        var s = ConvexQueryStatistics()
        s.mprAccepted = Int(c[CollisionCounters.convexMPRAccepted])
        s.gjkSeparated = Int(c[CollisionCounters.convexGJKSeparated])
        s.boundsSeparated = Int(c[CollisionCounters.convexBoundsSeparated])
        s.recoveredSwapped = Int(c[CollisionCounters.convexRecoveredSwapped])
        s.recoveredEnlarged = Int(c[CollisionCounters.convexRecoveredEnlarged])
        s.recoveredFace = Int(c[CollisionCounters.convexRecoveredFace])
        s.recoveredSAT = Int(c[CollisionCounters.convexRecoveredSAT])
        s.satQueries = Int(c[CollisionCounters.convexSATQueries])
        s.satEdgeAxesTested = Int(c[CollisionCounters.convexSATEdgeAxesTested])
        s.satEdgePairsPruned = Int(c[CollisionCounters.convexSATEdgePairsPruned])
        s.edgePairTests = Int(c[CollisionCounters.convexEdgePairTests])
        s.failures = Int(c[CollisionCounters.convexQueryFailures])
        return s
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
        if failure.contains(.geometry) {
            let words = poison.contents().assumingMemoryBound(to: UInt32.self)
            let shapes = UnsafeBufferPointer(
                start: poison.contents().advanced(by: 16).assumingMemoryBound(to: Float.self), count: 24)
            throw ProducerError.convexQueryFailure(
                colliderA: Int(words[2]), colliderB: Int(words[3]), shapes: Array(shapes), stage: Int(words[28]),
                distances: (29...31).map { Float(bitPattern: words[$0]) })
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
    }

    /// The speculative look-ahead follows the consumer's substep.
    public func setRigidPredictionGap(_ cap: Float) throws {
        guard cap.isFinite && cap >= 0 else { throw ProducerError.invalidEncoding("invalid speculative contact gap") }
        guard params.predictiveMax != cap else { return }
        try synchronize()
        library = try CollisionShaderLibrary.shared(device: device,
            clipWorkspaceVertices: ConvexHullGPU.clipWorkspaceVertices(largestSourceFace: convex.largestFaceVertexCount),
            wideEdgeIndices: convex.needsWideEdgeIndices, predictive: true)
        params.predictiveMax = cap
        uploadBroadphase()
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
                pairCapacity: contactPairCapacity), header: header)
    }

    // MARK: - Encoding

    private static let scanThreadgroup = 256
    /// Elements per scan block: 256 threads x 4 grains (10_scan.metal).
    private static let scanBlock = 1024
    /// Threads per group of the per-pair kernels (indirect dispatch args).
    private static let pairThreadgroup = 64

    private func encodeDetection(into command: MTLCommandBuffer) throws {
        if !torusHullPairsChecked {
            try scene.validateTorusHullPairs(policy: policy)
            torusHullPairsChecked = true
        }
        var P = params
        P.dt = timeStep
        P.cellSize = cellSize
        P.numHashed = UInt32(numHashed)
        P.numGlobals = UInt32(numGlobals)
        P.worldPairCapacity = UInt32(worldPairCapacity ?? 0)
        P.worldFailureMode = isolatesWorldFailures ? 1 : 0

        guard let clear = command.makeBlitCommandEncoder() else { throw ProducerError.commandEncoderUnavailable }
        clear.label = "collision clear"
        clear.fill(buffer: counters, range: 0..<counters.length, value: 0)
        if fixedPairHeader == nil { clear.fill(buffer: cellCount, range: 0..<(gridHashSize * 4), value: 0) }
        clear.fill(buffer: worldPairDemand, range: 0..<worldPairDemand.length, value: 0)
        clear.fill(buffer: worldFailures, range: 0..<worldFailures.length, value: 0)
        if let fixedPairHeader {
            clear.copy(from: fixedPairHeader, sourceOffset: 0, to: counters, destinationOffset: 0, size: 8)
            clear.copy(from: fixedPairHeader, sourceOffset: 8, to: dispatchArgs, destinationOffset: 0, size: 12)
        }
        clear.endEncoding()

        // Encoder boundaries follow avbd-metal: a new encoder at every stage,
        // and always before an indirect dispatch whose arguments the previous
        // stage wrote.
        var encoder = try makeEncoder(command, "broad phase")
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
        if fixedPairHeader == nil {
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
        var candidateCapacity = UInt32(pairCapacity), contactCapacity = UInt32(contactPairCapacity)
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
                    self.colliderLocalRotation, self.colliderFriction, self.hullRange, self.hullVertices,
                    self.hullAssetID, self.hullHeaders, self.hullFaces, self.hullFaceIndices,
                    self.hullEdges, self.poison, self.manifoldOfPair,
                ], offsets: Array(repeating: 0, count: 15), range: 8..<23)
            e.setBytes(&contactCapacity, length: 4, index: 23)
        }
        dispatchIndirect(encoder, "np_collide_analytic", bindNarrowPhase)
        if hasPotentialHullPair {
            dispatchIndirect(encoder, "np_collide_convex", bindNarrowPhase)
        }

        try stage("contact export")
        // Which candidates have contacts, and each one's place among them.
        dispatchIndirect(encoder, "rigid_contact_flag_pairs") { e in
            e.setBuffers([self.manifoldOfPair, self.counters, self.pairScanCount], offsets: [0, 0, 0], range: 0..<3)
            e.setBytes(&candidateCapacity, length: 4, index: 3)
        }
        try scanActivePairs(capacity: pairCapacity)
        dispatch(encoder, "rigid_contact_export_header", 1) { e in
            e.setBuffers([self.counters, self.header, self.scanTotal], offsets: [0, 0, 0], range: 0..<3)
            e.setBytes(&contactCapacity, length: 4, index: 3)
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
        }
        encoder.endEncoding()
    }

    private func makeEncoder(_ command: MTLCommandBuffer, _ label: String) throws -> MTLComputeCommandEncoder {
        guard let encoder = command.makeComputeCommandEncoder() else { throw ProducerError.commandEncoderUnavailable }
        encoder.label = label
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
        _ encoder: MTLComputeCommandEncoder, _ name: String,
        _ bind: (MTLComputeCommandEncoder) -> Void
    ) {
        encoder.setComputePipelineState(library.pipeline(name))
        bind(encoder)
        encoder.dispatchThreadgroups(
            indirectBuffer: dispatchArgs, indirectBufferOffset: 0,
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
        let threads = MTLSize(width: Self.scanThreadgroup, height: 1, depth: 1)
        encoder.setComputePipelineState(library.pipeline("scan_blocks"))
        encoder.setBuffers([pairScanCount, pairScanStart, scanBlockSums], offsets: [0, 0, 0], range: 0..<3)
        encoder.setBuffer(scanMetadata, offset: 0, index: 3)
        encoder.dispatchThreadgroups(
            indirectBuffer: scanMetadata, indirectBufferOffset: 8, threadsPerThreadgroup: threads)
        encoder.setComputePipelineState(library.pipeline("scan_block_sums"))
        encoder.setBuffer(scanBlockSums, offset: 0, index: 0)
        encoder.setBuffer(scanMetadata, offset: 4, index: 1)
        encoder.setBuffer(scanTotal, offset: 0, index: 2)
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: threads)
        encoder.setComputePipelineState(library.pipeline("scan_add_offsets"))
        encoder.setBuffers([pairScanStart, scanBlockSums], offsets: [0, 0], range: 0..<2)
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
        case .torus: return collider.size.x + collider.size.y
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

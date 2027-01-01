// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// Selects how the GPU producer obtains narrow-phase candidate pairs.
public enum RigidBroadPhase: Sendable {
    case automatic, spatialGrid, precomputed
}

/// A collision scene bound to a solver's body layout: everything a producer needs to serve a
/// solver whose bodies are numbered differently from the collision scene (Steel's tree order) and
/// batched into several worlds.
///
/// It is built from a one-world template. Several worlds replicate the template in place (no
/// spacing); the export identities give every copy the template's collider index as its solver
/// shape and its own world, so the producers' world filter keeps the copies apart. Static
/// colliders that nothing in the template refers to are shared by every world (one ground for all). The solver's
/// `contactBodyOfShape` maps template collider indices to its replica-local bodies.
public struct RigidContactBinding {
    /// Default candidate pair budget per collider for compiled scenes.
    public static let defaultMaxPairsPerBody = 48

    /// The collision scene of every world.
    public let scene: PhysicsScene
    /// Collision-scene body of every solver body, all worlds, world-major.
    public let bodyTargets: [Int]
    /// Solver identity of every collider; nil for one world, where collider index and solver
    /// shape agree.
    public let identities: [RigidContactShapeIdentity]?
    public let worldOrigins: [F3]
    /// Group rule and shape-pair filters for the replicated scene.
    public let filter: RigidCollisionFilter
    /// Number of solver worlds.
    public let worldCount: Int

    /// - Parameters:
    ///   - template: one world's collision scene.
    ///   - bodyOfSolverBody: template body of every solver body of one world.
    ///   - worlds: solver worlds; the template is replicated that many times.
    ///   - filter: the template's filter; Newton groups and shape-pair filters are replicated with
    ///     the colliders.
    public init(
        template: PhysicsScene, bodyOfSolverBody local: [Int], worlds: Int,
        filter: RigidCollisionFilter = RigidCollisionFilter()
    ) throws {
        guard worlds >= 1 else { throw CollisionConfigurationError.invalidLayout("a binding needs at least one world") }
        guard local.allSatisfy({ template.bodies.indices.contains($0) }) else {
            throw CollisionConfigurationError.invalidLayout("a solver body maps to no body of the collision template")
        }
        if case .newton(let groups) = filter.groupRule, groups.count != template.colliders.count {
            throw CollisionConfigurationError.invalidLayout(
                "Newton groups need one entry per collider (\(groups.count) for \(template.colliders.count))")
        }
        for pair in filter.excludedShapePairs {
            guard pair.x != pair.y, template.colliders.indices.contains(Int(pair.x)),
                template.colliders.indices.contains(Int(pair.y))
            else { throw CollisionConfigurationError.invalidLayout("shape filter pair \(pair) is out of range") }
        }
        worldCount = worlds
        guard worlds > 1 else {
            scene = template
            bodyTargets = local
            identities = nil
            worldOrigins = [.zero]
            self.filter = filter
            return
        }
        var (replicated, replicas) = template.replicated(count: worlds, spacing: .zero)
        // Static geometry that no joint, spring or exclusion refers to is the same in every world:
        // the first replica's copy is shared (world -1) and the others are disabled, so the broad
        // phase tests one ground against every world instead of one ground per world.
        var related = Set<Int>()
        for joint in template.joints {
            related.insert(joint.bodyA)
            related.insert(joint.bodyB)
        }
        for spring in template.springs {
            related.insert(spring.bodyA)
            related.insert(spring.bodyB)
        }
        for pair in template.collisionExclusions {
            related.insert(pair.bodyA)
            related.insert(pair.bodyB)
        }
        let shared = template.colliders.map { collider in
            !template.bodies[collider.body].isDynamic && !related.contains(collider.body)
        }
        for replica in replicas.dropFirst() {
            for c in template.colliders.indices where shared[c] {
                replicated.colliders[replica.collider(c)].collisionEnabled = false
            }
        }
        scene = replicated
        bodyTargets = replicas.flatMap { replica in local.map { replica.body($0) } }
        identities = replicas.flatMap { replica in
            template.colliders.indices.map {
                RigidContactShapeIdentity(shape: Int32($0), world: shared[$0] ? -1 : Int32(replica.index))
            }
        }
        worldOrigins = Array(repeating: .zero, count: worlds)
        var replicatedFilter = filter
        if case .newton(let groups) = filter.groupRule {
            replicatedFilter.groupRule = .newton(groups: replicas.flatMap { _ in groups })
        }
        replicatedFilter.excludedShapePairs = replicas.flatMap { replica in
            filter.excludedShapePairs.map { pair in
                // All replicas meet the first copy of a shared static shape.
                // Exclude that live collider instead of its disabled local copy.
                let a = shared[Int(pair.x)] ? pair.x : pair.x + Int32(replica.colliderBase)
                let b = shared[Int(pair.y)] ? pair.y : pair.y + Int32(replica.colliderBase)
                return SIMD2(a, b)
            }
        }
        self.filter = replicatedFilter
    }

    /// Build a contact binding directly from a pre-assembled multi-world `PhysicsScene` whose worlds
    /// may have distinct shapes, convex hulls, `MeshSDF`s, primitive sizes, materials, body counts,
    /// or compound-shape decompositions.
    public init(
        heterogeneousScene: PhysicsScene,
        bodyTargets: [Int],
        identities: [RigidContactShapeIdentity],
        worldOrigins: [F3],
        filter: RigidCollisionFilter = RigidCollisionFilter(),
        worldCount: Int
    ) throws {
        guard worldCount >= 1 else {
            throw CollisionConfigurationError.invalidLayout("a binding needs at least one world")
        }
        guard worldOrigins.count == worldCount else {
            throw CollisionConfigurationError.invalidLayout("worldOrigins count (\(worldOrigins.count)) must match worldCount (\(worldCount))")
        }
        guard bodyTargets.allSatisfy({ $0 == -1 || heterogeneousScene.bodies.indices.contains($0) }) else {
            throw CollisionConfigurationError.invalidLayout("a solver body target exceeds heterogeneous collision scene bodies")
        }
        // Validate identities and filter up front so bad mappings fail eagerly.
        _ = try ContactExportLayout(identities: identities, worldOrigins: worldOrigins, scene: heterogeneousScene)
        if case .newton(let groups) = filter.groupRule, groups.count != heterogeneousScene.colliders.count {
            throw CollisionConfigurationError.invalidLayout(
                "Newton groups need one entry per collider (\(groups.count) for \(heterogeneousScene.colliders.count))")
        }
        for pair in filter.excludedShapePairs {
            guard pair.x != pair.y,
                  heterogeneousScene.colliders.indices.contains(Int(pair.x)),
                  heterogeneousScene.colliders.indices.contains(Int(pair.y))
            else {
                throw CollisionConfigurationError.invalidLayout("shape filter pair \(pair) is out of range")
            }
        }
        self.scene = heterogeneousScene
        self.bodyTargets = bodyTargets
        self.identities = identities
        self.worldOrigins = worldOrigins
        self.filter = filter
        self.worldCount = worldCount
    }

    /// The CPU producer (the oracle), configured with the export identities.
    public func makeCPUProducer() throws -> RigidContactCPUProducer {
        let producer = try RigidContactCPUProducer(scene: scene, filter: filter)
        if let identities {
            try producer.configureRigidContactExport(shapes: identities, worldOrigins: worldOrigins)
        }
        return producer
    }

    /// The Metal producer, configured with the export identities.
    public func makeGPUProducer(
        maxPairsPerBody: Int = Self.defaultMaxPairsPerBody, maxContactPairsPerBody: Int = 12,
        contactPairBudget: Int? = nil, device: MTLDevice? = nil, broadPhase: RigidBroadPhase = .automatic,
        reuseStationaryContacts: Bool = false,
        customNarrowPhase: RigidContactCustomNarrowPhase? = nil
    ) throws -> RigidContactGPUProducer {
        try makeGPUProducer(
            maxPairsPerBody: maxPairsPerBody, maxContactPairsPerBody: maxContactPairsPerBody,
            contactPairBudget: contactPairBudget, device: device, broadPhase: broadPhase,
            reuseStationaryContacts: reuseStationaryContacts,
            sharedQueue: nil, sharedSparseContext: nil, sharedAssets: nil,
            customNarrowPhase: customNarrowPhase)
    }

    /// Package overload accepting shared queue, Metal 4 sparse context, and deduplicated geometry assets.
    package func makeGPUProducer(
        maxPairsPerBody: Int = Self.defaultMaxPairsPerBody, maxContactPairsPerBody: Int = 12,
        contactPairBudget: Int? = nil, device: MTLDevice? = nil, broadPhase: RigidBroadPhase = .automatic,
        reuseStationaryContacts: Bool = false,
        sharedQueue: MTLCommandQueue?, sharedSparseContext: AnyObject?,
        sharedAssets: RigidContactGPUProducer.SharedAssetsBinding?,
        customNarrowPhase: RigidContactCustomNarrowPhase? = nil
    ) throws -> RigidContactGPUProducer {
        let layout = try identities.map { try ContactExportLayout(identities: $0, worldOrigins: worldOrigins, scene: scene) }
        let producer = try RigidContactGPUProducer(
            scene: scene, device: device, maxPairsPerBody: maxPairsPerBody,
            maxContactPairsPerBody: maxContactPairsPerBody, contactPairBudget: contactPairBudget, filter: filter,
            exportLayout: layout, reuseStationaryContacts: reuseStationaryContacts,
            sharedQueue: sharedQueue, sharedSparseContext: sharedSparseContext, sharedAssets: sharedAssets,
            customNarrowPhase: customNarrowPhase)
        if let layout {
            try producer.configureRigidContactExport(shapes: layout.identities, worldOrigins: layout.worldOrigins, broadPhase: broadPhase)
        } else if broadPhase == .precomputed {
            let single = ContactExportLayout.identity(colliderCount: scene.colliders.count)
            try producer.configureRigidContactExport(shapes: single.identities, worldOrigins: worldOrigins, broadPhase: broadPhase)
        }
        return producer
    }
}

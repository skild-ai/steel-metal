import simd
import SteelCore

/// Namespace of the CPU narrow-phase routines (`AnalyticNarrowPhase.swift`).
enum CPUNarrowPhase {}

/// The pose and analytic shape one narrow-phase routine sees: a collider
/// placed at its world pose. Owner bodies are passed in the same form; their
/// `size`/`shape` are then unused.
struct CollisionProxy {
    var positionLin: F3
    var positionAng: Quat
    /// Full box extents; sphere: x = diameter; capsule: x = cylinder length,
    /// y = radius; torus: x = major radius, y = minor radius.
    var size: F3
    var shape: BodyShape
    /// Linear and angular velocity. For an owner body, the body-origin
    /// velocity; for a collider proxy, the velocity of the collider centre.
    var velocityLin: F3 = .zero
    var velocityAng: F3 = .zero

    init(
        position: F3, rotation: Quat, size: F3 = .zero, shape: BodyShape = .box,
        velocity: F3 = .zero, angularVelocity: F3 = .zero
    ) {
        positionLin = position
        positionAng = rotation
        self.size = size
        self.shape = shape
        velocityLin = velocity
        velocityAng = angularVelocity
    }
}

/// One narrow-phase contact before export. `rA`/`rB` follow the anchor
/// convention of the routine that produced them (see `AnalyticNarrowPhase`).
struct CPUContactPoint {
    var featureKey: Int32 = 0
    var rA: F3 = .zero
    var rB: F3 = .zero
    var normalAB: F3?
}

/// Scene validation failures that make a collision scene unusable.
public enum CollisionSceneError: Error, Equatable, Sendable, CustomStringConvertible {
    case invalidCurvedDimensions(collider: Int)
    case invalidContactGap(collider: Int)
    case invalidColliderOwner(collider: Int, body: Int)
    case invalidAssetReference(collider: Int, asset: Int)
    case conflictingAssetSources(collider: Int)
    case invalidAssetGeometry(asset: String, reason: String)
    /// Tori are non-convex and have no support map; a torus may not meet a
    /// convex hull (the same restriction as avbd-metal).
    case unsupportedTorusHull(colliderA: Int, colliderB: Int)

    public var description: String {
        switch self {
        case let .invalidCurvedDimensions(collider): return "collider \(collider) has invalid curved dimensions"
        case let .invalidContactGap(collider): return "collider \(collider) surface margin and gap must be finite"
        case let .invalidColliderOwner(collider, body):
            return "collider \(collider) has invalid body owner \(body)"
        case let .invalidAssetReference(collider, asset):
            return "collider \(collider) references missing convex asset \(asset)"
        case let .conflictingAssetSources(collider):
            return "collider \(collider) supplies multiple collision geometry sources"
        case let .invalidAssetGeometry(asset, reason):
            return "convex asset \(asset) is invalid: \(reason)"
        case let .unsupportedTorusHull(colliderA, colliderB):
            return "convex hull collision does not support torus pair \(colliderA)/\(colliderB)"
        }
    }
}

/// CPU collision instance of a scene collider: geometry, local pose and the
/// local bounds used by the broad phase.
struct CPUCollider {
    let index: Int
    let isInfinitePlane: Bool
    let body: Int
    var size: F3
    var localPosition: F3
    var localRotation: Quat
    var shape: BodyShape
    var convexHullVertices: [F3]
    var convexAssetID: Int?
    let meshSDF: MeshSDF?
    /// The feature edges of a mesh collider (mesh-mesh contacts).
    let meshEdges: [MeshFeatureEdge]
    var usesWorldSpaceRoundAnchor: Bool
    var localBoundsCenter: F3
    var localBoundsHalf: F3
    var boundingRadius: Float

    var hasConvexHull: Bool {
        convexAssetID != nil || !convexHullVertices.isEmpty
    }

    /// Radius swept around the shape's contact support point or segment.
    var contactCoreRadius: Float {
        guard !hasConvexHull, !isInfinitePlane else { return 0 }
        switch shape {
        case .sphere: return size.x * 0.5
        case .capsule: return size.y
        default: return 0
        }
    }

    init(index: Int, collider: SceneCollider, assets: [ConvexHullAsset]) {
        self.index = index
        isInfinitePlane = collider.isInfinitePlane
        body = collider.body
        size = collider.size
        localPosition = collider.localPosition
        localRotation = collider.localRotation.normalized
        shape = collider.shape
        convexHullVertices = collider.convexHullVertices
        convexAssetID = collider.convexAssetID
        meshSDF = collider.meshSDF
        meshEdges = collider.meshSDF.map(MeshSDFUpload.featureEdges) ?? []
        usesWorldSpaceRoundAnchor = collider.usesWorldSpaceRoundAnchor

        if let convexAssetID = collider.convexAssetID {
            let bounds = assets[convexAssetID].geometryBounds()
            localBoundsCenter = bounds.center
            localBoundsHalf = (bounds.max - bounds.min) * 0.5
            boundingRadius = bounds.radius
        } else if let first = collider.convexHullVertices.first {
            var lower = first
            var upper = first
            for vertex in collider.convexHullVertices.dropFirst() {
                lower = simd_min(lower, vertex)
                upper = simd_max(upper, vertex)
            }
            let center = (lower + upper) * 0.5
            localBoundsCenter = center
            localBoundsHalf = (upper - lower) * 0.5
            boundingRadius = collider.convexHullVertices.reduce(Float.zero) {
                max($0, length($1 - center))
            }
        } else {
            localBoundsCenter = .zero
            switch collider.shape {
            case .box:
                localBoundsHalf = collider.size * 0.5
                boundingRadius = length(localBoundsHalf)
            case .sphere:
                localBoundsHalf = F3(repeating: collider.size.x * 0.5)
                boundingRadius = collider.size.x * 0.5
            case .cylinder, .cone, .ellipsoid:
                localBoundsHalf = collider.shape.curvedBoundsHalf(size: collider.size)
                boundingRadius = collider.shape.curvedBoundingRadius(size: collider.size)
            case .torus:
                localBoundsHalf = F3(
                    collider.size.x + collider.size.y,
                    collider.size.x + collider.size.y, collider.size.y)
                boundingRadius = collider.size.x + collider.size.y
            case .capsule:
                localBoundsHalf = F3(
                    collider.size.y, collider.size.y,
                    collider.size.x * 0.5 + collider.size.y)
                boundingRadius = collider.size.x * 0.5 + collider.size.y
            }
        }
    }

    func worldPose(_ owner: CollisionProxy) -> (position: F3, orientation: Quat) {
        let orientation = (owner.positionAng * localRotation).normalized
        let position = owner.positionLin + owner.positionAng.act(localPosition)
        return (position, orientation)
    }

    func worldBounds(_ owner: CollisionProxy) -> (min: F3, max: F3) {
        if isInfinitePlane { return (F3(repeating: -.infinity), F3(repeating: .infinity)) }
        let pose = worldPose(owner)
        let center = pose.position + pose.orientation.act(localBoundsCenter)
        let axisX = simd_abs(pose.orientation.act(F3(1, 0, 0)))
        let axisY = simd_abs(pose.orientation.act(F3(0, 1, 0)))
        let axisZ = simd_abs(pose.orientation.act(F3(0, 0, 1)))
        let half =
            axisX * localBoundsHalf.x
            + axisY * localBoundsHalf.y
            + axisZ * localBoundsHalf.z
        return (center - half, center + half)
    }
}

extension PhysicsScene {
    /// Validate the collision description of this scene: collider owners
    /// and convex-asset references. The unsupported torus/hull pair depends
    /// on the export worlds and is checked by `validateTorusHullPairs`.
    func validateCollisionGeometry() throws {
        for (index, collider) in colliders.enumerated() {
            if collider.shape.isCurvedConvex, !collider.shape.validCurvedSize(collider.size) {
                throw CollisionSceneError.invalidCurvedDimensions(collider: index)
            }
            if !collider.surfaceMargin.isFinite {
                throw CollisionSceneError.invalidContactGap(collider: index)
            }
            if let gap = collider.contactGap, !gap.isFinite {
                throw CollisionSceneError.invalidContactGap(collider: index)
            }
            guard bodies.indices.contains(collider.body) else {
                throw CollisionSceneError.invalidColliderOwner(collider: index, body: collider.body)
            }
            if collider.meshSDF != nil &&
                (collider.isInfinitePlane || collider.convexAssetID != nil || !collider.convexHullVertices.isEmpty) {
                throw CollisionSceneError.conflictingAssetSources(collider: index)
            }
            if let asset = collider.convexAssetID {
                guard collider.convexHullVertices.isEmpty else {
                    throw CollisionSceneError.conflictingAssetSources(collider: index)
                }
                guard convexAssets.indices.contains(asset) else {
                    throw CollisionSceneError.invalidAssetReference(collider: index, asset: asset)
                }
            }
        }
    }

    /// Reject a hull and a torus that can meet under `policy` (filters,
    /// groups and export worlds): a torus has no support map. Producers run
    /// this when the export worlds are configured, or before their first
    /// detection, so batched worlds that replicate both shapes are accepted.
    func validateTorusHullPairs(policy: CollisionPairPolicy) throws {
        let hulls = colliders.indices.filter {
            colliders[$0].collisionEnabled
                && (colliders[$0].convexAssetID != nil || !colliders[$0].convexHullVertices.isEmpty || colliders[$0].shape.isCurvedConvex)
        }
        let tori = colliders.indices.filter {
            colliders[$0].collisionEnabled && colliders[$0].shape == .torus
                && colliders[$0].convexAssetID == nil && colliders[$0].convexHullVertices.isEmpty
        }
        for hull in hulls {
            for torus in tori
            where canPotentiallyCollide(colliderA: hull, colliderB: torus)
                && policy.pairAllowed(
                    colliderA: hull, colliderB: torus,
                    bodyA: colliders[hull].body, bodyB: colliders[torus].body)
            {
                throw CollisionSceneError.unsupportedTorusHull(colliderA: hull, colliderB: torus)
            }
        }
    }
}

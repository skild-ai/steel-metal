// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import SteelCore

/// Identity of one producer collider in a solver's replica template: the
/// collider index the solver knows (`shape`) and the world it belongs to.
/// `world == -1` marks shared geometry that meets every world, such as a
/// ground plane; shared colliders must sit on static bodies.
public struct RigidContactShapeIdentity: Sendable, Hashable {
    public let shape: Int32
    public let world: Int32

    public init(shape: Int32, world: Int32) {
        self.shape = shape
        self.world = world
    }
}

/// How the producer reads collision groups.
public enum CollisionGroupRule: Sendable, Equatable {
    /// `SceneCollider.collisionGroup` with avbd-metal's semantics: group 0 is
    /// shared geometry that meets every group (subject to
    /// `collidesWithSharedGeometry`); two different nonzero groups never meet.
    case scene
    /// Newton's `test_group_pair` on one group per collider: 0 meets nothing,
    /// a positive group meets itself and every negative group, a negative
    /// group meets everything except itself.
    case newton(groups: [Int32])
}

/// Which collider pairs may produce contacts, beyond the scene's own body
/// exclusions (joints without `collideConnected`, springs and
/// `PhysicsScene.collisionExclusions`), which always apply.
public struct RigidCollisionFilter: Sendable, Equatable {
    public var groupRule: CollisionGroupRule
    /// Collider pairs that never collide (Newton's
    /// `shape_collision_filter_pairs`), by producer collider index.
    public var excludedShapePairs: [SIMD2<Int32>]

    public init(
        groupRule: CollisionGroupRule = .scene,
        excludedShapePairs: [SIMD2<Int32>] = []
    ) {
        self.groupRule = groupRule
        self.excludedShapePairs = excludedShapePairs
    }
}

public enum CollisionConfigurationError: Error, Equatable, CustomStringConvertible {
    case invalidLayout(String)
    case crossWorldPair(Int)

    public var description: String {
        switch self {
        case .invalidLayout(let message): return "invalid collision configuration: \(message)"
        case .crossWorldPair(let pair): return "contact pair \(pair) does not belong to one world"
        }
    }
}

/// Host-side resolution of every pair rule, shared by the CPU and Metal
/// producers so both reject exactly the same pairs.
struct CollisionPairPolicy {
    /// Group encoding in `groups`: the raw group under `.scene`, the Newton
    /// group under `.newton`.
    let newtonGroups: Bool
    let groups: [Int32]
    let sharedGeometry: [Bool]
    /// World per collider; -1 is shared.
    var worlds: [Int32]
    /// Sorted unique (min, max) body pairs.
    let excludedBodyPairs: [SIMD2<UInt32>]
    /// Sorted unique (min, max) collider pairs.
    let excludedShapePairs: [SIMD2<UInt32>]

    init(scene: PhysicsScene, filter: RigidCollisionFilter) throws {
        switch filter.groupRule {
        case .scene:
            newtonGroups = false
            groups = scene.colliders.map { Int32(bitPattern: $0.collisionGroup) }
        case .newton(let values):
            guard values.count == scene.colliders.count else {
                throw CollisionConfigurationError.invalidLayout(
                    "Newton groups need one entry per collider (\(values.count) for \(scene.colliders.count))")
            }
            newtonGroups = true
            groups = values
        }
        sharedGeometry = scene.colliders.map(\.collidesWithSharedGeometry)
        worlds = Array(repeating: -1, count: scene.colliders.count)

        var bodies: [UInt64] = []
        func key(_ a: Int, _ b: Int) -> UInt64 {
            UInt64(UInt32(min(a, b))) << 32 | UInt64(UInt32(max(a, b)))
        }
        for joint in scene.joints where joint.bodyA >= 0 && !joint.collideConnected {
            bodies.append(key(joint.bodyA, joint.bodyB))
        }
        for spring in scene.springs where spring.bodyA >= 0 && spring.bodyB >= 0 {
            bodies.append(key(spring.bodyA, spring.bodyB))
        }
        for exclusion in scene.collisionExclusions {
            bodies.append(key(exclusion.bodyA, exclusion.bodyB))
        }
        excludedBodyPairs = Set(bodies).sorted().map {
            SIMD2(UInt32($0 >> 32), UInt32($0 & 0xFFFF_FFFF))
        }
        var shapes: [UInt64] = []
        for pair in filter.excludedShapePairs {
            guard scene.colliders.indices.contains(Int(pair.x)),
                scene.colliders.indices.contains(Int(pair.y)), pair.x != pair.y
            else {
                throw CollisionConfigurationError.invalidLayout("shape filter pair \(pair) is out of range")
            }
            shapes.append(key(Int(pair.x), Int(pair.y)))
        }
        excludedShapePairs = Set(shapes).sorted().map {
            SIMD2(UInt32($0 >> 32), UInt32($0 & 0xFFFF_FFFF))
        }
    }

    /// Group rule only (worlds are tested separately).
    func groupsCollide(_ a: Int, _ b: Int) -> Bool {
        let ga = groups[a], gb = groups[b]
        if newtonGroups {
            if ga == 0 || gb == 0 { return false }
            return ga > 0 ? (ga == gb || gb < 0) : ga != gb
        }
        if ga != 0 && gb != 0 && ga != gb { return false }
        if ga == 0 && gb != 0 { return sharedGeometry[b] }
        if gb == 0 && ga != 0 { return sharedGeometry[a] }
        return true
    }

    func worldsMeet(_ a: Int, _ b: Int) -> Bool {
        worlds[a] < 0 || worlds[b] < 0 || worlds[a] == worlds[b]
    }

    /// Under the Newton rule, group 0 colliders never collide; they are
    /// left out of the broad phase entirely.
    func participates(_ collider: Int) -> Bool {
        !newtonGroups || groups[collider] != 0
    }

    func bodiesExcluded(_ a: Int, _ b: Int) -> Bool {
        Self.contains(excludedBodyPairs, SIMD2(UInt32(min(a, b)), UInt32(max(a, b))))
    }

    func shapesExcluded(_ a: Int, _ b: Int) -> Bool {
        Self.contains(excludedShapePairs, SIMD2(UInt32(min(a, b)), UInt32(max(a, b))))
    }

    /// Everything except the static-static and same-body tests, which the
    /// producers apply first.
    func pairAllowed(colliderA a: Int, colliderB b: Int, bodyA: Int, bodyB: Int) -> Bool {
        groupsCollide(a, b) && worldsMeet(a, b)
            && !bodiesExcluded(bodyA, bodyB) && !shapesExcluded(a, b)
    }

    private static func contains(_ sorted: [SIMD2<UInt32>], _ key: SIMD2<UInt32>) -> Bool {
        var lo = 0, hi = sorted.count
        while lo < hi {
            let mid = (lo + hi) / 2
            let e = sorted[mid]
            if e.x < key.x || (e.x == key.x && e.y < key.y) { lo = mid + 1 } else { hi = mid }
        }
        return lo < sorted.count && sorted[lo] == key
    }
}

/// Validated mapping from producer colliders to solver shape identities, plus
/// the per-world origins that move static witnesses into replica coordinates.
struct ContactExportLayout {
    let identities: [RigidContactShapeIdentity]
    let worldOrigins: [F3]
    let configured: Bool

    static func identity(colliderCount: Int) -> ContactExportLayout {
        ContactExportLayout(
            identities: (0..<colliderCount).map { RigidContactShapeIdentity(shape: Int32($0), world: 0) },
            worldOrigins: [.zero], configured: false)
    }

    /// The checks of avbd-metal's `configureRigidContactExport`.
    init(identities shapes: [RigidContactShapeIdentity], worldOrigins: [F3], scene: PhysicsScene) throws {
        guard shapes.count == scene.colliders.count, !worldOrigins.isEmpty,
            worldOrigins.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite })
        else {
            throw CollisionConfigurationError.invalidLayout("supply every collider and finite world origins")
        }
        var seen = Set<RigidContactShapeIdentity>()
        var shared = Set<Int32>(), local = Set<Int32>()
        var bodyWorld: [Int: Int32] = [:]
        for (collider, identity) in shapes.enumerated() {
            // A disabled collider never pairs, so it may repeat an identity
            // (the disabled copies of geometry shared by every world).
            let disabled = !scene.colliders[collider].collisionEnabled
            guard identity.shape >= 0, identity.world >= -1,
                identity.world < worldOrigins.count, seen.insert(identity).inserted || disabled
            else {
                throw CollisionConfigurationError.invalidLayout("invalid or duplicate identity at collider \(collider)")
            }
            let owner = scene.colliders[collider].body
            if let previous = bodyWorld[owner], previous != identity.world {
                throw CollisionConfigurationError.invalidLayout("colliders on body \(owner) belong to different worlds")
            }
            bodyWorld[owner] = identity.world
            if identity.world == -1 {
                guard !scene.bodies[owner].isDynamic else {
                    throw CollisionConfigurationError.invalidLayout("shared collider \(collider) must be static")
                }
                shared.insert(identity.shape)
            } else {
                local.insert(identity.shape)
            }
        }
        guard shared.isDisjoint(with: local) else {
            throw CollisionConfigurationError.invalidLayout("shared and per-world shape IDs overlap")
        }
        identities = shapes
        self.worldOrigins = worldOrigins
        configured = true
    }

    private init(identities: [RigidContactShapeIdentity], worldOrigins: [F3], configured: Bool) {
        self.identities = identities
        self.worldOrigins = worldOrigins
        self.configured = configured
    }

    /// Solver identity of a contact between producer colliders `a` and `b`.
    func map(_ a: Int, _ b: Int, pair: Int) throws -> (shapeA: Int32, shapeB: Int32, world: Int32, origin: F3) {
        let ia = identities[a], ib = identities[b]
        let world = ia.world == -1 ? ib.world : ia.world
        guard world >= 0, ib.world == -1 || ib.world == world else {
            throw CollisionConfigurationError.crossWorldPair(pair)
        }
        return (ia.shape, ib.shape, world, worldOrigins[Int(world)])
    }
}

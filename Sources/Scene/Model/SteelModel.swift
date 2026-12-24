// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd

// Steel reduced-coordinate rigid-body backend.
//
// The model is the immutable, flattened articulated-body description shared
// by the CPU reference solver and the Metal solver. Layout follows Newton's
// `feather_pgs` conventions:
// joints are stored topologically sorted (parents before children) within
// contiguous articulation ranges; per-DOF quantities index a global DOF
// space via CSR starts; every spatial quantity used by the solver lives in a
// world-aligned frame centered on the owning articulation's root COM.

public enum SteelJointType: Int32, Sendable {
    case prismatic = 0
    case revolute = 1
    case fixed = 2
    case free = 3
    case ball = 4
    case d6 = 5
    case cable = 6

    package var hasScalarCoordinates: Bool { self == .revolute || self == .prismatic || self == .d6 }

    /// Static coordinate count. For D6 and cable, use the joint or model instance.
    public var coordCount: Int {
        switch self {
        case .prismatic, .revolute: return 1
        case .fixed, .d6: return 0
        case .free, .cable: return 7
        case .ball: return 4
        }
    }

    public var dofCount: Int {
        switch self {
        case .prismatic, .revolute: return 1
        case .fixed, .d6: return 0
        case .free, .cable: return 6
        case .ball: return 3
        }
    }
}

/// One joint in an articulation under construction.
public struct SteelJoint: Sendable {
    public var type: SteelJointType
    /// Parent body index within the model, or -1 for a world-rooted joint.
    public var parent: Int32
    /// Child body index within the model. Every body is the child of exactly
    /// one joint (Featherstone tree; no loops).
    public var child: Int32
    /// Joint anchor on the parent: X_pj (parent body frame → joint frame).
    public var parentAnchor: Transform
    /// Joint anchor on the child: X_cj (child body frame → joint frame).
    public var childAnchor: Transform
    /// Axis in the joint frame (prismatic/revolute).
    public var axis: F3
    /// D6 axes in parent anchor coordinates, with translations first.
    public var d6Axes: [F3]
    public var d6LinearDofCount: Int
    /// For `.cable`, `true` selects the 3-DOF inextensible (4q, 3qd) variant; `false` selects 6-DOF extensible (7q, 6qd).
    public var cableInextensible: Bool = false
    /// Structural rest rotation for `.cable` joints (child anchor relative to parent anchor).
    public var restRotation: Quat = Quat(real: 1, imag: .zero)
    /// Optional Dahl hysteresis parameters for `.cable` joints (0 disables hysteresis).
    public var dahlEpsMax: Float = 0
    public var dahlTau: Float = 0
    /// Optional per-DOF stiffness/damping overrides for `.cable` joints (length 6 or 3).
    public var cableStiffness: [Float]? = nil
    public var cableDamping: [Float]? = nil
    public var coordinateCount: Int {
        if type == .d6 { return d6Axes.count }
        if type == .cable { return cableInextensible ? 4 : 7 }
        return type.coordCount
    }
    public var dofCount: Int {
        if type == .d6 { return d6Axes.count }
        if type == .cable { return cableInextensible ? 3 : 6 }
        return type.dofCount
    }
    /// Rest coordinate for a scalar spring.
    public var springReference: Float = 0
    /// Multiplier on the magnitude of the unconstrained transmitted joint wrench.
    public var frictionLoadCoefficient: Float = 0
    /// Per-DOF armature (rotor inertia) added to the mass-matrix diagonal.
    public var armature: Float
    /// Implicit-PD drive gains (0 = undriven DOF).
    public var targetKe: Float
    public var targetKd: Float
    /// Passive joint material, independent of motor commands and effort limits.
    /// Scalar springs act towards springReference. As in Newton, passive springs act on scalar
    /// coordinates only: a ball joint takes passive damping but no passive stiffness, and the
    /// solvers reject a model that has one. Units: N/m and N s/m for sliders;
    /// N m/rad and N m s/rad for rotational joints. Free/fixed joints are excluded.
    public var passiveStiffness: Float
    public var passiveDamping: Float
    /// Initial drive command. Runtime control remains in `SteelState`.
    public var targetPosition: Float
    public var targetVelocity: Float
    /// Bound on actual implicit drive force/torque. Finite drives are solved
    /// as bounded impulse rows, including resistance to external loads.
    /// `.infinity` retains the unbounded implicit mass-matrix drive.
    public var effortLimit: Float
    /// Cap only the explicit generalized effort, retaining implicit drive impedance.
    public var clampsExplicitDriveEffort = false
    /// Position limits (radians / meters). Non-finite = unlimited side.
    public var limitLower: Float
    public var limitUpper: Float
    /// Symmetric velocity limit magnitude; <= 0 or non-finite = unlimited.
    public var velocityLimit: Float
    /// Dry joint friction per DOF [N or N m] (Newton `joint_friction` with
    /// `enable_joint_friction`, MuJoCo `frictionloss`): one row per DOF of a
    /// prismatic, revolute, ball or D6 joint whose impulse is bounded by
    /// `friction * dt` around a zero-velocity target. Zero builds no row.
    public var friction: Float = 0

    public init(
        type: SteelJointType, parent: Int32, child: Int32,
        parentAnchor: Transform = .identity,
        childAnchor: Transform = .identity,
        axis: F3 = F3(0, 0, 1), armature: Float = 0,
        targetKe: Float = 0, targetKd: Float = 0,
        passiveStiffness: Float = 0, passiveDamping: Float = 0,
        targetPosition: Float = 0, targetVelocity: Float = 0,
        effortLimit: Float = .infinity,
        limitLower: Float = -.infinity, limitUpper: Float = .infinity,
        velocityLimit: Float = .infinity,
        d6Axes: [F3] = [], d6LinearDofCount: Int = 0
    ) {
        precondition(
            passiveStiffness.isFinite && passiveStiffness >= 0
                && passiveDamping.isFinite && passiveDamping >= 0)
        precondition(
            (passiveStiffness == 0 && passiveDamping == 0)
                || type == .ball || type == .revolute || type == .prismatic || type == .d6 || type == .cable)
        precondition(type != .ball || passiveStiffness == 0, "a ball joint takes passive damping but no passive stiffness")
        self.passiveStiffness = passiveStiffness
        self.passiveDamping = passiveDamping
        self.type = type
        self.parent = parent
        self.child = child
        self.parentAnchor = parentAnchor
        self.childAnchor = childAnchor
        precondition((0...3).contains(d6LinearDofCount) && (0...3).contains(d6Axes.count - d6LinearDofCount))
        precondition(type == .d6 || d6Axes.isEmpty)
        self.axis = axis
        self.d6Axes = d6Axes
        self.d6LinearDofCount = d6LinearDofCount
        self.armature = armature
        self.targetKe = targetKe
        self.targetKd = targetKd
        self.targetPosition = targetPosition
        self.targetVelocity = targetVelocity
        self.effortLimit = effortLimit
        self.limitLower = limitLower
        self.limitUpper = limitUpper
        self.velocityLimit = velocityLimit
    }
}

/// A rigid body: inertial properties in its own local frame plus collision
/// proxies (a minimal primitive set sufficient for the v1 test scenes; the
/// production path consumes an external `RigidContactStream`).
public struct SteelBody: Sendable {
    public var mass: Float  // 0 = kinematic/static participant
    public var inertia: F3  // principal, about COM, body frame
    public var com: F3  // COM offset in body frame
    public var shape: SteelShape
    public var friction: Float
    public var restitution: Float
    /// Free-rigid torsional and rolling friction coefficients [m] of the body's
    /// shape (Newton `shape_material_mu_torsional` / `_rolling`, gated by
    /// `steel:condim` 4 / 6). Used by fixed-normal friction (`.patch` / `.point`) on
    /// contacts between free bodies or a free body and static geometry.
    public var torsionalFriction: Float = 0
    public var rollingFriction: Float = 0
    /// Effective spin radius [m] for Newton's articulated contact torsion.
    public var minTorsionalPatchRadius: Float = 0
    /// Multiplier for this body's gravitational force only; inertia and
    /// response to contacts/actuation are unchanged.
    public var gravityScale: Float
    /// Free-root damping rates. A negative angular rate uses the solver default.
    public var angularDamping: Float = -1
    public var linearDamping: Float = 0
    /// Preserve this joint's input coordinates and rates under Newton integration. Descendants retain their own response.
    public var kinematic = false
    /// World-axis speed bounds on independently free bodies. Nonpositive is unlimited.
    public var maxLinearSpeed: Float = 0
    public var maxAngularSpeed: Float = 0
    /// Contact recovery bound. Nonpositive uses the solver default.
    public var maxDepenetrationSpeed: Float = 0

    public init(
        mass: Float, inertia: F3, com: F3 = .zero,
        shape: SteelShape = .none, friction: Float = 0.8,
        restitution: Float = 0, gravityScale: Float = 1
    ) {
        self.mass = mass
        self.inertia = inertia
        self.com = com
        self.shape = shape
        self.friction = friction
        self.restitution = restitution
        self.gravityScale = gravityScale
    }
}

public enum SteelShape: Sendable, Equatable {
    case none
    case sphere(radius: Float)
    /// Half extents.
    case box(F3)
    /// Axis along local Z; halfLength excludes the hemispherical caps.
    case capsule(radius: Float, halfLength: Float)
}

/// Why an externally generated rigid-contact stream cannot be consumed.
/// These are contract failures, not contacts that the solver may silently
/// ignore: doing so would make backend selection change collision behavior.
public enum SteelContactStreamError: Error, CustomStringConvertible, Equatable {
    case capacityExceeded(demanded: Int, emitted: Int)
    case invalidStorage(count: Int, records: Int, materials: Int)
    case invalidWorld(index: Int, worldCount: Int)
    case invalidShape(index: Int)
    case disabledShape(index: Int)
    case staticPair(index: Int)
    case invalidNormal(index: Int)
    case invalidNumeric(index: Int)
    case inconsistentMaterial(index: Int)
    case nonContiguousPair(index: Int)
    case tooManyContacts(world: Int, shapeA: Int32, shapeB: Int32)
    case duplicateFeature(
        world: Int, shapeA: Int32, shapeB: Int32,
        feature: Int32)
    case pairCapacityExceeded(world: Int, demanded: Int, capacity: Int)

    public var description: String {
        switch self {
        case let .capacityExceeded(demanded, emitted):
            return "contact stream overflow: demanded \(demanded), emitted \(emitted)"
        case let .invalidStorage(count, records, materials):
            return "contact stream count \(count) exceeds records \(records) or materials \(materials)"
        case let .invalidWorld(index, worldCount):
            return "contact references world \(index), but model has \(worldCount) worlds"
        case let .invalidShape(index):
            return "contact references unknown collider \(index)"
        case let .disabledShape(index):
            return "contact references disabled collider \(index)"
        case let .staticPair(index):
            return "contact \(index) has no dynamic Steel body"
        case let .invalidNormal(index):
            return "contact \(index) has a non-finite or zero normal"
        case let .invalidNumeric(index):
            return "contact \(index) has non-finite geometry/material data or negative friction"
        case let .inconsistentMaterial(index):
            return "contact \(index) disagrees with its pair's material"
        case let .nonContiguousPair(index):
            return "contact pair reappears non-contiguously at contact \(index)"
        case let .tooManyContacts(world, shapeA, shapeB):
            return "contact pair (world \(world), \(shapeA), \(shapeB)) exceeds 8 points"
        case let .duplicateFeature(world, shapeA, shapeB, feature):
            return "contact pair (world \(world), \(shapeA), \(shapeB)) repeats feature \(feature)"
        case let .pairCapacityExceeded(world, demanded, capacity):
            return "world \(world) has \(demanded) contact pairs; capacity is \(capacity)"
        }
    }
}

/// An error thrown when a step demanded more contact pairs than `SteelCapacity.maxContactPairsPerWorld`.
public protocol SteelPairCapacityError: Error {
    var pairCapacityDemand: Int? { get }
}

extension SteelContactStreamError: SteelPairCapacityError {
    public var pairCapacityDemand: Int? {
        switch self {
        case let .pairCapacityExceeded(_, demanded, _):
            return demanded
        case let .capacityExceeded(demanded, _):
            return max(1, (demanded + 7) / 8)
        default:
            return nil
        }
    }
}

@inline(__always)
package func steelContactPayloadIsValid(
    _ record: RigidContactRecord,
    _ material: RigidContactMaterial
) -> Bool {
    let a = record.pointAAndThickness
    let b = record.pointBAndThickness
    return a.x.isFinite && a.y.isFinite && a.z.isFinite && a.w.isFinite
        && b.x.isFinite && b.y.isFinite && b.z.isFinite && b.w.isFinite
        && record.friction.isFinite && record.friction >= 0
        && material.restitution.isFinite && material.staticFriction.isFinite
}

/// Fixed warm-start namespace for one collider pair. Point contacts and the
/// aggregate patch wrench deliberately occupy different rows: a manifold
/// changing representation must not reinterpret an old tipping moment as a
/// point-contact normal impulse.
package enum SteelWarmLayout {
    package static let contactsPerPair = 8
    package static let rowsPerContact = 3
    package static let pointRowsPerPair = contactsPerPair * rowsPerContact
    package static let patchRowsPerPair = 6
    package static let rowsPerPair = pointRowsPerPair + patchRowsPerPair

    package static func point(pair: Int, slot: Int, row: Int) -> Int {
        pair * rowsPerPair + slot * rowsPerContact + row
    }

    package static func patch(pair: Int, row: Int) -> Int {
        pair * rowsPerPair + pointRowsPerPair + row
    }
}

/// A bounded feature-to-slot cache for one collider pair. Existing features
/// retain their slot even if contacts disappear or reorder. New features use
/// an unused slot first and only replace a feature absent from this frame.
package struct SteelContactFeatureSlots {
    private var featureForSlot = SIMD8<Int32>(repeating: 0)
    private var occupied: UInt8 = 0

    package init() {}

    /// Returns one stable slot per input feature and a mask of slots whose
    /// previous impulse belongs to a different feature and must be cleared.
    package mutating func assign(
        _ features: SIMD8<Int32>, count: Int
    )
        -> (slots: SIMD8<Int32>, reset: UInt8)
    {
        precondition((0...SteelWarmLayout.contactsPerPair).contains(count))
        var slots = SIMD8<Int32>(repeating: -1)
        var claimed: UInt8 = 0

        // Claim all surviving features before placing new ones, so an early
        // new feature cannot evict a surviving feature later in the stream.
        for i in 0..<count {
            for slot in 0..<SteelWarmLayout.contactsPerPair {
                let bit = UInt8(1 << slot)
                if occupied & bit != 0 && featureForSlot[slot] == features[i] {
                    slots[i] = Int32(slot)
                    claimed |= bit
                    break
                }
            }
        }

        var reset: UInt8 = 0
        for i in 0..<count where slots[i] < 0 {
            var chosen = -1
            // Prefer a slot that was already empty; this preserves stale
            // impulses until the end-of-step store clears them naturally.
            for slot in 0..<SteelWarmLayout.contactsPerPair {
                let bit = UInt8(1 << slot)
                if claimed & bit == 0 && occupied & bit == 0 {
                    chosen = slot
                    break
                }
            }
            if chosen < 0 {
                for slot in 0..<SteelWarmLayout.contactsPerPair {
                    if claimed & UInt8(1 << slot) == 0 {
                        chosen = slot
                        reset |= UInt8(1 << slot)
                        break
                    }
                }
            }
            precondition(chosen >= 0)
            featureForSlot[chosen] = features[i]
            slots[i] = Int32(chosen)
            claimed |= UInt8(1 << chosen)
        }
        occupied = claimed
        return (slots, reset)
    }
}

/// Constitutive parameters for a 6-DOF loop-closing elastic cable joint.
public struct SteelCableClosure: Sendable, Equatable {
    public var parentAnchorRotation: Quat
    public var childAnchorRotation: Quat
    public var restRotation: Quat
    /// 6-DOF stiffness [shearX, shearY, stretchZ, bendX, bendY, twistZ].
    public var stiffness: [Float]
    /// 6-DOF damping [shearX, shearY, stretchZ, bendX, bendY, twistZ].
    public var damping: [Float]
    public var dahlEpsMax: Float
    public var dahlTau: Float

    public init(
        parentAnchorRotation: Quat = Quat(real: 1, imag: .zero),
        childAnchorRotation: Quat = Quat(real: 1, imag: .zero),
        restRotation: Quat = Quat(real: 1, imag: .zero),
        stiffness: [Float],
        damping: [Float],
        dahlEpsMax: Float = 0,
        dahlTau: Float = 0
    ) {
        precondition(stiffness.count == 6 && damping.count == 6)
        self.parentAnchorRotation = parentAnchorRotation.normalized
        self.childAnchorRotation = childAnchorRotation.normalized
        self.restRotation = restRotation.normalized
        self.stiffness = stiffness
        self.damping = damping
        self.dahlEpsMax = dahlEpsMax
        self.dahlTau = dahlTau
    }
}

/// A loop-closure constraint in single-replica Steel body indices
/// (bodyA == -1 pins to the world). Compiled scenes with joint graphs keep
/// a spanning forest as the Featherstone tree and express the remaining
/// joints as bilateral rows built from these.
public struct SteelLoopClosure: Sendable {
    public var bodyA: Int32
    public var bodyB: Int32
    public var rA: F3
    public var rB: F3
    public var lockRotation: Bool
    public var enabled: Bool
    /// The hinge line in each body frame; the parent axis is world-space when bodyA is -1.
    public var hingeAxes: (parent: F3, child: F3)?
    /// Optional 6-DOF elastic cable closure parameters (emits 6 compliant bilateral rows).
    public var cable: SteelCableClosure?
    /// Isotropic inertia of relative angular motion: T = armature/2 * |ωB−ωA|².
    /// Ball closures retain this physical inertia across articulation boundaries.
    /// A weld has no relative angular DOF and must use zero armature.
    public var armature: Float
    /// Relative angular damping, N m s/rad, independent of rotor inertia.
    public var passiveDamping: Float
    /// Authored B orientation in A's frame (world frame when bodyA == -1).
    public var restRotation: Quat
    /// Maximum solved wrench magnitude before this closure is disabled.
    /// The solver compares force/torque, converting its impulse by `1 / dt`.
    public var fracture: Float
    /// Include the three linear-force components in the fracture norm.
    /// Angular torque is always included for weld closures.
    public var fractureLinear: Bool

    public init(
        bodyA: Int32, bodyB: Int32, rA: F3, rB: F3,
        lockRotation: Bool, armature: Float = 0, passiveDamping: Float = 0,
        restRotation: Quat = Quat(real: 1, imag: .zero),
        fracture: Float = .infinity,
        fractureLinear: Bool = false,
        hingeAxes: (parent: F3, child: F3)? = nil,
        cable: SteelCableClosure? = nil,
        enabled: Bool = true
    ) {
        self.bodyA = bodyA
        self.bodyB = bodyB
        self.rA = rA
        self.rB = rB
        self.lockRotation = lockRotation
        self.enabled = enabled
        self.cable = cable
        if let hingeAxes {
            precondition(!lockRotation && armature == 0 && passiveDamping == 0)
            precondition(simd_length_squared(hingeAxes.parent) > 0 && simd_length_squared(hingeAxes.child) > 0)
            self.hingeAxes = (simd_normalize(hingeAxes.parent), simd_normalize(hingeAxes.child))
        }
        precondition(armature.isFinite && armature >= 0 && (!lockRotation || armature == 0))
        precondition(passiveDamping.isFinite && passiveDamping >= 0 && (!lockRotation || passiveDamping == 0))
        self.passiveDamping = passiveDamping
        self.armature = armature
        self.restRotation = restRotation.normalized
        self.fracture = fracture
        self.fractureLinear = fractureLinear
    }
}

/// A bilateral coordinate relationship between two generalized coordinates in one world.
public struct SteelMimicConstraint: Sendable {
    public let followerDof: Int
    public let leaderDof: Int
    public let followerCoordinate: Int
    public let leaderCoordinate: Int
    public let offset: Float
    public let scale: Float
    public let enabled: Bool

    public init(
        followerDof: Int, leaderDof: Int, followerCoordinate: Int, leaderCoordinate: Int,
        offset: Float, scale: Float, enabled: Bool = true
    ) {
        self.followerDof = followerDof
        self.leaderDof = leaderDof
        self.followerCoordinate = followerCoordinate
        self.leaderCoordinate = leaderCoordinate
        self.offset = offset
        self.scale = scale
        self.enabled = enabled
    }
}

/// One articulation (tree) to be replicated across worlds or instanced once.
public struct SteelArticulation: Sendable {
    public var bodies: [SteelBody]
    /// Joints in topological order; `parent`/`child` index into `bodies`.
    public var joints: [SteelJoint]

    public init(bodies: [SteelBody], joints: [SteelJoint]) {
        self.bodies = bodies
        self.joints = joints
    }
}

/// Construction-time storage limits. Unlike `SteelOptions`, these values are
/// immutable for a solver's lifetime because they size CPU buffers and Metal
/// shader specializations.
/// Newton reservation limits for each world. Omit these limits to use a single shared row pool.
public struct SteelConstraintFamilyLimits: Sendable, Codable, Equatable {
    public var articulation: Int
    public var freeBody: Int
    public var propagation: Int?

    public init(articulation: Int = 32, freeBody: Int = 512, propagation: Int? = nil) {
        precondition(articulation > 0 && freeBody > 0 && (propagation ?? 1) > 0)
        self.articulation = articulation
        self.freeBody = freeBody
        self.propagation = propagation
    }
    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let articulation = try values.decode(Int.self, forKey: .articulation)
        let freeBody = try values.decode(Int.self, forKey: .freeBody)
        let propagation = try values.decodeIfPresent(Int.self, forKey: .propagation)
        let maximum = Int(Int32.max)
        guard articulation > 0, freeBody > 0, freeBody <= maximum, articulation <= maximum - freeBody,
            (propagation ?? 1) > 0,
            (propagation ?? (articulation + freeBody)) <= maximum - articulation - freeBody
        else {
            throw DecodingError.dataCorruptedError(
                forKey: .articulation, in: values,
                debugDescription: "Constraint row capacities must be positive and fit the row index.")
        }
        self.init(articulation: articulation, freeBody: freeBody, propagation: propagation)
    }

    public var effectivePropagation: Int { propagation ?? (articulation + freeBody) }
}

public struct SteelCapacity: Sendable, Equatable {
    public let maxRowsPerWorld: Int
    /// Contact manifold blocks per world. A shape pair with more than eight
    /// external contacts occupies one block for each group of up to eight.
    public let maxContactPairsPerWorld: Int
    public let constraintFamilies: SteelConstraintFamilyLimits?

    public init(
        maxRowsPerWorld: Int = 64,
        maxContactPairsPerWorld: Int? = nil,
        constraintFamilies: SteelConstraintFamilyLimits? = nil
    ) {
        precondition(maxRowsPerWorld > 0, "maxRowsPerWorld must be positive")
        let contactPairs = maxContactPairsPerWorld ?? maxRowsPerWorld
        precondition(
            contactPairs > 0,
            "maxContactPairsPerWorld must be positive")
        self.constraintFamilies = constraintFamilies
        // An explicit family independently owns its budget even when the other families are full.
        self.maxRowsPerWorld = constraintFamilies.map {
            max(maxRowsPerWorld, $0.articulation + $0.freeBody + $0.effectivePropagation)
        } ?? maxRowsPerWorld
        self.maxContactPairsPerWorld = contactPairs
    }

    /// The capacity to retry with after a step demanded `demanded` rows: at least that, and at
    /// least half again the current one.
    public func grown(toFit demanded: Int) -> SteelCapacity {
        let current = maxRowsPerWorld
        let rows = max(demanded, current + current / 2)
        // Keep the default coupled budget, but preserve independently sized contact storage.
        let pairs = maxContactPairsPerWorld == current ? rows : maxContactPairsPerWorld
        return SteelCapacity(maxRowsPerWorld: rows, maxContactPairsPerWorld: pairs)
    }

    /// The capacity to retry with after a step demanded `demanded` contact pairs: at least that,
    /// and at least double the current one (pair overflow may throw on the first pair past the cap).
    public func grown(toFitPairs demanded: Int) -> SteelCapacity {
        let current = maxContactPairsPerWorld
        let pairs = max(demanded, current * 2)
        return SteelCapacity(
            maxRowsPerWorld: maxRowsPerWorld,
            maxContactPairsPerWorld: pairs,
            constraintFamilies: constraintFamilies)
    }

    /// The row demand behind a row-capacity error from either backend, or nil for any other error.
    public static func rowOverflowDemand(_ error: Error) -> Int? {
        if let usage = (error as? SteelRowCapacityError)?.rowCapacityUsage {
            return usage.map(\.demanded).max() ?? 0
        }
        return nil
    }

    /// The pair demand behind a contact-pair or contact-stream capacity error, or nil for any other error.
    public static func pairOverflowDemand(_ error: Error) -> Int? {
        (error as? SteelPairCapacityError)?.pairCapacityDemand
    }

    /// The grown capacity to retry with when `error` is a row- or pair-capacity overflow, or nil
    /// for any other error.
    public func grown(for error: Error) -> SteelCapacity? {
        if let demanded = Self.rowOverflowDemand(error) {
            return grown(toFit: demanded)
        }
        if let demanded = Self.pairOverflowDemand(error) {
            return grown(toFitPairs: demanded)
        }
        return nil
    }

    /// Compute generous start-time virtual capacities from a model's per-world topology.
    /// With Metal 4 placement sparse buffers (macOS 26+), unused virtual capacity costs
    /// near-zero physical GPU RAM, so models do not need hand-tuned row or pair caps.
    public static func recommended(
        for model: SteelModel,
        constraintFamilies: SteelConstraintFamilyLimits? = nil
    ) -> SteelCapacity {
        let worlds = max(model.worldCount, 1)
        let bodies = max(1, model.bodyCount / worlds)
        let dofs = max(1, model.dofCount / worlds)
        let colliders = max(bodies, model.contactBodyOfShape.count / worlds)
        let rows: Int
        let pairs: Int
        if #available(macOS 26.0, iOS 26.0, *) {
            rows = max(256, min(4096, 24 * bodies + 4 * dofs))
            pairs = max(128, min(2048, 16 * colliders))
        } else {
            rows = max(128, min(1024, 12 * bodies + 2 * dofs))
            pairs = max(64, min(512, 8 * colliders))
        }
        return SteelCapacity(
            maxRowsPerWorld: rows,
            maxContactPairsPerWorld: pairs,
            constraintFamilies: constraintFamilies
        )
    }
}

/// Last-step row occupancy for one world. `demanded > emitted` means whole
/// constraint blocks were dropped at the construction-time capacity.
public struct SteelRowCapacityUsage: Sendable, Equatable {
    public let capacity: Int
    public let demanded: Int
    public let emitted: Int

    public var overflowed: Bool { demanded > emitted }

    public init(capacity: Int, demanded: Int, emitted: Int) {
        self.capacity = capacity
        self.demanded = demanded
        self.emitted = emitted
    }

    /// One line for a row-capacity failure. Lists the first few overflowed worlds, then counts the
    /// rest, so a large batch gives a short message. The capacity is the construction-time row limit.
    /// A nonpositive listing limit omits individual worlds.
    public static func overflowSummary(_ usage: [SteelRowCapacityUsage], listed: Int = 4) -> String {
        let overflowed = usage.enumerated().filter { $0.element.overflowed }
        guard let first = overflowed.first else { return "Steel row capacity exceeded" }
        let listed = max(0, listed)
        var parts = overflowed.prefix(listed).map {
            "world \($0.offset): \($0.element.emitted)/\($0.element.demanded) rows"
        }
        if listed > 0 && overflowed.count > listed { parts.append("and \(overflowed.count - listed) more") }
        let worst = overflowed.map(\.element.demanded).max() ?? first.element.demanded
        return "Steel row capacity exceeded in \(overflowed.count) of \(usage.count) worlds"
            + (parts.isEmpty ? "" : ": " + parts.joined(separator: ", "))
            + "; the largest demand is \(worst) rows, raise max_rows_per_world to at least \(worst)"
    }
}

/// A completed/attempted step is unsuitable for training or evaluation.
/// Restore a known-good state and reset history before continuing after a
/// numeric failure; increase construction capacity after an overflow.
public protocol SteelRowCapacityError: Error {
    var rowCapacityUsage: [SteelRowCapacityUsage]? { get }
}

public enum SteelStepError: Error, SteelRowCapacityError, CustomStringConvertible {
    case rowCapacityExceeded([SteelRowCapacityUsage])
    case nonFiniteState

    public var rowCapacityUsage: [SteelRowCapacityUsage]? {
        if case .rowCapacityExceeded(let usage) = self { return usage }
        return nil
    }

    public var description: String {
        switch self {
        case .rowCapacityExceeded(let usage):
            return SteelRowCapacityUsage.overflowSummary(usage)
        case .nonFiniteState:
            return "Steel produced non-finite state; restore state and reset history"
        }
    }
}

/// Configured iterations and bounded additional work for one solver substep.
///
/// A full-row iteration visits every constraint row. Closure-only iterations
/// visit bilateral loop rows after each full-row iteration. Metal may complete
/// an impact's terminal solve and correct an articulation's nonlinear contact
/// trajectory; the maximum properties include these conditional passes.
public struct SteelIterationBudget: Sendable, Equatable {
    public let positionIterations: Int
    public let velocityIterations: Int
    public let closureIterationsPerIteration: Int

    public var fullRowIterationsPerSubstep: Int {
        positionIterations + velocityIterations
    }

    /// At most two corrections, each with at most two position sweeps.
    /// Used only by Metal worlds with eligible articulated contacts.
    public var maximumContactCorrectionIterationsPerSubstep: Int {
        2 * min(positionIterations, 2)
    }

    /// Impact completion can require the position budget in the terminal pass.
    public var maximumVelocityIterationsPerSubstep: Int {
        max(1, max(positionIterations, velocityIterations))
    }

    public var maximumFullRowIterationsPerSubstep: Int {
        positionIterations + maximumVelocityIterationsPerSubstep
            + maximumContactCorrectionIterationsPerSubstep
    }

    public var maximumClosureOnlyIterationsPerSubstep: Int {
        maximumFullRowIterationsPerSubstep * closureIterationsPerIteration
    }

    public var closureOnlyIterationsPerSubstep: Int {
        fullRowIterationsPerSubstep * closureIterationsPerIteration
    }

    public init(
        positionIterations: Int, velocityIterations: Int,
        closureIterationsPerIteration: Int
    ) {
        self.positionIterations = max(positionIterations, 0)
        self.velocityIterations = max(velocityIterations, 0)
        self.closureIterationsPerIteration = max(
            closureIterationsPerIteration, 0)
    }
}

/// Treatment of contact and joint-limit arrivals within a step.
public enum SteelImpactModel: String, Sendable, Codable, CaseIterable, Hashable {
    /// Analytic displacement and terminal-velocity targets, with a terminal
    /// pass for worlds that have an arrival.
    case analyticTargets
    /// Newton's single biased pass: `beta*phi/dt` when penetrating,
    /// `contactSpeculativeScale*phi/dt` (limits `phi/dt`) when separated, no
    /// impact targets, no forced terminal pass. Restitution is Newton's rebound
    /// target `-e * u_start` (`steelSteelRebound`), which replaces the bias.
    case steelBias
}

/// Solver options. The defaults are Newton `SolverSteel`'s constructor defaults: semi-implicit
/// Euler, no diagonal load, Steel's contact and limit bias without analytic impact targets or a
/// forced terminal pass, the speed-aware limit gate, `fixed_normal` friction with persistent
/// friction patches (`friction_anchor_beta=0.2`) and `contact_warmstart=False` (see
/// Documentation/Modes.md and Documentation/Friction.md).
/// Scene folders merge omitted fields with these defaults. Standalone Codable
/// archives must supply every nonoptional field, including `closureWarmStart`
/// (use false to preserve the behavior of older archives).
public struct SteelOptions: Sendable, Codable {
    public var constraintFamilies: SteelConstraintFamilyLimits?
    /// Reuse the response of limited motor rows for the end-of-iteration speed clamp.
    public var fuseJointVelocityLimits = true
    public var iterations: Int = 12
    /// Optional velocity relaxation sweeps. Restituting impact worlds require
    /// at least `iterations` terminal-velocity sweeps even when this is zero.
    /// This includes plastic contacts and joint stops: partial-step displacement
    /// differs from terminal velocity.
    public var velocityIterations: Int = 0
    /// Accelerate each immediate row sweep with Newton's gradient-restarted Nesterov momentum.
    /// Enable when constructing the solver.
    public var nesterovMomentum = false
    /// Enable GPU-resident pinch block detection and exact Delassus block solves for opposed
    /// grasps on light bodies (ported from skild-ai/newton#58). Off by default, matching Newton
    /// for models without rod joints.
    public var pinchBlocks = false
    /// Cap on the terminal-velocity sweeps an impact world runs beyond
    /// `velocityIterations`; nil keeps the full position budget. A lower cap
    /// trades completion accuracy for latency and must be qualified per task.
    public var impactCompletionIterations: Int? = nil
    /// Let articulations that have held still stop being simulated. A dense
    /// manipulation scene spends most of its time with almost every body at
    /// rest on a support; those bodies still cost rows and a solve every
    /// substep. A sleeping articulation is skipped by the integrator and its
    /// contact pairs with other sleepers are dropped before upload.
    /// Require an anchored fixed root or touching static/prescribed geometry, including in zero gravity.
    public var sleepRequiresPhysicalSupport = true
    public var sleepEnabled: Bool = false
    /// Speeds a body must stay below to be considered at rest (Newton's thresholds).
    public var sleepLinearSpeed: Float = 0.05  // m/s
    public var sleepAngularSpeed: Float = 0.15  // rad/s
    /// When positive, replaces the speed check with a mass-weighted RMS material displacement
    /// limit [m] from each body's pose at the start of its quiet interval (Newton `sleep_motion_threshold`).
    public var sleepMotionThreshold: Float = 0  // m (0 = use velocity thresholds)
    /// Consecutive quiet steps before a body sleeps. Ignored while
    /// `sleepQuietTime` is set; assigning it clears `sleepQuietTime`.
    public var sleepSteps: Int = 60 {
        didSet { sleepQuietTime = nil }
    }
    /// A physical time threshold (Newton: 0.5 s). Setting sleepSteps selects a substep-count threshold instead.
    public var sleepQuietTime: Float? = 0.5
    public var beta: Float = 0.2  // Baumgarte ERP
    public var cfm: Float = 1.0e-6
    public var omega: Float = 1.0  // SOR relaxation
    /// Angular body drag for a free articulation's root body [1/s]. Scene
    /// authored angular damping is compiled separately and covers every body.
    public var angularDamping: Float = 0.05
    public var restitutionVelocityThreshold: Float = 0.5
    /// Cap on the Baumgarte depenetration speed [m/s]. Late-detected deep
    /// contacts recover at most this fast instead of exploding.
    public var maxDepenetrationVelocity: Float = 1.0e6
    /// Per-row closure compliance: alpha = γ·effectiveInverseMass plus a
    /// floor blended in near singular directions. The relative term keeps
    /// sag mass-independent; the floor prevents null modes from pumping.
    public var closureCompliance: Float = 0.02  // relative γ [–]
    public var closureComplianceSoft: Float = 2.0e-5  // singular floor [m/N] (proven for slack ropes)
    /// Blend scale τ [1/kg] separating singular from load-bearing rows.
    public var closureSingularDiag: Float = 3.0e-5
    /// Additional closure-BLOCK iterations after EACH position or velocity
    /// iteration. Every authored 3-row pin or 6-row weld is already solved
    /// jointly once in the full iteration; this explicit budget only helps
    /// propagation between several closures sharing an articulation. The
    /// configured closure-only count per substep is
    /// `(iterations + velocityIterations) * closureExtraIterations`.
    /// `iterationBudget` also reports the maximum conditional Metal work.
    public var closureExtraIterations: Int = 0
    /// Transport the previous substep's physical loads into the current
    /// iterative loop and cable closure rows. This takes precedence over
    /// legacy raw-row reuse and works with contact warm starting disabled.
    /// When false, contactWarmStart retains its legacy behavior. Directly
    /// factored closures do not use a seed. Requires immediate response for loops.
    public var closureWarmStart: Bool = false
    /// Base recovery-speed margin for loop-closure Baumgarte [m/s]. The
    /// actual per-row clamp is base + |J·v̂|: a load-bearing joint may always
    /// close faster than it is currently separating (a flat 1 m/s cap loses
    /// the race against a falling load and the chain visibly severs), while
    /// a calm closure keeps the same tight clamp as contacts (a flat 20 m/s
    /// cap injected explosively during violent contact phases).
    public var closureMaxRecoveryVelocity: Float = 1.0
    /// Rotate each closure's point (3x3), weld rotation (3x3), and hinge alignment (2x2)
    /// row groups into the eigenbasis of their Jacobian Gram matrix and unit-normalize each
    /// live row (Newton PR #84). Automatically enabled when `closureDirectSolve` is true.
    public var closureEigenbasis: Bool = false
    /// Solve same-articulation and world-anchored loop closures jointly via a sparse direct
    /// Cholesky factor of `K = H + J_c^T W J_c` per substep, injecting `Y = K^-1 J^T` into
    /// the regular MF-GS sweep for all other rows (`closure_direct_contacts="sweep"`,
    /// Newton PRs #46, #135, #136, #138, #139). Construction-time option (cannot be toggled on an
    /// existing solver).
    public var closureDirectSolve: Bool = false
    /// Regularization scale `eps` for direct closure row weights `W_r = 1 / (eps * sum_d J_d^2 / H_dd)`.
    public var closureDirectEps: Float = 1.0e-3
    /// Number of primal refinement solves after the initial direct closure solve (`nsolve = 1 + refinements`).
    public var closureDirectRefinements: Int = 2
    /// Number of refinement steps for non-closure responses `Y = K^-1 J^T` in direct sweep mode.
    /// Construction-time option on Metal (determines workspace sizing).
    public var closureDirectResponseRefinements: Int = 1
    /// Relative diagonal shift added to `K` when a near-singular pose hits the Cholesky pivot floor.
    /// Must exceed the effective pivot floor (default `1e-4 * min(1, closureDirectEps / 1e-3)`, Newton default `1e-3`).
    public var closureDirectPivotShift: Float = 1.0e-3
    /// Optional relative Cholesky pivot floor override for direct loop-closure factorization
    /// (Newton `closure_direct_pivot_floor`, steel-webgpu `closure_rank_floor`). When `nil`,
    /// defaults to `1e-4 * min(1, closureDirectEps / 1e-3)`.
    public var closureDirectPivotFloor: Float? = nil
    /// Effective relative pivot floor used by direct loop-closure factorization.
    public var effectiveClosureDirectPivotFloor: Float {
        closureDirectPivotFloor ?? (1.0e-4 * min(Float(1.0), closureDirectEps / 1.0e-3))
    }
    /// Iterations between tree propagations on the RodTree path under
    /// `articulated_contact_response="propagation"` (Newton `propagation_interval`; 1 = propagate
    /// every iteration). Non-rod articulations and free bodies always propagate after each sweep.
    public var propagationInterval: Int = 1
    /// Speculative contact margin [m]. Rows are built when the gap is below
    /// this PLUS the distance the pair can close this step
    /// (contactSpeculativeScale · dt · (speed_a + speed_b)), so resting
    /// stacks build only the rows they need while fast bodies still get
    /// caught before they tunnel. A flat large margin (the old 5 cm) builds
    /// rows for pairs centimetres apart — pure solver work for nothing.
    public var contactMargin: Float = 0.004
    /// Ignore detected contacts whose surface separation exceeds this distance.
    public var contactGapGate: Float = .infinity
    public var contactSpeculativeScale: Float = 1
    /// Substeps between mass-matrix refreshes (Newton's
    /// update_mass_matrix_interval). H(q) changes slowly with pose, and the
    /// Cholesky factor persists, so substeps can reuse the previous factor.
    /// 1 = refresh every substep.
    /// Changing dt always refreshes because implicit drives/drag depend on dt.
    /// After manual CPU pose edits call `invalidateMassMatrix()` or
    /// `resetHistory()`; Metal state uploads invalidate automatically.
    public var massMatrixInterval: Int = 1
    /// Relinearization / `prepare` cadence (`N_prep`): freeze contact Jacobians,
    /// effective masses, and articulation responses across this many micro-steps
    /// of `dt`, advancing gaps linearly (`gap += dt * (J · v)`), splitting
    /// free-body external loads per micro-step, and integrating `q` once per
    /// block from the accumulated mean velocity. 1 = prepare every substep.
    public var prepareInterval: Int = 1
    /// Frequency-based normal contact impedance [Hz] (Newton `contact_hertz`, PR #6127).
    /// When positive, computes mass-independent, timestep- and iteration-bounded `(contactBeta, contactImpedance)`
    /// on closed contact normal rows (`phi <= 0`). When `nil` or `<= 0`, contacts are rigid.
    public var contactHertz: Float? = nil
    /// Damping ratio for `contactHertz` (Newton `contact_damping_ratio`; `1.0` = critically damped).
    public var contactDampingRatio: Float = 1.0
    /// Include mesh / contact surface velocity in the normal approach and restitution target
    /// (Newton `contact_surface_normal_velocity`, PR #6127).
    public var contactSurfaceNormalVelocity: Bool = false
    /// Reduce implicit augmented drive stiffness proportionally when a finite effort limit
    /// saturates (Newton `drive_mode="scaled"`, PR #6127). Requires `massMatrixInterval == 1`.
    public var scaleSaturatedDrives: Bool = false
    /// Early-exit threshold on the maximum velocity change (linear m/s or angular rad/s)
    /// across a full PGS sweep. When positive, a sweep whose maximum velocity update is
    /// at most `convergenceEpsilon` stops the remaining iterations of that pass. Zero
    /// disables early exit and runs every configured iteration.
    public var convergenceEpsilon: Float = 0
    /// Enables per-contact compliance in backends that supply compliant material data.
    /// When enabled without an explicit `frictionModel`, defaults `frictionModel` to `.point`
    /// (matching Newton's `friction_anchor_beta=None` under compliant contacts).
    public var contactCompliance: Bool = false {
        didSet {
            if contactCompliance && frictionModelAuthored != true && frictionModel == .patch {
                frictionModel = .point
                frictionModelAuthored = nil
            } else if !contactCompliance && frictionModelAuthored != true && frictionModel == .point {
                frictionModel = .patch
                frictionModelAuthored = nil
            }
        }
    }
    /// Velocity-limit rows activate when the predictor reaches frac·limit.
    /// Active finite-effort drives always emit their authored limit rows:
    /// they accelerate in the constraint solve, after the predictor. Other
    /// contact/closure impulses may cross an inactive limit; use frac 0 for
    /// always-on enforcement. Only authored one-DOF limits are supported.
    public var velocityLimitActivationFraction: Float = 0
    /// End-gap slop absorbing float32 residuals on rows that land exactly at
    /// contact (Newton `_STEEL_CONTACT_END_GAP_SLOP`).
    public static let contactEndGapSlop: Float = 1.0e-6

    /// Relative diagonal load of the factored mass matrix:
    /// `H + massMatrixRelativeLoad * diag(H)`. The default 0 factors `H`
    /// itself, as Newton does. A load is not a small change for a mode whose
    /// normalized pivot is near it: on a light chain with a heavy tip (pivot
    /// about 1e-5) a 1e-5 load adds energy at any step size. A chain that
    /// gains energy under semi-implicit Euler needs a smaller step instead.
    public var massMatrixRelativeLoad: Float = 0
    /// How contact and joint-limit rows treat arrivals within the step.
    public var impactModel: SteelImpactModel = .steelBias
    /// Joint-limit rows are built only when `q` is within
    /// `jointLimitActivationGap + jointLimitActivationSpeedScale * dt * |v̂|`
    /// of a finite limit (Newton's speed-aware gate: 0.05 and 2). An infinite
    /// gap builds every finite limit's row every step.
    public var jointLimitActivationGap: Float = 0.05
    public var jointLimitActivationSpeedScale: Float = 2
    /// Seed contact and closure rows with the previous step's impulses
    /// (Newton `contact_warmstart`, default off). Also retains legacy raw-row
    /// reuse for closures unless `closureWarmStart` selects physical load transport.
    public var contactWarmStart: Bool = false
    /// Newton scales contact history by this factor and the timestep ratio.
    public var contactWarmStartDecay: Float = 1
    public var contactReductionPolicy: SteelContactReductionPolicy = .allWitnesses
    /// Compatibility switch for compact compound-body support polygons.
    public var contactReduction: Bool {
        get { contactReductionPolicy != .allWitnesses }
        set { contactReductionPolicy = newValue ? .supportPolygon : .allWitnesses }
    }
    /// Width of a body-pair reduction cell in meters.
    public var contactReductionCellSize = Float(SteelContactReductionPolicy.defaultCellSize)
    /// Maximum clearance admitted by Newton's witness-velocity prediction, in metres.
    public var speculativeContactGapMax: Float? = nil
    public var contactPreparationError: String? {
        contactReductionPolicy.cellSizeError(contactReductionCellSize)
    }
    /// Contact friction law (`.patch` = fixed-normal with persistent patches, `.point`, or coupled cones).
    public var frictionModel: SteelFrictionModel = .patch {
        didSet { frictionModelAuthored = true }
    }
    private var frictionModelAuthored: Bool?
    /// Last-substep force outputs to retain. Select before constructing a solver.
    public var observables: SteelObservables = []
    /// Pairwise material combine rule for built-in collision (external streams arrive combined).
    public var frictionCombine: SteelMaterialCombine = .average
    public var restitutionCombine: SteelMaterialCombine = .average

    /// Single source of truth for every iterative solve loop.
    public var iterationBudget: SteelIterationBudget {
        SteelIterationBudget(
            positionIterations: iterations,
            velocityIterations: velocityIterations,
            closureIterationsPerIteration: closureExtraIterations)
    }

    public init() {}

    /// The former Newton preset. Newton's constructor defaults are now
    /// `SteelOptions()`.
    @available(*, deprecated, renamed: "init()", message: "SteelOptions() now has Newton's defaults")
    public static var newtonSteel: SteelOptions { SteelOptions() }
}

/// Flattened multi-world model. Worlds are independent islands (batched RL
/// environments); every world instances the same articulation list in v1
/// batched construction, but heterogeneous hand-built models are supported
/// as long as per-world DOF windows are contiguous.
public struct SteelModel: Sendable {
    /// Newton replaces each prescribed DOF's authored armature during the solve.
    package static let prescribedArmature: Float = 1e10

    package func closureIsInitiallyEnabled(_ index: Int) -> Bool {
        !closureEnabled.indices.contains(index) || closureEnabled[index]
    }

    package func jointIsPrescribed(_ joint: Int) -> Bool { bodyMotionParameters[Int(jointChild[joint])].w != 0 }

    /// Newton interprets nonpositive and infinite drive effort as unbounded. A finite
    /// sentinel keeps the serial drive-row route distinct from the augmented route.
    package static func driveEffortBound(_ value: Float, augmented: Bool) -> Float {
        value > 0 && value.isFinite ? value : (augmented ? .infinity : Float.greatestFiniteMagnitude)
    }

    /// Effective solve parameters; the authored model keeps its original armatures.
    package func integrated() -> SteelModel {
        let hasBodySpeed = bodySpeedLimits.contains { $0.x > 0 || $0.y > 0 }
        let hasPrescribed = bodyMotionParameters.contains { $0.w != 0 }
        var copy = self
        for j in jointType.indices where jointType[j] == SteelJointType.d6.rawValue { copy.refreshD6Axes(j) }
        for d in effortLimit.indices where effortLimit[d] <= 0 {
            copy.effortLimit[d] = Self.driveEffortBound(effortLimit[d], augmented: clampsExplicitDriveEffort[d])
        }
        if hasPrescribed {
            for j in 0..<jointCount where jointIsPrescribed(j) {
                for d in Int(jointQdStart[j])..<Int(jointQdStart[j + 1]) {
                    copy.armature[d] = Self.prescribedArmature
                    copy.jointFriction[d] = 0
                    copy.jointFrictionLoadCoefficient[d] = 0
                }
            }
        }
        if hasBodySpeed {
            for art in 0..<articulationCount {
                let j = Int(articulationJointStart[art])
                guard articulationJointStart[art + 1] == j + 1, jointType[j] == SteelJointType.free.rawValue else {
                    continue
                }
                let body = Int(jointChild[j])
                if bodyMotionParameters[body].w != 0 { continue }
                let limits = bodySpeedLimits[body]
                let ds = Int(jointQdStart[j])
                for d in 0..<6 {
                    let authored = limits[d / 3]
                    if authored > 0 { copy.velocityLimit[ds + d] = authored }
                }
            }
        }
        return copy
    }

    // Sizes
    public var worldCount: Int
    public var articulationCount: Int
    public var bodyCount: Int
    public var jointCount: Int
    public var coordCount: Int
    public var dofCount: Int
    public var maxWorldDofs: Int
    public var maxWorldCoords: Int = 0
    public var maxWorldBodies: Int = 0
    public var maxWorldArticulations: Int = 0
    /// Per-world CSR starts (length `worldCount + 1`). Populated for both homogeneous and heterogeneous models.
    public var worldArticulationStart: [Int32] = [0]
    public var worldBodyStart: [Int32] = [0]
    public var worldJointStart: [Int32] = [0]
    public var worldCoordStart: [Int32] = [0]
    public var worldDofStart: [Int32] = [0]
    /// True when every world has identical articulation, body, joint, coord, dof, and closure counts.
    public var isUniformWorldLayout: Bool = true

    // Per articulation
    public var articulationJointStart: [Int32]  // count+1 CSR over joints
    public var articulationDofStart: [Int32]
    public var articulationWorld: [Int32]
    public var articulationDofCount: [Int32]
    public var articulationRootIsFree: [Int32]

    // Per joint
    public var jointType: [Int32]
    public var jointParent: [Int32]  // parent BODY (global), -1 root
    public var jointChild: [Int32]  // child BODY (global)
    public var jointAncestor: [Int32]  // parent JOINT (global), -1
    public var jointQStart: [Int32]  // count+1
    public var jointQdStart: [Int32]  // count+1
    public var jointArticulation: [Int32]
    public var jointXp: [Transform]
    public var jointXc: [Transform]
    public var jointAxis: [F3]
    public var jointD6LinearDofCount: [Int32]
    /// Structural rest rotation per joint (identity for non-cable joints).
    public var jointRestQ: [Quat] = []
    /// Optional Dahl hysteresis parameters per joint (0 disables hysteresis).
    public var jointDahlEpsMax: [Float] = []
    public var jointDahlTau: [Float] = []
    /// D6 axis (zero for other joint kinds).
    public var jointDofAxis: [F3]
    // Only Newton D6 joints with two angular axes need a converted angular basis. Keep
    // authored axes separately so editing one axis never overwrites its partner's input.
    package var solveDofAxes: [F3] = []

    package func solveAxis(_ d: Int) -> F3 { solveDofAxes.isEmpty ? jointDofAxis[d] : solveDofAxes[d] }

    package mutating func refreshD6Axes(_ joint: Int) {
        guard jointType[joint] == SteelJointType.d6.rawValue else { return }
        let first = Int(jointQdStart[joint]) + Int(jointD6LinearDofCount[joint])
        guard Int(jointQdStart[joint + 1]) - first == 2 else { return }
        if solveDofAxes.isEmpty { solveDofAxes = jointDofAxis }
        let basis = SteelD6AngularPair(jointDofAxis[first], jointDofAxis[first + 1]).basis
        solveDofAxes[first] = basis.first
        solveDofAxes[first + 1] = basis.second
    }


    // Per DOF
    public var armature: [Float]
    public var targetKe: [Float]
    public var targetKd: [Float]
    public var passiveStiffness: [Float]
    public var passiveDamping: [Float]
    public var springReference: [Float]
    public var jointFrictionLoadCoefficient: [Float]
    /// Dry joint friction per DOF (`SteelJointDesc.friction`).
    public var jointFriction: [Float]
    public var effortLimit: [Float]
    public var clampsExplicitDriveEffort: [Bool]
    public var limitLower: [Float]
    public var limitUpper: [Float]
    public var velocityLimit: [Float]

    // Per body
    public var bodyMass: [Float]
    public var bodyGravityScale: [Float]
    /// x angular damping, y linear damping, z depenetration speed, w prescribed-motion flag.
    public var bodyMotionParameters: [SIMD4<Float>]
    public var bodySpeedLimits: [SIMD2<Float>]
    public var bodyInertia: [F3]

    public var bodyCom: [F3]
    public var bodyShape: [SteelShape]
    public var bodyFriction: [Float]
    public var bodyRestitution: [Float]
    /// Free-rigid angular friction per body: (torsional, rolling) [m].
    public var bodyAngularFriction: [SIMD2<Float>] = []
    /// Raw coefficients with an explicit contact dimension. Native inputs otherwise infer it.
    public var builtinAngularMaterial: [Int: SteelShapeAngularMaterial] = [:]
    public var externalAngularMaterial: [Int: SteelShapeAngularMaterial] = [:]
    public var bodyWorld: [Int32]

    /// Scene collider index -> Steel body index (replica-local when `contactBodyOfShapeIsGlobal == false`,
    /// or global Steel body index directly when `contactBodyOfShapeIsGlobal == true`).
    /// Static colliders map to -1; disabled/invalid colliders map to Int32.min.
    /// Hand-built models leave this empty and use the built-in narrow phase.
    public var contactBodyOfShape: [Int32] = []
    /// True when `contactBodyOfShape` and all per-shape contact arrays (`contactShapeGaps`,
    /// `contactShapeAdhesion`, `contactShapeTorsionRadius`, `contactShapeAngularFriction`,
    /// `contactPatchLeaves`) are indexed globally across all worlds rather than per-world template.
    public var contactBodyOfShapeIsGlobal: Bool = false
    /// Collision leaf to authored shape for contact observation. Empty when one shape is one collider.
    public var contactShapeSources: [Int] = []
    /// Optional external support in stream order, shared by every world or supplied world-major.
    public var contactPatchLeaves: [SteelContactPatchLeaf] = []
    /// Envelope contributions from collision-disabled shapes, in world-major body order.
    package var nonCollidingPatchRadii: [Float] = []
    public var contactShapeGaps: [Float] = []
    /// Published velocities for Newton bodies outside all articulations. Their fixed collision
    /// anchors have zero solver velocity, independently of the state copied out.
    public var passthroughTwists: [Int: SteelBodyTwist] = [:]
    /// Optional per-shape (adhesion in N, contact gap in m), in stream shape order.
    public var contactShapeAdhesion: [SIMD2<Float>] = []
    /// Optional native shape adhesion, one force [N] per body or static shape.
    /// Per-shape collision distances. A missing side inherits half the solver's contact margin.
    public var bodyContactGaps: [Float?] = []
    public var staticContactGaps: [Float?] = []
    public var groundContactGap: Float?

    package func shapeContactGap(_ body: Int) -> Float? {
        if body == -1 { return groundContactGap }
        if body < -1 {
            let index = -2 - body
            return staticContactGaps.indices.contains(index) ? staticContactGaps[index] : nil
        }
        return bodyContactGaps.indices.contains(body) ? bodyContactGaps[body] : nil
    }

    public var bodyAdhesion: [Float] = []
    public var staticAdhesion: [Float] = []
    public var groundAdhesion: Float = 0
    public var bodyTorsionRadius: [Float] = []
    public var staticTorsionRadius: [Float] = []
    public var groundTorsionRadius: Float = 0
    /// Per external shape in the contact producer's shape order.
    public var contactShapeTorsionRadius: [Float] = []
    /// External producer shape identity to free-rigid (spin, rolling) coefficients [m].
    public var contactShapeAngularFriction: [SIMD2<Float>] = []

    package var hasContactTorsion: Bool {
        groundTorsionRadius != 0 || bodyTorsionRadius.contains { $0 != 0 }
            || staticTorsionRadius.contains { $0 != 0 } || contactShapeTorsionRadius.contains { $0 != 0 }
    }

    package var hasContactAdhesion: Bool {
        groundAdhesion > 0 || bodyAdhesion.contains { $0 > 0 } || staticAdhesion.contains { $0 > 0 }
            || contactShapeAdhesion.contains { $0.x > 0 }
    }

    /// Shapes on the same body with identical material can contribute to the same manifold.
    public var contactReductionGroups: [UInt32] = [] {
        didSet { contactReductionMaterials = [] }
    }
    package var contactReductionMaterials: [SteelContactReductionMaterial] = []
    public package(set) var kinematicRotations: [SteelKinematicRotation] = []
    /// Replica-local collider mapping, absent in models without prescribed motion.
    public package(set) var kinematicRotationOfShape: [Int32] = []
    /// Inverse maps used only by the compatibility primitive generator.
    /// Production contact generators identify colliders directly.
    public var contactShapeOfBody: [Int32] = []
    public var contactShapeOfStatic: [Int32] = []
    public var groundContactShape: Int32 = -1

    public var gravity: F3 { didSet { worldGravities = []; articulationGravities = [] } }
    public private(set) var worldGravities: [F3] = []
    // A selected model may include a Newton global tree with a field distinct from its local world.
    package var articulationGravities: [F3] = []

    package var initialArticulationGravities: [F3] {
        if !articulationGravities.isEmpty { return articulationGravities }
        return worldGravities.isEmpty ? [] : articulationWorld.map { worldGravities[Int($0)] }
    }

    /// Author a uniform field or one vector per local world, in metres per second squared.
    public mutating func setWorldGravity(_ vectors: [F3]) throws {
        let overrides = try steelGravityOverrides(vectors, worlds: worldCount)
        gravity = vectors[0]
        worldGravities = overrides
    }
    /// Scene-authored damping rates [1/s]. Linear drag is implicit in the
    /// articulated mass solve. Angular drag is a COM torque -r*I*omega.
    /// Both respond through the full articulation; rotor armature is not body drag.
    public var authoredLinearDamping: Float = 0
    public var authoredAngularDamping: Float = 0

    /// The analytic z=0 plane exists only when the compiled scene contains
    /// an enabled authored ground collider. Hand-built models retain the
    /// historical enabled default.
    public var groundEnabled: Bool = true
    public var groundFriction: Float = 0.8
    public var groundRestitution: Float = 0
    /// Free-rigid (torsional, rolling) friction [m] of the ground and of each
    /// static shape (empty: zero).
    public var groundAngularFriction: SIMD2<Float> = .zero

    /// Static collision geometry beyond the ground plane (world-fixed,
    /// shared by every world): towers, anchors, elevated platforms.
    public var staticShapes: [SteelShape] = []
    public var staticPoses: [Transform] = []
    public var staticFriction: [Float] = []
    public var staticRestitution: [Float] = []
    public var staticAngularFriction: [SIMD2<Float>] = []

    /// Collision exclusions in replica-local body indices: jointed/springed
    /// pairs never collide (their joint holds them in near-contact
    /// permanently; contact rows against a jointed direction are close to
    /// kinematically singular and Baumgarte turns them into launches).
    /// Key = lo << 32 | hi (lo < hi local body indices, or global body indices when `collisionExcludedIsGlobal`).
    public var collisionExcluded: Set<UInt64> = []
    /// Same, body vs static shape: body << 32 | staticIndex.
    public var collisionExcludedStatic: Set<UInt64> = []
    /// True when `collisionExcluded` and `collisionExcludedStatic` store global Steel body indices.
    public var collisionExcludedIsGlobal: Bool = false

    // Loop closures, replicated per world (global body indices).
    public var closureBodyA: [Int32] = []
    public var closureBodyB: [Int32] = []
    public var closureRA: [F3] = []
    public var closureRB: [F3] = []
    public var closureRestRotation: [Quat] = []
    public var closureLockRotation: [Int32] = []
    /// Authored initial row enable, independent of grasp release and physical fracture.
    public var closureEnabled: [Bool] = []
    public var closureHingeAxisA: [F3] = []
    public var closureHingeAxisB: [F3] = []
    /// Bilateral mimic rows in global state coordinates.
    public var mimicConstraints: [SteelMimicConstraint] = []
    public var closureArmature: [Float] = []
    public var closureDamping: [Float] = []
    public var closureFracture: [Float] = []
    public var closureFractureLinear: [Int32] = []
    /// Closures that start released. A runtime slot reserves its rows and
    /// row position without constraining anything until the host binds
    /// it; without this it would weld its placeholder body on the first step.
    public var closureStartsReleased: [Int32] = []
    public var closureWorldStart: [Int32] = [0]
    // Cable loop-closure constitutive data (empty when no cable closures exist).
    public var closureIsCable: [Int32] = []
    public var closureCableParentRot: [Quat] = []
    public var closureCableChildRot: [Quat] = []
    public var closureCableRestQ: [Quat] = []
    public var closureCableKe: [Float] = []
    public var closureCableKd: [Float] = []
    public var closureCableDahlEpsMax: [Float] = []
    public var closureCableDahlTau: [Float] = []

    /// True when the model contains any tree cable joint or cable loop closure.
    public var hasCableJoints: Bool {
        jointType.contains(SteelJointType.cable.rawValue) || closureIsCable.contains(1)
    }

    /// True when any cable joint or cable closure has Dahl hysteresis enabled.
    public var hasDahlHysteresis: Bool {
        jointDahlTau.contains(where: { $0 > 0 }) || closureCableDahlTau.contains(where: { $0 > 0 })
    }

    /// True when joint `j` is an inextensible 3-DOF cable joint (4q, 3qd).
    @inline(__always)
    public func jointIsInextensibleCable(_ j: Int) -> Bool {
        jointType[j] == SteelJointType.cable.rawValue && (jointQdStart[j + 1] - jointQdStart[j]) == 3
    }

    /// True when joint `j` is an extensible 6-DOF cable joint (7q, 6qd).
    @inline(__always)
    public func jointIsExtensibleCable(_ j: Int) -> Bool {
        jointType[j] == SteelJointType.cable.rawValue && (jointQdStart[j + 1] - jointQdStart[j]) == 6
    }

    /// True when the articulation holds any cable joint, whatever its other joints are.
    public func articulationHoldsCable(_ art: Int) -> Bool {
        (Int(articulationJointStart[art])..<Int(articulationJointStart[art + 1]))
            .contains { jointType[$0] == SteelJointType.cable.rawValue }
    }

    /// Per-articulation flag: pure full-spatial cable tree (only FREE and 6-DOF CABLE joints, at least one CABLE).
    public func articulationIsSpatialCable(_ art: Int) -> Bool {
        let j0 = Int(articulationJointStart[art])
        let j1 = Int(articulationJointStart[art + 1])
        var hasCable = false
        for j in j0..<j1 {
            let t = jointType[j]
            if t == SteelJointType.cable.rawValue {
                if jointQdStart[j + 1] - jointQdStart[j] != 6 { return false }
                hasCable = true
            } else if t != SteelJointType.free.rawValue {
                return false
            }
        }
        return hasCable
    }

    /// Per-articulation flag: contains at least one inextensible 3-DOF cable joint (uses carried body momenta).
    public func articulationIsInextensibleCable(_ art: Int) -> Bool {
        let j0 = Int(articulationJointStart[art])
        let j1 = Int(articulationJointStart[art + 1])
        for j in j0..<j1 where jointIsInextensibleCable(j) {
            return true
        }
        return false
    }

    /// Initial generalized coordinates (assembled from joint anchors so a
    /// freshly-reset state reproduces the authored pose).
    public var initialQ: [Float]
    public var initialQd: [Float]
    public var initialTargetPos: [Float]
    public var initialTargetVel: [Float]

    /// Build `worlds` replicas of the given articulations.
    /// Bilateral projection can group several world-rooted trees into one articulation.
    /// When grouped, only the first tree may have a free root.
    public init(
        articulations: [SteelArticulation], worlds: Int,
        gravity: F3 = F3(0, 0, -9.81),
        closures: [SteelLoopClosure] = [],
        allowWorldRootForest: Bool = false
    ) {
        self.init(
            worldArticulations: Array(repeating: articulations, count: worlds),
            worldClosures: Array(repeating: closures, count: worlds),
            gravity: gravity,
            allowWorldRootForest: allowWorldRootForest)
    }

    /// Build a general multi-world model whose worlds may have completely different articulations,
    /// body counts, DOF counts, and loop closures. Each world's entities occupy contiguous CSR ranges
    /// (`worldArticulationStart`, `worldBodyStart`, `worldJointStart`, `worldCoordStart`, `worldDofStart`).
    public init(
        worldArticulations: [[SteelArticulation]],
        worldClosures: [[SteelLoopClosure]]? = nil,
        gravity: F3 = F3(0, 0, -9.81),
        allowWorldRootForest: Bool = false
    ) {
        let worlds = worldArticulations.count
        precondition(worlds > 0, "SteelModel requires at least one world")
        let closuresByWorld = worldClosures ?? Array(repeating: [], count: worlds)
        precondition(closuresByWorld.count == worlds, "worldClosures count must match worldArticulations count")
        worldCount = worlds
        self.gravity = gravity
        worldArticulationStart = [0]
        worldBodyStart = [0]
        worldJointStart = [0]
        worldCoordStart = [0]
        worldDofStart = [0]
        articulationJointStart = [0]
        articulationDofStart = [0]
        articulationWorld = []
        articulationDofCount = []
        articulationRootIsFree = []
        jointType = []
        jointParent = []
        jointChild = []
        jointAncestor = []
        jointQStart = [0]
        jointQdStart = [0]
        jointArticulation = []
        jointXp = []
        jointXc = []
        jointAxis = []
        jointD6LinearDofCount = []
        jointDofAxis = []
        armature = []
        targetKe = []
        targetKd = []
        effortLimit = []
        clampsExplicitDriveEffort = []
        passiveStiffness = []
        passiveDamping = []
        springReference = []
        jointFrictionLoadCoefficient = []
        jointFriction = []
        limitLower = []
        limitUpper = []
        velocityLimit = []
        bodyMass = []
        bodyGravityScale = []
        bodyMotionParameters = []
        bodySpeedLimits = []
        bodyInertia = []
        bodyCom = []
        bodyShape = []
        bodyFriction = []
        bodyRestitution = []
        bodyWorld = []
        initialQ = []
        initialQd = []
        initialTargetPos = []
        initialTargetVel = []

        var q = 0, qd = 0, joints = 0, bodies = 0, arts = 0
        var maxWorldDofsAcc = 0, maxWorldCoordsAcc = 0, maxWorldBodiesAcc = 0, maxWorldArtsAcc = 0

        for world in 0..<worlds {
            let worldQBase = q, worldDofBase = qd, worldBodyBase = bodies, worldArtBase = arts
            for art in worldArticulations[world] {
                precondition(!art.joints.isEmpty, "articulation needs joints")
                let bodyBase = bodies
                let jointBase = joints
                var artDofs = 0
                // Validate topological order and root shape.
                for (j, joint) in art.joints.enumerated() {
                    precondition(
                        joint.child == Int32(j),
                        "joints must be topologically sorted with child == joint index")
                    if j == 0 {
                        precondition(joint.parent == -1, "first joint must root the tree")
                    } else {
                        precondition(
                            (joint.parent >= 0 && joint.parent < Int32(j)) || (allowWorldRootForest && joint.parent == -1),
                            "parents must precede children")
                        // The free-joint S basis, transport pair, and
                        // COM-reconstructed integration are derived for
                        // world-rooted joints only; a descendant free joint
                        // would spawn double-transformed and leak momentum.
                        precondition(
                            joint.type != .free,
                            "free joints are only supported at articulation roots")
                    }
                }
                for joint in art.joints {
                    jointType.append(joint.type.rawValue)
                    jointParent.append(joint.parent < 0 ? -1 : joint.parent + Int32(bodyBase))
                    jointChild.append(joint.child + Int32(bodyBase))
                    // Ancestor = the joint whose child is our parent body.
                    // With child == joint index this is parent's own index.
                    jointAncestor.append(joint.parent < 0 ? -1 : joint.parent + Int32(jointBase))
                    jointArticulation.append(Int32(arts))
                    // Free ROOT joints follow Newton's convention: the world
                    // anchor lives in the coordinate itself (q = world pose)
                    // and X_p stays identity — the integrator advances q as a
                    // world-frame pose, so authoring it into X_p as well
                    // would double the spawn transform.
                    let freeRoot = joint.type == .free && joint.parent < 0
                    jointXp.append(freeRoot ? .identity : joint.parentAnchor)
                    jointXc.append(joint.childAnchor)
                    jointAxis.append(simd_normalize(joint.axis))

                    jointD6LinearDofCount.append(Int32(joint.type == .cable ? (joint.cableInextensible ? 0 : 3) : joint.d6LinearDofCount))
                    jointRestQ.append(joint.restRotation.normalized)
                    jointDahlEpsMax.append(joint.dahlEpsMax)
                    jointDahlTau.append(joint.dahlTau)
                    let nq = joint.coordinateCount
                    let nqd = joint.dofCount
                    q += nq
                    qd += nqd
                    artDofs += nqd
                    jointQStart.append(Int32(q))
                    jointQdStart.append(Int32(qd))
                    for k in 0..<nqd {
                        jointDofAxis.append(joint.type == .d6 ? simd_normalize(joint.d6Axes[k]) : .zero)
                        armature.append(joint.armature)
                        targetKe.append(joint.targetKe)
                        targetKd.append(joint.targetKd)
                        let pk = joint.cableStiffness.map { $0[k] } ?? joint.passiveStiffness
                        let pc = joint.cableDamping.map { $0[k] } ?? joint.passiveDamping
                        passiveStiffness.append(pk)
                        passiveDamping.append(pc)
                        springReference.append(joint.springReference)
                        jointFrictionLoadCoefficient.append(joint.frictionLoadCoefficient)
                        jointFriction.append(joint.type == .free || joint.type == .cable ? 0 : joint.friction)
                        initialTargetPos.append(joint.targetPosition)
                        initialTargetVel.append(joint.targetVelocity)
                        effortLimit.append(joint.effortLimit)
                        clampsExplicitDriveEffort.append(joint.clampsExplicitDriveEffort)
                        let constrained = nqd == 1 || joint.type == .d6
                        limitLower.append(constrained ? joint.limitLower : -.infinity)
                        limitUpper.append(constrained ? joint.limitUpper : .infinity)
                        velocityLimit.append(constrained ? joint.velocityLimit : .infinity)
                    }
                    // Neutral initial coordinates.
                    switch joint.type {
                    case .prismatic, .revolute: initialQ.append(0)
                    case .fixed: break
                    case .ball: initialQ.append(contentsOf: [0, 0, 0, 1])
                    case .d6: initialQ.append(contentsOf: Array(repeating: 0, count: nq))
                    case .cable:
                        if joint.cableInextensible {
                            initialQ.append(contentsOf: [0, 0, 0, 1])
                        } else {
                            initialQ.append(contentsOf: [0, 0, 0, 0, 0, 0, 1])
                        }
                    case .free:
                        let t = joint.parentAnchor
                        initialQ.append(contentsOf: [
                            t.position.x, t.position.y, t.position.z,
                            t.rotation.imag.x, t.rotation.imag.y,
                            t.rotation.imag.z, t.rotation.real,
                        ])
                    }
                    initialQd.append(contentsOf: Array(repeating: 0, count: nqd))
                    joints += 1
                }
                for body in art.bodies {
                    precondition(
                        body.gravityScale.isFinite && body.gravityScale >= 0,
                        "body gravity scale must be finite and nonnegative")
                    bodyMass.append(body.mass)
                    bodyGravityScale.append(body.gravityScale)
                    bodyMotionParameters.append(SIMD4(
                        body.angularDamping, body.linearDamping, body.maxDepenetrationSpeed, body.kinematic ? 1 : 0))
                    bodySpeedLimits.append(SIMD2(body.maxLinearSpeed, body.maxAngularSpeed))
                    bodyInertia.append(body.inertia)
                    bodyCom.append(body.com)
                    bodyShape.append(body.shape)
                    bodyFriction.append(body.friction)
                    bodyRestitution.append(body.restitution)
                    bodyAngularFriction.append(SIMD2(body.torsionalFriction, body.rollingFriction))
                    bodyTorsionRadius.append(body.minTorsionalPatchRadius)
                    bodyWorld.append(Int32(world))
                }
                bodies += art.bodies.count
                articulationJointStart.append(Int32(joints))
                articulationDofStart.append(Int32(qd))
                articulationWorld.append(Int32(world))
                articulationDofCount.append(Int32(artDofs))
                articulationRootIsFree.append(art.joints[0].type == .free ? 1 : 0)
                arts += 1
            }
            maxWorldDofsAcc = max(maxWorldDofsAcc, qd - worldDofBase)
            maxWorldCoordsAcc = max(maxWorldCoordsAcc, q - worldQBase)
            maxWorldBodiesAcc = max(maxWorldBodiesAcc, bodies - worldBodyBase)
            maxWorldArtsAcc = max(maxWorldArtsAcc, arts - worldArtBase)
            worldArticulationStart.append(Int32(arts))
            worldBodyStart.append(Int32(bodies))
            worldJointStart.append(Int32(joints))
            worldCoordStart.append(Int32(q))
            worldDofStart.append(Int32(qd))
        }

        // Closures offset by each world's own body start.
        for world in 0..<worlds {
            let base = worldBodyStart[world]
            for c in closuresByWorld[world] {
                closureBodyA.append(c.bodyA < 0 ? -1 : c.bodyA + base)
                closureBodyB.append(c.bodyB + base)
                closureRA.append(c.rA)
                closureRB.append(c.rB)
                closureRestRotation.append(c.restRotation)
                closureLockRotation.append(c.lockRotation ? 1 : 0)
                closureEnabled.append(c.enabled)
                closureHingeAxisA.append(c.hingeAxes?.parent ?? .zero)
                closureHingeAxisB.append(c.hingeAxes?.child ?? .zero)
                closureArmature.append(c.armature)
                closureDamping.append(c.passiveDamping)
                closureFracture.append(c.fracture)
                closureFractureLinear.append(c.fractureLinear ? 1 : 0)
                closureStartsReleased.append(0)
                if let cable = c.cable {
                    closureIsCable.append(1)
                    closureCableParentRot.append(cable.parentAnchorRotation)
                    closureCableChildRot.append(cable.childAnchorRotation)
                    closureCableRestQ.append(cable.restRotation)
                    closureCableKe.append(contentsOf: cable.stiffness)
                    closureCableKd.append(contentsOf: cable.damping)
                    closureCableDahlEpsMax.append(cable.dahlEpsMax)
                    closureCableDahlTau.append(cable.dahlTau)
                } else {
                    closureIsCable.append(0)
                    closureCableParentRot.append(Quat(real: 1, imag: .zero))
                    closureCableChildRot.append(Quat(real: 1, imag: .zero))
                    closureCableRestQ.append(Quat(real: 1, imag: .zero))
                    closureCableKe.append(contentsOf: [0, 0, 0, 0, 0, 0])
                    closureCableKd.append(contentsOf: [0, 0, 0, 0, 0, 0])
                    closureCableDahlEpsMax.append(0)
                    closureCableDahlTau.append(0)
                }
            }
            closureWorldStart.append(Int32(closureBodyA.count))
        }

        articulationCount = arts
        bodyCount = bodies
        jointCount = joints
        coordCount = q
        dofCount = qd
        maxWorldDofs = maxWorldDofsAcc
        maxWorldCoords = maxWorldCoordsAcc
        maxWorldBodies = maxWorldBodiesAcc
        maxWorldArticulations = maxWorldArtsAcc

        // Uniform layout check across all worlds.
        if worlds <= 1 {
            isUniformWorldLayout = true
        } else {
            let a0 = worldArticulationStart[1] - worldArticulationStart[0]
            let b0 = worldBodyStart[1] - worldBodyStart[0]
            let j0 = worldJointStart[1] - worldJointStart[0]
            let q0 = worldCoordStart[1] - worldCoordStart[0]
            let d0 = worldDofStart[1] - worldDofStart[0]
            let c0 = closureWorldStart[1] - closureWorldStart[0]
            var uniform = true
            for w in 1..<worlds {
                if (worldArticulationStart[w + 1] - worldArticulationStart[w]) != a0
                    || (worldBodyStart[w + 1] - worldBodyStart[w]) != b0
                    || (worldJointStart[w + 1] - worldJointStart[w]) != j0
                    || (worldCoordStart[w + 1] - worldCoordStart[w]) != q0
                    || (worldDofStart[w + 1] - worldDofStart[w]) != d0
                    || (closureWorldStart[w + 1] - closureWorldStart[w]) != c0
                {
                    uniform = false
                    break
                }
            }
            isUniformWorldLayout = uniform
        }
        // Fix articulationDofStart semantics: entry i must be the FIRST dof of
        // articulation i (we appended ends above with a leading 0, so the
        // prefix array is already correct: starts[i] = ends[i-1]).
    }
}

extension SteelOptions {
    /// Newton PR #6127 `_frequency_weights`: mass-independent contact frequency & damping ratio.
    /// Returns `(contactBeta, contactImpedance)` for closed contact normal rows (`phi <= 0`).
    /// When `contactHertz` is `nil` or non-positive, contacts are rigid: `(beta, 0)`.
    package func resolvedContactImpedance(
        dt: Float, iterations: Int, velocityIterations: Int, substeps: Int = 1
    ) -> (contactBeta: Float, contactImpedance: Float) {
        guard let hertz = contactHertz, hertz.isFinite, hertz > 0, dt.isFinite, dt > 0, iterations > 0 else {
            return (beta, 0)
        }
        let d = Double(dt)
        let h = Double(hertz)
        let subs = Double(max(substeps, 1))
        let iters = Double(iterations)
        let relax = Double(max(velocityIterations, 0))
        let damping = 2.0 * Double(contactDampingRatio.isFinite ? max(contactDampingRatio, 0) : 1.0)
        var lo = 0.0
        var hi = min(Double.pi, 4.0 * Double.pi / subs, 2.0 * Double.pi * h * d)
        var x = hi
        for _ in 0..<55 {
            let a = x * (damping + x)
            let retained = pow(a / (1.0 + a), iters)
            if x * x * retained <= a * (1.0 - retained) + relax {
                lo = x
                if lo == hi { break }
            } else {
                hi = x
            }
            x = 0.5 * (lo + hi)
        }
        if lo <= 0.0 {
            return (0, 0)
        }
        let a = lo * (damping + lo)
        let effBeta = lo / (damping + lo)
        // w = a / (1 + a) = 1 / (1 + g)  ==>  g = 1 / a
        let effReg = 1.0 / a
        return (Float(effBeta), Float(effReg))
    }
}

extension SteelModel {
    package var kinematicArticulations: [Bool] {
        (0..<articulationCount).map { a in
            let j = Int(articulationJointStart[a])
            return articulationJointStart[a + 1] == j + 1 && jointType[j] == SteelJointType.free.rawValue && jointIsPrescribed(j)
        }
    }

    /// True when an impulse on the body can change at least one generalized
    /// velocity. A fixed link still responds through a movable ancestor;
    /// a fully world-fixed chain does not.
    package var bodyHasResponseDof: [Bool] {
        (0..<bodyCount).map { body in
            var joint = body
            while joint >= 0 {
                if !jointIsPrescribed(joint) && jointQdStart[joint + 1] > jointQdStart[joint] {
                    return true
                }
                joint = Int(jointAncestor[joint])
            }
            return false
        }
    }
}

@inline(__always)
package func steelContactCanRespond(
    _ bodyA: Int, _ bodyB: Int,
    _ bodyHasResponseDof: [Bool]
) -> Bool {
    (bodyA >= 0 && bodyHasResponseDof[bodyA])
        || (bodyB >= 0 && bodyHasResponseDof[bodyB])
}

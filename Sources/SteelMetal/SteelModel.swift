import simd
import SteelCore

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
    case distance = 6

    var hasScalarCoordinates: Bool { self == .revolute || self == .prismatic || self == .d6 }

    /// Static coordinate count. For D6, use the joint or model instance.
    public var coordCount: Int {
        switch self {
        case .prismatic, .revolute: return 1
        case .fixed, .d6: return 0
        case .free, .distance: return 7
        case .ball: return 4
        }
    }

    public var dofCount: Int {
        switch self {
        case .prismatic, .revolute: return 1
        case .fixed, .d6: return 0
        case .free, .distance: return 6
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
    public var coordinateCount: Int { type == .d6 ? d6Axes.count : type.coordCount }
    public var dofCount: Int { type == .d6 ? d6Axes.count : type.dofCount }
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
    /// Scalar springs act towards springReference. Native ball springs rest at identity.
    /// Units: N/m and N s/m for sliders;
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
                || type == .ball || type == .revolute || type == .prismatic || type == .d6)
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
    /// `steel:condim` 4 / 6). Used by `SteelFrictionModel.newtonFixedNormal` on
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

@inline(__always)
func steelContactPayloadIsValid(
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
enum SteelWarmLayout {
    static let contactsPerPair = 8
    static let rowsPerContact = 3
    static let pointRowsPerPair = contactsPerPair * rowsPerContact
    static let patchRowsPerPair = 6
    static let rowsPerPair = pointRowsPerPair + patchRowsPerPair

    static func point(pair: Int, slot: Int, row: Int) -> Int {
        pair * rowsPerPair + slot * rowsPerContact + row
    }

    static func patch(pair: Int, row: Int) -> Int {
        pair * rowsPerPair + pointRowsPerPair + row
    }
}

/// A bounded feature-to-slot cache for one collider pair. Existing features
/// retain their slot even if contacts disappear or reorder. New features use
/// an unused slot first and only replace a feature absent from this frame.
struct SteelContactFeatureSlots {
    private var featureForSlot = SIMD8<Int32>(repeating: 0)
    private var occupied: UInt8 = 0

    /// Returns one stable slot per input feature and a mask of slots whose
    /// previous impulse belongs to a different feature and must be cleared.
    mutating func assign(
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
        enabled: Bool = true
    ) {
        self.bodyA = bodyA
        self.bodyB = bodyB
        self.rA = rA
        self.rB = rB
        self.lockRotation = lockRotation
        self.enabled = enabled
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
public struct SteelConstraintFamilyLimits: Sendable, Equatable {
    public var articulation: Int
    public var freeBody: Int
    public var propagation: Int?
    public var warnConstraintOverflow: Bool

    public init(articulation: Int = 32, freeBody: Int = 512, propagation: Int? = nil,
                warnConstraintOverflow: Bool = true) {
        precondition(articulation > 0 && freeBody > 0 && (propagation ?? 1) > 0)
        self.articulation = articulation
        self.freeBody = freeBody
        self.propagation = propagation
        self.warnConstraintOverflow = warnConstraintOverflow
    }
    public var effectivePropagation: Int { propagation ?? (articulation + freeBody) }
}

public struct SteelCapacity: Sendable, Equatable {
    public let maxRowsPerWorld: Int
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
}

/// A completed/attempted step is unsuitable for training or evaluation.
/// Restore a known-good state and reset history before continuing after a
/// numeric failure; increase construction capacity after an overflow.
public enum SteelStepError: Error, CustomStringConvertible {
    case rowCapacityExceeded([SteelRowCapacityUsage])
    case nonFiniteState

    public var description: String {
        switch self {
        case .rowCapacityExceeded(let usage):
            return "Steel row capacity exceeded: "
                + usage.enumerated()
                .filter { $0.element.overflowed }
                .map { "world \($0.offset): \($0.element.emitted)/\($0.element.demanded) rows" }
                .joined(separator: ", ")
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

/// Solver controls shared by the reference and Metal backends.
/// Integration of positions and velocities after the constraint solve.
public enum SteelIntegrator: String, Sendable, CaseIterable, Hashable {
    /// steel-metal's nonlinear flows where eligible: passive-tree kinetic
    /// drift, centroidal translation of floating trees, torque-free rotation
    /// of free bodies, Metal's adaptive kinetic integration.
    case kineticFlows
    /// Newton's semi-implicit (symplectic) Euler for every articulation.
    case semiImplicitEuler
}

/// Treatment of contact and joint-limit arrivals within a step.
public enum SteelImpactModel: String, Sendable, CaseIterable, Hashable {
    /// Analytic displacement and terminal-velocity targets, with a terminal
    /// pass for worlds that have an arrival.
    case analyticTargets
    /// Newton's single biased pass: `beta*phi/dt` when penetrating,
    /// `contactSpeculativeScale*phi/dt` (limits `phi/dt`) when separated, no
    /// impact targets, no forced terminal pass. Restitution is Newton's rebound
    /// target `-e * u_start` (`steelSteelRebound`), which replaces the bias.
    case steelBias
}

/// Order of Newton's internal constraints, contact constraints and joint velocity limits.
public enum SteelRowSchedule: Int32, Sendable, CaseIterable {
    case interleaved = 0
    case contactThenInternal = 1
    case phased = 2
}

/// Priority used to assign conflicting contact blocks to propagation colors.
public enum SteelPropagationColorOrder: Int32, Sendable, CaseIterable {
    case native = -1
    case contact = 0
    case longestFirst = 1
    case rotating = 2
}

/// Repeatability for identical ordered inputs on the same GPU and software build.
public enum SteelDeterminism: Int32, Sendable {
    case notGuaranteed = 0
    case runToRun = 1
}

public struct SteelOptions: Sendable {
    public var deterministic: SteelDeterminism = .notGuaranteed
    public var constraintFamilies: SteelConstraintFamilyLimits?
    /// Warning policy when the solver uses its normal row reservation.
    public var warnConstraintOverflow = true
    public var propagationColorOrder: SteelPropagationColorOrder = .native
    public var rowSchedule: SteelRowSchedule = .interleaved
    /// Reuse the response of limited motor rows for the end-of-iteration speed clamp.
    public var fuseJointVelocityLimits = false
    public var iterations: Int = 12
    /// Optional velocity relaxation sweeps. Restituting impact worlds require
    /// at least `iterations` terminal-velocity sweeps even when this is zero.
    /// This includes plastic contacts and joint stops: partial-step displacement
    /// differs from terminal velocity.
    public var velocityIterations: Int = 0
    /// Continue solving bounded motor rows during the velocity-only pass.
    public var activeVelocityDrives = false
    /// Accelerate each immediate row sweep with Newton's gradient-restarted Nesterov momentum.
    /// Enable when constructing the solver.
    public var nesterovMomentum = false
    /// Include contacts between two links of one articulation in the propagation sweep.
    public var propagationSameArticulationRows = false
    /// Project the predictor and other row responses through the bilateral Schur complement.
    /// Enable when constructing the solver.
    public var enableBilateralPreelimination = false
    /// Include mimic rows in the Schur complement along with loop closures.
    public var bilateralPreeliminationIncludeMimics = true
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
    public var sleepRequiresPhysicalSupport = false
    /// Keep solving sleeping islands when false, while their published state stays frozen.
    public var sleepSkipConstraints = true
    public var sleepEnabled: Bool = false
    /// Speeds a body must stay below to be considered at rest.
    public var sleepLinearSpeed: Float = 0.004  // m/s
    public var sleepAngularSpeed: Float = 0.04  // rad/s
    /// Consecutive quiet steps before a body sleeps. At 240 Hz this is a
    /// quarter second, long enough that a settling pile is genuinely done.
    public var sleepSteps: Int = 60 {
        didSet { sleepQuietTime = nil }
    }
    /// A physical time threshold. Setting sleepSteps selects a substep-count threshold instead.
    public var sleepQuietTime: Float?
    // Metal controls kinetic integration error internally. Contact substeps
    // still follow the caller's timestep; no joint-speed cap is applied.
    public var beta: Float = 0.1  // Baumgarte ERP
    public var cfm: Float = 1.0e-6
    public var omega: Float = 1.0  // SOR relaxation
    /// Angular body drag for a free articulation's root body [1/s]. Scene
    /// authored angular damping is compiled separately and covers every body.
    public var angularDamping: Float = 0.05
    public var frictionEnabled: Bool = true
    /// Static-anchor positional recovery cap [m/s]. Anchors persist only for
    /// free rigid bodies against static geometry.
    public var staticFrictionMaxRecoveryVelocity: Float = 0.02
    public var restitutionVelocityThreshold: Float = 0.5
    /// Cap on the Baumgarte depenetration speed [m/s]. Late-detected deep
    /// contacts recover at most this fast instead of exploding.
    public var maxDepenetrationVelocity: Float = 1.0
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
    /// Base recovery-speed margin for loop-closure Baumgarte [m/s]. The
    /// actual per-row clamp is base + |J·v̂|: a load-bearing joint may always
    /// close faster than it is currently separating (a flat 1 m/s cap loses
    /// the race against a falling load and the chain visibly severs), while
    /// a calm closure keeps the same tight clamp as contacts (a flat 20 m/s
    /// cap injected explosively during violent contact phases).
    public var closureMaxRecoveryVelocity: Float = 1.0
    /// Speculative contact margin [m]. Rows are built when the gap is below
    /// this PLUS the distance the pair can close this step
    /// (contactSpeculativeScale · dt · (speed_a + speed_b)), so resting
    /// stacks build only the rows they need while fast bodies still get
    /// caught before they tunnel. A flat large margin (the old 5 cm) builds
    /// rows for pairs centimetres apart — pure solver work for nothing.
    public var contactMargin: Float = 0.004
    /// Ignore detected contacts whose surface separation exceeds this distance.
    public var contactGapGate: Float = .infinity
    public var contactSpeculativeScale: Float = 1.5
    /// Substeps between mass-matrix refreshes (Newton's
    /// update_mass_matrix_interval). H(q) changes slowly with pose, and the
    /// Cholesky factor persists, so substeps can reuse the previous factor.
    /// 1 = refresh every substep.
    /// Changing dt always refreshes because implicit drives/drag depend on dt.
    /// After manual CPU pose edits call `invalidateMassMatrix()` or
    /// `resetHistory()`; Metal state uploads invalidate automatically.
    public var massMatrixInterval: Int = 1
    /// A coplanar contact patch with >= 2 points becomes one
    /// 6-row block — total normal F, whole-patch friction pair, two
    /// coupled tipping-moment rows whose center of pressure is projected
    /// onto the contacts' convex support polygon, and a torsion row. The patch
    /// moment being an explicit solver variable removes the
    /// moment-redistribution lag behind tall-stack rocking.
    public var patchWrenchContacts: Bool = true
    /// Relative zero-centered normal-contact regularization. The position pass
    /// adds `γ·raw·λ`, biasing the load distribution in redundant
    /// contact networks; zero recovers hard PGS. The velocity pass stays hard.
    /// The default uses mild regularization for redundant contact networks.
    /// Positive values change the converged load distribution.
    public var contactRegularization: Float = 0.01
    /// Enables per-contact compliance in backends that supply compliant material data.
    public var contactCompliance: Bool = false
    /// Velocity-limit rows activate when the predictor reaches frac·limit.
    /// Active finite-effort drives always emit their authored limit rows:
    /// they accelerate in the constraint solve, after the predictor. Other
    /// contact/closure impulses may cross an inactive limit; use frac 0 for
    /// always-on enforcement. Only authored one-DOF limits are supported.
    public var velocityLimitActivationFraction: Float = 0.9
    /// End-gap slop absorbing float32 residuals on rows that land exactly at
    /// contact (Newton `_STEEL_CONTACT_END_GAP_SLOP`).
    public static let contactEndGapSlop: Float = 1.0e-6

    /// Position/velocity integration. Read at solver construction.
    public var integrator: SteelIntegrator = .kineticFlows
    /// Relative diagonal load of the factored mass matrix:
    /// `H + massMatrixRelativeLoad * diag(H)`. Newton factors `H` itself (0).
    public var massMatrixRelativeLoad: Float = 1.0e-5
    /// How contact and joint-limit rows treat arrivals within the step.
    public var impactModel: SteelImpactModel = .analyticTargets
    /// Joint-limit rows are built only when `q` is within
    /// `jointLimitActivationGap + jointLimitActivationSpeedScale * dt * |v̂|`
    /// of a finite limit (Newton's speed-aware gate: 0.05 and 2). The default
    /// builds every finite limit's row every step.
    public var jointLimitActivationGap: Float = .infinity
    public var jointLimitActivationSpeedScale: Float = 0
    /// Seed contact and closure rows with the previous step's impulses
    /// (Newton `contact_warmstart`, default off there).
    public var contactWarmStart: Bool = true
    /// Newton scales contact history by this factor and the timestep ratio.
    public var contactWarmStartDecay: Float = 1
    /// Number of final position sweeps that include friction. -1 enables every sweep.
    public var contactFrictionPositionIterations: Int = -1
    /// Maximum signed witness separation for friction. Normal rows are retained above this gap.
    public var contactFrictionGapMax: Float = .infinity
    public var contactReductionPolicy: SteelContactReductionPolicy = .allWitnesses
    /// Compatibility switch for compact compound-body support polygons.
    public var contactReduction: Bool {
        get { contactReductionPolicy != .allWitnesses }
        set { contactReductionPolicy = newValue ? .supportPolygon : .allWitnesses }
    }
    /// Width of a body-pair reduction cell in meters.
    public var contactReductionCellSize = Float(SteelContactReductionPolicy.defaultCellSize)
    /// Reduce each heightfield/convex pair across all of its terrain triangles.
    public var reduceHeightfieldContacts = true
    /// Maximum clearance admitted by Newton's witness-velocity prediction, in metres.
    public var speculativeContactGapMax: Float? = nil
    public var contactMatching: SteelContactMatching = .disabled
    public var matchPositionThreshold = SteelContactMatching.defaultPositionThreshold
    public var matchNormalDotThreshold = SteelContactMatching.defaultNormalDotThreshold
    public var matchBodyFrame = false
    public var contactPreparationError: String? {
        contactMatching.configurationError(position: matchPositionThreshold, normalDot: matchNormalDotThreshold,
                                           bodyFrame: matchBodyFrame, reduction: contactReductionPolicy)
            ?? contactReductionPolicy.cellSizeError(contactReductionCellSize)
    }
    /// Contact friction law. `.newtonFixedNormal` is Newton's
    /// `friction_mode="fixed_normal"`; see `SteelFrictionModel`.
    public var frictionModel: SteelFrictionModel = .steelMetal
    /// Last-substep force outputs to retain. Select before constructing a solver.
    public var observables: SteelObservables = []
    /// Newton `friction_anchor_beta` under `.newtonFixedNormal`: position gain
    /// of the persistent friction anchors (friction rows add
    /// `frictionAnchorBeta * displacement / dt`); `0` selects point friction.
    /// The default is 0.2 for fixed-normal friction and 0 for a coupled cone.
    public var frictionAnchorBeta: Float {
        get { authoredFrictionAnchorBeta ?? (frictionModel.coupledMode == 0 && !contactCompliance ? 0.2 : 0) }
        set { authoredFrictionAnchorBeta = newValue }
    }
    private var authoredFrictionAnchorBeta: Float?
    /// Newton `friction_combine` / `restitution_combine` for the built-in
    /// collision (external contact streams arrive combined).
    public var frictionCombine: SteelMaterialCombine = .average
    public var restitutionCombine: SteelMaterialCombine = .average
    /// Newton `free_rigid_torsional_friction` / `free_rigid_rolling_friction`
    /// [m]: replace every shape's coefficient on free-body contacts; nil keeps
    /// the shape data.
    /// Newton `contact_shared_anchor`: every contact row acts at the midpoint
    /// of the two witness points (patch friction rows keep their anchors).
    public var contactSharedAnchor = false
    /// Newton `contact_friction_shared_anchor`: point friction rows act at the
    /// witness midpoint.
    public var contactFrictionSharedAnchor = false
    public var freeRigidTorsionalFriction: Float? = nil
    public var freeRigidRollingFriction: Float? = nil

    /// Newton `SolverSteel` with its constructor defaults: semi-implicit Euler,
    /// no diagonal load, Steel's contact and limit bias without analytic impact
    /// targets or a forced terminal pass, the speed-aware limit gate, and
    /// Steel's default gains (`baumgarte=0.2`, `contact_regularization=0`,
    /// `contact_speculative_scale=1`, `velocity_limit_activation_fraction=0`)
    /// with Steel's `fixed_normal` friction and persistent friction patches
    /// (`friction_anchor_beta=0.2`) and `contact_warmstart=False` (see
    /// Documentation/Modes.md and Documentation/Friction.md).
    public static var newtonSteel: SteelOptions {
        var options = SteelOptions()
        options.integrator = .semiImplicitEuler
        options.massMatrixRelativeLoad = 0
        options.impactModel = .steelBias
        options.sleepRequiresPhysicalSupport = true
        options.sleepLinearSpeed = 0.05
        options.sleepAngularSpeed = 0.15
        options.sleepQuietTime = 0.5
        options.jointLimitActivationGap = 0.05
        options.jointLimitActivationSpeedScale = 2
        options.beta = 0.2
        options.contactRegularization = 0
        options.fuseJointVelocityLimits = true
        options.contactSpeculativeScale = 1
        options.velocityLimitActivationFraction = 0
        options.patchWrenchContacts = false
        options.maxDepenetrationVelocity = 1.0e6
        options.propagationColorOrder = .contact
        options.contactWarmStart = false
        options.frictionModel = .newtonFixedNormal
        return options
    }

    /// Single source of truth for every iterative solve loop.
    public var iterationBudget: SteelIterationBudget {
        SteelIterationBudget(
            positionIterations: iterations,
            velocityIterations: velocityIterations,
            closureIterationsPerIteration: closureExtraIterations)
    }

    public init() {}
}

/// Flattened multi-world model. Worlds are independent islands (batched RL
/// environments); every world instances the same articulation list in v1
/// batched construction, but heterogeneous hand-built models are supported
/// as long as per-world DOF windows are contiguous.
public struct SteelModel: Sendable {
    /// Set by a solver constructed with `SteelIntegrator.semiImplicitEuler`:
    /// no articulation is eligible for a nonlinear kinetic flow.
    public internal(set) var kineticFlowsDisabled = false
    /// Newton replaces each prescribed DOF's authored armature during the solve.
    static let prescribedArmature: Float = 1e10
    /// Original rotor and dry/load friction for a prescribed DOF, restored on release.
    var prescribedDOFProperties: [Int: F3] = [:]
    var initiallyElidedBodies: Set<Int> = []


    func jointIsPrescribed(_ joint: Int) -> Bool { bodyMotionParameters[Int(jointChild[joint])].w != 0 }

    /// Newton interprets nonpositive and infinite drive effort as unbounded. A finite
    /// sentinel keeps the serial drive-row route distinct from the augmented route.
    static func driveEffortBound(_ value: Float, augmented: Bool) -> Float {
        value > 0 && value.isFinite ? value : (augmented ? .infinity : Float.greatestFiniteMagnitude)
    }

    /// Effective solve parameters; the authored model keeps its original armatures.
    func integrated(by integrator: SteelIntegrator) -> SteelModel {
        let hasBodySpeed = bodySpeedLimits.contains { $0.x > 0 || $0.y > 0 }
        let hasPrescribed = bodyMotionParameters.contains { $0.w != 0 }
        guard integrator == .semiImplicitEuler || hasBodySpeed || hasPrescribed else { return self }
        var copy = self
        if integrator == .semiImplicitEuler {
            copy.kineticFlowsDisabled = true
            for j in jointType.indices where jointType[j] == SteelJointType.d6.rawValue { copy.refreshD6Axes(j) }
            for d in effortLimit.indices where effortLimit[d] <= 0 {
                copy.effortLimit[d] = Self.driveEffortBound(effortLimit[d], augmented: clampsExplicitDriveEffort[d])
            }
        }
        if hasPrescribed {
            let candidates = kinematicArticulations
            let retainedWorlds = Set(candidates.indices.compactMap {
                !candidates[$0] && articulationDofCount[$0] > 0 ? articulationWorld[$0] : nil
            })
            for a in candidates.indices where candidates[a] && retainedWorlds.contains(articulationWorld[a]) {
                copy.initiallyElidedBodies.insert(Int(jointChild[Int(articulationJointStart[a])]))
            }
            for j in 0..<jointCount where jointIsPrescribed(j) {
                for d in Int(jointQdStart[j])..<Int(jointQdStart[j + 1]) {
                    if copy.prescribedDOFProperties[d] == nil {
                        copy.prescribedDOFProperties[d] = F3(armature[d], jointFriction[d], jointFrictionLoadCoefficient[d])
                    }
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
    /// D6 axis (zero for other joint kinds).
    public var jointDofAxis: [F3]
    // Only Newton D6 joints with two angular axes need a converted angular basis. Keep
    // authored axes separately so editing one axis never overwrites its partner's input.
    var solveDofAxes: [F3] = []

    func solveAxis(_ d: Int) -> F3 { solveDofAxes.isEmpty ? jointDofAxis[d] : solveDofAxes[d] }

    mutating func refreshD6Axes(_ joint: Int) {
        guard kineticFlowsDisabled, jointType[joint] == SteelJointType.d6.rawValue else { return }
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
    /// Principal axes relative to the compiled body frame, allocated only for a live rotated tensor.
    var bodyInertiaAxes: [Quat] = []

    func inertiaRotation(body: Int, frame: Quat) -> Quat {
        bodyInertiaAxes.isEmpty ? frame : frame * bodyInertiaAxes[body]
    }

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

    /// Scene collider index -> replica-local Steel body index. Static
    /// colliders map to -1; disabled/invalid colliders map to Int32.min.
    /// Hand-built models leave this empty and use the built-in narrow phase.
    public var contactBodyOfShape: [Int32] = []
    /// Collision leaf to authored shape for contact observation. Empty when one shape is one collider.
    public var contactShapeSources: [Int] = []
    /// Optional external support in stream order, shared by every world or supplied world-major.
    public var contactPatchLeaves: [SteelContactPatchLeaf] = []
    /// Envelope contributions from collision-disabled shapes, in world-major body order.
    package var nonCollidingPatchRadii: [Float] = []
    public var contactTerrainGrids: [SteelTerrainContactGrid?] = []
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

    func shapeContactGap(_ body: Int) -> Float? {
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

    var hasContactTorsion: Bool {
        groundTorsionRadius != 0 || bodyTorsionRadius.contains { $0 != 0 }
            || staticTorsionRadius.contains { $0 != 0 } || contactShapeTorsionRadius.contains { $0 != 0 }
    }

    var hasContactAdhesion: Bool {
        groundAdhesion > 0 || bodyAdhesion.contains { $0 > 0 } || staticAdhesion.contains { $0 > 0 }
            || contactShapeAdhesion.contains { $0.x > 0 }
    }

    /// Shapes on the same body with identical material can contribute to the same manifold.
    public var contactReductionGroups: [UInt32] = [] {
        didSet { contactReductionMaterials = [] }
    }
    var contactReductionMaterials: [SteelContactReductionMaterial] = []
    public internal(set) var kinematicRotations: [SteelKinematicRotation] = []
    /// Replica-local collider mapping, absent in models without prescribed motion.
    public internal(set) var kinematicRotationOfShape: [Int32] = []
    /// Inverse maps used only by the compatibility primitive generator.
    /// Production contact generators identify colliders directly.
    public var contactShapeOfBody: [Int32] = []
    public var contactShapeOfStatic: [Int32] = []
    public var groundContactShape: Int32 = -1

    public var gravity: F3 { didSet { worldGravities = []; articulationGravities = [] } }
    public private(set) var worldGravities: [F3] = []
    // A selected model may include a Newton global tree with a field distinct from its local world.
    package var articulationGravities: [F3] = []

    var initialArticulationGravities: [F3] {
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
    /// Key = lo << 32 | hi (lo < hi local body indices).
    public var collisionExcluded: Set<UInt64> = []
    /// Same, body vs static shape: localBody << 32 | staticIndex.
    public var collisionExcludedStatic: Set<UInt64> = []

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

    /// Initial generalized coordinates (assembled from joint anchors so a
    /// freshly-reset state reproduces the authored pose).
    public var initialQ: [Float]
    public var initialQd: [Float]
    public var initialTargetPos: [Float]
    public var initialTargetVel: [Float]

    /// Build `worlds` replicas of the given articulations.
    /// Bilateral projection can group several world-rooted trees into one articulation.
    /// When grouped, only the first tree may have a free root and kinetic flows are disabled.
    public init(
        articulations: [SteelArticulation], worlds: Int,
        gravity: F3 = F3(0, 0, -9.81),
        closures: [SteelLoopClosure] = [],
        allowWorldRootForest: Bool = false
    ) {
        precondition(worlds > 0)
        worldCount = worlds
        self.gravity = gravity
        if allowWorldRootForest { kineticFlowsDisabled = true }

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
        var maxWorldDofsAcc = 0

        for world in 0..<worlds {
            let worldDofBase = qd
            for art in articulations {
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

                    jointD6LinearDofCount.append(Int32(joint.d6LinearDofCount))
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
                        passiveStiffness.append(joint.passiveStiffness)
                        passiveDamping.append(joint.passiveDamping)
                        springReference.append(joint.springReference)
                        jointFrictionLoadCoefficient.append(joint.frictionLoadCoefficient)
                        jointFriction.append(joint.type == .free ? 0 : joint.friction)
                        initialTargetPos.append(joint.targetPosition)
                        initialTargetVel.append(joint.targetVelocity)
                        effortLimit.append(joint.effortLimit)
                        clampsExplicitDriveEffort.append(joint.clampsExplicitDriveEffort)
                        let constrained = nqd == 1 || joint.type == .d6 || (joint.type == .distance && k == 0)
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
                    case .distance: initialQ.append(contentsOf: [0, 0, 0, 0, 0, 0, 1])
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
        }

        // Closures replicate with the per-world body offset.
        let bodiesPerWorld = bodies / worlds
        for world in 0..<worlds {
            let base = Int32(world * bodiesPerWorld)
            for c in closures {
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
            }
            closureWorldStart.append(Int32(closureBodyA.count))
        }

        articulationCount = arts
        bodyCount = bodies
        jointCount = joints
        coordCount = q
        dofCount = qd
        maxWorldDofs = maxWorldDofsAcc
        // Fix articulationDofStart semantics: entry i must be the FIRST dof of
        // articulation i (we appended ends above with a leading 0, so the
        // prefix array is already correct: starts[i] = ends[i-1]).
    }
}

extension SteelOptions {
    /// One deterministic policy shared by CPU and Metal, including live UI
    /// values. A non-finite or negative strength disables the term.
    var sanitizedContactRegularization: Float {
        contactRegularization.isFinite ? max(contactRegularization, 0) : 0
    }
}

extension SteelModel {
    var kinematicArticulations: [Bool] {
        (0..<articulationCount).map { a in
            let j = Int(articulationJointStart[a])
            return articulationJointStart[a + 1] == j + 1 && jointType[j] == SteelJointType.free.rawValue && jointIsPrescribed(j)
        }
    }

    /// True when an impulse on the body can change at least one generalized
    /// velocity. A fixed link still responds through a movable ancestor;
    /// a fully world-fixed chain does not.
    var bodyHasResponseDof: [Bool] {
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
func steelContactCanRespond(
    _ bodyA: Int, _ bodyB: Int,
    _ bodyHasResponseDof: [Bool]
) -> Bool {
    (bodyA >= 0 && bodyHasResponseDof[bodyA])
        || (bodyB >= 0 && bodyHasResponseDof[bodyB])
}

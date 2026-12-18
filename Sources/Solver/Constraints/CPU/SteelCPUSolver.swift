// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene
import Dispatch

@inline(__always)
func steelDragIntegrationTime(rate: Float, dt: Float) -> Float {
    let x = rate * dt
    return x < 0.01 ? dt * (0.5 + x * (1 / 12 - x * x / 720)) : (x / -expm1(-x) - 1) / rate
}

/// Mutable per-step simulation state in generalized coordinates.
public struct SteelState {
    /// Actual accumulated time; retained across backend switches and reset with state.
    public var time: Double = 0
    public var q: [Float]
    public var qd: [Float]
    /// Per-DOF drive targets (position/velocity), joint-space applied torque.
    public var targetPos: [Float]
    public var targetVel: [Float]
    public var appliedTau: [Float]
    /// Six floats per body in model order: world force xyz [N], then world torque xyz [N m]
    /// about the body's centre of mass. An empty array clears every wrench.
    public var bodyWrenches: [Float] = []

    /// A state in any joint layout, at rest with no applied forces.
    public init(q: [Float], qd: [Float], targetPos: [Float], targetVel: [Float]) {
        self.q = q
        self.qd = qd
        self.targetPos = targetPos
        self.targetVel = targetVel
        appliedTau = Array(repeating: 0, count: qd.count)
    }

    public init(model: SteelModel) {
        q = model.initialQ
        qd = model.initialQd
        targetPos = model.initialTargetPos
        targetVel = model.initialTargetVel
        appliedTau = Array(repeating: 0, count: model.dofCount)
    }

    @inline(__always)
    func hasExpectedLayout(for model: SteelModel) -> Bool {
        q.count == model.coordCount
            && qd.count == model.dofCount
            && targetPos.count == model.dofCount
            && targetVel.count == model.dofCount
            && appliedTau.count == model.dofCount
            && (bodyWrenches.isEmpty || bodyWrenches.count == model.bodyCount * 6)
    }

    @inline(__always)
    func preconditionLayout(for model: SteelModel) {
        precondition(
            hasExpectedLayout(for: model),
            "Steel state layout does not match its model")
    }
}

@inline(__always)
func steelPreconditionTimeStep(_ dt: Float) {
    precondition(
        dt.isFinite && dt > 0,
        "Steel timestep must be finite and positive")
}

/// CPU reference implementation of the Steel pipeline (matrix-free,
/// immediate articulated response, implicit-PD drives). This is the oracle
/// the Metal backend is validated against; clarity beats speed here, but the
/// data flow deliberately mirrors the GPU kernel decomposition
/// so the two implementations stay
/// reviewable side by side.
public final class SteelCPUSolver {
    static let contactHardTarget: UInt8 = 1 << 0
    static let contactInvalidHistory: UInt8 = 1 << 1
    static let contactImpact: UInt8 = 1 << 2
    static let contactStartedSliding: UInt8 = 1 << 3
    static let contactRetainedStiction: UInt8 = 1 << 4
    /// A Steel rebound target replaced the bias (SteelImpactModel.steelBias).
    static let contactRebound: UInt8 = 1 << 5

    public internal(set) var model: SteelModel
    let contactTreeLayoutSupported: Bool
    private let supportsNesterovMomentum: Bool
    public let capacity: SteelCapacity
    public let contactStorage: SteelContactStorage
    public var options: SteelOptions {
        didSet {
            if options.angularDamping != oldValue.angularDamping { invalidateMassMatrix() }
            if options.closureWarmStart != oldValue.closureWarmStart {
                // The legacy tail contains raw row impulses, not canonical loads.
                let base = contactPairWarmCapacity * SteelWarmLayout.rowsPerPair
                for i in base..<warmLambda.count { warmLambda[i] = 0 }
            }
        }
    }
    /// Runtime gravity is backend state, not immutable compiled topology.
    public var gravity: F3 {
        get { gravityState.uniform }
        set { setRuntimeUniformGravity(newValue) }
    }
    var gravityState: SteelGravityState
    var articulationGravities: [F3] = []

    public func setWorldGravity(_ vectors: [F3]) throws {
        try setRuntimeWorldGravity(vectors)
    }
    public internal(set) var lastStageTimings = SteelStageTimings()
    var timingStepStart: UInt64 = 0

    // ── Stage workspaces (persist across steps; sized once) ──────────────
    // Body-space (articulation-origin-centered, world-aligned)
    var bodyQ: [Transform]  // world body frames
    var bodyComWorld: [F3]  // world COM positions
    var articulationOrigin: [F3]  // root COM at step start
    var jointS: [SpatialVector]  // motion subspace per DOF
    var bodyIs: [CompositeInertia]  // physical inertia at each body COM
    var bodyIc: [CompositeInertia]  // subtree inertia at its composite COM
    var bodyV: [SpatialVector]  // spatial velocity
    var bodyA: [SpatialVector]  // physical COM/ angular bias acceleration
    var bodyBias: [SpatialVector]  // world-aligned bias wrench at each COM
    var bodyFt: [SpatialVector]  // accumulated wrench at each parent COM
    var frictionLoadArticulations: [Int]
    var frictionAcceleration: [SpatialVector]
    var jointFrictionLoad: [Float]

    // Generalized
    var tau: [Float]
    var speedLimitedArticulations: [Int]
    var qdWork: [Float]  // incoming qd feeding dynamics
    var vHat: [Float]  // predictor
    var vOut: [Float]  // solved velocity
    var vSnap: [Float]  // position-pass velocity (split solve)

    // Drive rows (implicit PD)
    var driveK: [Float]  // implicit motor + passive material augmentation

    // Per-articulation dense factorization
    var H: [[Float]]  // [art][d*n + c]
    var L: [[Float]]
    var factorScale: [Float]  // reused diagonal equilibration scratch

    // Cable / rod material state (Newton `rod.py`).
    /// Per-joint 6x6 symmetric material mass block (row-major 36 floats; top-left 3x3 for inextensible).
    /// Non-empty only when the model has tree cable joints.
    var cableMaterialBlocks: [Float] = []
    let articulationIsSpatialCable: [Bool]
    let articulationIsInextensibleCable: [Bool]
    /// Dahl hysteresis history per tree joint and per closure.
    var dahlJointStrain: [F3] = []
    var dahlJointStress: [F3] = []
    var dahlJointInitialized: [Bool] = []
    var dahlClosureStrain: [F3] = []
    var dahlClosureStress: [F3] = []
    var dahlClosureInitialized: [Bool] = []
    /// Carried world-COM body twists for inextensible 3-DOF cable articulations.
    var carriedBodyTwist: [SpatialVector] = []
    var carriedValid: [Bool] = []
    var carriedExpectedQ: [Float] = []
    var carriedExpectedQd: [Float] = []

    // ── Constraint rows (per world) ─────────────────────────────────────
    // Two-block sparse representation: a row touches at most two
    // articulation DOF slices (contact between two trees). Storage per row is
    // twice the model's widest articulation for J and Y, so its cost is O(block
    // widths) — independent of the world's total DOF count. This is what
    // makes single-world pile scenes (hundreds of free bodies) tractable
    // and is shared verbatim with the Metal layout.
    final class Rows {
        var count = 0
        var contactEnd = 0  // rows [closureEnd, contactEnd) are contacts
        var limitEnd = 0  // rows [0, limitEnd) are joint limits
        var closureEnd = 0  // rows [limitEnd, closureEnd) are closures
        // velocity-limit rows occupy [contactEnd, count)

        // Manually allocated buffers, not Swift arrays. The GS sweep touches
        // these tens of millions of times per second; Swift arrays add a
        // bounds check and (through a class property) ARC traffic to every
        // single access. Subscript syntax is identical, so call sites read
        // the same. FLAT layout: row i occupies [i*stride, (i+1)*stride).
        let blockStart: UnsafeMutablePointer<SIMD2<Int32>>
        let blockWidth: UnsafeMutablePointer<SIMD2<Int32>>
        let J: UnsafeMutablePointer<Float>
        let Y: UnsafeMutablePointer<Float>
        let diag: UnsafeMutablePointer<Float>
        let rhs: UnsafeMutablePointer<Float>
        let rhsUnbiased: UnsafeMutablePointer<Float>
        let lambda: UnsafeMutablePointer<Float>
        let type: UnsafeMutablePointer<RowType>
        /// Friction/patch-moment rows store their normal-row index.
        let parent: UnsafeMutablePointer<Int>
        let mu: UnsafeMutablePointer<Float>
        let phi: UnsafeMutablePointer<Float>
        let restitution: UnsafeMutablePointer<Float>
        let depenetration: UnsafeMutablePointer<Float>
        let targetVelocity: UnsafeMutablePointer<Float>
        /// Bit mask computed with the position RHS. Active surface rows may
        /// use zero-centered regularization; speculative and restitution rows
        /// must remain hard because their target velocity is physical.
        let contactFlags: UnsafeMutablePointer<UInt8>
        /// Convex support polygon for a patch, stored on its normal row.
        /// At most eight contact points survive the shared manifold seam.
        let patchSupportCount: UnsafeMutablePointer<Int32>
        let patchSupport: UnsafeMutablePointer<SIMD2<Float>>
        /// Body behind each response block (-1 none, -3 two bodies merged
        /// into one block). Read by the propagation response only.
        let slotBody: UnsafeMutablePointer<SIMD2<Int32>>
        /// Propagation response: split response and diagonal of each
        /// propagation row (equal to Y/diag when no joint is shared).
        let Ysplit: UnsafeMutablePointer<Float>
        let diagSplit: UnsafeMutablePointer<Float>
        let isPropagation: UnsafeMutablePointer<Bool>
        /// Friction rows of a Newton friction patch: their region's first row
        /// and a mask of its normal rows, whose impulses form the Coulomb
        /// disk's load (Newton `patch_normal_load`). A zero mask for every
        /// other row (the disk uses the parent normal alone).
        let frictionLoad: UnsafeMutablePointer<SIMD2<Int32>>
        let stride: Int
        private let maxRows: Int

        init(maxRows: Int, stride: Int) {
            self.stride = stride
            self.maxRows = maxRows
            func floats(_ n: Int) -> UnsafeMutablePointer<Float> {
                let p = UnsafeMutablePointer<Float>.allocate(capacity: max(n, 1))
                p.initialize(repeating: 0, count: max(n, 1))
                return p
            }
            blockStart = .allocate(capacity: maxRows)
            blockStart.initialize(repeating: SIMD2(-1, -1), count: maxRows)
            blockWidth = .allocate(capacity: maxRows)
            blockWidth.initialize(repeating: SIMD2(0, 0), count: maxRows)
            J = floats(maxRows * stride)
            Y = floats(maxRows * stride)
            diag = floats(maxRows)
            rhs = floats(maxRows)
            rhsUnbiased = floats(maxRows)
            lambda = floats(maxRows)
            mu = floats(maxRows)
            phi = floats(maxRows)
            restitution = floats(maxRows)
            depenetration = floats(maxRows)
            targetVelocity = floats(maxRows)
            contactFlags = .allocate(capacity: maxRows)
            contactFlags.initialize(repeating: 0, count: maxRows)
            patchSupportCount = .allocate(capacity: maxRows)
            patchSupportCount.initialize(repeating: 0, count: maxRows)
            patchSupport = .allocate(capacity: maxRows * 8)
            patchSupport.initialize(repeating: .zero, count: maxRows * 8)
            slotBody = .allocate(capacity: maxRows)
            slotBody.initialize(repeating: SIMD2(-1, -1), count: maxRows)
            Ysplit = floats(maxRows * stride)
            diagSplit = floats(maxRows)
            isPropagation = .allocate(capacity: maxRows)
            isPropagation.initialize(repeating: false, count: maxRows)
            frictionLoad = .allocate(capacity: maxRows)
            frictionLoad.initialize(repeating: .zero, count: maxRows)
            type = .allocate(capacity: maxRows)
            type.initialize(repeating: .contact, count: maxRows)
            parent = .allocate(capacity: maxRows)
            parent.initialize(repeating: -1, count: maxRows)
        }

        deinit {
            blockStart.deallocate()
            blockWidth.deallocate()
            J.deallocate()
            Y.deallocate()
            diag.deallocate()
            rhs.deallocate()
            rhsUnbiased.deallocate()
            lambda.deallocate()
            mu.deallocate()
            phi.deallocate()
            restitution.deallocate()
            depenetration.deallocate()
            targetVelocity.deallocate()
            contactFlags.deallocate()
            patchSupportCount.deallocate()
            patchSupport.deallocate()
            slotBody.deallocate()
            Ysplit.deallocate()
            diagSplit.deallocate()
            isPropagation.deallocate()
            frictionLoad.deallocate()
            type.deallocate()
            parent.deallocate()
        }

        func clear() {
            count = 0
            contactEnd = 0
            limitEnd = 0
            closureEnd = 0
        }
    }

    /// Allocate rows at the actual widest articulation to keep narrow scenes compact.
    let blockDofs: Int
    /// Floats per constraint row in the flat J/Y arrays (two blocks).
    let rowStride: Int

    enum RowType: Int32 {
        case contact = 0
        case friction = 2
        case jointLimit = 3
        case velocityLimit = 4
        /// Loop-closure row: no impulse projection, both signs allowed.
        case bilateral = 5
        /// Scalar patch moment: rectangular tipping or torsion. This keeps
        /// the common support path identical to the original hot loop.
        case patchMoment = 6
        /// Coupled tipping pair for a non-rectangular support polygon.
        case patchTipping = 7
        /// Implicit PD impulse with an authored finite effort bound.
        case drive = 8
        /// Physical relative-angular inertia within a closure block, not a spring.
        case rotor = 9
        /// Dry joint friction of one DOF (Newton `PGS_CONSTRAINT_TYPE_JOINT_FRICTION`):
        /// zero-velocity target, impulse bounded by `friction * dt`.
        case jointFriction = 10
        /// Newton's free-rigid rolling pair (`PGS_CONSTRAINT_TYPE_CONTACT_ROLLING`):
        /// relative angular velocity about the contact tangents, on the disk of
        /// `mu_rolling * load`.
        case rolling = 11
        /// Newton's free-rigid spin row (`PGS_CONSTRAINT_TYPE_CONTACT_SPIN`): about
        /// the normal, boxed by `mu_torsional * load`.
        case spin = 12
        /// An authored equality between two scalar joint coordinates.
        case mimic = 13
    }

    var stepCounter = 0
    var pendingMassWorlds = Set<Int>()
    var massFactorTimeStep: Float? {
        didSet {
            if !pendingMassWorlds.isEmpty { pendingMassWorlds.removeAll(keepingCapacity: true) }
        }
    }

    func invalidateMassMatrix(worlds: Set<Int>) {
        guard massFactorTimeStep != nil, !worlds.isEmpty else { return }
        pendingMassWorlds.formUnion(worlds)
        if pendingMassWorlds.count == model.worldCount { invalidateMassMatrix() }
    }

    /// Invalidate cached mass factors after an externally authored pose edit.
    /// Ordinary integration retains the explicit `massMatrixInterval` policy.
    /// Timestep changes and `resetHistory()` invalidate automatically.
    public func invalidateMassMatrix() {
        massFactorTimeStep = nil
    }
    /// Per-body point-speed bound feeding the speculative contact margin.
    var bodySpeedBound: [Float] = []
    let bodyRadius: [Float]
    let externalPatchRadii: [Float]
    var bodyHasResponseDof: [Bool]
    var kinematicArticulations: [Bool]
    var prescribedDofs: [Int]

    var rows: [Rows]
    var positionLambdaSnapshot: [[Float]]
    public internal(set) var rowCapacityUsage: [SteelRowCapacityUsage]
    var familyRequested: [SIMD3<Int>] = [], familyRetained: [SIMD3<Int>] = []
    public internal(set) var constraintOverflow: [Bool] = []
    /// Global DOF → owning articulation (block responses need it).
    let articulationOfDof: [Int]
    /// Deterministic collision pair list (ground pairs then body-body pairs
    /// in (a < b) order — identical to the Metal pair enumeration) and the
    /// per-(pair, slot, rowInContact) warm-start impulse store.
    let pairBodyA: [Int32]
    let pairBodyB: [Int32]
    /// Built-in box manifold features use the same bounded slot assignment
    /// as external contacts; geometry is never discarded to preserve a slot.
    var nativeFeatureSlots: [SteelContactFeatureSlots]
    var closureFactors: [Float]
    var closureDirectPlan: SteelClosureDirectModelPlan?
    var previousWarmDt: Float?
    var warmContactNormals: [F3]
    var warmLambda: [Float]
    var rowIdentity: [[Int]] = []
    /// Persistent topology state for finite-strength closures. Breakage is
    /// committed after the position solve and takes effect next substep.
    var closureBroken: [Bool]
    /// Inverse row norm (`1 / |J_r|`) for each closure row when eigenbasis normalization
    /// is active (1.0 otherwise, 0.0 for zeroed redundant rows), used to convert normalized
    /// multipliers back to physical forces/torques before fracture evaluation.
    var closureRowScale: [Float]
    // Scratch only. Carried forces use the existing world-local warm slots.
    var closureBasis: [F3] = []
    public var brokenClosureCount: Int {
        closureBroken.lazy.filter { $0 }.count
    }

    struct PatchFrictionAnchor {
        var localA = F3.zero
        var localB = F3.zero
        var normal = F3.zero
        var tangent0 = F3.zero
        var lastSeenStep = Int.min
        var slipped = false
        var featureMask: UInt8 = 0
        var hasPositionAnchor = false
        var pointManifold = false
        var pointStickingMask: UInt8 = 0
        var pointLoadedMask: UInt8 = 0
        var relativeRotation = Quat(real: 1, imag: .zero)
    }
    var patchFrictionAnchors: [PatchFrictionAnchor]
    /// Newton friction patches: the carried anchors of every collider pair.
    var frictionPatchHistory: [SteelFrictionPair: SteelFrictionPatchHistory] = [:]

    struct ExternalPairKey: Hashable {
        let world: Int32
        let shapeA: Int32
        let shapeB: Int32
        var page = 0
    }
    /// External pairs are assigned a persistent warm-start block on
    /// first sight. The dictionary changes only when contact topology does.
    var externalPairIdentity: [ExternalPairKey: Int] = [:]
    /// Reverse ownership makes cold-slot recycling O(1). Scanning the pair
    /// dictionary for every newly observed pair made a dense first frame
    /// quadratic even though contact generation and solving were linear.
    var externalPairKeyByIdentity: [ExternalPairKey?]
    var externalPairIdentityLimit = 0
    var externalFeatureSlots: [SteelContactFeatureSlots]
    let contactPairWarmCapacity: Int

    /// How contacts of articulated bodies are solved (Newton
    /// `articulated_contact_response`). Both responses sweep the rows in order.
    public let articulatedContactResponse: SteelArticulatedContactResponse
    /// Per-body private velocity copies of the propagation sweep.
    var propagationVelocity: [Float] = []
    var propagationBodies: [[Int]] = []
    let propagationDofJoint: [Int32]
    let propagationDofParent: [Int32]

    /// Patch-wrench rows are a steel-metal extension of the immediate
    /// response; propagation rows are Newton's point rows.
    var usesPatchWrenches: Bool {
        options.patchWrenchContacts && articulatedContactResponse == .immediate
            && options.frictionModel == .steelMetal
    }

    private let hasContactAdhesion: Bool
    private let hasContactTorsion: Bool

    private static func contactUnsupportedReason(_ options: SteelOptions, adhesive: Bool) -> String? {
        if options.frictionModel.coupledMode != 0 { return "coupled contact friction requires a Metal solver" }
        if adhesive { return "contact adhesion requires a Metal solver" }
        return nil
    }

    func constraintScheduleUnsupportedReason() -> String? {
        if hasContactTorsion { return "articulated contact torsion requires a Metal solver" }
        if let reason = Self.contactUnsupportedReason(options, adhesive: hasContactAdhesion) { return reason }
        if let reason = model.serialOptionsUnsupportedReason(options, response: articulatedContactResponse) {
            return reason
        }
        if options.nesterovMomentum && !supportsNesterovMomentum {
            return "nesterov_momentum must be enabled at solver construction"
        }
        return nil
    }

    /// Throws `SteelConfigurationError.unsupported` for a model the
    /// configuration cannot run.
    public convenience init(
        model: SteelModel, options: SteelOptions = SteelOptions(),
        configuration: SteelSolverConfiguration,
        capacity: SteelCapacity = SteelCapacity(),
        contactStorage: SteelContactStorage = .compatible
    ) throws {
        guard configuration.solveMode == .serial else {
            throw SteelConfigurationError.unsupported("colored scheduling requires a Metal solver")
        }
        if model.hasContactTorsion { throw SteelConfigurationError.unsupported("articulated contact torsion requires a Metal solver") }
        if let reason = Self.contactUnsupportedReason(options, adhesive: model.hasContactAdhesion) {
            throw SteelConfigurationError.unsupported(reason)
        }
        if configuration.articulatedContactResponse == .propagation,
            let reason = model.propagationUnsupportedReason()
        {
            throw SteelConfigurationError.unsupported(reason)
        }
        if let reason = model.mimicUnsupportedReason() ?? model.passiveMaterialUnsupportedReason() {
            throw SteelConfigurationError.unsupported(reason)
        }
        if let reason = model.serialOptionsUnsupportedReason(options, response: configuration.articulatedContactResponse) {
            throw SteelConfigurationError.unsupported(reason)
        }
        self.init(
            model: model, options: options, capacity: capacity,
            contactStorage: contactStorage,
            articulatedContactResponse: configuration.articulatedContactResponse)
    }

    public init(
        model: SteelModel, options: SteelOptions = SteelOptions(),
        capacity: SteelCapacity = SteelCapacity(),
        contactStorage: SteelContactStorage = .compatible,
        articulatedContactResponse: SteelArticulatedContactResponse = .immediate
    ) {
        let capacity = capacity.constraintFamilies == nil && options.constraintFamilies != nil
            ? SteelCapacity(maxRowsPerWorld: capacity.maxRowsPerWorld, maxContactPairsPerWorld: capacity.maxContactPairsPerWorld,
                            constraintFamilies: options.constraintFamilies) : capacity
        var model = model.integrated()
        precondition((try? model.validateContactPatchLeaves()) != nil, "invalid contact patch geometry")
        model.preparePatchLeafDefaults()
        precondition(
            articulatedContactResponse == .immediate
                || model.propagationUnsupportedReason() == nil,
            model.propagationUnsupportedReason() ?? "")
        if let reason = model.mimicUnsupportedReason() ?? model.passiveMaterialUnsupportedReason() {
            preconditionFailure(reason)
        }
        precondition(
            model.serialOptionsUnsupportedReason(options, response: articulatedContactResponse) == nil,
            model.serialOptionsUnsupportedReason(options, response: articulatedContactResponse) ?? "")
        self.articulatedContactResponse = articulatedContactResponse
        supportsNesterovMomentum = options.nesterovMomentum
        propagationDofJoint = articulatedContactResponse == .propagation ? model.dofJoint : []
        propagationDofParent = articulatedContactResponse == .propagation ? model.dofParentLocal : []
        self.model = model
        hasContactAdhesion = model.hasContactAdhesion
        hasContactTorsion = model.hasContactTorsion
        contactTreeLayoutSupported = steelSupportsContactTreeLayout(model)
            && !options.nesterovMomentum
        self.contactStorage = contactStorage
        self.options = options
        self.capacity = capacity
        if capacity.constraintFamilies != nil {
            familyRequested = .init(repeating: .zero, count: model.worldCount)
            familyRetained = familyRequested
        }
        constraintOverflow = .init(repeating: false, count: model.worldCount + 1)
        gravityState = SteelGravityState(
            uniform: model.gravity,
            usesAuthored: !model.initialArticulationGravities.isEmpty)
        articulationGravities = model.initialArticulationGravities
        bodyQ = Array(repeating: .identity, count: model.bodyCount)
        bodyComWorld = Array(repeating: .zero, count: model.bodyCount)
        articulationOrigin = Array(repeating: .zero, count: model.articulationCount)
        jointS = Array(repeating: .zero, count: model.dofCount)
        bodyIs = Array(repeating: .zero, count: model.bodyCount)
        bodyIc = Array(repeating: .zero, count: model.bodyCount)
        bodyV = Array(repeating: .zero, count: model.bodyCount)
        bodyA = Array(repeating: .zero, count: model.bodyCount)
        bodyBias = Array(repeating: .zero, count: model.bodyCount)
        bodyFt = Array(repeating: .zero, count: model.bodyCount)
        speedLimitedArticulations = model.speedLimitedArticulations
        frictionLoadArticulations = model.frictionLoadArticulations
        let reserveLoads = !frictionLoadArticulations.isEmpty
        frictionAcceleration = reserveLoads ? bodyFt : []
        jointFrictionLoad = reserveLoads ? Array(repeating: 0, count: model.jointCount) : []
        tau = Array(repeating: 0, count: model.dofCount)
        qdWork = tau
        vHat = tau
        vOut = tau
        vSnap = tau
        driveK = tau
        H = (0..<model.articulationCount).map { art in
            let n = Int(model.articulationDofCount[art])
            return Array(repeating: 0, count: n * n)
        }
        L = H
        articulationIsSpatialCable = (0..<model.articulationCount).map { model.articulationIsSpatialCable($0) }
        articulationIsInextensibleCable = (0..<model.articulationCount).map { model.articulationIsInextensibleCable($0) }
        if model.hasCableJoints {
            cableMaterialBlocks = Array(repeating: 0, count: model.jointCount * 36)
        }
        if model.hasDahlHysteresis {
            dahlJointStrain = Array(repeating: .zero, count: model.jointCount)
            dahlJointStress = Array(repeating: .zero, count: model.jointCount)
            dahlJointInitialized = Array(repeating: false, count: model.jointCount)
            dahlClosureStrain = Array(repeating: .zero, count: model.closureBodyA.count)
            dahlClosureStress = Array(repeating: .zero, count: model.closureBodyA.count)
            dahlClosureInitialized = Array(repeating: false, count: model.closureBodyA.count)
        }
        if articulationIsInextensibleCable.contains(true) {
            carriedBodyTwist = Array(repeating: .zero, count: model.bodyCount)
            carriedValid = Array(repeating: false, count: model.articulationCount)
            carriedExpectedQ = Array(repeating: 0, count: model.coordCount)
            carriedExpectedQd = Array(repeating: 0, count: model.dofCount)
        }
        let widest = max(6, Int(model.articulationDofCount.max() ?? 6))
        factorScale = Array(repeating: 1, count: widest)
        blockDofs = widest
        rowStride = 2 * blockDofs
        let stride = rowStride
        rows = (0..<model.worldCount).map { _ in
            Rows(maxRows: capacity.maxRowsPerWorld, stride: stride)
        }
        positionLambdaSnapshot = (0..<model.worldCount).map { _ in
            Array(repeating: 0, count: capacity.maxRowsPerWorld)
        }
        rowCapacityUsage = (0..<model.worldCount).map { _ in
            SteelRowCapacityUsage(
                capacity: capacity.maxRowsPerWorld,
                demanded: 0, emitted: 0)
        }
        let shapeRadii = model.bodyShape.map(\.patchRadius)
        bodyRadius = shapeRadii
        let perWorld = model.bodyCount / model.worldCount
        externalPatchRadii = model.contactBodyOfShape.isEmpty ? [] : (0..<model.worldCount).flatMap { world -> [Float] in
            let bounds = model.patchBodies(world: world)
            return (0..<perWorld).map { local in
                let body = world * perWorld + local
                let active = bounds[Int32(local)]?.radius ?? 0
                return model.patchRadius(body: body, active: active > 0 ? active : shapeRadii[body])
            }
        }
        bodyHasResponseDof = model.bodyHasResponseDof
        kinematicArticulations = model.kinematicArticulations
        prescribedDofs = (0..<model.jointCount).filter(model.jointIsPrescribed).flatMap {
            Int(model.jointQdStart[$0])..<Int(model.jointQdStart[$0 + 1])
        }
        bodySpeedBound = Array(repeating: 0, count: model.bodyCount)
        var dofArt = [Int](repeating: 0, count: model.dofCount)
        for a in 0..<model.articulationCount {
            let s0 = Int(model.articulationDofStart[a])
            let s1 = s0 + Int(model.articulationDofCount[a])
            for d in s0..<s1 { dofArt[d] = a }
        }
        articulationOfDof = dofArt
        let pairs = steelInternalPairs(
            model: model, response: bodyHasResponseDof,
            storage: contactStorage)
        let pa = pairs.a, pb = pairs.b
        pairBodyA = pa
        pairBodyB = pb
        nativeFeatureSlots = Array(repeating: SteelContactFeatureSlots(), count: pa.count)
        let externalCapacity =
            model.contactBodyOfShape.isEmpty
            ? 0 : capacity.maxContactPairsPerWorld * model.worldCount
        contactPairWarmCapacity = max(max(pa.count, 1), externalCapacity)
        // Built-in and external collision paths are mutually exclusive and
        // share the bounded pair region. Closure rows live after it.
        closureFactors = Array(repeating: 0, count: model.closureBodyA.count * 36)
        closureDirectPlan = options.closureDirectSolve ? SteelClosureDirectModelPlan.build(for: model) : nil
        warmContactNormals = Array(repeating: .zero, count: options.contactWarmStart && options.frictionModel != .steelMetal ? contactPairWarmCapacity * SteelWarmLayout.contactsPerPair : 0)
        warmLambda = Array(
            repeating: 0,
            count: contactPairWarmCapacity
                * SteelWarmLayout.rowsPerPair
                + model.closureBodyA.count * 6)
        closureBroken = Array(
            repeating: false,
            count: model.closureBodyA.count)
        for i in dahlJointInitialized.indices {
            dahlJointInitialized[i] = false
            dahlJointStrain[i] = .zero
            dahlJointStress[i] = .zero
        }
        for i in dahlClosureInitialized.indices {
            dahlClosureInitialized[i] = false
            dahlClosureStrain[i] = .zero
            dahlClosureStress[i] = .zero
        }
        for i in carriedValid.indices {
            carriedValid[i] = false
        }
        closureRowScale = Array(
            repeating: 1,
            count: model.closureBodyA.count * 6)
        patchFrictionAnchors = Array(
            repeating: PatchFrictionAnchor(), count: contactPairWarmCapacity)
        externalPairIdentityLimit = externalCapacity
        externalPairKeyByIdentity = Array(
            repeating: nil, count: externalPairIdentityLimit)
        externalFeatureSlots = Array(
            repeating: SteelContactFeatureSlots(),
            count: externalPairIdentityLimit)
        rowIdentity = (0..<model.worldCount).map { _ in
            Array(repeating: -1, count: capacity.maxRowsPerWorld)
        }
        if articulatedContactResponse == .propagation {
            propagationVelocity = Array(repeating: 0, count: model.bodyCount * blockDofs)
            propagationBodies = Array(repeating: [], count: model.worldCount)
        }
    }

    /// Clear persistent solver state while keeping the compiled model and
    /// allocations. Ordinary state edits deliberately preserve history.
    public func checkConstraintCapacity() throws {
        if constraintOverflow.contains(true) {
            throw SteelConfigurationError.unsupported("constraint capacity exceeded: dropped contacts or constraint rows")
        }
    }

    public func resetHistory() {
        constraintOverflow = .init(repeating: false, count: model.worldCount + 1)
        invalidateMassMatrix()
        nativeFeatureSlots = Array(repeating: SteelContactFeatureSlots(), count: pairBodyA.count)
        for i in warmLambda.indices { warmLambda[i] = 0 }
        for i in warmContactNormals.indices { warmContactNormals[i] = .zero }
        previousWarmDt = nil
        closureBroken = Array(
            repeating: false,
            count: model.closureBodyA.count)
        for i in dahlJointInitialized.indices {
            dahlJointInitialized[i] = false
            dahlJointStrain[i] = .zero
            dahlJointStress[i] = .zero
        }
        for i in dahlClosureInitialized.indices {
            dahlClosureInitialized[i] = false
            dahlClosureStrain[i] = .zero
            dahlClosureStress[i] = .zero
        }
        for i in carriedValid.indices {
            carriedValid[i] = false
        }
        closureRowScale = Array(
            repeating: 1,
            count: model.closureBodyA.count * 6)
        for world in rows.indices {
            for i in 0..<capacity.maxRowsPerWorld {
                rows[world].lambda[i] = 0
                positionLambdaSnapshot[world][i] = 0
            }
        }
        patchFrictionAnchors = Array(
            repeating: PatchFrictionAnchor(), count: contactPairWarmCapacity)
        frictionPatchHistory.removeAll(keepingCapacity: true)
        externalPairIdentity.removeAll(keepingCapacity: true)
        externalPairKeyByIdentity = Array(
            repeating: nil, count: externalPairIdentityLimit)
        externalFeatureSlots = Array(
            repeating: SteelContactFeatureSlots(),
            count: externalPairIdentityLimit)
        stepCounter = 0
    }

    /// World poses of every body for the given state (render bridges).
    public func worldPoses(_ state: SteelState) -> [Transform] {
        state.preconditionLayout(for: model)
        forwardKinematics(state)
        return bodyQ
    }

    /// Poses and body-origin velocities in world coordinates. This feeds
    /// collision producers and render bridges without inventing an AVBD
    /// proxy velocity of zero.
    public func worldBodyStates(_ state: SteelState) -> [SteelBodyState] {
        updateBodyMotion(state)
        return (0..<model.bodyCount).map { body in
            let art = Int(model.jointArticulation[jointOfBody(body)])
            return model.worldBodyState(body, pose: bodyQ[body], velocity: bodyV[body], origin: articulationOrigin[art])
        }
    }

    /// Publish authored scene-body states through the backend-neutral app
    /// boundary. The explicit map prevents Steel's tree-first body ordering
    /// from leaking into rendering or collision generation.
    public func bodyPoseStream(
        _ state: SteelState,
        sceneBodyOfSteelBody: [Int]
    ) -> BodyPoseStream {
        precondition(
            sceneBodyOfSteelBody.count == model.bodyCount,
            "Steel body map does not match model")
        updateBodyMotion(state)
        let dynamic = (0..<model.bodyCount).map { body -> BodyPoseRecord in
            let art = Int(model.jointArticulation[jointOfBody(body)])
            let spatial = bodyV[body]
            let relative = bodyQ[body].position - articulationOrigin[art]
            return BodyPoseRecord(
                body: sceneBodyOfSteelBody[body],
                position: bodyQ[body].position,
                rotation: bodyQ[body].rotation,
                linearVelocity: spatial.lin
                    + simd_cross(spatial.ang, relative),
                angularVelocity: spatial.ang)
        }
        guard !model.kinematicRotations.isEmpty else { return BodyPoseStream(records: dynamic) }
        return BodyPoseStream(records: dynamic + model.kinematicRotations.map { $0.pose(at: state.time) })
    }

    /// Map a mouse-spring force at a world point on `body` into joint-space
    /// applied torques (tau += J_pointᵀ f), including velocity damping at
    /// the grabbed point. General over the kinematic chain, so links of
    /// ropes and articulations drag correctly, not just free bodies.
    public func applyPointSpring(
        body: Int, localAnchor: F3, worldTarget: F3,
        stiffness: Float, damping: Float,
        state: inout SteelState
    ) {
        updateBodyMotion(state)
        let point = bodyQ[body].point(localAnchor)
        var joint = jointOfBody(body)
        let art = Int(model.jointArticulation[joint])
        let origin = articulationOrigin[art]
        let rel = point - origin
        let v = bodyV[body]
        let pointVel = v.lin + simd_cross(v.ang, rel)
        let force = stiffness * (worldTarget - point) - damping * pointVel
        while joint >= 0 {
            let ds = Int(model.jointQdStart[joint])
            let de = Int(model.jointQdStart[joint + 1])
            for d in ds..<de {
                let s = jointS[d]
                let vRow = s.lin + simd_cross(s.ang, rel)
                state.appliedTau[d] += simd_dot(vRow, force)
            }
            joint = Int(model.jointAncestor[joint])
        }
    }

    // ════════════════════════════════════════════════════════════════════
    // Stage 1 — forward kinematics
    // ════════════════════════════════════════════════════════════════════

    func forwardKinematics(_ state: SteelState) {
        for art in 0..<model.articulationCount {
            forwardKinematics(state, art: art)
        }
    }

    func forwardKinematics(_ state: SteelState, art: Int) {
        articulationOrigin[art] = model.forwardKinematics(state, art: art, bodyQ: &bodyQ, bodyComWorld: &bodyComWorld)
    }

    // ════════════════════════════════════════════════════════════════════
    // Stage 1b — inverse dynamics sweep: S vectors, spatial inertia,
    // velocities, bias forces (Newton eval_rigid_id / compute_link_velocity)
    // ════════════════════════════════════════════════════════════════════

    func inverseDynamics(_ state: SteelState, dt: Float = 0) {
        for art in 0..<model.articulationCount {
            inverseDynamics(state, dt: dt, art: art)
        }
    }

    /// Update only the kinematic quantities needed by collision, rendering,
    /// and point-force mapping. These consumers do not need spatial inertia,
    /// gravity, Coriolis, or damping bias from the full inverse-dynamics pass.
    func updateBodyMotion(_ state: SteelState) {
        state.preconditionLayout(for: model)
        qdWork = state.qd
        forwardKinematics(state)
        for art in 0..<model.articulationCount { motionSweep(state, art: art) }
    }

    /// Motion-subspace and velocity recursion for one articulation. FK must
    /// have populated body poses and the articulation solve-frame origin.
    func motionSweep(_ state: SteelState, art: Int) {
        let origin = articulationOrigin[art]
        let jStart = Int(model.articulationJointStart[art])
        let jEnd = Int(model.articulationJointStart[art + 1])
        for j in jStart..<jEnd {
            let type = SteelJointType(rawValue: model.jointType[j])!
            let parent = Int(model.jointParent[j])
            let child = Int(model.jointChild[j])
            var jointFrame = model.jointXp[j]
            if parent >= 0 { jointFrame = bodyQ[parent] * jointFrame }
            let (vj, slideVelocity, angularBias) = model.jointMotion(
                j, q: state.q, rates: qdWork, frame: jointFrame, origin: origin, subspace: &jointS)
            let vParent = parent >= 0 ? bodyV[parent] : .zero
            let aParent = parent >= 0 ? bodyA[parent] : .zero
            let v = vParent + vj
            bodyV[child] = v
            let isExtensibleCable = type == .cable && !model.jointIsInextensibleCable(j)
            if type == .free || isExtensibleCable {
                if parent < 0 && type == .free {
                    // Free-root coordinates are COM velocity and angular
                    // velocity in a fixed basis: qdd=0 means zero physical bias.
                    bodyA[child] = .zero
                } else {
                    // Preserve the non-root free/extensible-cable coordinate
                    // convention through an explicit spatial/physical conversion.
                    let pc = parent >= 0 ? bodyComWorld[parent] - origin : .zero
                    let cc = bodyComWorld[child] - origin
                    let vp = parent >= 0 ? vParent.lin + simd_cross(vParent.ang, pc) : .zero
                    let parentSpatial = parent >= 0
                        ? SpatialVector(
                            lin: aParent.lin - simd_cross(aParent.ang, pc) - simd_cross(vParent.ang, vp),
                            ang: aParent.ang)
                        : .zero
                    let cApp = isExtensibleCable
                        ? SpatialVector(lin: simd_cross(slideVelocity, vj.ang), ang: .zero)
                        : .zero
                    let spatial = parentSpatial + v.crossMotion(vj) + cApp
                    let vc = v.lin + simd_cross(v.ang, cc)
                    bodyA[child] = SpatialVector(
                        lin: spatial.lin + simd_cross(spatial.ang, cc) + simd_cross(v.ang, vc), ang: spatial.ang)
                }
            } else {
                let r = childCOMOffset(j, state: state)
                let childArm = bodyQ[child].rotation.act(model.bodyCom[child] - model.jointXc[j].position)
                let relativeLinear = type == .prismatic ? vj.lin : slideVelocity + simd_cross(vj.ang, childArm)
                let linear =
                    aParent.lin + simd_cross(aParent.ang, r)
                    + simd_cross(vParent.ang, simd_cross(vParent.ang, r))
                    + 2 * simd_cross(vParent.ang, relativeLinear)
                    + simd_cross(vj.ang, simd_cross(vj.ang, childArm))
                    + simd_cross(angularBias, childArm)
                bodyA[child] = SpatialVector(
                    lin: linear, ang: aParent.ang + simd_cross(vParent.ang, vj.ang) + angularBias)
            }
        }
    }

    /// Parent COM -> child COM, assembled from local joint geometry.
    /// World-aligned, but independent of the world's translation.
    func childCOMOffset(_ j: Int, state: SteelState) -> F3 {
        let parent = Int(model.jointParent[j]), child = Int(model.jointChild[j])
        let type = SteelJointType(rawValue: model.jointType[j])!
        if (type == .free || (type == .cable && !model.jointIsInextensibleCable(j))), parent >= 0 {
            return bodyComWorld[child] - bodyComWorld[parent]
        }
        var joint = model.jointXp[j]
        let parentArm: F3
        if parent >= 0 {
            parentArm = bodyQ[parent].rotation.act(joint.position - model.bodyCom[parent])
            joint = bodyQ[parent] * joint
        } else {
            parentArm = joint.position
        }
        let childArm = bodyQ[child].rotation.act(model.bodyCom[child] - model.jointXc[j].position)
        let slide: F3
        if type == .prismatic {
            slide = joint.rotation.act(model.jointAxis[j]) * state.q[Int(model.jointQStart[j])]
        } else if type == .d6 {
            slide = joint.rotation.act(model.jointTransform(j, q: state.q).position)
        } else {
            slide = .zero
        }
        return parentArm + slide + childArm
    }

    /// Single-articulation ID sweep (articulations are independent; the
    /// implicit predictor's finite-difference columns re-run just one).
    func inverseDynamics(_ state: SteelState, dt: Float = 0, art: Int) {
        do {
            motionSweep(state, art: art)
            let step = max(dt, 0)
            let gravity = articulationGravities.isEmpty ? self.gravity : articulationGravities[art]
            let linearRate = max(model.authoredLinearDamping, 0)
            // Body drag belongs in the articulated force/mass solve so
            // constraints and coupled translation respond to its wrench.
            // One integration weight for all drag wrenches keeps the frozen
            // solve H+theta*C symmetric and passive, including mixed rates.
            // Newton's integrator damps the free root after integration instead.
            let dampingTime = steelDragIntegrationTime(
                rate: max(linearRate, model.authoredAngularDamping), dt: step)
            let linearScale = 1 + dampingTime * linearRate
            let origin = articulationOrigin[art]
            let jStart = Int(model.articulationJointStart[art])
            let jEnd = Int(model.articulationJointStart[art + 1])
            let isSpatialCable = articulationIsSpatialCable[art]
            let useCarried = !carriedValid.isEmpty && carriedValid[art] && step > 0
            for j in jStart..<jEnd {
                let child = Int(model.jointChild[j])
                let v = bodyV[child]
                let a = bodyA[child]

                let comLocal = bodyComWorld[child] - origin
                let rotation = bodyQ[child].rotation
                let m = model.bodyMass[child]
                let principal = model.bodyInertia[child]
                // Evaluate physical force and gyroscopic torque at the COM.
                // Expanding I*a + v×*(I*v) at the articulation origin
                // subtracts O(m*r²*w²) terms to recover small rotor torques.
                let vCom = v.lin + simd_cross(v.ang, comLocal)
                // Pure 6-DOF spatial cable trees use world-COM inertial bias (gravity + gyroscopic only),
                // matching Newton `_cartesian_inertial_wrench` (`rod.py:387`).
                let aCom = isSpatialCable ? F3.zero : a.lin
                let angularMomentum = rotation.act(principal * rotation.inverse.act(v.ang))
                let angularRate = max(model.authoredAngularDamping, 0)
                let angularScale = 1 + dampingTime * angularRate
                let angularForce =
                    (isSpatialCable ? F3.zero : rotation.act(principal * rotation.inverse.act(a.ang)))
                    + simd_cross(v.ang, angularMomentum)
                let drag = step > 0 ? m * linearRate : 0
                var force = m * (aCom - gravity * model.bodyGravityScale[child]) + drag * vCom
                var torque = angularForce + (step > 0 ? angularRate : 0) * angularMomentum
                if useCarried {
                    // Carried body momenta for inextensible 3-DOF cable chains (Newton `rod.py:515`):
                    // project previous step's COM twist onto the new pose's joint basis.
                    let carried = carriedBodyTwist[child]
                    let invDt = 1 / step
                    force -= (m * invDt) * (carried.lin - vCom)
                    let dw = carried.ang - v.ang
                    torque -= invDt * rotation.act(principal * rotation.inverse.act(dw))
                }
                bodyBias[child] = SpatialVector(lin: force, ang: torque)
                if !state.bodyWrenches.isEmpty {
                    let offset = child * 6, wrench = state.bodyWrenches
                    bodyBias[child].lin -= F3(wrench[offset], wrench[offset + 1], wrench[offset + 2])
                    bodyBias[child].ang -= F3(wrench[offset + 3], wrench[offset + 4], wrench[offset + 5])
                }
                let R = simd_float3x3(rotation)
                bodyIs[child] = CompositeInertia(
                    mass: m * linearScale,
                    center: comLocal,
                    rotational: R * simd_float3x3(diagonal: principal * angularScale) * R.transpose)
            }
        }
    }

    func computeTau(_ state: SteelState, dt: Float) {
        for art in 0..<model.articulationCount {
            computeTau(state, dt: dt, art: art)
        }
    }

    // ════════════════════════════════════════════════════════════════════
    // Stage 1c — joint-space torques (backward RNEA) + implicit-PD drives
    // ════════════════════════════════════════════════════════════════════

    /// Single-articulation backward RNEA + drives (self-zeroing: resets its
    /// own bodies' force accumulators and dof drive slots on entry).
    func computeTau(_ state: SteelState, dt: Float, art: Int) {
        let jStart = Int(model.articulationJointStart[art])
        let jEnd = Int(model.articulationJointStart[art + 1])
        for j in jStart..<jEnd { bodyFt[Int(model.jointChild[j])] = .zero }
        for j in stride(from: jEnd - 1, through: jStart, by: -1) {
            let parent = Int(model.jointParent[j])
            let child = Int(model.jointChild[j])
            let f = bodyBias[child] + bodyFt[child]
            let ds = Int(model.jointQdStart[j])
            let de = Int(model.jointQdStart[j + 1])
            let type = SteelJointType(rawValue: model.jointType[j])!
            let childArm = bodyQ[child].rotation.act(model.bodyCom[child] - model.jointXc[j].position)
            let comLocal = bodyComWorld[child] - articulationOrigin[art]
            let isInextCable = model.jointIsInextensibleCable(j)
            let isExtCable = type == .cable && !isInextCable
            for d in ds..<de {
                let s = jointS[d]
                let linear =
                    type == .revolute || type == .ball || isInextCable
                    ? simd_cross(s.ang, childArm)
                    : (type == .free || type == .d6 || isExtCable) ? s.lin + simd_cross(s.ang, comLocal) : s.lin
                tau[d] = -(simd_dot(linear, f.lin) + simd_dot(s.ang, f.ang)) + state.appliedTau[d]
            }
            if parent >= 0 {
                let shifted = SpatialVector(lin: f.lin, ang: f.ang + simd_cross(childCOMOffset(j, state: state), f.lin))
                bodyFt[parent] = bodyFt[parent] + shifted
            }
        }

        // Implicit PD: K = ke·dt² + kd·dt onto the H diagonal;
        // u0 = −(ke(q − q_t + dt·qd) + kd(qd − qd_t)), clamped to the
        // actuator effort limit, added to tau.
        let dofBase = Int(model.articulationDofStart[art])
        let dofEnd = dofBase + Int(model.articulationDofCount[art])
        // Passive torques are independent of bounded motor effort.
        // Newton integrates positive passive damping implicitly (dt*c on the mass diagonal)
        // and passive springs explicitly (newton-physics/newton#5010).
        for d in dofBase..<dofEnd {
            let c = max(model.passiveDamping[d], 0)
            driveK[d] = dt * c
            tau[d] -= c * qdWork[d]
        }
        for j in jStart..<jEnd {
            let type = SteelJointType(rawValue: model.jointType[j])!
            let ds = Int(model.jointQdStart[j]), de = Int(model.jointQdStart[j + 1])
            let cs = Int(model.jointQStart[j])

            if type == .cable {
                // Cable joints apply full nonlinear-Jacobian implicit material (stiffness + damping + Dahl).
                // Undo the scalar passive damping added above so kd is not double-counted.
                for d in ds..<de {
                    let c = max(model.passiveDamping[d], 0)
                    driveK[d] = 0
                    tau[d] += c * qdWork[d]
                }
                let qRest = model.jointRestQ[j]
                let hasDahl = !dahlJointInitialized.isEmpty && model.jointDahlTau[j] > 0 && model.jointDahlEpsMax[j] > 0
                let blockBase = j * 36
                if de - ds == 3 {
                    let q = Quat(ix: state.q[cs], iy: state.q[cs + 1], iz: state.q[cs + 2], r: state.q[cs + 3])
                    if hasDahl && !dahlJointInitialized[j] {
                        let (a0, _) = SteelRodMaterial.strain(q, rest: qRest)
                        dahlJointStrain[j] = a0
                        dahlJointStress[j] = .zero
                        dahlJointInitialized[j] = true
                    }
                    let w = F3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2])
                    let ke = F3(model.passiveStiffness[ds], model.passiveStiffness[ds + 1], model.passiveStiffness[ds + 2])
                    let kd = F3(model.passiveDamping[ds], model.passiveDamping[ds + 1], model.passiveDamping[ds + 2])
                    let (t3, m3, _) = SteelRodMaterial.linearize3(
                        q: q, rest: qRest, w: w, ke: ke, kd: kd, dt: dt,
                        dahlLimit: hasDahl ? model.jointDahlEpsMax[j] : 0,
                        dahlDecay: hasDahl ? model.jointDahlTau[j] : 0,
                        dahlInitialized: hasDahl && dahlJointInitialized[j],
                        dahlPrevStrain: hasDahl ? dahlJointStrain[j] : .zero,
                        dahlPrevStress: hasDahl ? dahlJointStress[j] : .zero)
                    tau[ds] += t3.x
                    tau[ds + 1] += t3.y
                    tau[ds + 2] += t3.z
                    for r in 0..<3 {
                        for c in 0..<3 {
                            cableMaterialBlocks[blockBase + r * 6 + c] = m3[c][r]
                        }
                    }
                } else {
                    let p = F3(state.q[cs], state.q[cs + 1], state.q[cs + 2])
                    let q = Quat(ix: state.q[cs + 3], iy: state.q[cs + 4], iz: state.q[cs + 5], r: state.q[cs + 6])
                    if hasDahl && !dahlJointInitialized[j] {
                        let (a0, _) = SteelRodMaterial.strain(q, rest: qRest)
                        dahlJointStrain[j] = a0
                        dahlJointStress[j] = .zero
                        dahlJointInitialized[j] = true
                    }
                    let child = Int(model.jointChild[j])
                    let lever = q.act(model.jointXc[j].inverse.point(model.bodyCom[child]))
                    let vCom = F3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2])
                    let w = F3(qdWork[ds + 3], qdWork[ds + 4], qdWork[ds + 5])
                    let keLin = F3(model.passiveStiffness[ds], model.passiveStiffness[ds + 1], model.passiveStiffness[ds + 2])
                    let kdLin = F3(model.passiveDamping[ds], model.passiveDamping[ds + 1], model.passiveDamping[ds + 2])
                    let keAng = F3(model.passiveStiffness[ds + 3], model.passiveStiffness[ds + 4], model.passiveStiffness[ds + 5])
                    let kdAng = F3(model.passiveDamping[ds + 3], model.passiveDamping[ds + 4], model.passiveDamping[ds + 5])
                    let (tLin, tAng, m6, _) = SteelRodMaterial.linearize6(
                        p: p, q: q, rest: qRest, vCom: vCom, w: w, lever: lever,
                        keLin: keLin, kdLin: kdLin, keAng: keAng, kdAng: kdAng, dt: dt,
                        dahlLimit: hasDahl ? model.jointDahlEpsMax[j] : 0,
                        dahlDecay: hasDahl ? model.jointDahlTau[j] : 0,
                        dahlInitialized: hasDahl && dahlJointInitialized[j],
                        dahlPrevStrain: hasDahl ? dahlJointStrain[j] : .zero,
                        dahlPrevStress: hasDahl ? dahlJointStress[j] : .zero)
                    tau[ds] += tLin.x
                    tau[ds + 1] += tLin.y
                    tau[ds + 2] += tLin.z
                    tau[ds + 3] += tAng.x
                    tau[ds + 4] += tAng.y
                    tau[ds + 5] += tAng.z
                    for k in 0..<36 {
                        cableMaterialBlocks[blockBase + k] = m6[k]
                    }
                }
                continue
            }

            guard type == .revolute || type == .prismatic || type == .d6 else { continue }
            for d in ds..<de {
                let coordinate = state.q[cs + d - ds]
                tau[d] -= model.passiveStiffness[d] * (coordinate - model.springReference[d])
                let ke = model.targetKe[d], kd = model.targetKd[d]
                let K = ke * dt * dt + kd * dt
                let cap = model.effortLimit[d]
                let augmented = model.clampsExplicitDriveEffort[d]
                guard (augmented || !cap.isFinite), K > 0 else { continue }
                var error = coordinate - state.targetPos[d]
                if type == .revolute && !augmented {
                    let twoPi = 2 * Float.pi
                    error -= twoPi * ((error + .pi) / twoPi).rounded(.down)
                }
                driveK[d] += K
                let effort = -(ke * (error + dt * qdWork[d]) + kd * (qdWork[d] - state.targetVel[d]))
                tau[d] += augmented && cap.isFinite ? max(-cap, min(cap, effort)) : effort
            }
        }
    }

    // ════════════════════════════════════════════════════════════════════
    // Stage 1d — CRBA mass matrix (composite inertia + ancestor chains)
    // ════════════════════════════════════════════════════════════════════

    func massMatrix(worlds: Set<Int>? = nil) {
        for art in 0..<model.articulationCount where worlds?.contains(Int(model.articulationWorld[art])) ?? true {
            massMatrix(art: art)
        }
    }

    func massMatrix(art: Int) {
        let jStart = Int(model.articulationJointStart[art])
        let jEnd = Int(model.articulationJointStart[art + 1])
        for j in jStart..<jEnd {
            let child = Int(model.jointChild[j])
            bodyIc[child] = bodyIs[child]
        }
        for j in stride(from: jEnd - 1, through: jStart, by: -1) {
            let anc = Int(model.jointAncestor[j])
            if anc >= 0 {
                let p = Int(model.jointChild[anc])
                bodyIc[p] = bodyIc[p] + bodyIc[Int(model.jointChild[j])]
            }
        }

        let n = Int(model.articulationDofCount[art])
        let dofBase = Int(model.articulationDofStart[art])
        for i in 0..<(n * n) { H[art][i] = 0 }
        // For DOF i (of joint j): F = I_c[child(j)] · S_i couples with
        // every DOF on the ancestor chain of j (including j itself).
        for j in jStart..<jEnd {
            let child = Int(model.jointChild[j])
            let ds = Int(model.jointQdStart[j])
            let de = Int(model.jointQdStart[j + 1])
            for di in ds..<de {
                let inertia = bodyIc[child]
                let si = jointS[di].twistTranslated(destMinusSource: inertia.center)
                let force = inertia.mass * si.lin
                let torque = inertia.rotational * si.ang
                let li = di - dofBase
                var a = j
                while a >= 0 {
                    let as_ = Int(model.jointQdStart[a])
                    let ae = Int(model.jointQdStart[a + 1])
                    for dj in as_..<ae {
                        let lj = dj - dofBase
                        let sj = jointS[dj].twistTranslated(destMinusSource: inertia.center)
                        let v = simd_dot(sj.lin, force) + simd_dot(sj.ang, torque)
                        H[art][li * n + lj] = v
                        H[art][lj * n + li] = v
                    }
                    a = Int(model.jointAncestor[a])
                }
            }
        }
        // Armature + implicit-PD stiffness on the diagonal.
        for li in 0..<n {
            H[art][li * n + li] += model.armature[dofBase + li] + driveK[dofBase + li]
        }
        // Cable joints: add symmetric 3x3 or 6x6 implicit material mass block M_mat.
        if !cableMaterialBlocks.isEmpty {
            for j in jStart..<jEnd where model.jointType[j] == SteelJointType.cable.rawValue {
                let ds = Int(model.jointQdStart[j]) - dofBase
                let dc = Int(model.jointQdStart[j + 1]) - Int(model.jointQdStart[j])
                let blockBase = j * 36
                for r in 0..<dc {
                    for c in 0..<dc {
                        H[art][(ds + r) * n + (ds + c)] += cableMaterialBlocks[blockBase + r * 6 + c]
                    }
                }
            }
        }
    }

    // ════════════════════════════════════════════════════════════════════
    // Stage 2/3 — Cholesky, trisolve, predictor
    // ════════════════════════════════════════════════════════════════════

    func factorize(worlds: Set<Int>? = nil) {
        for art in 0..<model.articulationCount {
            if let worlds, !worlds.contains(Int(model.articulationWorld[art])) { continue }
            choleskyInPlace(
                from: H[art], into: &L[art], scale: &factorScale,
                n: Int(model.articulationDofCount[art]))
        }
    }

    func choleskyInPlace(from A: [Float], into Lout: inout [Float], n: Int) {
        var scale = [Float](repeating: 1, count: n)
        choleskyInPlace(from: A, into: &Lout, scale: &scale, n: n)
    }

    private func choleskyInPlace(
        from A: [Float], into Lout: inout [Float],
        scale: inout [Float], n: Int
    ) {
        // Diagonal equilibration keeps a heavy payload from setting the
        // numerical pivot floor for every light link in its chain. Factor
        // B = D^-1 A D^-1 (unit diagonal), then store D*chol(B), which is
        // still a factor of A and needs no special solve path.
        for j in 0..<n { scale[j] = max(A[j * n + j], 1e-30).squareRoot() }
        // Factor B + load·I. With no load (the default, as in Newton) a pivot
        // clamp alone can leave the Schur complement indefinite in float, so
        // the updates below accumulate in double. A load
        // (massMatrixRelativeLoad) bounds the normalized mass condition at
        // about 1/load.
        let normalizedFloor: Float = 1e-5
        for j in 0..<n {
            let invScaleJ = 1 / scale[j]
            // Accumulate each Schur update in double: with no relative load,
            // float accumulation over a long chain rounds the trailing
            // complement indefinite.
            var pivot = 1 + Double(max(options.massMatrixRelativeLoad, 0))
            for k in 0..<j {
                let r = Double(Lout[j * n + k] * invScaleJ)
                pivot -= r * r
            }
            let root = Float(max(pivot, Double(normalizedFloor))).squareRoot()
            Lout[j * n + j] = scale[j] * root
            let invRoot = 1 / root
            for i in (j + 1)..<n {
                let invScaleI = 1 / scale[i]
                var v = Double(A[i * n + j] * invScaleI * invScaleJ)
                for k in 0..<j {
                    v -=
                        Double(Lout[i * n + k] * invScaleI)
                        * Double(Lout[j * n + k] * invScaleJ)
                }
                Lout[i * n + j] = scale[i] * Float(v) * invRoot
            }
        }
    }

    /// Solve (L Lᵀ) x = b in place for one articulation.
    func solveInPlace(art: Int, _ x: inout [Float], base: Int) {
        let n = Int(model.articulationDofCount[art])
        if kinematicArticulations[art] {
            for d in 0..<n { x[base + d] = 0 }
            return
        }
        let Lm = L[art]
        for i in 0..<n {
            var s = x[base + i]
            for k in 0..<i { s -= Lm[i * n + k] * x[base + k] }
            x[base + i] = s / Lm[i * n + i]
        }
        for i in stride(from: n - 1, through: 0, by: -1) {
            var s = x[base + i]
            for k in (i + 1)..<n { s -= Lm[k * n + i] * x[base + k] }
            x[base + i] = s / Lm[i * n + i]
        }
    }

    func predictor(_ state: SteelState, dt: Float) {
        for art in 0..<model.articulationCount {
            solveInPlace(
                art: art, &tau,
                base: Int(model.articulationDofStart[art]))
        }
        for d in 0..<model.dofCount { vHat[d] = qdWork[d] + tau[d] * dt }
        for d in prescribedDofs { vHat[d] = qdWork[d] }
        for art in 0..<model.articulationCount where !kinematicArticulations[art] {
            let j = Int(model.articulationJointStart[art])
            guard model.articulationRootIsFree[art] != 0, model.articulationJointStart[art + 1] == j + 1 else { continue }
            let body = Int(model.jointChild[j]), principal = model.bodyInertia[body]
            guard principal.x != principal.y || principal.y != principal.z else { continue }
            let d = Int(model.jointQdStart[j]) + 3
            let omega = F3(qdWork[d], qdWork[d + 1], qdWork[d + 2])
            let predicted = F3(vHat[d], vHat[d + 1], vHat[d + 2])
            guard omega != .zero || predicted != .zero else { continue }
            // The angular block of the forward Cholesky factor gives the effective
            // inertia after eliminating the three linear DOFs, including rotor inertia.
            let factor = L[art]
            let angular = simd_float3x3(columns: (
                F3(factor[21], factor[27], factor[33]), F3(0, factor[28], factor[34]), F3(0, 0, factor[35])))
            let frame = model.jointXp[j].rotation.inverse * bodyQ[body].rotation
            let basis = simd_float3x3(frame), mass = basis.transpose * (angular * angular.transpose) * basis
            let result = frame.act(SteelFreeRotation.gyroscopicVelocity(
                principal: principal, effective: mass, omega: frame.inverse.act(omega),
                predicted: frame.inverse.act(predicted), dt: dt))
            for k in 0..<3 { vHat[d+k] = result[k] }
        }
    }

    /// Newton's load bound samples the transmitted wrench of the unconstrained
    /// predictor. External contact impulses and dry joint-friction impulses
    /// enter only after this recursive wrench evaluation.
    func evaluateJointFrictionLoads(_ state: SteelState) {
        for art in frictionLoadArticulations {
            let origin = articulationOrigin[art]
            let start = Int(model.articulationJointStart[art]), end = Int(model.articulationJointStart[art + 1])
            for j in start..<end {
                let child = Int(model.jointChild[j]), parent = Int(model.jointParent[j])
                var acceleration = parent >= 0 ? frictionAcceleration[parent] : .zero
                for d in Int(model.jointQdStart[j])..<Int(model.jointQdStart[j + 1]) {
                    acceleration = acceleration + tau[d] * jointS[d]
                }
                frictionAcceleration[child] = acceleration
                bodyFt[child] = .zero
            }
            for j in (start..<end).reversed() {
                let child = Int(model.jointChild[j]), parent = Int(model.jointParent[j])
                let acceleration = frictionAcceleration[child]
                let com = bodyComWorld[child] - origin, rotation = bodyQ[child].rotation
                let force = model.bodyMass[child] * (acceleration.lin + simd_cross(acceleration.ang, com))
                let torque = rotation.act(model.bodyInertia[child] * rotation.inverse.act(acceleration.ang))
                let wrench = bodyBias[child] + bodyFt[child] + SpatialVector(lin: force, ang: torque)
                jointFrictionLoad[j] = simd_length(wrench.lin) + simd_length(wrench.ang)
                if parent >= 0 {
                    let shiftedTorque = wrench.ang + simd_cross(childCOMOffset(j, state: state), wrench.lin)
                    bodyFt[parent] = bodyFt[parent] + SpatialVector(lin: wrench.lin, ang: shiftedTorque)
                }
            }
        }
    }

}

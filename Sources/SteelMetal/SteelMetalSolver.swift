import Foundation
import Metal
import simd
import SteelCore

public enum SteelGPUSolveMode: String, Sendable, CaseIterable, Hashable {
    /// One simdgroup sweeps one world. Best for many small batched worlds.
    case serial
    /// Device-wide color dispatches solve independent units concurrently.
    /// Best for contact-heavy individual worlds. Parallel floating-point
    /// reductions need not be bit-identical across GPU families.
    case colored
}

/// A valid Steel model that exceeds a fixed Metal kernel resource limit.
/// A world-size error applies only to serial solving: use colored Metal.
/// Other model limits may require `SteelCPUSolver`; runtime/compilation
/// failures remain distinct and must not be silently treated as capacity.
public enum SteelMetalModelError: Error, CustomStringConvertible, Equatable {
    case articulationDofs(count: Int, limit: Int)
    case articulationJoints(articulation: Int, count: Int, limit: Int)
    case worldDofs(count: Int, limit: Int)

    public var description: String {
        switch self {
        case .articulationDofs(let count, let limit):
            return "articulation DOF count \(count) exceeds the Metal kernel cap (\(limit))"
        case .articulationJoints(let articulation, let count, let limit):
            return "articulation \(articulation) joint count \(count) exceeds the Metal kernel cap (\(limit))"
        case .worldDofs(let count, let limit):
            return "world DOF count \(count) exceeds the serial shared-memory GS budget (\(limit)); use colored solving"
        }
    }
}

public enum SteelMetalRunError: Error, CustomStringConvertible {
    case scratchAllocationFailed(name: String, bytes: Int)
    case commandBufferUnavailable
    case commandEncoderUnavailable
    case executionFailed(status: Int, message: String)
    case rowCapacityExceeded([SteelRowCapacityUsage])
    case incompatibleContactDevice
    case invalidContactBuffers(String)
    case externalContactsRequireSingleStep(Int)
    case profilingUnavailable(String)
    case invalidDeviceContacts(Int)
    case nonFiniteState(worlds: [Int])
    case externalContactsRequired

    public var description: String {
        switch self {
        case .scratchAllocationFailed(let name, let bytes):
            return "cannot allocate Steel \(name) scratch buffer (\(bytes) bytes)"
        case .commandBufferUnavailable:
            return "Metal command buffer creation failed"
        case .commandEncoderUnavailable:
            return "Metal compute encoder creation failed"
        case .executionFailed(let status, let message):
            return "Metal execution failed (status \(status)): \(message)"
        case .rowCapacityExceeded(let usage):
            let worlds = usage.enumerated().compactMap { index, value in
                value.overflowed
                    ? "world \(index): \(value.emitted)/\(value.demanded) rows"
                    : nil
            }.joined(separator: ", ")
            return "Steel row capacity exceeded: \(worlds)"
        case .incompatibleContactDevice:
            return "contact buffers and Steel solver use different Metal devices"
        case .invalidContactBuffers(let message):
            return "invalid device contact stream: \(message)"
        case .externalContactsRequireSingleStep(let count):
            return "external contact normals must be refreshed each substep; requested \(count) steps from one stream"
        case .profilingUnavailable(let reason):
            return "Metal stage profiling unavailable: \(reason)"
        case .invalidDeviceContacts(let count):
            return "Steel rejected \(count) invalid device contacts; discard the step"
        case .nonFiniteState(let worlds):
            return "Steel produced non-finite state in worlds \(worlds); restore state and reset history"
        case .externalContactsRequired:
            return "Steel was constructed with external-only contact storage; supply a contact stream"
        }
    }
}

/// Compatibility name for the shared Metal contact transport.
public typealias SteelMetalContactStream = SteelCore.RigidContactMetalStream

/// Metal Steel backend. Throughput-oriented: every stage is batched
/// across worlds, per-articulation serial work is fused into single
/// kernels, and multiple physics steps are encoded into one command buffer
/// so command overhead amortizes across the batch. Numerics mirror
/// `SteelCPUSolver` (the oracle); parity is enforced by tests.
public final class SteelMetalSolver {
    public let model: SteelModel
    public let capacity: SteelCapacity
    public let contactStorage: SteelContactStorage
    private let hasJointPositionLimits: Bool
    public var options: SteelOptions {
        didSet {
            if options.angularDamping != oldValue.angularDamping { invalidateMassMatrix() }
        }
    }
    /// GPU execution schedule. This changes parallel row ordering only; it
    /// adds no iterations, stabilization, CPU graph work or physics tuning.
    /// With the immediate response, `.colored` is the historical colored
    /// schedule of dense rows (not a Newton combination); with propagation it
    /// is Newton's colored propagation sweep.
    public var solveMode: SteelGPUSolveMode
    /// Newton `articulated_contact_response`, fixed at construction.
    public let articulatedContactResponse: SteelArticulatedContactResponse
    /// The Newton combination this solver runs, or nil for the historical
    /// colored schedule of dense rows.
    public var configuration: SteelSolverConfiguration? {
        try? SteelSolverConfiguration(solveMode: solveMode,
                                     articulatedContactResponse: articulatedContactResponse)
    }
    var propagation: SteelMetalPropagation?
    /// Patch-wrench rows are a steel-metal extension of the immediate
    /// response; propagation rows are Newton's point rows.
    var usesPatchWrenches: Bool {
        options.patchWrenchContacts && articulatedContactResponse == .immediate
            && options.frictionModel == .steelMetal
    }
    /// Specialized row block storage: 8, 16, 32 or 64 floats per endpoint.
    public let rowBlockDofs: Int
    /// Positive for private one-lane worlds; zero for the cooperative solve.
    let serialWorldDofs: Int
    var rowStride: Int { 2 * rowBlockDofs }
    /// Runtime gravity, kept separate from immutable compiled topology.
    public var gravity: F3
    /// Contacts rejected by the device-side numeric safety guard in the most
    /// recent zero-copy run. They are skipped, not allowed to poison solver
    /// state; host contact streams still fail transactionally before a step.
    public private(set) var lastInvalidDeviceContactCount = 0
    /// Device execution time of the most recently completed command buffer.
    public private(set) var lastGPUTime: TimeInterval = 0

    public let device: MTLDevice
    public let queue: MTLCommandQueue
    let deviceContactParams: MTLComputePipelineState
    var bDeviceContactParams: MTLBuffer?
    let publishMotion: MTLComputePipelineState
    let cooperativeDynamics: MTLComputePipelineState?
    let dynamics: MTLComputePipelineState
    let contacts: MTLComputePipelineState
    /// Built-in contact reuse across substeps (`contactCadence`).
    let contactsCaptureLocal: MTLComputePipelineState
    let contactsRefresh: MTLComputePipelineState
    let externalContacts: MTLComputePipelineState
    let buildRows: MTLComputePipelineState
    let reserveClosureRows, fillClosureRows: MTLComputePipelineState?
    let pairCountK: MTLComputePipelineState
    let pairScanK: MTLComputePipelineState
    let pairFillK: MTLComputePipelineState
    /// Newton's fixed_normal friction rows and anchor release
    /// (SteelFrictionModel.newtonFixedNormal).
    let frictionPatchFillK: MTLComputePipelineState
    let frictionPatchFinishK: MTLComputePipelineState
    let response: MTLComputePipelineState
    let prepareClosures: MTLComputePipelineState
    let colorBodyUnits: MTLComputePipelineState
    let colorRoots, colorSurvivors, colorGreedy: MTLComputePipelineState
    /// Stamped color of each persistent point slot (warm row triple) for
    /// device coloring; -1 when none.
    var bIdentityColor: MTLBuffer
    /// Full recolor cadence for device coloring, in substeps.
    static let deviceRecolorInterval = 120
    let orderOverflow: MTLComputePipelineState
    let colorPrefix: MTLComputePipelineState
    let colorBodyScatter: MTLComputePipelineState
    let precoloredMeta: MTLComputePipelineState
    let precoloredCount: MTLComputePipelineState
    let precoloredScatter: MTLComputePipelineState
    let velocityRhs: MTLComputePipelineState
    let contactTrees: MTLComputePipelineState?
    let bTreeValues, bTreeGraph, bTreeRows: MTLBuffer
    /// Both schedules share the tangent disk law at every solve budget.
    let gsSolve: MTLComputePipelineState
    let gsSolveContactUnits: MTLComputePipelineState
    let gsSolveContactTail: MTLComputePipelineState
    let gsSolveContactPairs: MTLComputePipelineState
    let gsSolveContactPairsTail: MTLComputePipelineState
    let gsSolveContactOverflow: MTLComputePipelineState
    let gsSolveGeneralized: MTLComputePipelineState
    let hasJointSolverRows: Bool
    let gsSolveClosures: MTLComputePipelineState
    let copyDofs: MTLComputePipelineState
    var linkedFlow: SteelLinkedFlow?
    let integrate: MTLComputePipelineState
    let warmSeed: MTLComputePipelineState
    let warmApplyGeneralizedPrefix: MTLComputePipelineState
    let warmApplyGeneralizedRows: MTLComputePipelineState
    let warmClearActiveHistory: MTLComputePipelineState
    let warmStoreK: MTLComputePipelineState
    let fractureK: MTLComputePipelineState?
    let fillZero: MTLComputePipelineState

    // Compile-time caps in steel.metal; validated against the model here.
    // MAX_ROWS is injected per solver instance at library compile.
    static let maxDofs = 64
    static let slotsPerPair = 8
    /// Witness offsets and tangential separation of a staged contact (StagedLocal).
    static let stagedLocalStride = 48
    /// One bit per legal parallel wave. Higher-degree graphs remain correct
    /// through a final serial overflow bucket; this is execution capacity,
    /// not solver tuning.
    /// Production pair coloring uses one 64-bit mask per articulation.
    /// Dispatch only the populated waves: dense contact graphs should not
    /// serialize merely because they exceed a small fixed launch budget.
    /// Closure record layout on the device: meta, rA, rB, restRotation,
    /// fracture, target linear and target angular velocity, as 16-byte words.
    static let closureWords = 7
    static let maxColoredWaves = UInt64.bitWidth
    static let colorBucketCount = maxColoredWaves + 1
    static let colorOffsetStride = colorBucketCount + 1
    /// Batches of at most this many worlds run each device-colored sweep as
    /// one threadgroup that walks every color, instead of one indirect launch
    /// per color slot (most of them empty for a single world).
    static let fusedColoredSweepMaxWorlds = 1
    /// Threads of that threadgroup (bounded by the pipeline's limit).
    static let fusedColoredSweepThreads = 1024
    /// Five 16-byte vectors in the matching Metal structure.
    static let patchFrictionAnchorStride = 80
    /// Two transforms, two header vectors and eight 112-byte anchor records.
    static let frictionPatchPairStride = 32 + 32 + 16 + 16 + 8 * 112
    let maxRows: Int

    struct Params {
        var worldCount: UInt32 = 0
        var articulationCount: UInt32 = 0
        var bodyCount: UInt32 = 0
        var jointCount: UInt32 = 0
        var dofCount: UInt32 = 0
        var pairCount: UInt32 = 0
        var dt: Float = 0
        var gravityX: Float = 0
        var gravityY: Float = 0
        var gravityZ: Float = 0
        var beta: Float = 0
        var cfm: Float = 0
        var omega: Float = 0
        var angularDamping: Float = 0
        var linearDamping: Float = 0
        var jointAngularDamping: Float = 0
        var restitutionThreshold: Float = 0
        var velLimitActivationFraction: Float = 0
        var contactMargin: Float = 0
        var iterations: UInt32 = 0
        var velocityIterations: UInt32 = 0
        var frictionEnabled: UInt32 = 0
        var staticFrictionMaxRecovery: Float = 0.02
        var stepIndex: UInt32 = 0
        var velocityPass: UInt32 = 0
        var maxDepenetrationVelocity: Float = 1
        var closureCompliance: Float = 2e-5
        var closureMaxRecovery: Float = 20
        var closureComplianceSoft: Float = 2e-5
        var closureSingularDiag: Float = 3e-5
        var closureExtraIters: UInt32 = 0
        var contactSpecScale: Float = 1.5
        var refreshMass: UInt32 = 1
        var patchWrench: UInt32 = 1
        var contactRegularization: Float = 0
        var groundFriction: Float = 0.8
        var groundRestitution: Float = 0
        var colored: UInt32 = 0
        var positionPhase: UInt32 = 0 // 0: initial, 1: warm applied, 2: correction
        var residualTolerance: Float = 0
        var sweepIndex: UInt32 = 0
        var propagation: UInt32 = 0
        var massLoad: Float = 1e-5
        var impactTargets: UInt32 = 1
        var limitGap: Float = .infinity
        var limitSpeedScale: Float = 0
        var newtonFriction: UInt32 = 0
        var frictionAnchorBeta: Float = 0
        var frictionCombine: UInt32 = 0
        var restitutionCombine: UInt32 = 0
        var newtonIntegrator: UInt32 = 0
        var groundTorsional: Float = 0
        var groundRolling: Float = 0
        var freeRigidTorsional: Float = -1
        var freeRigidRolling: Float = -1
        var contactSharedAnchor: UInt32 = 0
        var contactFrictionSharedAnchor: UInt32 = 0
    }

    struct XFormGPU { var p: SIMD4<Float>; var q: SIMD4<Float> }

    // Model buffers (immutable after init)
    var bModel: [String: MTLBuffer] = [:]
    // State + work buffers
    var bQ, bQd, bControls: MTLBuffer
    var bBodyQ, bBodyComWorld, bArtOrigin: MTLBuffer
    var bJointS, bBodyIs, bQdWork, bVHat, bVOut, bVSnap, bL: MTLBuffer
    let bCentroidalBias: MTLBuffer
    let hasCentroidalTranslation: Bool
    var bBodySpeed: MTLBuffer
    /// Initial world angular velocity and physical angular bias, only for
    /// models whose closure rotors couple distinct articulation metrics.
    var bClosureMotion: MTLBuffer?
    var bRunDiagnostics: MTLBuffer
    /// One byte per articulation: nonzero means the integrator skips it.
    var bArtAsleep: MTLBuffer
    /// Two slots per world of float bits: the largest impulse change seen in
    /// the previous and the current sweep, followed by two counters of pair
    /// unit visits and skips.
    var bSweepResidual: MTLBuffer

    /// Pair units visited and skipped by the sweep early exit since the
    /// counters were last cleared. Zero unless a tolerance is set.
    public var sweepUnitCounts: (visited: Int, skipped: Int) {
        let words = bSweepResidual.contents().assumingMemoryBound(to: UInt32.self)
        return (Int(words[2 * model.worldCount]), Int(words[2 * model.worldCount + 1]))
    }
    public func clearSweepUnitCounts() {
        let words = bSweepResidual.contents().assumingMemoryBound(to: UInt32.self)
        words[2 * model.worldCount] = 0; words[2 * model.worldCount + 1] = 0
    }
    /// Consecutive quiet steps observed per articulation.
    var sleepQuiet: [Int32] = []
    /// Articulations the host has put to sleep, mirroring `bArtAsleep`.
    var sleeping: [Bool] = []
    /// Steps left on an explicit wake, so a part set down can settle again.
    var sleepHold: [Int32] = []
    /// Single-body free articulations, the only ones eligible to sleep.
    var sleepEligible: [Bool] = []
    var bClosureRowStart, bClosureFactors: MTLBuffer
    let closureSchedule: SteelClosureSchedule
    var bPairRowCount, bPairRowOffset: MTLBuffer
    var bPairWrench: MTLBuffer
    var bPatchSupport: MTLBuffer
    var bPatchFrictionAnchor: MTLBuffer
    /// Newton friction patches: the carried anchors of every pair
    /// (`FrictionPatchPair` in Shaders/steel.metal).
    var bFrictionPatches: MTLBuffer
    var bRowJ, bRowY, bRowPhi, bRowMu, bRowRest, bRowTargetVel: MTLBuffer
    var bRowDiag, bRowRhs, bRowRhsU, bRowLambda, bPositionLambda: MTLBuffer
    /// Normal event flags / prepared tangent cross-response; persists through
    /// velocity relaxation, whose RHS overwrites bRowRhsU.
    var bRowSolveAux: MTLBuffer
    var bRowType, bRowParent, bRowCount: MTLBuffer
    var bRowBlockMeta: MTLBuffer
    var bBodyRowJ: MTLBuffer
    var bRowColor, bColorMeta, bArtColorMask: MTLBuffer
    var bColorCounts, bColorOffsets, bColorCursors: MTLBuffer
    var bColorRoots, bColorUnits, bColorDispatchArgs: MTLBuffer
    var bWarmStore: MTLBuffer
    var bStaged: MTLBuffer
    /// Body-local witnesses of the staged built-in contacts, for substeps that
    /// reuse them; allocated on the first run that does.
    var bStagedLocal: MTLBuffer?
    /// How often `run(steps:dt:)` runs the built-in narrow phase. Default: once
    /// per run (one frame step), at most every `SteelContactCadence.defaultMaxSubsteps`
    /// substeps; the substeps in between reuse the contact set.
    public var contactCadence: SteelContactCadence = .perRun()
    var bKinematicShapeMotion: MTLBuffer?
    var simulationTime: Double = 0
    var bExternalRecords, bExternalMaterials, bExternalPairContactCount: MTLBuffer
    var bExternalPairBodyA, bExternalPairBodyB: MTLBuffer
    var bExternalWorldPairStart, bExternalPairWorld: MTLBuffer
    var bExternalPairIdentity: MTLBuffer
    var bExternalSourcePair: MTLBuffer
    var bExternalContactSlot: MTLBuffer
    var bInvalidExternalContact: MTLBuffer

    let pairCount: Int
    let externalPairCapacity: Int
    let bodyHasResponseDof: [Bool]
    /// Independent rigid bodies need no joint-row propagation between waves.
    /// All colored solves use the original generalized response blocks.
    let coloredFreeRigidOnly: Bool
    /// Register-resident pair units need both row blocks in one SIMD group.
    var usesPairUnits: Bool { rowBlockDofs <= 16 }
    var warmPairCapacity = 0

    struct ExternalPairKey: Hashable {
        let world: Int32
        let shapeA: Int32
        let shapeB: Int32
    }
    var externalPairIdentities: [ExternalPairKey: Int32] = [:]
    var externalPairKeyByIdentity: [ExternalPairKey?] = []
    var externalFeatureSlots: [SteelContactFeatureSlots] = []
    // Reserve surviving slots before recycling any departed pair. Work is
    // proportional to active pairs, independent of the configured capacity.
    var externalActiveIdentities: [Int32] = []
    var externalReservedIdentities: [Bool] = []
    var lastRunUsedExternalContacts: Bool?
    /// Nonempty parallel waves in the last prepared external stream.
    /// The exact serial overflow bucket is dispatched separately.
    private(set) var externalColoredWaveCount = 0
    /// Host encode (after contact preparation) and completion wait of the
    /// last non-resident run; collected only with contact preparation timings.
    public private(set) var lastEncodeSeconds: TimeInterval = 0
    public private(set) var lastWaitSeconds: TimeInterval = 0
    private(set) var externalColoredTailStart = 0
    // Opt-in host timing for collapse/churn diagnostics; ordinary stepping
    // pays no clock queries and does not read back GPU counters.
    /// Host-side contact preparation and coloring run inside `run`, on the
    /// CPU, once per substep. Turn this on to see how much of a step is that
    /// setup rather than solving.
    public var measureContactPreparation: Bool {
        get { collectContactPreparationTimings }
        set { collectContactPreparationTimings = newValue }
    }
    /// Seconds the last step spent preparing the contact stream, and of that,
    /// seconds spent graph-coloring it.
    public var contactPreparationSeconds: (prepare: Double, color: Double) {
        (externalPreparationSeconds, externalColoringSeconds)
    }
    var collectContactPreparationTimings = false
    var externalColoringSeconds: Double = 0
    var externalPreparationSeconds: Double = 0
    private var coloredScratchAllocated = false

    /// Newton-named configuration: `SteelSolverConfiguration` enforces
    /// Newton's rule that `colored` requires `propagation`.
    public convenience init(model: SteelModel, options: SteelOptions = SteelOptions(),
                            configuration: SteelSolverConfiguration,
                            capacity: SteelCapacity = SteelCapacity(),
                            device: MTLDevice? = nil,
                            contactStorage: SteelContactStorage = .compatible) throws {
        try self.init(model: model, options: options, capacity: capacity, device: device,
                      solveMode: configuration.solveMode, contactStorage: contactStorage,
                      articulatedContactResponse: configuration.articulatedContactResponse)
    }

    public init(model: SteelModel, options: SteelOptions = SteelOptions(),
                capacity: SteelCapacity = SteelCapacity(),
                device: MTLDevice? = nil,
                solveMode: SteelGPUSolveMode = .serial,
                contactStorage: SteelContactStorage = .compatible,
                articulatedContactResponse: SteelArticulatedContactResponse = .immediate) throws {
        let model = model.integrated(by: options.integrator)
        if articulatedContactResponse == .propagation,
           let reason = model.propagationUnsupportedReason() {
            throw SteelConfigurationError.unsupported(reason)
        }
        if solveMode == .colored, articulatedContactResponse == .immediate,
           options.frictionModel == .newtonFixedNormal {
            throw SteelConfigurationError.unsupported(
                "SteelFrictionModel.newtonFixedNormal is not implemented for the legacy colored immediate schedule, which Newton does not offer; use .serial or colored with propagation")
        }
        self.articulatedContactResponse = articulatedContactResponse
        if let count = model.articulationDofCount.first(where: {
            $0 > Int32(Self.maxDofs)
        }) {
            throw SteelMetalModelError.articulationDofs(
                count: Int(count), limit: Self.maxDofs)
        }
        // The fused dynamics kernel indexes thread-local arrays by local
        // JOINT index (fixed joints included), independent of DOF count.
        for a in 0..<model.articulationCount {
            let joints = model.articulationJointStart[a + 1]
                - model.articulationJointStart[a]
            guard joints <= 32 else {
                throw SteelMetalModelError.articulationJoints(
                    articulation: a, count: Int(joints), limit: 32)
            }
        }
        maxRows = capacity.maxRowsPerWorld
        let packedDofs = model.dofCount / max(model.worldCount, 1)
        let widest = Int(model.articulationDofCount.max() ?? 0)
        // Independent narrow worlds can fill SIMD lanes with useful work.
        // Bound private velocity storage; wider articulations benefit from
        // the existing cooperative DOF reductions (measured on Panda and H1).
        let packWorlds = model.worldCount >= 32 && packedDofs <= 32 && widest <= 16
        serialWorldDofs = packWorlds ? packedDofs : 0
        rowBlockDofs = widest <= 8 ? 8 : (widest <= 16 ? 16 : (widest <= 32 ? 32 : 64))
        let rowStride = 2 * rowBlockDofs
        self.model = model
        hasCentroidalTranslation = model.centroidalTranslationFlows.contains(true)
        closureSchedule = SteelClosureSchedule(model)
        hasJointPositionLimits = (0..<model.jointCount).contains { j in
            let type = model.jointType[j]
            let d = Int(model.jointQdStart[j])
            return (type == SteelJointType.revolute.rawValue || type == SteelJointType.prismatic.rawValue)
                && (model.limitLower[d].isFinite || model.limitUpper[d].isFinite)
        }
        hasJointSolverRows = hasJointPositionLimits || (0..<model.jointCount).contains { j in
            let type = model.jointType[j]
            guard type == SteelJointType.revolute.rawValue
                || type == SteelJointType.prismatic.rawValue else { return false }
            let d = Int(model.jointQdStart[j])
            let velocityLimit = model.velocityLimit[d]
            let effort = model.effortLimit[d]
            return (velocityLimit.isFinite && velocityLimit > 0)
                || (effort.isFinite && effort > 0
                    && (model.targetKe[d] > 0 || model.targetKd[d] > 0))
        }
        self.contactStorage = contactStorage
        self.options = options
        self.solveMode = solveMode
        self.capacity = capacity
        bodyHasResponseDof = model.bodyHasResponseDof
        coloredFreeRigidOnly = model.closureBodyA.isEmpty
            && (0..<model.articulationCount).allSatisfy { art in
                // A fully anchored welded assembly has no response to
                // propagate, so it cannot couple independent moving bodies.
                model.articulationDofCount[art] == 0
                    || model.articulationRootIsFree[art] != 0
                    && model.articulationJointStart[art + 1]
                        - model.articulationJointStart[art] == 1
            }
        gravity = model.gravity
        externalPairCapacity = model.contactBodyOfShape.isEmpty
            ? 0 : capacity.maxContactPairsPerWorld * model.worldCount
        guard let dev = device ?? MTLCreateSystemDefaultDevice() else {
            throw NSError(domain: "Steel", code: 1,
                          userInfo: [NSLocalizedDescriptionKey: "no Metal device"])
        }
        // The serial kernel declares this threadgroup argument even when
        // no closure row is active. Metal validation requires its binding.
        let closureScratchBytes = 48 * 4
        let worldDofLimit = max(
            (dev.maxThreadgroupMemoryLength - closureScratchBytes)
                / MemoryLayout<Float>.stride,
            0)
        let worldDofs = model.dofCount / max(model.worldCount, 1)
        let colored = solveMode == .colored && model.bodyCount > model.worldCount
        guard colored || articulatedContactResponse == .propagation
                || worldDofs <= worldDofLimit else {
            throw SteelMetalModelError.worldDofs(
                count: worldDofs, limit: worldDofLimit)
        }
        self.device = dev
        queue = dev.makeCommandQueue()!

        let useContactTrees = steelSupportsContactTreeLayout(model)
        let hasBreakableClosures = model.closureFracture.contains(where: \.isFinite)
        let hasClosureRotors = model.closureArmature.contains { $0 > 0 } || model.closureDamping.contains { $0 > 0 }
        let dynamicsBlockDofs = rowBlockDofs
        let dynamicsWorldDofs = serialWorldDofs
        let linkedEligibility = SteelLinkedFlow.eligibility(model)
        let dynamicsCentroidal = hasCentroidalTranslation
        func dynamicsLibrary(cooperative: Bool) throws -> MTLLibrary {
            try Self.makeLibrary(
                device: dev, maxRows: capacity.maxRowsPerWorld,
                blockDofs: dynamicsBlockDofs, serialWorldDofs: dynamicsWorldDofs,
                hasBreakableClosures: hasBreakableClosures,
                hasScaledGravity: model.bodyGravityScale.contains { $0 != 1 },
                hasClosureRotors: hasClosureRotors,
                hasKinematicRotation: !model.kinematicRotations.isEmpty,
                hasFreeRotationFlow: model.freeRotationFlows.contains(true),
                hasCentroidalTranslation: dynamicsCentroidal, hasLinkedFlow: linkedEligibility.contains(true), hasContactTree: useContactTrees, cooperativeDynamics: cooperative,
                hasPassiveMaterial: model.passiveStiffness.contains { $0 > 0 } || model.passiveDamping.contains { $0 > 0 },
                hasPropagation: articulatedContactResponse == .propagation)
        }
        let library = try dynamicsLibrary(cooperative: false)
        // Parallel columns repay synchronization for wide articulated latency
        // workloads. Keep serial training and narrow rigid worlds unchanged.
        let cooperativeScratchBytes = (rowBlockDofs * rowBlockDofs + 4 * rowBlockDofs) * 4
        if rowBlockDofs > 16 && cooperativeScratchBytes <= dev.maxThreadgroupMemoryLength {
            let cooperativeLibrary = try dynamicsLibrary(cooperative: true)
            let candidate = try dev.makeLabeledPipeline(
                cooperativeLibrary.makeFunction(name: "steel_dynamics")!, variant: "cooperative")
            // Shader validation can add scratch beyond the declared arrays.
            // Use the actual pipeline footprint; retain the scalar fallback.
            cooperativeDynamics = candidate.staticThreadgroupMemoryLength
                <= dev.maxThreadgroupMemoryLength ? candidate : nil
        } else {
            cooperativeDynamics = nil
        }
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try dev.makeLabeledPipeline(library.makeFunction(name: name)!)
        }
        contactTrees = useContactTrees ? try pipeline("steel_contact_trees") : nil
        deviceContactParams = try pipeline("steel_device_contact_params")
        publishMotion = try pipeline("steel_publish_motion")
        dynamics = try pipeline("steel_dynamics")
        contacts = try pipeline("steel_contacts")
        contactsCaptureLocal = try pipeline("steel_contacts_capture_local")
        contactsRefresh = try pipeline("steel_contacts_refresh")
        externalContacts = try pipeline("steel_external_contacts")
        func rowPipeline(_ parallel: Bool) throws -> MTLComputePipelineState {
            let constants = MTLFunctionConstantValues()
            var value = parallel
            constants.setConstantValue(&value, type: .bool, index: 2)
            return try dev.makeLabeledPipeline(
                library.makeFunction(name: "steel_build_rows", constantValues: constants), variant: parallel ? "parallel" : nil)
        }
        buildRows = try rowPipeline(false)
        let hasParallelClosureWork = model.closureBodyA.count > model.worldCount
        reserveClosureRows = hasParallelClosureWork ? try rowPipeline(true) : nil
        fillClosureRows = hasParallelClosureWork ? try pipeline("steel_build_closure_rows") : nil
        pairCountK = try pipeline("steel_pair_count")
        pairScanK = try pipeline("steel_pair_scan")
        pairFillK = try pipeline("steel_pair_fill")
        frictionPatchFillK = try pipeline("steel_friction_patch_fill")
        frictionPatchFinishK = try pipeline("steel_friction_patch_finish")
        response = try pipeline("steel_response")
        prepareClosures = try pipeline("steel_prepare_closures")
        colorBodyUnits = try pipeline("steel_color_body_units")
        colorRoots = try pipeline("steel_color_roots")
        colorSurvivors = try pipeline("steel_color_survivors")
        colorGreedy = try pipeline("steel_color_greedy")
        orderOverflow = try pipeline("steel_order_overflow")
        colorPrefix = try pipeline("steel_color_prefix")
        colorBodyScatter = try pipeline("steel_color_body_scatter")
        precoloredMeta = try pipeline("steel_precolored_meta")
        precoloredCount = try pipeline("steel_precolored_count")
        precoloredScatter = try pipeline("steel_precolored_scatter")
        velocityRhs = try pipeline("steel_velocity_rhs")
        gsSolve = try pipeline("steel_gs_solve")
        func contactPipeline(batched: Bool) throws -> MTLComputePipelineState {
            let constants = MTLFunctionConstantValues()
            var value = batched
            constants.setConstantValue(&value, type: .bool, index: 3)
            return try dev.makeLabeledPipeline(
                library.makeFunction(name: "steel_gs_solve_contact_units", constantValues: constants), variant: batched ? "tail" : nil)
        }
        gsSolveContactUnits = try contactPipeline(batched: false)
        gsSolveContactTail = try contactPipeline(batched: true)
        func pairPipeline(batched: Bool) throws -> MTLComputePipelineState {
            let constants = MTLFunctionConstantValues()
            var value = batched
            constants.setConstantValue(&value, type: .bool, index: 3)
            return try dev.makeLabeledPipeline(
                library.makeFunction(name: "steel_gs_solve_contact_pairs", constantValues: constants), variant: batched ? "tail" : nil)
        }
        gsSolveContactPairs = try pairPipeline(batched: false)
        gsSolveContactPairsTail = try pairPipeline(batched: true)
        gsSolveContactOverflow = try pipeline("steel_gs_solve_contact_overflow")
        gsSolveGeneralized = try pipeline("steel_gs_solve_generalized")
        gsSolveClosures = try pipeline("steel_gs_solve_closures")
        copyDofs = try pipeline("steel_copy_dofs")
        integrate = try pipeline("steel_integrate")
        warmSeed = try pipeline("steel_warm_seed")
        warmApplyGeneralizedPrefix = try pipeline(
            "steel_warm_apply_generalized_prefix")
        warmApplyGeneralizedRows = try pipeline(
            "steel_warm_apply_generalized_rows")
        warmClearActiveHistory = try pipeline(
            "steel_warm_clear_active_history")
        warmStoreK = try pipeline("steel_warm_store")
        fractureK = hasBreakableClosures
            ? try pipeline("steel_fracture_closures") : nil
        fillZero = try pipeline("steel_fill_zero")

        func makeBuf<T>(_ data: [T]) -> MTLBuffer {
            let byteCount = data.count * MemoryLayout<T>.stride
            let buffer = dev.makeBuffer(length: max(byteCount, 16),
                                        options: .storageModeShared)!
            memset(buffer.contents(), 0, buffer.length)
            if byteCount > 0 {
                data.withUnsafeBytes {
                    buffer.contents().copyMemory(
                        from: $0.baseAddress!, byteCount: byteCount)
                }
            }
            return buffer
        }
        func makeZeros(count: Int, stride: Int) -> MTLBuffer {
            let buffer = dev.makeBuffer(length: max(count * stride, 16),
                                        options: .storageModeShared)!
            memset(buffer.contents(), 0, buffer.length)
            return buffer
        }

        // ── Model topology ──────────────────────────────────────────────
        bModel["artJointStart"] = makeBuf(model.articulationJointStart)
        bModel["artDofStart"] = makeBuf(model.articulationDofStart)
        bModel["artDofCount"] = makeBuf(model.articulationDofCount)
        bModel["artWorld"] = makeBuf(model.articulationWorld)
        let freeFlow = model.freeRotationFlows
        let centroidalFlow = model.centroidalTranslationFlows
        let rootFlags = model.articulationRootIsFree.enumerated().map {
            $0.element | (freeFlow[$0.offset] ? 2 : 0) | (centroidalFlow[$0.offset] ? 4 : 0)
                | (linkedEligibility[$0.offset] ? 8 : 0)
        }
        bModel["artRootIsFree"] = makeBuf(rootFlags)
        bModel["jointType"] = makeBuf(model.jointType)
        bModel["jointParent"] = makeBuf(model.jointParent)
        bModel["jointChild"] = makeBuf(model.jointChild)
        bModel["jointAncestor"] = makeBuf(model.jointAncestor)
        bModel["jointQStart"] = makeBuf(model.jointQStart)
        bModel["jointQdStart"] = makeBuf(model.jointQdStart)
        bModel["jointArticulation"] = makeBuf(model.jointArticulation)
        func xformArray(_ ts: [Transform]) -> [XFormGPU] {
            ts.map {
                XFormGPU(p: SIMD4($0.position, 0),
                         q: SIMD4($0.rotation.imag, $0.rotation.real))
            }
        }
        bModel["jointXp"] = makeBuf(xformArray(model.jointXp))
        bModel["jointXc"] = makeBuf(xformArray(model.jointXc))
        bModel["jointAxis"] = makeBuf(model.jointAxis.map { SIMD4($0, 0) })
        bModel["bodyMass"] = makeBuf(model.bodyMass)
        // Use the existing float4's spare component: no additional binding,
        // allocation or dispatch for per-body gravity.
        bModel["bodyInertia"] = makeBuf(zip(model.bodyInertia, model.bodyGravityScale).map {
            SIMD4($0.0, $0.1)
        })
        bModel["bodyCom"] = makeBuf(model.bodyCom.map { SIMD4($0, 0) })
        bModel["bodyFriction"] = makeBuf(model.bodyFriction)
        bModel["bodyRadius"] = makeBuf(model.bodyShape.map { shape -> Float in
            switch shape {
            case .none: return 0
            case .sphere(let r): return r
            case .box(let h): return simd_length(h)
            case .capsule(let r, let hl): return r + hl
            }
        })
        bModel["bodyRestitution"] = makeBuf(model.bodyRestitution)
        bModel["bodyAngularFriction"] = makeBuf(model.bodyAngularFriction)
        bModel["staticAngularFriction"] = makeBuf((0..<max(model.staticShapes.count, 1)).map {
            $0 < model.staticAngularFriction.count ? model.staticAngularFriction[$0] : SIMD2<Float>.zero
        })

        func encodeShape(_ s: SteelShape) -> (Int32, SIMD4<Float>) {
            switch s {
            case .none: return (0, .zero)
            case .sphere(let r): return (1, SIMD4(r, 0, 0, 0))
            case .box(let h): return (2, SIMD4(h, 0))
            case .capsule(let r, let hl): return (3, SIMD4(r, hl, 0, 0))
            }
        }
        var shapeType = [Int32](); var shapeSize = [SIMD4<Float>]()
        for s in model.bodyShape {
            let (t, sz) = encodeShape(s)
            shapeType.append(t); shapeSize.append(sz)
        }
        bModel["bodyShapeType"] = makeBuf(shapeType)
        bModel["bodyShapeSize"] = makeBuf(shapeSize)
        var stShapeType = [Int32](); var stShapeSize = [SIMD4<Float>]()
        var stPose = [XFormGPU]()
        for (i, s) in model.staticShapes.enumerated() {
            let (t, sz) = encodeShape(s)
            stShapeType.append(t); stShapeSize.append(sz)
            stPose.append(XFormGPU(
                p: SIMD4(model.staticPoses[i].position, 0),
                q: SIMD4(model.staticPoses[i].rotation.imag,
                         model.staticPoses[i].rotation.real)))
        }
        if stShapeType.isEmpty {
            stShapeType.append(0); stShapeSize.append(.zero)
            stPose.append(XFormGPU(p: .zero, q: SIMD4(0, 0, 0, 1)))
        }
        bModel["staticShapeType"] = makeBuf(stShapeType)
        bModel["staticShapeSize"] = makeBuf(stShapeSize)
        bModel["staticPose"] = makeBuf(stPose)
        bModel["staticFriction"] = makeBuf(model.staticFriction.isEmpty
            ? [Float(0.8)] : model.staticFriction)
        bModel["staticRestitution"] = makeBuf(model.staticRestitution.isEmpty
            ? [Float(0)] : model.staticRestitution)
        // body → owning joint (1:1 by construction).
        bModel["bodyJoint"] = makeBuf((0..<model.bodyCount).map { Int32($0) })

        // Cholesky storage offsets per articulation.
        var lStart = [Int32](); var acc: Int32 = 0
        for a in 0..<model.articulationCount {
            lStart.append(acc)
            let n = model.articulationDofCount[a]
            acc += n * n
        }
        bModel["artLStart"] = makeBuf(lStart)

        // Packed topology + dof-parameter buffers for the fused dynamics
        // kernel (Metal caps buffer bind slots at 31).
        var topo: [Int32] = []
        topo += model.articulationJointStart
        topo += model.articulationDofStart
        topo += model.articulationDofCount
        topo += rootFlags
        topo += model.jointType
        topo += model.jointParent
        topo += model.jointChild
        topo += model.jointAncestor
        topo += model.jointQStart
        topo += model.jointQdStart
        topo += lStart
        bModel["topo"] = makeBuf(topo)
        var dofParams: [Float] = []
        dofParams += model.armature
        dofParams += model.targetKe
        dofParams += model.targetKd
        dofParams += model.effortLimit
        dofParams += model.velocityLimit
        dofParams += model.limitLower
        dofParams += model.limitUpper
        dofParams += model.passiveStiffness
        dofParams += model.passiveDamping
        dofParams += model.jointFriction
        bModel["dofParams"] = makeBuf(dofParams)

        // Loop closures (identityBase points into the warm store past the
        // contact-pair region).
        struct ClosureGPU { var meta: SIMD4<Int32>
                            var rA: SIMD4<Float>
                            var rB: SIMD4<Float>
                            var restRotation: SIMD4<Float>
                            /// threshold, include-linear, broken, armature
                            var fracture: SIMD4<Float>
                            /// Relative velocity the rest pose moves at; `w`
                            /// carries the compiled "starts released" flag, so
                            /// a device-side world reset re-arms only closures
                            /// that were authored, never a reserved slot.
                            var targetLinear: SIMD4<Float>
                            var targetAngular: SIMD4<Float> }
        var closuresGPU: [ClosureGPU] = []
        for c in 0..<model.closureBodyA.count {
            let released: Float = c < model.closureStartsReleased.count
                && model.closureStartsReleased[c] != 0 ? 1 : 0
            closuresGPU.append(ClosureGPU(
                meta: SIMD4(model.closureBodyA[c], model.closureBodyB[c],
                            model.closureLockRotation[c],
                            Int32(0)),
                rA: SIMD4(model.closureRA[c], model.closureDamping[c]),
                rB: SIMD4(model.closureRB[c], 0),
                restRotation: model.closureRestRotation[c].vector,
                fracture: SIMD4(
                    model.closureFracture[c].isFinite
                        ? model.closureFracture[c] : -1,
                    model.closureFractureLinear[c] != 0 ? 1 : 0, released,
                    model.closureArmature[c]),
                targetLinear: SIMD4(0, 0, 0, released), targetAngular: .zero))
        }
        bModel["closures"] = makeBuf(closuresGPU.isEmpty
            ? [ClosureGPU(meta: .zero, rA: .zero, rB: .zero,
                          restRotation: SIMD4(0, 0, 0, 1),
                          fracture: SIMD4(-1, 0, 0, 0),
                          targetLinear: .zero, targetAngular: .zero)]
            : closuresGPU)
        bModel["closureWorldStart"] = makeBuf(model.closureWorldStart)

        // World CSRs: joints, articulations, pairs.
        var worldJointStart = [Int32](repeating: 0, count: model.worldCount + 1)
        // Joints/articulations are laid out world-contiguously by the builder.
        for a in 0..<model.articulationCount {
            let jCount = model.articulationJointStart[a + 1] - model.articulationJointStart[a]
            worldJointStart[Int(model.articulationWorld[a]) + 1] += jCount
        }
        for w in 0..<model.worldCount {
            worldJointStart[w + 1] += worldJointStart[w]
        }
        bModel["worldJointStart"] = makeBuf(worldJointStart)

        let pairs = steelInternalPairs(model: model, response: bodyHasResponseDof,
                                      storage: contactStorage)
        let pairA = pairs.a, pairB = pairs.b
        let worldPairStart = pairs.worldStart
        pairCount = pairA.count
        warmPairCapacity = max(pairCount, externalPairCapacity)
        // Patch closure identity bases now that the pair count is known.
        if !model.closureBodyA.isEmpty {
            let base = Int32(warmPairCapacity * SteelWarmLayout.rowsPerPair)
            let ptr = bModel["closures"]!.contents()
                .assumingMemoryBound(to: SIMD4<Int32>.self)
            for c in 0..<model.closureBodyA.count {
                // stride of ClosureGPU = 5 x 16B; meta is the first field.
                ptr[c * SteelMetalSolver.closureWords].w = base + Int32(c * 6)
            }
        }
        bModel["pairBodyA"] = makeBuf(pairA)
        bModel["pairBodyB"] = makeBuf(pairB)
        bModel["pairIdentity"] = makeBuf(
            (0..<max(pairA.count, 1)).map(Int32.init))
        bModel["pairContactSlot"] = makeBuf(
            (0..<max(pairA.count, 1)).flatMap { _ in
                (0..<Self.slotsPerPair).map(Int32.init)
            })
        bModel["worldPairStart"] = makeBuf(worldPairStart)
        var pairWorldHost = [Int32](repeating: 0, count: max(pairA.count, 1))
        for w in 0..<model.worldCount {
            for p in Int(worldPairStart[w])..<Int(worldPairStart[w + 1]) {
                pairWorldHost[p] = Int32(w)
            }
        }
        bModel["pairWorld"] = makeBuf(pairWorldHost)

        // ── State + work buffers ────────────────────────────────────────
        bQ = makeBuf(model.initialQ)
        bQd = makeBuf(model.initialQd)
        bControls = makeZeros(count: model.dofCount * 3, stride: 4)
        bBodyQ = makeZeros(count: model.bodyCount, stride: 32)
        bBodyComWorld = makeZeros(count: model.bodyCount, stride: 16)
        bArtOrigin = makeZeros(count: model.articulationCount, stride: 16)
        bJointS = makeZeros(count: model.dofCount * 6, stride: 4)
        bCentroidalBias = makeZeros(count: hasCentroidalTranslation
            ? model.articulationCount : 1, stride: 16)
        bBodyIs = makeZeros(count: model.bodyCount * 16, stride: 4)
        bBodySpeed = makeZeros(count: model.bodyCount, stride: 4)
        bClosureMotion = hasClosureRotors
            ? makeZeros(count: model.bodyCount * 2, stride: 16) : nil
        bRunDiagnostics = makeZeros(count: model.worldCount * 4, stride: 4)
        bArtAsleep = makeZeros(count: max(model.articulationCount, 1), stride: 1)
        bSweepResidual = makeZeros(count: model.worldCount * 2 + 2, stride: 4)
        let pairWorkCapacity = max(warmPairCapacity, 1)
        bPairRowCount = makeZeros(count: pairWorkCapacity, stride: 4)
        bPairRowOffset = makeZeros(count: pairWorkCapacity, stride: 4)
        bPairWrench = makeZeros(count: pairWorkCapacity, stride: 1)
        bPatchSupport = makeZeros(
            count: pairWorkCapacity * Self.slotsPerPair, stride: 8)
        bPatchFrictionAnchor = makeZeros(
            count: pairWorkCapacity, stride: Self.patchFrictionAnchorStride)
        bFrictionPatches = makeZeros(
            count: options.frictionModel == .newtonFixedNormal ? pairWorkCapacity : 1,
            stride: Self.frictionPatchPairStride)
        bQdWork = makeZeros(count: model.dofCount, stride: 4)
        bVHat = makeZeros(count: model.dofCount, stride: 4)
        bVOut = makeZeros(count: model.dofCount, stride: 4)
        bVSnap = makeZeros(count: model.dofCount, stride: 4)
        bL = makeZeros(count: Int(acc), stride: 4)
        let rowsTotal = model.worldCount * capacity.maxRowsPerWorld
        let treeNodes = model.articulationCount/model.worldCount+1
        bTreeValues = makeZeros(count: useContactTrees ? model.worldCount*(12*treeNodes+capacity.maxRowsPerWorld):1,stride:4)
        bTreeGraph = makeZeros(count: useContactTrees ? model.worldCount*(5*treeNodes+5*(capacity.maxRowsPerWorld/3)):1,stride:4)
        bTreeRows = makeZeros(count: useContactTrees ? rowsTotal:1,stride:4)
        bRowJ = makeZeros(count: rowsTotal * rowStride, stride: 4)
        bRowY = makeZeros(count: rowsTotal * rowStride, stride: 4)
        bRowBlockMeta = makeZeros(count: rowsTotal * 8, stride: 4)
        // These large buffers serve only the colored schedule. Allocate on
        // first use so changing solveMode remains supported without paying
        // the storage/bandwidth cost in serial workloads.
        let coloredPlaceholder = makeZeros(count: 1, stride: 4)
        bBodyRowJ = coloredPlaceholder
        bWarmStore = makeZeros(count: pairWorkCapacity
                                   * SteelWarmLayout.rowsPerPair
                                   + model.closureBodyA.count * 6,
                               stride: 4)
        var dofArt = [Int32](repeating: 0, count: max(model.dofCount, 1))
        for a in 0..<model.articulationCount {
            let s0 = Int(model.articulationDofStart[a])
            let s1 = s0 + Int(model.articulationDofCount[a])
            for d in s0..<s1 { dofArt[d] = Int32(a) }
        }
        bModel["dofArticulation"] = makeBuf(dofArt)
        bRowPhi = makeZeros(count: rowsTotal, stride: 4)
        bRowMu = makeZeros(count: rowsTotal, stride: 4)
        bRowRest = makeZeros(count: rowsTotal, stride: 4)
        bRowTargetVel = makeZeros(count: rowsTotal, stride: 4)
        bRowDiag = makeZeros(count: rowsTotal, stride: 4)
        bClosureRowStart = makeZeros(count: model.closureBodyA.count, stride: 8)
        bClosureFactors = makeZeros(count: model.closureBodyA.count * 36, stride: 4)
        if !model.closureBodyA.isEmpty {
            bModel["closureWaveOrder"] = makeBuf(closureSchedule.order)
            bModel["closureWaveStart"] = makeBuf(closureSchedule.waveStart)
            bModel["closureWorldWaveStart"] = makeBuf(closureSchedule.worldWaveStart)
        }
        bRowRhs = makeZeros(count: rowsTotal, stride: 4)
        bRowRhsU = makeZeros(count: rowsTotal, stride: 4)
        // Base plane: flags and existing block cross terms. Second plane:
        // tangent/spin response terms and incoming slip for stopping events.
        bRowSolveAux = makeZeros(count: rowsTotal * 2, stride: 4)
        bPositionLambda = makeZeros(count: rowsTotal, stride: 4)
        bRowLambda = makeZeros(count: rowsTotal, stride: 4)
        bRowType = makeZeros(count: rowsTotal, stride: 4)
        bRowParent = makeZeros(count: rowsTotal, stride: 4)
        bRowColor = makeZeros(count: rowsTotal, stride: 4)
        bColorMeta = makeZeros(count: model.worldCount * 5, stride: 4)
        bColorCounts = makeZeros(count: Self.colorBucketCount, stride: 4)
        bColorOffsets = makeZeros(count: Self.colorOffsetStride, stride: 4)
        bColorCursors = makeZeros(count: Self.colorBucketCount, stride: 4)
        bColorRoots = makeZeros(count: rowsTotal, stride: 4)
        // Packed (world,row) for every unit, globally bucketed by color.
        bColorUnits = coloredPlaceholder
        // MTLDispatchThreadgroupsIndirectArguments is three UInt32 values.
        bColorDispatchArgs = makeZeros(
            count: Self.colorBucketCount, stride: 12)
        // One mask holds the bounded parallel wave set. Higher-degree units
        // enter the explicit serial overflow bucket.
        bArtColorMask = makeZeros(
            count: model.articulationCount, stride: 8)
        // Per-world slices: emitted rows, demanded rows, impacts, contact correction.
        bRowCount = makeZeros(count: model.worldCount * 4, stride: 4)
        bStaged = makeZeros(count: pairWorkCapacity,
            stride: 64 * Self.slotsPerPair + (model.kinematicRotations.isEmpty ? 0 : 64))
        if !model.kinematicRotations.isEmpty {
            let motion = model.contactBodyOfShape.indices.map { model.surfaceRotation(shape: $0) }
            bKinematicShapeMotion = makeBuf(motion)
        }
        bIdentityColor = makeBuf([Int32](repeating: -1,
            count: max(warmPairCapacity, 1) * SteelWarmLayout.rowsPerPair / SteelWarmLayout.rowsPerContact))
        bExternalRecords = makeZeros(
            count: max(externalPairCapacity, 1) * Self.slotsPerPair,
            stride: MemoryLayout<RigidContactRecord>.stride)
        bExternalMaterials = makeZeros(
            count: max(externalPairCapacity, 1) * Self.slotsPerPair,
            stride: MemoryLayout<RigidContactMaterial>.stride)
        bExternalPairContactCount = makeZeros(
            count: max(externalPairCapacity, 1), stride: 4)
        bExternalPairBodyA = makeZeros(
            count: max(externalPairCapacity, 1), stride: 4)
        bExternalPairBodyB = makeZeros(
            count: max(externalPairCapacity, 1), stride: 4)
        bExternalPairWorld = makeZeros(
            count: max(externalPairCapacity, 1), stride: 4)
        bExternalPairIdentity = makeZeros(
            count: max(externalPairCapacity, 1), stride: 4)
        bExternalSourcePair = makeZeros(
            count: max(externalPairCapacity, 1), stride: 4)
        bExternalContactSlot = makeZeros(
            count: max(externalPairCapacity, 1) * Self.slotsPerPair,
            stride: 4)
        bInvalidExternalContact = makeZeros(count: 1, stride: 4)
        bExternalWorldPairStart = makeZeros(
            count: model.worldCount + 1, stride: 4)
        externalFeatureSlots = Array(repeating: SteelContactFeatureSlots(),
                                     count: externalPairCapacity)
        externalPairKeyByIdentity = Array(
            repeating: nil, count: externalPairCapacity)
        externalActiveIdentities.removeAll(keepingCapacity: true)
        externalReservedIdentities = Array(repeating: false, count: externalPairCapacity)
        if linkedEligibility.contains(true) { linkedFlow = try SteelLinkedFlow(self) }
        if articulatedContactResponse == .propagation {
            // Body ids of every contact row, as the colored schedule records them.
            let rows = model.worldCount * capacity.maxRowsPerWorld
            guard let jacobians = dev.makeBuffer(length: max(rows * rowStride * 4, 16),
                                                 options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(
                    name: "body row Jacobians", bytes: rows * rowStride * 4)
            }
            memset(jacobians.contents(), 0, jacobians.length)
            bBodyRowJ = jacobians
            propagation = try SteelMetalPropagation(
                library: library, device: dev, model: model, maxRows: maxRows,
                rowStride: rowStride, blockDofs: rowBlockDofs, factorFloats: Int(acc))
        }
    }

    private static func propagationSource() throws -> String {
        "\n" + (try SteelShaderResources.source("steel_propagation"))
    }

    static func makeLibrary(device: MTLDevice, maxRows: Int = 64,
                            blockDofs: Int = 32, serialWorldDofs: Int = 0,
                            hasBreakableClosures: Bool = false,
                            hasScaledGravity: Bool = false,
                            hasClosureRotors: Bool = false,
                            hasKinematicRotation: Bool = false,
                            hasFreeRotationFlow: Bool = false,
                            hasCentroidalTranslation: Bool = false,
                            hasLinkedFlow: Bool = false,
                            hasContactTree: Bool = false,
                            cooperativeDynamics: Bool = false,
                            hasPassiveMaterial: Bool = false,
                            hasPropagation: Bool = false) throws -> MTLLibrary {
        // Compile the production entry point explicitly. Standalone research
        // kernels in the resource bundle have their own function constants
        // and must never be concatenated into the release library.
        let source = "#define STEEL_COOPERATIVE_DYNAMICS \(cooperativeDynamics ? 1 : 0)\n"
            + "#define STEEL_HAS_PASSIVE_MATERIAL \(hasPassiveMaterial ? 1 : 0)\n"
            + "#define STEEL_MAX_ROWS \(maxRows)\n"
            + "#define STEEL_MAX_COLORS \(maxColoredWaves)\n"
            + "#define STEEL_BLOCK_DOFS \(blockDofs)\n"
            + "#define STEEL_SERIAL_WORLD_DOFS \(serialWorldDofs)\n"
            + "#define STEEL_HAS_BREAKABLE_CLOSURES "
            + (hasBreakableClosures ? "1\n" : "0\n")
            + "#define STEEL_HAS_SCALED_GRAVITY "
            + (hasScaledGravity ? "1\n" : "0\n")
            + "#define STEEL_HAS_KINEMATIC_ROTATION "
            + (hasKinematicRotation ? "1\n" : "0\n")
            + "#define STEEL_HAS_CLOSURE_ROTORS "
            + (hasClosureRotors ? "1\n" : "0\n")
            + "#define STEEL_HAS_FREE_ROTATION_FLOW "
            + (hasFreeRotationFlow ? "1\n" : "0\n")
            + "#define STEEL_HAS_CENTROIDAL_TRANSLATION "
            + (hasCentroidalTranslation ? "1\n" : "0\n")
            + "#define STEEL_HAS_LINKED_FLOW " + (hasLinkedFlow ? "1\n" : "0\n")
            + "#define STEEL_HAS_CONTACT_TREE " + (hasContactTree ? "1\n" : "0\n")
            + (try SteelShaderResources.source("steel"))
            + (hasPropagation ? try propagationSource() : "")
        let options = MTLCompileOptions()
        if #available(macOS 15.0, *) {
            options.mathMode = .fast
        } else {
            options.fastMathEnabled = true
        }
        return try SteelShaderResources.library(device: device, source: source, options: options)
    }

    func params(dt: Float, velocityPass: Bool,
                pairCount pairCountOverride: Int? = nil) -> Params {
        var p = Params()
        let budget = options.iterationBudget
        p.worldCount = UInt32(model.worldCount)
        p.articulationCount = UInt32(model.articulationCount)
        p.bodyCount = UInt32(model.bodyCount)
        p.jointCount = UInt32(model.jointCount)
        p.dofCount = UInt32(model.dofCount)
        p.pairCount = UInt32(pairCountOverride ?? pairCount)
        p.dt = dt
        p.gravityX = gravity.x
        p.gravityY = gravity.y
        p.gravityZ = gravity.z
        p.beta = options.beta
        p.cfm = options.cfm
        p.omega = options.omega
        p.angularDamping = max(options.angularDamping, 0)
        p.linearDamping = max(model.authoredLinearDamping, 0)
        p.jointAngularDamping = max(model.authoredAngularDamping, 0)
        p.restitutionThreshold = options.restitutionVelocityThreshold
        p.velLimitActivationFraction = options.velocityLimitActivationFraction
        p.closureMaxRecovery = options.closureMaxRecoveryVelocity
        p.closureComplianceSoft = options.closureComplianceSoft
        p.closureSingularDiag = options.closureSingularDiag
        p.closureExtraIters = UInt32(
            budget.closureIterationsPerIteration)
        p.patchWrench = usesPatchWrenches ? 1 : 0
        p.propagation = articulatedContactResponse == .propagation ? 1 : 0
        p.massLoad = max(options.massMatrixRelativeLoad, 0)
        p.impactTargets = options.impactModel == .analyticTargets ? 1 : 0
        p.limitGap = options.jointLimitActivationGap
        p.limitSpeedScale = options.jointLimitActivationSpeedScale
        p.newtonFriction = options.frictionModel != .newtonFixedNormal ? 0
            : (options.frictionAnchorBeta > 0 && options.frictionEnabled ? 2 : 1)
        p.frictionAnchorBeta = options.frictionAnchorBeta
        p.frictionCombine = UInt32(options.frictionCombine.rawValue)
        p.restitutionCombine = UInt32(options.restitutionCombine.rawValue)
        p.newtonIntegrator = options.integrator == .semiImplicitEuler ? 1 : 0
        p.groundTorsional = model.groundAngularFriction.x
        p.groundRolling = model.groundAngularFriction.y
        p.freeRigidTorsional = options.freeRigidTorsionalFriction ?? -1
        p.freeRigidRolling = options.freeRigidRollingFriction ?? -1
        p.contactSharedAnchor = options.contactSharedAnchor ? 1 : 0
        p.contactFrictionSharedAnchor = options.contactFrictionSharedAnchor ? 1 : 0
        p.contactRegularization = options.sanitizedContactRegularization
        p.residualTolerance = max(0, options.sweepResidualTolerance)
        p.contactMargin = options.contactMargin
        p.contactSpecScale = options.contactSpeculativeScale
        p.iterations = UInt32(budget.positionIterations)
        p.velocityIterations = UInt32(budget.velocityIterations)
        p.frictionEnabled = options.frictionEnabled ? 1 : 0
        p.staticFrictionMaxRecovery = options.staticFrictionMaxRecoveryVelocity
        p.stepIndex = UInt32(truncatingIfNeeded: stepCounter + 1)
        p.velocityPass = velocityPass ? 1 : 0
        p.maxDepenetrationVelocity = options.maxDepenetrationVelocity
        p.closureCompliance = options.closureCompliance
        p.groundFriction = model.groundFriction
        p.groundRestitution = model.groundRestitution
        p.colored = usesColoredSchedule ? 1 : 0
        return p
    }

    /// Validate coordinates and controls before changing buffers or history.
    /// Throws for non-finite values, wrong layout or nonunit quaternions.
    public func uploadChecked(_ state: SteelState,
                              resetSolverHistory: Bool = false) throws {
        try state.validateInput(for: model)
        upload(state, resetSolverHistory: resetSolverHistory)
    }

    /// Trusted-state upload. Use `uploadChecked` at an untrusted state boundary;
    /// invalid layout is a programming error in this compatibility API.
    public func upload(_ state: SteelState,
                       resetSolverHistory: Bool = false) {
        state.preconditionLayout(for: model)
        invalidateMassMatrix()
        if resetSolverHistory { resetHistory() }
        func copy(_ data: [Float], to buffer: MTLBuffer,
                  floatOffset: Int = 0) {
            data.withUnsafeBytes { bytes in
                guard bytes.count > 0 else { return }
                precondition(floatOffset * MemoryLayout<Float>.stride
                             + bytes.count <= buffer.length)
                buffer.contents().advanced(
                    by: floatOffset * MemoryLayout<Float>.stride)
                    .copyMemory(from: bytes.baseAddress!,
                                byteCount: bytes.count)
            }
        }
        simulationTime = state.time
        copy(state.q, to: bQ)
        copy(state.qd, to: bQd)
        copy(state.targetPos, to: bControls)
        copy(state.targetVel, to: bControls,
             floatOffset: model.dofCount)
        copy(state.appliedTau, to: bControls,
             floatOffset: 2 * model.dofCount)
    }

    /// Clear persistent warm starts, anchors, and external-pair identities
    /// without recompiling the model or reallocating Metal resources.
    public func resetHistory() {
        linkedFlow?.reset()
        invalidateMassMatrix()
        for buffer in [bWarmStore, bPositionLambda, bRowLambda,
                       bPatchFrictionAnchor, bFrictionPatches] {
            memset(buffer.contents(), 0, buffer.length)
        }
        if contactStorage == .compatible {
            memset(bStaged.contents(), 0, bStaged.length)
        }
        let closureData = bModel["closures"]!.contents()
            .assumingMemoryBound(to: SIMD4<Float>.self)
        for c in 0..<model.closureBodyA.count {
            // A slot compiled released stays released: only a fractured
            // closure is re-armed here.
            closureData[c * SteelMetalSolver.closureWords + 4].z =
                closureData[c * SteelMetalSolver.closureWords + 5].w
        }
        externalPairIdentities.removeAll(keepingCapacity: true)
        externalPairKeyByIdentity = Array(
            repeating: nil, count: externalPairCapacity)
        externalActiveIdentities.removeAll(keepingCapacity: true)
        externalReservedIdentities = Array(repeating: false, count: externalPairCapacity)
        externalFeatureSlots = Array(
            repeating: SteelContactFeatureSlots(),
            count: externalPairCapacity)
        lastRunUsedExternalContacts = nil
        stepCounter = 0
    }

    /// Number of closures currently disabled: those fractured by the last
    /// completed run, plus any reserved slot the host has not bound. Closure
    /// state lives in shared storage and is valid after `run`.
    public var brokenClosureCount: Int {
        let closureData = bModel["closures"]!.contents()
            .assumingMemoryBound(to: SIMD4<Float>.self)
        return (0..<model.closureBodyA.count).reduce(0) {
            $0 + (closureData[$1 * SteelMetalSolver.closureWords + 4].z != 0 ? 1 : 0)
        }
    }

    /// Upload only the control block (targets + applied torques): drag and
    /// policy updates must not reset the device-side q/qd.
    public func uploadControls(_ state: SteelState) {
        state.preconditionLayout(for: model)
        func copy(_ values: [Float], block: Int) {
            values.withUnsafeBytes { bytes in
                guard bytes.count > 0 else { return }
                bControls.contents().advanced(
                    by: block * model.dofCount
                        * MemoryLayout<Float>.stride)
                    .copyMemory(from: bytes.baseAddress!,
                                byteCount: bytes.count)
            }
        }
        copy(state.targetPos, block: 0)
        copy(state.targetVel, block: 1)
        copy(state.appliedTau, block: 2)
    }

    /// Read q/qd back into a CPU state.
    public func download(into state: inout SteelState) {
        state.preconditionLayout(for: model)
        func read(_ buf: MTLBuffer, _ count: Int) -> [Float] {
            Array(UnsafeBufferPointer(
                start: buf.contents().assumingMemoryBound(to: Float.self),
                count: count))
        }
        state.time = simulationTime
        state.q = read(bQ, model.coordCount)
        state.qd = read(bQd, model.dofCount)
    }

    /// Discard one pair's Newton friction anchors.
    func clearFrictionPatches(pair: Int) {
        let stride = Self.frictionPatchPairStride
        guard (pair + 1) * stride <= bFrictionPatches.length else { return }
        memset(bFrictionPatches.contents().advanced(by: pair * stride), 0, stride)
    }

    private func clearPatchHistory(pair: Int) {
        let warm = bWarmStore.contents().assumingMemoryBound(to: Float.self)
        for row in SteelWarmLayout.pointRowsPerPair..<SteelWarmLayout.rowsPerPair {
            warm[pair * SteelWarmLayout.rowsPerPair + row] = 0
        }
        let stride = Self.patchFrictionAnchorStride
        memset(bPatchFrictionAnchor.contents().advanced(by: pair * stride),
               0, stride)
        clearFrictionPatches(pair: pair)
    }

    /// Both external consumers validate all feature uniqueness before this
    /// commit phase. Repeating that quadratic check here adds no protection.
    private func contactSlots(features: SIMD8<Int32>, count: Int,
                              identity: Int32) -> SIMD8<Int32> {
        let pair = Int(identity)
        let assignment = externalFeatureSlots[pair].assign(features,
                                                            count: count)
        if assignment.reset != 0 {
            let warm = bWarmStore.contents().assumingMemoryBound(to: Float.self)
            for slot in 0..<Self.slotsPerPair
                where assignment.reset & UInt8(1 << slot) != 0 {
                for row in 0..<SteelWarmLayout.rowsPerContact {
                    warm[SteelWarmLayout.point(pair: pair, slot: slot,
                                              row: row)] = 0
                }
            }
            clearPatchHistory(pair: pair)
        }
        return assignment.slots
    }

    /// Pack a deterministic contact-unit color above the persistent feature
    /// slot. Production streams already require this compact body metadata on
    /// the host, so this adds no graph copy or contact-point readback.
    private func packContactColors(
        pairA: [Int32], pairB: [Int32], counts: [Int],
        slots: inout [Int32]
    ) -> Int {
        let started = collectContactPreparationTimings ? Date.timeIntervalSinceReferenceDate : 0
        defer {
            if collectContactPreparationTimings {
                externalColoringSeconds = Date.timeIntervalSinceReferenceDate - started
            }
        }
        var articulationMasks = [UInt64](repeating: 0, count: model.articulationCount)
        // With concurrency above one, a wave may hold up to `capacity` pairs
        // per articulation; the final per-wave load becomes each pair's
        // mass-splitting factor, packed above the color for the row builder.
        // Only pair units accumulate shared velocities; wider blocks and patch
        // rows solve on the generic unit, which owns its endpoints outright.
        let capacity = usesPairUnits && !options.patchWrenchContacts && options.frictionEnabled
            ? max(1, min(16, options.concurrentContactsPerBody)) : 1
        var articulationLoad = capacity > 1
            ? [UInt8](repeating: 0, count: model.articulationCount * Self.maxColoredWaves) : []
        var pairColor = [Int](repeating: Self.maxColoredWaves, count: pairA.count)
        var pairArts = [(Int, Int)](repeating: (-1, -1), count: pairA.count)
        var waveCount = 0
        var waveUnits = [Int](repeating: 0, count: Self.maxColoredWaves)
        for pair in pairA.indices where counts[pair] > 0 {
            var color = Self.maxColoredWaves
            let a = pairA[pair] >= 0
                ? Int(model.jointArticulation[Int(pairA[pair])]) : -1
            let b = pairB[pair] >= 0
                ? Int(model.jointArticulation[Int(pairB[pair])]) : -1
            pairArts[pair] = (a, b)
            var used: UInt64 = 0
            if a >= 0 { used |= articulationMasks[a] }
            if b >= 0 { used |= articulationMasks[b] }
            // Graph colors serialize shared articulation responses,
            // not the entire transitive contact order. Reuse a free
            // color so a long low-degree graph cannot flood the tail.
            let available = ~used
            if available != 0 {
                color = available.trailingZeroBitCount
                waveCount = max(waveCount, color + 1)
                waveUnits[color] += 1
                if capacity > 1 {
                    for art in [a, b] where art >= 0 {
                        let load = art * Self.maxColoredWaves + color
                        articulationLoad[load] += 1
                        if articulationLoad[load] >= capacity {
                            articulationMasks[art] |= UInt64(1) << UInt64(color)
                        }
                    }
                } else {
                    let bit = UInt64(1) << UInt64(color)
                    if a >= 0 { articulationMasks[a] |= bit }
                    if b >= 0 { articulationMasks[b] |= bit }
                }
            }
            pairColor[pair] = color
        }
        for pair in pairA.indices {
            let color = pairColor[pair]
            var split = 0
            if capacity > 1 && color < Self.maxColoredWaves {
                let (a, b) = pairArts[pair]
                let loadA = a >= 0 ? Int(articulationLoad[a * Self.maxColoredWaves + color]) : 1
                let loadB = b >= 0 ? Int(articulationLoad[b * Self.maxColoredWaves + color]) : 1
                split = ((loadA - 1) & 0xF) | (((loadB - 1) & 0xF) << 4)
            }
            for contact in 0..<counts[pair] {
                let index = pair * Self.slotsPerPair + contact
                // All witnesses of a pair share response owners. Color the
                // pair once, independently of the contact law or regularization.
                slots[index] = (slots[index] & 0xff) | Int32(color << 8) | Int32(split << 16) | (1 << 24)
            }
        }
        // Batch only the suffix that already fits one existing workgroup
        // (eight SIMD groups, one unit each) per color. Large waves keep
        // their device-wide parallelism.
        let groups = 8
        externalColoredTailStart = waveCount
        while externalColoredTailStart > 0 && waveUnits[externalColoredTailStart - 1] <= groups {
            externalColoredTailStart -= 1
        }
        return waveCount
    }

    private func beginPairReservations() {
        for identity in externalActiveIdentities {
            externalReservedIdentities[Int(identity)] = false
        }
    }

    private func reserveExistingPair(_ key: ExternalPairKey) -> Int32 {
        guard let identity = externalPairIdentities[key] else { return -1 }
        externalReservedIdentities[Int(identity)] = true
        return identity
    }

    private func pairIdentity(for key: ExternalPairKey,
                              existing: Int32, activeCount: Int,
                              nextReusable: inout Int) throws -> Int32 {
        if existing >= 0 { return existing }
        while nextReusable < externalPairCapacity,
              externalReservedIdentities[nextReusable] {
            nextReusable += 1
        }
        guard nextReusable < externalPairCapacity else {
            throw SteelContactStreamError.pairCapacityExceeded(
                world: Int(key.world), demanded: activeCount,
                capacity: externalPairCapacity)
        }
        let reusable = nextReusable
        nextReusable += 1
        let identity = Int32(reusable)
        externalReservedIdentities[reusable] = true
        if let stale = externalPairKeyByIdentity[reusable] {
            externalPairIdentities.removeValue(forKey: stale)
        }
        externalPairIdentities[key] = identity
        externalPairKeyByIdentity[reusable] = key
        externalFeatureSlots[reusable] = SteelContactFeatureSlots()
        let warm = bWarmStore.contents().assumingMemoryBound(to: Float.self)
        let base = reusable * SteelWarmLayout.rowsPerPair
        for row in 0..<SteelWarmLayout.rowsPerPair { warm[base + row] = 0 }
        clearPatchHistory(pair: reusable)
        return identity
    }

    /// A pair that skips a producer frame must cold-start if it returns.
    /// Retiring it here lets persistence clear only active identity blocks.
    private func retireInactivePairIdentities() {
        for identity in externalActiveIdentities {
            let slot = Int(identity)
            guard !externalReservedIdentities[slot],
                  let key = externalPairKeyByIdentity[slot] else { continue }
            externalPairIdentities.removeValue(forKey: key)
            externalPairKeyByIdentity[slot] = nil
            externalFeatureSlots[slot] = SteelContactFeatureSlots()
        }
    }

    /// Built-in and externally produced pairs share the compact warm address
    /// space. Crossing that API boundary cold-starts contact history; closure
    /// history remains valid because it occupies the disjoint tail.
    private func prepareContactSourceTransition(usingExternal: Bool) {
        guard lastRunUsedExternalContacts == true, !usingExternal else {
            return
        }
        let contactBytes = warmPairCapacity * SteelWarmLayout.rowsPerPair
            * MemoryLayout<Float>.stride
        if contactBytes > 0 {
            memset(bWarmStore.contents(), 0, contactBytes)
        }
        memset(bPatchFrictionAnchor.contents(), 0,
               bPatchFrictionAnchor.length)
        memset(bFrictionPatches.contents(), 0, bFrictionPatches.length)
        externalPairIdentities.removeAll(keepingCapacity: true)
        externalPairKeyByIdentity = Array(
            repeating: nil, count: externalPairCapacity)
        externalActiveIdentities.removeAll(keepingCapacity: true)
        externalReservedIdentities = Array(repeating: false, count: externalPairCapacity)
        externalFeatureSlots = Array(
            repeating: SteelContactFeatureSlots(),
            count: externalPairCapacity)
    }

    /// Validate, group, and upload a backend-neutral contact stream. The
    /// only per-step host work is compact metadata and a contiguous copy;
    /// witness-point transforms remain on the GPU after each substep's FK.
    func prepareExternalContacts(_ stream: RigidContactStream) throws -> Int {
        guard stream.candidateCount <= stream.count else {
            throw SteelContactStreamError.capacityExceeded(
                demanded: stream.candidateCount, emitted: stream.count)
        }
        guard stream.count >= 0, stream.count <= stream.records.count,
              stream.count <= stream.materials.count else {
            throw SteelContactStreamError.invalidStorage(
                count: stream.count, records: stream.records.count,
                materials: stream.materials.count)
        }

        let bodiesPerWorld = model.bodyCount / max(model.worldCount, 1)
        func body(for shape: Int32, world: Int) throws -> Int32 {
            guard shape >= 0 else { return -1 }
            let index = Int(shape)
            guard model.contactBodyOfShape.indices.contains(index) else {
                throw SteelContactStreamError.invalidShape(index: index)
            }
            let local = model.contactBodyOfShape[index]
            guard local != Int32.min else {
                throw SteelContactStreamError.disabledShape(index: index)
            }
            return local < 0 ? -1
                : local + Int32(world * bodiesPerWorld)
        }

        struct Run {
            let key: ExternalPairKey
            let start: Int
            let count: Int
            let bodyA: Int32
            let bodyB: Int32
        }
        var runs: [Run] = []
        runs.reserveCapacity(min(stream.count, externalPairCapacity))
        var closed = Set<ExternalPairKey>()
        var pairsPerWorld = [Int](repeating: 0, count: model.worldCount)
        var previousWorld = -1
        var index = 0
        while index < stream.count {
            let first = stream.records[index]
            let world = Int(first.worldIndex)
            guard (0..<model.worldCount).contains(world) else {
                throw SteelContactStreamError.invalidWorld(
                    index: world, worldCount: model.worldCount)
            }
            guard world >= previousWorld else {
                throw SteelContactStreamError.nonContiguousPair(index: index)
            }
            previousWorld = world
            let key = ExternalPairKey(world: first.worldIndex,
                                      shapeA: first.shapeA,
                                      shapeB: first.shapeB)
            guard !closed.contains(key) else {
                throw SteelContactStreamError.nonContiguousPair(index: index)
            }
            closed.insert(key)
            var end = index + 1
            while end < stream.count {
                let next = stream.records[end]
                guard next.worldIndex == first.worldIndex,
                      next.shapeA == first.shapeA,
                      next.shapeB == first.shapeB else { break }
                end += 1
            }
            let count = end - index
            guard count <= Self.slotsPerPair else {
                throw SteelContactStreamError.tooManyContacts(
                    world: world, shapeA: first.shapeA,
                    shapeB: first.shapeB)
            }
            let pairMaterial = stream.materials[index]
            for contact in (index + 1)..<end
                where stream.records[contact].friction != first.friction
                    || stream.materials[contact] != pairMaterial {
                throw SteelContactStreamError.inconsistentMaterial(index: contact)
            }
            let bodyA = try body(for: first.shapeA, world: world)
            let bodyB = try body(for: first.shapeB, world: world)
            guard bodyA >= 0 || bodyB >= 0 else {
                throw SteelContactStreamError.staticPair(index: index)
            }
            for contact in index..<end {
                let length = simd_length(stream.records[contact].normal)
                guard length.isFinite && length > 1e-8 else {
                    throw SteelContactStreamError.invalidNormal(index: contact)
                }
                guard steelContactPayloadIsValid(
                    stream.records[contact], stream.materials[contact]) else {
                    throw SteelContactStreamError.invalidNumeric(index: contact)
                }
                let feature = stream.records[contact].feature
                if (index..<contact).contains(where: {
                    stream.records[$0].feature == feature
                }) {
                    throw SteelContactStreamError.duplicateFeature(
                        world: world, shapeA: first.shapeA,
                        shapeB: first.shapeB, feature: feature)
                }
            }
            guard steelContactCanRespond(
                Int(bodyA), Int(bodyB), bodyHasResponseDof) else {
                index = end
                continue
            }
            pairsPerWorld[world] += 1
            guard pairsPerWorld[world] <= capacity.maxContactPairsPerWorld else {
                throw SteelContactStreamError.pairCapacityExceeded(
                    world: world, demanded: pairsPerWorld[world],
                    capacity: capacity.maxContactPairsPerWorld)
            }
            runs.append(Run(key: key, start: index, count: count,
                            bodyA: bodyA, bodyB: bodyB))
            index = end
        }

        let dummy = RigidContactRecord(
            shapeA: -1, shapeB: -1, worldIndex: 0,
            pointA: .zero, thicknessA: 0,
            pointB: .zero, thicknessB: 0,
            normal: F3(0, 0, 1), friction: 0)
        var records = Array(repeating: dummy,
                            count: max(runs.count * Self.slotsPerPair, 1))
        var materials = Array(repeating: RigidContactMaterial(restitution: 0),
                              count: records.count)
        var counts = [Int32](); counts.reserveCapacity(runs.count)
        var pairA = [Int32](); pairA.reserveCapacity(runs.count)
        var pairB = [Int32](); pairB.reserveCapacity(runs.count)
        var pairWorld = [Int32](); pairWorld.reserveCapacity(runs.count)
        beginPairReservations()
        var identities = runs.map { reserveExistingPair($0.key) }
        var sourcePairs = [Int32](); sourcePairs.reserveCapacity(runs.count)
        var slotMap = [Int32](repeating: 0,
            count: max(runs.count * Self.slotsPerPair, 1))
        var nextReusableIdentity = 0
        for (pair, run) in runs.enumerated() {
            let identity = try pairIdentity(
                for: run.key, existing: identities[pair], activeCount: runs.count,
                nextReusable: &nextReusableIdentity)
            counts.append(Int32(run.count))
            pairA.append(run.bodyA); pairB.append(run.bodyB)
            pairWorld.append(run.key.world); identities[pair] = identity
            sourcePairs.append(Int32(pair))
            var features = SIMD8<Int32>(repeating: 0)
            for contact in 0..<run.count {
                features[contact] = stream.records[run.start + contact].feature
            }
            let slots = self.contactSlots(
                features: features, count: run.count,
                identity: identity)
            for slot in 0..<run.count {
                records[pair * Self.slotsPerPair + slot] =
                    stream.records[run.start + slot]
                materials[pair * Self.slotsPerPair + slot] =
                    stream.materials[run.start + slot]
                slotMap[pair * Self.slotsPerPair + slot] = slots[slot]
            }
        }
        retireInactivePairIdentities()
        externalActiveIdentities = identities
        let activeCounts = runs.map(\.count)
        externalColoredWaveCount = usesColoredSchedule
            ? packContactColors(
                pairA: pairA, pairB: pairB, counts: activeCounts,
                slots: &slotMap)
            : 0
        updateSleep(
            pairArticulations: pairA.indices.map { pair in
                (pairA[pair] >= 0 ? Int(model.jointArticulation[Int(pairA[pair])]) : -1,
                 pairB[pair] >= 0 ? Int(model.jointArticulation[Int(pairB[pair])]) : -1)
            },
            counts: activeCounts)
        var worldStart = [Int32](repeating: 0, count: model.worldCount + 1)
        for world in 0..<model.worldCount {
            worldStart[world + 1] = worldStart[world] + Int32(pairsPerWorld[world])
        }
        func upload<T>(_ values: [T], to buffer: MTLBuffer) {
            guard !values.isEmpty else { return }
            values.withUnsafeBytes {
                precondition($0.count <= buffer.length)
                buffer.contents().copyMemory(from: $0.baseAddress!,
                                             byteCount: $0.count)
            }
        }
        upload(records, to: bExternalRecords)
        upload(materials, to: bExternalMaterials)
        upload(counts, to: bExternalPairContactCount)
        upload(pairA, to: bExternalPairBodyA)
        upload(pairB, to: bExternalPairBodyB)
        upload(pairWorld, to: bExternalPairWorld)
        upload(identities, to: bExternalPairIdentity)
        upload(sourcePairs, to: bExternalSourcePair)
        upload(slotMap, to: bExternalContactSlot)
        upload(worldStart, to: bExternalWorldPairStart)
        return runs.count
    }

    /// Validate only compact pair metadata and bind the producer's record
    /// buffers directly. Contact points/materials never cross the CPU and
    /// are never copied into Steel-owned buffers.
    func prepareExternalContacts(_ stream: SteelMetalContactStream) throws
        -> Int {
        let started = collectContactPreparationTimings ? Date.timeIntervalSinceReferenceDate : 0
        defer {
            if collectContactPreparationTimings {
                externalPreparationSeconds = Date.timeIntervalSinceReferenceDate - started
            }
        }
        if model.worldCount > 1 && stream.pairCount > 0 && stream.pairWorlds == nil {
            throw SteelMetalRunError.invalidContactBuffers(
                "multi-world contacts require pair world IDs")
        }
        let metadata = [stream.pairContactCounts, stream.pairShapes,
                        stream.pairFeatures] + (stream.pairWorlds.map { [$0] } ?? [])
        guard ([stream.records, stream.materials] + metadata).allSatisfy({
            $0.device.registryID == device.registryID
        }) else { throw SteelMetalRunError.incompatibleContactDevice }
        guard metadata.allSatisfy({ $0.storageMode != .private }) else {
            throw SteelMetalRunError.invalidContactBuffers(
                "compact pair metadata must be host-visible")
        }
        guard stream.pairCount >= 0, stream.candidatePairCount >= 0,
              stream.pairCount <= stream.pairCapacity else {
            throw SteelMetalRunError.invalidContactBuffers(
                "invalid pair count or producer capacity")
        }
        guard stream.candidatePairCount <= stream.pairCount else {
            throw SteelContactStreamError.capacityExceeded(
                demanded: stream.candidatePairCount, emitted: stream.pairCount)
        }
        // Divide buffer lengths before checking counts so malformed Int.max
        // declarations cannot overflow host arithmetic before validation.
        guard stream.records.length / (Self.slotsPerPair
                * MemoryLayout<RigidContactRecord>.stride) >= stream.pairCount,
              stream.materials.length / (Self.slotsPerPair
                * MemoryLayout<RigidContactMaterial>.stride) >= stream.pairCount,
              stream.pairContactCounts.length / MemoryLayout<UInt32>.stride >= stream.pairCount,
              stream.pairShapes.length / MemoryLayout<SIMD2<Int32>>.stride >= stream.pairCount,
              stream.pairFeatures.length / (Self.slotsPerPair
                * MemoryLayout<Int32>.stride) >= stream.pairCount,
              stream.pairWorlds.map({ $0.length / MemoryLayout<Int32>.stride >= stream.pairCount }) ?? true else {
            throw SteelMetalRunError.invalidContactBuffers(
                "buffer storage is smaller than its declared pair count")
        }

        let countPtr = stream.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)
        let shapePtr = stream.pairShapes.contents().assumingMemoryBound(to: SIMD2<Int32>.self)
        let featurePtr = stream.pairFeatures.contents().assumingMemoryBound(to: Int32.self)
        let worldPtr = stream.pairWorlds?.contents().assumingMemoryBound(to: Int32.self)
        let bodiesPerWorld = model.bodyCount / model.worldCount
        func body(for shape: Int32, world: Int) throws -> Int32 {
            guard shape >= 0 else { return -1 }
            let index = Int(shape)
            guard model.contactBodyOfShape.indices.contains(index) else {
                throw SteelContactStreamError.invalidShape(index: index)
            }
            let local = model.contactBodyOfShape[index]
            guard local != Int32.min else {
                throw SteelContactStreamError.disabledShape(index: index)
            }
            guard local < Int32(bodiesPerWorld) else {
                throw SteelContactStreamError.invalidShape(index: index)
            }
            return local < 0 ? -1 : local + Int32(world * bodiesPerWorld)
        }

        struct DeviceRun {
            let sourcePair: Int
            let count: Int
            let bodyA: Int32
            let bodyB: Int32
            let key: ExternalPairKey
            let features: SIMD8<Int32>
        }
        // Build a complete immutable plan before assigning identities or
        // clearing warm history. The commit loop below is non-validating.
        var runs: [DeviceRun] = []
        runs.reserveCapacity(min(stream.pairCount, externalPairCapacity))
        var seenKeys = Set<ExternalPairKey>()
        var pairsPerWorld = [Int](repeating: 0, count: model.worldCount)
        for sourcePair in 0..<stream.pairCount where countPtr[sourcePair] > 0 {
            let count = Int(countPtr[sourcePair])
            guard count <= Self.slotsPerPair else {
                throw SteelMetalRunError.invalidContactBuffers(
                    "pair \(sourcePair) contains \(count) contacts")
            }
            let world = Int(worldPtr?[sourcePair] ?? 0)
            guard (0..<model.worldCount).contains(world) else {
                throw SteelContactStreamError.invalidWorld(index: world, worldCount: model.worldCount)
            }
            let shapes = shapePtr[sourcePair]
            let key = ExternalPairKey(
                world: Int32(world), shapeA: shapes.x, shapeB: shapes.y)
            guard seenKeys.insert(key).inserted else {
                throw SteelContactStreamError.nonContiguousPair(
                    index: sourcePair * Self.slotsPerPair)
            }
            let bodyA = try body(for: shapes.x, world: world)
            let bodyB = try body(for: shapes.y, world: world)
            guard bodyA >= 0 || bodyB >= 0 else {
                throw SteelContactStreamError.staticPair(
                    index: sourcePair * Self.slotsPerPair)
            }
            var features = SIMD8<Int32>(repeating: 0)
            for contact in 0..<count {
                features[contact] = featurePtr[
                    sourcePair * Self.slotsPerPair + contact]
                if (0..<contact).contains(where: {
                    features[$0] == features[contact]
                }) {
                    throw SteelContactStreamError.duplicateFeature(
                        world: world, shapeA: shapes.x, shapeB: shapes.y,
                        feature: features[contact])
                }
            }
            guard steelContactCanRespond(
                Int(bodyA), Int(bodyB), bodyHasResponseDof) else {
                continue
            }
            // Nothing on this pair can move: drop it before it costs an
            // upload, rows, a color and a solve.
            if pairIsDormant(bodyA, bodyB) { continue }
            pairsPerWorld[world] += 1
            guard pairsPerWorld[world] <= capacity.maxContactPairsPerWorld else {
                throw SteelContactStreamError.pairCapacityExceeded(
                    world: world, demanded: pairsPerWorld[world],
                    capacity: capacity.maxContactPairsPerWorld)
            }
            runs.append(DeviceRun(
                sourcePair: sourcePair, count: count,
                bodyA: bodyA, bodyB: bodyB, key: key,
                features: features))
        }
        var worldStart = [Int32](repeating: 0, count: model.worldCount + 1)
        for world in 0..<model.worldCount {
            worldStart[world + 1] = worldStart[world] + Int32(pairsPerWorld[world])
        }
        // Broadphase source order can interleave worlds. Stable counting
        // partition groups only metadata in O(pairs + worlds), retaining
        // each world's producer order and leaving geometry in place.
        if model.worldCount > 1 {
            var ordered = runs
            var cursor = worldStart
            for run in runs {
                let world = Int(run.key.world)
                ordered[Int(cursor[world])] = run
                cursor[world] += 1
            }
            runs = ordered
        }

        let activeCount = runs.count
        var pairA = [Int32](repeating: -1, count: activeCount)
        var pairB = [Int32](repeating: -1, count: activeCount)
        let pairWorld = runs.map(\.key.world)
        beginPairReservations()
        var identities = runs.map { reserveExistingPair($0.key) }
        let sourcePairs = runs.map { Int32($0.sourcePair) }
        var slotMap = [Int32](repeating: 0,
            count: max(activeCount * Self.slotsPerPair, 1))
        var nextReusableIdentity = 0
        for (pair, run) in runs.enumerated() {
            let identity = try pairIdentity(
                for: run.key, existing: identities[pair], activeCount: runs.count,
                nextReusable: &nextReusableIdentity)
            pairA[pair] = run.bodyA
            pairB[pair] = run.bodyB
            identities[pair] = identity
            let slots = contactSlots(
                features: run.features, count: run.count,
                identity: identity)
            for contact in 0..<run.count {
                slotMap[pair * Self.slotsPerPair + contact] = slots[contact]
            }
        }
        retireInactivePairIdentities()
        externalActiveIdentities = identities
        let activeCounts = runs.map(\.count)
        externalColoredWaveCount = usesColoredSchedule
            ? packContactColors(
                pairA: pairA, pairB: pairB, counts: activeCounts,
                slots: &slotMap)
            : 0
        updateSleep(
            pairArticulations: pairA.indices.map { pair in
                (pairA[pair] >= 0 ? Int(model.jointArticulation[Int(pairA[pair])]) : -1,
                 pairB[pair] >= 0 ? Int(model.jointArticulation[Int(pairB[pair])]) : -1)
            },
            counts: activeCounts)

        func upload<T>(_ values: [T], to buffer: MTLBuffer) {
            guard !values.isEmpty else { return }
            values.withUnsafeBytes {
                precondition($0.count <= buffer.length)
                buffer.contents().copyMemory(from: $0.baseAddress!,
                                             byteCount: $0.count)
            }
        }
        upload(pairA, to: bExternalPairBodyA)
        upload(pairB, to: bExternalPairBodyB)
        upload(pairWorld, to: bExternalPairWorld)
        upload(identities, to: bExternalPairIdentity)
        upload(sourcePairs, to: bExternalSourcePair)
        upload(slotMap, to: bExternalContactSlot)
        upload(worldStart, to: bExternalWorldPairStart)
        return activeCount
    }

    /// Last completed step's per-world row demand and occupancy. Reading is
    /// safe after `run`, which waits for its command buffer to complete.
    public var rowCapacityUsage: [SteelRowCapacityUsage] {
        let counts = bRowCount.contents().assumingMemoryBound(to: Int32.self)
        return (0..<model.worldCount).map { w in
            SteelRowCapacityUsage(
                capacity: capacity.maxRowsPerWorld,
                demanded: Int(counts[model.worldCount + w]),
                emitted: Int(counts[w]))
        }
    }

    /// A one-body world has no independent contact work. Contacts in a
    /// multi-body world may run together only on disjoint articulations;
    /// separate links still share the same generalized impulse response.
    private var usesColoredSchedule: Bool {
        solveMode == .colored
            && articulatedContactResponse == .immediate
            && model.bodyCount > model.worldCount
    }

    /// Only the serial schedule keeps a whole world's velocities on chip.
    /// Colored contact/closure solving uses device buffers and bounded
    /// per-articulation scratch, so this is not a Metal model-size limit.
    public var supportsSerialSolve: Bool {
        let velocityBytes = ((model.maxWorldDofs * 4 + 15) / 16) * 16
        return velocityBytes + 48 * MemoryLayout<Float>.stride
            <= device.maxThreadgroupMemoryLength
    }

    func validateSolveSchedule() throws {
        if articulatedContactResponse == .propagation {
            // The propagation sweep keeps velocities in device memory, so the
            // serial threadgroup budget does not apply.
            guard options.sweepResidualTolerance == 0 else {
                throw SteelConfigurationError.unsupported(
                    "sweepResidualTolerance is not supported with articulated contact response 'propagation'")
            }
            return
        }
        guard usesColoredSchedule || supportsSerialSolve else {
            throw SteelMetalModelError.worldDofs(
                count: model.maxWorldDofs,
                limit: (device.maxThreadgroupMemoryLength - 48 * 4) / 4)
        }
    }

    func prepareColoredScratch() throws {
        guard usesColoredSchedule, !coloredScratchAllocated else { return }
        let rows = model.worldCount * capacity.maxRowsPerWorld
        func allocate(_ name: String, _ floats: Int) throws -> MTLBuffer {
            let bytes = floats * MemoryLayout<Float>.stride
            guard bytes <= device.maxBufferLength,
                  let buffer = device.makeBuffer(length: bytes, options: .storageModeShared)
            else { throw SteelMetalRunError.scratchAllocationFailed(name: name, bytes: bytes) }
            buffer.label = "Steel \(name)"
            memset(buffer.contents(), 0, bytes)
            return buffer
        }
        let jacobians = try allocate("body row Jacobians", rows * rowStride)
        let units = try allocate("color units", rows * 2)
        // Publish only after every allocation succeeds; a retry sees the
        // same unmodified state and can allocate again.
        bBodyRowJ = jacobians; bColorUnits = units
        coloredScratchAllocated = true
    }

    /// Encode + run `steps` physics steps in ONE command buffer (throughput:
    /// a single commit + wait amortizes across the whole horizon).
    public func run(steps: Int, dt: Float) throws {
        try steelValidateTimeStep(dt)
        try validateSolveSchedule()
        guard contactStorage == .compatible else {
            throw SteelMetalRunError.externalContactsRequired
        }
        guard steps >= 0 else { throw SteelInputError.stepCount(steps) }
        try runEncoded(steps: steps, dt: dt, externalPairCount: nil,
                       externalRecords: nil, externalMaterials: nil,
                       externalPairCounts: nil)
    }

    /// Run one step with externally generated rigid contacts. Body-local
    /// witnesses refresh inside the step, but the world normal is a producer
    /// snapshot and must be regenerated before a later substep.
    public func run(steps: Int, dt: Float,
                    contacts stream: RigidContactStream) throws {
        try steelValidateTimeStep(dt)
        try validateSolveSchedule()
        guard steps >= 0 else { throw SteelInputError.stepCount(steps) }
        guard steps == 1 else {
            throw SteelMetalRunError.externalContactsRequireSingleStep(steps)
        }
        let pairCount = try prepareExternalContacts(stream)
        try runEncoded(steps: steps, dt: dt, externalPairCount: pairCount,
                       externalRecords: bExternalRecords,
                       externalMaterials: bExternalMaterials,
                       externalPairCounts: bExternalPairContactCount)
    }

    /// Run from producer-owned Metal contact buffers. Only pair/body/identity
    /// metadata is read and uploaded by the host; the hot point/material
    /// arrays stay device-resident end to end.
    public func run(steps: Int, dt: Float,
                    metalContacts stream: SteelMetalContactStream) throws {
        try steelValidateTimeStep(dt)
        try validateSolveSchedule()
        guard steps >= 0 else { throw SteelInputError.stepCount(steps) }
        guard steps == 1 else {
            throw SteelMetalRunError.externalContactsRequireSingleStep(steps)
        }
        let pairCount = try prepareExternalContacts(stream)
        try runEncoded(steps: steps, dt: dt, externalPairCount: pairCount,
                       externalRecords: stream.records,
                       externalMaterials: stream.materials,
                       externalPairCounts: stream.pairContactCounts)
    }

    private func runEncoded(steps: Int, dt: Float,
                            externalPairCount: Int?,
                            externalRecords: MTLBuffer?,
                            externalMaterials: MTLBuffer?,
                            externalPairCounts: MTLBuffer?) throws {
        guard model.kinematicRotations.isEmpty || externalPairCount != nil else {
            throw SteelInputError.kinematicContactsRequireExternalStream
        }
        let timing = collectContactPreparationTimings
        let encodeStarted = timing ? Date.timeIntervalSinceReferenceDate : 0
        try prepareColoredScratch()
        memset(bRunDiagnostics.contents(), 0, bRunDiagnostics.length)
        memset(bInvalidExternalContact.contents(), 0, bInvalidExternalContact.length)
        if steps > 0 {
            prepareContactSourceTransition(
                usingExternal: externalPairCount != nil)
        }
        guard let realCommand = queue.makeCommandBuffer() else {
            throw SteelMetalRunError.commandBufferUnavailable
        }
        let dispatchProfiler = profileDispatchesNextRun ? try SteelDispatchProfiler(device: device) : nil
        profileDispatchesNextRun = false
        let cmd = dispatchProfiler?.wrap(realCommand) ?? realCommand
        if SteelGPUDebugLabels.enabled { realCommand.label = "steel run: \(steps) substeps" }
        guard var enc = cmd.makeComputeCommandEncoder() else {
            throw SteelMetalRunError.commandEncoderUnavailable
        }
        // Built-in contacts are detected every `interval` substeps and reused in between.
        let interval = externalPairCount == nil ? contactCadence.interval(steps: steps) : 1
        if interval > 1 { try prepareContactReuse() }
        for step in 0..<steps {
            if SteelGPUDebugLabels.enabled {
                enc.pushDebugGroup("substep \(step + 1)/\(steps)" + (interval == 1 ? "" : step % interval == 0 ? " · collision" : " · reused contacts"))
            }
            enc = try encodeStep(
                enc, dt: dt,
                refreshMass: needsMassRefresh(dt: dt),
                contactInterval: interval, reusesContacts: step % interval != 0,
                externalPairCount: externalPairCount,
                externalRecords: externalRecords,
                externalMaterials: externalMaterials,
                externalPairCounts: externalPairCounts)
            if SteelGPUDebugLabels.enabled { enc.popDebugGroup() }
            massFactorTimeStep = dt
            stepCounter += 1
            simulationTime += Double(dt)
        }
        enc.endEncoding()
        cmd.commit()
        let waitStarted = timing ? Date.timeIntervalSinceReferenceDate : 0
        cmd.waitUntilCompleted()
        if timing {
            lastEncodeSeconds = waitStarted - encodeStarted
            lastWaitSeconds = Date.timeIntervalSinceReferenceDate - waitStarted
        }
        guard cmd.status == .completed else {
            throw SteelMetalRunError.executionFailed(
                status: Int(cmd.status.rawValue),
                message: cmd.error?.localizedDescription ?? "unknown Metal error")
        }
        if steps > 0 {
            lastRunUsedExternalContacts = externalPairCount != nil
        }
        lastGPUTime = max(cmd.gpuEndTime - cmd.gpuStartTime, 0)
        if let dispatchProfiler { lastDispatchProfile = try dispatchProfiler.resolve() }
        if externalPairCount != nil {
            let invalid = bInvalidExternalContact.contents()
                .assumingMemoryBound(to: UInt32.self).pointee
            lastInvalidDeviceContactCount = Int(invalid)
        } else {
            lastInvalidDeviceContactCount = 0
        }
        try validateCompletedRun()
    }

    func finishResidentCommand(_ command: MTLCommandBuffer) throws {
        guard command.status == .completed, command.error == nil else {
            throw SteelMetalRunError.executionFailed(status: Int(command.status.rawValue),
                message: command.error?.localizedDescription ?? "command did not complete")
        }
        lastGPUTime = max(command.gpuEndTime - command.gpuStartTime, 0)
        lastInvalidDeviceContactCount = Int(bInvalidExternalContact.contents()
            .assumingMemoryBound(to: UInt32.self).pointee)
        try validateCompletedRun()
    }

    func validateCompletedRun() throws {
        let status = bRunDiagnostics.contents().assumingMemoryBound(to: UInt32.self)
        let usage = (0..<model.worldCount).map { world in
            SteelRowCapacityUsage(capacity: maxRows,
                demanded: Int(status[world * 4]),
                emitted: Int(status[world * 4 + 1]))
        }
        if usage.contains(where: \.overflowed) {
            throw SteelMetalRunError.rowCapacityExceeded(usage)
        }
        let invalidWorlds = (0..<model.worldCount).filter { status[$0 * 4 + 2] != 0 }
        if !invalidWorlds.isEmpty {
            throw SteelMetalRunError.nonFiniteState(worlds: invalidWorlds)
        }
        if lastInvalidDeviceContactCount > 0 {
            throw SteelMetalRunError.invalidDeviceContacts(lastInvalidDeviceContactCount)
        }
    }

    /// Execute one step with timestamp samples at encoder boundaries. This is
    /// opt-in: normal runs allocate no counters or split stage encoders. The
    /// dynamics kernel deliberately reports as one fused stage because it
    /// computes FK, inverse dynamics, mass, Cholesky, and the predictor.
    public func runProfiled(dt: Float) throws -> SteelStageTimings {
        try steelValidateTimeStep(dt)
        try validateSolveSchedule()
        guard contactStorage == .compatible else {
            throw SteelMetalRunError.externalContactsRequired
        }
        return try runProfiled(dt: dt, externalPairCount: nil,
                        externalRecords: nil, externalMaterials: nil,
                        externalPairCounts: nil)
    }

    /// Internal matched-input schedule diagnostics with explicit CPU witnesses.
    func runProfiled(dt: Float, contacts: RigidContactStream) throws -> SteelStageTimings {
        try steelValidateTimeStep(dt)
        try validateSolveSchedule()
        let pairCount = try prepareExternalContacts(contacts)
        return try runProfiled(dt: dt, externalPairCount: pairCount,
                              externalRecords: bExternalRecords,
                              externalMaterials: bExternalMaterials,
                              externalPairCounts: bExternalPairContactCount)
    }

    public func runProfiled(
        dt: Float, metalContacts stream: SteelMetalContactStream
    ) throws -> SteelStageTimings {
        try steelValidateTimeStep(dt)
        try validateSolveSchedule()
        let pairCount = try prepareExternalContacts(stream)
        return try runProfiled(
            dt: dt, externalPairCount: pairCount,
            externalRecords: stream.records,
            externalMaterials: stream.materials,
            externalPairCounts: stream.pairContactCounts)
    }

    private func runProfiled(
        dt: Float, externalPairCount: Int?,
        externalRecords: MTLBuffer?, externalMaterials: MTLBuffer?,
        externalPairCounts: MTLBuffer?
    ) throws -> SteelStageTimings {
        guard model.kinematicRotations.isEmpty || externalPairCount != nil else {
            throw SteelInputError.kinematicContactsRequireExternalStream
        }
        try prepareColoredScratch()
        memset(bRunDiagnostics.contents(), 0, bRunDiagnostics.length)
        memset(bInvalidExternalContact.contents(), 0, bInvalidExternalContact.length)
        prepareContactSourceTransition(
            usingExternal: externalPairCount != nil)
        let sampler = try SteelStageSampler(device: device)
        guard let command = queue.makeCommandBuffer() else {
            throw SteelMetalRunError.commandBufferUnavailable
        }
        let encoder = try sampler.makeStageEncoder(command, "Steel dynamics")
        let finalEncoder = try encodeStep(
            encoder, stageEncoder: { try? sampler.makeStageEncoder(command, $0) }, dt: dt,
            refreshMass: needsMassRefresh(dt: dt),
            externalPairCount: externalPairCount,
            externalRecords: externalRecords,
            externalMaterials: externalMaterials,
            externalPairCounts: externalPairCounts)
        massFactorTimeStep = dt
        stepCounter += 1
        simulationTime += Double(dt)
        finalEncoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw SteelMetalRunError.executionFailed(
                status: Int(command.status.rawValue),
                message: command.error?.localizedDescription
                    ?? "unknown Metal error")
        }
        lastRunUsedExternalContacts = externalPairCount != nil
        lastInvalidDeviceContactCount = externalPairCount != nil
            ? Int(bInvalidExternalContact.contents()
                .assumingMemoryBound(to: UInt32.self).pointee) : 0
        try validateCompletedRun()
        let total = max(command.gpuEndTime - command.gpuStartTime, 0)
        lastGPUTime = total
        return try SteelStageTimings(stages: sampler.resolve(total: total), total: total)
    }

    func dispatch(_ enc: MTLComputeCommandEncoder,
                  _ pipeline: MTLComputePipelineState, threads: Int,
                  threadgroup: Int = 0) {
        guard threads > 0 else { return }
        enc.setComputePipelineState(pipeline)
        let tg = threadgroup > 0 ? threadgroup
            : min(pipeline.maxTotalThreadsPerThreadgroup, 256)
        enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
    }

    var stepCounter = 0
    var massFactorTimeStep: Float?

    /// Allocate the reuse anchors of the staged contacts (once).
    func prepareContactReuse() throws {
        guard bStagedLocal == nil else { return }
        let pairs = max(warmPairCapacity, externalPairCapacity, 1)
        let bytes = pairs * Self.slotsPerPair * Self.stagedLocalStride
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModePrivate) else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "staged contact anchors", bytes: bytes)
        }
        buffer.label = "Steel staged contact anchors (reuse across substeps)"
        bStagedLocal = buffer
    }
    /// Profiling mode: time every compute dispatch of the next run (`SteelDispatchProfiler`).
    public var profileDispatchesNextRun = false
    /// The dispatches of the last profiled run, in encoding order.
    public internal(set) var lastDispatchProfile: [SteelDispatchTiming] = []

    /// Forces a fresh factor on the next encoded step, preserving contact
    /// history. Full state uploads and history resets call this automatically.
    public func invalidateMassMatrix() {
        massFactorTimeStep = nil
    }

    func needsMassRefresh(dt: Float) -> Bool {
        massFactorTimeStep != dt
            || stepCounter % max(options.massMatrixInterval, 1) == 0
    }

    @discardableResult
    func encodeStep(_ initialEncoder: MTLComputeCommandEncoder,
                    stageEncoder: ((String) -> MTLComputeCommandEncoder?)? = nil,
                    dt: Float,
                    refreshMass: Bool = true,
                    contactInterval: Int = 1,
                    reusesContacts: Bool = false,
                    externalPairCount: Int? = nil,
                    externalRecords: MTLBuffer? = nil,
                    externalMaterials: MTLBuffer? = nil,
                    externalPairCounts: MTLBuffer? = nil,
                    devicePairCount: MTLBuffer? = nil,
                    devicePairDispatch: MTLBuffer? = nil) throws
        -> MTLComputeCommandEncoder {
        var enc = initialEncoder
        // Debug groups name the stages in a GPU capture (SteelGPUDebugLabels).
        let debugGroups = SteelGPUDebugLabels.enabled
        if debugGroups { enc.pushDebugGroup("Steel dynamics") }
        func splitStage(_ label: String) throws {
            if debugGroups { enc.popDebugGroup() }
            defer { if debugGroups { enc.pushDebugGroup(label) } }
            guard let stageEncoder else { return }
            enc.endEncoding()
            guard let next = stageEncoder(label) else {
                throw SteelMetalRunError.commandEncoderUnavailable
            }
            enc = next
        }
        let activePairCount = externalPairCount ?? pairCount
        let useExternalContacts = externalPairCount != nil
        // A host-prepared stream arrives precolored with a known wave count;
        // device-prepared contacts color on the GPU and dispatch every wave.
        let hostColored = useExternalContacts && devicePairCount == nil
        var p = params(dt: dt, velocityPass: false,
                       pairCount: activePairCount)
        var pVel = params(dt: dt, velocityPass: true,
                          pairCount: activePairCount)
        p.refreshMass = refreshMass ? 1 : 0
        pVel.refreshMass = p.refreshMass
        // The terminal pass completes impacts with at most this many sweeps;
        // the serial kernel reads the budget from its own parameters.
        pVel.iterations = UInt32(max(1, min(Int(p.iterations),
            options.impactCompletionIterations ?? Int(p.iterations))))
        // Impact displacement and terminal velocity differ even when optional
        // relaxation is disabled. Only worlds with an actual event solve this
        // extra pass, including plastic contacts and joint stops. Models
        // without either unilateral family omit it.
        let needsImpactPass = options.impactModel == .analyticTargets
            && (useExternalContacts || activePairCount > 0 || hasJointPositionLimits)
        if pVel.velocityIterations == 0 && needsImpactPass {
            pVel.velocityIterations = 1
            pVel.velocityPass = 2
        }
        if let devicePairCount {
            if bDeviceContactParams == nil {
                bDeviceContactParams = device.makeBuffer(length:MemoryLayout<Params>.stride,options:.storageModePrivate)
            }
            guard let target=bDeviceContactParams else { throw SteelMetalRunError.scratchAllocationFailed(name:"device parameters",bytes:MemoryLayout<Params>.stride) }
            enc.setBytes(&p,length:MemoryLayout<Params>.stride,index:0)
            enc.setBuffer(devicePairCount,offset:0,index:1)
            enc.setBuffer(target,offset:0,index:2)
            dispatch(enc,deviceContactParams,threads:1)
        }
        func bindPositionParameters() {
            if devicePairCount != nil { enc.setBuffer(bDeviceContactParams,offset:0,index:0) }
            else { enc.setBytes(&p,length:MemoryLayout<Params>.stride,index:0) }
        }
        func dispatchPairs(_ pipeline: MTLComputePipelineState) {
            if let devicePairDispatch {
                enc.setComputePipelineState(pipeline)
                enc.dispatchThreadgroups(indirectBuffer:devicePairDispatch,indirectBufferOffset:0,
                    threadsPerThreadgroup:MTLSize(width:64,height:1,depth:1))
            } else { dispatch(enc,pipeline,threads:max(activePairCount,1)) }
        }
        let M = { (n: String) in self.bModel[n]! }
        let pairBodyA = useExternalContacts
            ? bExternalPairBodyA : M("pairBodyA")
        let pairBodyB = useExternalContacts
            ? bExternalPairBodyB : M("pairBodyB")
        let worldPairStart = useExternalContacts
            ? bExternalWorldPairStart : M("worldPairStart")
        let pairWorld = useExternalContacts
            ? bExternalPairWorld : M("pairWorld")
        let pairIdentity = useExternalContacts
            ? bExternalPairIdentity : M("pairIdentity")
        let pairContactSlot = useExternalContacts
            ? bExternalContactSlot : M("pairContactSlot")

        // K1 dynamics (fused per-articulation pipeline)
        bindPositionParameters()
        enc.setBuffer(M("topo"), offset: 0, index: 1)
        enc.setBuffer(M("dofParams"), offset: 0, index: 2)
        enc.setBuffer(M("jointXp"), offset: 0, index: 3)
        enc.setBuffer(M("jointXc"), offset: 0, index: 4)
        enc.setBuffer(M("jointAxis"), offset: 0, index: 5)
        enc.setBuffer(M("bodyMass"), offset: 0, index: 6)
        enc.setBuffer(M("bodyInertia"), offset: 0, index: 7)
        enc.setBuffer(M("bodyCom"), offset: 0, index: 8)
        enc.setBuffer(bControls, offset: 0, index: 9)
        enc.setBuffer(bQ, offset: 0, index: 10)
        enc.setBuffer(bQd, offset: 0, index: 11)
        enc.setBuffer(bBodyQ, offset: 0, index: 12)
        enc.setBuffer(bBodyComWorld, offset: 0, index: 13)
        enc.setBuffer(bArtOrigin, offset: 0, index: 14)
        enc.setBuffer(bJointS, offset: 0, index: 15)
        enc.setBuffer(bBodyIs, offset: 0, index: 16)
        if hasCentroidalTranslation { enc.setBuffer(bCentroidalBias, offset: 0, index: 23) }
        enc.setBuffer(bQdWork, offset: 0, index: 17)
        enc.setBuffer(bVHat, offset: 0, index: 18)
        enc.setBuffer(bL, offset: 0, index: 19)
        enc.setBuffer(M("bodyRadius"), offset: 0, index: 21)
        enc.setBuffer(bBodySpeed, offset: 0, index: 22)
        enc.setBuffer(bClosureMotion, offset: 0, index: 20)
        if usesColoredSchedule, let cooperativeDynamics {
            enc.setComputePipelineState(cooperativeDynamics)
            enc.dispatchThreadgroups(
                MTLSize(width: model.articulationCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        } else {
            dispatch(enc, dynamics, threads: model.articulationCount)
        }
        try splitStage("Steel contacts")

        // K2 contacts: either the compatibility primitive narrow phase or
        // the production body-local stream adapter.
        bindPositionParameters()
        if useExternalContacts {
            enc.setBuffer(externalRecords ?? bExternalRecords,
                          offset: 0, index: 1)
            enc.setBuffer(externalMaterials ?? bExternalMaterials,
                          offset: 0, index: 2)
            enc.setBuffer(externalPairCounts ?? bExternalPairContactCount,
                          offset: 0, index: 3)
            enc.setBuffer(pairBodyA, offset: 0, index: 4)
            enc.setBuffer(pairBodyB, offset: 0, index: 5)
            enc.setBuffer(bBodyQ, offset: 0, index: 6)
            enc.setBuffer(bStaged, offset: 0, index: 7)
            enc.setBuffer(bExternalSourcePair, offset: 0, index: 8)
            enc.setBuffer(bInvalidExternalContact, offset: 0, index: 9)
            enc.setBuffer(bExternalPairWorld, offset: 0, index: 10)
            if let motion = bKinematicShapeMotion {
                enc.setBuffer(motion, offset: 0, index: 11)
                var count = UInt32(model.contactBodyOfShape.count)
                enc.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 12)
            }
            if reusesContacts, let local = bStagedLocal {
                // The staged contacts of the detection substep, re-anchored.
                enc.setBuffer(pairBodyA, offset: 0, index: 1)
                enc.setBuffer(pairBodyB, offset: 0, index: 2)
                enc.setBuffer(bBodyQ, offset: 0, index: 3)
                enc.setBuffer(bStaged, offset: 0, index: 4)
                enc.setBuffer(local, offset: 0, index: 5)
                dispatchPairs(contactsRefresh)
            } else {
                dispatchPairs(externalContacts)
                if contactInterval > 1, let local = bStagedLocal {
                    enc.setBuffer(pairBodyA, offset: 0, index: 1)
                    enc.setBuffer(pairBodyB, offset: 0, index: 2)
                    enc.setBuffer(bBodyQ, offset: 0, index: 3)
                    enc.setBuffer(bStaged, offset: 0, index: 4)
                    enc.setBuffer(local, offset: 0, index: 5)
                    dispatchPairs(contactsCaptureLocal)
                }
            }
        } else {
            enc.setBuffer(pairBodyA, offset: 0, index: 1)
            enc.setBuffer(pairBodyB, offset: 0, index: 2)
            enc.setBuffer(bBodyQ, offset: 0, index: 3)
            enc.setBuffer(M("bodyShapeType"), offset: 0, index: 4)
            enc.setBuffer(M("bodyShapeSize"), offset: 0, index: 5)
            enc.setBuffer(M("bodyFriction"), offset: 0, index: 6)
            enc.setBuffer(M("bodyRestitution"), offset: 0, index: 7)
            enc.setBuffer(bStaged, offset: 0, index: 8)
            enc.setBuffer(M("staticShapeType"), offset: 0, index: 9)
            enc.setBuffer(M("staticShapeSize"), offset: 0, index: 10)
            enc.setBuffer(M("staticPose"), offset: 0, index: 11)
            enc.setBuffer(M("staticFriction"), offset: 0, index: 12)
            enc.setBuffer(bBodySpeed, offset: 0, index: 13)
            enc.setBuffer(M("staticRestitution"), offset: 0, index: 14)
            enc.setBuffer(bWarmStore, offset: 0, index: 15)
            if reusesContacts, let local = bStagedLocal {
                enc.setBuffer(bStaged, offset: 0, index: 4)
                enc.setBuffer(local, offset: 0, index: 5)
                dispatch(enc, contactsRefresh, threads: max(activePairCount, 1))
            } else {
                // The speculative margin anticipates the whole reuse interval.
                var detection = p
                detection.dt = dt * Float(contactInterval)
                enc.setBytes(&detection, length: MemoryLayout<Params>.stride, index: 0)
                dispatch(enc, contacts, threads: max(activePairCount, 1))
                if contactInterval > 1, let local = bStagedLocal {
                    enc.setBuffer(bStaged, offset: 0, index: 4)
                    enc.setBuffer(local, offset: 0, index: 5)
                    dispatch(enc, contactsCaptureLocal, threads: max(activePairCount, 1))
                }
            }
        }
        try splitStage("Steel row assembly")

        // K3 rows
        bindPositionParameters()
        enc.setBuffer(bBodyQ, offset: 0, index: 1)
        enc.setBuffer(bRowBlockMeta, offset: 0, index: 2)
        enc.setBuffer(M("jointType"), offset: 0, index: 3)
        enc.setBuffer(M("jointQStart"), offset: 0, index: 4)
        enc.setBuffer(M("jointQdStart"), offset: 0, index: 5)
        enc.setBuffer(M("jointAncestor"), offset: 0, index: 6)
        enc.setBuffer(M("jointArticulation"), offset: 0, index: 7)
        enc.setBuffer(M("worldJointStart"), offset: 0, index: 8)
        enc.setBuffer(M("dofParams"), offset: 0, index: 9)
        enc.setBuffer(M("closures"), offset: 0, index: 10)
        enc.setBuffer(M("closureWorldStart"), offset: 0, index: 11)
        enc.setBuffer(bQ, offset: 0, index: 12)
        enc.setBuffer(bVHat, offset: 0, index: 13)
        enc.setBuffer(bControls, offset: 0, index: 14)
        enc.setBuffer(bClosureRowStart, offset: 0, index: 15)
        enc.setBuffer(bArtOrigin, offset: 0, index: 18)
        enc.setBuffer(bJointS, offset: 0, index: 19)
        enc.setBuffer(M("bodyJoint"), offset: 0, index: 20)
        enc.setBuffer(bRowJ, offset: 0, index: 21)
        enc.setBuffer(bRowPhi, offset: 0, index: 22)
        enc.setBuffer(bRowMu, offset: 0, index: 23)
        enc.setBuffer(bClosureMotion, offset: 0, index: 16)
        enc.setBuffer(bRowRest, offset: 0, index: 24)
        enc.setBuffer(bRowTargetVel, offset: 0, index: 25)
        enc.setBuffer(bRowType, offset: 0, index: 26)
        enc.setBuffer(bRowParent, offset: 0, index: 27)
        enc.setBuffer(bRowCount, offset: 0, index: 28)
        enc.setBuffer(M("artDofStart"), offset: 0, index: 29)
        enc.setBuffer(M("artDofCount"), offset: 0, index: 30)
        if usesColoredSchedule, let reserveClosureRows, let fillClosureRows {
            dispatch(enc, reserveClosureRows, threads: model.worldCount)
            dispatch(enc, fillClosureRows, threads: model.closureBodyA.count)
        } else {
            dispatch(enc, buildRows, threads: model.worldCount)
        }

        // K3b/c/d — contact rows: parallel demand count, serial per-world
        // scan (+ velocity-limit tail, preserving CPU row order), parallel
        // per-pair fill at the scanned offsets. Row order matches the
        // serial build exactly: pairs in order, slots in order.
        bindPositionParameters()
        enc.setBuffer(bStaged, offset: 0, index: 1)
        enc.setBuffer(bPairRowCount, offset: 0, index: 2)
        enc.setBuffer(bPairWrench, offset: 0, index: 3)
        enc.setBuffer(pairBodyA, offset: 0, index: 4)
        enc.setBuffer(pairBodyB, offset: 0, index: 5)
        enc.setBuffer(M("bodyJoint"), offset: 0, index: 6)
        enc.setBuffer(M("jointAncestor"), offset: 0, index: 7)
        enc.setBuffer(M("jointQdStart"), offset: 0, index: 8)
        enc.setBuffer(M("jointArticulation"), offset: 0, index: 9)
        enc.setBuffer(bArtOrigin, offset: 0, index: 10)
        enc.setBuffer(bJointS, offset: 0, index: 11)
        enc.setBuffer(bQdWork, offset: 0, index: 12)
        enc.setBuffer(bVHat, offset: 0, index: 13)
        enc.setBuffer(M("bodyRadius"), offset: 0, index: 14)
        enc.setBuffer(M("bodyAngularFriction"), offset: 0, index: 15)
        enc.setBuffer(M("staticAngularFriction"), offset: 0, index: 16)
        enc.setBuffer(M("artDofCount"), offset: 0, index: 17)
        dispatchPairs(pairCountK)

        bindPositionParameters()
        enc.setBuffer(worldPairStart, offset: 0, index: 1)
        enc.setBuffer(bPairRowCount, offset: 0, index: 2)
        enc.setBuffer(bPairRowOffset, offset: 0, index: 3)
        enc.setBuffer(bRowCount, offset: 0, index: 4)
        enc.setBuffer(M("worldJointStart"), offset: 0, index: 5)
        enc.setBuffer(M("jointType"), offset: 0, index: 6)
        enc.setBuffer(M("jointQdStart"), offset: 0, index: 7)
        enc.setBuffer(M("jointArticulation"), offset: 0, index: 8)
        enc.setBuffer(M("artDofStart"), offset: 0, index: 9)
        enc.setBuffer(M("artDofCount"), offset: 0, index: 10)
        enc.setBuffer(M("dofParams"), offset: 0, index: 11)
        enc.setBuffer(bVHat, offset: 0, index: 12)
        enc.setBuffer(bRowBlockMeta, offset: 0, index: 13)
        enc.setBuffer(bRowJ, offset: 0, index: 14)
        enc.setBuffer(bRowPhi, offset: 0, index: 15)
        enc.setBuffer(bRowMu, offset: 0, index: 16)
        enc.setBuffer(bRowRest, offset: 0, index: 17)
        enc.setBuffer(bRowTargetVel, offset: 0, index: 18)
        enc.setBuffer(bRowType, offset: 0, index: 19)
        enc.setBuffer(bRowParent, offset: 0, index: 20)
        enc.setBuffer(bPairWrench, offset: 0, index: 21)
        dispatch(enc, pairScanK, threads: model.worldCount)

        if options.frictionModel == .newtonFixedNormal {
            // Newton's fixed_normal rows (steel_friction_patch_fill).
            bindPositionParameters()
            for (index, buffer) in [bStaged, pairBodyA, pairBodyB, bPairRowOffset, M("bodyJoint"),
                                    M("jointArticulation"), M("jointQdStart"), M("jointAncestor"),
                                    M("artDofStart"), M("artDofCount"), bArtOrigin, bJointS,
                                    bBodyComWorld, bRowBlockMeta, bRowJ, bRowPhi, bRowMu, bRowRest,
                                    bRowTargetVel, bRowType, bRowParent, pairWorld, pairIdentity,
                                    pairContactSlot, bBodyQ, bBodyRowJ, M("bodyRadius"),
                                    bFrictionPatches, M("bodyAngularFriction"),
                                    M("staticAngularFriction")].enumerated() {
                enc.setBuffer(buffer, offset: 0, index: index + 1)
            }
            dispatchPairs(frictionPatchFillK)
        } else {
            bindPositionParameters()
            enc.setBuffer(bStaged, offset: 0, index: 1)
            enc.setBuffer(pairBodyA, offset: 0, index: 2)
            enc.setBuffer(pairBodyB, offset: 0, index: 3)
            enc.setBuffer(bPairRowOffset, offset: 0, index: 4)
            enc.setBuffer(M("bodyJoint"), offset: 0, index: 5)
            enc.setBuffer(M("jointArticulation"), offset: 0, index: 6)
            enc.setBuffer(M("jointQdStart"), offset: 0, index: 7)
            enc.setBuffer(M("jointAncestor"), offset: 0, index: 8)
            enc.setBuffer(M("artDofStart"), offset: 0, index: 9)
            enc.setBuffer(M("artDofCount"), offset: 0, index: 10)
            enc.setBuffer(bArtOrigin, offset: 0, index: 11)
            enc.setBuffer(bJointS, offset: 0, index: 12)
            enc.setBuffer(bBodyComWorld, offset: 0, index: 13)
            enc.setBuffer(bRowBlockMeta, offset: 0, index: 14)
            enc.setBuffer(bRowJ, offset: 0, index: 15)
            enc.setBuffer(bRowPhi, offset: 0, index: 16)
            enc.setBuffer(bRowMu, offset: 0, index: 17)
            enc.setBuffer(bRowRest, offset: 0, index: 18)
            enc.setBuffer(bRowTargetVel, offset: 0, index: 19)
            enc.setBuffer(bRowType, offset: 0, index: 20)
            enc.setBuffer(bRowParent, offset: 0, index: 21)
            enc.setBuffer(pairWorld, offset: 0, index: 22)
            enc.setBuffer(bPairWrench, offset: 0, index: 23)
            enc.setBuffer(pairIdentity, offset: 0, index: 24)
            enc.setBuffer(pairContactSlot, offset: 0, index: 25)
            enc.setBuffer(bPatchSupport, offset: 0, index: 26)
            enc.setBuffer(bBodyQ, offset: 0, index: 27)
            enc.setBuffer(bPatchFrictionAnchor, offset: 0, index: 28)
            enc.setBuffer(bWarmStore, offset: 0, index: 29)
            enc.setBuffer(bBodyRowJ, offset: 0, index: 30)
            dispatchPairs(pairFillK)
        }
        try splitStage("Steel response")

        // K4 response + rhs.
        let colored = usesColoredSchedule
        bindPositionParameters()
        enc.setBuffer(bRowBlockMeta, offset: 0, index: 1)
        enc.setBuffer(M("dofArticulation"), offset: 0, index: 2)
        enc.setBuffer(M("artDofStart"), offset: 0, index: 3)
        enc.setBuffer(M("artLStart"), offset: 0, index: 6)
        enc.setBuffer(bL, offset: 0, index: 7)
        enc.setBuffer(bVHat, offset: 0, index: 8)
        enc.setBuffer(bRowCount, offset: 0, index: 9)
        enc.setBuffer(bRowJ, offset: 0, index: 10)
        enc.setBuffer(bRowPhi, offset: 0, index: 11)
        enc.setBuffer(bRowRest, offset: 0, index: 12)
        enc.setBuffer(bRowTargetVel, offset: 0, index: 13)
        enc.setBuffer(bRowType, offset: 0, index: 14)
        enc.setBuffer(bRowY, offset: 0, index: 15)
        enc.setBuffer(bRowDiag, offset: 0, index: 16)
        enc.setBuffer(bRowRhs, offset: 0, index: 17)
        enc.setBuffer(bRowMu, offset: 0, index: 4)
        // Event flags and tangent metrics must survive velocity-RHS assembly.
        enc.setBuffer(bRowSolveAux, offset: 0, index: 18)
        enc.setBuffer(bQdWork, offset: 0, index: 19)
        enc.setBuffer(bRowRhsU, offset: 0, index: 20)
        dispatch(enc, response, threads: model.worldCount * maxRows)
        if !model.closureBodyA.isEmpty {
            enc.setComputePipelineState(prepareClosures)
            enc.setBuffer(bRowJ, offset: 0, index: 4)
            enc.setBuffer(bRowY, offset: 0, index: 5)
            enc.setBuffer(bRowDiag, offset: 0, index: 6)
            enc.setBuffer(bRowParent, offset: 0, index: 9)
            enc.setBuffer(bClosureRowStart, offset: 0, index: 17)
            enc.setBuffer(bClosureFactors, offset: 0, index: 18)
            enc.dispatchThreadgroups(
                MTLSize(width: model.closureBodyA.count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        propagation?.encodePrepare(self, enc, bind: bindPositionParameters)
        if colored {
            enc.setComputePipelineState(fillZero)
            enc.setBuffer(bColorCounts, offset: 0, index: 0)
            var colorCount = UInt32(Self.colorBucketCount)
            enc.setBytes(&colorCount, length: 4, index: 1)
            dispatch(enc, fillZero, threads: Self.colorBucketCount)

            if hostColored {
                enc.setBuffer(bRowCount, offset: 0, index: 1)
                enc.setBuffer(bRowType, offset: 0, index: 2)
                enc.setBuffer(bRowParent, offset: 0, index: 3)
                enc.setBuffer(bColorMeta, offset: 0, index: 4)
                dispatch(enc, precoloredMeta, threads: model.worldCount)

                enc.setBuffer(bRowCount, offset: 0, index: 1)
                enc.setBuffer(bRowType, offset: 0, index: 2)
                enc.setBuffer(bRowBlockMeta, offset: 0, index: 3)
                enc.setBuffer(bColorCounts, offset: 0, index: 4)
                enc.setBuffer(bColorMeta, offset: 0, index: 5)
                enc.setBuffer(bRowColor, offset: 0, index: 6)
                dispatch(enc, precoloredCount,
                         threads: model.worldCount * maxRows)
            } else if model.articulationCount / max(model.worldCount, 1) > 1024 {
                // Threadgroup masks cover 1024 articulations per world; wider
                // worlds keep the device-mask walk.
                enc.setComputePipelineState(colorBodyUnits)
                bindPositionParameters()
                enc.setBuffer(bRowCount, offset: 0, index: 1)
                enc.setBuffer(bRowType, offset: 0, index: 2)
                enc.setBuffer(bRowParent, offset: 0, index: 3)
                enc.setBuffer(bBodyRowJ, offset: 0, index: 4)
                enc.setBuffer(bRowColor, offset: 0, index: 5)
                enc.setBuffer(bColorMeta, offset: 0, index: 6)
                enc.setBuffer(bArtColorMask, offset: 0, index: 7)
                enc.setBuffer(bColorCounts, offset: 0, index: 8)
                enc.setBuffer(bColorRoots, offset: 0, index: 9)
                enc.setBuffer(M("bodyJoint"), offset: 0, index: 10)
                enc.setBuffer(M("jointArticulation"), offset: 0, index: 11)
                var serialColorAssignment: UInt32 = 1
                enc.setBytes(&serialColorAssignment, length: 4, index: 12)
                enc.setBuffer(bRowBlockMeta, offset: 0, index: 13)
                enc.dispatchThreadgroups(
                    MTLSize(width: model.worldCount, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            } else {
                // Device coloring: stable root compaction, then the same
                // producer-order greedy palette as the host adapter, walked by
                // one SIMD group per world with masks in threadgroup memory.
                enc.setComputePipelineState(colorRoots)
                bindPositionParameters()
                enc.setBuffer(bRowCount, offset: 0, index: 1)
                enc.setBuffer(bRowType, offset: 0, index: 2)
                enc.setBuffer(bRowParent, offset: 0, index: 3)
                enc.setBuffer(bRowBlockMeta, offset: 0, index: 4)
                enc.setBuffer(bRowColor, offset: 0, index: 5)
                enc.setBuffer(bColorMeta, offset: 0, index: 6)
                enc.setBuffer(bArtColorMask, offset: 0, index: 7)
                enc.setBuffer(bColorRoots, offset: 0, index: 8)
                enc.dispatchThreadgroups(
                    MTLSize(width: model.worldCount, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
                enc.setBuffer(bColorMeta, offset: 0, index: 1)
                enc.setBuffer(bColorRoots, offset: 0, index: 2)
                enc.setBuffer(bBodyRowJ, offset: 0, index: 3)
                enc.setBuffer(M("bodyJoint"), offset: 0, index: 4)
                enc.setBuffer(M("jointArticulation"), offset: 0, index: 5)
                enc.setBuffer(bArtColorMask, offset: 0, index: 6)
                enc.setBuffer(bRowColor, offset: 0, index: 7)
                enc.setBuffer(bColorCounts, offset: 0, index: 8)
                enc.setBuffer(bColorMeta, offset: 0, index: 9)
                enc.setBuffer(bRowBlockMeta, offset: 0, index: 10)
                enc.setBuffer(bIdentityColor, offset: 0, index: 11)
                // Survivors keep their colors between full recolors.
                if stepCounter % Self.deviceRecolorInterval != 0 {
                    dispatch(enc, colorSurvivors, threads: model.worldCount * maxRows)
                }
                enc.setComputePipelineState(colorGreedy)
                enc.dispatchThreadgroups(
                    MTLSize(width: model.worldCount, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }

            enc.setComputePipelineState(colorPrefix)
            enc.setBuffer(bColorCounts, offset: 0, index: 0)
            enc.setBuffer(bColorOffsets, offset: 0, index: 1)
            enc.setBuffer(bColorCursors, offset: 0, index: 2)
            enc.setBuffer(bColorDispatchArgs, offset: 0, index: 3)
            // Independent rigid units retain one SIMD group per threadgroup;
            // linked articulation blocks retain their eight-group packing.
            var unitsPerGroup: UInt32 = coloredFreeRigidOnly ? 1 : 8
            enc.setBytes(&unitsPerGroup, length: 4, index: 4)
            dispatch(enc, colorPrefix, threads: 32, threadgroup: 32)

            if hostColored {
                enc.setBuffer(bRowCount, offset: 0, index: 1)
                enc.setBuffer(bRowType, offset: 0, index: 2)
                enc.setBuffer(bRowBlockMeta, offset: 0, index: 3)
                enc.setBuffer(bColorCursors, offset: 0, index: 4)
                enc.setBuffer(bColorUnits, offset: 0, index: 5)
                dispatch(enc, precoloredScatter,
                         threads: model.worldCount * maxRows)
            } else {
                enc.setComputePipelineState(colorBodyScatter)
                bindPositionParameters()
                enc.setBuffer(bRowColor, offset: 0, index: 4)
                enc.setBuffer(bColorCursors, offset: 0, index: 5)
                enc.setBuffer(bColorUnits, offset: 0, index: 6)
                enc.setBuffer(bColorMeta, offset: 0, index: 7)
                enc.setBuffer(bColorRoots, offset: 0, index: 8)
                dispatch(enc, colorBodyScatter,
                         threads: model.worldCount * maxRows)
            }
            if !hostColored || externalColoredWaveCount == Self.maxColoredWaves {
                enc.setComputePipelineState(orderOverflow)
                bindPositionParameters()
                enc.setBuffer(bRowCount, offset: 0, index: 1)
                enc.setBuffer(bRowType, offset: 0, index: 2)
                enc.setBuffer(bRowColor, offset: 0, index: 3)
                enc.setBuffer(bColorOffsets, offset: 0, index: 4)
                enc.setBuffer(bColorUnits, offset: 0, index: 5)
                enc.dispatchThreadgroups(indirectBuffer: bColorDispatchArgs,
                    indirectBufferOffset: Self.maxColoredWaves * 12,
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }
        }
        try splitStage("Steel warm start")

        // K6 GS position solve (init from v̂)
        func copyDofsInto(_ dst: MTLBuffer, from src: MTLBuffer) {
            enc.setComputePipelineState(copyDofs)
            enc.setBuffer(src, offset: 0, index: 0)
            enc.setBuffer(dst, offset: 0, index: 1)
            var n = UInt32(model.dofCount)
            enc.setBytes(&n, length: 4, index: 2)
            dispatch(enc, copyDofs, threads: model.dofCount)
        }
        func dispatchColoredWaves(
            _ wavePipeline: MTLComputePipelineState,
            colorBufferIndex: Int,
            overflow overflowPipeline: MTLComputePipelineState
        ) {
            enc.setComputePipelineState(wavePipeline)
            let waveCount = hostColored
                ? externalColoredWaveCount : Self.maxColoredWaves
            // Device-colored small batches run the whole sweep in one
            // threadgroup: one launch instead of one (mostly empty) indirect
            // launch per color slot. Units of a color are independent, so
            // each unit computes exactly what its own launch would.
            let fusedSweep = !hostColored && model.worldCount <= Self.fusedColoredSweepMaxWorlds
                && SteelScheduleOverrides.fusedColoredSweeps
            let tailStart = fusedSweep ? 0
                : hostColored && waveCount - externalColoredTailStart >= 2
                ? externalColoredTailStart : waveCount
            for color in 0..<tailStart {
                var value = UInt32(color)
                enc.setBytes(&value, length: 4, index: colorBufferIndex)
                enc.dispatchThreadgroups(
                    indirectBuffer: bColorDispatchArgs,
                    indirectBufferOffset: color * 12,
                    threadsPerThreadgroup: MTLSize(
                        width: coloredFreeRigidOnly ? 32 : 256, height: 1, depth: 1))
            }
            if tailStart < waveCount {
                var range = SIMD2<UInt32>(UInt32(tailStart), UInt32(waveCount))
                enc.setBytes(&range, length: MemoryLayout.size(ofValue: range), index: colorBufferIndex)
                let tail = usesPairUnits ? gsSolveContactPairsTail : gsSolveContactTail
                enc.setComputePipelineState(tail)
                let width = fusedSweep
                    ? min(Self.fusedColoredSweepThreads, tail.maxTotalThreadsPerThreadgroup) / 32 * 32
                    : 256
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
            }
            // An external graph using fewer than all colors cannot overflow.
            // Avoid encoding a zero-work dispatch on every sweep in that case.
            if !hostColored || waveCount == Self.maxColoredWaves {
                enc.setComputePipelineState(overflowPipeline)
                enc.dispatchThreadgroups(
                    indirectBuffer: bColorDispatchArgs,
                    indirectBufferOffset: Self.maxColoredWaves * 12,
                    threadsPerThreadgroup: MTLSize(
                        width: 32, height: 1, depth: 1))
            }
        }
        func encodeContactTrees(_ pp: inout Params, rhs: MTLBuffer) {
            guard let contactTrees, pp.contactRegularization==0, pp.frictionEnabled != 0,
                  pp.patchWrench != 0, pp.iterations>0 else { return }
            enc.setComputePipelineState(contactTrees)
            enc.setBytes(&pp,length:MemoryLayout<Params>.stride,index:0)
            let buffers=[M("artDofStart"),M("artDofCount"),M("artRootIsFree"),M("artLStart"),
                bRowBlockMeta,bRowType,bRowParent,bRowJ,bRowY,bL,bVHat,rhs,bRowMu,bPatchSupport,
                bTreeValues,bTreeGraph,M("dofArticulation"),bRowCount,bRowLambda,bVOut,bTreeRows,bRowPhi,bRowSolveAux,bRowRest,bPatchFrictionAnchor]
            for (i,b) in buffers.enumerated(){enc.setBuffer(b,offset:0,index:i+1)}
            let width=min(256,contactTrees.maxTotalThreadsPerThreadgroup,
                max(32,((capacity.maxRowsPerWorld+31)/32)*32))
            enc.dispatchThreadgroups(MTLSize(width:model.worldCount,height:1,depth:1),
                threadsPerThreadgroup:MTLSize(width:width,height:1,depth:1))
        }
        func encodeGS(_ pp: inout Params, rhs: MTLBuffer,
                      pipeline: MTLComputePipelineState, colored: Bool) {
            if let propagation {
                propagation.encodeSolve(self, enc, params: &pp, rhs: rhs,
                                        colored: solveMode == .colored)
                return
            }
            func bindRows() {
                enc.setBytes(&pp, length: MemoryLayout<Params>.stride, index: 0)
                enc.setBuffer(bRowBlockMeta, offset: 0, index: 1)
                enc.setBuffer(bRowCount, offset: 0, index: 3)
                enc.setBuffer(bRowJ, offset: 0, index: 4)
                enc.setBuffer(bRowY, offset: 0, index: 5)
                enc.setBuffer(bRowDiag, offset: 0, index: 6)
                enc.setBuffer(rhs, offset: 0, index: 7)
                enc.setBuffer(bRowType, offset: 0, index: 8)
                enc.setBuffer(bRowParent, offset: 0, index: 9)
                enc.setBuffer(bRowMu, offset: 0, index: 10)
                enc.setBuffer(bRowLambda, offset: 0, index: 11)
                enc.setBuffer(bVOut, offset: 0, index: 12)
                enc.setBuffer(bPatchSupport, offset: 0, index: 13)
                enc.setBuffer(bRowSolveAux, offset: 0, index: 14)
                enc.setBuffer(bRowRest, offset: 0, index: 15)
                enc.setBuffer(bPatchFrictionAnchor, offset: 0, index: 16)
                enc.setBuffer(bClosureFactors, offset: 0, index: 18)
                enc.setBuffer(bTreeRows,offset:0,index:19)
            }
            if !colored {
                bindRows()
                enc.setComputePipelineState(pipeline)
            }
            let closureScratchBytes = model.closureBodyA.isEmpty ? 0 : 48 * 4
            if colored {
                // Pair units keep both row blocks in SIMD lanes; wider
                // articulation blocks retain the generic cooperative unit.
                let unitPipeline = usesPairUnits
                    ? gsSolveContactPairs : gsSolveContactUnits
                let overflowPipeline = gsSolveContactOverflow
                let originalPass = pp.velocityPass
                let completion = min(Int(pp.iterations),
                    options.impactCompletionIterations ?? Int(pp.iterations))
                let iterations = originalPass != 0
                    ? Int(needsImpactPass ? max(Int(pp.velocityIterations), completion)
                                          : Int(pp.velocityIterations))
                    : Int(pp.iterations)

                // Both free and linked bodies update generalized velocities
                // directly, including in the serial overflow tail. Each
                // contact unit owns one SIMD group in its existing launch layout.
                func bindContactRows() {
                    bindRows()
                    enc.setBuffer(bColorOffsets, offset: 0, index: 17)
                    enc.setBuffer(bColorUnits, offset: 0, index: 18)
                    enc.setBuffer(bRowColor, offset: 0, index: 20)
                    enc.setBuffer(bTreeRows, offset: 0, index: 21)
                }
                let rebindContacts = (!coloredFreeRigidOnly && hasJointSolverRows)
                    || closureScratchBytes > 0
                if !rebindContacts { bindContactRows() }
                for iteration in 0..<iterations {
                    if debugGroups { enc.pushDebugGroup("sweep \(iteration + 1)/\(iterations)") }
                    defer { if debugGroups { enc.popDebugGroup() } }
                    // Complete impacts with the same parallel schedule. Extra
                    // sweeps skip worlds without arrivals on the device.
                    if originalPass != 0 && iteration >= Int(pp.velocityIterations) {
                        pp.velocityPass = 2
                    }
                    pp.sweepIndex = UInt32(iteration)
                    if pp.residualTolerance > 0 {
                        // Clear this sweep's residual slot; the previous
                        // sweep's slot is what the units consult.
                        enc.setComputePipelineState(fillZero)
                        enc.setBuffer(bSweepResidual,
                                      offset: (iteration & 1) * model.worldCount * 4, index: 0)
                        var count = UInt32(model.worldCount)
                        enc.setBytes(&count, length: 4, index: 1)
                        dispatch(enc, fillZero, threads: model.worldCount)
                    }
                    // Closures and contacts have their own passes. Without
                    // limits or bounded drives this kernel would only walk
                    // every emitted row and skip it, once per solver sweep.
                    if !coloredFreeRigidOnly && hasJointSolverRows {
                        bindRows()
                        enc.setComputePipelineState(gsSolveGeneralized)
                        enc.dispatchThreadgroups(
                            MTLSize(width: model.worldCount, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    }

                    if rebindContacts { bindContactRows() }
                    else { enc.setBytes(&pp, length: MemoryLayout<Params>.stride, index: 0) }
                    enc.setBuffer(bSweepResidual, offset: 0, index: 22)
                    dispatchColoredWaves(
                        unitPipeline, colorBufferIndex: 19,
                        overflow: overflowPipeline)

                    if closureScratchBytes > 0 {
                        bindRows()
                        enc.setComputePipelineState(gsSolveClosures)
                        enc.setBuffer(bColorMeta, offset: 0, index: 19)
                        enc.setBuffer(bClosureRowStart, offset: 0, index: 16)
                        enc.setBuffer(M("closureWaveOrder"), offset: 0, index: 17)
                        enc.setBuffer(M("closureWaveStart"), offset: 0, index: 20)
                        enc.setBuffer(M("closureWorldWaveStart"), offset: 0, index: 21)
                        let groups = min(closureSchedule.parallelism,
                            max(1,gsSolveClosures.maxTotalThreadsPerThreadgroup/32))
                        enc.setThreadgroupMemoryLength(
                            groups * closureScratchBytes, index: 0)
                        enc.dispatchThreadgroups(
                            MTLSize(width: model.worldCount,
                                    height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(
                                width: 32 * groups, height: 1, depth: 1))
                    }
                }
                pp.velocityPass = originalPass
                return
            }
            if serialWorldDofs > 0 {
                let threads = min(128, pipeline.maxTotalThreadsPerThreadgroup)
                enc.setThreadgroupMemoryLength(16, index: 0)
                enc.setThreadgroupMemoryLength(16, index: 1)
                enc.dispatchThreadgroups(
                    MTLSize(width: (model.worldCount + threads - 1) / threads, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
                return
            }
            // Compact baseline: up to four independent worlds share a
            // threadgroup, one simdgroup and one velocity slice per world.
            let worldDofs = model.dofCount / model.worldCount
            guard worldDofs > 0 else { return }
            let perWorldBytes = ((worldDofs * 4 + 15) / 16) * 16
            let serialClosureBytes = 48 * MemoryLayout<Float>.stride
            let worldsPerTg = max(1, min(4,
                device.maxThreadgroupMemoryLength
                    / max(perWorldBytes + serialClosureBytes, 1)))
            enc.setThreadgroupMemoryLength(worldsPerTg * perWorldBytes, index: 0)
            enc.setThreadgroupMemoryLength(
                worldsPerTg * serialClosureBytes, index: 1)
            let tgs = (model.worldCount + worldsPerTg - 1) / worldsPerTg
            enc.dispatchThreadgroups(
                MTLSize(width: tgs, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32 * worldsPerTg, height: 1, depth: 1))
        }
        linkedFlow?.predict(self, enc, p)
        copyDofsInto(bVOut, from: bVHat)
        if !options.contactWarmStart {
            enc.setComputePipelineState(fillZero)
            enc.setBuffer(bWarmStore, offset: 0, index: 0)
            var warmCount = UInt32(bWarmStore.length / 4)
            enc.setBytes(&warmCount, length: 4, index: 1)
            dispatch(enc, fillZero, threads: Int(warmCount))
        }
        // Warm start: seed row impulses by contact identity and realize
        // them in the velocity state before the first sweep.
        enc.setComputePipelineState(warmSeed)
        bindPositionParameters()
        enc.setBuffer(bRowBlockMeta, offset: 0, index: 1)
        enc.setBuffer(bRowCount, offset: 0, index: 2)
        enc.setBuffer(bWarmStore, offset: 0, index: 3)
        enc.setBuffer(bRowLambda, offset: 0, index: 4)
        enc.setBuffer(bPositionLambda, offset: 0, index: 5)
        enc.setBuffer(bRowType, offset: 0, index: 6)
        enc.setBuffer(bRowParent, offset: 0, index: 7)
        enc.setBuffer(bPatchFrictionAnchor, offset: 0, index: 8)
        enc.setBuffer(bRowSolveAux, offset: 0, index: 9)
        enc.setBuffer(bRowRest, offset: 0, index: 10)
        if let linkedFlow {
            enc.setBuffer(linkedFlow.stageVelocity, offset: 0, index: 11)
            enc.setBuffer(bRowJ, offset: 0, index: 12)
            enc.setBuffer(bRowRhs, offset: 0, index: 13)
        }
        dispatch(enc, warmSeed, threads: model.worldCount * maxRows)
        if colored || linkedFlow != nil {
            enc.setComputePipelineState(warmApplyGeneralizedPrefix)
            bindPositionParameters()
            enc.setBuffer(bRowBlockMeta, offset: 0, index: 1)
            enc.setBuffer(bRowLambda, offset: 0, index: 2)
            enc.setBuffer(bRowY, offset: 0, index: 3)
            enc.setBuffer(bVOut, offset: 0, index: 4)
            enc.setBuffer(bColorMeta, offset: 0, index: 5)
            enc.setBuffer(bRowCount, offset: 0, index: 6)
            // A generic colored model with no linked flow walks only the
            // limit-and-closure prefix here; its contact rows follow in the
            // parallel row kernel. Independent rigid worlds and linked flow
            // keep the whole ordered walk, avoiding coordinate conversions
            // and nondeterministic contact accumulation respectively.
            let splitContacts = !coloredFreeRigidOnly && linkedFlow == nil && hostColored
            var prefixOnly: UInt32 = splitContacts ? 1 : 0
            enc.setBytes(&prefixOnly, length: 4, index: 7)
            // One thread per world coordinate (up to the pipeline's limit).
            let worldDofs = model.dofCount / max(model.worldCount, 1)
            let warmThreads = min((worldDofs + 31) / 32 * 32,
                                  warmApplyGeneralizedPrefix.maxTotalThreadsPerThreadgroup / 32 * 32)
            enc.dispatchThreadgroups(
                MTLSize(width: model.worldCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: max(warmThreads, 32), height: 1, depth: 1))
            if splitContacts {
                enc.setComputePipelineState(warmApplyGeneralizedRows)
                bindPositionParameters()
                enc.setBuffer(bRowBlockMeta, offset: 0, index: 1)
                enc.setBuffer(bRowLambda, offset: 0, index: 2)
                enc.setBuffer(bRowY, offset: 0, index: 3)
                enc.setBuffer(bVOut, offset: 0, index: 4)
                enc.setBuffer(bColorMeta, offset: 0, index: 5)
                enc.setBuffer(bRowCount, offset: 0, index: 6)
                dispatch(enc, warmApplyGeneralizedRows,
                         threads: model.worldCount * maxRows)
            }
        }
        if let linkedFlow {
            p.positionPhase = 1 // Generalized warm apply already realized the seed.
            linkedFlow.acceptWarmStart(self,enc,p,rhs:bRowRhs)
        }
        if contactTrees != nil && p.contactRegularization==0 && p.frictionEnabled != 0 && p.patchWrench != 0 && p.iterations>0 {
            encodeContactTrees(&p,rhs:bRowRhs)
        }
        try splitStage("Steel position solve")
        encodeGS(&p, rhs: bRowRhs, pipeline: gsSolve, colored: colored)

        if let linkedFlow {
            var refinement = p
            refinement.positionPhase = 2
            refinement.iterations = min(refinement.iterations,2)
            linkedFlow.beginContactCorrection(self,enc,refinement)
            for _ in 0..<2 {
                linkedFlow.updateCurvatureTargets(self,enc,refinement,sign:-1)
                linkedFlow.predict(self,enc,refinement,velocity:bVOut)
                linkedFlow.updateCurvatureTargets(self,enc,refinement,sign:1)
                encodeGS(&refinement,rhs:bRowRhs,pipeline:gsSolve,colored:colored)
            }
        }
        try splitStage("Steel warm persistence")

        // Persist POSITION-pass lambdas for next frame's warm start,
        // before the relax pass mutates them: relax-final impulses lack
        // the bias share and under-seed the next position solve
        // (matches the CPU solver's store point).
        if useExternalContacts {
            enc.setComputePipelineState(warmClearActiveHistory)
            enc.setBuffer(bExternalPairIdentity, offset: 0, index: 0)
            enc.setBuffer(bWarmStore, offset: 0, index: 1)
            var activePairs = UInt32(p.pairCount)
            if let devicePairCount { enc.setBuffer(devicePairCount,offset:0,index:2) }
            else { enc.setBytes(&activePairs, length: 4, index: 2) }
            var closureStart = UInt32(
                warmPairCapacity * SteelWarmLayout.rowsPerPair)
            var closureRows = UInt32(model.closureBodyA.count * 6)
            enc.setBytes(&closureStart, length: 4, index: 3)
            enc.setBytes(&closureRows, length: 4, index: 4)
            let clearThreads = max(
                Int(activePairs) * SteelWarmLayout.rowsPerPair,
                Int(closureRows))
            if let devicePairDispatch {
                enc.dispatchThreadgroups(indirectBuffer:devicePairDispatch,indirectBufferOffset:12,
                    threadsPerThreadgroup:MTLSize(width:64,height:1,depth:1))
            } else if clearThreads > 0 {
                dispatch(enc, warmClearActiveHistory,
                         threads: clearThreads)
            }
        } else {
            enc.setComputePipelineState(fillZero)
            enc.setBuffer(bWarmStore, offset: 0, index: 0)
            var warmN = UInt32(bWarmStore.length / 4)
            enc.setBytes(&warmN, length: 4, index: 1)
            dispatch(enc, fillZero, threads: Int(warmN))
        }
        enc.setComputePipelineState(warmStoreK)
        bindPositionParameters()
        enc.setBuffer(bRowBlockMeta, offset: 0, index: 1)
        enc.setBuffer(bRowCount, offset: 0, index: 2)
        enc.setBuffer(bRowLambda, offset: 0, index: 3)
        enc.setBuffer(bWarmStore, offset: 0, index: 4)
        enc.setBuffer(bPositionLambda, offset: 0, index: 5)
        dispatch(enc, warmStoreK, threads: model.worldCount * maxRows)
        if let fractureK {
            enc.setComputePipelineState(fractureK)
            bindPositionParameters()
            enc.setBuffer(M("closures"), offset: 0, index: 1)
            enc.setBuffer(bWarmStore, offset: 0, index: 2)
            dispatch(enc, fractureK, threads: model.closureBodyA.count)
        }
        try splitStage("Steel velocity solve")

        func encodeIntegrate(positionVelocity: MTLBuffer,
                             finalVelocity: MTLBuffer) {
            bindPositionParameters()
            enc.setBuffer(M("artJointStart"), offset: 0, index: 1)
            enc.setBuffer(M("artDofStart"), offset: 0, index: 2)
            enc.setBuffer(M("artRootIsFree"), offset: 0, index: 3)
            enc.setBuffer(M("jointType"), offset: 0, index: 4)
            enc.setBuffer(M("jointParent"), offset: 0, index: 5)
            enc.setBuffer(M("jointChild"), offset: 0, index: 6)
            enc.setBuffer(M("jointQStart"), offset: 0, index: 7)
            enc.setBuffer(M("jointQdStart"), offset: 0, index: 8)
            enc.setBuffer(M("jointXc"), offset: 0, index: 9)
            enc.setBuffer(M("bodyCom"), offset: 0, index: 10)
            enc.setBuffer(positionVelocity, offset: 0, index: 11)
            enc.setBuffer(bQ, offset: 0, index: 12)
            enc.setBuffer(bQd, offset: 0, index: 13)
            enc.setBuffer(finalVelocity, offset: 0, index: 14)
            enc.setBuffer(M("artWorld"), offset: 0, index: 15)
            enc.setBuffer(bRowCount, offset: 0, index: 16)
            enc.setBuffer(bRunDiagnostics, offset: 0, index: 17)
            enc.setBuffer(M("bodyInertia"), offset: 0, index: 18)
            enc.setBuffer(M("dofParams"), offset: 0, index: 19)
            if hasCentroidalTranslation {
                enc.setBuffer(M("topo"), offset: 0, index: 20)
                enc.setBuffer(M("jointXp"), offset: 0, index: 21)
                enc.setBuffer(M("jointAxis"), offset: 0, index: 22)
                enc.setBuffer(M("bodyMass"), offset: 0, index: 23)
                enc.setBuffer(bBodyComWorld, offset: 0, index: 24)
                enc.setBuffer(bJointS, offset: 0, index: 25)
                enc.setBuffer(bCentroidalBias, offset: 0, index: 26)
                enc.setBuffer(linkedFlow?.centroidalTargets ?? bCentroidalBias, offset: 0, index: 28)
                enc.setBuffer(bVHat, offset: 0, index: 27)
            }
            enc.setBuffer(linkedFlow?.acceleration ?? bVOut, offset: 0, index: 29)
            enc.setBuffer(bArtAsleep, offset: 0, index: 30)
            dispatch(enc, integrate, threads: model.articulationCount)
        }

        // Newton's finish_patch_impulses on the final velocity.
        func encodeFrictionPatchFinish() {
            guard p.newtonFriction == 2 else { return }
            bindPositionParameters()
            for (index, buffer) in [bFrictionPatches, pairIdentity, bRowBlockMeta, bRowJ, bRowMu,
                                    bRowTargetVel, bRowLambda, bVOut, bRowParent].enumerated() {
                enc.setBuffer(buffer, offset: 0, index: index + 1)
            }
            dispatchPairs(frictionPatchFinishK)
        }

        let needsVelocitySolve = options.velocityIterations > 0 || needsImpactPass || linkedFlow != nil
        if needsVelocitySolve {
            // vSnap = vOut
            enc.setComputePipelineState(copyDofs)
            enc.setBuffer(bVOut, offset: 0, index: 0)
            enc.setBuffer(bVSnap, offset: 0, index: 1)
            var n = UInt32(model.dofCount)
            enc.setBytes(&n, length: 4, index: 2)
            dispatch(enc, copyDofs, threads: model.dofCount)

            // Finalize only speculative targets after the position solve.
            enc.setBytes(&pVel, length: MemoryLayout<Params>.stride, index: 0)
            enc.setBuffer(bRowBlockMeta, offset: 0, index: 1)
            enc.setBuffer(bVSnap, offset: 0, index: 4)
            enc.setBuffer(bRowCount, offset: 0, index: 5)
            enc.setBuffer(bRowJ, offset: 0, index: 6)
            enc.setBuffer(bRowPhi, offset: 0, index: 7)
            enc.setBuffer(bRowTargetVel, offset: 0, index: 9)
            enc.setBuffer(bRowType, offset: 0, index: 10)
            enc.setBuffer(bRowRhsU, offset: 0, index: 11)
            enc.setBuffer(bRowSolveAux, offset: 0, index: 12)
            dispatch(enc, velocityRhs, threads: model.worldCount * maxRows)

            linkedFlow?.acceptWarmStart(self,enc,pVel)
            encodeContactTrees(&pVel,rhs:bRowRhsU)
            // GS velocity pass continues on the position lambdas + vOut.
            encodeGS(&pVel, rhs: bRowRhsU,
                     pipeline: gsSolve,
                     colored: colored)
            if let linkedFlow {
                try splitStage("Steel kinetic drift")
                linkedFlow.encode(self, enc, p)
            }
            try splitStage("Steel integration")
            encodeFrictionPatchFinish()

            // Positions from vSnap; final qd from vOut (with root damping).
            encodeIntegrate(positionVelocity: bVSnap,
                            finalVelocity: bVOut)
        } else {
            try splitStage("Steel integration")
            encodeFrictionPatchFinish()
            encodeIntegrate(positionVelocity: bVOut,
                            finalVelocity: bVOut)
        }
        if debugGroups { enc.popDebugGroup() }
        return enc
    }
}

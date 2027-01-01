// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import Scene
import Collision
import Utils

/// A valid Steel model that exceeds a fixed Metal kernel resource limit.
/// Such a model may require `SteelCPUSolver`; runtime/compilation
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
            return "world DOF count \(count) exceeds the shared-memory Gauss-Seidel budget (\(limit))"
        }
    }
}

public enum SteelMetalRunError: Error, SteelRowCapacityError, CustomStringConvertible {
    case scratchAllocationFailed(name: String, bytes: Int)
    case commandBufferUnavailable
    case commandEncoderUnavailable
    case executionFailed(status: Int, message: String)
    case rowCapacityExceeded([SteelRowCapacityUsage])

    public var rowCapacityUsage: [SteelRowCapacityUsage]? {
        if case .rowCapacityExceeded(let usage) = self { return usage }
        return nil
    }
    case torsionCapacityExceeded(world: Int)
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
        case .torsionCapacityExceeded(let world):
            return "world \(world): incomplete contact or constraint rows with articulated torsion; increase the contact or constraint row capacity"
        case .rowCapacityExceeded(let usage):
            return SteelRowCapacityUsage.overflowSummary(usage)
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
public typealias SteelMetalContactStream = Scene.RigidContactMetalStream

/// Metal Steel backend. Throughput-oriented: every stage is batched
/// across worlds, per-articulation serial work is fused into single
/// kernels, and multiple physics steps are encoded into one command buffer
/// so command overhead amortizes across the batch. Numerics mirror
/// `SteelCPUSolver` (the oracle); parity is enforced by tests.
public final class SteelMetalSolver {
    public internal(set) var model: SteelModel {
        didSet {
            modelRevision &+= 1
            factorBufferZeroedForCompiled = false
        }
    }
    /// Optional Metal pipeline specialization hooks (fused dynamics / full-step injection).
    package var specializationHooks: SteelMetalSpecializationHooks? {
        didSet { factorBufferZeroedForCompiled = false }
    }
    /// True when `bL` was zero-filled on the GPU before sparse-`L` compiled dynamics ran and
    /// has not been overwritten by general dynamics or invalidated since.
    var factorBufferZeroedForCompiled = false
    /// True when the most recent `encodeStep` executed an injected `SteelMetalDynamicsEncoder`.
    public internal(set) var lastStepUsedSpecializedDynamics = false
    /// True when the most recent substep executed an injected specialized `steel_response` pipeline.
    public internal(set) var lastStepUsedSpecializedResponse = false
    /// True when the most recent substep executed an injected specialized `steel_gs_solve` pipeline.
    public internal(set) var lastStepUsedSpecializedGsSolve = false
    /// True when the most recent `run(...)` executed an installed `compiledFullStepHook`.
    public internal(set) var lastRunUsedSpecializedFullStep = false
    private var specializedConstraintLibraryBuilder: ((String, Int?, Bool?) throws -> MTLLibrary)?
    private let usesDeviceDynamicsScratch: Bool

    /// True when `bBodySpeed` was allocated with 7 floats/body for predictive speculative contacts.
    var predictsContactsForDynamics: Bool {
        predictContactsKernel != nil
            && bBodySpeed.length >= model.bodyCount * 7 * MemoryLayout<Float>.stride
    }

    /// Snapshot of runtime state and compiled shader layout for `SolverTools`.
    package var compilationProfile: SteelMetalCompilationProfile {
        SteelMetalCompilationProfile(
            worldLanes: worldLanes,
            serialWorldDofs: serialWorldDofs,
            colorGroups: colorGroups,
            longestFactorRow: longestFactorRow,
            factorRows: factorRows,
            closureScratchBytes: closureScratchBytes,
            maxWorldDofs: maxWorldDofs,
            usesCompactRows: usesCompactRows,
            usesDeviceDynamicsScratch: usesDeviceDynamicsScratch,
            predictsContacts: predictsContactsForDynamics,
            hasJointFrictionLoad: hasJointFrictionLoad,
            hasPrescribedMotion: hasPrescribedMotion,
            hasRodTree: rodTree != nil,
            hasClosureMotion: bClosureMotion != nil,
            hadSleepEnabledDuringRun: hadSleepEnabled,
            hasRecordingTape: recordingTape != nil,
            hasConstraintSolutionTape: constraintSolutionTape != nil,
            usesBodyWrenches: readsBodyWrenches,
            hasNonUniformGravityState: gravityState.usesAuthored || !gravityState.worldOverrides.isEmpty,
            canBuildSpecializedConstraintLibrary: specializedConstraintLibraryBuilder != nil,
            maxRowsPerWorld: capacity.maxRowsPerWorld,
            constraintFamilies: capacity.constraintFamilies)
    }

    /// Recompile the solver's constraint-stage Metal library with optional sparse-response helpers
    /// and/or `STEEL_WORLD_LANES` / `STEEL_DEVICE_SOLVE_LAMBDAS` overrides.
    package func makeSpecializedConstraintLibrary(
        extraHeader: String = "",
        worldLanesOverride: Int? = nil,
        deviceSolveLambdasOverride: Bool? = nil
    ) throws -> MTLLibrary? {
        try specializedConstraintLibraryBuilder?(
            extraHeader, worldLanesOverride, deviceSolveLambdasOverride)
    }
    /// Counts changes to `model`.
    public internal(set) var modelRevision = 0
    /// Read-only revision token for external compiled-kernel caches and invalidation hooks.
    public var currentModelRevision: Int { modelRevision }
    /// Number of built-in dynamic body-body candidate pairs in this solver.
    public var builtInPairCount: Int { pairCount }
    /// Optional compiled full-step kernel hook for contact-free batched runs on `SteelMetalSolver`.
    /// Returning `true` encodes all `steps` in the hook; returning `false` falls back cleanly.
    public var compiledFullStepHook: ((SteelMetalCompiledFullStepContext) -> Bool)?
    /// Frames of bodies whose mass properties were edited, in the edits' frame (`setBodyMassProperties`).
    var authoredBodyFrames: [Int: SteelAuthoredBodyFrames] = [:]
    public let capacity: SteelCapacity
    public let contactStorage: SteelContactStorage
    var hasJointPositionLimits: Bool
    let hasCompiledVelocityPrescale: Bool
    let hasJointFrictionLoad: Bool
    let hasCompiledPassiveMaterial, hasCompiledLimitedDrive: Bool
    var usesBodyCorrectionLimits: Bool
    var usesPassiveMaterial: Bool
    var prescalesJointVelocities: Bool
    var clampsDrivenVelocities: Bool

    private let compiledCoupledFrictionMode: UInt32
    public let observables: SteelObservables
    var bObservationTime: MTLBuffer?
    /// `.bodyParentForce` only: the published wrenches, six floats per body (shared), and
    /// six float4 per body that steel_dynamics fills for steel_parent_wrenches.
    var bBodyParentForce, bParentWrenchBodies: MTLBuffer?
    let parentWrenches: MTLComputePipelineState?
    private var observationLibrary: (() throws -> MTLLibrary)?
    private var makeConstraintPullbackLibrary: ((Bool) throws -> MTLLibrary)?
    private var physicalReverse: MTLComputePipelineState?
    private var physicalReverseLibrary: MTLLibrary?
    private var residualPullback: MTLComputePipelineState?
    private var captureTargetSlopes, linearizedVelocityRhs: MTLComputePipelineState?
    weak var differentiableCollisionProducer: RigidContactGPUProducer?
    private(set) var constraintPullbackLibrary: MTLLibrary?
    private(set) var constraintTargetPullback: MTLComputePipelineState?
    private(set) var constraintPullback: MTLComputePipelineState?
    var contactDifferentialShapes: MTLBuffer?
    let backwardWorkspace = SteelBackwardWorkspacePool()
    private(set) var constraintSolutionTape: SteelConstraintSolutionTape?

    private var tapeRowBytes = 0
    var hasObservedRows: Bool { !observables.isEmpty || observationLibrary == nil }
    public var options: SteelOptions {
        didSet {
            if options.angularDamping != oldValue.angularDamping { invalidateMassMatrix() }
        }
    }
    /// Newton `articulated_contact_response`, fixed at construction.
    public let articulatedContactResponse: SteelArticulatedContactResponse
    /// The Newton options this solver runs.
    public let configuration: SteelSolverConfiguration
    let colorGroups: Int
    var propagation: SteelMetalPropagation?
    /// Power-of-two row block storage specialized to the model.
    public let rowBlockDofs: Int
    /// True when worlds within this solver have distinct topologies/DOF counts (CSR layout).
    public let isHeterogeneousWorlds: Bool
    /// Maximum DOFs in any single world of this solver.
    let maxWorldDofs: Int
    /// True when `bRowY` is stored compactly per world (`worldRowStart[w] + i`) for O(sum rows_w) sparse memory & L2 streaming.
    public let usesCompactRows: Bool
    /// Positive for private one-lane worlds, zero for cooperative worlds.
    let serialWorldDofs: Int
    private let cooperativeLambdaBytes: Int
    private let closureScratchBytes: Int

    private static func alignedFloatBytes(_ count: Int) -> Int {
        (count * MemoryLayout<Float>.stride + 15) / 16 * 16
    }
    /// How the row solve lays worlds out on the GPU, for a tool to print.
    public var worldLayout: String {
        if serialWorldDofs > 0 { return "one world a lane (\(serialWorldDofs) dofs in private storage)" }
        if colorGroups > 1 { return "\(colorGroups) SIMD groups per world (ordered colors)" }
        if worldLanes < 32 { return "\(32 / worldLanes) worlds per SIMD group" }
        return "one world a SIMD group"
    }
    var rowStride: Int { 2 * rowBlockDofs }
    /// Runtime gravity, kept separate from immutable compiled topology.
    public var gravity: F3 {
        get { gravityState.uniform }
        set { setRuntimeUniformGravity(newValue) }
    }
    var gravityState: SteelGravityState
    var hasPrescribedMotion = false
    let supportsPrescription: Bool

    /// Replace gravity between completed runs. A single vector broadcasts to all worlds.
    public func setWorldGravity(_ vectors: [F3]) throws {
        try setRuntimeWorldGravity(vectors)
    }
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
    let publishPrescribedMotion: MTLComputePipelineState?
    let publishLinkRotations: MTLComputePipelineState
    let dynamics: MTLComputePipelineState
    let dynamicsTG: MTLComputePipelineState?
    struct MassFactorDispatch {
        let pipeline: MTLComputePipelineState
        var count: Int
        let sparseWarps: Int
        let sparseGroups: [SparseMassPlan.Group]
    }
    struct SparseMassDispatchParams {
        var groupCount: UInt32
        var planOffset: UInt32
        var dofCount: UInt32
        var nonzeroCount: UInt32
        var levelCount: UInt32
        var orderOffset: UInt32
    }
    static let denseMassBatchLimit = 128
    let groupedMassFactor: MassFactorDispatch?
    var groupedMassFactorCount: Int { groupedMassFactor?.count ?? 0 }
    package var sparseMassGroupCount: Int { groupedMassFactor?.sparseGroups.count ?? 0 }
    package var hasMultiTopologySparseMass: Bool { (groupedMassFactor?.sparseGroups.count ?? 0) > 1 }
    let assemblesMassInThreadgroup: Bool
    let dynamicsSingleThreadgroup: Bool
    var contacts: MTLComputePipelineState
    /// Built-in contact reuse across substeps (`contactCadence`).
    let contactsCaptureLocal: MTLComputePipelineState
    let contactsRefresh: MTLComputePipelineState
    let contactsGate: MTLComputePipelineState
    var externalContacts: MTLComputePipelineState
    /// Body-pair contact reduction after staging (`steel_reduce_contacts`).
    let reducePrimitiveManifold: MTLComputePipelineState
    let reduceSupportPolygon: MTLComputePipelineState
    let predictContactsKernel: MTLComputePipelineState?
    let supportsFreeAngularMaterials: Bool
    var externalAdhesiveCount = 0, builtinAdhesiveCount = 0
    var reduceContacts: MTLComputePipelineState
    let reductionLibrary: MTLLibrary
    let buildRows: MTLComputePipelineState
    let fillClosureRows: MTLComputePipelineState?
    let pairCountK: MTLComputePipelineState
    let pairScanK: MTLComputePipelineState
    var articulatedTorsionK: MTLComputePipelineState?
    /// Fixed-normal friction rows and persistent patch anchor release.
    struct CompoundPatches {
        static let savedStride = 48 + SteelMetalSolver.frictionPatchPairStride
        let order, build, link, save: MTLComputePipelineState
        let indices, history: MTLBuffer
    }
    static func compoundLinkWords(rows: Int) -> Int { (rows + 3) & ~3 }
    var compoundPatches: CompoundPatches?
    private let hasExternalCompoundShapes: Bool
    var frictionPatchFillK: MTLComputePipelineState
    let newtonWarmSeed: MTLComputePipelineState?
    let newtonWarmStore: MTLComputePipelineState?
    let frictionPatchFinishK: MTLComputePipelineState
    let response: MTLComputePipelineState
    let rowDispatchArgs: MTLComputePipelineState
    let bRowDispatchArgs: MTLBuffer
    let prepareClosures: MTLComputePipelineState
    let velocityRhs: MTLComputePipelineState
    /// Each world's solve units and their count (`steel_solve_plan`).
    let bSolveUnits, bSolveUnitCount: MTLBuffer
    let gsSolve, solvePlan: MTLComputePipelineState
    /// World-minor copies of the solve's inputs (one world a lane, factor rows): meta, entries,
    /// floats (diag, rhs, mu, static mu), flags, ints (type, parent), impulses.
    var packedRows: [MTLBuffer] = []
    var packRows, unpackImpulses: MTLComputePipelineState?
    /// The most SIMD groups the row solve has had executing at once (STEEL_COUNT_RESIDENT=1 builds).
    public var residentSolveGroupPeak: Int {
        Int(bSolveUnitCount.contents().load(fromByteOffset: 4 * (model.worldCount + 1), as: UInt32.self))
    }
    /// steel_gs_solve's indices of the packed rows (meta, entries, floats, flags, ints, impulses).
    static let packedRowIndices = [2, 17, 27, 28, 29, 30]
    let copyDofs: MTLComputePipelineState
    var kickDifferential: SteelKickDifferential?
    var pinchBlocks: SteelPinchBlocks?
    var closureDirect: SteelMetalClosureDirect?
    let pinchBlocksInactiveReason: String?
    let integrate: MTLComputePipelineState
    let warmSeed: MTLComputePipelineState
    let warmClearActiveHistory: MTLComputePipelineState
    let warmStoreK: MTLComputePipelineState
    let storeClosureLoads: MTLComputePipelineState?
    let fractureK: MTLComputePipelineState?
    let fillZero: MTLComputePipelineState
    let fillZeroUnlessGrown: MTLComputePipelineState

    // Larger trees keep their dynamics workspace in model-sized device buffers.
    // Small trees retain the private-array specialization.
    static let privateDynamicsWidth = 256
    /// Worlds from which a world of more than 32 dofs is solved one to a lane, and the most dofs
    /// such a world may have (`packWorlds` in `init`).
    static let packedWorldsFrom = 512, packedDofsLimit = 4096
    static let slotsPerPair = 8
    /// Witness offsets and tangential separation of a staged contact (StagedLocal).
    static let stagedLocalStride = 48
    /// Closure record layout on the device: meta, rA, rB, restRotation,
    /// fracture, target linear and target angular velocity, as 16-byte words.
    static let closureWords = 8
    let hasCables: Bool
    let hasCableClosures: Bool
    var closureRecordWords: Int { hasCableClosures ? 16 : Self.closureWords }
    var bCableJoints: MTLBuffer?
    var bCableState: MTLBuffer?
    var rodTree: SteelMetalRodTree?
    /// Two transforms, two header vectors and eight 112-byte anchor records.
    static let frictionPatchPairStride = 32 + 32 + 16 + 16 + 8 * 112
    /// Optional Metal 4 placement sparse context and buffers (macOS 26+).
    /// Stored as `AnyObject` to keep the class compatible with the `.macOS(.v14)` deployment target.
    private var sparseContextStorage: AnyObject?
    private var sparseRowEntries: [(buffer: AnyObject, bytesPerRow: Int)] = []
    private var sparseCompactYEntry: (buffer: AnyObject, bytesPerRow: Int)? = nil
    private var sparsePairSlotEntries: [(buffer: AnyObject, bytesPerSlot: Int)] = []
    private var sparseTotalPairEntries: [(buffer: AnyObject, bytesPerPair: Int)] = []

    /// Active mapped row capacity per world (`<= maxRows`). With sparse buffers on macOS 26+,
    /// starts below `maxRows` for large virtual caps and grows on demand without reallocating.
    public private(set) var mappedRowCapacity: Int
    /// Active mapped compacted total rows across all worlds for `bRowY` when `usesCompactRows` is true.
    public private(set) var mappedCompactYRows: Int
    /// Active mapped per-world pair slots (`<= capacity.maxContactPairsPerWorld`) for slot-major
    /// sparse contact-history buffers (`bFrictionPatches`, `compoundPatches.history`).
    public private(set) var mappedPairSlots: Int
    /// Active mapped compacted total pairs (`<= warmPairCapacity`) for flat sparse pair buffers
    /// (`bStaged`, `bStagedLocal`).
    public private(set) var mappedTotalPairs: Int

    /// Total physical resident bytes currently mapped across sparse row buffers (0 when dense).
    public var sparseRowResidentBytes: Int {
        guard #available(macOS 26.0, iOS 26.0, *) else { return 0 }
        let base = sparseRowEntries.reduce(0) { sum, entry in
            sum + ((entry.buffer as? MetalSparseBuffer)?.residentBytes ?? 0)
        }
        let compact = (sparseCompactYEntry?.buffer as? MetalSparseBuffer)?.residentBytes ?? 0
        return base + compact
    }

    /// Total virtual bytes reserved across sparse row buffers (0 when dense).
    public var sparseRowVirtualBytes: Int {
        guard #available(macOS 26.0, iOS 26.0, *) else { return 0 }
        let base = sparseRowEntries.reduce(0) { sum, entry in
            sum + ((entry.buffer as? MetalSparseBuffer)?.virtualLength ?? 0)
        }
        let compact = (sparseCompactYEntry?.buffer as? MetalSparseBuffer)?.virtualLength ?? 0
        return base + compact
    }

    /// Whether this solver uses Metal 4 placement sparse row buffers.
    public var usesSparseRowBuffers: Bool { !sparseRowEntries.isEmpty || sparseCompactYEntry != nil }
    /// Whether `bFrictionPatches` / `compoundPatches.history` / `bNewtonWarmNormals` use slot-major sparse buffers.
    public var usesSparsePairSlots: Bool { !sparsePairSlotEntries.isEmpty }
    /// Whether `bWarmStore` uses slot-major sparse buffers.
    public private(set) var usesSparseWarmStore: Bool = false
    /// Whether `bStaged` / `bStagedLocal` / `bExternalContactSlot` use flat prefix sparse buffers.
    public var usesSparseTotalPairs: Bool { !sparseTotalPairEntries.isEmpty }

    /// Synchronize any pending Metal 4 sparse page mapping updates onto `commandBuffer`
    /// before encoding compute passes. Safe no-op when dense or no mappings changed.
    public func syncSparseMappings(to commandBuffer: MTLCommandBuffer) {
        guard #available(macOS 26.0, iOS 26.0, *),
              let ctx = sparseContextStorage as? MetalSparseContext
        else { return }
        ctx.syncBeforeSubmit(to: commandBuffer)
    }

    /// Exposed for sharing one `MetalSparseContext` across solver buckets and collision producers.
    package var sparseContext: AnyObject? { sparseContextStorage }
    /// Exposed for sharing one `MTLCommandQueue` across solver buckets and collision producers.
    package var commandQueue: MTLCommandQueue { queue }

    /// Explicitly register all solver sparse buffers and backing heaps on `encoder`.
    /// Intended for external command queues (e.g. MLX `step_encoded`) without an attached residency set.
    public func useSparseResources(on encoder: MTLComputeCommandEncoder) {
        guard #available(macOS 26.0, iOS 26.0, *) else { return }
        for entry in sparseRowEntries {
            if let sparse = entry.buffer as? MetalSparseBuffer {
                encoder.useResource(sparse.mtlBuffer, usage: [.read, .write])
            }
        }
        if let entry = sparseCompactYEntry, let sparse = entry.buffer as? MetalSparseBuffer {
            encoder.useResource(sparse.mtlBuffer, usage: [.read, .write])
        }
        for entry in sparsePairSlotEntries {
            if let sparse = entry.buffer as? MetalSparseBuffer {
                encoder.useResource(sparse.mtlBuffer, usage: [.read, .write])
            }
        }
        for entry in sparseTotalPairEntries {
            if let sparse = entry.buffer as? MetalSparseBuffer {
                encoder.useResource(sparse.mtlBuffer, usage: [.read, .write])
            }
        }
        if let ctx = sparseContextStorage as? MetalSparseContext {
            ctx.useActiveHeaps(on: encoder)
        }
    }

    /// Set by `SteelResidentSolver` when the external contact producer has unmapped sparse headroom.
    var producerHasSparseHeadroom = false
    /// Row demand recorded by the GPU when a substep exceeded `mappedRowCapacity` below `maxRows`.
    func sparseGrowDemand() -> Int {
        let counts = bRowCount.contents().assumingMemoryBound(to: Int32.self)
        return Int(counts[model.worldCount * 4])
    }

    /// First stepIndex (1-based `stepCounter + 1`) that triggered a sparse grow abort, or nil.
    func sparseGrowFirstStepIndex() -> Int? {
        let counts = bRowCount.contents().assumingMemoryBound(to: UInt32.self)
        let idx = counts[model.worldCount * 4 + 1]
        return idx == UInt32.max ? nil : Int(idx)
    }

    /// Total compacted row demand recorded for `bRowY` when `usesCompactRows` is true.
    func sparseCompactYGrowDemand() -> Int {
        guard usesCompactRows else { return 0 }
        let counts = bRowCount.contents().assumingMemoryBound(to: UInt32.self)
        return Int(counts[model.worldCount * 5 + 3])
    }

    /// Clear the GPU sparse-grow demand and step-index slots before encoding a run.
    func clearSparseGrowDemand() {
        let counts = bRowCount.contents().assumingMemoryBound(to: UInt32.self)
        counts[model.worldCount * 4] = 0
        counts[model.worldCount * 4 + 1] = UInt32.max
        if usesCompactRows {
            counts[model.worldCount * 5 + 3] = 0
        }
    }

    /// True if any solver sparse arena has unmapped virtual capacity that could trigger grow-and-replay.
    var hasSparseHeadroom: Bool {
        let totalPairCap = max(warmPairCapacity, externalPairCapacity, 1)
        return (!sparseRowEntries.isEmpty && mappedRowCapacity < maxRows)
            || (sparseCompactYEntry != nil && mappedCompactYRows < model.worldCount * maxRows)
            || (usesSparsePairSlots && mappedPairSlots < capacity.maxContactPairsPerWorld)
            || (usesSparseTotalPairs && mappedTotalPairs < totalPairCap)
    }

    /// Map all sparse solver arenas to their full virtual capacity so subsequent runs cannot abort for sparse growth.
    func ensureFullSparseCapacity() throws {
        if !sparseRowEntries.isEmpty && mappedRowCapacity < maxRows {
            try ensureMappedRowCapacity(maxRows)
        }
        if sparseCompactYEntry != nil && mappedCompactYRows < model.worldCount * maxRows {
            try ensureMappedCompactYRows(model.worldCount * maxRows)
        }
        if usesSparsePairSlots && mappedPairSlots < capacity.maxContactPairsPerWorld {
            try ensureMappedPairSlots(capacity.maxContactPairsPerWorld)
        }
        let totalPairCap = max(warmPairCapacity, externalPairCapacity, 1)
        if usesSparseTotalPairs && mappedTotalPairs < totalPairCap {
            try ensureMappedTotalPairs(totalPairCap)
        }
    }

    /// Ensure at least `target` total active rows are physically mapped in compacted `bRowY`.
    public func growMappedCompactYRows(toAtLeast target: Int) throws {
        let cap = model.worldCount * maxRows
        guard target > mappedCompactYRows, mappedCompactYRows < cap else { return }
        var next = max(mappedCompactYRows, 256)
        while next < target && next < cap { next *= 2 }
        next = min(next, cap)
        try ensureMappedCompactYRows(next)
    }

    private func ensureMappedCompactYRows(_ totalRows: Int) throws {
        let cap = max(model.worldCount * maxRows, 1)
        let clamped = max(1, min(totalRows, cap))
        guard #available(macOS 26.0, iOS 26.0, *),
              let entry = sparseCompactYEntry,
              let sparse = entry.buffer as? MetalSparseBuffer
        else {
            mappedCompactYRows = clamped
            return
        }
        try sparse.map(until: clamped * entry.bytesPerRow)
        mappedCompactYRows = clamped
    }

    /// Ensure at least `target` rows per world are physically mapped in all sparse row buffers.
    public func growMappedRowCapacity(toAtLeast target: Int) throws {
        guard target > mappedRowCapacity, mappedRowCapacity < maxRows else { return }
        var next = max(mappedRowCapacity, 8)
        while next < target && next < maxRows { next *= 2 }
        next = min(next, maxRows)
        try ensureMappedRowCapacity(next)
    }

    private func ensureMappedRowCapacity(_ rowsPerWorld: Int) throws {
        let clamped = max(1, min(rowsPerWorld, maxRows))
        guard #available(macOS 26.0, iOS 26.0, *), !sparseRowEntries.isEmpty else {
            mappedRowCapacity = clamped
            return
        }
        let totalRows = model.worldCount * clamped
        for entry in sparseRowEntries {
            if let sparse = entry.buffer as? MetalSparseBuffer {
                try sparse.map(until: totalRows * entry.bytesPerRow)
            }
        }
        mappedRowCapacity = clamped
    }

    /// Allocate a slot-major sparse buffer owned by the solver's sparse context (e.g. for `SteelDeviceContactPreparation`),
    /// or fall back to a shared dense buffer when sparse pair slots are disabled.
    func makeAuxiliaryPairSlotBuffer(count: Int, bytesPerSlot: Int, label: String) throws -> MTLBuffer {
        let totalBytes = max(count * bytesPerSlot, 16)
        if usesSparsePairSlots,
           #available(macOS 26.0, iOS 26.0, *),
           let ctx = sparseContextStorage as? MetalSparseContext
        {
            let sparse = try ctx.makeBuffer(capacity: totalBytes, label: label)
            try sparse.map(until: model.worldCount * mappedPairSlots * bytesPerSlot)
            if sparse.residentBytes > 0, let cmd = queue.makeCommandBuffer() {
                syncSparseMappings(to: cmd)
                if let blit = cmd.makeBlitCommandEncoder() {
                    blit.fill(buffer: sparse.mtlBuffer, range: 0..<sparse.residentBytes, value: 0)
                    blit.endEncoding()
                }
                cmd.commit()
                cmd.waitUntilCompleted()
            }
            sparsePairSlotEntries.append((sparse, bytesPerSlot))
            return sparse.mtlBuffer
        }
        BufferLedger.record(label, bytes: totalBytes)
        guard let buffer = device.makeBuffer(length: totalBytes, options: .storageModeShared) else {
            throw SteelMetalRunError.scratchAllocationFailed(name: label, bytes: totalBytes)
        }
        memset(buffer.contents(), 0, buffer.length)
        return buffer
    }

    /// Ensure at least `target` per-world pair slots are physically mapped in slot-major sparse buffers.
    public func growMappedPairSlots(toAtLeast target: Int) throws {
        let cap = capacity.maxContactPairsPerWorld
        guard target > mappedPairSlots, mappedPairSlots < cap else { return }
        var next = max(mappedPairSlots, 1)
        while next < target && next < cap { next *= 2 }
        next = min(next, cap)
        try ensureMappedPairSlots(next)
    }

    private func ensureMappedPairSlots(_ slotsPerWorld: Int) throws {
        let cap = max(capacity.maxContactPairsPerWorld, 1)
        let clamped = max(1, min(slotsPerWorld, cap))
        guard #available(macOS 26.0, iOS 26.0, *), !sparsePairSlotEntries.isEmpty else {
            mappedPairSlots = clamped
            return
        }
        let totalSlots = model.worldCount * clamped
        var toZero: [(MTLBuffer, Range<Int>)] = []
        for entry in sparsePairSlotEntries {
            if let sparse = entry.buffer as? MetalSparseBuffer {
                let oldResident = sparse.residentBytes
                try sparse.map(until: totalSlots * entry.bytesPerSlot)
                let newResident = sparse.residentBytes
                if newResident > oldResident {
                    toZero.append((sparse.mtlBuffer, oldResident..<newResident))
                }
            }
        }
        if !toZero.isEmpty, let cmd = queue.makeCommandBuffer() {
            syncSparseMappings(to: cmd)
            if let blit = cmd.makeBlitCommandEncoder() {
                for (buf, range) in toZero { blit.fill(buffer: buf, range: range, value: 0) }
                blit.endEncoding()
            }
            cmd.commit()
            cmd.waitUntilCompleted()
        }
        mappedPairSlots = clamped
    }

    /// Ensure at least `target` compacted total pairs are physically mapped in flat sparse pair buffers.
    public func growMappedTotalPairs(toAtLeast target: Int) throws {
        let cap = max(warmPairCapacity, externalPairCapacity, 1)
        guard target > mappedTotalPairs, mappedTotalPairs < cap else { return }
        var next = max(mappedTotalPairs, 1024)
        while next < target && next < cap { next *= 2 }
        next = min(next, cap)
        try ensureMappedTotalPairs(next)
    }

    private func ensureMappedTotalPairs(_ pairs: Int) throws {
        let cap = max(warmPairCapacity, externalPairCapacity, 1)
        let clamped = max(1, min(pairs, cap))
        guard #available(macOS 26.0, iOS 26.0, *), !sparseTotalPairEntries.isEmpty else {
            mappedTotalPairs = clamped
            return
        }
        var toZero: [(MTLBuffer, Range<Int>)] = []
        for entry in sparseTotalPairEntries {
            if let sparse = entry.buffer as? MetalSparseBuffer {
                let oldResident = sparse.residentBytes
                try sparse.map(until: clamped * entry.bytesPerPair)
                let newResident = sparse.residentBytes
                if newResident > oldResident {
                    toZero.append((sparse.mtlBuffer, oldResident..<newResident))
                }
            }
        }
        if !toZero.isEmpty, let cmd = queue.makeCommandBuffer() {
            syncSparseMappings(to: cmd)
            if let blit = cmd.makeBlitCommandEncoder() {
                for (buf, range) in toZero { blit.fill(buffer: buf, range: range, value: 0) }
                blit.endEncoding()
            }
            cmd.commit()
            cmd.waitUntilCompleted()
        }
        mappedTotalPairs = clamped
    }

    private func zeroBuffer(_ buffer: MTLBuffer, mappedByteLimit: Int? = nil) {
        if buffer.storageMode != .private {
            memset(buffer.contents(), 0, buffer.length)
            return
        }
        let bytes = min(mappedByteLimit ?? buffer.length, buffer.length)
        guard bytes > 0, let cmd = queue.makeCommandBuffer() else { return }
        syncSparseMappings(to: cmd)
        guard let blit = cmd.makeBlitCommandEncoder() else { return }
        blit.fill(buffer: buffer, range: 0..<bytes, value: 0)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    let maxRows: Int
    /// Where each articulation's factor starts in `bL`.
    package var artLStartHost: [Int] = []
    /// Whether rows are kept in factor coordinates (Z = J L^-1 in `bRowY`, the solve's velocity
    /// w = L qd): the immediate response, unless the linked flow or contact trees, which read the
    /// response M^-1 J^T, are compiled in.
    let factorRows: Bool
    /// The most entries a factor row can have (two ancestor chains), or Int.max when unbounded.
    let longestFactorRow: Int
    /// Lanes a world takes in the SIMD-group solve: 32, or 16 / 8 to share a SIMD group.
    let worldLanes: Int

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
        var fuseVelocityLimits: UInt32 = 0
        var contactMargin: Float = 0
        var contactGapGate: Float = .infinity
        var predictiveMax: Float = -1
        var sleepSkipConstraints: UInt32 = 1
        var iterations: UInt32 = 0
        var velocityIterations: UInt32 = 0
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
        var contactImpedance: Float = 0
        var groundContactGap: Float = -1
        var groundFriction: Float = 0.8
        var groundRestitution: Float = 0
        var positionPhase: UInt32 = 0  // 0: initial, 1: warm applied, 2: correction
        var propagation: UInt32 = 0
        var massLoad: Float = 1e-5
        var impactTargets: UInt32 = 1
        var limitGap: Float = .infinity
        var limitSpeedScale: Float = 0
        var useFrictionPatches: UInt32 = 0
        var compoundPatchCapacity: UInt32 = 0
        var warmDecay: Float = 1
        var frictionCombine: UInt32 = 0
        var restitutionCombine: UInt32 = 0
        var groundTorsional: Float = 0
        var groundAdhesion: Float = 0
        var groundRolling: Float = 0
        var nesterovMomentum: UInt32 = 0
        var hasBodyWrenches: UInt32 = 0
        var hasWorldGravity: UInt32 = 0
        var posesPublished: UInt32 = 0
        var hasPrescribedMotion: UInt32 = 0
        var usesBodyCorrectionLimits: UInt32 = 0
        var usesPassiveMaterial: UInt32 = 0
        var prescalesJointVelocities: UInt32 = 0
        var clampsDrivenVelocities: UInt32 = 0
        var pinchBlocks: UInt32 = 0
        var mappedMaxRows: UInt32 = 0
        var pairSlotStride: UInt32 = 0
        var mappedPairSlots: UInt32 = 0
        var mappedTotalPairs: UInt32 = 0
        var sparseGrowFlagAddrLo: UInt32 = 0
        var sparseGrowFlagAddrHi: UInt32 = 0
        var prepOverflowAddrLo: UInt32 = 0
        var prepOverflowAddrHi: UInt32 = 0
        var warmSlotStride: UInt32 = 0
        var contactWarmStart: UInt32 = 1
        var convergenceEpsilon: Float = 0
        var closureEigenbasis: UInt32 = 0
        var propagationInterval: UInt32 = 1
        var contactBeta: Float = 0.2
        var scaleDrives: UInt32 = 0
        var mappedCompactYRows: UInt32 = 0
    }

    struct XFormGPU {
        var p: SIMD4<Float>
        var q: SIMD4<Float>
    }

    // Model buffers (immutable after init)
    weak var recordingTape: SteelBackwardTape?
    var bModel: [String: MTLBuffer] = [:]
    // State + work buffers
    var bQ, bQd, bControls: MTLBuffer
    // Direct control views may be written again after any upload.
    var readsBodyWrenches = false
    package var bBodyQ, bBodyComWorld, bArtOrigin: MTLBuffer
    package var bJointS, bBodyIs, bQdWork, bVHat, bVOut, bVSnap, bL: MTLBuffer
    package var bBodySpeed: MTLBuffer
    /// Initial world angular velocity and physical angular bias, only for
    /// models whose closure rotors couple distinct articulation metrics.
    var bClosureMotion: MTLBuffer?
    var constraintAccounting: MTLBuffer?
    var bRunDiagnostics: MTLBuffer
    /// The integrator skips articulations marked asleep.
    let bArtAsleep, bSleepState, bSleepQuietPose: MTLBuffer
    /// Per-body runtime activation mask (1 = active, 0 = inactive).
    let bBodyActive: MTLBuffer
    public internal(set) var articulationActive: [Bool]
    public internal(set) var bodyActive: [Bool]
    let updateSleep, updateSleepTG: MTLComputePipelineState
    private var hadSleepEnabled = false
    /// True when the solver's runtime state is eligible for a `SteelMetalFullStepEncoder`.
    var canUseSpecializedFullStep: Bool {
        recordingTape == nil
            && constraintSolutionTape == nil
            && rodTree == nil
            && !readsBodyWrenches
            && observables.isEmpty
            && !hasPrescribedMotion
            && !options.sleepEnabled
            && !hadSleepEnabled
            && !isHeterogeneousWorlds
            && bCableJoints == nil
            && !model.hasCableJoints
            && !model.hasDahlHysteresis
            && !hasJointFrictionLoad
            && bClosureMotion == nil
            && model.kinematicRotations.isEmpty
            && articulationActive.allSatisfy({ $0 })
            && bodyActive.allSatisfy({ $0 })
    }

    var bClosureRowStart, bClosureFactors: MTLBuffer
    var bMomentumHistory: MTLBuffer?
    var bPairRowCount, bPairRowOffset: MTLBuffer
    /// Persistent friction patches: the carried anchors of every pair
    /// (`FrictionPatchPair` in Shaders/steel.metal).
    var bNewtonWarmNormals: MTLBuffer?
    var bFrictionPatches: MTLBuffer
    var bRowJ, bRowY, bRowPhi, bRowMu, bRowRest, bRowTargetVel: MTLBuffer
    var bRowDiag, bRowRhs, bRowRhsU, bRowLambda, bPositionLambda: MTLBuffer
    /// Normal event flags / prepared tangent cross-response; persists through
    /// velocity relaxation, whose RHS overwrites bRowRhsU.
    var bRowSolveAux: MTLBuffer
    var bRowType, bRowParent, bRowCount: MTLBuffer
    var bRowBlockMeta: MTLBuffer
    /// Body ids (int2) of every contact row, for the propagation response.
    var bRowBodies: MTLBuffer
    var bWarmStore: MTLBuffer
    var bReductionKeys: MTLBuffer?
    var bReductionGroups: MTLBuffer?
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
    private var externalPageCounts: MTLBuffer?
    var bExternalPairBodyA, bExternalPairBodyB: MTLBuffer
    var bExternalWorldPairStart, bExternalPairWorld: MTLBuffer
    var bExternalPairIdentity: MTLBuffer
    var bExternalSourcePair: MTLBuffer
    var bExternalContactSlot: MTLBuffer
    var bInvalidExternalContact: MTLBuffer

    let pairCount: Int
    weak var residentContactPreparation: SteelDeviceContactPreparation?
    let externalPairCapacity: Int
    var bodyHasResponseDof: [Bool]
    var warmPairCapacity = 0

    struct ExternalPairKey: Hashable {
        let world: Int32
        let shapeA: Int32
        let shapeB: Int32
        var page = 0
    }
    var externalPairIdentities: [ExternalPairKey: Int32] = [:]
    var externalPairKeyByIdentity: [ExternalPairKey?] = []
    var externalFeatureSlots: [SteelContactFeatureSlots] = []
    // Reserve surviving slots before recycling any departed pair. Work is
    // proportional to active pairs, independent of the configured capacity.
    var externalActiveIdentities: [Int32] = []
    var externalReservedIdentities: [Bool] = []
    var lastRunUsedExternalContacts: Bool?
    /// Host encode (after contact preparation) and completion wait of the
    /// last non-resident run; collected only with contact preparation timings.
    public private(set) var lastEncodeSeconds: TimeInterval = 0
    public private(set) var lastWaitSeconds: TimeInterval = 0
    // Opt-in host timing; ordinary stepping pays no clock queries and does
    // not read back GPU counters.
    /// Host-side contact preparation runs inside `run`, on the CPU, once per
    /// substep. Turn this on to see how much of a step is that setup rather
    /// than solving.
    public var measureContactPreparation: Bool {
        get { collectContactPreparationTimings }
        set { collectContactPreparationTimings = newValue }
    }
    /// Seconds the last step spent preparing the contact stream.
    public var contactPreparationSeconds: Double { externalPreparationSeconds }
    var collectContactPreparationTimings = false
    var externalPreparationSeconds: Double = 0

    static func hasFreeAngularMaterials(model: SteelModel, options: SteelOptions) -> Bool {
        _ = options
        return model.builtinAngularMaterial.values.contains { $0.resolvedDimension >= 4 }
            || model.externalAngularMaterial.values.contains { $0.resolvedDimension >= 4 }
            || model.groundAngularFriction != .zero || model.bodyAngularFriction.contains { $0 != .zero }
            || model.staticAngularFriction.contains { $0 != .zero } || model.contactShapeAngularFriction.contains { $0 != .zero }
    }

    public convenience init(
        model: SteelModel, options: SteelOptions = SteelOptions(),
        capacity: SteelCapacity = SteelCapacity(),
        device: MTLDevice? = nil,
        contactStorage: SteelContactStorage = .compatible,
        articulatedContactResponse: SteelArticulatedContactResponse = .immediate
    ) throws {
        try self.init(
            model: model, options: options,
            configuration: SteelSolverConfiguration(articulatedContactResponse: articulatedContactResponse),
            capacity: capacity, device: device, contactStorage: contactStorage)
    }

    public convenience init(
        model: SteelModel, options: SteelOptions = SteelOptions(),
        configuration: SteelSolverConfiguration,
        capacity: SteelCapacity = SteelCapacity(),
        device: MTLDevice? = nil,
        contactStorage: SteelContactStorage = .compatible
    ) throws {
        try self.init(
            model: model, options: options, configuration: configuration, capacity: capacity,
            device: device, contactStorage: contactStorage,
            sharedQueue: nil, sharedSparseContext: nil)
    }

    package init(
        model: SteelModel, options: SteelOptions = SteelOptions(),
        configuration: SteelSolverConfiguration,
        capacity: SteelCapacity = SteelCapacity(),
        device: MTLDevice? = nil,
        contactStorage: SteelContactStorage = .compatible,
        sharedQueue: MTLCommandQueue?,
        sharedSparseContext: AnyObject?
    ) throws {
        self.configuration = configuration
        let articulatedContactResponse = configuration.articulatedContactResponse
        if configuration.solveMode == .colored && articulatedContactResponse != .immediate {
            throw SteelConfigurationError.unsupported("colored propagation requires the packed ColoredSolver")
        }
        let capacity = capacity.constraintFamilies == nil && options.constraintFamilies != nil
            ? SteelCapacity(maxRowsPerWorld: capacity.maxRowsPerWorld, maxContactPairsPerWorld: capacity.maxContactPairsPerWorld,
                            constraintFamilies: options.constraintFamilies) : capacity
        if capacity.constraintFamilies?.propagation != nil && articulatedContactResponse != .propagation {
            throw SteelConfigurationError.unsupported("propagation_constraint_max requires propagation")
        }
        let model = model.integrated()
        try model.validateContactPatchLeaves()
        if let reason = model.mimicUnsupportedReason() ?? model.passiveMaterialUnsupportedReason() {
            throw SteelConfigurationError.unsupported(reason)
        }
        let torsion = model.hasContactTorsion
        if torsion {
            func valid(_ radii: [Float], count: Int) -> Bool {
                radii.isEmpty || (radii.count == count && radii.allSatisfy { SteelContactTorsion.validRadius(Double($0)) })
            }
            guard SteelContactTorsion.validRadius(Double(model.groundTorsionRadius)),
                valid(model.bodyTorsionRadius, count: model.bodyCount),
                valid(model.staticTorsionRadius, count: model.staticShapes.count),
                valid(model.contactShapeTorsionRadius, count: model.contactBodyOfShape.count)
            else { throw SteelConfigurationError.unsupported(SteelContactTorsion.invalidRadius + " with one entry per shape") }
            guard (0..<model.bodyCount).contains(where: { !model.usesFreeRigidContactRoute(body: $0) }) else {
                throw SteelConfigurationError.unsupported(SteelContactTorsion.needsArticulation)
            }
        }
        let adhesive = model.hasContactAdhesion
        builtinAdhesiveCount = (model.groundAdhesion > 0 ? 1 : 0) + model.bodyAdhesion.filter { $0 > 0 }.count
            + model.staticAdhesion.filter { $0 > 0 }.count
        externalAdhesiveCount = model.contactShapeAdhesion.filter { $0.x > 0 }.count
            * (model.contactBodyOfShapeIsGlobal ? 1 : model.worldCount)
        supportsFreeAngularMaterials = Self.hasFreeAngularMaterials(model: model, options: options)
        let shapeAngular = supportsFreeAngularMaterials && !model.contactBodyOfShape.isEmpty
        let maxAdhesion = Float.greatestFiniteMagnitude / 2
        func validAdhesion(_ force: Float) -> Bool { force >= 0 && force <= maxAdhesion }
        guard validAdhesion(model.groundAdhesion),
              model.bodyAdhesion.isEmpty || model.bodyAdhesion.count == model.bodyCount
                  && model.bodyAdhesion.allSatisfy(validAdhesion),
              model.staticAdhesion.isEmpty || model.staticAdhesion.count == model.staticShapes.count
                  && model.staticAdhesion.allSatisfy(validAdhesion),
              model.contactShapeAdhesion.isEmpty || model.contactShapeAdhesion.count == model.contactBodyOfShape.count
                  && model.contactShapeAdhesion.allSatisfy({ validAdhesion($0.x) && $0.y.isFinite && $0.y >= 0 })
        else {
            throw SteelConfigurationError.unsupported("adhesion requires one finite, non-negative force [N] per shape")
        }
        let rodTreeEligible = SteelMetalRodTree.isEligible(
            model: model, options: options, response: articulatedContactResponse, observables: options.observables)
        if let reason = options.metalContactUnsupportedReason(
            model: model, adhesive: adhesive, torsion: torsion, response: articulatedContactResponse,
            allowPropagationSleep: rodTreeEligible)
        {
            throw SteelConfigurationError.unsupported(reason)
        }
        compiledCoupledFrictionMode = options.frictionModel.coupledMode
        observables = options.observables
        if articulatedContactResponse == .propagation,
            !SteelMetalRodTree.isEligible(
                model: model, options: options, response: articulatedContactResponse, observables: observables),
            let reason = model.propagationUnsupportedReason()
        {
            throw SteelConfigurationError.unsupported(reason)
        }
        if let reason = model.serialOptionsUnsupportedReason(
            options, response: articulatedContactResponse, allowPropagationNesterov: rodTreeEligible)
        {
            throw SteelConfigurationError.unsupported(reason)
        }
        if rodTree != nil, let reason = SteelMetalRodTree.unsupportedRuntimeOptionReason(options) {
            throw SteelConfigurationError.unsupported(reason)
        }
        if options.prepareInterval <= 0 {
            throw SteelConfigurationError.unsupported("prepareInterval (\(options.prepareInterval)) must be positive")
        }
        if options.prepareInterval > 1 {
            throw SteelConfigurationError.unsupported("prepareInterval > 1 is only supported by ColoredSolver")
        }
        let prescribed = model.kinematicArticulations
        let hasKinematicBodies = model.bodyMotionParameters.contains { $0.w != 0 }
        hasPrescribedMotion = hasKinematicBodies
        supportsPrescription = hasKinematicBodies
        self.articulatedContactResponse = articulatedContactResponse
        let widestJointCount = (0..<model.articulationCount).map {
            Int(model.articulationJointStart[$0 + 1] - model.articulationJointStart[$0])
        }.max() ?? 0
        var dynamicsJoints = 32
        while dynamicsJoints < widestJointCount { dynamicsJoints *= 2 }
        maxRows = capacity.maxRowsPerWorld
        mappedRowCapacity = capacity.maxRowsPerWorld
        mappedCompactYRows = max(model.worldCount * capacity.maxRowsPerWorld, 1)
        mappedPairSlots = capacity.maxContactPairsPerWorld
        mappedTotalPairs = max(capacity.maxContactPairsPerWorld * model.worldCount, 1)
        let isHeterogeneousWorlds = !model.isUniformWorldLayout
        self.isHeterogeneousWorlds = isHeterogeneousWorlds
        let packedDofs = isHeterogeneousWorlds ? 0 : model.dofCount / max(model.worldCount, 1)
        let widest = Int(model.articulationDofCount.max() ?? 0)
        let closureDirectPlan = options.closureDirectSolve ? SteelClosureDirectModelPlan.build(for: model) : nil
        factorRows =
            articulatedContactResponse != .propagation && !hasKinematicBodies
            && closureDirectPlan == nil
            && ProcessInfo.processInfo.environment["STEEL_ROWS"] != "dense"
        // Independent narrow worlds can fill SIMD lanes with useful work.
        // Bound private velocity storage; wider articulations keep one SIMD
        // group per world (measured on Panda and H1).
        //
        // A world of many bodies (cup_unpacking: 1,664 dofs, none wider than 8) packs too once
        // the batch is larger than the SIMD groups the GPU runs at a time, about 256 on an M5:
        // a SIMD group a world then only queues, while a lane a world keeps the solve's time
        // nearly flat (246 ms at 512 worlds and 317 ms at 1,024 against 319 ms and about 640).
        // Below that the SIMD group is the faster of the two. The private velocity is bounded
        // at 16 KB a thread.
        let packWorlds =
            widest <= 16
            && (model.worldCount >= 32 && packedDofs <= 32
                || model.worldCount >= Self.packedWorldsFrom && packedDofs <= Self.packedDofsLimit)
        // Larger Newton batches benefit from coalesced factor rows even with a
        // wider articulation. Keep small batches and closure systems cooperative.
        let packWideFactorWorlds = factorRows && options.frictionModel.isFixedNormal
            && model.worldCount >= 1024 && packedDofs <= 64 && model.closureBodyA.isEmpty
        // Measurement override (Documentation/Modes.md): STEEL_LAYOUT=lane packs any world that fits.
        let laneLayout = ProcessInfo.processInfo.environment["STEEL_LAYOUT"] == "lane"
            && packedDofs <= Self.packedDofsLimit
        let simdLayout = ProcessInfo.processInfo.environment["STEEL_LAYOUT"] == "simd"
        serialWorldDofs = !isHeterogeneousWorlds && !simdLayout && (packWorlds || packWideFactorWorlds || laneLayout) ? packedDofs : 0
        var rowEntriesMax = Int.max
        var blockDofs = 8
        while blockDofs < widest { blockDofs *= 2 }
        let dynamicsDofs = max(32, blockDofs)
        if factorRows {
            // A factor row keeps its nonzero entries, (value, dof) pairs, in its own 2 x blockDofs
            // floats. Its entries lie on the ancestor chains of its two bodies' dofs: at most the
            // two longest chains of different articulations, or one articulation's dofs.
            let parents = model.dofParentLocal
            var chain = [Int](repeating: 0, count: model.dofCount)
            var longestInWorld = [Int](repeating: 0, count: model.worldCount)
            var need = 0
            for art in 0..<model.articulationCount {
                let base = Int(model.articulationDofStart[art]), n = Int(model.articulationDofCount[art])
                var deepest = 0
                for d in base..<(base + n) {
                    let parent = Int(parents[d])
                    chain[d] = 1 + (parent >= 0 ? chain[base + parent] : 0)
                    deepest = max(deepest, chain[d])
                }
                // A row can join two articulations only within the same world.
                let world = Int(model.articulationWorld[art])
                need = max(need, min(n, 2 * deepest), longestInWorld[world] + deepest)
                longestInWorld[world] = max(longestInWorld[world], deepest)
            }
            while blockDofs < need { blockDofs *= 2 }
            rowEntriesMax = need
        }
        rowBlockDofs = blockDofs
        longestFactorRow = rowEntriesMax
        guard let dev = device ?? MTLCreateSystemDefaultDevice() else {
            throw NSError(
                domain: "Steel", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "no Metal device"])
        }
        // Measurement override (Documentation/Modes.md): STEEL_WORLD_LANES = 8, 16 or 32.
        let worldDofs = isHeterogeneousWorlds ? model.maxWorldDofs : model.dofCount / max(model.worldCount, 1)
        maxWorldDofs = worldDofs
        let maxWorldArts = isHeterogeneousWorlds
            ? max(model.maxWorldArticulations, 1)
            : max(model.articulationCount / max(1, model.worldCount), 1)
        let defaultClosureScratchBytes = 48 * MemoryLayout<Float>.stride
        let defaultPerWorldBase = Self.alignedFloatBytes(worldDofs) + defaultClosureScratchBytes
        if let requested = ProcessInfo.processInfo.environment["STEEL_WORLD_LANES"] {
            guard let lanes = Int(requested), [8, 16, 32].contains(lanes) else {
                preconditionFailure("STEEL_WORLD_LANES must be 8, 16 or 32, not \(requested)")
            }
            // Use a full SIMD group if the requested worlds cannot share one group's velocity scratch.
            worldLanes = defaultPerWorldBase * (32 / lanes) <= dev.maxThreadgroupMemoryLength ? lanes : 32
        } else {
            worldLanes = 32
        }
        // Independent immediate updates share one world's on-chip velocity. Keep
        // the existing batch packing and single-articulation specializations.
        // Each worker needs 12 closure scratch floats. Small batches with many
        // articulations use up to 8 SIMD groups (256 threads) per world.
        let maxWorkers = model.worldCount <= 16 ? 8 : 4
        let width = min(maxWorkers, maxWorldArts)
        colorGroups = configuration.solveMode == .colored && serialWorldDofs == 0 && worldLanes == 32
            ? max(1, width) : 1
        closureScratchBytes = max(48, 12 * colorGroups) * MemoryLayout<Float>.stride
        let perWorldBase = Self.alignedFloatBytes(worldDofs) + closureScratchBytes
        let remaining = dev.maxThreadgroupMemoryLength / (32 / worldLanes) - perWorldBase
        let cachedRowLimit = max(remaining / 16, 0) * 4
        cooperativeLambdaBytes = capacity.maxRowsPerWorld <= cachedRowLimit
            ? Self.alignedFloatBytes(capacity.maxRowsPerWorld) : 0
        let rowStride = 2 * rowBlockDofs
        self.model = model
        hasJointPositionLimits = model.hasScalarPositionLimits
        self.contactStorage = contactStorage
        self.options = options
        self.capacity = capacity
        bodyHasResponseDof = model.bodyHasResponseDof
        gravityState = SteelGravityState(uniform: model.gravity)
        externalPairCapacity =
            model.contactBodyOfShape.isEmpty
            ? 0 : capacity.maxContactPairsPerWorld * model.worldCount
        // Device factor/row offsets are signed 32-bit float indices in the Metal ABI.
        // Check aggregate lengths before allocating or forming a narrowed offset.
        let floatLimit = min(Int(Int32.max), dev.maxBufferLength / MemoryLayout<Float>.stride)
        let largeDynamics = max(widestJointCount, widest) > Self.privateDynamicsWidth
        var lStart = [Int32]()
        var factorFloats = 0
        for count in model.articulationDofCount {
            let n = Int(count)
            guard n == 0 || n <= (floatLimit - factorFloats) / n else {
                let limit = Int(Double(floatLimit - factorFloats).squareRoot())
                throw SteelMetalModelError.articulationDofs(count: n, limit: limit)
            }
            lStart.append(Int32(factorFloats))
            factorFloats += n * n
        }
        let rowCount = capacity.maxRowsPerWorld * model.worldCount
        guard rowCount <= floatLimit / rowStride else {
            let requested = rowCount.multipliedReportingOverflow(by: rowStride * MemoryLayout<Float>.stride)
            throw SteelMetalRunError.scratchAllocationFailed(name: "constraint row entries",
                bytes: requested.overflow ? Int.max : requested.partialValue)
        }
        // The serial kernel declares this threadgroup argument even when
        // no closure row is active. Metal validation requires its binding.
        let worldDofLimit = max(
            (dev.maxThreadgroupMemoryLength - closureScratchBytes)
                / MemoryLayout<Float>.stride,
            0)
        guard articulatedContactResponse == .propagation || worldDofs <= worldDofLimit else {
            throw SteelMetalModelError.worldDofs(
                count: worldDofs, limit: worldDofLimit)
        }
        self.device = dev
        if let sharedQueue, sharedQueue.device.registryID == dev.registryID {
            queue = sharedQueue
        } else {
            queue = dev.makeCommandQueue()!
        }

        let hasBreakableClosures = model.closureFracture.contains(where: \.isFinite)
        let hasCables = model.jointType.contains(SteelJointType.cable.rawValue)
        let hasCableClosures = model.closureIsCable.contains(1)
        let useRodTree = SteelMetalRodTree.isEligible(
            model: model, options: options, response: articulatedContactResponse, observables: observables)
        self.hasCables = hasCables
        self.hasCableClosures = hasCableClosures
        let hasClosureRotors = model.closureArmature.contains { $0 > 0 } || model.closureDamping.contains { $0 > 0 } || hasCableClosures
        let dynamicsBlockDofs = rowBlockDofs
        let dynamicsWorldDofs = serialWorldDofs
        usesDeviceDynamicsScratch = max(dynamicsDofs, dynamicsJoints) > Self.privateDynamicsWidth
        usesBodyCorrectionLimits = model.bodyMotionParameters.contains { $0.z > 0 }
        let hasJointFrictionLoad = model.jointFrictionLoadCoefficient.contains { $0 > 0 }
        self.hasJointFrictionLoad = hasJointFrictionLoad
        // Eligible 24-64 DOF articulations with a homogeneous tree topology use a
        // sparse SIMD-group-per-articulation factor in shared memory at any batch
        // size. Small batches of chains or heterogeneous trees use the dense threadgroup
        // factor; long chains (>64 DOFs) use the device-backed group factor.
        let minGroupDofs = 24
        let localMatrixBytes = (dynamicsDofs * dynamicsDofs + 2 * dynamicsDofs) * MemoryLayout<Float>.stride
        let denseMatrixFits = localMatrixBytes <= dev.maxThreadgroupMemoryLength
        let smallTrees = model.articulationCount <= Self.denseMassBatchLimit
            && (minGroupDofs...64).contains(widest) && denseMatrixFits
        var groupedArticulations: [UInt32] = []
        var sparseMassPlan: SparseMassPlan?
        if !useRodTree && (minGroupDofs...64).contains(widest) && !hasJointFrictionLoad {
            var candidates: [UInt32] = []
            for a in 0..<model.articulationCount where !prescribed[a]
                && Int(model.articulationDofCount[a]) >= minGroupDofs {
                candidates.append(UInt32(a))
            }
            if let plan = SparseMassPlan.build(
                model: model, articulations: candidates,
                maxThreadgroupBytes: dev.maxThreadgroupMemoryLength), !(smallTrees && plan.isDenseChain) {
                sparseMassPlan = plan
                groupedArticulations = plan.orderedArticulations
            } else if smallTrees {
                groupedArticulations = candidates
            }
        } else if !useRodTree && widest > 64 && !hasJointFrictionLoad {
            let parents = model.dofParentLocal
            for a in 0..<model.articulationCount where !prescribed[a]
                && Int(model.articulationDofCount[a]) > 64 {
                let first = Int(model.articulationDofStart[a]), count = Int(model.articulationDofCount[a])
                var depth = [Int](repeating: 0, count: count)
                for d in depth.indices {
                    let parent = Int(parents[first + d])
                    depth[d] = 1 + (parent >= 0 ? depth[parent] : 0)
                }
                if (depth.max() ?? 0) > 64 { groupedArticulations.append(UInt32(a)) }
            }
        }
        assemblesMassInThreadgroup = (sparseMassPlan != nil || smallTrees) && !groupedArticulations.isEmpty
        dynamicsSingleThreadgroup = assemblesMassInThreadgroup && model.articulationCount <= Self.denseMassBatchLimit
        let hasGeneralJoints = model.jointType.contains(SteelJointType.d6.rawValue)
        // Live drive gains and effort bounds can activate a velocity-limited drive.
        let liveScalarDOFs = model.jointType.contains { SteelJointType(rawValue: $0)?.hasScalarCoordinates == true }
        usesPassiveMaterial = model.passiveStiffness.contains { $0 > 0 } || model.passiveDamping.contains { $0 > 0 }
        prescalesJointVelocities = model.velocityLimit.contains { $0 > 0 && $0.isFinite }
        clampsDrivenVelocities = model.hasLimitedDrive
        hasCompiledVelocityPrescale = prescalesJointVelocities
        hasCompiledLimitedDrive = liveScalarDOFs || clampsDrivenVelocities
        hasCompiledPassiveMaterial = usesPassiveMaterial
        let hasVelocityLimits = hasCompiledVelocityPrescale
        var compoundOwners = Set<Int32>()
        hasExternalCompoundShapes = externalPairCapacity > 0
            && model.contactBodyOfShape.contains { $0 >= 0 && !compoundOwners.insert($0).inserted }
        let compounds = hasExternalCompoundShapes && options.frictionModel.usesPersistentPatches
        var compileObservations: (() throws -> MTLLibrary)?
        var compileConstraintPullback: ((Bool) throws -> MTLLibrary)?
        var compileSpecializedConstraint: ((String, Int?, Bool?) throws -> MTLLibrary)?
        let warmClosures = options.closureWarmStart && !model.closureBodyA.isEmpty
        let deferSingleWorldClosures = model.worldCount == 1 && model.closureBodyA.count > 1
        let groupedSet = Set(groupedArticulations)
        let allMultiLinkGrouped = (0..<model.articulationCount).allSatisfy { a in
            (model.articulationJointStart[a + 1] - model.articulationJointStart[a]) <= 1
                || groupedSet.contains(UInt32(a))
        }
        let useDynamicsTG = assemblesMassInThreadgroup && dynamicsJoints <= 64 && allMultiLinkGrouped
            && !hasCables && !hasJointFrictionLoad && !hasGeneralJoints && !hasClosureRotors
            && !supportsPrescription && !hasVelocityLimits && observables.isEmpty && !largeDynamics
        // Determine pinch-block eligibility before shader compilation so `usesCompactRows`
        // can be compiled in cleanly whenever pinch blocks are not active.
        var artsPerWorld = [Int](repeating: 0, count: max(model.worldCount, 1))
        var hasNonFreeArt = false
        for a in 0..<model.articulationCount {
            let w = Int(model.articulationWorld[a])
            if w >= 0 && w < artsPerWorld.count { artsPerWorld[w] += 1 }
            let jStart = Int(model.articulationJointStart[a])
            let jCount = Int(model.articulationJointStart[a + 1]) - jStart
            if jCount > 1 || (jCount == 1 && model.jointType[jStart] != SteelJointType.free.rawValue) {
                hasNonFreeArt = true
            }
        }
        let maxArtsInWorld = artsPerWorld.max() ?? 0
        if options.pinchBlocks {
            if options.contactCompliance {
                throw SteelConfigurationError.unsupported("pinchBlocks is incompatible with contactCompliance")
            }
            if options.frictionModel.coupledMode != 0 {
                throw SteelConfigurationError.unsupported(
                    "pinchBlocks requires a decoupled friction model (incompatible with \(options.frictionModel))")
            }
            if adhesive {
                throw SteelConfigurationError.unsupported("pinchBlocks is incompatible with contact adhesion")
            }
            if torsion {
                throw SteelConfigurationError.unsupported(
                    "pinchBlocks is incompatible with articulated contact torsion (shared Coulomb budget)")
            }
            if worldDofs > 1024 {
                throw SteelConfigurationError.unsupported(
                    "pinchBlocks supports at most 1024 DOFs per world (got \(worldDofs))")
            }
        }
        let pinchTopologyReason: String?
        if !options.pinchBlocks {
            pinchTopologyReason = "disabled by SteelOptions.pinchBlocks = false"
        } else if worldDofs <= 0 {
            pinchTopologyReason = "model has no degrees of freedom"
        } else if maxArtsInWorld < 2 {
            pinchTopologyReason = "requires at least 2 articulations per world (found \(maxArtsInWorld))"
        } else if !hasNonFreeArt {
            pinchTopologyReason = "requires at least one non-free articulation"
        } else {
            pinchTopologyReason = nil
        }
        pinchBlocksInactiveReason = pinchTopologyReason
        let wantsPinchBlocks = options.pinchBlocks && pinchTopologyReason == nil
        let compactRows = isHeterogeneousWorlds && factorRows && !useRodTree
            && articulatedContactResponse != .propagation
            && closureDirectPlan == nil && !wantsPinchBlocks
            && ProcessInfo.processInfo.environment["STEEL_COMPACT_ROWS"] != "0"
        usesCompactRows = compactRows
        let library = try Self.makeLibrary(
            device: dev, maxRows: capacity.maxRowsPerWorld,
            blockDofs: dynamicsBlockDofs, serialWorldDofs: dynamicsWorldDofs,
            dynamicsDofs: dynamicsDofs, dynamicsJoints: dynamicsJoints,
            smallGroupMass: assemblesMassInThreadgroup && sparseMassPlan == nil,
            sparseGroupMass: sparseMassPlan,
            hasGeneralJoints: hasGeneralJoints, hasJointFrictionLoad: hasJointFrictionLoad,
            hasKinematicBodies: supportsPrescription, constraintFamilies: capacity.constraintFamilies,
            hasBreakableClosures: hasBreakableClosures, warmClosures: warmClosures,
            hasScaledGravity: model.bodyGravityScale.contains { $0 != 1 },
            hasClosureRotors: hasClosureRotors, hasMimics: !model.mimicConstraints.isEmpty,
            hasCables: hasCables, hasCableClosures: hasCableClosures, hasRodTree: useRodTree,
            hasNesterov: options.nesterovMomentum,
            hasKinematicRotation: !model.kinematicRotations.isEmpty,
            hasPassiveMaterial: hasCompiledPassiveMaterial,
            hasPropagation: articulatedContactResponse == .propagation, hasAdhesion: adhesive, hasArticulatedTorsion: torsion,
            hasClosureDirect: closureDirectPlan != nil,
            deferSingleWorldClosures: deferSingleWorldClosures,
            hasShapeAngularFriction: shapeAngular, hasCompoundPatches: compounds,
            hasGlobalContactShapes: model.contactBodyOfShapeIsGlobal,
            isHeterogeneousWorlds: isHeterogeneousWorlds,
            maxWorldDofs: max(Self.alignedFloatBytes(worldDofs) / 4, 1),
            maxWorldArts: maxWorldArts,
            compactRows: compactRows,
            predictsContacts: options.speculativeContactGapMax != nil,
            hasVelocityLimits: hasVelocityLimits, hasLimitedDrive: hasCompiledLimitedDrive, observables: observables,
            coupledFrictionMode: options.frictionModel.coupledMode, factorRows: factorRows,
            worldLanes: worldLanes, colorGroups: colorGroups, deviceSolveLambdas: serialWorldDofs == 0 && cooperativeLambdaBytes == 0,
            longestFactorRow: longestFactorRow, capture: { compileObservations = $0 }, captureConstraintPullback: { compileConstraintPullback = $0 },
            captureSpecializedConstraint: { compileSpecializedConstraint = $0 })
        self.makeConstraintPullbackLibrary = compileConstraintPullback
        self.specializedConstraintLibraryBuilder = compileSpecializedConstraint
        observationLibrary = observables.isEmpty ? compileObservations : nil
        // Compile every required compute pipeline in parallel across CPU cores so warm and cold
        // startup overlap XPC/compiler work instead of serializing ~35-45 pipeline creations.
        var pipelineNames: [String] = [
            "steel_device_contact_params", "steel_publish_motion", "steel_update_sleep", "steel_update_sleep_tg",
            "steel_publish_link_rotations", "steel_dynamics",
            "steel_contacts", "steel_contacts_capture_local", "steel_contacts_refresh",
            "steel_contacts_gate", "steel_external_contacts",
            "steel_reduce_primitive_manifold", "steel_reduce_support_polygon",
            "steel_reduce_contacts", "steel_build_rows",
            "steel_pair_count", "steel_pair_scan",
            "steel_friction_patch_fill", "steel_friction_patch_finish",
            "steel_response", "steel_row_dispatch_args", "steel_prepare_closures",
            "steel_velocity_rhs", "steel_gs_solve", "steel_solve_plan",
            "steel_copy_dofs", "steel_integrate",
            "steel_warm_seed", "steel_warm_clear_active_history", "steel_warm_store",
            "steel_fill_zero", "steel_fill_zero_unless_grown",
        ]
        if useDynamicsTG { pipelineNames.append("steel_dynamics_tg") }
        if !model.kinematicRotations.isEmpty { pipelineNames.append("steel_publish_prescribed_motion") }
        if observables.contains(.bodyParentForce) { pipelineNames.append("steel_parent_wrenches") }
        let groupedMassName = sparseMassPlan == nil ? "steel_group_mass_factor" : "steel_sparse_mass_factor"
        if !groupedArticulations.isEmpty { pipelineNames.append(groupedMassName) }
        if options.speculativeContactGapMax != nil { pipelineNames.append("steel_predict_contacts") }
        if model.worldCount == 1 && model.closureBodyA.count > 1 { pipelineNames.append("steel_fill_closure_rows") }
        if torsion { pipelineNames.append("steel_articulated_torsion") }
        if compounds {
            pipelineNames += ["steel_compound_order", "steel_compound_build", "steel_compound_link", "steel_compound_save"]
        }
        if options.contactWarmStart {
            pipelineNames += ["steel_newton_warm_store", "steel_newton_warm_seed"]
        }
        if serialWorldDofs > 0 && factorRows {
            pipelineNames += ["steel_pack_rows", "steel_unpack_impulses"]
        }
        if warmClosures { pipelineNames.append("steel_store_closure_loads") }
        if hasBreakableClosures { pipelineNames.append("steel_fracture_closures") }
        let builtPipelines = try concurrentMap(pipelineNames.count) { index -> MTLComputePipelineState in
            let name = pipelineNames[index]
            if name == "steel_reduce_contacts" {
                return try Self.reductionPipeline(device: dev, library: library)
            }
            return try dev.makeLabeledPipeline(library.makeFunction(name: name)!)
        }
        let pipelineMap = Dictionary(uniqueKeysWithValues: zip(pipelineNames, builtPipelines))
        func pipeline(_ name: String) -> MTLComputePipelineState { pipelineMap[name]! }
        deviceContactParams = pipeline("steel_device_contact_params")
        publishMotion = pipeline("steel_publish_motion")
        updateSleep = pipeline("steel_update_sleep")
        updateSleepTG = pipeline("steel_update_sleep_tg")
        publishPrescribedMotion = model.kinematicRotations.isEmpty ? nil : pipeline("steel_publish_prescribed_motion")
        publishLinkRotations = pipeline("steel_publish_link_rotations")
        dynamics = pipeline("steel_dynamics")
        dynamicsTG = useDynamicsTG ? pipeline("steel_dynamics_tg") : nil
        parentWrenches = observables.contains(.bodyParentForce) ? pipeline("steel_parent_wrenches") : nil
        groupedMassFactor = groupedArticulations.isEmpty ? nil : MassFactorDispatch(
            pipeline: pipeline(groupedMassName),
            count: groupedArticulations.count,
            sparseWarps: sparseMassPlan?.warpsPerGroup ?? 0,
            sparseGroups: sparseMassPlan?.groups ?? [])
        contacts = pipeline("steel_contacts")
        contactsCaptureLocal = pipeline("steel_contacts_capture_local")
        contactsRefresh = pipeline("steel_contacts_refresh")
        contactsGate = pipeline("steel_contacts_gate")
        externalContacts = pipeline("steel_external_contacts")
        reducePrimitiveManifold = pipeline("steel_reduce_primitive_manifold")
        reduceSupportPolygon = pipeline("steel_reduce_support_polygon")
        predictContactsKernel = options.speculativeContactGapMax == nil ? nil : pipeline("steel_predict_contacts")
        reductionLibrary = library
        reduceContacts = pipeline("steel_reduce_contacts")
        buildRows = pipeline("steel_build_rows")
        fillClosureRows = model.worldCount == 1 && model.closureBodyA.count > 1
            ? pipeline("steel_fill_closure_rows") : nil
        pairCountK = pipeline("steel_pair_count")
        pairScanK = pipeline("steel_pair_scan")
        articulatedTorsionK = torsion ? pipeline("steel_articulated_torsion") : nil
        var localSparseContext: AnyObject? = nil
        var localSparseEntries: [(buffer: AnyObject, bytesPerRow: Int)] = []
        var localSparsePairSlotEntries: [(buffer: AnyObject, bytesPerSlot: Int)] = []
        var localSparseTotalPairEntries: [(buffer: AnyObject, bytesPerPair: Int)] = []
        if #available(macOS 26.0, iOS 26.0, *),
           ProcessInfo.processInfo.environment["STEEL_SPARSE_ROWS"] != "0",
           MetalSparseContext.isSupported(on: dev)
        {
            if let existing = sharedSparseContext as? MetalSparseContext,
               existing.device.registryID == dev.registryID
            {
                existing.attach(to: queue)
                localSparseContext = existing
            } else if let ctx = try? MetalSparseContext(device: dev, pageSize: .size64, pagesPerHeap: 16) {
                ctx.attach(to: queue)
                localSparseContext = ctx
            }
        }
        let enableSparsePairs =
            ProcessInfo.processInfo.environment["STEEL_SPARSE_CONTACTS"] != "0"
            && externalPairCapacity > 0 && contactStorage != .compatible
        func makeSparseOrDensePairSlotBuffer(count: Int, bytesPerSlot: Int, label: String) throws -> MTLBuffer {
            let totalBytes = max(count * bytesPerSlot, 16)
            if enableSparsePairs,
               #available(macOS 26.0, iOS 26.0, *),
               let ctx = localSparseContext as? MetalSparseContext
            {
                let sparse = try ctx.makeBuffer(capacity: totalBytes, label: label)
                localSparsePairSlotEntries.append((sparse, bytesPerSlot))
                return sparse.mtlBuffer
            }
            guard count <= dev.maxBufferLength / max(bytesPerSlot, 1),
                  let b = dev.makeBuffer(length: totalBytes, options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: label, bytes: totalBytes)
            }
            memset(b.contents(), 0, b.length)
            BufferLedger.record(label, bytes: b.length)
            return b
        }
        func makeSparseOrDenseTotalPairBuffer(count: Int, bytesPerPair: Int, label: String) throws -> MTLBuffer {
            let totalBytes = max(count * bytesPerPair, 16)
            if enableSparsePairs,
               #available(macOS 26.0, iOS 26.0, *),
               let ctx = localSparseContext as? MetalSparseContext
            {
                let sparse = try ctx.makeBuffer(capacity: totalBytes, label: label)
                localSparseTotalPairEntries.append((sparse, bytesPerPair))
                return sparse.mtlBuffer
            }
            guard count <= dev.maxBufferLength / max(bytesPerPair, 1),
                  let b = dev.makeBuffer(length: totalBytes, options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: label, bytes: totalBytes)
            }
            memset(b.contents(), 0, b.length)
            BufferLedger.record(label, bytes: b.length)
            return b
        }
        if compounds {
            func allocate(_ count: Int, stride: Int, name: String) throws -> MTLBuffer {
                guard count <= dev.maxBufferLength / stride,
                      let b = dev.makeBuffer(length: count * stride, options: .storageModeShared) else {
                    throw SteelMetalRunError.scratchAllocationFailed(name: name, bytes: count * stride)
                }
                memset(b.contents(), 0, b.length)
                BufferLedger.record(name, bytes: b.length)
                return b
            }
            compoundPatches = try CompoundPatches(order: pipeline("steel_compound_order"), build: pipeline("steel_compound_build"),
                link: pipeline("steel_compound_link"), save: pipeline("steel_compound_save"),
                indices: allocate(2 * externalPairCapacity + model.worldCount, stride: 4, name: "compound contact order"),
                history: makeSparseOrDensePairSlotBuffer(
                    count: externalPairCapacity, bytesPerSlot: CompoundPatches.savedStride, label: "compound anchor history"))
        } else {
            compoundPatches = nil
        }
        frictionPatchFillK = pipeline("steel_friction_patch_fill")
        newtonWarmStore = options.contactWarmStart ? pipeline("steel_newton_warm_store") : nil
        newtonWarmSeed = options.contactWarmStart ? pipeline("steel_newton_warm_seed") : nil
        frictionPatchFinishK = pipeline("steel_friction_patch_finish")
        response = pipeline("steel_response")
        rowDispatchArgs = pipeline("steel_row_dispatch_args")
        prepareClosures = pipeline("steel_prepare_closures")
        velocityRhs = pipeline("steel_velocity_rhs")
        gsSolve = pipeline("steel_gs_solve")
        if colorGroups > 1 {
            guard gsSolve.threadExecutionWidth == 32,
                gsSolve.maxTotalThreadsPerThreadgroup >= 32 * colorGroups,
                perWorldBase + cooperativeLambdaBytes + gsSolve.staticThreadgroupMemoryLength <= dev.maxThreadgroupMemoryLength
            else {
                throw SteelConfigurationError.unsupported(
                    "colored immediate requires \(colorGroups) 32-lane SIMD groups and one world's scratch per threadgroup")
            }
        }
        solvePlan = pipeline("steel_solve_plan")
        if serialWorldDofs > 0 && factorRows {
            packRows = pipeline("steel_pack_rows")
            unpackImpulses = pipeline("steel_unpack_impulses")
        }
        copyDofs = pipeline("steel_copy_dofs")
        integrate = pipeline("steel_integrate")
        warmSeed = pipeline("steel_warm_seed")
        warmClearActiveHistory = pipeline("steel_warm_clear_active_history")
        warmStoreK = pipeline("steel_warm_store")
        storeClosureLoads = warmClosures ? pipeline("steel_store_closure_loads") : nil
        fractureK = hasBreakableClosures ? pipeline("steel_fracture_closures") : nil
        fillZero = pipeline("steel_fill_zero")
        fillZeroUnlessGrown = pipeline("steel_fill_zero_unless_grown")

        func makeBuf<T>(_ data: [T], line: Int = #line) -> MTLBuffer {
            let byteCount = data.count * MemoryLayout<T>.stride
            BufferLedger.record("solver model data, SteelMetalSolver.swift:\(line)", bytes: max(byteCount, 16))
            let buffer = dev.makeBuffer(
                length: max(byteCount, 16),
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
        func makeZeros(count: Int, stride: Int, line: Int = #line) -> MTLBuffer {
            BufferLedger.record("solver, SteelMetalSolver.swift:\(line)", bytes: max(count * stride, 16))
            let buffer = dev.makeBuffer(
                length: max(count * stride, 16),
                options: .storageModeShared)!
            memset(buffer.contents(), 0, buffer.length)
            return buffer
        }

        // ── Model topology ──────────────────────────────────────────────
        bModel["artJointStart"] = makeBuf(model.articulationJointStart)
        bModel["artDofStart"] = makeBuf(model.articulationDofStart)
        bModel["artDofCount"] = makeBuf(model.articulationDofCount)
        bModel["artWorld"] = makeBuf(model.articulationWorld)
        bModel["worldDofStart"] = makeBuf(model.worldDofStart)
        bModel["worldArtStart"] = makeBuf(model.worldArticulationStart)
        bModel["worldBodyStart"] = makeBuf(model.worldBodyStart)
        bModel["worldCoordStart"] = makeBuf(model.worldCoordStart)
        let gravityByArticulation = model.initialArticulationGravities
        gravityState.usesAuthored = !gravityByArticulation.isEmpty
        bModel["worldGravity"] = gravityState.usesAuthored
            ? makeBuf(gravityByArticulation.map { SIMD4($0, 0) })
            : makeZeros(count: model.articulationCount, stride: MemoryLayout<SIMD4<Float>>.stride)
        let rootFlags = model.articulationRootIsFree.enumerated().map {
            let a = $0.offset
            let spatialCable: Int32 = hasCables && model.articulationIsSpatialCable(a) ? 64 : 0
            let inextCable: Int32 = hasCables && model.articulationIsInextensibleCable(a) ? 128 : 0
            // RodTree only: the articulation holds a cable joint, so `propagationInterval` defers it.
            let rodTreeCable: Int32 = useRodTree && model.articulationHoldsCable(a) ? 256 : 0
            return $0.element | (prescribed[a] ? 16 : 0) | (groupedSet.contains(UInt32(a)) ? 32 : 0) | spatialCable | inextCable
                | rodTreeCable
        }
        bModel["artRootIsFree"] = makeBuf(rootFlags)
        if hasCables {
            struct CableJointGPU {
                var restQ: SIMD4<Float>
                var dahlParams: SIMD4<Float>
            }
            let cableJoints = (0..<model.jointCount).map { j -> CableJointGPU in
                let q = j < model.jointRestQ.count ? model.jointRestQ[j] : Quat(real: 1, imag: .zero)
                let eps = j < model.jointDahlEpsMax.count ? model.jointDahlEpsMax[j] : 0
                let tau = j < model.jointDahlTau.count ? model.jointDahlTau[j] : 0
                return CableJointGPU(restQ: SIMD4(q.imag, q.real), dahlParams: SIMD4(eps, tau, 0, 0))
            }
            bCableJoints = makeBuf(cableJoints)
            let headerVec4s = 2 * model.jointCount + 4 * model.bodyCount + model.articulationCount
            let stateBytes = headerVec4s * MemoryLayout<SIMD4<Float>>.stride
                + (model.coordCount + model.dofCount) * MemoryLayout<Float>.stride
            bCableState = makeZeros(count: max(stateBytes, 16), stride: 1)
        }
        if !groupedArticulations.isEmpty { bModel["groupedMassFactorArticulations"] = makeBuf(groupedArticulations) }
        if let sparseMassPlan { bModel["sparseMassPlan"] = makeBuf(sparseMassPlan.data) }
        bModel["jointType"] = makeBuf(model.jointType)
        bModel["jointParent"] = makeBuf(model.jointParent)
        bModel["jointChild"] = makeBuf(model.jointChild)
        bModel["jointAncestor"] = makeBuf(model.jointAncestor)
        bModel["jointQStart"] = makeBuf(model.jointQStart)
        bModel["jointQdStart"] = makeBuf(model.jointQdStart)
        bModel["jointArticulation"] = makeBuf(model.jointArticulation)
        func xformArray(_ ts: [Transform]) -> [XFormGPU] {
            ts.map {
                XFormGPU(
                    p: SIMD4($0.position, 0),
                    q: SIMD4($0.rotation.imag, $0.rotation.real))
            }
        }
        bModel["jointXp"] = makeBuf(xformArray(model.jointXp))
        bModel["jointXc"] = makeBuf(xformArray(model.jointXc))
        var packedJointAxes = model.jointAxis.enumerated().map {
            SIMD4($0.element, Float(model.jointD6LinearDofCount[$0.offset]))
        }
        if hasGeneralJoints { packedJointAxes += model.jointDofAxis.indices.map { SIMD4(model.solveAxis($0), 0) } }
        bModel["jointAxis"] = makeBuf(packedJointAxes)
        bModel["bodyMass"] = makeBuf(model.bodyMass)
        bModel["bodyResponds"] = makeBuf(bodyHasResponseDof.map { $0 ? UInt32(1) : 0 })
        bModel["bodyMotionParams"] = makeBuf(model.bodyMotionParameters)
        // Use the existing float4's spare component: no additional binding,
        // allocation or dispatch for per-body gravity.
        bModel["bodyInertia"] = makeBuf(zip(model.bodyInertia, model.bodyGravityScale).map { SIMD4($0.0, $0.1) })
        var packedBodyCom = zip(model.bodyCom, model.bodyMotionParameters).map { SIMD4($0.0, $0.1.w) }
        packedBodyCom += model.bodyMotionParameters
        bModel["bodyCom"] = makeBuf(packedBodyCom)
        bModel["bodyFriction"] = makeBuf(model.bodyFriction)
        let radii = model.bodyShape.map(\.patchRadius)
        bModel["bodyRadius"] = makeBuf(radii)
        if !model.nonCollidingPatchRadii.isEmpty {
            bModel["frictionBodyRadius"] = makeBuf(radii.enumerated().map { model.patchRadius(body: $0, active: $1) })
        }
        bModel["bodyRestitution"] = makeBuf(model.bodyRestitution)
        bModel["bodyAngularFriction"] = makeBuf(model.bodyAngularFriction.enumerated().map { body, friction in
            SIMD4(friction.x, friction.y, model.usesFreeRigidContactRoute(body: body) ? 1 : 0, 0)
        })
        if shapeAngular {
            bModel["shapeAngularFriction"] = makeBuf(model.contactShapeAngularFriction.isEmpty
                ? Array(repeating: SIMD2<Float>(repeating: -1), count: model.contactBodyOfShape.count)
                : model.contactShapeAngularFriction)
        }
        bModel["staticAngularFriction"] = makeBuf(
            (0..<max(model.staticShapes.count, 1)).map {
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
        var shapeType = [Int32]()
        var shapeSize = [SIMD4<Float>]()
        for (b, s) in model.bodyShape.enumerated() {
            var (t, sz) = encodeShape(s)
            sz.w = model.shapeContactGap(b) ?? -1
            shapeType.append(t)
            shapeSize.append(sz)
        }
        bModel["bodyShapeType"] = makeBuf(shapeType)
        bModel["bodyShapeSize"] = makeBuf(shapeSize)
        var stShapeType = [Int32]()
        var stShapeSize = [SIMD4<Float>]()
        var stPose = [XFormGPU]()
        for (i, s) in model.staticShapes.enumerated() {
            var (t, sz) = encodeShape(s)
            sz.w = model.shapeContactGap(-2 - i) ?? -1
            stShapeType.append(t)
            stShapeSize.append(sz)
            stPose.append(
                XFormGPU(
                    p: SIMD4(model.staticPoses[i].position, 0),
                    q: SIMD4(
                        model.staticPoses[i].rotation.imag,
                        model.staticPoses[i].rotation.real)))
        }
        if stShapeType.isEmpty {
            stShapeType.append(0)
            stShapeSize.append(.zero)
            stPose.append(XFormGPU(p: .zero, q: SIMD4(0, 0, 0, 1)))
        }
        bModel["staticShapeType"] = makeBuf(stShapeType)
        bModel["staticShapeSize"] = makeBuf(stShapeSize)
        bModel["staticPose"] = makeBuf(stPose)
        bModel["staticFriction"] = makeBuf(
            model.staticFriction.isEmpty
                ? [Float(0.8)] : model.staticFriction)
        bModel["staticRestitution"] = makeBuf(
            model.staticRestitution.isEmpty
                ? [Float(0)] : model.staticRestitution)
        // body → owning joint (1:1 by construction).
        bModel["bodyJoint"] = makeBuf((0..<model.bodyCount).map { Int32($0) })

        // Cholesky storage offsets per articulation.
        bModel["artLStart"] = makeBuf(lStart)
        // Dynamics threads take articulations grouped by topology (largest first), so a SIMD
        // group executes identical joint trees in lockstep even inside heterogeneous CSR buckets.
        func articulationSortKey(_ a: Int) -> (size: Int, topoHash: UInt64) {
            let dofs = Int(model.articulationDofCount[a])
            let jStart = Int(model.articulationJointStart[a])
            let jEnd = Int(model.articulationJointStart[a + 1])
            let joints = jEnd - jStart
            var h: UInt64 = 14695981039346656037
            @inline(__always) func mix(_ v: UInt64) {
                h ^= v
                h &*= 1099511628211
            }
            mix(UInt64(dofs))
            mix(UInt64(joints))
            for j in jStart..<jEnd {
                mix(UInt64(bitPattern: Int64(model.jointType[j])))
                let anc = Int(model.jointAncestor[j])
                mix(UInt64(bitPattern: Int64(anc >= 0 ? anc - jStart : -1)))
            }
            return (dofs * 1024 + joints, h)
        }
        let sortKeys = (0..<model.articulationCount).map(articulationSortKey)
        let articulationOrder: [UInt32] = (0..<model.articulationCount).sorted { a, b in
            let ka = sortKeys[a], kb = sortKeys[b]
            if ka.size != kb.size { return ka.size > kb.size }
            if ka.topoHash != kb.topoHash { return ka.topoHash < kb.topoHash }
            return a < b
        }.map { UInt32($0) }
        if assemblesMassInThreadgroup && dynamicsJoints <= 64 {
            var depth = [Int32](repeating: 0, count: model.jointCount + model.articulationCount)
            var childBuckets = [[Int32]](repeating: [], count: model.jointCount)
            for art in 0..<model.articulationCount {
                let start = Int(model.articulationJointStart[art])
                let end = Int(model.articulationJointStart[art + 1])
                for j in start..<end where j != start {
                    let parent = Int(model.jointAncestor[j])
                    // Even disjoint roots use the first link's COM as the motion origin.
                    depth[j] = parent < start ? 1 : depth[parent] + 1
                    depth[model.jointCount + art] = max(depth[model.jointCount + art], depth[j])
                }
                // Populate children in descending joint order so parallel backward RNEA/CRBA
                // matches serial accumulation order identically.
                for j in stride(from: end - 1, through: start, by: -1) {
                    let parent = Int(model.jointAncestor[j])
                    if parent >= start && parent < end {
                        childBuckets[parent].append(Int32(j))
                    }
                }
            }
            bModel["publishJointDepth"] = makeBuf(depth)
            var childCSR: [Int32] = []
            childCSR.reserveCapacity(model.jointCount * 2 + 1)
            var offset: Int32 = 0
            for j in 0..<model.jointCount {
                childCSR.append(offset)
                offset += Int32(childBuckets[j].count)
            }
            childCSR.append(offset)
            for j in 0..<model.jointCount {
                childCSR.append(contentsOf: childBuckets[j])
            }
            bModel["dynamicsChildCSR"] = makeBuf(childCSR)
        }
        bModel["articulationOrder"] = makeBuf(articulationOrder)
        artLStartHost = lStart.map(Int.init)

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
        dofParams += zip(model.effortLimit, model.clampsExplicitDriveEffort).map { limit, explicit in
            explicit ? -limit : limit
        }
        dofParams += model.velocityLimit
        dofParams += model.limitLower
        dofParams += model.limitUpper
        dofParams += model.passiveStiffness
        dofParams += model.passiveDamping
        dofParams += model.jointFriction
        dofParams += model.springReference
        if hasJointFrictionLoad { dofParams += model.jointFrictionLoadCoefficient }
        bModel["dofParams"] = makeBuf(dofParams)

        // Loop closures (identityBase points into the warm store past the
        // contact-pair region).
        struct ClosureGPU {
            var meta: SIMD4<Int32>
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
            var targetAngular: SIMD4<Float>
            var hingeAxisA: SIMD4<Float>
        }
        var closuresGPU: [ClosureGPU] = []
        for c in 0..<model.closureBodyA.count {
            let released: Float =
                c < model.closureStartsReleased.count
                    && model.closureStartsReleased[c] != 0 ? 1 : 0
            let hinge = model.closureHingeAxisA[c] != .zero
            closuresGPU.append(
                ClosureGPU(
                    meta: SIMD4(
                        model.closureBodyA[c], model.closureBodyB[c],
                        hinge ? 2 : model.closureLockRotation[c],
                        Int32(0)),
                    rA: SIMD4(model.closureRA[c], model.closureDamping[c]),
                    rB: SIMD4(model.closureRB[c], 0),
                    restRotation: hinge ? SIMD4(model.closureHingeAxisB[c], 0) : model.closureRestRotation[c].vector,
                    fracture: SIMD4(
                        model.closureFracture[c].isFinite
                            ? model.closureFracture[c] : -1,
                        model.closureFractureLinear[c] != 0 ? 1 : 0, released,
                        model.closureArmature[c]),
                    targetLinear: SIMD4(0, 0, 0, released), targetAngular: .zero,
                    hingeAxisA: SIMD4(model.closureHingeAxisA[c], model.closureIsInitiallyEnabled(c) ? 0 : 1)))
        }
        if hasCableClosures {
            struct CableClosureGPU {
                var meta: SIMD4<Int32>
                var rA: SIMD4<Float>
                var rB: SIMD4<Float>
                var restRotation: SIMD4<Float>
                var fracture: SIMD4<Float>
                var targetLinear: SIMD4<Float>
                var targetAngular: SIMD4<Float>
                var hingeAxisA: SIMD4<Float>
                var cableParentRot: SIMD4<Float>
                var cableChildRot: SIMD4<Float>
                var cableKeLin: SIMD4<Float>
                var cableKdLin: SIMD4<Float>
                var cableKeAng: SIMD4<Float>
                var cableKdAng: SIMD4<Float>
                var cableDahlStrain: SIMD4<Float>
                var cableDahlStress: SIMD4<Float>
            }
            var cableClosuresGPU: [CableClosureGPU] = []
            for c in 0..<model.closureBodyA.count {
                let released: Float =
                    c < model.closureStartsReleased.count
                        && model.closureStartsReleased[c] != 0 ? 1 : 0
                let isCable = c < model.closureIsCable.count && model.closureIsCable[c] != 0
                let hinge = !isCable && model.closureHingeAxisA[c] != .zero
                let rotKind: Int32 = isCable ? 3 : (hinge ? 2 : model.closureLockRotation[c])
                let pRot = isCable ? model.closureCableParentRot[c].vector : SIMD4<Float>(0, 0, 0, 1)
                let cRot = isCable ? model.closureCableChildRot[c].vector : SIMD4<Float>(0, 0, 0, 1)
                let restRot = isCable
                    ? model.closureCableRestQ[c].vector
                    : (hinge ? SIMD4(model.closureHingeAxisB[c], 0) : model.closureRestRotation[c].vector)
                let b6 = c * 6
                let keLin = isCable ? SIMD4(model.closureCableKe[b6], model.closureCableKe[b6 + 1], model.closureCableKe[b6 + 2], model.closureCableDahlEpsMax[c]) : .zero
                let kdLin = isCable ? SIMD4(model.closureCableKd[b6], model.closureCableKd[b6 + 1], model.closureCableKd[b6 + 2], model.closureCableDahlTau[c]) : .zero
                let keAng = isCable ? SIMD4(model.closureCableKe[b6 + 3], model.closureCableKe[b6 + 4], model.closureCableKe[b6 + 5], 0) : .zero
                let kdAng = isCable ? SIMD4(model.closureCableKd[b6 + 3], model.closureCableKd[b6 + 4], model.closureCableKd[b6 + 5], 0) : .zero
                cableClosuresGPU.append(
                    CableClosureGPU(
                        meta: SIMD4(model.closureBodyA[c], model.closureBodyB[c], rotKind, 0),
                        rA: SIMD4(model.closureRA[c], model.closureDamping[c]),
                        rB: SIMD4(model.closureRB[c], 0),
                        restRotation: restRot,
                        fracture: SIMD4(
                            model.closureFracture[c].isFinite ? model.closureFracture[c] : -1,
                            model.closureFractureLinear[c] != 0 ? 1 : 0, released,
                            model.closureArmature[c]),
                        targetLinear: SIMD4(0, 0, 0, released), targetAngular: .zero,
                        hingeAxisA: SIMD4(model.closureHingeAxisA[c], model.closureIsInitiallyEnabled(c) ? 0 : 1),
                        cableParentRot: pRot, cableChildRot: cRot,
                        cableKeLin: keLin, cableKdLin: kdLin, cableKeAng: keAng, cableKdAng: kdAng,
                        cableDahlStrain: .zero, cableDahlStress: .zero))
            }
            bModel["closures"] = makeBuf(
                cableClosuresGPU.isEmpty
                    ? [
                        CableClosureGPU(
                            meta: .zero, rA: .zero, rB: .zero, restRotation: SIMD4(0, 0, 0, 1),
                            fracture: SIMD4(-1, 0, 0, 0), targetLinear: .zero, targetAngular: .zero, hingeAxisA: .zero,
                            cableParentRot: SIMD4(0, 0, 0, 1), cableChildRot: SIMD4(0, 0, 0, 1),
                            cableKeLin: .zero, cableKdLin: .zero, cableKeAng: .zero, cableKdAng: .zero,
                            cableDahlStrain: .zero, cableDahlStress: .zero)
                    ]
                    : cableClosuresGPU)
        } else {
            bModel["closures"] = makeBuf(
                closuresGPU.isEmpty
                    ? [
                        ClosureGPU(
                            meta: .zero, rA: .zero, rB: .zero,
                            restRotation: SIMD4(0, 0, 0, 1),
                            fracture: SIMD4(-1, 0, 0, 0),
                            targetLinear: .zero, targetAngular: .zero, hingeAxisA: .zero)
                    ]
                    : closuresGPU)
        }
        // Append `worldArticulationStart` right after `closureWorldStart` so `steel_update_sleep*`
        // (which already binds 31/31 Metal buffer slots) gets heterogeneous articulation ranges for free.
        bModel["closureWorldStart"] = makeBuf(model.closureWorldStart + model.worldArticulationStart)
        if !model.mimicConstraints.isEmpty {
            let dofJoint = model.dofJoint
            var records = [[SIMD4<Int32>]](repeating: [], count: model.worldCount)
            for mimic in model.mimicConstraints {
                let follower = Int(dofJoint[mimic.followerDof]), leader = Int(dofJoint[mimic.leaderDof])
                let a = model.jointArticulation[follower], b = model.jointArticulation[leader]
                let world = Int(model.articulationWorld[Int(a)])
                records[world].append(SIMD4(
                    Int32(mimic.followerDof), Int32(mimic.leaderDof), a, mimic.enabled ? b : ~b))
                records[world].append(SIMD4(
                    Int32(mimic.followerCoordinate), Int32(mimic.leaderCoordinate),
                    Int32(bitPattern: mimic.offset.bitPattern), Int32(bitPattern: mimic.scale.bitPattern)))
            }
            var table = [SIMD4<Int32>](repeating: .zero, count: model.worldCount)
            for (world, rows) in records.enumerated() {
                table[world] = SIMD4(Int32(table.count), Int32(rows.count / 2), 0, 0)
                table.append(contentsOf: rows)
            }
            bModel["mimics"] = makeBuf(table)
        }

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

        let pairs = steelInternalPairs(
            model: model, response: bodyHasResponseDof,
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
                // The identity base is in the first vector of each ClosureGPU.
                ptr[c * (hasCableClosures ? 16 : Self.closureWords)].w = base + Int32(c * 6)
            }
        }
        if adhesive {
            bModel["bodyAdhesion"] = makeBuf(model.bodyAdhesion.isEmpty
                ? [Float](repeating: 0, count: max(model.bodyCount, 1)) : model.bodyAdhesion)
            bModel["staticAdhesion"] = makeBuf(model.staticAdhesion.isEmpty
                ? [Float](repeating: 0, count: max(model.staticShapes.count, 1)) : model.staticAdhesion)
            bModel["shapeAdhesion"] = makeBuf(model.contactShapeAdhesion.isEmpty
                ? (0..<max(model.contactBodyOfShape.count, 1)).map { i in
                    SIMD2(0, model.contactShapeGaps.indices.contains(i) ? model.contactShapeGaps[i] : options.contactMargin / 2)
                }
                : model.contactShapeAdhesion)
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
        bControls = makeZeros(count: model.dofCount * 3 + model.bodyCount * 6, stride: 4)
        bBodyQ = makeZeros(count: model.bodyCount, stride: 32)
        bBodyComWorld = makeZeros(count: model.bodyCount, stride: 16)
        bArtOrigin = makeZeros(count: model.articulationCount, stride: 16)
        bJointS = makeZeros(count: model.dofCount * 6, stride: 4)
        bBodyIs = makeZeros(count: model.bodyCount * 16, stride: 4)
        bBodySpeed = makeZeros(count: model.bodyCount * (options.speculativeContactGapMax == nil ? 1 : 7), stride: 4)
        if options.speculativeContactGapMax != nil {
            let gaps = model.contactShapeGaps
            guard gaps.isEmpty || gaps.count == model.contactBodyOfShape.count && gaps.allSatisfy(\.isFinite) else {
                throw SteelConfigurationError.unsupported("predictive contact gaps must be finite and indexed by shape")
            }
            bModel["predictShapeGaps"] = makeBuf(gaps.isEmpty ? Array(repeating: options.contactMargin / 2, count: max(1, model.contactBodyOfShape.count)) : gaps)
        }
        bClosureMotion =
            hasClosureRotors
            ? makeZeros(count: model.bodyCount * 2, stride: 16) : nil
        if capacity.constraintFamilies != nil {
            // World flags, the global flag, then (with torsion) each world's used rows per family.
            constraintAccounting = makeZeros(count: (torsion ? 4 : 1) * model.worldCount + 1, stride: 4)
        }
        // Torsion appends one sticky material error word per world to the usual diagnostics.
        bRunDiagnostics = makeZeros(count: model.worldCount * 4, stride: 4)
        bArtAsleep = makeZeros(count: max(model.articulationCount, 1), stride: 4)
        bSleepState = makeZeros(count: max(model.articulationCount, 1), stride: 16)
        bSleepQuietPose = makeZeros(count: max(model.bodyCount, 1), stride: 32)
        bBodyActive = makeBuf(Array(repeating: UInt32(1), count: max(model.bodyCount, 1)))
        articulationActive = Array(repeating: true, count: model.articulationCount)
        bodyActive = Array(repeating: true, count: model.bodyCount)
        bModel["sleepNodes"] = makeBuf(model.sleepNodes)
        let pairWorkCapacity = max(warmPairCapacity, 1)
        let pairRowEntries = pairWorkCapacity * (capacity.constraintFamilies == nil ? 1 : 2)
        bPairRowCount = makeZeros(count: pairRowEntries, stride: 4)
        bPairRowOffset = makeZeros(count: pairRowEntries, stride: 4)
        let sparseWarmStore = enableSparsePairs && model.closureBodyA.isEmpty
        if newtonWarmSeed != nil {
            bNewtonWarmNormals = try makeSparseOrDensePairSlotBuffer(
                count: pairWorkCapacity, bytesPerSlot: Self.slotsPerPair * 16, label: "solver Newton warm normals")
        }
        bFrictionPatches = try makeSparseOrDensePairSlotBuffer(
            count: pairWorkCapacity, bytesPerSlot: Self.frictionPatchPairStride, label: "solver friction patches")
        bQdWork = makeZeros(count: model.dofCount, stride: 4)
        bVHat = makeZeros(count: model.dofCount * (hasJointFrictionLoad ? 2 : 1), stride: 4)
        bVOut = makeZeros(count: model.dofCount, stride: 4)
        bVSnap = makeZeros(count: model.dofCount, stride: 4)
        func makeSparseOrDenseRowBuffer(bytesPerRow: Int, label: String, line: Int = #line) throws -> MTLBuffer {
            let totalBytes = max(model.worldCount * capacity.maxRowsPerWorld * bytesPerRow, 16)
            if #available(macOS 26.0, iOS 26.0, *),
               let ctx = localSparseContext as? MetalSparseContext
            {
                let sparse = try ctx.makeBuffer(capacity: totalBytes, label: label)
                localSparseEntries.append((sparse, bytesPerRow))
                return sparse.mtlBuffer
            }
            BufferLedger.record(label, bytes: totalBytes)
            guard let buffer = dev.makeBuffer(length: totalBytes, options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: label, bytes: totalBytes)
            }
            memset(buffer.contents(), 0, buffer.length)
            return buffer
        }
        if useRodTree {
            bL = makeZeros(count: 1, stride: 4)
            if largeDynamics {
                bModel["largeDynamicsScratch"] = makeZeros(count: 24 * model.jointCount + 2 * model.dofCount, stride: 4)
            }
            let maxUnits = max(capacity.maxRowsPerWorld, 1)
            rodTree = try SteelMetalRodTree(
                device: dev, library: library, model: model, maxUnitsPerWorld: maxUnits,
                makeRowBuffer: { bytesPerRow, label in
                    try makeSparseOrDenseRowBuffer(bytesPerRow: bytesPerRow, label: label)
                })
        } else if largeDynamics {
            func deviceFloats(_ count: Int, name: String) throws -> MTLBuffer {
                let bytes = max(count * MemoryLayout<Float>.stride, 16)
                guard count <= floatLimit, let buffer = dev.makeBuffer(length: bytes, options: .storageModeShared) else {
                    throw SteelMetalRunError.scratchAllocationFailed(name: name, bytes: bytes)
                }
                BufferLedger.record(name, bytes: bytes)
                memset(buffer.contents(), 0, bytes)
                return buffer
            }
            bL = try deviceFloats(factorFloats, name: "Steel large articulation factors")
            // Four spatial vectors per joint. Tau and the triangular RHS share a
            // DOF plane; diagonal augmentation and equilibration share another.
            bModel["largeResponseScratch"] = try makeSparseOrDenseRowBuffer(
                bytesPerRow: rowBlockDofs * MemoryLayout<Float>.stride,
                label: "Steel large constraint response scratch")
            bModel["largeDynamicsScratch"] = try deviceFloats(24 * model.jointCount + 2 * model.dofCount,
                name: "Steel large articulation scratch")
        } else {
            bL = makeZeros(count: factorFloats, stride: 4)
        }
        let rowsTotal = model.worldCount * capacity.maxRowsPerWorld
        if torsion {
            let body = model.bodyTorsionRadius.isEmpty ? Array(repeating: Float.zero, count: model.bodyCount) : model.bodyTorsionRadius
            let statics = model.staticTorsionRadius.isEmpty ? Array(repeating: Float.zero, count: model.staticShapes.count) : model.staticTorsionRadius
            bModel["torsionRadii"] = makeBuf(body + [model.groundTorsionRadius] + statics)
            bModel["externalTorsionRadii"] = makeBuf(model.contactShapeTorsionRadius.isEmpty
                ? Array(repeating: Float.zero, count: max(1, model.contactBodyOfShape.count)) : model.contactShapeTorsionRadius)
            bModel["torsionWitnesses"] = try makeSparseOrDenseRowBuffer(
                bytesPerRow: 64, label: "solver torsion witnesses")
        }
        // Every color contains at least one row, so even a completely
        // serialized sweep fits. The plan overwrites every slot it reads.
        let planBytes = max(16, rowsTotal * colorGroups * MemoryLayout<SIMD2<Int32>>.stride)
        guard let planBuffer = dev.makeBuffer(length: planBytes, options: .storageModeShared) else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "constraint sweep plan", bytes: planBytes)
        }
        BufferLedger.record("solver, constraint sweep plan", bytes: planBytes)
        bSolveUnits = planBuffer
        // W normal ends, two resident-SIMD counters and, for ordered colors, W closure ends.
        let countWords = colorGroups > 1 ? 2 : 1
        bSolveUnitCount = makeZeros(count: max(model.worldCount, 1) * countWords + 2, stride: 4)
        bRowDispatchArgs = makeZeros(count: 16, stride: 4)
        bRowJ = useRodTree ? makeZeros(count: 1, stride: 4) : try makeSparseOrDenseRowBuffer(bytesPerRow: rowStride * 4, label: "solver rowJ")
        var localSparseCompactY: (buffer: AnyObject, bytesPerRow: Int)? = nil
        if useRodTree {
            bRowY = makeZeros(count: 1, stride: 4)
        } else if compactRows,
                  #available(macOS 26.0, iOS 26.0, *),
                  let ctx = localSparseContext as? MetalSparseContext
        {
            let totalBytes = max(rowsTotal * rowStride * 4, 16)
            let sparse = try ctx.makeBuffer(capacity: totalBytes, label: "solver compact rowY")
            localSparseCompactY = (sparse, rowStride * 4)
            bRowY = sparse.mtlBuffer
        } else {
            bRowY = try makeSparseOrDenseRowBuffer(bytesPerRow: rowStride * 4, label: "solver rowY")
        }
        tapeRowBytes = (rowsTotal * 16 + pairWorkCapacity * Self.slotsPerPair * 4) * 4
        let observationWords = observables.isEmpty ? 0 : tapeRowBytes / 4
        let linkWords = compounds ? Self.compoundLinkWords(rows: rowsTotal) : 0
        bRowBlockMeta = makeZeros(count: rowsTotal * 8 + linkWords + observationWords, stride: 4)
        bObservationTime = observables.isEmpty ? nil : makeZeros(count: model.worldCount, stride: 4)
        if parentWrenches != nil {
            bBodyParentForce = makeZeros(count: model.bodyCount * 6, stride: 4)
            bParentWrenchBodies = makeZeros(count: model.bodyCount * 6, stride: 16)
        }
        // Allocated below for the propagation response only.
        bRowBodies = makeZeros(count: 1, stride: 8)
        if sparseWarmStore {
            bWarmStore = try makeSparseOrDensePairSlotBuffer(
                count: pairWorkCapacity, bytesPerSlot: SteelWarmLayout.rowsPerPair * 4, label: "solver warm store")
        } else {
            bWarmStore = makeZeros(
                count: pairWorkCapacity
                    * SteelWarmLayout.rowsPerPair
                    + model.closureBodyA.count * 6,
                stride: 4)
        }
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
        struct ClosureRowInfoGPU {
            var meta: SIMD4<Int32>
            var scale0: SIMD4<Float>
            var scale1: SIMD4<Float>
        }
        var closureRowInfos: [ClosureRowInfoGPU] = []
        closureRowInfos.reserveCapacity(max(model.closureBodyA.count, 1))
        for c in 0..<model.closureBodyA.count {
            let factored: Int32 =
                (closureDirectPlan != nil && c < closureDirectPlan!.isFactoredClosure.count
                 && closureDirectPlan!.isFactoredClosure[c]) ? 1 : 0
            closureRowInfos.append(ClosureRowInfoGPU(
                meta: SIMD4(0, -1, factored, 0),
                scale0: SIMD4(1, 1, 1, 1),
                scale1: SIMD4(1, 1, 0, 0)))
        }
        if closureRowInfos.isEmpty {
            closureRowInfos.append(ClosureRowInfoGPU(
                meta: SIMD4(0, -1, 0, 0),
                scale0: SIMD4(1, 1, 1, 1),
                scale1: SIMD4(1, 1, 0, 0)))
        }
        if warmClosures {
            // Matches the six optional float3 basis rows in ClosureRowInfo.
            struct WarmClosureRowInfoGPU {
                var info: ClosureRowInfoGPU
                var linear = matrix_identity_float3x3
                var angular = matrix_identity_float3x3
            }
            bClosureRowStart = makeBuf(closureRowInfos.map { WarmClosureRowInfoGPU(info: $0) })
        } else {
            bClosureRowStart = makeBuf(closureRowInfos)
        }
        bClosureFactors = makeZeros(count: model.closureBodyA.count * 36, stride: 4)
        if options.nesterovMomentum {
            bMomentumHistory = makeZeros(count: model.worldCount * maxRows * 2, stride: 4)
        }
        bRowRhs = makeZeros(count: rowsTotal, stride: 4)
        bRowRhsU = makeZeros(count: rowsTotal, stride: 4)
        // Base plane: flags and existing block cross terms. Second plane:
        // tangent/spin response terms and incoming slip for stopping events.
        bRowSolveAux = makeZeros(count: rowsTotal * 2, stride: 4)
        bPositionLambda = makeZeros(count: rowsTotal, stride: 4)
        bRowLambda = makeZeros(count: rowsTotal, stride: 4)
        if packRows != nil {
            packedRows = [
                try makeSparseOrDenseRowBuffer(bytesPerRow: 8 * 4, label: "solver packed meta"),
                try makeSparseOrDenseRowBuffer(bytesPerRow: rowBlockDofs * 8, label: "solver packed entries"),
                try makeSparseOrDenseRowBuffer(bytesPerRow: 4 * 4, label: "solver packed floats"),
                try makeSparseOrDenseRowBuffer(bytesPerRow: 2 * 4, label: "solver packed flags"),
                try makeSparseOrDenseRowBuffer(bytesPerRow: 2 * 4, label: "solver packed ints"),
                try makeSparseOrDenseRowBuffer(bytesPerRow: 4, label: "solver packed lambdas"),
            ]
        }
        bRowType = makeZeros(count: rowsTotal, stride: 4)
        bRowParent = makeZeros(count: rowsTotal, stride: 4)
        // Per-world slices: emitted rows, demanded rows, impacts, contact correction,
        // plus two trailing atomic words: sparse grow demand and first overflowing stepIndex.
        // With `compactRows`, appends `worldRowStart[0...W]` and a compact-Y grow-demand atomic.
        bRowCount = makeZeros(
            count: model.worldCount * 4 + 2 + (compactRows ? model.worldCount + 2 : 0),
            stride: 4)
        let stagedStride = 64 * Self.slotsPerPair + (model.kinematicRotations.isEmpty ? 0 : 64)
            + (shapeAngular ? 16 : 0) + (compounds ? 304 : 0)
        bStaged = try makeSparseOrDenseTotalPairBuffer(
            count: pairWorkCapacity, bytesPerPair: stagedStride, label: "solver staged contacts")
        if !model.kinematicRotations.isEmpty {
            let motion = model.contactBodyOfShape.indices.map { model.surfaceRotation(shape: $0) }
            bKinematicShapeMotion = makeBuf(motion)
        }
        // The solver's own copy of a contact stream holds contacts fed from the host, and takes
        // its size at the first such stream (`allocateHostContactBuffers`); a producer's device
        // stream is read where it is.
        bExternalRecords = makeZeros(count: Self.slotsPerPair, stride: MemoryLayout<RigidContactRecord>.stride)
        bExternalMaterials = makeZeros(count: Self.slotsPerPair, stride: MemoryLayout<RigidContactMaterial>.stride)
        bExternalPairContactCount = makeZeros(count: 1, stride: 4)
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
        bExternalContactSlot = try makeSparseOrDenseTotalPairBuffer(
            count: max(externalPairCapacity, 1), bytesPerPair: Self.slotsPerPair * 4,
            label: "solver external contact slots")
        bInvalidExternalContact = makeZeros(count: 1, stride: 4)
        bExternalWorldPairStart = makeZeros(
            count: model.worldCount + 1, stride: 4)
        externalFeatureSlots = Array(
            repeating: SteelContactFeatureSlots(),
            count: externalPairCapacity)
        externalPairKeyByIdentity = Array(
            repeating: nil, count: externalPairCapacity)
        externalActiveIdentities.removeAll(keepingCapacity: true)
        externalReservedIdentities = Array(repeating: false, count: externalPairCapacity)
        if articulatedContactResponse == .propagation && !useRodTree {
            // First half stores int2(bodyA, bodyB); when pinch blocks are active, second half stores octahedral normals.
            let bytes = (wantsPinchBlocks ? 2 : 1) * model.worldCount * capacity.maxRowsPerWorld * 8
            BufferLedger.record("solver contact row bodies", bytes: max(bytes, 16))
            guard let rowBodies = dev.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "contact row bodies", bytes: bytes)
            }
            memset(rowBodies.contents(), 0, rowBodies.length)
            bRowBodies = rowBodies
            propagation = try SteelMetalPropagation(
                library: library, device: dev, model: model, maxRows: maxRows,
                rowStride: rowStride, blockDofs: rowBlockDofs, factorFloats: factorFloats,
                makeRowBuffer: { bytesPerRow, label in
                    try makeSparseOrDenseRowBuffer(bytesPerRow: bytesPerRow, label: label)
                })
            if wantsPinchBlocks {
                pinchBlocks = try SteelPinchBlocks(device: dev, library: library, worldCount: model.worldCount)
            }
        } else if wantsPinchBlocks {
            // First half stores int2(bodyA, bodyB), second half stores octahedral-encoded normal on normal rows.
            let bytes = 2 * model.worldCount * capacity.maxRowsPerWorld * 8
            BufferLedger.record("solver pinch row bodies", bytes: max(bytes, 16))
            guard let rowBodies = dev.makeBuffer(length: max(bytes, 16), options: .storageModePrivate) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "pinch row bodies", bytes: bytes)
            }
            bRowBodies = rowBodies
            pinchBlocks = try SteelPinchBlocks(device: dev, library: library, worldCount: model.worldCount)
        }
        if let closureDirectPlan {
            closureDirect = try SteelMetalClosureDirect(
                device: dev, library: library, modelPlan: closureDirectPlan,
                maxRowsPerWorld: capacity.maxRowsPerWorld, options: options)
            var artClosureRep = [Int32](repeating: -1, count: max(model.articulationCount, 1))
            for inst in closureDirectPlan.instances {
                if let rep = inst.closureIndices.first, inst.articulation >= 0, inst.articulation < artClosureRep.count {
                    artClosureRep[inst.articulation] = Int32(rep)
                }
            }
            bModel["artClosureRep"] = makeBuf(artClosureRep)
        }
        sparseContextStorage = localSparseContext
        sparseRowEntries = localSparseEntries
        sparseCompactYEntry = localSparseCompactY
        sparsePairSlotEntries = localSparsePairSlotEntries
        sparseTotalPairEntries = localSparseTotalPairEntries
        usesSparseWarmStore = sparseWarmStore && !localSparsePairSlotEntries.isEmpty
        mappedTotalPairs = pairWorkCapacity
        if !sparseRowEntries.isEmpty {
            let initialRows = min(maxRows, model.worldCount >= 64 ? 16 : 128)
            try ensureMappedRowCapacity(initialRows)
        }
        if sparseCompactYEntry != nil {
            let initialCompact = min(rowsTotal, max(model.worldCount * 8, 256))
            try ensureMappedCompactYRows(initialCompact)
        }
        if !sparsePairSlotEntries.isEmpty {
            let initialSlots = min(
                capacity.maxContactPairsPerWorld,
                model.worldCount >= 256 ? 1 : (model.worldCount >= 64 ? 2 : 16))
            try ensureMappedPairSlots(initialSlots)
        }
        if !sparseTotalPairEntries.isEmpty {
            let initialPairs = min(pairWorkCapacity, 1024)
            try ensureMappedTotalPairs(initialPairs)
        }
    }

    private static func propagationSource() throws -> String {
        "\n" + (try SteelShaderResources.source("Serial/Propagation"))
    }

    static func makeLibrary(
        device: MTLDevice, maxRows: Int = 64,
        blockDofs: Int = 32, serialWorldDofs: Int = 0,
        dynamicsDofs: Int? = nil, dynamicsJoints: Int = 32, smallGroupMass: Bool = false,
        sparseGroupMass: SparseMassPlan? = nil,
        hasGeneralJoints: Bool = false, hasJointFrictionLoad: Bool = false,
        hasKinematicBodies: Bool = false,
        constraintFamilies: SteelConstraintFamilyLimits? = nil,
        hasBreakableClosures: Bool = false,
        warmClosures: Bool = false,
        hasScaledGravity: Bool = false,
        hasClosureRotors: Bool = false,
        hasMimics: Bool = false,
        hasCables: Bool = false,
        hasCableClosures: Bool = false,
        hasRodTree: Bool = false,
        hasNesterov: Bool = false,
        hasKinematicRotation: Bool = false,
        hasPassiveMaterial: Bool = false,
        hasPropagation: Bool = false,
        hasAdhesion: Bool = false, hasArticulatedTorsion: Bool = false, hasClosureDirect: Bool = false, deferSingleWorldClosures: Bool = false, hasShapeAngularFriction: Bool = false, hasCompoundPatches: Bool = false, hasGlobalContactShapes: Bool = false,
        isHeterogeneousWorlds: Bool = false, maxWorldDofs: Int = 1, maxWorldArts: Int = 1, compactRows: Bool = false,
        predictsContacts: Bool = false,
        hasVelocityLimits: Bool = false, hasLimitedDrive: Bool = false, observables: SteelObservables = [],
        coupledFrictionMode: UInt32 = 0,
        factorRows: Bool = false,
        worldLanes: Int = 32, colorGroups: Int = 1, deviceSolveLambdas: Bool = false,
        longestFactorRow: Int = Int.max, capture: ((@escaping () throws -> MTLLibrary) -> Void)? = nil,
        captureConstraintPullback: ((@escaping (Bool) throws -> MTLLibrary) -> Void)? = nil,
        captureSpecializedConstraint: ((@escaping (String, Int?, Bool?) throws -> MTLLibrary) -> Void)? = nil
    ) throws -> MTLLibrary {
        // Compile the production entry point explicitly. Standalone research
        // kernels in the resource bundle have their own function constants
        // and must never be concatenated into the release library.
        let source =
            "#define STEEL_FAMILY_CAPACITY \(constraintFamilies == nil ? 0 : 1)\n"
            + "#define STEEL_DENSE_CAP \(constraintFamilies?.articulation ?? maxRows)\n"
            + "#define STEEL_FREE_CAP \(constraintFamilies?.freeBody ?? maxRows)\n"
            + "#define STEEL_PROP_CAP \(constraintFamilies?.effectivePropagation ?? maxRows)\n"

            + "#define STEEL_PRESCALE_JOINT_VELOCITIES \(hasVelocityLimits ? 1 : 0)\n"
            + "#define STEEL_DRIVE_VELOCITY_LIMITS \(hasLimitedDrive ? 1 : 0)\n"
            + "#define STEEL_PREDICT_CONTACTS \(predictsContacts ? 1 : 0)\n"
            + "#define STEEL_PARENT_WRENCH \(observables.contains(.bodyParentForce) ? 1 : 0)\n"
            + "#define STEEL_COMPOUND_PATCH \(hasCompoundPatches ? 1 : 0)\n"
            + "#define STEEL_GLOBAL_CONTACT_SHAPES \(hasGlobalContactShapes ? 1 : 0)\n"
            + "#define STEEL_HETEROGENEOUS_WORLDS \(isHeterogeneousWorlds ? 1 : 0)\n"
            + "#define STEEL_MAX_WORLD_DOFS \(max(maxWorldDofs, 1))\n"
            + "#define STEEL_MAX_WORLD_ARTS \(max(maxWorldArts, 1))\n"
            + "#define STEEL_COMPACT_ROWS \(compactRows ? 1 : 0)\n"
            + "#define STEEL_SHAPE_ANGULAR \(hasShapeAngularFriction ? 1 : 0)\n"
            + "#define STEEL_ARTICULATED_TORSION \(hasArticulatedTorsion ? 1 : 0)\n"
            + "#define STEEL_ADHESION \(hasAdhesion ? 1 : 0)\n"
            + "#define STEEL_COUPLED_MODE \(coupledFrictionMode)\n"
            + "#define STEEL_HAS_PASSIVE_MATERIAL \(hasPassiveMaterial ? 1 : 0)\n"
            + "#define STEEL_MAX_ROWS \(maxRows)\n"
            + "#define STEEL_BLOCK_DOFS \(blockDofs)\n"
            + "#define STEEL_DYNAMICS_DOFS \(dynamicsDofs ?? max(blockDofs, 32))\n"
            + "#define STEEL_DYNAMICS_JOINTS \(dynamicsJoints)\n"
            + "#define STEEL_SMALL_GROUP_MASS \(smallGroupMass ? 1 : 0)\n"
            + "#define STEEL_SPARSE_GROUP_MASS \(sparseGroupMass != nil ? 1 : 0)\n"
            + "#define STEEL_SPARSE_MULTI \(sparseGroupMass?.isMultiTopology == true ? 1 : 0)\n"
            + "#define STEEL_SPARSE_DOFS \(sparseGroupMass?.dofCount ?? 1)\n"
            + "#define STEEL_SPARSE_NNZ \(sparseGroupMass?.nonzeroCount ?? 1)\n"
            + "#define STEEL_SPARSE_LEVELS \(sparseGroupMass?.levelCount ?? 1)\n"
            + "#define STEEL_SPARSE_WARPS \(sparseGroupMass?.warpsPerGroup ?? 1)\n"
            + "#define STEEL_DEVICE_DYNAMICS_SCRATCH \(max(dynamicsDofs ?? max(blockDofs, 32), dynamicsJoints) > privateDynamicsWidth ? 1 : 0)\n"
            + "#define STEEL_HAS_GENERAL_JOINTS \(hasGeneralJoints ? 1 : 0)\n"
            + "#define STEEL_HAS_JOINT_FRICTION_LOAD \(hasJointFrictionLoad ? 1 : 0)\n"
            + "#define STEEL_HAS_KINEMATIC_BODIES \(hasKinematicBodies ? 1 : 0)\n"
            + "#define STEEL_SERIAL_WORLD_DOFS \(serialWorldDofs)\n"
            + "#define STEEL_DEVICE_SOLVE_LAMBDAS \(deviceSolveLambdas ? 1 : 0)\n"
            + "#define STEEL_HAS_CLOSURE_DIRECT \(hasClosureDirect ? 1 : 0)\n"
            + "#define STEEL_DEFER_SINGLE_WORLD_CLOSURES \(deferSingleWorldClosures ? 1 : 0)\n"
            + "#define STEEL_WARM_CLOSURES \(warmClosures ? 1 : 0)\n"
            + "#define STEEL_HAS_BREAKABLE_CLOSURES "
            + (hasBreakableClosures ? "1\n" : "0\n")
            + "#define STEEL_HAS_SCALED_GRAVITY "
            + (hasScaledGravity ? "1\n" : "0\n")
            + "#define STEEL_HAS_KINEMATIC_ROTATION "
            + (hasKinematicRotation ? "1\n" : "0\n")
            + "#define STEEL_HAS_CLOSURE_ROTORS "
            + (hasClosureRotors ? "1\n" : "0\n")
            + "#define STEEL_HAS_MIMICS " + (hasMimics ? "1\n" : "0\n")
            + "#define STEEL_HAS_CABLES \(hasCables ? 1 : 0)\n"
            + "#define STEEL_HAS_CABLE_CLOSURES \(hasCableClosures ? 1 : 0)\n"
            + "#define STEEL_HAS_ROD_TREE \(hasRodTree ? 1 : 0)\n"
            + "#define STEEL_HAS_NESTEROV " + (hasNesterov ? "1\n" : "0\n")
            + "#define STEEL_COLOR_GROUPS \(colorGroups)\n"
            + "#define STEEL_WORLD_LANES \(worldLanes)\n"
            // Rows longer than the solve's straight-line batch need a tail (steel_row_dot).
            + "#define STEEL_ROW_TAIL " + (longestFactorRow > min(blockDofs, 16) ? "1\n" : "0\n")
            // Measurement (Documentation/Modes.md): count the solve's resident SIMD groups.
            + "#define STEEL_COUNT_RESIDENT \(ProcessInfo.processInfo.environment["STEEL_COUNT_RESIDENT"] == "1" ? 1 : 0)\n"
            + (try SteelShaderResources.serialSource())
            + (hasCompoundPatches ? try SteelShaderResources.source("Serial/CompoundFriction") : "")
            + (hasPropagation ? try propagationSource() : "")
            + (hasRodTree ? try SteelShaderResources.source("Serial/RodTree") : "")
            + (hasArticulatedTorsion ? try SteelShaderResources.source("Serial/ArticulatedTorsion") : "")
            + (hasClosureDirect ? try SteelShaderResources.source("Serial/ClosureDirect") : "")
        let options = MTLCompileOptions()
        if #available(macOS 15.0, *) {
            options.mathMode = .fast
        } else {
            options.fastMathEnabled = true
        }
        func compile(_ observed: Bool, withPullback: Bool = false, physicalRows: Bool = false) throws -> MTLLibrary {
            let adjoint = withPullback
                ? (try SteelShaderResources.source("Serial/ConstraintSolutionBackward")) + "\n"
                    + (try SteelShaderResources.source("Serial/ConstraintMassBackward")) + "\n"
                    + (try portalGeometryRecordMetalSource()) + "\n"
                    + (try SteelShaderResources.source("Shared/KineticDifferential")) + "\n"
                    + (try SteelShaderResources.source("Serial/FrictionAnchorBackward")) + "\n"
                    + (try SteelShaderResources.source("Serial/ConstraintGeometryBackward"))
                : ""
            return try SteelShaderResources.library(
                device: device,
                source:
                    "#define STEEL_FACTOR_ROWS \(factorRows && !physicalRows ? 1 : 0)\n#define STEEL_OBSERVE \(observed ? 1 : 0)\n#define STEEL_RECORD_PULLBACK \(withPullback ? 1 : 0)\n"
                    + source + "\n" + adjoint, options: options)
        }
        captureConstraintPullback?({ physical in try compile(true, withPullback: true, physicalRows: physical) })
        captureSpecializedConstraint?({ extraHeader, lanesOverride, devLambdasOverride in
            var patched = source
            if let lanesOverride, lanesOverride != worldLanes {
                patched = patched.replacingOccurrences(
                    of: "#define STEEL_WORLD_LANES \(worldLanes)\n",
                    with: "#define STEEL_WORLD_LANES \(lanesOverride)\n")
            }
            if let devLambdasOverride, devLambdasOverride != deviceSolveLambdas {
                patched = patched.replacingOccurrences(
                    of: "#define STEEL_DEVICE_SOLVE_LAMBDAS \(deviceSolveLambdas ? 1 : 0)\n",
                    with: "#define STEEL_DEVICE_SOLVE_LAMBDAS \(devLambdasOverride ? 1 : 0)\n")
            }
            let prefix =
                (extraHeader.isEmpty ? "" : extraHeader + "\n")
                + "#define STEEL_FACTOR_ROWS \(factorRows ? 1 : 0)\n"
                + "#define STEEL_OBSERVE \(!observables.isEmpty ? 1 : 0)\n"
                + "#define STEEL_RECORD_PULLBACK 0\n"
            return try SteelShaderResources.library(device: device, source: prefix + patched, options: options)
        })
        if observables.isEmpty { capture?({ try compile(true) }) }
        return try compile(!observables.isEmpty)
    }

    /// Record the final constraint solution of each pass during a synchronous step.
    /// Recording the same solver recursively would overwrite its live row workspaces.
    func recordConstraintSolution(
        recordingEndpoint: Bool = false, _ advance: () throws -> Void
    ) throws -> SteelConstraintSolutionTape {
        guard pinchBlocks == nil || recordingEndpoint else {
            throw SteelConfigurationError.unsupported("pinch blocks require physical endpoint rows")
        }
        guard articulatedTorsionK == nil else {
            throw SteelConfigurationError.unsupported("unsupported articulated torsion rows")
        }
        guard propagation == nil else {
            throw SteelConfigurationError.unsupported("constraint solution recording requires the immediate solver")
        }
        guard !usesCompactRows && !isHeterogeneousWorlds else {
            throw SteelConfigurationError.unsupported("constraint solution recording requires uniform non-compacted row layout")
        }
        guard constraintSolutionTape == nil else {
            throw SteelConfigurationError.unsupported("nested constraint solution recording")
        }
        try enableConstraintPullback()
        if recordingEndpoint { try enableTapeObservations() }
        let tape = SteelConstraintSolutionTape(recordingEndpoint: recordingEndpoint)
        constraintSolutionTape = tape
        defer { constraintSolutionTape = nil }
        try advance()
        return tape
    }

    /// The forward solver may use L v coordinates. The constraint pullback
    /// uses the equivalent physical J and inverse-mass response when geometry moves.
    func physicalConstraintPullback() throws -> MTLComputePipelineState {
        if let physicalReverse { return physicalReverse }
        guard let compile = makeConstraintPullbackLibrary else { throw SteelMetalRunError.commandBufferUnavailable }
        let library = try compile(true)
        let pipeline = try SteelShaderResources.backwardPipeline("steel_pull_constraint_solution", in: library)
        physicalReverseLibrary = library
        physicalReverse = pipeline
        makeConstraintPullbackLibrary = nil
        return pipeline
    }

    /// Endpoint tapes store physical row Jacobians. Specialize the report only on first request.
    func constraintResidualPullback() throws -> MTLComputePipelineState {
        if let residualPullback { return residualPullback }
        guard let library = factorRows ? physicalReverseLibrary : constraintPullbackLibrary else {
            throw SteelMetalRunError.commandBufferUnavailable
        }
        let pipeline = try SteelShaderResources.backwardPipeline(
            "steel_pull_constraint_solution", in: library, reportingSolverResiduals: true)
        residualPullback = pipeline
        return pipeline
    }

    func enableConstraintPullback() throws {
        if constraintPullbackLibrary == nil, let compile = makeConstraintPullbackLibrary {
            let library = try compile(false)
            constraintPullback = try SteelShaderResources.backwardPipeline("steel_pull_constraint_solution", in: library)
            captureTargetSlopes = try SteelShaderResources.backwardPipeline("steel_capture_target_slopes", in: library)
            linearizedVelocityRhs = try SteelShaderResources.backwardPipeline("steel_velocity_rhs", in: library)
            constraintTargetPullback = try SteelShaderResources.backwardPipeline("steel_reverse_row_targets", in: library)
            constraintPullbackLibrary = library
            if !factorRows { makeConstraintPullbackLibrary = nil }
        }
    }

    // Add witness storage only when a caller first requests a tape. Preserve
    // row metadata and warm history. Ordinary forward-only sims keep their layout.
    func enableTapeObservations() throws {
        guard let compile = observationLibrary else { return }
        let library = try compile()
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let f = library.makeFunction(name: name) else { throw SteelConfigurationError.unsupported(name) }
            return try device.makeLabeledPipeline(f)
        }
        guard bRowBlockMeta.length <= device.maxBufferLength - tapeRowBytes,
            let meta = device.makeBuffer(length: bRowBlockMeta.length + tapeRowBytes, options: .storageModeShared)
        else { throw SteelConfigurationError.unsupported("cannot allocate tape row observations") }
        let observed = try [
            "steel_contacts", "steel_external_contacts", "steel_friction_patch_fill",
        ].map(pipeline)
        let torsion = try articulatedTorsionK.map { _ in try pipeline("steel_articulated_torsion") }
        let compounds = try compoundPatches.map { old in
            try CompoundPatches(
                order: old.order, build: pipeline("steel_compound_build"), link: old.link,
                save: old.save, indices: old.indices, history: old.history)
        }
        memcpy(meta.contents(), bRowBlockMeta.contents(), bRowBlockMeta.length)
        bRowBlockMeta = meta
        (contacts, externalContacts, frictionPatchFillK) = (
            observed[0], observed[1], observed[2]
        )
        articulatedTorsionK = torsion
        compoundPatches = compounds
        observationLibrary = nil
    }

    func params(
        dt: Float, velocityPass: Bool,
        pairCount pairCountOverride: Int? = nil
    ) -> Params {
        var p = Params()
        let budget = options.iterationBudget
        let common = SteelCommonStepParameters(
            dt: dt,
            iterations: budget.positionIterations,
            gravity: gravity,
            options: options)
        p.worldCount = UInt32(model.worldCount)
        p.articulationCount = UInt32(model.articulationCount)
        p.bodyCount = UInt32(model.bodyCount)
        p.jointCount = UInt32(model.jointCount)
        p.dofCount = UInt32(model.dofCount)
        p.pairCount = UInt32(pairCountOverride ?? pairCount)
        p.dt = common.dt
        p.gravityX = common.gravity.x
        p.gravityY = common.gravity.y
        p.gravityZ = common.gravity.z
        p.hasWorldGravity = (gravityState.usesAuthored || !gravityState.worldOverrides.isEmpty) ? 1 : 0
        p.hasPrescribedMotion = hasPrescribedMotion ? 1 : 0
        p.usesBodyCorrectionLimits = usesBodyCorrectionLimits ? 1 : 0
        p.usesPassiveMaterial = usesPassiveMaterial ? 1 : 0
        p.prescalesJointVelocities = prescalesJointVelocities ? 1 : 0
        p.clampsDrivenVelocities = clampsDrivenVelocities ? 1 : 0
        p.beta = common.baumgarte
        p.contactBeta = common.contactBeta
        p.scaleDrives = options.scaleSaturatedDrives ? 1 : 0
        p.cfm = options.cfm
        p.omega = common.relaxation
        p.angularDamping = max(options.angularDamping, 0)
        p.linearDamping = max(model.authoredLinearDamping, 0)
        p.jointAngularDamping = max(model.authoredAngularDamping, 0)
        p.restitutionThreshold = common.restitutionSpeed
        p.velLimitActivationFraction = options.velocityLimitActivationFraction
        // Use separate velocity-limit rows when direct loop closures are active so speed limits
        // receive coupled Y/diag and their impulses enter the refined-Z closure reaction.
        p.fuseVelocityLimits = options.fuseJointVelocityLimits && options.velocityLimitActivationFraction.isFinite && closureDirect == nil ? 1 : 0
        p.closureMaxRecovery = options.closureMaxRecoveryVelocity
        p.closureComplianceSoft = options.closureComplianceSoft
        p.closureSingularDiag = options.closureSingularDiag
        p.closureExtraIters = UInt32(
            budget.closureIterationsPerIteration)
        p.closureEigenbasis = (options.closureEigenbasis || options.closureDirectSolve) ? 1 : 0
        p.propagation = articulatedContactResponse == .propagation ? 1 : 0
        p.propagationInterval = UInt32(clamping: max(options.propagationInterval, 1))
        p.nesterovMomentum = (p.propagation == 0 || rodTree != nil) && options.nesterovMomentum ? 1 : 0
        p.massLoad = max(options.massMatrixRelativeLoad, 0)
        p.impactTargets = options.impactModel == .analyticTargets ? 1 : 0
        p.limitGap = options.jointLimitActivationGap
        p.limitSpeedScale = options.jointLimitActivationSpeedScale
        p.useFrictionPatches = options.frictionModel.usesPersistentPatches ? 1 : 0
        p.convergenceEpsilon = common.convergenceEpsilon
        p.warmDecay = options.contactWarmStartDecay
        p.frictionCombine = UInt32(options.frictionCombine.rawValue)
        p.restitutionCombine = UInt32(options.restitutionCombine.rawValue)
        p.hasBodyWrenches = readsBodyWrenches ? 1 : 0
        p.groundTorsional = model.groundAngularFriction.x
        p.groundAdhesion = model.groundAdhesion
        p.groundRolling = model.groundAngularFriction.y
        p.contactImpedance = common.contactImpedance
        p.contactMargin = options.contactMargin
        p.contactGapGate = options.contactGapGate
        p.predictiveMax = options.speculativeContactGapMax ?? -1
        // Sleeping islands skip their contact constraints (Newton's sleep_skip_constraints=true).
        p.sleepSkipConstraints = options.sleepEnabled ? 1 : 0
        p.contactSpecScale = common.speculativeScale
        p.iterations = common.iterations
        p.velocityIterations = UInt32(budget.velocityIterations)
        p.stepIndex = UInt32(truncatingIfNeeded: stepCounter + 1)
        p.velocityPass = velocityPass ? 1 : 0
        p.maxDepenetrationVelocity = common.maxDepenetration
        p.closureCompliance = options.closureCompliance
        p.groundContactGap = model.groundContactGap ?? -1
        p.groundFriction = model.groundFriction
        p.groundRestitution = model.groundRestitution
        p.pinchBlocks = pinchBlocks != nil ? 1 : 0
        p.mappedMaxRows = UInt32(mappedRowCapacity)
        p.mappedCompactYRows = UInt32(mappedCompactYRows)
        p.pairSlotStride = usesSparsePairSlots ? UInt32(capacity.maxContactPairsPerWorld) : 0
        p.mappedPairSlots = UInt32(mappedPairSlots)
        let totalPairCap = max(warmPairCapacity, externalPairCapacity, 1)
        p.mappedTotalPairs = (usesSparseTotalPairs && mappedTotalPairs < totalPairCap) ? UInt32(mappedTotalPairs) : 0
        let prepErrAddr: UInt64 =
            (producerHasSparseHeadroom ? residentContactPreparation?.errors.gpuAddress : nil) ?? 0
        let needsSparseGuard =
            mappedRowCapacity < maxRows
            || (usesCompactRows && mappedCompactYRows < model.worldCount * maxRows)
            || (usesSparsePairSlots && mappedPairSlots < capacity.maxContactPairsPerWorld)
            || p.mappedTotalPairs > 0
            || prepErrAddr != 0
        let flagAddr: UInt64 = needsSparseGuard ? (bRowCount.gpuAddress + UInt64(model.worldCount * 4 * 4)) : 0
        p.sparseGrowFlagAddrLo = UInt32(truncatingIfNeeded: flagAddr)
        p.sparseGrowFlagAddrHi = UInt32(truncatingIfNeeded: flagAddr >> 32)
        p.prepOverflowAddrLo = UInt32(truncatingIfNeeded: prepErrAddr)
        p.prepOverflowAddrHi = UInt32(truncatingIfNeeded: prepErrAddr >> 32)
        p.warmSlotStride = usesSparseWarmStore ? UInt32(capacity.maxContactPairsPerWorld) : 0
        p.contactWarmStart = options.contactWarmStart ? 1 : 0
        return p
    }

    /// Validate coordinates and controls before changing buffers or history.
    /// Throws for non-finite values, wrong layout or nonunit quaternions.
    public func uploadChecked(
        _ state: SteelState,
        resetSolverHistory: Bool = false
    ) throws {
        try state.validateInput(for: model)
        upload(state, resetSolverHistory: resetSolverHistory)
    }

    /// Trusted-state upload. Use `uploadChecked` at an untrusted state boundary;
    /// invalid layout is a programming error in this compatibility API.
    public func upload(
        _ state: SteelState,
        resetSolverHistory: Bool = false
    ) {
        state.preconditionLayout(for: model)
        invalidateMassMatrix()
        invalidateObservations(worlds: 0..<model.worldCount)
        clearBodyParentForces(worlds: 0..<model.worldCount)
        if resetSolverHistory { resetHistory() }
        func copy(
            _ data: [Float], to buffer: MTLBuffer,
            floatOffset: Int = 0
        ) {
            data.withUnsafeBytes { bytes in
                guard bytes.count > 0 else { return }
                precondition(
                    floatOffset * MemoryLayout<Float>.stride
                        + bytes.count <= buffer.length)
                buffer.contents().advanced(
                    by: floatOffset * MemoryLayout<Float>.stride
                )
                .copyMemory(
                    from: bytes.baseAddress!,
                    byteCount: bytes.count)
            }
        }
        simulationTime = state.time
        copy(state.q, to: bQ)
        copy(state.qd, to: bQd)
        uploadControls(state)
    }

    /// Clear persistent warm starts, anchors, and external-pair identities
    /// without recompiling the model or reallocating Metal resources.
    public func resetHistory() {
        invalidateObservations(worlds: 0..<model.worldCount)
        clearBodyParentForces(worlds: 0..<model.worldCount)
        invalidateMassMatrix()
        for buffer in [
            bPositionLambda, bRowLambda,
            bSleepState, bArtAsleep, bSleepQuietPose,
        ] {
            memset(buffer.contents(), 0, buffer.length)
        }
        zeroBuffer(bWarmStore, mappedByteLimit: usesSparseWarmStore ? model.worldCount * mappedPairSlots * SteelWarmLayout.rowsPerPair * 4 : nil)
        zeroBuffer(bFrictionPatches, mappedByteLimit: model.worldCount * mappedPairSlots * Self.frictionPatchPairStride)
        if let saved = compoundPatches?.history {
            zeroBuffer(saved, mappedByteLimit: model.worldCount * mappedPairSlots * CompoundPatches.savedStride)
        }
        if let normals = bNewtonWarmNormals {
            zeroBuffer(normals, mappedByteLimit: usesSparsePairSlots ? model.worldCount * mappedPairSlots * Self.slotsPerPair * 16 : nil)
        }
        if contactStorage == .compatible {
            zeroBuffer(bStaged)
        }
        let closureData = bModel["closures"]!.contents()
            .assumingMemoryBound(to: SIMD4<Float>.self)
        let cw = closureRecordWords
        for c in 0..<model.closureBodyA.count {
            // A slot compiled released stays released: only a fractured
            // closure is re-armed here.
            closureData[c * cw + 4].z = closureData[c * cw + 5].w
            if hasCableClosures {
                closureData[c * cw + 12].w = 0
                closureData[c * cw + 14] = .zero
                closureData[c * cw + 15] = .zero
            }
        }
        if let bCableState {
            memset(bCableState.contents(), 0, bCableState.length)
        }
        rodTree?.resetWarmStart()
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
            $0 + (closureData[$1 * closureRecordWords + 4].z != 0 ? 1 : 0)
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
                        * MemoryLayout<Float>.stride
                )
                .copyMemory(
                    from: bytes.baseAddress!,
                    byteCount: bytes.count)
            }
        }
        copy(state.targetPos, block: 0)
        copy(state.targetVel, block: 1)
        copy(state.appliedTau, block: 2)
        if !state.bodyWrenches.isEmpty {
            copy(state.bodyWrenches, block: 3)
            readsBodyWrenches = true
        } else if readsBodyWrenches {
            let offset = 3 * model.dofCount * MemoryLayout<Float>.stride
            memset(bControls.contents() + offset, 0, model.bodyCount * 6 * MemoryLayout<Float>.stride)
            readsBodyWrenches = false
        }
    }

    /// Read q/qd back into a CPU state.
    public func download(into state: inout SteelState) {
        state.preconditionLayout(for: model)
        func read(_ buf: MTLBuffer, _ count: Int) -> [Float] {
            Array(
                UnsafeBufferPointer(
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
        let slotIndex: Int
        if usesSparsePairSlots {
            let cap = max(capacity.maxContactPairsPerWorld, 1)
            let w = pair / cap
            let slot = pair - w * cap
            guard slot < mappedPairSlots else { return }
            slotIndex = slot * model.worldCount + w
        } else {
            slotIndex = pair
        }
        guard (slotIndex + 1) * stride <= bFrictionPatches.length else { return }
        if bFrictionPatches.storageMode == .private {
            guard let cmd = queue.makeCommandBuffer() else { return }
            syncSparseMappings(to: cmd)
            guard let blit = cmd.makeBlitCommandEncoder() else { return }
            blit.fill(buffer: bFrictionPatches, range: (slotIndex * stride)..<((slotIndex + 1) * stride), value: 0)
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            return
        }
        memset(bFrictionPatches.contents().advanced(by: slotIndex * stride), 0, stride)
    }

    private func warmSlotIndex(for pair: Int) -> Int? {
        if usesSparseWarmStore {
            let cap = max(capacity.maxContactPairsPerWorld, 1)
            let w = pair / cap
            let slot = pair - w * cap
            guard slot < mappedPairSlots else { return nil }
            return slot * model.worldCount + w
        }
        return pair
    }

    private func zeroBufferRange(_ buffer: MTLBuffer, range: Range<Int>) {
        guard range.lowerBound < range.upperBound, range.upperBound <= buffer.length else { return }
        if buffer.storageMode == .private {
            guard let cmd = queue.makeCommandBuffer() else { return }
            syncSparseMappings(to: cmd)
            if let blit = cmd.makeBlitCommandEncoder() {
                blit.fill(buffer: buffer, range: range, value: 0)
                blit.endEncoding()
            }
            cmd.commit()
            cmd.waitUntilCompleted()
            return
        }
        memset(buffer.contents().advanced(by: range.lowerBound), 0, range.count)
    }

    func clearPatchHistory(pair: Int) {
        if let warmSlot = warmSlotIndex(for: pair) {
            let start = (warmSlot * SteelWarmLayout.rowsPerPair + SteelWarmLayout.pointRowsPerPair) * 4
            let end = (warmSlot + 1) * SteelWarmLayout.rowsPerPair * 4
            zeroBufferRange(bWarmStore, range: start..<end)
        }
        clearFrictionPatches(pair: pair)
    }

    /// Both external consumers validate all feature uniqueness before this
    /// commit phase. Repeating that quadratic check here adds no protection.
    private func contactSlots(
        features: SIMD8<Int32>, count: Int,
        identity: Int32
    ) -> SIMD8<Int32> {
        let pair = Int(identity)
        let assignment = externalFeatureSlots[pair].assign(
            features,
            count: count)
        if assignment.reset != 0 {
            if let warmSlot = warmSlotIndex(for: pair) {
                if bWarmStore.storageMode == .private {
                    for slot in 0..<Self.slotsPerPair where assignment.reset & UInt8(1 << slot) != 0 {
                        let base = SteelWarmLayout.point(pair: warmSlot, slot: slot, row: 0) * 4
                        zeroBufferRange(bWarmStore, range: base..<(base + SteelWarmLayout.rowsPerContact * 4))
                    }
                } else {
                    let warm = bWarmStore.contents().assumingMemoryBound(to: Float.self)
                    for slot in 0..<Self.slotsPerPair where assignment.reset & UInt8(1 << slot) != 0 {
                        for row in 0..<SteelWarmLayout.rowsPerContact {
                            warm[SteelWarmLayout.point(pair: warmSlot, slot: slot, row: row)] = 0
                        }
                    }
                }
            }
            clearPatchHistory(pair: pair)
        }
        return assignment.slots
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

    private func pairIdentity(
        for key: ExternalPairKey,
        existing: Int32, activeCount: Int,
        nextReusable: inout Int
    ) throws -> Int32 {
        if existing >= 0 { return existing }
        while nextReusable < externalPairCapacity,
            externalReservedIdentities[nextReusable]
        {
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
        if let warmSlot = warmSlotIndex(for: reusable) {
            let stride = SteelWarmLayout.rowsPerPair * 4
            zeroBufferRange(bWarmStore, range: (warmSlot * stride)..<((warmSlot + 1) * stride))
        }
        clearPatchHistory(pair: reusable)
        return identity
    }

    /// A pair that skips a producer frame must cold-start if it returns.
    /// Retiring it here lets persistence clear only active identity blocks.
    private func retireInactivePairIdentities() {
        for identity in externalActiveIdentities {
            let slot = Int(identity)
            guard !externalReservedIdentities[slot],
                let key = externalPairKeyByIdentity[slot]
            else { continue }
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
        let contactBytes =
            warmPairCapacity * SteelWarmLayout.rowsPerPair
            * MemoryLayout<Float>.stride
        if contactBytes > 0 {
            zeroBuffer(bWarmStore, mappedByteLimit: usesSparseWarmStore ? model.worldCount * mappedPairSlots * SteelWarmLayout.rowsPerPair * 4 : contactBytes)
        }
        zeroBuffer(bFrictionPatches, mappedByteLimit: model.worldCount * mappedPairSlots * Self.frictionPatchPairStride)
        if let saved = compoundPatches?.history {
            zeroBuffer(saved, mappedByteLimit: model.worldCount * mappedPairSlots * CompoundPatches.savedStride)
        }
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
            stream.count <= stream.materials.count
        else {
            throw SteelContactStreamError.invalidStorage(
                count: stream.count, records: stream.records.count,
                materials: stream.materials.count)
        }

        let bodiesPerWorld = model.contactBodyOfShapeIsGlobal ? 0 : model.bodyCount / max(model.worldCount, 1)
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
            return local < 0
                ? -1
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
            let key = ExternalPairKey(
                world: first.worldIndex,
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
                    next.shapeB == first.shapeB
                else { break }
                end += 1
            }
            let count = end - index
            let pairMaterial = stream.materials[index]
            for contact in (index + 1)..<end
            where stream.records[contact].friction != first.friction
                || stream.materials[contact] != pairMaterial
            {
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
                guard
                    steelContactPayloadIsValid(
                        stream.records[contact], stream.materials[contact])
                else {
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
            guard
                steelContactCanRespond(
                    Int(bodyA), Int(bodyB), bodyHasResponseDof)
            else {
                index = end
                continue
            }
            pairsPerWorld[world] += (count + Self.slotsPerPair - 1) / Self.slotsPerPair
            guard pairsPerWorld[world] <= capacity.maxContactPairsPerWorld else {
                throw SteelContactStreamError.pairCapacityExceeded(
                    world: world, demanded: pairsPerWorld[world],
                    capacity: capacity.maxContactPairsPerWorld)
            }
            for start in stride(from: index, to: end, by: Self.slotsPerPair) {
                var blockKey = key
                blockKey.page = (start - index) / Self.slotsPerPair
                runs.append(Run(key: blockKey, start: start, count: min(Self.slotsPerPair, end - start),
                                bodyA: bodyA, bodyB: bodyB))
            }
            index = end
        }

        let dummy = RigidContactRecord(
            shapeA: -1, shapeB: -1, worldIndex: 0,
            pointA: .zero, thicknessA: 0,
            pointB: .zero, thicknessB: 0,
            normal: F3(0, 0, 1), friction: 0)
        var records = Array(
            repeating: dummy,
            count: max(runs.count * Self.slotsPerPair, 1))
        var materials = Array(
            repeating: RigidContactMaterial(restitution: 0),
            count: records.count)
        var counts = [Int32]()
        counts.reserveCapacity(runs.count)
        var pairA = [Int32]()
        pairA.reserveCapacity(runs.count)
        var pairB = [Int32]()
        pairB.reserveCapacity(runs.count)
        var pairWorld = [Int32]()
        pairWorld.reserveCapacity(runs.count)
        beginPairReservations()
        var identities = runs.map { reserveExistingPair($0.key) }
        var sourcePairs = [Int32]()
        sourcePairs.reserveCapacity(runs.count)
        var slotMap = [Int32](
            repeating: 0,
            count: max(runs.count * Self.slotsPerPair, 1))
        var nextReusableIdentity = 0
        for (pair, run) in runs.enumerated() {
            let identity = try pairIdentity(
                for: run.key, existing: identities[pair], activeCount: runs.count,
                nextReusable: &nextReusableIdentity)
            counts.append(Int32(run.count))
            pairA.append(run.bodyA)
            pairB.append(run.bodyB)
            pairWorld.append(run.key.world)
            identities[pair] = identity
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
        var worldStart = [Int32](repeating: 0, count: model.worldCount + 1)
        for world in 0..<model.worldCount {
            worldStart[world + 1] = worldStart[world] + Int32(pairsPerWorld[world])
        }
        func upload<T>(_ values: [T], to buffer: MTLBuffer) {
            guard !values.isEmpty else { return }
            values.withUnsafeBytes { raw in
                precondition(raw.count <= buffer.length)
                if buffer.storageMode == .private {
                    guard let staging = device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared),
                          let cmd = queue.makeCommandBuffer()
                    else { return }
                    syncSparseMappings(to: cmd)
                    if let blit = cmd.makeBlitCommandEncoder() {
                        blit.copy(from: staging, sourceOffset: 0, to: buffer, destinationOffset: 0, size: raw.count)
                        blit.endEncoding()
                    }
                    cmd.commit()
                    cmd.waitUntilCompleted()
                } else {
                    buffer.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
                }
            }
        }
        try allocateHostContactBuffers()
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
    func prepareExternalContacts(
        _ stream: SteelMetalContactStream
    ) throws
        -> Int
    {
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
        let metadata =
            [
                stream.pairContactCounts, stream.pairShapes,
            ] + (stream.pairWorlds.map { [$0] } ?? []) + (stream.overflow.map { [$0.pairOffsets] } ?? [])
        guard
            ([stream.records, stream.materials, stream.pairFeatures] + metadata).allSatisfy({
                $0.device.registryID == device.registryID
            })
        else { throw SteelMetalRunError.incompatibleContactDevice }
        guard metadata.allSatisfy({ $0.storageMode != .private }) else {
            throw SteelMetalRunError.invalidContactBuffers(
                "compact pair metadata must be host-visible")
        }
        guard stream.pairCount >= 0, stream.candidatePairCount >= 0,
            stream.pairCount <= stream.pairCapacity
        else {
            throw SteelMetalRunError.invalidContactBuffers(
                "invalid pair count or producer capacity")
        }
        guard stream.candidatePairCount <= stream.pairCount else {
            throw SteelContactStreamError.capacityExceeded(
                demanded: stream.candidatePairCount, emitted: stream.pairCount)
        }
        let contactStride = stream.contactStride
        let extra = stream.overflow
        let extraRows = extra?.rowCapacity ?? 0
        let maxContacts = extra?.maxContactsPerPair ?? contactStride
        let inlinePairCount = extra == nil ? stream.pairCount : stream.pairCapacity
        guard contactStride >= Self.slotsPerPair, contactStride.isMultiple(of: Self.slotsPerPair),
              maxContacts >= contactStride, maxContacts <= Int(Int32.max), maxContacts.isMultiple(of: Self.slotsPerPair),
              extraRows >= 0, extraRows < Int(Int32.max), extraRows.isMultiple(of: Self.slotsPerPair),
              extra == nil || (contactStride == Self.slotsPerPair && extraRows > 0),
              inlinePairCount <= (Int(Int32.max) - extraRows) / contactStride else {
            throw SteelMetalRunError.invalidContactBuffers("invalid contact record stride or count")
        }
        let blocks = contactStride / Self.slotsPerPair
        let inlineRows = inlinePairCount * contactStride
        let rowCapacity = inlineRows + extraRows
        guard
            stream.records.length / MemoryLayout<RigidContactRecord>.stride >= rowCapacity,
            stream.materials.length / MemoryLayout<RigidContactMaterial>.stride >= rowCapacity,
            stream.pairContactCounts.length / MemoryLayout<UInt32>.stride >= stream.pairCount,
            stream.pairShapes.length / MemoryLayout<SIMD2<Int32>>.stride >= stream.pairCount,
            stream.pairFeatures.length / MemoryLayout<Int32>.stride >= rowCapacity,
            extra.map({ $0.pairOffsets.length / MemoryLayout<UInt32>.stride >= stream.pairCount }) ?? true,
            stream.pairWorlds.map({ $0.length / MemoryLayout<Int32>.stride >= stream.pairCount }) ?? true
        else {
            throw SteelMetalRunError.invalidContactBuffers(
                "buffer storage is smaller than its declared pair count")
        }

        let countPtr = stream.pairContactCounts.contents().assumingMemoryBound(to: UInt32.self)
        let shapePtr = stream.pairShapes.contents().assumingMemoryBound(to: SIMD2<Int32>.self)
        let featureStaging: MTLBuffer?
        let featurePtr: UnsafeMutablePointer<Int32>
        if stream.pairFeatures.storageMode == .private && rowCapacity > 0 {
            let bytes = rowCapacity * MemoryLayout<Int32>.stride
            guard let staging = device.makeBuffer(length: bytes, options: .storageModeShared),
                  let cmd = queue.makeCommandBuffer(),
                  let blit = cmd.makeBlitCommandEncoder()
            else { throw SteelMetalRunError.commandBufferUnavailable }
            blit.copy(from: stream.pairFeatures, sourceOffset: 0, to: staging, destinationOffset: 0, size: bytes)
            blit.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            featureStaging = staging
            featurePtr = staging.contents().assumingMemoryBound(to: Int32.self)
        } else {
            featureStaging = nil
            featurePtr = stream.pairFeatures.contents().assumingMemoryBound(to: Int32.self)
        }
        _ = featureStaging
        let worldPtr = stream.pairWorlds?.contents().assumingMemoryBound(to: Int32.self)
        let offsets = extra?.pairOffsets.contents().assumingMemoryBound(to: UInt32.self)
        let bodiesPerWorld = model.contactBodyOfShapeIsGlobal ? 0 : model.bodyCount / max(model.worldCount, 1)
        let bodyUpperBound = model.contactBodyOfShapeIsGlobal ? model.bodyCount : bodiesPerWorld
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
            guard local < Int32(bodyUpperBound) else {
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
            guard count <= maxContacts else {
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
                    index: sourcePair * contactStride)
            }
            let bodyA = try body(for: shapes.x, world: world)
            let bodyB = try body(for: shapes.y, world: world)
            guard bodyA >= 0 || bodyB >= 0 else {
                throw SteelContactStreamError.staticPair(
                    index: sourcePair * contactStride)
            }
            let source = sourcePair * contactStride
            let extraStart = count > contactStride ? Int(offsets?[sourcePair] ?? 0) : 0
            if count > contactStride,
                (!extraStart.isMultiple(of: Self.slotsPerPair) || extraStart > extraRows || count - contactStride > extraRows - extraStart) {
                throw SteelMetalRunError.invalidContactBuffers("pair \(sourcePair) exceeds the extra row arena")
            }
            let activeBlocks = (count + Self.slotsPerPair - 1) / Self.slotsPerPair
            let responds = steelContactCanRespond(Int(bodyA), Int(bodyB), bodyHasResponseDof)
            if responds {
                pairsPerWorld[world] += activeBlocks
                guard pairsPerWorld[world] <= capacity.maxContactPairsPerWorld else {
                    throw SteelContactStreamError.pairCapacityExceeded(
                        world: world, demanded: pairsPerWorld[world], capacity: capacity.maxContactPairsPerWorld)
                }
            }
            var seenFeatures = Set<Int32>()
            for block in 0..<activeBlocks {
                let start = block * Self.slotsPerPair
                let length = min(Self.slotsPerPair, count - start)
                let row = start < contactStride ? source + start : inlineRows + extraStart + start - contactStride
                var features = SIMD8<Int32>(repeating: 0)
                for j in 0..<length {
                    let feature = featurePtr[row + j]
                    guard seenFeatures.insert(feature).inserted else {
                        throw SteelContactStreamError.duplicateFeature(
                            world: world, shapeA: shapes.x, shapeB: shapes.y, feature: feature)
                    }
                    features[j] = feature
                }
                if responds {
                    var blockKey = key
                    blockKey.page = block
                    runs.append(DeviceRun(sourcePair: row / Self.slotsPerPair, count: length,
                                          bodyA: bodyA, bodyB: bodyB, key: blockKey, features: features))
                }
            }
        }
        var worldStart = [Int32](repeating: 0, count: model.worldCount + 1)
        for world in 0..<model.worldCount {
            worldStart[world + 1] = worldStart[world] + Int32(pairsPerWorld[world])
        }
        // Visit the physical pages in the same order as the resident GPU
        // adapter so both consume inline rows before the overflow arena.
        if extra != nil { runs.sort { $0.sourcePair < $1.sourcePair } }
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

        if blocks > 1 || extra != nil {
            let bytes = max(1, rowCapacity / Self.slotsPerPair) * MemoryLayout<UInt32>.stride
            if (externalPageCounts?.length ?? 0) < bytes {
                guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                    throw SteelMetalRunError.scratchAllocationFailed(name: "contact page counts", bytes: bytes)
                }
                externalPageCounts = buffer
            }
            let counts = externalPageCounts!.contents().assumingMemoryBound(to: UInt32.self)
            for run in runs { counts[run.sourcePair] = UInt32(run.count) }
        }
        let activeCount = runs.count
        var pairA = [Int32](repeating: -1, count: activeCount)
        var pairB = [Int32](repeating: -1, count: activeCount)
        let pairWorld = runs.map(\.key.world)
        beginPairReservations()
        var identities = runs.map { reserveExistingPair($0.key) }
        let sourcePairs = runs.map { Int32($0.sourcePair) }
        var slotMap = [Int32](
            repeating: 0,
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

        func upload<T>(_ values: [T], to buffer: MTLBuffer) {
            guard !values.isEmpty else { return }
            values.withUnsafeBytes { raw in
                precondition(raw.count <= buffer.length)
                if buffer.storageMode == .private {
                    guard let staging = device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared),
                          let cmd = queue.makeCommandBuffer()
                    else { return }
                    syncSparseMappings(to: cmd)
                    if let blit = cmd.makeBlitCommandEncoder() {
                        blit.copy(from: staging, sourceOffset: 0, to: buffer, destinationOffset: 0, size: raw.count)
                        blit.endEncoding()
                    }
                    cmd.commit()
                    cmd.waitUntilCompleted()
                } else {
                    buffer.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
                }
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

    /// The immediate response keeps a whole world's velocities on chip; the
    /// propagation sweep keeps them in device memory, so the threadgroup
    /// budget does not apply to it.
    func validateSolveSchedule() throws {
        if !model.closureBodyA.isEmpty && options.closureWarmStart != (storeClosureLoads != nil) {
            throw SteelConfigurationError.unsupported("closure warm starting is selected at solver construction")
        }
        if options.observables != observables {
            throw SteelConfigurationError.unsupported("force observables are selected at solver construction")
        }
        if let reason = options.metalContactUnsupportedReason(
            model: model, adhesive: builtinAdhesiveCount > 0 || externalAdhesiveCount > 0, torsion: articulatedTorsionK != nil, response: articulatedContactResponse,
            allowPropagationSleep: rodTree != nil)
        {
            throw SteelConfigurationError.unsupported(reason)
        }
        if options.contactWarmStart && newtonWarmSeed == nil {
            throw SteelConfigurationError.unsupported("contact warm starting must be enabled at solver construction")
        }
        if options.frictionModel.coupledMode != compiledCoupledFrictionMode {
            throw SteelConfigurationError.unsupported("the coupled friction mode is selected at solver construction")
        }
        if let reason = model.serialOptionsUnsupportedReason(
            options, response: articulatedContactResponse, allowPropagationNesterov: rodTree != nil)
        {
            throw SteelConfigurationError.unsupported(reason)
        }
        if rodTree != nil, let reason = SteelMetalRodTree.unsupportedRuntimeOptionReason(options) {
            throw SteelConfigurationError.unsupported(reason)
        }
        if options.prepareInterval <= 0 {
            throw SteelConfigurationError.unsupported("prepareInterval (\(options.prepareInterval)) must be positive")
        }
        if options.prepareInterval > 1 {
            throw SteelConfigurationError.unsupported("prepareInterval > 1 is only supported by ColoredSolver")
        }
        if options.nesterovMomentum && bMomentumHistory == nil && rodTree == nil {
            throw SteelConfigurationError.unsupported("nesterov_momentum must be enabled at solver construction")
        }
        guard articulatedContactResponse == .immediate else { return }
        let velocityBytes = ((model.maxWorldDofs * 4 + 15) / 16) * 16
        guard velocityBytes + 48 * MemoryLayout<Float>.stride <= device.maxThreadgroupMemoryLength else {
            throw SteelMetalModelError.worldDofs(
                count: model.maxWorldDofs,
                limit: (device.maxThreadgroupMemoryLength - 48 * 4) / 4)
        }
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
        try runEncoded(
            steps: steps, dt: dt, contacts: .primitives)
    }

    /// Run one step with externally generated rigid contacts. Body-local
    /// witnesses refresh inside the step, but the world normal is a producer
    /// snapshot and must be regenerated before a later substep.
    public func run(
        steps: Int, dt: Float,
        contacts stream: RigidContactStream
    ) throws {
        try steelValidateTimeStep(dt)
        try validateSolveSchedule()
        guard steps >= 0 else { throw SteelInputError.stepCount(steps) }
        guard steps == 1 else {
            throw SteelMetalRunError.externalContactsRequireSingleStep(steps)
        }
        let pairCount = try prepareExternalContacts(stream)
        try runEncoded(
            steps: steps, dt: dt, contacts: .stream(.init(
                records: bExternalRecords, materials: bExternalMaterials,
                pairContactCounts: bExternalPairContactCount, count: pairCount)))
    }

    /// Run from producer-owned Metal contact buffers. Only pair/body/identity
    /// metadata is read and uploaded by the host; the hot point/material
    /// arrays stay device-resident end to end.
    public func run(
        steps: Int, dt: Float,
        metalContacts stream: SteelMetalContactStream
    ) throws {
        try steelValidateTimeStep(dt)
        try validateSolveSchedule()
        guard steps >= 0 else { throw SteelInputError.stepCount(steps) }
        guard steps == 1 else {
            throw SteelMetalRunError.externalContactsRequireSingleStep(steps)
        }
        let pairCount = try prepareExternalContacts(stream)
        try runEncoded(
            steps: steps, dt: dt, contacts: .stream(.init(
                records: stream.records, materials: stream.materials,
                pairContactCounts: stream.contactStride == Self.slotsPerPair && stream.overflow == nil
                    ? stream.pairContactCounts : externalPageCounts!,
                count: pairCount)))
    }

    private func runEncoded(
        steps: Int, dt: Float, contacts: SteelStepContacts
    ) throws {
        guard model.kinematicRotations.isEmpty || contacts.stream != nil else {
            throw SteelInputError.kinematicContactsRequireExternalStream
        }
        lastRunUsedSpecializedFullStep = false
        let timing = collectContactPreparationTimings
        let encodeStarted = timing ? Date.timeIntervalSinceReferenceDate : 0
        if steps > 0 {
            prepareContactSourceTransition(
                usingExternal: contacts.stream != nil)
        }
        let savedStepCounter = stepCounter
        let savedMassFactorTimeStep = massFactorTimeStep
        let savedPendingMassWorlds = pendingMassWorlds
        let savedSimulationTime = simulationTime
        var startStep = 0
        while startStep < steps || (steps == 0 && startStep == 0) {
            memset(bRunDiagnostics.contents(), 0, bRunDiagnostics.length)
            memset(bInvalidExternalContact.contents(), 0, bInvalidExternalContact.length)
            clearSparseGrowDemand()
            stepCounter = savedStepCounter + startStep
            massFactorTimeStep = startStep == 0 ? savedMassFactorTimeStep : dt
            // Setting the time step drops the pending per-world refreshes; the first step still owes them.
            if startStep == 0 { pendingMassWorlds = savedPendingMassWorlds }
            simulationTime = savedSimulationTime + Double(startStep) * Double(dt)
            guard let realCommand = queue.makeCommandBuffer() else {
                throw SteelMetalRunError.commandBufferUnavailable
            }
            // Built-in contacts are detected every `interval` substeps and reused in between.
            let interval = contacts.stream == nil && !options.sleepEnabled ? contactCadence.interval(steps: steps) : 1
            if interval > 1 { try prepareContactReuse() }
            syncSparseMappings(to: realCommand)
            let dispatchProfiler = profileDispatchesNextRun ? try SteelDispatchProfiler(device: device) : nil
            profileDispatchesNextRun = false
            let cmd = dispatchProfiler?.wrap(realCommand) ?? realCommand
            if SteelGPUDebugLabels.enabled { realCommand.label = "steel run: \(steps) substeps" }
            guard var enc = cmd.makeComputeCommandEncoder() else {
                throw SteelMetalRunError.commandEncoderUnavailable
            }
            var ranCompiledFullStep = false
            if startStep == 0 && steps > 0 && contacts.stream == nil,
               let fullHook = compiledFullStepHook,
               canUseSpecializedFullStep,
               model.closureBodyA.isEmpty,
               !model.groundEnabled,
               model.staticShapes.isEmpty,
               pairCount == 0,
               !gravityState.usesAuthored,
               gravityState.worldOverrides.isEmpty
            {
                let ctx = SteelMetalCompiledFullStepContext(
                    encoder: enc,
                    steps: steps,
                    dt: dt,
                    worldCount: model.worldCount,
                    modelRevision: modelRevision,
                    gravity: gravityState.uniform,
                    iterations: options.iterations,
                    options: options,
                    bQ: bQ,
                    bQd: bQd,
                    bControls: bControls,
                    bPositionLambda: bPositionLambda,
                    maxRowsPerWorld: capacity.maxRowsPerWorld)
                if fullHook(ctx) {
                    ranCompiledFullStep = true
                    lastStepUsedSpecializedDynamics = false
                    lastStepUsedSpecializedResponse = false
                    lastStepUsedSpecializedGsSolve = false
                    lastRunUsedSpecializedFullStep = true
                    factorBufferZeroedForCompiled = false
                    massFactorTimeStep = nil
                    stepCounter += steps
                    simulationTime += Double(steps) * Double(dt)
                }
            }
            if !ranCompiledFullStep {
                for step in startStep..<steps {
                    if SteelGPUDebugLabels.enabled {
                        enc.pushDebugGroup(
                            "substep \(step + 1)/\(steps)"
                                + (interval == 1 ? "" : step % interval == 0 ? " · collision" : " · reused contacts"))
                    }
                    enc = try encodeStep(
                        enc, dt: dt,
                        refreshMass: needsMassRefresh(dt: dt),
                        contactInterval: interval, reusesContacts: step % interval != 0,
                        publishesParentWrenches: step == steps - 1, contacts: contacts)
                    if SteelGPUDebugLabels.enabled { enc.popDebugGroup() }
                    massFactorTimeStep = dt
                    stepCounter += 1
                    simulationTime += Double(dt)
                }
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
                factorBufferZeroedForCompiled = false
                throw SteelMetalRunError.executionFailed(
                    status: Int(cmd.status.rawValue),
                    message: cmd.error?.localizedDescription ?? "unknown Metal error")
            }
            let growNeeded = sparseGrowDemand()
            let compactGrowNeeded = sparseCompactYGrowDemand()
            let grewRows = growNeeded > mappedRowCapacity && mappedRowCapacity < maxRows
            let grewCompact = usesCompactRows && compactGrowNeeded > mappedCompactYRows && mappedCompactYRows < model.worldCount * maxRows
            if grewRows || grewCompact {
                factorBufferZeroedForCompiled = false
                if let firstIdx = sparseGrowFirstStepIndex() {
                    startStep = max(startStep, min(steps, firstIdx - savedStepCounter - 1))
                }
                if grewRows { try growMappedRowCapacity(toAtLeast: growNeeded) }
                if grewCompact { try growMappedCompactYRows(toAtLeast: compactGrowNeeded) }
                continue
            }
            if steps > 0 {
                lastRunUsedExternalContacts = contacts.stream != nil
            }
            lastGPUTime = max(cmd.gpuEndTime - cmd.gpuStartTime, 0)
            if let dispatchProfiler { lastDispatchProfile = try dispatchProfiler.resolve() }
            if contacts.stream != nil {
                let invalid = bInvalidExternalContact.contents()
                    .assumingMemoryBound(to: UInt32.self).pointee
                lastInvalidDeviceContactCount = Int(invalid)
            } else {
                lastInvalidDeviceContactCount = 0
            }
            try validateCompletedRun(checkStateFiniteness: ranCompiledFullStep)
            return
        }
    }

    func finishResidentCommand(_ command: MTLCommandBuffer) throws {
        guard command.status == .completed, command.error == nil else {
            throw SteelMetalRunError.executionFailed(
                status: Int(command.status.rawValue),
                message: command.error?.localizedDescription ?? "command did not complete")
        }
        lastGPUTime = max(command.gpuEndTime - command.gpuStartTime, 0)
        lastInvalidDeviceContactCount = Int(
            bInvalidExternalContact.contents()
                .assumingMemoryBound(to: UInt32.self).pointee)
        try validateCompletedRun()
    }

    func checkTorsionStatus() throws {
        guard articulatedTorsionK != nil, let constraintAccounting else { return }
        let flags = constraintAccounting.contents().assumingMemoryBound(to: UInt32.self)
        if let w = (0...model.worldCount).first(where: { flags[$0] != 0 }) {
            throw SteelMetalRunError.torsionCapacityExceeded(world: w)
        }
    }

    func validateCompletedRun(checkStateFiniteness: Bool = false) throws {
        try checkTorsionStatus()
        let status = bRunDiagnostics.contents().assumingMemoryBound(to: UInt32.self)
        if checkStateFiniteness {
            let qPtr = bQ.contents().assumingMemoryBound(to: Float.self)
            let qdPtr = bQd.contents().assumingMemoryBound(to: Float.self)
            for world in 0..<model.worldCount {
                let q0 = Int(model.worldCoordStart[world])
                let q1 = Int(model.worldCoordStart[world + 1])
                let d0 = Int(model.worldDofStart[world])
                let d1 = Int(model.worldDofStart[world + 1])
                var nonFinite = false
                for c in q0..<q1 where !qPtr[c].isFinite {
                    nonFinite = true
                    break
                }
                if !nonFinite {
                    for d in d0..<d1 where !qdPtr[d].isFinite {
                        nonFinite = true
                        break
                    }
                }
                if nonFinite {
                    status[world * 4 + 2] = 1
                }
            }
        }
        let usage = (0..<model.worldCount).map { world in
            SteelRowCapacityUsage(
                capacity: maxRows,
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
        return try runProfiled(
            dt: dt, contacts: .primitives)
    }

    /// Internal matched-input schedule diagnostics with explicit CPU witnesses.
    func runProfiled(dt: Float, contacts: RigidContactStream) throws -> SteelStageTimings {
        try steelValidateTimeStep(dt)
        try validateSolveSchedule()
        let pairCount = try prepareExternalContacts(contacts)
        return try runProfiled(
            dt: dt, contacts: .stream(.init(
                records: bExternalRecords, materials: bExternalMaterials,
                pairContactCounts: bExternalPairContactCount, count: pairCount)))
    }

    public func runProfiled(
        dt: Float, metalContacts stream: SteelMetalContactStream
    ) throws -> SteelStageTimings {
        try steelValidateTimeStep(dt)
        try validateSolveSchedule()
        let pairCount = try prepareExternalContacts(stream)
        return try runProfiled(
            dt: dt, contacts: .stream(.init(
                records: stream.records, materials: stream.materials,
                pairContactCounts: stream.contactStride == Self.slotsPerPair && stream.overflow == nil
                    ? stream.pairContactCounts : externalPageCounts!,
                count: pairCount)))
    }

    private func runProfiled(
        dt: Float, contacts: SteelStepContacts
    ) throws -> SteelStageTimings {
        guard model.kinematicRotations.isEmpty || contacts.stream != nil else {
            throw SteelInputError.kinematicContactsRequireExternalStream
        }
        lastRunUsedSpecializedFullStep = false
        memset(bRunDiagnostics.contents(), 0, bRunDiagnostics.length)
        memset(bInvalidExternalContact.contents(), 0, bInvalidExternalContact.length)
        prepareContactSourceTransition(
            usingExternal: contacts.stream != nil)
        let sampler = try SteelStageSampler(device: device)
        guard let command = queue.makeCommandBuffer() else {
            throw SteelMetalRunError.commandBufferUnavailable
        }
        let encoder = try sampler.makeStageEncoder(command, "Steel dynamics")
        let finalEncoder = try encodeStep(
            encoder, stageEncoder: { try? sampler.makeStageEncoder(command, $0) }, dt: dt,
            refreshMass: needsMassRefresh(dt: dt), contacts: contacts)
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
        lastRunUsedExternalContacts = contacts.stream != nil
        lastInvalidDeviceContactCount =
            contacts.stream != nil
            ? Int(
                bInvalidExternalContact.contents()
                    .assumingMemoryBound(to: UInt32.self).pointee) : 0
        try validateCompletedRun()
        let total = max(command.gpuEndTime - command.gpuStartTime, 0)
        lastGPUTime = total
        return try SteelStageTimings(stages: sampler.resolve(total: total), total: total)
    }

    func dispatch(
        _ enc: MTLComputeCommandEncoder,
        _ pipeline: MTLComputePipelineState, threads: Int,
        threadgroup: Int = 0
    ) {
        guard threads > 0 else { return }
        enc.setComputePipelineState(pipeline)
        let tg: Int
        if threadgroup > 0 {
            precondition(
                threadgroup <= pipeline.maxTotalThreadsPerThreadgroup,
                "explicit threadgroup \(threadgroup) exceeds pipeline maximum \(pipeline.maxTotalThreadsPerThreadgroup)")
            tg = threadgroup
        } else {
            let maxWidth = min(pipeline.maxTotalThreadsPerThreadgroup, 256)
            var width = maxWidth >= 32 ? (maxWidth / 32) * 32 : max(maxWidth, 1)
            // Keep at least 64 threadgroups (down to one 32-lane SIMD group) so
            // small per-world and per-articulation dispatches saturate multi-core GPUs.
            while width >= 64 && threads < width * 64 {
                width = (width >> 1) & ~31
            }
            tg = max(width, 1)
        }
        enc.dispatchThreads(
            MTLSize(width: threads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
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

    /// Allocate the reuse anchors of the staged contacts (once).
    /// Room for a host stream of `externalPairCapacity` pairs, made when the first one arrives.
    private func allocateHostContactBuffers() throws {
        let pairs = max(externalPairCapacity, 1)
        func zeros(_ bytes: Int, _ name: String) throws -> MTLBuffer {
            BufferLedger.record("solver host \(name)", bytes: bytes)
            guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "host \(name)", bytes: bytes)
            }
            memset(buffer.contents(), 0, buffer.length)
            return buffer
        }
        let records = pairs * Self.slotsPerPair * MemoryLayout<RigidContactRecord>.stride
        guard bExternalRecords.length < records else { return }
        bExternalRecords = try zeros(records, "contact records")
        bExternalMaterials = try zeros(
            pairs * Self.slotsPerPair * MemoryLayout<RigidContactMaterial>.stride, "contact materials")
        bExternalPairContactCount = try zeros(pairs * 4, "contact counts")
    }

    func prepareContactReuse() throws {
        guard bStagedLocal == nil else { return }
        let pairs = max(warmPairCapacity, externalPairCapacity, 1)
        let bytesPerPair = Self.slotsPerPair * Self.stagedLocalStride
        let bytes = pairs * bytesPerPair
        if usesSparseTotalPairs,
           #available(macOS 26.0, iOS 26.0, *),
           let ctx = sparseContextStorage as? MetalSparseContext
        {
            let sparse = try ctx.makeBuffer(capacity: bytes, label: "solver staged contact anchors")
            try sparse.map(until: mappedTotalPairs * bytesPerPair)
            sparseTotalPairEntries.append((sparse, bytesPerPair))
            bStagedLocal = sparse.mtlBuffer
            return
        }
        BufferLedger.record("solver staged contact anchors", bytes: bytes)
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
        factorBufferZeroedForCompiled = false
    }

    private func massRefreshOrder(_ ids: [UInt32]) throws -> MTLBuffer {
        let bytes = ids.count * MemoryLayout<UInt32>.stride
        guard let buffer = device.makeBuffer(bytes: ids, length: bytes, options: .storageModeShared) else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "partial mass refresh order", bytes: bytes)
        }
        return buffer
    }

    func needsMassRefresh(dt: Float) -> Bool {
        massFactorTimeStep != dt
            || stepCounter % max(options.massMatrixInterval, 1) == 0
    }

    @discardableResult
    func encodeStep(
        _ initialEncoder: MTLComputeCommandEncoder,
        stageEncoder: ((String) -> MTLComputeCommandEncoder?)? = nil,
        dt: Float,
        refreshMass: Bool = true,
        contactInterval: Int = 1,
        reusesContacts: Bool = false,
        posesPublished: Bool = false,
        publishesParentWrenches: Bool = true,
        contacts contactSource: SteelStepContacts = .primitives
    ) throws
        -> MTLComputeCommandEncoder
    {
        var enc = initialEncoder
        enc.useResource(bRowCount, usage: [.read, .write])
        if let prepErrors = residentContactPreparation?.errors { enc.useResource(prepErrors, usage: .read) }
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
            enc.useResource(bRowCount, usage: [.read, .write])
            if let prepErrors = residentContactPreparation?.errors { enc.useResource(prepErrors, usage: .read) }
        }
        let contactStream = contactSource.stream
        if contactStream != nil {
            if hasExternalCompoundShapes && compoundPatches == nil && options.frictionModel.usesPersistentPatches {
                throw SteelConfigurationError.unsupported("enable compound friction anchors when constructing the external solver")
            }
            try prepareExternalPatchLeafSupport()
        }
        if options.contactReductionPolicy == .spatialExtremes {
            guard options.contactReductionCellSize.isFinite && options.contactReductionCellSize > 0 else {
                throw SteelConfigurationError.unsupported("contact reduction requires a finite, positive cell size")
            }
            if contactStream != nil { try prepareReductionStorage() }
        }
        let activePairCount = contactStream?.manifolds.capacity ?? pairCount
        let devicePairCount: (buffer: MTLBuffer, offset: Int)?
        if case .device(let count, let offset) = contactStream?.manifolds.count {
            devicePairCount = (count, offset)
        } else {
            devicePairCount = nil
        }
        let devicePairDispatch = contactStream?.indirectDispatch
        let useExternalContacts = contactStream != nil
        var p = params(
            dt: dt, velocityPass: false,
            pairCount: activePairCount)
        p.posesPublished = posesPublished ? 1 : 0
        var pVel = params(
            dt: dt, velocityPass: true,
            pairCount: activePairCount)
        let massFactor = groupedMassFactor
        let partialRefresh = !refreshMass && !pendingMassWorlds.isEmpty
        let runGroupFactor = (refreshMass || partialRefresh) && (massFactor?.count ?? 0) > 0
        p.refreshMass = runGroupFactor ? 2 : (refreshMass || partialRefresh ? 1 : 0)
        pVel.refreshMass = p.refreshMass
        let compound = useExternalContacts && p.useFrictionPatches != 0 ? compoundPatches : nil
        let constraintSolutionTape = self.constraintSolutionTape ?? recordingTape?.constraintSolution
        let anchorInputs =
            p.useFrictionPatches != 0 && constraintSolutionTape?.recordsEndpoint == true
            ? try constraintSolutionTape?.recordAnchors(self, encoder: enc, pairs: activePairCount) : nil
        if compound != nil {
            p.compoundPatchCapacity = UInt32(capacity.maxContactPairsPerWorld)
            pVel.compoundPatchCapacity = p.compoundPatchCapacity
        }
        // The terminal pass completes impacts with at most this many sweeps;
        // the serial kernel reads the budget from its own parameters.
        pVel.iterations = UInt32(
            max(
                1,
                min(
                    Int(p.iterations),
                    options.impactCompletionIterations ?? Int(p.iterations))))
        // Impact displacement and terminal velocity differ even when optional
        // relaxation is disabled. Only worlds with an actual event solve this
        // extra pass, including plastic contacts and joint stops. Models
        // without either unilateral family omit it.
        let needsImpactPass =
            options.impactModel == .analyticTargets
            && (useExternalContacts || activePairCount > 0 || hasJointPositionLimits)
        if pVel.velocityIterations == 0 && needsImpactPass {
            pVel.velocityIterations = 1
            pVel.velocityPass = 2
        }
        if let devicePairCount {
            if bDeviceContactParams == nil {
                bDeviceContactParams = device.makeBuffer(
                    length: MemoryLayout<Params>.stride, options: .storageModePrivate)
            }
            guard let target = bDeviceContactParams else {
                throw SteelMetalRunError.scratchAllocationFailed(
                    name: "device parameters", bytes: MemoryLayout<Params>.stride)
            }
            enc.setBytes(&p, length: MemoryLayout<Params>.stride, index: 0)
            enc.setBuffer(devicePairCount.buffer, offset: devicePairCount.offset, index: 1)
            enc.setBuffer(target, offset: 0, index: 2)
            dispatch(enc, deviceContactParams, threads: 1)
        }
        func bindPositionParameters() {
            if devicePairCount != nil {
                enc.setBuffer(bDeviceContactParams, offset: 0, index: 0)
            } else {
                enc.setBytes(&p, length: MemoryLayout<Params>.stride, index: 0)
            }
        }
        func dispatchPairs(_ pipeline: MTLComputePipelineState) {
            if let devicePairDispatch {
                enc.setComputePipelineState(pipeline)
                enc.dispatchThreadgroups(
                    indirectBuffer: devicePairDispatch, indirectBufferOffset: 0,
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            } else {
                dispatch(enc, pipeline, threads: max(activePairCount, 1))
            }
        }
        let M = { (n: String) in self.bModel[n]! }
        let pairBodyA =
            useExternalContacts
            ? bExternalPairBodyA : M("pairBodyA")
        let pairBodyB =
            useExternalContacts
            ? bExternalPairBodyB : M("pairBodyB")
        let worldPairStart =
            useExternalContacts
            ? bExternalWorldPairStart : M("worldPairStart")
        let pairWorld =
            useExternalContacts
            ? bExternalPairWorld : M("pairWorld")
        let pairIdentity =
            useExternalContacts
            ? bExternalPairIdentity : M("pairIdentity")
        let pairContactSlot =
            useExternalContacts
            ? bExternalContactSlot : M("pairContactSlot")

        func encodeSleepUpdate() {
            guard options.sleepEnabled || hadSleepEnabled else { return }
            bindPositionParameters()
            let motionThreshSq: Float = options.sleepMotionThreshold > 0
                ? options.sleepMotionThreshold * options.sleepMotionThreshold : 0
            var thresholds = SIMD4(options.sleepLinearSpeed, options.sleepAngularSpeed,
                                   options.sleepRequiresPhysicalSupport ? 1 : 0, motionThreshSq)
            let interval: Float = options.sleepQuietTime == nil ? 1 : p.dt
            var timing = SIMD2(options.sleepEnabled ? interval : 0,
                               options.sleepQuietTime ?? Float(max(1, options.sleepSteps)))
            let buffers = [worldPairStart, pairBodyA, pairBodyB, bStaged, bQd, bControls,
                           M("jointArticulation"), M("artDofStart"), M("sleepNodes"), bSleepState, bArtAsleep]
            for (index, buffer) in buffers.enumerated() { enc.setBuffer(buffer, offset: 0, index: index + 1) }
            enc.setBytes(&thresholds, length: MemoryLayout<SIMD4<Float>>.stride, index: 12)
            enc.setBytes(&timing, length: MemoryLayout<SIMD2<Float>>.stride, index: 13)
            let kinematics = [M("artJointStart"), M("jointChild"), M("jointAncestor"), M("jointQdStart"),
                              bJointS, bBodyComWorld, bArtOrigin]
            for (index, buffer) in kinematics.enumerated() { enc.setBuffer(buffer, offset: 0, index: index + 14) }
            enc.setBuffer(bSleepQuietPose, offset: 0, index: 21)
            enc.setBuffer(M("worldGravity"), offset: 0, index: 22)
            enc.setBuffer(bFrictionPatches, offset: 0, index: 23)
            enc.setBuffer(pairIdentity, offset: 0, index: 24)
            enc.setBuffer(M("closures"), offset: 0, index: 25)
            enc.setBuffer(M("closureWorldStart"), offset: 0, index: 26)
            enc.setBuffer(bClosureRowStart, offset: 0, index: 27)
            enc.setBuffer(bBodyQ, offset: 0, index: 28)
            enc.setBuffer(M("bodyInertia"), offset: 0, index: 29)
            enc.setBuffer(M("bodyMass"), offset: 0, index: 30)
            let perWorldArt = isHeterogeneousWorlds
                ? model.maxWorldArticulations
                : (model.worldCount > 0 ? model.articulationCount / model.worldCount : 0)
            let perWorldPairs = model.worldCount > 0 ? activePairCount / model.worldCount : 0
            if perWorldPairs >= 64 || perWorldArt >= 16 || model.worldCount <= 16
                || (devicePairCount != nil && model.worldCount <= 64) {
                let tg = min(128, updateSleepTG.maxTotalThreadsPerThreadgroup)
                enc.setComputePipelineState(updateSleepTG)
                enc.dispatchThreadgroups(
                    MTLSize(width: model.worldCount, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1))
            } else {
                dispatch(enc, updateSleep, threads: model.worldCount)
            }
            hadSleepEnabled = options.sleepEnabled
        }

        // O(N) Featherstone ABA fast path for pure cable/rod propagation worlds.
        if let rodTree, recordingTape == nil {
            rodTree.encodeDynamics(encoder: enc, solver: self, bindParams: bindPositionParameters)
            try splitStage("Steel contacts")
            bindPositionParameters()
            encodeContactStage(
                into: enc, stream: contactStream, bodyA: pairBodyA, bodyB: pairBodyB, pairWorld: pairWorld,
                parameters: p, detectionInterval: contactInterval, reusesContacts: reusesContacts,
                dispatchPairs: dispatchPairs)
            encodeSleepUpdate()
            try splitStage("Steel rod ABA solve")
            rodTree.encodePrepareAndSolve(
                encoder: enc, solver: self,
                pairBodyA: pairBodyA, pairBodyB: pairBodyB, worldPairStart: worldPairStart,
                bindParams: bindPositionParameters)
            try splitStage("Steel integrate")
            rodTree.encodeIntegrate(encoder: enc, solver: self, bindParams: bindPositionParameters)
            if debugGroups { enc.popDebugGroup() }
            return enc
        }

        // K1 dynamics (fused per-articulation pipeline — or injected specialized dynamics encoder)
        lastStepUsedSpecializedDynamics = false
        lastStepUsedSpecializedResponse = false
        lastStepUsedSpecializedGsSolve = false
        let canUseSpecializedDynamics =
            recordingTape == nil
            && bParentWrenchBodies == nil
            && bCableJoints == nil
            && !model.hasCableJoints
            && !model.hasDahlHysteresis
            && model.kinematicRotations.isEmpty
            && bClosureMotion == nil
            && options.massMatrixInterval <= 1
            && !hasJointFrictionLoad
            && !hasPrescribedMotion
            && !readsBodyWrenches
            && !options.sleepEnabled
            && !hadSleepEnabled
            && !isHeterogeneousWorlds
            && articulationActive.allSatisfy({ $0 })
            && bodyActive.allSatisfy({ $0 })
        var specializedDynamicsHandled = false
        if canUseSpecializedDynamics,
           let dynEncoder = specializationHooks?.activeDynamicsEncoder(
               modelRevision: modelRevision, options: options)
        {
            if !factorBufferZeroedForCompiled && (refreshMass || partialRefresh) {
                var factorFloats = UInt32(bL.length / MemoryLayout<Float>.stride)
                if factorFloats > 0 {
                    enc.setBuffer(bL, offset: 0, index: 0)
                    enc.setBytes(&factorFloats, length: MemoryLayout<UInt32>.stride, index: 1)
                    dispatch(enc, fillZero, threads: Int(factorFloats))
                }
            }
            let ctx = SteelMetalDynamicsContext(
                device: device,
                worldCount: model.worldCount,
                articulationCount: model.articulationCount,
                bodyCount: model.bodyCount,
                coordCount: model.coordCount,
                dofCount: model.dofCount,
                dt: dt,
                gravity: gravityState.uniform,
                hasWorldGravity: gravityState.modeWord != 0,
                refreshMass: refreshMass || partialRefresh,
                partialMassRefresh: partialRefresh,
                posesPublished: posesPublished,
                predictsContacts: predictsContactsForDynamics,
                stepCounter: stepCounter,
                modelRevision: modelRevision,
                options: options,
                q: bQ,
                qd: bQd,
                controls: bControls,
                worldGravity: M("worldGravity"),
                bodyRadius: M("bodyRadius"),
                bodyQ: bBodyQ,
                bodyComWorld: bBodyComWorld,
                artOrigin: bArtOrigin,
                jointS: bJointS,
                qdWork: bQdWork,
                vHat: bVHat,
                L: bL,
                bodySpeed: bBodySpeed,
                observationTime: bObservationTime)
            specializedDynamicsHandled = try dynEncoder.encodeDynamics(into: enc, context: ctx)
            lastStepUsedSpecializedDynamics = specializedDynamicsHandled
            if specializedDynamicsHandled && (refreshMass || partialRefresh) {
                factorBufferZeroedForCompiled = true
            }
        }
        if !specializedDynamicsHandled {
        factorBufferZeroedForCompiled = false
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
        enc.setBuffer(bQdWork, offset: 0, index: 17)
        enc.setBuffer(bVHat, offset: 0, index: 18)
        enc.setBuffer(bL, offset: 0, index: 19)
        enc.setBuffer(M("bodyRadius"), offset: 0, index: 21)
        enc.setBuffer(bBodySpeed, offset: 0, index: 22)
        enc.setBuffer(bClosureMotion, offset: 0, index: 20)
        var order = M("articulationOrder")
        if let bObservationTime {
            enc.setBuffer(bObservationTime, offset: 0, index: 25)
        }
        enc.setBuffer(M("artWorld"), offset: 0, index: 26)
        enc.setBuffer(M("worldGravity"), offset: 0, index: 27)
        if let scratch = bModel["largeDynamicsScratch"] { enc.setBuffer(scratch, offset: 0, index: 28) }
        if let bParentWrenchBodies { enc.setBuffer(bParentWrenchBodies, offset: 0, index: 29) }
        if let bCableJoints { enc.setBuffer(bCableJoints, offset: 0, index: 23) }
        if let bCableState { enc.setBuffer(bCableState, offset: 0, index: 30) }
        let dynamicsCount = model.articulationCount
        var reused = 0
        var groupedOrder = runGroupFactor ? bModel["groupedMassFactorArticulations"] : nil
        var groupedCount = massFactor?.count ?? 0
        var partialSparseSlices: [(orderOffset: Int, count: Int)]? = nil
        if partialRefresh {
            // Keep each dispatch uniform. The ordinary cadence uses the original order and kernels.
            let ids = UnsafeBufferPointer(start: order.contents().assumingMemoryBound(to: UInt32.self), count: dynamicsCount)
            func needsFactor(_ art: UInt32) -> Bool { pendingMassWorlds.contains(Int(model.articulationWorld[Int(art & 0x7fff_ffff)])) }
            let clean = ids.filter { !needsFactor($0) }
            reused = clean.count
            order = try massRefreshOrder(clean + ids.filter(needsFactor))
            if let original = groupedOrder, groupedCount > 0 {
                let raw = UnsafeBufferPointer(start: original.contents().assumingMemoryBound(to: UInt32.self),
                                              count: groupedCount)
                if let groups = massFactor?.sparseGroups, groups.count > 1 {
                    var filteredAll: [UInt32] = []
                    filteredAll.reserveCapacity(groupedCount)
                    var slices: [(orderOffset: Int, count: Int)] = []
                    slices.reserveCapacity(groups.count)
                    for g in groups {
                        let start = filteredAll.count
                        let end = min(g.orderOffset + g.articulations.count, raw.count)
                        for idx in g.orderOffset..<end where needsFactor(raw[idx]) {
                            filteredAll.append(raw[idx])
                        }
                        slices.append((start, filteredAll.count - start))
                    }
                    groupedCount = filteredAll.count
                    partialSparseSlices = slices
                    if !filteredAll.isEmpty { groupedOrder = try massRefreshOrder(filteredAll) }
                } else {
                    let grouped = raw.filter(needsFactor)
                    groupedCount = grouped.count
                    if !grouped.isEmpty { groupedOrder = try massRefreshOrder(grouped) }
                }
            }
            var reuse = p
            reuse.refreshMass = 0
            enc.setBytes(&reuse, length: MemoryLayout<Params>.stride, index: 0)
            enc.setBuffer(order, offset: 0, index: 24)
            dispatch(enc, dynamics, threads: reused, threadgroup: dynamicsSingleThreadgroup ? 1 : 0)
            bindPositionParameters()
        }
        if reused < dynamicsCount {
            enc.setBuffer(order, offset: reused * MemoryLayout<UInt32>.stride, index: 24)
            if let dynamicsTG, !partialRefresh, p.refreshMass == 2 {
                enc.setBuffer(M("publishJointDepth"), offset: 0, index: 20)
                enc.setBuffer(M("dynamicsChildCSR"), offset: 0, index: 23)
                enc.setComputePipelineState(dynamicsTG)
                enc.dispatchThreadgroups(
                    MTLSize(width: dynamicsCount, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            } else {
                dispatch(enc, dynamics, threads: dynamicsCount - reused, threadgroup: dynamicsSingleThreadgroup ? 1 : 0)
            }
        }
        if runGroupFactor, groupedCount > 0, let massFactor {
            enc.setBuffer(groupedOrder, offset: 0, index: 24)
            enc.setComputePipelineState(massFactor.pipeline)
            if massFactor.sparseWarps > 0 {
                enc.setBuffer(M("sparseMassPlan"), offset: 0, index: 29)
                if massFactor.sparseGroups.count > 1 {
                    for (gi, g) in massFactor.sparseGroups.enumerated() {
                        let slice = partialSparseSlices?[gi] ?? (g.orderOffset, g.articulations.count)
                        guard slice.count > 0 else { continue }
                        var dispatchParams = SparseMassDispatchParams(
                            groupCount: UInt32(slice.count),
                            planOffset: UInt32(g.planOffset),
                            dofCount: UInt32(g.dofCount),
                            nonzeroCount: UInt32(g.nonzeroCount),
                            levelCount: UInt32(g.levelCount),
                            orderOffset: UInt32(slice.orderOffset))
                        enc.setBytes(&dispatchParams, length: MemoryLayout<SparseMassDispatchParams>.stride, index: 30)
                        let warps = max(1, min(massFactor.sparseWarps, slice.count))
                        let groups = (slice.count + warps - 1) / warps
                        enc.dispatchThreadgroups(
                            MTLSize(width: groups, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: warps * 32, height: 1, depth: 1))
                    }
                } else {
                    var groupCount = UInt32(groupedCount)
                    enc.setBytes(&groupCount, length: MemoryLayout<UInt32>.stride, index: 30)
                    let groups = (groupedCount + massFactor.sparseWarps - 1) / massFactor.sparseWarps
                    enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: massFactor.sparseWarps * 32, height: 1, depth: 1))
                }
            } else {
                enc.dispatchThreadgroups(MTLSize(width: groupedCount, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
        }
        } // end if !specializedDynamicsHandled
        try recordingTape?.capture(dt: dt)
        try splitStage("Steel contacts")

        bindPositionParameters()
        encodeContactStage(
            into: enc, stream: contactStream, bodyA: pairBodyA, bodyB: pairBodyB, pairWorld: pairWorld,
            parameters: p, detectionInterval: contactInterval, reusesContacts: reusesContacts,
            dispatchPairs: dispatchPairs)
        encodeSleepUpdate()
        if let compound, let leaves = externalPatchLeafSupport {
            bindPositionParameters()
            var stride = UInt32(externalPatchLeafStride)
            for (i, b) in [bStaged, worldPairStart, pairBodyA, pairBodyB, bExternalSourcePair,
                           contactStream!.manifolds.records.points, leaves].enumerated() { enc.setBuffer(b, offset: 0, index: i + 1) }
            enc.setBytes(&stride, length: 4, index: 8)
            for (i, b) in [pairIdentity, bFrictionPatches, M("bodyAngularFriction"), M("staticAngularFriction"),
                           compound.indices, bInvalidExternalContact].enumerated() { enc.setBuffer(b, offset: 0, index: i + 9) }
            dispatch(enc, compound.order, threads: model.worldCount)
            for (i, b) in [bStaged, compound.indices, pairWorld, worldPairStart, pairBodyA, pairBodyB,
                           pairIdentity, leaves].enumerated() { enc.setBuffer(b, offset: 0, index: i + 1) }
            enc.setBytes(&stride, length: 4, index: 9)
            for (i, b) in [bBodyQ, bFrictionPatches, compound.history].enumerated() { enc.setBuffer(b, offset: 0, index: i + 10) }
            if let anchorInputs, let constraintPullbackLibrary {
                enc.setBuffer(anchorInputs, offset: 0, index: 13)
                dispatchPairs(try SteelShaderResources.backwardPipeline("steel_compound_build", in: constraintPullbackLibrary))
            } else {
                dispatchPairs(compound.build)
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
        enc.setBuffer(bModel["mimics"], offset: 0, index: 17)
        enc.setBuffer(bRowRest, offset: 0, index: 24)
        enc.setBuffer(bRowTargetVel, offset: 0, index: 25)
        enc.setBuffer(bRowType, offset: 0, index: 26)
        enc.setBuffer(bRowParent, offset: 0, index: 27)
        enc.setBuffer(bRowCount, offset: 0, index: 28)
        enc.setBuffer(M("artDofStart"), offset: 0, index: 29)
        enc.setBuffer(M("artDofCount"), offset: 0, index: 30)
        dispatch(enc, buildRows, threads: model.worldCount)
        if let fillClosureRows {
            // buildRows assigned stable offsets, including any skipped closures.
            dispatch(enc, fillClosureRows, threads: model.closureBodyA.count)
        }

        // K3b/c/d — contact rows: parallel demand count, serial per-world
        // scan (+ velocity-limit tail, preserving CPU row order), parallel
        // per-pair fill at the scanned offsets. Row order matches the
        // serial build exactly: pairs in order, slots in order.
        bindPositionParameters()
        enc.setBuffer(bStaged, offset: 0, index: 1)
        enc.setBuffer(bPairRowCount, offset: 0, index: 2)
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
        let frictionBodyRadius = p.useFrictionPatches != 0
            ? ((useExternalContacts ? externalPatchBodyRadius : nil) ?? bModel["frictionBodyRadius"] ?? M("bodyRadius"))
            : M("bodyRadius")
        enc.setBuffer(frictionBodyRadius, offset: 0, index: 14)
        enc.setBuffer(M("bodyAngularFriction"), offset: 0, index: 15)
        enc.setBuffer(M("staticAngularFriction"), offset: 0, index: 16)
        enc.setBuffer(bModel["bodyMotionParams"], offset: 0, index: 17)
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
        if let constraintAccounting {
            let accountingInputs = [pairBodyA, pairBodyB, M("bodyJoint"), M("bodyAngularFriction"),
                                    M("jointChild"), bStaged, constraintAccounting]
            for (i, buffer) in accountingInputs.enumerated() { enc.setBuffer(buffer, offset: 0, index: 22 + i) }
        }
        enc.setBuffer(pairIdentity, offset: 0, index: 29)
        dispatch(enc, pairScanK, threads: model.worldCount)

        // When using compacted Y rows, compute prefix sums and check compact-Y sparse capacity
        // BEFORE `frictionPatchFillK` mutates `bFrictionPatches` in place so a compact-Y abort
        // cannot stamp `history.meta.x = P.stepIndex` and lose persistent friction anchors on replay.
        func encodeRowDispatchArgs() {
            enc.setComputePipelineState(rowDispatchArgs)
            bindPositionParameters()
            enc.setBuffer(bRowCount, offset: 0, index: 1)
            enc.setBuffer(bRowDispatchArgs, offset: 0, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        if usesCompactRows {
            encodeRowDispatchArgs()
        }

        // Contact rows (steel_friction_patch_fill).
        bindPositionParameters()
        for (index, buffer) in [
            bStaged, pairBodyA, pairBodyB, bPairRowOffset, M("bodyJoint"),
            M("jointArticulation"), M("jointQdStart"), M("jointAncestor"),
            M("topo"), anchorInputs ?? M("topo"), bArtOrigin, bJointS,
            bRowBlockMeta, bRowJ, bRowPhi, bRowMu, bRowRest,
            bRowTargetVel, bRowType, bRowParent, pairWorld, pairIdentity,
            pairContactSlot, bBodyQ, bRowBodies, frictionBodyRadius,
            bFrictionPatches, M("bodyAngularFriction"),
            M("staticAngularFriction"),
        ].enumerated() {
            enc.setBuffer(buffer, offset: 0, index: index + 1)
        }
        enc.setBuffer(bModel["bodyMotionParams"], offset: 0, index: 30)
        if anchorInputs != nil, let constraintPullbackLibrary {
            dispatchPairs(try SteelShaderResources.backwardPipeline("steel_friction_patch_fill", in: constraintPullbackLibrary))
        } else {
            dispatchPairs(frictionPatchFillK)
        }
        if let compound {
            for (i, b) in [bStaged, compound.indices, pairWorld, worldPairStart, pairIdentity, bFrictionPatches,
                           bRowBlockMeta, bRowType, bRowParent, bRowMu, bRowRest].enumerated() {
                enc.setBuffer(b, offset: 0, index: i + 1)
            }
            dispatchPairs(compound.link)
        }
        if let articulatedTorsionK {
            bindPositionParameters()
            let inputs = [bStaged, pairBodyA, pairBodyB, bExternalSourcePair,
                          contactStream?.manifolds.records.points ?? bExternalRecords,
                          M("torsionRadii"), M("externalTorsionRadii")]
            for (index, buffer) in inputs.enumerated() { enc.setBuffer(buffer, offset: 0, index: index + 1) }
            var layout = SIMD2(Int32(contactStream == nil ? -1 : model.contactBodyOfShape.count), Int32(0))
            enc.setBytes(&layout, length: MemoryLayout<SIMD2<Int32>>.stride, index: 8)
            let rows = [M("bodyAngularFriction"), M("torsionWitnesses"), bRowCount, bRowType, bRowParent,
                        bRowBlockMeta, bRowJ, bRowPhi, bRowMu, bRowRest, bRowTargetVel, bRowBodies,
                        M("bodyJoint"), M("jointArticulation"), M("jointQdStart"), M("jointAncestor"),
                        M("artDofStart"), M("artDofCount"), bArtOrigin, bJointS]
            for (index, buffer) in rows.enumerated() { enc.setBuffer(buffer, offset: 0, index: index + 9) }
            if let constraintAccounting { enc.setBuffer(constraintAccounting, offset: 0, index: 29) }
            dispatch(enc, articulatedTorsionK, threads: model.worldCount)
        }
        func dispatchActiveRows(_ pipeline: MTLComputePipelineState) {
            enc.setComputePipelineState(pipeline)
            let maxTg = pipeline.maxTotalThreadsPerThreadgroup
            let (width, offset): (Int, Int) =
                maxTg >= 256 ? (256, 0) : (maxTg >= 128 ? (128, 12) : (64, 24))
            enc.dispatchThreadgroups(
                indirectBuffer: bRowDispatchArgs, indirectBufferOffset: offset,
                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        }
        try splitStage("Steel response")
        // Compute active-row indirect dispatch arguments from rowCount[0..<worldCount]
        // (already computed before frictionPatchFillK when usesCompactRows && articulatedTorsionK == nil).
        if !usesCompactRows || articulatedTorsionK != nil {
            encodeRowDispatchArgs()
        }


        // K4 response + rhs.
        bindPositionParameters()
        enc.setBuffer(bRowBlockMeta, offset: 0, index: 1)
        enc.setBuffer(M("dofArticulation"), offset: 0, index: 2)
        enc.setBuffer(M("artDofStart"), offset: 0, index: 3)
        if isHeterogeneousWorlds { enc.setBuffer(M("worldDofStart"), offset: 0, index: 5) }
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
        if closureDirect != nil {
            enc.setBuffer(bClosureRowStart, offset: 0, index: 21)
            enc.setBuffer(M("artClosureRep"), offset: 0, index: 25)
        }
        enc.setBuffer(M("artRootIsFree"), offset: 0, index: 22)
        if let scratch = bModel["largeResponseScratch"] { enc.setBuffer(scratch, offset: 0, index: 23) }
        let targetSlopes: MTLBuffer?
        if constraintSolutionTape != nil {
            guard let captureTargetSlopes else { throw SteelMetalRunError.commandBufferUnavailable }
            let count = model.worldCount * maxRows
            let stride = MemoryLayout<SIMD4<Float>>.stride * 2
            guard count <= device.maxBufferLength / stride, count <= Int(UInt32.max) / 2,
                let slopes = SteelConstraintSolutionTape.privateBuffer(self, bytes: count * stride)
            else { throw SteelConfigurationError.unsupported("constraint target tape exceeds Metal buffer capacity") }
            targetSlopes = slopes
            enc.setBuffer(slopes, offset: 0, index: 24)
            // Read the original row metadata before the response packs factor rows.
            dispatch(enc, captureTargetSlopes, threads: model.worldCount * mappedRowCapacity)
        } else {
            targetSlopes = nil
        }
        // The factor-row solver already computes Y = H^-1 J^T for its diagonal.
        // Keep that value on the endpoint tape before the kernel discards it.
        let physicalResponse: MTLBuffer?
        if factorRows && constraintSolutionTape?.recordsEndpoint == true {
            guard let library = constraintPullbackLibrary else { throw SteelMetalRunError.commandBufferUnavailable }
            guard let y = SteelConstraintSolutionTape.privateBuffer(self, bytes: bRowY.length) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "endpoint response", bytes: bRowY.length)
            }
            physicalResponse = y
            enc.setBuffer(y, offset: 0, index: 24)
            let capture = try SteelShaderResources.backwardPipeline("steel_response", in: library)
            enc.setComputePipelineState(capture)
            enc.dispatchThreadgroups(
                indirectBuffer: bRowDispatchArgs, indirectBufferOffset: 36,
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        } else {
            physicalResponse = nil
            if !usesDeviceDynamicsScratch,
               let specResp = specializationHooks?.activeResponsePipeline(
                   modelRevision: modelRevision, options: options)
            {
                enc.setComputePipelineState(specResp)
                lastStepUsedSpecializedResponse = true
            } else {
                enc.setComputePipelineState(response)
            }
            enc.dispatchThreadgroups(
                indirectBuffer: bRowDispatchArgs, indirectBufferOffset: 36,
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        func encodePrepareClosures() {
            guard !model.closureBodyA.isEmpty else { return }
            enc.setComputePipelineState(prepareClosures)
            bindPositionParameters()
            enc.setBuffer(bRowBlockMeta, offset: 0, index: 1)
            if usesCompactRows { enc.setBuffer(bRowCount, offset: 0, index: 2) }
            enc.setBuffer(bRowJ, offset: 0, index: 4)
            enc.setBuffer(bRowY, offset: 0, index: 5)
            enc.setBuffer(bRowDiag, offset: 0, index: 6)
            enc.setBuffer(bRowParent, offset: 0, index: 9)
            enc.setBuffer(bClosureRowStart, offset: 0, index: 17)
            enc.setBuffer(bClosureFactors, offset: 0, index: 18)
            if storeClosureLoads != nil {
                enc.setBuffer(bWarmStore, offset: 0, index: 19)
                enc.setBuffer(bRowLambda, offset: 0, index: 20)
            }
            enc.dispatchThreadgroups(
                MTLSize(width: model.closureBodyA.count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        if closureDirect == nil && storeClosureLoads == nil {
            encodePrepareClosures()
        }
        propagation?.encodePrepare(self, enc, bind: bindPositionParameters)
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
        var recordedRows: SteelConstraintSolutionTape.RowSystem?
        func encodeGS(_ pp: inout Params, rhs: MTLBuffer) throws {
            if let propagation {
                propagation.encodeSolve(self, enc, params: &pp, rhs: rhs)
                if let pinch = pinchBlocks, pp.velocityPass == 0, pp.iterations > 0 {
                    pinch.encodeSolve(self, enc, params: &pp, rhs: rhs)
                }
                return
            }
            let pass = try constraintSolutionTape?.append(solver: self, params: pp)
            if let pass, let targetSlopes {
                let system: SteelConstraintSolutionTape.RowSystem
                if let recordedRows {
                    system = recordedRows
                } else {
                    let motion = constraintSolutionTape?.recordsEndpoint == true
                    system = try SteelConstraintSolutionTape.RowSystem(
                        self, encoder: enc, targetSlopes: targetSlopes, physicalResponse: physicalResponse,
                        recordingEndpoint: motion)
                    if motion {
                        try constraintSolutionTape?.captureActuation(self, encoder: enc, rows: system, params: pp)
                    }
                    recordedRows = system
                }
                try pass.captureInputs(solver: self, system: system, encoder: enc)
            }
            enc.setBytes(&pp, length: MemoryLayout<Params>.stride, index: 0)
            // The pass's units, with the pass's own parameters.
            enc.setComputePipelineState(solvePlan)
            for (index, buffer) in [bRowCount, bRowType, bRowParent, bRowDiag, bRowBlockMeta,
                                    bSolveUnits, bSolveUnitCount].enumerated() {
                enc.setBuffer(buffer, offset: 0, index: index + 1)
            }
            if colorGroups > 1 {
                enc.setBuffer(M("dofArticulation"), offset: 0, index: 8)
                enc.setBuffer(bClosureRowStart, offset: 0, index: 9)
                enc.dispatchThreadgroups(
                    MTLSize(width: model.worldCount, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            } else {
                dispatch(enc, solvePlan, threads: model.worldCount)
            }
            try pass?.captureRHS(rhs, solver: self, encoder: enc)
            enc.setBytes(&pp, length: MemoryLayout<Params>.stride, index: 0)
            if let packRows {
                enc.setComputePipelineState(packRows)
                for (index, buffer) in ([bRowCount, bRowBlockMeta, bRowY, bRowDiag, rhs, bRowMu, bRowRest, bRowSolveAux,
                                         bRowType, bRowParent, bRowLambda] + packedRows).enumerated() {
                    enc.setBuffer(buffer, offset: 0, index: index + 1)
                }
                var regions: UInt32 = 2
                enc.setBytes(&regions, length: 4, index: 18)
                dispatchActiveRows(packRows)
                for (index, buffer) in packedRows.enumerated() { enc.setBuffer(buffer, offset: 0, index: Self.packedRowIndices[index]) }
            }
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
            if isHeterogeneousWorlds { enc.setBuffer(M("worldDofStart"), offset: 0, index: 13) }
            enc.setBuffer(bRowSolveAux, offset: 0, index: 14)
            enc.setBuffer(bRowRest, offset: 0, index: 15)
            enc.setBuffer(bClosureFactors, offset: 0, index: 18)
            enc.setBuffer(M("dofArticulation"), offset: 0, index: 20)
            enc.setBuffer(M("artDofStart"), offset: 0, index: 21)
            enc.setBuffer(M("artDofCount"), offset: 0, index: 22)
            enc.setBuffer(M("artLStart"), offset: 0, index: 23)
            enc.setBuffer(bL, offset: 0, index: 24)
            enc.setBuffer(bSolveUnits, offset: 0, index: 25)
            enc.setBuffer(bSolveUnitCount, offset: 0, index: 26)
            if let bMomentumHistory { enc.setBuffer(bMomentumHistory, offset: 0, index: packRows == nil ? 17 : 4) }
            dispatchSolve(gsSolve)
            if let unpackImpulses {
                enc.setComputePipelineState(unpackImpulses)
                enc.setBuffer(bRowCount, offset: 0, index: 1)
                enc.setBuffer(packedRows[5], offset: 0, index: 2)
                enc.setBuffer(bRowLambda, offset: 0, index: 3)
                dispatchActiveRows(unpackImpulses)
            }
            // The block correction consumes the PGS endpoint. Preserve both sides on tape.
            try pass?.captureEnd(self, encoder: enc)
            if let pinch = pinchBlocks, pp.velocityPass == 0, pp.iterations > 0 {
                pinch.encodeSolve(self, enc, params: &pp, rhs: rhs)
                try pass?.capturePinch(self, encoder: enc, blocks: pinch)
            }
        }
        func dispatchSolve(_ gsSolve: MTLComputePipelineState) {
            if serialWorldDofs > 0 {
                enc.setComputePipelineState(gsSolve)
                // World-minor lanes keep their velocity on chip, dof-major (steel_gs_solve).
                let laneVelocity = packRows != nil && serialWorldDofs <= 64
                var threads = min(128, gsSolve.maxTotalThreadsPerThreadgroup)
                if laneVelocity {
                    let available = device.maxThreadgroupMemoryLength - gsSolve.staticThreadgroupMemoryLength - 32
                    let budget = available / (serialWorldDofs * 4) / 32 * 32
                    precondition(budget >= 32, "factor-lane velocity exceeds threadgroup memory")
                    threads = min(threads, budget)
                }
                enc.setThreadgroupMemoryLength(laneVelocity ? threads * serialWorldDofs * 4 : 16, index: 0)
                enc.setThreadgroupMemoryLength(16, index: 1)
                enc.setThreadgroupMemoryLength(16, index: 2)
                enc.dispatchThreadgroups(
                    MTLSize(width: (model.worldCount + threads - 1) / threads, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
                return
            }
            // Compact baseline: up to four independent worlds share a
            // threadgroup, one simdgroup and one velocity slice per world.
            let worldDofs = maxWorldDofs
            guard worldDofs > 0 else { return }
            let perWorldBytes = Self.alignedFloatBytes(worldDofs)
            if colorGroups > 1 {
                enc.setComputePipelineState(gsSolve)
                enc.setThreadgroupMemoryLength(perWorldBytes, index: 0)
                enc.setThreadgroupMemoryLength(closureScratchBytes, index: 1)
                if cooperativeLambdaBytes > 0 {
                    enc.setThreadgroupMemoryLength(cooperativeLambdaBytes, index: 2)
                }
                enc.dispatchThreadgroups(
                    MTLSize(width: model.worldCount, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32 * colorGroups, height: 1, depth: 1))
                return
            }
            var activeSolve = gsSolve
            var activeLanes = worldLanes
            var activeLambdaBytes = cooperativeLambdaBytes
            var usingSpecializedGs = false
            if constraintSolutionTape == nil,
               let specGs = specializationHooks?.activeGsSolveSpecialization(
                   modelRevision: modelRevision, options: options)
            {
                activeSolve = specGs.pipeline
                activeLanes = specGs.worldLanes
                activeLambdaBytes = specGs.cooperativeLambdaBytes
                usingSpecializedGs = true
            }
            func computeSimdGroups(
                pipeline: MTLComputePipelineState,
                lanes: Int,
                lambdaBytes: Int
            ) -> (simdGroups: Int, worldsPerSimd: Int) {
                let perWorldScratch = perWorldBytes + closureScratchBytes + lambdaBytes
                let worldsPerSimd = max(1, 32 / max(lanes, 1))
                let availableTG = max(device.maxThreadgroupMemoryLength - pipeline.staticThreadgroupMemoryLength, 0)
                let maxSimdGroupsByThreads = max(pipeline.maxTotalThreadsPerThreadgroup / 32, 0)
                let maxSimdGroupsByTG = availableTG / max(perWorldScratch * worldsPerSimd, 1)
                return (min(4, min(maxSimdGroupsByThreads, maxSimdGroupsByTG)), worldsPerSimd)
            }
            var (simdGroups, worldsPerSimd) = computeSimdGroups(
                pipeline: activeSolve, lanes: activeLanes, lambdaBytes: activeLambdaBytes)
            if simdGroups == 0 && usingSpecializedGs {
                // Fall back cleanly to default `gsSolve` instead of shrinking below a full SIMD group.
                activeSolve = gsSolve
                activeLanes = worldLanes
                activeLambdaBytes = cooperativeLambdaBytes
                usingSpecializedGs = false
                (simdGroups, worldsPerSimd) = computeSimdGroups(
                    pipeline: activeSolve, lanes: activeLanes, lambdaBytes: activeLambdaBytes)
            }
            let finalSimdGroups = max(1, simdGroups)
            let worldsPerTg = finalSimdGroups * worldsPerSimd
            if usingSpecializedGs {
                lastStepUsedSpecializedGsSolve = true
            }
            enc.setComputePipelineState(activeSolve)
            enc.setThreadgroupMemoryLength(worldsPerTg * perWorldBytes, index: 0)
            enc.setThreadgroupMemoryLength(
                worldsPerTg * closureScratchBytes, index: 1)
            if activeLambdaBytes > 0 {
                enc.setThreadgroupMemoryLength(worldsPerTg * activeLambdaBytes, index: 2)
            }
            let tgs = (model.worldCount + worldsPerTg - 1) / worldsPerTg
            enc.dispatchThreadgroups(
                MTLSize(width: tgs, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: activeLanes * worldsPerTg, height: 1, depth: 1))
        }
        copyDofsInto(bVOut, from: bVHat)
        // Warm start: seed row impulses by contact identity and realize
        // them in the velocity state before the first sweep.
        // When `options.contactWarmStart` is false, `steel_warm_seed` gates
        // `warmStore` reads on `P.contactWarmStart != 0` instead of zeroing
        // the entire `bWarmStore` buffer every substep.
        enc.setComputePipelineState(warmSeed)
        bindPositionParameters()
        enc.setBuffer(bRowBlockMeta, offset: 0, index: 1)
        enc.setBuffer(bRowCount, offset: 0, index: 2)
        enc.setBuffer(bWarmStore, offset: 0, index: 3)
        enc.setBuffer(bRowLambda, offset: 0, index: 4)
        enc.setBuffer(bPositionLambda, offset: 0, index: 5)
        enc.setBuffer(bRowType, offset: 0, index: 6)
        enc.setBuffer(bRowParent, offset: 0, index: 7)
        enc.setBuffer(bRowSolveAux, offset: 0, index: 9)
        enc.setBuffer(bRowRest, offset: 0, index: 10)
        let warmTransfer =
            constraintSolutionTape?.recordsEndpoint == true
            ? try constraintSolutionTape?.recordWarmTransfer(self) : nil
        if let warmTransfer, let constraintPullbackLibrary {
            var enabled = UInt32(options.contactWarmStart ? 1 : 0)
            enc.setBuffer(warmTransfer, offset: 0, index: 14)
            enc.setBytes(&enabled, length: 4, index: 15)
            dispatchActiveRows(
                try SteelShaderResources.backwardPipeline("steel_warm_seed", in: constraintPullbackLibrary))
        } else {
            dispatchActiveRows(warmSeed)
        }
        if options.contactWarmStart, let newtonWarmSeed, let bNewtonWarmNormals {
            bindPositionParameters()
            let buffers = [bStaged, pairWorld, pairIdentity, pairContactSlot, bPairRowOffset, bPairRowCount,
                           bRowBlockMeta, bRowType, bRowMu, bRowLambda, bFrictionPatches, bNewtonWarmNormals]
            for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: i + 1) }
            let seedPipeline: MTLComputePipelineState
            if let warmTransfer, let constraintPullbackLibrary {
                enc.setBuffer(warmTransfer, offset: 0, index: 14)
                enc.setBuffer(anchorInputs ?? warmTransfer, offset: 0, index: 15)
                seedPipeline = try SteelShaderResources.backwardPipeline("steel_newton_warm_seed", in: constraintPullbackLibrary)
            } else {
                seedPipeline = newtonWarmSeed
            }
            var stage: UInt32 = compound == nil ? 0 : 1
            enc.setBytes(&stage, length: 4, index: 13)
            dispatchPairs(seedPipeline)
            if compound != nil {
                // Every leaf normal must be seeded before another leaf can sum the region load.
                stage = 2
                enc.setBytes(&stage, length: 4, index: 13)
                dispatchPairs(seedPipeline)
            }
        }
        if let closureDirect {
            closureDirect.encodeSolve(self, enc, params: &p, rhs: bRowRhs)
            if closureDirect.hasUnfactoredClosures {
                encodePrepareClosures()
            }
        } else if storeClosureLoads != nil {
            // Seed only after steel_warm_seed has initialized rowLambda.
            encodePrepareClosures()
        }
        if let pinchBlocks {
            pinchBlocks.encodeDetectAndBuild(self, enc, params: &p)
        }
        try splitStage("Steel position solve")
        try encodeGS(&p, rhs: bRowRhs)
        if let closureDirect {
            closureDirect.encodeReaction(self, enc, params: &p)
        }

        try splitStage("Steel warm persistence")

        // Persist POSITION-pass lambdas for next frame's warm start,
        // before the relax pass mutates them: relax-final impulses lack
        // the bias share and under-seed the next position solve
        // (matches the CPU solver's store point).
        if options.contactWarmStart || fractureK != nil {
            if useExternalContacts {
                enc.setComputePipelineState(warmClearActiveHistory)
                enc.setBuffer(bExternalPairIdentity, offset: 0, index: 0)
                enc.setBuffer(bWarmStore, offset: 0, index: 1)
                var activePairs = UInt32(p.pairCount)
                if let devicePairCount {
                    enc.setBuffer(devicePairCount.buffer, offset: devicePairCount.offset, index: 2)
                } else {
                    enc.setBytes(&activePairs, length: 4, index: 2)
                }
                var closureStart = UInt32(
                    warmPairCapacity * SteelWarmLayout.rowsPerPair)
                var closureRows = UInt32(model.closureBodyA.count * 6)
                enc.setBytes(&closureStart, length: 4, index: 3)
                enc.setBytes(&closureRows, length: 4, index: 4)
                enc.setBuffer(bRowCount, offset: model.worldCount * 4 * 4, index: 5)
                var warmSlotLayout = SIMD2<UInt32>(p.warmSlotStride, UInt32(model.worldCount))
                enc.setBytes(&warmSlotLayout, length: 8, index: 6)
                let clearThreads = max(
                    Int(activePairs) * SteelWarmLayout.rowsPerPair,
                    Int(closureRows))
                if let devicePairDispatch {
                    enc.dispatchThreadgroups(
                        indirectBuffer: devicePairDispatch, indirectBufferOffset: 12,
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                } else if clearThreads > 0 {
                    dispatch(
                        enc, warmClearActiveHistory,
                        threads: clearThreads)
                }
            } else {
                enc.setComputePipelineState(fillZeroUnlessGrown)
                enc.setBuffer(bWarmStore, offset: 0, index: 0)
                var warmN = UInt32(bWarmStore.length / 4)
                enc.setBytes(&warmN, length: 4, index: 1)
                enc.setBuffer(bRowCount, offset: model.worldCount * 4 * 4, index: 2)
                dispatch(enc, fillZeroUnlessGrown, threads: Int(warmN))
            }
        }
        enc.setComputePipelineState(warmStoreK)
        bindPositionParameters()
        enc.setBuffer(bRowBlockMeta, offset: 0, index: 1)
        enc.setBuffer(bRowCount, offset: 0, index: 2)
        enc.setBuffer(bRowLambda, offset: 0, index: 3)
        enc.setBuffer(bWarmStore, offset: 0, index: 4)
        enc.setBuffer(bPositionLambda, offset: 0, index: 5)
        dispatchActiveRows(warmStoreK)
        if let fractureK {
            enc.setComputePipelineState(fractureK)
            bindPositionParameters()
            enc.setBuffer(M("closures"), offset: 0, index: 1)
            enc.setBuffer(bWarmStore, offset: 0, index: 2)
            enc.setBuffer(bClosureRowStart, offset: 0, index: 3)
            dispatch(enc, fractureK, threads: model.closureBodyA.count)
        }
        // Convert only after fracture has consumed the raw position impulses.
        if let storeClosureLoads {
            enc.setComputePipelineState(storeClosureLoads)
            bindPositionParameters()
            enc.setBuffer(M("closures"), offset: 0, index: 1)
            enc.setBuffer(bWarmStore, offset: 0, index: 2)
            enc.setBuffer(bClosureRowStart, offset: 0, index: 3)
            enc.setBuffer(bRowParent, offset: 0, index: 4)
            enc.setBuffer(bClosureFactors, offset: 0, index: 5)
            dispatch(enc, storeClosureLoads, threads: model.closureBodyA.count)
        }
        try splitStage("Steel velocity solve")

        func encodeIntegrate(
            positionVelocity: MTLBuffer,
            finalVelocity: MTLBuffer
        ) {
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
            if hasCables {
                enc.setBuffer(M("jointXp"), offset: 0, index: 20)
                enc.setBuffer(bBodyQ, offset: 0, index: 21)
                enc.setBuffer(bBodyComWorld, offset: 0, index: 22)
                enc.setBuffer(bArtOrigin, offset: 0, index: 23)
                enc.setBuffer(bJointS, offset: 0, index: 24)
                enc.setBuffer(M("jointAncestor"), offset: 0, index: 25)
                if let bCableJoints { enc.setBuffer(bCableJoints, offset: 0, index: 26) }
                if let bCableState { enc.setBuffer(bCableState, offset: 0, index: 27) }
            }
            enc.setBuffer(bBodyActive, offset: 0, index: 28)
            enc.setBuffer(bArtAsleep, offset: 0, index: 30)
            dispatch(enc, integrate, threads: model.articulationCount)
        }

        // Persistent patch finish on the final velocity.
        func encodeFrictionPatchFinish() {
            guard p.useFrictionPatches != 0 else { return }
            bindPositionParameters()
            for (index, buffer) in [
                bFrictionPatches, pairIdentity, bRowBlockMeta, bRowJ, bRowMu,
                bRowTargetVel, bRowLambda, bVOut, bRowParent,
            ].enumerated() {
                enc.setBuffer(buffer, offset: 0, index: index + 1)
            }
            dispatchPairs(frictionPatchFinishK)
            if let compound {
                for (i, b) in [bStaged, compound.indices, pairIdentity, bFrictionPatches, compound.history].enumerated() {
                    enc.setBuffer(b, offset: 0, index: i + 1)
                }
                dispatch(enc, compound.save, threads: model.worldCount)
            }
        }

        let needsVelocitySolve = options.velocityIterations > 0 || needsImpactPass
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
            if let targetSlopes { enc.setBuffer(targetSlopes, offset: 0, index: 24) }
            dispatchActiveRows(targetSlopes == nil ? velocityRhs : linearizedVelocityRhs!)

            if let closureDirect {
                closureDirect.encodeSolve(self, enc, params: &pVel, rhs: bRowRhsU, skipSweep: true)
            }
            // GS velocity pass continues on the position lambdas + vOut.
            try encodeGS(&pVel, rhs: bRowRhsU)
            if let closureDirect {
                closureDirect.encodeReaction(self, enc, params: &pVel)
            }
            if options.contactWarmStart, let newtonWarmStore {
                bindPositionParameters()
                let buffers = [bRowBlockMeta, bRowCount, bRowType, bRowLambda, bWarmStore]
                for (i, buffer) in buffers.enumerated() { enc.setBuffer(buffer, offset: 0, index: i + 1) }
                dispatchActiveRows(newtonWarmStore)
            }
            if let constraintSolutionTape, constraintSolutionTape.recordsEndpoint {
                try constraintSolutionTape.captureIntegration(self, encoder: enc, velocity: bVSnap)
            }
            try splitStage("Steel integration")
            encodeFrictionPatchFinish()

            // Positions from vSnap; final qd from vOut (with root damping).
            encodeIntegrate(
                positionVelocity: bVSnap,
                finalVelocity: bVOut)
        } else {
            if let constraintSolutionTape, constraintSolutionTape.recordsEndpoint {
                try constraintSolutionTape.captureIntegration(self, encoder: enc, velocity: bVOut)
            }
            try splitStage("Steel integration")
            encodeFrictionPatchFinish()
            encodeIntegrate(
                positionVelocity: bVOut,
                finalVelocity: bVOut)
        }
        // Only the run's last substep publishes, unless sleeping can freeze an articulation on an
        // earlier one: a sleeping articulation keeps the wrenches of its last awake substep.
        if publishesParentWrenches || options.sleepEnabled, let parentWrenches, let bParentWrenchBodies,
            let bBodyParentForce
        {
            // Newton's post-solve parent wrenches, while joint S, qdWork and the poses still
            // describe the start of this substep.
            bindPositionParameters()
            let buffers = [
                M("artJointStart"), M("jointParent"), M("jointChild"), M("jointQdStart"), bJointS, bQdWork, bVOut,
                M("bodyInertia"), bArtOrigin, M("artWorld"), M("jointArticulation"), bRowCount, bRowType, bRowLambda,
                bRowBlockMeta, bArtAsleep, bParentWrenchBodies, bBodyParentForce, bBodyActive,
            ]
            for (index, buffer) in buffers.enumerated() { enc.setBuffer(buffer, offset: 0, index: index + 1) }
            dispatch(enc, parentWrenches, threads: model.articulationCount)
        }
        recordingTape?.finishStep(enc)
        if debugGroups { enc.popDebugGroup() }
        return enc
    }
}

/// Topology-derived fill-free sparsity plan for 24-64 DOF trees (both homogeneous
/// single-topology batches and heterogeneous multi-topology CSR buckets).
/// Packed as a single read-only `Int32` buffer consumed by `steel_sparse_mass_factor`,
/// one 32-lane SIMD group per articulation.
struct SparseMassPlan {
    struct Group {
        let dofCount: Int
        let nonzeroCount: Int
        let levelCount: Int
        let planOffset: Int
        let orderOffset: Int
        let articulations: [UInt32]
        var isDenseChain: Bool { levelCount == dofCount }
    }

    private struct TopoKey: Hashable {
        let n: Int
        let jCount: Int
        let localParents: [Int]
        let localDofCounts: [Int]
    }

    let dofCount: Int
    let nonzeroCount: Int
    let levelCount: Int
    let warpsPerGroup: Int
    let groups: [Group]
    let orderedArticulations: [UInt32]
    let data: [Int32]

    var isMultiTopology: Bool { groups.count > 1 }
    // A fully populated triangle has only one pivot per dependency level.
    var isDenseChain: Bool { groups.allSatisfy(\.isDenseChain) }

    static func build(
        model: SteelModel, articulations: [UInt32], maxThreadgroupBytes: Int
    ) -> SparseMassPlan? {
        guard !articulations.isEmpty else { return nil }

        // Partition eligible articulations by canonical tree topology in deterministic order.
        var keyToGroupIndex: [TopoKey: Int] = [:]
        var topoKeys: [TopoKey] = []
        var groupedIds: [[UInt32]] = []
        for raw in articulations {
            let a = Int(raw)
            let n = Int(model.articulationDofCount[a])
            guard (1...64).contains(n) else { return nil }
            let js = Int(model.articulationJointStart[a])
            let je = Int(model.articulationJointStart[a + 1])
            let jCount = je - js
            guard jCount > 0 else { return nil }
            var localParents = [Int](repeating: -1, count: jCount)
            var localDofCounts = [Int](repeating: 0, count: jCount)
            for lj in 0..<jCount {
                let j = js + lj
                let anc = Int(model.jointAncestor[j])
                let lp = anc >= 0 ? anc - js : -1
                if lp >= lj || lp < -1 { return nil }
                localParents[lj] = lp
                localDofCounts[lj] = Int(model.jointQdStart[j + 1] - model.jointQdStart[j])
            }
            let key = TopoKey(n: n, jCount: jCount, localParents: localParents, localDofCounts: localDofCounts)
            if let existing = keyToGroupIndex[key] {
                groupedIds[existing].append(raw)
            } else {
                keyToGroupIndex[key] = topoKeys.count
                topoKeys.append(key)
                groupedIds.append([raw])
            }
        }

        var groups: [Group] = []
        groups.reserveCapacity(topoKeys.count)
        var orderedArticulations: [UInt32] = []
        orderedArticulations.reserveCapacity(articulations.count)
        var data: [Int32] = []
        var maxN = 0
        var maxNnz = 0
        var maxLevels = 0
        var maxGroupCount = 0

        for (gi, key) in topoKeys.enumerated() {
            let n = key.n
            let jCount = key.jCount
            let localParents = key.localParents
            let localDofCounts = key.localDofCounts

            var dofJoint = [Int32](repeating: 0, count: n)
            var jointDofStart = [Int](repeating: 0, count: jCount + 1)
            var cursor = 0
            for lj in 0..<jCount {
                jointDofStart[lj] = cursor
                for _ in 0..<localDofCounts[lj] {
                    dofJoint[cursor] = Int32(lj)
                    cursor += 1
                }
            }
            jointDofStart[jCount] = cursor
            guard cursor == n else { return nil }

            // CSR lower-triangle ancestor pattern in original parent-first DOF order.
            var rowStart = [Int32](repeating: 0, count: n + 1)
            var entryRow: [Int32] = []
            var entryCol: [Int32] = []
            var lookup = [Int32](repeating: -1, count: n * n)
            for r in 0..<n {
                var cols: [Int] = []
                var j = Int(dofJoint[r])
                while j >= 0 {
                    let ds = jointDofStart[j], de = jointDofStart[j + 1]
                    for c in ds..<min(de, r + 1) { cols.append(c) }
                    j = localParents[j]
                }
                cols.sort()
                guard cols.last == r else { return nil }
                for c in cols {
                    lookup[r * n + c] = Int32(entryCol.count)
                    entryRow.append(Int32(r))
                    entryCol.append(Int32(c))
                }
                rowStart[r + 1] = Int32(entryCol.count)
            }
            let nnz = entryCol.count

            // CSC column entries: diagonal first, then descendants in descending row
            // order so left-looking reverse Cholesky matches right-looking order.
            var colStart = [Int32](repeating: 0, count: n + 1)
            var colEntries: [Int32] = []
            colEntries.reserveCapacity(nnz)
            for k in 0..<n {
                colStart[k] = Int32(colEntries.count)
                colEntries.append(rowStart[k + 1] - 1)
                for d in stride(from: n - 1, through: k + 1, by: -1) {
                    let e = lookup[d * n + k]
                    if e >= 0 { colEntries.append(e) }
                }
                colStart[k + 1] = Int32(colEntries.count)
            }

            // Bottom-up dependency levels: level 0 = leaves, levelCount-1 = root.
            var level = [Int](repeating: 0, count: n)
            for k in stride(from: n - 1, through: 0, by: -1) {
                var maxChild = -1
                let cs = Int(colStart[k]), ce = Int(colStart[k + 1])
                for q in (cs + 1)..<ce {
                    let d = Int(entryRow[Int(colEntries[q])])
                    if level[d] > maxChild { maxChild = level[d] }
                }
                level[k] = maxChild + 1
            }
            let levelCount = (level.max() ?? 0) + 1
            var levelColStart = [Int32](repeating: 0, count: levelCount + 1)
            var levelCols: [Int32] = []
            levelCols.reserveCapacity(n)
            var levelEntryStart = [Int32](repeating: 0, count: levelCount + 1)
            var levelEntries: [Int32] = []
            levelEntries.reserveCapacity(nnz - n)
            for lv in 0..<levelCount {
                levelColStart[lv] = Int32(levelCols.count)
                for k in 0..<n where level[k] == lv { levelCols.append(Int32(k)) }
                levelColStart[lv + 1] = Int32(levelCols.count)

                levelEntryStart[lv] = Int32(levelEntries.count)
                for e in 0..<nnz where entryRow[e] != entryCol[e] && level[Int(entryRow[e])] == lv {
                    levelEntries.append(Int32(e))
                }
                levelEntryStart[lv + 1] = Int32(levelEntries.count)
            }

            let planOffset = data.count
            let orderOffset = orderedArticulations.count
            let ids = groupedIds[gi]
            orderedArticulations.append(contentsOf: ids)
            data.reserveCapacity(
                data.count + n + (n + 1) + nnz + nnz + (n + 1) + nnz
                    + (levelCount + 1) + n + (levelCount + 1) + (nnz - n))
            data += dofJoint
            data += rowStart
            data += entryRow
            data += entryCol
            data += colStart
            data += colEntries
            data += levelColStart
            data += levelCols
            data += levelEntryStart
            data += levelEntries

            groups.append(Group(
                dofCount: n, nonzeroCount: nnz, levelCount: levelCount,
                planOffset: planOffset, orderOffset: orderOffset, articulations: ids))
            maxN = max(maxN, n)
            maxNnz = max(maxNnz, nnz)
            maxLevels = max(maxLevels, levelCount)
            maxGroupCount = max(maxGroupCount, ids.count)
        }

        // Threadgroup budget per SIMD group: factor[maxNnz], forces[6*maxN], motions[6*maxN], scale[maxN], rhs[maxN].
        let bytesPerWarp = (maxNnz + maxN * 14) * MemoryLayout<Float>.stride
        let maxWarps = min(4, maxThreadgroupBytes / bytesPerWarp)
        guard maxWarps >= 1 else { return nil }
        let warpsPerGroup = min(maxWarps, max(maxGroupCount, 1))

        return SparseMassPlan(
            dofCount: maxN, nonzeroCount: maxNnz, levelCount: maxLevels,
            warpsPerGroup: warpsPerGroup, groups: groups,
            orderedArticulations: orderedArticulations, data: data)
    }
}

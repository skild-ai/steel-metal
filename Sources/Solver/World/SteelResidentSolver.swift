// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import Scene
import Collision

/// When the resident loop runs collision detection (external producer only).
public enum SteelContactCadence: Equatable, Sendable {
    /// Before every substep, anticipated one substep ahead (the historical cadence).
    case everySubstep
    /// Once at the start of each run and then every `maxSubsteps` substeps, anticipated over
    /// that interval; the substeps in between reuse the contact set (Box2D-style substepping:
    /// body-local witnesses re-evaluated at the current poses, fixed world normal).
    case perRun(maxSubsteps: Int = SteelContactCadence.defaultMaxSubsteps)

    /// Longest reuse of one contact set in `.perRun`.
    public static let defaultMaxSubsteps = 4

    /// Substeps between detections for a run of `steps`.
    func interval(steps: Int) -> Int {
        switch self {
        case .everySubstep: return 1
        case .perRun(let maxSubsteps): return max(1, min(steps, maxSubsteps))
        }
    }
}

/// The resident solver's own state memory. Every buffer is a shared-storage
/// MTLBuffer owned by the solver; buffers and their CPU addresses never change
/// for the solver's lifetime. Layout is world-major and contiguous.
///
/// | Buffer | Layout (float32) | Written by |
/// | --- | --- | --- |
/// | `coordinates` | `[worlds, coordinatesPerWorld]` (q) | the solver |
/// | `velocities` | `[worlds, dofsPerWorld]` (qd) | the solver |
/// | `controls` | three blocks of `[worlds, dofsPerWorld]`: drive position target, drive velocity target, joint force | the caller |
/// | `bodyTransforms` | `[worlds, bodiesPerWorld, 8]`: position xyz, 0, rotation xyzw (body frame in world) | the solver |
/// | `bodyPositions`, `bodyRotations` | `[worlds, bodiesPerWorld, 4]`: position xyz, 0; rotation xyzw (renderer layout) | the solver |
/// | `linkRotations` | `[worlds, bodiesPerWorld, 4]`: rotation xyzw of each body's authored link frame (see `setLinkFrames`) | the solver |
/// | `resetCoordinates`, `resetVelocities` | as q and qd: the per-world reset templates | the solver |
///
/// Ownership rules:
/// - Between calls (no run in progress) the host may read every buffer, and
///   may write `controls` directly. Runs read `controls` on the GPU and never
///   write them. Change q, qd and the templates only through
///   `writeState`/`reset`/`branch`/`restore`/`upload`: they validate, clear
///   the solver history of the written worlds and refresh the body poses.
/// - Inside run callbacks, GPU work encoded into the run's command may read
///   the state and write `controls` (and a reset mask); the host must not
///   touch the memory until the call returns.
/// - After every call that returns (and after init), `bodyTransforms`,
///   `bodyPositions`, `bodyRotations` and `linkRotations` are the forward
///   kinematics of `coordinates`. When a run throws, q and qd hold
///   what the GPU produced (the failed state of a failed run).
public struct SteelResidentState {
    public let coordinates, velocities, controls, bodyTransforms: MTLBuffer
    public let bodyPositions, bodyRotations, linkRotations: MTLBuffer
    public let resetCoordinates, resetVelocities: MTLBuffer
    public let coordinatesPerWorld, dofsPerWorld, bodiesPerWorld, worldCount: Int
}

/// Owns an exclusive Steel state/history domain on the GPU: one submission per
/// run, fresh collision every substep. Like the underlying solvers, this object
/// requires serialized caller access.
///
/// Contacts come from one of two sources, fixed at construction:
/// - **Built-in** (the initializers without a producer): the solver's
///   analytic narrow phase over the model's primitives (the ground plane,
///   static shapes, and per-body spheres, boxes and capsules), the generator
///   `SteelMetalSolver.run(steps:dt:)` uses.
/// - **External producer** (`producer:bodyTargets:worldOrigins:`): a
///   `RigidContactMetalProducer` (a collision pipeline) receives body motion
///   before every substep and emits contacts on the GPU, which are prepared
///   into device-owned, world-local pair identities. The producer must be
///   stateless across queries (`RigidContactGPUProducer` is); the contact
///   identity history lives in this solver and is carried by branching and
///   snapshots. Its look-ahead is set to the run's substep, and a world
///   whose contacts are incomplete in a substep (over
///   `SteelCapacity.maxContactPairsPerWorld`, or flagged by a producer that
///   supports per-world failures) has its pairs dropped for that substep and
///   fails alone, under `failurePolicy`.
///
/// Per-world operations (`reset`, `resetHistory`, `writeState`, `branch`,
/// `snapshot`/`restore`) each run as one GPU command, leave the other worlds
/// bitwise untouched and never advance physics.
public final class SteelResidentSolver {
    public var model: SteelModel { solver.model }
    /// Monotonically incremented whenever live model edits mutate inertia, frames, DOFs, or materials.
    public var modelRevision: Int { solver.modelRevision }
    public internal(set) var options: SteelOptions
    /// Currently installed Metal pipeline specialization hooks, if any.
    public private(set) var specializationHooks: SteelMetalSpecializationHooks?
    /// True when the most recent `run(...)` executed an injected `SteelMetalFullStepEncoder`.
    public private(set) var lastRunUsedSpecializedFullStep = false
    /// True when the most recent substep executed an injected `SteelMetalDynamicsEncoder`.
    public var lastStepUsedSpecializedDynamics: Bool { solver.lastStepUsedSpecializedDynamics }
    /// True when the most recent substep executed an injected specialized `steel_response` pipeline.
    public var lastStepUsedSpecializedResponse: Bool { solver.lastStepUsedSpecializedResponse }
    /// True when the most recent substep executed an injected specialized `steel_gs_solve` pipeline.
    public var lastStepUsedSpecializedGsSolve: Bool { solver.lastStepUsedSpecializedGsSolve }
    /// True when an external GPU contact producer is attached.
    public var hasExternalContactProducer: Bool { producer != nil }
    /// Package-internal read-only access for `SolverTools` without coupling `Solver` to it.
    package var underlyingMetalSolver: SteelMetalSolver { solver }
    package var hasProducer: Bool { producer != nil }
    /// Observables enabled on the underlying solver.
    public var observables: SteelObservables { solver.observables }

    /// Install or clear Metal pipeline specialization hooks between completed runs.
    public func setSpecializationHooks(_ hooks: SteelMetalSpecializationHooks?) throws {
        try checkUsable("specialization hooks update")
        specializationHooks = hooks
        solver.specializationHooks = hooks
        solver.invalidateMassMatrix()
    }

    public func setIterations(_ count: Int) throws {
        try setRuntimeIterations(count)
    }

    public let device: MTLDevice
    public let failurePolicy: SteelResidentFailurePolicy
    /// GPU seconds of the last submitted command.
    public private(set) var lastGPUTime: Double = 0
    let solver: SteelMetalSolver
    private let producer: RigidContactMetalProducer?
    let preparation: SteelDeviceContactPreparation?
    /// Per-world contact failure isolation (producer only).
    let contactGuard: SteelResidentContactGuard?
    var stickyLegacyCapacity: [UInt32] = []
    /// Publishes motion to the producer (or, built-in, the body poses).
    private let publication: SteelDeviceMotionPublication
    private let bodyPositions, bodyRotations: MTLBuffer
    /// `bodyRotations` in the authored link frames, and the per-body turn from the compiled
    /// frame to the link frame (nil while every body is compiled in its link frame).
    private let linkRotations: MTLBuffer
    private var linkFrames: MTLBuffer?
    private let ops: SteelResidentWorldOps
    private let resetQ, resetQd: MTLBuffer
    private let quaternionStarts: MTLBuffer
    private var running = false
    /// A command-level failure (Metal error, rejected producer contacts):
    /// the whole domain is unusable until `upload`.
    private var failure: Error?
    private var failed: [Bool]
    /// Failures of the last run, in world order (with `autoReset`, the worlds that were reset).
    public private(set) var lastRunFailures: [SteelResidentWorldFailure] = []
    /// With a producer: the peak number of contact pairs each world needed in
    /// one substep of the last run (compare `SteelCapacity.maxContactPairsPerWorld`).
    /// Empty with built-in contacts.
    public private(set) var lastRunContactPairDemand: [Int] = []
    /// How the row solve lays worlds out on the GPU.
    public var worldLayout: String { solver.worldLayout }
    /// Currently mapped row capacity per world in sparse row buffers.
    public var mappedRowCapacity: Int { solver.mappedRowCapacity }
    /// Virtual row capacity ceiling per world.
    public var maxRowsPerWorld: Int { solver.maxRows }
    /// Physically committed bytes across sparse row buffers.
    public var sparseRowResidentBytes: Int { solver.sparseRowResidentBytes }
    /// Virtual address space reserved across sparse row buffers.
    public var sparseRowVirtualBytes: Int { solver.sparseRowVirtualBytes }
    /// Non-blocking runs (`waitUntilCompleted: false`) submitted and not yet
    /// waited for, oldest first.
    private var inFlight: [MTLCommandBuffer] = []
    private struct PendingSparseRun {
        let steps: Int
        let dt: Float
        let resetMask: MTLBuffer?
        let afterStepInterval: Int
        let oldCounter: Int
        let oldTime: Double
        let oldFactorTimeStep: Float?
        let oldPendingMassWorlds: Set<Int>
        let oldRecordedIndex: Int
    }
    /// Latest non-blocking run that had sparse headroom and must be checked for
    /// sparse growth (and replayed if aborted) before another run or host read.
    private var pendingSparseRun: PendingSparseRun?
    /// Non-blocking runs whose diagnostics have not been read: they share one
    /// diagnostics buffer, cleared by the first of them.
    private var unsyncedRuns = false
    /// True when at least one unsynchronized or just-completed run executed a
    /// `SteelMetalFullStepEncoder` (which does not populate `bRunDiagnostics` non-finite flags).
    private var pendingFullStepFinitenessCheck = false
    /// Most non-blocking runs queued on the GPU at once; a further submission
    /// first waits for the oldest. At least 1.
    public var maxCommandsInFlight = 2
    /// True while non-blocking runs are submitted but not synchronized.
    public var hasPendingWork: Bool { unsyncedRuns }
    /// True when every submitted non-blocking run has finished on the GPU, so
    /// `synchronize()` returns without waiting. A frame loop polls this instead
    /// of blocking its thread.
    public var pendingWorkCompleted: Bool {
        inFlight.allSatisfy { $0.status == .completed || $0.status == .error }
    }
    /// When set, every run signals this event on the GPU after its last
    /// command, with the value `stepCount` has after the run. A renderer on
    /// another queue encodes `encodeWaitForEvent(event, value:)` with that value
    /// and reads the published body poses (`state.bodyPositions`/`bodyRotations`)
    /// without a CPU wait.
    public var completionEvent: MTLSharedEvent?
    /// Sample GPU stage intervals of the first substep of the next run.
    public var profileNextStep = false
    /// Milliseconds per labeled stage of that substep; "other" is the
    /// command's remaining GPU time (collision and command overhead).
    public private(set) var lastStageTimings: [String: Double]?
    // Host-visible substep tapes can split one held action into separate
    // submissions. Share the nominal producer stream and its detection clock.
    private final class RecordedInterval {
        let length: Int
        var index = 0
        var contacts = SteelStepContacts.primitives
        init(_ length: Int) { self.length = length }
    }
    private var recordedInterval: RecordedInterval?
    package func withRecordedInterval(length: Int, _ body: () throws -> Void) rethrows {
        precondition(recordedInterval == nil)
        recordedInterval = RecordedInterval(length)
        defer { recordedInterval = nil }
        try body()
    }

    /// How often a run with an external producer regenerates contacts.
    /// Default: once per run (one frame step), at most every
    /// `SteelContactCadence.defaultMaxSubsteps` substeps.
    public var contactCadence: SteelContactCadence = .perRun()
    /// Profiling mode: time every compute dispatch of the next run (`SteelDispatchProfiler`).
    public var profileDispatchesNextRun = false
    /// The dispatches of the last profiled run, in encoding order.
    public private(set) var lastDispatchProfile: [SteelDispatchTiming] = []

    /// The solver's step counter: substeps since construction or `upload`.
    public var stepCount: Int { solver.stepCounter }

    /// Built-in contacts.
    public convenience init(
        model: SteelModel, initialState: SteelState,
        options: SteelOptions = SteelOptions(), capacity: SteelCapacity = SteelCapacity(),
        configuration: SteelSolverConfiguration = .newtonDefault,
        failurePolicy: SteelResidentFailurePolicy = .strict, device: MTLDevice? = nil
    ) throws {
        guard let device = device ?? MTLCreateSystemDefaultDevice() else {
            throw SteelMetalRunError.executionFailed(status: 0, message: "no Metal device")
        }
        try self.init(
            model: model, initialState: initialState, producer: nil, bodyTargets: nil,
            worldOrigins: nil, options: options, capacity: capacity, device: device,
            configuration: configuration,
            failurePolicy: failurePolicy)
    }

    /// External contact producer.
    public convenience init(
        model: SteelModel, initialState: SteelState,
        producer: RigidContactMetalProducer, bodyTargets: [Int], worldOrigins: [F3],
        options: SteelOptions = SteelOptions(), capacity: SteelCapacity = SteelCapacity(),
        configuration: SteelSolverConfiguration,
        failurePolicy: SteelResidentFailurePolicy = .strict
    ) throws {
        try self.init(
            model: model, initialState: initialState, producer: producer,
            bodyTargets: bodyTargets, worldOrigins: worldOrigins, options: options,
            capacity: capacity, device: producer.device,
            configuration: configuration,
            failurePolicy: failurePolicy)
    }

    /// External contact producer, with the contact response spelled out.
    public convenience init(
        model: SteelModel, initialState: SteelState,
        producer: RigidContactMetalProducer, bodyTargets: [Int], worldOrigins: [F3],
        options: SteelOptions = SteelOptions(), capacity: SteelCapacity = SteelCapacity(),
        articulatedContactResponse: SteelArticulatedContactResponse = .immediate,
        failurePolicy: SteelResidentFailurePolicy = .strict
    ) throws {
        try self.init(
            model: model, initialState: initialState, producer: producer,
            bodyTargets: bodyTargets, worldOrigins: worldOrigins, options: options,
            capacity: capacity, device: producer.device,
            configuration: SteelSolverConfiguration(articulatedContactResponse: articulatedContactResponse), failurePolicy: failurePolicy)
    }

    /// Package initializer accepting shared Metal queue and Metal 4 sparse context for multi-bucket batches.
    package convenience init(
        model: SteelModel, initialState: SteelState,
        producer: RigidContactMetalProducer?, bodyTargets: [Int]?, worldOrigins: [F3]?,
        options: SteelOptions = SteelOptions(), capacity: SteelCapacity = SteelCapacity(),
        device: MTLDevice,
        configuration: SteelSolverConfiguration = .newtonDefault,
        failurePolicy: SteelResidentFailurePolicy = .strict,
        sharedQueue: MTLCommandQueue?,
        sharedSparseContext: AnyObject?
    ) throws {
        try self.init(
            model: model, initialState: initialState, producer: producer,
            bodyTargets: bodyTargets, worldOrigins: worldOrigins, options: options,
            capacity: capacity, device: device, configuration: configuration,
            failurePolicy: failurePolicy, sharedQueue: sharedQueue, sharedSparseContext: sharedSparseContext,
            internalMarker: ())
    }

    private convenience init(
        model: SteelModel, initialState: SteelState, producer: RigidContactMetalProducer?,
        bodyTargets: [Int]?, worldOrigins: [F3]?, options: SteelOptions, capacity: SteelCapacity,
        device: MTLDevice,
        configuration: SteelSolverConfiguration,
        failurePolicy: SteelResidentFailurePolicy
    ) throws {
        let gpuProducer = producer as? RigidContactGPUProducer
        try self.init(
            model: model, initialState: initialState, producer: producer,
            bodyTargets: bodyTargets, worldOrigins: worldOrigins, options: options,
            capacity: capacity, device: device, configuration: configuration,
            failurePolicy: failurePolicy,
            sharedQueue: gpuProducer?.commandQueue,
            sharedSparseContext: gpuProducer?.sparseContext,
            internalMarker: ())
    }

    private init(
        model: SteelModel, initialState: SteelState, producer: RigidContactMetalProducer?,
        bodyTargets: [Int]?, worldOrigins: [F3]?, options: SteelOptions, capacity: SteelCapacity,
        device: MTLDevice,
        configuration: SteelSolverConfiguration,
        failurePolicy: SteelResidentFailurePolicy,
        sharedQueue: MTLCommandQueue?,
        sharedSparseContext: AnyObject?,
        internalMarker: Void
    ) throws {
        guard model.kinematicRotations.isEmpty || producer != nil else {
            throw SteelInputError.kinematicContactsRequireExternalStream
        }
        try initialState.validateInput(for: model)
        self.options = options
        if let cap = options.speculativeContactGapMax, let producer {
            guard let predictive = producer as? RigidPredictiveContactProducer else {
                throw SteelConfigurationError.unsupported("the selected collision producer cannot predict witness motion")
            }
            try predictive.setRigidPredictionGap(cap)
        }
        self.producer = producer
        self.device = device
        self.failurePolicy = failurePolicy
        solver = try SteelMetalSolver(
            model: model, options: options, configuration: configuration, capacity: capacity, device: device,
            contactStorage: producer == nil ? .compatible : .externalOnly,
            sharedQueue: sharedQueue, sharedSparseContext: sharedSparseContext)
        solver.differentiableCollisionProducer = producer as? RigidContactGPUProducer
        try solver.validateSolveSchedule()
        try solver.uploadChecked(initialState, resetSolverHistory: true)
        func zeros(_ bytes: Int, _ name: String) throws -> MTLBuffer {
            BufferLedger.record("resident \(name)", bytes: max(bytes, 16))
            guard let buffer = device.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: name, bytes: bytes)
            }
            memset(buffer.contents(), 0, buffer.length)
            buffer.label = "Steel resident \(name)"
            return buffer
        }
        bodyPositions = try zeros(model.bodyCount * 16, "body positions")
        bodyRotations = try zeros(model.bodyCount * 16, "body rotations")
        linkRotations = try zeros(model.bodyCount * 16, "link rotations")
        if let producer {
            let target = try producer.prepareRigidMotionTarget()
            let bodyTargets = bodyTargets ?? []
            guard bodyTargets.allSatisfy({ $0 >= -1 && $0 < target.bodyCount }) else {
                throw SteelMetalRunError.invalidContactBuffers("body target exceeds producer body count")
            }
            publication = try SteelDeviceMotionPublication(
                solver: solver, bodyTargets: bodyTargets,
                worldOrigins: worldOrigins ?? [], positions: target.positions, rotations: target.rotations,
                linear: target.linearVelocities, angular: target.angularVelocities,
                prescribedMotion: model.kinematicRotations)
            preparation = try SteelDeviceContactPreparation(solver: solver)
            solver.residentContactPreparation = preparation
            contactGuard = try SteelResidentContactGuard(
                solver: solver,
                producerFailures: try producer.rigidContactWorldFailures(worlds: model.worldCount))
        } else {
            let unused = try zeros(model.bodyCount * 16, "unused velocities")
            publication = try SteelDeviceMotionPublication(
                solver: solver, bodyTargets: Array(0..<model.bodyCount),
                worldOrigins: Array(repeating: .zero, count: model.worldCount),
                positions: bodyPositions, rotations: bodyRotations, linear: unused, angular: unused)
            preparation = nil
            contactGuard = nil
        }
        resetQ = try zeros(solver.bQ.length, "reset coordinates")
        resetQd = try zeros(solver.bQd.length, "reset velocities")
        resetQ.contents().copyMemory(from: solver.bQ.contents(), byteCount: solver.bQ.length)
        resetQd.contents().copyMemory(from: solver.bQd.contents(), byteCount: solver.bQd.length)
        ops = try SteelResidentWorldOps(solver: solver, preparation: preparation, resetQ: resetQ, resetQd: resetQd)
        let starts = ops.quaternionStarts
        let quaternions = try zeros(starts.count * 4, "quaternion starts")
        starts.withUnsafeBytes { bytes in
            if let base = bytes.baseAddress { quaternions.contents().copyMemory(from: base, byteCount: bytes.count) }
        }
        quaternionStarts = quaternions
        failed = Array(repeating: false, count: model.worldCount)
        try clearAllHistory()
    }

    /// The queue every command of this solver is committed to (for capture scopes).
    public var commandQueue: MTLCommandQueue { solver.queue }

    /// The solver's state buffers (see `SteelResidentState` for the ownership rules).
    public var state: SteelResidentState {
        let uniform = model.isUniformWorldLayout
        return SteelResidentState(
            coordinates: solver.bQ, velocities: solver.bQd, controls: solver.bControls,
            bodyTransforms: solver.bBodyQ, bodyPositions: bodyPositions, bodyRotations: bodyRotations,
            linkRotations: linkRotations,
            resetCoordinates: resetQ, resetVelocities: resetQd,
            coordinatesPerWorld: uniform ? model.coordCount / model.worldCount : 0,
            dofsPerWorld: uniform ? model.dofCount / model.worldCount : 0,
            bodiesPerWorld: uniform ? model.bodyCount / model.worldCount : 0, worldCount: model.worldCount)
    }

    /// Stable, writable float32 view of world-frame force xyz and torque xyz at each body COM.
    /// The view is world-major with six floats per body. Observe the ownership rules for controls.
    public func bodyWrenchControl() -> (buffer: MTLBuffer, offset: Int) {
        solver.readsBodyWrenches = true
        return (solver.bControls, 3 * model.dofCount * MemoryLayout<Float>.stride)
    }

    package var readsBodyWrenches: Bool { solver.readsBodyWrenches }

    /// A local collision shape's live friction and restitution. Slot zero selects a body's first
    /// collider. Body -1 selects static colliders (the built-in ground comes first). Unspecified
    /// fields persist.
    public func updateShapeMaterial(body: Int, slot: Int = 0, world: Int? = nil,
                                    friction: Float? = nil, restitution: Float? = nil) throws {
        try checkUsable("shape material update")
        try steelValidateContactMaterial(friction: friction, restitution: restitution)
        let worlds = world.map { Set([$0]) } ?? Set(0..<model.worldCount)
        guard body >= -1, worlds.allSatisfy({ (0..<model.worldCount).contains($0) }) else {
            throw SteelConfigurationError.unsupported("invalid body or world for shape material")
        }
        if body >= 0 {
            guard worlds.allSatisfy({ Int(model.worldBodyStart[$0]) + body < Int(model.worldBodyStart[$0 + 1]) }) else {
                throw SteelConfigurationError.unsupported("invalid body or world for shape material")
            }
        }
        if solver.rodTree != nil, let r = restitution, r > 0 {
            throw SteelConfigurationError.unsupported("nonzero restitution is not supported on the active RodTree fast path; rebuild the solver")
        }
        if let producer {
            guard let editor = producer as? RigidContactMaterialEditing else {
                throw SteelConfigurationError.unsupported("this collision producer has no live material input")
            }
            let collider = try model.editedCollider(body: body, slot: slot)
            let shapes = Set(collider.leaves)
            try editor.setRigidContactMaterial(shapes: shapes, worlds: world.map { Set([$0]) },
                                               friction: friction, restitution: restitution)
            if let friction { solver.updatePatchLeafFriction(friction, shapes: shapes, worlds: worlds) }
            solver.updateReductionMaterial(shapes: shapes, worlds: worlds, friction: friction, restitution: restitution)
            solver.finishShapeEdit(.material(collider.source), worlds: worlds, body: body)
        } else {
            try solver.updateShapeMaterial(body: body, slot: slot, world: world, friction: friction, restitution: restitution)
        }
    }

    public func updateLinkFrames(_ bodies: [Int], _ update: SteelLinkFrameUpdate) throws {
        try checkUsable("link frame update")
        try solver.updateLinkFrames(bodies, update)
        try submit { command in
            let encoder = try computeEncoder(command)
            encodePoses(into: encoder)
            encoder.endEncoding()
        }
    }

    public func updateJointDOFs(_ dofs: [Int], _ update: SteelJointDOFUpdate) throws {
        try checkUsable("joint DOF update")
        try solver.updateJointDOFs(dofs, update)
    }

    /// Replace the mass and principal moments of selected bodies between completed runs.
    public func setBodyInertia(_ bodies: [Int], mass: Float, inertia: SIMD3<Float>) throws {
        try checkUsable("body inertia update")
        try solver.setBodyInertia(bodies, mass: mass, inertia: inertia)
    }

    /// Replace the mass, centre of mass or inertia tensor of selected bodies between completed
    /// runs (`SteelMetalSolver.setBodyMassProperties`), then republish the body poses.
    @discardableResult
    public func setBodyMassProperties(
        _ bodies: [Int], _ update: SteelMassPropertiesUpdate, principalRotations: [Quat]? = nil
    ) throws -> Quat? {
        try checkUsable("body mass property update")
        let frame = try solver.setBodyMassProperties(bodies, update, principalRotations: principalRotations)
        if update.com != nil || update.inertia != nil {
            try submit { command in
                let encoder = try computeEncoder(command)
                encodePoses(into: encoder)
                encoder.endEncoding()
            }
        }
        return frame
    }

    /// Change gravity after pending runs have completed, keeping every world's state and controls.
    public func setWorldGravity(_ vectors: [SIMD3<Float>]) throws {
        try checkUsable("gravity update")
        try solver.setWorldGravity(vectors)
    }

    /// True when an external contact producer supplies the contacts.
    public var usesExternalContacts: Bool { producer != nil }

    /// Worlds that failed in an earlier run and have not been restored since.
    public var failedWorlds: [Int] { failed.indices.filter { failed[$0] } }

    // MARK: - Commands

    /// Refuse reentrant calls and a failed domain; by default also wait for
    /// pending non-blocking runs, so every other call sees completed state.
    private func checkUsable(_ what: String, synchronizing: Bool = true) throws {
        guard !running else { throw SteelResidentError.reentrant(what) }
        if let failure { throw failure }
        if synchronizing { try synchronize() }
    }

    /// Wait for every non-blocking run, then report their outcome as a
    /// blocking run would: command failures, then world failures under
    /// `failurePolicy` (strict throws here). A no-op without pending runs.
    public func synchronize() throws {
        guard !running else { throw SteelResidentError.reentrant("synchronize inside a run") }
        if pendingSparseRun != nil {
            try drainPendingSparseRun()
        }
        let pending = inFlight
        inFlight = []
        for command in pending { command.waitUntilCompleted() }
        if let failure { throw failure }
        do { for command in pending { try finish(command) } } catch {
            failure = error
            throw error
        }
        guard unsyncedRuns else { return }
        unsyncedRuns = false
        try completeRuns()
    }

    private var hasSparseHeadroom: Bool {
        solver.hasSparseHeadroom || (producer?.hasRigidSparseHeadroom ?? false)
    }

    private func ensureFullSparseCapacityForRun() throws {
        try solver.ensureFullSparseCapacity()
        if producer?.hasRigidSparseHeadroom == true {
            try producer?.growRigidSparseCapacity(toAtLeast: .max)
        }
    }

    private func checkAndGrowSparseCapacity() throws -> Bool {
        let rowGrowNeeded = solver.sparseGrowDemand()
        let compactYGrowNeeded = solver.sparseCompactYGrowDemand()
        let producerGrowNeeded = producer?.rigidSparseGrowDemand() ?? 0
        let totalPairsSeen = preparation.map {
            Int($0.totalPairs.contents().assumingMemoryBound(to: UInt32.self).pointee)
        } ?? 0
        let maxPairSlotSeen: Int
        if let preparation, solver.usesSparsePairSlots {
            let hist = preparation.historyState.contents().assumingMemoryBound(to: SIMD2<UInt32>.self)
            var hi = 0
            for w in 0..<model.worldCount { hi = max(hi, Int(hist[w].y)) }
            maxPairSlotSeen = hi
        } else {
            maxPairSlotSeen = 0
        }
        var grew = false
        if producerGrowNeeded > 0 {
            try producer?.growRigidSparseCapacity(toAtLeast: producerGrowNeeded)
            grew = true
        }
        if rowGrowNeeded > solver.mappedRowCapacity && solver.mappedRowCapacity < solver.maxRows {
            try solver.growMappedRowCapacity(toAtLeast: rowGrowNeeded)
            grew = true
        }
        if solver.usesCompactRows && compactYGrowNeeded > solver.mappedCompactYRows
            && solver.mappedCompactYRows < model.worldCount * solver.maxRows
        {
            try solver.growMappedCompactYRows(toAtLeast: compactYGrowNeeded)
            grew = true
        }
        if solver.usesSparseTotalPairs && totalPairsSeen > solver.mappedTotalPairs
            && solver.mappedTotalPairs < max(solver.warmPairCapacity, solver.externalPairCapacity, 1)
        {
            try solver.growMappedTotalPairs(toAtLeast: totalPairsSeen)
            grew = true
        }
        if solver.usesSparsePairSlots && maxPairSlotSeen > solver.mappedPairSlots
            && solver.mappedPairSlots < solver.capacity.maxContactPairsPerWorld
        {
            try solver.growMappedPairSlots(toAtLeast: maxPairSlotSeen)
            grew = true
        }
        return grew
    }

    private func drainPendingSparseRun() throws {
        guard let pending = pendingSparseRun else { return }
        pendingSparseRun = nil
        let commands = inFlight
        inFlight = []
        for command in commands { command.waitUntilCompleted() }
        if let failure { throw failure }
        do { for command in commands { try finish(command) } } catch {
            failure = error
            throw error
        }
        if try checkAndGrowSparseCapacity() {
            let startStep = solver.sparseGrowFirstStepIndex().map {
                max(0, min(pending.steps, $0 - pending.oldCounter - 1))
            } ?? 0
            solver.stepCounter = pending.oldCounter + startStep
            solver.simulationTime = pending.oldTime + Double(startStep) * Double(pending.dt)
            solver.massFactorTimeStep = startStep == 0 ? pending.oldFactorTimeStep : pending.dt
            solver.pendingMassWorlds = pending.oldPendingMassWorlds
            recordedInterval?.index = pending.oldRecordedIndex + startStep
            unsyncedRuns = false
            let remaining = pending.steps - startStep
            if remaining > 0 {
                try run(
                    steps: remaining, dt: pending.dt, resetMask: pending.resetMask,
                    afterStepInterval: pending.afterStepInterval, waitUntilCompleted: true)
            } else {
                try completeRuns()
            }
        }
    }

    /// Compiled full-step encoders write `bQ`/`bQd` directly without touching `bRunDiagnostics`;
    /// scan completed state buffers so `applyFailurePolicy()` detects NaN/Inf identically to the
    /// general integrate kernel on both blocking and non-blocking runs.
    private func markNonFiniteStateInDiagnostics() {
        let status = solver.bRunDiagnostics.contents().assumingMemoryBound(to: UInt32.self)
        let qPtr = solver.bQ.contents().assumingMemoryBound(to: Float.self)
        let qdPtr = solver.bQd.contents().assumingMemoryBound(to: Float.self)
        for world in 0..<model.worldCount {
            if status[world * 4 + 2] != 0 { continue }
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

    /// Producer checks and the failure policy for the runs since the
    /// diagnostics were last cleared.
    private func completeRuns() throws {
        let checkFiniteness = pendingFullStepFinitenessCheck
        pendingFullStepFinitenessCheck = false
        lastRunFailures = []
        if let preparation {
            let errorBits = preparation.errors.contents().assumingMemoryBound(to: UInt32.self).pointee
            if errorBits & 16 != 0 { stickyLegacyCapacity = .init(repeating: 8, count: model.worldCount + 1) }
            let fatal = solver.capacity.constraintFamilies == nil || solver.articulatedTorsionK != nil ? errorBits : errorBits & ~UInt32(16)
            guard fatal == 0 else {
                if let producerError = producer?.rigidContactFailure(), errorBits == 16 {
                    failure = producerError
                } else {
                    failure = SteelMetalRunError.invalidContactBuffers(
                        "resident contact preparation failed (bits \(errorBits): "
                            + "\(producer?.rigidContactFailure().map { "\($0)" } ?? preparation.producerFailure)); restore state"
                    )
                }
                throw failure!
            }
            let invalid = Int(solver.bInvalidExternalContact.contents().assumingMemoryBound(to: UInt32.self).pointee)
            guard invalid == 0 else {
                failure = SteelMetalRunError.invalidDeviceContacts(invalid)
                throw failure!
            }
        }
        if checkFiniteness {
            markNonFiniteStateInDiagnostics()
        }
        try solver.checkTorsionStatus()
        try applyFailurePolicy()
    }

    /// One synchronous command outside a run: reserve the producer, encode,
    /// commit, wait and check completion.
    private func submit(_ encode: (MTLCommandBuffer) throws -> Void) throws {
        guard let command = solver.queue.makeCommandBuffer() else { throw SteelMetalRunError.commandBufferUnavailable }
        solver.syncSparseMappings(to: command)
        producer?.syncRigidSparseMappings(to: command)
        try producer?.reserveRigidEncoding(into: command)
        do { try encode(command) } catch {
            try producer?.cancelRigidEncoding(command)
            throw error
        }
        command.commit()
        command.waitUntilCompleted()
        do { try finish(command) } catch {
            failure = error
            throw error
        }
    }

    private func finish(_ command: MTLCommandBuffer) throws {
        guard command.status == .completed, command.error == nil else {
            throw SteelMetalRunError.executionFailed(
                status: Int(command.status.rawValue),
                message: command.error?.localizedDescription ?? "command did not complete")
        }
        lastGPUTime = max(command.gpuEndTime - command.gpuStartTime, 0)
    }

    /// Publish motion (to the producer, if any) and the body poses.
    private func encodePoses(into encoder: MTLComputeCommandEncoder, time: Double? = nil) {
        publication.encode(into: encoder, time: time ?? solver.simulationTime,
            localPoses: producer == nil ? nil : (bodyPositions, bodyRotations))
        var shape = SIMD2<UInt32>(UInt32(model.bodyCount), linkFrames == nil ? 0 : 1)
        encoder.setComputePipelineState(solver.publishLinkRotations)
        encoder.setBuffer(bodyRotations, offset: 0, index: 0)
        encoder.setBuffer(linkFrames ?? bodyRotations, offset: 0, index: 1)
        encoder.setBuffer(linkRotations, offset: 0, index: 2)
        encoder.setBytes(&shape, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 3)
        solver.dispatch(encoder, solver.publishLinkRotations, threads: model.bodyCount)
    }

    /// Orient `linkRotations` in the authored link frames. `principalRotations[b]` is the
    /// orientation of body b's compiled frame in its link frame (`CompiledScene.principalRotation`,
    /// as turned by later mass-property edits); empty means every body is compiled in its link
    /// frame. Republishes the poses.
    public func setLinkFrames(_ principalRotations: [Quat]) throws {
        try checkUsable("link frames")
        guard principalRotations.isEmpty || principalRotations.count == model.bodyCount else {
            throw SteelConfigurationError.unsupported("link frames need one rotation per body")
        }
        let identity = SIMD4<Float>(0, 0, 0, 1)
        if principalRotations.allSatisfy({ $0.vector == identity }) {
            linkFrames = nil
        } else {
            let inverse = principalRotations.map { $0.inverse.vector }
            guard let buffer = inverse.withUnsafeBytes({
                device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
            }) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "link frames", bytes: inverse.count * 16)
            }
            buffer.label = "Steel resident link frames"
            linkFrames = buffer
        }
        try submit { command in
            let encoder = try computeEncoder(command)
            encodePoses(into: encoder)
            encoder.endEncoding()
        }
    }

    private func computeEncoder(_ command: MTLCommandBuffer) throws -> MTLComputeCommandEncoder {
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw SteelMetalRunError.commandEncoderUnavailable
        }
        solver.useSparseResources(on: encoder)
        producer?.useRigidSparseResources(on: encoder)
        return encoder
    }

    private func sharedBuffer<T>(_ values: [T], _ name: String) throws -> MTLBuffer {
        let bytes = values.count * MemoryLayout<T>.stride
        BufferLedger.record("resident \(name)", bytes: max(bytes, 16))
        guard let buffer = device.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
            throw SteelMetalRunError.scratchAllocationFailed(name: name, bytes: bytes)
        }
        values.withUnsafeBytes { raw in
            if let base = raw.baseAddress { buffer.contents().copyMemory(from: base, byteCount: bytes) }
        }
        return buffer
    }

    private func indexBuffer(_ values: [Int], _ name: String) throws -> MTLBuffer {
        try sharedBuffer(values.map(UInt32.init), name)
    }

    /// A UInt32 mask buffer selecting `worlds`.
    private func maskBuffer(_ worlds: [Int]) throws -> MTLBuffer {
        var mask = [UInt32](repeating: 0, count: model.worldCount)
        for w in worlds { mask[w] = 1 }
        return try sharedBuffer(mask, "world mask")
    }

    /// Validate a world list: in range, no duplicates.
    private func checkWorlds(_ worlds: [Int], _ what: String) throws {
        var seen = Set<Int>()
        for w in worlds {
            guard w >= 0 && w < model.worldCount else {
                throw SteelResidentError.invalidWorlds("\(what): world \(w) is outside 0..<\(model.worldCount)")
            }
            guard seen.insert(w).inserted else {
                throw SteelResidentError.invalidWorlds("\(what): world \(w) is listed twice")
            }
        }
    }

    /// A mask with `world_count + 1` entries (Newton: the last selects global
    /// entities, of which Steel has none) or `world_count`.
    private func worlds(fromMask mask: [Bool]) throws -> [Int] {
        guard mask.count == model.worldCount || mask.count == model.worldCount + 1 else {
            throw SteelResidentError.invalidWorlds(
                "mask has \(mask.count) entries; expected \(model.worldCount) or \(model.worldCount + 1)")
        }
        return (0..<model.worldCount).filter { mask[$0] }
    }

    private func afterWrite(restored worlds: [Int]) {
        for w in worlds { failed[w] = false }
        solver.invalidateMassMatrix(worlds: Set(worlds))
    }

    private func clearAllHistory() throws {
        let mask = try maskBuffer(Array(0..<model.worldCount))
        try submit { command in
            let encoder = try computeEncoder(command)
            ops.encodeClear(
                ops.history, mask: mask, worlds: model.worldCount, stamp: solver.stepCounter,
                consumeMask: false, into: encoder)
            encodePoses(into: encoder)
            encoder.endEncoding()
        }
    }

    // MARK: - Reset and state writes

    /// Put `worlds` back to their reset state: q and qd from the per-world
    /// templates (`writeState(.reset, ...)`; initially the construction state)
    /// with their solver history cleared and failure flags dropped. Controls
    /// are not touched. Does not advance physics; body poses are refreshed.
    public func reset(worlds: [Int]) throws {
        try reset(worlds: worlds, global: worlds.count == model.worldCount)
    }

    private func reset(worlds: [Int], global: Bool) throws {
        try checkUsable("reset")
        try checkWorlds(worlds, "reset")
        guard !worlds.isEmpty else { clearConstraintFlags([], global: global); return }
        let mask = try maskBuffer(worlds)
        try submit { command in
            let encoder = try computeEncoder(command)
            ops.encodeClear(
                ops.templates + ops.history, mask: mask, worlds: model.worldCount,
                stamp: solver.stepCounter, consumeMask: false, into: encoder)
            encodePoses(into: encoder)
            encoder.endEncoding()
        }
        clearConstraintFlags(worlds, global: global)
        afterWrite(restored: worlds)
    }

    /// `reset(worlds:)` with a Newton-layout mask (`world_count + 1` entries,
    /// or `world_count`).
    public func reset(worldMask: [Bool]) throws {
        try reset(worlds: worlds(fromMask: worldMask), global: worldMask.count > model.worldCount && worldMask.last == true)
    }

    /// Newton's `SolverSteel.reset(state, world_mask)`: clear the solver
    /// history of the selected worlds (warm starts, friction anchors, staged
    /// contacts, row impulses, closure fracture) and leave every state alone.
    public func resetHistory(worldMask: [Bool]) throws {
        try checkUsable("history reset")
        let worlds = try worlds(fromMask: worldMask)
        let global = worldMask.count > model.worldCount && worldMask.last == true
        guard !worlds.isEmpty else { clearConstraintFlags([], global: global); return }
        let mask = try maskBuffer(worlds)
        try submit { command in
            let encoder = try computeEncoder(command)
            ops.encodeClear(
                ops.history, mask: mask, worlds: model.worldCount,
                stamp: solver.stepCounter, consumeMask: false, into: encoder)
            encoder.endEncoding()
        }
        clearConstraintFlags(worlds, global: global)
        solver.invalidateMassMatrix(worlds: Set(worlds))
    }

    /// Write q (and qd; nil means zero) of `worlds` from compact rows: row i
    /// is world `worlds[i]`, with `coordinatesPerWorld` (`dofsPerWorld`)
    /// floats per row. Rows are validated on the GPU first (finite, unit
    /// quaternions); a rejected write changes nothing.
    ///
    /// `.current` also clears the written worlds' solver history and failure
    /// flags and refreshes their body poses: Newton's write of joint_q and
    /// joint_qd, eval_fk and reset(world_mask) in one call. `.reset` replaces
    /// their reset templates only.
    public func writeState(
        _ slot: SteelResidentStateSlot = .current, worlds: [Int],
        coordinates: SteelResidentSource, velocities: SteelResidentSource?
    ) throws {
        try checkUsable("state write")
        guard model.isUniformWorldLayout else {
            throw SteelResidentError.unsupported("writeState requires a uniform world layout; use writeWorldState for heterogeneous worlds")
        }
        try checkWorlds(worlds, "state write")
        guard !worlds.isEmpty else { return }
        let rows = worlds.count
        let nq = model.coordCount / model.worldCount, nd = model.dofCount / model.worldCount
        func resolve(
            _ source: SteelResidentSource, _ width: Int, _ name: String
        ) throws -> (buffer: MTLBuffer, offset: Int) {
            switch source {
            case .host(let values):
                guard values.count == rows * width else {
                    throw SteelResidentError.invalidState(
                        "\(name) has \(values.count) values; expected \(rows) x \(width)")
                }
                return (try sharedBuffer(values, name), 0)
            case .device(let buffer, let offset):
                guard buffer.device.registryID == device.registryID else {
                    throw SteelResidentError.invalidState("\(name) buffer belongs to another Metal device")
                }
                guard offset >= 0, offset % 4 == 0, offset + rows * width * 4 <= buffer.length else {
                    throw SteelResidentError.invalidState(
                        "\(name) range [\(offset), \(offset + rows * width * 4)) "
                            + "is unaligned or exceeds the buffer (\(buffer.length) bytes)")
                }
                return (buffer, offset)
            }
        }
        let q = try resolve(coordinates, nq, "q")
        let qd: (buffer: MTLBuffer, offset: Int)
        if let velocities {
            qd = try resolve(velocities, nd, "qd")
        } else {
            qd = (try sharedBuffer([Float](repeating: 0, count: rows * nd), "zero qd"), 0)
        }
        // Validate on the GPU: device sources are never read by the host.
        let error = try sharedBuffer([UInt32(0), UInt32.max], "state write error")
        try submit { command in
            let encoder = try computeEncoder(command)
            ops.encodeValidate(
                rows: rows, coords: nq, dofs: nd, q: q, qd: qd,
                quaternions: quaternionStarts, error: error, into: encoder)
            encoder.endEncoding()
        }
        let flags = error.contents().assumingMemoryBound(to: UInt32.self)
        if flags[0] != 0 {
            let row = Int(flags[1])
            let reason =
                flags[0] & 1 != 0 ? "a non-finite q or qd" : "a non-unit quaternion (squared-norm tolerance 1e-3)"
            throw SteelResidentError.invalidState("row \(row) (world \(worlds[row])) has \(reason)")
        }
        let targets =
            slot == .current
            ? ops.state
            : ops.templates.map {
                SteelResidentSegment(
                    name: $0.name, buffer: $0.source!, base: 0,
                    stride: $0.stride, width: $0.width)
            }
        let sources = targets.map { $0.name == "q" ? q : qd }
        var table: [SteelResidentSegmentGPU] = []
        for (segment, source) in zip(targets, sources) {
            // Device sources may start at an offset; bases are in words.
            let base = UInt32(source.offset / 4), width = UInt32(segment.width)
            table.append(
                SteelResidentSegmentGPU(
                    target: segment.buffer.gpuAddress, source: source.buffer.gpuAddress, offsets: 0,
                    targetBase: UInt32(segment.base), targetStride: UInt32(segment.stride),
                    sourceBase: base, sourceStride: width, width: width,
                    kind: SteelResidentSegment.Kind.raw.rawValue, record: 0, field: 0, aux: 0, pad: 0,
                    offsetScale: 1, reserved: 0))
        }
        let rowIndex = try indexBuffer(Array(0..<rows), "row index")
        let worldIndex = try indexBuffer(worlds, "world index")
        let mask = try maskBuffer(worlds)
        try submit { command in
            let encoder = try computeEncoder(command)
            ops.encodeCopy(
                table, buffers: targets.map(\.buffer) + [q.buffer, qd.buffer], rows: rows,
                sourceWorlds: rowIndex, targetWorlds: worldIndex, delta: 0, into: encoder)
            if slot == .current {
                ops.encodeClear(
                    ops.history, mask: mask, worlds: model.worldCount,
                    stamp: solver.stepCounter, consumeMask: false, into: encoder)
                encodePoses(into: encoder)
            }
            encoder.endEncoding()
        }
        if slot == .current { afterWrite(restored: worlds) }
    }

    /// Write state for a single world in either homogeneous or heterogeneous CSR layout.
    package func writeWorldState(
        _ slot: SteelResidentStateSlot = .current, world: Int,
        coordinates: [Float], velocities: [Float]?
    ) throws {
        try checkUsable("single-world state write")
        try checkWorlds([world], "single-world state write")
        let q0 = Int(model.worldCoordStart[world])
        let nq = Int(model.worldCoordStart[world + 1]) - q0
        let d0 = Int(model.worldDofStart[world])
        let nd = Int(model.worldDofStart[world + 1]) - d0
        guard coordinates.count == nq else {
            throw SteelResidentError.invalidState("q has \(coordinates.count) values; expected \(nq) for world \(world)")
        }
        let qdValues = velocities ?? [Float](repeating: 0, count: nd)
        guard qdValues.count == nd else {
            throw SteelResidentError.invalidState("qd has \(qdValues.count) values; expected \(nd) for world \(world)")
        }
        guard coordinates.allSatisfy(\.isFinite), qdValues.allSatisfy(\.isFinite) else {
            throw SteelResidentError.invalidState("world \(world) has a non-finite q or qd")
        }
        let j0 = Int(model.worldJointStart[world])
        let j1 = Int(model.worldJointStart[world + 1])
        for j in j0..<j1 {
            let t = model.jointType[j]
            let localQ: Int?
            if t == SteelJointType.free.rawValue { localQ = Int(model.jointQStart[j]) - q0 + 3 }
            else if t == SteelJointType.ball.rawValue { localQ = Int(model.jointQStart[j]) - q0 }
            else if t == SteelJointType.cable.rawValue {
                localQ = Int(model.jointQStart[j]) - q0 + (model.jointIsInextensibleCable(j) ? 0 : 3)
            } else {
                localQ = nil
            }
            if let k = localQ {
                let sq = coordinates[k] * coordinates[k] + coordinates[k + 1] * coordinates[k + 1]
                    + coordinates[k + 2] * coordinates[k + 2] + coordinates[k + 3] * coordinates[k + 3]
                if abs(sq - 1.0) > 1e-3 {
                    throw SteelResidentError.invalidState("world \(world) has a non-unit quaternion (squared-norm tolerance 1e-3)")
                }
            }
        }
        let targetQ = slot == .current ? solver.bQ : resetQ
        let targetQd = slot == .current ? solver.bQd : resetQd
        if nq > 0 {
            let dst = targetQ.contents().assumingMemoryBound(to: Float.self) + q0
            coordinates.withUnsafeBufferPointer { dst.update(from: $0.baseAddress!, count: nq) }
        }
        if nd > 0 {
            let dst = targetQd.contents().assumingMemoryBound(to: Float.self) + d0
            qdValues.withUnsafeBufferPointer { dst.update(from: $0.baseAddress!, count: nd) }
        }
        if slot == .current {
            let mask = try maskBuffer([world])
            try submit { command in
                let encoder = try computeEncoder(command)
                ops.encodeClear(
                    ops.history, mask: mask, worlds: model.worldCount,
                    stamp: solver.stepCounter, consumeMask: false, into: encoder)
                encodePoses(into: encoder)
                encoder.endEncoding()
            }
            afterWrite(restored: [world])
        }
    }

    // MARK: - Branching and snapshots

    private func carriedSegments(_ what: String) throws -> [SteelResidentSegment] {
        ops.state + ops.carried
    }

    private lazy var jointsByWorld = model.jointsByWorld
    private var modelKeys: (revision: Int, keys: [Int: SteelWorldModelKey]) = (-1, [:])

    /// The model values world `w`'s history is built from (cached until the model changes).
    private func modelKey(_ w: Int) -> SteelWorldModelKey {
        if modelKeys.revision != solver.modelRevision { modelKeys = (solver.modelRevision, [:]) }
        if let key = modelKeys.keys[w] { return key }
        let key = model.worldModelKey(w, joints: jointsByWorld[w])
        modelKeys.keys[w] = key
        return key
    }

    /// Contact history in link frames and the warm starts built on it, as marked where the
    /// segments are defined.
    private var contactHistory: [SteelResidentSegment] { ops.history.filter(\.linkFrameHistory) }

    /// History copied into `targets` was built from the models in `keys` (one per target). Model
    /// edits can leave worlds with different mass properties or link frames: contact history,
    /// kept in link frames, is cleared here, and the targets whose mass properties differ are
    /// returned so the caller refreshes their copied mass factor at the next step.
    private func encodeModelMismatch(
        _ targets: [Int], keys: [SteelWorldModelKey], into encoder: MTLComputeCommandEncoder
    ) throws -> [Int] {
        let current = targets.map(modelKey)
        let turned = zip(targets, zip(keys, current)).filter { $0.1.0.frames != $0.1.1.frames }.map(\.0)
        if !turned.isEmpty {
            ops.encodeClear(
                contactHistory, mask: try maskBuffer(turned), worlds: model.worldCount,
                stamp: solver.stepCounter, consumeMask: false, into: encoder)
        }
        return zip(targets, zip(keys, current)).filter { $0.1.0.mass != $0.1.1.mass }.map(\.0)
    }

    /// Copy the complete state of `source` (q, qd and all solver history) to
    /// every world in `targets` on the GPU: under the same controls, each
    /// target then steps bitwise as `source` does. A target equal to `source`
    /// is left as is. Controls and reset templates are not copied; a failed
    /// source makes its targets failed. A target whose mass properties differ
    /// from the source's after per-world model edits refreshes its mass factor
    /// at the next step, and one whose link frames differ starts with cleared
    /// contact history.
    public func branch(from source: Int, to targets: [Int]) throws {
        try checkUsable("branch")
        let segments = try carriedSegments("branching")
        try checkWorlds([source], "branch source")
        try checkWorlds(targets, "branch targets")
        let targets = targets.filter { $0 != source }
        guard !targets.isEmpty else { return }
        let sources = try indexBuffer(Array(repeating: source, count: targets.count), "branch source")
        let destinations = try indexBuffer(targets, "branch targets")
        var massChanged: [Int] = []
        try submit { command in
            let encoder = try computeEncoder(command)
            ops.encodeCopy(
                ops.worldToWorld(segments), buffers: segments.map(\.buffer) + segments.compactMap(\.offsets), rows: targets.count,
                sourceWorlds: sources, targetWorlds: destinations, delta: 0, into: encoder)
            massChanged = try encodeModelMismatch(
                targets, keys: Array(repeating: modelKey(source), count: targets.count), into: encoder)
            encodePoses(into: encoder)
            encoder.endEncoding()
        }
        solver.invalidateObservations(worlds: targets)
        for w in targets { failed[w] = failed[source] }
        let stale = solver.pendingMassWorlds.contains(source) ? targets : massChanged
        // The copied factor replaces the target's old refresh requirement too.
        solver.pendingMassWorlds.subtract(targets)
        solver.invalidateMassMatrix(worlds: Set(stale))
    }

    /// Capture the complete state of `worlds` (all worlds when nil) into
    /// private GPU memory.
    public func snapshot(worlds: [Int]? = nil) throws -> SteelResidentSnapshot {
        try checkUsable("snapshot")
        let segments = try carriedSegments("a snapshot")
        let worlds = worlds ?? Array(0..<model.worldCount)
        try checkWorlds(worlds, "snapshot")
        guard !worlds.isEmpty else { throw SteelResidentError.invalidWorlds("a snapshot needs at least one world") }
        let buffers = try segments.map { segment -> MTLBuffer in
            let bytes = worlds.count * segment.width * 4
            guard let buffer = device.makeBuffer(length: max(bytes, 16), options: .storageModePrivate) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "snapshot \(segment.name)", bytes: bytes)
            }
            buffer.label = "Steel snapshot \(segment.name)"
            return buffer
        }
        let sources = try indexBuffer(worlds, "snapshot worlds")
        let rows = try indexBuffer(Array(0..<worlds.count), "snapshot rows")
        try submit { command in
            let encoder = try computeEncoder(command)
            ops.encodeCopy(
                ops.toCompact(segments, buffers), buffers: segments.map(\.buffer) + segments.compactMap(\.offsets) + buffers,
                rows: worlds.count, sourceWorlds: sources, targetWorlds: rows, delta: 0, into: encoder)
            encoder.endEncoding()
        }
        return SteelResidentSnapshot(
            worlds: worlds, step: solver.stepCounter, time: solver.simulationTime, owner: ObjectIdentifier(self),
            buffers: buffers, failed: worlds.map { failed[$0] },
            massFactorTimeStep: solver.massFactorTimeStep,
            pendingMassRows: Set(worlds.indices.filter { solver.pendingMassWorlds.contains(worlds[$0]) }),
            modelKeys: worlds.map(modelKey))
    }

    /// Write a snapshot back: row i into `worlds[i]` (default: the worlds it
    /// was taken from). A one-world snapshot may be restored into any number
    /// of worlds. History stamps are shifted by the steps taken since the
    /// capture, so a restored world replays bitwise what followed the
    /// snapshot. With `massMatrixInterval > 1` that holds only when the shift
    /// is a multiple of the interval; otherwise each restored world refreshes its mass
    /// factor at the next step. The same refresh follows for a target whose mass
    /// properties differ from those its snapshot row was taken with, and a
    /// target whose link frames differ gets cleared contact history (see `branch`).
    public func restore(_ snapshot: SteelResidentSnapshot, worlds: [Int]? = nil) throws {
        try checkUsable("restore")
        guard snapshot.owner == ObjectIdentifier(self) else { throw SteelResidentError.foreignSnapshot }
        let segments = try carriedSegments("restore")
        let targets = worlds ?? snapshot.worlds
        try checkWorlds(targets, "restore")
        guard targets.count == snapshot.worlds.count || snapshot.worlds.count == 1 else {
            throw SteelResidentError.invalidWorlds(
                "restore into \(targets.count) worlds from a snapshot of \(snapshot.worlds.count)")
        }
        guard !targets.isEmpty else { return }
        // Prescribed motion shares the simulation clock. A complete restore
        // can rewind that clock without changing any other world's environment.
        let restoreTime = !model.kinematicRotations.isEmpty
            && Set(targets).count == model.worldCount && Set(snapshot.worlds).count == model.worldCount
            ? snapshot.time : solver.simulationTime
        let rows = targets.indices.map { snapshot.worlds.count == 1 ? 0 : $0 }
        let delta = solver.stepCounter - snapshot.step
        let sources = try indexBuffer(rows, "snapshot rows")
        let destinations = try indexBuffer(targets, "restore worlds")
        var massChanged: [Int] = []
        try submit { command in
            let encoder = try computeEncoder(command)
            ops.encodeCopy(
                ops.fromCompact(segments, snapshot.buffers),
                buffers: segments.map(\.buffer) + segments.compactMap(\.offsets) + snapshot.buffers, rows: targets.count,
                sourceWorlds: sources, targetWorlds: destinations, delta: delta, into: encoder)
            massChanged = try encodeModelMismatch(targets, keys: rows.map { snapshot.modelKeys[$0] }, into: encoder)
            encodePoses(into: encoder, time: restoreTime)
            encoder.endEncoding()
        }
        solver.simulationTime = restoreTime
        solver.invalidateObservations(worlds: targets)
        for (w, row) in zip(targets, rows) { failed[w] = snapshot.failed[row] }
        let interval = max(options.massMatrixInterval, 1)
        if interval > 1 {
            guard delta % interval == 0, let factorStep = snapshot.massFactorTimeStep else {
                solver.invalidateMassMatrix(worlds: Set(targets))
                return
            }
            if targets.count == model.worldCount {
                solver.massFactorTimeStep = factorStep
            } else if solver.massFactorTimeStep == nil {
                // A reset of all worlds invalidates the shared timestamp. Keep
                // every untouched world pending when restoring valid rows.
                solver.massFactorTimeStep = factorStep
                solver.pendingMassWorlds = Set(0..<model.worldCount).subtracting(targets)
            } else if solver.massFactorTimeStep != factorStep {
                solver.invalidateMassMatrix(worlds: Set(targets))
                return
            } else {
                solver.pendingMassWorlds.subtract(targets)
            }
            let changed = Set(massChanged)
            let stale = targets.indices.filter {
                snapshot.pendingMassRows.contains(rows[$0]) || changed.contains(targets[$0])
            }
            solver.invalidateMassMatrix(worlds: Set(stale.map { targets[$0] }))
        }
    }

    // MARK: - Runs

    /// Encode a GPU observation of the current state, with fresh body poses and
    /// no physics advance. The callback is read-only and must not retain the
    /// state buffers, submit the command or reenter this owner. Output buffers
    /// belong to the caller. Completion synchronizes once at this boundary.
    public func readDeviceState(_ encode: (MTLCommandBuffer, SteelResidentState) throws -> Void) throws {
        try checkUsable("recursive resident read")
        running = true
        defer { running = false }
        let state = self.state
        guard let command = solver.queue.makeCommandBuffer() else { throw SteelMetalRunError.commandBufferUnavailable }
        try producer?.reserveRigidEncoding(into: command)
        do {
            let poses = try computeEncoder(command)
            encodePoses(into: poses)
            poses.endEncoding()
            try encode(command, state)
        } catch {
            try producer?.cancelRigidEncoding(command)
            throw error
        }
        command.commit()
        command.waitUntilCompleted()
        do { try finish(command) } catch {
            failure = error
            throw error
        }
    }

    /// Advance every world by `steps` substeps of `dt` in one GPU submission.
    ///
    /// Encoding callbacks may enqueue controls and observations/rewards on this
    /// command. They must not submit it, wait on it, or call back into this
    /// owner, and state views must not escape them. A nonzero entry of
    /// `resetMask` (UInt32 per world) resets that world to its template q/qd
    /// and clears its history; consumed entries are zeroed on the GPU.
    /// beforeStep follows consumption of any pending reset mask; a mask
    /// written there applies next substep. afterStep sees fresh poses every
    /// afterStepInterval steps. afterReset runs after consuming masks written
    /// by afterStep and refreshing reset poses. Body poses are fresh when the
    /// call returns.
    ///
    /// World failures follow `failurePolicy`. A command-level failure (Metal
    /// error, rejected producer contacts) makes the solver unusable until
    /// `upload`.
    ///
    /// With `waitUntilCompleted: false` the run is committed and the call
    /// returns at once (pipelined submission). Until `synchronize()` (which
    /// every other call performs first) the state buffers belong to the GPU:
    /// the host must not read or write q, qd, poses or controls, since queued
    /// runs read controls when they execute. Inputs that change per run must
    /// be encoded into the run (a `beforeStep` blit from a caller buffer).
    /// World failures are reported by the synchronization. At most
    /// `maxCommandsInFlight` runs are queued; with an external producer each
    /// run waits for the previous one.
    public func run(
        steps: Int, dt: Float, resetMask: MTLBuffer? = nil, afterStepInterval: Int = 1,
        waitUntilCompleted: Bool = true,
        beforeStep: ((MTLCommandBuffer, SteelResidentState, Int) throws -> Void)? = nil,
        afterStep: ((MTLCommandBuffer, SteelResidentState, Int) throws -> Void)? = nil,
        afterReset: ((MTLCommandBuffer, SteelResidentState, Int) throws -> Void)? = nil
    ) throws {
        try runInternal(
            steps: steps, dt: dt, resetMask: resetMask, afterStepInterval: afterStepInterval,
            waitUntilCompleted: waitUntilCompleted, beforeStep: beforeStep,
            afterStep: afterStep, afterReset: afterReset, idempotentBeforeStep: false)
    }

    package func runWithIdempotentInputCopy(
        steps: Int, dt: Float, afterStepInterval: Int = 1, waitUntilCompleted: Bool = true,
        beforeStep: ((MTLCommandBuffer, SteelResidentState, Int) throws -> Void)? = nil
    ) throws {
        try runInternal(
            steps: steps, dt: dt, resetMask: nil, afterStepInterval: afterStepInterval,
            waitUntilCompleted: waitUntilCompleted, beforeStep: beforeStep,
            afterStep: nil, afterReset: nil, idempotentBeforeStep: true)
    }

    private func runInternal(
        steps: Int, dt: Float, resetMask: MTLBuffer?, afterStepInterval: Int,
        waitUntilCompleted: Bool,
        beforeStep: ((MTLCommandBuffer, SteelResidentState, Int) throws -> Void)?,
        afterStep: ((MTLCommandBuffer, SteelResidentState, Int) throws -> Void)?,
        afterReset: ((MTLCommandBuffer, SteelResidentState, Int) throws -> Void)?,
        idempotentBeforeStep: Bool
    ) throws {
        let blocking = waitUntilCompleted || profileNextStep || profileDispatchesNextRun
        try checkUsable("recursive resident run", synchronizing: blocking)
        try steelValidateTimeStep(dt)
        guard afterStepInterval > 0 else {
            throw SteelMetalRunError.invalidContactBuffers("observation interval must be positive")
        }
        guard afterReset == nil || (resetMask != nil && afterStep != nil) else {
            throw SteelMetalRunError.invalidContactBuffers("afterReset requires a reset mask and afterStep callback")
        }
        guard steps >= 0 else { throw SteelInputError.stepCount(steps) }
        if failurePolicy == .strict, failed.contains(true) { throw SteelResidentError.failedWorlds(failedWorlds) }
        guard steps > 0 else { return }
        if let mask = resetMask {
            guard mask.device.registryID == device.registryID, mask.length >= model.worldCount * 4 else {
                throw SteelMetalRunError.invalidContactBuffers("reset mask device or capacity mismatch")
            }
        }
        if !blocking {
            // If an earlier non-blocking run had sparse headroom, check and replay it
            // before encoding another command so its grow flag cannot be cleared.
            if pendingSparseRun != nil {
                try drainPendingSparseRun()
            }
            // Bounded depth; a producer accepts one unfinished command only.
            let depth = producer == nil ? max(maxCommandsInFlight, 1) : 1
            while inFlight.count >= depth {
                let oldest = inFlight.removeFirst()
                oldest.waitUntilCompleted()
                do { try finish(oldest) } catch {
                    failure = error
                    throw error
                }
            }
        }
        // Runs with caller callbacks or a completionEvent cannot safely replay after commit
        // because callback GPU writes would duplicate and another queue waiting on completionEvent
        // could consume stale poses before replay; map full virtual capacity up front.
        // Internal idempotent input copies (e.g. SteelC bind_device_input) can safely replay.
        if (!idempotentBeforeStep && beforeStep != nil)
            || afterStep != nil || afterReset != nil || completionEvent != nil
        {
            try ensureFullSparseCapacityForRun()
        }
        running = true
        defer { running = false }
        let oldCounter = solver.stepCounter, oldFactorTimeStep = solver.massFactorTimeStep
        let oldPendingMassWorlds = solver.pendingMassWorlds
        let oldTime = solver.simulationTime
        let oldRecordedIndex = recordedInterval?.index ?? 0
        let state = self.state
        let canReuse = resetMask == nil && producer != nil && solver.model.kinematicRotations.isEmpty
            && !options.sleepEnabled
        let interval =
            canReuse
            ? contactCadence.interval(steps: recordedInterval?.length ?? steps) : 1
        if interval > 1 { try solver.prepareContactReuse() }
        var startStep = 0
        var stepContacts = recordedInterval?.contacts ?? SteelStepContacts.primitives
        while startStep < steps {
            solver.stepCounter = oldCounter + startStep
            solver.simulationTime = oldTime + Double(startStep) * Double(dt)
            solver.massFactorTimeStep = startStep == 0 ? oldFactorTimeStep : dt
            // Setting the time step drops the pending per-world refreshes; the first step still owes them.
            if startStep == 0 { solver.pendingMassWorlds = oldPendingMassWorlds }
            guard let realCommand = solver.queue.makeCommandBuffer() else {
                throw SteelMetalRunError.commandBufferUnavailable
            }
            solver.syncSparseMappings(to: realCommand)
            producer?.syncRigidSparseMappings(to: realCommand)
            solver.producerHasSparseHeadroom = producer?.hasRigidSparseHeadroom ?? false
            let dispatchProfiler = profileDispatchesNextRun ? try SteelDispatchProfiler(device: device) : nil
            profileDispatchesNextRun = false
            let command = dispatchProfiler?.wrap(realCommand) ?? realCommand
            if SteelGPUDebugLabels.enabled { realCommand.label = "steel run: \(steps) substeps" }
            try producer?.reserveRigidEncoding(into: command)
            let sampler = profileNextStep ? try SteelStageSampler(device: device) : nil
            profileNextStep = false
            var calibration = SteelStageSampler.Calibration()
            sampler?.begin(&calibration)
            func stageEncoder(_ label: String, _ step: Int) throws -> MTLComputeCommandEncoder {
                if let sampler, step == 0 {
                    let encoder = try sampler.makeStageEncoder(command, label)
                    producer?.useRigidSparseResources(on: encoder)
                    return encoder
                }
                let encoder = try computeEncoder(command)
                if SteelGPUDebugLabels.enabled { encoder.label = label }
                return encoder
            }
            func encodeMaskReset(_ mask: MTLBuffer, into encoder: MTLComputeCommandEncoder) {
                ops.encodeClear(
                    ops.templates + ops.history, mask: mask, worlds: model.worldCount,
                    stamp: solver.stepCounter, consumeMask: true, into: encoder)
            }
            var usedFullStepInRun = false
            do {
                guard let clear = command.makeBlitCommandEncoder() else {
                    throw SteelMetalRunError.commandEncoderUnavailable
                }
                var diagnostics = [solver.bRunDiagnostics, solver.bInvalidExternalContact]
                if let preparation { diagnostics.append(preparation.errors) }
                if let contactGuard {
                    diagnostics.append(contactGuard.diagnostics)
                    contactGuard.encodeClearCounts(into: clear)
                }
                // Clear the trailing sparse grow-demand word (0) and first-step slot (0xffffffff).
                let growWordOffset = model.worldCount * 4 * 4
                clear.fill(buffer: solver.bRowCount, range: growWordOffset..<(growWordOffset + 4), value: 0)
                clear.fill(buffer: solver.bRowCount, range: (growWordOffset + 4)..<(growWordOffset + 8), value: 0xff)
                if solver.usesCompactRows {
                    let compactOffset = (model.worldCount * 5 + 3) * 4
                    clear.fill(buffer: solver.bRowCount, range: compactOffset..<(compactOffset + 4), value: 0)
                }
                // Pipelined runs accumulate into the diagnostics the first of them cleared.
                if !unsyncedRuns {
                    for buffer in diagnostics { clear.fill(buffer: buffer, range: 0..<buffer.length, value: 0) }
                }
                clear.endEncoding()
            // Contacts are regenerated every `interval` substeps and must be
            // anticipated over that whole interval. Substeps in between reuse
            // them: the solver re-derives the witnesses from the body-local
            // points at the current poses (the normal keeps its world
            // direction) and keeps the prepared pair identities. A reset mask
            // can move a world inside the run, so it collides every substep.
            producer?.setRigidContactTimeStep(dt * Float(interval))
            var published = false
            var producerEncoded = false
            lastRunUsedSpecializedFullStep = false
            solver.lastStepUsedSpecializedDynamics = false
            solver.lastStepUsedSpecializedResponse = false
            solver.lastStepUsedSpecializedGsSolve = false
            let activeFullStep = solver.canUseSpecializedFullStep
                ? specializationHooks?.activeFullStepEncoder(
                    modelRevision: solver.modelRevision, options: solver.options)
                : nil
            var fusedFullStepHandled = false
            var resetEncodedForStartStep = false
            var skipPerStepFullStep = false
            if let activeFullStep,
               beforeStep == nil && afterStep == nil && afterReset == nil
            {
                if let resetMask {
                    let resets = try computeEncoder(command)
                    encodeMaskReset(resetMask, into: resets)
                    resets.endEncoding()
                    resetEncodedForStartStep = true
                }
                let remaining = steps - startStep
                let ctx = SteelMetalFullStepContext(
                    device: device,
                    state: state,
                    steps: remaining,
                    dt: dt,
                    startStep: startStep,
                    stepCounter: solver.stepCounter,
                    simulationTime: solver.simulationTime,
                    gravity: solver.gravityState.uniform,
                    hasWorldGravity: solver.gravityState.modeWord != 0,
                    worldGravity: solver.bModel["worldGravity"]!,
                    modelRevision: solver.modelRevision,
                    options: solver.options,
                    hasExternalProducer: producer != nil,
                    hasCallbacks: false,
                    positionLambda: solver.bPositionLambda,
                    maxRowsPerWorld: solver.capacity.maxRowsPerWorld)
                if try activeFullStep.encodeFullStep(into: command, context: ctx) {
                    fusedFullStepHandled = true
                    usedFullStepInRun = true
                    lastRunUsedSpecializedFullStep = true
                    solver.lastStepUsedSpecializedDynamics = false
                    solver.lastStepUsedSpecializedResponse = false
                    solver.lastStepUsedSpecializedGsSolve = false
                    solver.factorBufferZeroedForCompiled = false
                    solver.stepCounter += remaining
                    solver.simulationTime += Double(remaining) * Double(dt)
                    // Full-step encoders do not populate `bL`; force mass refresh if a later run falls back.
                    solver.massFactorTimeStep = nil
                } else {
                    // Avoid re-invoking a declining full-step hook on every remaining substep.
                    skipPerStepFullStep = true
                }
            }
            if !fusedFullStepHandled {
            for step in startStep..<steps {
                if let resetMask, !(step == startStep && resetEncodedForStartStep) {
                    let resets = try computeEncoder(command)
                    encodeMaskReset(resetMask, into: resets)
                    resets.endEncoding()
                }
                try beforeStep?(command, state, step)
                var stepHandledByFullStep = false
                if let activeFullStep, !skipPerStepFullStep {
                    let ctx = SteelMetalFullStepContext(
                        device: device,
                        state: state,
                        steps: 1,
                        dt: dt,
                        startStep: step,
                        stepCounter: solver.stepCounter,
                        simulationTime: solver.simulationTime,
                        gravity: solver.gravityState.uniform,
                        hasWorldGravity: solver.gravityState.modeWord != 0,
                        worldGravity: solver.bModel["worldGravity"]!,
                        modelRevision: solver.modelRevision,
                        options: solver.options,
                        hasExternalProducer: producer != nil,
                        hasCallbacks: beforeStep != nil || afterStep != nil || afterReset != nil,
                        positionLambda: solver.bPositionLambda,
                        maxRowsPerWorld: solver.capacity.maxRowsPerWorld)
                    if try activeFullStep.encodeFullStep(into: command, context: ctx) {
                        stepHandledByFullStep = true
                        usedFullStepInRun = true
                        lastRunUsedSpecializedFullStep = true
                        solver.lastStepUsedSpecializedDynamics = false
                        solver.lastStepUsedSpecializedResponse = false
                        solver.lastStepUsedSpecializedGsSolve = false
                        solver.factorBufferZeroedForCompiled = false
                        solver.massFactorTimeStep = nil
                        stepContacts = .primitives
                        recordedInterval?.index = 0
                    }
                }
                if !stepHandledByFullStep {
                let collides = producer != nil && (step + (recordedInterval?.index ?? 0)) % interval == 0
                if SteelGPUDebugLabels.enabled {
                    command.pushDebugGroup(
                        "substep \(step + 1)/\(steps)\(collides ? " · collision" : " · reused contacts")")
                }
                defer { if SteelGPUDebugLabels.enabled { command.popDebugGroup() } }
                var batch: RigidContactMetalBatch?
                if let producer, collides {
                    let poses = try stageEncoder("Steel publication", step)
                    publication.encode(into: poses, time: solver.simulationTime)
                    poses.endEncoding()
                    batch = try producer.encodeRigidContacts(into: command)
                    producerEncoded = true
                }
                var encoder = try stageEncoder(producer == nil ? "Steel dynamics" : "Steel preparation", step)
                do {
                    if let batch, let preparation {
                        try contactGuard?.encode(batch, into: encoder)
                        stepContacts = try preparation.encode(batch, into: encoder)
                        if sampler != nil, step == 0 {
                            encoder.endEncoding()
                            encoder = try stageEncoder("Steel dynamics", step)
                        }
                    }
                    let last = try solver.encodeStep(
                        encoder,
                        stageEncoder: sampler != nil && step == 0 ? { try? stageEncoder($0, step) } : nil,
                        dt: dt, refreshMass: resetMask != nil || solver.needsMassRefresh(dt: dt),
                        contactInterval: interval, reusesContacts: !collides && producer != nil,
                        posesPublished: collides,
                        publishesParentWrenches: step == steps - 1
                            || (afterStep != nil && (step + 1) % afterStepInterval == 0),
                        contacts: stepContacts)
                    last.endEncoding()
                } catch {
                    // Without a stage callback encodeStep retains this encoder.
                    // End it before discarding the unsubmitted command.
                    encoder.endEncoding()
                    solver.factorBufferZeroedForCompiled = false
                    throw error
                }
                solver.massFactorTimeStep = dt
                }
                solver.stepCounter += 1
                solver.simulationTime += Double(dt)
                published = false
                if (step + 1) % afterStepInterval == 0, afterStep != nil {
                    let poses = try computeEncoder(command)
                    encodePoses(into: poses)
                    poses.endEncoding()
                    published = true
                    try afterStep?(command, state, step)
                    if let afterReset, let resetMask {
                        let resets = try computeEncoder(command)
                        encodeMaskReset(resetMask, into: resets)
                        encodePoses(into: resets)
                        resets.endEncoding()
                        try afterReset(command, state, step)
                    }
                }
            }
            } // end if !fusedFullStepHandled
            if usedFullStepInRun {
                // Full-step encoders do not populate cached external contacts; force a fresh
                // collision pass if a subsequent run falls back inside a recorded interval.
                recordedInterval?.contacts = .primitives
                recordedInterval?.index = 0
            } else {
                recordedInterval?.contacts = stepContacts
                recordedInterval?.index += steps
            }
            if !published {
                let poses = try computeEncoder(command)
                encodePoses(into: poses)
                poses.endEncoding()
            }
            if !producerEncoded {
                try producer?.cancelRigidEncoding(command)
            }
        } catch {
            try producer?.cancelRigidEncoding(command)
            solver.stepCounter = oldCounter + startStep
            solver.simulationTime = oldTime + Double(startStep) * Double(dt)
            solver.massFactorTimeStep = startStep == 0 ? oldFactorTimeStep : dt
            if startStep == 0 { solver.pendingMassWorlds = oldPendingMassWorlds }
            throw error  // unsubmitted command is discarded; state/history unchanged
        }
        if let completionEvent { realCommand.encodeSignalEvent(completionEvent, value: UInt64(solver.stepCounter)) }
        command.commit()
        if usedFullStepInRun {
            pendingFullStepFinitenessCheck = true
        }
        if !blocking {
            inFlight.append(command)
            unsyncedRuns = true
            if hasSparseHeadroom {
                pendingSparseRun = PendingSparseRun(
                    steps: steps, dt: dt, resetMask: resetMask,
                    afterStepInterval: afterStepInterval, oldCounter: oldCounter,
                    oldTime: oldTime, oldFactorTimeStep: oldFactorTimeStep,
                    oldPendingMassWorlds: oldPendingMassWorlds,
                    oldRecordedIndex: oldRecordedIndex)
            }
            return
        }
        command.waitUntilCompleted()
        sampler?.end(&calibration)
        do {
            try finish(command)
            if let dispatchProfiler { lastDispatchProfile = try dispatchProfiler.resolve() }
            if let sampler {
                var stages: [String: Double] = [:]
                var sum = 0.0
                for (label, seconds) in try sampler.resolve(total: lastGPUTime, calibration: calibration) {
                    stages[label, default: 0] += seconds * 1000
                    sum += seconds
                }
                stages["other"] = max(lastGPUTime - sum, 0) * 1000
                lastStageTimings = stages
            }
            } catch {
                failure = error
                throw error
            }
            if try checkAndGrowSparseCapacity() {
                if let firstIdx = solver.sparseGrowFirstStepIndex() {
                    startStep = max(startStep, min(steps, firstIdx - oldCounter - 1))
                }
                recordedInterval?.index = oldRecordedIndex + startStep
                continue
            }
            break
        }
        running = false  // the autoReset policy issues its own command
        try completeRuns()
    }

    /// Read the per-world diagnostics of the completed run and apply the policy.
    private func applyFailurePolicy() throws {
        let status = solver.bRunDiagnostics.contents().assumingMemoryBound(to: UInt32.self)
        let contacts = contactGuard?.read()
        lastRunContactPairDemand = contacts?.map(\.demand) ?? []
        lastRunFailures = (0..<model.worldCount).compactMap { w in
            let demanded = Int(status[w * 4]), emitted = Int(status[w * 4 + 1])
            let nonFinite = status[w * 4 + 2] != 0
            let contactBits = contacts?[w].bits ?? 0
            guard demanded > emitted || nonFinite || contactBits != 0 else { return nil }
            return SteelResidentWorldFailure(
                world: w, rowsDemanded: demanded, rowsEmitted: emitted, nonFinite: nonFinite,
                contactPairsDemanded: contacts?[w].demand ?? 0,
                contactPairCapacityExceeded: contactBits & SteelResidentContactGuard.pairCapacityBit != 0,
                producerFailure: contactBits & SteelResidentContactGuard.producerFailureBit != 0)
        }
        for failure in lastRunFailures where failure.rowCapacityExceeded || failure.contactsIncomplete {
            if stickyLegacyCapacity.isEmpty { stickyLegacyCapacity = .init(repeating: 0, count: model.worldCount + 1) }
            stickyLegacyCapacity[failure.world] |= 8
        }
        let deferCapacityErrors = solver.capacity.constraintFamilies != nil && solver.articulatedTorsionK == nil
        let failures = deferCapacityErrors
            ? lastRunFailures.filter(\.nonFinite) : lastRunFailures
        guard !failures.isEmpty else { return }
        let worlds = failures.map(\.world)
        switch failurePolicy {
        case .strict:
            for w in worlds { failed[w] = true }
            if !deferCapacityErrors && failures.contains(where: \.rowCapacityExceeded) {
                throw SteelMetalRunError.rowCapacityExceeded(
                    (0..<model.worldCount).map { w in
                        SteelRowCapacityUsage(
                            capacity: solver.capacity.maxRowsPerWorld,
                            demanded: Int(status[w * 4]), emitted: Int(status[w * 4 + 1]))
                    })
            }
            let contactFailures = failures.filter(\.contactsIncomplete)
            if !deferCapacityErrors && !contactFailures.isEmpty {
                throw SteelResidentError.contactsIncomplete(contactFailures)
            }
            throw SteelMetalRunError.nonFiniteState(worlds: worlds)
        case .isolate:
            for w in worlds { failed[w] = true }
        case .autoReset:
            try reset(worlds: worlds)
        }
    }

    /// Constraint rows each world demanded: in the last substep of the last
    /// run, or the overflowing demand when a world exceeded its row capacity
    /// during the run, whichever is larger.
    public var lastRunRowDemand: [Int] {
        let status = solver.bRunDiagnostics.contents().assumingMemoryBound(to: UInt32.self)
        return solver.rowCapacityUsage.enumerated().map { w, usage in max(usage.demanded, Int(status[w * 4])) }
    }

    /// Number of sleeping articulations after a completed run.
    /// Body flags in world-major order after the last submitted step completes.
    public func bodyAwake() throws -> [Bool] {
        try synchronize()
        return solver.bodyAwake
    }

    /// Activate or deactivate articulations at runtime without rebuilding pipelines.
    public func setArticulationActivity(_ active: [Bool]) throws {
        try checkUsable("articulation activity update")
        try synchronize()
        try solver.setArticulationActivity(active)
    }

    /// Activate or deactivate a single body at runtime without rebuilding pipelines.
    public func setBodyActive(_ body: Int, active: Bool) throws {
        try checkUsable("body activity update")
        try synchronize()
        try solver.setBodyActive(body, active: active)
    }

    public var sleepingArticulationCount: Int { solver.sleepingArticulationCount }

    /// Closures broken so far (all worlds).
    public var brokenClosureCount: Int { solver.brokenClosureCount }

    /// Replace the controls of every world (drive targets and applied
    /// forces) from a host state; q, qd and history are untouched. The same
    /// as writing `state.controls` directly between calls.
    public func uploadControls(_ state: SteelState) throws {
        try checkUsable("control upload")
        try state.validateInput(for: model)
        solver.uploadControls(state)
    }

    public func download(into state: inout SteelState) throws {
        try checkUsable("host read during resident run")
        try state.validateInput(for: model)
        solver.download(into: &state)
    }

    /// Recovery and reinitialization boundary: replaces q, qd and controls of
    /// every world, makes q/qd every world's reset template, and clears all
    /// history, failures and the step counter. Never imports a host adapter's
    /// identity table into the resident domain.
    ///
    /// Reduced bodies return to their configured initial states. Use
    /// `writeState` for rigid state updates within selected worlds or
    /// `restore` to recover a saved rigid and reduced state.
    public func upload(_ state: SteelState) throws {
        guard !running else { throw SteelResidentError.reentrant("host upload during resident run") }
        // Recovery: wait for queued runs and drop their outcome.
        for command in inFlight { command.waitUntilCompleted() }
        inFlight = []
        unsyncedRuns = false
        pendingFullStepFinitenessCheck = false
        pendingSparseRun = nil
        try solver.uploadChecked(state, resetSolverHistory: true)
        preparation?.resetHistory()
        for (source, target) in [(solver.bQ, resetQ), (solver.bQd, resetQd)] {
            target.contents().copyMemory(from: source.contents(), byteCount: source.length)
        }
        failure = nil
        failed = Array(repeating: false, count: model.worldCount)
        lastRunFailures = []
        try clearAllHistory()
    }

    /// One world's rows after the last run, expanded densely (`SteelMetalSolver.debugSnapshot`).
    public func debugSnapshot(world: Int = 0) -> SteelDebugSnapshot { solver.debugSnapshot(world: world) }

    /// `SteelMetalSolver.residentSolveGroupPeak`.
    public var residentSolveGroupPeak: Int { solver.residentSolveGroupPeak }

    // MARK: - Multi-bucket shared command buffer encoding (SteelBatchedResidentSolver)

    package struct BatchRunSnapshot {
        let oldCounter: Int
        let oldTime: Double
        let oldFactorTimeStep: Float?
        let oldPendingMassWorlds: Set<Int>
        let contactInterval: Int
        var stepContacts: SteelStepContacts = .primitives
        var nextStep: Int = 0
    }

    package var bucketHasProducer: Bool { producer != nil }
    package var bucketProducer: RigidContactMetalProducer? { producer }
    package var bucketHasSparseHeadroom: Bool { hasSparseHeadroom }

    package func bucketEnsureFullSparseCapacity() throws {
        try ensureFullSparseCapacityForRun()
    }

    package func bucketPrepareRun(steps: Int, dt: Float, resetMask: MTLBuffer?) throws -> BatchRunSnapshot {
        try checkUsable("batched resident run", synchronizing: true)
        try steelValidateTimeStep(dt)
        if failurePolicy == .strict, failed.contains(true) {
            throw SteelResidentError.failedWorlds(failedWorlds)
        }
        let canReuse = resetMask == nil && producer != nil && solver.model.kinematicRotations.isEmpty
            && !options.sleepEnabled
        let interval = canReuse ? contactCadence.interval(steps: steps) : 1
        if interval > 1 { try solver.prepareContactReuse() }
        return BatchRunSnapshot(
            oldCounter: solver.stepCounter,
            oldTime: solver.simulationTime,
            oldFactorTimeStep: solver.massFactorTimeStep,
            oldPendingMassWorlds: solver.pendingMassWorlds,
            contactInterval: interval)
    }

    package func bucketBeginAttempt(
        snapshot: BatchRunSnapshot, dt: Float, into command: MTLCommandBuffer
    ) throws {
        let startStep = snapshot.nextStep
        solver.stepCounter = snapshot.oldCounter + startStep
        solver.simulationTime = snapshot.oldTime + Double(startStep) * Double(dt)
        solver.massFactorTimeStep = startStep == 0 ? snapshot.oldFactorTimeStep : dt
        if startStep == 0 { solver.pendingMassWorlds = snapshot.oldPendingMassWorlds }
        solver.producerHasSparseHeadroom = producer?.hasRigidSparseHeadroom ?? false
        try producer?.reserveRigidEncoding(into: command)
        producer?.setRigidContactTimeStep(dt * Float(snapshot.contactInterval))
    }

    package func bucketEncodeClearDiagnostics(
        into clear: MTLBlitCommandEncoder,
        clearRunDiagnostics: Bool = true
    ) {
        let growWordOffset = model.worldCount * 4 * 4
        clear.fill(buffer: solver.bRowCount, range: growWordOffset..<(growWordOffset + 4), value: 0)
        clear.fill(buffer: solver.bRowCount, range: (growWordOffset + 4)..<(growWordOffset + 8), value: 0xff)
        if solver.usesCompactRows {
            let compactOffset = (model.worldCount * 5 + 3) * 4
            clear.fill(buffer: solver.bRowCount, range: compactOffset..<(compactOffset + 4), value: 0)
        }
        guard clearRunDiagnostics else { return }
        var diagnostics = [solver.bRunDiagnostics, solver.bInvalidExternalContact]
        if let preparation { diagnostics.append(preparation.errors) }
        if let contactGuard {
            diagnostics.append(contactGuard.diagnostics)
            contactGuard.encodeClearCounts(into: clear)
        }
        for buffer in diagnostics { clear.fill(buffer: buffer, range: 0..<buffer.length, value: 0) }
    }

    package func bucketEncodeResetClear(_ mask: MTLBuffer, into encoder: MTLComputeCommandEncoder) {
        ops.encodeClear(
            ops.templates + ops.history, mask: mask, worlds: model.worldCount,
            stamp: solver.stepCounter, consumeMask: false, into: encoder)
    }

    package func bucketEncodeResetConsume(_ mask: MTLBuffer, into encoder: MTLComputeCommandEncoder) {
        var header = SIMD4<UInt32>(UInt32(model.worldCount), 0, 0, 0)
        encoder.setComputePipelineState(ops.consume)
        encoder.setBytes(&header, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 0)
        encoder.setBuffer(mask, offset: 0, index: 2)
        encoder.dispatchThreads(
            MTLSize(width: max(model.worldCount, 1), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(ops.consume.maxTotalThreadsPerThreadgroup, max(model.worldCount, 1)), height: 1, depth: 1))
    }

    package func bucketEncodeMotionPublication(into encoder: MTLComputeCommandEncoder) {
        publication.encode(into: encoder, time: solver.simulationTime)
    }

    package func bucketEncodeCollision(into command: MTLCommandBuffer) throws -> RigidContactMetalBatch? {
        try producer?.encodeRigidContacts(into: command)
    }

    package func bucketUseSparseResources(on encoder: MTLComputeCommandEncoder) {
        solver.useSparseResources(on: encoder)
        producer?.useRigidSparseResources(on: encoder)
    }

    package func bucketEncodeSolveSubstep(
        into encoder: MTLComputeCommandEncoder,
        batch: RigidContactMetalBatch?,
        dt: Float,
        step: Int,
        totalSteps: Int,
        hasResetMask: Bool,
        collides: Bool,
        publishesParentWrenches: Bool? = nil,
        snapshot: inout BatchRunSnapshot
    ) throws {
        if let batch, let preparation {
            try contactGuard?.encode(batch, into: encoder)
            snapshot.stepContacts = try preparation.encode(batch, into: encoder)
        }
        _ = try solver.encodeStep(
            encoder,
            stageEncoder: nil,
            dt: dt,
            refreshMass: hasResetMask || solver.needsMassRefresh(dt: dt),
            contactInterval: snapshot.contactInterval,
            reusesContacts: !collides && producer != nil,
            posesPublished: collides,
            publishesParentWrenches: publishesParentWrenches ?? (step == totalSteps - 1),
            contacts: snapshot.stepContacts)
        solver.massFactorTimeStep = dt
        solver.stepCounter += 1
        solver.simulationTime += Double(dt)
    }

    package func bucketEncodePublishPoses(into encoder: MTLComputeCommandEncoder) {
        encodePoses(into: encoder)
    }

    package func bucketEncodePublishWorldPoses(into encoder: MTLComputeCommandEncoder) {
        publication.encode(into: encoder, time: solver.simulationTime,
            localPoses: producer == nil ? nil : (bodyPositions, bodyRotations))
    }

    package func bucketEncodePublishLinkRotations(into encoder: MTLComputeCommandEncoder) {
        var shape = SIMD2<UInt32>(UInt32(model.bodyCount), linkFrames == nil ? 0 : 1)
        encoder.setComputePipelineState(solver.publishLinkRotations)
        encoder.setBuffer(bodyRotations, offset: 0, index: 0)
        encoder.setBuffer(linkFrames ?? bodyRotations, offset: 0, index: 1)
        encoder.setBuffer(linkRotations, offset: 0, index: 2)
        encoder.setBytes(&shape, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 3)
        solver.dispatch(encoder, solver.publishLinkRotations, threads: model.bodyCount)
    }

    package func bucketCancelAttempt(snapshot: BatchRunSnapshot, dt: Float, command: MTLCommandBuffer) {
        try? producer?.cancelRigidEncoding(command)
        let done = snapshot.nextStep
        solver.stepCounter = snapshot.oldCounter + done
        solver.simulationTime = snapshot.oldTime + Double(done) * Double(dt)
        solver.massFactorTimeStep = done == 0 ? snapshot.oldFactorTimeStep : dt
        if done == 0 { solver.pendingMassWorlds = snapshot.oldPendingMassWorlds }
    }

    package func bucketCheckSparseGrowAfterCommand(
        snapshot: inout BatchRunSnapshot, totalSteps: Int
    ) throws -> Bool {
        if try checkAndGrowSparseCapacity() {
            if let firstIdx = solver.sparseGrowFirstStepIndex() {
                snapshot.nextStep = max(snapshot.nextStep, min(totalSteps, firstIdx - snapshot.oldCounter - 1))
            }
            return true
        }
        snapshot.nextStep = totalSteps
        return false
    }

    package func bucketFinishRun(gpuSeconds: Double) throws {
        lastGPUTime = gpuSeconds
        try completeRuns()
    }
}

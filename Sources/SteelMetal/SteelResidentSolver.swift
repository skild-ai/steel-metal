import Foundation
import Metal
import simd
import SteelCore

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
///   `bodyPositions` and `bodyRotations` are the forward kinematics of
///   `coordinates`. When a run throws, q and qd hold
///   what the GPU produced (the failed state of a failed run).
public struct SteelResidentState {
    public let coordinates, velocities, controls, bodyTransforms: MTLBuffer
    public let bodyPositions, bodyRotations: MTLBuffer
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
    public private(set) var options: SteelOptions

    public func updateStepSettings(_ update: SteelRuntimeSettings) throws {
        var changed = options
        try update.apply(to: &changed)
        try synchronize()
        options = changed
        solver.options = changed
    }
    public func contactMatchReport() throws -> SteelContactMatchReport {
        try synchronize()
        guard let matcher = solver.contactMatcher else { throw SteelConfigurationError.unsupported("contact matching is disabled") }
        return matcher.report()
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
    var capturedCapacity: (MTLBuffer, MTLCommandBuffer)?
    var checkedCapacitySnapshot = false
    var capacityAfterReset: [UInt32]?
    var stickyLegacyCapacity: [UInt32] = []
    private var constraintWarnings = SteelConstraintWarnings()
    public var warnConstraintOverflow: Bool {
        get { constraintWarnings.enabled }
        set { constraintWarnings.enabled = newValue }
    }
    /// Publishes motion to the producer (or, built-in, the body poses).
    private let publication: SteelDeviceMotionPublication
    private let bodyPositions, bodyRotations: MTLBuffer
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
    /// Non-blocking runs (`waitUntilCompleted: false`) submitted and not yet
    /// waited for, oldest first.
    private var inFlight: [MTLCommandBuffer] = []
    /// Non-blocking runs whose diagnostics have not been read: they share one
    /// diagnostics buffer, cleared by the first of them.
    private var unsyncedRuns = false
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
            articulatedContactResponse: configuration.articulatedContactResponse,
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
            articulatedContactResponse: configuration.articulatedContactResponse,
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
            articulatedContactResponse: articulatedContactResponse, failurePolicy: failurePolicy)
    }

    private init(
        model: SteelModel, initialState: SteelState, producer: RigidContactMetalProducer?,
        bodyTargets: [Int]?, worldOrigins: [F3]?, options: SteelOptions, capacity: SteelCapacity,
        device: MTLDevice,
        articulatedContactResponse: SteelArticulatedContactResponse,
        failurePolicy: SteelResidentFailurePolicy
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
        constraintWarnings.enabled = capacity.constraintFamilies?.warnConstraintOverflow ?? true
        solver = try SteelMetalSolver(
            model: model, options: options, capacity: capacity, device: device,
            contactStorage: producer == nil ? .compatible : .externalOnly,
            articulatedContactResponse: articulatedContactResponse)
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
        SteelResidentState(
            coordinates: solver.bQ, velocities: solver.bQd, controls: solver.bControls,
            bodyTransforms: solver.bBodyQ, bodyPositions: bodyPositions, bodyRotations: bodyRotations,
            resetCoordinates: resetQ, resetVelocities: resetQd,
            coordinatesPerWorld: model.coordCount / model.worldCount,
            dofsPerWorld: model.dofCount / model.worldCount,
            bodiesPerWorld: model.bodyCount / model.worldCount, worldCount: model.worldCount)
    }

    /// Stable, writable float32 view of world-frame force xyz and torque xyz at each body COM.
    /// The view is world-major with six floats per body. Observe the ownership rules for controls.
    public func bodyWrenchControl() -> (buffer: MTLBuffer, offset: Int) {
        solver.readsBodyWrenches = true
        return (solver.bControls, 3 * model.dofCount * MemoryLayout<Float>.stride)
    }

    /// A local collision shape's live material. Slot zero selects a body's first collider. Body
    /// -1 selects static colliders (the built-in ground comes first). Unspecified fields persist.
    public func updateShapeMaterial(body: Int, slot: Int = 0, world: Int? = nil,
                                    friction: Float? = nil, restitution: Float? = nil) throws {
        try updateShapeMaterial(body: body, slot: slot, world: world, update: .init(friction: friction, restitution: restitution))
    }

    public func updateShapeMaterial(body: Int, slot: Int = 0, world: Int? = nil, update: SteelShapeMaterialUpdate) throws {
        try checkUsable("shape material update")
        try update.validate()
        let worlds = world.map { Set([$0]) } ?? Set(0..<model.worldCount)
        guard body >= -1, body < model.bodyCount / model.worldCount,
              worlds.allSatisfy({ (0..<model.worldCount).contains($0) }) else {
            throw SteelConfigurationError.unsupported("invalid body or world for shape material")
        }
        if let producer {
            guard let editor = producer as? RigidContactMaterialEditing else {
                throw SteelConfigurationError.unsupported("this collision producer has no live material input")
            }
            let shapes = try model.externalMaterialShapes(body: body, slot: slot)
            try solver.editExternalShapeMaterial(body: body, shapes: shapes, worlds: worlds, update: update) {
                try editor.setRigidContactMaterial(shapes: shapes, worlds: world.map { Set([$0]) },
                                                   friction: update.friction, restitution: update.restitution)
            }
            solver.invalidateContactMaterial(worlds: worlds, body: body)
        } else {
            try solver.updateShapeMaterial(body: body, slot: slot, world: world, update: update)
        }
    }

    /// Update one collider's owner-local pose or adopt another collider's live geometry.
    /// Body -1 selects static shapes, whose pose is given in that world's frame.
    public func updateShapeGeometry(body: Int, slot: Int = 0, pose: Transform? = nil, sourceBody: Int? = nil,
                                    sourceSlot: Int = 0, world: Int? = nil, gap: Float? = nil, margin: Float? = nil) throws {
        try checkUsable("shape geometry update")
        guard [gap, margin].compactMap({ $0 }).allSatisfy({ $0.isFinite && abs($0) <= .greatestFiniteMagnitude / 4 }) else {
            throw SteelConfigurationError.unsupported("shape gap and surface margin must be finite and representable")
        }
        let worlds = world.map { Set([$0]) } ?? Set(0..<model.worldCount)
        let count = model.bodyCount / model.worldCount
        guard body >= -1, body < count, sourceBody.map({ $0 >= -1 && $0 < count }) != false,
              worlds.allSatisfy({ (0..<model.worldCount).contains($0) }) else {
            throw SteelConfigurationError.unsupported("invalid body or world for shape geometry")
        }
        guard let editor = producer as? RigidContactGeometryEditing else {
            throw SteelConfigurationError.unsupported("this collision producer has no live geometry input")
        }
        let shapes = try model.externalMaterialShapes(body: body, slot: slot).sorted()
        let donor = try sourceBody.map { try model.externalMaterialShapes(body: $0, slot: sourceSlot).sorted() } ?? shapes
        guard !shapes.isEmpty, donor.count == shapes.count else {
            throw SteelConfigurationError.unsupported("different terrain leaf counts require rebuilding the collision topology")
        }
        let shapeSet = Set(shapes)
        var changedWorlds = worlds
        func apply(_ edits: [RigidContactGeometryEdit]) throws {
            changedWorlds = try editor.setRigidContactGeometryReportingChanges(edits, worlds: world.map { Set([$0]) }) ?? worlds
        }
        func publish() throws {
            if pose == nil && sourceBody == nil {
                let edits = shapes.map { RigidContactGeometryEdit(shape: $0, source: nil, world: nil, pose: nil,
                                                                  staticPose: body < 0, gap: gap, margin: margin) }
                try apply(edits)
                return
            }
            if shapes.count == 1 {
                try apply([.init(shape: shapes[0], source: sourceBody == nil ? nil : donor[0], world: nil, pose: pose,
                                 staticPose: body < 0, gap: gap, margin: margin)])
            } else {
                guard let table = solver.bModel["terrainGrids"] else {
                    throw SteelConfigurationError.unsupported("a terrain edit needs its source grid and a pose or donor")
                }
                let perWorld = 4 * model.contactTerrainGrids.count, oldStride = Int(solver.terrainGridWorldStride)
                let separate = world != nil && model.worldCount > 1 || oldStride > 0
                let newStride = separate ? perWorld : 0
                var updated = table
                if separate && oldStride == 0 {
                    guard let full = device.makeBuffer(length: model.worldCount * perWorld * 16, options: .storageModeShared) else {
                        throw SteelConfigurationError.unsupported("cannot allocate per-world terrain grids")
                    }
                    for w in 0..<model.worldCount {
                        (full.contents() + w * perWorld * 16).copyMemory(from: table.contents(), byteCount: perWorld * 16)
                    }
                    updated = full
                }
                let records = table.contents().assumingMemoryBound(to: SIMD4<Float>.self)
                var edits: [RigidContactGeometryEdit] = []
                var changes: [(Int, SIMD4<Float>)] = []
                var gridChanges = Set<Int>()
                for w in worlds.sorted() {
                    let base = w * oldStride
                    func frame(_ shape: Int) -> Transform {
                        let p = records[base + 4 * shape]
                        return Transform(position: F3(p.x, p.y, p.z), rotation: Quat(vector: records[base + 4 * shape + 1]))
                    }
                    let dstFrame = pose ?? frame(shapes[0]), srcFrame = frame(donor[0])
                    for (dst, src) in zip(shapes, donor) {
                        let index = w * newStride + 4 * dst
                        edits.append(.init(shape: dst, source: sourceBody == nil ? nil : src, world: w, pose: dstFrame,
                                           staticPose: body < 0, donorFrame: srcFrame, donorStatic: (sourceBody ?? body) < 0, gap: gap, margin: margin))
                        let old = base + 4 * dst
                        let values = [SIMD4(dstFrame.position, records[old].w), dstFrame.rotation.vector,
                                      records[base + 4 * src + 2], records[base + 4 * src + 3]]
                        for (offset, value) in values.enumerated() where records[old + offset] != value {
                            if offset == 1 && records[old + offset] == -value { continue }
                            gridChanges.insert(w)
                            if separate || w == 0 { changes.append((index + offset, value)) }
                        }
                    }
                }
                try apply(edits)
                changedWorlds.formUnion(gridChanges)
                let out = updated.contents().assumingMemoryBound(to: SIMD4<Float>.self)
                for (index, value) in changes { out[index] = value }
                solver.bModel["terrainGrids"] = updated
                solver.terrainGridWorldStride = UInt32(newStride)
            }
        }
        if let gap {
            var update = SteelShapeMaterialUpdate()
            update.liveGenerationGap = gap
            try solver.editExternalShapeMaterial(body: body, shapes: shapeSet, worlds: worlds, update: update, applyProducer: publish)
        } else {
            try publish()
        }
        guard !changedWorlds.isEmpty else { return }
        preparation?.invalidateGeometry(shapes: shapeSet, worlds: changedWorlds)
        guard options.sleepEnabled else { return }
        // A moving or expanding support may reach an island absent from the last contact stream.
        var bodies: [Int] = []
        for w in changedWorlds {
            let first = w * count
            if body < 0 || model.bodyMotionParameters[first + body].w != 0 || !solver.bodyHasResponseDof[first + body] {
                bodies.append(contentsOf: first..<(first + count))
            } else {
                bodies.append(first + body)
            }
        }
        solver.wake(bodies: bodies, holdSteps: 1)
    }

    public func setBodyPrescribed(_ bodies: [Int], prescribed: Bool) throws {
        try checkUsable("body prescription update")
        try solver.setBodyPrescribed(bodies, prescribed: prescribed)
        contactGuard?.updateResponse(solver.bodyHasResponseDof)
        preparation?.updateResponse(solver.bodyHasResponseDof)
    }

    public func updateBodyMotion(_ bodies: [Int], _ update: SteelBodyMotionUpdate) throws {
        try checkUsable("body motion update")
        try solver.updateBodyMotion(bodies, update)
    }

    public func setBodyGravity(_ bodies: [Int], enabled: Bool) throws {
        try checkUsable("body gravity flag update")
        try solver.setBodyGravity(bodies, enabled: enabled)
    }

    public func updateLinkFrames(_ bodies: [Int], _ update: SteelLinkFrameUpdate) throws {
        try checkUsable("link frame update")
        try solver.updateLinkFrames(bodies, update)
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

    public func setBodyInertia(_ bodies: [Int], mass: Float, tensor: simd_float3x3) throws {
        try checkUsable("body inertia update")
        try solver.setBodyInertia(bodies, mass: mass, tensor: tensor)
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

    /// Wait for in-flight steps before editing a compiled scalar mimic row.
    public func updateMimic(
        _ index: Int, offset: Float? = nil, scale: Float? = nil, enabled: Bool? = nil
    ) throws {
        try checkUsable("update mimic")
        try solver.updateMimic(index, offset: offset, scale: scale, enabled: enabled)
    }

    /// Wait for in-flight steps before editing a compiled loop closure.
    public func updateLoopClosure(
        _ index: Int, enabled: Bool? = nil, parentAnchor: F3? = nil, childAnchor: F3? = nil,
        parentHingeAxis: F3? = nil, childHingeAxis: F3? = nil, restRotation: Quat? = nil
    ) throws {
        try checkUsable("update loop closure")
        try solver.updateLoopClosure(
            index, enabled: enabled, parentAnchor: parentAnchor, childAnchor: childAnchor,
            parentHingeAxis: parentHingeAxis, childHingeAxis: childHingeAxis, restRotation: restRotation)
    }

    /// Producer checks and the failure policy for the runs since the
    /// diagnostics were last cleared.
    private func completeRuns() throws {
        if let preparation {
            let errorBits = preparation.errors.contents().assumingMemoryBound(to: UInt32.self).pointee
            if errorBits & 16 != 0 { stickyLegacyCapacity = .init(repeating: 8, count: model.worldCount + 1) }
            let fatal = solver.capacity.constraintFamilies == nil || solver.articulatedTorsionK != nil ? errorBits : errorBits & ~UInt32(16)
            guard fatal == 0 else {
                failure = SteelMetalRunError.invalidContactBuffers(
                    "resident contact preparation failed (bits \(errorBits): "
                        + "\(producer?.rigidContactFailure().map { "\($0)" } ?? preparation.producerFailure)); restore state"
                )
                throw failure!
            }
            let invalid = Int(solver.bInvalidExternalContact.contents().assumingMemoryBound(to: UInt32.self).pointee)
            guard invalid == 0 else {
                failure = SteelMetalRunError.invalidDeviceContacts(invalid)
                throw failure!
            }
        }
        try solver.checkTorsionStatus()
        try applyFailurePolicy()
        if solver.capacity.constraintFamilies != nil && constraintWarnings.pending {
            constraintWarnings.report(liveConstraintFlags())
        }
    }

    /// One synchronous command outside a run: reserve the producer, encode,
    /// commit, wait and check completion.
    private func submit(_ encode: (MTLCommandBuffer) throws -> Void) throws {
        guard let command = solver.queue.makeCommandBuffer() else { throw SteelMetalRunError.commandBufferUnavailable }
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
    }

    private func computeEncoder(_ command: MTLCommandBuffer) throws -> MTLComputeCommandEncoder {
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw SteelMetalRunError.commandEncoderUnavailable
        }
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
        // Every step refreshes the factor at the default interval; a longer
        // interval refreshes all worlds at the next step (Newton's rule).
        if options.massMatrixInterval > 1 { solver.invalidateMassMatrix() }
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
    /// contacts, row impulses, closure fracture, integrator step
    /// control) and leave every state alone (Conformance/RESET.md).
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
        if options.massMatrixInterval > 1 { solver.invalidateMassMatrix() }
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
                    target: segment.buffer.gpuAddress, source: source.buffer.gpuAddress,
                    targetBase: UInt32(segment.base), targetStride: UInt32(segment.stride),
                    sourceBase: base, sourceStride: width, width: width,
                    kind: SteelResidentSegment.Kind.raw.rawValue, record: 0, field: 0, aux: 0, pad: 0))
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

    // MARK: - Branching and snapshots

    private func carriedSegments(_ what: String) throws -> [SteelResidentSegment] {
        var segments = ops.state + ops.carried
        if let matcher = solver.contactMatcher, ops.matchStride > 0 {
            let width = ops.matchStride * SteelContactMatcher.words
            for frame in [matcher.current, 1 - matcher.current] {
                segments.append(SteelResidentSegment(name: "geometric contact samples", buffer: matcher.frames[frame],
                                                     base: 0, stride: width, width: width))
            }
        }
        return segments
    }

    /// Copy the complete state of `source` (q, qd and all solver history) to
    /// every world in `targets` on the GPU: under the same controls, each
    /// target then steps bitwise as `source` does. A target equal to `source`
    /// is left as is. Controls and reset templates are not copied; a failed
    /// source makes its targets failed.
    public func branch(from source: Int, to targets: [Int]) throws {
        try checkUsable("branch")
        let segments = try carriedSegments("branching")
        try checkWorlds([source], "branch source")
        try checkWorlds(targets, "branch targets")
        let targets = targets.filter { $0 != source }
        guard !targets.isEmpty else { return }
        let sources = try indexBuffer(Array(repeating: source, count: targets.count), "branch source")
        let destinations = try indexBuffer(targets, "branch targets")
        try submit { command in
            let encoder = try computeEncoder(command)
            ops.encodeCopy(
                ops.worldToWorld(segments), buffers: segments.map(\.buffer), rows: targets.count,
                sourceWorlds: sources, targetWorlds: destinations, delta: 0, into: encoder)
            solver.contactMatcher?.reindex(worldStride: ops.matchStride, into: encoder)
            encodePoses(into: encoder)
            encoder.endEncoding()
        }
        solver.invalidateObservations(worlds: targets)
        for w in targets { failed[w] = failed[source] }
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
                ops.toCompact(segments, buffers), buffers: segments.map(\.buffer) + buffers,
                rows: worlds.count, sourceWorlds: sources, targetWorlds: rows, delta: 0, into: encoder)
            encoder.endEncoding()
        }
        return SteelResidentSnapshot(
            worlds: worlds, step: solver.stepCounter, time: solver.simulationTime, owner: ObjectIdentifier(self),
            buffers: buffers, failed: worlds.map { failed[$0] })
    }

    /// Write a snapshot back: row i into `worlds[i]` (default: the worlds it
    /// was taken from). A one-world snapshot may be restored into any number
    /// of worlds. History stamps are shifted by the steps taken since the
    /// capture, so a restored world replays bitwise what followed the
    /// snapshot. With `massMatrixInterval > 1` that holds only when the shift
    /// is a multiple of the interval; otherwise every world refreshes its mass
    /// factor at the next step.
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
        try submit { command in
            let encoder = try computeEncoder(command)
            ops.encodeCopy(
                ops.fromCompact(segments, snapshot.buffers),
                buffers: segments.map(\.buffer) + snapshot.buffers, rows: targets.count,
                sourceWorlds: sources, targetWorlds: destinations, delta: delta, into: encoder)
            solver.contactMatcher?.reindex(worldStride: ops.matchStride, into: encoder)
            encodePoses(into: encoder, time: restoreTime)
            encoder.endEncoding()
        }
        solver.simulationTime = restoreTime
        solver.invalidateObservations(worlds: targets)
        for (w, row) in zip(targets, rows) { failed[w] = snapshot.failed[row] }
        let interval = max(options.massMatrixInterval, 1)
        if interval > 1 && delta % interval != 0 { solver.invalidateMassMatrix() }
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
        running = true
        defer { running = false }
        guard let realCommand = solver.queue.makeCommandBuffer() else {
            throw SteelMetalRunError.commandBufferUnavailable
        }
        let dispatchProfiler = profileDispatchesNextRun ? try SteelDispatchProfiler(device: device) : nil
        profileDispatchesNextRun = false
        let command = dispatchProfiler?.wrap(realCommand) ?? realCommand
        if SteelGPUDebugLabels.enabled { realCommand.label = "steel run: \(steps) substeps" }
        try producer?.reserveRigidEncoding(into: command)
        let oldCounter = solver.stepCounter, oldFactorTimeStep = solver.massFactorTimeStep
        let oldTime = solver.simulationTime
        let state = self.state
        let sampler = profileNextStep ? try SteelStageSampler(device: device) : nil
        profileNextStep = false
        var calibration = SteelStageSampler.Calibration()
        sampler?.begin(&calibration)
        func stageEncoder(_ label: String, _ step: Int) throws -> MTLComputeCommandEncoder {
            if let sampler, step == 0 { return try sampler.makeStageEncoder(command, label) }
            let encoder = try computeEncoder(command)
            if SteelGPUDebugLabels.enabled { encoder.label = label }
            return encoder
        }
        func encodeMaskReset(_ mask: MTLBuffer, into encoder: MTLComputeCommandEncoder) {
            ops.encodeClear(
                ops.templates + ops.history, mask: mask, worlds: model.worldCount,
                stamp: solver.stepCounter, consumeMask: true, into: encoder)
        }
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
            let canReuse = resetMask == nil && producer != nil && solver.model.kinematicRotations.isEmpty
                && !options.sleepEnabled
            let interval = canReuse ? contactCadence.interval(steps: steps) : 1
            if interval > 1 { try solver.prepareContactReuse() }
            producer?.setRigidContactTimeStep(dt * Float(interval))
            var published = false
            var stepContacts = SteelStepContacts.primitives
            for step in 0..<steps {
                if let resetMask {
                    let resets = try computeEncoder(command)
                    encodeMaskReset(resetMask, into: resets)
                    resets.endEncoding()
                }
                try beforeStep?(command, state, step)
                let collides = producer != nil && step % interval == 0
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
                        posesPublished: collides, contacts: stepContacts)
                    last.endEncoding()
                } catch {
                    // Without a stage callback encodeStep retains this encoder.
                    // End it before discarding the unsubmitted command.
                    encoder.endEncoding()
                    throw error
                }
                solver.massFactorTimeStep = dt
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
            if !published {
                let poses = try computeEncoder(command)
                encodePoses(into: poses)
                poses.endEncoding()
            }
        } catch {
            try producer?.cancelRigidEncoding(command)
            solver.stepCounter = oldCounter
            solver.simulationTime = oldTime
            solver.massFactorTimeStep = oldFactorTimeStep
            throw error  // unsubmitted command is discarded; state/history unchanged
        }
        if let completionEvent { realCommand.encodeSignalEvent(completionEvent, value: UInt64(solver.stepCounter)) }
        command.commit()
        if !blocking {
            inFlight.append(command)
            unsyncedRuns = true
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
        let failures = deferCapacityErrors ? lastRunFailures.filter(\.nonFinite) : lastRunFailures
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
    public func upload(_ state: SteelState) throws {
        guard !running else { throw SteelResidentError.reentrant("host upload during resident run") }
        // Recovery: wait for queued runs and drop their outcome.
        for command in inFlight { command.waitUntilCompleted() }
        inFlight = []
        unsyncedRuns = false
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

}

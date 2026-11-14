import Foundation
import Metal
import SteelCollision
import SteelCore
import SteelMetal

/// One solver instance behind a `DemoBackend`: the CPU oracle stepping a host state, or the Metal
/// solver stepping its own buffers. The headless runner and the viewer drive both through this one
/// interface, so backend selection lives in one place.
///
/// The solver owns the simulation state. Read it with `download(into:)`; change the controls with
/// `uploadControls(_:)` and the whole state with `upload(_:)`.
public final class DemoSolver {
    public let backend: DemoBackend
    public let model: SteelModel
    let cpu: SteelCPUSolver?
    let metal: SteelMetalSolver?
    /// Metal with SteelCollision's producer: the resident loop, which keeps
    /// poses, detection and the solve on the GPU (no host round trip).
    let resident: SteelResidentSolver?
    /// Simulated time of the resident path (its state has no time field).
    private var residentTime: Double = 0
    /// The CPU backend's state; unused on Metal, whose state lives in its buffers.
    var cpuState: SteelState
    /// Publishes the Metal solver's body poses on the GPU, created on first use.
    var posePublisher: (publisher: SteelBodyPosePublisher, positions: MTLBuffer, rotations: MTLBuffer)?
    /// Highest constraint-row demand of any world during the last `advance`.
    public private(set) var peakRowDemand = 0
    /// SteelCollision's producer, when contacts come from it rather than the
    /// built-in narrow phase; it is fed the state before every solver step.
    private let contactFeed: DemoContactFeed?
    /// GPU time of the last `advance` when it ran one command buffer per step.
    private var steppedGPUTime: Double?
    /// Whether contacts come from SteelCollision's producer.
    public var usesContactProducer: Bool { contactFeed != nil || resident != nil }
    /// Whether the producer runs inside the resident loop (Metal), rather than
    /// being fed from a host readback every substep (CPU oracle, and scenes
    /// the resident loop does not take: prescribed rotating surfaces).
    public var usesResidentContacts: Bool { resident != nil }

    /// Builds the solver and uploads `state`, with cleared solver history.
    /// Throws `SteelMetalModelError` when the model exceeds a Metal kernel limit for the requested
    /// schedule, and other errors for Metal setup failures or an invalid state.
    /// With `contacts`, every solver step takes its contacts from SteelCollision's producer for
    /// this backend (`DemoSetup.contacts(for:)`) instead of the built-in narrow phase.
    ///
    /// `articulatedContactResponse` is Newton's `articulated_contact_response` (default
    /// `.immediate`); `.propagation` throws `SteelConfigurationError` for models it does not support.
    public init(model: SteelModel, state: SteelState, options: SteelOptions, capacity: SteelCapacity,
                backend: DemoBackend, contacts: DemoContacts? = nil,
                articulatedContactResponse: SteelArticulatedContactResponse = .immediate) throws {
        self.backend = backend
        self.model = model
        cpuState = state
        if case .metal(let mode) = backend, let contacts, Self.residentEligible(model: model, options: options) {
            let producer = try contacts.makeGPUProducer()
            resident = try SteelResidentSolver(model: model, initialState: state, producer: producer,
                bodyTargets: contacts.bodyTargets, worldOrigins: contacts.worldOrigins, options: options,
                capacity: capacity, solveMode: mode, articulatedContactResponse: articulatedContactResponse)
            residentTime = state.time
            contactFeed = nil
            cpu = nil
            metal = nil
            return
        }
        resident = nil
        contactFeed = try contacts.map {
            try DemoContactFeed($0, model: model, options: options, capacity: capacity, backend: backend)
        }
        switch backend {
        case .cpu:
            cpu = articulatedContactResponse == .immediate
                ? SteelCPUSolver(model: model, options: options, capacity: capacity)
                : try SteelCPUSolver(model: model, options: options,
                                    configuration: try SteelSolverConfiguration(solveMode: .serial,
                                                                               articulatedContactResponse: articulatedContactResponse),
                                    capacity: capacity)
            metal = nil
        case .metal(let mode):
            cpu = nil
            let solver = try SteelMetalSolver(model: model, options: options, capacity: capacity, solveMode: mode,
                                             articulatedContactResponse: articulatedContactResponse)
            try solver.uploadChecked(state, resetSolverHistory: true)
            metal = solver
        }
    }

    /// The resident loop takes the producer unless the scene has prescribed
    /// rotating surfaces or sleeping, which need the host contact stream.
    static func residentEligible(model: SteelModel, options: SteelOptions) -> Bool {
        model.kinematicRotations.isEmpty && !options.sleepEnabled
    }

    /// Advances `substeps` solver steps of `dt` with the current controls (one Metal command buffer).
    /// On error the state is the one the failing step produced; see `rowOverflowDemand(_:)`.
    public func advance(substeps: Int, dt: Float) throws {
        peakRowDemand = 0
        steppedGPUTime = nil
        if let resident {
            defer { peakRowDemand = resident.lastRunRowDemand.max() ?? 0 }
            try resident.run(steps: substeps, dt: dt)
            residentTime += Double(substeps) * Double(dt)
            return
        }
        if let contactFeed {
            try advance(substeps: substeps, dt: dt, contacts: contactFeed)
            return
        }
        if let cpu {
            for _ in 0..<substeps {
                try cpu.stepChecked(&cpuState, dt: dt)
                peakRowDemand = max(peakRowDemand, cpu.rowCapacityUsage.map(\.demanded).max() ?? 0)
            }
        } else if let metal {
            try metal.run(steps: substeps, dt: dt)
            peakRowDemand = metal.rowCapacityUsage.map(\.demanded).max() ?? 0
        }
    }

    /// One solver step per substep, each with fresh producer contacts. The Metal path reads the
    /// state back on the host every substep to publish poses to the producer.
    private func advance(substeps: Int, dt: Float, contacts: DemoContactFeed) throws {
        if let cpu {
            for _ in 0..<substeps {
                try cpu.step(&cpuState, contacts: try contacts.hostContacts(cpuState), dt: dt)
                peakRowDemand = max(peakRowDemand, cpu.rowCapacityUsage.map(\.demanded).max() ?? 0)
            }
        } else if let metal {
            var gpu = 0.0
            for _ in 0..<substeps {
                metal.download(into: &cpuState)
                try metal.run(steps: 1, dt: dt, metalContacts: try contacts.deviceContacts(cpuState, dt: dt))
                gpu += metal.lastGPUTime
                peakRowDemand = max(peakRowDemand, metal.rowCapacityUsage.map(\.demanded).max() ?? 0)
            }
            steppedGPUTime = gpu
        }
    }

    /// Copies the current coordinates, velocities and time into `state` (controls are untouched).
    public func download(into state: inout SteelState) {
        if let resident {
            // Every run is blocking, so the shared state buffers are complete.
            let buffers = resident.state
            state.q = Array(UnsafeBufferPointer(start: buffers.coordinates.contents().assumingMemoryBound(to: Float.self),
                                                count: model.coordCount))
            state.qd = Array(UnsafeBufferPointer(start: buffers.velocities.contents().assumingMemoryBound(to: Float.self),
                                                 count: model.dofCount))
            state.time = residentTime
        } else if let metal {
            metal.download(into: &state)
        } else {
            state.time = cpuState.time
            state.q = cpuState.q
            state.qd = cpuState.qd
        }
    }

    /// Replaces the drive targets and applied forces, keeping coordinates and solver history.
    public func uploadControls(_ state: SteelState) {
        if let resident {
            let controls = resident.state.controls.contents().assumingMemoryBound(to: Float.self)
            for (block, values) in [state.targetPos, state.targetVel, state.appliedTau].enumerated() {
                precondition(values.count == model.dofCount, "control block has the wrong size")
                values.withUnsafeBufferPointer { source in
                    if let base = source.baseAddress { (controls + block * model.dofCount).update(from: base, count: values.count) }
                }
            }
        } else if let metal {
            metal.uploadControls(state)
        } else {
            cpuState.targetPos = state.targetPos
            cpuState.targetVel = state.targetVel
            cpuState.appliedTau = state.appliedTau
        }
    }

    /// Replaces the whole state and clears the solver history (warm starts, anchors, broken
    /// closures), for a reset. Metal validates the state here; the CPU oracle checks it as it steps.
    public func upload(_ state: SteelState) throws {
        if let resident {
            try resident.upload(state)
            residentTime = state.time
        } else if let metal {
            try metal.uploadChecked(state, resetSolverHistory: true)
        } else {
            cpu?.resetHistory()
            cpuState = state
        }
    }

    /// GPU execution time of the last `advance` (Metal only).
    public var lastGPUTime: Double? { steppedGPUTime ?? resident?.lastGPUTime ?? metal?.lastGPUTime }

    public var brokenClosureCount: Int {
        resident?.brokenClosureCount ?? metal?.brokenClosureCount ?? cpu?.brokenClosureCount ?? 0
    }

    /// The row demand behind a row-capacity error from either backend, or nil for any other error.
    public static func rowOverflowDemand(_ error: Error) -> Int? {
        switch error {
        case SteelStepError.rowCapacityExceeded(let usage), SteelMetalRunError.rowCapacityExceeded(let usage):
            return usage.map(\.demanded).max() ?? 0
        default:
            return nil
        }
    }
}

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
    public let model: FPGSModel
    private let cpu: FPGSCPUSolver?
    private let metal: FPGSMetalSolver?
    /// The CPU backend's state; unused on Metal, whose state lives in its buffers.
    private var cpuState: FPGSState
    /// Highest constraint-row demand of any world during the last `advance`.
    public private(set) var peakRowDemand = 0

    /// Builds the solver and uploads `state`, with cleared solver history.
    /// Throws `FPGSMetalModelError` when the model exceeds a Metal kernel limit for the requested
    /// schedule, and other errors for Metal setup failures or an invalid state.
    public init(model: FPGSModel, state: FPGSState, options: FPGSOptions, capacity: FPGSCapacity,
                backend: DemoBackend) throws {
        self.backend = backend
        self.model = model
        cpuState = state
        switch backend {
        case .cpu:
            cpu = FPGSCPUSolver(model: model, options: options, capacity: capacity)
            metal = nil
        case .metal(let mode):
            cpu = nil
            let solver = try FPGSMetalSolver(model: model, options: options, capacity: capacity, solveMode: mode)
            try solver.uploadChecked(state, resetSolverHistory: true)
            metal = solver
        }
    }

    /// Advances `substeps` solver steps of `dt` with the current controls (one Metal command buffer).
    /// On error the state is the one the failing step produced; see `rowOverflowDemand(_:)`.
    public func advance(substeps: Int, dt: Float) throws {
        peakRowDemand = 0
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

    /// Copies the current coordinates, velocities and time into `state` (controls are untouched).
    public func download(into state: inout FPGSState) {
        if let metal {
            metal.download(into: &state)
        } else {
            state.time = cpuState.time
            state.q = cpuState.q
            state.qd = cpuState.qd
        }
    }

    /// Replaces the drive targets and applied forces, keeping coordinates and solver history.
    public func uploadControls(_ state: FPGSState) {
        if let metal {
            metal.uploadControls(state)
        } else {
            cpuState.targetPos = state.targetPos
            cpuState.targetVel = state.targetVel
            cpuState.appliedTau = state.appliedTau
        }
    }

    /// Replaces the whole state and clears the solver history (warm starts, anchors, broken
    /// closures), for a reset. Metal validates the state here; the CPU oracle checks it as it steps.
    public func upload(_ state: FPGSState) throws {
        if let metal {
            try metal.uploadChecked(state, resetSolverHistory: true)
        } else {
            cpu?.resetHistory()
            cpuState = state
        }
    }

    /// GPU execution time of the last `advance` (Metal only).
    public var lastGPUTime: Double? { metal?.lastGPUTime }

    public var brokenClosureCount: Int { metal?.brokenClosureCount ?? cpu?.brokenClosureCount ?? 0 }

    /// The row demand behind a row-capacity error from either backend, or nil for any other error.
    public static func rowOverflowDemand(_ error: Error) -> Int? {
        switch error {
        case FPGSStepError.rowCapacityExceeded(let usage), FPGSMetalRunError.rowCapacityExceeded(let usage):
            return usage.map(\.demanded).max() ?? 0
        default:
            return nil
        }
    }
}

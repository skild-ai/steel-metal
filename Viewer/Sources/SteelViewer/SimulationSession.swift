import SteelControl
import SteelCore
import SteelDemos
import SteelMetal
import SteelViewerRender

/// A running simulation: content, a solver backend, the content's controller and a clock.
///
/// Nothing here draws. A session steps whole frames (`content.substeps` solver steps each, the
/// controller running every `content.controlSubsteps` of them) and exposes the state and body poses
/// after each frame; a viewer, a test or a script decides when to step and what to do with them.
/// When a step overflows the row capacity, the session rebuilds the solver with more rows from the
/// state before that step (solver history is cleared at that point) and retries.
public final class SimulationSession {
    public let content: SimulationContent
    public let backend: DemoBackend
    public let layout: ControlLayout
    /// Host copy of the state after the last frame: coordinates, velocities, time and the controls.
    public private(set) var state: FPGSState
    /// Frames since creation or the last reset.
    public private(set) var frame = 0
    public private(set) var capacity: FPGSCapacity
    public private(set) var statistics = SessionStatistics()
    /// The error that stopped the session; `reset()` clears it.
    public private(set) var failure: ViewerError?

    private var solver: DemoSolver
    private var controlStep = 0
    /// Forward kinematics only (no contact storage), for body poses.
    private let kinematics: FPGSCPUSolver

    public init(content: SimulationContent, backend: DemoBackend) throws {
        self.content = content
        self.backend = backend
        layout = ControlLayout(model: content.model)
        state = content.initialState
        capacity = content.capacity
        guard content.substeps >= 1, content.controlSubsteps >= 1, content.substeps % content.controlSubsteps == 0 else {
            throw ViewerError.invalidArgument("substeps (\(content.substeps)) must be a positive multiple of the control substeps (\(content.controlSubsteps))")
        }
        do {
            try content.controller?.prepare(for: layout)
        } catch {
            throw ViewerError.simulation("controller: \(error)")
        }
        solver = try Self.makeSolver(content, state: content.initialState, capacity: content.capacity, backend: backend)
        kinematics = FPGSCPUSolver(model: content.model, options: content.options,
                                   capacity: FPGSCapacity(maxRowsPerWorld: 64), contactStorage: .externalOnly)
    }

    /// Simulated seconds since creation or the last reset.
    public var time: Double { state.time }
    public var controller: Controller? { content.controller }

    /// Advances `frames` frames. Throws `ViewerError.simulation` on a solver error; the session then
    /// refuses to step until `reset()`.
    public func step(frames: Int = 1) throws {
        if let failure { throw failure }
        for _ in 0..<frames { try stepFrame() }
    }

    /// Back to the initial state with cleared solver history; the controller is prepared again.
    public func reset() throws {
        state = content.initialState
        do {
            try content.controller?.prepare(for: layout)
            try solver.upload(state)
        } catch {
            throw ViewerError.simulation("reset: \(error)")
        }
        frame = 0
        controlStep = 0
        failure = nil
        statistics = SessionStatistics()
    }

    /// Every body's pose after the last frame, world-major in solver body order (body `b` of world
    /// `w` at `w * bodiesPerWorld + b`), from forward kinematics of the host state.
    public func bodyPoses() -> [Transform] { kinematics.worldPoses(state) }

    public var bodiesPerWorld: Int { content.model.bodyCount / content.model.worldCount }

    private func stepFrame() throws {
        let clock = ContinuousClock()
        let start = clock.now
        var gpuSeconds: Double?
        var done = 0
        while done < content.substeps {
            let count = content.controlSubsteps
            if let controller = content.controller {
                controller.control(ControlTime(time: state.time, step: controlStep,
                                               period: Double(count) * Double(content.solverDt)),
                                   state: &state, layout: layout)
                solver.uploadControls(state)
                controlStep += 1
            }
            try advance(substeps: count)
            if let gpu = solver.lastGPUTime { gpuSeconds = (gpuSeconds ?? 0) + gpu }
            done += count
            // The controller reads the state its next step starts from.
            if content.controller != nil || done == content.substeps { solver.download(into: &state) }
        }
        frame += 1
        let wall = clock.now - start
        statistics.record(wallSeconds: Double(wall.components.seconds) + Double(wall.components.attoseconds) * 1e-18,
                          solverSteps: content.substeps, simulatedSeconds: Double(content.frameDt),
                          gpuSeconds: gpuSeconds)
    }

    private func advance(substeps: Int) throws {
        for _ in 0..<8 {
            do {
                try solver.advance(substeps: substeps, dt: content.solverDt)
                return
            } catch {
                guard let demanded = DemoSolver.rowOverflowDemand(error) else {
                    throw stop("frame \(frame): \(error)")
                }
                capacity = DemoSetup.grown(capacity, demanded: demanded)
                solver = try Self.makeSolver(content, state: state, capacity: capacity, backend: backend)
                statistics.rowCapacityRegrowths += 1
            }
        }
        throw stop("frame \(frame): row capacity still exceeded at \(capacity.maxRowsPerWorld) rows per world")
    }

    private func stop(_ message: String) -> ViewerError {
        let error = ViewerError.simulation(message)
        failure = error
        return error
    }

    private static func makeSolver(_ content: SimulationContent, state: FPGSState, capacity: FPGSCapacity,
                                   backend: DemoBackend) throws -> DemoSolver {
        do {
            return try DemoSolver(model: content.model, state: state, options: content.options,
                                  capacity: capacity, backend: backend)
        } catch {
            throw ViewerError.simulation("cannot create the \(backend) solver: \(error)")
        }
    }
}

/// Timing of a session's recent frames, smoothed exponentially. Stepping only: drawing and
/// waiting for the display are excluded.
public struct SessionStatistics {
    public private(set) var frames = 0
    /// Wall-clock milliseconds per solver step (all worlds together).
    public private(set) var millisecondsPerStep = Double.nan
    /// GPU milliseconds per solver step (Metal only).
    public private(set) var gpuMillisecondsPerStep: Double?
    /// Simulated seconds per wall-clock second of stepping: how much faster than real time the
    /// solver could run.
    public private(set) var realTimeFactor = Double.nan
    /// Times the row capacity had to grow.
    public internal(set) var rowCapacityRegrowths = 0

    static let smoothing = 0.1

    public init() {}

    mutating func record(wallSeconds: Double, solverSteps: Int, simulatedSeconds: Double, gpuSeconds: Double?) {
        func blend(_ old: Double, _ new: Double) -> Double {
            old.isFinite ? old + (new - old) * Self.smoothing : new
        }
        frames += 1
        millisecondsPerStep = blend(millisecondsPerStep, wallSeconds * 1000 / Double(max(solverSteps, 1)))
        realTimeFactor = blend(realTimeFactor, simulatedSeconds / max(wallSeconds, 1e-9))
        if let gpuSeconds {
            gpuMillisecondsPerStep = blend(gpuMillisecondsPerStep ?? .nan, gpuSeconds * 1000 / Double(max(solverSteps, 1)))
        }
    }
}

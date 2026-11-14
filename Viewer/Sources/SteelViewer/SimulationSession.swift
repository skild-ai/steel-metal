import SteelControl
import SteelCore
import SteelDemos
import SteelMetal
import SteelViewerRender

/// A running simulation: content, a solver backend, the content's controller and a clock.
///
/// Nothing here draws. A session steps whole frames (`settings.substeps` solver steps each, the
/// controller running every `content.controlSubsteps` of them) and exposes the state and body poses
/// after each frame; a viewer, a test or a script decides when to step and what to do with them.
/// When a step overflows the row capacity, the session rebuilds the solver with more rows from the
/// state before that step (solver history is cleared at that point) and retries.
///
/// Not thread-safe: one thread at a time (the viewer's `SimulationRunner` owns it on its thread).
public final class SimulationSession {
    public let content: SimulationContent
    /// The backend the session was created with (`settings.backend` is the one in effect).
    public let backend: DemoBackend
    public let layout: ControlLayout
    /// Host copy of the state after the last frame: coordinates, velocities, time and the controls.
    public private(set) var state: SteelState
    /// Frames since creation or the last reset.
    public private(set) var frame = 0
    public private(set) var capacity: SteelCapacity
    public private(set) var statistics = SessionStatistics()
    /// The error that stopped the session; `reset()` clears it.
    public private(set) var failure: ViewerError?

    /// The mouse spring, while a body is grabbed; it acts from the next substep on.
    public private(set) var spring: MouseSpring?
    /// The solver settings in effect (`apply(_:)` changes them).
    public private(set) var settings: SimulationSettings

    private var solver: DemoSolver
    private var controlStep = 0
    /// The joint-space forces the spring added at the last substep, removed before the next.
    private var springForces: [Float] = []
    /// Forward kinematics only (no contact storage), for body poses.
    private let kinematics: SteelCPUSolver

    public init(content: SimulationContent, backend: DemoBackend) throws {
        self.content = content
        self.backend = backend
        layout = ControlLayout(model: content.model)
        state = content.initialState
        capacity = content.capacity
        settings = SimulationSettings(content: content, backend: backend)
        guard content.substeps >= 1, content.controlSubsteps >= 1, content.substeps % content.controlSubsteps == 0 else {
            throw ViewerError.invalidArgument("substeps (\(content.substeps)) must be a positive multiple of the control substeps (\(content.controlSubsteps))")
        }
        do {
            try content.controller?.prepare(for: layout)
        } catch {
            throw ViewerError.simulation("controller: \(error)")
        }
        solver = try Self.makeSolver(content, settings: settings, state: content.initialState, capacity: content.capacity)
        kinematics = SteelCPUSolver(model: content.model, options: content.options,
                                   capacity: SteelCapacity(maxRowsPerWorld: 64), contactStorage: .externalOnly)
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

    /// Grabs solver body `body` (global index) at `localAnchor`, pulling towards `target`.
    /// Throws when the content's drag policy does not allow that body.
    public func grab(_ spring: MouseSpring) throws {
        guard content.model.isDraggable(spring.body, policy: content.draggable) else {
            throw ViewerError.invalidArgument("body \(spring.body) cannot be dragged (\(content.draggable))")
        }
        self.spring = spring
    }

    /// Moves the grabbed point's target.
    public func drag(to target: F3) { spring?.target = target }

    /// Lets go; the spring's force is removed at the next substep.
    public func release() { spring = nil }

    /// Whether the drag policy lets the mouse spring pull solver body `body` (global index).
    public func canGrab(body: Int) -> Bool { content.model.isDraggable(body, policy: content.draggable) }

    /// Back to the initial state with cleared solver history; the controller is prepared again.
    public func reset() throws {
        state = content.initialState
        spring = nil
        springForces = []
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

    /// The backend in effect (the settings' backend).
    public var currentBackend: DemoBackend { settings.backend }

    /// The solver path actually running: backend and solve mode, articulated contact response,
    /// options preset when not the loaded ones, and where contacts come from.
    public var solverPath: String {
        var parts = ["\(settings.backend)"]
        if case .metal(.colored) = settings.backend, settings.articulatedContactResponse == .immediate {
            parts.append("immediate response (historical colored schedule)")
        } else {
            parts.append("\(settings.articulatedContactResponse.rawValue) response")
        }
        if settings.preset == .newtonSteel { parts.append("Newton SolverSteel options") }
        if settings.gravityScale != 1 { parts.append(String(format: "gravity %.2fx", settings.gravityScale)) }
        parts.append(solver.contactPath)
        return parts.joined(separator: ", ")
    }

    /// Things the session did on its own that change what runs, for the HUD: row-capacity
    /// regrowth rebuilds the solver from the frame's start state and clears its history.
    public var notices: [String] {
        guard statistics.rowCapacityRegrowths > 0 else { return [] }
        return ["row capacity grew \(statistics.rowCapacityRegrowths)x to \(capacity.maxRowsPerWorld) rows per world (solver rebuilt from the frame's start state, history cleared)"]
    }

    /// What the last `apply(_:)` did, in words (nil before any change).
    public private(set) var lastApplied: String?

    /// Seconds per solver substep under the current settings.
    public var solverDt: Float { content.frameDt / Float(settings.substeps) }

    /// Changes the solver settings. Substeps and iterations apply from the next frame; a different
    /// backend, response, preset or gravity rebuilds the solver from the current state (solver
    /// history is cleared). On failure the previous settings and solver stay in effect.
    public func apply(_ new: SimulationSettings) throws {
        guard new != settings else { return }
        try new.validate(controlSubsteps: content.controlSubsteps)
        let rebuilds = new.rebuildsSolver(from: settings)
        if rebuilds || !solver.setOptions(new.options(loaded: content.options)) {
            solver.download(into: &state)
            solver = try Self.makeSolver(content, settings: new, state: state, capacity: capacity)
            lastApplied = rebuilds
                ? "solver rebuilt from the current state (history cleared)"
                : "the resident solver fixes its options at creation: rebuilt from the current state (history cleared)"
        } else {
            lastApplied = "applied from the next frame"
        }
        settings = new
    }

    /// Writes the body poses after the last frame into `poses`: from the solver (`fromSolver`: GPU
    /// publication on Metal, no state round trip) or from forward kinematics of the host state.
    /// Both give the same poses up to rounding; headless capture uses the host path, as before.
    public func publishPoses(into poses: PoseBuffers, fromSolver: Bool) throws {
        guard fromSolver else { return poses.write(bodyPoses()) }
        do {
            try solver.publishPoses(into: DemoPoseTarget(positions: poses.positions, rotations: poses.rotations,
                                                         posesPerWorld: poses.posesPerWorld))
        } catch {
            throw stop("publishing body poses: \(error)")
        }
    }

    private func stepFrame() throws {
        let clock = ContinuousClock()
        let start = clock.now
        var gpuSeconds: Double?
        var done = 0
        let substeps = settings.substeps, solverDt = self.solverDt
        while done < substeps {
            // The spring is re-evaluated every substep; the controller keeps its own period.
            let count = spring != nil ? 1 : content.controlSubsteps - done % content.controlSubsteps
            var controlsChanged = removeSpringForces()
            if let controller = content.controller, done % content.controlSubsteps == 0 {
                controller.control(ControlTime(time: state.time, step: controlStep,
                                               period: Double(content.controlSubsteps) * Double(solverDt)),
                                   state: &state, layout: layout)
                controlStep += 1
                controlsChanged = true
            }
            controlsChanged = applySpringForces() || controlsChanged
            if controlsChanged { solver.uploadControls(state) }
            try FrameProfile.measure(.step) { try advance(substeps: count, dt: solverDt) }
            if let gpu = solver.lastGPUTime { gpuSeconds = (gpuSeconds ?? 0) + gpu }
            done += count
            // The controller and the spring read the state their next step starts from.
            let needsState = spring != nil || (content.controller != nil && done % content.controlSubsteps == 0)
            // Every frame ends with the state on the host: row-capacity regrowth restarts from it, and
            // it costs a copy of q and qd from shared memory (measured at 0.01 ms per frame).
            if needsState || done == substeps { FrameProfile.measure(.download) { solver.download(into: &state) } }
        }
        frame += 1
        FrameProfile.shared?.simulated(seconds: Double(content.frameDt))
        let wall = clock.now - start
        statistics.record(wallSeconds: Double(wall.components.seconds) + Double(wall.components.attoseconds) * 1e-18,
                          substeps: substeps, simulatedSeconds: Double(content.frameDt),
                          gpuSeconds: gpuSeconds)
    }

    /// Takes the spring's last forces out of the applied forces; true when there were any.
    private func removeSpringForces() -> Bool {
        guard !springForces.isEmpty else { return false }
        for (dof, force) in springForces.enumerated() { state.appliedTau[dof] -= force }
        springForces = []
        return true
    }

    /// Adds the spring's forces for the current state; true when a body is grabbed.
    private func applySpringForces() -> Bool {
        guard let spring else { return false }
        let before = state.appliedTau
        let gains = MouseSpring.gains(mass: content.model.bodyMass[spring.body], dt: solverDt)
        kinematics.applyPointSpring(body: spring.body, localAnchor: spring.localAnchor, worldTarget: spring.target,
                                    stiffness: gains.stiffness, damping: gains.damping, state: &state)
        springForces = zip(state.appliedTau, before).map { $0 - $1 }
        return true
    }

    private func advance(substeps: Int, dt: Float) throws {
        for _ in 0..<8 {
            do {
                try solver.advance(substeps: substeps, dt: dt)
                return
            } catch {
                guard let demanded = DemoSolver.rowOverflowDemand(error) else {
                    throw stop("frame \(frame): \(error)")
                }
                capacity = DemoSetup.grown(capacity, demanded: demanded)
                solver = try Self.makeSolver(content, settings: settings, state: state, capacity: capacity)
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

    private static func makeSolver(_ content: SimulationContent, settings: SimulationSettings, state: SteelState,
                                   capacity: SteelCapacity) throws -> DemoSolver {
        do {
            return try DemoSolver(model: settings.model(content.model), state: state,
                                  options: settings.options(loaded: content.options), capacity: capacity,
                                  backend: settings.backend, contacts: content.contacts,
                                  articulatedContactResponse: settings.articulatedContactResponse)
        } catch {
            throw ViewerError.simulation("cannot create the \(settings.backend) solver: \(error)")
        }
    }
}

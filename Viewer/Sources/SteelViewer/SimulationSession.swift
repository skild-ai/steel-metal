// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Solver
import Scene
import SteelViewerRender

/// A running simulation: content, the solver its settings ask for, the content's controller and a
/// clock. It steps every solve mode and backend the same way, through `SteelSolving`.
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
    /// Interactive keyboard arm controller when a fixed-base driven arm is present.
    public let armController: ArmKeyboardController?
    /// The solver settings in effect (`apply(_:)` changes them).
    public private(set) var settings: SimulationSettings
    /// What the last `apply(_:)` did, in words (nil before any change).
    public private(set) var lastApplied: String?

    private var solver: any SteelSolving
    /// Exposed to tests for verifying solver configuration after creation and rebuilds.
    var activeSolver: any SteelSolving { solver }
    public private(set) var frictionOverrides: [ContactObject: Float] = [:]

    /// Per-object editing requires independent material storage for the displayed world.
    public var objectFriction: [ContactObject: ClosedRange<Float>] {
        guard worlds == 1, let colored = solver as? ColoredSolver, colored.batchWorlds == 1 else { return [:] }
        return colored.scene.objectFriction
    }

    public func setContactFriction(_ value: Float?, for object: ContactObject) throws {
        guard worlds == 1, let colored = solver as? ColoredSolver else {
            throw ViewerError.invalidArgument("live contact friction requires single-world Colored mode")
        }
        try colored.setContactFriction(value, for: object)
        frictionOverrides[object] = value
    }

    private func restoreFriction(on solver: any SteelSolving) throws {
        guard !frictionOverrides.isEmpty else { return }
        guard let colored = solver as? ColoredSolver else {
            throw ViewerError.invalidArgument("this solver cannot restore live contact friction")
        }
        for (object, value) in frictionOverrides { try colored.setContactFriction(value, for: object) }
    }

    private var controlStep = 0
    /// The joint-space forces the spring added at the last substep, removed before the next, for
    /// solvers that do not pull bodies themselves.
    private var springForces: [Float] = []
    /// Forward kinematics of the model, for the spring of those solvers.
    private lazy var kinematics: SteelCPUSolver? = content.model.map {
        SteelCPUSolver(
            model: $0, options: SteelOptions(), capacity: SteelCapacity(maxRowsPerWorld: 64),
            contactStorage: .externalOnly)
    }
    /// The session's own copy of the body poses, for `bodyPoses()`.
    private let poseCopy: SteelPoseTarget

    public init(content: SimulationContent, backend: SteelBackend) throws {
        self.content = content
        layout = content.layout
        state = content.initialState
        capacity = content.capacity
        settings = SimulationSettings(content: content, backend: backend)
        let initialControlSubsteps = content.controlCadence.interval(forSubsteps: content.substeps)
        guard content.substeps >= 1, initialControlSubsteps >= 1, content.substeps % initialControlSubsteps == 0
        else {
            throw ViewerError.invalidArgument(
                "substeps (\(content.substeps)) must be a positive multiple of the control substeps (\(initialControlSubsteps))"
            )
        }
        do {
            try content.controller?.prepare(for: layout)
        } catch {
            throw ViewerError.simulation("controller: \(error)")
        }
        let bytes = max(content.worlds * content.bodiesPerWorld * 16, 16)
        guard let device = MTLCreateSystemDefaultDevice(),
            let positions = device.makeBuffer(length: bytes, options: .storageModeShared),
            let rotations = device.makeBuffer(length: bytes, options: .storageModeShared)
        else { throw ViewerError.simulation("cannot allocate the session's pose buffers") }
        poseCopy = SteelPoseTarget(positions: positions, rotations: rotations, posesPerWorld: content.bodiesPerWorld)
        if let model = content.model {
            armController = ArmKeyboardController(
                model: model, jointNames: content.solverJointNames, bodyNames: content.solverBodyNames)
        } else {
            armController = nil
        }
        solver = try content.makeSolver(settings: settings, state: content.initialState, capacity: content.capacity)
        if let armController, let kinematics {
            armController.reset(state: state, kinematics: kinematics)
        }
    }

    public var name: String { content.name }
    public var notes: [String] { content.notes }
    public var worlds: Int { content.worlds }
    public var bodiesPerWorld: Int { content.bodiesPerWorld }
    /// Simulated seconds per frame.
    public var frameDt: Float { content.frameDt }
    /// Simulated seconds since creation or the last reset.
    public var time: Double { state.time }
    public var controller: Controller? { content.controller }
    /// Seconds per solver substep under the current settings.
    public var solverDt: Float { content.frameDt / Float(settings.substeps) }

    /// Advances `frames` frames. Throws `ViewerError.simulation` on a solver error; the session then
    /// refuses to step until `reset()`.
    public func step(frames: Int = 1) throws {
        if let failure { throw failure }
        for _ in 0..<frames { try stepFrame() }
    }

    /// Grabs solver body `body` (global index) at `localAnchor`, pulling towards `target`.
    /// Throws when the content's drag policy does not allow that body.
    public func grab(_ spring: MouseSpring) throws {
        guard canGrab(body: spring.body) else {
            throw ViewerError.invalidArgument("body \(spring.body) cannot be dragged")
        }
        self.spring = spring
    }

    /// Moves the grabbed point's target.
    public func drag(to target: F3) { spring?.target = target }

    /// Lets go; the spring's force is removed at the next substep.
    public func release() { spring = nil }

    /// Whether the content lets the mouse spring pull solver body `body` (global index).
    public func canGrab(body: Int) -> Bool { content.canGrab(body: body) }

    /// Whether the loaded scene contains a controllable robot arm.
    public var hasArmControl: Bool { armController != nil }

    /// Current status of the interactive arm controller, if an arm is present.
    public var armControlStatus: ArmControlStatus? { armController?.status }

    public func setArmControlInput(_ input: ArmControlInput) {
        armController?.setInput(input)
    }

    public func performArmControlAction(_ action: ArmControlAction) {
        guard let armController, let kinematics else { return }
        armController.perform(action, state: state, kinematics: kinematics)
    }

    /// Back to the initial state with cleared solver history; the controller is prepared again.
    public func reset() throws {
        state = content.initialState
        spring = nil
        springForces = []
        if let armController, let kinematics {
            armController.reset(state: state, kinematics: kinematics)
        }
        do {
            try content.controller?.prepare(for: layout)
            try solver.upload(state)
            try restoreFriction(on: solver)
        } catch {
            throw ViewerError.simulation("reset: \(error)")
        }
        frame = 0
        controlStep = 0
        failure = nil
        statistics = SessionStatistics()
    }

    /// Every body's pose after the last frame, world-major in solver body order (body `b` of world
    /// `w` at `w * bodiesPerWorld + b`).
    public func bodyPoses() -> [Transform] {
        do {
            try solver.publishPoses(into: poseCopy)
        } catch {
            return []
        }
        let positions = poseCopy.positions.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let rotations = poseCopy.rotations.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        return (0..<worlds * bodiesPerWorld).map {
            Transform(position: simd_make_float3(positions[$0]), rotation: Quat(vector: rotations[$0]))
        }
    }

    /// The solver path actually running: mode or backend, articulated contact response, options
    /// preset when not the loaded ones, and where contacts come from.
    public var solverPath: String {
        var parts = [settings.solverName]
        parts.append("\(settings.articulatedContactResponse.rawValue) response")
        if settings.preset == .defaults { parts.append("default options") }
        if settings.gravityScale != 1 { parts.append(String(format: "gravity %.2fx", settings.gravityScale)) }
        parts.append(solver.contactPath)
        return parts.joined(separator: ", ")
    }

    /// Things the session did on its own that change what runs, for the HUD: row-capacity
    /// regrowth rebuilds the solver from the frame's start state and clears its history.
    public var notices: [String] {
        guard statistics.rowCapacityRegrowths > 0 else { return [] }
        return [
            "row capacity grew \(statistics.rowCapacityRegrowths)x to \(capacity.maxRowsPerWorld) rows per world (solver rebuilt from the frame's start state, history cleared)"
        ]
    }

    /// Changes the solver settings. Substeps and iterations apply from the next frame where the
    /// solver allows; anything else makes a new solver from the current state (solver history is
    /// cleared), or from the start for content whose solver always starts there. On failure the
    /// previous settings and solver stay in effect.
    public func apply(_ new: SimulationSettings) throws {
        guard new != settings else { return }
        try new.validate(controlCadence: content.controlCadence)
        guard new.mode == content.mode, content.runs(on: new.backend) else {
            throw ViewerError.invalidArgument(
                "\(name) was loaded for the \(content.mode) mode on \(content.mode == .colored ? "Metal" : "either backend"); load it again to change that"
            )
        }
        let inPlace =
            !new.rebuildsSolver(from: settings) && solver.setOptions(new.options(loaded: content.options))
            && (new.gravityScale == settings.gravityScale || solver.setGravity(content.gravity * new.gravityScale))
        if inPlace {
            lastApplied = "applied from the next frame"
        } else {
            solver.download(into: &state)
            let replacement = try content.makeSolver(settings: new, state: state, capacity: capacity)
            try restoreFriction(on: replacement)
            solver = replacement
            if content.restartsOnRebuild {
                state = content.initialState
                frame = 0
                controlStep = 0
                lastApplied = "the scene started over: its colored step starts from the scene's initial state"
            } else {
                lastApplied = "solver rebuilt from the current state (history cleared)"
            }
        }
        settings = new
    }

    /// Writes the body poses after the last frame into `poses`.
    public func publishPoses(into poses: PoseBuffers) throws {
        do {
            try solver.publishPoses(
                into: SteelPoseTarget(
                    positions: poses.positions, rotations: poses.rotations, posesPerWorld: poses.posesPerWorld))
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
        let activeControlSubsteps = content.controlCadence.interval(forSubsteps: substeps)
        // A solver that pulls bodies itself takes the spring once a frame; for the others the
        // session turns it into joint forces every substep.
        let pulledBySolver = solver.setPull(
            spring.map { SteelPull(body: $0.body, localPoint: $0.localAnchor, target: $0.target) })
        let armActive = armController?.isEngaged == true
        let canBatch =
            substeps > 1
            && (spring == nil || pulledBySolver)
            && !armActive
            && solver.supportsBatchedFrameControls
            && (content.controller == nil || !content.controller!.requiresPerSubstepState)
        if canBatch {
            let removedSpring = removeSpringForces()
            if let controller = content.controller {
                try advanceBatchedFrame(
                    substeps: substeps, dt: solverDt, controller: controller,
                    controlSubsteps: activeControlSubsteps, initialControlsChanged: removedSpring)
            } else {
                if removedSpring {
                    do { try solver.uploadControls(state) } catch { throw stop("frame \(frame): \(error)") }
                }
                try advance(substeps: substeps, dt: solverDt)
            }
            if let gpu = solver.lastGPUTime { gpuSeconds = gpu }
            solver.download(into: &state)
        } else {
            while done < substeps {
                // An advance runs up to the next substep where the host acts: every one while the
                // session pulls a body, the controller's period while one runs, else the whole frame.
                let count =
                    spring != nil && !pulledBySolver
                    ? 1
                    : (content.controller != nil || armActive)
                        ? activeControlSubsteps - done % activeControlSubsteps
                        : substeps - done
                var controlsChanged = removeSpringForces()
                if done % activeControlSubsteps == 0 {
                    let controlPeriod = Double(activeControlSubsteps) * Double(solverDt)
                    if let controller = content.controller {
                        controller.control(
                            ControlTime(
                                time: state.time, step: controlStep,
                                period: controlPeriod),
                            state: &state, layout: layout)
                        controlStep += 1
                        controlsChanged = true
                    }
                    if let armController, let kinematics,
                        armController.apply(dt: Float(controlPeriod), state: &state, kinematics: kinematics)
                    {
                        controlsChanged = true
                    }
                }
                if !pulledBySolver { controlsChanged = try applySpringForces() || controlsChanged }
                do {
                    if controlsChanged { try solver.uploadControls(state) }
                } catch {
                    throw stop("frame \(frame): \(error)")
                }
                try advance(substeps: count, dt: solverDt)
                if let gpu = solver.lastGPUTime { gpuSeconds = (gpuSeconds ?? 0) + gpu }
                done += count
                // The state comes back to the host after every advance: the controller and the spring
                // read it, and row-capacity regrowth restarts from it. It is a copy of q and qd from
                // shared memory (measured at 0.01 ms per frame).
                solver.download(into: &state)
            }
        }
        frame += 1
        let wall = clock.now - start
        statistics.record(
            wallSeconds: Double(wall.components.seconds) + Double(wall.components.attoseconds) * 1e-18,
            substeps: substeps, simulatedSeconds: Double(content.frameDt),
            gpuSeconds: gpuSeconds)
    }

    private func advanceBatchedFrame(
        substeps: Int, dt: Float, controller: Controller, controlSubsteps: Int,
        initialControlsChanged: Bool
    ) throws {
        let savedControlStep = controlStep
        let savedTargetPos = state.targetPos
        let savedTargetVel = state.targetVel
        let savedAppliedTau = state.appliedTau
        let savedBodyWrenches = state.bodyWrenches
        let baseTime = state.time
        let controlPeriod = Double(controlSubsteps) * Double(dt)
        for _ in 0..<8 {
            controlStep = savedControlStep
            state.targetPos = savedTargetPos
            state.targetVel = savedTargetVel
            state.appliedTau = savedAppliedTau
            state.bodyWrenches = savedBodyWrenches
            do {
                try solver.advanceFrame(substeps: substeps, dt: dt, state: &state) { step, stepState in
                    if step % controlSubsteps == 0 {
                        controller.control(
                            ControlTime(
                                time: baseTime + Double(step) * Double(dt),
                                step: controlStep,
                                period: controlPeriod),
                            state: &stepState, layout: layout)
                        controlStep += 1
                        return true
                    }
                    return step == 0 && initialControlsChanged
                }
                return
            } catch {
                guard let next = capacity.grown(for: error) else {
                    throw stop("frame \(frame): \(error)")
                }
                capacity = next
                let replacement = try content.makeSolver(settings: settings, state: state, capacity: capacity)
                try restoreFriction(on: replacement)
                solver = replacement
                statistics.rowCapacityRegrowths += 1
            }
        }
        throw stop("frame \(frame): row capacity still exceeded at \(capacity.maxRowsPerWorld) rows per world")
    }

    /// Takes the spring's last forces out of the applied forces; true when there were any.
    private func removeSpringForces() -> Bool {
        guard !springForces.isEmpty else { return false }
        for (dof, force) in springForces.enumerated() { state.appliedTau[dof] -= force }
        springForces = []
        return true
    }

    /// Adds the spring's forces for the current state; true when a body is grabbed.
    private func applySpringForces() throws -> Bool {
        guard let spring else { return false }
        guard let kinematics else {
            throw stop("the solver does not pull bodies, and \(name) has no model to pull them through")
        }
        let before = state.appliedTau
        let gains = MouseSpring.gains(mass: content.mass(of: spring.body), dt: solverDt)
        kinematics.applyPointSpring(
            body: spring.body, localAnchor: spring.localAnchor, worldTarget: spring.target,
            stiffness: gains.stiffness, damping: gains.damping, state: &state)
        springForces = zip(state.appliedTau, before).map { $0 - $1 }
        return true
    }

    private func advance(substeps: Int, dt: Float) throws {
        for _ in 0..<8 {
            do {
                try solver.advance(frames: 1, substeps: substeps, dt: dt)
                return
            } catch {
                guard let next = capacity.grown(for: error) else {
                    throw stop("frame \(frame): \(error)")
                }
                capacity = next
                let replacement = try content.makeSolver(settings: settings, state: state, capacity: capacity)
                try restoreFriction(on: replacement)
                solver = replacement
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
}

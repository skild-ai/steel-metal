import Foundation
import Metal
import simd
import SteelControl
import SteelCore
import SteelDemos
import SteelMetal
import SteelViewerRender

/// A scene for the colored step, with what the viewer draws for it. The visuals' bodies are the
/// scene's, in its order and frames.
public struct ColoredSceneContent {
    public var name: String
    public var scene: ColoredSceneInput
    public var visuals: VisualScene
    public var collisionVisuals: VisualScene?
    public var notes: [String]
    /// Whether the scene's baked joint targets drive its joints.
    public var playsBakedTargets: Bool
    /// A controller that sets the drives' targets once a frame, with the joint state it starts
    /// from, in the model's layout.
    public var control: (controller: Controller, state: SteelState)?
    /// The scene's leading bodies that the visuals are attached to; the step may hold more after
    /// them (bodies on a prescribed rotation). Nil: all of them.
    public var drawnBodies: Int?

    public init(
        name: String, scene: ColoredSceneInput, visuals: VisualScene, collisionVisuals: VisualScene? = nil,
        notes: [String] = [],
        playsBakedTargets: Bool = true
    ) {
        self.name = name
        self.scene = scene
        self.visuals = visuals
        self.collisionVisuals = collisionVisuals
        self.notes = notes
        self.playsBakedTargets = playsBakedTargets
    }
}

extension ColoredSceneContent {
    /// Content compiled to a model, for the colored step: the model's bodies in its order and
    /// frames, so the same visuals draw it.
    public init(_ content: SimulationContent) throws {
        // The colored step encodes a frame at once, so a controller acts once a frame.
        guard content.controller == nil || content.controlSubsteps == content.substeps else {
            throw ViewerError.invalidArgument(
                "\(content.name)'s controller runs every \(content.controlSubsteps) of \(content.substeps) substeps; the colored step takes commands once a frame"
            )
        }
        do {
            let scene = try ColoredSceneInput(
                name: content.name, model: content.model, state: content.initialState, options: content.options,
                frameDuration: Double(content.frameDt), substeps: content.substeps,
                // With a contact producer the scene collides by its authored colliders.
                colliders: content.contacts.map { ($0.binding.scene, $0.binding.bodyTargets) })
            self.init(
                name: content.name, scene: scene, visuals: content.visuals, collisionVisuals: content.collisionVisuals,
                notes: content.notes)
            control = content.controller.map { ($0, content.initialState) }
            drawnBodies = content.model.bodyCount
        } catch {
            throw ViewerError.load("\(content.name): \(error)")
        }
    }
}

/// A scene folder running on the colored step (`ColoredSolver`).
///
/// A frame is one GPU submission holding every substep; the scene's baked joint targets and the
/// mouse spring act on the GPU. The session waits for each frame before returning, so poses and
/// statistics are always those of the frame just stepped.
public final class ColoredSession: PlayableSession {
    public let content: ColoredSceneContent
    public private(set) var time = 0.0
    public private(set) var frame = 0
    public private(set) var statistics = SessionStatistics()
    public private(set) var failure: ViewerError?
    public private(set) var settings: SimulationSettings
    public private(set) var lastApplied: String?
    public private(set) var spring: MouseSpring?

    private let solver: ColoredSolver
    private let sceneGravity: SIMD3<Float>
    /// The joint state and commands the content's controller reads and writes.
    private var controlState: SteelState?
    private var controlLayout: ControlLayout?
    private var controlStep = 0

    public init(content: ColoredSceneContent) throws {
        self.content = content
        guard let device = MTLCreateSystemDefaultDevice() else { throw ViewerError.simulation("no Metal device") }
        do {
            solver = try ColoredSolver(scene: try ColoredScenePacker.pack(content.scene), device: device)
        } catch {
            throw ViewerError.simulation("cannot create the colored solver for \(content.name): \(error)")
        }
        solver.playsBakedTargets = content.playsBakedTargets
        sceneGravity = solver.scene.gravity
        if let control = content.control {
            let layout = ControlLayout(
                worlds: 1, coordinatesPerWorld: control.state.q.count, dofsPerWorld: control.state.qd.count)
            do {
                try control.controller.prepare(for: layout)
            } catch {
                throw ViewerError.simulation("controller: \(error)")
            }
            controlState = control.state
            controlLayout = layout
        }
        settings = SimulationSettings(
            substeps: solver.scene.substeps, iterations: solver.scene.iterations,
            velocityIterations: Int(solver.scene.constants["VELITERS"] ?? 0), mode: .colored, backend: .metal,
            articulatedContactResponse: .propagation)
    }

    public var name: String { content.name }
    public var notes: [String] { content.notes }
    public var worlds: Int { 1 }
    public var bodiesPerWorld: Int { content.drawnBodies ?? solver.scene.bodyCount }
    public var frameDt: Float { Float(1 / solver.scene.framesPerSecond) }

    public var solverPath: String {
        var path = "colored: contacts detected once per frame"
        if !content.playsBakedTargets { path += ", baked targets off" }
        if settings.gravityScale != 1 { path += String(format: ", gravity %.2fx", settings.gravityScale) }
        return path
    }

    /// The colored step changes nothing on its own; a frame over a capacity stops the process.
    public var notices: [String] { [] }

    public func step(frames: Int = 1) throws {
        if let failure { throw failure }
        for _ in 0..<frames {
            let clock = ContinuousClock()
            let start = clock.now
            if let spring {
                solver.setPick(body: spring.body, localPoint: spring.localAnchor, target: spring.target)
            } else {
                solver.releasePick()
            }
            try runController()
            let gpuSeconds: Double
            do {
                gpuSeconds = try FrameProfile.measure(.step) {
                    let commands = try solver.step()
                    commands.waitUntilCompleted()
                    if let error = commands.error { throw error }
                    return commands.gpuEndTime - commands.gpuStartTime
                }
            } catch {
                let stopped = ViewerError.simulation("frame \(frame): \(error)")
                failure = stopped
                throw stopped
            }
            time += 1 / solver.scene.framesPerSecond
            frame += 1
            FrameProfile.shared?.simulated(seconds: 1 / solver.scene.framesPerSecond)
            let wall = clock.now - start
            statistics.record(
                wallSeconds: Double(wall.components.seconds) + Double(wall.components.attoseconds) * 1e-18,
                substeps: settings.substeps, simulatedSeconds: 1 / solver.scene.framesPerSecond, gpuSeconds: gpuSeconds)
        }
    }

    /// The controller's commands for the frame about to start, from the state the last one left.
    private func runController() throws {
        guard let control = content.control, var state = controlState, let layout = controlLayout else { return }
        solver.readJointState(coordinates: &state.q, rates: &state.qd)
        state.time = time
        control.controller.control(
            ControlTime(time: time, step: controlStep, period: 1 / solver.scene.framesPerSecond), state: &state,
            layout: layout)
        controlStep += 1
        guard state.appliedTau.allSatisfy({ $0 == 0 }) else {
            let stopped = ViewerError.simulation(
                "\(name)'s controller applies joint forces; the colored step takes drive targets only")
            failure = stopped
            throw stopped
        }
        solver.setDriveTargets(positions: state.targetPos, velocities: state.targetVel)
        controlState = state
    }

    public func reset() throws {
        solver.reset()
        if let control = content.control, let layout = controlLayout {
            do {
                try control.controller.prepare(for: layout)
            } catch {
                throw ViewerError.simulation("controller: \(error)")
            }
            controlState = control.state
            controlStep = 0
        }
        spring = nil
        time = 0
        frame = 0
        failure = nil
        statistics = SessionStatistics()
    }

    /// Substeps, iterations and gravity change from the next frame. The rest is fixed for the
    /// colored step, and asking to change it is an error, not a substitution.
    public func apply(_ new: SimulationSettings) throws {
        guard new != settings else { return }
        try new.validate(controlSubsteps: 1)
        guard new.mode == .colored, new.backend == .metal else {
            throw ViewerError.invalidArgument(
                "\(name) was loaded for the colored step, which runs on Metal; start the viewer with --mode serial to run it on the serial solvers"
            )
        }
        guard new.velocityIterations == settings.velocityIterations else {
            throw ViewerError.invalidArgument(
                "the colored step compiles the velocity iteration count into its kernels; it cannot change while running"
            )
        }
        guard new.articulatedContactResponse == settings.articulatedContactResponse, new.preset == settings.preset
        else {
            throw ViewerError.invalidArgument(
                "the colored step has one contact response and runs the scene's own solver options")
        }
        if new.iterations != solver.iterations {
            guard solver.iterationsAreAdjustable else {
                throw ViewerError.invalidArgument(
                    "this scene starts friction at a fixed iteration, which the colored step compiles into its kernels; iterations cannot change while running"
                )
            }
            solver.iterations = new.iterations
        }
        solver.substeps = new.substeps
        solver.gravity = sceneGravity * new.gravityScale
        settings = new
        lastApplied = "applied from the next frame"
    }

    public func canGrab(body: Int) -> Bool {
        solver.scene.draggableBodies.indices.contains(body) && solver.scene.draggableBodies[body]
    }

    public func grab(_ spring: MouseSpring) throws {
        guard canGrab(body: spring.body) else {
            throw ViewerError.invalidArgument("body \(spring.body) cannot be dragged")
        }
        self.spring = spring
    }
    public func drag(to target: F3) { spring?.target = target }
    public func release() { spring = nil }

    public func bodyPoses() -> [Transform] {
        (0..<bodiesPerWorld).map { body in
            let frame = solver.bodyFrame(body)
            let q = frame.orientation
            return Transform(position: frame.position, rotation: Quat(real: q.w, imag: SIMD3(q.x, q.y, q.z)))
        }
    }

    public func publishPoses(into poses: PoseBuffers, fromSolver: Bool) throws { poses.write(bodyPoses()) }
}

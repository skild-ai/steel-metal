// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Collision
import Metal
import simd
import Solver
import Scene
import SteelViewerRender

/// How often a session invokes its controller within a frame.
public enum ControlCadence: Equatable, Sendable {
    /// Once per frame, regardless of the active substep count (`period = frameDt`).
    case oncePerFrame
    /// Every `n` solver substeps (`settings.substeps` must be a positive multiple of `n`).
    case everySubsteps(Int)

    /// Effective substep interval for a frame running `activeSubsteps` solver substeps.
    public func interval(forSubsteps activeSubsteps: Int) -> Int {
        switch self {
        case .oncePerFrame: return max(activeSubsteps, 1)
        case .everySubsteps(let n): return n
        }
    }

    /// The substep stride that `SimulationSettings.substeps` must be a multiple of.
    public var substepMultiple: Int {
        switch self {
        case .oncePerFrame: return 1
        case .everySubsteps(let n): return max(n, 1)
        }
    }
}

/// Everything a `SimulationSession` needs to simulate and draw one scene, loaded for one solve
/// mode: where its solver comes from, its initial state, solver settings, timing, the controller
/// and the visuals. The session asks it for a solver and never looks at which one it got.
public struct SimulationContent {
    /// Where the solver comes from: a compiled model, which the serial solvers step and the
    /// colored step packs; or a scene packed for the colored step as its source describes it (a
    /// scene folder, a scene description), which may have no model at all.
    public enum Source {
        case model(SteelModel)
        case scene(ColoredSceneInput)
    }

    /// Name of the loaded scene.
    public var name: String
    public var source: Source
    /// The solve mode the content was loaded for.
    public var mode: SteelSolveMode
    /// The articulated contact response authored by the scene (`.immediate` by default).
    public var articulatedContactResponse: SteelArticulatedContactResponse = .immediate
    /// The state the scene starts from, in the source's joint layout.
    public var initialState: SteelState
    public var options: SteelOptions
    /// Row capacity to start with; the session grows it when a step overflows it.
    public var capacity: SteelCapacity
    /// Seconds per frame (one call of `SimulationSession.step()`).
    public var frameDt: Float
    /// Solver substeps per frame.
    public var substeps: Int
    /// How often the controller runs within a frame.
    public var controlCadence: ControlCadence
    /// Solver substeps per control step at the loaded substep count.
    public var controlSubsteps: Int {
        get { controlCadence.interval(forSubsteps: substeps) }
        set { controlCadence = .everySubsteps(newValue) }
    }
    public var controller: Controller?
    /// Maps authored bodies to solver bodies for picking an object in an imported description.
    package var solverBodyOfDescriptionBody: [Int] = []
    /// Optional solver-indexed joint and body names for arm/gripper auto-detection.
    package var solverJointNames: [String] = []
    package var solverBodyNames: [String] = []
    public var visuals: VisualScene
    /// Which bodies the mouse spring may pull, for content from a model.
    public var draggable: DragPolicy
    /// What was approximated or left out when the scene was loaded, for the user to see.
    public var notes: [String]
    /// SteelCollision's contact producer setup, when contacts come from it rather than the
    /// solver's built-in narrow phase.
    public var contacts: RigidContactBinding?
    /// The collision shapes, drawn instead of `visuals` when asked (scene descriptions; nil when the
    /// visuals already are the collision shapes).
    public var collisionVisuals: VisualScene?
    public var startsWithCollisionShapes: Bool { false }

    /// Initial world poses of all bodies (world-major in solver body order) without compiling any
    /// GPU solver shaders. Used for frame-0 previews and gallery thumbnails.
    public func initialBodyPoses() -> [Transform] {
        switch source {
        case .model(let model):
            let solver = SteelCPUSolver(
                model: model, options: SteelOptions(), capacity: SteelCapacity(maxRowsPerWorld: 64),
                contactStorage: .externalOnly)
            return solver.worldPoses(initialState)
        case .scene(let scene):
            return scene.bodies.prefix(bodiesPerWorld).map { body in
                let p = body.pose.position
                let r = body.pose.rotation
                let len = simd_length(r)
                let q = len > 1e-12 ? r / len : SIMD4<Double>(0, 0, 0, 1)
                return Transform(
                    position: SIMD3<Float>(Float(p.x), Float(p.y), Float(p.z)),
                    rotation: Quat(vector: SIMD4<Float>(Float(q.x), Float(q.y), Float(q.z), Float(q.w))))
            }
        }
    }

    @MainActor
    func makeRenderScene(
        device: MTLDevice, poses: [Transform], collision: Bool, textures: SceneTextures? = nil
    ) throws -> RenderScene {
        let shown: VisualScene
        if collision {
            guard let collisionVisuals else {
                throw ViewerError.rendering("the scene has no collision geometry to display")
            }
            shown = collisionVisuals
        } else {
            shown = visuals
        }
        let library = try textures ?? SceneTextures(device: device, images: visuals.textureImages)
        return try RenderScene(
            device: device, visuals: shown, worlds: worlds, poses: poses, textures: library,
            reserveMeshAnchor: visuals.needsMeshAnchor || collisionVisuals?.needsMeshAnchor == true)
    }
    /// Builds this content again with other choices (solve mode, world count),
    /// which resets the simulation; nil when the source cannot.
    public var reload: ((ContentChoices) throws -> SimulationContent)?
    /// Of a packed scene: which bodies a pull may act on, from the scene's own policy.
    private var draggableBodies: [Bool] = []
    private var detectsContactsEverySubstep = false

    /// Content from a compiled model, for the serial solvers or, in the colored mode, for the
    /// colored step packed from the model.
    public init(
        name: String, model: SteelModel, initialState: SteelState, options: SteelOptions,
        capacity: SteelCapacity, frameDt: Float, substeps: Int, controlSubsteps: Int,
        controlCadence: ControlCadence? = nil,
        controller: Controller?, visuals: VisualScene, draggable: DragPolicy = .all, notes: [String],
        contacts: RigidContactBinding? = nil, mode: SteelSolveMode = .serial
    ) {
        self.name = name
        source = .model(model)
        self.mode = mode
        if mode == .colored && (model.closureBodyA.isEmpty || !(options.closureDirectSolve || options.closureEigenbasis)) {
            articulatedContactResponse = .propagation
        }
        self.initialState = initialState
        self.options = options
        self.capacity = capacity
        self.frameDt = frameDt
        self.substeps = substeps
        self.controlCadence = controlCadence ?? .everySubsteps(controlSubsteps)
        self.controller = controller
        self.visuals = visuals
        self.draggable = draggable
        self.notes = notes
        self.contacts = contacts
    }

    /// A scene packed for the colored step, which steps it a frame of the scene's at a time.
    public init(
        name: String, scene: ColoredSceneInput, visuals: VisualScene, collisionVisuals: VisualScene? = nil,
        notes: [String] = [], detectsContactsEverySubstep: Bool = false
    ) {
        self.name = name
        source = .scene(scene)
        mode = .colored
        articulatedContactResponse = .propagation
        initialState = scene.initialState
        options = SteelOptions()
        options.iterations = scene.iterations
        options.velocityIterations = Int(scene.options.velocityIterations)
        options.contactHertz = scene.options.compliance ? nil : scene.options.contactHertz.map(Float.init)
        options.contactDampingRatio = Float(scene.options.contactDampingRatio)
        options.scaleSaturatedDrives = scene.options.scaleSaturatedDrives
        options.nesterovMomentum = scene.options.momentum
        capacity = SteelCapacity()
        frameDt = Float(1 / scene.framesPerSecond)
        substeps = scene.substeps
        // No controller runs on the host: any substep count goes.
        controlCadence = .everySubsteps(1)
        controller = nil
        self.visuals = visuals
        self.collisionVisuals = collisionVisuals
        draggable = .undriven
        draggableBodies = scene.draggableBodies
        self.notes = notes
        self.detectsContactsEverySubstep = detectsContactsEverySubstep
    }

    /// The compiled model, for content that has one.
    public var model: SteelModel? {
        if case .model(let model) = source { return model }
        return nil
    }
    public var worlds: Int { model?.worldCount ?? 1 }
    /// Bodies per world in the solver's shared layout.
    public var bodiesPerWorld: Int {
        switch source {
        case .model(let model): return model.bodyCount / max(model.worldCount, 1)
        case .scene(let scene): return scene.sharedBodies ?? scene.bodies.count
        }
    }
    /// The shape of the state a controller reads and writes.
    public var layout: ControlLayout {
        ControlLayout(
            worlds: worlds, coordinatesPerWorld: initialState.q.count / worlds,
            dofsPerWorld: initialState.qd.count / worlds)
    }
    public var gravity: SIMD3<Float> {
        switch source {
        case .model(let model): return model.gravity
        case .scene(let scene): return SIMD3<Float>(scene.gravity)
        }
    }
    /// Whether the mouse spring may pull solver body `body` (global index).
    public func canGrab(body: Int) -> Bool {
        switch source {
        case .model(let model): return model.isDraggable(body, policy: draggable)
        case .scene: return draggableBodies.indices.contains(body) && draggableBodies[body]
        }
    }
    /// The mass of solver body `body`, which sets the mouse spring's gains.
    public func mass(of body: Int) -> Float {
        switch source {
        case .model(let model): return model.bodyMass[body]
        case .scene(let scene): return Float(scene.bodies[body].mass)
        }
    }
    /// The backends the content runs on: the colored step runs on Metal.
    public func runs(on backend: SteelBackend) -> Bool {
        backend == .metal || mode == .serial
    }

    /// Makes the solver for `settings`. One from a model starts from `state`; a packed scene's
    /// colored step starts over from the scene's own initial state (`restartsOnRebuild`).
    public func makeSolver(
        settings: SimulationSettings, state: SteelState, capacity: SteelCapacity
    ) throws
        -> any SteelSolving
    {
        do {
            switch source {
            case .model(let model):
                return try settings.backend.makeSolver(
                    model: settings.model(model), state: state, options: settings.options(loaded: options),
                    capacity: capacity, mode: mode, contacts: contacts,
                    articulatedContactResponse: settings.articulatedContactResponse, frameDuration: frameDt,
                    substeps: settings.substeps, name: name)
            case .scene(let scene):
                guard settings.articulatedContactResponse == .propagation else {
                    throw ViewerError.invalidArgument("a packed scene requires propagation response")
                }
                guard settings.backend == .metal, let device = MTLCreateSystemDefaultDevice() else {
                    throw ViewerError.invalidArgument("the colored step runs on Metal, not on \(settings.backend)")
                }
                var packedInput = scene
                packedInput.options.momentum = settings.nesterovMomentum
                let solver = try ColoredSolver(scene: ColoredScenePacker.pack(packedInput), device: device)
                solver.detectsContactsEverySubstep = detectsContactsEverySubstep
                guard solver.setOptions(settings.options(loaded: options)) else {
                    throw ViewerError.invalidArgument(
                        "\(name) cannot apply those solver options in colored mode (velocity iterations, delayed friction start, or Hertz contact impedance with compliance/adhesion/coupled friction)"
                    )
                }
                _ = solver.setGravity(gravity * settings.gravityScale)
                return solver
            }
        } catch let error as ViewerError {
            throw error
        } catch {
            throw ViewerError.simulation("cannot create the \(settings.solverName) solver for \(name): \(error)")
        }
    }
    /// Whether a new solver starts the scene over rather than from the state it is given.
    public var restartsOnRebuild: Bool {
        if case .scene = source { return true }
        return false
    }

    /// What a reload may change.
    public var choices: ContentChoices { ContentChoices(mode: mode, worlds: worlds) }
    public var canReload: Bool { reload != nil }
    public func reloaded(_ choices: ContentChoices) throws -> SimulationContent {
        guard let reload else { throw ViewerError.invalidArgument("\(name) cannot be rebuilt with other choices") }
        var rebuilt = try reload(choices)
        rebuilt.reload = reload
        return rebuilt
    }
    /// Solver step length in seconds.
    public var solverDt: Float { frameDt / Float(substeps) }
}

/// Choices that need the content built again: `SimulationContent.reload`.
public struct ContentChoices: Equatable, Sendable {
    /// Serial sweeps, or the colored step: each mode loads the source its own way (the colored
    /// step takes a scene folder's exact geometry, the serial solvers a compiled model).
    public var mode: SteelSolveMode
    public var worlds: Int
    public init(mode: SteelSolveMode = .serial, worlds: Int) {
        self.mode = mode
        self.worlds = worlds
    }

    public static let worldRange = 1...1024
}

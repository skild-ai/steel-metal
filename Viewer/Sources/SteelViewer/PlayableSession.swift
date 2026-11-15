import SteelCore
import SteelDemos
import SteelMetal
import SteelViewerRender

/// What the players and the simulation thread need from a running simulation, whichever solver
/// family steps it: `SimulationSession` over a compiled model, `ColoredSession` over a packed scene.
///
/// Not thread-safe: one thread at a time owns a session.
public protocol PlayableSession: AnyObject {
    var name: String { get }
    var notes: [String] { get }
    var worlds: Int { get }
    var bodiesPerWorld: Int { get }
    /// Simulated seconds per frame.
    var frameDt: Float { get }

    var time: Double { get }
    var frame: Int { get }
    var statistics: SessionStatistics { get }
    /// The error that stopped the session; `reset()` clears it.
    var failure: ViewerError? { get }
    var settings: SimulationSettings { get }
    /// The solver path actually running, in words.
    var solverPath: String { get }
    /// Things the session did on its own that change what runs.
    var notices: [String] { get }
    /// What the last `apply(_:)` did, in words.
    var lastApplied: String? { get }

    func step(frames: Int) throws
    func reset() throws
    func apply(_ settings: SimulationSettings) throws

    /// The mouse spring, while a body is grabbed.
    var spring: MouseSpring? { get }
    func canGrab(body: Int) -> Bool
    func grab(_ spring: MouseSpring) throws
    func drag(to target: F3)
    func release()

    /// Every body's pose after the last frame, world-major.
    func bodyPoses() -> [Transform]
    /// Writes the body poses after the last frame into `poses`, straight from the solver when
    /// `fromSolver` and the session can.
    func publishPoses(into poses: PoseBuffers, fromSolver: Bool) throws
}

extension SimulationSession: PlayableSession {
    public var name: String { content.name }
    public var notes: [String] { content.notes }
    public var worlds: Int { content.worlds }
    public var frameDt: Float { content.frameDt }
}

/// What the viewer plays, loaded for one solve mode: content compiled to a model for the serial
/// solvers, or a scene packed for the colored step.
public enum ViewerContent {
    case model(SimulationContent)
    case colored(ColoredSceneContent)

    public var name: String {
        switch self {
        case .model(let content): return content.name
        case .colored(let content): return content.name
        }
    }
    public var notes: [String] {
        switch self {
        case .model(let content): return content.notes
        case .colored(let content): return content.notes
        }
    }
    public var worlds: Int {
        if case .model(let content) = self { return content.worlds }
        return 1
    }
    /// Solver substeps per control period; substep counts are multiples of it.
    public var controlSubsteps: Int {
        if case .model(let content) = self { return content.controlSubsteps }
        return 1
    }
    public var visuals: VisualScene {
        get {
            switch self {
            case .model(let content): return content.visuals
            case .colored(let content): return content.visuals
            }
        }
        set {
            switch self {
            case .model(var content):
                content.visuals = newValue
                self = .model(content)
            case .colored(var content):
                content.visuals = newValue
                self = .colored(content)
            }
        }
    }
    /// The collision shapes as visuals, when the content can draw them.
    public var collisionVisuals: VisualScene? {
        switch self {
        case .model(let content): return content.collisionVisuals
        case .colored(let content): return content.collisionVisuals
        }
    }
    public var choices: ContentChoices {
        if case .model(let content) = self { return content.choices }
        return ContentChoices(worlds: 1)
    }
    /// Whether the content can be built again with other choices (world count, contact source).
    public var canReload: Bool {
        if case .model(let content) = self { return content.reload != nil }
        return false
    }
    public func reloaded(_ choices: ContentChoices) throws -> ViewerContent {
        guard case .model(let content) = self, let reload = content.reload else {
            throw ViewerError.invalidArgument("\(name) cannot be rebuilt with other choices")
        }
        var rebuilt = try reload(choices)
        rebuilt.reload = reload
        return .model(rebuilt)
    }

    /// The solve mode the content was loaded for.
    public var mode: SteelSolveMode {
        switch self {
        case .model: return .serial
        case .colored: return .colored
        }
    }

    /// The backends this content runs on: the colored step is a Metal one.
    public func runs(on backend: DemoBackend) -> Bool { mode == .serial || backend == .metal }

    public func makeSession(backend: DemoBackend) throws -> any PlayableSession {
        switch self {
        case .model(let content):
            return try SimulationSession(content: content, backend: backend)
        case .colored(let content):
            guard backend == .metal else {
                throw ViewerError.invalidArgument(
                    "the colored step runs on Metal; \(content.name) cannot run it on the \(backend) backend")
            }
            return try ColoredSession(content: content)
        }
    }
}

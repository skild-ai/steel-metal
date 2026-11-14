/// Something that advances a simulation between drawn frames and keeps a `RenderScene`'s poses
/// current: a `SimulationSession` paced in real time (`SessionPlayer`), or an external loop such as
/// Python (`ExternalPlayer`). The window and the headless renderer only talk to this.
@MainActor
public protocol Player: AnyObject {
    var renderScene: RenderScene { get }
    var isPlaying: Bool { get set }
    /// Simulated seconds per wall-clock second while playing (1 = real time).
    var speed: Double { get set }
    /// Whether `speed` has an effect (an external loop runs at its own pace).
    var supportsSpeed: Bool { get }
    /// Called before every drawn frame with the wall-clock seconds since the previous one.
    func advance(wallSeconds: Double)
    /// Advances one frame at the next draw, also while paused.
    func stepOnce()
    func reset()
    var status: PlayerStatus { get }
}

/// What the heads-up display shows.
public struct PlayerStatus: Equatable {
    public var title: String
    public var backend: String
    public var worlds: Int
    /// Simulated seconds.
    public var time: Double
    public var frame: Int
    /// Wall-clock milliseconds per solver step (all worlds), smoothed; nil when unknown.
    public var millisecondsPerStep: Double?
    public var gpuMillisecondsPerStep: Double?
    /// Simulated seconds per wall-clock second of stepping, smoothed; nil when unknown.
    public var realTimeFactor: Double?
    public var isPlaying: Bool
    public var speed: Double
    /// The error that stopped the simulation, if any.
    public var error: String?
    /// Approximations made when loading, shown once.
    public var notes: [String]

    public init(title: String, backend: String, worlds: Int, time: Double, frame: Int,
                millisecondsPerStep: Double?, gpuMillisecondsPerStep: Double?, realTimeFactor: Double?,
                isPlaying: Bool, speed: Double, error: String?, notes: [String]) {
        self.title = title
        self.backend = backend
        self.worlds = worlds
        self.time = time
        self.frame = frame
        self.millisecondsPerStep = millisecondsPerStep
        self.gpuMillisecondsPerStep = gpuMillisecondsPerStep
        self.realTimeFactor = realTimeFactor
        self.isPlaying = isPlaying
        self.speed = speed
        self.error = error
        self.notes = notes
    }
}

/// Plays a `SimulationSession` in real time (times `speed`): each drawn frame steps as many
/// simulation frames as wall-clock time owes, at most `maximumFramesPerDraw`; when the solver is
/// slower than that, the simulation falls behind real time instead of stalling the display.
@MainActor
public final class SessionPlayer: Player {
    public let session: SimulationSession
    public let renderScene: RenderScene
    public var isPlaying: Bool
    public var speed: Double = 1 {
        didSet { speed = min(max(speed, Self.speeds.lowerBound), Self.speeds.upperBound) }
    }
    public let supportsSpeed = true
    public private(set) var error: String?

    public static let speeds: ClosedRange<Double> = 0.05...8
    public static let maximumFramesPerDraw = 8
    /// Longest wall-clock gap counted between two draws (a stalled window does not fast-forward).
    static let maximumWallSeconds = 0.1

    /// Simulated seconds owed to real time.
    private var owed = 0.0
    private var requestedSteps = 0

    public init(session: SimulationSession, renderScene: RenderScene, playing: Bool) {
        self.session = session
        self.renderScene = renderScene
        isPlaying = playing
    }

    public func advance(wallSeconds: Double) {
        var frames = requestedSteps
        requestedSteps = 0
        if isPlaying, error == nil {
            let frameDt = Double(session.content.frameDt)
            owed += min(max(wallSeconds, 0), Self.maximumWallSeconds) * speed
            let due = Int(owed / frameDt)
            frames += min(due, Self.maximumFramesPerDraw)
            owed = due > Self.maximumFramesPerDraw ? 0 : owed - Double(due) * frameDt
        }
        guard frames > 0, error == nil else { return }
        do {
            try session.step(frames: frames)
            try renderScene.update(poses: session.bodyPoses())
        } catch {
            self.error = "\(error)"
            isPlaying = false
        }
    }

    public func stepOnce() { requestedSteps += 1 }

    public func reset() {
        do {
            try session.reset()
            try renderScene.update(poses: session.bodyPoses())
            error = nil
        } catch {
            self.error = "\(error)"
            isPlaying = false
        }
        owed = 0
        requestedSteps = 0
    }

    public var status: PlayerStatus {
        let stats = session.statistics
        func known(_ value: Double) -> Double? { value.isFinite ? value : nil }
        return PlayerStatus(title: session.content.name, backend: session.backend.description,
                            worlds: session.content.worlds, time: session.time, frame: session.frame,
                            millisecondsPerStep: known(stats.millisecondsPerStep),
                            gpuMillisecondsPerStep: stats.gpuMillisecondsPerStep.flatMap(known),
                            realTimeFactor: known(stats.realTimeFactor), isPlaying: isPlaying, speed: speed,
                            error: error ?? session.failure?.description, notes: session.content.notes)
    }
}

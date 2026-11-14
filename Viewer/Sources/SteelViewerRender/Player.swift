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

    /// Mouse spring: grabs the body under a display-frame ray; false when there is none to grab.
    func grab(rayOrigin: SIMD3<Float>, rayDirection: SIMD3<Float>) -> Bool
    /// Moves the grabbed point's target to where the ray meets the grab plane.
    func drag(rayOrigin: SIMD3<Float>, rayDirection: SIMD3<Float>)
    /// Lets go.
    func release()
}

extension Player {
    /// Players without a mouse spring grab nothing.
    public func grab(rayOrigin: SIMD3<Float>, rayDirection: SIMD3<Float>) -> Bool { false }
    public func drag(rayOrigin: SIMD3<Float>, rayDirection: SIMD3<Float>) {}
    public func release() {}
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

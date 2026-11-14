/// Plays a simulation that someone else steps, for example a Python control loop that owns a `Sim`
/// whose body-pose buffers the `RenderScene` reads in place.
///
/// While playing, `step` runs once before every drawn frame (the display's rate, not real time);
/// it returns false when the loop is done, and the viewer then closes. After each step the bound
/// pose buffers are marked as changed.
@MainActor
public final class ExternalPlayer: Player {
    public typealias Step = () throws -> Bool

    public let renderScene: RenderScene
    public var isPlaying: Bool
    public var speed: Double = 1
    public let supportsSpeed = false
    /// The loop returned false (or failed): nothing more to play.
    public private(set) var isFinished = false
    public private(set) var error: String?
    public private(set) var frame = 0

    private let title: String
    private let worlds: Int
    private let step: Step
    private let time: () -> Double

    /// - Parameters:
    ///   - step: advances the simulation once; returns false when finished.
    ///   - time: the simulation's clock, for the display.
    public init(renderScene: RenderScene, title: String, playing: Bool, time: @escaping () -> Double,
                step: @escaping Step) {
        self.renderScene = renderScene
        self.title = title
        worlds = renderScene.worlds
        isPlaying = playing
        self.time = time
        self.step = step
    }

    private var requestedSteps = 0

    public func advance(wallSeconds: Double) {
        let steps = requestedSteps + (isPlaying ? 1 : 0)
        requestedSteps = 0
        guard !isFinished else { return }
        for _ in 0..<steps {
            do {
                guard try step() else {
                    isFinished = true
                    break
                }
                frame += 1
            } catch {
                self.error = "\(error)"
                isFinished = true
                break
            }
        }
        if steps > 0 { renderScene.posesDidChange() }
    }

    public func stepOnce() { requestedSteps += 1 }

    /// An external loop owns its state: reset it from that loop.
    public func reset() {}

    public var status: PlayerStatus {
        PlayerStatus(title: title, backend: "external", worlds: worlds, time: time(), frame: frame,
                     millisecondsPerStep: nil, gpuMillisecondsPerStep: nil, realTimeFactor: nil,
                     isPlaying: isPlaying && !isFinished, speed: speed, error: error, notes: [])
    }
}

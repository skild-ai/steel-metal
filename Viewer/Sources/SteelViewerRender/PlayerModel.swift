import Combine
import Foundation

/// The window's view model: playback commands for the controls, and the player's status sampled a
/// few times a second for the HUD (the view does not re-render every frame).
@MainActor
public final class PlayerModel: ObservableObject {
    public let stage: ViewerStage
    @Published public private(set) var status: PlayerStatus
    /// Called when an external player finishes, to close the window.
    var onFinished: (() -> Void)?
    private var timer: Timer?

    public static let refreshInterval: TimeInterval = 0.2

    public init(stage: ViewerStage) {
        self.stage = stage
        status = stage.player.status
        timer = Timer.scheduledTimer(withTimeInterval: Self.refreshInterval, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.refresh() }
        }
    }

    deinit { timer?.invalidate() }

    var player: Player { stage.player }

    public func togglePlaying() {
        player.isPlaying.toggle()
        refresh()
    }

    public func stepOnce() {
        player.isPlaying = false
        player.stepOnce()
        refresh()
    }

    public func reset() {
        player.reset()
        refresh()
    }

    public func setSpeed(_ speed: Double) {
        player.speed = speed
        refresh()
    }

    public func resetCamera() { stage.resetCamera() }

    func refresh() {
        var current = player.status
        current.framesPerSecond = stage.framesPerSecond
        current.renderMilliseconds = stage.renderMilliseconds
        if current != status { status = current }
        if (player as? ExternalPlayer)?.isFinished == true { onFinished?() }
    }
}

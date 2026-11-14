import Metal
import SwiftUI
import MetalSimRenderer

/// Connects a `Player` to the renderer: before every frame the renderer draws (in a window or
/// headless), the stage lets the player advance by the elapsed wall-clock time.
@MainActor
public final class ViewerStage: GPUSimRendererSource {
    public private(set) var player: Player
    public let renderer: GPUSimRenderer
    /// The last failure the renderer reported.
    public private(set) var rendererError: String?
    private var lastDraw: ContinuousClock.Instant?

    /// Creates a Fast (raster) renderer for the player's scene and points the camera at the scene's
    /// default view.
    public init(player: Player, device: MTLDevice) throws {
        self.player = player
        do {
            renderer = try GPUSimRenderer(device: device, scene: nil)
        } catch {
            throw ViewerError.rendering("cannot create the renderer: \(error)")
        }
        quality = RenderQuality.fromEnvironment()
        rendererOptions = GPUSimRenderOptions(showsGroundPlane: player.renderScene.visuals.showsGround)
        quality.apply(to: &rendererOptions, sceneHasGround: player.renderScene.visuals.showsGround)
        renderer.source = self
        renderer.automaticallyFramesScene = false
        resetCamera()
    }

    public var rendererOptions: GPUSimRenderOptions
    /// The Fast path's switches; the window's view reads `resolutionScale`.
    public var quality: RenderQuality {
        didSet {
            quality.apply(to: &rendererOptions, sceneHasGround: player.renderScene.visuals.showsGround)
            if quality.resolutionScale != oldValue.resolutionScale { resolutionDidChange?() }
        }
    }
    public var renderScene: (any GPUSimRenderableScene)? { player.renderScene.scene }

    public func rendererWillDrawFrame() {
        beforeFrame?()
        let now = ContinuousClock.now
        let elapsed = lastDraw.map { now - $0 } ?? .zero
        lastDraw = now
        player.advance(wallSeconds: Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18)
        lastAdvanceSeconds = FrameProfile.seconds(ContinuousClock.now - now)
        if let profile = FrameProfile.shared {
            profile.add(.advance, seconds: lastAdvanceSeconds)
            if profile.frameDrawn() { onProfileComplete?() }
        }
    }

    /// Main-thread seconds the last `rendererWillDrawFrame` spent in the player.
    public private(set) var lastAdvanceSeconds = 0.0
    /// Frames drawn per second, measured over the last half second or more.
    public private(set) var framesPerSecond: Double?
    /// Renderer milliseconds per frame (CPU draw call plus GPU execution), smoothed.
    public private(set) var renderMilliseconds: Double?
    private var rateWindow: (start: ContinuousClock.Instant, frames: Int)?

    /// Records a drawn frame whose draw call spent `rendererSeconds` in the renderer itself.
    func didDraw(rendererSeconds: Double) {
        let gpu = renderer.lastFrameGPUMilliseconds / 1000
        if let profile = FrameProfile.shared {
            profile.add(.render, seconds: rendererSeconds)
            profile.add(.renderGPU, seconds: gpu)
        }
        let sample = (rendererSeconds + gpu) * 1000
        renderMilliseconds = renderMilliseconds.map { $0 + (sample - $0) * 0.1 } ?? sample
        let now = ContinuousClock.now
        guard let window = rateWindow else { rateWindow = (now, 0); return }
        let elapsed = FrameProfile.seconds(now - window.start)
        if elapsed >= 0.5 {
            framesPerSecond = Double(window.frames + 1) / elapsed
            rateWindow = (now, 0)
        } else {
            rateWindow = (window.start, window.frames + 1)
        }
    }
    /// Called once when a `FrameProfile` measurement is complete (the window closes itself).
    public var onProfileComplete: (() -> Void)?
    /// Called first thing before every drawn frame (window diagnostics such as GPU capture).
    public var beforeFrame: (() -> Void)?

    public func rendererDidFail(_ message: String) { rendererError = message }

    /// Plays something else from the next frame on (content rebuilt with other choices); the old
    /// player is stopped. The camera stays.
    public func replace(player new: Player) {
        player.stop()
        player = new
        quality.apply(to: &rendererOptions, sceneHasGround: new.renderScene.visuals.showsGround)
    }

    /// Called when `quality.resolutionScale` changes (the window's view resizes its drawable).
    var resolutionDidChange: (() -> Void)?

    /// The settings panel's content, when the player has settings (installed by `SteelViewer`).
    public var settingsPanel: (() -> AnyView)?

    /// The camera the stage started with: the scene's view, framing every world.
    public func resetCamera() {
        OrbitCamera(player.renderScene.camera).apply(to: renderer)
    }
}

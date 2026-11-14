import Metal
import MetalSimRenderer
import SteelDemos

/// Connects a `Player` to the renderer: before every frame the renderer draws (in a window or
/// headless), the stage lets the player advance by the elapsed wall-clock time.
@MainActor
public final class ViewerStage: GPUSimRendererSource {
    public let player: Player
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
        rendererOptions = GPUSimRenderOptions(showsGroundPlane: player.renderScene.visuals.showsGround)
        renderer.source = self
        renderer.automaticallyFramesScene = false
        resetCamera()
    }

    public var rendererOptions: GPUSimRenderOptions
    public var renderScene: (any GPUSimRenderableScene)? { player.renderScene.scene }

    public func rendererWillDrawFrame() {
        let now = ContinuousClock.now
        let elapsed = lastDraw.map { now - $0 } ?? .zero
        lastDraw = now
        player.advance(wallSeconds: Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18)
    }

    public func rendererDidFail(_ message: String) { rendererError = message }

    /// The camera the stage started with: the scene's view, framing every world.
    public func resetCamera() {
        OrbitCamera(player.renderScene.camera).apply(to: renderer)
    }
}

extension ViewerStage {
    /// A stage that plays `content` on `backend` with a `SessionPlayer`, on the default Metal device.
    public static func session(_ content: SimulationContent, backend: DemoBackend, playing: Bool) throws -> ViewerStage {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ViewerError.rendering("no Metal device") }
        let session = try SimulationSession(content: content, backend: backend)
        let scene = try RenderScene(device: device, visuals: content.visuals, worlds: content.worlds,
                                    poses: session.bodyPoses())
        return try ViewerStage(player: SessionPlayer(session: session, renderScene: scene, playing: playing),
                               device: device)
    }
}

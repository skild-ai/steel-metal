import Metal
import SteelDemos
import SteelViewerRender

extension ViewerStage {
    /// A stage that plays `content` on `backend`, on the default Metal device: with a
    /// `SessionPlayer` stepping on the main thread (headless capture, tests), or, `concurrent`, with
    /// a `ConcurrentSessionPlayer` stepping on a thread of its own (the window).
    public static func session(_ content: SimulationContent, backend: DemoBackend, playing: Bool,
                               concurrent: Bool = false) throws -> ViewerStage {
        try session(.model(content), backend: backend, playing: playing, concurrent: concurrent)
    }

    public static func session(_ content: ViewerContent, backend: DemoBackend, playing: Bool,
                               concurrent: Bool = false) throws -> ViewerStage {
        try session(content.makeSession(backend: backend), of: content, playing: playing, concurrent: concurrent)
    }

    /// A stage that plays `session`, made from `content` elsewhere (the gallery makes it off the
    /// main thread, since packing and compiling a scene takes a while).
    public static func session(_ session: any PlayableSession, of content: ViewerContent, playing: Bool,
                               concurrent: Bool = false) throws -> ViewerStage {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ViewerError.rendering("no Metal device") }
        let scene = try RenderScene(device: device, visuals: content.visuals, worlds: content.worlds,
                                    poses: session.bodyPoses())
        let player: Player = concurrent
            ? try ConcurrentSessionPlayer(session: session, content: content, renderScene: scene, playing: playing)
            : SessionPlayer(session: session, renderScene: scene, playing: playing)
        let stage = try ViewerStage(player: player, device: device)
        if let player = player as? ConcurrentSessionPlayer { stage.installSettingsPanel(player: player) }
        return stage
    }
}

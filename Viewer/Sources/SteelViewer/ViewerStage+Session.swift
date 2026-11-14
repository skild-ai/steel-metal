import Metal
import SteelDemos
import SteelViewerRender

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

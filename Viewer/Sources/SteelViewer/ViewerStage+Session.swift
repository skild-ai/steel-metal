// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Solver
import Metal
import SteelViewerRender

extension ViewerStage {
    /// A stage that plays `content` on `backend`, on the default Metal device: with a
    /// `SessionPlayer` stepping on the main thread (headless capture, tests), or, `concurrent`, with
    /// a `ConcurrentSessionPlayer` stepping on a thread of its own (the window).
    public static func session(
        _ content: SimulationContent, backend: SteelBackend, playing: Bool,
        concurrent: Bool = false, drawsCollision: Bool? = nil
    ) throws -> ViewerStage {
        try session(
            SimulationSession(content: content, backend: backend), of: content, playing: playing, concurrent: concurrent, drawsCollision: drawsCollision
        )
    }

    /// A stage that plays `session`, made from `content` elsewhere (the gallery makes it off the
    /// main thread, since packing and compiling a scene takes a while).
    public static func session(
        _ session: SimulationSession, of content: SimulationContent, playing: Bool,
        concurrent: Bool = false, drawsCollision: Bool? = nil
    ) throws -> ViewerStage {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ViewerError.rendering("no Metal device") }
        let collision = drawsCollision ?? content.startsWithCollisionShapes
        let scene = try content.makeRenderScene(device: device, poses: session.bodyPoses(), collision: collision)
        let player: Player =
            concurrent
            ? try ConcurrentSessionPlayer(
                session: session, content: content, renderScene: scene, playing: playing, drawsCollision: collision)
            : SessionPlayer(session: session, renderScene: scene, playing: playing)
        let stage = try ViewerStage(player: player, device: device)
        if let player = player as? ConcurrentSessionPlayer { stage.installSettingsPanel(player: player) }
        return stage
    }
}

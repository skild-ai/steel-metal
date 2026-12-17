// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Solver
import SteelViewerRender

/// Draws a scene's initial frame without constructing a physics solver or compiling solver shaders.
@MainActor
private final class StaticPreviewPlayer: Player {
    let renderScene: RenderScene
    var isPlaying = false
    var speed: Double = 1
    let supportsSpeed = false
    let status: PlayerStatus

    init(content: SimulationContent, renderScene: RenderScene) {
        self.renderScene = renderScene
        status = PlayerStatus(
            title: content.name, backend: "preview", worlds: content.worlds,
            time: content.initialState.time, frame: 0, isPlaying: false, speed: 1, error: nil,
            notes: content.notes)
    }

    func advance(wallSeconds: Double) {}
    func stepOnce() {}
    func reset() {}
}

extension ViewerStage {
    /// A stage that draws `content` at frame 0 without constructing a solver or compiling physics
    /// shaders (used by `--headless --frames 0` and gallery thumbnails).
    public static func preview(
        of content: SimulationContent, drawsCollision: Bool? = nil
    ) throws -> ViewerStage {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ViewerError.rendering("no Metal device") }
        let collision = drawsCollision ?? content.startsWithCollisionShapes
        let scene = try content.makeRenderScene(
            device: device, poses: content.initialBodyPoses(), collision: collision)
        return try ViewerStage(player: StaticPreviewPlayer(content: content, renderScene: scene), device: device)
    }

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

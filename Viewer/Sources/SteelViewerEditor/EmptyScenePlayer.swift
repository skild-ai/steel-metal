// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import SteelViewer

/// Draw the authored floor before there are any bodies to simulate.
@MainActor
final class EmptyScenePlayer: Player {
    let renderScene: RenderScene
    var isPlaying = false
    var speed: Double = 1
    let supportsSpeed = false
    let status = PlayerStatus(
        title: "New Scene", backend: "Metal", worlds: 1, time: 0, frame: 0,
        isPlaying: false, speed: 1, error: nil, notes: [])

    init(device: MTLDevice, textures: SceneTextures? = nil) throws {
        let visuals = VisualScene(description: EditorScene().description)
        renderScene = try RenderScene(device: device, visuals: visuals, worlds: 1, poses: [], textures: textures)
    }

    func advance(wallSeconds: Double) {}
    func stepOnce() {}
    func reset() {}
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import MetalKit

/// The view's delegate: forwards to the renderer and times each draw call on the main thread for
/// the HUD.
@MainActor
final class FrameTimingDelegate: NSObject, MTKViewDelegate {
    private let stage: ViewerStage

    init(stage: ViewerStage) {
        self.stage = stage
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
        stage.renderer.mtkView(view, drawableSizeWillChange: size)
    }

    func draw(in view: MTKView) {
        // Acquiring the drawable can block until the display returns one; time it apart from the
        // renderer's own work (the view hands the same drawable to the renderer).
        _ = view.currentDrawable
        let begin = ContinuousClock.now
        stage.renderer.draw(in: view)
        let total = (ContinuousClock.now - begin) / .seconds(1)
        // The player's callback runs inside the draw call; the renderer's own share is the rest.
        stage.didDraw(rendererSeconds: max(total - stage.lastAdvanceSeconds, 0))
        (view as? OrbitMTKView)?.showPullMarks()
    }
}

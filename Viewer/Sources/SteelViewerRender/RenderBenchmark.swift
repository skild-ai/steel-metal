import Foundation
import MetalSimRenderer
import QuartzCore

/// Measures what a frame costs the renderer with the GPU kept busy (debug only): draws the current
/// scene `frames` times back to back offscreen, up to three frames in flight as in a window, so
/// clocks stay up and the result is the GPU-bound cost per frame rather than a burst after idling.
/// Enabled for headless runs by `STEEL_VIEWER_BENCH=<frames>`.
@MainActor
public enum RenderBenchmark {
    /// Milliseconds per frame over `frames` pipelined draws, after `warmUp` draws.
    public static func millisecondsPerFrame(stage: ViewerStage, width: Int, height: Int, frames: Int,
                                            warmUp: Int = 30) throws -> Double {
        let previous = stage.renderer.frameCompletionHandler
        let headless = GPUSimHeadlessRenderer(renderer: stage.renderer, width: width, height: height)
        let readback = stage.renderer.frameCompletionHandler
        // Offscreen drawables would otherwise be handed out at the display's refresh rate.
        (headless.view.layer as? CAMetalLayer)?.displaySyncEnabled = false
        defer { stage.renderer.frameCompletionHandler = previous }
        // Pipelined frames without readback; a synchronous frame (with readback) waits for them.
        func drain() throws {
            stage.renderer.frameCompletionHandler = readback
            _ = try headless.renderSynchronously(frames: 1)
            stage.renderer.frameCompletionHandler = nil
        }
        stage.renderer.frameCompletionHandler = nil
        for _ in 0..<warmUp { headless.view.draw() }
        try drain()
        let start = ContinuousClock.now
        for _ in 0..<frames { headless.view.draw() }
        try drain()
        return FrameProfile.seconds(ContinuousClock.now - start) * 1000 / Double(frames + 1)
    }
}

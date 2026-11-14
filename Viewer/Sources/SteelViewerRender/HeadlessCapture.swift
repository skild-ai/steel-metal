import Foundation
import MetalSimRenderer

/// Renders a player's simulation offscreen, one simulation frame per image: for CI, tests and
/// screenshots. The same renderer and stage as the window, without a window, drawn with the
/// renderer's reference quality (`RenderQuality.reference`) unless `STEEL_VIEWER_RENDER` says otherwise.
@MainActor
public final class HeadlessCapture {
    public let stage: ViewerStage
    private let headless: GPUSimHeadlessRenderer

    public init(stage: ViewerStage, width: Int = 1280, height: Int = 720) {
        precondition(width > 0 && height > 0)
        self.stage = stage
        stage.player.isPlaying = false
        stage.quality = RenderQuality.fromEnvironment(base: .reference)
        headless = GPUSimHeadlessRenderer(renderer: stage.renderer, width: width, height: height)
    }

    /// Draws the current state without stepping.
    public func render() throws -> GPUSimFramePixels {
        do {
            return try headless.renderSynchronously(frames: 1)
        } catch {
            throw ViewerError.rendering("\(error)")
        }
    }

    /// Steps one simulation frame without drawing.
    public func step() throws {
        stage.player.stepOnce()
        stage.player.advance(wallSeconds: 0)
        if let error = stage.player.status.error { throw ViewerError.simulation(error) }
    }

    /// Simulates `frames` frames and writes PNGs. When `output` ends in `.png`, it gets the last
    /// frame; otherwise it is a directory that gets every frame, `frame_0000.png` (the initial
    /// state) to `frame_<frames>.png`. Returns the files written.
    @discardableResult
    public func capture(frames: Int, to output: URL) throws -> [URL] {
        guard frames >= 0 else { throw ViewerError.invalidArgument("--frames must be nonnegative") }
        let everyFrame = output.pathExtension.lowercased() != "png"
        let directory = everyFrame ? output : output.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        } catch {
            throw ViewerError.invalidArgument("cannot create \(directory.path): \(error.localizedDescription)")
        }
        var written: [URL] = []
        func write(_ pixels: GPUSimFramePixels, _ url: URL) throws {
            do { try pixels.writePNG(to: url) } catch {
                throw ViewerError.rendering("cannot write \(url.path): \(error)")
            }
            written.append(url)
        }
        func name(_ index: Int) -> URL { directory.appendingPathComponent(String(format: "frame_%04d.png", index)) }
        if everyFrame { try write(try render(), name(0)) }
        for index in 0..<frames {
            try step()
            if everyFrame { try write(try render(), name(index + 1)) }
        }
        if !everyFrame { try write(try render(), output) }
        return written
    }
}

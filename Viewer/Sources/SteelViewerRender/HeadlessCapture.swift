// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CoreGraphics
import Foundation
import ImageIO
import MetalSimRenderer
import UniformTypeIdentifiers

/// Renders a player's simulation offscreen, one simulation frame per image: for CI, tests and
/// screenshots. The same renderer and stage as the window, without a window, drawn with the
/// renderer's reference quality (`RenderQuality.reference`) unless `STEEL_VIEWER_RENDER` says
/// otherwise. Images carry what the window draws over the scene (the drag marks while a body is
/// held), with a line one image pixel wide.
@MainActor
public final class HeadlessCapture {
    public let stage: ViewerStage
    private let headless: GPUSimHeadlessRenderer

    public init(
        stage: ViewerStage, width: Int = 1280, height: Int = 720,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws {
        precondition(width > 0 && height > 0)
        self.stage = stage
        stage.player.isPlaying = false
        let quality = try RenderQuality.fromEnvironment(environment, base: .reference)
        if quality.mode == .hq && !stage.supportsHQ {
            throw ViewerError.rendering(
                stage.deviceSupportsHQ
                    ? "HQ ray tracing is not supported for this scene"
                    : "HQ ray tracing is not supported on this GPU")
        }
        stage.quality = quality
        headless = GPUSimHeadlessRenderer(renderer: stage.renderer, width: width, height: height)
    }

    /// The renderer's image of the current state, without stepping (nothing drawn over it).
    public func render() throws -> GPUSimFramePixels {
        do {
            return try headless.renderSynchronously(frames: 1)
        } catch {
            throw ViewerError.rendering("\(error)")
        }
    }

    /// The current state as the window shows it, without stepping: the renderer's image with the
    /// drag marks over it.
    public func image() throws -> CGImage {
        let pixels = try render()
        let size = CGSize(width: pixels.width, height: pixels.height)
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
            let context = CGContext(
                data: nil, width: pixels.width, height: pixels.height, bitsPerComponent: 8,
                bytesPerRow: pixels.bytesPerRow, space: space,
                bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue),
            let data = context.data
        else {
            throw ViewerError.rendering("cannot make a \(pixels.width)x\(pixels.height) image context")
        }
        // Both are BGRA rows, top row first.
        pixels.pixels.withUnsafeBytes { data.copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        if let marks = stage.pullMarks(in: size) {
            context.translateBy(x: 0, y: size.height)
            context.scaleBy(x: 1, y: -1)
            marks.draw(in: context, lineWidth: 1)
        }
        guard let image = context.makeImage() else { throw ViewerError.rendering("cannot read the image context") }
        return image
    }

    /// Writes `image()` as a PNG.
    public func writePNG(to url: URL) throws {
        let image = try image()
        guard let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
        else {
            throw ViewerError.rendering("cannot write \(url.path)")
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw ViewerError.rendering("cannot write \(url.path)") }
    }

    /// Steps one simulation frame without drawing.
    public func step() throws {
        stage.player.stepOnce()
        stage.player.advance(wallSeconds: 0)
        if let error = stage.player.status.error { throw ViewerError.simulation(error) }
    }

    /// Simulates `frames` frames and writes PNGs of `image()`. When `output` ends in `.png`, it
    /// gets the last frame; otherwise it is a directory that gets every frame, `frame_0000.png` (the
    /// initial state) to `frame_<frames>.png`. Returns the files written.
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
        func write(_ url: URL) throws {
            try writePNG(to: url)
            written.append(url)
        }
        func name(_ index: Int) -> URL { directory.appendingPathComponent(String(format: "frame_%04d.png", index)) }
        if everyFrame { try write(name(0)) }
        for index in 0..<frames {
            try step()
            if everyFrame { try write(name(index + 1)) }
        }
        if !everyFrame { try write(output) }
        return written
    }
}

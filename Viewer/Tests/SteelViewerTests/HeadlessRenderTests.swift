// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Solver
import ImageIO
import Metal
import MetalSimRenderer
import simd
import Scene
import XCTest
@testable import SteelViewer
@testable import SteelViewerRender

/// Offscreen rendering through the same stage as the window: images are not blank, they change
/// as the simulation runs, and a body is drawn where the solver says it is.
@MainActor
final class HeadlessRenderTests: XCTestCase {
    static let width = 480, height = 300

    func capture(_ content: SimulationContent, backend: SteelBackend = .metal) throws -> HeadlessCapture {
        try HeadlessCapture(
            stage: try ViewerStage.session(content, backend: backend, playing: false),
            width: Self.width, height: Self.height)
    }

    /// Distinct colors in an image, a cheap test that something was drawn.
    func distinctColors(_ frame: GPUSimFramePixels) -> Int {
        var colors = Set<UInt32>()
        for i in stride(from: 0, to: frame.pixels.count - 3, by: 4 * 7) {
            let blue = UInt32(frame.pixels[i]), green = UInt32(frame.pixels[i + 1]), red = UInt32(frame.pixels[i + 2])
            colors.insert(red << 16 | green << 8 | blue)
        }
        return colors.count
    }

    func assertChanges(
        _ content: SimulationContent, frames: Int, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let capture = try capture(content)
        let first = try capture.render()
        for _ in 0..<frames { try capture.step() }
        let later = try capture.render()
        XCTAssertEqual(first.width, Self.width, file: file, line: line)
        XCTAssertGreaterThan(distinctColors(first), 20, "frame 0 is blank", file: file, line: line)
        XCTAssertGreaterThan(distinctColors(later), 20, "the later frame is blank", file: file, line: line)
        let changed = zip(first.pixels, later.pixels).filter { abs(Int($0) - Int($1)) > 8 }.count
        XCTAssertGreaterThan(changed, 200, "frame \(frames) looks like frame 0", file: file, line: line)
    }

    func testImportedSceneRendersAndMoves() throws {
        try assertChanges(Fixtures.folder(Fixtures.sceneIO("ragdoll")), frames: 30)
    }

    func testCaptureWritesFiles() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "steel-viewer-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let capture = try capture(Fixtures.probe())
        let frames = try capture.capture(frames: 2, to: directory)
        XCTAssertEqual(frames.map(\.lastPathComponent), ["frame_0000.png", "frame_0001.png", "frame_0002.png"])
        let file = directory.appendingPathComponent("last.png")
        XCTAssertEqual(try capture.capture(frames: 1, to: file), [file])
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path))
    }

    /// The red probe sphere's pixels are centred where the camera projects the solver's pose.
    func testBodyIsDrawnAtItsSolverPose() throws {
        let capture = try capture(Fixtures.probe(), backend: .cpu)
        for _ in 0..<20 { try capture.step() }
        let frame = try capture.render()
        let player = try XCTUnwrap(capture.stage.player as? SessionPlayer)
        let position = player.session.bodyPoses()[0].position
        XCTAssertLessThan(position.z, 0.8, "the probe has fallen")

        let renderer = capture.stage.renderer
        let clip =
            renderer.projectionMatrix(aspect: Float(Self.width) / Float(Self.height)) * renderer.viewMatrix
            * SIMD4(position, 1)
        let expected = SIMD2(
            (clip.x / clip.w + 1) / 2 * Float(Self.width), (1 - clip.y / clip.w) / 2 * Float(Self.height))

        var sum = SIMD2<Float>.zero, count: Float = 0
        for y in 0..<frame.height {
            for x in 0..<frame.width {
                let rgba = frame.rgba(x: x, y: y)
                if rgba.x > 120, rgba.y < 60, rgba.z < 60 {
                    sum += SIMD2(Float(x), Float(y))
                    count += 1
                }
            }
        }
        XCTAssertGreaterThan(count, 30, "the red probe is visible")
        let centroid = sum / max(count, 1)
        XCTAssertLessThan(simd_distance(centroid, expected), 2.5, "drawn at \(centroid), projected at \(expected)")
    }

    /// A cube whose eight corners carry texture coordinates (all inside one solid-coloured image).
    private static func cube(_ half: Float) -> VisualGeometry {
        let corners = (0..<8).map {
            SIMD3<Float>($0 & 1 == 0 ? -half : half, $0 & 2 == 0 ? -half : half, $0 & 4 == 0 ? -half : half)
        }
        let faces: [SIMD3<UInt32>] = [
            [0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
            [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5],
        ].map { SIMD3($0[0], $0[1], $0[2]) }
        return .mesh(vertices: corners, triangles: faces, flat: true)
    }

    /// A mesh carrying a texture is drawn with the image (times its white color), and texture
    /// coordinates that do not match the mesh are an error, not an untextured mesh.
    func testTexturedMeshesShowTheirImage() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "steel-viewer-texture-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let image = directory.appendingPathComponent("green.png")
        let context = try XCTUnwrap(
            CGContext(
                data: nil, width: 4, height: 4, bitsPerComponent: 8, bytesPerRow: 16,
                space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(CGColor(srgbRed: 0.1, green: 0.8, blue: 0.1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: 4, height: 4))
        let destination = try XCTUnwrap(
            CGImageDestinationCreateWithURL(image as CFURL, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, try XCTUnwrap(context.makeImage()), nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))

        var probe = Fixtures.probe(start: F3(0, 0, 0.6))
        let coordinates = (0..<8).map { SIMD2<Float>(Float($0 & 1), Float($0 >> 1 & 1)) }
        probe.visuals.shapes = [
            VisualShape(
                attachment: .body(0), geometry: Self.cube(0.25), color: .one,
                texture: VisualTexture(image: image, coordinates: coordinates))
        ]
        let capture = try capture(probe, backend: .cpu)
        XCTAssertEqual(capture.stage.textures.images, [image])
        let centre =
            capture.stage.renderer.projectionMatrix(aspect: Float(Self.width) / Float(Self.height))
            * capture.stage.renderer.viewMatrix * SIMD4(0, 0, 0.6, 1)
        let pixel = try capture.render().rgba(
            x: Int((centre.x / centre.w + 1) / 2 * Float(Self.width)),
            y: Int((1 - centre.y / centre.w) / 2 * Float(Self.height)))
        XCTAssertGreaterThan(Int(pixel.y), Int(pixel.x) + 60, "green, not the mesh's white: \(pixel)")
        XCTAssertGreaterThan(Int(pixel.y), Int(pixel.z) + 60, "green, not the mesh's white: \(pixel)")

        probe.visuals.shapes[0].texture?.coordinates.removeLast()
        XCTAssertThrowsError(try ViewerStage.session(probe, backend: .cpu, playing: false))
    }

    /// A floor above or below z = 0 is drawn by lowering everything, camera included, onto the
    /// renderer's ground; the drag marks follow.
    func testALoweredFloorMovesTheWholeView() throws {
        var probe = Fixtures.probe(start: F3(0, 0, -0.5))
        probe.visuals.showsGround = true
        probe.visuals.groundHeight = -0.75
        let stage = try ViewerStage.session(probe, backend: .cpu, playing: false)
        let scene = stage.player.renderScene
        XCTAssertEqual(scene.floorOffset, SIMD3(0, 0, 0.75))
        XCTAssertEqual(scene.worldOffsets, [SIMD3(0, 0, 0.75)])
        XCTAssertEqual(scene.camera.target, SIMD3(0, 0, 0.6 + 0.75))
        // The probe (simulation z = -0.5) is drawn at z = 0.25, where a ray through it grabs it.
        let eye = SIMD3<Float>(0, -5, 0.25), forward = SIMD3<Float>(0, 1, 0)
        XCTAssertTrue(stage.player.grab(PointerRay(origin: eye, direction: forward, eye: eye, forward: forward)))
        let line = try XCTUnwrap(stage.player.pullLine)
        XCTAssertLessThan(simd_distance(line.grab, SIMD3(0, -0.1, 0.25)), 1e-5)
        let session = try XCTUnwrap(stage.player as? SessionPlayer).session
        XCTAssertLessThan(
            simd_distance(session.spring?.target ?? .zero, SIMD3(0, -0.1, -0.5)), 1e-5,
            "the spring works in the simulation frame")
    }

    /// Multi-world pose scenes only support Fast rendering: `supportsHQ` must be false, `mode=hq`
    /// overrides must be rejected before drawing, and attempting HQ must leave Fast rendering usable.
    func testTwoWorldSceneDisablesHQAndKeepsFastUsable() throws {
        let twoWorlds = Fixtures.probe(start: F3(0, 0, 0.6), worlds: 2)
        let stage = try ViewerStage.session(twoWorlds, backend: .cpu, playing: false)
        XCTAssertFalse(stage.supportsHQ, "multi-world pose scenes do not support HQ ray tracing")

        XCTAssertThrowsError(
            try HeadlessCapture(
                stage: stage, width: Self.width, height: Self.height,
                environment: ["STEEL_VIEWER_RENDER": "mode=hq"]),
            "mode=hq override must be rejected before drawing on unsupported scenes"
        )

        let capture = try HeadlessCapture(
            stage: stage, width: Self.width, height: Self.height, environment: [:])
        _ = try capture.render()
        XCTAssertNil(stage.rendererError)

        // Switching to HQ on an unsupported scene is clamped back to Fast so the renderer is never poisoned.
        stage.quality.mode = .hq
        XCTAssertEqual(stage.quality.mode, .fast)
        XCTAssertEqual(stage.rendererOptions.lightingMode, .lightweight)
        _ = try capture.render()
        XCTAssertNil(stage.rendererError)

        // Switching a single-world HQ stage to a two-world player rechecks supportsHQ and drops back to Fast.
        let oneWorld = Fixtures.probe(start: F3(0, 0, 0.6), worlds: 1)
        let singleStage = try ViewerStage.session(oneWorld, backend: .cpu, playing: false)
        if singleStage.supportsHQ {
            singleStage.quality.mode = .hq
            XCTAssertEqual(singleStage.quality.mode, .hq)
        }
        let twoWorldSession = try SimulationSession(content: twoWorlds, backend: .cpu)
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let twoWorldRenderScene = try RenderScene(
            device: device, visuals: twoWorlds.visuals, worlds: twoWorlds.worlds,
            poses: twoWorlds.initialBodyPoses(), textures: singleStage.textures)
        let twoWorldPlayer = SessionPlayer(
            session: twoWorldSession, renderScene: twoWorldRenderScene, playing: false)
        try singleStage.replace(player: twoWorldPlayer)
        XCTAssertFalse(singleStage.supportsHQ)
        XCTAssertEqual(singleStage.quality.mode, .fast)
        let afterSwitch = try HeadlessCapture(
            stage: singleStage, width: Self.width, height: Self.height, environment: [:])
        _ = try afterSwitch.render()
        XCTAssertNil(singleStage.rendererError)
    }
}

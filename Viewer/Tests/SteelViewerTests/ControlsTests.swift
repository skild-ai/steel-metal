// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Solver
import Metal
import MetalSimRenderer
import simd
import XCTest
@testable import SteelViewer
@testable import SteelViewerRender

/// Command line, HUD text, camera gestures and the external player.
final class ArgumentsTests: XCTestCase {
    func testParsesSceneOptions() throws {
        let parsed = try ViewerArguments.parse([
            "scene", "/tmp/scene", "--backend", "metal", "--worlds", "16",
            "--paused", "--no-controller",
        ])
        XCTAssertEqual(parsed.command, .load("scene", URL(fileURLWithPath: "/tmp/scene")))
        XCTAssertEqual(parsed.backend, .metal)
        XCTAssertEqual(parsed.worlds, 16)
        XCTAssertTrue(parsed.paused)
        XCTAssertFalse(parsed.runsController)
        XCTAssertNil(parsed.headless)
    }

    func testParsesHeadlessOptions() throws {
        let parsed = try ViewerArguments.parse([
            "urdf", "/tmp/s", "--headless", "--frames", "30", "--output", "/tmp/a.png",
            "--size", "640x480", "--backend", "cpu",
        ])
        XCTAssertEqual(parsed.command, .load("urdf", URL(fileURLWithPath: "/tmp/s")))
        XCTAssertEqual(
            parsed.headless,
            ViewerArguments.Headless(
                frames: 30, output: URL(fileURLWithPath: "/tmp/a.png"),
                width: 640, height: 480))
        XCTAssertEqual(parsed.backend, .cpu)
    }

    func testRejectsBadCommandLines() throws {
        for arguments in [
            ["demo"], ["demo", "pyramid"], ["deformables"], ["scene", "/tmp/x", "--worlds", "0"], ["scene", "/tmp/x", "--backend", "gpu"],
            ["urdf", "/tmp/s", "--scale", "2"], ["scene", "/tmp/x", "--headless"],
            ["scene", "/tmp/x", "--frames", "3"], ["bogus"], ["scene", "/tmp/x", "--size", "10x10"],
        ] {
            XCTAssertThrowsError(try ViewerArguments.parse(arguments), "\(arguments)") { error in
                guard case .invalidArgument = error as? ViewerError else { return XCTFail("\(arguments): \(error)") }
            }
        }
        let window = try ViewerArguments.parse([
            "scene", "/tmp/x", "--quit-after", "8", "--capture-gputrace", "/tmp/f.gputrace",
            "--capture-frames", "2",
        ]).window
        XCTAssertEqual(window.quitAfter, 8)
        XCTAssertEqual(window.gpuTrace?.path, "/tmp/f.gputrace")
        XCTAssertEqual(window.captureFrames, 2)
        for bad in [
            ["scene", "/tmp/x", "--capture-gputrace", "/tmp/f.trace"],
            ["scene", "/tmp/x", "--quit-after", "0"],
            ["scene", "/tmp/x", "--headless", "--output", "/tmp/x.png", "--quit-after", "1"],
        ] {
            XCTAssertThrowsError(try ViewerArguments.parse(bad), "\(bad)")
        }
        XCTAssertEqual(try ViewerArguments.parse([]).command, .help)
        XCTAssertThrowsError(try ViewerArguments.parse(["list"]))
        XCTAssertTrue(ViewerArguments.usage.contains("cpu, metal"), "backends come from SteelBackend")
    }

    func testParsesTheGalleryCommand() throws {
        XCTAssertEqual(
            try ViewerArguments.parse(["gallery", "/tmp/scenes"]).command, .gallery(URL(fileURLWithPath: "/tmp/scenes"))
        )
        for bad in [["gallery"], ["gallery", "--backend"], ["gallery", "/tmp/scenes", "--backend", "metal"]] {
            XCTAssertThrowsError(try ViewerArguments.parse(bad), "\(bad)")
        }
    }

    func testSceneIndexGroupsByCategoryInIndexOrder() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "scene-index-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(
            """
            [{"name": "a", "title": "A", "about": "first", "category": "Robots", "short": "1"},
             {"name": "b", "title": "B", "about": "second", "mode": "serial"},
             {"name": "c", "title": "C", "about": "third", "category": "Robots"}]
            """.utf8
        ).write(to: directory.appendingPathComponent("index.json"))
        let index = try SceneIndex(directory: directory)
        XCTAssertEqual(index.categories.map(\.name), ["Robots", "Scenes"])
        XCTAssertEqual(index.categories.map { $0.entries.map(\.name) }, [["a", "c"], ["b"]])
        XCTAssertEqual(index.entries[0].short, "1")
        XCTAssertEqual(index.folder(of: index.entries[1]).lastPathComponent, "b")
        XCTAssertThrowsError(try SceneIndex(directory: directory.appendingPathComponent("missing")))
        XCTAssertEqual(index.entries.map(\.name), ["a", "b", "c"])
        XCTAssertEqual(index.entries[0].solveMode, .colored)
        XCTAssertEqual(index.entries[1].solveMode, .serial)
        try Data(#"[{"name":"x","title":"X","about":"test","mode":"typo"}]"#.utf8)
            .write(to: directory.appendingPathComponent("index.json"))
        XCTAssertThrowsError(try SceneIndex(directory: directory))
    }
}

final class HUDAndCameraTests: XCTestCase {
    func testHUDLinesArePerFrame() {
        var status = PlayerStatus(
            title: "pyramid", backend: "metal", worlds: 4, time: 1.5, frame: 90,
            isPlaying: false, speed: 1, error: nil, notes: [])
        XCTAssertEqual(HUDText.lines(status), ["Frame 90 · 1.50 s"])
        status.substeps = 4
        status.millisecondsPerFrame = 5
        XCTAssertEqual(HUDText.lines(status), ["Frame 90 · 1.50 s", "Sim 5.0 ms"])
    }

    func testHUDShowsOnlyClockAndMeasuredTimes() {
        var status = PlayerStatus(
            title: "box_turn", backend: "metal", worlds: 1, time: 2, frame: 120,
            isPlaying: true, speed: 1, error: nil, notes: ["a", "b", "c"])
        status.substeps = 4
        status.millisecondsPerFrame = 2.4
        status.renderMilliseconds = 2.8
        status.solverPath = "metal, immediate response, built-in contacts"
        status.renderPath = RenderQuality().summary
        status.notices = ["row capacity grew 1x"]
        status.canPull = true
        status.realTimeFactor = 0.62
        XCTAssertTrue(status.isBehindRealTime)
        XCTAssertEqual(HUDText.lines(status), ["Frame 120 · 2.00 s", "Sim 2.4 ms · Render 2.8 ms"])
        status.realTimeFactor = 0.99
        XCTAssertFalse(status.isBehindRealTime)
        status.isPlaying = false
        status.realTimeFactor = 0.1
        XCTAssertFalse(status.isBehindRealTime, "a paused scene is not behind")
    }

    /// OrbitControls' rates: a drag across the view's height turns a full circle, dragging down
    /// looks from higher up, the camera stays above the floor, and a wheel turn of 100 pixels
    /// dollies by 5%.
    func testOrbitAndDollyAsOrbitControls() {
        let start = VisualCamera(target: SIMD3(1, 2, 0.5), distance: 4)
        XCTAssertEqual(
            simd_distance(VisualCamera(eye: start.eye, target: start.target).eye, start.eye), 0, accuracy: 1e-5)
        var camera = OrbitCamera(start)
        camera.rotate(dx: 200, dy: 0, viewHeight: 800)
        XCTAssertEqual(
            camera.orbit.azimuth, start.azimuth - .pi / 2, accuracy: 1e-5, "a quarter height turns a quarter")
        camera.rotate(dx: 0, dy: 40, viewHeight: 800)
        XCTAssertEqual(
            camera.orbit.elevation, start.elevation + .pi / 10, accuracy: 1e-5, "dragging down looks from higher up")
        camera.rotate(dx: 0, dy: 10_000, viewHeight: 800)
        XCTAssertEqual(camera.orbit.elevation, OrbitCamera.maximumElevation)
        camera.rotate(dx: 0, dy: -10_000, viewHeight: 800)
        XCTAssertEqual(camera.orbit.elevation, OrbitCamera.minimumElevation, "never below the floor")

        var dolly = OrbitCamera(start)
        dolly.dolly(wheelPixels: -100)
        XCTAssertEqual(dolly.orbit.distance, 4 * 0.95, accuracy: 1e-5, "scrolling up dollies in")
        dolly.dolly(wheelPixels: 200)
        XCTAssertEqual(dolly.orbit.distance, 4 / 0.95, accuracy: 1e-5)
        dolly.dolly(wheelPixels: .nan)
        XCTAssertEqual(dolly.orbit.distance, 4 / 0.95, accuracy: 1e-5)
    }

    /// Panning keeps the point under the pointer at the target's depth under the pointer.
    @MainActor
    func testPanFollowsThePointer() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let renderer = try GPUSimRenderer(device: device, scene: nil)
        let start = VisualCamera(target: SIMD3(1, 2, 0.5), distance: 4, fieldOfView: 40)
        let size = CGSize(width: 1000, height: 600)
        var camera = OrbitCamera(start)
        camera.pan(dx: 120, dy: -45, viewHeight: Float(size.height))
        camera.apply(to: renderer)
        let marks = try XCTUnwrap(
            PullMarks(PullLine(grab: start.target, target: start.target), renderer: renderer, size: size))
        XCTAssertEqual(marks.target.x, 500 + 120, accuracy: 0.01)
        XCTAssertEqual(marks.target.y, 300 - 45, accuracy: 0.01)
        XCTAssertEqual(OrbitCamera(renderer: renderer), camera, "the renderer keeps the orbit and its lens")
    }

    @MainActor
    func testOrbitPreservesDepthForThinSurfaceOverlays() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let renderer = try GPUSimRenderer(device: device, scene: nil)
        OrbitCamera(VisualCamera(target: .zero, distance: 4)).apply(to: renderer)
        let projection = renderer.projectionMatrix(aspect: 1)
        let surface = projection * SIMD4<Float>(0, 0, -4, 1)
        let label = projection * SIMD4<Float>(0, 0, -3.9999, 1)
        let surfaceDepth = surface.z / surface.w
        let labelDepth = label.z / label.w
        // Leave space for rounding when projecting and rasterizing the two surfaces.
        XCTAssertGreaterThanOrEqual(surfaceDepth - labelDepth, 4 * surfaceDepth.ulp)
    }

    func testGesturesMapAsOrbitControls() {
        XCTAssertEqual(CameraGesture(button: .left, swapsRotateAndPan: false), .rotate)
        XCTAssertEqual(CameraGesture(button: .left, swapsRotateAndPan: true), .pan)
        XCTAssertEqual(CameraGesture(button: .right, swapsRotateAndPan: false), .pan)
        XCTAssertEqual(CameraGesture(button: .right, swapsRotateAndPan: true), .rotate)
        XCTAssertEqual(CameraGesture(button: .middle, swapsRotateAndPan: false), .dolly)
        XCTAssertNil(CameraGesture(button: .other, swapsRotateAndPan: false))

        let trackpad = WheelDelta(scrollingDeltaY: 3, isPrecise: true)
        XCTAssertEqual(trackpad.pixels, -3, "scrolling up is a negative deltaY")
        XCTAssertEqual(trackpad.dollyPixels, -3)
        XCTAssertEqual(WheelDelta(scrollingDeltaY: -1, isPrecise: false).pixels, 16, "a wheel line is 16 pixels")
        let pinch = WheelDelta(magnification: 0.1)
        XCTAssertEqual(pinch.pixels, -100 * log(1.1), accuracy: 1e-4, "spreading the fingers zooms in")
        XCTAssertEqual(pinch.dollyPixels, -1000 * log(1.1), accuracy: 1e-3, "OrbitControls multiplies a pinch by 10")
    }

    func testRenderQualityHQOptionsAndEnvironment() throws {
        var options = GPUSimRenderOptions()
        let parsed = try RenderQuality.fromEnvironment([
            "STEEL_VIEWER_RENDER":
                "mode=hq,denoiser=oidn,bounces=4,transmission=8,diffuse_samples=2,shadow_samples=3,reflection_samples=2,hq_scale=0.5,ground=0"
        ])
        XCTAssertEqual(parsed.mode, .hq)
        XCTAssertEqual(parsed.hqDenoiser, .oidn)
        XCTAssertEqual(parsed.hqDiffuseBounces, 4)
        XCTAssertEqual(parsed.hqTransmissionBounces, 8)
        XCTAssertEqual(parsed.hqDiffuseSamples, 2)
        XCTAssertEqual(parsed.hqShadowSamples, 3)
        XCTAssertEqual(parsed.hqReflectionSamples, 2)
        XCTAssertEqual(parsed.hqReconstructionScale, 0.5, accuracy: 1e-6)
        XCTAssertFalse(parsed.groundPlane)
        XCTAssertTrue(parsed.summary.contains("HQ ray tracing"))
        XCTAssertTrue(parsed.summary.contains("OIDN 3"))
        XCTAssertTrue(parsed.summary.contains("4 diffuse bounces"))
        // When OIDN 3 is requested but the renderer fell back to MetalFX, the HUD reflects MetalFX.
        let fallbackSummary = parsed.summary(activeDenoiser: .metalFX)
        XCTAssertTrue(fallbackSummary.contains("MetalFX"), fallbackSummary)
        XCTAssertFalse(fallbackSummary.contains("OIDN 3"), fallbackSummary)
        XCTAssertTrue(parsed.summary(activeDenoiser: .oidn3).contains("OIDN 3"))

        parsed.apply(to: &options, sceneHasGround: true)
        XCTAssertEqual(options.lightingMode, .qualityBeta)
        XCTAssertTrue(options.rayTracingDenoising)
        XCTAssertEqual(options.denoiser, .oidn3)
        XCTAssertEqual(options.rayTracingQuality.diffuseBounces, 4)
        XCTAssertEqual(options.rayTracingQuality.transmissionInterfaces, 8)
        XCTAssertEqual(options.rayTracingQuality.diffuseSamples, 2)
        XCTAssertEqual(options.rayTracingQuality.shadowSamples, 3)
        XCTAssertEqual(options.rayTracingQuality.reflectionSamples, 2)
        XCTAssertEqual(options.reconstructionScale, 0.5, accuracy: 1e-6)
        XCTAssertFalse(options.showsGroundPlane)

        var offQuality = parsed
        offQuality.hqDenoiser = .off
        offQuality.apply(to: &options, sceneHasGround: true)
        XCTAssertFalse(options.rayTracingDenoising)
        XCTAssertEqual(options.reconstructionScale, 1.0, accuracy: 1e-6)

        var metalFXQuality = parsed
        metalFXQuality.hqDenoiser = .metalFX
        metalFXQuality.apply(to: &options, sceneHasGround: true)
        XCTAssertTrue(options.rayTracingDenoising)
        XCTAssertEqual(options.denoiser, .metalFX)
        XCTAssertEqual(options.reconstructionScale, 0.5, accuracy: 1e-6)

        // Finite extreme numbers clamp safely in Double before Int conversion instead of trapping.
        let extremeHigh = try RenderQuality.fromEnvironment([
            "STEEL_VIEWER_RENDER":
                "mode=hq,bounces=1e40,transmission=1e40,diffuse_samples=1e40,shadow_samples=1e40,reflection_samples=1e40,scale=1e40,hq_scale=1e40"
        ])
        XCTAssertEqual(extremeHigh.hqDiffuseBounces, RenderQuality.hqDiffuseBounceRange.upperBound)
        XCTAssertEqual(extremeHigh.hqTransmissionBounces, RenderQuality.hqTransmissionBounceRange.upperBound)
        XCTAssertEqual(extremeHigh.hqDiffuseSamples, RenderQuality.hqDiffuseSampleRange.upperBound)
        XCTAssertEqual(extremeHigh.hqShadowSamples, RenderQuality.hqSampleRange.upperBound)
        XCTAssertEqual(extremeHigh.hqReflectionSamples, RenderQuality.hqSampleRange.upperBound)
        XCTAssertEqual(extremeHigh.resolutionScale, RenderQuality.resolutionScales.upperBound, accuracy: 1e-6)
        XCTAssertEqual(extremeHigh.hqReconstructionScale, RenderQuality.hqReconstructionScales.upperBound, accuracy: 1e-6)

        let extremeLow = try RenderQuality.fromEnvironment([
            "STEEL_VIEWER_RENDER":
                "mode=hq,bounces=-1e40,transmission=-1e40,diffuse_samples=-1e40,shadow_samples=-1e40,reflection_samples=-1e40,scale=-1e40,hq_scale=-1e40"
        ])
        XCTAssertEqual(extremeLow.hqDiffuseBounces, RenderQuality.hqDiffuseBounceRange.lowerBound)
        XCTAssertEqual(extremeLow.hqTransmissionBounces, 0)
        XCTAssertEqual(extremeLow.hqDiffuseSamples, RenderQuality.hqDiffuseSampleRange.lowerBound)
        XCTAssertEqual(extremeLow.hqShadowSamples, RenderQuality.hqSampleRange.lowerBound)
        XCTAssertEqual(extremeLow.hqReflectionSamples, RenderQuality.hqSampleRange.lowerBound)
        XCTAssertEqual(extremeLow.resolutionScale, RenderQuality.resolutionScales.lowerBound, accuracy: 1e-6)
        XCTAssertEqual(extremeLow.hqReconstructionScale, RenderQuality.hqReconstructionScales.lowerBound, accuracy: 1e-6)

        // Nonfinite numbers fail closed with the offending key and value.
        for bad in [
            "bounces=nan", "bounces=inf", "transmission=-inf",
            "diffuse_samples=nan", "shadow_samples=inf", "reflection_samples=nan",
            "scale=nan", "hq_scale=inf",
        ] {
            let parts = bad.split(separator: "=").map(String.init)
            XCTAssertThrowsError(try RenderQuality.fromEnvironment(["STEEL_VIEWER_RENDER": bad])) { error in
                let msg = "\(error)"
                XCTAssertTrue(msg.contains(parts[0]), "expected key \(parts[0]) in error: \(msg)")
                XCTAssertTrue(msg.contains(parts[1]), "expected value \(parts[1]) in error: \(msg)")
            }
        }

        // Explicit sub-native hq_scale is rejected when denoising is off, while 1.0 or omitted is allowed.
        XCTAssertThrowsError(try RenderQuality.fromEnvironment([
            "STEEL_VIEWER_RENDER": "mode=hq,denoiser=off,hq_scale=0.5"
        ])) { error in
            XCTAssertTrue("\(error)".contains("hq_scale=0.5"))
        }
        XCTAssertNoThrow(try RenderQuality.fromEnvironment([
            "STEEL_VIEWER_RENDER": "mode=hq,denoiser=off"
        ]))
        XCTAssertNoThrow(try RenderQuality.fromEnvironment([
            "STEEL_VIEWER_RENDER": "mode=hq,denoiser=off,hq_scale=1.0"
        ]))
    }
}

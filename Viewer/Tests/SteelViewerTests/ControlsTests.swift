import Metal
import MetalSimRenderer
import simd
import SteelDemos
import XCTest
@testable import SteelViewer
@testable import SteelViewerRender

/// Command line, HUD text, camera gestures and the external player.
final class ArgumentsTests: XCTestCase {
    func testParsesDemoOptions() throws {
        let parsed = try ViewerArguments.parse([
            "demo", "robotdrop", "--backend", "metal", "--worlds", "16",
            "--paused", "--no-controller", "--param", "slack=1.1",
        ])
        XCTAssertEqual(parsed.command, .demo("robotdrop"))
        XCTAssertEqual(parsed.configuration.backend, .metal)
        XCTAssertEqual(parsed.configuration.worlds, 16)
        XCTAssertEqual(parsed.configuration.params, ["slack": 1.1])
        XCTAssertTrue(parsed.paused)
        XCTAssertFalse(parsed.configuration.usesDefaultController)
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
        XCTAssertEqual(parsed.configuration.backend, .cpu)
    }

    func testRejectsBadCommandLines() throws {
        for arguments in [
            ["demo"], ["demo", "x", "--worlds", "0"], ["demo", "x", "--backend", "gpu"],
            ["urdf", "/tmp/s", "--scale", "2"], ["demo", "x", "--fixed"], ["demo", "x", "--headless"],
            ["demo", "x", "--frames", "3"], ["bogus"], ["demo", "x", "--size", "10x10"],
        ] {
            XCTAssertThrowsError(try ViewerArguments.parse(arguments), "\(arguments)") { error in
                guard case .invalidArgument = error as? ViewerError else { return XCTFail("\(arguments): \(error)") }
            }
        }
        let window = try ViewerArguments.parse([
            "demo", "pyramid", "--quit-after", "8", "--capture-gputrace", "/tmp/f.gputrace",
            "--capture-frames", "2",
        ]).window
        XCTAssertEqual(window.quitAfter, 8)
        XCTAssertEqual(window.gpuTrace?.path, "/tmp/f.gputrace")
        XCTAssertEqual(window.captureFrames, 2)
        for bad in [
            ["demo", "pyramid", "--capture-gputrace", "/tmp/f.trace"],
            ["demo", "pyramid", "--quit-after", "0"],
            ["demo", "pyramid", "--headless", "--output", "/tmp/x.png", "--quit-after", "1"],
        ] {
            XCTAssertThrowsError(try ViewerArguments.parse(bad), "\(bad)")
        }
        XCTAssertEqual(try ViewerArguments.parse([]).command, .help)
        XCTAssertEqual(try ViewerArguments.parse(["list"]).command, .list)
        XCTAssertTrue(ViewerArguments.usage.contains("cpu, metal"), "backends come from DemoBackend")
    }

    func testParsesTheGalleryCommand() throws {
        XCTAssertEqual(
            try ViewerArguments.parse(["gallery", "/tmp/scenes"]).command, .gallery(URL(fileURLWithPath: "/tmp/scenes"))
        )
        XCTAssertEqual(try ViewerArguments.parse(["gallery"]).command, .gallery(nil))
        for bad in [["gallery", "--backend"], ["gallery", "/tmp/scenes", "--backend", "metal"]] {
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
             {"name": "b", "title": "B", "about": "second"},
             {"name": "c", "title": "C", "about": "third", "category": "Robots"}]
            """.utf8
        ).write(to: directory.appendingPathComponent("index.json"))
        let index = try SceneIndex(directory: directory)
        XCTAssertEqual(index.categories.map(\.name), ["Robots", "Scenes"])
        XCTAssertEqual(index.categories.map { $0.entries.map(\.name) }, [["a", "c"], ["b"]])
        XCTAssertEqual(index.entries[0].short, "1")
        XCTAssertEqual(index.folder(of: index.entries[1]).lastPathComponent, "b")
        XCTAssertThrowsError(try SceneIndex(directory: directory.appendingPathComponent("missing")))
        let combined = try SceneIndex(galleryDirectory: directory)
        XCTAssertEqual(combined.entries.suffix(3).map(\.name), ["a", "b", "c"])
        XCTAssertEqual(combined.folder(of: index.entries[0]), index.folder(of: index.entries[0]))
        let screw = try XCTUnwrap(combined.entries.first { $0.name == "skild-basic-mimic-joint" })
        XCTAssertTrue(FileManager.default.fileExists(atPath: combined.folder(of: screw).appendingPathComponent("scene.bin").path))
        try Data(#"[{"name":"x","title":"X","about":"test","mode":"typo"}]"#.utf8)
            .write(to: directory.appendingPathComponent("index.json"))
        XCTAssertThrowsError(try SceneIndex(galleryDirectory: directory))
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
}

@MainActor
final class ExternalPlayerTests: XCTestCase {
    func testStepsUntilTheLoopIsDone() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let probe = Fixtures.probe()
        let session = try SimulationSession(content: probe, backend: .cpu)
        let scene = try RenderScene(device: device, visuals: probe.visuals, worlds: 1, poses: session.bodyPoses())
        var calls = 0
        let player = ExternalPlayer(renderScene: scene, title: "loop", playing: true, time: { Double(calls) }) {
            calls += 1
            return calls < 3
        }
        player.advance(wallSeconds: 0.016)
        player.advance(wallSeconds: 0.016)
        XCTAssertFalse(player.isFinished)
        player.advance(wallSeconds: 0.016)
        XCTAssertTrue(player.isFinished)
        player.advance(wallSeconds: 0.016)
        XCTAssertEqual(calls, 3, "a finished loop is not called again")
        XCTAssertEqual(player.status.time, 3)
        XCTAssertFalse(player.status.isPlaying)
    }

    func testPausedLoopStepsOnRequestAndReportsErrors() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let probe = Fixtures.probe()
        let session = try SimulationSession(content: probe, backend: .cpu)
        let scene = try RenderScene(device: device, visuals: probe.visuals, worlds: 1, poses: session.bodyPoses())
        struct Boom: Error {}
        var calls = 0
        let player = ExternalPlayer(renderScene: scene, title: "loop", playing: false, time: { 0 }) {
            calls += 1
            throw Boom()
        }
        player.advance(wallSeconds: 0.016)
        XCTAssertEqual(calls, 0)
        player.stepOnce()
        player.advance(wallSeconds: 0.016)
        XCTAssertEqual(calls, 1)
        XCTAssertTrue(player.isFinished)
        XCTAssertNotNil(player.status.error)
    }
}

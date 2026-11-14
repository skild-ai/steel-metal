import MetalSimRenderer
import simd
import SteelDemos
import XCTest
@testable import SteelViewer
@testable import SteelViewerRender

/// Offscreen rendering through the same stage as the window: images are not blank, they change
/// as the simulation runs, and a body is drawn where the solver says it is.
@MainActor
final class HeadlessRenderTests: XCTestCase {
    static let width = 480, height = 300

    func capture(_ content: SimulationContent, backend: DemoBackend = .metal(.serial)) throws -> HeadlessCapture {
        HeadlessCapture(stage: try ViewerStage.session(content, backend: backend, playing: false),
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

    func assertChanges(_ content: SimulationContent, frames: Int, file: StaticString = #filePath, line: UInt = #line) throws {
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

    func testPyramidRenders() throws {
        try assertChanges(try SimulationContent.demo(named: "pyramid", configuration: Fixtures.configuration()), frames: 45)
    }

    func testRobotDropRenders() throws {
        try assertChanges(try SimulationContent.demo(named: "robotdrop", configuration: Fixtures.configuration()), frames: 30)
    }

    func testSceneFolderRenders() throws {
        try assertChanges(try SimulationContent.sceneFolder(at: Fixtures.golden("floating_base")), frames: 20)
    }

    func testCaptureWritesFiles() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("steel-viewer-\(UUID().uuidString)")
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
        let clip = renderer.projectionMatrix(aspect: Float(Self.width) / Float(Self.height)) * renderer.viewMatrix
            * SIMD4(position, 1)
        let expected = SIMD2((clip.x / clip.w + 1) / 2 * Float(Self.width), (1 - clip.y / clip.w) / 2 * Float(Self.height))

        var sum = SIMD2<Float>.zero, count: Float = 0
        for y in 0..<frame.height {
            for x in 0..<frame.width {
                let rgba = frame.rgba(x: x, y: y)
                if rgba.x > 120, rgba.y < 60, rgba.z < 60 { sum += SIMD2(Float(x), Float(y)); count += 1 }
            }
        }
        XCTAssertGreaterThan(count, 30, "the red probe is visible")
        let centroid = sum / max(count, 1)
        XCTAssertLessThan(simd_distance(centroid, expected), 2.5, "drawn at \(centroid), projected at \(expected)")
    }
}

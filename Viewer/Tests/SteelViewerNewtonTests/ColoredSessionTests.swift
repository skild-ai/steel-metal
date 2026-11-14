import Foundation
import simd
import SteelDemos
import SteelViewer
import SteelViewerNewton
import SteelViewerRender
import XCTest

/// Scene folders on the colored backend through the viewer: the folder is packed and stepped by
/// `SteelColored`, and the viewer only draws it.
final class ColoredSessionTests: XCTestCase {
    private func content(_ folder: URL) throws -> ViewerContent {
        NewtonSceneFolderLoader.register()
        let entry = try XCTUnwrap(ContentLoaders.entry("scene"))
        return try entry.content(ContentLoadRequest(url: folder), backend: .colored)
    }

    /// d6, linkages and ragdoll use joints the serial solvers' model cannot express; the colored
    /// backend runs them, because nothing is compiled for those solvers on this path.
    func testScenesTheSerialModelCannotExpressRunOnColored() throws {
        for name in ["d6", "linkages", "ragdoll", "kinematic", "load_friction"] {
            let session = try content(NewtonFixtures.sceneIO(name)).makeSession(backend: .colored)
            XCTAssertEqual(session.settings.backend, .colored, name)
            let before = session.bodyPoses()
            try session.step(frames: 30)
            let after = session.bodyPoses()
            XCTAssertEqual(session.frame, 30, name)
            XCTAssertEqual(session.time, 30 * Double(session.frameDt), accuracy: 1e-5, name)
            XCTAssertTrue(after.allSatisfy { $0.position.x.isFinite && $0.position.y.isFinite && $0.position.z.isFinite }, "\(name) is not finite")
            XCTAssertTrue(session.solverPath.hasPrefix("colored"), name)
            try session.reset()
            for (a, b) in zip(session.bodyPoses(), before) { XCTAssertEqual(a.position, b.position, "\(name) did not reset") }
            XCTAssertEqual(session.frame, 0, name)
        }
    }

    func testSettingsChangeWhatTheBackendAllowsAndRefuseTheRest() throws {
        // bounce: a ball dropped onto the ground.
        let falling = try content(NewtonFixtures.golden("bounce")).makeSession(backend: .colored)
        let session = try content(NewtonFixtures.golden("bounce")).makeSession(backend: .colored)
        var settings = session.settings
        settings.substeps = 2
        settings.gravityScale = 0
        try session.apply(settings)
        XCTAssertEqual(session.settings.substeps, 2)
        let before = session.bodyPoses()
        try session.step(frames: 10)
        try falling.step(frames: 10)
        // Without gravity nothing falls; with it the ball has dropped.
        for (a, b) in zip(session.bodyPoses(), before) { XCTAssertEqual(a.position.z, b.position.z, accuracy: 1e-4) }
        XCTAssertTrue(zip(falling.bodyPoses(), before).contains { $0.position.z < $1.position.z - 0.01 })

        var other = session.settings
        other.backend = .metal
        XCTAssertThrowsError(try session.apply(other))
        other = session.settings
        other.velocityIterations += 1
        XCTAssertThrowsError(try session.apply(other))
        XCTAssertEqual(session.settings.backend, .colored)
    }

    func testTheMouseSpringPullsAFreeBody() throws {
        // The golden scenes turn dragging off, and the backend honours that.
        let fixed = try content(NewtonFixtures.golden("bounce")).makeSession(backend: .colored)
        XCTAssertFalse((0..<fixed.bodiesPerWorld).contains { fixed.canGrab(body: $0) })
        XCTAssertThrowsError(try fixed.grab(MouseSpring(body: 0, localAnchor: .zero, target: .zero)))
        // kinematic: free boxes beside a kinematic one; the spring pulls the free ones only.
        let session = try content(NewtonFixtures.sceneIO("kinematic")).makeSession(backend: .colored)
        XCTAssertFalse(session.canGrab(body: 0))
        let body = try XCTUnwrap((0..<session.bodiesPerWorld).first { session.canGrab(body: $0) })
        try session.step(frames: 5)
        let start = session.bodyPoses()[body].position
        let target = start + SIMD3(0.3, 0.2, 0.3)
        try session.grab(MouseSpring(body: body, localAnchor: .zero, target: target))
        try session.step(frames: 60)
        let pulled = session.bodyPoses()[body].position
        XCTAssertLessThan(simd_distance(pulled, target), 0.1, "the spring left the body at \(pulled), target \(target)")
        session.release()
        XCTAssertNil(session.spring)
    }

    func testModelContentDoesNotRunOnColoredAndSaysWhy() throws {
        let model = ViewerContent.model(try NewtonFixtures.folder(NewtonFixtures.golden("bounce")))
        XCTAssertFalse(model.runs(on: .colored))
        XCTAssertThrowsError(try model.makeSession(backend: .colored)) { XCTAssertTrue("\($0)".contains("scene folder"), "\($0)") }
        let colored = try content(NewtonFixtures.golden("bounce"))
        XCTAssertThrowsError(try colored.makeSession(backend: .metal))
    }

    @MainActor
    func testAColoredSceneRendersAndMoves() throws {
        let capture = HeadlessCapture(stage: try ViewerStage.session(try content(NewtonFixtures.sceneIO("ragdoll")), backend: .colored, playing: false),
                                      width: 480, height: 300)
        let first = try capture.render()
        for _ in 0..<40 { try capture.step() }
        let later = try capture.render()
        XCTAssertGreaterThan(zip(first.pixels, later.pixels).filter { abs(Int($0) - Int($1)) > 8 }.count, 200)
    }
}

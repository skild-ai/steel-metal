import SteelControl
import SteelCore
import SteelDemos
import SteelMetal
import XCTest
@testable import SteelViewer
@testable import SteelViewerRender

/// The simulation session, headless: stepping, reset, controllers, errors.
final class SessionTests: XCTestCase {
    func testStepsFramesAndResets() throws {
        let content = try SimulationContent.demo(named: "pyramid", configuration: Fixtures.configuration())
        let session = try SimulationSession(content: content, backend: .metal(.serial))
        let start = session.bodyPoses()
        XCTAssertEqual(start.count, 36)
        try session.step(frames: 3)
        XCTAssertEqual(session.frame, 3)
        XCTAssertEqual(session.time, 3 * Double(content.frameDt), accuracy: 1e-6)
        XCTAssertEqual(session.statistics.frames, 3)
        XCTAssertTrue(session.statistics.millisecondsPerStep.isFinite)
        XCTAssertNotEqual(session.bodyPoses().map(\.position), start.map(\.position), "the pyramid settles")
        try session.reset()
        XCTAssertEqual(session.frame, 0)
        XCTAssertEqual(session.time, 0)
        XCTAssertEqual(session.bodyPoses().map(\.position), start.map(\.position))
    }

    func testBackendsAgreeOnFreeFall() throws {
        var heights: [Float] = []
        for backend in DemoBackend.all {
            let session = try SimulationSession(content: Fixtures.probe(), backend: backend)
            try session.step(frames: 30)
            heights.append(session.bodyPoses()[0].position.z)
        }
        // Half a second of free fall from 1 m: 1 - g t^2 / 2 with a semi-implicit integrator.
        for height in heights { XCTAssertEqual(height, 1 - 9.81 * 0.125, accuracy: 0.05) }
    }

    func testBatchedWorldsHaveOnePosePerBodyAndWorld() throws {
        let content = try SimulationContent.demo(named: "robotdrop", configuration: Fixtures.configuration(worlds: 3))
        let session = try SimulationSession(content: content, backend: .metal(.serial))
        try session.step()
        let poses = session.bodyPoses()
        XCTAssertEqual(poses.count, 3 * session.bodiesPerWorld)
        // Batched copies stay identical.
        let perWorld = session.bodiesPerWorld
        XCTAssertEqual(poses[0..<perWorld].map(\.position), poses[perWorld..<2 * perWorld].map(\.position))
    }

    func testDefaultControllerDrivesTheDemo() throws {
        let content = try SimulationContent.demo(named: "armsweep", configuration: Fixtures.configuration())
        XCTAssertTrue(content.controller is KeyframeController)
        let session = try SimulationSession(content: content, backend: .metal(.serial))
        try session.step(frames: 60)
        let controller = try XCTUnwrap(content.controller as? KeyframeController)
        XCTAssertNotEqual(session.state.targetPos[controller.dofs[0]], 0, "the turret target has moved")
        var config = Fixtures.configuration()
        config.usesDefaultController = false
        XCTAssertNil(try SimulationContent.demo(named: "armsweep", configuration: config).controller)
    }


    func testLoadErrorsAreReported() {
        XCTAssertThrowsError(try SimulationContent.demo(named: "nonsense", configuration: Fixtures.configuration())) {
            XCTAssertEqual($0 as? ViewerError, .load("unknown demo \"nonsense\"; run `steel-viewer list`"))
        }
        // Moving surfaces need the contact producer; on built-in contacts the demo cannot run.
        var builtIn = Fixtures.configuration()
        builtIn.contacts = .builtIn
        XCTAssertThrowsError(try SimulationContent.demo(named: "treadmill", configuration: builtIn))
        XCTAssertNotNil(try SimulationContent.demo(named: "treadmill", configuration: Fixtures.configuration()).contacts)
    }

    func testControllerThatCannotDriveTheModelIsRejected() throws {
        var content = Fixtures.probe()
        content.controller = try SetPointController(dofs: [10], positions: [0])
        XCTAssertThrowsError(try SimulationSession(content: content, backend: .cpu)) { error in
            guard case .simulation = error as? ViewerError else { return XCTFail("\(error)") }
        }
    }
}

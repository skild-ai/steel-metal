import Metal
import simd
import SteelCore
import SteelDemos
import XCTest
@testable import SteelViewer
@testable import SteelViewerRender

/// Picking and the mouse spring.
final class MouseSpringTests: XCTestCase {
    func testPicksTheNearestShape() {
        let visuals = VisualScene(bodiesPerWorld: 2, shapes: [
            VisualShape(attachment: .body(0), geometry: .sphere(radius: 0.5), color: .one),
            VisualShape(attachment: .body(1), geometry: .box(size: SIMD3(1, 1, 1)), color: .one),
        ], camera: nil, showsGround: false)
        let poses = [Transform(position: F3(0, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                     Transform(position: F3(3, 0, 0), rotation: Quat(angle: 0.3, axis: F3(0, 0, 1)))]
        let sphere = visuals.pick(origin: SIMD3(0, -5, 0), direction: SIMD3(0, 1, 0), poses: poses, offsets: [.zero])
        XCTAssertEqual(sphere?.body, 0)
        XCTAssertEqual(sphere?.distance ?? 0, 4.5, accuracy: 1e-5)
        let box = visuals.pick(origin: SIMD3(3, 0, 5), direction: SIMD3(0, 0, -1), poses: poses, offsets: [.zero])
        XCTAssertEqual(box?.body, 1)
        XCTAssertEqual(box?.point.z ?? 0, 0.5, accuracy: 1e-5)
        XCTAssertNil(visuals.pick(origin: SIMD3(1.5, -5, 0), direction: SIMD3(0, 1, 0), poses: poses, offsets: [.zero]))
        // Two worlds side by side: the second world's sphere, in its own frame.
        let worlds = visuals.pick(origin: SIMD3(10, -5, 0), direction: SIMD3(0, 1, 0), poses: poses + poses,
                                  offsets: [.zero, SIMD3(10, 0, 0)])
        XCTAssertEqual(worlds?.world, 1)
        XCTAssertEqual(worlds?.point.x ?? 1, 0, accuracy: 1e-5)
    }

    func testSpringHoldsAndReleasesOnEveryBackend() throws {
        for backend in DemoBackend.all {
            let session = try SimulationSession(content: Fixtures.probe(), backend: backend)
            let target = F3(0.3, -0.2, 1.3)
            try session.grab(MouseSpring(body: 0, localAnchor: .zero, target: target))
            try session.step(frames: 120)
            let held = session.bodyPoses()[0].position
            XCTAssertEqual(held.z, 1.3 - 9.81 / 50, accuracy: 0.03, "\(backend): sags by m g / k under the spring")
            session.release()
            try session.step(frames: 20)
            XCTAssertLessThan(session.bodyPoses()[0].position.z, held.z - 0.2, "\(backend): falls once released")
            XCTAssertTrue(session.state.appliedTau.allSatisfy { $0 == 0 }, "\(backend): the spring's forces are gone")
        }
    }

    func testDragPolicyFollowsTheScene() throws {
        // floating_base sets mouse_drag false.
        let folder = try SimulationContent.sceneFolder(at: Fixtures.golden("floating_base"))
        XCTAssertEqual(folder.draggable, .none)
        let session = try SimulationSession(content: folder, backend: .cpu)
        XCTAssertFalse(session.canGrab(body: 0))
        XCTAssertThrowsError(try session.grab(MouseSpring(body: 0, localAnchor: .zero, target: .zero)))
        // actuatorload's arms are driven: only .all may pull them.
        let demo = try SimulationContent.demo(named: "actuatorload", configuration: Fixtures.configuration())
        XCTAssertTrue(demo.model.isDraggable(0, policy: .all))
        XCTAssertFalse(demo.model.isDraggable(0, policy: .undriven))
        XCTAssertEqual(SimulationContent.dragPolicy(nil), .undriven)
    }

    @MainActor
    func testPlayerGrabsWhatThePointerHits() throws {
        let stage = try ViewerStage.session(Fixtures.probe(start: F3(0, 0, 1)), backend: .cpu, playing: false)
        let player = try XCTUnwrap(stage.player as? SessionPlayer)
        XCTAssertFalse(player.grab(rayOrigin: SIMD3(2, -5, 1), rayDirection: SIMD3(0, 1, 0)), "a miss grabs nothing")
        XCTAssertTrue(player.grab(rayOrigin: SIMD3(0, -5, 1), rayDirection: SIMD3(0, 1, 0)))
        XCTAssertEqual(player.session.spring?.localAnchor.y ?? 0, -0.1, accuracy: 1e-5, "grabbed on the sphere's surface")
        player.drag(rayOrigin: SIMD3(0, -5, 2), rayDirection: SIMD3(0, 1, 0))
        XCTAssertLessThan(simd_distance(player.session.spring?.target ?? .zero, F3(0, -0.1, 2)), 1e-5)
        player.release()
        XCTAssertNil(player.session.spring)
    }
}

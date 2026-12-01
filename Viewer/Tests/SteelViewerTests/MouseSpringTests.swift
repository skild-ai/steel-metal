// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import SteelMetal
import Metal
import simd
import SteelCore
import XCTest
@testable import SteelViewer
@testable import SteelViewerRender

/// Picking, the pull the pointer holds, and the mouse spring.
final class MouseSpringTests: XCTestCase {
    private static let identity = Transform(position: F3(0, 0, 0), rotation: Quat(real: 1, imag: .zero))

    func testPicksTheNearestShape() {
        let visuals = VisualScene(
            bodiesPerWorld: 2,
            shapes: [
                VisualShape(attachment: .body(0), geometry: .sphere(radius: 0.5), color: .one),
                VisualShape(attachment: .body(1), geometry: .box(size: SIMD3(1, 1, 1)), color: .one),
            ], camera: nil, showsGround: false)
        let poses = [Self.identity, Transform(position: F3(3, 0, 0), rotation: Quat(angle: 0.3, axis: F3(0, 0, 1)))]
        func pick(
            _ origin: SIMD3<Float>, _ direction: SIMD3<Float>, poses: [Transform] = poses,
            offsets: [SIMD3<Float>] = [.zero]
        ) -> PickHit? {
            visuals.pick(origin: origin, direction: direction, poses: poses, offsets: offsets) { _, _ in true }
        }
        let sphere = pick(SIMD3(0, -5, 0), SIMD3(0, 1, 0))
        XCTAssertEqual(sphere?.body, 0)
        XCTAssertEqual(sphere?.distance ?? 0, 4.5, accuracy: 1e-5)
        let box = pick(SIMD3(3, 0, 5), SIMD3(0, 0, -1))
        XCTAssertEqual(box?.body, 1)
        XCTAssertEqual(box?.point.z ?? 0, 0.5, accuracy: 1e-5)
        XCTAssertNil(pick(SIMD3(1.5, -5, 0), SIMD3(0, 1, 0)))
        // Two worlds side by side: the second world's sphere, in its own frame.
        let worlds = pick(SIMD3(10, -5, 0), SIMD3(0, 1, 0), poses: poses + poses, offsets: [.zero, SIMD3(10, 0, 0)])
        XCTAssertEqual(worlds?.world, 1)
        XCTAssertEqual(worlds?.point.x ?? 1, 0, accuracy: 1e-5)
    }

    /// A body the pointer may not pull neither counts nor hides the one behind it, as in the WebGPU
    /// viewer, which skips undraggable hits.
    func testUnpullableBodiesDoNotBlockThePick() {
        let visuals = VisualScene(
            bodiesPerWorld: 2,
            shapes: [
                VisualShape(attachment: .body(0), geometry: .sphere(radius: 0.5), color: .one),
                VisualShape(attachment: .body(1), geometry: .sphere(radius: 0.5), color: .one),
            ], camera: nil, showsGround: false)
        let poses = [Self.identity, Transform(position: F3(0, 2, 0), rotation: Quat(real: 1, imag: .zero))]
        let behind = visuals.pick(origin: SIMD3(0, -5, 0), direction: SIMD3(0, 1, 0), poses: poses, offsets: [.zero]) {
            $1 == 1
        }
        XCTAssertEqual(behind?.body, 1)
        XCTAssertEqual(behind?.point.y ?? 0, 1.5, accuracy: 1e-5)
        XCTAssertNil(
            visuals.pick(origin: SIMD3(0, -5, 0), direction: SIMD3(0, 1, 0), poses: poses, offsets: [.zero]) { _, _ in
                false
            })
    }

    /// Meshes are hit on their triangles and tori on their surface, not on bounding spheres.
    func testMeshesAndToriAreHitExactly() {
        // A tetrahedron with its apex up; its bounding sphere reaches far beyond its faces.
        let tetrahedron = VisualGeometry.mesh(
            vertices: [SIMD3(-1, -1, 0), SIMD3(1, -1, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)],
            triangles: [SIMD3(0, 2, 1), SIMD3(0, 1, 3), SIMD3(1, 2, 3), SIMD3(2, 0, 3)], flat: true)
        XCTAssertEqual(
            tetrahedron.intersect(origin: SIMD3(0, -0.2, 5), direction: SIMD3(0, 0, -1)) ?? 0, 4.2, accuracy: 1e-5)
        XCTAssertEqual(
            tetrahedron.intersect(origin: SIMD3(0, -0.5, -5), direction: SIMD3(0, 0, 1)) ?? 0, 5, accuracy: 1e-5,
            "the base from below: faces count from both sides")
        XCTAssertNil(
            tetrahedron.intersect(origin: SIMD3(0.9, 0.9, 5), direction: SIMD3(0, 0, -1)),
            "inside the bounding sphere but beside the faces")

        let torus = VisualGeometry.torus(majorRadius: 1, minorRadius: 0.25)
        XCTAssertNil(torus.intersect(origin: SIMD3(0, 0, 5), direction: SIMD3(0, 0, -1)), "through the hole")
        XCTAssertEqual(torus.intersect(origin: SIMD3(1, 0, 5), direction: SIMD3(0, 0, -1)) ?? 0, 4.75, accuracy: 1e-3)
        XCTAssertEqual(torus.intersect(origin: SIMD3(-5, 0, 0), direction: SIMD3(1, 0, 0)) ?? 0, 3.75, accuracy: 1e-3)
        XCTAssertNil(
            torus.intersect(origin: SIMD3(1.2, -5, 0.2), direction: SIMD3(0, 1, 0)),
            "inside the bounding sphere but beside the tube")
    }

    /// The pull moves its target in the plane through the anchor that faces the camera (not the
    /// ray it was grabbed with), and the wheel moves that plane along the line to the eye.
    func testThePullFollowsTheCameraPlaneAndTheWheel() {
        let pose = Transform(position: F3(0, 0, 1), rotation: Quat(angle: .pi / 2, axis: F3(0, 0, 1)))
        var pull = PointerPull(body: 3, pose: pose, point: SIMD3(0, -0.1, 1), offset: SIMD3(10, 0, 0))
        XCTAssertLessThan(simd_distance(pull.localAnchor, SIMD3(-0.1, 0, 0)), 1e-5, "in the body frame")
        // The camera looks along +y from y = -5; an oblique ray meets the plane y = -0.1.
        let eye = SIMD3<Float>(10, -5, 1)
        pull.follow(PointerRay(origin: eye, direction: SIMD3(0.2, 1, 0.3), eye: eye, forward: SIMD3(0, 1, 0)))
        XCTAssertLessThan(simd_distance(pull.target, SIMD3(0.98, -0.1, 2.47)), 1e-4)
        let held = pull.target
        pull.follow(PointerRay(origin: eye, direction: SIMD3(1, 0, 0), eye: eye, forward: SIMD3(0, 1, 0)))
        XCTAssertEqual(pull.target, held, "a ray along the plane leaves the target")
        // Scrolling up 100 pixels brings the plane 5 cm nearer the eye.
        pull.changeDepth(wheelPixels: -100, eye: eye)
        XCTAssertLessThan(simd_distance(pull.anchor, SIMD3(0, -0.15, 1)), 1e-6)
        XCTAssertEqual(simd_distance(pull.target, held), 0.05, accuracy: 1e-5)
        let line = pull.line(pose: pose)
        XCTAssertLessThan(simd_distance(line.grab, SIMD3(10, -0.1, 1)), 1e-5, "the grab point where the body is drawn")
        XCTAssertLessThan(simd_distance(line.target, pull.target + SIMD3(10, 0, 0)), 1e-6)
    }

    func testSpringHoldsAndReleasesOnEveryBackend() throws {
        for backend in SteelBackend.allCases {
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

    @MainActor
    func testPlayerGrabsWhatThePointerHits() throws {
        let stage = try ViewerStage.session(Fixtures.probe(start: F3(0, 0, 1)), backend: .cpu, playing: false)
        let player = try XCTUnwrap(stage.player as? SessionPlayer)
        XCTAssertTrue(player.status.canPull)
        let eye = SIMD3<Float>(0, -5, 1), forward = SIMD3<Float>(0, 1, 0)
        func ray(_ origin: SIMD3<Float>) -> PointerRay {
            PointerRay(origin: origin, direction: forward, eye: eye, forward: forward)
        }
        XCTAssertFalse(player.canPull(at: ray(SIMD3(2, -5, 1))))
        XCTAssertFalse(player.grab(ray(SIMD3(2, -5, 1))), "a miss grabs nothing")
        XCTAssertNil(player.pullLine)
        XCTAssertTrue(player.canPull(at: ray(eye)))
        XCTAssertTrue(player.grab(ray(eye)))
        XCTAssertEqual(
            player.session.spring?.localAnchor.y ?? 0, -0.1, accuracy: 1e-5, "grabbed on the sphere's surface")
        player.drag(ray(SIMD3(0, -5, 2)))
        XCTAssertLessThan(simd_distance(player.session.spring?.target ?? .zero, F3(0, -0.1, 2)), 1e-5)
        player.changePullDepth(wheelPixels: 200, eye: eye)
        XCTAssertLessThan(
            simd_distance(player.session.spring?.target ?? .zero, F3(0, 0, 2)), 1e-5,
            "scrolling down takes the target away from the eye")
        let line = try XCTUnwrap(player.pullLine)
        XCTAssertLessThan(simd_distance(line.grab, SIMD3(0, -0.1, 1)), 1e-5)
        XCTAssertEqual(line.target, player.session.spring?.target)
        player.release()
        XCTAssertNil(player.session.spring)
        XCTAssertNil(player.pullLine)
    }
}

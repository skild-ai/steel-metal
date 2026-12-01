// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import MetalSimRenderer
import SteelCore
import SteelMetal
@testable import SteelViewer
import SteelNewtonScene
@testable import SteelViewerRender
import XCTest

extension Fixtures {
    static func folder(_ url: URL, worlds: Int = 1) throws -> SimulationContent {
        var request = ContentLoadRequest(url: url)
        request.worlds = worlds
        return try XCTUnwrap(ContentLoaders.entry("scene")).content(request, mode: .serial)
    }

    /// A headless render of `content` is not blank and changes after `frames` frames.
    @MainActor
    static func assertRenderChanges(_ content: SimulationContent, frames: Int) throws {
        let capture = HeadlessCapture(
            stage: try ViewerStage.session(content, backend: .metal, playing: false),
            width: 480, height: 300)
        let first = try capture.render()
        for _ in 0..<frames { try capture.step() }
        let later = try capture.render()
        func colors(_ f: GPUSimFramePixels) -> Int {
            var set = Set<UInt32>()
            for i in stride(from: 0, to: f.pixels.count - 3, by: 28) {
                set.insert(UInt32(f.pixels[i + 2]) << 16 | UInt32(f.pixels[i + 1]) << 8 | UInt32(f.pixels[i]))
            }
            return set.count
        }
        XCTAssertGreaterThan(colors(first), 20, "frame 0 is blank")
        XCTAssertGreaterThan(colors(later), 20, "the later frame is blank")
        XCTAssertGreaterThan(zip(first.pixels, later.pixels).filter { abs(Int($0) - Int($1)) > 8 }.count, 200)
    }
}

final class SceneFolderTests: XCTestCase {

    func testSceneFolderShapesFallBackToCollisionGeometry() throws {
        // floating_base: a ground plane, a box hull torso and two capsule legs; no visuals.
        let content = try Fixtures.folder(Fixtures.golden("floating_base"))
        let visuals = content.visuals
        XCTAssertTrue(visuals.showsGround)
        XCTAssertEqual(visuals.shapes.count, 3)
        let capsules = visuals.shapes.filter { if case .capsule = $0.geometry { return true } else { return false } }
        XCTAssertEqual(capsules.count, 2)
        for capsule in capsules {
            guard case .capsule(let length, let radius) = capsule.geometry else { continue }
            XCTAssertEqual(length, 0.16, accuracy: 1e-6)
            XCTAssertEqual(radius, 0.025, accuracy: 1e-6)
        }
        // The adapter recovers the torso's box from its centred hull, so it is drawn as a box.
        let boxes = visuals.shapes.filter { if case .box = $0.geometry { return true } else { return false } }
        XCTAssertEqual(boxes.count, 1, "the torso box is drawn as a box")
    }

    func testBodiesWithoutGeometryGetInertiaBoxes() throws {
        let content = try Fixtures.folder(Fixtures.golden("chain_limits_drive"))
        XCTAssertEqual(content.visuals.shapes.count, content.visuals.bodiesPerWorld)
        XCTAssertFalse(content.visuals.showsGround)
        for shape in content.visuals.shapes {
            guard case .box(let size) = shape.geometry else { return XCTFail("expected an inertia box") }
            XCTAssertTrue(size.x > 0 && size.y > 0 && size.z > 0)
        }
    }

    func testSceneVisualsAndCamera() throws {
        // synthetic_driven: mesh visuals on both bodies and a world hull, a camera in info.
        let content = try Fixtures.folder(Fixtures.sceneIO("synthetic_driven"))
        let visuals = content.visuals
        XCTAssertEqual(
            visuals.shapes.count, 4, "two body meshes, the world hull, and the one collider the scene marks visible")
        XCTAssertEqual(visuals.shapes.filter { $0.attachment == .world }.count, 1)
        let camera = try XCTUnwrap(visuals.camera)
        XCTAssertEqual(camera.eye.x, 1, accuracy: 1e-5)
        XCTAssertEqual(camera.eye.y, -2, accuracy: 1e-5)
        XCTAssertEqual(camera.eye.z, 1, accuracy: 1e-5)
    }

    @MainActor
    func testRenderSceneCountsAnchorAndGrid() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let folder = try Fixtures.folder(Fixtures.sceneIO("synthetic_driven"))
        let session = try SimulationSession(content: folder, backend: .cpu)
        let scene = try RenderScene(device: device, visuals: folder.visuals, worlds: 1, poses: session.bodyPoses())
        XCTAssertEqual(scene.anchorBody, folder.visuals.bodiesPerWorld, "the world hull hangs off an anchor body")
        XCTAssertEqual(scene.scene.meshCount, 3)
        XCTAssertEqual(scene.scene.primitiveCount, 1, "the collider the scene marks visible")
        XCTAssertEqual(scene.scene.bodiesPerWorld, folder.visuals.bodiesPerWorld + 1)

        let replicated = try Fixtures.folder(Fixtures.golden("bounce"), worlds: 4)
        let gridSession = try SimulationSession(content: replicated, backend: .metal)
        let grid = try RenderScene(device: device, visuals: replicated.visuals, worlds: 4, poses: gridSession.bodyPoses())
        XCTAssertNil(grid.anchorBody)
        XCTAssertEqual(grid.scene.primitiveCount, 1)
        XCTAssertEqual(grid.scene.worldCount, 4)
        XCTAssertEqual(Set(grid.scene.worldOffsets).count, 4, "worlds are laid out apart")
    }

    func testDragPolicyFollowsTheScene() throws {
        // floating_base sets mouse_drag false.
        let folder = try Fixtures.folder(Fixtures.golden("floating_base"))
        XCTAssertEqual(folder.draggable, .none)
        let session = try SimulationSession(content: folder, backend: .cpu)
        XCTAssertFalse(session.canGrab(body: 0))
        XCTAssertThrowsError(try session.grab(MouseSpring(body: 0, localAnchor: .zero, target: .zero)))
        // An actuated joint can be pulled only when the policy permits driven bodies.
        let driven = try Fixtures.folder(Fixtures.sceneIO("synthetic_driven"))
        XCTAssertTrue(try XCTUnwrap(driven.model).isDraggable(0, policy: .all))
        XCTAssertFalse(try XCTUnwrap(driven.model).isDraggable(0, policy: .undriven))
        XCTAssertEqual(NewtonSceneFolderLoader.dragPolicy(nil), .undriven)
    }

    @MainActor
    func testSceneFolderRenders() throws {
        try Fixtures.assertRenderChanges(
            try Fixtures.folder(Fixtures.sceneIO("ragdoll")), frames: 20)
    }

    func testSceneFolderPlaysItsBakedTargetsPerSubstep() throws {
        let content = try Fixtures.folder(Fixtures.sceneIO("synthetic_driven"))
        let playback = try XCTUnwrap(content.controller as? BakedTargetPlayback)
        XCTAssertEqual(content.controlSubsteps, 1)
        XCTAssertTrue(content.notes.contains { $0.contains("control") }, "the unsupported fader is reported")
        let session = try SimulationSession(content: content, backend: .cpu)
        try session.step()
        // The last control step of frame 0 started one substep before the frame's end.
        let dt = Double(content.solverDt)
        let expected = playback.targets.sample(atFrame: (Double(content.frameDt) - dt / 2) * 60 - 0.5)
        for (column, dof) in playback.dofs.enumerated() {
            XCTAssertEqual(session.state.targetPos[dof], expected[column], accuracy: 1e-5)
        }
        XCTAssertNil(
            try NewtonSceneFolderLoader.load(
                {
                    var r = ContentLoadRequest(url: Fixtures.sceneIO("synthetic_driven"))
                    r.runsController = false
                    return r
                }()
            ).controller)
    }

    func testSceneFolderRunsRagdollWithD6Joints() throws {
        let content = try Fixtures.folder(Fixtures.sceneIO("ragdoll"))
        let model = try XCTUnwrap(content.model)
        XCTAssertEqual(model.jointType.filter { $0 == SteelJointType.d6.rawValue }.count, 5)
        let session = try SimulationSession(content: content, backend: .metal)
        try session.step()
        XCTAssertEqual(session.frame, 1)
        XCTAssertTrue(session.state.q.allSatisfy(\.isFinite))
        XCTAssertTrue(session.state.qd.allSatisfy(\.isFinite))
    }

    func testSceneFolderLoadErrorsAreReported() {
        let missing = Fixtures.repository.appendingPathComponent("missing")
        XCTAssertThrowsError(try Fixtures.folder(missing)) { error in
            guard case .load(let message) = error as? ViewerError else { return XCTFail("\(error)") }
            XCTAssertTrue(message.contains(missing.path), message)
        }
    }

    func testParsesTheSceneCommand() throws {
        let parsed = try ViewerArguments.parse(["scene", "/tmp/s", "--worlds", "4"])
        XCTAssertEqual(parsed.command, .load("scene", URL(fileURLWithPath: "/tmp/s")))
        XCTAssertEqual(parsed.loadRequest?.worlds, 4)
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import MetalSimRenderer
import Scene
import Solver
import simd
@testable import SteelViewer
import SteelViewerRender
import XCTest

/// Scene folders on the colored step through the viewer: the folder is packed and stepped by
/// `ColoredSolver`, and the viewer only draws it.
final class ColoredSessionTests: XCTestCase {
    private func content(_ folder: URL) throws -> SimulationContent {
        let entry = try XCTUnwrap(ContentLoaders.entry("scene"))
        return try entry.content(ContentLoadRequest(url: folder), mode: .colored)
    }

    func testColoredFolderKeepsDirectClosures() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.copyItem(at: Fixtures.sceneIO("linkages"), to: folder)
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("scene.json")
        var json = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        json["steel_metal_solver"] = ["closureDirectSolve": true]
        try JSONSerialization.data(withJSONObject: json).write(to: url)
        let loaded = try content(folder)
        XCTAssertTrue(loaded.options.closureDirectSolve)
        XCTAssertEqual(loaded.mode, .colored)
        XCTAssertEqual(loaded.articulatedContactResponse, .immediate)
        let session = try SimulationSession(content: loaded, backend: .metal)
        try session.step(frames: 3)
        XCTAssertTrue(session.bodyPoses().allSatisfy { $0.position.z.isFinite })
    }

    func testColoredPackedScenePreservesAuthoredNesterovMomentumAndRebuildsOnToggle() throws {
        for authored in [true, false] {
            let root = FileManager.default.temporaryDirectory
                .appendingPathComponent("nesterov-\(authored)-\(UUID().uuidString)")
            let folder = root.appendingPathComponent("synthetic_driven")
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }
            try FileManager.default.copyItem(at: Fixtures.sceneIO("synthetic_driven"), to: folder)
            try FileManager.default.copyItem(
                at: Fixtures.sceneIO("shared"), to: root.appendingPathComponent("shared"))

            let url = folder.appendingPathComponent("scene.json")
            var json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
            var solverJSON = (json["solver"] as? [String: Any]) ?? [:]
            solverJSON["solve_mode"] = "colored"
            solverJSON["nesterov_momentum"] = authored
            json["solver"] = solverJSON
            try JSONSerialization.data(withJSONObject: json).write(to: url)

            let loaded = try content(folder)
            XCTAssertEqual(loaded.mode, .colored)
            guard case .scene(let input) = loaded.source else {
                return XCTFail("expected packed colored scene source for synthetic_driven")
            }
            XCTAssertEqual(input.options.momentum, authored, "authored=\(authored)")
            XCTAssertEqual(loaded.options.nesterovMomentum, authored, "authored=\(authored)")

            let session = try SimulationSession(content: loaded, backend: .metal)
            XCTAssertEqual(session.settings.nesterovMomentum, authored, "authored=\(authored)")
            let initialSolver = try XCTUnwrap(session.activeSolver as? ColoredSolver)
            XCTAssertEqual(initialSolver.scene.nesterovMomentum, authored, "authored=\(authored)")
            try session.step(frames: 2)
            XCTAssertEqual(session.frame, 2)
            XCTAssertTrue(session.bodyPoses().allSatisfy { $0.position.z.isFinite })

            // Toggle Nesterov momentum and verify session.apply rebuilds ColoredSolver with the new NEST flag.
            var toggled = session.settings
            toggled.nesterovMomentum = !authored
            try session.apply(toggled)
            XCTAssertEqual(session.settings.nesterovMomentum, !authored, "authored=\(authored) toggled")
            XCTAssertEqual(session.frame, 0, "rebuilding a packed colored scene restarts from frame 0")
            let rebuiltSolver = try XCTUnwrap(session.activeSolver as? ColoredSolver)
            XCTAssertEqual(rebuiltSolver.scene.nesterovMomentum, !authored, "authored=\(authored) toggled")
            try session.step(frames: 2)
            XCTAssertEqual(session.frame, 2)
            XCTAssertTrue(session.bodyPoses().allSatisfy { $0.position.z.isFinite })

            // Toggle back to the authored value and verify it rebuilds again.
            toggled.nesterovMomentum = authored
            try session.apply(toggled)
            XCTAssertEqual(session.settings.nesterovMomentum, authored, "authored=\(authored) restored")
            XCTAssertEqual(session.frame, 0)
            let restoredSolver = try XCTUnwrap(session.activeSolver as? ColoredSolver)
            XCTAssertEqual(restoredSolver.scene.nesterovMomentum, authored, "authored=\(authored) restored")
        }
    }

    func testObjectFrictionChangesAnActiveSlideAndSurvivesReset() throws {
        let half = SIMD3<Double>(0.15, 0.1, 0.05)
        var description = SceneDescription(name: "slide")
        description.bodies = [.box(name: "box", mass: 1, halfExtents: half)]
        description.joints = [.free("box", child: 0, pose: .translation(0, 0, half.z))]
        description.joints[0].velocity = [1.5, 0, 0, 0, 0, 0]
        description.shapes = [.ground(friction: 0.5), .init(body: 0, geometry: .box(halfExtents: half), material: .init(friction: 0.5))]
        let input = try SceneCompiler.coloredInput(description)
        let content = SimulationContent(name: "slide", scene: input, visuals: VisualScene(description: description))
        let session = try SimulationSession(content: content, backend: .metal)

        func slide(_ friction: Float?) throws -> Float {
            try session.reset()
            try session.setContactFriction(nil, for: .body(0))
            try session.step(frames: 2)
            let before = session.bodyPoses()[0].position
            try session.setContactFriction(friction, for: .body(0))
            XCTAssertEqual(session.bodyPoses()[0].position, before)
            XCTAssertEqual(session.frame, 2)
            try session.step(frames: 28)
            return session.bodyPoses()[0].position.x
        }

        let low = try slide(0)
        let authored = try slide(nil)
        let high = try slide(2)
        XCTAssertGreaterThan(low, authored)
        XCTAssertGreaterThan(authored, high)
        try session.reset()
        try session.step(frames: 30)
        XCTAssertLessThan(session.bodyPoses()[0].position.x, authored)
        XCTAssertThrowsError(try session.setContactFriction(.nan, for: .body(0)))
    }

    /// The solve mode is a reload choice: a scene folder loads again in the other mode,
    /// start from the beginning there, and run.
    func testTheSolveModeChangesOnReload() throws {
        let folder = try content(Fixtures.sceneIO("ragdoll"))
        var choices = folder.choices
        XCTAssertEqual(choices.mode, .colored)
        choices.mode = .serial
        let serialFolder = try folder.reloaded(choices)
        XCTAssertEqual(serialFolder.mode, .serial)
        XCTAssertNotNil(serialFolder.model)
        // Back again, from the reloaded content.
        choices.mode = .colored
        let coloredFolder = try serialFolder.reloaded(choices)
        XCTAssertEqual(coloredFolder.mode, .colored)
        for content in [coloredFolder, serialFolder] {
            let session = try SimulationSession(content: content, backend: .metal)
            XCTAssertEqual(session.settings.mode, content.mode, content.name)
            try session.step(frames: 20)
            XCTAssertEqual(session.frame, 20, content.name)
            XCTAssertTrue(
                session.bodyPoses().allSatisfy { $0.position.x.isFinite && $0.position.z.isFinite }, content.name)
        }
    }

    /// d6, linkages and ragdoll use joints the serial solvers' model cannot express; the colored
    /// backend runs them, because nothing is compiled for those solvers on this path.
    func testScenesTheSerialModelCannotExpressRunOnColored() throws {
        for name in ["d6", "linkages", "ragdoll", "kinematic", "load_friction"] {
            let session = try SimulationSession(content: content(Fixtures.sceneIO(name)), backend: .metal)
            XCTAssertEqual(session.settings.mode, .colored, name)
            XCTAssertEqual(session.settings.articulatedContactResponse, .propagation, name)
            let before = session.bodyPoses()
            try session.step(frames: 30)
            let after = session.bodyPoses()
            XCTAssertEqual(session.frame, 30, name)
            XCTAssertEqual(session.time, 30 * Double(session.frameDt), accuracy: 1e-5, name)
            XCTAssertTrue(
                after.allSatisfy { $0.position.x.isFinite && $0.position.y.isFinite && $0.position.z.isFinite },
                "\(name) is not finite")
            XCTAssertTrue(session.solverPath.hasPrefix("colored"), name)
            XCTAssertTrue(session.solverPath.contains("every substep"), name)
            try session.reset()
            for (a, b) in zip(session.bodyPoses(), before) {
                XCTAssertEqual(a.position, b.position, "\(name) did not reset")
            }
            XCTAssertEqual(session.frame, 0, name)
        }
    }

    func testSettingsChangeWhatTheBackendAllowsAndRefuseTheRest() throws {
        // bounce: a ball dropped onto the ground.
        let falling = try SimulationSession(content: content(Fixtures.golden("bounce")), backend: .metal)
        let session = try SimulationSession(content: content(Fixtures.golden("bounce")), backend: .metal)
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
        other.mode = .serial
        XCTAssertThrowsError(try session.apply(other))
        other = session.settings
        other.velocityIterations += 1
        XCTAssertThrowsError(try session.apply(other))
        XCTAssertEqual(session.settings.mode, .colored)
    }

    func testTheMouseSpringPullsAFreeBody() throws {
        // The golden scenes turn dragging off, and the backend honours that.
        let fixed = try SimulationSession(content: content(Fixtures.golden("bounce")), backend: .metal)
        XCTAssertFalse((0..<fixed.bodiesPerWorld).contains { fixed.canGrab(body: $0) })
        XCTAssertThrowsError(try fixed.grab(MouseSpring(body: 0, localAnchor: .zero, target: .zero)))
        // kinematic: free boxes beside a kinematic one; the spring pulls the free ones only.
        let session = try SimulationSession(content: content(Fixtures.sceneIO("kinematic")), backend: .metal)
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

    func testContentRunsInTheModeItWasLoadedFor() throws {
        let model = try Fixtures.folder(Fixtures.sceneIO("ragdoll"))
        XCTAssertEqual(model.mode, .serial)
        XCTAssertTrue(model.runs(on: .cpu) && model.runs(on: .metal))
        let colored = try content(Fixtures.sceneIO("ragdoll"))
        XCTAssertEqual(colored.mode, .colored)
        XCTAssertFalse(colored.runs(on: .cpu))
        XCTAssertThrowsError(try SimulationSession(content: colored, backend: .cpu)) {
            XCTAssertTrue("\($0)".contains("Metal"), "\($0)")
        }
    }

    @MainActor
    func testAColoredSceneRendersAndMoves() throws {
        let capture = try HeadlessCapture(
            stage: try ViewerStage.session(
                try content(Fixtures.sceneIO("ragdoll")), backend: .metal, playing: false),
            width: 480, height: 300)
        let first = try capture.render()
        for _ in 0..<40 { try capture.step() }
        let later = try capture.render()
        XCTAssertGreaterThan(zip(first.pixels, later.pixels).filter { abs(Int($0) - Int($1)) > 8 }.count, 200)
    }

    /// Scene folders are seen as the WebGPU viewer sees them: through its 40 degree lens, from the
    /// scene's camera or else from its DEFAULT_CAMERA (never fitted to the bounds).
    @MainActor
    func testSceneFoldersOpenWithTheWebGPUCamera() throws {
        let authored = try content(Fixtures.sceneIO("kinematic")).visuals.camera
        XCTAssertEqual(authored?.fieldOfView, 40)
        XCTAssertLessThan(simd_distance(authored?.eye ?? .zero, SIMD3(0.6, -1.2, 0.8)), 1e-5)

        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("no-camera-\(UUID().uuidString)")
        try FileManager.default.copyItem(at: Fixtures.sceneIO("kinematic"), to: folder)
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appendingPathComponent("scene.json")
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
        var info = try XCTUnwrap(json["info"] as? [String: Any])
        info["camera"] = nil
        json["info"] = info
        try JSONSerialization.data(withJSONObject: json).write(to: file)

        let loaded = try content(folder)
        let camera = try XCTUnwrap(loaded.visuals.camera)
        XCTAssertLessThan(simd_distance(camera.eye, SIMD3(1.25, -1.6, 1.25)), 1e-5)
        XCTAssertLessThan(simd_distance(camera.target, SIMD3(0.1, 0.05, 0.15)), 1e-6)
        XCTAssertEqual(camera.fieldOfView, 40)
        let stage = try ViewerStage.session(loaded, backend: .metal, playing: false)
        XCTAssertEqual(OrbitCamera(renderer: stage.renderer).orbit, camera, "the window opens on it")
    }

    /// A pull through the pointer on the colored step: the grab starts where the pointer hits a
    /// free body, the body follows, and the captured image carries the amber drag line and dot.
    @MainActor
    func testPullingDrawsTheDragMarks() throws {
        let width = 640, height = 400
        let size = CGSize(width: width, height: height)
        let stage = try ViewerStage.session(
            try content(Fixtures.sceneIO("kinematic")), backend: .metal, playing: false)
        let capture = try HeadlessCapture(stage: stage, width: width, height: height)
        let player = stage.player
        XCTAssertTrue(player.status.canPull)
        func ray(_ x: Int, _ y: Int) -> PointerRay { stage.renderer.pointerRay(at: CGPoint(x: x, y: y), in: size) }
        let grabbed = try XCTUnwrap(
            stride(from: 20, to: height, by: 10).lazy.flatMap { y in
                stride(from: 20, to: width, by: 10).lazy.map { x in (x, y) }
            }.first { player.canPull(at: ray($0.0, $0.1)) }, "no pullable body on screen")
        XCTAssertTrue(player.grab(ray(grabbed.0, grabbed.1)))
        let start = try XCTUnwrap(player.pullLine)
        player.drag(ray(grabbed.0 + 120, grabbed.1 - 60))
        let line = try XCTUnwrap(player.pullLine)
        XCTAssertLessThan(simd_distance(line.grab, start.grab), 1e-6, "the body has not moved yet")
        for _ in 0..<5 { try capture.step() }
        let moved = try XCTUnwrap(player.pullLine)
        XCTAssertGreaterThan(simd_distance(moved.grab, start.grab), 0.005, "the spring pulls the body")

        let marks = try XCTUnwrap(stage.pullMarks(in: size))
        XCTAssertEqual(marks.target.x, CGFloat(grabbed.0 + 120), accuracy: 0.5, "the target is under the pointer")
        XCTAssertEqual(marks.target.y, CGFloat(grabbed.1 - 60), accuracy: 0.5)
        XCTAssertGreaterThan(marks.dotRadius, 1)
        let plain = try capture.render()
        let image = try capture.image()
        if let directory = ProcessInfo.processInfo.environment["STEEL_VIEWER_TEST_IMAGES"] {
            try capture.writePNG(to: URL(fileURLWithPath: directory).appendingPathComponent("colored_pull.png"))
        }
        let pixels = try XCTUnwrap(image.dataProvider?.data as Data?)
        func rgb(_ x: Int, _ y: Int) -> SIMD3<Int> {
            let i = y * image.bytesPerRow + x * 4
            return SIMD3(Int(pixels[i + 2]), Int(pixels[i + 1]), Int(pixels[i]))
        }
        let amber = SIMD3(0xff, 0xd5, 0x4f)
        let dot = rgb(Int(marks.target.x), Int(marks.target.y)) &- amber
        XCTAssertTrue(dot.x.magnitude < 4 && dot.y.magnitude < 4 && dot.z.magnitude < 4, "the dot at the target")
        // The line is one antialiased pixel wide: along it, some pixel of each 3 x 3 patch is
        // pulled towards amber from what the renderer drew there.
        func tinted(_ x: Int, _ y: Int) -> Bool {
            let drawn = rgb(x, y), scene = plain.rgba(x: x, y: y)
            let before = SIMD3(Int(scene.x), Int(scene.y), Int(scene.z))
            let towards = (amber &- before), moved = (drawn &- before)
            return (towards &* moved).wrappedSum() > 0 && moved.x.magnitude + moved.y.magnitude + moved.z.magnitude > 30
        }
        let samples = (15..<95).map { CGFloat($0) / 100 }
        let onLine = samples.filter { s in
            let x = marks.grab.x + (marks.target.x - marks.grab.x) * s,
                y = marks.grab.y + (marks.target.y - marks.grab.y) * s
            return (-1...1).contains { dx in (-1...1).contains { dy in tinted(Int(x) + dx, Int(y) + dy) } }
        }
        XCTAssertGreaterThan(onLine.count, samples.count * 9 / 10, "the line from the grab point to the target")
        player.release()
        XCTAssertNil(stage.pullMarks(in: size))
    }
}

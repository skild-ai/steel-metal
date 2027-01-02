// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import MetalSimRenderer
import Scene
import Solver
@testable import SteelViewer
import Assets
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
        let capture = try HeadlessCapture(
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
        let fader = try XCTUnwrap(content.controller as? FaderController)
        let playback = try XCTUnwrap(fader.baked)
        XCTAssertEqual(content.controlSubsteps, 1)
        XCTAssertFalse(content.notes.contains { $0.contains("control") }, "fader is now supported")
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

    func testOncePerFrameControlCadenceStaysOncePerFrameAfterSubstepChange() throws {
        final class RecordingPolicy: Controller {
            var requiresPerSubstepState: Bool { true }
            var calls: [ControlTime] = []
            func control(_ time: ControlTime, state: ControlState, commands: ControlCommands) {
                calls.append(time)
            }
        }
        var content = try Fixtures.folder(Fixtures.sceneIO("synthetic_driven"))
        let recorder = RecordingPolicy()
        content.substeps = 4
        content.frameDt = 1.0 / 60.0
        content.controlCadence = .oncePerFrame
        content.controller = recorder

        let session = try SimulationSession(content: content, backend: .cpu)
        // Frame 0 at 4 substeps: 1 evaluation at midpoint 8.333 ms.
        try session.step()
        XCTAssertEqual(recorder.calls.count, 1)
        XCTAssertEqual(recorder.calls[0].midpoint, 0.5 / 60.0, accuracy: 1e-6)
        XCTAssertEqual(recorder.calls[0].period, 1.0 / 60.0, accuracy: 1e-6)

        // Change substeps from 4 to 8 via session.apply: frame 1 must still have 1 evaluation
        // at the 25 ms frame midpoint (not 2 calls at 20.83 ms and 29.17 ms).
        var updated = session.settings
        updated.substeps = 8
        try session.apply(updated)
        try session.step()
        XCTAssertEqual(recorder.calls.count, 2)
        XCTAssertEqual(recorder.calls[1].midpoint, 1.5 / 60.0, accuracy: 1e-6)
        XCTAssertEqual(recorder.calls[1].period, 1.0 / 60.0, accuracy: 1e-6)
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

    func testCrankAndPlectonemeControllers() throws {
        // CrankController: smooth ramp, steady cruise, and anti-windup lead clamp.
        let layout = ControlLayout(worlds: 1, coordinatesPerWorld: 2, dofsPerWorld: 2)
        let crank = CrankController(qIndex: 1, dof: 1, q0: 0.25, omega: -Float.pi, ramp: 1.0, lead: 250.0 / 3000.0)
        try crank.prepare(for: layout)
        var state = SteelState(q: [0, 0.25], qd: [0, 0], targetPos: [0, 0], targetVel: [0, 0])
        // Midpoint t = 0.5s: s = 0.5, v = -pi/2, qRef = 0.25 - 0.125*pi (~ -0.1427), clamped by lead around qCur=0.25.
        crank.control(ControlTime(time: 0.49, step: 0, period: 0.02), state: &state, layout: layout)
        XCTAssertEqual(state.targetVel[1], -Float.pi * 0.5, accuracy: 1e-5)
        XCTAssertEqual(state.targetPos[1], 0.25 - Float(250.0 / 3000.0), accuracy: 1e-5)
        // At t = 2.0s with qCur near qRef = 0.25 - 1.5*pi, unclamped target tracks qRef directly.
        let qRef2: Float = 0.25 - Float.pi * 1.5
        state.q[1] = qRef2
        crank.control(ControlTime(time: 1.99, step: 1, period: 0.02), state: &state, layout: layout)
        XCTAssertEqual(state.targetVel[1], -Float.pi, accuracy: 1e-5)
        XCTAssertEqual(state.targetPos[1], qRef2, accuracy: 1e-5)

        // PlectonemeController: symmetric counter-twist smoothstep trajectory.
        let plec = PlectonemeController(
            totalAngle: 12.0 * Float.pi, tStart: 0.5, tEnd: 6.5,
            endpoints: [.init(dof: 0, twistSign: 1), .init(dof: 1, twistSign: -1)])
        try plec.prepare(for: layout)
        plec.control(ControlTime(time: 0.2, step: 0, period: 0.0), state: &state, layout: layout)
        XCTAssertEqual(state.targetPos[0], 0, accuracy: 1e-6)
        XCTAssertEqual(state.targetVel[0], 0, accuracy: 1e-6)
        // Midpoint t = 3.5s (u = 0.5): angle = 0.5 * totalAngle, rate = 1.5 * totalAngle / 6.0.
        plec.control(ControlTime(time: 3.5, step: 1, period: 0.0), state: &state, layout: layout)
        XCTAssertEqual(state.targetPos[0], 6.0 * Float.pi, accuracy: 1e-4)
        XCTAssertEqual(state.targetPos[1], -6.0 * Float.pi, accuracy: 1e-4)
        XCTAssertEqual(state.targetVel[0], 3.0 * Float.pi, accuracy: 1e-4)
        XCTAssertEqual(state.targetVel[1], -3.0 * Float.pi, accuracy: 1e-4)
        // Past tEnd: holds totalAngle with zero velocity.
        plec.control(ControlTime(time: 7.0, step: 2, period: 0.0), state: &state, layout: layout)
        XCTAssertEqual(state.targetPos[0], 12.0 * Float.pi, accuracy: 1e-4)
        XCTAssertEqual(state.targetPos[1], -12.0 * Float.pi, accuracy: 1e-4)
        XCTAssertEqual(state.targetVel[0], 0, accuracy: 1e-6)
        XCTAssertEqual(state.targetVel[1], 0, accuracy: 1e-6)
    }

    func testFaderControllerDrivesWheelVelocityAndBakedTargets() throws {
        let layout = ControlLayout(worlds: 1, coordinatesPerWorld: 2, dofsPerWorld: 2)
        let fader = FaderController(
            faderCoordinate: 0, wheelDof: 1, travel: 0.24, maxSpeed: 6.0, baked: nil)
        try fader.prepare(for: layout)

        var state = SteelState(q: [-0.05, 0], qd: [0, 0], targetPos: [0, 0], targetVel: [0, 0])
        fader.control(ControlTime(time: 0.0, step: 0, period: 1.0 / 60.0), state: &state, layout: layout)
        XCTAssertEqual(state.targetVel[1], 0, accuracy: 1e-6, "negative fader clamps to 0")

        state.q[0] = 0.12
        fader.control(ControlTime(time: 1.0 / 60.0, step: 1, period: 1.0 / 60.0), state: &state, layout: layout)
        XCTAssertEqual(state.targetVel[1], 3.0, accuracy: 1e-5, "half travel drives half maxSpeed")

        state.q[0] = 0.50
        fader.control(ControlTime(time: 2.0 / 60.0, step: 2, period: 1.0 / 60.0), state: &state, layout: layout)
        XCTAssertEqual(state.targetVel[1], 6.0, accuracy: 1e-5, "past travel clamps to maxSpeed")
    }

    func testInvisibleBodySkipsFallbackInertiaBox() throws {
        var d = SceneDescription(name: "hidden_rotor")
        let diagI: [Double] = [0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01]
        var visibleBody = SceneDescription.Body(name: "visible_body", mass: 1.0, inertia: diagI)
        visibleBody.visible = true
        var hiddenBody = SceneDescription.Body(name: "hidden_rotor", mass: 1.0, inertia: diagI)
        hiddenBody.visible = false
        d.bodies = [visibleBody, hiddenBody]
        d.joints = [
            SceneDescription.Joint(name: "j0", kind: .free, parent: nil, child: 0),
            SceneDescription.Joint(name: "j1", kind: .free, parent: nil, child: 1),
        ]
        let compiled = try SceneCompiler.compile(d, options: SceneCompileOptions(lenient: true))
        let visuals = VisualScene(description: d, compiled: compiled)
        XCTAssertEqual(visuals.shapes.count, 1)
        XCTAssertEqual(visuals.shapes[0].attachment, .body(compiled.steelBodyOfSceneBody[0]))
        let directVisuals = VisualScene(description: d)
        XCTAssertEqual(directVisuals.shapes.count, 1)
        XCTAssertEqual(directVisuals.shapes[0].attachment, .body(0))
    }

    func testSceneIndexRoutesCableSceneToSerialAndPreservesPropagationInterval() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("steel_cable_route_\(UUID().uuidString)")
        let sceneDir = tmp.appendingPathComponent("mini_cable")
        try FileManager.default.createDirectory(at: sceneDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let indexJSON: [[String: Any]] = [[
            "name": "mini_cable",
            "title": "Mini cable",
            "about": "Test cable scene without explicit mode.",
        ]]
        try JSONSerialization.data(withJSONObject: indexJSON)
            .write(to: tmp.appendingPathComponent("index.json"))

        let I: [Double] = [1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4]
        let sceneJSON: [String: Any] = [
            "gravity": [0.0, 0, -9.81],
            "fps": 60.0,
            "substeps": 4,
            "iterations": 8,
            "demo": "mini_cable",
            "bodies": [
                "count": 2,
                "mass": [0.05, 0.05],
                "inertia": [I, I],
                "com": [[0.0, 0, 0], [0.0, 0, 0]],
                "q": [[0.0, 0, 1, 0, 0, 0, 1], [0.2, 0, 1, 0, 0, 0, 1]],
            ],
            "joints": [
                "count": 2,
                "type": [4, 7],
                "parent": [-1, 0],
                "child": [0, 1],
                "X_p": [[0.0, 0, 0, 0, 0, 0, 1], [0.0, 0, 0, 0, 0, 0, 1]],
                "X_c": [[0.0, 0, 0, 0, 0, 0, 1], [0.0, 0, 0, 0, 0, 0, 1]],
                "axis": Array(repeating: [1.0, 0, 0], count: 9),
                "dof_dim": [[3, 3], [0, 3]],
                "q_start": [0, 7, 11],
                "qd_start": [0, 6, 9],
                "articulation": [0, 0],
                "q": [0.0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1],
                "armature": Array(repeating: 0.0, count: 9),
                "ke": Array(repeating: 0.0, count: 9),
                "kd": Array(repeating: 0.0, count: 9),
                "effort": Array(repeating: 1e6, count: 9),
                "lower": Array(repeating: -1e10, count: 9),
                "upper": Array(repeating: 1e10, count: 9),
                "vel_limit": Array(repeating: 1e6, count: 9),
                "friction": Array(repeating: 0.0, count: 9),
            ],
            "shapes": [],
            "visuals": [],
            "filters": [],
            "targets": ["off": 0, "n": 0],
            "target_frames": 0,
            "driven": 0,
            "integral_count": 0,
            "cables": [["bodies": [0, 1]]],
            "solver": ["propagation_interval": 2],
        ]
        try JSONSerialization.data(withJSONObject: sceneJSON)
            .write(to: sceneDir.appendingPathComponent("scene.json"))
        try Data().write(to: sceneDir.appendingPathComponent("scene.bin"))

        let index = try SceneIndex(directory: tmp)
        XCTAssertEqual(index.entries.count, 1)
        XCTAssertEqual(index.entries[0].mode, .serial)

        let content = try NewtonSceneFolderLoader.load(ContentLoadRequest(url: sceneDir), mode: .serial)
        XCTAssertEqual(content.articulatedContactResponse, .propagation)
        XCTAssertEqual(content.options.propagationInterval, 2)
        XCTAssertFalse(content.options.nesterovMomentum)
        XCTAssertFalse(content.notes.contains { $0.contains("propagation_interval") })
        // Frame-0 thumbnail preview and session mouse-spring kinematics must not trap when propagationInterval > 1.
        XCTAssertEqual(content.initialBodyPoses().count, 2)
        let session = try SimulationSession(content: content, backend: .metal)
        try session.grab(MouseSpring(body: 0, localAnchor: .zero, target: SIMD3<Float>(0, 0, 1.5)))
        try session.step(frames: 1)
        XCTAssertEqual(session.frame, 1)
    }

    func testFaderControllerReadsLiveSliderStateAcrossSubsteps() throws {
        // Two independent 1-DOF joints: prismatic slider (q[0]) and revolute wheel (dof 1).
        let sliderBody = SteelBody(mass: 1, inertia: F3(repeating: 0.01))
        let wheelBody = SteelBody(mass: 1, inertia: F3(repeating: 0.01))
        let sliderJoint = SteelJoint(
            type: .prismatic, parent: -1, child: 0,
            parentAnchor: Transform(position: .zero, rotation: Quat(real: 1, imag: .zero)),
            axis: F3(1, 0, 0))
        let wheelJoint = SteelJoint(
            type: .revolute, parent: -1, child: 0,
            parentAnchor: Transform(position: F3(0, 1, 0), rotation: Quat(real: 1, imag: .zero)),
            axis: F3(0, 0, 1))
        let model = SteelModel(
            articulations: [
                SteelArticulation(bodies: [sliderBody], joints: [sliderJoint]),
                SteelArticulation(bodies: [wheelBody], joints: [wheelJoint]),
            ],
            worlds: 1)
        var initialState = SteelState(model: model)
        initialState.q[0] = 0.12
        initialState.qd[0] = 0.6

        let fader = FaderController(faderCoordinate: 0, wheelDof: 1, travel: 0.24, maxSpeed: 6.0, baked: nil)
        XCTAssertTrue(fader.requiresPerSubstepState, "fader must read live slider q on each substep")

        let options = SteelOptions()
        let visuals = VisualScene(bodiesPerWorld: 2, shapes: [], camera: VisualCamera(target: .zero, distance: 3), showsGround: false)
        let content = SimulationContent(
            name: "fader_live", model: model, initialState: initialState, options: options,
            capacity: SteelCapacity(), frameDt: 1.0 / 60, substeps: 4, controlSubsteps: 1,
            controller: fader, visuals: visuals, notes: [])

        let session = try SimulationSession(content: content, backend: .metal)
        try session.step()
        // At frame start q = 0.12 -> targetVel = 3.0. With qd = 0.6 over 3 substeps (0.0125 s),
        // q advances to ~0.1275, so the final substep's target velocity must exceed 3.0.
        XCTAssertGreaterThan(session.state.targetVel[1], 3.1,
            "final substep wheel target should track the moving slider instead of staying frozen at 3.0")
    }

    func testGalleryPreferColoredPropagationAndNoControllerClearsFader() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel_gallery_override_\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        // Copy synthetic_driven and author articulated_contact_response=immediate (no solve_mode)
        // plus a fader control block.
        let src = Fixtures.sceneIO("synthetic_driven")
        for file in try FileManager.default.contentsOfDirectory(atPath: src.path) {
            try FileManager.default.copyItem(
                at: src.appendingPathComponent(file),
                to: tmp.appendingPathComponent(file))
        }
        let jsonURL = tmp.appendingPathComponent("scene.json")
        var doc = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try Data(contentsOf: jsonURL)) as? [String: Any])
        var solver = (doc["solver"] as? [String: Any]) ?? [:]
        solver["articulated_contact_response"] = "immediate"
        solver.removeValue(forKey: "solve_mode")
        doc["solver"] = solver
        doc["visuals"] = []
        let control: [String: Any] = ["type": "fader", "fader_q": 0, "wheel_v": 1, "travel": 0.24, "max_speed": 6.0]
        doc["control"] = control
        try JSONSerialization.data(withJSONObject: doc).write(to: jsonURL)

        // Default colored load honors authored immediate response.
        let defaultReq = ContentLoadRequest(url: tmp)
        let defaultContent = try NewtonSceneFolderLoader.load(defaultReq, mode: .colored)
        if case .model = defaultContent.source {
            XCTAssertEqual(defaultContent.articulatedContactResponse, .immediate)
        } else {
            XCTFail("non-gallery colored load should honor authored articulated_contact_response=immediate")
        }

        // Gallery override explicitly prefers colored propagation and preserves GPU fader when enabled.
        var galleryReq = ContentLoadRequest(url: tmp)
        galleryReq.preferColoredPropagation = true
        let galleryEnabled = try NewtonSceneFolderLoader.load(galleryReq, mode: .colored)
        guard case .scene(let enabledInput) = galleryEnabled.source else {
            return XCTFail("gallery override should route to colored propagation")
        }
        XCTAssertNotNil(enabledInput.control, "colored fader control should be active when runsController=true")

        // --no-controller clears both bakedTargets and GPU control on the colored path.
        var noCtrlReq = galleryReq
        noCtrlReq.runsController = false
        let galleryDisabled = try NewtonSceneFolderLoader.load(noCtrlReq, mode: .colored)
        guard case .scene(let disabledInput) = galleryDisabled.source else {
            return XCTFail("gallery override should route to colored propagation")
        }
        XCTAssertNil(disabledInput.bakedTargets)
        XCTAssertNil(disabledInput.control, "runsController=false must clear GPU fader control too")

        // Both controllers use Float parameters. Check narrowing as well as the scene indices,
        // and keep --no-controller usable even for a malformed controller.
        let invalidFields: [(String, Any)] = [
            ("wheel_v", 99), ("fader_q", 99),
            ("travel", -1.0), ("travel", 0.0), ("travel", 1e-50), ("travel", 1e-40),
            ("travel", 1e40), ("max_speed", 1e40),
        ]
        for (field, value) in invalidFields {
            var badControl = control
            badControl[field] = value
            doc["control"] = badControl
            try JSONSerialization.data(withJSONObject: doc).write(to: jsonURL)

            XCTAssertThrowsError(try NewtonSceneFolderLoader.load(defaultReq, mode: .serial), "\(field)=\(value)") { error in
                XCTAssertTrue("\(error)".contains("fader"), "expected fader validation error: \(error)")
            }
            XCTAssertNil(try NewtonSceneFolderLoader.load(noCtrlReq, mode: .serial).controller)

            let badEnabled = try NewtonSceneFolderLoader.load(galleryReq, mode: .colored)
            XCTAssertThrowsError(try SimulationSession(content: badEnabled, backend: .metal), "\(field)=\(value)") { error in
                XCTAssertTrue("\(error)".contains("fader"), "expected fader validation error: \(error)")
            }

            let badDisabled = try NewtonSceneFolderLoader.load(noCtrlReq, mode: .colored)
            let session = try SimulationSession(content: badDisabled, backend: .metal)
            try session.step()
            XCTAssertEqual(session.frame, 1)
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Foundation
import Metal
import Scene
import Solver
import XCTest
import simd

/// Unit and GPU physics stress tests for the `franka_duck_jump_rope` scene, moving-body swivel
/// `rod_clamps`, and `JumpRopePolicyController`.
final class JumpRopeStressTests: XCTestCase {
    private static func jumpRopeSceneURL() -> URL? {
        let candidates = [
            URL(fileURLWithPath: "/Users/laki/Documents/GitHub/steel-webgpu/assets/scenes/franka_duck_jump_rope"),
            URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()  // Newton
                .deletingLastPathComponent()  // AssetsTests
                .deletingLastPathComponent()  // Tests
                .deletingLastPathComponent()  // steel-metal
                .deletingLastPathComponent()  // steel
                .deletingLastPathComponent()  // GitHub
                .appendingPathComponent("steel-webgpu/assets/scenes/franka_duck_jump_rope"),
        ]
        for url in candidates {
            if FileManager.default.fileExists(atPath: url.appendingPathComponent("scene.json").path) {
                return url
            }
        }
        return nil
    }

    private func loadJumpRopeWorkload() throws -> (
        scene: SteelScene, compiled: CompiledScene, controller: JumpRopePolicyController
    ) {
        let url = try XCTUnwrap(
            Self.jumpRopeSceneURL(),
            "franka_duck_jump_rope scene folder not found alongside steel-metal")
        let scene = try SteelScene.load(from: url)
        let converted = try NewtonSceneConversion.description(
            of: scene, lenient: true, acceptsColoredSolveMode: true)
        var description = converted.description
        description.solver.solveMode = .serial
        description.solver.articulatedContactResponse = .propagation
        let compiled = try SceneCompiler.compile(
            description, options: SceneCompileOptions(lenient: true, contacts: .producer))
        let controller = try XCTUnwrap(
            try JumpRopePolicyController.load(scene, compiled: compiled),
            "Expected JumpRopePolicyController for franka_duck_jump_rope")
        XCTAssertTrue(controller.requiresPerSubstepState, "closed-loop MLP policy reads live state")
        return (scene, compiled, controller)
    }

    private func makeResidentSolver(
        compiled: CompiledScene, state: SteelState
    ) throws -> SteelResidentSolver {
        let contacts = try XCTUnwrap(compiled.contacts, "Expected built-in contact source")
        let producer = try contacts.makeGPUProducer(
            maxPairsPerBody: 32, maxContactPairsPerBody: 16, reuseStationaryContacts: false)
        let configuration = SteelSolverConfiguration(
            solveMode: .serial, articulatedContactResponse: .propagation)
        let solver = try SteelResidentSolver(
            model: compiled.model, initialState: state, producer: producer,
            bodyTargets: contacts.bodyTargets, worldOrigins: contacts.worldOrigins,
            options: compiled.options, capacity: compiled.capacity, configuration: configuration)
        try solver.setLinkFrames(compiled.principalRotation)
        return solver
    }

    /// Always-on unit test: moving-body swivel `rod_clamps` (`anchor_body >= 0`, `lock_rotation: false`)
    /// converts to a 3-DOF `.ball` loop closure with 3 DOFs and valid parent/child frames.
    func testMovingBodySwivelRodClampConvertsToBallLoopClosure() throws {
        let json: [String: Any] = [
            "gravity": [0.0, 0.0, -9.81],
            "fps": 60,
            "substeps": 4,
            "iterations": 12,
            "bodies": [
                "count": 4,
                "mass": [1.0, 1.0, 0.02, 0.02],
                "inertia": [
                    [0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01],
                    [0.01, 0, 0, 0, 0.01, 0, 0, 0, 0.01],
                    [1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4],
                    [1e-4, 0, 0, 0, 1e-4, 0, 0, 0, 1e-4],
                ],
                "com": [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
                "q": [
                    [-0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0],
                    [0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0],
                    [-0.25, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0],
                    [0.25, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0],
                ],
                "label": ["anchor_l", "anchor_r", "seg_0", "seg_1"],
            ],
            "joints": [
                "count": 4,
                "type": [3, 3, 4, 7],
                "parent": [-1, -1, -1, 2],
                "child": [0, 1, 2, 3],
                "X_p": [
                    [-0.5, 0, 0.5, 0, 0, 0, 1],
                    [0.5, 0, 0.5, 0, 0, 0, 1],
                    [0, 0, 0, 0, 0, 0, 1],
                    [0.25, 0, 0, 0, 0, 0, 1],
                ],
                "X_c": [
                    [0, 0, 0, 0, 0, 0, 1],
                    [0, 0, 0, 0, 0, 0, 1],
                    [0, 0, 0, 0, 0, 0, 1],
                    [-0.25, 0, 0, 0, 0, 0, 1],
                ],
                "axis": [
                    [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                    [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                ],
                "dof_dim": [[0, 0], [0, 0], [3, 3], [3, 3]],
                "articulation": [0, 1, 2, 2],
                "articulation_start": [0, 1, 2, 4],
                "q_start": [0, 0, 0, 7, 14],
                "qd_start": [0, 0, 0, 6, 12],
                "q": [
                    -0.25, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ],
                "armature": Array(repeating: 0.0, count: 12),
                "ke": [0, 0, 0, 0, 0, 0, 15000, 15000, 15000, 0.01, 0.01, 0.1],
                "kd": [0, 0, 0, 0, 0, 0, 2, 2, 2, 0.02, 0.02, 0.05],
                "effort": Array(repeating: 0.0, count: 12),
                "lower": Array(repeating: -1e10, count: 12),
                "upper": Array(repeating: 1e10, count: 12),
                "vel_limit": Array(repeating: 1e6, count: 12),
                "friction": Array(repeating: 0.0, count: 12),
                "target_q": [
                    -0.25, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ],
                "target_qd": Array(repeating: 0.0, count: 12),
                "label": ["fix_l", "fix_r", "rope_root", "rope_cable_1"],
            ],
            "shapes": [],
            "visuals": [],
            "filters": [],
            "mimics": [],
            "targets": ["off": 0, "n": 0],
            "target_frames": 0,
            "driven": 0,
            "targets_held": false,
            "mouse_drag": true,
            "integral_count": 0,
            "demo": "swivel_unit",
            "joint_type_names": [
                "PRISMATIC": 0, "REVOLUTE": 1, "BALL": 2, "FIXED": 3,
                "FREE": 4, "DISTANCE": 5, "D6": 6, "CABLE": 7,
            ],
            "cables": [
                [
                    "parent": 2,
                    "child": 3,
                    "extensible": true,
                    "rest_length": 0.5,
                    "stretch_stiffness": 15000.0,
                    "stretch_damping": 2.0,
                    "bend_stiffness": 0.01,
                    "bend_damping": 0.02,
                    "twist_stiffness": 0.1,
                    "twist_damping": 0.05,
                    "label": "rope_cable_1",
                ]
            ],
            "rod_anchors": [
                ["body": 2, "anchor_body": 0, "offset": [0.25, 0.0, 0.0], "quat": [0.0, 0.0, 0.0, 1.0]]
            ],
            "rod_clamps": [
                ["body": 3, "anchor_body": 1, "offset": [-0.25, 0.0, 0.0], "lock_rotation": false, "compliance": 1e-6]
            ],
        ]
        let data = try JSONSerialization.data(withJSONObject: json)
        let scene = try SteelScene.load(json: data, bin: Data(), folder: URL(fileURLWithPath: "/tmp"))
        let (desc, _) = try NewtonSceneConversion.description(of: scene, lenient: true)

        // Left anchor replaced free joint on seg_0 with a fixed joint attached to anchor_l (body 0).
        let rootFixed = try XCTUnwrap(desc.joints.first { $0.child == 2 && !$0.isLoopClosure })
        XCTAssertEqual(rootFixed.kind, .fixed)
        XCTAssertEqual(rootFixed.parent, 0)

        // Right swivel clamp emitted a 3-DOF .ball loop closure between anchor_r (body 1) and seg_1 (body 3).
        let clamp = try XCTUnwrap(desc.joints.first { $0.isLoopClosure && $0.child == 3 })
        XCTAssertEqual(clamp.kind, .ball)
        XCTAssertEqual(clamp.parent, 1)
        XCTAssertEqual(clamp.dofs.count, 3)
        XCTAssertEqual(clamp.parentFrame.position.x, -0.25, accuracy: 1e-6)
    }

    /// 20-second Metal GPU stress test: dual Frankas spin real Steel cable cleanly while Open Duck Mini v2
    /// executes continuous closed-loop jumps with zero falls, tight attachments, real overhead clearance, and
    /// faster-than-real-time Metal GPU throughput.
    func testJumpRopeLongHorizonAndPerformance() throws {
        try XCTSkipUnless(Self.jumpRopeSceneURL() != nil, "franka_duck_jump_rope asset not present")
        _ = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let (scene, compiled, controller) = try loadJumpRopeWorkload()

        let labels = try XCTUnwrap(scene.bodies.label)
        let iL = try XCTUnwrap(labels.firstIndex(of: "fr3_left/fr3_hand_tcp"))
        let iR = try XCTUnwrap(labels.firstIndex(of: "fr3_right/fr3_hand_tcp"))
        let iS0 = try XCTUnwrap(labels.firstIndex(of: "jump_rope_seg_0"))
        let iSM = try XCTUnwrap(labels.firstIndex(of: "jump_rope_seg_15"))
        let iS29 = try XCTUnwrap(labels.firstIndex(of: "jump_rope_seg_29"))
        let iDuck = try XCTUnwrap(labels.firstIndex(of: "duck/trunk_assembly"))
        let iLFoot = try XCTUnwrap(labels.firstIndex(of: "duck/foot_assembly"))
        let iRFoot = try XCTUnwrap(labels.firstIndex(of: "duck/foot_assembly_2"))

        var state = compiled.initialState
        let solver = try makeResidentSolver(compiled: compiled, state: state)
        let kin = SteelCPUSolver(model: compiled.model)
        let layout = ControlLayout(model: compiled.model)
        try controller.prepare(for: layout)

        let initPoses = compiled.bodyStates(kin.worldBodyStates(state))
        let footZOffset = min(initPoses[iLFoot].position.z, initPoses[iRFoot].position.z) - 0.001

        let frames = 1200  // 20 seconds @ 60 Hz
        let substeps = compiled.substeps
        let dt = Float(compiled.dt)
        let period = compiled.dt * Double(substeps)

        var prevRopeY: Float = 0.25
        var cleanJumps = 0
        var ropeHits = 0
        var overheadPasses = 0
        var sawOverheadThisCycle = false
        var minUpZ: Float = 1.0
        var maxDisp: Float = 0.0
        var maxErrL: Float = 0.0
        var maxErrR: Float = 0.0
        var minRopeZ: Float = 10.0
        var gpuTotalSeconds: Double = 0.0

        for f in 0..<frames {
            controller.control(
                ControlTime(time: Double(f) * period, step: f, period: period),
                state: &state, layout: layout)
            try solver.uploadControls(state)
            try solver.run(steps: substeps, dt: dt)
            gpuTotalSeconds += solver.lastGPUTime
            try solver.download(into: &state)

            let poses = compiled.bodyStates(kin.worldBodyStates(state))
            let duck = poses[iDuck]
            XCTAssertTrue(
                duck.position.x.isFinite && duck.position.y.isFinite && duck.position.z.isFinite,
                "NaN at frame \(f)")

            let dq = simd_quatf(
                ix: duck.rotation.imag.x, iy: duck.rotation.imag.y,
                iz: duck.rotation.imag.z, r: duck.rotation.real)
            let up = dq.act(SIMD3<Float>(0, 0, 1))
            minUpZ = min(minUpZ, up.z)
            let disp = hypot(duck.position.x, duck.position.y)
            maxDisp = max(maxDisp, disp)

            let pL = poses[iL].position
            let pR = poses[iR].position
            let p0 = poses[iS0].position
            let pm = poses[iSM].position
            let p29 = poses[iS29].position
            if f > 30 {
                maxErrL = max(maxErrL, simd_length(p0 - pL))
                maxErrR = max(maxErrR, simd_length(p29 - pR))
                minRopeZ = min(minRopeZ, pm.z)
                if pm.z > 0.65 && !sawOverheadThisCycle {
                    overheadPasses += 1
                    sawOverheadThisCycle = true
                }
                if prevRopeY * pm.y <= 0 && abs(pm.y - prevRopeY) > 1e-4 {
                    if pm.z < 0.45 {
                        sawOverheadThisCycle = false
                        let footSole = min(poses[iLFoot].position.z, poses[iRFoot].position.z) - footZOffset
                        if footSole > pm.z + 0.006 {
                            cleanJumps += 1
                        } else {
                            ropeHits += 1
                        }
                    }
                }
            }
            prevRopeY = pm.y
        }
        let gpuMsPerFrame = gpuTotalSeconds * 1000.0 / Double(frames)

        XCTAssertGreaterThan(minUpZ, 0.72, "Duck tipped over (minUpZ=\(minUpZ))")
        XCTAssertLessThan(maxDisp, 0.28, "Duck drifted too far (maxDisp=\(maxDisp) m)")
        XCTAssertGreaterThanOrEqual(
            cleanJumps, 18, "Expected >= 18 clean jumps in 20s, got \(cleanJumps) (hits=\(ropeHits))")
        XCTAssertLessThanOrEqual(ropeHits, 1, "Too many rope hits in 20s: \(ropeHits)")
        XCTAssertGreaterThanOrEqual(overheadPasses, 18, "Expected >= 18 full overhead passes, got \(overheadPasses)")
        XCTAssertLessThan(maxErrL, 0.045, "Left rope handle separated (\(maxErrL) m)")
        XCTAssertLessThan(maxErrR, 0.045, "Right rope handle separated (\(maxErrR) m)")
        XCTAssertGreaterThan(minRopeZ, -0.015, "Rope clipped deep below floor (minRopeZ=\(minRopeZ) m)")
        XCTAssertLessThan(gpuMsPerFrame, 12.0, "Metal exceeded real-time budget (\(gpuMsPerFrame) ms/frame GPU)")
    }

    /// Positive control: disabling the duck's jump policy (`jumpingEnabled = false`) MUST let the spinning
    /// rope genuinely hit and displace/knock down the duck — proving zero collision filtering / cheating.
    func testNonJumpingDuckIsGenuinelyHitBySpinningRope() throws {
        try XCTSkipUnless(Self.jumpRopeSceneURL() != nil, "franka_duck_jump_rope asset not present")
        _ = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let (scene, compiled, controller) = try loadJumpRopeWorkload()
        controller.jumpingEnabled = false

        let labels = try XCTUnwrap(scene.bodies.label)
        let iDuck = try XCTUnwrap(labels.firstIndex(of: "duck/trunk_assembly"))

        var state = compiled.initialState
        let solver = try makeResidentSolver(compiled: compiled, state: state)
        let kin = SteelCPUSolver(model: compiled.model)
        let layout = ControlLayout(model: compiled.model)
        try controller.prepare(for: layout)

        let substeps = compiled.substeps
        let dt = Float(compiled.dt)
        let period = compiled.dt * Double(substeps)

        var minUpZ: Float = 1.0
        var maxDisp: Float = 0.0
        for f in 0..<240 {  // 4 seconds
            controller.control(
                ControlTime(time: Double(f) * period, step: f, period: period),
                state: &state, layout: layout)
            try solver.uploadControls(state)
            try solver.run(steps: substeps, dt: dt)
            try solver.download(into: &state)

            let duck = compiled.bodyStates(kin.worldBodyStates(state))[iDuck]
            XCTAssertTrue(
                duck.position.x.isFinite && duck.position.y.isFinite && duck.position.z.isFinite,
                "NaN on collision at frame \(f)")
            let dq = simd_quatf(
                ix: duck.rotation.imag.x, iy: duck.rotation.imag.y,
                iz: duck.rotation.imag.z, r: duck.rotation.real)
            let up = dq.act(SIMD3<Float>(0, 0, 1))
            minUpZ = min(minUpZ, up.z)
            maxDisp = max(maxDisp, hypot(duck.position.x, duck.position.y))
        }

        XCTAssertTrue(
            minUpZ < 0.85 || maxDisp > 0.10,
            "Expected spinning rope to physically disturb non-jumping duck (minUpZ=\(minUpZ), maxDisp=\(maxDisp) m)")
    }

    /// Perturbation stress test: lateral impulse push mid-run at t = 3.5 s must be absorbed by the closed-loop
    /// neural policy without falling through t = 12 s.
    func testJumpRopeRecoversFromMidRunPush() throws {
        try XCTSkipUnless(Self.jumpRopeSceneURL() != nil, "franka_duck_jump_rope asset not present")
        _ = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let (scene, compiled, controller) = try loadJumpRopeWorkload()

        let labels = try XCTUnwrap(scene.bodies.label)
        let iDuck = try XCTUnwrap(labels.firstIndex(of: "duck/trunk_assembly"))
        let duckQdStart = controller.duckFreeQd

        var state = compiled.initialState
        let solver = try makeResidentSolver(compiled: compiled, state: state)
        let kin = SteelCPUSolver(model: compiled.model)
        let layout = ControlLayout(model: compiled.model)
        try controller.prepare(for: layout)

        let substeps = compiled.substeps
        let dt = Float(compiled.dt)
        let period = compiled.dt * Double(substeps)

        var minUpZ: Float = 1.0
        for f in 0..<720 {  // 12 seconds
            if f == 195 {
                // Inject lateral velocity disturbance (+0.16 m/s X, -0.14 m/s Y) at t = 3.25 s (planted stance).
                state.qd[duckQdStart + 0] += 0.16
                state.qd[duckQdStart + 1] -= 0.14
                try solver.upload(state)
            }
            controller.control(
                ControlTime(time: Double(f) * period, step: f, period: period),
                state: &state, layout: layout)
            try solver.uploadControls(state)
            try solver.run(steps: substeps, dt: dt)
            try solver.download(into: &state)

            let duck = compiled.bodyStates(kin.worldBodyStates(state))[iDuck]
            XCTAssertTrue(duck.position.x.isFinite && duck.position.z.isFinite, "NaN after push at frame \(f)")
            let dq = simd_quatf(
                ix: duck.rotation.imag.x, iy: duck.rotation.imag.y,
                iz: duck.rotation.imag.z, r: duck.rotation.real)
            let up = dq.act(SIMD3<Float>(0, 0, 1))
            minUpZ = min(minUpZ, up.z)
        }

        XCTAssertGreaterThan(minUpZ, 0.70, "Duck failed to recover from mid-run push (minUpZ=\(minUpZ))")
    }
}

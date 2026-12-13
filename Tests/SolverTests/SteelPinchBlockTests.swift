// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import XCTest
import Scene
@testable import Solver

/// Tests GPU-resident pinch block detection and exact Delassus block solves (newton#58)
/// on high-mass-ratio grasps of both free rigid bodies and multi-link articulated chains.
final class SteelPinchBlockTests: XCTestCase {

    /// Builds a heavy 2-jaw parallel gripper articulation:
    /// - Body 0: vertical lifting carriage (prismatic along +Z, mass 5.0 kg)
    /// - Body 1: left jaw (prismatic along +X, mass 2.0 kg)
    /// - Body 2: right jaw (prismatic along -X, mass 2.0 kg)
    private func heavyGripper(zStart: Float, jawHalf: F3 = F3(0.015, 0.04, 0.035)) -> SteelArticulation {
        let carriage = SteelBody(
            mass: 5.0,
            inertia: F3(0.05, 0.05, 0.05),
            shape: .none)
        let jawL = SteelBody(
            mass: 2.0,
            inertia: F3(0.01, 0.01, 0.01),
            shape: .box(jawHalf),
            friction: 1.0)
        let jawR = SteelBody(
            mass: 2.0,
            inertia: F3(0.01, 0.01, 0.01),
            shape: .box(jawHalf),
            friction: 1.0)

        let liftJoint = SteelJoint(
            type: .prismatic, parent: -1, child: 0,
            parentAnchor: Transform(position: F3(0, 0, zStart), rotation: Quat(ix: 0, iy: 0, iz: 0, r: 1)),
            axis: F3(0, 0, 1),
            targetKe: 12000, targetKd: 350)
        let leftJoint = SteelJoint(
            type: .prismatic, parent: 0, child: 1,
            parentAnchor: Transform(position: F3(0, 0, 0), rotation: Quat(ix: 0, iy: 0, iz: 0, r: 1)),
            axis: F3(1, 0, 0),
            targetKe: 4000, targetKd: 120)
        let rightJoint = SteelJoint(
            type: .prismatic, parent: 0, child: 2,
            parentAnchor: Transform(position: F3(0, 0, 0), rotation: Quat(ix: 0, iy: 0, iz: 0, r: 1)),
            axis: F3(-1, 0, 0),
            targetKe: 4000, targetKd: 120)

        return SteelArticulation(bodies: [carriage, jawL, jawR], joints: [liftJoint, leftJoint, rightJoint])
    }

    /// Builds a 5-link light articulated chain along Y (free root on link 0 + 4 revolute X joints),
    /// centered at (0, 0, zStart) so link 2 (the middle link) sits right at X=0, Y=0 between the jaws.
    private func lightArticulatedChain(zStart: Float, linkMass: Float = 0.04) -> SteelArticulation {
        let half = F3(0.02, 0.03, 0.02) // 4 cm wide (X), 6 cm long (Y), 4 cm tall (Z)
        let pitch: Float = 0.068        // slight gap between adjacent links
        let inertia = F3(
            linkMass * (half.y * half.y + half.z * half.z) / 3.0,
            linkMass * (half.x * half.x + half.z * half.z) / 3.0,
            linkMass * (half.x * half.x + half.y * half.y) / 3.0)

        var bodies: [SteelBody] = []
        var joints: [SteelJoint] = []
        let nLinks = 5
        for i in 0..<nLinks {
            bodies.append(SteelBody(mass: linkMass, inertia: inertia, shape: .box(half), friction: 1.0))
            if i == 0 {
                joints.append(SteelJoint(
                    type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(0, -2.0 * pitch, zStart),
                                            rotation: Quat(ix: 0, iy: 0, iz: 0, r: 1))))
            } else {
                joints.append(SteelJoint(
                    type: .revolute, parent: Int32(i - 1), child: Int32(i),
                    parentAnchor: Transform(position: F3(0, 0.5 * pitch, 0),
                                            rotation: Quat(ix: 0, iy: 0, iz: 0, r: 1)),
                    childAnchor: Transform(position: F3(0, -0.5 * pitch, 0),
                                           rotation: Quat(ix: 0, iy: 0, iz: 0, r: 1)),
                    axis: F3(1, 0, 0),
                    targetKd: 0.002))
            }
        }
        return SteelArticulation(bodies: bodies, joints: joints)
    }

    func testUnpinchedFreeBodyOnGroundTriggersZeroBlocks() throws {
        // Two free boxes alone (no non-free articulation) do not enable pinch blocks even when opted in.
        let boxA = SteelSystemTests.freeBox(half: F3(0.03, 0.03, 0.03), mass: 0.1, at: F3(-0.2, 0, 0.032))
        let boxB = SteelSystemTests.freeBox(half: F3(0.03, 0.03, 0.03), mass: 0.1, at: F3(0.2, 0, 0.032))
        var freeOnly = SteelModel(articulations: [boxA, boxB], worlds: 1, gravity: F3(0, 0, -9.81))
        freeOnly.groundEnabled = true
        var opts = SteelOptions()
        opts.iterations = 8
        opts.pinchBlocks = true
        let freeSolver = try SteelMetalSolver(model: freeOnly, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 128))
        XCTAssertNil(freeSolver.pinchBlocks, "Free-body-only worlds without an articulated body should not allocate pinch blocks")

        // Default SteelOptions.pinchBlocks == false leaves pinch blocks disabled.
        let gripper = heavyGripper(zStart: 0.04, jawHalf: F3(0.015, 0.04, 0.02))
        var model = SteelModel(articulations: [gripper, boxA], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        var defaultOpts = SteelOptions()
        defaultOpts.iterations = 8
        let defaultSolver = try SteelMetalSolver(model: model, options: defaultOpts, capacity: SteelCapacity(maxRowsPerWorld: 128))
        XCTAssertNil(defaultSolver.pinchBlocks, "Pinch blocks must be off by default")

        // With pinchBlocks enabled on an articulated world, static-ground-only contacts trigger zero blocks.
        let solver = try SteelMetalSolver(model: model, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 128))
        XCTAssertNotNil(solver.pinchBlocks)
        var state = SteelState(model: model)
        state.q[1] = -0.06; state.q[2] = -0.06
        state.targetPos[1] = -0.06; state.targetPos[2] = -0.06
        solver.upload(state)
        try solver.run(steps: 20, dt: 1.0 / 240.0)
        XCTAssertEqual(solver.pinchBlocks?.detectedBlockCount(world: 0), 0,
                       "Static-ground-only contacts must not trigger a pinch block")
    }

    private func pinchPair(at z: Float) -> [SteelArticulation] {
        let sphere = SteelArticulation(
            bodies: [SteelBody(mass: 0.05, inertia: F3(repeating: 0.000008), shape: .sphere(radius: 0.02), friction: 1)],
            joints: [SteelJoint(type: .free, parent: -1, child: 0,
                parentAnchor: Transform(position: F3(0, 0, z), rotation: Quat(real: 1, imag: .zero)))])
        return [heavyGripper(zStart: z), sphere]
    }

    func testPinchEndpointTransmitsJawAndLiftGradients() throws {
        var model = SteelModel(articulations: pinchPair(at: 0.3), worlds: 9, gravity: .zero)
        model.groundEnabled = false
        let dt: Float = 1 / 240, width: Float = 0.0001
        var options = SteelOptions()
        options.pinchBlocks = true
        // Disable friction in ordinary sweeps. Only the APG block can transmit lift.
        options.contactFrictionPositionIterations = 0
        options.iterations = 32
        options.velocityIterations = 0
        var state = SteelState(model: model)
        let n = model.dofCount / model.worldCount
        for w in 0..<model.worldCount {
            let d = w * n, q = w * model.coordCount / model.worldCount
            state.q[q + 1] = w == 5 ? -0.06 : -0.0349
            state.q[q + 2] = state.q[q + 1]
            state.targetPos[d + 1] = -0.032
            state.targetPos[d + 2] = -0.032
            state.targetPos[d] = 0.0002
            if w == 1 || w == 2 { state.targetPos[d] += w == 1 ? width : -width }
            // In the final three worlds the payload slides through the grip.
            if w >= 6 { state.qd[d + 5] = -4 }
            if [3, 4, 7, 8].contains(w) { state.targetPos[d + 1] += (w == 3 || w == 7) ? width : -width }
        }
        let resident = try SteelResidentSolver(model: model, initialState: state, options: options)
        let tape = try SteelBackwardTape(resident: resident)
        try tape.record(substeps: 1, dt: dt) { try resident.run(steps: 1, dt: dt) }
        let blocks = try XCTUnwrap(resident.solver.pinchBlocks)
        for w in 0..<model.worldCount where w != 5 { XCTAssertEqual(blocks.detectedBlockCount(world: w), 1) }
        XCTAssertEqual(blocks.detectedBlockCount(world: 5), 0)
        XCTAssertEqual(tape.constraintSolution?.passes.first?.pinchCount, 1)
        var output = state
        try resident.download(into: &output)
        // Reuse the solver workspaces before pulling the original recorded step.
        try resident.upload(state)
        try resident.run(steps: 1, dt: dt)
        var reference = state
        try resident.download(into: &reference)
        for (x, y) in zip(output.qd, reference.qd) { XCTAssertEqual(x, y, accuracy: 2e-5) }

        var open = state
        for w in 0..<model.worldCount {
            let q = w * model.coordCount / model.worldCount
            open.q[q + 1] = -0.06
            open.q[q + 2] = -0.06
        }
        try resident.upload(open)
        try resident.run(steps: 1, dt: dt)
        XCTAssertEqual(blocks.detectedBlockCount(world: 0), 0)

        options.pinchBlocks = false
        let control = try SteelResidentSolver(model: model, initialState: state, options: options)
        try control.run(steps: 1, dt: dt)
        try control.download(into: &reference)
        XCTAssertEqual(reference.qd[5], 0, accuracy: 1e-7)
        XCTAssertGreaterThan(output.qd[5], 1e-4)

        // Exercise the single-seed path with solver diagnostics as well as
        // the batched basis used for exported response columns.
        let device = resident.solver.device
        let seed = try XCTUnwrap(device.makeBuffer(length: 8 * model.dofCount, options: .storageModeShared))
        let gradient = try XCTUnwrap(device.makeBuffer(length: 20 * model.dofCount, options: .storageModeShared))
        let values = seed.contents().assumingMemoryBound(to: Float.self)
        values.initialize(repeating: 0, count: 2 * model.dofCount)
        for w in 0..<model.worldCount { values[model.dofCount + w * n + 5] = 1 }
        var report = [Float](repeating: 0, count: 5 * model.worldCount)
        _ = try report.withUnsafeMutableBufferPointer {
            try SteelBackwardTape.pullEndpoints([tape], seeds: seed, results: [gradient], residuals: $0)
        }
        XCTAssertTrue(report.allSatisfy { $0.isFinite })
        let direct = gradient.contents().assumingMemoryBound(to: Float.self)

        let matrix = try tape.recordedBuffer(.executedResponse)
        let entries = matrix.contents().assumingMemoryBound(to: Float.self)
        XCTAssertLessThan(output.qd[6 * n + 5], -0.1)
        for (world, axis, joint, plus) in [(0, 5, 0, 1), (0, 3, 1, 3), (6, 5, 1, 7)] {
            let measured = (output.qd[plus * n + axis] - output.qd[(plus + 1) * n + axis]) / (2 * width)
            let predicted = entries[(((world * 2 + 1) * n + axis) * 5 + 2) * n + joint]
            if axis == 5 {
                XCTAssertEqual(direct[2 * model.dofCount + world * n + joint], predicted, accuracy: 1e-4)
                XCTAssertLessThan(report[world * 5 + 3], 1e-3)
            }
            XCTAssertGreaterThan(abs(measured), 0.05)
            XCTAssertEqual(predicted, measured, accuracy: max(0.01, abs(measured) * 0.04))
            XCTAssertEqual(entries[(((5 * 2 + 1) * n + axis) * 5 + 2) * n + joint], 0, accuracy: 1e-6)
        }
    }

    func testPinchEndpointSeparatesTwoGrasps() throws {
        var model = SteelModel(articulations: pinchPair(at: 0.3) + pinchPair(at: 0.6), worlds: 3, gravity: .zero)
        model.groundEnabled = false
        let dt: Float = 1 / 240, width: Float = 0.0001
        var options = SteelOptions()
        options.pinchBlocks = true
        options.iterations = 32
        options.velocityIterations = 0
        var state = SteelState(model: model)
        let n = model.dofCount / model.worldCount
        for w in 0..<model.worldCount {
            for j in 0..<2 {
                let d = w * n + j * 9, q = w * model.coordCount / model.worldCount + j * 10
                state.q[q + 1] = -0.0349
                state.q[q + 2] = -0.0349
                state.targetPos[d + 1] = -0.032
                state.targetPos[d + 2] = -0.032
                state.targetPos[d] = (j == 0 ? 1 : -1) * (0.0002 + [0, width, -width][w])
            }
        }
        let resident = try SteelResidentSolver(model: model, initialState: state, options: options)
        let tape = try SteelBackwardTape(resident: resident)
        try tape.record(substeps: 1, dt: dt) { try resident.run(steps: 1, dt: dt) }
        XCTAssertEqual(tape.constraintSolution?.passes.first?.pinchCount, 2)
        try resident.download(into: &state)
        let matrix = try tape.recordedBuffer(.executedResponse)
        let entries = matrix.contents().assumingMemoryBound(to: Float.self)
        for j in 0..<2 {
            let axis = j * 9 + 5, base = ((n + axis) * 5 + 2) * n
            let measured = (state.qd[n + axis] - state.qd[2 * n + axis]) / (2 * width)
            XCTAssertGreaterThan(abs(measured), 1)
            XCTAssertEqual(entries[base + j * 9], (j == 0 ? 1 : -1) * measured, accuracy: 0.02)
            XCTAssertEqual(entries[base + (1 - j) * 9], 0, accuracy: 1e-6)
        }
    }

    func testHeavyJawsPinchAndLiftLightFreeBody() throws {
        // 40:1 jaw-to-object mass ratio (2.0 kg jaws vs 0.05 kg free box) at tight 8-iteration budget.
        let boxHalf = F3(0.02, 0.03, 0.025)
        let freeObj = SteelSystemTests.freeBox(half: boxHalf, mass: 0.05, at: F3(0, 0, boxHalf.z + 0.001))
        let gripper = heavyGripper(zStart: boxHalf.z + 0.002)
        var model = SteelModel(articulations: [gripper, freeObj], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = 0.8

        var opts = SteelOptions()
        opts.iterations = 8
        opts.velocityIterations = 2
        opts.pinchBlocks = true
        let solver = try SteelMetalSolver(model: model, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 256))
        XCTAssertNotNil(solver.pinchBlocks)

        var state = SteelState(model: model)
        // Start jaws open at +/- 0.06 m (gripper joints are DOFs 0=lift, 1=leftX, 2=rightX).
        state.q[0] = 0.0
        state.q[1] = -0.06
        state.q[2] = -0.06
        state.targetPos[0] = 0.0
        state.targetPos[1] = -0.06
        state.targetPos[2] = -0.06
        solver.upload(state)

        let dt: Float = 1.0 / 240.0
        var maxDetectedBlocks = 0
        var maxDetectedContacts = 0

        // Phase 1 (0.25 s): Close jaws onto the 0.04 m wide box (jawHalf.x = 0.015, boxHalf.x = 0.02 -> contact at -0.035).
        for step in 0..<60 {
            let s = Float(step + 1) / 60.0
            let jawTarget: Float = -0.06 + s * (0.06 - 0.033) // squeeze ~2 mm past contact
            state.targetPos[0] = 0.0
            state.targetPos[1] = jawTarget
            state.targetPos[2] = jawTarget
            solver.uploadControls(state)
            try solver.run(steps: 1, dt: dt)
            maxDetectedBlocks = max(maxDetectedBlocks, solver.pinchBlocks?.detectedBlockCount(world: 0) ?? 0)
            maxDetectedContacts = max(maxDetectedContacts, solver.pinchBlocks?.detectedContactCount(world: 0) ?? 0)
        }

        // Phase 2 (0.45 s): Lift carriage 0.25 m vertically while holding squeeze.
        for step in 0..<108 {
            let s = min(1.0, Float(step + 1) / 80.0)
            state.targetPos[0] = 0.25 * s
            state.targetPos[1] = -0.033
            state.targetPos[2] = -0.033
            solver.uploadControls(state)
            try solver.run(steps: 1, dt: dt)
            maxDetectedBlocks = max(maxDetectedBlocks, solver.pinchBlocks?.detectedBlockCount(world: 0) ?? 0)
            maxDetectedContacts = max(maxDetectedContacts, solver.pinchBlocks?.detectedContactCount(world: 0) ?? 0)
        }

        solver.download(into: &state)
        // Free body root q starts at index 3 (after 3 prismatic gripper DOFs): [px, py, pz, qx, qy, qz, qw].
        let finalBoxZ = state.q[3 + 2]
        XCTAssertTrue(state.q.allSatisfy(\.isFinite), "All coordinates must remain finite")
        XCTAssertGreaterThan(maxDetectedBlocks, 0, "Opposing jaws on light free body must trigger a pinch block")
        XCTAssertGreaterThanOrEqual(maxDetectedContacts, 2, "Pinch block must contain opposing jaw contacts")
        XCTAssertGreaterThan(finalBoxZ, 0.20, "Pinched light free body should lift cleanly with the heavy jaws (got z=\(finalBoxZ))")
    }

    func testHeavyJawsPinchAndLiftArticulatedChain() throws {
        // 50:1 jaw-to-link mass ratio (2.0 kg jaws vs 5-link articulated chain of 0.04 kg links) at 8 iterations.
        let chain = lightArticulatedChain(zStart: 0.022, linkMass: 0.04)
        let gripper = heavyGripper(zStart: 0.024)
        var model = SteelModel(articulations: [gripper, chain], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = 0.8

        var opts = SteelOptions()
        opts.iterations = 8
        opts.velocityIterations = 2
        opts.pinchBlocks = true
        let solver = try SteelMetalSolver(model: model, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 384))
        XCTAssertNotNil(solver.pinchBlocks)

        var state = SteelState(model: model)
        state.q[0] = 0.0
        state.q[1] = -0.06
        state.q[2] = -0.06
        state.targetPos[0] = 0.0
        state.targetPos[1] = -0.06
        state.targetPos[2] = -0.06
        solver.upload(state)

        let dt: Float = 1.0 / 240.0
        var maxDetectedBlocks = 0
        var maxDetectedContacts = 0

        // Phase 1 (0.25 s): Close jaws onto middle link (link 2, width 0.04 m -> contact at -0.035).
        for step in 0..<60 {
            let s = Float(step + 1) / 60.0
            let jawTarget: Float = -0.06 + s * (0.06 - 0.033)
            state.targetPos[0] = 0.0
            state.targetPos[1] = jawTarget
            state.targetPos[2] = jawTarget
            solver.uploadControls(state)
            try solver.run(steps: 1, dt: dt)
            maxDetectedBlocks = max(maxDetectedBlocks, solver.pinchBlocks?.detectedBlockCount(world: 0) ?? 0)
            maxDetectedContacts = max(maxDetectedContacts, solver.pinchBlocks?.detectedContactCount(world: 0) ?? 0)
        }

        // Phase 2 (0.45 s): Lift carriage 0.25 m vertically, suspending the 5-link chain from its middle link.
        for step in 0..<108 {
            let s = min(1.0, Float(step + 1) / 80.0)
            state.targetPos[0] = 0.25 * s
            state.targetPos[1] = -0.033
            state.targetPos[2] = -0.033
            solver.uploadControls(state)
            try solver.run(steps: 1, dt: dt)
            maxDetectedBlocks = max(maxDetectedBlocks, solver.pinchBlocks?.detectedBlockCount(world: 0) ?? 0)
            maxDetectedContacts = max(maxDetectedContacts, solver.pinchBlocks?.detectedContactCount(world: 0) ?? 0)
        }

        solver.download(into: &state)
        let rootLinkZ = state.q[3 + 2] // link 0 hangs ~2 links (~0.136 m) below link 2 when lifted to z ~ 0.27 m
        XCTAssertTrue(state.q.allSatisfy(\.isFinite), "All chain coordinates must remain finite")
        XCTAssertGreaterThan(maxDetectedBlocks, 0, "Opposing jaws on articulated chain link must trigger a pinch block")
        XCTAssertGreaterThanOrEqual(maxDetectedContacts, 2, "Pinch block must contain opposing jaw contacts")
        XCTAssertGreaterThan(rootLinkZ, 0.08, "Lifted 5-link articulated chain should be suspended cleanly off the ground (root z=\(rootLinkZ))")
    }

    func testPinchedFreeBodyOnGroundDoesNotSink() throws {
        // Heavy jaws pinch a light free box resting on the ground while pressing slightly downward.
        // Static-contact attachment (newton#58) keeps the ground contact inside the pinch block
        // so the box does not tunnel through the ground plane.
        let boxHalf = F3(0.02, 0.03, 0.025)
        let freeObj = SteelSystemTests.freeBox(half: boxHalf, mass: 0.05, at: F3(0, 0, boxHalf.z + 0.001))
        let gripper = heavyGripper(zStart: boxHalf.z + 0.015, jawHalf: F3(0.015, 0.04, 0.02))
        var model = SteelModel(articulations: [gripper, freeObj], worlds: 1, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = 0.8

        var opts = SteelOptions()
        opts.iterations = 8
        opts.velocityIterations = 2
        opts.pinchBlocks = true
        let solver = try SteelMetalSolver(model: model, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 256))
        XCTAssertNotNil(solver.pinchBlocks)

        var state = SteelState(model: model)
        state.q[0] = 0.0
        state.q[1] = -0.06
        state.q[2] = -0.06
        state.targetPos[0] = 0.0
        state.targetPos[1] = -0.06
        state.targetPos[2] = -0.06
        solver.upload(state)

        let dt: Float = 1.0 / 240.0
        var maxDetectedBlocks = 0
        for step in 0..<80 {
            let s = min(1.0, Float(step + 1) / 40.0)
            state.targetPos[0] = -0.002 * s
            state.targetPos[1] = -0.06 + s * (0.06 - 0.033)
            state.targetPos[2] = -0.06 + s * (0.06 - 0.033)
            solver.uploadControls(state)
            try solver.run(steps: 1, dt: dt)
            maxDetectedBlocks = max(maxDetectedBlocks, solver.pinchBlocks?.detectedBlockCount(world: 0) ?? 0)
        }

        solver.download(into: &state)
        let finalBoxZ = state.q[3 + 2]
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        XCTAssertGreaterThan(maxDetectedBlocks, 0, "Pinched box on ground must trigger a pinch block")
        XCTAssertGreaterThan(finalBoxZ, boxHalf.z - 0.004,
                             "Pinched free body must not sink into the ground plane (z=\(finalBoxZ), expected >= \(boxHalf.z - 0.004))")
    }

    func testMultiWorldMixedPinchedAndUnpinched() throws {
        // 4 parallel worlds: worlds 0 and 2 pinch and lift a light box; worlds 1 and 3 keep jaws open.
        let boxHalf = F3(0.02, 0.03, 0.025)
        let freeObj = SteelSystemTests.freeBox(half: boxHalf, mass: 0.05, at: F3(0, 0, boxHalf.z + 0.001))
        let gripper = heavyGripper(zStart: boxHalf.z + 0.002)
        var model = SteelModel(articulations: [gripper, freeObj], worlds: 4, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = 0.8

        var opts = SteelOptions()
        opts.iterations = 8
        opts.velocityIterations = 2
        opts.pinchBlocks = true
        let solver = try SteelMetalSolver(model: model, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 256))
        XCTAssertNotNil(solver.pinchBlocks)

        var state = SteelState(model: model)
        let qPerWorld = model.coordCount / 4
        let dofPerWorld = model.dofCount / 4
        for w in 0..<4 {
            let qb = w * qPerWorld
            let db = w * dofPerWorld
            state.q[qb + 0] = 0.0
            state.q[qb + 1] = -0.06
            state.q[qb + 2] = -0.06
            state.targetPos[db + 0] = 0.0
            state.targetPos[db + 1] = -0.06
            state.targetPos[db + 2] = -0.06
        }
        solver.upload(state)

        let dt: Float = 1.0 / 240.0
        var maxBlocks = [0, 0, 0, 0]
        for step in 0..<140 {
            let sClose = min(1.0, Float(step + 1) / 50.0)
            let sLift = step >= 50 ? min(1.0, Float(step - 49) / 70.0) : 0.0
            for w in 0..<4 {
                let db = w * dofPerWorld
                if w % 2 == 0 {
                    state.targetPos[db + 0] = 0.22 * sLift
                    state.targetPos[db + 1] = -0.06 + sClose * (0.06 - 0.033)
                    state.targetPos[db + 2] = -0.06 + sClose * (0.06 - 0.033)
                } else {
                    state.targetPos[db + 0] = 0.22 * sLift
                    state.targetPos[db + 1] = -0.06
                    state.targetPos[db + 2] = -0.06
                }
            }
            solver.uploadControls(state)
            try solver.run(steps: 1, dt: dt)
            for w in 0..<4 {
                maxBlocks[w] = max(maxBlocks[w], solver.pinchBlocks?.detectedBlockCount(world: w) ?? 0)
            }
        }

        solver.download(into: &state)
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        XCTAssertGreaterThan(maxBlocks[0], 0, "World 0 (pinching) must detect a pinch block")
        XCTAssertEqual(maxBlocks[1], 0, "World 1 (open jaws) must detect zero pinch blocks")
        XCTAssertGreaterThan(maxBlocks[2], 0, "World 2 (pinching) must detect a pinch block")
        XCTAssertEqual(maxBlocks[3], 0, "World 3 (open jaws) must detect zero pinch blocks")
        XCTAssertGreaterThan(state.q[0 * qPerWorld + 3 + 2], 0.17, "World 0 box should lift")
        XCTAssertLessThan(state.q[1 * qPerWorld + 3 + 2], 0.04, "World 1 box should stay on ground")
        XCTAssertGreaterThan(state.q[2 * qPerWorld + 3 + 2], 0.17, "World 2 box should lift")
        XCTAssertLessThan(state.q[3 * qPerWorld + 3 + 2], 0.04, "World 3 box should stay on ground")
    }

    func testPropagationPinchAndLiftLightFreeBodyAndChain() throws {
        // Verify pinch blocks work identically under articulatedContactResponse == .propagation
        // for both a light free body (40:1) and a 5-link articulated chain (50:1).
        for isChain in [false, true] {
            let boxHalf = F3(0.02, 0.03, 0.025)
            let payload = isChain
                ? lightArticulatedChain(zStart: 0.022, linkMass: 0.04)
                : SteelSystemTests.freeBox(half: boxHalf, mass: 0.05, at: F3(0, 0, boxHalf.z + 0.001))
            let gripper = heavyGripper(zStart: isChain ? 0.024 : boxHalf.z + 0.002, jawHalf: F3(0.015, 0.04, 0.020))
            var model = SteelModel(articulations: [gripper, payload], worlds: 1, gravity: F3(0, 0, -9.81))
            model.groundEnabled = true
            model.groundFriction = 0.8

            var opts = SteelOptions()
            opts.iterations = 8
            opts.velocityIterations = 2
            opts.pinchBlocks = true
            let solver = try SteelMetalSolver(
                model: model, options: opts,
                capacity: SteelCapacity(maxRowsPerWorld: isChain ? 384 : 256),
                articulatedContactResponse: .propagation)
            XCTAssertNotNil(solver.pinchBlocks, "Propagation response must also enable pinch blocks automatically")

            var state = SteelState(model: model)
            state.q[1] = -0.06; state.q[2] = -0.06
            state.targetPos[1] = -0.06; state.targetPos[2] = -0.06
            solver.upload(state)

            var maxBlocks = 0
            for step in 0..<168 {
                if step < 60 {
                    let s = Float(step + 1) / 60.0
                    state.targetPos[0] = 0.0
                    state.targetPos[1] = -0.06 + s * (0.06 - 0.033)
                    state.targetPos[2] = state.targetPos[1]
                } else {
                    let s = min(1.0, Float(step - 59) / 80.0)
                    state.targetPos[0] = 0.25 * s
                    state.targetPos[1] = -0.033
                    state.targetPos[2] = -0.033
                }
                solver.uploadControls(state)
                try solver.run(steps: 1, dt: 1.0 / 240.0)
                maxBlocks = max(maxBlocks, solver.pinchBlocks?.detectedBlockCount(world: 0) ?? 0)
            }

            solver.download(into: &state)
            let z = state.q[3 + 2]
            XCTAssertTrue(state.q.allSatisfy(\.isFinite))
            XCTAssertGreaterThan(maxBlocks, 0, "Propagation pinch must trigger a pinch block (isChain=\(isChain))")
            XCTAssertGreaterThan(z, isChain ? 0.08 : 0.20, "Propagation pinched payload should lift cleanly (isChain=\(isChain), z=\(z))")
        }
    }

    func testColoredSolverPinchAndLiftLightFreeBodyAndChain() throws {
        // Verify the shared PinchBlockCore works inside ColoredSolver for both a 40:1 light free body
        // and a 50:1 5-link articulated chain at 8 iterations.
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for isChain in [false, true] {
            let boxHalf = F3(0.02, 0.03, 0.025)
            let payload = isChain
                ? lightArticulatedChain(zStart: 0.022, linkMass: 0.04)
                : SteelSystemTests.freeBox(half: boxHalf, mass: 0.05, at: F3(0, 0, boxHalf.z + 0.001))
            let gripper = heavyGripper(zStart: isChain ? 0.024 : boxHalf.z + 0.002, jawHalf: F3(0.015, 0.04, 0.020))
            var model = SteelModel(articulations: [gripper, payload], worlds: 1, gravity: F3(0, 0, -9.81))
            model.groundEnabled = true
            model.groundFriction = 0.8

            var opts = SteelOptions()
            opts.iterations = 8
            opts.velocityIterations = 2
            opts.pinchBlocks = true
            var state = SteelState(model: model)
            state.q[1] = -0.06; state.q[2] = -0.06
            state.targetPos[1] = -0.06; state.targetPos[2] = -0.06

            let input = try ColoredSceneInput(
                name: isChain ? "colored_pinch_chain" : "colored_pinch_free",
                model: model, state: state, options: opts,
                frameDuration: 1.0 / 240.0, substeps: 1)
            let packed = try ColoredScenePacker.pack(input)
            let solver = try ColoredSolver(scene: packed, device: device, keepsGPUWarm: false)

            for step in 0..<168 {
                if step < 60 {
                    let s = Float(step + 1) / 60.0
                    state.targetPos[0] = 0.0
                    state.targetPos[1] = -0.06 + s * (0.06 - 0.033)
                    state.targetPos[2] = state.targetPos[1]
                } else {
                    let s = min(1.0, Float(step - 59) / 80.0)
                    state.targetPos[0] = 0.25 * s
                    state.targetPos[1] = -0.033
                    state.targetPos[2] = -0.033
                }
                try solver.uploadControls(state)
                try solver.advance(frames: 1, substeps: 1, dt: 1.0 / 240.0)
            }

            solver.download(into: &state)
            let z = state.q[3 + 2]
            XCTAssertTrue(state.q.allSatisfy(\.isFinite), "Colored pinch coordinates must remain finite (isChain=\(isChain))")
            XCTAssertGreaterThan(z, isChain ? 0.08 : 0.20,
                                 "Colored pinched payload should lift cleanly (isChain=\(isChain), z=\(z))")
        }
    }

    func testPinchBlocksReducePenetrationVsPlainPGS() throws {
        // Direct A/B control comparison: at 4 iterations on a 40:1 heavy-jaws grasp,
        // enabling pinchBlocks reduces peak contact penetration dramatically vs plain PGS.
        func runMaxPen(pinch: Bool, regularization: Float = 0.0) throws -> (penMM: Float, finalZ: Float) {
            let boxHalf = F3(0.02, 0.03, 0.025)
            let freeObj = SteelSystemTests.freeBox(half: boxHalf, mass: 0.05, at: F3(0, 0, boxHalf.z + 0.001))
            let gripper = heavyGripper(zStart: boxHalf.z + 0.002, jawHalf: F3(0.015, 0.04, 0.020))
            var model = SteelModel(articulations: [gripper, freeObj], worlds: 1, gravity: F3(0, 0, -9.81))
            model.groundEnabled = true
            model.groundFriction = 0.8

            var opts = SteelOptions()
            opts.iterations = 4
            opts.velocityIterations = 2
            opts.contactRegularization = regularization
            opts.pinchBlocks = pinch
            let solver = try SteelMetalSolver(model: model, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 256))
            if pinch { XCTAssertNotNil(solver.pinchBlocks) } else { XCTAssertNil(solver.pinchBlocks) }

            var state = SteelState(model: model)
            state.q[1] = -0.06; state.q[2] = -0.06
            state.targetPos[1] = -0.06; state.targetPos[2] = -0.06
            solver.upload(state)

            var maxPen: Float = 0
            for step in 0..<168 {
                if step < 60 {
                    let s = Float(step + 1) / 60.0
                    state.targetPos[0] = 0.0
                    state.targetPos[1] = -0.06 + s * (0.06 - 0.033)
                    state.targetPos[2] = state.targetPos[1]
                } else {
                    let s = min(1.0, Float(step - 59) / 80.0)
                    state.targetPos[0] = 0.25 * s
                    state.targetPos[1] = -0.033
                    state.targetPos[2] = -0.033
                }
                solver.uploadControls(state)
                try solver.run(steps: 1, dt: 1.0 / 240.0)
                if step % 6 == 0 {
                    let snap = solver.debugSnapshot()
                    let phi = solver.bRowPhi.contents().assumingMemoryBound(to: Float.self)
                    for r in 0..<snap.rowCount where snap.rowTypes[r] == 0 { maxPen = max(maxPen, -phi[r]) }
                }
            }
            solver.download(into: &state)
            XCTAssertTrue(state.q.allSatisfy(\.isFinite))
            return (maxPen * 1000.0, state.q[3 + 2])
        }

        let off = try runMaxPen(pinch: false)
        let on = try runMaxPen(pinch: true)
        XCTAssertGreaterThan(on.finalZ, 0.20)
        XCTAssertLessThan(on.penMM, off.penMM * 0.25,
                          "Pinch blocks should cut peak penetration by >4x vs plain PGS (on=\(on.penMM)mm, off=\(off.penMM)mm)")

        // Verify positive contactRegularization (g * diag units) stays stable and still beats plain PGS.
        let regOff = try runMaxPen(pinch: false, regularization: 0.01)
        let regOn = try runMaxPen(pinch: true, regularization: 0.01)
        XCTAssertGreaterThan(regOn.finalZ, 0.20)
        XCTAssertLessThan(regOn.penMM, regOff.penMM * 0.5,
                          "Regularized pinch blocks (g=0.01) should beat plain PGS (on=\(regOn.penMM)mm, off=\(regOff.penMM)mm)")
    }

    func testLargePinchBlockCrosses32RowBoundaryAndLiftsCleanly() throws {
        // Four opposing heavy prismatic jaws (+-X, +-Y) pinching a light 50 g free box simultaneously
        // with per-contact Coulomb friction generate 16 face-corner contacts (48 rows > 32) in a single
        // pinch block, exercising both 4-simdgroup G assembly and the 32 < n <= 48 APG path.
        let boxHalf = F3(0.025, 0.025, 0.025)
        let payload = SteelSystemTests.freeBox(half: boxHalf, mass: 0.05, at: F3(0, 0, boxHalf.z + 0.001))

        let carrier = SteelBody(mass: 10.0, inertia: F3(0.05, 0.05, 0.05), shape: .none, friction: 0.8)
        let jawHalfX = F3(0.015, 0.018, 0.020)
        let jawHalfY = F3(0.018, 0.015, 0.020)
        let jawX = SteelBody(mass: 2.0, inertia: F3(0.004, 0.004, 0.004), shape: .box(jawHalfX), friction: 1.0)
        let jawY = SteelBody(mass: 2.0, inertia: F3(0.004, 0.004, 0.004), shape: .box(jawHalfY), friction: 1.0)
        let zStart = boxHalf.z + 0.002
        let qId = Quat(ix: 0, iy: 0, iz: 0, r: 1)
        let gripper = SteelArticulation(
            bodies: [carrier, jawX, jawX, jawY, jawY],
            joints: [
                SteelJoint(type: .prismatic, parent: -1, child: 0,
                           parentAnchor: Transform(position: F3(0, 0, zStart), rotation: qId), axis: F3(0, 0, 1),
                           targetKe: 12000, targetKd: 350),
                SteelJoint(type: .prismatic, parent: 0, child: 1,
                           parentAnchor: Transform(position: F3(0, 0, 0), rotation: qId), axis: F3(1, 0, 0),
                           targetKe: 4000, targetKd: 120),
                SteelJoint(type: .prismatic, parent: 0, child: 2,
                           parentAnchor: Transform(position: F3(0, 0, 0), rotation: qId), axis: F3(-1, 0, 0),
                           targetKe: 4000, targetKd: 120),
                SteelJoint(type: .prismatic, parent: 0, child: 3,
                           parentAnchor: Transform(position: F3(0, 0, 0), rotation: qId), axis: F3(0, 1, 0),
                           targetKe: 4000, targetKd: 120),
                SteelJoint(type: .prismatic, parent: 0, child: 4,
                           parentAnchor: Transform(position: F3(0, 0, 0), rotation: qId), axis: F3(0, -1, 0),
                           targetKe: 4000, targetKd: 120),
            ])

        var model = SteelModel(articulations: [gripper, payload], worlds: 2, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        model.groundFriction = 0.8

        var opts = SteelOptions()
        opts.iterations = 8
        opts.velocityIterations = 2
        opts.frictionModel = .steelMetal
        opts.patchWrenchContacts = false
        opts.pinchBlocks = true
        let solver = try SteelMetalSolver(model: model, options: opts, capacity: SteelCapacity(maxRowsPerWorld: 384))
        XCTAssertNotNil(solver.pinchBlocks)

        var state = SteelState(model: model)
        // World 0 lifts with open jaws. Only world 1 grasps the payload.
        let qStride = model.coordCount / model.worldCount
        let dStride = model.dofCount / model.worldCount
        for w in 0..<model.worldCount {
            for j in 1...4 {
                state.q[w * qStride + j] = -0.07
                state.targetPos[w * dStride + j] = -0.07
            }
        }
        solver.upload(state)

        var maxBlockRows = 0
        for step in 0..<168 {
            if step < 60 {
                let s = Float(step + 1) / 60.0
                state.targetPos[0] = 0.0
                let jawTarget: Float = -0.07 + s * (0.07 - 0.038)
                for j in 1...4 { state.targetPos[dStride + j] = jawTarget }
            } else {
                let s = min(1.0, Float(step - 59) / 80.0)
                state.targetPos[0] = 0.25 * s
                for j in 1...4 { state.targetPos[dStride + j] = -0.038 }
            }
            state.targetPos[dStride] = state.targetPos[0]
            solver.uploadControls(state)
            try solver.run(steps: 1, dt: 1.0 / 240.0)
            maxBlockRows = max(maxBlockRows, solver.pinchBlocks?.maxDetectedBlockRows(world: 1) ?? 0)
        }

        solver.download(into: &state)
        let finalZ = state.q[qStride + 5 + 2]
        XCTAssertLessThan(state.q[5 + 2], 0.04, "Open jaws must leave the payload on the ground")
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        XCTAssertGreaterThan(maxBlockRows, 32,
                             "4-jaw pinch must cross the 32-row APG boundary (observed maxBlockRows=\(maxBlockRows))")
        XCTAssertGreaterThan(finalZ, 0.20, "4-jaw pinched box should lift cleanly (z=\(finalZ))")
    }
}

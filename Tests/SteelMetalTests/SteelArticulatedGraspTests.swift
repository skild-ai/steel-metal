// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

/// A moving arm, unlike the constant-inertia prismatic pinch fixture. Three
/// finite-effort rotary joints carry two sliding fingers and a free payload.
final class SteelArticulatedGraspTests: XCTestCase {
    private func targets(height: Float) -> [Float] {
        let x: Float = 0.4, z = 0.4 - height, l: Float = 0.3
        let elbow = acos((x * x + z * z - 2 * l * l) / (2 * l * l))
        let shoulder = atan2(z, x) - atan2(l * sin(elbow), l + l * cos(elbow))
        return [shoulder, elbow, -shoulder - elbow]
    }
    private func arm() -> SteelArticulation {
        let link = SteelBody(mass: 1, inertia: F3(0.000416667, 0.007708333, 0.007708333), com: F3(0.15, 0, 0))
        let palm = SteelBody(mass: 2, inertia: F3(repeating: 0.01))
        let finger = SteelBody(
            mass: 0.2, inertia: F3(0.000906667, 0.000693333, 0.000266667), shape: .box(F3(0.02, 0.06, 0.10)))
        return SteelArticulation(
            bodies: [link, link, palm, finger, finger],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(-0.4, 0, 0.4), rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 1, 0),
                    targetKe: 6000, targetKd: 150, effortLimit: 87),
                SteelJoint(
                    type: .revolute, parent: 0, child: 1,
                    parentAnchor: Transform(position: F3(0.3, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 1, 0),
                    targetKe: 6000, targetKd: 150, effortLimit: 87),
                SteelJoint(
                    type: .revolute, parent: 1, child: 2,
                    parentAnchor: Transform(position: F3(0.3, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 1, 0),
                    targetKe: 2000, targetKd: 60, effortLimit: 20),
                SteelJoint(
                    type: .prismatic, parent: 2, child: 3,
                    parentAnchor: Transform(position: F3(-0.09, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(1, 0, 0),
                    targetKe: 5000, targetKd: 50, effortLimit: 40),
                SteelJoint(
                    type: .prismatic, parent: 2, child: 4,
                    parentAnchor: Transform(position: F3(0.09, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(-1, 0, 0),
                    targetKe: 5000, targetKd: 50, effortLimit: 40),
            ])
    }
    func testArmPinchLiftHoldAndPlace() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["STEEL_ARTICULATED_GRASP_OUTPUT"] else {
            throw XCTSkip("opt-in articulated grasp qualification")
        }
        let rate = Int(env["STEEL_NATIVE_RATE"] ?? "240")!, hold = Int(env["STEEL_NATIVE_HOLD_SECONDS"] ?? "3")!
        precondition([120, 240].contains(rate) && (1...60).contains(hold))
        let holdEnd = Float(2 + hold), lowerEnd = holdEnd + 1
        let model = SteelModel(
            articulations: [arm(), SteelSystemTests.freeBox(half: F3(repeating: 0.05), mass: 1, at: F3(0, 0, 0.05))],
            worlds: 1)
        var options = SteelOptions()
        options.angularDamping = 0
        options.iterations = Int(env["STEEL_NATIVE_ITERS"] ?? "12")!
        options.velocityIterations = Int(env["STEEL_NATIVE_VELOCITY_ITERS"] ?? "1")!
        precondition((1...256).contains(options.iterations) && (1...256).contains(options.velocityIterations))

        let reader = SteelCPUSolver(model: model, options: options)
        var records: [[String: Any]] = []
        defer {
            try? JSONSerialization.data(withJSONObject: records, options: [.sortedKeys]).write(
                to: URL(fileURLWithPath: path))
        }
        do {
            let gpu = try SteelMetalSolver(
                model: model, options: options, capacity: SteelCapacity(maxRowsPerWorld: 128))

            var state = SteelState(model: model)
            for (d, value) in targets(height: 0.13).enumerated() {
                state.q[d] = value
                state.targetPos[d] = value
            }
            let initialPalm = reader.bodyPoseStream(state, sceneBodyOfSteelBody: [0, 1, 2, 3, 4, 5]).records[2]
            XCTAssertLessThan(length(initialPalm.position - F3(0, 0, 0.13)), 1e-6)
            gpu.upload(state)
            var lift: Float = 0, slip: Float = 0, tracking: Float = 0, penetration: Float = 0, effort: Float = 0
            var penetrationTime: Float = 0, normalCenterError: Float = 0, completedPenetration: Float = 0
            var holdOffset: F3?, trace: [[String: Any]] = []
            defer {
                records.append([
                    "rate": rate, "holdSeconds": hold,
                    "positionIterations": options.iterations, "velocityIterations": options.velocityIterations,
                    "maximumLift": lift, "maximumHoldSlip": slip, "maximumPalmTrackingError": tracking,
                    "maximumRowPenetration": penetration, "maximumEffortRatio": effort, "trace": trace,
                    "peakPenetrationTime": penetrationTime, "maximumCompletedPenetration": completedPenetration,
                    "maximumNormalCenterError": normalCenterError,
                ])
            }

            for step in 0..<((4 + hold) * rate) {
                let time = Float(step) / Float(rate)
                let height: Float =
                    0.13
                    + (time < 1
                        ? 0
                        : time < 2
                            ? 0.25 * (time - 1)
                            : time < holdEnd ? 0.25 : time < lowerEnd ? 0.25 * (lowerEnd - time) : 0)
                for (d, value) in targets(height: height).enumerated() { state.targetPos[d] = value }
                state.targetPos[3] = time < 0.2 ? 0 : time < lowerEnd + 0.2 ? 0.04 : 0
                state.targetPos[4] = state.targetPos[3]
                gpu.uploadControls(state)
                try gpu.run(steps: 1, dt: 1 / Float(rate))
                gpu.download(into: &state)
                reader.updateBodyMotion(state)
                for contact in reader.collide(state, dt: 1 / Float(rate)) {
                    let gap = dot(contact.normal, contact.pointB - contact.pointA)
                    completedPenetration = max(completedPenetration, -gap)
                }
                let poses = reader.bodyPoseStream(state, sceneBodyOfSteelBody: [0, 1, 2, 3, 4, 5]).records
                let palm = poses[2], box = poses[5], relative = palm.rotation.inverse.act(box.position - palm.position)
                lift = max(lift, box.position.z - 0.05)
                tracking = max(tracking, length(palm.position - F3(0, 0, height)))
                if time > 2.2 && time < holdEnd - 0.1 {
                    if holdOffset == nil { holdOffset = relative }
                    // Saturated opposing finger motors allow the fingers and
                    // payload to translate together along their normal. Slip
                    // measures motion along the contact surfaces instead.
                    let delta = relative - holdOffset!
                    slip = max(slip, length(SIMD2(delta.y, delta.z)))
                    normalCenterError = max(normalCenterError, abs(relative.x - (state.q[3] - state.q[4]) / 2))
                }
                let snap = gpu.debugSnapshot(), phi = gpu.bRowPhi.contents().assumingMemoryBound(to: Float.self)
                let cap = gpu.bRowRest.contents().assumingMemoryBound(to: Float.self)
                if env["STEEL_NATIVE_DIAGNOSTICS"] == "1", (24...27).contains(step) {
                    let flags = gpu.bRowSolveAux.contents().assumingMemoryBound(to: UInt32.self)
                    let start = gpu.bQdWork.contents().assumingMemoryBound(to: Float.self)
                    let mean = gpu.bVSnap.contents().assumingMemoryBound(to: Float.self)
                    for row in 0..<snap.rowCount where snap.rowTypes[row] == 0 {
                        var incoming: Float = 0, displacement: Float = 0, terminal: Float = 0
                        for d in 0..<snap.dofCount {
                            let j = snap.jacobian[row * snap.dofCount + d]
                            incoming += j * start[d]
                            displacement += j * mean[d]
                            terminal += j * snap.constraintVelocities[d]
                        }
                        print(
                            "GRASP_CONTACT step=\(step) row=\(row) phi=\(phi[row]) flags=\(flags[row]) rhs=\(snap.positionRHS[row]) rhsU=\(snap.velocityRHS[row]) incoming=\(incoming) mean=\(displacement) terminal=\(terminal)"
                        )
                    }
                }
                for row in 0..<snap.rowCount {
                    if snap.rowTypes[row] == 8 && cap[row] > 0 {
                        effort = max(effort, abs(snap.positionImpulses[row]) / cap[row])
                    }
                    if snap.rowTypes[row] == 0 && -phi[row] > penetration {
                        penetration = -phi[row]
                        penetrationTime = time
                    }
                }
                trace.append([
                    "time": time, "q": state.q, "qd": state.qd, "types": snap.rowTypes, "lambda": snap.positionImpulses,
                    "phi": (0..<snap.rowCount).map { phi[$0] }, "targets": Array(state.targetPos.prefix(5)),
                    "palm": [palm.position.x, palm.position.y, palm.position.z],
                    "box": [box.position.x, box.position.y, box.position.z],
                    "relative": [relative.x, relative.y, relative.z],
                ])
            }
            let final = reader.bodyPoseStream(state, sceneBodyOfSteelBody: [0, 1, 2, 3, 4, 5]).records[5]
            print(
                "ARM_GRASP rate=\(rate) lift=\(lift) slip=\(slip) tracking=\(tracking) penetration=\(penetration) completedPenetration=\(completedPenetration) effort=\(effort)"
            )
            XCTAssertGreaterThan(lift, 0.23)
            XCTAssertLessThan(slip, 0.002)
            XCTAssertLessThan(normalCenterError, 0.001)
            XCTAssertLessThan(tracking, 0.015)
            // Row gaps may describe an unconstrained midpoint predictor.
            // Qualify actual completed geometry identically for every schedule;
            // keep predictor overlap in the diagnostic record above.
            XCTAssertLessThan(completedPenetration, 0.001)
            XCTAssertLessThanOrEqual(effort, 1.00001)
            XCTAssertEqual(final.position.z, 0.05, accuracy: 0.001)
            XCTAssertLessThan(length(final.linearVelocity), 0.01)
        }
    }
}

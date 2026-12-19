// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Solver

final class SteelNativeGraspTests: XCTestCase {
    func testFiniteEffortPinchLiftPlace() throws {
        guard ProcessInfo.processInfo.environment["STEEL_NATIVE_CONTACT"] == "1" else {
            throw XCTSkip("Opt-in native GPU contact qualification")
        }
        let rate = Int(ProcessInfo.processInfo.environment["STEEL_NATIVE_RATE"] ?? "240")!
        let holdSeconds = Int(ProcessInfo.processInfo.environment["STEEL_NATIVE_HOLD_SECONDS"] ?? "1")!
        precondition((1...60).contains(holdSeconds))
        let holdEnd = Float(2 + holdSeconds), lowerEnd = holdEnd + 1
        do {
            let gripper = SteelArticulation(
                bodies: [
                    SteelBody(mass: 2, inertia: F3(repeating: 0.1)),
                    SteelBody(mass: 0.2, inertia: F3(repeating: 0.001), shape: .box(F3(0.02, 0.06, 0.10))),
                    SteelBody(mass: 0.2, inertia: F3(repeating: 0.001), shape: .box(F3(0.02, 0.06, 0.10))),
                ],
                joints: [
                    SteelJoint(
                        type: .prismatic, parent: -1, child: 0,
                        parentAnchor: Transform(position: F3(0, 0, 0.13), rotation: Quat(real: 1, imag: .zero)),
                        targetKe: 10000, targetKd: 200, effortLimit: 200),
                    SteelJoint(
                        type: .prismatic, parent: 0, child: 1,
                        parentAnchor: Transform(position: F3(-0.09, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                        axis: F3(1, 0, 0),
                        targetKe: 5000, targetKd: 50, effortLimit: 40),
                    SteelJoint(
                        type: .prismatic, parent: 0, child: 2,
                        parentAnchor: Transform(position: F3(0.09, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                        axis: F3(-1, 0, 0),
                        targetKe: 5000, targetKd: 50, effortLimit: 40),
                ])
            let box = SteelSystemTests.freeBox(half: F3(repeating: 0.05), mass: 1, at: F3(0, 0, 0.05))
            let model = SteelModel(articulations: [gripper, box], worlds: 1)
            var options = SteelOptions()
            options.contactRegularization = 0
            options.angularDamping = 0
            options.iterations = Int(ProcessInfo.processInfo.environment["STEEL_NATIVE_ITERS"] ?? "4")!
            options.velocityIterations = 1
            options.frictionModel = ProcessInfo.processInfo.environment["STEEL_NATIVE_POINTS"] == "1" ? .point : .patch
            let gpu = try SteelMetalSolver(
                model: model, options: options,
                capacity: SteelCapacity(maxRowsPerWorld: 128))

            var state = SteelState(model: model)
            gpu.upload(state)
            let reader = SteelCPUSolver(model: model, options: options)
            var lift: Float = 0, holdSlip: Float = 0, effortRatio: Float = 0, penetration: Float = 0
            var holdOffset: Float?
            var trace: [[String: Any]] = []
            for step in 0..<((4 + holdSeconds) * rate) {
                let time = Float(step) / Float(rate)
                state.targetPos[0] =
                    time < 1
                    ? 0
                    : time < 2
                        ? 0.25 * (time - 1) : time < holdEnd ? 0.25 : time < lowerEnd ? 0.25 * (lowerEnd - time) : 0
                state.targetPos[1] = time < 0.2 ? 0 : time < lowerEnd + 0.2 ? 0.04 : 0
                state.targetPos[2] = state.targetPos[1]
                gpu.uploadControls(state)
                try gpu.run(steps: 1, dt: 1 / Float(rate))
                gpu.download(into: &state)
                XCTAssertTrue(state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite))
                let poses = reader.bodyPoseStream(state, sceneBodyOfSteelBody: [0, 1, 2, 3]).records
                lift = max(lift, poses[3].position.z - 0.05)
                if time > 2.2 && time < holdEnd - 0.1 {
                    let offset = poses[3].position.z - poses[0].position.z
                    if holdOffset == nil { holdOffset = offset }
                    holdSlip = max(holdSlip, abs(offset - holdOffset!))
                }
                let snap = gpu.debugSnapshot()
                let cap = gpu.bRowRest.contents().assumingMemoryBound(to: Float.self)
                let phi = gpu.bRowPhi.contents().assumingMemoryBound(to: Float.self)
                for row in 0..<snap.rowCount {
                    if snap.rowTypes[row] == 8 && cap[row] > 0 {
                        effortRatio = max(effortRatio, abs(snap.positionImpulses[row]) / cap[row])
                    }
                    if snap.rowTypes[row] == 0 { penetration = max(penetration, -phi[row]) }
                }

                trace.append([
                    "time": time, "q": state.q, "qd": state.qd, "types": snap.rowTypes,
                    "lambda": snap.positionImpulses, "phi": (0..<snap.rowCount).map { phi[$0] },
                ])
                if ProcessInfo.processInfo.environment["STEEL_NATIVE_TRACE"] != nil {
                    let positionV = gpu.bVSnap.contents().assumingMemoryBound(to: Float.self)
                    trace[trace.count - 1]["positionVelocity"] = (0..<snap.dofCount).map { positionV[$0] }
                    trace[trace.count - 1]["positionRHS"] = snap.positionRHS
                    trace[trace.count - 1]["positionJV"] = (0..<snap.rowCount).map { row in
                        (0..<snap.dofCount).reduce(Float(0)) {
                            $0 + snap.jacobian[row * snap.dofCount + $1] * positionV[$1]
                        }
                    }
                }
                if step % rate == rate - 1 {
                    print(
                        "NATIVE_PINCH rate=\(rate) holdSeconds=\(holdSeconds) time=\(time) z=\(poses[3].position.z) lift=\(lift) slip=\(holdSlip) penetration=\(penetration) effort=\(effortRatio)"
                    )
                }
            }
            if let path = ProcessInfo.processInfo.environment["STEEL_NATIVE_TRACE"] {
                let data = try JSONSerialization.data(withJSONObject: trace, options: [.sortedKeys])
                try data.write(to: URL(fileURLWithPath: path))
            }
            let poses = reader.bodyPoseStream(state, sceneBodyOfSteelBody: [0, 1, 2, 3]).records
            XCTAssertGreaterThan(lift, 0.23)
            XCTAssertLessThan(holdSlip, 0.002)
            XCTAssertLessThan(penetration, 0.001)
            XCTAssertLessThanOrEqual(effortRatio, 1.00001)
            XCTAssertEqual(poses[3].position.z, 0.05, accuracy: 0.001)
            XCTAssertLessThan(simd_length(poses[3].linearVelocity), 0.01)
        }
    }
}

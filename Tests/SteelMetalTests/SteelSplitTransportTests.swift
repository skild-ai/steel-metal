// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import SteelCore
import XCTest
import simd

@testable import SteelMetal

final class SteelSplitTransportTests: XCTestCase {
    func testRadialPositionCorrectionPreservesKineticMetric() throws {
        let art = SteelArticulation(
            bodies: [
                SteelBody(mass: 1, inertia: F3(repeating: 0.1)),
                SteelBody(mass: 1, inertia: F3(repeating: 0.01)),
            ],
            joints: [
                SteelJoint(type: .revolute, parent: -1, child: 0, axis: F3(0, 0, 1)),
                SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(1, 0, 0)),
            ])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var options = SteelOptions()
        options.angularDamping = 0
        options.velocityIterations = 1
        for shift: Float in [-0.1, 0.1] {
            let gpu = try SteelMetalSolver(model: model, options: options)
            var state = SteelState(model: model)
            state.q[1] = 1
            state.qd = [4, 0]
            gpu.upload(state)
            func write(_ values: [Float], _ buffer: MTLBuffer) {
                values.withUnsafeBytes {
                    buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
                }
            }
            write([4, 0], gpu.bVOut)
            write([4, 0], gpu.bVHat)
            write([0, shift / 0.01], gpu.bVSnap)
            let flow = try XCTUnwrap(gpu.linkedFlow)
            let queue = try XCTUnwrap(gpu.device.makeCommandQueue())
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
            flow.encode(gpu, encoder, gpu.params(dt: 0.01, velocityPass: false))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            let mean = gpu.bVSnap.contents().assumingMemoryBound(to: Float.self)
            let final = flow.acceleration.contents().assumingMemoryBound(to: Float.self)
            let radius: Float = 1 + 0.01 * mean[1]
            let inertia: Float = 0.11 + radius * radius
            let energy: Float = 0.5 * (inertia * final[0] * final[0] + final[1] * final[1])
            let expected: Float = 4 * sqrt(1.11 / (0.11 + (1 + shift) * (1 + shift)))
            print(
                "SPLIT_TRANSPORT", shift, "radius", radius, "omega", final[0], "radial", final[1],
                "energy", energy)
            XCTAssertEqual(radius, 1 + shift, accuracy: 1e-6)
            XCTAssertEqual(mean[0], 0, accuracy: 1e-6)
            XCTAssertEqual(final[0], expected, accuracy: 0.001)
            XCTAssertEqual(final[1], 0, accuracy: 1e-5)
            XCTAssertEqual(energy, 8.88, accuracy: 0.002)
        }
    }
    func testBranchedAngularCorrectionPreservesKineticMetric() throws {
        for payload: Float in [1, 50] {
            var art = SteelChainTests.freeBaseBiped()
            art.joints[0].type = .ball
            for j in art.joints.indices {
                art.joints[j].targetKe = 0
                art.joints[j].targetKd = 0
                art.joints[j].limitLower = -.infinity
                art.joints[j].limitUpper = .infinity
                art.joints[j].velocityLimit = .infinity
                art.joints[j].armature = 0
            }
            for b in art.bodies.indices { art.bodies[b].shape = .none }
            art.bodies[3].mass *= payload
            art.bodies[3].inertia *= payload
            var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
            model.groundEnabled = false
            var options = SteelOptions()
            options.angularDamping = 0
            let gpu = try SteelMetalSolver(model: model, options: options)
            var state = SteelState(model: model)
            for q in 4..<state.q.count { state.q[q] = Float(q % 3 - 1) * 0.2 }
            let real = (0..<model.dofCount).map { Float(($0 * 3) % 7 - 3) * 0.4 }
            let path = (0..<model.dofCount).map { Float(($0 * 5) % 11 - 5) * 0.7 }
            state.qd = real
            let reader = SteelCPUSolver(model: model, options: options)
            let audit = SteelIntegrationAuditTests()
            let before = audit.measure(reader, state).kinetic
            XCTAssertGreaterThan(before, 0)
            gpu.upload(state)
            func write(_ values: [Float], _ buffer: MTLBuffer) {
                values.withUnsafeBytes {
                    buffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
                }
            }
            write(real, gpu.bVOut)
            write(real, gpu.bVHat)
            write(path, gpu.bVSnap)
            let flow = try XCTUnwrap(gpu.linkedFlow)
            let queue = try XCTUnwrap(gpu.device.makeCommandQueue())
            let command = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
            flow.encode(gpu, encoder, gpu.params(dt: 0.02, velocityPass: false))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            state.q = Array(
                UnsafeBufferPointer(
                    start: flow.coordinates.contents().assumingMemoryBound(to: Float.self),
                    count: state.q.count))
            state.qd = Array(
                UnsafeBufferPointer(
                    start: flow.acceleration.contents().assumingMemoryBound(to: Float.self),
                    count: state.qd.count))
            let after = audit.measure(reader, state).kinetic
            print("BRANCHED_TRANSPORT", payload, before, after)
            XCTAssertLessThan(abs(after / before - 1), 0.0002)
        }
    }

    func testContactCurvatureAgainstIndependentDoubleTrajectory() throws {
        let reference = SteelBallChainDoubleReference(links: 4, trajectoryLoading: 0)
        var initial = reference.initial()
        for j in 0..<4 {
            initial.q[j] = simd_quatd(
                angle: Double(j % 3 - 1) * 0.2,
                axis: normalize(SIMD3<Double>(0.3, 0.2, 0.5)))
            initial.v[j] += SIMD3<Double>(0.3, -0.7, 1.2)
        }
        var model = SteelModel(
            articulations: [SteelSpinEdgeTests.ballChain(links: 4)],
            worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.q = initial.q.flatMap { q in (0..<4).map { Float(q.vector[$0]) } }
        state.qd = initial.v.flatMap { [Float($0.x), Float($0.y), Float($0.z)] }
        let gpu = try SteelMetalSolver(
            model: model,
            capacity: SteelCapacity(maxRowsPerWorld: 8))
        let flow = try XCTUnwrap(gpu.linkedFlow)
        for rate in [120, 240, 480] {
            let dt = 1 / Float(rate)
            var expected = initial
            for _ in 0..<128 { reference.step(&expected, Double(dt) / 128) }
            gpu.upload(state)
            // Supply one contact touching this tree so its position prediction is
            // active. No production response or trajectory is used as the oracle.
            gpu.bRowCount.contents().assumingMemoryBound(to: Int32.self)[0] = 1
            let meta = gpu.bRowBlockMeta.contents().assumingMemoryBound(to: Int32.self)
            meta[0] = 0
            meta[1] = Int32(model.dofCount)
            let command = try XCTUnwrap(gpu.queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
            flow.predict(gpu, encoder, gpu.params(dt: dt, velocityPass: false))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertNil(command.error)
            let curvature = flow.stageVelocity.contents().assumingMemoryBound(to: Float.self)
            var error = 0.0
            for j in 0..<4 {
                let mean =
                    initial.v[j]
                    + SIMD3<Double>(
                        Double(curvature[3 * j]),
                        Double(curvature[3 * j + 1]), Double(curvature[3 * j + 2]))
                let rotation =
                    simd_quatd(angle: length(mean) * Double(dt), axis: normalize(mean)) * initial.q[j]
                let delta = (rotation * expected.q[j].inverse).normalized
                error = max(error, 2 * atan2(length(delta.imag), abs(delta.real)))
            }
            print("CURVATURE_REFERENCE", rate, error)
            // Bound each joint's prediction to one milliradian at 120 Hz and
            // require fourth-order local convergence. Actual integration and
            // completed contact geometry have independent maintained gates.
            let budget = 0.001 * pow(120.0 / Double(rate), 4)
            XCTAssertLessThan(
                error, budget, "Contact prediction must converge at its derived local order")
        }
    }

}

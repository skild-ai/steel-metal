// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import XCTest
import simd
import Scene
@testable import Solver

final class SteelWrenchHistoryTests: XCTestCase {
    func testRepresentationChangePreservesFeasibleWorldWrenchOnCPU() throws {
        try checkHistory(backends: ["cpu"])
    }
    func testRepresentationChangePreservesFeasibleWorldWrenchOnMetal() throws {
        try checkHistory(backends: ["serial"])
    }
    private func checkHistory(backends: [String]) throws {
        for support in ["rectangle", "line", "point"] {
            for friction in [false, true] {
                var model = SteelModel(
                    articulations: [
                        SteelSystemTests.freeBox(
                            half: F3(0.3, 0.3, 0.1), mass: 1, at: F3(0, 0, 1))
                    ], worlds: 1, gravity: .zero)
                model.groundEnabled = false
                model.contactBodyOfShape = [0, -1]
                // Isolate impulse transport from free-body gyroscopic precession.
                model.bodyInertia[0] = F3(repeating: 0.1)
                let width: Float = support == "point" ? 0 : 0.2
                let height: Float = support == "rectangle" ? 0.05 : 0
                let force = friction ? F3(0.3, 0.1, 1) : F3(0, 0, 1)
                let moment = F3(
                    height > 0 ? 0.004 : 0, width > 0 ? 0.006 : 0,
                    friction && width > 0 ? 0.002 : 0)
                let center = SIMD2<Float>(-moment.y, moment.x)
                let variance: Float = width * width + height * height - length_squared(center)
                let spin = variance > 0 ? (moment.z - center.x * force.y + center.y * force.x) / variance : 0
                let expectedAngular = (cross(F3(0, 0, -0.1), force) + moment) / model.bodyInertia[0]
                var contacts = RigidContactStream(capacity: 4)
                for (feature, p) in [
                    F3(-width, -height, -0.1), F3(width, -height, -0.1),
                    F3(width, height, -0.1), F3(-width, height, -0.1),
                ].enumerated() {
                    contacts.append(
                        RigidContactRecord(
                            shapeA: 0, shapeB: 1, worldIndex: 0, feature: Int32(feature),
                            pointA: p, thicknessA: 0, pointB: p + F3(0, 0, 1), thicknessB: 0,
                            normal: F3(0, 0, -1), friction: 1),
                        material: RigidContactMaterial(restitution: 0, staticFriction: 1))
                }
                // Bilinear pressure on a rectangle, with linear circular friction,
                // independently realizes the requested force, center and spin.
                func pointForce(_ point: SIMD2<Float>) -> F3 {
                    let x: Float = width > 0 ? point.x * center.x / (width * width) : 0
                    let y: Float = height > 0 ? point.y * center.y / (height * height) : 0
                    let weight = (1 + x) * (1 + y) / 4
                    let tangent = SIMD2(force.x, force.y) + spin * SIMD2(-(point.y - center.y), point.x - center.x)
                    return weight * F3(tangent.x, tangent.y, force.z)
                }
                for fromPatch in [false, true] {
                    for backend in backends {
                        var options = SteelOptions()
                        // steel-metal's warm-started history and point friction rows (not Newton's
                        // defaults): the history this test writes and its row layout.
                        options.contactWarmStart = true
                        options.frictionModel = .steelMetal
                        options.iterations = 0
                        options.velocityIterations = 0
                        options.contactRegularization = 0
                        options.angularDamping = 0
                        options.patchWrenchContacts = fromPatch
                        options.frictionEnabled = friction
                        var state = SteelState(model: model)
                        let cpu = SteelCPUSolver(model: model, options: options)
                        let gpu = backend == "cpu" ? nil : try SteelMetalSolver(model: model, options: options)
                        if let gpu {
                            gpu.upload(state)
                            try gpu.run(steps: 1, dt: 0.004, contacts: contacts)
                        } else {
                            try cpu.step(&state, contacts: contacts, dt: 0.004)
                        }
                        let rowCount = fromPatch ? (friction ? 6 : 4) : (friction ? 12 : 4)
                        let stride = gpu?.rowStride ?? cpu.rowStride
                        // Sparse Jacobians are device-private. Read the emitted GPU rows
                        // explicitly so a nil contents pointer cannot select the idle CPU.
                        let snapshot: MTLBuffer?
                        if let gpu {
                            let bytes = rowCount * stride * MemoryLayout<Float>.stride
                            let copy = try XCTUnwrap(gpu.device.makeBuffer(length: bytes, options: .storageModeShared))
                            let command = try XCTUnwrap(gpu.queue.makeCommandBuffer())
                            gpu.syncSparseMappings(to: command)
                            let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
                            blit.copy(from: gpu.bRowJ, sourceOffset: 0, to: copy, destinationOffset: 0, size: bytes)
                            blit.endEncoding()
                            command.commit()
                            command.waitUntilCompleted()
                            XCTAssertEqual(command.status, .completed)
                            snapshot = copy
                        } else {
                            snapshot = nil
                        }
                        defer { withExtendedLifetime(snapshot) {} }
                        let jacobian = snapshot?.contents().assumingMemoryBound(to: Float.self) ?? cpu.rows[0].J
                        let metadata = gpu?.bRowBlockMeta.contents().assumingMemoryBound(to: Int32.self)
                        let warm = gpu?.bWarmStore.contents().assumingMemoryBound(to: Float.self)
                        for row in 0..<rowCount {
                            let j = jacobian + row * stride
                            let value: Float
                            if fromPatch {
                                value =
                                    row < (friction ? 3 : 1)
                                    ? dot(F3(j[0], j[1], j[2]), force) : dot(F3(j[3], j[4], j[5]), moment)
                            } else {
                                let normal = jacobian + (friction ? row / 3 * 3 : row) * stride
                                let f = pointForce(SIMD2(-normal[4], normal[3]))
                                value = dot(F3(j[0], j[1], j[2]), f)
                            }
                            let identity = metadata.map { Int($0[row * 8 + 4]) } ?? cpu.rowIdentity[0][row]
                            if let warm { warm[identity] = value } else { cpu.warmLambda[identity] = value }
                        }
                        if let gpu {
                            gpu.options.patchWrenchContacts = !fromPatch
                            try gpu.run(steps: 1, dt: 0.004, contacts: contacts)
                            gpu.download(into: &state)
                        } else {
                            cpu.options.patchWrenchContacts = !fromPatch
                            try cpu.step(&state, contacts: contacts, dt: 0.004)
                        }
                        for axis in 0..<3 {
                            let context = "\(backend) fromPatch=\(fromPatch) support=\(support) friction=\(friction)"
                            XCTAssertEqual(state.qd[axis], force[axis], accuracy: 2e-5, context)
                            XCTAssertEqual(state.qd[axis + 3], expectedAngular[axis], accuracy: 2e-5, context)
                        }
                    }
                }
            }
        }
    }
}

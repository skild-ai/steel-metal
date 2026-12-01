// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

final class SteelNativeManifoldTests: XCTestCase {
    func testGroundWitnessReductionPreservesEveryLinearizedNormalConstraint() throws {
        // Any plane-normal point velocity is affine in planar position.
        // Compare the minimum gap + h*v_n against all eight original corners,
        // for varied angular motion, orientation and units. This is independent
        // of the contact solver and does not merely count retained vertices.
        let worlds = 65, dt: Float = 1 / 240
        for scale: Float in [0.001, 1, 100] {
            let half = F3(0.1, 0.07, 0.03) * scale
            let box = SteelSystemTests.freeBox(half: half, mass: 1, at: .zero)
            let model = SteelModel(articulations: [box], worlds: worlds, gravity: .zero)
            var options = SteelOptions()
            options.contactMargin = scale
            options.iterations = 0
            options.velocityIterations = 0
            options.angularDamping = 0
            options.frictionEnabled = false
            var state = SteelState(model: model)
            for w in 0..<worlds {
                let axis = normalize(F3(1 + Float(w % 3), Float(w % 5), Float(w % 7)))
                let q = Quat(angle: Float(w) * 0.117, axis: axis)
                for k in 0..<4 { state.q[w * 7 + 3 + k] = q.vector[k] }
            }
            let cpu = SteelCPUSolver(model: model, options: options)
            cpu.prepareStep(state, dt: dt)
            let contacts = cpu.collide(state, dt: dt)
            for w in 0..<worlds {
                let retained = contacts.filter { $0.world == w }.map(\.pointA)
                XCTAssertFalse(retained.isEmpty)
                if w == 0 { XCTAssertEqual(retained.count, 4) }
                var corners = [F3]()
                for x: Float in [-1, 1] {
                    for y: Float in [-1, 1] {
                        for z: Float in [-1, 1] {
                            corners.append(cpu.bodyQ[w].point(F3(x, y, z) * half))
                        }
                    }
                }
                for k in 0..<64 {
                    // The z coefficient stays one; arbitrary x/y coefficients
                    // include arbitrary angular point velocities over a step.
                    let direction = F3(sin(Float(k) * 1.37) * 20, cos(Float(k) * 0.91) * 20, 1)
                    let expected = corners.map { dot(direction, $0) }.min()!
                    let actual = retained.map { dot(direction, $0) }.min()!
                    XCTAssertEqual(actual, expected, accuracy: scale * 2e-6, "world \(w), motion \(k)")
                }
            }
            let gpu = try SteelMetalSolver(model: model, options: options)
            gpu.upload(state)
            try gpu.run(steps: 1, dt: dt)
            let staged = gpu.bStaged.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            for w in 0..<worlds {
                let expected = Set(contacts.filter { $0.world == w }.map(\.identity))
                let actual = Set((0..<8).filter { staged[(w * 8 + $0) * 4 + 2].w != 0 }.map { w * 8 + $0 })
                XCTAssertEqual(actual, expected, "world \(w)")
            }
        }
    }

    func testBoxWitnessSlotsSurviveExchangeOfReferenceFaces() throws {
        let half = F3(repeating: 0.2)
        let a = SteelSystemTests.freeBox(half: half, mass: 1, at: .zero)
        let b = SteelSystemTests.freeBox(half: half, mass: 1, at: F3(0.04, 0.03, 0.399))
        var model = SteelModel(articulations: [a, b], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var options = SteelOptions()
        options.iterations = 0
        let cpu = SteelCPUSolver(model: model, options: options)
        let gpu = try SteelMetalSolver(model: model, options: options)
        let pair = try XCTUnwrap(cpu.pairBodyA.indices.first { cpu.pairBodyA[$0] == 0 && cpu.pairBodyB[$0] == 1 })
        var state = SteelState(model: model)
        gpu.upload(state)
        let staged = gpu.bStaged.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        var previous: [Int: F3] = [:]
        for angle: Float in [-0.001, 0.001, -0.001] {
            let q = Quat(angle: angle, axis: F3(0, 1, 0))
            state.q.replaceSubrange(10..<14, with: [q.imag.x, q.imag.y, q.imag.z, q.real])
            // Move the box without clearing its contact history.
            _ = state.q.withUnsafeBytes { memcpy(gpu.bQ.contents(), $0.baseAddress!, $0.count) }
            gpu.invalidateMassMatrix()
            cpu.prepareStep(state, dt: 1 / 120)
            let contacts = cpu.collide(state)
            try gpu.run(steps: 1, dt: 1 / 120)
            XCTAssertEqual(contacts.count, 4)
            let normal = angle < 0 ? F3(0, 0, 1) : q.act(F3(0, 0, 1))
            var current: [Int: F3] = [:]
            for contact in contacts {
                XCTAssertLessThan(length(contact.normal - normal), 1e-6)
                let entry = 4 * contact.identity
                XCTAssertEqual(staged[entry + 2].w, 1)
                let p = staged[entry]
                XCTAssertLessThan(length(contact.pointA - F3(p.x, p.y, p.z)), 2e-6)
                current[contact.identity - 8 * pair] = contact.pointA
            }
            if !previous.isEmpty {
                XCTAssertEqual(Set(current.keys), Set(previous.keys))
                for (slot, point) in current {
                    XCTAssertLessThan(length(point - (try XCTUnwrap(previous[slot]))), 0.001)
                }
            }
            previous = current
        }
    }

    func testClippingFeaturesSurviveReorderingAndReset() throws {
        let a = SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 10, at: F3(0, 0, 1))
        var b = SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 1.2))
        b.joints[0].parentAnchor.rotation = Quat(angle: 0.3, axis: F3(0, 0, 1))
        var model = SteelModel(articulations: [a, b], worlds: 1)
        model.gravity = .zero
        var options = SteelOptions()
        options.angularDamping = 0
        options.patchWrenchContacts = false
        let cpu = SteelCPUSolver(model: model, options: options)
        let gpu = try SteelMetalSolver(
            model: model, options: options,
            capacity: SteelCapacity(maxRowsPerWorld: 128))
        let pair = try XCTUnwrap(cpu.pairBodyA.indices.first { cpu.pairBodyA[$0] == 0 && cpu.pairBodyB[$0] == 1 })
        let staged = gpu.bStaged.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        var state = SteelState(model: model)
        gpu.upload(state)
        var previous: [UInt32: Int] = [:], counts = Set<Int>()
        for offset: Float in [0, 0.03, 0.08, -0.04, 0.4, 0, -0.03] {
            state.q[7] = offset
            // Deliberately edit pose while retaining history to exercise
            // live feature churn. Production upload resets history.
            _ = state.q.withUnsafeBytes { memcpy(gpu.bQ.contents(), $0.baseAddress!, $0.count) }
            memset(gpu.bQd.contents(), 0, gpu.bQd.length)
            gpu.invalidateMassMatrix()
            cpu.prepareStep(state, dt: 1 / 120)
            let contacts = cpu.collide(state).filter { $0.bodyA == 0 && $0.bodyB == 1 }
            try gpu.run(steps: 1, dt: 1 / 120)
            var current: [UInt32: Int] = [:]
            for slot in 0..<8 where staged[(pair * 8 + slot) * 4 + 2].w != 0 {
                let point = staged[(pair * 8 + slot) * 4], feature = UInt32(point.w)
                XCTAssertNil(current[feature], "Distinct retained vertices need distinct feature identities")
                current[feature] = slot
                if let old = previous[feature] { XCTAssertEqual(slot, old) }
                let contact = try XCTUnwrap(contacts.first { $0.identity == pair * 8 + slot })
                XCTAssertLessThan(simd_length(contact.pointA - F3(point.x, point.y, point.z)), 2e-6)
            }
            XCTAssertEqual(contacts.count, current.count)
            counts.insert(current.count)
            previous = current
        }
        XCTAssertTrue(counts.contains(0))
        XCTAssertTrue(counts.contains(8))
        XCTAssertGreaterThan(counts.count, 2, "Exercise changing clipping topology")
        gpu.resetHistory()
        cpu.resetHistory()
        for slot in 0..<8 { XCTAssertEqual(staged[(pair * 8 + slot) * 4 + 2].w, 0) }
    }

    func testBoxClippingRetainsTheWholeSupportBoundary() throws {
        for gap: Float in [-0.0005, 0, 0.0005, 0.006, 0.012] {
            try checkSupportBoundary(gap: gap)
        }
    }

    private func checkSupportBoundary(gap: Float) throws {
        for octagon in [false, true] {
            let half: Float = 0.1
            let center = octagon ? F3(0, 0, 1.2 + gap) : F3(0.5, 0.5, 1.2 + gap)
            let a = SteelSystemTests.freeBox(
                half: F3(octagon ? half : 1, octagon ? half : 1, half), mass: 10, at: F3(0, 0, 1))
            var b = SteelSystemTests.freeBox(half: F3(repeating: half), mass: 1, at: center)
            b.joints[0].parentAnchor.rotation = Quat(angle: octagon ? .pi / 4 : 0, axis: F3(0, 0, 1))
            let corner = half * (sqrt(Float(2)) - 1)
            let expected: [SIMD2<Float>] =
                octagon
                ? [
                    [half, corner], [corner, half], [-corner, half], [-half, corner],
                    [-half, -corner], [-corner, -half], [corner, -half], [half, -corner],
                ] : [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]
            for reversed in [false, true] {
                var model = SteelModel(articulations: reversed ? [b, a] : [a, b], worlds: 1)
                model.gravity = .zero
                var options = SteelOptions()
                options.angularDamping = 0
                options.patchWrenchContacts = false
                var initial = SteelState(model: model)
                // The same geometric support must survive a speculative
                // gap that the incoming box can close during this step.
                initial.qd[(reversed ? 0 : 1) * 6 + 2] = -2
                let cpu = SteelCPUSolver(model: model, options: options)
                cpu.prepareStep(initial, dt: 1 / 120)
                let contacts = cpu.collide(initial).filter { $0.bodyA == 0 && $0.bodyB == 1 }
                func check(_ points: [F3], _ label: String) {
                    XCTAssertEqual(points.count, expected.count, "\(label) gap=\(gap)")
                    for target in expected {
                        XCTAssertLessThan(
                            points.map { simd_length(SIMD2($0.x, $0.y) - target) }.min() ?? .infinity, 2e-6, label)
                    }
                }
                check(contacts.map { ($0.pointA + $0.pointB) * 0.5 }, "CPU octagon=\(octagon) reversed=\(reversed)")
                let gpu = try SteelMetalSolver(
                    model: model, options: options,
                    capacity: SteelCapacity(maxRowsPerWorld: 128))
                gpu.upload(initial)
                try gpu.run(steps: 1, dt: 1 / 120)
                let aa = try XCTUnwrap(gpu.bModel["pairBodyA"]).contents().assumingMemoryBound(to: Int32.self)
                let bb = try XCTUnwrap(gpu.bModel["pairBodyB"]).contents().assumingMemoryBound(to: Int32.self)
                let pair = try XCTUnwrap((0..<cpu.pairBodyA.count).first { aa[$0] == 0 && bb[$0] == 1 })
                let staged = gpu.bStaged.contents().assumingMemoryBound(to: SIMD4<Float>.self)
                var points: [F3] = []
                for slot in 0..<8 where staged[(pair * 8 + slot) * 4 + 2].w != 0 {
                    let p = (staged[(pair * 8 + slot) * 4] + staged[(pair * 8 + slot) * 4 + 1]) * 0.5
                    points.append(F3(p.x, p.y, p.z))
                }
                check(points, "octagon=\(octagon) reversed=\(reversed)")
            }
        }
    }
}

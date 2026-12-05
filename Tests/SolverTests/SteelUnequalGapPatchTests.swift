// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Scene
@testable import Solver

final class SteelUnequalGapPatchTests: XCTestCase {
    func testUnequalGapPatchPreservesEachWitnessTarget() throws {
        let art = SteelSystemTests.freeBox(half: F3(repeating: 0.2), mass: 1, at: F3(0, 0, 0.2))
        var model = SteelModel(articulations: [art, art], worlds: 3, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        var options = SteelOptions()
        // steel-metal's patch wrench, friction law (not Newton's defaults)
        options.patchWrenchContacts = true
        options.frictionModel = .steelMetal
        options.iterations = 32
        options.velocityIterations = 1
        options.contactRegularization = 0
        options.angularDamping = 0
        let cpu = SteelCPUSolver(model: model, options: options, contactStorage: .externalOnly)
        let gpu = try SteelMetalSolver(model: model, options: options, contactStorage: .externalOnly)
        // Transition between equal-gap patches and tilted/speculative faces
        // while retaining the same pair/features and solver histories.
        for tilt: Float in [0, 0.01, 0, -0.02] {
            var initial = SteelState(model: model)
            let rotation = Quat(angle: tilt, axis: F3(0, 1, 0))
            var contacts = RigidContactStream(capacity: 12)
            for world in 0..<3 {
                let base = world * 14
                initial.q[base + 3] = rotation.imag.x
                initial.q[base + 4] = rotation.imag.y
                initial.q[base + 5] = rotation.imag.z
                initial.q[base + 6] = rotation.real
                initial.qd[world * 12 + 2] = -0.1
                for k in 0..<4 {
                    let local = F3(k & 1 == 0 ? -0.1 : 0.1, k & 2 == 0 ? -0.1 : 0.1, -0.2)
                    let p = F3(0, 0, 0.2) + rotation.act(local)
                    contacts.append(
                        RigidContactRecord(
                            shapeA: 0, shapeB: 1,
                            worldIndex: Int32(world), feature: Int32(k), pointA: local, thicknessA: 0,
                            pointB: F3(p.x, p.y, 0), thicknessB: 0, normal: F3(0, 0, -1), friction: 0.5),
                        material: RigidContactMaterial(restitution: 0, staticFriction: 0.5))
                }
            }
            var reference = initial
            try cpu.step(&reference, contacts: contacts, dt: 0.01)
            let expectedRows = tilt == 0 ? 6 : 12
            XCTAssertEqual(cpu.debugSnapshot(state: reference).rowCount, expectedRows)
            gpu.upload(initial)
            try gpu.run(steps: 1, dt: 0.01, contacts: contacts)
            var actual = initial
            gpu.download(into: &actual)
            for world in 0..<3 {
                let snapshot = gpu.debugSnapshot(world: world)
                XCTAssertEqual(snapshot.rowCount, expectedRows)
                if tilt != 0 {
                    XCTAssertEqual(snapshot.rowTypes.filter { $0 == 0 }.count, 4)
                }
            }
            for i in actual.qd.indices {
                XCTAssertEqual(actual.qd[i], reference.qd[i], accuracy: 2e-4)
            }
        }
    }
}

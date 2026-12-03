// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Solver

final class SteelWideArticulationTests: XCTestCase {
    func test64DOFResponseContactsClosureAndWarmHistoryAcrossWorlds() throws {
        var bodies = [SteelBody(mass: 2, inertia: F3(repeating: 0.3))]
        var joints = [
            SteelJoint(
                type: .free, parent: -1, child: 0,
                parentAnchor: Transform(
                    position: F3(0, 0, 0.5),
                    rotation: Quat(real: 1, imag: .zero)))
        ]
        // A well-conditioned branch fixture exercises coordinates on both
        // sides of lane 32, including the final coordinate at index 63.
        for i in 1...20 {
            bodies.append(SteelBody(mass: 0.2, inertia: F3(repeating: 0.02)))
            joints.append(
                SteelJoint(
                    type: i == 20 ? .revolute : .ball,
                    parent: 0, child: Int32(i),
                    parentAnchor: Transform(
                        position: F3(Float(i) * 0.3, 0, -0.4),
                        rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 1, 0), armature: 0.05))
        }
        let wide = SteelArticulation(bodies: bodies, joints: joints)
        let box = SteelSystemTests.freeBox(
            half: F3(repeating: 0.1), mass: 0.2,
            at: F3(7, 0, 0.1))
        for worlds in [1, 3] {
            var model = SteelModel(
                articulations: [wide, box], worlds: worlds,
                closures: [
                    SteelLoopClosure(
                        bodyA: 20, bodyB: 21,
                        rA: F3(1, 0, 0), rB: .zero, lockRotation: true)
                ])
            model.groundEnabled = false
            model.contactBodyOfShape = (0..<22).map(Int32.init) + [-1]
            XCTAssertEqual(model.articulationDofCount[0], 64)
            var contacts = RigidContactStream(capacity: worlds * 8)
            for w in 0..<worlds {
                for body in [18, 21] {
                    let x: Float = body == 21 ? 7 : Float(body) * 0.3
                    for (feature, corner) in [
                        F3(-0.03, -0.03, 0), F3(0.03, -0.03, 0),
                        F3(0.03, 0.03, 0), F3(-0.03, 0.03, 0),
                    ].enumerated() {
                        contacts.append(
                            RigidContactRecord(
                                shapeA: Int32(body), shapeB: 22,
                                worldIndex: Int32(w), feature: Int32(feature),
                                pointA: corner + F3(0, 0, -0.1), thicknessA: 0,
                                pointB: corner + F3(x, 0, 0), thicknessB: 0,
                                normal: F3(0, 0, -1), friction: 0.6),
                            material: RigidContactMaterial(restitution: 0))
                    }
                }
            }
            let capacity = SteelCapacity(maxRowsPerWorld: 64, maxContactPairsPerWorld: 4)
            var options = SteelOptions()
            options.iterations = 4
            options.velocityIterations = 1
            options.angularDamping = 0
            let cpu = SteelCPUSolver(model: model, options: options, capacity: capacity)
            var initial = SteelState(model: model)
            for w in 0..<worlds {
                initial.qd[w * 70 + 56] = Float(w + 1) * 0.2
                initial.appliedTau[w * 70 + 63] = Float(w + 1) * 0.3
            }
            let gpu = try SteelMetalSolver(
                model: model, options: options,
                capacity: capacity)
            XCTAssertEqual(gpu.rowBlockDofs, 64)
            XCTAssertTrue(gpu.assemblesMassInThreadgroup)
            XCTAssertEqual(gpu.groupedMassFactorCount, worlds)
            gpu.upload(initial)
            cpu.resetHistory()
            var expected = initial, actual = initial
            for step in 0..<8 {
                try cpu.step(&expected, contacts: contacts, dt: 0.0005)
                try gpu.run(steps: 1, dt: 0.0005, contacts: contacts)
                gpu.download(into: &actual)
                for d in actual.qd.indices {
                    XCTAssertEqual(
                        actual.qd[d], expected.qd[d], accuracy: 0.0005,
                        "worlds \(worlds) step \(step) dof \(d)")
                }
            }
        }
    }
}

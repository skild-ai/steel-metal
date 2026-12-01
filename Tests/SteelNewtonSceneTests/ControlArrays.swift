// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import SteelControl

// Copied from SteelControlTests (ControllerTests.swift) for the baked-target tests that moved here.
/// A batch of control arrays for driving a controller without a simulator.
final class Arrays {
    let layout: ControlLayout
    var q: [Float], qd: [Float]
    var position: [Float], velocity: [Float], force: [Float]

    init(worlds: Int, coordinates: Int, dofs: Int, fill: Float = -7) {
        layout = ControlLayout(worlds: worlds, coordinatesPerWorld: coordinates, dofsPerWorld: dofs)
        q = Array(repeating: 0, count: worlds * coordinates)
        qd = Array(repeating: 0, count: worlds * dofs)
        position = Array(repeating: fill, count: worlds * dofs)
        velocity = Array(repeating: fill, count: worlds * dofs)
        force = Array(repeating: fill, count: worlds * dofs)
    }

    func run(_ controller: Controller, at time: Double, period: Double = 0.01, step: Int = 0) {
        q.withUnsafeBufferPointer { q in
            qd.withUnsafeBufferPointer { qd in
                position.withUnsafeMutableBufferPointer { p in
                    velocity.withUnsafeMutableBufferPointer { v in
                        force.withUnsafeMutableBufferPointer { f in
                            controller.control(
                                ControlTime(time: time, step: step, period: period),
                                state: ControlState(layout: layout, jointQ: q, jointQd: qd),
                                commands: ControlCommands(
                                    layout: layout, targetPosition: p,
                                    targetVelocity: v, jointForce: f))
                        }
                    }
                }
            }
        }
    }
}

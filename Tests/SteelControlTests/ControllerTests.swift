import Foundation
import SteelCore
import SteelMetal
import XCTest
import SteelControl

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

final class SetPointControllerTests: XCTestCase {
    func testWritesOnlyItsDofsInEveryWorld() throws {
        let arrays = Arrays(worlds: 3, coordinates: 4, dofs: 4)
        let controller = try SetPointController(dofs: [1, 3], positions: [0.5, -1], velocities: [2, 0])
        try controller.prepare(for: arrays.layout)
        arrays.run(controller, at: 0)
        for world in 0..<3 {
            XCTAssertEqual(Array(arrays.position[world * 4..<world * 4 + 4]), [-7, 0.5, -7, -1])
            XCTAssertEqual(Array(arrays.velocity[world * 4..<world * 4 + 4]), [-7, 2, -7, 0])
        }
        XCTAssertTrue(arrays.force.allSatisfy { $0 == -7 }, "forces are not the set-point controller's")
    }

    func testRejectsBadInputs() {
        XCTAssertThrowsError(try SetPointController(dofs: [0, 1], positions: [0]))
        XCTAssertThrowsError(try SetPointController(dofs: [0, 0], positions: [0, 1]))
        XCTAssertThrowsError(try SetPointController(dofs: [0], positions: [.nan]))
        let controller = try? SetPointController(dofs: [5], positions: [0])
        XCTAssertThrowsError(
            try controller?.prepare(for: ControlLayout(worlds: 1, coordinatesPerWorld: 2, dofsPerWorld: 2))
        ) { error in
            XCTAssertEqual(
                error as? ControlError, .dofOutOfRange(controller: "set-point controller", dof: 5, dofsPerWorld: 2))
        }
    }
}

final class KeyframeControllerTests: XCTestCase {
    func keyframes() -> [JointKeyframe] {
        [
            JointKeyframe(time: 0, positions: [0, 10]),
            JointKeyframe(time: 1, positions: [1, 10]),
            JointKeyframe(time: 3, positions: [-1, 0]),
        ]
    }

    func testLinearSamplesAtTheStepMidpointWithTheSlopeAsVelocity() throws {
        let controller = try KeyframeController(dofs: [0, 2], keyframes: keyframes(), interpolation: .linear)
        let arrays = Arrays(worlds: 2, coordinates: 3, dofs: 3)
        try controller.prepare(for: arrays.layout)
        arrays.run(controller, at: 1.9, period: 0.2)  // midpoint 2.0: halfway through the second segment
        for world in 0..<2 {
            XCTAssertEqual(arrays.position[world * 3 + 0], 0, accuracy: 1e-6)
            XCTAssertEqual(arrays.position[world * 3 + 2], 5, accuracy: 1e-6)
            XCTAssertEqual(arrays.velocity[world * 3 + 0], -1, accuracy: 1e-6)
            XCTAssertEqual(arrays.velocity[world * 3 + 2], -5, accuracy: 1e-6)
            XCTAssertEqual(arrays.position[world * 3 + 1], -7, "an undriven dof is left alone")
        }
    }

    func testSmoothEasesAndHoldsOutsideTheTrajectory() throws {
        let controller = try KeyframeController(
            dofs: [0],
            keyframes: [
                JointKeyframe(time: 1, positions: [0]),
                JointKeyframe(time: 2, positions: [2]),
            ])
        let arrays = Arrays(worlds: 1, coordinates: 1, dofs: 1)
        arrays.run(controller, at: 1.25, period: 0)
        XCTAssertEqual(arrays.position[0], 2 * 0.15625, accuracy: 1e-6)  // smoothstep(0.25) = 0.15625
        XCTAssertEqual(arrays.velocity[0], 2 * 6 * 0.25 * 0.75, accuracy: 1e-5)
        arrays.run(controller, at: 0.5, period: 0)
        XCTAssertEqual(arrays.position[0], 0)
        XCTAssertEqual(arrays.velocity[0], 0)
        arrays.run(controller, at: 5, period: 0)
        XCTAssertEqual(arrays.position[0], 2)
        XCTAssertEqual(arrays.velocity[0], 0)
    }

    func testStepHoldsAndLoopRepeats() throws {
        let controller = try KeyframeController(
            dofs: [0, 1], keyframes: keyframes(), interpolation: .step, loops: true)
        let arrays = Arrays(worlds: 1, coordinates: 2, dofs: 2)
        arrays.run(controller, at: 3.5, period: 0)  // loops to 0.5: first keyframe held
        XCTAssertEqual(arrays.position, [0, 10])
        arrays.run(controller, at: 7.9, period: 0)  // 1.9 after two periods: second keyframe held
        XCTAssertEqual(arrays.position, [1, 10])
        XCTAssertEqual(arrays.velocity, [0, 0])
    }

    func testRejectsBadKeyframes() {
        XCTAssertThrowsError(try KeyframeController(dofs: [0], keyframes: []))
        XCTAssertThrowsError(
            try KeyframeController(
                dofs: [0],
                keyframes: [
                    JointKeyframe(time: 1, positions: [0]),
                    JointKeyframe(time: 1, positions: [1]),
                ]))
        XCTAssertThrowsError(try KeyframeController(dofs: [0], keyframes: [JointKeyframe(time: 0, positions: [0, 1])]))
        XCTAssertThrowsError(
            try KeyframeController(dofs: [0], keyframes: [JointKeyframe(time: 0, positions: [1])], loops: true))
    }
}

final class ClosureControllerTests: XCTestCase {
    func testPassesTimeStateAndCommandsAndPrepares() throws {
        var prepared: ControlLayout?
        let controller = ClosureController(prepare: { prepared = $0 }) { time, state, commands in
            for world in 0..<state.layout.worlds {
                commands.setJointForce(Float(time.step) - state.q(world: world, coordinate: 0), world: world, dof: 0)
            }
        }
        let arrays = Arrays(worlds: 2, coordinates: 1, dofs: 1)
        arrays.q = [1, 2]
        try controller.prepare(for: arrays.layout)
        XCTAssertEqual(prepared, arrays.layout)
        arrays.run(controller, at: 0, step: 5)
        XCTAssertEqual(arrays.force, [4, 3])
    }

    func testPrepareErrorsSurface() {
        let controller = ClosureController(prepare: { _ in throw ControlError.invalid(controller: "test", "no") }) {
            _, _, _ in
        }
        XCTAssertThrowsError(
            try controller.prepare(for: ControlLayout(worlds: 1, coordinatesPerWorld: 0, dofsPerWorld: 0)))
    }
}

/// The SteelState bridge in a closed loop on the CPU solver: a hinge with a PD drive reaches the
/// set-point the controller writes, in every world.
final class StateBridgeTests: XCTestCase {
    func hinge(worlds: Int) -> SteelModel {
        let body = SteelBody(mass: 1, inertia: F3(0.02, 0.02, 0.02), com: F3(0.25, 0, 0))
        let joint = SteelJoint(type: .revolute, parent: -1, child: 0, axis: F3(0, 1, 0), targetKe: 50, targetKd: 5)
        return SteelModel(
            articulations: [SteelArticulation(bodies: [body], joints: [joint])], worlds: worlds,
            gravity: F3(0, 0, 0))
    }

    func testSetPointDrivesTheCPUSolver() throws {
        let model = hinge(worlds: 2)
        let layout = ControlLayout(model: model)
        XCTAssertEqual(layout, ControlLayout(worlds: 2, coordinatesPerWorld: 1, dofsPerWorld: 1))
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        let controller = try SetPointController(dofs: [0], positions: [0.6])
        try controller.prepare(for: layout)
        let dt: Float = 1.0 / 240
        for step in 0..<960 {
            controller.control(
                ControlTime(time: Double(step) * Double(dt), step: step, period: Double(dt)),
                state: &state, layout: layout)
            try solver.stepChecked(&state, dt: dt)
        }
        XCTAssertEqual(state.targetPos, [0.6, 0.6])
        for world in 0..<2 { XCTAssertEqual(state.q[world], 0.6, accuracy: 1e-3) }
    }
}

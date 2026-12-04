// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest
@testable import Solver

final class SteelConstraintSweepTapeTests: XCTestCase {
    private func velocityPullback(
        _ pass: SteelConstraintSweepTape.Pass, solver: SteelMetalSolver, output: Int, world: Int = 0,
        includeIncoming: Bool = false
    ) throws -> [Float] {
        func buffer(_ count: Int) throws -> MTLBuffer {
            let value = try XCTUnwrap(solver.device.makeBuffer(length: count * 4, options: .storageModeShared))
            memset(value.contents(), 0, count * 4)
            return value
        }
        let velocity = try buffer(solver.model.dofCount)
        let impulse = try buffer(pass.worlds * pass.rows)
        let incoming = try buffer(solver.model.dofCount)
        let rhs = try buffer(pass.worlds * pass.rows), status = try buffer(pass.worlds)
        let seed = velocity.contents().assumingMemoryBound(to: Float.self)
        let n = solver.model.dofCount / pass.worlds
        seed[world * n + output] = 1
        let command = try XCTUnwrap(solver.queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        try pass.encodePullback(
            solver: solver, encoder: encoder, velocity: velocity, impulse: impulse, rhs: rhs, status: status,
            incoming: incoming)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        XCTAssertEqual(status.contents().assumingMemoryBound(to: Int32.self)[world], 0)
        let prior = incoming.contents().assumingMemoryBound(to: Float.self)
        return (world * n..<(world + 1) * n).map { seed[$0] + (includeIncoming ? prior[$0] : 0) }
    }

    func testRecordedRestartAndImpulsesPreserveTheOrdinaryStep() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.1), shape: .sphere(radius: 0.1), friction: 0)
        let joint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
        let articulation = SteelArticulation(bodies: [body], joints: [joint])
        let model = SteelModel(articulations: [articulation], worlds: 2, gravity: F3(0, 0, -10))
        var options = SteelOptions.newtonSteel
        options.iterations = 8
        options.velocityIterations = 0
        options.nesterovMomentum = true
        var initial = SteelState(model: model)
        initial.q = [0.099, 0.1]
        let ordinary = try SteelMetalSolver(model: model, options: options)
        let recorded = try SteelMetalSolver(model: model, options: options)
        ordinary.upload(initial)
        recorded.upload(initial)
        try ordinary.run(steps: 1, dt: 0.005)
        let tape = try recorded.recordConstraintSweeps {
            try recorded.run(steps: 1, dt: 0.005)
        }
        var expected = initial, actual = initial
        ordinary.download(into: &expected)
        recorded.download(into: &actual)
        XCTAssertEqual(actual.q, expected.q)
        XCTAssertEqual(actual.qd, expected.qd)
        let pass = try XCTUnwrap(tape.passes.first)
        let live = recorded.bRowLambda.contents().assumingMemoryBound(to: Float.self)
        for world in 0..<2 {
            XCTAssertEqual(pass.iterationCount(world: world), 8)
            XCTAssertEqual(pass.sweep(world: world, iteration: 0)[0], 0)
            XCTAssertEqual(pass.sweep(world: world, iteration: 2)[0], 0.25)
            let final = pass.sweep(world: world, iteration: 7)
            XCTAssertGreaterThan(final[1], 0)
            XCTAssertEqual(final[1], live[world * pass.rows])
        }
    }

    func testForceTransferThroughAnEightSweepStack() throws {
        let masses: [Float] = [1, 1, 10, 30]
        let bodies = masses.map { mass in
            let body = SteelBody(mass: mass, inertia: F3(repeating: 0.1), shape: .sphere(radius: 0.05), friction: 0)
            let joint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1), armature: 0)
            return SteelArticulation(bodies: [body], joints: [joint])
        }
        let worlds = 9, n = masses.count
        let model = SteelModel(articulations: bodies, worlds: worlds)
        var options = SteelOptions.newtonSteel
        options.iterations = 8
        options.velocityIterations = 0
        options.nesterovMomentum = true
        let solver = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        let dt: Float = 0.005, perturbation: Float = 0.1
        for w in 0..<worlds {
            for d in 0..<n { state.q[w * n + d] = 0.05 + 0.1 * Float(d) }
        }
        solver.upload(state)
        try solver.run(steps: 1, dt: dt)
        for d in 0..<n {
            state.appliedTau[(2 * d + 1) * n + d] = perturbation
            state.appliedTau[(2 * d + 2) * n + d] = -perturbation
        }
        solver.uploadControls(state)
        let tape = try solver.recordConstraintSweeps { try solver.run(steps: 1, dt: dt) }
        solver.download(into: &state)
        let pass = try XCTUnwrap(tape.passes.first)
        for out in 0..<n {
            let v = try velocityPullback(pass, solver: solver, output: out)
            for input in 0..<n {
                let fd =
                    (state.qd[(2 * input + 1) * n + out] - state.qd[(2 * input + 2) * n + out]) / (2 * perturbation)
                XCTAssertEqual(v[input] * dt / masses[input], fd, accuracy: 1e-6, "output \(out), force \(input)")
                if out == 0 && input == 3 { XCTAssertGreaterThan(abs(fd), 1e-5) }
            }
        }
    }

    func testWeldTransfersForceThroughTheRecordedBlock() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none)
        let joint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))
        let moving = SteelArticulation(bodies: [body], joints: [joint])
        let weld = SteelLoopClosure(bodyA: 0, bodyB: 1, rA: .zero, rB: .zero, lockRotation: true)
        var model = SteelModel(articulations: [moving, moving], worlds: 3, gravity: .zero, closures: [weld])
        model.groundEnabled = false
        var options = SteelOptions.newtonSteel
        options.iterations = 8
        options.velocityIterations = 0
        options.nesterovMomentum = true
        let solver = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        let dt: Float = 0.01, epsilon: Float = 0.01
        state.appliedTau[2] = epsilon
        state.appliedTau[4] = -epsilon
        solver.upload(state)
        let tape = try solver.recordConstraintSweeps { try solver.run(steps: 1, dt: dt) }
        solver.download(into: &state)
        let pass = try XCTUnwrap(tape.passes.first)
        let gradient = try velocityPullback(pass, solver: solver, output: 1)
        let fd = (state.qd[3] - state.qd[5]) / (2 * epsilon)
        XCTAssertGreaterThan(fd, 0.004)
        XCTAssertEqual(gradient[0] * dt, fd, accuracy: 2e-6)
    }

    func testSlidingFrictionTransfersANormalForceToTangentialSpeed() throws {
        let body = SteelBody(
            mass: 1, inertia: F3(repeating: 0.002),
            shape: .sphere(radius: 0.05), friction: 0.6)
        let joint = SteelJoint(type: .free, parent: -1, child: 0)
        let moving = SteelArticulation(bodies: [body], joints: [joint])
        let model = SteelModel(articulations: [moving], worlds: 3)
        var options = SteelOptions.newtonSteel
        options.iterations = 8
        options.velocityIterations = 0
        options.nesterovMomentum = true
        let solver = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        let dt: Float = 0.005, epsilon: Float = 0.02
        for w in 0..<3 {
            state.q[7 * w + 2] = 0.049
            state.qd[6 * w] = 0.6
            state.qd[6 * w + 1] = 0.25
            state.qd[6 * w + 2] = -0.15
        }
        state.appliedTau[8] = epsilon
        state.appliedTau[14] = -epsilon
        solver.upload(state)
        let tape = try solver.recordConstraintSweeps { try solver.run(steps: 1, dt: dt) }
        solver.download(into: &state)
        let pass = try XCTUnwrap(tape.passes.first)
        let gradient = try velocityPullback(pass, solver: solver, output: 0)
        let fd = (state.qd[6] - state.qd[12]) / (2 * epsilon)
        XCTAssertGreaterThan(abs(fd), 1e-4)
        XCTAssertEqual(gradient[2] * dt, fd, accuracy: 3e-6)
    }

    func testDrivenSpeedClampTransmitsForceToItsCoupledCoordinate() throws {
        let bodies = [1, 3].map { mass in
            SteelBody(mass: Float(mass), inertia: F3(repeating: 0.1), shape: .none)
        }
        let joints = [
            SteelJoint(
                type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0),
                targetKe: 10_000, targetKd: 100, effortLimit: 1000, velocityLimit: 0.2),
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(1, 0, 0)),
        ]
        let model = SteelModel(
            articulations: [SteelArticulation(bodies: bodies, joints: joints)], worlds: 15, gravity: .zero)
        var options = SteelOptions.newtonSteel
        options.iterations = 8
        options.velocityIterations = 0
        options.nesterovMomentum = true
        let solver = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        let width: Float = 0.001, dt: Float = 0.005
        for w in 0..<15 {
            state.targetPos[2 * w] = [Float(1), -1, 0][w / 5]
            let variant = w % 5
            if variant > 0 { state.qd[2 * w + (variant - 1) / 2] = variant.isMultiple(of: 2) ? -width : width }
        }
        solver.upload(state)
        let tape = try solver.recordConstraintSweeps { try solver.run(steps: 1, dt: dt) }
        solver.download(into: &state)
        let pass = try XCTUnwrap(tape.passes.first)
        XCTAssertEqual(state.qd[0], 0.2, accuracy: 1e-5)
        XCTAssertEqual(state.qd[10], -0.2, accuracy: 1e-5)
        XCTAssertEqual(state.qd[20], 0, accuracy: 1e-5)
        for w in [0, 5, 10] {
            for out in 0..<2 {
                let analytic = try velocityPullback(pass, solver: solver, output: out, world: w)
                for input in 0..<2 {
                    let plus = w + 1 + 2 * input
                    let fd = (state.qd[plus * 2 + out] - state.qd[(plus + 1) * 2 + out]) / (2 * width)
                    XCTAssertEqual(analytic[input], fd, accuracy: 0.0005)
                    if w < 10 && out == 1 && input == 0 { XCTAssertGreaterThan(abs(fd), 0.5) }
                }
            }
        }
    }

    func testTangentialStopAndRestartWithinTheStep() throws {
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(0, 0, -10))
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        var options = SteelOptions()
        options.iterations = 8
        options.velocityIterations = 0
        options.nesterovMomentum = true
        options.contactRegularization = 0
        options.patchWrenchContacts = false
        options.angularDamping = 0
        let solver = try SteelMetalSolver(model: model, options: options)
        var contacts = RigidContactStream(capacity: 1)
        contacts.append(
            RigidContactRecord(
                shapeA: 0, shapeB: 1, worldIndex: 0, feature: 0,
                pointA: .zero, thicknessA: 0, pointB: .zero, thicknessB: 0,
                normal: F3(0, 0, -1), friction: 0.25), material: .init(restitution: 0, staticFriction: 0.75))
        let dt: Float = 1 / 240, width: Float = 0.01
        var state = SteelState(model: model)
        for force: Float in [5, 9] {
            state.qd[0] = -force * dt
            state.appliedTau[0] = force
            solver.upload(state)
            let tape = try solver.recordConstraintSweeps { try solver.run(steps: 1, dt: dt, contacts: contacts) }
            let pass = try XCTUnwrap(tape.passes.first)
            let derivative = try velocityPullback(pass, solver: solver, output: 0)
            var nominal = state
            solver.download(into: &nominal)
            XCTAssertEqual(nominal.qd[0], force < 7.5 ? 0 : (force - 2.5) * dt * 2.5 / (force + 2.5), accuracy: 1e-5)
            let incoming = try velocityPullback(pass, solver: solver, output: 0, includeIncoming: true)
            func fromVelocity(_ amount: Float) throws -> Float {
                var variation = state
                variation.qd[0] += amount
                solver.upload(variation)
                try solver.run(steps: 1, dt: dt, contacts: contacts)
                solver.download(into: &variation)
                return variation.qd[0]
            }
            let dv: Float = 0.0001
            let incidentFD = try (fromVelocity(dv) - fromVelocity(-dv)) / (2 * dv)
            XCTAssertEqual(incoming[0], incidentFD, accuracy: 0.001)
            for axis in [0, 2] {
                func velocity(_ sign: Float) throws -> Float {
                    var variation = state
                    variation.appliedTau[axis] += sign * width
                    solver.upload(variation)
                    try solver.run(steps: 1, dt: dt, contacts: contacts)
                    solver.download(into: &variation)
                    return variation.qd[0]
                }
                let difference = try (velocity(1) - velocity(-1)) / (2 * width)
                XCTAssertEqual(derivative[axis] * dt, difference, accuracy: 5e-6)
                if force == 9 { XCTAssertGreaterThan(abs(difference), 1e-5) }
            }
        }
    }

}

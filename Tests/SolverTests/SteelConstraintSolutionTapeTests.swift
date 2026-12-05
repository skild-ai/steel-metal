// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Collision
import Scene
import simd
import XCTest
@testable import Solver

final class SteelConstraintSolutionTapeTests: XCTestCase {
    func testSweepWorkspaceWaitsForItsOwningCommand() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let firstQueue = try XCTUnwrap(device.makeCommandQueue()),
            secondQueue = try XCTUnwrap(device.makeCommandQueue())
        let first = try XCTUnwrap(firstQueue.makeCommandBuffer()),
            second = try XCTUnwrap(secondQueue.makeCommandBuffer())
        let pool = SteelBackwardWorkspacePool()
        let a = try pool.acquire(until: first).buffer(device, bytes: 64)
        let b = try pool.acquire(until: second).buffer(device, bytes: 64)
        XCTAssertFalse(a === b)
        let released = expectation(description: "first workspace returned")
        first.addCompletedHandler { _ in released.fulfill() }
        first.commit()
        wait(for: [released], timeout: 10)
        let third = try XCTUnwrap(firstQueue.makeCommandBuffer())
        let c = try pool.acquire(until: third).buffer(device, bytes: 64)
        XCTAssertTrue(a === c)
        second.commit()
        third.commit()
        second.waitUntilCompleted()
        third.waitUntilCompleted()
    }

    func testCarriedKineticIntervalMatchesIndependentOrdinarySteps() throws {
        let bodies = [SteelBody(mass: 1, inertia: F3(repeating: 0.1)),
                      SteelBody(mass: 0.6, inertia: F3(repeating: 0.05), com: F3(0.3, 0, 0))]
        let joints = [
            SteelJoint(type: .revolute, parent: -1, child: 0, axis: F3(0, 0, 1), armature: 0.006),
            SteelJoint(type: .revolute, parent: 0, child: 1,
                       parentAnchor: Transform(position: F3(0.5, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                       axis: F3(0, 0, 1), armature: 0.013),
        ]
        let halfSamples = 8, worlds = 2 * halfSamples + 1
        var model = SteelModel(articulations: [SteelArticulation(bodies: bodies, joints: joints)],
                               worlds: worlds, gravity: .zero)
        model.groundEnabled = false
        let solver = try SteelMetalSolver(model: model, options: SteelOptions())
        let flow = try XCTUnwrap(solver.linkedFlow)
        let dt: Float = 0.025
        var state = SteelState(model: model)
        for w in 0..<worlds {
            let d = 2 * w
            state.q[d] = 0.41
            state.q[d + 1] = -0.67
            state.qd[d] = 13.86
            state.qd[d + 1] = -9.54
        }
        let suggested = flow.suggested.contents().assumingMemoryBound(to: Float.self)
        func restore() {
            solver.upload(state)
            for w in 0..<worlds { suggested[w] = 0.0032 }
        }
        restore()
        let recording = try solver.recordConstraintSolution(includingKineticResponse: true) {
            try solver.run(steps: 1, dt: dt)
        }
        let interval = try XCTUnwrap(recording.finalClocks).interval
        // Recover an ordinary float32 forward slope from symmetric samples.
        // A single difference of the adaptive error estimates is noisy at this scale.
        func slope(spacing: Float, perturb: (Int, Float) -> Void) throws -> Float {
            restore()
            for w in 0..<worlds { perturb(w, Float(w - halfSamples) * spacing) }
            try solver.run(steps: 1, dt: dt)
            var xy = 0.0, xx = 0.0
            for k in 1...halfSamples {
                let delta = Double(k) * Double(spacing)
                xy += delta * Double(suggested[halfSamples + k] - suggested[halfSamples - k])
                xx += 2 * delta * delta
            }
            return Float(xy / xx)
        }
        let intervalFD = try slope(spacing: 0.000005) { w, delta in suggested[w] += delta }
        let q = solver.bQ.contents().assumingMemoryBound(to: Float.self)
        let poseFD = try slope(spacing: 0.00005) { w, delta in q[2 * w + 1] += delta }
        let bytes = interval.carry.length + interval.inputs.length
        let readback = try XCTUnwrap(solver.device.makeBuffer(length: bytes, options: .storageModeShared))
        let command = try XCTUnwrap(solver.queue.makeCommandBuffer())
        let copy = try XCTUnwrap(command.makeBlitCommandEncoder())
        copy.copy(from: interval.carry, sourceOffset: 0, to: readback, destinationOffset: 0,
                  size: interval.carry.length)
        copy.copy(from: interval.inputs, sourceOffset: 0, to: readback, destinationOffset: interval.carry.length,
                  size: interval.inputs.length)
        copy.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        let values = readback.contents().assumingMemoryBound(to: Float.self)
        XCTAssertGreaterThan(abs(intervalFD), 0.05)
        XCTAssertEqual(values[0], intervalFD, accuracy: 0.003)
        // With zero external loads both the pose and interval perturbations
        // enter the adaptive drift at identical incoming velocities.
        XCTAssertGreaterThan(abs(poseFD), 0.003)
        XCTAssertEqual(values[interval.carry.length / 4 + 5], poseFD, accuracy: 0.0008)
    }

    func testCurvatureTargetIncludesPoseAndEnteringVelocity() throws {
        let bodies = [SteelBody(mass: 1, inertia: F3(repeating: 0.1)),
                      SteelBody(mass: 0.6, inertia: F3(repeating: 0.05), com: F3(0.3, 0, 0))]
        let joints = [SteelJoint(type:.revolute,parent:-1,child:0,axis:F3(0,0,1),armature:0.006),
                      SteelJoint(type:.revolute,parent:0,child:1,
                                 parentAnchor:Transform(position:F3(0.5,0,0),rotation:Quat(real:1,imag:.zero)),
                                 axis:F3(0,0,1),armature:0.013,limitLower:-0.6)]
        let tree = SteelArticulation(bodies:bodies,joints:joints)
        var model = SteelModel(articulations:[tree],worlds:5,gravity:.zero)
        model.groundEnabled = false
        let solver = try SteelMetalSolver(model:model,options:SteelOptions())
        var state = SteelState(model:model)
        let width: Float = 0.002, dt: Float = 0.01
        for w in 0..<5 {
            state.q[2*w] = 0.41
            state.q[2*w+1] = -0.67 + (w == 1 ? width : w == 2 ? -width : 0)
            state.qd[2*w] = 2.31 + (w == 3 ? width : w == 4 ? -width : 0)
            state.qd[2*w+1] = -1.59
        }
        solver.upload(state)
        let tape = try solver.recordConstraintSolution(includingKineticResponse:true) {
            try solver.run(steps:1,dt:dt)
        }
        let pass = try XCTUnwrap(tape.passes.first)
        let curve = try XCTUnwrap(pass.kineticPrediction)
        XCTAssertEqual(curve.width,2)
        func zeros(_ count:Int) throws -> MTLBuffer {
            let buffer = try XCTUnwrap(solver.device.makeBuffer(length:count*4,options:.storageModeShared))
            memset(buffer.contents(),0,buffer.length)
            return buffer
        }
        let rhs = try zeros(pass.rows*5), pose = try zeros(10), speed = try zeros(10)
        rhs.contents().storeBytes(of:Float(1),as:Float.self)
        let command = try XCTUnwrap(solver.queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        try pass.encodeCurvaturePullback(solver,encoder:encoder,rhs:rhs,pose:pose,speed:speed)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        let values = curve.values.contents().assumingMemoryBound(to: Float.self)
        // The first row is the lower limit of the second hinge, with J = [0,1].
        for (analytic, plus, minus) in [(pose.contents().assumingMemoryBound(to:Float.self)[1],3,5),
                                       (speed.contents().load(as:Float.self),7,9)] {
            let fd = (values[plus]-values[minus])/(2*width)
            XCTAssertGreaterThan(abs(fd),1e-4)
            XCTAssertEqual(analytic,fd,accuracy:1e-5+abs(fd)*0.003)
        }
    }

    func testConstrainedKineticStepTransposesActuationToPoseAndTerminalSpeed() throws {
        let proximal = SteelBody(mass: 1, inertia: F3(repeating: 0.1))
        let distal = SteelBody(mass: 0.6, inertia: F3(repeating: 0.05), com: F3(0.3, 0, 0))
        let widths: [Float] = [0.002, 0.02, 0.08, 0.08, 0.004, 0.004, 0.005, 0.01]
        let dt: Float = 0.01
        for bound in [Float.infinity, 100, 0.02] {
            let hinge = SteelJoint(
                type: .revolute, parent: -1, child: 0, axis: F3(0, 0, 1), armature: 0.006,
                targetKe: 40, targetKd: 3, effortLimit: bound)
            let stop = SteelJoint(
                type: .revolute, parent: 0, child: 1,
                parentAnchor: Transform(position: F3(0.5, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                axis: F3(0, 0, 1), armature: 0.013, limitLower: -0.6)
            var model = SteelModel(
                articulations: [SteelArticulation(bodies: [proximal, distal], joints: [hinge, stop])],
                worlds: 17, gravity: .zero)
            model.groundEnabled = false
            var options = SteelOptions()
            options.iterations = 8
            options.velocityIterations = 8
            options.nesterovMomentum = true
            let ordinary = try SteelMetalSolver(model: model, options: options)
            let recorded = try SteelMetalSolver(model: model, options: options)
            var state = SteelState(model: model)
            // Each replica perturbs one target, effort, entering velocity or joint angle.
            for world in 0..<model.worldCount {
                let d = 2 * world
                state.q[d] = 0.41
                state.q[d + 1] = -0.67
                state.qd[d] = 2.31
                state.qd[d + 1] = -1.59
                state.targetPos[d] = 0.53
                if world > 0 {
                    let input = (world - 1) / 2, sign: Float = world.isMultiple(of: 2) ? -1 : 1
                    let delta = sign * widths[input]
                    switch input {
                    case 0: state.targetPos[d] += delta
                    case 1: state.targetVel[d] += delta
                    case 2, 3: state.appliedTau[d + input - 2] = delta
                    case 4, 5: state.qd[d + input - 4] += delta
                    default: state.q[d + input - 6] += delta
                    }
                }
            }
            ordinary.upload(state)
            recorded.upload(state)
            try ordinary.run(steps: 1, dt: dt)
            let tape = try recorded.recordConstraintSolution(includingKineticResponse: true) {
                try recorded.run(steps: 1, dt: dt)
            }
            var expected = state, captured = state
            ordinary.download(into: &expected)
            recorded.download(into: &captured)
            XCTAssertEqual(captured.q, expected.q)
            XCTAssertEqual(captured.qd, expected.qd)
            let n = model.dofCount
            func seed(_ offset: Int) throws -> MTLBuffer {
                var values = Array(repeating: Float.zero, count: 2 * n)
                values[offset] = 0.7
                values[offset + 1] = -0.3
                return try XCTUnwrap(
                    recorded.device.makeBuffer(bytes: values, length: 4 * values.count, options: .storageModeShared))
            }
            _ = try XCTUnwrap(tape.finalClocks)
            _ = try XCTUnwrap(tape.terminalWarmRejection)
            let cb = try XCTUnwrap(recorded.queue.makeCommandBuffer())
            let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            let gradient = try tape.encodeMotionPullback(
                recorded, encoder: enc, poseSeed: seed(0), speedSeed: seed(n), seeds: 2)
            let controls = try tape.encodeActuationPullback(recorded, encoder: enc, motion: gradient, seeds: 2)
            try tape.accumulateKickPullback(recorded, encoder: enc, motion: gradient, controls: controls, seeds: 2)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let control = controls.contents().assumingMemoryBound(to: Float.self)
            let status = gradient.status.contents().assumingMemoryBound(to: Int32.self)
            for (s, output) in [expected.q, expected.qd].enumerated() {
                XCTAssertEqual(status[s * model.worldCount], 0)
                for input in widths.indices {
                    let plus = 2 * (1 + 2 * input), minus = plus + 2
                    let fd =
                        (0.7 * (output[plus] - output[minus]) - 0.3 * (output[plus + 1] - output[minus + 1]))
                        / (2 * widths[input])
                    let predicted =
                        input < 4
                        ? control[(3 * s + min(input, 2)) * n + max(0, input - 2)]
                        : (input < 6 ? gradient.incoming : gradient.directPose).contents()
                            .assumingMemoryBound(to: Float.self)[s * n + input % 2]
                    // At this pose, the elbow stop cancels its applied torque. A saturated
                    // proximal drive also has zero local target gain.
                    if bound < 1 && s == 1 && input == 6 {
                        // Rotating the proximal hinge in zero gravity leaves this saturated system invariant.
                        XCTAssertLessThan(abs(predicted), 1e-7)
                        let resolution = max(output[plus].ulp, output[minus].ulp) / widths[input]
                        XCTAssertLessThan(abs(fd), resolution)
                        continue
                    } else if input == 3 || (bound < 1 && input <= 1) {
                        XCTAssertLessThan(abs(fd), 3e-6)
                    } else {
                        XCTAssertGreaterThan(abs(fd), 1e-5)
                    }
                    XCTAssertEqual(
                        predicted, fd, accuracy: 3e-6 + abs(fd) * 0.003,
                        "bound \(bound), output \(s), input \(input)")
                }
            }
        }
    }

    func testSpatialMassResponseOfAnEccentricFloatingTree() throws {
        let bodies = [
            SteelBody(mass: 1.4, inertia: F3(0.18, 0.25, 0.32), com: F3(0.12, -0.08, 0.03)),
            SteelBody(mass: 0.8, inertia: F3(0.09, 0.11, 0.15), com: F3(0.13, 0.04, -0.07)),
            SteelBody(mass: 0.6, inertia: F3(0.04, 0.07, 0.08), com: F3(-0.03, 0.21, 0.09)),
        ]
        let joints = [
            SteelJoint(type: .free, parent: -1, child: 0),
            SteelJoint(
                type: .revolute, parent: 0, child: 1,
                parentAnchor: Transform(position: F3(0.27, -0.16, 0.3), rotation: Quat(angle: 0.3, axis: F3(0, 0, 1))),
                axis: F3(0, 1, 0), armature: 0.01),
            SteelJoint(
                type: .revolute, parent: 1, child: 2,
                parentAnchor: Transform(position: F3(0.31, 0.22, -0.1), rotation: Quat(angle: 0.4, axis: F3(0, 1, 0))),
                axis: F3(1, 0, 0), armature: 0.015, limitLower: -0.3),
        ]
        let dofs = 8, worlds = 17, h: Float = 0.004
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: bodies, joints: joints)], worlds: worlds, gravity: .zero)
        model.groundEnabled = false
        var options = SteelOptions()
        options.massMatrixRelativeLoad = 0.03
        let solver = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        for w in 0..<worlds {
            let c = 9 * w, d = (w - 1) / 2, shift = w.isMultiple(of: 2) ? -h : h
            var q = Quat(angle: 0.6, axis: F3(1, -2, 3) / sqrt(14))
            state.q[c + 7] = 0.43
            state.q[c + 8] = -0.37
            if w > 0 {
                switch d {
                case 0..<3: state.q[c + d] += shift
                case 3..<6:
                    var axis = F3.zero
                    axis[d - 3] = 1
                    q = Quat(angle: shift, axis: axis) * q
                default: state.q[c + d + 1] += shift
                }
            }
            for k in 0..<4 { state.q[c + 3 + k] = q.vector[k] }
        }
        solver.upload(state)
        let tape = try solver.recordConstraintSolution(includingKineticResponse: true) {
            try solver.run(steps: 1, dt: 0.01)
        }
        let pass = try XCTUnwrap(tape.passes.first), mass = try XCTUnwrap(tape.mass)
        let weights: [Float] = [0.6, -0.1, 0.3, 0.77, -0.34, 0.17, -0.5, 0.42]
        let stride = 2 * solver.rowBlockDofs
        let response = try XCTUnwrap(solver.device.makeBuffer(length: solver.bRowY.length, options: .storageModeShared))
        let pose = try XCTUnwrap(solver.device.makeBuffer(length: model.dofCount * 4, options: .storageModeShared))
        memset(response.contents(), 0, response.length)
        memset(pose.contents(), 0, pose.length)
        let weightsBuffer = response.contents().assumingMemoryBound(to: Float.self)
        for d in 0..<dofs { weightsBuffer[d] = weights[d] }
        let cb = try XCTUnwrap(solver.queue.makeCommandBuffer()), enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        try mass.pull(solver, encoder: enc, pass: pass, response: response, pose: pose, seeds: 1)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let Y = solver.bRowY.contents().assumingMemoryBound(to: Float.self)
        let derivative = pose.contents().assumingMemoryBound(to: Float.self)
        for d in 0..<dofs {
            let plus = (1 + 2 * d) * solver.maxRows * stride
            let minus = plus + solver.maxRows * stride
            var fd: Float = 0
            for k in 0..<dofs { fd += weights[k] * (Y[plus + k] - Y[minus + k]) / (2 * h) }
            if d >= 3 { XCTAssertGreaterThan(abs(fd), 0.001) }
            XCTAssertEqual(derivative[d], fd, accuracy: 0.0003 + 0.001 * abs(fd), "coordinate \(d)")
        }
    }

    private func velocityPullback(
        _ pass: SteelConstraintSolutionTape.Pass, solver: SteelMetalSolver, output: Int, world: Int = 0,
        includeIncoming: Bool = false, response: MTLBuffer? = nil, jacobian: MTLBuffer? = nil, target: MTLBuffer? = nil
    ) throws -> [Float] {
        func buffer(_ count: Int) throws -> MTLBuffer {
            let value = try XCTUnwrap(solver.device.makeBuffer(length: count * 4, options: .storageModeShared))
            memset(value.contents(), 0, count * 4)
            return value
        }
        let velocity = try buffer(solver.model.dofCount)
        let impulse = try buffer(pass.worlds * pass.rows)
        let incoming = try buffer(solver.model.dofCount)
        let rhs = try target ?? buffer(pass.worlds * pass.rows), status = try buffer(pass.worlds)
        let seed = velocity.contents().assumingMemoryBound(to: Float.self)
        let n = solver.model.dofCount / pass.worlds
        seed[world * n + output] = 1
        let command = try XCTUnwrap(solver.queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        try pass.encodePullback(
            solver: solver, encoder: encoder, velocity: velocity, impulse: impulse, rhs: rhs, status: status,
            incoming: incoming, response: response, jacobian: jacobian)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        XCTAssertEqual(status.contents().assumingMemoryBound(to: Int32.self)[world], 0)
        let prior = incoming.contents().assumingMemoryBound(to: Float.self)
        return (world * n..<(world + 1) * n).map { seed[$0] + (includeIncoming ? prior[$0] : 0) }
    }

    func testMobilityThroughFrictionAndRepeatedClosures() throws {
        let sphere = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.002), shape: .sphere(radius: 0.05), friction: 0.6)],
            joints: [SteelJoint(type: .free, parent: -1, child: 0, armature: 0.01)])
        let slider = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.1))],
            joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))])
        let chain = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.1)), SteelBody(mass: 1, inertia: F3(repeating: 0.1))],
            joints: [
                SteelJoint(type: .revolute, parent: -1, child: 0), SteelJoint(type: .revolute, parent: 0, child: 1),
            ])
        // Each set of worlds has identical row geometry. Vary only the first
        // DOF's armature and verify its effect on the integrated position.
        for weld in [false, true] {
            let loops =
                weld
                ? [
                    SteelLoopClosure(bodyA: 0, bodyB: 1, rA: .zero, rB: .zero, lockRotation: true),
                    SteelLoopClosure(bodyA: 1, bodyB: 2, rA: .zero, rB: .zero, lockRotation: true),
                ] : []
            var model = SteelModel(
                articulations: weld ? [slider, slider, slider, chain] : [sphere, chain],
                worlds: 3, gravity: .zero, closures: loops)
            model.groundEnabled = !weld
            let n = model.dofCount / 3, c = model.coordCount / 3, h: Float = 0.003, dt: Float = 0.005
            for w in 0..<3 {
                model.armature[w * n] = 0.1 + (w == 1 ? h : (w == 2 ? -h : 0))
            }
            var options = SteelOptions.newtonSteel
            options.integrator = SteelOptions().integrator
            options.iterations = 3
            options.velocityIterations = 0
            options.closureExtraIterations = weld ? 2 : 0
            options.nesterovMomentum = true
            let solver = try SteelMetalSolver(model: model, options: options)
            XCTAssertFalse(solver.factorRows)
            var state = SteelState(model: model)
            for w in 0..<3 {
                if weld {
                    state.qd[w * n] = 0.9
                    state.qd[w * n + 1] = -0.3
                } else {
                    state.q[w * c + 2] = 0.049
                    state.qd[w * n] = 0.6
                    state.qd[w * n + 1] = 0.25
                    state.qd[w * n + 2] = -0.15
                }
            }
            solver.upload(state)
            let tape = try solver.recordConstraintSolution { try solver.run(steps: 1, dt: dt) }
            solver.download(into: &state)
            let pass = try XCTUnwrap(tape.passes.first)
            let output = weld ? 2 : 0
            let response = try XCTUnwrap(
                solver.device.makeBuffer(length: solver.bRowY.length, options: .storageModeShared))
            memset(response.contents(), 0, response.length)
            _ = try velocityPullback(pass, solver: solver, output: output, response: response)
            let fd = (state.q[c + output] - state.q[2 * c + output]) / (2 * h * dt)
            let words = solver.bRowY.length / 4 / 3
            let Y = solver.bRowY.contents().assumingMemoryBound(to: Float.self)
            let bar = response.contents().assumingMemoryBound(to: Float.self)
            var predicted: Float = 0
            for i in 0..<words where bar[i] != 0 {
                predicted += bar[i] * (Y[words + i] - Y[2 * words + i]) / (2 * h)
            }
            XCTAssertGreaterThan(abs(fd), 0.001)
            XCTAssertEqual(predicted, fd, accuracy: 0.0001 + abs(fd) * 0.003)
        }
    }

    func testMovingJacobianAcrossFrictionAndClosureRows() throws {
        let axes = [F3(1, 0, 0), F3(0, 1, 0), F3(0, 0, 1)]
        let slider = SteelArticulation(
            bodies: [SteelBody(mass: 0.9, inertia: F3(repeating: 0.1))],
            joints: [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))])
        // A separate resting tree keeps the physical row layout for both solver configurations.
        let chain = SteelArticulation(
            bodies: (0..<2).map { _ in SteelBody(mass: 0.5, inertia: F3(repeating: 0.1)) },
            joints: (0..<2).map { SteelJoint(type: .revolute, parent: $0 - 1, child: $0) })
        for weld in [false, true] {
            let rail = SteelArticulation(
                bodies: (0..<3).map { i in
                    SteelBody(
                        mass: 1, inertia: F3(repeating: 0.02),
                        shape: i == 2 && !weld ? .sphere(radius: 0.05) : .none, friction: 0.6)
                },
                joints: axes.enumerated().map { i, axis in
                    SteelJoint(
                        type: .prismatic, parent: Int32(i - 1), child: Int32(i),
                        parentAnchor: Transform(
                            position: F3(0, 0, i == 0 ? 0.049 : 0), rotation: Quat(real: 1, imag: .zero)),
                        axis: axis, armature: 0.1)
                })
            var model = SteelModel(
                articulations: [rail, slider, chain], worlds: 3, gravity: .zero,
                closures: weld
                    ? [SteelLoopClosure(bodyA: 2, bodyB: 3, rA: .zero, rB: F3(0, 0, 0.049), lockRotation: false)] : [])
            model.groundEnabled = !weld
            let h: Float = 0.001, dt: Float = 0.005
            let n = model.dofCount / 3, joints = model.jointCount / 3
            for (w, delta) in [Float(0), h, -h].enumerated() {
                model.jointAxis[w * joints] = simd_normalize(F3(1, 0, 0.2 + delta))
            }
            var options = SteelOptions.newtonSteel
            options.integrator = SteelOptions().integrator
            options.iterations = 4
            options.velocityIterations = 0
            options.nesterovMomentum = true
            options.closureExtraIterations = weld ? 2 : 0
            let solver = try SteelMetalSolver(model: model, options: options)
            XCTAssertFalse(solver.factorRows)
            var state = SteelState(model: model)
            for w in 0..<3 {
                state.qd[w * n] = 0.65
                state.qd[w * n + 1] = -0.24
                state.qd[w * n + 2] = -0.72
            }
            solver.upload(state)
            try solver.run(steps: 1, dt: dt)
            var ordinary = state
            solver.download(into: &ordinary)
            solver.upload(state, resetSolverHistory: true)
            let tape = try solver.recordConstraintSolution(includingKineticResponse: true) {
                try solver.run(steps: 1, dt: dt)
            }
            solver.download(into: &state)
            XCTAssertEqual(state.q, ordinary.q)
            let pass = try XCTUnwrap(tape.passes.first)
            func zero(_ size: Int) throws -> MTLBuffer {
                let b = try XCTUnwrap(solver.device.makeBuffer(length: size, options: .storageModeShared))
                memset(b.contents(), 0, size)
                return b
            }
            let out = weld ? 3 : 2
            let jbar = try zero(solver.bRowJ.length), ybar = try zero(solver.bRowY.length)
            let target = try zero(pass.worlds * pass.rows * 4)
            _ = try velocityPullback(pass, solver: solver, output: out, response: ybar, jacobian: jbar, target: target)
            func contract(_ bar: MTLBuffer, _ primal: MTLBuffer, _ perWorld: Int) -> Float {
                let b = bar.contents().assumingMemoryBound(to: Float.self)
                let v = primal.contents().assumingMemoryBound(to: Float.self)
                return (0..<perWorld).reduce(Float.zero) { sum, i in
                    b[i] == 0 ? sum : sum + b[i] * (v[perWorld + i] - v[2 * perWorld + i]) / (2 * h)
                }
            }
            let entries = solver.rowStride * pass.rows
            let fromJ = contract(jbar, solver.bRowJ, entries)
            let prediction = fromJ + contract(ybar, solver.bRowY, entries) + contract(target, solver.bRowRhs, pass.rows)
            let fd = (ordinary.q[n + out] - ordinary.q[2 * n + out]) / (2 * h * dt)
            XCTAssertGreaterThan(
                abs(prediction - fromJ - fd), 0.0003 + 0.005 * abs(fd), "holding J fixed must fail the same check")
            XCTAssertEqual(prediction, fd, accuracy: 0.0003 + 0.005 * abs(fd), "weld=\(weld)")
        }
    }

    func testClosureGeometryMatchesEachEnteringPoseCoordinate() throws {
        let body = SteelBody(mass: 1.1, inertia: F3(0.1, 0.14, 0.18), com: F3(0.07, -0.02, 0.14))
        let floating = SteelArticulation(
            bodies: [body, body],
            joints: [
                SteelJoint(
                    type: .free, parent: -1, child: 0,
                    childAnchor: Transform(
                        position: F3(0.03, 0.05, -0.03), rotation: Quat(angle: 0.2, axis: F3(0, 1, 0)))),
                SteelJoint(
                    type: .revolute, parent: 0, child: 1,
                    parentAnchor: Transform(
                        position: F3(0.21, -0.32, 0.14), rotation: Quat(angle: -0.2, axis: F3(0, 1, 0))),
                    axis: F3(0, 0, 1)),
            ])
        let fixed = SteelArticulation(
            bodies: [body], joints: [SteelJoint(type: .revolute, parent: -1, child: 0, axis: F3(1, 0, 0))])
        let kinetic = SteelArticulation(
            bodies: [body, body],
            joints: [
                SteelJoint(type: .revolute, parent: -1, child: 0), SteelJoint(type: .revolute, parent: 0, child: 1),
            ])
        // First and second closures share an articulation or connect two articulations.
        // The third has one stationary world endpoint. Capture all three geometry types.
        let closures = [
            SteelLoopClosure(
                bodyA: 0, bodyB: 1, rA: F3(0.13, 0.09, -0.07), rB: F3(-0.04, 0.21, 0.11), lockRotation: false),
            SteelLoopClosure(
                bodyA: 1, bodyB: 2, rA: F3(0.1, -0.05, 0.07), rB: F3(-0.2, 0.03, 0.09), lockRotation: false,
                hingeAxes: (F3(0, 0, 1), F3(0, 1, 0))),
            SteelLoopClosure(
                bodyA: -1, bodyB: 1, rA: F3(0.1, 0.5, -0.3), rB: F3(0.17, -0.05, 0.13), lockRotation: true,
                restRotation: Quat(angle: -0.15, axis: F3(0, 1, 0))),
        ]
        let active = 8, worlds = 2 * active + 1, h: Float = 0.002
        var model = SteelModel(
            articulations: [floating, fixed, kinetic], worlds: worlds, gravity: .zero, closures: closures)
        model.groundEnabled = false
        let solver = try SteelMetalSolver(model: model, options: SteelOptions())
        var state = SteelState(model: model)
        let coords = model.coordCount / worlds
        for w in 0..<worlds {
            let base = w * coords, d = (w - 1) / 2, shift = w.isMultiple(of: 2) ? -h : h
            var rotation = Quat(angle: 0.47, axis: simd_normalize(F3(1, 2, -1)))
            state.q[base + 7] = 0.43
            state.q[base + 8] = -0.28
            if w > 0 {
                if d < 3 {
                    state.q[base + d] += shift
                } else if d < 6 {
                    var axis = F3.zero
                    axis[d - 3] = 1
                    rotation = Quat(angle: shift, axis: axis) * rotation
                } else {
                    state.q[base + d + 1] += shift
                }
            }
            for i in 0..<4 { state.q[base + 3 + i] = rotation.vector[i] }
        }
        solver.upload(state)
        let tape = try solver.recordConstraintSolution(includingKineticResponse: true) {
            try solver.run(steps: 1, dt: 0.005)
        }
        let pass = try XCTUnwrap(tape.passes.first), geometry = try XCTUnwrap(tape.mass)
        func zero(_ words: Int) throws -> MTLBuffer {
            let b = try XCTUnwrap(solver.device.makeBuffer(length: words * 4, options: .storageModeShared))
            memset(b.contents(), 0, b.length)
            return b
        }
        let rows = pass.rows, stride = solver.rowStride, count = Int(solver.bRowCount.contents().load(as: Int32.self))
        XCTAssertEqual(count, 14)
        let jac = solver.bRowJ.contents().assumingMemoryBound(to: Float.self)
        let gaps = solver.bRowPhi.contents().assumingMemoryBound(to: Float.self)
        for useGap in [false, true] {
            let jbar = try zero(worlds * rows * stride), target = try zero(worlds * rows * 4),
                pose = try zero(model.dofCount)
            let weights = jbar.contents().assumingMemoryBound(to: Float.self)
            let gapsBar = target.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            for r in 0..<count {
                if useGap {
                    gapsBar[r].x = cos(Float(r + 1) * 0.73)
                } else {
                    for k in 0..<stride { weights[r * stride + k] = sin(Float(1 + r * stride + k) * 0.71) }
                }
            }
            let cb = try XCTUnwrap(solver.queue.makeCommandBuffer()),
                enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            try geometry.pullClosures(
                solver, encoder: enc, pass: pass, jacobian: jbar, targets: target, pose: pose, seeds: 1)
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            for d in 0..<active {
                let plus = (1 + 2 * d) * rows, minus = plus + rows
                var fd: Float = 0
                for r in 0..<count {
                    fd += gapsBar[r].x * (gaps[plus + r] - gaps[minus + r]) / (2 * h)
                    for k in 0..<stride {
                        fd +=
                            weights[r * stride + k] * (jac[(plus + r) * stride + k] - jac[(minus + r) * stride + k])
                            / (2 * h)
                    }
                }
                XCTAssertEqual(
                    pose.contents().assumingMemoryBound(to: Float.self)[d], fd, accuracy: 0.0004 + 0.001 * abs(fd),
                    "direction \(d), signed gap \(useGap)")
            }
        }
    }

    func testWarmFrictionBasisTracksTheChangingContactNormal() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .sphere(radius: 0.1), friction: 0.8)
        let art = SteelArticulation(bodies: [body], joints: [.init(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: F3(2, 0.5, -9.81))
        model.contactBodyOfShape = [0, -1]
        model.contactPatchLeaves = [
            .init(center: .zero, radius: 0.1, dynamicFriction: 0.8),
            .init(center: .zero, radius: 1e6, dynamicFriction: 0.8),
        ]
        let dt: Float = 0.005, h: Float = 0.001
        let normal = simd_normalize(F3(0.18, 0.10, 1))
        let tilt = simd_normalize(simd_cross(normal, F3(1, 0.4, 0)))
        func stream(_ n: F3) -> RigidContactStream {
            var contacts = RigidContactStream(capacity: 1)
            contacts.append(
                .init(
                    shapeA: 0, shapeB: 1, worldIndex: 0, feature: 0,
                    pointA: F3(0, 0, -0.1), thicknessA: 0, pointB: .zero, thicknessB: 0,
                    normal: -n, friction: 0.8), material: .init(restitution: 0, staticFriction: 0.8))
            return contacts
        }
        for beta: Float in [0, 0.2] {
            func sample(_ change: Float, turn: Float = 0) throws -> (Float, Float, Float) {
                var options = SteelOptions.newtonSteel
                options.frictionAnchorBeta = beta
                options.iterations = 4
                options.contactWarmStart = true
                options.observables = [.contactForce]
                let solver = try SteelMetalSolver(model: model, options: options, contactStorage: .externalOnly)
                var state = SteelState(model: model)
                state.q[2] = 0.099
                solver.upload(state)
                try solver.run(steps: 1, dt: dt, contacts: stream(simd_normalize(F3(0.12, 0.05, 1))))
                solver.download(into: &state)
                let before = simd_quatf(vector: SIMD4(state.q[3], state.q[4], state.q[5], state.q[6]))
                let rotation = (simd_quatf(angle: turn, axis: normal) * before).vector
                for j in 0..<4 { state.q[3 + j] = rotation[j] }
                solver.upload(state)
                let tape = try solver.recordConstraintSolution(includingKineticResponse: true) {
                    try solver.run(steps: 1, dt: dt, contacts: stream(simd_normalize(normal + change * tilt)))
                }
                let pass = try XCTUnwrap(tape.passes.first)
                XCTAssertEqual(solver.bRowCount.contents().load(as: Int32.self), 3)
                let transfer = try XCTUnwrap(tape.warmTransfer)
                let values = try XCTUnwrap(solver.device.makeBuffer(length: 3 * 96, options: .storageModeShared))
                let seeds = try XCTUnwrap(solver.device.makeBuffer(length: 12, options: .storageModeShared))
                let cmd = try XCTUnwrap(solver.queue.makeCommandBuffer()),
                    blit = try XCTUnwrap(cmd.makeBlitCommandEncoder())
                blit.copy(from: transfer, sourceOffset: 0, to: values, destinationOffset: 0, size: values.length)
                blit.copy(from: pass.inputs[12], sourceOffset: 0, to: seeds, destinationOffset: 0, size: seeds.length)
                blit.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
                XCTAssertNil(cmd.error)
                let fields = values.contents().assumingMemoryBound(to: SIMD4<Float>.self)
                let lambda = seeds.contents().assumingMemoryBound(to: Float.self)
                let bar = fields[6 + 2] - 0.35 * fields[12 + 2]
                let angular = fields[6 + 3] - 0.35 * fields[12 + 3]
                return (
                    lambda[1] - 0.35 * lambda[2], simd_dot(F3(bar.x, bar.y, bar.z), tilt),
                    simd_dot(F3(angular.x, angular.y, angular.z), normal)
                )
            }
            let nominal = try sample(0), plus = try sample(h), minus = try sample(-h)
            let fd = (plus.0 - minus.0) / (2 * h)
            XCTAssertGreaterThan(abs(fd), 1e-5)
            XCTAssertEqual(nominal.1, fd, accuracy: 2e-5)
            let forward = try sample(0, turn: h), backward = try sample(0, turn: -h)
            let spinFD = (forward.0 - backward.0) / (2 * h)
            XCTAssertEqual(nominal.2, spinFD, accuracy: 2e-5)
            if beta > 0 { XCTAssertGreaterThan(abs(spinFD), 1e-5) }
        }
    }

    func testMaterialHistoryThroughAnUnsolvedFrictionPair() throws {
        let ball = SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .sphere(radius: 0.1), friction: 0.8)
        let tree = SteelArticulation(bodies: [ball], joints: [.init(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [tree], worlds: 3, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        var options = SteelOptions.newtonSteel
        options.integrator = SteelOptions().integrator
        options.iterations = 8
        options.velocityIterations = 8
        let solver = try SteelMetalSolver(model: model, options: options)
        let h: Float = 0.00005, dt: Float = 0.005
        var state = SteelState(model: model)
        for w in 0..<3 { state.q[7 * w + 2] = 0.099 }
        var initial = state
        initial.q[7] = h
        initial.q[14] = -h
        // Reset visible state at the two command boundaries, retaining the true
        // warm state. Only material history can convey the starting X perturbation.
        var steps: [SteelConstraintSolutionTape] = []
        func run(record: Bool) throws -> Float {
            for k in 0..<3 {
                solver.upload(k == 0 ? initial : state, resetSolverHistory: k == 0)
                solver.options.contactFrictionGapMax = k == 1 ? -0.01 : .greatestFiniteMagnitude
                if record {
                    steps.append(try solver.recordConstraintSolution(includingKineticResponse: true) {
                        try solver.run(steps: 1, dt: dt)
                    })
                } else {
                    try solver.run(steps: 1, dt: dt)
                }
                XCTAssertEqual(solver.bRowCount.contents().load(as: Int32.self), k == 1 ? 1 : 3)
            }
            let bias = solver.bRowTargetVel.contents().assumingMemoryBound(to: Float.self)
            return (bias[solver.maxRows + 2] - bias[2 * solver.maxRows + 2]) / (2 * h)
        }
        let fd = try run(record: false)
        XCTAssertEqual(abs(fd), options.frictionAnchorBeta / dt, accuracy: 0.001)
        XCTAssertEqual(try run(record: true), fd, accuracy: 0.0001)
        let rows = solver.maxRows * 3
        func zeros(_ words: Int) throws -> MTLBuffer {
            let b = try XCTUnwrap(solver.device.makeBuffer(length: 4 * words, options: .storageModeShared))
            memset(b.contents(), 0, b.length)
            return b
        }
        let target = try zeros(4 * rows), zero = try zeros(4 * rows), j = try zeros(rows * solver.rowStride)
        let q = try zeros(model.dofCount), v = try zeros(model.dofCount)
        target.contents().assumingMemoryBound(to: SIMD4<Float>.self)[2].w = 1
        let cmd = try XCTUnwrap(solver.queue.makeCommandBuffer()), enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        var history: MTLBuffer?
        for k in [2, 1] {
            history = try XCTUnwrap(steps[k].mass).transferAnchorHistory(
                solver, encoder: enc, pass: try XCTUnwrap(steps[k].passes.first), old: try XCTUnwrap(steps[k - 1].passes.first),
                earlier: steps[k - 1].mass, targets: k == 2 ? target : zero, future: history)
        }
        try XCTUnwrap(steps[0].mass).pullContacts(
            solver, encoder: enc, pass: try XCTUnwrap(steps[0].passes.first), jacobian: j,
            targets: zero, pose: q, speed: v, seeds: 1, stored: try XCTUnwrap(history))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertNil(cmd.error)
        XCTAssertEqual(q.contents().load(as: Float.self), fd, accuracy: 0.001)
    }

    func testSupportEdgeAnchorFollowsBothWitnessesDuringYaw() throws {
        // A rectangular sole has four surface witnesses but applies its two
        // tangential forces at the centers of its short edges.
        let body = SteelBody(mass: 1, inertia: F3(0.03, 0.04, 0.05), shape: .box(F3(0.15, 0.05, 0.04)), friction: 0.7)
        let tree = SteelArticulation(bodies: [body], joints: [.init(type: .free, parent: -1, child: 0)])
        var model = SteelModel(articulations: [tree], worlds: 3, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        var options = SteelOptions.newtonSteel
        options.integrator = SteelOptions().integrator
        options.iterations = 8
        options.velocityIterations = 8
        let solver = try SteelMetalSolver(model: model, options: options)
        var state = SteelState(model: model)
        let h: Float = 0.001, dt: Float = 0.005
        for (w, angle) in [Float(0.27), 0.27 + h, 0.27 - h].enumerated() {
            state.q[w * 7 + 2] = 0.0399
            state.q[w * 7 + 5] = sin(angle / 2)
            state.q[w * 7 + 6] = cos(angle / 2)
        }
        func leftAnchor(_ world: Int) throws -> (location: SIMD4<Float>, surface: SIMD4<Float>, row: Int) {
            let ptr = solver.bFrictionPatches.contents()
                .advanced(by: world * SteelMetalSolver.frictionPatchPairStride)
                .assumingMemoryBound(to: SIMD4<Float>.self)
            for slot in 0..<SteelMetalSolver.slotsPerPair {
                let base = 6 + 7 * slot, meta = unsafeBitCast(ptr[base + 6], to: SIMD4<Int32>.self)
                if meta.x != 0 && meta.z >= 0 && ptr[base + 1].x < 0 {
                    return (ptr[base + 1], ptr[base + 3], Int(meta.z))
                }
            }
            return try XCTUnwrap(nil, "left support edge has no friction row")
        }
        solver.upload(state)
        try solver.run(steps: 1, dt: dt)
        let nominal = try leftAnchor(0), plus = try leftAnchor(1), minus = try leftAnchor(2)
        let fd = (plus.location.x - minus.location.x) / (2 * h)
        XCTAssertEqual(fd, 0.15 * sin(0.27), accuracy: 0.0001)
        XCTAssertGreaterThan(abs(fd - (plus.surface.x - minus.surface.x) / (2 * h)), 0.02)
        solver.upload(state, resetSolverHistory: true)
        let tape = try solver.recordConstraintSolution(includingKineticResponse: true) { try solver.run(steps: 1, dt: dt) }
        XCTAssertEqual(try leftAnchor(0).location, nominal.location)
        let mass = try XCTUnwrap(tape.mass), pass = try XCTUnwrap(tape.passes.first)
        func zeros(_ words: Int) throws -> MTLBuffer {
            let b = try XCTUnwrap(solver.device.makeBuffer(length: 4 * words, options: .storageModeShared))
            memset(b.contents(), 0, b.length)
            return b
        }
        let rows = 3 * pass.rows
        let j = try zeros(rows * solver.rowStride), targets = try zeros(4 * rows), stored = try zeros(7 * 4 * rows)
        let q = try zeros(model.dofCount), v = try zeros(model.dofCount)
        stored.contents().assumingMemoryBound(to: SIMD4<Float>.self)[7 * nominal.row].x = 1
        let cmd = try XCTUnwrap(solver.queue.makeCommandBuffer()), enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        try mass.pullContacts(solver, encoder: enc, pass: pass, jacobian: j, targets: targets, pose: q, speed: v,
                              seeds: 1, stored: stored)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        XCTAssertNil(cmd.error)
        XCTAssertEqual(q.contents().assumingMemoryBound(to: Float.self)[5], fd, accuracy: 0.0001)
    }

    func testMatchedFrictionAnchorTargetDifferentiatesCurrentPose() throws {
        let sphere = SteelBody(mass: 1, inertia: F3(repeating: 0.01), shape: .sphere(radius: 0.1), friction: 0.8)
        let slider = SteelArticulation(
            bodies: [SteelBody(mass: 0.1, inertia: F3(repeating: 0.01)), sphere],
            joints: [
                SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0)),
                SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(0, 0, 1)),
            ])
        var model = SteelModel(articulations: [slider], worlds: 3, gravity: F3(0, 0, -9.81))
        model.groundEnabled = true
        var options = SteelOptions.newtonSteel
        options.integrator = SteelOptions().integrator
        options.iterations = 8
        options.velocityIterations = 8
        let solver = try SteelMetalSolver(model: model, options: options)
        let dt: Float = 0.005, h: Float = 0.00005
        var state = SteelState(model: model)
        for w in 0..<3 { state.q[2 * w + 1] = 0.099 }
        solver.upload(state)
        try solver.run(steps: 1, dt: dt)
        solver.download(into: &state)
        // All three worlds start with the same material anchor. Only the
        // incoming tangential displacement differs on the recorded step.
        state.q[2] += h
        state.q[4] -= h
        solver.upload(state)
        let tape = try solver.recordConstraintSolution(includingKineticResponse: true) {
            try solver.run(steps: 1, dt: dt)
        }
        let pass = try XCTUnwrap(tape.passes.first), geometry = try XCTUnwrap(tape.mass)
        let rows = pass.rows
        XCTAssertEqual(solver.bRowCount.contents().load(as: Int32.self), 3)
        func zeros(_ words: Int) throws -> MTLBuffer {
            let b = try XCTUnwrap(solver.device.makeBuffer(length: 4 * words, options: .storageModeShared))
            memset(b.contents(), 0, b.length)
            return b
        }
        let j = try zeros(3 * rows * solver.rowStride), targets = try zeros(3 * rows * 4)
        let q = try zeros(model.dofCount), v = try zeros(model.dofCount)
        // For a plane with +Z normal, the second friction row is along X.
        let row = 2
        targets.contents().assumingMemoryBound(to: SIMD4<Float>.self)[row].w = 1
        let cb = try XCTUnwrap(solver.queue.makeCommandBuffer()), enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        try geometry.pullContacts(
            solver, encoder: enc, pass: pass, jacobian: j, targets: targets,
            pose: q, speed: v, seeds: 1)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
        let bias = solver.bRowTargetVel.contents().assumingMemoryBound(to: Float.self)
        let fd = (bias[rows + row] - bias[2 * rows + row]) / (2 * h)
        XCTAssertEqual(abs(fd), options.frictionAnchorBeta / dt, accuracy: 0.001)
        XCTAssertEqual(q.contents().load(as: Float.self), fd, accuracy: 0.001)
    }

    func testConstrainedKineticPoseAtSphereContacts() throws {
        let dt: Float = 0.005, h: Float = 0.0001
        let box: SteelShape = .box(F3(0.07, 0.045, 0.07))
        let cases: [(SteelShape, F3, Float, Bool)] = [
            (.none, .zero, 0, false), (.none, .zero, 0.55, false),
            (.sphere(radius: 0.09), F3(0.43, 0.012, -0.087), 0.35, false),
            (box, F3(0.43, 0.01, -0.064), 0.35, false),  // face
            (box, F3(0.335, 0.01, -0.055), 0.35, false),  // edge
            (box, F3(0.335, -0.07, -0.055), 0.35, false),  // vertex
            (box, F3(0.34, -0.07, -0.055), 0.35, true),  // the moving endpoint carries the support frame
        ]
        for (shape, position, friction, movingBox) in cases {
            let plane = shape == .none
            let roots = SteelArticulation(
                bodies: [
                    SteelBody(mass: 1.1, inertia: F3(0.02, 0.04, 0.08), com: F3(0.07, -0.02, 0.04)),
                    SteelBody(
                        mass: 0.7, inertia: F3(0.01, 0.02, 0.03), com: F3(0.02, -0.015, 0.04),
                        shape: movingBox ? shape : .sphere(radius: 0.12), friction: friction),
                ],
                joints: [
                    SteelJoint(
                        type: .revolute, parent: -1, child: 0,
                        parentAnchor: Transform(position: F3(0, 0, 0.28), rotation: Quat(real: 1, imag: .zero)),
                        axis: F3(0, 1, 0), armature: 0.015),
                    SteelJoint(
                        type: .revolute, parent: 0, child: 1,
                        parentAnchor: Transform(position: F3(0.32, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                        childAnchor: Transform(position: F3(-0.15, 0, 0), rotation: Quat(real: 1, imag: .zero)),
                        axis: F3(0, 1, 0), armature: 0.009),
                ])
            let obstacle = SteelArticulation(
                bodies: [
                    SteelBody(
                        mass: 0, inertia: .zero, shape: movingBox ? .sphere(radius: 0.12) : shape, friction: friction)
                ],
                joints: [
                    SteelJoint(
                        type: .fixed, parent: -1, child: 0,
                        parentAnchor: Transform(position: position, rotation: Quat(angle: 0.06, axis: F3(0, 0, 1)))
                    )
                ])
            var model = SteelModel(articulations: plane ? [roots] : [roots, obstacle], worlds: 5, gravity: .zero)
            model.groundEnabled = plane
            var options = SteelOptions.newtonSteel
            options.integrator = SteelOptions().integrator
            options.iterations = 8
            // Resolve the terminal velocity reference independently of the
            // finite residual left by the production iteration budget.
            options.velocityIterations = 64
            options.nesterovMomentum = true
            let solver = try SteelMetalSolver(model: model, options: options)
            var state = SteelState(model: model)
            for w in 0..<5 {
                state.q[2 * w] = 0.39; state.q[2 * w + 1] = -0.08
                state.qd[2 * w] = 0.8; state.qd[2 * w + 1] = -0.3
                if w > 0 { state.q[2 * w + (w - 1) / 2] += w.isMultiple(of: 2) ? -h : h }
            }
            solver.upload(state)
            try solver.run(steps: 1, dt: dt)
            var ordinary = state
            solver.download(into: &ordinary)
            solver.upload(state, resetSolverHistory: true)
            let tape = try solver.recordConstraintSolution(includingKineticResponse: true) {
                try solver.run(steps: 1, dt: dt)
            }
            solver.download(into: &state)
            XCTAssertEqual(state.q, ordinary.q)
            XCTAssertEqual(state.qd, ordinary.qd)
            XCTAssertGreaterThan(solver.bRowCount.contents().load(as: Int32.self), 0)
            let total = model.dofCount
            func seed(_ pos: Bool) throws -> MTLBuffer {
                var x = Array(repeating: Float.zero, count: 2 * total)
                x[pos ? 0 : total] = 0.7; x[(pos ? 0 : total) + 1] = -0.3
                return try XCTUnwrap(
                    solver.device.makeBuffer(bytes: x, length: 4 * x.count, options: .storageModeShared))
            }
            let cb = try XCTUnwrap(solver.queue.makeCommandBuffer()),
                enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
            let motion = try tape.encodeMotionPullback(
                solver, encoder: enc, poseSeed: seed(true), speedSeed: seed(false), seeds: 2)
            let controls = try tape.encodeActuationPullback(solver, encoder: enc, motion: motion, seeds: 2)
            try tape.accumulateKickPullback(solver, encoder: enc, motion: motion, controls: controls, seeds: 2)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error)
            let branch = try XCTUnwrap(tape.terminalWarmRejection).contents().assumingMemoryBound(to: Int32.self)
            for w in 1..<5 {
                XCTAssertEqual(branch[0], branch[w], "finite differences must stay on the same warm-start branch")
            }
            for (out, values) in [ordinary.q, ordinary.qd].enumerated() {
                for d in 0..<2 {
                    let plus = 2 * (1 + 2 * d), minus = plus + 2
                    let fd =
                        (0.7 * (values[plus] - values[minus]) - 0.3 * (values[plus + 1] - values[minus + 1])) / (2 * h)
                    let ad = motion.directPose.contents().assumingMemoryBound(to: Float.self)[out * total + d]
                    XCTAssertEqual(
                        ad, fd, accuracy: 0.0008 + 0.004 * abs(fd),
                        "support \(shape) at \(position), friction \(friction), output \(out), pose \(d)")
                }
            }
        }
    }

    func testRecordedFinalImpulsesPreserveTheOrdinaryStep() throws {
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
        let tape = try recorded.recordConstraintSolution {
            try recorded.run(steps: 1, dt: 0.005)
        }
        var expected = initial, actual = initial
        ordinary.download(into: &expected)
        recorded.download(into: &actual)
        XCTAssertEqual(actual.q, expected.q)
        XCTAssertEqual(actual.qd, expected.qd)
        let pass = try XCTUnwrap(tape.passes.first)
        let live = recorded.bRowLambda.contents().assumingMemoryBound(to: Float.self)
        let result = try XCTUnwrap(pass.result)
        let copy = try XCTUnwrap(recorded.device.makeBuffer(length: result.length, options: .storageModeShared))
        let command = try XCTUnwrap(recorded.queue.makeCommandBuffer())
        let blit = try XCTUnwrap(command.makeBlitCommandEncoder())
        blit.copy(from: result, sourceOffset: 0, to: copy, destinationOffset: 0, size: result.length)
        blit.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertNil(command.error)
        let final = copy.contents().assumingMemoryBound(to: Float.self)
        for world in 0..<2 {
            XCTAssertGreaterThan(final[world * pass.rows], 0)
            XCTAssertEqual(final[world * pass.rows], live[world * pass.rows])
        }
    }

    func testSettledStackMatchesOrdinarySteps() throws {
        let masses: [Float] = [1, 1, 10, 30]
        let bodies = masses.map { mass in
            let body = SteelBody(mass: mass, inertia: F3(repeating: 0.1), shape: .sphere(radius: 0.05), friction: 0)
            let joint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1), armature: 0)
            return SteelArticulation(bodies: [body], joints: [joint])
        }
        let worlds = 9, n = masses.count
        let model = SteelModel(articulations: bodies, worlds: worlds)
        var options = SteelOptions.newtonSteel
        // A 30:1 stack at the normal step budget still has residual velocity.
        // Use a converged reference here to isolate the equilibrium derivative.
        options.iterations = 128
        options.velocityIterations = 0
        options.nesterovMomentum = true
        var initial = SteelState(model: model)
        let dt: Float = 0.005, perturbation: Float = 0.1
        for w in 0..<worlds {
            for d in 0..<n { initial.q[w * n + d] = 0.05 + 0.1 * Float(d) }
        }
        // Changing provisioned capacity must leave populated row derivatives unchanged.
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for rows in [32, device.maxThreadgroupMemoryLength / 16 + 1] {
            let capacity = SteelCapacity(maxRowsPerWorld: rows, maxContactPairsPerWorld: 32)
            let solver = try SteelMetalSolver(model: model, options: options, capacity: capacity, device: device)
            solver.upload(initial)
            try solver.run(steps: 1, dt: dt)
            var state = initial
            for d in 0..<n {
                state.appliedTau[(2 * d + 1) * n + d] = perturbation
                state.appliedTau[(2 * d + 2) * n + d] = -perturbation
            }
            solver.uploadControls(state)
            let tape = try solver.recordConstraintSolution { try solver.run(steps: 1, dt: dt) }
            solver.download(into: &state)
            let pass = try XCTUnwrap(tape.passes.first)
            XCTAssertLessThan(state.qd.prefix(n).map(abs).max() ?? .infinity, 3e-6)
            for out in 0..<n {
                let v = try velocityPullback(pass, solver: solver, output: out)
                for input in 0..<n {
                    let fd =
                        (state.qd[(2 * input + 1) * n + out] - state.qd[(2 * input + 2) * n + out]) / (2 * perturbation)
                    XCTAssertEqual(v[input] * dt / masses[input], fd, accuracy: 1e-6, "output \(out), force \(input)")
                }
            }
        }
    }

    // For affine scalar sliders d(gap)/dq is exactly the generated J and mass is
    // constant. This isolates the complete position/terminal solve, including the
    // targets and warm impulse shared by the passes, against ordinary simulation.
    private func checkAffineStep(
        model: SteelModel, initial: SteelState, options: SteelOptions, step: Float,
        output: Int, widths: [Float]
    ) throws -> SteelState {
        let solver = try SteelMetalSolver(model: model, options: options)
        let worlds = model.worldCount, n = model.dofCount / worlds
        XCTAssertEqual(worlds, 1 + 6 * n)
        var state = initial
        for j in 0..<(3 * n) {
            for side in 0..<2 {
                let w = 1 + 2 * j + side, i = w * n + j % n
                let delta = (side == 0 ? 1 : -1) * widths[j / n]
                switch j / n {
                case 0: state.q[i] += delta
                case 1: state.qd[i] += delta
                default: state.appliedTau[i] += delta
                }
            }
        }
        var ordinary = state
        solver.upload(state, resetSolverHistory: true)
        try solver.run(steps: 1, dt: step)
        solver.download(into: &ordinary)
        solver.upload(state, resetSolverHistory: true)
        let tape = try solver.recordConstraintSolution { try solver.run(steps: 1, dt: step) }
        solver.download(into: &state)
        XCTAssertEqual(state.q, ordinary.q)
        XCTAssertEqual(state.qd, ordinary.qd)
        let pass = try XCTUnwrap(tape.passes.first)
        XCTAssertEqual(pass.params.velocityPass, 0)
        XCTAssertGreaterThan(solver.bRowCount.contents().load(as: Int32.self), 0)
        let count = Int(solver.bRowCount.contents().load(as: Int32.self))
        let stride = solver.rowStride, capacity = worlds * pass.rows
        let meta = solver.bRowBlockMeta.contents().assumingMemoryBound(to: Int32.self)
        let jacobian = solver.bRowJ.contents().assumingMemoryBound(to: Float.self)
        func zero(_ words: Int) throws -> MTLBuffer {
            let b = try XCTUnwrap(solver.device.makeBuffer(length: words * 4, options: .storageModeShared))
            memset(b.contents(), 0, b.length)
            return b
        }
        for position in [true, false] {
            let velocity = try zero(worlds * n), impulses = try zero(capacity), rhs = try zero(capacity)
            let inputs = try zero(4 * capacity), status = try zero(worlds)
            let v = velocity.contents().assumingMemoryBound(to: Float.self)
            if !position { v[output] = 1 }
            var incoming: [MTLBuffer] = []
            for phase in tape.passes.reversed() {
                // q1 uses the position velocity, before the terminal relaxation.
                if position && phase.params.velocityPass == 0 { v[output] += step }
                let start = try zero(worlds * n)
                incoming.append(start)
                let command = try XCTUnwrap(solver.queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
                try phase.encodePullback(
                    solver: solver, encoder: encoder, velocity: velocity, impulse: impulses, rhs: rhs,
                    status: status, incoming: start)
                try phase.encodeTargetPullback(solver: solver, encoder: encoder, rhs: rhs, rowInputs: inputs)
                encoder.endEncoding()
                command.commit()
                command.waitUntilCompleted()
                XCTAssertNil(command.error)
                XCTAssertEqual(status.contents().load(as: Int32.self), 0)
            }
            let rowBar = inputs.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            for d in 0..<n {
                var q: Float = position && d == output ? 1 : 0
                var vin = incoming.reduce(Float.zero) { $0 + $1.contents().assumingMemoryBound(to: Float.self)[d] }
                var forceVelocity = v[d]
                for row in 0..<count {
                    for slot in 0..<2 {
                        let start = Int(meta[8 * row + 2 * slot]), width = Int(meta[8 * row + 2 * slot + 1])
                        guard start <= d, d - start < width else { continue }
                        let J = jacobian[stride * row + slot * (stride / 2) + d - start]
                        q += J * rowBar[row].x
                        vin += J * rowBar[row].y
                        forceVelocity += J * rowBar[row].z
                    }
                }
                let art = Int(model.jointArticulation[Int(model.dofJoint[d])])
                let l = solver.bL.contents().assumingMemoryBound(to: Float.self)[Int(solver.artLStartHost[art])]
                let derivatives = [q, vin + forceVelocity, step * forceVelocity / (l * l)]
                let actual = position ? ordinary.q : ordinary.qd
                for channel in 0..<3 {
                    let world = 1 + 2 * (channel * n + d)
                    let fd = (actual[world * n + output] - actual[(world + 1) * n + output]) / (2 * widths[channel])
                    XCTAssertEqual(derivatives[channel], fd, accuracy: max(3e-4, abs(fd) * 0.003),
                                   "position=\(position) channel=\(channel) coordinate=\(d)")
                }
            }
        }
        return ordinary
    }

    func testWeldTransfersPoseVelocityAndForceThroughBothPasses() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .none)
        let joint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0), armature: 0)
        let moving = SteelArticulation(bodies: [body], joints: [joint])
        let weld = SteelLoopClosure(bodyA: 0, bodyB: 1, rA: .zero, rB: .zero, lockRotation: true)
        var model = SteelModel(articulations: [moving, moving], worlds: 13, gravity: .zero, closures: [weld])
        model.groundEnabled = false
        var options = SteelOptions.newtonSteel
        options.iterations = 8
        options.nesterovMomentum = true
        for terminal in [0, 8] {
            options.velocityIterations = terminal
            let result = try checkAffineStep(model: model, initial: SteelState(model: model), options: options,
                                             step: 0.01, output: 1, widths: [0.0002, 0.002, 0.1])
            // Input velocity of the first slider couples to the second in either solve configuration.
            let fd = (result.qd[2 * 5 + 1] - result.qd[2 * 6 + 1]) / 0.004
            XCTAssertGreaterThan(fd, 0.45)
        }
    }

    func testImpactArrivalSeparatesDisplacementFromTerminalVelocity() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1), shape: .sphere(radius: 0.05),
                             friction: 0, restitution: 0.65)
        let joint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1), armature: 0)
        let moving = SteelArticulation(bodies: [body], joints: [joint])
        var model = SteelModel(articulations: [moving], worlds: 7, gravity: F3(0, 0, -10))
        model.groundRestitution = 0.65
        var options = SteelOptions()
        options.iterations = 8
        options.velocityIterations = 8
        options.nesterovMomentum = true
        var initial = SteelState(model: model)
        for i in initial.q.indices {
            initial.q[i] = 0.053
            initial.qd[i] = -1.7
        }
        let result = try checkAffineStep(model: model, initial: initial, options: options, step: 0.005,
                                         output: 0, widths: [0.0001, 0.003, 0.2])
        XCTAssertGreaterThan(result.qd[0], 0.9)
        XCTAssertGreaterThan(result.q[0], 0.05)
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
        let tape = try solver.recordConstraintSolution { try solver.run(steps: 1, dt: dt) }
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
        let tape = try solver.recordConstraintSolution { try solver.run(steps: 1, dt: dt) }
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
            let tape = try solver.recordConstraintSolution { try solver.run(steps: 1, dt: dt, contacts: contacts) }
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

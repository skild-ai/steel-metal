// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import simd
import XCTest
@testable import Solver

final class SteelConstraintSweepTapeTests: XCTestCase {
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
        let tape = try solver.recordConstraintSweeps(includingKineticResponse:true) {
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
            let tape = try recorded.recordConstraintSweeps(includingKineticResponse: true) {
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
        let tape = try solver.recordConstraintSweeps(includingKineticResponse: true) {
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
        _ pass: SteelConstraintSweepTape.Pass, solver: SteelMetalSolver, output: Int, world: Int = 0,
        includeIncoming: Bool = false, response: MTLBuffer? = nil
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
            incoming: incoming, response: response)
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
            let tape = try solver.recordConstraintSweeps { try solver.run(steps: 1, dt: dt) }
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
        var initial = SteelState(model: model)
        let dt: Float = 0.005, perturbation: Float = 0.1
        for w in 0..<worlds {
            for d in 0..<n { initial.q[w * n + d] = 0.05 + 0.1 * Float(d) }
        }
        // Exercise both on-chip adjoints and the device-memory fallback against
        // the same ordinary forward perturbations and a populated warm start.
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for rows in [32, device.maxThreadgroupMemoryLength / 16 + 1] {
            let capacity = SteelCapacity(maxRowsPerWorld: rows, maxContactPairsPerWorld: 32)
            let solver = try SteelMetalSolver(model: model, options: options, capacity: capacity, device: device)
            if solver.serialWorldDofs == 0 { XCTAssertEqual(solver.sweepThreadgroupBytes > 0, rows == 32) }
            solver.upload(initial)
            try solver.run(steps: 1, dt: dt)
            var state = initial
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
        let tape = try solver.recordConstraintSweeps { try solver.run(steps: 1, dt: step) }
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

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
@testable import Solver
import simd
import XCTest

/// Live mass, centre-of-mass and inertia-tensor edits (`setBodyMassProperties`). An edit before the
/// first step must give the trajectory of a model compiled with the edited values, bitwise: the
/// values below are exact in single precision, so both paths start from the same floats.
final class SteelMassPropertiesTests: XCTestCase {
    typealias Body = SceneDescription.Body

    /// Off-diagonal tensors: their principal axes are not the authored ones.
    static let tilted = Body(
        name: "body", mass: 2,
        inertia: [
            0.5, 0.0625, -0.03125, 0.0625, 0.375, 0.015625,
            -0.03125, 0.015625, 0.25,
        ],
        centerOfMass: SIMD3(0.125, -0.25, 0.0625))
    static let skewed = Body(
        name: "body", mass: 1.5,
        inertia: [
            0.25, -0.125, 0.0625, -0.125, 0.5, 0.03125,
            0.0625, 0.03125, 0.375,
        ],
        centerOfMass: SIMD3(-0.0625, 0.125, 0.25))
    static let diagonal = Body(name: "body", mass: 1, principalInertia: SIMD3(0.25, 0.25, 0.5))
    static let contactSphere = Body(
        name: "body", mass: 2,
        inertia: [
            0.0078125, 0.0009765625, -0.00048828125, 0.0009765625, 0.005859375,
            0.000244140625, -0.00048828125, 0.000244140625, 0.0048828125,
        ],
        centerOfMass: SIMD3(0.015625, 0.0078125, -0.0078125))

    static func update(_ body: Body) -> SteelMassPropertiesUpdate {
        let m = body.inertia.map(Float.init)
        return SteelMassPropertiesUpdate(
            mass: Float(body.mass), com: SIMD3<Float>(body.centerOfMass),
            inertia: simd_float3x3(rows: [F3(m[0], m[1], m[2]), F3(m[3], m[4], m[5]), F3(m[6], m[7], m[8])]))
    }

    /// A free body at 1 m, tumbling: COM velocity and angular velocity in world axes.
    static func freeBody(
        _ body: Body, gravity: Double = 0, shape: SceneDescription.Geometry? = nil,
        height: Double = 1, worlds: Int = 1
    ) throws -> SceneDescription {
        var d = SceneDescription(name: "free body")
        d.gravity = SIMD3(0, 0, gravity)
        d.bodies = [body]
        d.joints = [.free("root", child: 0, pose: .translation(0, 0, height))]
        d.joints[0].velocity = [0.5, -0.25, 0.125, 1.5, -2, 3]
        if let shape { d.shapes = [.ground(), SceneDescription.Shape(body: 0, geometry: shape)] }
        return worlds == 1 ? d : try d.replicated(worlds: worlds)
    }

    /// Three driven hinges under gravity; `middle` is the second link.
    static func arm(middle: Body, worlds: Int = 1) throws -> SceneDescription {
        var d = SceneDescription(name: "arm")
        let upper = Body(
            name: "upper", mass: 1, principalInertia: SIMD3(0.01, 0.02, 0.02), centerOfMass: SIMD3(0.25, 0, 0))
        let hand = Body(
            name: "hand", mass: 0.5, principalInertia: SIMD3(0.002, 0.004, 0.004), centerOfMass: SIMD3(0.125, 0, 0))
        d.bodies = [upper, middle, hand]
        let axes = [SIMD3<Double>(0, 1, 0), SIMD3(0, 1, 0), SIMD3(1, 0, 0)]
        let targets = [0.5, -0.75, 0.25], gains = [80.0, 40, 10]
        d.joints = (0..<3).map { i in
            var joint = SceneDescription.Joint.revolute(
                "j\(i)", parent: i == 0 ? nil : i - 1, child: i,
                parentFrame: i == 0 ? .translation(0, 0, 1) : .translation(0.5, 0, 0), axis: axes[i])
            joint.dofs[0].drive = .init(stiffness: gains[i], damping: gains[i] / 20, targetPosition: targets[i])
            return joint
        }
        return worlds == 1 ? d : try d.replicated(worlds: worlds)
    }

    static let middle = Body(
        name: "middle", mass: 1, principalInertia: SIMD3(0.01, 0.03, 0.03),
        centerOfMass: SIMD3(0.25, 0, 0))
    static let payload = Body(
        name: "middle", mass: 1.75,
        inertia: [
            0.015625, 0.00390625, -0.001953125, 0.00390625, 0.0390625, 0.0009765625,
            -0.001953125, 0.0009765625, 0.03125,
        ],
        centerOfMass: SIMD3(0.3125, 0.0625, -0.03125))

    func solver(_ compiled: CompiledScene) throws -> SteelResidentSolver {
        XCTAssertNil(compiled.contacts)
        return try SteelResidentSolver(
            model: compiled.model, initialState: compiled.initialState, options: compiled.options,
            capacity: compiled.capacity, configuration: compiled.configuration)
    }

    /// q and qd of every world, then the body poses, after each step.
    func rollout(_ sim: SteelResidentSolver, _ steps: Int, dt: Float = 0.005) throws -> [[Float]] {
        let s = sim.state
        func floats(_ buffer: MTLBuffer, _ count: Int) -> [Float] {
            Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self), count: count))
        }
        return try (0..<steps).map { _ in
            try sim.run(steps: 1, dt: dt)
            return floats(s.coordinates, s.coordinatesPerWorld * s.worldCount)
                + floats(s.velocities, s.dofsPerWorld * s.worldCount)
                + floats(s.bodyRotations, 4 * s.bodiesPerWorld * s.worldCount)
        }
    }

    func largestDifference(_ a: [[Float]], _ b: [[Float]]) -> Float {
        zip(a, b).map { zip($0, $1).map { abs($0 - $1) }.max() ?? 0 }.max() ?? .infinity
    }

    /// Edit `base` to `target` on `link` of every world, then compare with `target` compiled.
    func assertEditMatchesCompiled(
        _ base: SceneDescription, _ target: SceneDescription, link: Int, steps: Int = 120,
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        let compiledBase = try SceneCompiler.compile(base), compiledTarget = try SceneCompiler.compile(target)
        let edited = try solver(compiledBase), reference = try solver(compiledTarget),
            untouched = try solver(compiledBase)
        let perWorld = compiledBase.model.bodyCount / compiledBase.worldCount
        let bodies = (0..<compiledBase.worldCount).map { $0 * perWorld + link }
        let frame = try edited.setBodyMassProperties(
            bodies, Self.update(target.bodies[link]),
            principalRotations: bodies.map { compiledBase.principalRotation[$0] })
        XCTAssertEqual(frame?.vector, compiledTarget.principalRotation[link].vector, file: file, line: line)
        for name in ["bodyMass", "bodyInertia", "bodyCom", "jointXp", "jointXc"] {
            let a = edited.solver.bModel[name]!, b = reference.solver.bModel[name]!
            XCTAssertEqual(
                memcmp(a.contents(), b.contents(), min(a.length, b.length)), 0, "\(name) differs", file: file,
                line: line)
        }
        let trajectory = try rollout(edited, steps)
        let difference = largestDifference(trajectory, try rollout(reference, steps))
        XCTAssertEqual(
            difference, 0, "edited and compiled trajectories differ by \(difference)", file: file, line: line)
        XCTAssertGreaterThan(
            largestDifference(trajectory, try rollout(untouched, steps)), 1e-3, "the edit changes nothing",
            file: file, line: line)
    }

    func testFreeBodyTensorEditMatchesTheCompiledTensor() throws {
        // Into, between and out of rotated principal frames.
        for (from, to) in [(Self.diagonal, Self.tilted), (Self.skewed, Self.tilted), (Self.tilted, Self.diagonal)] {
            try assertEditMatchesCompiled(try Self.freeBody(from), try Self.freeBody(to), link: 0)
        }
    }

    /// Domain randomization edits a body again and again: each turn starts from the frames the
    /// first edit kept, so the hundredth edit gives the compiled model as exactly as the first.
    func testRepeatedTurnsDoNotAccumulateRounding() throws {
        let base = try SceneCompiler.compile(try Self.arm(middle: Self.middle))
        let target = try SceneCompiler.compile(try Self.arm(middle: Self.payload))
        let edited = try solver(base), reference = try solver(target)
        var frame = base.principalRotation[1]
        for k in 0..<100 {
            var body = k % 2 == 0 ? Self.tilted : Self.skewed
            body.centerOfMass = SIMD3(Double(k) / 64, 0, 0)
            frame = try XCTUnwrap(edited.setBodyMassProperties([1], Self.update(body), principalRotations: [frame]))
        }
        try edited.setBodyMassProperties([1], Self.update(Self.payload), principalRotations: [frame])
        for name in ["bodyMass", "bodyInertia", "bodyCom", "jointXp", "jointXc"] {
            let a = edited.solver.bModel[name]!, b = reference.solver.bModel[name]!
            XCTAssertEqual(memcmp(a.contents(), b.contents(), min(a.length, b.length)), 0, "\(name) differs")
        }
        XCTAssertEqual(largestDifference(try rollout(edited, 60), try rollout(reference, 60)), 0)
    }

    func testDrivenArmPayloadEditMatchesTheCompiledArm() throws {
        try assertEditMatchesCompiled(
            try Self.arm(middle: Self.middle, worlds: 2), try Self.arm(middle: Self.payload, worlds: 2), link: 1)
    }

    func testContactEditsMatchTheCompiledBody() throws {
        // A sphere's frame may turn; a box keeps its axes while its mass, moments and COM change.
        let sphere = Self.contactSphere
        let ball = Body(name: "body", mass: 1, principalInertia: SIMD3(0.004, 0.005, 0.006))
        try assertEditMatchesCompiled(
            try Self.freeBody(ball, gravity: -9.81, shape: .sphere(radius: 0.1), height: 0.3),
            try Self.freeBody(sphere, gravity: -9.81, shape: .sphere(radius: 0.1), height: 0.3), link: 0, steps: 200)
        let block = Body(name: "body", mass: 1, principalInertia: SIMD3(0.01, 0.02, 0.03))
        let loaded = Body(
            name: "body", mass: 2.5, principalInertia: SIMD3(0.015625, 0.03125, 0.0390625),
            centerOfMass: SIMD3(0.03125, -0.015625, 0.0078125))
        let box = SceneDescription.Geometry.box(halfExtents: SIMD3(0.1, 0.15, 0.05))
        try assertEditMatchesCompiled(
            try Self.freeBody(block, gravity: -9.81, shape: box, height: 0.3),
            try Self.freeBody(loaded, gravity: -9.81, shape: box, height: 0.3), link: 0, steps: 200)
    }

    /// A turned frame invalidates all contact history of the body: after a mid-run edit, a sphere
    /// resting on the ground and one rolling on it continue exactly as the compiled sphere does
    /// from the same state with no history. The small turn keeps a stale witness within reach of
    /// its re-anchoring distance.
    func testMidRunFrameTurnClearsTheContactHistoryOfTheBody() throws {
        let ball = Body(name: "body", mass: 1, principalInertia: SIMD3(0.00390625, 0.0048828125, 0.005859375))
        var nudged = ball
        nudged.inertia[2] = 0.0000152587890625
        nudged.inertia[6] = nudged.inertia[2]
        for target in [Self.contactSphere, nudged] {
            for (options, velocity) in [
                (SceneDescription.Solver.defaultOptions, [0.0, 0, 0, 0, 0, 0]),
                (.newtonSteel, [0.0, 0, 0, 0, 0, 0]),
                (.newtonSteel, [0.5, 0, 0, 0, 5, 0]),
            ] {
                func scene(_ body: Body) throws -> SceneDescription {
                    var d = try Self.freeBody(body, gravity: -9.81, shape: .sphere(radius: 0.1), height: 0.1)
                    d.joints[0].velocity = velocity
                    d.solver.options = options
                    return d
                }
                let base = try SceneCompiler.compile(try scene(ball)),
                    compiled = try SceneCompiler.compile(try scene(target))
                XCTAssertNotEqual(compiled.principalRotation[0].vector, base.principalRotation[0].vector)
                let edited = try solver(base), reference = try solver(compiled)
                _ = try rollout(edited, 100)
                _ = try rollout(reference, 100)
                try edited.setBodyMassProperties([0], Self.update(target))
                let s = edited.state
                func floats(_ buffer: MTLBuffer, _ count: Int) -> [Float] {
                    Array(
                        UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self), count: count))
                }
                try reference.writeState(
                    worlds: [0], coordinates: .host(floats(s.coordinates, s.coordinatesPerWorld)),
                    velocities: .host(floats(s.velocities, s.dofsPerWorld)))
                let difference = largestDifference(try rollout(edited, 100), try rollout(reference, 100))
                XCTAssertEqual(
                    difference, 0, "trajectories differ by \(difference) (mass \(target.mass), velocity \(velocity))")
            }
        }
    }

    func testEditingOneWorldLeavesTheOthersBitwiseUnchanged() throws {
        let base = try SceneCompiler.compile(try Self.arm(middle: Self.middle, worlds: 3))
        let target = try SceneCompiler.compile(try Self.arm(middle: Self.payload, worlds: 3))
        let edited = try solver(base), untouched = try solver(base), reference = try solver(target)
        try edited.setBodyMassProperties(
            [3 + 1], Self.update(Self.payload), principalRotations: [base.principalRotation[4]])
        let (a, b, c) = (try rollout(edited, 120), try rollout(untouched, 120), try rollout(reference, 120))
        // Rows hold q (3 per world), qd (3 per world), then rotations (12 per world).
        func world(_ rows: [[Float]], _ w: Int) -> [[Float]] {
            rows.map { Array($0[3 * w..<3 * w + 3] + $0[9 + 3 * w..<12 + 3 * w] + $0[18 + 12 * w..<30 + 12 * w]) }
        }
        for w in [0, 2] {
            XCTAssertEqual(largestDifference(world(a, w), world(b, w)), 0, "world \(w) changed")
        }
        XCTAssertEqual(largestDifference(world(a, 1), world(c, 1)), 0, "world 1 differs from the compiled payload")
        XCTAssertGreaterThan(largestDifference(world(a, 1), world(b, 1)), 1e-3, "the payload changes world 1")
    }

    /// Every rejected update throws before changing the model, the device tables or the state.
    func testInvalidUpdatesThrowAndChangeNothing() throws {
        let compiled = try SceneCompiler.compile(try Self.arm(middle: Self.middle, worlds: 2))
        let sim = try solver(compiled), untouched = try solver(compiled)
        let identity = Quat(real: 1, imag: .zero)
        func tensor(_ rows: [F3]) -> simd_float3x3 { simd_float3x3(rows: rows) }
        let invalid: [([Int], SteelMassPropertiesUpdate)] = [
            ([1], SteelMassPropertiesUpdate()),
            ([1], .init(mass: 0)), ([1], .init(mass: -1)), ([1], .init(mass: .nan)), ([1], .init(mass: .infinity)),
            ([1], .init(com: F3(0, .nan, 0))),
            ([1], .init(inertia: tensor([F3(1, 0, 0), F3(0, .infinity, 0), F3(0, 0, 1)]))),
            ([1], .init(inertia: tensor([F3(1, 0.5, 0), F3(0, 1, 0), F3(0, 0, 1)]))),  // not symmetric
            ([1], .init(inertia: tensor([F3(1, 0, 0), F3(0, -1, 0), F3(0, 0, 1)]))),  // negative moment
            ([1], .init(inertia: tensor([F3(1, 2, 0), F3(2, 1, 0), F3(0, 0, 1)]))),  // indefinite
            ([1], .init(inertia: tensor([F3(0, 0, 0), F3(0, 0, 0), F3(0, 0, 0)]))),
            ([6], .init(mass: 2)), ([-1], .init(mass: 2)), ([1, 1], .init(mass: 2)),
        ]
        let before = sim.solver.model
        for (bodies, update) in invalid {
            XCTAssertThrowsError(
                try sim.setBodyMassProperties(bodies, update, principalRotations: bodies.map { _ in identity }))
        }
        XCTAssertThrowsError(try sim.setBodyMassProperties([1], .init(mass: 2), principalRotations: []))
        XCTAssertEqual(sim.solver.model.bodyMass, before.bodyMass)
        XCTAssertEqual(sim.solver.model.bodyInertia, before.bodyInertia)
        XCTAssertEqual(sim.solver.model.bodyCom, before.bodyCom)
        XCTAssertEqual(sim.solver.model.jointXc, before.jointXc)
        XCTAssertEqual(largestDifference(try rollout(sim, 60), try rollout(untouched, 60)), 0)
    }

    /// Edits the compiled form cannot hold are unsupported, and change nothing either.
    func testUnrepresentableEditsAreUnsupported() throws {
        // A box cannot follow turned principal axes.
        let box = try SceneCompiler.compile(
            try Self.freeBody(
                Body(name: "body", mass: 1, principalInertia: SIMD3(0.01, 0.02, 0.03)), gravity: -9.81,
                shape: .box(halfExtents: SIMD3(0.1, 0.15, 0.05)), height: 0.3))
        let boxSim = try solver(box)
        XCTAssertThrowsError(try boxSim.setBodyMassProperties([0], Self.update(Self.tilted))) { error in
            XCTAssertTrue("\(error)".contains("cannot follow its new principal axes"), "\(error)")
        }
        // A free body with equal moments is integrated differently from one without.
        let free = try SceneCompiler.compile(try Self.freeBody(Self.diagonal))
        let freeSim = try solver(free), untouched = try solver(free)
        let sphereInertia = simd_float3x3(diagonal: F3(repeating: 0.25))
        XCTAssertThrowsError(try freeSim.setBodyMassProperties([0], .init(inertia: sphereInertia))) { error in
            XCTAssertTrue("\(error)".contains("kinetic flow"), "\(error)")
        }
        XCTAssertEqual(largestDifference(try rollout(freeSim, 30), try rollout(untouched, 30)), 0)
    }

    /// Without principal rotations an update is given in the body's current compiled frame. After a
    /// turn that is the new frame, so the saved COM and joint frames must be carried into it: two
    /// such turns in a row keep the physical COM and joint anchor where they were.
    func testDefaultFrameUpdatesKeepTheComAndJointFramesInPlace() throws {
        var d = SceneDescription(name: "hinge")
        d.bodies = [
            Body(name: "link", mass: 1, principalInertia: SIMD3(0.01, 0.02, 0.03), centerOfMass: SIMD3(0.25, 0, 0))
        ]
        d.joints = [.revolute("hinge", parent: nil, child: 0, parentFrame: .translation(0, 0, 1), axis: SIMD3(0, 1, 0))]
        let compiled = try SceneCompiler.compile(d)
        XCTAssertEqual(compiled.principalRotation[0].vector, Quat(real: 1, imag: .zero).vector)
        let sim = try solver(compiled)
        let com = sim.model.bodyCom[0], child = sim.model.jointXc[0]
        let tensor = SteelMassPropertiesUpdate(inertia: Self.update(Self.tilted).inertia)
        var turn = simd_quatd(real: 1, imag: .zero)
        for _ in 0..<2 {
            let frame = try XCTUnwrap(try sim.setBodyMassProperties([0], tensor))
            XCTAssertNotEqual(frame.vector, Quat(real: 1, imag: .zero).vector, "the tensor turns the frame")
            turn = turn * simd_quatd(vector: SIMD4<Double>(frame.vector))
        }
        // `turn` orients the current compiled frame in the original one.
        let movedCom = turn.act(SIMD3<Double>(sim.model.bodyCom[0]))
        let x = sim.model.jointXc[0]
        let movedAnchor = turn.act(SIMD3<Double>(x.position))
        let movedAxes = turn * simd_quatd(vector: SIMD4<Double>(x.rotation.vector))
        XCTAssertLessThan(simd_distance(movedCom, SIMD3<Double>(com)), 1e-6)
        XCTAssertNotEqual(sim.model.bodyCom[0], com)
        XCTAssertLessThan(simd_distance(movedAnchor, SIMD3<Double>(child.position)), 1e-6)
        let original = simd_quatd(vector: SIMD4<Double>(child.rotation.vector)).normalized
        let angle = 2 * acos(min(1, abs(simd_dot(movedAxes.normalized.vector, original.vector))))
        XCTAssertLessThan(angle, 1e-5, "the joint frame turned")
    }

    /// A centre of mass moved along a pendulum lengthens its period as I_pivot / (m g L) predicts.
    func testMovingTheCentreOfMassOutwardLengthensAPendulumPeriod() throws {
        var d = SceneDescription(name: "pendulum")
        d.bodies = [
            Body(name: "bob", mass: 1, principalInertia: SIMD3(0.001, 0.001, 0.001), centerOfMass: SIMD3(0.25, 0, 0))
        ]
        d.joints = [.revolute("hinge", parent: nil, child: 0, parentFrame: .translation(0, 0, 1), axis: SIMD3(0, 1, 0))]
        d.joints[0].position = [-0.1 + Double.pi / 2]  // hanging is +pi/2 about y; start 0.1 rad off
        let compiled = try SceneCompiler.compile(try d.replicated(worlds: 2))
        let sim = try solver(compiled)
        try sim.setBodyMassProperties([1], .init(com: F3(0.5, 0, 0)))
        let dt: Float = 0.001
        var crossings: [[Double]] = [[], []], previous: [Float] = [-0.1, -0.1]
        for step in 1...3000 {
            try sim.run(steps: 1, dt: dt)
            let q = sim.state.coordinates.contents().assumingMemoryBound(to: Float.self)
            for w in 0..<2 {
                let angle = q[w] - .pi / 2
                if previous[w] < 0 && angle >= 0 {
                    crossings[w].append(Double(step) * Double(dt) - Double(dt) * Double(angle / (angle - previous[w])))
                }
                previous[w] = angle
            }
        }
        for (w, length) in [(0, 0.25), (1, 0.5)] {
            XCTAssertGreaterThanOrEqual(crossings[w].count, 2)
            let period = (crossings[w].last! - crossings[w].first!) / Double(crossings[w].count - 1)
            let expected = 2 * Double.pi * ((0.001 + length * length) / (9.81 * length)).squareRoot()
            XCTAssertEqual(period, expected, accuracy: 0.01 * expected, "world \(w)")
        }
    }
}

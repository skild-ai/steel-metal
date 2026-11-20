import Metal
import SteelCore
import XCTest
import simd
@testable import SteelMetal

final class SteelSerialConstraintParityTests: XCTestCase {
    private let dt: Float = 0.01

    private func compare(
        _ model: SteelModel, options: SteelOptions, initial: SteelState, steps: Int = 1,
        configuration: SteelSolverConfiguration = .immediate, contacts: RigidContactStream? = nil,
        accuracy: Float = 1e-4
    ) throws -> (state: SteelState, cpu: SteelCPUSolver, metal: SteelMetalSolver) {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "Metal unavailable")
        let storage: SteelContactStorage = contacts == nil ? .compatible : .externalOnly
        let cpu = try SteelCPUSolver(model: model, options: options, configuration: configuration, contactStorage: storage)
        let gpu = try SteelMetalSolver(model: model, options: options, configuration: configuration, contactStorage: storage)
        var a = initial, b = initial
        gpu.upload(initial)
        if let contacts {
            for _ in 0..<steps { try cpu.step(&a, contacts: contacts, dt: dt) }
            try gpu.run(steps: steps, dt: dt, contacts: contacts)
        } else {
            for _ in 0..<steps { try cpu.stepChecked(&a, dt: dt) }
            try gpu.run(steps: steps, dt: dt)
        }
        gpu.download(into: &b)
        for i in a.q.indices { XCTAssertEqual(a.q[i], b.q[i], accuracy: accuracy, "q[\(i)]") }
        for i in a.qd.indices { XCTAssertEqual(a.qd[i], b.qd[i], accuracy: accuracy, "qd[\(i)]") }
        XCTAssertEqual(cpu.rowCapacityUsage.map(\.demanded), gpu.rowCapacityUsage.map(\.demanded))
        return (b, cpu, gpu)
    }

    private func slideChain(
        _ axes: [F3], worlds: Int = 1, closures: [SteelLoopClosure] = [], separateRoots: Bool = false
    ) -> SteelModel {
        let bodies = axes.map { _ in SteelBody(mass: 1, inertia: F3(repeating: 1)) }
        let joints = axes.enumerated().map { i, axis in
            SteelJoint(type: .prismatic, parent: separateRoots ? -1 : Int32(i - 1), child: Int32(i), axis: axis, armature: 0)
        }
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: bodies, joints: joints)],
            worlds: worlds, gravity: .zero, closures: closures, allowWorldRootForest: separateRoots)
        model.groundEnabled = false
        return model
    }

    private func mimic(_ follower: Int, _ leader: Int, offset: Float = 0, scale: Float = 1) -> SteelMimicConstraint {
        SteelMimicConstraint(
            followerDof: follower, leaderDof: leader, followerCoordinate: follower, leaderCoordinate: leader,
            offset: offset, scale: scale)
    }

    func testMimicOffsetNegativeRatioAndReplicas() throws {
        var model = slideChain([F3(1, 0, 0), F3(0, 1, 0)], worlds: 2)
        model.mimicConstraints = [mimic(1, 0, offset: 0.1, scale: -0.5), mimic(3, 2, offset: 0.2, scale: 0.3)]
        var options = SteelOptions.newtonSteel
        options.iterations = 1
        var initial = SteelState(model: model)
        initial.q = [0.2, -0.1, 0.1, 0.4]
        initial.qd = [0.7, 0.5, -0.3, -0.4]
        let result = try compare(model, options: options, initial: initial)
        for term in model.mimicConstraints {
            let f = term.followerDof, l = term.leaderDof
            let error = initial.q[f] - term.offset - term.scale * initial.q[l]
            XCTAssertEqual(result.state.qd[f] - term.scale * result.state.qd[l], -options.beta * error / dt, accuracy: 1e-4)
        }
        XCTAssertEqual(result.metal.rowCapacityUsage.map(\.emitted), [1, 1])
    }

    func testWorldHingeAlignsAxesAndPreservesSpin() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let root = SteelJoint(type: .free, parent: -1, child: 0, armature: 0)
        let axis = F3(0, 0, 1)
        let closure = SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: false, hingeAxes: (axis, axis))
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: [body], joints: [root])], worlds: 1, gravity: .zero,
            closures: [closure])
        model.groundEnabled = false
        var initial = SteelState(model: model)
        let tilt = Quat(angle: 0.35, axis: F3(0, 1, 0))
        initial.q = [0.02, -0.03, 0.04, tilt.imag.x, tilt.imag.y, tilt.imag.z, tilt.real]
        initial.qd[5] = 1
        var options = SteelOptions.newtonSteel
        options.iterations = 4
        options.angularDamping = 0
        let result = try compare(model, options: options, initial: initial, steps: 60, accuracy: 5e-4)
        let bodyState = result.cpu.worldBodyStates(result.state)[0]
        XCTAssertLessThan(simd_length(bodyState.pose.position), 1e-4)
        XCTAssertGreaterThan(simd_dot(bodyState.pose.rotation.act(axis), axis), 0.9999)
        XCTAssertEqual(bodyState.angularVelocity.z, 1, accuracy: 2e-4)
        XCTAssertEqual(result.metal.rowCapacityUsage[0].emitted, 5)
    }

    func testSameArticulationPropagationUsesExactCrossResponse() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let x = F3(1, 0, 0)
        let root = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: x, armature: 0)
        let slide = SteelJoint(type: .prismatic, parent: 0, child: 1, axis: x, armature: 0)
        let chain = SteelArticulation(bodies: [body, body], joints: [root, slide])
        let fixed = SteelArticulation(bodies: [body], joints: [SteelJoint(type: .fixed, parent: -1, child: 0)])
        let separate = SteelArticulation(bodies: [body], joints: [root])
        // Fixed-only trees deliberately separate the active articulation indices.
        var model = SteelModel(articulations: [chain, fixed, fixed, fixed, fixed, separate], worlds: 1, gravity: .zero)
        model.contactBodyOfShape = [0, 1, 6, -1]
        var initial = SteelState(model: model)
        initial.qd = [0.5, -1, -0.8]
        var contacts = RigidContactStream(capacity: 2)
        for (a, b, normal) in [(0, 1, x), (2, 3, -x)] {
            contacts.append(
                RigidContactRecord(
                    shapeA: Int32(a), shapeB: Int32(b), worldIndex: 0, pointA: .zero, thicknessA: 0,
                    pointB: .zero, thicknessB: 0, normal: normal, friction: 0),
                material: RigidContactMaterial(restitution: 0))
        }
        var options = SteelOptions.newtonSteel
        options.iterations = 1
        options.frictionEnabled = false
        options.propagationSameArticulationRows = true
        let result = try compare(model, options: options, initial: initial, configuration: .propagation, contacts: contacts)
        XCTAssertTrue(result.cpu.rows[0].isPropagation[0])
        XCTAssertEqual(result.state.qd[0], 0, accuracy: 1e-4)
        XCTAssertEqual(result.state.qd[1], 0, accuracy: 1e-4)
        XCTAssertEqual(result.state.qd[2], 0, accuracy: 1e-4)
    }

    func testNesterovExtrapolatesCoupledRowsAfterTwoSweeps() throws {
        var model = slideChain([F3(1, 0, 0), F3(0, 1, 0), F3(0, 0, 1)])
        model.mimicConstraints = [mimic(1, 0), mimic(2, 1)]
        var initial = SteelState(model: model)
        initial.qd = [1.5, -0.2, 0.7]
        var options = SteelOptions.newtonSteel
        options.iterations = 3
        let baseline = try compare(model, options: options, initial: initial)
        options.nesterovMomentum = true
        let accelerated = try compare(model, options: options, initial: initial)
        let error = { (q: [Float]) in abs(q[1] - q[0]) + abs(q[2] - q[1]) }
        XCTAssertLessThan(error(accelerated.state.qd), error(baseline.state.qd) * 0.9)
        // The three orthogonal slides have masses [3, 2, 1]. This is the independent
        // Newton recurrence on J = [[-1, 1, 0], [0, -1, 1]], with CFM 1e-6.
        // At the start of sweep five the alignment is -2.0482e-5, forcing a restart.
        for (sweeps, expected) in [
            (4, [Float(0.79967998), 0.80032002, 0.80032002]),
            (5, [Float(0.79993600), 0.80006400, 0.80006400]),
        ] {
            options.iterations = sweeps
            let result = try compare(model, options: options, initial: initial)
            for (v, reference) in zip(result.state.qd, expected) {
                XCTAssertEqual(v, reference, accuracy: 3e-6)
            }
        }
    }

    func testBilateralProjectionActsOnPredictorBeforeAnySweep() throws {
        let hinge = SteelLoopClosure(bodyA: 0, bodyB: 2, rA: .zero, rB: .zero, lockRotation: false)
        var model = slideChain([F3(1, 0, 0), F3(0, 1, 0), F3(0, 0, 1)], closures: [hinge])
        model.mimicConstraints = [mimic(1, 0)]
        var initial = SteelState(model: model)
        initial.qd = [1, 2, -1]
        var options = SteelOptions.newtonSteel
        options.iterations = 0
        options.enableBilateralPreelimination = true
        options.bilateralPreeliminationIncludeMimics = false
        let closureOnly = try compare(model, options: options, initial: initial)
        XCTAssertEqual(closureOnly.state.qd[0], 1, accuracy: 1e-5)
        XCTAssertLessThan(abs(closureOnly.state.qd[1]) + abs(closureOnly.state.qd[2]), 0.004)
        options.bilateralPreeliminationIncludeMimics = true
        let combined = try compare(model, options: options, initial: initial)
        XCTAssertLessThan(combined.state.qd.reduce(0) { $0 + abs($1) }, 0.02)
    }
    func testBilateralProjectionCorrectsContactResponse() throws {
        for separateRoots in [false, true] {
            var model = slideChain([F3(1, 0, 0), F3(0, 1, 0)], separateRoots: separateRoots)
            model.mimicConstraints = [mimic(1, 0)]
            model.contactBodyOfShape = [separateRoots ? 0 : 1, -1]
            var initial = SteelState(model: model)
            initial.qd = [-1, -1]
            var contacts = RigidContactStream(capacity: 1)
            contacts.append(
                RigidContactRecord(
                    shapeA: 0, shapeB: 1, worldIndex: 0, pointA: .zero, thicknessA: 0,
                    pointB: .zero, thicknessB: 0, normal: F3(-1, 0, 0), friction: 0),
                material: RigidContactMaterial(restitution: 0))
            var options = SteelOptions.newtonSteel
            options.iterations = 1
            options.frictionEnabled = false
            let original = try compare(model, options: options, initial: initial, contacts: contacts).state
            XCTAssertLessThan(original.qd[1], -0.99)
            options.enableBilateralPreelimination = true
            let projected = try compare(model, options: options, initial: initial, contacts: contacts).state
            XCTAssertLessThan(abs(projected.qd[0]), 1e-4)
            XCTAssertLessThan(abs(projected.qd[1]), 0.005)
        }
    }

    func testCPUMutableProjectionOptionsRejectIncompatibleSchedule() throws {
        var model = slideChain([F3(1, 0, 0), F3(0, 1, 0)])
        model.mimicConstraints = [mimic(1, 0)]
        var state = SteelState(model: model)
        var options = SteelOptions.newtonSteel
        let ordinary = SteelCPUSolver(model: model, options: options)
        ordinary.options.enableBilateralPreelimination = true
        XCTAssertThrowsError(try ordinary.stepChecked(&state, dt: 1 / 240)) { error in
            guard case SteelConfigurationError.unsupported(let reason) = error else {
                return XCTFail("unexpected configuration error \(error)")
            }
            XCTAssertTrue(reason.contains("construction"))
        }
        options.enableBilateralPreelimination = true
        let projected = SteelCPUSolver(model: model, options: options)
        projected.options.velocityIterations = 1
        XCTAssertThrowsError(try projected.stepChecked(&state, dt: 1 / 240)) { error in
            guard case SteelConfigurationError.unsupported(let reason) = error else {
                return XCTFail("unexpected configuration error \(error)")
            }
            XCTAssertTrue(reason.contains("no velocity iterations"))
        }
        projected.options.velocityIterations = 0
        XCTAssertNoThrow(try projected.stepChecked(&state, dt: 1 / 240))
    }

}

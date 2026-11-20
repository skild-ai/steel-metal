import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

final class SteelGeneralJointTests: XCTestCase {
    func testLargeArticulationWithFixedLinksAnd133DOFs() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let joints = [SteelJoint(type: .free, parent: -1, child: 0)] + (1...131).map {
            SteelJoint(type: $0 <= 127 ? .revolute : .fixed, parent: 0, child: Int32($0), armature: 0.5)
        }
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: Array(repeating: body, count: joints.count), joints: joints)],
            worlds: 2, gravity: .zero)
        model.groundEnabled = false
        XCTAssertEqual(model.articulationDofCount, [133, 133])
        model.velocityLimit[132] = 0.04
        var initial = SteelState(model: model)
        initial.appliedTau[132] = 5
        initial.appliedTau[265] = -2.5
        let (expected, actual, solver) = try runMatched(model, initial: initial, steps: 2, dt: 0.01)
        XCTAssertEqual(solver.rowBlockDofs, 256)
        XCTAssertEqual(actual.qd[132], 0.04, accuracy: 0.0001)
        XCTAssertLessThan(actual.qd[265], -0.01)
        compare(actual, expected, tolerance: 0.0001)
    }

    func testMixed256JointArticulation() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let joints = [
            SteelJoint(type: .fixed, parent: -1, child: 0),
            SteelJoint(type: .ball, parent: 0, child: 1)
        ] + (2...254).map {
            SteelJoint(type: .revolute, parent: 0, child: Int32($0))
        } + [SteelJoint(type: .fixed, parent: 0, child: 255)]
        func model(_ joints: [SteelJoint]) -> SteelModel {
            var model = SteelModel(
                articulations: [SteelArticulation(bodies: Array(repeating: body, count: joints.count), joints: joints)],
                worlds: 1, gravity: .zero)
            model.groundEnabled = false
            return model
        }
        let exact = model(joints)
        XCTAssertEqual(exact.jointCount, 256)
        XCTAssertEqual(exact.dofCount, 256)
        var initial = SteelState(model: exact)
        initial.appliedTau[255] = 2
        let (expected, actual, _) = try runMatched(exact, initial: initial, steps: 1, dt: 0.01)
        XCTAssertEqual(actual.qd[255], 0.02, accuracy: 0.0001)
        compare(actual, expected, tolerance: 0.0001)

        // Exercise the default integrator as well as the Newton specialization.
        let native = try SteelMetalSolver(model: exact)
        native.upload(initial)
        try native.run(steps: 1, dt: 0.01)
        var integrated = initial
        native.download(into: &integrated)
        XCTAssertTrue(integrated.q.allSatisfy(\.isFinite))
        XCTAssertEqual(integrated.qd[255], 0.02, accuracy: 0.0001)

        let coloredInput = try ColoredSceneInput(name: "256-joint articulation", model: exact, state: initial,
            options: SteelOptions(), frameDuration: 0.01, substeps: 1)
        let colored = try ColoredSolver(scene: ColoredScenePacker.pack(coloredInput),
            device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try colored.uploadControls(initial)
        try colored.advance(frames: 1, substeps: 1, dt: 0.01)
        var coloredState = initial
        colored.download(into: &coloredState)
        compare(coloredState, expected, tolerance: 0.0001)

    }

    func testDeep300DOFChainAcceleratesAsARigidTranslation() throws {
        let n = 300
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let joints = (0..<n).map { index in
            SteelJoint(type: .prismatic, parent: Int32(index - 1), child: Int32(index),
                       axis: F3(1, 0, 0), armature: 1)
        }
        var model = SteelModel(articulations: [SteelArticulation(bodies: Array(repeating: body, count: n),
            joints: joints)], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var initial = SteelState(model: model)
        // For a unit base acceleration every mass translates together; H * e0 gives
        // the subtree mass at every slider plus the root slider's rotor.
        initial.appliedTau = (0..<n).map { Float(n - $0) }
        initial.appliedTau[0] += 1
        let (cpu, metal, gpu) = try runMatched(model, initial: initial, steps: 2, dt: 0.01)
        XCTAssertEqual(gpu.wideMassFactorCount, 1)
        let input = try ColoredSceneInput(name: "300 sliders", model: model, state: initial,
            options: .newtonSteel, frameDuration: 0.01, substeps: 1)
        let colored = try ColoredSolver(scene: ColoredScenePacker.pack(input),
            device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try colored.uploadControls(initial)
        try colored.advance(frames: 2, substeps: 1, dt: 0.01)
        var result = initial
        colored.download(into: &result)
        for state in [cpu, metal, result] {
            XCTAssertEqual(state.qd[0], 0.02, accuracy: 2e-4)
            XCTAssertLessThan(state.qd.dropFirst().map(abs).max()!, 2e-4)
            XCTAssertEqual(state.q[0], 0.0003, accuracy: 1e-5)
        }
    }

    func testColoredSolveVisitsEveryIndependentTreePastOneThreadgroupWidth() throws {
        let count = 273
        let body = SteelBody(mass: 2, inertia: F3(repeating: 1))
        let joint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0))
        let tree = SteelArticulation(bodies: [body], joints: [joint])
        var model = SteelModel(articulations: Array(repeating: tree, count: count), worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.appliedTau = (0..<count).map { $0 % 2 == 0 ? 4 : -2 }
        let input = try ColoredSceneInput(name: "273 independent sliders", model: model, state: state,
            options: .newtonSteel, frameDuration: 0.01, substeps: 1)
        let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input),
            device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try solver.uploadControls(state)
        try solver.advance(frames: 1, substeps: 1, dt: 0.01)
        solver.download(into: &state)
        for index in 0..<count {
            XCTAssertEqual(state.qd[index], index % 2 == 0 ? 0.02 : -0.01, accuracy: 1e-5)
        }
    }

    func testCooperativeMassFactorAndReuseKeepDeepVelocityLimit() throws {
        let count = 72
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let anchor = Transform(position: F3(0, 0, 0.015), rotation: Quat(real: 1, imag: .zero))
        let joints = (0..<count).map {
            SteelJoint(type: .revolute, parent: Int32($0 - 1), child: Int32($0), parentAnchor: anchor,
                axis: F3(0, 0, 1))
        }
        let art = SteelArticulation(bodies: Array(repeating: body, count: count), joints: joints)
        var model = SteelModel(articulations: [art], worlds: 2, gravity: .zero)
        model.groundEnabled = false
        model.velocityLimit[count - 1] = 0.04
        var initial = SteelState(model: model)
        initial.appliedTau[count - 1] = 5
        initial.appliedTau[2 * count - 1] = -2.5
        let (expected, actual, solver) = try runMatched(model, initial: initial, steps: 3, dt: 0.01) {
            $0.massMatrixInterval = 2
        }
        XCTAssertEqual(solver.wideMassFactorCount, 2)
        XCTAssertEqual(actual.qd[count - 1], 0.04, accuracy: 0.0001)
        XCTAssertLessThan(actual.qd[2 * count - 1], -0.01)
        XCTAssertFalse(solver.rowCapacityUsage.contains(where: \.overflowed))
        compare(actual, expected, tolerance: 0.0002)
    }

    func testLiveD6AngularDirectionsAgreeWithPinnedTorqueResponse() throws {
        let body = SteelBody(mass: 2, inertia: F3(0.35, 0.56, 0.72))
        let joint = SteelJoint(type: .d6, parent: -1, child: 0, armature: 0.1,
                               d6Axes: [F3(1, 0, 0), F3(0, 1, 0)], d6LinearDofCount: 0)
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [joint])], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        let solver = SteelCPUSolver(model: model, options: .newtonSteel)
        let edits = [(1, F3(0.6, 0.8, 0.2), SIMD2<Float>(0.001192912, 0.003466718)),
                     (0, F3(0.8, -0.3, 0.1), SIMD2<Float>(-0.0004882114, 0.003503092))]
        for (dof, axis, expected) in edits {
            try solver.updateJointDOFs([dof], SteelJointDOFUpdate(axis: axis))
            var state = SteelState(model: model)
            state.q = [0.17, -0.13]
            state.bodyWrenches = [0.6, -0.4, 1, 0.3, 0.7, -0.5]
            try solver.stepChecked(&state, dt: 1/240)
            XCTAssertEqual(state.qd[0], expected.x, accuracy: 2e-6)
            XCTAssertEqual(state.qd[1], expected.y, accuracy: 2e-6)
        }
    }

    func testD6UsesIntrinsicAxesAndPerCoordinateLimitsAndDrives() throws {
        let body = SteelBody(mass: 1, inertia: F3(0.4, 0.6, 0.8), com: F3(0.2, 0.1, 0.3))
        let joint = SteelJoint(
            type: .d6, parent: -1, child: 0,
            d6Axes: [F3(0, 1, 0), F3(1, 0, 0), F3(0, 0, 1)], d6LinearDofCount: 1)
        var model = SteelModel(articulations: [SteelArticulation(bodies: [body], joints: [joint])], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.limitUpper[0] = 0.4
        model.effortLimit[1] = 0.5
        model.targetKe[1] = 15
        model.targetKd[1] = 1
        model.passiveStiffness[2] = 4
        model.springReference[2] = 0.4
        model.velocityLimit[2] = 1.05
        var initial = SteelState(model: model)
        initial.q = [0.39, 0.4, -0.3]
        initial.targetPos[1] = -0.4
        initial.qd = [1, 0.3, 0.9]
        var options = SteelOptions()
        options.integrator = .semiImplicitEuler
        let reference = SteelCPUSolver(model: model, options: options)
        let pose = reference.worldBodyStates(initial)[0].pose
        let expectedRotation = Quat(angle: 0.4, axis: F3(1, 0, 0)) * Quat(angle: -0.3, axis: F3(0, 0, 1))
        XCTAssertEqual(pose.position.y, 0.39, accuracy: 1e-6)
        XCTAssertEqual(abs(simd_dot(pose.rotation.vector, expectedRotation.vector)), 1, accuracy: 1e-6)
        let (expected, actual, _) = try runMatched(model, initial: initial, steps: 12, dt: 0.005)
        XCTAssertLessThanOrEqual(actual.q[0], 0.401)
        XCTAssertGreaterThan(actual.qd[2], initial.qd[2])
        XCTAssertLessThanOrEqual(actual.qd[2], 1.0501)
        compare(actual, expected, tolerance: 0.0002)
    }

    func testDistanceJointBoundsUseAnchorRadiusAndAllowTangentialMotion() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.5))
        let joints = [
            SteelJoint(type: .fixed, parent: -1, child: 0),
            SteelJoint(
                type: .distance, parent: 0, child: 1,
                childAnchor: Transform(position: F3(0, 0, 0.1), rotation: Quat(real: 1, imag: .zero)),
                limitLower: 0.8, limitUpper: 1.2),
        ]
        var model = SteelModel(articulations: [SteelArticulation(bodies: [body, body], joints: joints)], worlds: 2, gravity: .zero)
        model.groundEnabled = false
        var initial = SteelState(model: model)
        initial.q[1] = 1.19
        initial.q[8] = 0.81
        initial.qd[0] = 0.25
        initial.qd[1] = 1
        initial.qd[7] = -1
        let (expected, actual, _) = try runMatched(model, initial: initial, steps: 10, dt: 0.005)
        XCTAssertLessThanOrEqual(simd_length(F3(actual.q[0], actual.q[1], actual.q[2])), 1.201)
        XCTAssertGreaterThanOrEqual(simd_length(F3(actual.q[7], actual.q[8], actual.q[9])), 0.799)
        XCTAssertGreaterThan(actual.q[0], 0.005)
        compare(actual, expected, tolerance: 0.0002)
    }

    func testColoredModelRouteEnforcesDistanceAndPreservesD6Targets() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let distance = SteelJoint(type: .distance, parent: -1, child: 0, limitUpper: 1.2)
        let driven = SteelJoint(
            type: .d6, parent: -1, child: 0, d6Axes: [F3(0, 1, 0), F3(1, 0, 0)], d6LinearDofCount: 1)
        var model = SteelModel(articulations: [
            SteelArticulation(bodies: [body], joints: [distance]),
            SteelArticulation(bodies: [body], joints: [driven]),
        ], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.targetKe[6] = 20
        model.targetKd[7] = 5
        model.effortLimit[7] = 2
        var initial = SteelState(model: model)
        initial.q[1] = 1.19
        initial.qd[1] = 1
        initial.targetPos[6] = 0.5
        initial.targetVel[7] = -0.6
        var options = SteelOptions()
        options.angularDamping = 0
        options.iterations = 8
        let input = try ColoredSceneInput(
            name: "distance and D6", model: model, state: initial,
            options: options, frameDuration: 0.005, substeps: 1)
        XCTAssertEqual(input.initialState.targetPos, initial.targetPos)
        XCTAssertEqual(input.initialState.targetVel, initial.targetVel)
        let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input),
            device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try solver.advance(frames: 12, substeps: 1, dt: 0.005)
        var actual = initial
        solver.download(into: &actual)
        XCTAssertLessThanOrEqual(actual.q[1], 1.201)
        XCTAssertGreaterThan(actual.q[7], 0.01)
        XCTAssertLessThan(actual.q[8], -0.002)
    }

    func testJointFrictionDependsOnUnconstrainedLoad() throws {
        let body = SteelBody(mass: 2, inertia: F3(repeating: 1))
        var joint = SteelJoint(type: .revolute, parent: -1, child: 0, axis: F3(1, 0, 0))
        joint.frictionLoadCoefficient = 0.2
        var model = SteelModel(articulations: [
            SteelArticulation(bodies: [body], joints: [joint])
        ], worlds: 1)
        model.groundEnabled = false
        var initial = SteelState(model: model)
        initial.qd[0] = 0.5
        let (expected, actual, _) = try runMatched(model, initial: initial, steps: 1, dt: 0.01)
        XCTAssertEqual(actual.qd[0], 0.5 - 2 * 9.81 * 0.2 * 0.01, accuracy: 0.0001)
        compare(actual, expected, tolerance: 0.0001)
    }

    func testNewtonPassiveSpringAndDampingAreExplicit() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        var joint = SteelJoint(type: .prismatic, parent: -1, child: 0,
            passiveStiffness: 100, passiveDamping: 10)
        joint.springReference = 1
        var model = SteelModel(articulations: [
            SteelArticulation(bodies: [body], joints: [joint])
        ], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var initial = SteelState(model: model)
        initial.qd[0] = 1
        let (expected, actual, _) = try runMatched(model, initial: initial, steps: 1, dt: 0.1)
        XCTAssertEqual(actual.qd[0], 10, accuracy: 0.0001)
        compare(actual, expected, tolerance: 0.0001)
    }

    func testAugmentedEffortRetainsImplicitTangent() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        var joint = SteelJoint(
            type: .prismatic, parent: -1, child: 0, targetKe: 100, targetKd: 200,
            targetPosition: 10, effortLimit: 0.5)
        joint.clampsExplicitDriveEffort = true
        var model = SteelModel(articulations: [
            SteelArticulation(bodies: [body], joints: [joint])
        ], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        let (expected, actual, _) = try runMatched(model, initial: SteelState(model: model), steps: 1, dt: 0.01)
        XCTAssertEqual(actual.qd[0], 0.005 / 3.01, accuracy: 0.00001)
        compare(actual, expected, tolerance: 0.0001)
    }

    func testBoundedMotorCanStayActiveDuringVelocityRelaxation() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let joint = SteelJoint(type: .prismatic, parent: -1, child: 0,
            targetKe: 1000, targetPosition: 1, effortLimit: 1000, limitUpper: 0)
        var model = SteelModel(articulations: [
            SteelArticulation(bodies: [body], joints: [joint])
        ], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        let initial = SteelState(model: model)
        var velocities: [Float] = []
        for active in [false, true] {
            let (expected, actual, _) = try runMatched(model, initial: initial, steps: 1, dt: 0.01) {
                $0.iterations = 1
                $0.velocityIterations = 1
                $0.impactModel = .steelBias
                $0.activeVelocityDrives = active
            }
            compare(actual, expected, tolerance: 0.0001)
            velocities.append(actual.qd[0])
        }
        XCTAssertGreaterThan(velocities[1] - velocities[0], 0.1)
    }

    func testBodyVelocityRowsAndIndividualDamping() throws {
        var body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        body.maxLinearSpeed = 0.3
        body.maxAngularSpeed = 0.5
        body.linearDamping = 2
        body.angularDamping = 4
        let joint = SteelJoint(type: .free, parent: -1, child: 0)
        var model = SteelModel(articulations: [
            SteelArticulation(bodies: [body], joints: [joint])
        ], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var initial = SteelState(model: model)
        initial.qd = [0.2, -0.9, 0, 0, 0.8, 0]
        for integrator in SteelIntegrator.allCases {
            let (expected, actual, _) = try runMatched(model, initial: initial, steps: 1, dt: 0.01) {
                $0.integrator = integrator
            }
            XCTAssertEqual(actual.qd[0], 0.2 * 0.98, accuracy: 0.0001)
            XCTAssertEqual(actual.qd[1], -0.3 * 0.98, accuracy: 0.0001)
            XCTAssertEqual(actual.qd[4], 0.5 * 0.96, accuracy: 0.0001)
            compare(actual, expected, tolerance: 0.0001)
        }
    }

    func testReleasedScalarDOFRecoversAuthoredRotorInTheCPUReference() throws {
        var body = SteelBody(mass: 2, inertia: F3(repeating: 1))
        body.kinematic = true
        let joint = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(0, 0, 1))
        var model = SteelModel(articulations: [.init(bodies: [body], joints: [joint])], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.armature[0] = 1
        var options = SteelOptions()
        options.integrator = .semiImplicitEuler
        options.massMatrixInterval = 100
        let solver = SteelCPUSolver(model: model, options: options)
        var state = SteelState(model: model)
        state.appliedTau[0] = 3
        try solver.stepChecked(&state, dt: 0.01)
        XCTAssertEqual(state.qd[0], 0, accuracy: 1e-6)
        try solver.setBodyPrescribed([0], prescribed: false)
        try solver.stepChecked(&state, dt: 0.01)
        XCTAssertEqual(state.qd[0], 0.01, accuracy: 1e-6)
        try solver.setBodyPrescribed([0], prescribed: true)
        let frozen = state
        try solver.stepChecked(&state, dt: 0.01)
        XCTAssertEqual(state.q, frozen.q)
        XCTAssertEqual(state.qd, frozen.qd)
    }

    func testPrescribedJointKeepsItsInputWhileTheNeighborAccelerates() throws {
        let axis = F3(1, 0, 0)
        let joints = [SteelJoint(type: .prismatic, parent: -1, child: 0, axis: axis),
                      SteelJoint(type: .prismatic, parent: 0, child: 1, axis: axis)]
        for prescribed in [0, 1] {
            var bodies = [SteelBody](repeating: SteelBody(mass: 1, inertia: F3(repeating: 1)), count: 2)
            bodies[prescribed].kinematic = true
            var model = SteelModel(articulations: [.init(bodies: bodies, joints: joints)], worlds: 1, gravity: .zero)
            model.groundEnabled = false
            var initial = SteelState(model: model)
            initial.q = [0.2, 0.3]
            initial.qd[prescribed] = 0.4
            initial.appliedTau[prescribed] = -50
            initial.appliedTau[1 - prescribed] = 2
            for response in [SteelArticulatedContactResponse.immediate, .propagation] {
                let (cpu, gpu, _) = try runMatched(model, initial: initial, steps: 2, dt: 0.01, response: response)
                for final in [cpu, gpu] {
                    XCTAssertEqual(final.q[prescribed], initial.q[prescribed])
                    XCTAssertEqual(final.qd[prescribed], initial.qd[prescribed])
                    XCTAssertEqual(final.qd[1 - prescribed], prescribed == 0 ? 0.04 : 0.02, accuracy: 1e-6)
                }
            }
        }
    }

    func testPrescribedFreeBodyDrivesContactWithoutTakingImpulse() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 0.02), shape: .sphere(radius: 0.2))
        var prescribed = body
        prescribed.kinematic = true
        let rotation = Quat(real: 1, imag: .zero)
        let wall = SteelJoint(type: .free, parent: -1, child: 0,
            parentAnchor: Transform(position: F3(-0.2, 0, 0), rotation: rotation))
        let driven = SteelJoint(type: .free, parent: -1, child: 0,
            parentAnchor: Transform(position: F3(0.195, 0, 0), rotation: rotation))
        var model = SteelModel(articulations: [
            SteelArticulation(bodies: [prescribed], joints: [wall]),
            SteelArticulation(bodies: [body], joints: [driven]),
        ], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var initial = SteelState(model: model)
        initial.qd[0] = 1
        initial.appliedTau[0] = -100
        for response in [SteelArticulatedContactResponse.immediate, .propagation] {
            let (expected, actual, _) = try runMatched(model, initial: initial, steps: 1, dt: 0.005, response: response)
            XCTAssertEqual(actual.q[0], initial.q[0])
            XCTAssertEqual(actual.qd[0], initial.qd[0])
            XCTAssertGreaterThan(actual.qd[6], 0.95)
            compare(actual, expected, tolerance: 0.0002)
        }
    }

    func testResidentRejectsInvalidDistanceQuaternionWithoutMutation() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let joint = SteelJoint(type: .distance, parent: -1, child: 0)
        var model = SteelModel(articulations: [
            SteelArticulation(bodies: [body], joints: [joint])
        ], worlds: 2, gravity: .zero)
        model.groundEnabled = false
        let initial = SteelState(model: model)
        let solver = try SteelResidentSolver(model: model, initialState: initial)
        XCTAssertThrowsError(try solver.writeState(worlds: [1], coordinates: .host(Array(repeating: 0, count: 7)),
            velocities: nil)) { error in
            XCTAssertTrue(String(describing: error).contains("quaternion"))
        }
        var actual = initial
        try solver.download(into: &actual)
        XCTAssertEqual(actual.q, initial.q)
    }

    func testDepenetrationSpeedUsesTheAuthoredBodyCap() throws {
        var body = SteelBody(mass: 1, inertia: F3(repeating: 0.02), shape: .sphere(radius: 0.25))
        body.maxDepenetrationSpeed = 0.1
        let joint = SteelJoint(type: .free, parent: -1, child: 0,
            parentAnchor: Transform(position: F3(0, 0, 0.1), rotation: Quat(real: 1, imag: .zero)))
        let model = SteelModel(articulations: [
            SteelArticulation(bodies: [body], joints: [joint])
        ], worlds: 1, gravity: .zero)
        let initial = SteelState(model: model)
        let (expected, actual, _) = try runMatched(model, initial: initial, steps: 1, dt: 0.01)
        XCTAssertEqual(actual.q[2] - initial.q[2], 0.001, accuracy: 0.0001)
        compare(actual, expected, tolerance: 0.0002)
    }

    private func runMatched(
        _ model: SteelModel, initial: SteelState, steps: Int, dt: Float,
        response: SteelArticulatedContactResponse = .immediate,
        configure: (inout SteelOptions) -> Void = { _ in }
    ) throws -> (SteelState, SteelState, SteelMetalSolver) {
        var options = SteelOptions()
        options.integrator = .semiImplicitEuler
        options.angularDamping = 0
        options.iterations = 8
        options.velocityIterations = 2
        configure(&options)
        let capacity = SteelCapacity(maxRowsPerWorld: 24, maxContactPairsPerWorld: 1)
        let cpu = SteelCPUSolver(model: model, options: options, capacity: capacity,
            articulatedContactResponse: response)
        let gpu = try SteelMetalSolver(model: model, options: options, capacity: capacity,
            articulatedContactResponse: response)
        gpu.upload(initial)
        var expected = initial, actual = initial
        for _ in 0..<steps { try cpu.stepChecked(&expected, dt: dt) }
        try gpu.run(steps: steps, dt: dt)
        gpu.download(into: &actual)
        return (expected, actual, gpu)
    }

    private func compare(_ actual: SteelState, _ expected: SteelState, tolerance: Float, line: UInt = #line) {
        for i in expected.q.indices { XCTAssertEqual(actual.q[i], expected.q[i], accuracy: tolerance, "q[\(i)]", line: line) }
        for i in expected.qd.indices { XCTAssertEqual(actual.qd[i], expected.qd[i], accuracy: tolerance, "qd[\(i)]", line: line) }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene
import SolverTools
import XCTest
import simd
@testable import Solver

/// End-to-end Swift tests exercising the C++20 `SteelRef` engine directly through `SteelCPUSolver`,
/// covering full-feature contact laws, adhesion, torsion, pinch blocks, island sleeping,
/// observables, rotated 3x3 inertia updates, runtime grasp slots, multi-world snapshots/branching,
/// and `TraceScalar` articulation baking + `StageVerifier`.
final class SteelRefBridgeTests: XCTestCase {
    private let dt: Float = 1.0 / 240.0

    private func makeFreeSphereModel(
        radius: Float = 0.25,
        mass: Float = 1.0,
        z: Float = 0.25,
        friction: Float = 0.6,
        gravity: F3 = F3(0, 0, -9.81),
        worlds: Int = 1,
        closures: [SteelLoopClosure] = []
    ) -> SteelModel {
        let I = 0.4 * mass * radius * radius
        let body = SteelBody(
            mass: mass,
            inertia: F3(I, I, I),
            shape: .sphere(radius: radius),
            friction: friction,
            restitution: 0)
        let joint = SteelJoint(
            type: .free, parent: -1, child: 0,
            parentAnchor: Transform(position: F3(0, 0, z), rotation: Quat(real: 1, imag: .zero)),
            armature: 0)
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: [body], joints: [joint])],
            worlds: worlds,
            gravity: gravity,
            closures: closures)
        model.groundEnabled = true
        model.groundFriction = friction
        model.groundRestitution = 0
        return model
    }

    private func makeFreeBoxModel(
        halfExtents: F3 = F3(0.2, 0.2, 0.2),
        mass: Float = 1.0,
        z: Float = 0.2,
        friction: Float = 0.6,
        gravity: F3 = F3(0, 0, -9.81),
        worlds: Int = 1,
        closures: [SteelLoopClosure] = []
    ) -> SteelModel {
        let sx = 2 * halfExtents.x, sy = 2 * halfExtents.y, sz = 2 * halfExtents.z
        let I = F3(
            mass * (sy * sy + sz * sz) / 12,
            mass * (sx * sx + sz * sz) / 12,
            mass * (sx * sx + sy * sy) / 12)
        let body = SteelBody(
            mass: mass,
            inertia: I,
            shape: .box(halfExtents),
            friction: friction,
            restitution: 0)
        let joint = SteelJoint(
            type: .free, parent: -1, child: 0,
            parentAnchor: Transform(position: F3(0, 0, z), rotation: Quat(real: 1, imag: .zero)),
            armature: 0)
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: [body], joints: [joint])],
            worlds: worlds,
            gravity: gravity,
            closures: closures)
        model.groundEnabled = true
        model.groundFriction = friction
        model.groundRestitution = 0
        return model
    }

    private func makePendulumModel(links: Int = 3, gravity: F3 = F3(0, 0, -9.81)) -> SteelModel {
        var bodies: [SteelBody] = []
        var joints: [SteelJoint] = []
        for i in 0..<links {
            bodies.append(SteelBody(
                mass: 1.0 + 0.2 * Float(i),
                inertia: F3(0.08, 0.08, 0.04),
                com: F3(0, 0, -0.25),
                shape: .none))
            let parentAnchor = i == 0
                ? Transform(position: F3(0, 0, 2.0), rotation: Quat(real: 1, imag: .zero))
                : Transform(position: F3(0, 0, -0.5), rotation: Quat(real: 1, imag: .zero))
            joints.append(SteelJoint(
                type: .revolute,
                parent: Int32(i - 1),
                child: Int32(i),
                parentAnchor: parentAnchor,
                childAnchor: .identity,
                axis: F3(0, 1, 0),
                armature: 0.01))
        }
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: bodies, joints: joints)],
            worlds: 1,
            gravity: gravity)
        model.groundEnabled = false
        return model
    }

    // 1. Coupled friction laws (.bisection, .bisectionDeSaxce, .coulombNewton) on CPU
    func testCoupledFrictionLawsOnCPU() throws {
        let model = makeFreeBoxModel(halfExtents: F3(0.2, 0.2, 0.2), mass: 1.0, z: 0.2, friction: 0.5)
        for law in [SteelFrictionModel.bisection, .bisectionDeSaxce, .coulombNewton] {
            var options = SteelOptions()
            options.iterations = 16
            options.frictionModel = law
            options.angularDamping = 0
            let solver = try SteelCPUSolver(model: model, options: options, configuration: .immediate)
            var state = SteelState(model: model)
            state.qd[0] = 2.0  // initial slide along +X
            for _ in 0..<80 {
                try solver.stepChecked(&state, dt: dt)
            }
            XCTAssertTrue(state.q.allSatisfy(\.isFinite), "\(law) produced non-finite q")
            XCTAssertTrue(state.qd.allSatisfy(\.isFinite), "\(law) produced non-finite qd")
            // Friction must decelerate the sliding box substantially (2.0 - mu*g*t ≈ 0.36 m/s)
            XCTAssertLessThan(state.qd[0], 0.8, "\(law) did not apply friction deceleration")
            XCTAssertGreaterThan(state.q[2], 0.18, "\(law) penetrated floor excessively")
        }
    }

    // 2. Contact adhesion (hold against gravity and release when load exceeds adhesion) on CPU
    func testContactAdhesionHoldAndReleaseOnCPU() throws {
        // Upward gravity pulls sphere away from floor z=0 unless groundAdhesion holds it down.
        var plainModel = makeFreeSphereModel(radius: 0.2, mass: 1.0, z: 0.2, gravity: F3(0, 0, 9.81))
        plainModel.groundAdhesion = 0
        var adhesiveModel = plainModel
        adhesiveModel.groundAdhesion = 25.0  // > m * g = 9.81 N

        var options = SteelOptions()
        options.iterations = 16
        let plainSolver = try SteelCPUSolver(model: plainModel, options: options, configuration: .immediate)
        let adhesiveSolver = try SteelCPUSolver(model: adhesiveModel, options: options, configuration: .immediate)

        var plainState = SteelState(model: plainModel)
        var adhesiveState = SteelState(model: adhesiveModel)
        for _ in 0..<60 {
            try plainSolver.stepChecked(&plainState, dt: dt)
            try adhesiveSolver.stepChecked(&adhesiveState, dt: dt)
        }
        // Without adhesion, sphere flies up by ~0.5 * 9.81 * 0.25^2 ≈ 0.306 m.
        XCTAssertGreaterThan(plainState.q[2], 0.45)
        // With adhesion > weight, sphere stays bonded near z = 0.2.
        XCTAssertLessThan(adhesiveState.q[2], 0.23)

        // Increase upward gravity beyond adhesion limit -> sphere must release and accelerate upward.
        adhesiveSolver.gravity = F3(0, 0, 50.0)
        for _ in 0..<60 {
            try adhesiveSolver.stepChecked(&adhesiveState, dt: dt)
        }
        XCTAssertGreaterThan(adhesiveState.q[2], 0.5)
    }

    // 3. Articulated patch torsion (shared Coulomb budget opposing twist about normal) on CPU
    func testArticulatedPatchTorsionOnCPU() throws {
        // Single vertical-axis spinning body on ground via a D6 or revolute+prismatic articulation
        // (articulated body with torsion radius > 0 vs torsion radius == 0).
        func runSpinTest(torsionRadius: Float) throws -> Float {
            let body = SteelBody(
                mass: 2.0,
                inertia: F3(0.1, 0.1, 0.1),
                shape: .sphere(radius: 0.2),
                friction: 0.8,
                restitution: 0)
            let d6 = SteelJoint(
                type: .d6,
                parent: -1,
                child: 0,
                parentAnchor: Transform(position: F3(0, 0, 0.2), rotation: Quat(real: 1, imag: .zero)),
                armature: 0,
                d6Axes: [F3(0, 0, 1), F3(0, 0, 1)],
                d6LinearDofCount: 1)
            var model = SteelModel(
                articulations: [SteelArticulation(bodies: [body], joints: [d6])],
                worlds: 1,
                gravity: F3(0, 0, -9.81))
            model.groundEnabled = true
            model.groundFriction = 0.8
            model.groundTorsionRadius = torsionRadius
            var options = SteelOptions()
            options.iterations = 16
            options.angularDamping = 0
            let solver = try SteelCPUSolver(model: model, options: options, configuration: .immediate)
            var state = SteelState(model: model)
            state.qd[1] = 8.0  // spin around Z while resting on ground
            for _ in 0..<120 {
                try solver.stepChecked(&state, dt: dt)
            }
            return abs(state.qd[1])
        }

        let noTorsionSpeed = try runSpinTest(torsionRadius: 0)
        let withTorsionSpeed = try runSpinTest(torsionRadius: 0.25)
        XCTAssertGreaterThan(noTorsionSpeed, 7.5, "Without torsion, pure Z spin of sphere on ground should not slow")
        XCTAssertLessThan(withTorsionSpeed, 5.0, "Articulated torsion radius should strongly damp Z spin")
    }

    // 4. Pinch blocks on CPU (two opposed articulated jaws clamping a light free box)
    func testPinchBlocksOnCPU() throws {
        let jawBody = SteelBody(
            mass: 10.0,
            inertia: F3(0.5, 0.5, 0.5),
            shape: .box(F3(0.1, 0.3, 0.3)),
            friction: 1.0)
        let leftJoint = SteelJoint(
            type: .prismatic, parent: -1, child: 0,
            parentAnchor: Transform(position: F3(-0.31, 0, 1.0), rotation: Quat(real: 1, imag: .zero)),
            axis: F3(1, 0, 0), targetKe: 5000, targetKd: 200)
        let rightJoint = SteelJoint(
            type: .prismatic, parent: -1, child: 0,
            parentAnchor: Transform(position: F3(0.31, 0, 1.0), rotation: Quat(real: 1, imag: .zero)),
            axis: F3(1, 0, 0), targetKe: 5000, targetKd: 200)
        let lightBlock = SteelBody(
            mass: 0.05,
            inertia: F3(0.001, 0.001, 0.001),
            shape: .box(F3(0.2, 0.2, 0.2)),
            friction: 1.0)
        let blockJoint = SteelJoint(
            type: .free, parent: -1, child: 0,
            parentAnchor: Transform(position: F3(0, 0, 1.0), rotation: Quat(real: 1, imag: .zero)))

        var model = SteelModel(
            articulations: [
                SteelArticulation(bodies: [jawBody], joints: [leftJoint]),
                SteelArticulation(bodies: [jawBody], joints: [rightJoint]),
                SteelArticulation(bodies: [lightBlock], joints: [blockJoint]),
            ],
            worlds: 1,
            gravity: F3(0, 0, -9.81))
        model.groundEnabled = true

        var options = SteelOptions()
        options.iterations = 12
        options.pinchBlocks = true
        let solver = try SteelCPUSolver(model: model, options: options, configuration: .immediate)
        XCTAssertTrue(solver.activeFeatures.pinchBlocks.active)
        XCTAssertTrue(solver.activeFeatures.downgrades.isEmpty)

        var state = SteelState(model: model)
        state.targetPos[0] = 0.05   // push left jaw inward (+X)
        state.targetPos[1] = -0.05  // push right jaw inward (-X)
        for _ in 0..<120 {
            try solver.stepChecked(&state, dt: dt)
        }
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
        let poses = solver.worldPoses(state)
        // Pinched light block stays suspended near z ≈ 1.0 instead of dropping to the floor.
        XCTAssertGreaterThan(poses[2].position.z, 0.85)
    }

    // 5. Island sleeping (freeze & wake) on CPU
    func testIslandSleepingFreezeAndWakeOnCPU() throws {
        let model = makeFreeBoxModel(halfExtents: F3(0.2, 0.2, 0.2), mass: 1.0, z: 0.2)
        var options = SteelOptions()
        options.iterations = 12
        options.sleepEnabled = true
        options.sleepSteps = 12
        options.sleepLinearSpeed = 0.05
        options.sleepAngularSpeed = 0.05
        options.sleepMotionThreshold = 0.05
        let solver = try SteelCPUSolver(model: model, options: options, configuration: .immediate)
        var state = SteelState(model: model)

        XCTAssertEqual(solver.bodyAwake, [true])
        for _ in 0..<60 {
            try solver.stepChecked(&state, dt: dt)
        }
        XCTAssertEqual(solver.bodyAwake, [false], "Resting box on ground should fall asleep")

        let frozenQ = state.q
        try solver.stepChecked(&state, dt: dt)
        XCTAssertEqual(state.q, frozenQ, "Sleeping body pose should stay frozen")

        solver.wake(bodies: [0], holdSteps: 8)
        XCTAssertEqual(solver.bodyAwake, [true], "wake(bodies:) should immediately wake the body")
    }

    // 6. Observables (contactForces & bodyParentForces) on CPU
    func testObservablesContactForcesAndBodyParentForcesOnCPU() throws {
        // 6a. Contact forces on resting box match weight m * g.
        let boxModel = makeFreeBoxModel(halfExtents: F3(0.2, 0.2, 0.2), mass: 2.0, z: 0.2)
        var boxOpts = SteelOptions()
        boxOpts.iterations = 16
        boxOpts.observables = [.contactForce]
        let boxSolver = try SteelCPUSolver(model: boxModel, options: boxOpts, configuration: .immediate)
        var boxState = SteelState(model: boxModel)
        for _ in 0..<80 {
            try boxSolver.stepChecked(&boxState, dt: dt)
        }
        let forces = boxSolver.contactForces()
        XCTAssertFalse(forces.isEmpty, "Resting box must report contact forces")
        let totalNormalZ = forces.reduce(Float(0)) { $0 + abs($1.wrench.force.z) }
        XCTAssertEqual(totalNormalZ, 2.0 * 9.81, accuracy: 0.5)

        // 6b. Parent joint forces on hanging 2-link pendulum match total weight.
        let pendModel = makePendulumModel(links: 2)
        var pendOpts = SteelOptions()
        pendOpts.iterations = 8
        pendOpts.observables = [.bodyParentForce]
        let pendSolver = try SteelCPUSolver(model: pendModel, options: pendOpts, configuration: .immediate)
        var pendState = SteelState(model: pendModel)
        for _ in 0..<20 {
            try pendSolver.stepChecked(&pendState, dt: dt)
        }
        let parentForces = pendSolver.bodyParentForces()
        XCTAssertEqual(parentForces.count, pendModel.bodyCount)
        let totalMass = pendModel.bodyMass.reduce(0, +)
        XCTAssertEqual(abs(parentForces[0].force.z), totalMass * 9.81, accuracy: 0.5)
        XCTAssertEqual(abs(parentForces[1].force.z), pendModel.bodyMass[1] * 9.81, accuracy: 0.5)
    }

    // 7. setBodyMassProperties with rotated non-diagonal 3x3 inertia tensor on CPU
    func testSetBodyMassPropertiesRotatedTensorOnCPU() throws {
        let model = makeFreeSphereModel(radius: 0.25, mass: 1.0, z: 2.0, gravity: .zero)
        var options = SteelOptions()
        options.angularDamping = 0
        let solver = try SteelCPUSolver(model: model, options: options, configuration: .immediate)

        // Construct a symmetric positive-definite non-diagonal inertia tensor: R * diag(1, 2, 4) * R^T.
        let angle: Float = .pi / 4
        let c = cos(angle), s = sin(angle)
        let R = simd_float3x3(
            SIMD3(c, s, 0),
            SIMD3(-s, c, 0),
            SIMD3(0, 0, 1))
        let D = simd_float3x3(diagonal: SIMD3(1.0, 2.0, 4.0))
        let tensor = R * D * R.transpose

        let principalRot = try solver.setBodyMassProperties(
            world: 0, body: 0, mass: 2.5, com: F3(0.05, 0, 0), inertia: tensor)
        let q = try XCTUnwrap(principalRot)
        XCTAssertEqual(simd_length(q.vector), 1.0, accuracy: 1e-5)
        XCTAssertEqual(solver.model.bodyMass[0], 2.5, accuracy: 1e-6)
        let sortedMoments = [solver.model.bodyInertia[0].x, solver.model.bodyInertia[0].y, solver.model.bodyInertia[0].z].sorted()
        XCTAssertEqual(sortedMoments[0], 1.0, accuracy: 1e-4)
        XCTAssertEqual(sortedMoments[1], 2.0, accuracy: 1e-4)
        XCTAssertEqual(sortedMoments[2], 4.0, accuracy: 1e-4)

        var state = SteelState(model: solver.model)
        state.qd[3] = 2.0
        state.qd[4] = 1.0
        state.qd[5] = 0.5
        for _ in 0..<20 {
            try solver.stepChecked(&state, dt: dt)
        }
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
    }

    // 8. Runtime grasp slots (setGrasp, updateGrasp, setGraspTargetVelocity, releaseGrasp) on CPU
    func testRuntimeGraspSlotsOnCPU() throws {
        let graspClosure = SteelLoopClosure(
            bodyA: -1, bodyB: 0, rA: F3(0, 0, 1.0), rB: .zero, lockRotation: true, enabled: true)
        var model = makeFreeBoxModel(
            halfExtents: F3(0.15, 0.15, 0.15), mass: 1.0, z: 1.0,
            gravity: F3(0, 0, -9.81), closures: [graspClosure])
        model.closureStartsReleased = [1]

        var options = SteelOptions()
        options.iterations = 16
        let solver = try SteelCPUSolver(model: model, options: options, configuration: .immediate)
        XCTAssertFalse(solver.graspIsActive(slot: 0))

        // Activate grasp at z = 1.0 and hold against gravity.
        var state = SteelState(model: model)
        solver.setGrasp(
            slot: 0, body: 0, localAnchor: .zero,
            worldAnchor: F3(0, 0, 1.0), restRotation: Quat(real: 1, imag: .zero))
        XCTAssertTrue(solver.graspIsActive(slot: 0))
        for _ in 0..<60 {
            try solver.stepChecked(&state, dt: dt)
        }
        XCTAssertEqual(state.q[2], 1.0, accuracy: 0.03, "Active grasp should hold box against gravity")

        // Move grasp upward to z = 1.5 with target velocity.
        solver.updateGrasp(slot: 0, worldAnchor: F3(0, 0, 1.5), restRotation: Quat(real: 1, imag: .zero))
        solver.setGraspTargetVelocity(slot: 0, linear: F3(0, 0, 0.5))
        for _ in 0..<60 {
            try solver.stepChecked(&state, dt: dt)
        }
        XCTAssertGreaterThan(state.q[2], 1.35, "Updated grasp should lift box")

        // Release grasp -> box falls under gravity.
        let zBeforeRelease = state.q[2]
        solver.releaseGrasp(slot: 0)
        XCTAssertFalse(solver.graspIsActive(slot: 0))
        for _ in 0..<80 {
            try solver.stepChecked(&state, dt: dt)
        }
        XCTAssertLessThan(state.q[2], zBeforeRelease - 0.15, "Released box should fall")
    }

    // 9. TraceScalar articulation baking, C++20/MetalSL codegen, and StageVerifier on CPU
    func testTraceScalarBakingCodegenAndStageVerifierOnCPU() throws {
        let model = makePendulumModel(links: 3)
        var options = SteelOptions()
        options.iterations = 8

        let bakedSolver = try SteelCPUSolver(model: model, options: options, configuration: .immediate)
        let refSolver = try SteelCPUSolver(model: model, options: options, configuration: .immediate)

        let fkTape = try XCTUnwrap(bakedSolver.traceArticulationFK(art: 0))
        XCTAssertGreaterThan(fkTape.nodeCount, 0)
        XCTAssertGreaterThan(fkTape.outputCount, 0)

        let dynTape = try XCTUnwrap(bakedSolver.traceArticulationDynamics(art: 0, dt: dt))
        XCTAssertGreaterThan(dynTape.nodeCount, 0)
        XCTAssertGreaterThan(dynTape.outputCount, 0)

        let cppCode = bakedSolver.emitBakedKernel(tape: dynTape, functionName: "pendulum3_cpp", target: .cpp20)
        XCTAssertTrue(cppCode.contains("pendulum3_cpp"))
        let metalCode = bakedSolver.emitBakedKernel(tape: dynTape, functionName: "pendulum3_mtl", target: .metalSL)
        XCTAssertTrue(metalCode.contains("pendulum3_mtl"))

        try bakedSolver.injectBakedArticulation(
            art: 0, dt: dt, verify: true, absTol: 1e-4, relTol: 1e-3, abortOnFailure: false)

        var bakedState = SteelState(model: model)
        bakedState.q = [0.6, -0.4, 0.3]
        bakedState.qd = [0.5, -0.3, 0.2]
        var refState = bakedState

        let steps = 20
        for _ in 0..<steps {
            try bakedSolver.stepChecked(&bakedState, dt: dt)
            try refSolver.stepChecked(&refState, dt: dt)
        }

        XCTAssertGreaterThanOrEqual(bakedSolver.verifierReportCount, steps)
        XCTAssertEqual(bakedSolver.verifierFailureCount, 0, "StageVerifier reported discrepancies for baked kernel")
        for i in 0..<model.coordCount {
            XCTAssertEqual(bakedState.q[i], refState.q[i], accuracy: 1e-5)
        }
        for i in 0..<model.dofCount {
            XCTAssertEqual(bakedState.qd[i], refState.qd[i], accuracy: 1e-4)
        }
    }

    // 9b. Baked articulation dynamics evaluates runtime dt dynamically without re-baking
    func testBakedDynamicsRespectsRuntimeTimeStep() throws {
        // Free-fall sphere without ground: single-step vertical velocity must scale linearly with dt.
        var freeModel = makeFreeSphereModel(radius: 0.25, mass: 1.0, z: 5.0, gravity: F3(0, 0, -9.81))
        freeModel.groundEnabled = false
        var freeOpts = SteelOptions()
        freeOpts.iterations = 4
        freeOpts.angularDamping = 0

        let bakedFree = try SteelCPUSolver(model: freeModel, options: freeOpts, configuration: .immediate)
        let refFree = try SteelCPUSolver(model: freeModel, options: freeOpts, configuration: .immediate)
        try bakedFree.injectBakedArticulation(
            art: 0, verify: true, absTol: 1e-4, relTol: 1e-3, abortOnFailure: false)

        let dt1: Float = 0.01
        let dt2: Float = 0.02

        var baked1 = SteelState(model: freeModel)
        var ref1 = baked1
        try bakedFree.stepChecked(&baked1, dt: dt1)
        try refFree.stepChecked(&ref1, dt: dt1)

        var baked2 = SteelState(model: freeModel)
        var ref2 = baked2
        try bakedFree.stepChecked(&baked2, dt: dt2)
        try refFree.stepChecked(&ref2, dt: dt2)

        XCTAssertGreaterThanOrEqual(bakedFree.verifierReportCount, 2)
        XCTAssertEqual(bakedFree.verifierFailureCount, 0, "StageVerifier reported discrepancies across runtime dt changes")
        for i in 0..<freeModel.coordCount {
            XCTAssertEqual(baked1.q[i], ref1.q[i], accuracy: 1e-5)
            XCTAssertEqual(baked2.q[i], ref2.q[i], accuracy: 1e-5)
        }
        for i in 0..<freeModel.dofCount {
            XCTAssertEqual(baked1.qd[i], ref1.qd[i], accuracy: 1e-5)
            XCTAssertEqual(baked2.qd[i], ref2.qd[i], accuracy: 1e-5)
        }
        XCTAssertEqual(baked1.qd[2], -9.81 * dt1, accuracy: 1e-4)
        XCTAssertEqual(baked2.qd[2], -9.81 * dt2, accuracy: 1e-4)
        XCTAssertEqual(baked2.qd[2] / baked1.qd[2], dt2 / dt1, accuracy: 1e-4,
                       "Free-fall velocity must scale linearly with runtime dt")

        // Multi-link pendulum baked once, stepped at dt = 0.01 then dt = 0.02 without re-baking.
        let pendModel = makePendulumModel(links: 3)
        var pendOpts = SteelOptions()
        pendOpts.iterations = 8
        let bakedPend = try SteelCPUSolver(model: pendModel, options: pendOpts, configuration: .immediate)
        let refPend = try SteelCPUSolver(model: pendModel, options: pendOpts, configuration: .immediate)
        try bakedPend.injectBakedArticulation(
            art: 0, verify: true, absTol: 1e-4, relTol: 1e-3, abortOnFailure: false)

        var bakedPendState = SteelState(model: pendModel)
        bakedPendState.q = [0.6, -0.4, 0.3]
        bakedPendState.qd = [0.5, -0.3, 0.2]
        var refPendState = bakedPendState

        for _ in 0..<10 {
            try bakedPend.stepChecked(&bakedPendState, dt: dt1)
            try refPend.stepChecked(&refPendState, dt: dt1)
        }
        for _ in 0..<10 {
            try bakedPend.stepChecked(&bakedPendState, dt: dt2)
            try refPend.stepChecked(&refPendState, dt: dt2)
        }

        XCTAssertGreaterThanOrEqual(bakedPend.verifierReportCount, 20)
        XCTAssertEqual(bakedPend.verifierFailureCount, 0, "StageVerifier failed for pendulum across varying runtime dt")
        for i in 0..<pendModel.coordCount {
            XCTAssertEqual(bakedPendState.q[i], refPendState.q[i], accuracy: 1e-5)
        }
        for i in 0..<pendModel.dofCount {
            XCTAssertEqual(bakedPendState.qd[i], refPendState.qd[i], accuracy: 1e-4)
        }
    }

    // 9c. Live mass-property edits invalidate index-registered baked kernels & re-baking uses live model
    func testBakedKernelInvalidatedOnLiveMassEditAndRebake() throws {
        var model = makeFreeBoxModel(
            halfExtents: F3(0.2, 0.2, 0.2), mass: 1.0, z: 2.0, gravity: .zero)
        model.groundEnabled = false
        var options = SteelOptions()
        options.iterations = 4
        options.angularDamping = 0

        let bakedSolver = try SteelCPUSolver(model: model, options: options, configuration: .immediate)
        let refSolver = try SteelCPUSolver(model: model, options: options, configuration: .immediate)

        // Default registration mode (by articulation index) with verifier enabled.
        try bakedSolver.injectBakedArticulation(
            art: 0, byMorphologyHash: false, verify: true, absTol: 1e-5, relTol: 1e-4, abortOnFailure: true)

        let stepDt: Float = 0.01
        var sBaked = SteelState(model: model)
        sBaked.appliedTau[0] = 10.0
        try bakedSolver.stepChecked(&sBaked, dt: stepDt)
        XCTAssertEqual(sBaked.qd[0], 0.10, accuracy: 1e-5)
        XCTAssertEqual(bakedSolver.verifierReportCount, 1)
        XCTAssertEqual(bakedSolver.verifierFailureCount, 0)

        // Live-edit body mass to 2.0 kg -> stale index-registered baked kernel must be invalidated.
        try bakedSolver.setBodyInertia([0], mass: 2.0, inertia: F3(0.2, 0.2, 0.2))
        try refSolver.setBodyInertia([0], mass: 2.0, inertia: F3(0.2, 0.2, 0.2))

        sBaked = SteelState(model: model)
        sBaked.appliedTau[0] = 10.0
        var sRef = sBaked
        try bakedSolver.stepChecked(&sBaked, dt: stepDt)
        try refSolver.stepChecked(&sRef, dt: stepDt)
        XCTAssertEqual(sRef.qd[0], 0.05, accuracy: 1e-5)
        XCTAssertEqual(sBaked.qd[0], 0.05, accuracy: 1e-5,
                       "Stale index-registered baked kernel must not retain old mass after setBodyInertia")
        XCTAssertEqual(bakedSolver.verifierReportCount, 1,
                       "Stale baked kernel should have been bypassed without running")

        // Re-baking after the live edit traces the solver's live authoritative model (m = 2.0 kg).
        try bakedSolver.injectBakedArticulation(
            art: 0, byMorphologyHash: false, verify: true, absTol: 1e-5, relTol: 1e-4, abortOnFailure: true)
        sBaked = SteelState(model: model)
        sBaked.appliedTau[0] = 10.0
        try bakedSolver.stepChecked(&sBaked, dt: stepDt)
        XCTAssertEqual(sBaked.qd[0], 0.05, accuracy: 1e-5)
        XCTAssertEqual(bakedSolver.verifierReportCount, 1)
        XCTAssertEqual(bakedSolver.verifierFailureCount, 0)
    }

    // 10. Multi-world snapshot, restore, and branching on CPU
    func testMultiWorldSnapshotRestoreAndBranchOnCPU() throws {
        let model = makeFreeBoxModel(halfExtents: F3(0.2, 0.2, 0.2), mass: 1.0, z: 0.5, worlds: 2)
        let solver = try SteelCPUSolver(model: model, options: SteelOptions(), configuration: .immediate)
        var state = SteelState(model: model)
        state.qd[0] = 1.5   // world 0 moves +X
        state.qd[6] = -1.5  // world 1 moves -X

        for _ in 0..<20 {
            try solver.stepChecked(&state, dt: dt)
        }
        let snap0 = try XCTUnwrap(solver.snapshot(state: state, worlds: [0]))
        let savedQ0 = Array(state.q[0..<7])
        let savedQd0 = Array(state.qd[0..<6])

        for _ in 0..<20 {
            try solver.stepChecked(&state, dt: dt)
        }
        XCTAssertNotEqual(state.q[0], savedQ0[0])

        try solver.restore(snap0, state: &state, targetWorlds: [0])
        XCTAssertEqual(Array(state.q[0..<7]), savedQ0)
        XCTAssertEqual(Array(state.qd[0..<6]), savedQd0)

        try solver.branch(state: &state, sourceWorld: 0, targets: [1])
        XCTAssertEqual(Array(state.q[7..<14]), savedQ0)
        XCTAssertEqual(Array(state.qd[6..<12]), savedQd0)
    }

    // 11. Grasp-endpoint principal-axis turn rules & atomic batch rejection on CPU (#128 parity)
    func testCPUSetBodyMassPropertiesGraspEndpointTurnParity() throws {
        func makeShapelessBodies(count: Int, closures: [SteelLoopClosure] = []) -> SteelModel {
            let body = SteelBody(
                mass: 1, inertia: F3(0.01, 0.02, 0.03), com: .zero,
                shape: .none, friction: 0, restitution: 0)
            return SteelModel(
                articulations: (0..<count).map { index in
                    SteelArticulation(
                        bodies: [body],
                        joints: [
                            SteelJoint(
                                type: .free, parent: -1, child: 0,
                                parentAnchor: Transform(
                                    position: F3(Float(index) * 0.5, 0, 1),
                                    rotation: Quat(real: 1, imag: .zero)),
                                childAnchor: .identity,
                                axis: F3(0, 0, 1))
                        ])
                },
                worlds: 1, gravity: F3(0, 0, -9.81), closures: closures)
        }

        let tilted = SteelMassPropertiesUpdate(
            inertia: SteelMassPropertiesTests.update(SteelMassPropertiesTests.tilted).inertia)
        let skewed = SteelMassPropertiesUpdate(
            inertia: SteelMassPropertiesTests.update(SteelMassPropertiesTests.skewed).inertia)
        let identity = Quat(real: 1, imag: .zero)

        // Unbound placeholder can turn; active coupling blocks parent & child; batch rejection is atomic.
        var model = makeShapelessBodies(count: 3)
        let slot = model.reserveGraspSlots(1, placeholder: 0).lowerBound
        let solver = try SteelCPUSolver(model: model, options: SteelOptions(), configuration: .immediate)

        let turned0 = try XCTUnwrap(try solver.setBodyMassProperties([0], tilted))
        XCTAssertNotEqual(turned0.vector, identity.vector)

        solver.setCoupling(
            slot: slot, parent: 1, body: 2,
            parentAnchor: F3(0.1, 0, 0), localAnchor: F3(-0.05, 0, 0),
            restRotation: identity)
        XCTAssertThrowsError(try solver.setBodyMassProperties([1], tilted))
        XCTAssertThrowsError(try solver.setBodyMassProperties([2], tilted))

        // Atomic batch [0, 2]: body 0 is free, body 2 is held -> entire batch rejects without mutating body 0.
        let mass0Before = solver.model.bodyMass[0]
        let inertia0Before = solver.model.bodyInertia[0]
        var batchUpdate = tilted
        batchUpdate.mass = 3.5
        XCTAssertThrowsError(try solver.setBodyMassProperties([0, 2], batchUpdate))
        XCTAssertEqual(solver.model.bodyMass[0], mass0Before)
        XCTAssertEqual(solver.model.bodyInertia[0], inertia0Before)

        // Release -> body 2 can turn; rebind -> blocked; resetHistory -> allowed again.
        solver.releaseGrasp(slot: slot)
        let turned2 = try XCTUnwrap(try solver.setBodyMassProperties([2], tilted))
        XCTAssertNotEqual(turned2.vector, identity.vector)

        solver.setGrasp(slot: slot, body: 1, worldAnchor: F3(0.5, 0, 1), restRotation: identity)
        XCTAssertThrowsError(try solver.setBodyMassProperties([1], skewed))
        solver.resetHistory()
        XCTAssertFalse(solver.graspIsActive(slot: slot))
        let turned1 = try XCTUnwrap(try solver.setBodyMassProperties([1], skewed))
        XCTAssertNotEqual(turned1.vector, identity.vector)

        // Authored closure (enabled or disabled) still protects placeholder body 0.
        for enabled in [true, false] {
            let authored = SteelLoopClosure(
                bodyA: -1, bodyB: 0, rA: F3(0, 0, 1), rB: .zero, lockRotation: true, enabled: enabled)
            var am = makeShapelessBodies(count: 2, closures: [authored])
            let s = am.reserveGraspSlots(1, placeholder: 0).lowerBound
            let asolver = try SteelCPUSolver(model: am, options: SteelOptions(), configuration: .immediate)
            XCTAssertThrowsError(try asolver.setBodyMassProperties([0], tilted))
            asolver.setGrasp(slot: s, body: 1, worldAnchor: F3(0.5, 0, 1), restRotation: identity)
            XCTAssertThrowsError(try asolver.setBodyMassProperties([0], tilted))
            XCTAssertThrowsError(try asolver.setBodyMassProperties([1], tilted))
        }
    }

    // 12. P0-3 + P2: authoredBodyRotations, jointXp/jointXc mirroring, INVALID_ARGUMENT mapping, live pinchBlocksInactiveReason
    func testAuthoredRotationsJointFrameMirroringAndLivePinchReason() throws {
        // 12a. Authored body rotations passed at init are reflected by worldBodyStates and preserved across edits.
        let model = makePendulumModel(links: 2, gravity: F3(0, 0, -9.81))
        let initRot = Quat(angle: .pi / 4, axis: simd_normalize(F3(0, 0, 1)))
        let identity = Quat(real: 1, imag: .zero)
        let authored = [initRot, identity]

        let solver = try SteelCPUSolver(
            model: model,
            options: SteelOptions(),
            configuration: .immediate,
            authoredBodyRotations: authored)
        let state0 = SteelState(model: solver.model)
        let rawPose0 = solver.worldPoses(state0)[0]
        let authoredState0 = solver.worldBodyStates(state0)[0]
        let expectedAuthoredRot = (rawPose0.rotation * initRot.inverse).normalized
        let dot0 = abs(simd_dot(authoredState0.pose.rotation.vector, expectedAuthoredRot.vector))
        XCTAssertEqual(dot0, 1.0, accuracy: 1e-5)

        // 12b. Off-diagonal inertia edit mirrors updated jointXp/jointXc back into solver.model.
        let xpBefore = solver.model.jointXp
        let xcBefore = solver.model.jointXc
        let angle: Float = .pi / 3
        let c = cos(angle), s = sin(angle)
        let R = simd_float3x3(SIMD3(c, s, 0), SIMD3(-s, c, 0), SIMD3(0, 0, 1))
        let tensor = R * simd_float3x3(diagonal: SIMD3(0.05, 0.12, 0.25)) * R.transpose
        let newRot = try XCTUnwrap(try solver.setBodyMassProperties(world: 0, body: 0, inertia: tensor))
        XCTAssertEqual(simd_length(newRot.vector), 1.0, accuracy: 1e-5)
        XCTAssertNotEqual(solver.model.jointXc[0].rotation.vector, xcBefore[0].rotation.vector)
        XCTAssertNotEqual(solver.model.jointXp[1].rotation.vector, xpBefore[1].rotation.vector)

        // 12c. Out-of-range world/body maps to SteelRefInvalidArgumentError (not .unsupported).
        XCTAssertThrowsError(try solver.setBodyMassProperties(world: 99, body: 0, mass: 2.0)) { error in
            XCTAssertTrue(error is SteelRefInvalidArgumentError, "expected SteelRefInvalidArgumentError, got \(error)")
        }
        XCTAssertThrowsError(try solver.setBodyMassProperties(world: 0, body: 99, mass: 2.0)) { error in
            XCTAssertTrue(error is SteelRefInvalidArgumentError, "expected SteelRefInvalidArgumentError, got \(error)")
        }

        // 12d. pinchBlocksInactiveReason tracks live options.pinchBlocks mutations.
        var opts = SteelOptions()
        opts.pinchBlocks = false
        let pinchSolver = try SteelCPUSolver(model: model, options: opts, configuration: .immediate)
        XCTAssertEqual(pinchSolver.pinchBlocksInactiveReason, "disabled by SteelOptions.pinchBlocks = false")
        pinchSolver.options.pinchBlocks = true
        XCTAssertNotEqual(pinchSolver.pinchBlocksInactiveReason, "disabled by SteelOptions.pinchBlocks = false")
        pinchSolver.options.pinchBlocks = false
        XCTAssertEqual(pinchSolver.pinchBlocksInactiveReason, "disabled by SteelOptions.pinchBlocks = false")
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Scene
@testable import Solver

/// Stage-level analytical tests: every dynamics stage checked against a
/// closed-form answer. These localize defects to a stage; the system-level
/// suite (SteelSystemTests) then validates whole-step physics.
final class SteelStageTests: XCTestCase {

    func testIterationBudgetReportsConfiguredAndMaximumWork() {
        var options = SteelOptions()
        XCTAssertEqual(
            options.closureExtraIterations, 0,
            "one closure block solve is part of each full iteration")
        options.iterations = 2
        options.velocityIterations = 1
        options.closureExtraIterations = 8

        let budget = options.iterationBudget
        XCTAssertEqual(budget.positionIterations, 2)
        XCTAssertEqual(budget.velocityIterations, 1)
        XCTAssertEqual(budget.closureIterationsPerIteration, 8)
        XCTAssertEqual(budget.fullRowIterationsPerSubstep, 3)
        XCTAssertEqual(budget.closureOnlyIterationsPerSubstep, 24)
        XCTAssertEqual(budget.maximumContactCorrectionIterationsPerSubstep, 4)
        XCTAssertEqual(budget.maximumVelocityIterationsPerSubstep, 2)
        XCTAssertEqual(budget.maximumFullRowIterationsPerSubstep, 8)
        XCTAssertEqual(budget.maximumClosureOnlyIterationsPerSubstep, 64)
    }

    func testStateLayoutRequiresEveryArrayToMatchModel() {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1,
                    at: F3(0, 0, 1))
            ], worlds: 1)
        let valid = SteelState(model: model)
        XCTAssertTrue(valid.hasExpectedLayout(for: model))

        var malformed = valid
        malformed.q.append(0)
        XCTAssertFalse(malformed.hasExpectedLayout(for: model))
        malformed = valid
        malformed.qd.removeLast()
        XCTAssertFalse(malformed.hasExpectedLayout(for: model))
        malformed = valid
        // The combined control length is unchanged; each block still has to
        // match because Metal stores them at fixed offsets.
        malformed.targetPos.append(0)
        malformed.targetVel.removeLast()
        XCTAssertFalse(malformed.hasExpectedLayout(for: model))
        malformed = valid
        malformed.appliedTau.append(0)
        XCTAssertFalse(malformed.hasExpectedLayout(for: model))
    }

    func testInternalContactModelsDoNotReserveExternalPairStorage() throws {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1,
                    at: F3(0, 0, 1))
            ], worlds: 16)
        let capacity = SteelCapacity(
            maxRowsPerWorld: 64,
            maxContactPairsPerWorld: 64)
        let cpu = SteelCPUSolver(model: model, capacity: capacity)
        XCTAssertEqual(cpu.externalPairIdentityLimit, 0)
        XCTAssertLessThan(
            cpu.contactPairWarmCapacity,
            capacity.maxContactPairsPerWorld * model.worldCount)

        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let metal = try SteelMetalSolver(model: model, capacity: capacity)
        XCTAssertEqual(metal.externalPairCapacity, 0)
    }

    func testBodyPoseStreamPublishesCurrentVelocity() {
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        let model = SteelModel(
            articulations: [art], worlds: 1,
            gravity: .zero)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        state.qd = [1, 2, 3, 4, 5, 6]
        var record = solver.bodyPoseStream(
            state, sceneBodyOfSteelBody: [0]
        ).records[0]
        XCTAssertEqual(record.linearVelocity, F3(1, 2, 3))
        XCTAssertEqual(record.angularVelocity, F3(4, 5, 6))

        state.qd = [-2, 0.5, 7, -1, -3, 2]
        record =
            solver.bodyPoseStream(
                state, sceneBodyOfSteelBody: [0]
            ).records[0]
        XCTAssertEqual(record.linearVelocity, F3(-2, 0.5, 7))
        XCTAssertEqual(record.angularVelocity, F3(-1, -3, 2))
    }

    func testBodyPoseStreamRecursesArticulatedVelocity() {
        let length: Float = 0.9
        let q1: Float = 0.4
        let qd1: Float = 0.7
        let qd2: Float = -0.2
        let model = SteelModel(
            articulations: [
                Self.twoLinkArm(
                    m1: 1, m2: 1, l1: length, lc1: 0.4, lc2: 0.3,
                    i1: 0.1, i2: 0.1)
            ],
            worlds: 1, gravity: .zero)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        state.q = [q1, -0.25]
        state.qd = [qd1, qd2]

        let records = solver.bodyPoseStream(
            state, sceneBodyOfSteelBody: [7, 9]
        ).records
        let axis = F3(0, 1, 0)
        let link = Quat(angle: q1, axis: axis).act(F3(length, 0, 0))

        XCTAssertEqual(records[0].body, 7)
        XCTAssertLessThan(simd_length(records[0].linearVelocity), 1e-6)
        XCTAssertLessThan(
            simd_length(
                records[0].angularVelocity - qd1 * axis), 1e-6)
        XCTAssertEqual(records[1].body, 9)
        XCTAssertLessThan(
            simd_length(
                records[1].linearVelocity
                    - simd_cross(qd1 * axis, link)), 1e-6)
        XCTAssertLessThan(
            simd_length(
                records[1].angularVelocity
                    - (qd1 + qd2) * axis), 1e-6)
    }

    func testCombinedIntegratorMatchesSeparatePoseAndVelocityResults() {
        let body = SteelBody(
            mass: 1, inertia: F3(repeating: 0.1),
            shape: .box(F3(repeating: 0.1)), friction: 0)
        let free = SteelSystemTests.freeBox(
            half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 1))
        let revolute = SteelArticulation(
            bodies: [body],
            joints: [SteelJoint(type: .revolute, parent: -1, child: 0)])
        let ball = SteelArticulation(
            bodies: [body],
            joints: [SteelJoint(type: .ball, parent: -1, child: 0)])
        let model = SteelModel(
            articulations: [free, revolute, ball],
            worlds: 1, gravity: .zero)
        let solver = SteelCPUSolver(model: model)
        var initial = SteelState(model: model)
        initial.qd = (0..<model.dofCount).map { Float($0 + 1) * 0.01 }
        let positionVelocity = (0..<model.dofCount).map {
            Float($0 + 2) * 0.02
        }
        let finalVelocity = (0..<model.dofCount).map {
            -Float($0 + 3) * 0.015
        }
        let dt: Float = 1.0 / 120.0
        var poseReference = initial
        solver.integrate(&poseReference, velocity: positionVelocity, dt: dt)
        var velocityReference = initial
        solver.integrate(&velocityReference, velocity: finalVelocity, dt: dt)
        var combined = initial
        solver.integrate(
            &combined, positionVelocity: positionVelocity,
            finalVelocity: finalVelocity, dt: dt)
        XCTAssertEqual(combined.q, poseReference.q)
        XCTAssertEqual(combined.qd, velocityReference.qd)
    }

    func testCPUReportsCompletedStageTimings() throws {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1,
                    at: F3(0, 0, 0.095))
            ], worlds: 1)
        var options = SteelOptions()
        options.velocityIterations = 1
        let solver = SteelCPUSolver(model: model, options: options)
        var state = SteelState(model: model)
        try solver.stepChecked(&state, dt: 0.005)
        let timing = solver.lastStageTimings
        XCTAssertGreaterThan(timing.total, 0)
        XCTAssertGreaterThan(timing.forwardInverseDynamics, 0)
        XCTAssertGreaterThan(timing.massMatrix, 0)
        XCTAssertGreaterThan(timing.factorization, 0)
        XCTAssertGreaterThan(timing.contactProduction, 0)
        XCTAssertGreaterThan(timing.contactRowAssembly, 0)
        XCTAssertGreaterThan(timing.responseSolve, 0)
        XCTAssertGreaterThan(timing.positionPGS, 0)
        XCTAssertGreaterThan(timing.velocityPGS, 0)
        XCTAssertGreaterThan(timing.integration, 0)
    }

    // A planar two-link arm rotating about world Y, links along +X when
    // q = 0. Link i: point mass m_i at distance lc_i along the link, rod
    // inertia about its own COM I_i (principal, about Y).
    static func twoLinkArm(
        m1: Float, m2: Float, l1: Float,
        lc1: Float, lc2: Float,
        i1: Float, i2: Float
    ) -> SteelArticulation {
        let bodies = [
            SteelBody(mass: m1, inertia: F3(i1, i1, i1), com: F3(lc1, 0, 0)),
            SteelBody(mass: m2, inertia: F3(i2, i2, i2), com: F3(lc2, 0, 0)),
        ]
        let joints = [
            SteelJoint(
                type: .revolute, parent: -1, child: 0,
                parentAnchor: .identity, axis: F3(0, 1, 0)),
            SteelJoint(
                type: .revolute, parent: 0, child: 1,
                parentAnchor: Transform(
                    position: F3(l1, 0, 0),
                    rotation: Quat(real: 1, imag: .zero)),
                axis: F3(0, 1, 0)),
        ]
        return SteelArticulation(bodies: bodies, joints: joints)
    }

    func testTwoLinkMassMatrixClosedForm() {
        // Standard two-link arm inertia matrix (e.g. Murray/Li/Sastry):
        // H11 = I1 + I2 + m1 lc1² + m2 (l1² + lc2² + 2 l1 lc2 cos q2)
        // H12 = I2 + m2 (lc2² + l1 lc2 cos q2)
        // H22 = I2 + m2 lc2²
        let (m1, m2, l1, lc1, lc2, i1, i2): (Float, Float, Float, Float, Float, Float, Float) =
            (1.3, 0.7, 0.9, 0.45, 0.3, 0.02, 0.011)
        let model = SteelModel(
            articulations: [
                Self.twoLinkArm(
                    m1: m1, m2: m2, l1: l1, lc1: lc1,
                    lc2: lc2, i1: i1, i2: i2)
            ],
            worlds: 1)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        for q2: Float in [-1.1, -0.4, 0, 0.7, 2.0] {
            state.q = [0.3, q2]
            solver.qdWork = state.qd
            solver.forwardKinematics(state)
            solver.inverseDynamics(state)
            solver.computeTau(state, dt: 0.01)
            solver.massMatrix()

            let c2 = cos(q2)
            let h11 =
                i1 + i2 + m1 * lc1 * lc1
                + m2 * (l1 * l1 + lc2 * lc2 + 2 * l1 * lc2 * c2)
            let h12 = i2 + m2 * (lc2 * lc2 + l1 * lc2 * c2)
            let h22 = i2 + m2 * lc2 * lc2
            let H = solver.H[0]
            XCTAssertEqual(H[0], h11, accuracy: 2e-4 * max(1, abs(h11)))
            XCTAssertEqual(H[1], h12, accuracy: 2e-4 * max(1, abs(h12)))
            XCTAssertEqual(H[2], h12, accuracy: 2e-4 * max(1, abs(h12)))
            XCTAssertEqual(H[3], h22, accuracy: 2e-4 * max(1, abs(h22)))
        }
    }

    func testPendulumGravityTorque() {
        // Hanging pendulum about world Y axis, gravity −Z. Link along +X at
        // q = 0 (horizontal): torque = −m g lc cos(q)·(direction) — derive
        // via energy: V = m g z_com, z_com = −lc sin(q) for rotation about
        // +Y taking +X toward −Z... assert against finite-difference of the
        // potential instead of a hand sign so the convention is self-checked.
        let (m, lc, i0): (Float, Float, Float) = (1.1, 0.4, 0.015)
        let arm = SteelArticulation(
            bodies: [SteelBody(mass: m, inertia: F3(i0, i0, i0), com: F3(lc, 0, 0))],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    axis: F3(0, 1, 0))
            ])
        let model = SteelModel(articulations: [arm], worlds: 1)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)

        func potential(_ q: Float) -> Float {
            state.q = [q]
            solver.forwardKinematics(state)
            return -simd_dot(model.gravity, solver.bodyComWorld[0]) * m
        }
        for q: Float in [-1.2, -0.5, 0.2, 1.0] {
            state.q = [q]
            state.qd = [0]
            solver.qdWork = state.qd
            solver.forwardKinematics(state)
            solver.inverseDynamics(state)
            solver.computeTau(state, dt: 0.01)
            // tau holds −S·f_bias; with zero velocity the only bias is
            // gravity, so tau = −dV/dq.
            let h: Float = 1e-3
            let dV = (potential(q + h) - potential(q - h)) / (2 * h)
            XCTAssertEqual(solver.tau[0], -dV, accuracy: 5e-3 * max(1, abs(dV)))
        }
    }

    func testFreeBodyMassMatrixIsDiagonal() {
        // A free rigid body whose COM sits at the anchor: H must be
        // diag(m, m, m, I_world) with I_world = R I R^T; at identity
        // orientation exactly diag(m,m,m,ix,iy,iz).
        let body = SteelBody(mass: 2.5, inertia: F3(0.1, 0.2, 0.3), com: .zero)
        let art = SteelArticulation(
            bodies: [body],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        let model = SteelModel(articulations: [art], worlds: 1)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        state.q = [0, 0, 1.7, 0, 0, 0, 1]
        solver.qdWork = state.qd
        solver.forwardKinematics(state)
        solver.inverseDynamics(state)
        solver.computeTau(state, dt: 0.01)
        solver.massMatrix()
        let H = solver.H[0]
        let expected: [Float] = [2.5, 2.5, 2.5, 0.1, 0.2, 0.3]
        for i in 0..<6 {
            for j in 0..<6 {
                let want: Float = i == j ? expected[i] : 0
                XCTAssertEqual(
                    H[i * 6 + j], want, accuracy: 1e-5,
                    "H[\(i)][\(j)]")
            }
        }
    }

    func testCholeskySolveRoundTrip() {
        // Random SPD H (via AᵀA + diag) solved against double-precision.
        let n = 7
        var rng = SystemRandomNumberGenerator()
        var A = [Float](repeating: 0, count: n * n)
        for i in 0..<(n * n) { A[i] = Float.random(in: -1...1, using: &rng) }
        var Hm = [Float](repeating: 0, count: n * n)
        for i in 0..<n {
            for j in 0..<n {
                var s: Float = i == j ? 2.0 : 0
                for k in 0..<n { s += A[k * n + i] * A[k * n + j] }
                Hm[i * n + j] = s
            }
        }
        let b = (0..<n).map { _ in Float.random(in: -1...1, using: &rng) }

        // Reference in Double.
        var hd = Hm.map(Double.init)
        var xd = b.map(Double.init)
        for col in 0..<n {  // Gaussian elimination, partial-pivot-free (SPD)
            let piv = hd[col * n + col]
            for r in (col + 1)..<n {
                let f = hd[r * n + col] / piv
                for c2 in col..<n { hd[r * n + c2] -= f * hd[col * n + c2] }
                xd[r] -= f * xd[col]
            }
        }
        for r in stride(from: n - 1, through: 0, by: -1) {
            var s = xd[r]
            for c2 in (r + 1)..<n { s -= hd[r * n + c2] * xd[c2] }
            xd[r] = s / hd[r * n + r]
        }

        // Solver path: reuse the two-link machinery by faking one
        // articulation of size n.
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(1, 1, 1))],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        _ = art
        var L = [Float](repeating: 0, count: n * n)
        let dummy = SteelCPUSolver(
            model: SteelModel(articulations: [art], worlds: 1))
        dummy.choleskyInPlace(from: Hm, into: &L, n: n)
        var x = b
        for i in 0..<n {
            var s = x[i]
            for k in 0..<i { s -= L[i * n + k] * x[k] }
            x[i] = s / L[i * n + i]
        }
        for i in stride(from: n - 1, through: 0, by: -1) {
            var s = x[i]
            for k in (i + 1)..<n { s -= L[k * n + i] * x[k] }
            x[i] = s / L[i * n + i]
        }
        for i in 0..<n {
            XCTAssertEqual(x[i], Float(xd[i]), accuracy: 1e-3 * max(1, abs(Float(xd[i]))))
        }
    }

    func testCholeskyEquilibratesLargePhysicalScaleRange() {
        // A heavy payload above light rotational DOFs produces this kind of
        // diagonal range. The factor must preserve each DOF's scale instead
        // of flooring all pivots relative to the largest body.
        let scale: [Float] = [1e-3, 1e-2, 0.1, 1, 10, 100]
        let n = scale.count
        var h = [Float](repeating: 0, count: n * n)
        for i in 0..<n {
            h[i * n + i] = scale[i] * scale[i]
            if i + 1 < n {
                let coupling = 0.15 * scale[i] * scale[i + 1]
                h[i * n + i + 1] = coupling
                h[(i + 1) * n + i] = coupling
            }
        }
        let expected: [Float] = [0.7, -0.3, 1.2, -0.8, 0.4, 0.9]
        var rhs = [Float](repeating: 0, count: n)
        for i in 0..<n {
            for j in 0..<n { rhs[i] += h[i * n + j] * expected[j] }
        }
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1))],
            joints: [SteelJoint(type: .free, parent: -1, child: 0)])
        let solver = SteelCPUSolver(
            model: SteelModel(articulations: [art], worlds: 1))
        var l = [Float](repeating: 0, count: n * n)
        solver.choleskyInPlace(from: h, into: &l, n: n)
        for i in 0..<n {
            var value = rhs[i]
            for k in 0..<i { value -= l[i * n + k] * rhs[k] }
            rhs[i] = value / l[i * n + i]
        }
        for i in stride(from: n - 1, through: 0, by: -1) {
            var value = rhs[i]
            for k in (i + 1)..<n { value -= l[k * n + i] * rhs[k] }
            rhs[i] = value / l[i * n + i]
        }
        for i in 0..<n {
            XCTAssertEqual(
                rhs[i], expected[i], accuracy: 2e-4,
                "scaled solve x[\(i)]")
        }
    }

    func testImplicitDriveHoldsTargetStiffly() throws {
        // A driven pendulum with very high gains must track its target
        // without instability at dt = 5 ms (the implicit-PD property).
        let arm = SteelArticulation(
            bodies: [
                SteelBody(
                    mass: 1, inertia: F3(0.05, 0.05, 0.05),
                    com: F3(0.3, 0, 0))
            ],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    axis: F3(0, 1, 0), targetKe: 5000, targetKd: 50)
            ])
        let model = SteelModel(articulations: [arm], worlds: 1)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        state.targetPos = [0.8]
        for _ in 0..<400 { try solver.stepChecked(&state, dt: 0.005) }
        XCTAssertEqual(state.q[0], 0.8, accuracy: 0.02)
        XCTAssertEqual(state.qd[0], 0, accuracy: 0.05)
    }
}

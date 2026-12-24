// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Scene
@testable import Solver

/// System-level physics validation against analytical solutions and
/// invariants. No reference engine involved: these gates define correct
/// physics from first principles.
final class SteelSystemTests: XCTestCase {

    static func worldFixedBox() -> SteelArticulation {
        SteelArticulation(
            bodies: [
                SteelBody(
                    mass: 1, inertia: F3(repeating: 0.01),
                    shape: .box(F3(repeating: 0.1)))
            ],
            joints: [
                SteelJoint(
                    type: .fixed, parent: -1, child: 0,
                    parentAnchor: Transform(
                        position: F3(0, 0, 0.05),
                        rotation: Quat(real: 1, imag: .zero)))
            ])
    }

    static func worldFixedContact() -> RigidContactStream {
        var stream = RigidContactStream(capacity: 1)
        stream.append(
            RigidContactRecord(
                shapeA: 0, shapeB: -1, worldIndex: 0,
                pointA: F3(0, 0, -0.1), thicknessA: 0,
                pointB: .zero, thicknessB: 0,
                normal: F3(0, 0, -1), friction: 0.5),
            material: RigidContactMaterial(restitution: 0))
        return stream
    }

    static func freeBox(
        half: F3, mass: Float, friction: Float = 0.6,
        restitution: Float = 0, at position: F3,
        velocity: F3 = .zero
    ) -> SteelArticulation {
        // Solid cuboid principal inertia.
        let ix = mass / 12 * (4 * half.y * half.y + 4 * half.z * half.z)
        let iy = mass / 12 * (4 * half.x * half.x + 4 * half.z * half.z)
        let iz = mass / 12 * (4 * half.x * half.x + 4 * half.y * half.y)
        var joint = SteelJoint(
            type: .free, parent: -1, child: 0,
            parentAnchor: Transform(
                position: position,
                rotation: Quat(real: 1, imag: .zero)))
        joint.armature = 0
        let art = SteelArticulation(
            bodies: [
                SteelBody(
                    mass: mass, inertia: F3(ix, iy, iz),
                    shape: .box(half), friction: friction,
                    restitution: restitution)
            ],
            joints: [joint])
        _ = velocity
        return art
    }

    static func freeSphere(
        radius: Float, mass: Float, friction: Float = 0.6,
        restitution: Float = 0, at position: F3
    ) -> SteelArticulation {
        let i0 = 0.4 * mass * radius * radius
        return SteelArticulation(
            bodies: [
                SteelBody(
                    mass: mass, inertia: F3(repeating: i0),
                    shape: .sphere(radius: radius), friction: friction,
                    restitution: restitution)
            ],
            joints: [
                SteelJoint(
                    type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(
                        position: position,
                        rotation: Quat(real: 1, imag: .zero)))
            ])
    }

    // Contact topology

    func testContactResponseMaskIncludesMovableAncestorsOnly() {
        let chain = SteelArticulation(
            bodies: [
                SteelBody(mass: 1, inertia: F3(repeating: 0.01)),
                SteelBody(mass: 1, inertia: F3(repeating: 0.01)),
            ],
            joints: [
                SteelJoint(type: .revolute, parent: -1, child: 0),
                SteelJoint(type: .fixed, parent: 0, child: 1),
            ])
        let model = SteelModel(
            articulations: [Self.worldFixedBox(), chain], worlds: 1)
        XCTAssertEqual(model.bodyHasResponseDof, [false, true, true])
    }

    func testCPUOmitsContactsBetweenWorldFixedEndpoints() throws {
        var model = SteelModel(
            articulations: [Self.worldFixedBox()], worlds: 1)
        model.contactBodyOfShape = [0]
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        try solver.stepChecked(&state, dt: 0.005)
        XCTAssertEqual(solver.pairBodyA.count, 0)
        XCTAssertEqual(solver.rowCapacityUsage[0].demanded, 0)
        XCTAssertTrue(
            try solver.validatedExternalContactRuns(
                Self.worldFixedContact()
            ).isEmpty)
    }

    // Ballistics

    func testProjectileFlightIsExact() throws {
        // No contacts: q(t) integrates the exact discrete symplectic map;
        // compare against its closed form (v_k = v0 + k g dt;
        // x_k = x0 + Σ v_i dt).
        let model = SteelModel(
            articulations: [
                Self.freeSphere(
                    radius: 0.1, mass: 1,
                    at: F3(0, 0, 50))
            ], worlds: 1)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        state.qd[0] = 3
        state.qd[2] = 2  // v_com = (3, 0, 2)
        let dt: Float = 0.005
        let steps = 200
        for _ in 0..<steps { try solver.stepChecked(&state, dt: dt) }
        let g: Float = -9.81
        let n = Float(steps)
        let vz = 2 + g * dt * n
        // Symplectic Euler: x_k = x0 + dt * Σ_{i=1..k} v_i
        let z = 50 + dt * (2 * n + g * dt * n * (n + 1) / 2)
        let x = Float(0) + 3 * dt * n
        XCTAssertEqual(state.qd[0], 3, accuracy: 1e-4)
        XCTAssertEqual(state.qd[2], vz, accuracy: 1e-3)
        XCTAssertEqual(state.q[0], x, accuracy: 1e-3)
        XCTAssertEqual(state.q[2], z, accuracy: 5e-3)
    }

    // ── Pendulum: finite-amplitude period + bounded energy ──────────────

    func testPendulumPeriodMatchesEllipticIntegral() throws {
        // Point-mass pendulum, length l, released from amplitude θ0.
        // T = 4 √(l/g) K(sin²(θ0/2)).
        let l: Float = 0.7
        let m: Float = 1.2
        let theta0: Float = 1.0
        let arm = SteelArticulation(
            bodies: [SteelBody(mass: m, inertia: F3(repeating: 1e-6), com: F3(0, 0, -l))],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    axis: F3(0, 1, 0))
            ])
        let model = SteelModel(articulations: [arm], worlds: 1)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        state.q = [theta0]
        let dt: Float = 0.0005

        // Detect two successive zero crossings with positive slope → period.
        var crossings: [Float] = []
        var t: Float = 0
        var prev = state.q[0]
        for _ in 0..<40000 {
            try solver.stepChecked(&state, dt: dt)
            t += dt
            if prev < 0 && state.q[0] >= 0 { crossings.append(t) }
            prev = state.q[0]
            if crossings.count == 2 { break }
        }
        XCTAssertEqual(crossings.count, 2, "pendulum failed to oscillate")
        let period = crossings[1] - crossings[0]

        // K(m) via AGM: K = π / (2 agm(1, √(1−m))).
        let mParam = Double(sin(theta0 / 2) * sin(theta0 / 2))
        var a = 1.0, b = (1 - mParam).squareRoot()
        for _ in 0..<10 {
            let an = (a + b) / 2
            b = (a * b).squareRoot()
            a = an
        }
        let K = Double.pi / (2 * a)
        let expected = Float(4 * (Double(l) / 9.81).squareRoot() * K)
        XCTAssertEqual(period, expected, accuracy: 0.01 * expected)
    }

    func testPendulumEnergyBounded() throws {
        // Symplectic: energy oscillates but does not drift over 20k steps.
        let l: Float = 0.5
        let arm = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1e-6), com: F3(0, 0, -l))],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    axis: F3(0, 1, 0))
            ])
        let model = SteelModel(articulations: [arm], worlds: 1)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        state.q = [0.9]
        let dt: Float = 0.001

        func energy() -> Float {
            solver.forwardKinematics(state)
            let h = solver.bodyComWorld[0].z
            let vTip = state.qd[0] * l
            return Float(9.81) * h + 0.5 * vTip * vTip
        }
        let e0 = energy()
        var minE = e0, maxE = e0
        for _ in 0..<20000 {
            try solver.stepChecked(&state, dt: dt)
            let e = energy()
            minE = min(minE, e)
            maxE = max(maxE, e)
        }
        // Bounded oscillation, no secular growth: window stays within 2%.
        XCTAssertLessThan(maxE - minE, 0.02 * max(abs(e0), 1))
    }

    // ── Free-base momentum conservation (the historic Steel leak) ────────

    func testRotatingFreeBaseConservesMomentum() throws {
        // A free base with a hinged arm, no gravity, no contacts: linear and
        // angular momentum about the COM must be conserved while the arm is
        // driven only by initial joint velocity.
        let base = SteelBody(mass: 2, inertia: F3(0.1, 0.12, 0.14))
        let arm = SteelBody(mass: 0.5, inertia: F3(0.01, 0.01, 0.01), com: F3(0.2, 0, 0))
        let art = SteelArticulation(
            bodies: [base, arm],
            joints: [
                SteelJoint(
                    type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(
                        position: F3(0, 0, 1),
                        rotation: Quat(real: 1, imag: .zero))),
                SteelJoint(
                    type: .revolute, parent: 0, child: 1,
                    parentAnchor: Transform(
                        position: F3(0.3, 0, 0),
                        rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 0, 1)),
            ])
        let model = SteelModel(
            articulations: [art], worlds: 1,
            gravity: .zero)
        let solver = SteelCPUSolver(model: model)
        solver.options.angularDamping = 0
        var state = SteelState(model: model)
        state.qd = [0.3, -0.2, 0.1, 0.5, 0.7, -0.4, 2.0]  // tumbling + arm swing

        func momentum() -> (F3, F3) {
            solver.qdWork = state.qd
            solver.forwardKinematics(state)
            solver.inverseDynamics(state)
            var p = F3.zero
            var lTotal = F3.zero
            var com = F3.zero
            var mass: Float = 0
            for b in 0..<model.bodyCount {
                com += solver.bodyComWorld[b] * model.bodyMass[b]
                mass += model.bodyMass[b]
            }
            com /= mass
            for b in 0..<model.bodyCount {
                let origin = solver.articulationOrigin[0]
                let v = solver.bodyV[b]
                let rCom = solver.bodyComWorld[b] - origin
                let vCom = v.lin + simd_cross(v.ang, rCom)
                let m = model.bodyMass[b]
                p += m * vCom
                // Angular momentum about the multibody COM.
                let iWorld =
                    simd_float3x3(solver.bodyQ[b].rotation)
                    * simd_float3x3(diagonal: model.bodyInertia[b])
                    * simd_float3x3(solver.bodyQ[b].rotation).transpose
                lTotal +=
                    iWorld * v.ang
                    + m * simd_cross(solver.bodyComWorld[b] - com, vCom)
            }
            return (p, lTotal)
        }

        let (p0, l0) = momentum()
        for _ in 0..<2000 { try solver.stepChecked(&state, dt: 0.002) }
        let (p1, l1) = momentum()
        XCTAssertLessThan(
            simd_length(p1 - p0), 0.01 * max(simd_length(p0), 0.1),
            "linear momentum leaked: \(p0) → \(p1)")
        XCTAssertLessThan(
            simd_length(l1 - l0), 0.02 * max(simd_length(l0), 0.1),
            "angular momentum leaked: \(l0) → \(l1)")
    }

    // ── Restitution ─────────────────────────────────────────────────────

    func testBounceHeightFollowsRestitution() throws {
        let e: Float = 0.8
        let h0: Float = 1.0
        let r: Float = 0.1
        var model = SteelModel(
            articulations: [
                Self.freeSphere(
                    radius: r, mass: 1, friction: 0.3,
                    restitution: e, at: F3(0, 0, h0 + r))
            ],
            worlds: 1)
        // The built-in primitive path follows the scene default (.average)
        // restitution combine rule, so both colliders author e here.
        model.groundRestitution = e
        let solver = SteelCPUSolver(model: model)
        solver.options.velocityIterations = 4
        var state = SteelState(model: model)
        let dt: Float = 0.001
        // Track apex after first bounce.
        var bounced = false
        var apex: Float = 0
        for _ in 0..<3000 {
            try solver.stepChecked(&state, dt: dt)
            if state.qd[2] > 0.1 { bounced = true }
            if bounced {
                apex = max(apex, state.q[2] - r)
                if state.qd[2] < -0.1 && apex > 0.01 { break }
            }
        }
        XCTAssertTrue(bounced, "sphere never bounced")
        // Impact speed v = √(2 g h); rebound e·v → apex e² h (allow the
        // one-step impact discretization: compare with 8% tolerance).
        XCTAssertEqual(apex, e * e * h0, accuracy: 0.08 * h0)
    }

    func testSlowContactDoesNotBounce() throws {
        // Below the restitution velocity threshold: rests, never rebounds.
        let model = SteelModel(
            articulations: [
                Self.freeSphere(
                    radius: 0.1, mass: 1,
                    restitution: 0.9, at: F3(0, 0, 0.105))
            ],
            worlds: 1)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        var maxUpward: Float = 0
        for _ in 0..<2000 {
            try solver.stepChecked(&state, dt: 0.002)
            maxUpward = max(maxUpward, state.qd[2])
        }
        XCTAssertLessThan(maxUpward, 0.05, "resting sphere bounced")
        XCTAssertEqual(state.q[2], 0.1, accuracy: 0.01)
    }

    func testRestingContactIsStable() throws {
        // Box resting on the plane: no jitter, no sink, no creep over 2k steps.
        let model = SteelModel(
            articulations: [
                Self.freeBox(
                    half: F3(0.1, 0.1, 0.1), mass: 1,
                    at: F3(0, 0, 0.1))
            ], worlds: 1)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        for _ in 0..<2000 { try solver.stepChecked(&state, dt: 0.005) }
        XCTAssertEqual(state.q[0], 0, accuracy: 5e-3)
        XCTAssertEqual(state.q[1], 0, accuracy: 5e-3)
        XCTAssertEqual(state.q[2], 0.1, accuracy: 5e-3)
        XCTAssertLessThan(simd_length(F3(state.qd[0], state.qd[1], state.qd[2])), 0.02)
    }

    func testContactRegularizationSelectsBalancedRows() {
        // Two identical active rows reduce to λ₁ + λ₂ = 1. Ordered hard PGS
        // accepts the first extreme [1, 0]. A small zero-centered diagonal
        // term selects the balanced solution with a predictable load bias.
        func solve(contactHertz: Float?, hardTarget: Bool = false) -> (SIMD2<Float>, Float) {
            let model = SteelModel(
                articulations: [
                    Self.freeSphere(
                        radius: 0.1, mass: 1,
                        at: F3(0, 0, 1))
                ],
                worlds: 1, gravity: .zero)
            var options = SteelOptions()
            options.contactHertz = contactHertz
            options.closureExtraIterations = 0
            let solver = SteelCPUSolver(model: model, options: options)
            let rows = solver.rows[0]
            rows.count = 2
            for i in 0..<2 {
                rows.blockStart[i] = SIMD2(0, -1)
                rows.blockWidth[i] = SIMD2(1, 0)
                rows.J[i * solver.rowStride] = 1
                rows.Y[i * solver.rowStride] = 1
                rows.diag[i] = 1
                rows.rhs[i] = -1
                rows.type[i] = .contact
                rows.contactFlags[i] =
                    hardTarget
                    ? SteelCPUSolver.contactHardTarget : 0
            }
            solver.vOut = Array(repeating: 0, count: model.dofCount)
            solver.gsSolve(
                world: 0, iterations: 128,
                closureIterationsPerIteration: 0,
                unbiased: false, resetLambda: false, dt: 1.0 / 60)
            let g = options.resolvedContactImpedance(
                dt: 1.0 / 60, iterations: options.iterations,
                velocityIterations: options.velocityIterations).contactImpedance
            return (SIMD2(rows.lambda[0], rows.lambda[1]), g)
        }

        let (hard, hardG) = solve(contactHertz: nil)
        XCTAssertEqual(hardG, 0)
        XCTAssertEqual(hard.x + hard.y, 1, accuracy: 1e-6)
        XCTAssertGreaterThan(abs(hard.x - hard.y), 0.99)

        let (compliant, gamma) = solve(contactHertz: 15.0)
        XCTAssertGreaterThan(gamma, 0)
        let regularizedEach = 1 / (2 + gamma)
        XCTAssertEqual(compliant.x, regularizedEach, accuracy: 1e-5)
        XCTAssertEqual(compliant.y, regularizedEach, accuracy: 1e-5)
        XCTAssertEqual(
            compliant.x + compliant.y,
            2 * regularizedEach, accuracy: 1e-5)
        XCTAssertLessThan(abs(compliant.x - compliant.y), 1e-5)

        // Speculative and restitution rows carry an exact velocity target;
        // even a soft contactHertz must leave those rows hard.
        let (exactTarget, _) = solve(contactHertz: 15.0, hardTarget: true)
        XCTAssertEqual(exactTarget.x + exactTarget.y, 1, accuracy: 1e-6)
        XCTAssertGreaterThan(abs(exactTarget.x - exactTarget.y), 0.99)
    }

    func testContactRhsClassifiesOnlySpeculationAndRestitutionAsHard() {
        let model = SteelModel(
            articulations: [
                Self.freeSphere(
                    radius: 0.1, mass: 1,
                    restitution: 1,
                    at: F3(0, 0, 1))
            ],
            worlds: 1, gravity: .zero)
        // steel-metal's analytic impact targets (Newton's default is steel bias), which classify these rows.
        var options = SteelOptions()
        options.impactModel = .analyticTargets
        let solver = SteelCPUSolver(model: model, options: options)
        let row = solver.rows[0]
        row.count = 1
        row.type[0] = .contact
        row.blockStart[0] = SIMD2(0, -1)
        row.blockWidth[0] = SIMD2(1, 0)
        row.J[0] = 1
        row.targetVelocity[0] = 0

        row.phi[0] = 0
        row.restitution[0] = 0
        solver.computeRhs(dt: 0.01)
        XCTAssertEqual(
            row.contactFlags[0], 0,
            "surface contact should remain regularized")

        row.phi[0] = 0.5 * SteelOptions.contactEndGapSlop
        solver.computeRhs(dt: 0.01)
        XCTAssertEqual(
            row.contactFlags[0], SteelCPUSolver.contactHardTarget,
            "every positive gap is speculative")

        row.phi[0] = 2 * SteelOptions.contactEndGapSlop
        solver.computeRhs(dt: 0.01)
        XCTAssertEqual(
            row.contactFlags[0],
            SteelCPUSolver.contactHardTarget
                | SteelCPUSolver.contactInvalidHistory)

        row.phi[0] = 0
        row.restitution[0] = 1
        solver.vHat[0] = -1
        solver.computeRhs(dt: 0.01)
        XCTAssertEqual(
            row.contactFlags[0], 0,
            "acceleration into resting contact is not an incoming impact")
        solver.qdWork[0] = -1
        solver.computeRhs(dt: 0.01)
        XCTAssertEqual(
            row.contactFlags[0],
            SteelCPUSolver.contactHardTarget
                | SteelCPUSolver.contactInvalidHistory | SteelCPUSolver.contactImpact)
    }

    func testContactImpedanceIsBounded() {
        var options = SteelOptions()
        options.contactHertz = -.infinity
        XCTAssertEqual(options.resolvedContactImpedance(dt: 1.0 / 240, iterations: 12, velocityIterations: 0).contactImpedance, 0)

        options.contactHertz = .nan
        XCTAssertEqual(options.resolvedContactImpedance(dt: 1.0 / 240, iterations: 12, velocityIterations: 0).contactImpedance, 0)

        options.contactHertz = 0
        XCTAssertEqual(options.resolvedContactImpedance(dt: 1.0 / 240, iterations: 12, velocityIterations: 0).contactImpedance, 0)

        options.contactHertz = 30.0
        let resolved = options.resolvedContactImpedance(dt: 1.0 / 240, iterations: 12, velocityIterations: 0)
        XCTAssertGreaterThan(resolved.contactImpedance, 0)
        XCTAssertGreaterThan(resolved.contactBeta, 0)
    }

    func testCPUConstraintFamilyDropsWholeContactsAndKeepsStickyStatus() throws {
        let model = SteelModel(articulations: [Self.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.099))], worlds: 1)
        var options = SteelOptions()
        options.frictionModel = .point
        options.constraintFamilies = SteelConstraintFamilyLimits(freeBody: 3)
        let solver = SteelCPUSolver(model: model, options: options)
        var state = SteelState(model: model)
        try solver.stepChecked(&state, dt: 1.0 / 240)
        XCTAssertEqual(solver.constraintOverflow, [true, false])
        XCTAssertThrowsError(try solver.checkConstraintCapacity())
        solver.resetHistory()
        XCTAssertNoThrow(try solver.checkConstraintCapacity())
    }

    func testCPUCapacityIsImmutableAndDropsOnlyCompleteContactBlocks() {
        let model = SteelModel(
            articulations: [
                Self.freeBox(
                    half: F3(repeating: 0.1), mass: 1,
                    at: F3(0, 0, 0.1))
            ], worlds: 1)
        var options = SteelOptions()
        options.frictionModel = .point
        let capacity = SteelCapacity(maxRowsPerWorld: 4)
        let solver = SteelCPUSolver(
            model: model, options: options,
            capacity: capacity)
        var state = SteelState(model: model)
        XCTAssertThrowsError(try solver.stepChecked(&state, dt: 1.0 / 60)) { error in
            guard case SteelStepError.rowCapacityExceeded = error else {
                return XCTFail("unexpected failure: \(error)")
            }
        }

        XCTAssertEqual(solver.capacity, capacity)
        let usage = solver.rowCapacityUsage[0]
        XCTAssertTrue(usage.overflowed)
        XCTAssertEqual(usage.capacity, 4)
        XCTAssertEqual(
            usage.emitted, 3,
            "one complete normal+friction contact block should fit")
        XCTAssertEqual(usage.emitted % 3, 0)
        XCTAssertGreaterThan(usage.demanded, usage.emitted)
    }

    // ── Friction ────────────────────────────────────────────────────────

    /// Gravity tilted instead of the plane: equivalent physics, flat contact.
    func slidingModel(mu: Float, angle: Float) -> (SteelCPUSolver, SteelState) {
        let g: Float = 9.81
        let gravity = F3(g * sin(angle), 0, -g * cos(angle))
        var model = SteelModel(
            articulations: [
                Self.freeBox(
                    half: F3(0.1, 0.1, 0.02), mass: 1,
                    friction: mu, at: F3(0, 0, 0.02))
            ],
            worlds: 1, gravity: gravity)
        model.groundFriction = mu
        let solver = SteelCPUSolver(model: model)
        return (solver, SteelState(model: model))
    }

    func testInclineSticksBelowFrictionAngle() throws {
        let mu: Float = 0.5
        let angle = atan(mu) - 0.08
        let (solver, s0) = slidingModel(mu: mu, angle: angle)
        var state = s0
        for _ in 0..<1000 { try solver.stepChecked(&state, dt: 0.005) }
        XCTAssertEqual(state.q[0], 0, accuracy: 6e-3, "block slid below friction angle")
        XCTAssertLessThan(abs(state.qd[0]), 0.02)
    }

    func testInclineSlidesAboveFrictionAngleAtCorrectRate() throws {
        let mu: Float = 0.3
        let angle = atan(mu) + 0.15
        let (solver, s0) = slidingModel(mu: mu, angle: angle)
        var state = s0
        let dt: Float = 0.002
        let steps = 500
        for _ in 0..<steps { try solver.stepChecked(&state, dt: dt) }
        let g: Float = 9.81
        let aExpected = g * (sin(angle) - mu * cos(angle))
        let vExpected = aExpected * dt * Float(steps)
        XCTAssertEqual(state.qd[0], vExpected, accuracy: 0.05 * vExpected)
    }

    func testSlidingBlockStopsAndStaysStopped() throws {
        // Flat ground, initial velocity, deceleration μg then full stop.
        let mu: Float = 0.4
        let (solver, s0) = slidingModel(mu: mu, angle: 0)
        var state = s0
        state.qd[0] = 2.0
        let dt: Float = 0.002
        var stopStep = -1
        for step in 0..<2000 {
            try solver.stepChecked(&state, dt: dt)
            if stopStep < 0 && abs(state.qd[0]) < 1e-3 { stopStep = step }
        }
        XCTAssertGreaterThan(stopStep, 0, "block never stopped")
        let tStop = Float(stopStep) * dt
        XCTAssertEqual(tStop, 2.0 / (mu * 9.81), accuracy: 0.1)
        XCTAssertLessThan(abs(state.qd[0]), 5e-3, "block crept after stopping")
    }

    // ── Joint limits ────────────────────────────────────────────────────

    func testJointLimitHoldsWithoutEnergyInjection() throws {
        // Pendulum swings into a hard stop and must settle at the limit
        // without gaining energy or penetrating progressively.
        let l: Float = 0.4
        let arm = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 1e-4), com: F3(0, 0, -l))],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    axis: F3(0, 1, 0),
                    limitLower: -0.5, limitUpper: 0.5)
            ])
        let model = SteelModel(articulations: [arm], worlds: 1)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        state.qd = [4.0]  // slam into the upper limit
        var maxQ: Float = -1
        for _ in 0..<4000 {
            try solver.stepChecked(&state, dt: 0.002)
            maxQ = max(maxQ, state.q[0])
        }
        XCTAssertLessThan(maxQ, 0.55, "limit overshoot too large")
        XCTAssertLessThan(state.q[0], 0.52, "limit did not hold")
        XCTAssertGreaterThan(state.q[0], -0.52)
    }

    // ── Velocity limits ─────────────────────────────────────────────────

    func testVelocityLimitSaturatesDrivenJoint() throws {
        // Strong drive toward a far target; qd must saturate at the limit.
        let arm = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.02))],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    axis: F3(0, 1, 0), targetKe: 500, targetKd: 5,
                    velocityLimit: 1.5)
            ])
        let model = SteelModel(articulations: [arm], worlds: 1, gravity: .zero)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        state.targetPos = [30]  // far away: drive wants huge speed
        var maxSpeed: Float = 0
        for _ in 0..<600 {
            try solver.stepChecked(&state, dt: 0.005)
            maxSpeed = max(maxSpeed, abs(state.qd[0]))
        }
        XCTAssertLessThan(maxSpeed, 1.6, "velocity limit exceeded")
        XCTAssertGreaterThan(maxSpeed, 1.3, "drive failed to reach the limit")
    }

    // ── Speculative contacts ────────────────────────────────────────────

    func testFastSphereDoesNotTunnel() throws {
        // v·dt = 10·0.005 = 5 cm ≫ margin: the speculative closing allowance
        // must catch the surface without tunneling.
        let model = SteelModel(
            articulations: [
                Self.freeSphere(
                    radius: 0.05, mass: 1,
                    at: F3(0, 0, 0.5))
            ], worlds: 1)
        let solver = SteelCPUSolver(model: model)
        var state = SteelState(model: model)
        state.qd[2] = -10
        var minZ: Float = 1
        for _ in 0..<200 {
            try solver.stepChecked(&state, dt: 0.005)
            minZ = min(minZ, state.q[2])
        }
        XCTAssertGreaterThan(minZ, 0.0, "sphere tunneled through the plane")
        XCTAssertEqual(state.q[2], 0.05, accuracy: 0.02)
    }

    // ── Convergence & batching ──────────────────────────────────────────

    func testStackConvergesAndStands() throws {
        let boxes = (0..<4).map { i in
            Self.freeBox(
                half: F3(0.1, 0.1, 0.05), mass: 1,
                at: F3(0, 0, 0.05 + Float(i) * 0.1001))
        }
        let model = SteelModel(articulations: boxes, worlds: 1)
        let solver = SteelCPUSolver(model: model)
        solver.options.iterations = 16
        var state = SteelState(model: model)
        for _ in 0..<1000 { try solver.stepChecked(&state, dt: 0.005) }
        for i in 0..<4 {
            let z = state.q[i * 7 + 2]
            let want = 0.05 + Float(i) * 0.1
            XCTAssertEqual(z, want, accuracy: 0.02, "box \(i) misplaced")
        }
    }

    func testWorldsAreIndependentAndDeterministic() throws {
        // Two identical worlds step identically; a third perturbed world
        // must not affect them (island independence), and repeat runs are
        // bit-identical (determinism).
        func run(perturbThird: Bool) throws -> [Float] {
            let art = Self.freeBox(
                half: F3(0.1, 0.1, 0.1), mass: 1,
                at: F3(0, 0, 0.3))
            let model = SteelModel(articulations: [art], worlds: 3)
            let solver = SteelCPUSolver(model: model)
            var state = SteelState(model: model)
            if perturbThird { state.qd[2 * 6 + 0] = 3.0 }
            for _ in 0..<200 { try solver.stepChecked(&state, dt: 0.005) }
            return state.q
        }
        let a = try run(perturbThird: false)
        let b = try run(perturbThird: false)
        let c = try run(perturbThird: true)
        XCTAssertEqual(a, b, "determinism violated")
        for i in 0..<7 {
            XCTAssertEqual(a[i], c[i], "world 0 affected by world 2")
            XCTAssertEqual(a[7 + i], c[7 + i], "world 1 affected by world 2")
        }
    }
}

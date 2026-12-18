// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import Metal
import simd
import Scene
@testable import Solver

/// CPU-vs-Metal agreement + system-level physics on the GPU + throughput.
/// The CPU solver is the oracle: identical formulas, so trajectories agree
/// to fp32 accumulation tolerances over contact-rich horizons.
final class SteelMetalSolverTests: XCTestCase {

    override func setUpWithError() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
    }

    /// A mixed scene exercising every row type: driven+limited pendulum arm,
    /// a bouncing sphere, and a box sliding into rest.
    static func mixedWorld() -> [SteelArticulation] {
        let arm = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(0.02, 0.02, 0.02), com: F3(0.3, 0, 0))],
            joints: [
                SteelJoint(
                    type: .revolute, parent: -1, child: 0,
                    parentAnchor: Transform(
                        position: F3(0, 0, 1),
                        rotation: Quat(real: 1, imag: .zero)),
                    axis: F3(0, 1, 0), targetKe: 80, targetKd: 4,
                    limitLower: -1.2, limitUpper: 1.2,
                    velocityLimit: 6)
            ])
        let sphere = SteelSystemTests.freeSphere(
            radius: 0.1, mass: 0.7,
            restitution: 0.6,
            at: F3(0.8, 0, 0.6))
        let box = SteelSystemTests.freeBox(
            half: F3(0.08, 0.08, 0.08), mass: 1.2,
            at: F3(-0.6, 0, 0.08))
        return [arm, sphere, box]
    }

    func trajectories(
        worlds: Int, steps: Int, dt: Float,
        velocityIterations: Int = 0
    )
        throws -> (cpu: SteelState, gpu: SteelState)
    {
        let modelCPU = SteelModel(articulations: Self.mixedWorld(), worlds: worlds)
        let cpu = SteelCPUSolver(model: modelCPU)
        cpu.options.velocityIterations = velocityIterations
        var sc = SteelState(model: modelCPU)
        sc.targetPos = sc.targetPos.enumerated().map { i, _ in
            // Drive the arm joints toward 0.7 in every world.
            modelCPU.targetKe[i] > 0 ? 0.7 : 0
        }
        sc.qd[modelCPU.dofCount - 6] = 1.5  // kick the last box sideways

        let gpu = try SteelMetalSolver(model: modelCPU)
        gpu.options.velocityIterations = velocityIterations
        var sg = sc
        gpu.upload(sg)

        for _ in 0..<steps { cpu.step(&sc, dt: dt) }
        try gpu.run(steps: steps, dt: dt)
        gpu.download(into: &sg)
        return (sc, sg)
    }

    func testMetalMatchesCPUShortHorizon() throws {
        let (c, g) = try trajectories(worlds: 3, steps: 50, dt: 0.005)
        for i in 0..<c.q.count {
            XCTAssertEqual(
                c.q[i], g.q[i], accuracy: 2e-3,
                "q[\(i)] diverged: cpu=\(c.q[i]) gpu=\(g.q[i])")
        }
        for i in 0..<c.qd.count {
            XCTAssertEqual(
                c.qd[i], g.qd[i], accuracy: 2e-2,
                "qd[\(i)] diverged")
        }
    }

    func testMetalMatchesCPUWithVelocityPass() throws {
        let (c, g) = try trajectories(
            worlds: 2, steps: 50, dt: 0.005,
            velocityIterations: 4)
        for i in 0..<c.q.count {
            XCTAssertEqual(c.q[i], g.q[i], accuracy: 2e-3, "q[\(i)] diverged")
        }
    }

    /// Newton's first-order rotation update, `normalize(r + 0.5 (w, 0) r dt)` (kernels.py
    /// `jcalc_integrate`), from the identity: `normalize(1, w dt / 2)`.
    func testBallJointUsesNewtonFirstOrderRotationOnCPUAndMetal() throws {
        let art = SteelArticulation(
            bodies: [SteelBody(mass: 1, inertia: F3(repeating: 0.2))],
            joints: [SteelJoint(type: .ball, parent: -1, child: 0)])
        let model = SteelModel(
            articulations: [art], worlds: 1,
            gravity: .zero)
        var initial = SteelState(model: model)
        initial.qd = [3, -4, 5]
        let dt: Float = 0.05

        let cpu = SteelCPUSolver(model: model)
        var cpuState = initial
        cpu.step(&cpuState, dt: dt)

        let metal = try SteelMetalSolver(model: model)
        metal.upload(initial)
        try metal.run(steps: 1, dt: dt)
        var metalState = initial
        metal.download(into: &metalState)

        let w = F3(3, -4, 5)
        let expected = Quat(real: 1, imag: 0.5 * dt * w).normalized
        let expectedQ = [
            expected.imag.x, expected.imag.y,
            expected.imag.z, expected.real,
        ]
        for i in 0..<4 {
            XCTAssertEqual(cpuState.q[i], expectedQ[i], accuracy: 2e-6)
            XCTAssertEqual(metalState.q[i], expectedQ[i], accuracy: 2e-6)
        }
    }

    func testStageLevelParityWithExaggeratedContactRegularization() throws {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1,
                    at: F3(0, 0, 0.095))
            ],
            worlds: 1)
        var options = SteelOptions()
        options.iterations = 4
        options.velocityIterations = 2
        options.contactRegularization = 0.5
        options.patchWrenchContacts = false
        let capacity = SteelCapacity(maxRowsPerWorld: 64)

        let cpu = SteelCPUSolver(
            model: model, options: options,
            capacity: capacity)
        var cpuState = SteelState(model: model)
        cpu.step(&cpuState, dt: 0.005)
        let cpuStages = cpu.debugSnapshot(state: cpuState)

        let metal = try SteelMetalSolver(
            model: model, options: options,
            capacity: capacity)
        metal.upload(SteelState(model: model))
        try metal.run(steps: 1, dt: 0.005)
        let metalStages = metal.debugSnapshot()

        XCTAssertEqual(cpuStages.rowCount, metalStages.rowCount)
        XCTAssertEqual(cpuStages.rowTypes, metalStages.rowTypes)
        XCTAssertEqual(cpuStages.rowBlockStarts, metalStages.rowBlockStarts)
        XCTAssertEqual(cpuStages.rowBlockWidths, metalStages.rowBlockWidths)
        func equal(
            _ cpuValues: [Float], _ metalValues: [Float],
            accuracy: Float, _ label: String
        ) {
            XCTAssertEqual(cpuValues.count, metalValues.count, label)
            for i in 0..<min(cpuValues.count, metalValues.count) {
                XCTAssertEqual(
                    cpuValues[i], metalValues[i], accuracy: accuracy,
                    "\(label)[\(i)]")
            }
        }
        equal(
            cpuStages.jacobian, metalStages.jacobian,
            accuracy: 2e-5, "J")
        equal(
            cpuStages.response, metalStages.response,
            accuracy: 3e-5, "Y")
        equal(
            cpuStages.diagonal, metalStages.diagonal,
            accuracy: 3e-5, "diag")
        equal(
            cpuStages.positionRHS, metalStages.positionRHS,
            accuracy: 2e-5, "position RHS")
        equal(
            cpuStages.velocityRHS, metalStages.velocityRHS,
            accuracy: 2e-5, "velocity RHS")
        equal(
            cpuStages.positionImpulses, metalStages.positionImpulses,
            accuracy: 5e-4, "position impulse")
        equal(
            cpuStages.finalVelocities, metalStages.finalVelocities,
            accuracy: 5e-4, "final velocity")
    }

    func testExactContactTargetsBypassRegularizationOnMetal() throws {
        func run(
            _ model: SteelModel, initial: SteelState,
            regularization: Float,
            metal: Bool
        ) throws -> SteelState {
            var options = SteelOptions()
            options.iterations = 1
            options.velocityIterations = 0
            options.contactRegularization = regularization
            options.patchWrenchContacts = false
            var state = initial
            if metal {
                let solver = try SteelMetalSolver(
                    model: model, options: options,
                    capacity: SteelCapacity(maxRowsPerWorld: 64))
                solver.upload(state)
                try solver.run(steps: 1, dt: 0.005)
                solver.download(into: &state)
            } else {
                SteelCPUSolver(model: model, options: options)
                    .step(&state, dt: 0.005)
            }
            return state
        }

        // A positive-gap row prescribes the closing speed that lands exactly
        // at the surface. Proximal load balancing must not soften it.
        let speculativeModel = SteelModel(
            articulations: [
                SteelSystemTests.freeSphere(
                    radius: 0.1, mass: 1, friction: 0,
                    at: F3(0, 0, 0.102))
            ], worlds: 1, gravity: .zero)
        var speculativeInitial = SteelState(model: speculativeModel)
        speculativeInitial.qd[2] = -1
        let speculativeHard = try run(
            speculativeModel, initial: speculativeInitial,
            regularization: 0, metal: false)

        // Restitution likewise owns an exact rebound target.
        var bounceModel = SteelModel(
            articulations: [
                SteelSystemTests.freeSphere(
                    radius: 0.1, mass: 1, friction: 0, restitution: 1,
                    at: F3(0, 0, 0.1))
            ], worlds: 1, gravity: .zero)
        bounceModel.groundRestitution = 1
        var bounceInitial = SteelState(model: bounceModel)
        bounceInitial.qd[2] = -1
        let bounceHard = try run(
            bounceModel, initial: bounceInitial,
            regularization: 0, metal: false)

        let speculative = try run(
            speculativeModel, initial: speculativeInitial,
            regularization: 1, metal: true)
        XCTAssertEqual(
            speculative.qd[2], speculativeHard.qd[2],
            accuracy: 2e-5, "speculative")

        let bounce = try run(
            bounceModel, initial: bounceInitial,
            regularization: 1, metal: true)
        XCTAssertEqual(
            bounce.qd[2], bounceHard.qd[2],
            accuracy: 2e-5, "restitution")
    }

    func testPersistentWarmHistoryReleasesOnLiftOff() throws {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1,
                    at: F3(0, 0, 0.1))
            ], worlds: 1)
        var options = SteelOptions()
        options.iterations = 4
        options.velocityIterations = 0
        options.contactRegularization = 1
        let dt: Float = 0.002

        let cpu = SteelCPUSolver(model: model, options: options)
        var cpuState = SteelState(model: model)
        for _ in 0..<20 { cpu.step(&cpuState, dt: dt) }
        cpuState.q[2] += 0.002
        cpuState.qd[2] = 0.05
        cpu.gravity = .zero
        cpu.step(&cpuState, dt: dt)
        let cpuSnapshot = cpu.debugSnapshot(state: cpuState)

        let metal = try SteelMetalSolver(model: model, options: options)
        var metalState = SteelState(model: model)
        metal.upload(metalState)
        try metal.run(steps: 20, dt: dt)
        metal.download(into: &metalState)
        metalState.q[2] += 0.002
        metalState.qd[2] = 0.05
        metal.gravity = .zero
        // Full state edits preserve history unless resetSolverHistory is true.
        metal.upload(metalState)
        try metal.run(steps: 1, dt: dt)
        metal.download(into: &metalState)
        let metalSnapshot = metal.debugSnapshot()

        func maxNormal(_ snapshot: SteelDebugSnapshot) -> Float {
            var result: Float = 0
            for row in snapshot.rowTypes.indices
            where snapshot.rowTypes[row]
                == SteelCPUSolver.RowType.contact.rawValue
            {
                result = max(result, abs(snapshot.positionImpulses[row]))
            }
            return result
        }
        XCTAssertLessThan(maxNormal(cpuSnapshot), 1e-4)
        XCTAssertLessThan(maxNormal(metalSnapshot), 1e-4)
        XCTAssertGreaterThan(cpuState.qd[2], 0)
        XCTAssertGreaterThan(metalState.qd[2], 0)
    }

    func testMetalReportsDispatchStageTimings() throws {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1,
                    at: F3(0, 0, 0.1))
            ], worlds: 16)
        let metal = try SteelMetalSolver(model: model)
        metal.upload(SteelState(model: model))
        let timing: SteelStageTimings
        do {
            timing = try metal.runProfiled(dt: 0.005)
        } catch SteelMetalRunError.profilingUnavailable(let reason) {
            throw XCTSkip("Metal timestamps unavailable: \(reason)")
        }
        XCTAssertGreaterThan(timing.total, 0)
        XCTAssertGreaterThan(timing.fusedDynamicsMassFactor, 0)
        XCTAssertGreaterThan(timing.contactProduction, 0)
        XCTAssertGreaterThan(timing.contactRowAssembly, 0)
        XCTAssertGreaterThan(timing.responseSolve, 0)
        XCTAssertGreaterThan(timing.warmStart, 0)
        XCTAssertGreaterThan(timing.positionPGS, 0)
        XCTAssertGreaterThan(timing.warmPersistence, 0)
        XCTAssertGreaterThan(timing.integration, 0)
        XCTAssertLessThanOrEqual(
            timing.fusedDynamicsMassFactor + timing.contactProduction
                + timing.contactRowAssembly + timing.responseSolve
                + timing.warmStart + timing.positionPGS
                + timing.warmPersistence + timing.velocityPGS
                + timing.integration,
            timing.total * 1.01)
    }

    func testInclineFrictionMatchesAnalyticPositionOnCPUAndMetal() throws {
        let g: Float = 9.81
        let dt: Float = 0.002
        let steps = 500
        let duration = dt * Float(steps)

        func run(
            mu: Float, angle: Float
        ) throws
            -> (expected: Float, cpu: Float, metal: Float)
        {
            let gravity = F3(g * sin(angle), 0, -g * cos(angle))
            var model = SteelModel(
                articulations: [
                    SteelSystemTests.freeBox(
                        half: F3(0.1, 0.1, 0.02), mass: 1,
                        friction: mu, at: F3(0, 0, 0.02))
                ],
                worlds: 1, gravity: gravity)
            // The pair combiner averages body and ground coefficients. Give
            // both sides the same authored value so the analytic μ is exact.
            model.groundFriction = mu

            let cpu = SteelCPUSolver(model: model)
            var cpuState = SteelState(model: model)
            for _ in 0..<steps { cpu.step(&cpuState, dt: dt) }

            let metal = try SteelMetalSolver(model: model)
            var metalState = SteelState(model: model)
            metal.upload(metalState)
            try metal.run(steps: steps, dt: dt)
            metal.download(into: &metalState)

            let acceleration =
                mu < tan(angle)
                ? g * (sin(angle) - mu * cos(angle)) : 0
            return (
                0.5 * acceleration * duration * duration,
                cpuState.q[0], metalState.q[0]
            )
        }

        let sliding = try run(mu: 0.3, angle: atan(0.3) + 0.15)
        XCTAssertEqual(
            sliding.cpu, sliding.expected,
            accuracy: 0.04 * sliding.expected)
        XCTAssertEqual(
            sliding.metal, sliding.expected,
            accuracy: 0.04 * sliding.expected)
        XCTAssertEqual(sliding.metal, sliding.cpu, accuracy: 2e-3)

        let sticking = try run(mu: 0.5, angle: atan(0.5) - 0.08)
        XCTAssertEqual(sticking.expected, 0)
        XCTAssertEqual(sticking.cpu, 0, accuracy: 6e-3)
        XCTAssertEqual(sticking.metal, 0, accuracy: 6e-3)
    }

    func testCoupledPatchFrictionKeepsDiagonalSlidingIsotropic() throws {
        let mu: Float = 0.2
        let tangentGravity: Float = 4
        let normalGravity: Float = 9.81
        let dt: Float = 0.002
        let steps = 300
        var model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(0.1, 0.1, 0.02), mass: 1,
                    friction: mu, at: F3(0, 0, 0.02))
            ],
            worlds: 1,
            gravity: F3(tangentGravity, tangentGravity, -normalGravity))
        model.groundFriction = mu
        var options = SteelOptions()
        // steel-metal's patch wrench, friction law (not Newton's defaults)
        options.patchWrenchContacts = true
        options.frictionModel = .steelMetal
        options.iterations = 1
        options.velocityIterations = 0

        let cpu = SteelCPUSolver(model: model, options: options)
        var cpuState = SteelState(model: model)
        for _ in 0..<steps { cpu.step(&cpuState, dt: dt) }

        let metal = try SteelMetalSolver(model: model, options: options)
        var metalState = SteelState(model: model)
        metal.upload(metalState)
        try metal.run(steps: steps, dt: dt)
        metal.download(into: &metalState)

        let duration = dt * Float(steps)
        let componentAcceleration =
            tangentGravity
            - mu * normalGravity / sqrt(2)
        let expected = 0.5 * componentAcceleration * duration * duration
        XCTAssertEqual(cpuState.q[0], cpuState.q[1], accuracy: 2e-3)
        XCTAssertEqual(metalState.q[0], metalState.q[1], accuracy: 2e-3)
        XCTAssertEqual(cpuState.q[0], expected, accuracy: 0.04)
        XCTAssertEqual(metalState.q[0], expected, accuracy: 0.04)
        XCTAssertEqual(metalState.q[0], cpuState.q[0], accuracy: 2e-3)
        XCTAssertEqual(metalState.q[1], cpuState.q[1], accuracy: 2e-3)
    }

    func testCoupledPatchFrictionSolvesAsymmetricTangentMetric() throws {
        let mu: Float = 0.2
        let tangentGravity = F3(5, 2, 0)
        let normalGravity: Float = 9.81
        let dt: Float = 0.002
        let steps = 300
        let half = F3(0.16, 0.07, 0.02)
        let rotation =
            (Quat(angle: 0.43, axis: F3(0, 0, 1))
            * Quat(angle: 0.12, axis: F3(0, 1, 0))
            * Quat(angle: 0.18, axis: F3(1, 0, 0))).normalized
        let matrix = simd_float3x3(rotation)
        let supportHeight =
            abs(matrix.columns.0.z) * half.x
            + abs(matrix.columns.1.z) * half.y
            + abs(matrix.columns.2.z) * half.z
        var free = SteelSystemTests.freeBox(
            half: half, mass: 1, friction: mu,
            at: F3(0, 0, supportHeight))
        free.joints[0].parentAnchor = Transform(
            position: F3(0, 0, supportHeight), rotation: rotation)
        var model = SteelModel(
            articulations: [free], worlds: 1,
            gravity: tangentGravity + F3(0, 0, -normalGravity))
        model.groundFriction = mu
        var options = SteelOptions()
        // steel-metal's patch wrench, friction law (not Newton's defaults)
        options.patchWrenchContacts = true
        options.frictionModel = .steelMetal
        options.iterations = 1
        options.velocityIterations = 0

        // Prove this scene exercises the off-diagonal effective mass that the
        // old pair of independent scalar divisions ignored.
        let probe = SteelCPUSolver(model: model, options: options)
        var probeState = SteelState(model: model)
        probe.step(&probeState, dt: dt)
        let rows = probe.rows[0]
        let first = (0..<rows.count).first {
            rows.type[$0] == .friction
                && $0 + 1 < rows.count
                && rows.type[$0 + 1] == .friction
        }
        XCTAssertNotNil(first)
        if let first {
            func coupling(test: Int, response: Int) -> Float {
                var value: Float = 0
                for testSlot in 0..<2 {
                    let testWidth = Int(rows.blockWidth[test][testSlot])
                    let testStart = Int(rows.blockStart[test][testSlot])
                    for responseSlot in 0..<2 {
                        let responseWidth = Int(
                            rows.blockWidth[response][responseSlot])
                        guard testWidth > 0, responseWidth > 0,
                            Int(rows.blockStart[response][responseSlot])
                                == testStart
                        else { continue }
                        let jBase =
                            test * probe.rowStride
                            + testSlot * probe.blockDofs
                        let yBase =
                            response * probe.rowStride
                            + responseSlot * probe.blockDofs
                        for k in 0..<min(testWidth, responseWidth) {
                            value += rows.J[jBase + k] * rows.Y[yBase + k]
                        }
                    }
                }
                return value
            }
            let cross =
                0.5
                * (coupling(test: first, response: first + 1)
                    + coupling(test: first + 1, response: first))
            XCTAssertGreaterThan(abs(cross), 0.01)
        }
        let metalProbe = try SteelMetalSolver(model: model, options: options)
        metalProbe.upload(SteelState(model: model))
        try metalProbe.run(steps: 1, dt: dt)
        let cpuProbe = probe.debugSnapshot(state: probeState)
        let gpuProbe = metalProbe.debugSnapshot()
        XCTAssertEqual(
            cpuProbe.positionImpulses.count,
            gpuProbe.positionImpulses.count)
        for row
            in 0..<min(
                cpuProbe.positionImpulses.count,
                gpuProbe.positionImpulses.count)
        {
            XCTAssertEqual(
                cpuProbe.positionImpulses[row],
                gpuProbe.positionImpulses[row], accuracy: 5e-4,
                "one-sweep impulse[\(row)]")
        }

        let cpu = SteelCPUSolver(model: model, options: options)
        var cpuState = SteelState(model: model)
        for _ in 0..<steps { cpu.step(&cpuState, dt: dt) }

        let metal = try SteelMetalSolver(model: model, options: options)
        var metalState = SteelState(model: model)
        metal.upload(metalState)
        try metal.run(steps: steps, dt: dt)
        metal.download(into: &metalState)

        let tangentMagnitude = simd_length(tangentGravity)
        let expectedAcceleration =
            tangentGravity
            * (1 - mu * normalGravity / tangentMagnitude)
        let duration = Float(steps) * dt
        let expected = 0.5 * expectedAcceleration * duration * duration
        XCTAssertEqual(cpuState.q[0], expected.x, accuracy: 0.04)
        XCTAssertEqual(cpuState.q[1], expected.y, accuracy: 0.04)
        // Contact-feature churn can diverge slightly over 300 tilted steps;
        // the one-sweep impulses above are the strict backend parity gate.
        XCTAssertEqual(metalState.q[0], cpuState.q[0], accuracy: 5e-3)
        XCTAssertEqual(metalState.q[1], cpuState.q[1], accuracy: 5e-3)
    }

    func testMetalCapacityReportsOverflowAtCompleteContactBoundary() throws {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1))
            ],
            worlds: 1)
        var options = SteelOptions()
        // steel-metal's friction law (not Newton's defaults)
        options.frictionModel = .steelMetal
        options.patchWrenchContacts = false
        let gpu = try SteelMetalSolver(
            model: model, options: options,
            capacity: SteelCapacity(maxRowsPerWorld: 4))
        gpu.upload(SteelState(model: model))
        XCTAssertThrowsError(try gpu.run(steps: 1, dt: 1.0 / 60)) { error in
            guard case SteelMetalRunError.rowCapacityExceeded = error else {
                return XCTFail("unexpected error: \(error)")
            }
        }
        let usage = gpu.rowCapacityUsage[0]
        XCTAssertTrue(usage.overflowed)
        XCTAssertEqual(usage.emitted, 3)
        XCTAssertEqual(usage.emitted % 3, 0)
        XCTAssertGreaterThan(usage.demanded, usage.emitted)
    }

    func testMetalOmitsContactsBetweenWorldFixedEndpoints() throws {
        var model = SteelModel(
            articulations: [SteelSystemTests.worldFixedBox()], worlds: 1)
        model.contactBodyOfShape = [0]
        let gpu = try SteelMetalSolver(model: model)
        gpu.upload(SteelState(model: model))
        try gpu.run(steps: 1, dt: 0.005)
        XCTAssertEqual(gpu.pairCount, 0)
        XCTAssertEqual(gpu.rowCapacityUsage[0].demanded, 0)
        XCTAssertEqual(
            try gpu.prepareExternalContacts(
                SteelSystemTests.worldFixedContact()), 0)
    }

    func testMetalLongHorizonPhysicsGates() throws {
        // Independent of the CPU: after 600 steps the arm sits at its drive
        // target, the sphere rests on the plane, the box has stopped inside
        // its friction stopping distance.
        let model = SteelModel(articulations: Self.mixedWorld(), worlds: 8)
        let gpu = try SteelMetalSolver(model: model)
        var s = SteelState(model: model)
        s.targetPos = s.targetPos.enumerated().map { i, _ in
            model.targetKe[i] > 0 ? 0.7 : 0
        }
        gpu.upload(s)
        try gpu.run(steps: 600, dt: 0.005)
        gpu.download(into: &s)
        for w in 0..<8 {
            let coordBase = w * (1 + 7 + 7)
            XCTAssertEqual(
                s.q[coordBase], 0.7, accuracy: 0.05,
                "world \(w): arm off target")
            let sphereZ = s.q[coordBase + 1 + 2]
            XCTAssertEqual(
                sphereZ, 0.1, accuracy: 0.02,
                "world \(w): sphere not resting")
            let boxZ = s.q[coordBase + 8 + 2]
            XCTAssertEqual(
                boxZ, 0.08, accuracy: 0.02,
                "world \(w): box not resting")
        }
    }

    func testMetalDeterminism() throws {
        let (a, _) = try trajectories(worlds: 2, steps: 30, dt: 0.005)
        _ = a
        let model = SteelModel(articulations: Self.mixedWorld(), worlds: 2)
        func run() throws -> [Float] {
            let gpu = try SteelMetalSolver(model: model)
            var s = SteelState(model: model)
            gpu.upload(s)
            try gpu.run(steps: 40, dt: 0.005)
            gpu.download(into: &s)
            return s.q
        }
        let r1 = try run()
        let r2 = try run()
        XCTAssertEqual(r1, r2, "Metal trajectories are not bit-deterministic")
    }

    func testBipedThroughput() throws {
        try skipUnlessPerformanceReady()
        // Humanoid-shaped workload: free base + two 3-link legs per world
        // (13 bodies... 7 bodies, 12 DOFs), ground contacts, drives, limits.
        let worlds = 1024
        let model = SteelModel(
            articulations: [SteelChainTests.freeBaseBiped()], worlds: worlds)
        let gpu = try SteelMetalSolver(model: model)
        var s = SteelState(model: model)
        for d in 0..<model.dofCount where model.targetKe[d] > 0 {
            s.targetPos[d] = 0.3
        }
        gpu.upload(s)
        try gpu.run(steps: 10, dt: 0.004)
        let steps = 250
        let t0 = Date()
        try gpu.run(steps: steps, dt: 0.004)
        let dt = Date().timeIntervalSince(t0)
        gpu.download(into: &s)
        let worldSteps = Double(worlds * steps) / dt
        print(
            "Steel Metal biped throughput: \(Int(worldSteps)) world-steps/s "
                + "(\(worlds) worlds x 12 dofs, \(steps) steps in " + String(format: "%.3f", dt) + "s)")
        XCTAssertTrue(s.q.allSatisfy { $0.isFinite })
        XCTAssertGreaterThan(worldSteps, 100_000)
    }

    func testThroughput() throws {
        try skipUnlessPerformanceReady()
        // Throughput-oriented acceptance: batched worlds, steps/s reported.
        let worlds = 512
        let model = SteelModel(articulations: Self.mixedWorld(), worlds: worlds)
        let gpu = try SteelMetalSolver(model: model)
        var s = SteelState(model: model)
        gpu.upload(s)
        try gpu.run(steps: 10, dt: 0.005)  // warm up + pipeline compile
        let steps = 200
        let t0 = Date()
        try gpu.run(steps: steps, dt: 0.005)
        let dt = Date().timeIntervalSince(t0)
        gpu.download(into: &s)
        let worldSteps = Double(worlds * steps) / dt
        print(
            "Steel Metal throughput: \(Int(worldSteps)) world-steps/s "
                + "(\(worlds) worlds, \(steps) steps in \(String(format: "%.3f", dt))s)")
        XCTAssertGreaterThan(
            worldSteps, 50_000,
            "throughput regression: \(Int(worldSteps)) world-steps/s")
        // Sanity: physics survived the benchmark.
        XCTAssertTrue(s.q.allSatisfy { $0.isFinite })
    }

    func testTargetWorkloadBenchmarkMatrix() throws {
        try skipUnlessPerformanceReady()
        struct Workload {
            let name: String
            let worlds: Int
            let articulations: [SteelArticulation]
            let capacity: SteelCapacity
        }
        let free = SteelSystemTests.freeBox(
            half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1))
        let mechanism = SteelChainTests.freeBaseBiped()
        let contactStress = (0..<4).map { index in
            SteelSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1,
                at: F3(
                    Float(index % 2) * 0.03,
                    Float(index / 2) * 0.03, 0.095))
        }
        let matrix = [
            Workload(
                name: "free-bodies", worlds: 1_024,
                articulations: [free],
                capacity: SteelCapacity(maxRowsPerWorld: 64)),
            Workload(
                name: "small-mechanisms", worlds: 1_024,
                articulations: [mechanism],
                capacity: SteelCapacity(maxRowsPerWorld: 96)),
            Workload(
                name: "humanoids", worlds: 256,
                articulations: [mechanism, mechanism],
                capacity: SteelCapacity(maxRowsPerWorld: 128)),
            Workload(
                name: "contact-stress", worlds: 256,
                articulations: contactStress,
                capacity: SteelCapacity(maxRowsPerWorld: 192)),
        ]
        for workload in matrix {
            let model = SteelModel(
                articulations: workload.articulations,
                worlds: workload.worlds)
            let solver = try SteelMetalSolver(
                model: model,
                capacity: workload.capacity)
            var state = SteelState(model: model)
            solver.upload(state)
            try solver.run(steps: 8, dt: 0.004)
            let steps = 600
            let start = Date()
            try solver.run(steps: steps, dt: 0.004)
            let seconds = Date().timeIntervalSince(start)
            solver.download(into: &state)
            let throughput = Double(workload.worlds * steps) / seconds
            let occupancy = solver.rowCapacityUsage.map(\.emitted).max() ?? 0
            print(
                String(
                    format:
                        "Steel matrix %-18@ %4d worlds %2d dofs/world %3d rows  %9.0f world-steps/s",
                    workload.name as NSString, workload.worlds,
                    model.dofCount / workload.worlds, occupancy, throughput))
            XCTAssertTrue(state.q.allSatisfy(\.isFinite), workload.name)
            XCTAssertFalse(
                solver.rowCapacityUsage.contains(where: \.overflowed),
                workload.name)
            XCTAssertGreaterThan(throughput, 0, workload.name)
        }
    }

    func testExternalPairGapColdStartsReappearingContact() throws {
        var model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1,
                    at: F3(0, 0, 0.1))
            ],
            worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        let solver = try SteelMetalSolver(
            model: model,
            capacity: SteelCapacity(
                maxRowsPerWorld: 16,
                maxContactPairsPerWorld: 1))
        var contact = RigidContactStream(capacity: 1)
        contact.append(
            RigidContactRecord(
                shapeA: 0, shapeB: 1, worldIndex: 0, feature: 7,
                pointA: F3(0, 0, -0.1), thicknessA: 0,
                pointB: .zero, thicknessB: 0,
                normal: F3(0, 0, -1), friction: 0),
            material: RigidContactMaterial(restitution: 0))
        _ = try solver.prepareExternalContacts(contact)
        let warm = solver.bWarmStore.contents()
            .assumingMemoryBound(to: Float.self)
        for row in 0..<SteelWarmLayout.rowsPerPair {
            warm[row] = Float(row + 1)
        }

        _ = try solver.prepareExternalContacts(
            RigidContactStream(capacity: 1))
        XCTAssertTrue(solver.externalPairIdentities.isEmpty)
        _ = try solver.prepareExternalContacts(contact)
        XCTAssertTrue(
            (0..<SteelWarmLayout.rowsPerPair).allSatisfy {
                warm[$0] == 0
            })

        solver.upload(SteelState(model: model))
        try solver.run(steps: 1, dt: 1.0 / 60.0, contacts: contact)
        warm[0] = 9
        try solver.run(steps: 1, dt: 1.0 / 60.0)
        XCTAssertTrue(solver.externalPairIdentities.isEmpty)
        XCTAssertEqual(warm[0], 0)
    }

    func testSeparatedPatchDropsEntireWarmWrenchOnCPUAndMetal() throws {
        var model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, friction: 0.5,
                    at: F3(0, 0, 0.1))
            ],
            worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        var options = SteelOptions()
        // Exercise the six patch slots we seed below. The Newton defaults
        // use point contacts and skip reads from the warm store.
        options.frictionModel = .steelMetal
        options.patchWrenchContacts = true
        options.contactWarmStart = true
        options.iterations = 0
        options.velocityIterations = 0
        options.contactRegularization = 0
        let capacity = SteelCapacity(
            maxRowsPerWorld: 64,
            maxContactPairsPerWorld: 1)
        func contacts() -> RigidContactStream {
            var stream = RigidContactStream(capacity: 2)
            for (feature, x) in [Float(-0.05), 0.05].enumerated() {
                stream.append(
                    RigidContactRecord(
                        shapeA: 0, shapeB: 1, worldIndex: 0,
                        feature: Int32(feature),
                        pointA: F3(x, 0, -0.1), thicknessA: 0,
                        pointB: F3(x, 0, 0), thicknessB: 0,
                        normal: F3(0, 0, -1), friction: 0.5),
                    material: RigidContactMaterial(
                        restitution: 0, staticFriction: 0.8))
            }
            return stream
        }
        let stream = contacts()
        let patch = SteelWarmLayout.pointRowsPerPair..<SteelWarmLayout.rowsPerPair

        let cpu = SteelCPUSolver(
            model: model, options: options,
            capacity: capacity)
        var cpuState = SteelState(model: model)
        try cpu.step(&cpuState, contacts: stream, dt: 1.0 / 60.0)
        XCTAssertEqual(Array(cpu.rowIdentity[0].prefix(patch.count)), Array(patch))
        for row in patch { cpu.warmLambda[row] = Float(row - 23) * 0.1 }
        cpuState.q[2] = 0.12
        cpuState.qd = Array(repeating: 0, count: model.dofCount)
        try cpu.step(&cpuState, contacts: stream, dt: 1.0 / 60.0)
        XCTAssertTrue(patch.allSatisfy { cpu.warmLambda[$0] == 0 })
        XCTAssertLessThan(
            simd_length(
                F3(
                    cpuState.qd[0], cpuState.qd[1],
                    cpuState.qd[2])), 1e-7)
        XCTAssertLessThan(
            simd_length(
                F3(
                    cpuState.qd[3], cpuState.qd[4],
                    cpuState.qd[5])), 1e-7)

        let metal = try SteelMetalSolver(
            model: model, options: options, capacity: capacity)
        var metalState = SteelState(model: model)
        metal.upload(metalState)
        try metal.run(steps: 1, dt: 1.0 / 60.0, contacts: stream)
        let metadata = metal.bRowBlockMeta.contents().assumingMemoryBound(to: Int32.self)
        XCTAssertEqual((0..<patch.count).map { Int(metadata[8 * $0 + 4]) }, Array(patch))
        let warm = metal.bWarmStore.contents()
            .assumingMemoryBound(to: Float.self)
        for row in patch { warm[row] = Float(row - 23) * 0.1 }
        metalState.q[2] = 0.12
        metalState.qd = Array(repeating: 0, count: model.dofCount)
        metal.upload(metalState)
        try metal.run(steps: 1, dt: 1.0 / 60.0, contacts: stream)
        metal.download(into: &metalState)
        XCTAssertTrue(patch.allSatisfy { warm[$0] == 0 })
        XCTAssertLessThan(
            simd_length(
                F3(
                    metalState.qd[0], metalState.qd[1],
                    metalState.qd[2])), 1e-7)
        XCTAssertLessThan(
            simd_length(
                F3(
                    metalState.qd[3], metalState.qd[4],
                    metalState.qd[5])), 1e-7)
    }

    func testSeparatedContactDoesNotClearAdjacentClosureHistory() throws {
        let closure = SteelLoopClosure(
            bodyA: -1, bodyB: 0, rA: F3(0, 0, 1), rB: .zero,
            lockRotation: false)
        var model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, friction: 0,
                    at: F3(0, 0, 1))
            ],
            worlds: 1, gravity: .zero, closures: [closure])
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        var options = SteelOptions()
        // steel-metal's warm start (not Newton's defaults)
        options.contactWarmStart = true
        options.iterations = 0
        options.velocityIterations = 0
        options.frictionEnabled = false
        let capacity = SteelCapacity(
            maxRowsPerWorld: 32,
            maxContactPairsPerWorld: 1)
        var stream = RigidContactStream(capacity: 1)
        stream.append(
            RigidContactRecord(
                shapeA: 0, shapeB: 1, worldIndex: 0, feature: 0,
                pointA: .zero, thicknessA: 0,
                pointB: F3(0, 0, 0.9), thicknessB: 0,
                normal: F3(0, 0, -1), friction: 0),
            material: RigidContactMaterial(restitution: 0))
        let closureBase = SteelWarmLayout.rowsPerPair
        let seeded: [Float] = [0.1, -0.2, 0.3]

        let cpu = SteelCPUSolver(
            model: model, options: options,
            capacity: capacity)
        for axis in 0..<3 { cpu.warmLambda[closureBase + axis] = seeded[axis] }
        var cpuState = SteelState(model: model)
        try cpu.step(&cpuState, contacts: stream, dt: 1.0 / 60.0)
        XCTAssertEqual(
            Array(cpu.warmLambda[closureBase..<(closureBase + 3)]),
            seeded)

        let metal = try SteelMetalSolver(
            model: model, options: options, capacity: capacity)
        var metalState = SteelState(model: model)
        metal.upload(metalState)
        let warm = metal.bWarmStore.contents()
            .assumingMemoryBound(to: Float.self)
        for axis in 0..<3 { warm[closureBase + axis] = seeded[axis] }
        try metal.run(steps: 1, dt: 1.0 / 60.0, contacts: stream)
        metal.download(into: &metalState)
        XCTAssertEqual((0..<3).map { warm[closureBase + $0] }, seeded)
    }
}

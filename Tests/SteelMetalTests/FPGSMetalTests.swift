import XCTest
import Metal
import simd
import SteelCore
import PhysicsAVBD
import GPUSimDemos
@testable import SteelMetal

/// CPU-vs-Metal agreement + system-level physics on the GPU + throughput.
/// The CPU solver is the oracle: identical formulas, so trajectories agree
/// to fp32 accumulation tolerances over contact-rich horizons.
final class FPGSMetalTests: XCTestCase {

    override func setUpWithError() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
    }

    /// A mixed scene exercising every row type: driven+limited pendulum arm,
    /// a bouncing sphere, and a box sliding into rest.
    static func mixedWorld() -> [FPGSArticulation] {
        let arm = FPGSArticulation(
            bodies: [FPGSBody(mass: 1, inertia: F3(0.02, 0.02, 0.02), com: F3(0.3, 0, 0))],
            joints: [FPGSJoint(type: .revolute, parent: -1, child: 0,
                               parentAnchor: Transform(position: F3(0, 0, 1),
                                                       rotation: Quat(real: 1, imag: .zero)),
                               axis: F3(0, 1, 0), targetKe: 80, targetKd: 4,
                               limitLower: -1.2, limitUpper: 1.2,
                               velocityLimit: 6)])
        let sphere = FPGSSystemTests.freeSphere(radius: 0.1, mass: 0.7,
                                                restitution: 0.6,
                                                at: F3(0.8, 0, 0.6))
        let box = FPGSSystemTests.freeBox(half: F3(0.08, 0.08, 0.08), mass: 1.2,
                                          at: F3(-0.6, 0, 0.08))
        return [arm, sphere, box]
    }

    func trajectories(worlds: Int, steps: Int, dt: Float,
                      velocityIterations: Int = 0)
        throws -> (cpu: FPGSState, gpu: FPGSState) {
        let modelCPU = FPGSModel(articulations: Self.mixedWorld(), worlds: worlds)
        let cpu = FPGSCPUSolver(model: modelCPU)
        cpu.options.velocityIterations = velocityIterations
        var sc = FPGSState(model: modelCPU)
        sc.targetPos = sc.targetPos.enumerated().map { i, _ in
            // Drive the arm joints toward 0.7 in every world.
            modelCPU.targetKe[i] > 0 ? 0.7 : 0
        }
        sc.qd[modelCPU.dofCount - 6] = 1.5   // kick the last box sideways

        let gpu = try FPGSMetalSolver(model: modelCPU)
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
            XCTAssertEqual(c.q[i], g.q[i], accuracy: 2e-3,
                           "q[\(i)] diverged: cpu=\(c.q[i]) gpu=\(g.q[i])")
        }
        for i in 0..<c.qd.count {
            XCTAssertEqual(c.qd[i], g.qd[i], accuracy: 2e-2,
                           "qd[\(i)] diverged")
        }
    }

    func testMetalMatchesCPUWithVelocityPass() throws {
        let (c, g) = try trajectories(worlds: 2, steps: 50, dt: 0.005,
                                      velocityIterations: 4)
        for i in 0..<c.q.count {
            XCTAssertEqual(c.q[i], g.q[i], accuracy: 2e-3, "q[\(i)] diverged")
        }
    }

    func testBallJointUsesExponentialMapOnCPUAndMetal() throws {
        let art = FPGSArticulation(
            bodies: [FPGSBody(mass: 1, inertia: F3(repeating: 0.2))],
            joints: [FPGSJoint(type: .ball, parent: -1, child: 0)])
        let model = FPGSModel(articulations: [art], worlds: 1,
                              gravity: .zero)
        var initial = FPGSState(model: model)
        initial.qd = [3, -4, 5]
        let dt: Float = 0.05

        let cpu = FPGSCPUSolver(model: model)
        var cpuState = initial
        cpu.step(&cpuState, dt: dt)

        let metal = try FPGSMetalSolver(model: model)
        metal.upload(initial)
        try metal.run(steps: 1, dt: dt)
        var metalState = initial
        metal.download(into: &metalState)

        let w = F3(3, -4, 5)
        let expected = Quat(angle: simd_length(w) * dt,
                            axis: w / simd_length(w))
        let expectedQ = [expected.imag.x, expected.imag.y,
                         expected.imag.z, expected.real]
        for i in 0..<4 {
            XCTAssertEqual(cpuState.q[i], expectedQ[i], accuracy: 2e-6)
            XCTAssertEqual(metalState.q[i], expectedQ[i], accuracy: 2e-6)
        }
    }

    func testStageLevelParityWithExaggeratedContactRegularization() throws {
        let model = FPGSModel(
            articulations: [FPGSSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1,
                at: F3(0, 0, 0.095))],
            worlds: 1)
        var options = FPGSOptions()
        options.iterations = 4
        options.velocityIterations = 2
        options.contactRegularization = 0.5
        options.patchWrenchContacts = false
        let capacity = FPGSCapacity(maxRowsPerWorld: 64)

        let cpu = FPGSCPUSolver(model: model, options: options,
                                capacity: capacity)
        var cpuState = FPGSState(model: model)
        cpu.step(&cpuState, dt: 0.005)
        let cpuStages = cpu.debugSnapshot(state: cpuState)

        let metal = try FPGSMetalSolver(model: model, options: options,
                                        capacity: capacity)
        metal.upload(FPGSState(model: model))
        try metal.run(steps: 1, dt: 0.005)
        let metalStages = metal.debugSnapshot()

        XCTAssertEqual(cpuStages.rowCount, metalStages.rowCount)
        XCTAssertEqual(cpuStages.rowTypes, metalStages.rowTypes)
        XCTAssertEqual(cpuStages.rowBlockStarts, metalStages.rowBlockStarts)
        XCTAssertEqual(cpuStages.rowBlockWidths, metalStages.rowBlockWidths)
        func equal(_ cpuValues: [Float], _ metalValues: [Float],
                   accuracy: Float, _ label: String) {
            XCTAssertEqual(cpuValues.count, metalValues.count, label)
            for i in 0..<min(cpuValues.count, metalValues.count) {
                XCTAssertEqual(cpuValues[i], metalValues[i], accuracy: accuracy,
                               "\(label)[\(i)]")
            }
        }
        equal(cpuStages.jacobian, metalStages.jacobian,
              accuracy: 2e-5, "J")
        equal(cpuStages.response, metalStages.response,
              accuracy: 3e-5, "Y")
        equal(cpuStages.diagonal, metalStages.diagonal,
              accuracy: 3e-5, "diag")
        equal(cpuStages.positionRHS, metalStages.positionRHS,
              accuracy: 2e-5, "position RHS")
        equal(cpuStages.velocityRHS, metalStages.velocityRHS,
              accuracy: 2e-5, "velocity RHS")
        equal(cpuStages.positionImpulses, metalStages.positionImpulses,
              accuracy: 5e-4, "position impulse")
        equal(cpuStages.finalVelocities, metalStages.finalVelocities,
              accuracy: 5e-4, "final velocity")
    }

    func testExactContactTargetsBypassRegularizationInBothGPUModes() throws {
        func run(_ model: FPGSModel, initial: FPGSState,
                 regularization: Float,
                 mode: FPGSGPUSolveMode?) throws -> FPGSState {
            var options = FPGSOptions()
            options.iterations = 1
            options.velocityIterations = 0
            options.contactRegularization = regularization
            options.patchWrenchContacts = false
            var state = initial
            if let mode {
                let solver = try FPGSMetalSolver(
                    model: model, options: options,
                    capacity: FPGSCapacity(maxRowsPerWorld: 64),
                    solveMode: mode)
                solver.upload(state)
                try solver.run(steps: 1, dt: 0.005)
                solver.download(into: &state)
            } else {
                FPGSCPUSolver(model: model, options: options)
                    .step(&state, dt: 0.005)
            }
            return state
        }

        // A positive-gap row prescribes the closing speed that lands exactly
        // at the surface. Proximal load balancing must not soften it.
        let speculativeModel = FPGSModel(
            articulations: [FPGSSystemTests.freeSphere(
                radius: 0.1, mass: 1, friction: 0,
                at: F3(0, 0, 0.102))], worlds: 1, gravity: .zero)
        var speculativeInitial = FPGSState(model: speculativeModel)
        speculativeInitial.qd[2] = -1
        let speculativeHard = try run(
            speculativeModel, initial: speculativeInitial,
            regularization: 0, mode: nil)

        // Restitution likewise owns an exact rebound target.
        var bounceModel = FPGSModel(
            articulations: [FPGSSystemTests.freeSphere(
                radius: 0.1, mass: 1, friction: 0, restitution: 1,
                at: F3(0, 0, 0.1))], worlds: 1, gravity: .zero)
        bounceModel.groundRestitution = 1
        var bounceInitial = FPGSState(model: bounceModel)
        bounceInitial.qd[2] = -1
        let bounceHard = try run(
            bounceModel, initial: bounceInitial,
            regularization: 0, mode: nil)

        for mode in FPGSGPUSolveMode.allCases {
            let speculative = try run(
                speculativeModel, initial: speculativeInitial,
                regularization: 1, mode: mode)
            XCTAssertEqual(speculative.qd[2], speculativeHard.qd[2],
                           accuracy: 2e-5, "speculative \(mode)")

            let bounce = try run(
                bounceModel, initial: bounceInitial,
                regularization: 1, mode: mode)
            XCTAssertEqual(bounce.qd[2], bounceHard.qd[2],
                           accuracy: 2e-5, "restitution \(mode)")
        }
    }

    func testPersistentWarmHistoryReleasesOnLiftOff() throws {
        let model = FPGSModel(
            articulations: [FPGSSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1,
                at: F3(0, 0, 0.1))], worlds: 1)
        var options = FPGSOptions()
        options.iterations = 4
        options.velocityIterations = 0
        options.contactRegularization = 1
        let dt: Float = 0.002

        let cpu = FPGSCPUSolver(model: model, options: options)
        var cpuState = FPGSState(model: model)
        for _ in 0..<20 { cpu.step(&cpuState, dt: dt) }
        cpuState.q[2] += 0.002
        cpuState.qd[2] = 0.05
        cpu.gravity = .zero
        cpu.step(&cpuState, dt: dt)
        let cpuSnapshot = cpu.debugSnapshot(state: cpuState)

        let metal = try FPGSMetalSolver(model: model, options: options)
        var metalState = FPGSState(model: model)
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

        func maxNormal(_ snapshot: FPGSDebugSnapshot) -> Float {
            var result: Float = 0
            for row in snapshot.rowTypes.indices
                where snapshot.rowTypes[row]
                    == FPGSCPUSolver.RowType.contact.rawValue {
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
        let model = FPGSModel(
            articulations: [FPGSSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1,
                at: F3(0, 0, 0.1))], worlds: 16)
        let metal = try FPGSMetalSolver(model: model)
        metal.upload(FPGSState(model: model))
        let timing: FPGSStageTimings
        do {
            timing = try metal.runProfiled(dt: 0.005)
        } catch FPGSMetalRunError.profilingUnavailable(let reason) {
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

        func run(mu: Float, angle: Float) throws
            -> (expected: Float, cpu: Float, metal: Float) {
            let gravity = F3(g * sin(angle), 0, -g * cos(angle))
            var model = FPGSModel(
                articulations: [FPGSSystemTests.freeBox(
                    half: F3(0.1, 0.1, 0.02), mass: 1,
                    friction: mu, at: F3(0, 0, 0.02))],
                worlds: 1, gravity: gravity)
            // The pair combiner averages body and ground coefficients. Give
            // both sides the same authored value so the analytic μ is exact.
            model.groundFriction = mu

            let cpu = FPGSCPUSolver(model: model)
            var cpuState = FPGSState(model: model)
            for _ in 0..<steps { cpu.step(&cpuState, dt: dt) }

            let metal = try FPGSMetalSolver(model: model)
            var metalState = FPGSState(model: model)
            metal.upload(metalState)
            try metal.run(steps: steps, dt: dt)
            metal.download(into: &metalState)

            let acceleration = mu < tan(angle)
                ? g * (sin(angle) - mu * cos(angle)) : 0
            return (0.5 * acceleration * duration * duration,
                    cpuState.q[0], metalState.q[0])
        }

        let sliding = try run(mu: 0.3, angle: atan(0.3) + 0.15)
        XCTAssertEqual(sliding.cpu, sliding.expected,
                       accuracy: 0.04 * sliding.expected)
        XCTAssertEqual(sliding.metal, sliding.expected,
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
        var model = FPGSModel(
            articulations: [FPGSSystemTests.freeBox(
                half: F3(0.1, 0.1, 0.02), mass: 1,
                friction: mu, at: F3(0, 0, 0.02))],
            worlds: 1,
            gravity: F3(tangentGravity, tangentGravity, -normalGravity))
        model.groundFriction = mu
        var options = FPGSOptions()
        options.iterations = 1
        options.velocityIterations = 0

        let cpu = FPGSCPUSolver(model: model, options: options)
        var cpuState = FPGSState(model: model)
        for _ in 0..<steps { cpu.step(&cpuState, dt: dt) }

        let metal = try FPGSMetalSolver(model: model, options: options)
        var metalState = FPGSState(model: model)
        metal.upload(metalState)
        try metal.run(steps: steps, dt: dt)
        metal.download(into: &metalState)

        let duration = dt * Float(steps)
        let componentAcceleration = tangentGravity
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
        let rotation = (Quat(angle: 0.43, axis: F3(0, 0, 1))
            * Quat(angle: 0.12, axis: F3(0, 1, 0))
            * Quat(angle: 0.18, axis: F3(1, 0, 0))).normalized
        let matrix = simd_float3x3(rotation)
        let supportHeight = abs(matrix.columns.0.z) * half.x
            + abs(matrix.columns.1.z) * half.y
            + abs(matrix.columns.2.z) * half.z
        var free = FPGSSystemTests.freeBox(
            half: half, mass: 1, friction: mu,
            at: F3(0, 0, supportHeight))
        free.joints[0].parentAnchor = Transform(
            position: F3(0, 0, supportHeight), rotation: rotation)
        var model = FPGSModel(
            articulations: [free], worlds: 1,
            gravity: tangentGravity + F3(0, 0, -normalGravity))
        model.groundFriction = mu
        var options = FPGSOptions()
        options.iterations = 1
        options.velocityIterations = 0

        // Prove this scene exercises the off-diagonal effective mass that the
        // old pair of independent scalar divisions ignored.
        let probe = FPGSCPUSolver(model: model, options: options)
        var probeState = FPGSState(model: model)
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
                                == testStart else { continue }
                        let jBase = test * probe.rowStride
                            + testSlot * probe.blockDofs
                        let yBase = response * probe.rowStride
                            + responseSlot * probe.blockDofs
                        for k in 0..<min(testWidth, responseWidth) {
                            value += rows.J[jBase + k] * rows.Y[yBase + k]
                        }
                    }
                }
                return value
            }
            let cross = 0.5 * (coupling(test: first, response: first + 1)
                + coupling(test: first + 1, response: first))
            XCTAssertGreaterThan(abs(cross), 0.01)
        }
        let metalProbe = try FPGSMetalSolver(model: model, options: options)
        metalProbe.upload(FPGSState(model: model))
        try metalProbe.run(steps: 1, dt: dt)
        let cpuProbe = probe.debugSnapshot(state: probeState)
        let gpuProbe = metalProbe.debugSnapshot()
        XCTAssertEqual(cpuProbe.positionImpulses.count,
                       gpuProbe.positionImpulses.count)
        for row in 0..<min(cpuProbe.positionImpulses.count,
                           gpuProbe.positionImpulses.count) {
            XCTAssertEqual(cpuProbe.positionImpulses[row],
                           gpuProbe.positionImpulses[row], accuracy: 5e-4,
                           "one-sweep impulse[\(row)]")
        }

        let cpu = FPGSCPUSolver(model: model, options: options)
        var cpuState = FPGSState(model: model)
        for _ in 0..<steps { cpu.step(&cpuState, dt: dt) }

        let metal = try FPGSMetalSolver(model: model, options: options)
        var metalState = FPGSState(model: model)
        metal.upload(metalState)
        try metal.run(steps: steps, dt: dt)
        metal.download(into: &metalState)

        let tangentMagnitude = simd_length(tangentGravity)
        let expectedAcceleration = tangentGravity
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
        let model = FPGSModel(
            articulations: [FPGSSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1))],
            worlds: 1)
        var options = FPGSOptions()
        options.patchWrenchContacts = false
        let gpu = try FPGSMetalSolver(
            model: model, options: options,
            capacity: FPGSCapacity(maxRowsPerWorld: 4))
        gpu.upload(FPGSState(model: model))
        XCTAssertThrowsError(try gpu.run(steps: 1, dt: 1.0 / 60)) { error in
            guard case FPGSMetalRunError.rowCapacityExceeded = error else {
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
        var model = FPGSModel(
            articulations: [FPGSSystemTests.worldFixedBox()], worlds: 1)
        model.contactBodyOfShape = [0]
        let gpu = try FPGSMetalSolver(model: model)
        gpu.upload(FPGSState(model: model))
        try gpu.run(steps: 1, dt: 0.005)
        XCTAssertEqual(gpu.pairCount, 0)
        XCTAssertEqual(gpu.rowCapacityUsage[0].demanded, 0)
        XCTAssertEqual(try gpu.prepareExternalContacts(
            FPGSSystemTests.worldFixedContact()), 0)
    }

    func testMetalLongHorizonPhysicsGates() throws {
        // Independent of the CPU: after 600 steps the arm sits at its drive
        // target, the sphere rests on the plane, the box has stopped inside
        // its friction stopping distance.
        let model = FPGSModel(articulations: Self.mixedWorld(), worlds: 8)
        let gpu = try FPGSMetalSolver(model: model)
        var s = FPGSState(model: model)
        s.targetPos = s.targetPos.enumerated().map { i, _ in
            model.targetKe[i] > 0 ? 0.7 : 0
        }
        gpu.upload(s)
        try gpu.run(steps: 600, dt: 0.005)
        gpu.download(into: &s)
        for w in 0..<8 {
            let coordBase = w * (1 + 7 + 7)
            XCTAssertEqual(s.q[coordBase], 0.7, accuracy: 0.05,
                           "world \(w): arm off target")
            let sphereZ = s.q[coordBase + 1 + 2]
            XCTAssertEqual(sphereZ, 0.1, accuracy: 0.02,
                           "world \(w): sphere not resting")
            let boxZ = s.q[coordBase + 8 + 2]
            XCTAssertEqual(boxZ, 0.08, accuracy: 0.02,
                           "world \(w): box not resting")
        }
    }

    func testMetalDeterminism() throws {
        let (a, _) = try trajectories(worlds: 2, steps: 30, dt: 0.005)
        _ = a
        let model = FPGSModel(articulations: Self.mixedWorld(), worlds: 2)
        func run() throws -> [Float] {
            let gpu = try FPGSMetalSolver(model: model)
            var s = FPGSState(model: model)
            gpu.upload(s)
            try gpu.run(steps: 40, dt: 0.005)
            gpu.download(into: &s)
            return s.q
        }
        let r1 = try run()
        let r2 = try run()
        XCTAssertEqual(r1, r2, "Metal trajectories are not bit-deterministic")
    }

    func testColoredPropagationTracksSerialAcrossRigidAndArticulatedContacts()
        throws {
        func run(_ model: FPGSModel, initial: FPGSState,
                 mode: FPGSGPUSolveMode, steps: Int, dt: Float) throws
            -> FPGSState {
            var options = FPGSOptions()
            options.iterations = 4
            options.velocityIterations = 1
            let capacity = FPGSCapacity(
                maxRowsPerWorld: max(64, model.bodyCount * 24))
            let gpu = try FPGSMetalSolver(
                model: model, options: options, capacity: capacity,
                solveMode: mode)
            var state = initial
            gpu.upload(state)
            try gpu.run(steps: steps, dt: dt)
            gpu.download(into: &state)
            return state
        }

        // Body graph: four free articulations form a vertical contact chain.
        // Adjacent contacts conflict; disjoint contacts can share a color.
        let stack = (0..<4).map { index in
            FPGSSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1,
                at: F3(0, 0, 0.1 + 0.2 * Float(index)))
        }
        let stackModel = FPGSModel(articulations: stack, worlds: 1)
        let stackInitial = FPGSState(model: stackModel)
        let stackSerial = try run(
            stackModel, initial: stackInitial, mode: .serial,
            steps: 80, dt: 0.002)
        let stackColored = try run(
            stackModel, initial: stackInitial, mode: .colored,
            steps: 80, dt: 0.002)
        for i in stackSerial.q.indices {
            XCTAssertEqual(stackColored.q[i], stackSerial.q[i],
                           accuracy: 2e-4, "stack q[\(i)]")
        }

        // Both feet belong to one reduced-coordinate articulation. They must
        // never share a color even though they touch different leaf bodies:
        // each H^-1 J^T response propagates through the whole biped tree.
        // Add an independent rigid body so this world does use the colored
        // kernel; the biped's two leaf contacts must still conflict.
        let bipedModel = FPGSModel(articulations: [
            FPGSChainTests.freeBaseBiped(),
            FPGSSystemTests.freeBox(
                half: F3(repeating: 0.08), mass: 1,
                at: F3(1, 0, 0.08)),
        ], worlds: 1)
        var bipedInitial = FPGSState(model: bipedModel)
        for d in 0..<bipedModel.dofCount where bipedModel.targetKe[d] > 0 {
            bipedInitial.targetPos[d] = 0.3
        }
        let bipedSerial = try run(
            bipedModel, initial: bipedInitial, mode: .serial,
            steps: 120, dt: 0.004)
        let bipedColored = try run(
            bipedModel, initial: bipedInitial, mode: .colored,
            steps: 120, dt: 0.004)
        XCTAssertTrue(bipedColored.q.allSatisfy(\.isFinite))
        let maxDifference = zip(bipedColored.q, bipedSerial.q)
            .map { abs($0 - $1) }.max() ?? 0
        // Exact articulation colors preserve the ordered response between
        // feet; only floating-point arithmetic differs from the serial path.
        XCTAssertLessThan(maxDifference, 0.002)
    }

    func testColoredScheduleIsDeterministic() throws {
        let bodies = (0..<8).map { index in
            FPGSSystemTests.freeBox(
                half: F3(repeating: 0.08), mass: 1,
                at: F3(Float(index % 4) * 0.17,
                       Float(index / 4) * 0.17, 0.08))
        }
        let model = FPGSModel(articulations: bodies, worlds: 1)
        let options = FPGSOptions()
        let capacity = FPGSCapacity(maxRowsPerWorld: 256)
        func run() throws -> [Float] {
            let gpu = try FPGSMetalSolver(
                model: model, options: options, capacity: capacity,
                solveMode: .colored)
            var state = FPGSState(model: model)
            gpu.upload(state)
            try gpu.run(steps: 50, dt: 0.003)
            gpu.download(into: &state)
            return state.q
        }
        XCTAssertEqual(try run(), try run())
    }

    func testColoredExternalWarmStartMatchesIndependentSerialContacts()
        throws {
        var model = FPGSModel(articulations: [
            FPGSSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1,
                at: F3(-0.3, 0, 0.1)),
            FPGSSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1,
                at: F3(0.3, 0, 0.1)),
        ], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0, 1, -1]
        var stream = RigidContactStream(capacity: 4)
        for shape in 0..<2 {
            let x = shape == 0 ? Float(-0.3) : Float(0.3)
            for (feature, localX) in [Float(-0.05), 0.05].enumerated() {
                stream.append(RigidContactRecord(
                    shapeA: Int32(shape), shapeB: 2, worldIndex: 0,
                    feature: Int32(feature),
                    pointA: F3(localX, 0, -0.1), thicknessA: 0,
                    pointB: F3(x + localX, 0, 0), thicknessB: 0,
                    normal: F3(0, 0, -1), friction: 0.6),
                    material: RigidContactMaterial(
                        restitution: 0, staticFriction: 0.8))
            }
        }
        let capacity = FPGSCapacity(
            maxRowsPerWorld: 64, maxContactPairsPerWorld: 2)
        func run(_ mode: FPGSGPUSolveMode, patchWrench: Bool) throws
            -> FPGSState {
            var options = FPGSOptions()
            options.iterations = 2
            options.velocityIterations = 1
            options.patchWrenchContacts = patchWrench
            let solver = try FPGSMetalSolver(
                model: model, options: options, capacity: capacity,
                solveMode: mode)
            var state = FPGSState(model: model)
            state.qd[2] = -1
            state.qd[8] = -1
            solver.upload(state)
            for _ in 0..<3 {
                try solver.run(steps: 1, dt: 1.0 / 240.0,
                               contacts: stream)
            }
            solver.download(into: &state)
            return state
        }
        for patchWrench in [true, false] {
            let serial = try run(.serial, patchWrench: patchWrench)
            let colored = try run(.colored, patchWrench: patchWrench)
            for index in serial.q.indices {
                XCTAssertEqual(colored.q[index], serial.q[index],
                               accuracy: 2e-5,
                               "patch=\(patchWrench) q[\(index)]")
            }
            for index in serial.qd.indices {
                XCTAssertEqual(colored.qd[index], serial.qd[index],
                               accuracy: 2e-5,
                               "patch=\(patchWrench) qd[\(index)]")
            }
        }
    }

    func testColoredExternalWarmStartStaysStableOnArticulatedLinks()
        throws {
        var model = FPGSModel(articulations: [
            FPGSChainTests.freeBaseBiped(),
            FPGSSystemTests.freeBox(
                half: F3(repeating: 0.08), mass: 1,
                at: F3(1, 0, 0.08)),
        ], worlds: 1)
        model.groundEnabled = false
        // Two feet from one articulation plus an independent rigid body.
        let contactBodies = [3, 6, 7]
        model.contactBodyOfShape = contactBodies.map(Int32.init) + [-1]
        let initial = FPGSState(model: model)
        let poses = FPGSCPUSolver(model: model).worldPoses(initial)
        var stream = RigidContactStream(capacity: contactBodies.count)
        for (shape, body) in contactBodies.enumerated() {
            let radius: Float = body == 7 ? 0.08 : 0.03
            let local = F3(0, 0, -radius)
            let world = poses[body].point(local)
            stream.append(RigidContactRecord(
                shapeA: Int32(shape), shapeB: 3, worldIndex: 0,
                feature: 0, pointA: local, thicknessA: 0,
                pointB: F3(world.x, world.y, 0), thicknessB: 0,
                normal: F3(0, 0, -1), friction: 0.7),
                material: RigidContactMaterial(
                    restitution: 0, staticFriction: 0.9))
        }
        var options = FPGSOptions()
        options.iterations = 3
        options.velocityIterations = 1
        let capacity = FPGSCapacity(
            maxRowsPerWorld: 128, maxContactPairsPerWorld: 3)
        func run(_ mode: FPGSGPUSolveMode) throws -> FPGSState {
            let solver = try FPGSMetalSolver(
                model: model, options: options, capacity: capacity,
                solveMode: mode)
            var state = initial
            solver.upload(state)
            for _ in 0..<3 {
                try solver.run(steps: 1, dt: 1.0 / 240.0,
                               contacts: stream)
            }
            solver.download(into: &state)
            return state
        }
        let serial = try run(.serial)
        let colored = try run(.colored)
        XCTAssertTrue(colored.q.allSatisfy(\.isFinite))
        XCTAssertTrue(colored.qd.allSatisfy(\.isFinite))
        let maxDifference = zip(colored.q, serial.q)
            .map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(maxDifference, 0.0001)
    }

    func testColoredRowCapacityDoesNotConsumeThreadgroupMemory() throws {
        // Regression: the old kernel copied three Int32 arrays sized to the
        // reserved row CAPACITY into threadgroup memory. The box-pile budget
        // therefore requested ~148 KB even when only a few rows were live.
        // Colors now remain device-resident and the colored solve has no
        // capacity-dependent threadgroup allocation.
        let bodies = [
            FPGSSystemTests.freeBox(
                half: F3(repeating: 0.08), mass: 1,
                at: F3(-0.2, 0, 0.08)),
            FPGSSystemTests.freeBox(
                half: F3(repeating: 0.08), mass: 1,
                at: F3(0.2, 0, 0.08)),
        ]
        let model = FPGSModel(articulations: bodies, worlds: 1)
        let gpu = try FPGSMetalSolver(
            model: model,
            capacity: FPGSCapacity(maxRowsPerWorld: 12_288),
            solveMode: .colored)
        var state = FPGSState(model: model)
        gpu.upload(state)
        try gpu.run(steps: 2, dt: 0.002)
        gpu.download(into: &state)
        XCTAssertTrue(state.q.allSatisfy(\.isFinite))
        XCTAssertTrue(state.qd.allSatisfy(\.isFinite))
    }

    func testBipedThroughput() throws {
        try skipUnlessPerformanceReady()
        // Humanoid-shaped workload: free base + two 3-link legs per world
        // (13 bodies... 7 bodies, 12 DOFs), ground contacts, drives, limits.
        let worlds = 1024
        let model = FPGSModel(
            articulations: [FPGSChainTests.freeBaseBiped()], worlds: worlds)
        let gpu = try FPGSMetalSolver(model: model)
        var s = FPGSState(model: model)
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
        print("FPGS Metal biped throughput: \(Int(worldSteps)) world-steps/s " +
              "(\(worlds) worlds x 12 dofs, \(steps) steps in " +
              String(format: "%.3f", dt) + "s)")
        XCTAssertTrue(s.q.allSatisfy { $0.isFinite })
        XCTAssertGreaterThan(worldSteps, 100_000)
    }

    func testColoredDenseSingleWorldThroughput() throws {
        try skipUnlessPerformanceReady()
        // Independent resting bodies are the favorable, common colored case:
        // every ground wrench is color zero and device-wide scalar unit
        // threads solve them concurrently. Compilation and warmup are excluded.
        let bodies = (0..<24).map { index in
            FPGSSystemTests.freeBox(
                half: F3(repeating: 0.08), mass: 1,
                at: F3(Float(index % 6) * 0.19,
                       Float(index / 6) * 0.19, 0.08))
        }
        let model = FPGSModel(articulations: bodies, worlds: 1)
        let capacity = FPGSCapacity(maxRowsPerWorld: 384)
        func measure(_ mode: FPGSGPUSolveMode, iterations: Int,
                     velocityIterations: Int) throws -> Double {
            var options = FPGSOptions()
            options.iterations = iterations
            options.velocityIterations = velocityIterations
            let gpu = try FPGSMetalSolver(
                model: model, options: options, capacity: capacity,
                solveMode: mode)
            gpu.upload(FPGSState(model: model))
            try gpu.run(steps: 20, dt: 0.002)
            let start = Date()
            try gpu.run(steps: 500, dt: 0.002)
            return Date().timeIntervalSince(start)
        }
        for (iterations, velocityIterations, label) in [
            (2, 1, "production"), (12, 0, "solve-heavy")
        ] {
            let serial = try measure(
                .serial, iterations: iterations,
                velocityIterations: velocityIterations)
            let colored = try measure(
                .colored, iterations: iterations,
                velocityIterations: velocityIterations)
            print(String(format:
                "FPGS dense %@ single-world: serial %.3f s, colored %.3f s, %.2fx",
                label, serial, colored, serial / colored))
            XCTAssertLessThanOrEqual(colored, serial * 1.05, label)
        }
    }

    func testColoredLargePyramidSolveThroughput() throws {
        try skipUnlessPerformanceReady()
        let scene = Demos.pyramid(base: 32) // App's Large preset.
        let compiled = try FPGSSceneCompiler.compile(
            from: scene, worlds: 1,
            gravity: F3(0, 0, scene.settings.gravity), budget: .metal)
        let capacity = FPGSCapacity(
            maxRowsPerWorld: compiled.recommendedRowsPerWorld)
        var options = FPGSOptions()
        options.iterations = 2
        options.velocityIterations = 1

        func measure(_ mode: FPGSGPUSolveMode)
            throws -> (seconds: Double, gpu: Double, colors: Int, rows: Int) {
            let solver = try FPGSMetalSolver(
                model: compiled.model, options: options, capacity: capacity,
                solveMode: mode)
            let poses = FPGSCPUSolver(
                model: compiled.model, options: options, capacity: capacity)
            let collision = try GPUSolver(scene: scene, maxPairsPerBody: 48)
            var state = compiled.initialState
            solver.upload(state)
            var elapsed = 0.0
            var gpuElapsed = 0.0
            for step in 0..<181 {
                collision.setBodyStates(poses.bodyPoseStream(
                    state,
                    sceneBodyOfFPGSBody:
                        compiled.bodyMap.sceneBodyOfFPGSBody))
                try collision.synchronize()
                let contacts = try collision.detectRigidContactsMetal()
                let stream = FPGSMetalContactStream(
                    records: contacts.records,
                    materials: contacts.materials,
                    pairContactCounts: contacts.pairContactCounts,
                    pairShapes: contacts.pairShapes,
                    pairFeatures: contacts.pairFeatures, pairWorlds: contacts.pairWorlds,
                    pairCount: contacts.pairCount,
                    candidatePairCount: contacts.candidatePairCount,
                    pairCapacity: contacts.pairCapacity)
                if step == 180 {
                    let timing = try solver.runProfiled(
                        dt: 1.0 / 240.0, metalContacts: stream)
                    print(String(format:
                        "%@ stages ms: dynamics %.3f, contacts %.3f, rows %.3f, response %.3f, warm %.3f, position %.3f, store %.3f, velocity %.3f, integrate %.3f, total %.3f",
                        String(describing: mode),
                        timing.fusedDynamicsMassFactor * 1000,
                        timing.contactProduction * 1000,
                        timing.contactRowAssembly * 1000,
                        timing.responseSolve * 1000,
                        timing.warmStart * 1000,
                        timing.positionPGS * 1000,
                        timing.warmPersistence * 1000,
                        timing.velocityPGS * 1000,
                        timing.integration * 1000,
                        timing.total * 1000))
                    solver.download(into: &state)
                    continue
                }
                let start = Date()
                try solver.run(
                    steps: 1, dt: 1.0 / 240.0,
                    metalContacts: stream)
                solver.download(into: &state)
                if step >= 120 {
                    elapsed += Date().timeIntervalSince(start)
                    gpuElapsed += solver.lastGPUTime
                }
            }
            let meta = solver.bColorMeta.contents()
                .assumingMemoryBound(to: Int32.self)
            let rows = solver.bRowCount.contents()
                .assumingMemoryBound(to: Int32.self)
            return (elapsed, gpuElapsed, Int(meta[0]), Int(rows[0]))
        }

        let serial = try measure(.serial)
        let colored = try measure(.colored)

        // AVBD is the production scheduling oracle for one large world. Give
        // it the same 1/240 s step and three visible solver iterations as
        // FPGS's 2 position + 1 velocity passes, including its collision work.
        var avbdScene = scene
        avbdScene.settings.dt = 1.0 / 240.0
        avbdScene.settings.iterations = 3
        let avbd = try GPUSolver(scene: avbdScene, maxPairsPerBody: 48)
        for _ in 0..<120 { try avbd.submitStep() }
        try avbd.synchronize()
        let avbdStart = Date()
        for _ in 0..<60 { try avbd.submitStep() }
        try avbd.synchronize()
        let avbdSeconds = Date().timeIntervalSince(avbdStart)
        let avbdLatencySolver = try GPUSolver(
            scene: avbdScene, maxPairsPerBody: 48)
        for _ in 0..<120 {
            try avbdLatencySolver.submitStep()
            try avbdLatencySolver.synchronize()
        }
        let avbdLatencyStart = Date()
        for _ in 0..<60 {
            try avbdLatencySolver.submitStep()
            try avbdLatencySolver.synchronize()
        }
        let avbdLatencySeconds = Date().timeIntervalSince(avbdLatencyStart)
        print(String(format:
            "Large pyramid: FPGS serial %.2f ms, colored %.2f ms (GPU %.2f), AVBD throughput %.2f ms, latency %.2f ms; colored %.2fx serial, %.2fx AVBD latency; %d colors, %d rows",
            serial.seconds * 1000 / 60, colored.seconds * 1000 / 60,
            colored.gpu * 1000 / 60,
            avbdSeconds * 1000 / 60,
            avbdLatencySeconds * 1000 / 60,
            serial.seconds / colored.seconds,
            colored.seconds / avbdLatencySeconds,
            colored.colors, colored.rows))
        XCTAssertGreaterThan(colored.colors, 1)
        XCTAssertLessThanOrEqual(colored.seconds, serial.seconds * 1.05)
        XCTAssertLessThan(
            colored.seconds, avbdLatencySeconds * 4,
            "colored FPGS fell out of AVBD's synchronized latency class")
    }

    func testThroughput() throws {
        try skipUnlessPerformanceReady()
        // Throughput-oriented acceptance: batched worlds, steps/s reported.
        let worlds = 512
        let model = FPGSModel(articulations: Self.mixedWorld(), worlds: worlds)
        let gpu = try FPGSMetalSolver(model: model)
        var s = FPGSState(model: model)
        gpu.upload(s)
        try gpu.run(steps: 10, dt: 0.005)   // warm up + pipeline compile
        let steps = 200
        let t0 = Date()
        try gpu.run(steps: steps, dt: 0.005)
        let dt = Date().timeIntervalSince(t0)
        gpu.download(into: &s)
        let worldSteps = Double(worlds * steps) / dt
        print("FPGS Metal throughput: \(Int(worldSteps)) world-steps/s " +
              "(\(worlds) worlds, \(steps) steps in \(String(format: "%.3f", dt))s)")
        XCTAssertGreaterThan(worldSteps, 50_000,
                             "throughput regression: \(Int(worldSteps)) world-steps/s")
        // Sanity: physics survived the benchmark.
        XCTAssertTrue(s.q.allSatisfy { $0.isFinite })
    }

    func testTargetWorkloadBenchmarkMatrix() throws {
        try skipUnlessPerformanceReady()
        struct Workload {
            let name: String
            let worlds: Int
            let articulations: [FPGSArticulation]
            let capacity: FPGSCapacity
        }
        let free = FPGSSystemTests.freeBox(
            half: F3(repeating: 0.1), mass: 1, at: F3(0, 0, 0.1))
        let mechanism = FPGSChainTests.freeBaseBiped()
        let contactStress = (0..<4).map { index in
            FPGSSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1,
                at: F3(Float(index % 2) * 0.03,
                       Float(index / 2) * 0.03, 0.095))
        }
        let matrix = [
            Workload(name: "free-bodies", worlds: 1_024,
                     articulations: [free],
                     capacity: FPGSCapacity(maxRowsPerWorld: 64)),
            Workload(name: "small-mechanisms", worlds: 1_024,
                     articulations: [mechanism],
                     capacity: FPGSCapacity(maxRowsPerWorld: 96)),
            Workload(name: "humanoids", worlds: 256,
                     articulations: [mechanism, mechanism],
                     capacity: FPGSCapacity(maxRowsPerWorld: 128)),
            Workload(name: "contact-stress", worlds: 256,
                     articulations: contactStress,
                     capacity: FPGSCapacity(maxRowsPerWorld: 192)),
        ]
        for workload in matrix {
            let model = FPGSModel(articulations: workload.articulations,
                                  worlds: workload.worlds)
            let solver = try FPGSMetalSolver(model: model,
                                             capacity: workload.capacity)
            var state = FPGSState(model: model)
            solver.upload(state)
            try solver.run(steps: 8, dt: 0.004)
            let steps = 600
            let start = Date()
            try solver.run(steps: steps, dt: 0.004)
            let seconds = Date().timeIntervalSince(start)
            solver.download(into: &state)
            let throughput = Double(workload.worlds * steps) / seconds
            let occupancy = solver.rowCapacityUsage.map(\.emitted).max() ?? 0
            print(String(format:
                "FPGS matrix %-18@ %4d worlds %2d dofs/world %3d rows  %9.0f world-steps/s",
                workload.name as NSString, workload.worlds,
                model.dofCount / workload.worlds, occupancy, throughput))
            XCTAssertTrue(state.q.allSatisfy(\.isFinite), workload.name)
            XCTAssertFalse(solver.rowCapacityUsage.contains(where: \.overflowed),
                           workload.name)
            XCTAssertGreaterThan(throughput, 0, workload.name)
        }
    }

    func testExternalPairGapColdStartsReappearingContact() throws {
        var model = FPGSModel(
            articulations: [FPGSSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1,
                at: F3(0, 0, 0.1))],
            worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        let solver = try FPGSMetalSolver(
            model: model,
            capacity: FPGSCapacity(maxRowsPerWorld: 16,
                                   maxContactPairsPerWorld: 1))
        var contact = RigidContactStream(capacity: 1)
        contact.append(RigidContactRecord(
            shapeA: 0, shapeB: 1, worldIndex: 0, feature: 7,
            pointA: F3(0, 0, -0.1), thicknessA: 0,
            pointB: .zero, thicknessB: 0,
            normal: F3(0, 0, -1), friction: 0),
            material: RigidContactMaterial(restitution: 0))
        _ = try solver.prepareExternalContacts(contact)
        let warm = solver.bWarmStore.contents()
            .assumingMemoryBound(to: Float.self)
        for row in 0..<FPGSWarmLayout.rowsPerPair {
            warm[row] = Float(row + 1)
        }

        _ = try solver.prepareExternalContacts(
            RigidContactStream(capacity: 1))
        XCTAssertTrue(solver.externalPairIdentities.isEmpty)
        _ = try solver.prepareExternalContacts(contact)
        XCTAssertTrue((0..<FPGSWarmLayout.rowsPerPair).allSatisfy {
            warm[$0] == 0
        })

        solver.upload(FPGSState(model: model))
        try solver.run(steps: 1, dt: 1.0 / 60.0, contacts: contact)
        warm[0] = 9
        try solver.run(steps: 1, dt: 1.0 / 60.0)
        XCTAssertTrue(solver.externalPairIdentities.isEmpty)
        XCTAssertEqual(warm[0], 0)
    }

    func testSeparatedPatchDropsEntireWarmWrenchOnCPUAndMetal() throws {
        var model = FPGSModel(
            articulations: [FPGSSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1, friction: 0.5,
                at: F3(0, 0, 0.1))],
            worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        var options = FPGSOptions()
        options.iterations = 0
        options.velocityIterations = 0
        options.contactRegularization = 0
        let capacity = FPGSCapacity(maxRowsPerWorld: 64,
                                    maxContactPairsPerWorld: 1)
        func contacts() -> RigidContactStream {
            var stream = RigidContactStream(capacity: 2)
            for (feature, x) in [Float(-0.05), 0.05].enumerated() {
                stream.append(RigidContactRecord(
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
        let patch = FPGSWarmLayout.pointRowsPerPair..<FPGSWarmLayout.rowsPerPair

        let cpu = FPGSCPUSolver(model: model, options: options,
                                capacity: capacity)
        var cpuState = FPGSState(model: model)
        try cpu.step(&cpuState, contacts: stream, dt: 1.0 / 60.0)
        for row in patch { cpu.warmLambda[row] = Float(row - 23) * 0.1 }
        cpuState.q[2] = 0.12
        cpuState.qd = Array(repeating: 0, count: model.dofCount)
        try cpu.step(&cpuState, contacts: stream, dt: 1.0 / 60.0)
        XCTAssertTrue(patch.allSatisfy { cpu.warmLambda[$0] == 0 })
        XCTAssertLessThan(simd_length(F3(cpuState.qd[0], cpuState.qd[1],
                                         cpuState.qd[2])), 1e-7)
        XCTAssertLessThan(simd_length(F3(cpuState.qd[3], cpuState.qd[4],
                                         cpuState.qd[5])), 1e-7)

        let metal = try FPGSMetalSolver(
            model: model, options: options, capacity: capacity)
        var metalState = FPGSState(model: model)
        metal.upload(metalState)
        try metal.run(steps: 1, dt: 1.0 / 60.0, contacts: stream)
        let warm = metal.bWarmStore.contents()
            .assumingMemoryBound(to: Float.self)
        for row in patch { warm[row] = Float(row - 23) * 0.1 }
        metalState.q[2] = 0.12
        metalState.qd = Array(repeating: 0, count: model.dofCount)
        metal.upload(metalState)
        try metal.run(steps: 1, dt: 1.0 / 60.0, contacts: stream)
        metal.download(into: &metalState)
        XCTAssertTrue(patch.allSatisfy { warm[$0] == 0 })
        XCTAssertLessThan(simd_length(F3(metalState.qd[0], metalState.qd[1],
                                         metalState.qd[2])), 1e-7)
        XCTAssertLessThan(simd_length(F3(metalState.qd[3], metalState.qd[4],
                                         metalState.qd[5])), 1e-7)
    }

    func testSeparatedContactDoesNotClearAdjacentClosureHistory() throws {
        let closure = FPGSLoopClosure(
            bodyA: -1, bodyB: 0, rA: F3(0, 0, 1), rB: .zero,
            lockRotation: false)
        var model = FPGSModel(
            articulations: [FPGSSystemTests.freeBox(
                half: F3(repeating: 0.1), mass: 1, friction: 0,
                at: F3(0, 0, 1))],
            worlds: 1, gravity: .zero, closures: [closure])
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        var options = FPGSOptions()
        options.iterations = 0
        options.velocityIterations = 0
        options.frictionEnabled = false
        let capacity = FPGSCapacity(maxRowsPerWorld: 32,
                                    maxContactPairsPerWorld: 1)
        var stream = RigidContactStream(capacity: 1)
        stream.append(RigidContactRecord(
            shapeA: 0, shapeB: 1, worldIndex: 0, feature: 0,
            pointA: .zero, thicknessA: 0,
            pointB: F3(0, 0, 0.9), thicknessB: 0,
            normal: F3(0, 0, -1), friction: 0),
            material: RigidContactMaterial(restitution: 0))
        let closureBase = FPGSWarmLayout.rowsPerPair
        let seeded: [Float] = [0.1, -0.2, 0.3]

        let cpu = FPGSCPUSolver(model: model, options: options,
                                capacity: capacity)
        for axis in 0..<3 { cpu.warmLambda[closureBase + axis] = seeded[axis] }
        var cpuState = FPGSState(model: model)
        try cpu.step(&cpuState, contacts: stream, dt: 1.0 / 60.0)
        XCTAssertEqual(Array(cpu.warmLambda[closureBase..<(closureBase + 3)]),
                       seeded)

        let metal = try FPGSMetalSolver(
            model: model, options: options, capacity: capacity)
        var metalState = FPGSState(model: model)
        metal.upload(metalState)
        let warm = metal.bWarmStore.contents()
            .assumingMemoryBound(to: Float.self)
        for axis in 0..<3 { warm[closureBase + axis] = seeded[axis] }
        try metal.run(steps: 1, dt: 1.0 / 60.0, contacts: stream)
        metal.download(into: &metalState)
        XCTAssertEqual((0..<3).map { warm[closureBase + $0] }, seeded)
    }
}

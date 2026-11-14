import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

/// Newton's solve-mode matrix: `solve_mode` (serial | colored) and
/// `articulated_contact_response` (immediate | propagation).
/// See Documentation/Modes.md.
final class FPGSModeParityTests: XCTestCase {
    static let identity = Quat(real: 1, imag: .zero)

    /// A sprung carriage on a vertical slider with two feet on horizontal
    /// sliders. Both feet touch the ground, so the carriage joint is shared by
    /// two contact-bearing bodies and propagation's mass splitting is active.
    /// Prismatic-only trees keep Metal on the same integrator as the CPU.
    static func sliderWalker(at x: Float = 0) -> FPGSArticulation {
        let foot = FPGSBody(mass: 0.5, inertia: F3(repeating: 1e-3),
                            shape: .box(F3(0.05, 0.05, 0.05)), friction: 0.7)
        return FPGSArticulation(
            bodies: [FPGSBody(mass: 2, inertia: F3(repeating: 0.02)), foot, foot],
            joints: [
                FPGSJoint(type: .prismatic, parent: -1, child: 0,
                          parentAnchor: Transform(position: F3(x, 0, 0.2), rotation: identity),
                          axis: F3(0, 0, 1)),
                FPGSJoint(type: .prismatic, parent: 0, child: 1,
                          parentAnchor: Transform(position: F3(0, -0.15, -0.148), rotation: identity),
                          axis: F3(1, 0, 0)),
                FPGSJoint(type: .prismatic, parent: 0, child: 2,
                          parentAnchor: Transform(position: F3(0, 0.15, -0.148), rotation: identity),
                          axis: F3(1, 0, 0)),
            ])
    }

    /// A two-link revolute arm released horizontally; only its box tip has
    /// geometry, so each articulation has one contact-bearing body.
    static func swingingArm() -> FPGSArticulation {
        FPGSArticulation(
            bodies: [FPGSBody(mass: 1, inertia: F3(0.002, 0.01, 0.01), com: F3(0.1, 0, 0)),
                     FPGSBody(mass: 0.6, inertia: F3(0.001, 0.004, 0.004), com: F3(0.1, 0, 0),
                              shape: .box(F3(0.1, 0.03, 0.03)), friction: 0.5)],
            joints: [
                FPGSJoint(type: .revolute, parent: -1, child: 0,
                          parentAnchor: Transform(position: F3(0, 0, 0.3), rotation: identity),
                          axis: F3(0, 1, 0)),
                FPGSJoint(type: .revolute, parent: 0, child: 1,
                          parentAnchor: Transform(position: F3(0.2, 0, 0), rotation: identity),
                          childAnchor: Transform(position: F3(-0.1, 0, 0), rotation: identity),
                          axis: F3(0, 1, 0)),
            ])
    }

    static var options: FPGSOptions {
        var options = FPGSOptions()
        options.patchWrenchContacts = false
        return options
    }

    // MARK: - API and validation

    func testConfigurationFollowsNewtonValidationAndDefaults() throws {
        let defaults = try FPGSSolverConfiguration()
        XCTAssertEqual(defaults, .newtonDefault)
        XCTAssertEqual(defaults.solveMode, .serial)
        XCTAssertEqual(defaults.articulatedContactResponse, .immediate)
        XCTAssertEqual(FPGSSolverConfiguration.throughput.description, "serial+immediate")
        XCTAssertEqual(FPGSSolverConfiguration.latency.description, "colored+propagation")
        XCTAssertEqual(try FPGSSolverConfiguration(solveMode: .serial,
                                                   articulatedContactResponse: .propagation),
                       .serialPropagation)
        XCTAssertEqual(try FPGSSolverConfiguration(solveMode: .colored,
                                                   articulatedContactResponse: .propagation),
                       .latency)
        XCTAssertThrowsError(try FPGSSolverConfiguration(solveMode: .colored)) { error in
            XCTAssertEqual(error as? FPGSConfigurationError, .coloredRequiresPropagation)
        }
        XCTAssertThrowsError(try FPGSSolverConfiguration(
            solveMode: .colored, articulatedContactResponse: .immediate))
        XCTAssertEqual(Set(FPGSSolverConfiguration.all.map(\.description)),
                       ["serial+immediate", "serial+propagation", "colored+propagation"])
    }

    func testSolversExposeConfigurationAndKeepLegacyColoredSchedule() throws {
        let model = FPGSModel(articulations: [Self.sliderWalker()], worlds: 2)
        for configuration in FPGSSolverConfiguration.all {
            let gpu = try FPGSMetalSolver(model: model, options: Self.options,
                                          configuration: configuration)
            XCTAssertEqual(gpu.configuration, configuration)
            XCTAssertEqual(gpu.articulatedContactResponse, configuration.articulatedContactResponse)
            let cpu = try FPGSCPUSolver(model: model, options: Self.options,
                                        configuration: configuration)
            XCTAssertEqual(cpu.articulatedContactResponse, configuration.articulatedContactResponse)
        }
        // Source compatibility: the historical colored schedule of dense rows
        // remains constructible, and reports that it is not a Newton mode.
        let legacy = try FPGSMetalSolver(model: model, solveMode: .colored)
        XCTAssertEqual(legacy.articulatedContactResponse, .immediate)
        XCTAssertNil(legacy.configuration)
    }

    func testPropagationRejectsLoopClosuresLoudly() throws {
        let link = FPGSBody(mass: 1, inertia: F3(repeating: 0.01))
        let arm = FPGSArticulation(bodies: [link, link], joints: [
            FPGSJoint(type: .revolute, parent: -1, child: 0, axis: F3(0, 1, 0)),
            FPGSJoint(type: .revolute, parent: 0, child: 1,
                      parentAnchor: Transform(position: F3(0.2, 0, 0), rotation: Self.identity),
                      axis: F3(0, 1, 0)),
        ])
        let model = FPGSModel(articulations: [arm], worlds: 1, closures: [
            FPGSLoopClosure(bodyA: -1, bodyB: 1, rA: F3(0.3, 0, 0), rB: F3(0.1, 0, 0), lockRotation: false),
        ])
        for configuration in [FPGSSolverConfiguration.serialPropagation, .latency] {
            XCTAssertThrowsError(try FPGSMetalSolver(model: model, configuration: configuration)) {
                guard case .unsupported = $0 as? FPGSConfigurationError else {
                    return XCTFail("unexpected error \($0)")
                }
            }
            XCTAssertThrowsError(try FPGSCPUSolver(model: model, configuration: configuration))
        }
        XCTAssertNoThrow(try FPGSMetalSolver(model: model, configuration: .throughput))
    }

    // MARK: - Split response

    /// Two feet share the carriage slider. Newton's split response weights the
    /// shared joint's term by the two contact-bearing bodies: a vertical
    /// normal row on one foot sees 2 / (M + 2m) instead of 1 / (M + 2m).
    func testSplitResponseWeightsSharedJointsByContactBodies() throws {
        let model = FPGSModel(articulations: [Self.sliderWalker()], worlds: 1, gravity: .zero)
        let options = Self.options
        let cpu = try FPGSCPUSolver(model: model, options: options,
                                    configuration: .serialPropagation)
        var state = FPGSState(model: model)
        state.qd[0] = -0.5
        cpu.step(&state, dt: 1.0 / 240)
        let rows = cpu.rows[0]
        var normals = 0
        for i in 0..<rows.count where rows.type[i] == .contact {
            normals += 1
            XCTAssertTrue(rows.isPropagation[i])
            let exact = rows.diag[i] - options.cfm
            let split = rows.diagSplit[i] - options.cfm
            XCTAssertEqual(exact, 1 / 3.0, accuracy: 1e-3)
            XCTAssertEqual(split, 2 / 3.0, accuracy: 2e-3)
        }
        XCTAssertEqual(normals, 8)
    }

    // MARK: - Equivalences

    func stepCPU(_ model: FPGSModel, _ configuration: FPGSSolverConfiguration,
                 _ initial: FPGSState, steps: Int, options: FPGSOptions = options) throws -> FPGSState {
        let cpu = try FPGSCPUSolver(model: model, options: options, configuration: configuration)
        var state = initial
        for _ in 0..<steps { cpu.step(&state, dt: 1.0 / 240) }
        return state
    }

    func stepMetal(_ model: FPGSModel, _ configuration: FPGSSolverConfiguration,
                   _ initial: FPGSState, steps: Int, options: FPGSOptions = options) throws -> FPGSState {
        let gpu = try FPGSMetalSolver(model: model, options: options, configuration: configuration)
        // The CPU oracle detects contacts every substep; compare at that cadence.
        gpu.contactCadence = .everySubstep
        gpu.upload(initial)
        try gpu.run(steps: steps, dt: 1.0 / 240)
        var state = initial
        gpu.download(into: &state)
        return state
    }

    func assertClose(_ a: FPGSState, _ b: FPGSState, accuracy: Float, _ label: String,
                     file: StaticString = #filePath, line: UInt = #line) {
        for (x, y) in zip(a.q, b.q) {
            XCTAssertTrue(x.isFinite && y.isFinite, label, file: file, line: line)
            XCTAssertEqual(x, y, accuracy: accuracy, "q " + label, file: file, line: line)
        }
        for (x, y) in zip(a.qd, b.qd) {
            XCTAssertEqual(x, y, accuracy: 10 * accuracy, "qd " + label, file: file, line: line)
        }
    }

    /// With one contact-bearing body per articulation no joint is shared, the
    /// split response equals the exact one and the propagation sweep is the
    /// immediate sweep reordered only by its dense prefix: both responses
    /// agree up to rounding on each backend.
    func testPropagationEqualsImmediateWithoutSharedJoints() throws {
        var box = FPGSSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, at: F3(1, 0, 0.1))
        box.bodies[0].friction = 0.5
        let model = FPGSModel(articulations: [Self.swingingArm(), box], worlds: 2)
        var initial = FPGSState(model: model)
        initial.qd[2] = 1.0    // world 0: box slides along x
        initial.qd[8 + 2] = -0.7
        initial.qd[8] = 2.0    // world 1: arm swings down faster
        let steps = 90
        let cpuImmediate = try stepCPU(model, .throughput, initial, steps: steps)
        let cpuPropagation = try stepCPU(model, .serialPropagation, initial, steps: steps)
        assertClose(cpuPropagation, cpuImmediate, accuracy: 2e-4, "CPU propagation vs immediate")
        let gpuImmediate = try stepMetal(model, .throughput, initial, steps: steps)
        for configuration in [FPGSSolverConfiguration.serialPropagation, .latency] {
            let gpu = try stepMetal(model, configuration, initial, steps: steps)
            assertClose(gpu, gpuImmediate, accuracy: 2e-4, "Metal \(configuration) vs immediate")
        }
        // The arm tip reached the ground: its link carries propagation rows.
        let cpu = try FPGSCPUSolver(model: model, options: Self.options,
                                    configuration: .serialPropagation)
        var state = initial
        var armRows = 0
        for _ in 0..<steps {
            cpu.step(&state, dt: 1.0 / 240)
            let rows = cpu.rows[0]
            armRows += (0..<rows.count).filter {
                rows.isPropagation[$0] && rows.slotBody[$0].x == 1
            }.count
        }
        XCTAssertGreaterThan(armRows, 0)
    }

    /// Shared joints: the Metal sweeps (serial and colored) reproduce the CPU
    /// oracle, and propagation is a different algorithm than immediate here.
    func testSharedJointPropagationMetalMatchesCPU() throws {
        let model = FPGSModel(articulations: [Self.sliderWalker(), Self.sliderWalker(at: 0.6)],
                              worlds: 3)
        var initial = FPGSState(model: model)
        for w in 0..<3 {
            for walker in 0..<2 {
                let base = w * 6 + walker * 3
                initial.qd[base] = -0.4 - 0.1 * Float(w)
                initial.qd[base + 1] = 0.3 * Float(walker + 1)
                initial.qd[base + 2] = -0.2 * Float(w)
            }
        }
        let steps = 60
        let cpuImmediate = try stepCPU(model, .throughput, initial, steps: steps)
        let gpuImmediate = try stepMetal(model, .throughput, initial, steps: steps)
        assertClose(gpuImmediate, cpuImmediate, accuracy: 1e-4, "control: immediate Metal vs CPU")

        let cpu = try stepCPU(model, .serialPropagation, initial, steps: steps)
        for configuration in [FPGSSolverConfiguration.serialPropagation, .latency] {
            let gpu = try stepMetal(model, configuration, initial, steps: steps)
            assertClose(gpu, cpu, accuracy: 1e-4, "Metal \(configuration) vs CPU propagation")
        }
        // With few sweeps the Jacobi-across-bodies iterates of propagation
        // differ from immediate Gauss-Seidel (both converge to one solution).
        var few = Self.options
        few.iterations = 2
        let fewImmediate = try stepCPU(model, .throughput, initial, steps: 1, options: few)
        let fewPropagation = try stepCPU(model, .serialPropagation, initial, steps: 1, options: few)
        var difference: Float = 0
        for (a, b) in zip(fewPropagation.qd, fewImmediate.qd) { difference = max(difference, abs(a - b)) }
        XCTAssertGreaterThan(difference, 1e-3, "split response must change the iterates")
        let fewMetal = try stepMetal(model, .latency, initial, steps: 1, options: few)
        assertClose(fewMetal, fewPropagation, accuracy: 1e-5, "unconverged colored propagation vs CPU")
        // Feet stay on the ground (no sinking), carriage supported.
        for w in 0..<3 {
            for walker in 0..<2 {
                XCTAssertGreaterThan(cpu.q[w * 6 + walker * 3], -0.01)
            }
        }
    }

    /// The colored propagation sweep runs units of one dependency level in
    /// parallel; levels reproduce the serial order, so the two schedules
    /// agree to rounding on a dense multi-body world.
    func testColoredPropagationReproducesSerialSweep() throws {
        var articulations: [FPGSArticulation] = []
        for k in 0..<6 {
            articulations.append(FPGSSystemTests.freeBox(
                half: F3(repeating: 0.05), mass: 0.4,
                at: F3(Float(k % 3) * 0.101, Float(k / 3) * 0.101, 0.05 + 0.002 * Float(k))))
        }
        articulations.append(Self.sliderWalker(at: 0.8))
        articulations.append(Self.swingingArm())
        let model = FPGSModel(articulations: articulations, worlds: 2)
        var initial = FPGSState(model: model)
        let dofsPerWorld = model.dofCount / 2
        for w in 0..<2 {
            for k in 0..<6 {
                initial.qd[w * dofsPerWorld + k * 6] = 0.2 * Float(k % 3) - 0.2
                initial.qd[w * dofsPerWorld + k * 6 + 2] = -0.3
            }
        }
        let capacity = FPGSCapacity(maxRowsPerWorld: 256)
        func run(_ configuration: FPGSSolverConfiguration) throws -> FPGSState {
            let gpu = try FPGSMetalSolver(model: model, options: Self.options,
                                          configuration: configuration, capacity: capacity)
            gpu.upload(initial)
            try gpu.run(steps: 40, dt: 1.0 / 240)
            var state = initial
            gpu.download(into: &state)
            return state
        }
        let serial = try run(.serialPropagation)
        let colored = try run(.latency)
        assertClose(colored, serial, accuracy: 2e-5, "colored vs serial propagation")
        let cpu = try FPGSCPUSolver(model: model, options: Self.options,
                                    configuration: .serialPropagation, capacity: capacity)
        var state = initial
        for _ in 0..<40 { cpu.step(&state, dt: 1.0 / 240) }
        // Free boxes and sliders share the CPU integrator; the revolute arm
        // uses Metal's adaptive kinetic integration, so compare the others.
        for d in 0..<(36 + 3) {
            for w in 0..<2 {
                XCTAssertEqual(serial.qd[w * dofsPerWorld + d], state.qd[w * dofsPerWorld + d],
                               accuracy: 1e-3, "dof \(d) world \(w)")
            }
        }
    }
}

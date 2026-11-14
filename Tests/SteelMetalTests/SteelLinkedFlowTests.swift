import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

final class SteelLinkedFlowTests: XCTestCase {
    private func options() -> SteelOptions {
        var result = SteelOptions()
        result.angularDamping = 0
        result.velocityIterations = 0
        return result
    }

    // Lz = (I_root + I_slider + m*r^2)*omega must remain constant.
    // After radial expansion slows rotation, an angular-only shortcut used
    // to freeze omega while r kept growing, creating angular momentum.
    func testRadialSliderConservesAnalyticEnergyAndAngularMomentum() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let art = SteelArticulation(bodies: [
            SteelBody(mass: 1, inertia: F3(repeating: 0.1)),
            SteelBody(mass: 1, inertia: F3(repeating: 0.01))], joints: [
            SteelJoint(type: .revolute, parent: -1, child: 0, axis: F3(0, 0, 1)),
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(1, 0, 0))])
        var model = SteelModel(articulations: [art], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        for mode in SteelGPUSolveMode.allCases {
            let gpu = try SteelMetalSolver(model: model, options: options(), solveMode: mode)
            var state = SteelState(model: model)
            state.q[1] = 1
            state.qd = [4, 0.5]
            let initialEnergy: Float = 0.5 * (1.11 * 16 + 0.25)
            let initialMomentum: Float = 1.11 * 4
            gpu.upload(state)
            var energyError: Float = 0, momentumError: Float = 0
            for _ in 0..<1200 {
                try gpu.run(steps: 1, dt: 1 / 120)
                gpu.download(into: &state)
                let inertia: Float = 0.11 + state.q[1] * state.q[1]
                let energy = 0.5 * (inertia * state.qd[0] * state.qd[0] + state.qd[1] * state.qd[1])
                energyError = max(energyError, abs(energy / initialEnergy - 1))
                momentumError = max(momentumError, abs(inertia * state.qd[0] / initialMomentum - 1))
            }
            print("RADIAL_PHYSICAL", mode, energyError, momentumError)
            XCTAssertLessThan(energyError, 0.002, "\(mode)")
            XCTAssertLessThan(momentumError, 0.002, "\(mode)")
        }
    }

    func testFastChainAgainstIndependentTrajectoryAndLongHorizonEnergy() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        let oracle = SteelBallChainDoubleReference(links: 12,trajectoryLoading:0)
        var reference = oracle.initial()
        for _ in 0..<1920 { oracle.step(&reference, 1.0 / 1920) }
        let expectedVelocity = reference.v.flatMap { [$0.x, $0.y, $0.z] }
        let expectedCenters = oracle.geometry(reference)
        var model = SteelModel(articulations: [SteelSpinEdgeTests.ballChain(links: 12)], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        let options = options()
        let reader = SteelCPUSolver(model: model, options: options)
        let audit = SteelIntegrationAuditTests()
        for mode in SteelGPUSolveMode.allCases {
            for rate in [60, 120, 240, 960] {
                var state = SteelState(model: model)
                state.qd[0] = 12
                for joint in 1..<12 { state.qd[3 * joint + joint % 2] = 0.24 }
                let initialEnergy = audit.measure(reader, state).energy
                let gpu = try SteelMetalSolver(model: model, options: options,
                    capacity: SteelCapacity(maxRowsPerWorld: 8), solveMode: mode)
                gpu.upload(state)
                var peakEnergyError = 0.0
                // The coarse case must remain stable for twenty seconds.
                for step in 1...(rate == 60 ? 20 * rate : rate) {
                    try gpu.run(steps: 1, dt: 1 / Float(rate))
                    gpu.download(into: &state)
                    let measured = audit.measure(reader, state)
                    peakEnergyError = max(peakEnergyError, abs(measured.energy / initialEnergy - 1))
                    if step == rate {
                        let velocityError = zip(state.qd, expectedVelocity).map { abs(Double($0) - $1) }.max()!
                        let positionError = measured.positions.indices.map { body in
                            let p = measured.positions[body]
                            return length(SIMD3(p[0], p[1], p[2]) - expectedCenters[body])
                        }.max()!
                        XCTAssertLessThan(velocityError, 0.1, "\(mode) \(rate) Hz")
                        XCTAssertLessThan(positionError, 0.00025, "\(mode) \(rate) Hz")
                    }
                }
                XCTAssertLessThan(peakEnergyError, 0.005, "\(mode) \(rate) Hz")
            }
        }
    }

    func testSelectionIsPerArticulationAndSurvivesResetAndModeSwitch() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        var chain = SteelSpinEdgeTests.ballChain(links: 4)
        for joint in chain.joints.indices { chain.joints[joint].type = .revolute }
        var limited = chain
        limited.joints[0].velocityLimit = 10
        var model = SteelModel(articulations: [limited, chain], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        let gpu = try SteelMetalSolver(model: model, options: options(),
            capacity: SteelCapacity(maxRowsPerWorld: 8))
        let second = Int(model.articulationDofStart[1])
        let initial = SteelState(model: model)
        for mode in SteelGPUSolveMode.allCases {
            gpu.solveMode = mode
            var state = initial
            state.qd[0] = 12
            state.qd[second] = 12
            gpu.upload(state)
            try gpu.run(steps: 1, dt: 1 / 60)
            gpu.download(into: &state)
            let intervals = try XCTUnwrap(gpu.linkedFlow).suggested.contents().assumingMemoryBound(to: Float.self)
            XCTAssertNotEqual(intervals[0], 0, "limited trees receive physical kinetic integration")
            XCTAssertNotEqual(intervals[1], 0, "unconstrained neighbor receives kinetic integration")
            XCTAssertLessThanOrEqual(abs(state.qd[0]), 10.001)
            let retainedLimitedInterval = intervals[0]
            let retainedInterval = intervals[1]
            gpu.upload(initial)
            try gpu.run(steps: 10, dt: 1 / 60)
            gpu.download(into: &state)
            XCTAssertEqual(state.q, initial.q)
            XCTAssertEqual(state.qd, initial.qd)
            XCTAssertEqual(intervals[0], retainedLimitedInterval)
            XCTAssertEqual(intervals[1], retainedInterval, "trusted upload preserves history by default")
            gpu.upload(initial, resetSolverHistory: true)
            XCTAssertEqual(intervals[0], 0)
            XCTAssertEqual(intervals[1], 0, "explicit reset clears the adaptive interval")
            var wake = initial
            wake.qd[second] = 12
            gpu.upload(wake)
            try gpu.run(steps: 1, dt: 1 / 60)
            gpu.download(into: &state)
            XCTAssertEqual(Array(state.qd.prefix(second)), Array(initial.qd.prefix(second)))
            XCTAssertNotEqual(Array(state.qd.suffix(second)), Array(initial.qd.suffix(second)))
        }
    }
    func testResidentResetClearsOnlySelectedKineticHistory() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        var chain = SteelSpinEdgeTests.ballChain(links: 4)
        chain.bodies[0].shape = .sphere(radius: 0.001)
        var model = SteelModel(articulations: [chain], worlds: 3, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0]
        var initial = SteelState(model: model)
        for art in 0..<3 { initial.qd[Int(model.articulationDofStart[art])] = 12 }
        func make() throws -> SteelMetalSolver {
            let gpu = try SteelMetalSolver(model: model, options: options(),
                capacity: SteelCapacity(maxRowsPerWorld: 8))
            gpu.upload(initial)
            return gpu
        }
        let gpu = try make(), uninterrupted = try make(), fresh = try make()
        try gpu.run(steps: 10, dt: 1 / 60)
        try uninterrupted.run(steps: 11, dt: 1 / 60)
        try fresh.run(steps: 1, dt: 1 / 60)
        let flow = try XCTUnwrap(gpu.linkedFlow)
        let intervals = flow.suggested.contents().assumingMemoryBound(to: Float.self)
        let before = Array(UnsafeBufferPointer(start: intervals, count: 3))
        flow.failed.contents().assumingMemoryBound(to: UInt32.self)[1] = 1
        func buffer<T>(_ values: [T]) -> MTLBuffer {
            values.withUnsafeBytes { gpu.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        }
        let mask = buffer([UInt32(0), 1, 0])
        let preparation = try SteelDeviceContactPreparation(solver: gpu)
        let command = try XCTUnwrap(gpu.queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        preparation.encodeReset(mask: mask, initialQ: buffer(initial.q), initialQd: buffer(initial.qd),
            initialControls: gpu.bControls, into: encoder)
        encoder.endEncoding()
        command.commit(); command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        XCTAssertEqual(intervals[0], before[0])
        XCTAssertEqual(intervals[1], 0)
        XCTAssertEqual(intervals[2], before[2])
        XCTAssertEqual(flow.failed.contents().assumingMemoryBound(to: UInt32.self)[1], 0)
        try gpu.run(steps: 1, dt: 1 / 60)
        var actual = initial, kept = initial, restarted = initial
        gpu.download(into: &actual); uninterrupted.download(into: &kept); fresh.download(into: &restarted)
        let nq = model.coordCount / 3, nd = model.dofCount / 3
        for world in 0..<3 {
            let expected = world == 1 ? restarted : kept
            XCTAssertEqual(Array(actual.q[world*nq..<(world+1)*nq]), Array(expected.q[world*nq..<(world+1)*nq]))
            XCTAssertEqual(Array(actual.qd[world*nd..<(world+1)*nd]), Array(expected.qd[world*nd..<(world+1)*nd]))
        }
    }

}

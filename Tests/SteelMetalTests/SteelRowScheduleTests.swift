import SteelCore
import XCTest
@testable import SteelMetal

final class SteelRowScheduleTests: XCTestCase {
    func testLimitedDriveUsesOneRowAndPrescalingSkipsItsArticulationPeersWhenFused() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let motor = SteelJoint(type: .prismatic, parent: -1, child: 0, axis: F3(1, 0, 0),
                               targetKd: 100, targetVelocity: 4, effortLimit: 1000, velocityLimit: 1)
        let slider = SteelJoint(type: .prismatic, parent: 0, child: 1, axis: F3(0, 1, 0))
        var model = SteelModel(articulations: [.init(bodies: [body, body], joints: [motor, slider])],
                               worlds: 1, gravity: .zero)
        model.groundEnabled = false
        for response in [SteelSolverConfiguration.immediate, .propagation] {
            for fused in [true, false] {
                var options = SteelOptions.newtonSteel
                options.iterations = 2
                options.rowSchedule = .phased
                options.fuseJointVelocityLimits = fused
                let cpu = try SteelCPUSolver(model: model, options: options, configuration: response)
                let gpu = try SteelMetalSolver(model: model, options: options, configuration: response)
                var state = SteelState(model: model)
                state.qd = [4, 0.75]
                gpu.upload(state)
                try cpu.stepChecked(&state, dt: 0.01)
                try gpu.run(steps: 1, dt: 0.01)
                var observed = state
                gpu.download(into: &observed)
                for rates in [state.qd, observed.qd] {
                    XCTAssertEqual(rates[0], 1, accuracy: 2e-5, "\(response) fused=\(fused)")
                    XCTAssertEqual(rates[1], fused ? 0.75 : 0.1875, accuracy: 2e-5)
                }
                XCTAssertEqual(cpu.rowCapacityUsage[0].emitted, fused ? 1 : 3)
                XCTAssertEqual(gpu.rowCapacityUsage[0].emitted, fused ? 1 : 3)
            }
        }
    }

    func testContactOpposingAnUpperJointLimitFollowsPhaseOrder() throws {
        let joint = SteelJoint(type: .prismatic, parent: -1, child: 0, limitUpper: 0)
        var model = SteelModel(articulations: [.init(bodies: [.init(mass: 1, inertia: F3(repeating: 1))],
                                                       joints: [joint])], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.contactBodyOfShape = [0, -1]
        let dt: Float = 0.01
        var stream = RigidContactStream(capacity: 1)
        stream.append(RigidContactRecord(shapeA: 0, shapeB: 1, worldIndex: 0, feature: 0,
            pointA: .zero, thicknessA: 0, pointB: F3(0, 0, 0.01), thicknessB: 0,
            normal: F3(0, 0, -1), friction: 0), material: .init(restitution: 0, staticFriction: 0))
        for response in [SteelSolverConfiguration.immediate, .propagation] {
            for schedule in [SteelRowSchedule.phased, .contactThenInternal] {
                var options = SteelOptions.newtonSteel
                options.iterations = 3
                options.velocityIterations = 0
                options.rowSchedule = schedule
                var state = SteelState(model: model)
                state.q[0] = 0.01
                let gpu = try SteelMetalSolver(model: model, options: options, configuration: response, contactStorage: .externalOnly)
                gpu.upload(state)
                try gpu.run(steps: 1, dt: dt, contacts: stream)
                var observed = state
                gpu.download(into: &observed)
                let cpu = try SteelCPUSolver(model: model, options: options, configuration: response, contactStorage: .externalOnly)
                try cpu.step(&state, contacts: stream, dt: dt)
                // The joint wants -.2 m/s to recover its limit violation. The touching
                // floor wants nonnegative velocity. The last phase sets the limiting speed.
                let expected: Float = schedule == .phased ? 0 : -0.2
                XCTAssertEqual(state.qd[0], expected, accuracy: 1e-5, "\(response) \(schedule)")
                XCTAssertEqual(observed.qd[0], expected, accuracy: 1e-5, "\(response) \(schedule)")
            }
        }
    }
}

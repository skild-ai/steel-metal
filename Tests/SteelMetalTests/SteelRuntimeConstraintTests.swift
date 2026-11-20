import Metal
import SteelCore
import XCTest
import simd
@testable import SteelMetal

final class SteelRuntimeConstraintTests: XCTestCase {
    private let dt: Float = 0.01
    private let x = F3(1, 0, 0), y = F3(0, 1, 0), z = F3(0, 0, 1)

    private func mimicModel(enabled: Bool = true) -> SteelModel {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let joints = [
            SteelJoint(type: .prismatic, parent: -1, child: 0, axis: x, armature: 0),
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: y, armature: 0),
        ]
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: [body, body], joints: joints)], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.mimicConstraints = [.init(followerDof: 1, leaderDof: 0, followerCoordinate: 1, leaderCoordinate: 0,
                                       offset: 0, scale: 1, enabled: enabled)]
        return model
    }

    func testSerialMimicEditsSurviveResetAndRebuildProjection() throws {
        let model = mimicModel(enabled: false)
        var options = SteelOptions.newtonSteel
        options.enableBilateralPreelimination = true
        options.iterations = 0  // Only the Schur projection moves the predictor.
        let cpu = try SteelCPUSolver(model: model, options: options, configuration: .immediate)
        let gpu = try SteelMetalSolver(model: model, options: options)
        var initial = SteelState(model: model)
        initial.qd = [1, -1]
        for (step, enabled) in [false, true, false, true].enumerated() {
            let change: Bool? = step == 0 ? nil : enabled
            try cpu.updateMimic(0, offset: 0.1, scale: -0.5, enabled: change)
            try gpu.updateMimic(0, offset: 0.1, scale: -0.5, enabled: change)
            XCTAssertThrowsError(try gpu.updateMimic(0, offset: .nan, enabled: !enabled))
            cpu.resetHistory()
            var expected = initial, actual = initial
            try cpu.stepChecked(&expected, dt: dt)
            gpu.upload(initial)
            try gpu.run(steps: 1, dt: dt)
            gpu.download(into: &actual)
            for i in actual.qd.indices { XCTAssertEqual(actual.qd[i], expected.qd[i], accuracy: 1e-5) }
            if enabled {
                XCTAssertEqual(actual.qd[1] + 0.5 * actual.qd[0], 2, accuracy: 0.004)
            } else {
                XCTAssertEqual(actual.qd, initial.qd)
            }
        }
    }

    func testResidentEditWaitsForQueuedSteps() throws {
        let model = mimicModel()
        var options = SteelOptions.newtonSteel
        options.iterations = 1
        var initial = SteelState(model: model)
        initial.qd = [1, -1]
        let resident = try SteelResidentSolver(model: model, initialState: initial, options: options)
        try resident.run(steps: 1, dt: dt, waitUntilCompleted: false)
        try resident.updateMimic(0, enabled: false)
        var reached = initial
        try resident.download(into: &reached)
        XCTAssertEqual(reached.qd[0], reached.qd[1], accuracy: 1e-5)
        var independent = initial
        try resident.upload(initial)
        try resident.run(steps: 1, dt: dt)
        try resident.download(into: &independent)
        XCTAssertEqual(independent.qd, initial.qd)
    }

    func testInitiallyDisabledLoopCanBeEnabledInEachBackend() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for type in [SteelJointType.prismatic, .free] {
            let root = SteelArticulation(
                bodies: [body], joints: [SteelJoint(type: type, parent: -1, child: 0, axis: x, armature: 0)])
            let pin = SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: false, enabled: false)
            var model = SteelModel(articulations: [root], worlds: 1, gravity: .zero, closures: [pin])
            model.groundEnabled = false
            var initial = SteelState(model: model)
            initial.qd[0] = 1
            let options = SteelOptions.newtonSteel
            let cpu = try SteelCPUSolver(model: model, options: options, configuration: .immediate)
            let serial = try SteelMetalSolver(model: model, options: options, device: device)
            let scene = try packed(model, state: initial)
            let colored = try ColoredSolver(scene: scene, device: device, keepsGPUWarm: false)
            for enabled in [false, true] {
                if enabled {
                    try cpu.updateLoopClosure(0, enabled: true)
                    try serial.updateLoopClosure(0, enabled: true)
                    try colored.updateLoopClosure(0, enabled: true)
                }
                var a = initial, b = initial
                cpu.resetHistory()
                serial.resetHistory()
                serial.upload(initial)
                try colored.reset(initialStateOf: scene)
                try cpu.stepChecked(&a, dt: dt)
                try serial.run(steps: 1, dt: dt)
                serial.download(into: &b)
                try step(colored, frames: 1)
                XCTAssertEqual(b.q[0], a.q[0], accuracy: 1e-6)
                let positions = [a.q[0], b.q[0], colored.bodyFrame(0).position.x]
                for position in positions {
                    if enabled {
                        // The soft pin can leave a small velocity residual on its first solve.
                        XCTAssertLessThan(abs(position), dt * 0.025)
                    } else {
                        XCTAssertEqual(position, dt, accuracy: 1e-6)
                    }
                }
            }
        }
    }

    func testSerialHingeAnchorAndAxesUpdateAndClearOnlyOwnHistory() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let root = SteelArticulation(
            bodies: [body], joints: [SteelJoint(type: .free, parent: -1, child: 0, armature: 0)])
        let hinge = SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: false, hingeAxes: (z, z))
        let pin = SteelLoopClosure(bodyA: -1, bodyB: 1, rA: .zero, rB: .zero, lockRotation: false)
        var model = SteelModel(articulations: [root, root], worlds: 1, gravity: .zero, closures: [hinge, pin])
        model.groundEnabled = false
        var options = SteelOptions.newtonSteel
        options.iterations = 4
        options.angularDamping = 0
        let cpu = try SteelCPUSolver(model: model, options: options, configuration: .immediate)
        let gpu = try SteelMetalSolver(model: model, options: options)
        let cpuWarm = cpu.contactPairWarmCapacity * SteelWarmLayout.rowsPerPair
        let gpuWarm = gpu.warmPairCapacity * SteelWarmLayout.rowsPerPair
        let impulses = gpu.bWarmStore.contents().assumingMemoryBound(to: Float.self)
        cpu.warmLambda[cpuWarm] = 1
        cpu.warmLambda[cpuWarm + 6] = 2
        impulses[gpuWarm] = 1
        impulses[gpuWarm + 6] = 2
        try cpu.updateLoopClosure(0, enabled: false, parentAnchor: 0.1 * x, parentHingeAxis: x, childHingeAxis: x)
        try gpu.updateLoopClosure(0, enabled: false, parentAnchor: 0.1 * x, parentHingeAxis: x, childHingeAxis: x)
        XCTAssertEqual(cpu.warmLambda[cpuWarm], 0)
        XCTAssertEqual(cpu.warmLambda[cpuWarm + 6], 2)
        XCTAssertEqual(impulses[gpuWarm], 0)
        XCTAssertEqual(impulses[gpuWarm + 6], 2)
        XCTAssertThrowsError(try gpu.updateLoopClosure(0, enabled: true, childHingeAxis: .zero))
        var initial = SteelState(model: model)
        initial.qd[3] = 1
        var a = initial, b = initial
        gpu.upload(initial)
        for enabled in [false, true] {
            try cpu.updateLoopClosure(0, enabled: enabled)
            try gpu.updateLoopClosure(0, enabled: enabled)
            for _ in 0..<60 { try cpu.stepChecked(&a, dt: dt) }
            try gpu.run(steps: 60, dt: dt)
            gpu.download(into: &b)
            XCTAssertEqual(a.q[0], b.q[0], accuracy: 1e-4)
            XCTAssertEqual(b.q[0], enabled ? 0.1 : 0, accuracy: 1e-4)
            XCTAssertEqual(b.qd[3], 1, accuracy: 1e-4)
        }
    }

    func testWeldRestRotationUpdatesSerialAndColored() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let root = SteelArticulation(
            bodies: [body], joints: [SteelJoint(type: .free, parent: -1, child: 0, armature: 0)])
        let weld = SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: true)
        var model = SteelModel(articulations: [root], worlds: 1, gravity: .zero, closures: [weld])
        model.groundEnabled = false
        let initial = SteelState(model: model)
        let target = Quat(angle: 0.4, axis: z)
        var options = SteelOptions.newtonSteel
        options.angularDamping = 0
        let serial = try SteelMetalSolver(model: model, options: options)
        let input = try packed(model, state: initial)
        let colored = try ColoredSolver(scene: input, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try serial.updateLoopClosure(0, restRotation: target)
        try colored.updateLoopClosure(0, restRotation: target)
        serial.upload(initial)
        colored.reset()
        try serial.run(steps: 60, dt: dt)
        try step(colored, frames: 60)
        var result = initial
        serial.download(into: &result)
        let serialQ = SIMD4(result.q[3], result.q[4], result.q[5], result.q[6])
        XCTAssertEqual(abs(simd_dot(serialQ, target.vector)), 1, accuracy: 1e-6)
        XCTAssertEqual(abs(simd_dot(colored.bodyFrame(0).orientation, target.vector)), 1, accuracy: 1e-6)
    }

    private func packed(_ model: SteelModel, state: SteelState) throws -> ColoredPackedScene {
        var options = SteelOptions.newtonSteel
        options.angularDamping = 0
        options.iterations = 6
        return try ColoredScenePacker.pack(ColoredSceneInput(
            name: "runtime constraints", model: model, state: state, options: options,
            frameDuration: Double(dt), substeps: 1))
    }

    private func step(_ solver: ColoredSolver, frames: Int) throws {
        for _ in 0..<frames {
            let command = try solver.step()
            command.waitUntilCompleted()
            XCTAssertNil(command.error)
        }
    }

    func testColoredMimicUpdateUsesAuthoredRowOrderAcrossArticulations() throws {
        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        let joints = [
            SteelJoint(type: .prismatic, parent: -1, child: 0, axis: x, armature: 0),
            SteelJoint(type: .prismatic, parent: 0, child: 1, axis: y, armature: 0),
        ]
        let branch = SteelArticulation(bodies: [body, body], joints: joints)
        var model = SteelModel(articulations: [branch, branch], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        model.mimicConstraints = [
            .init(followerDof: 3, leaderDof: 2, followerCoordinate: 3, leaderCoordinate: 2, offset: 0, scale: 1),
            .init(followerDof: 1, leaderDof: 0, followerCoordinate: 1, leaderCoordinate: 0, offset: 0, scale: 1),
        ]
        var initial = SteelState(model: model)
        initial.qd = [1, -1, -0.5, 0.5]
        let scene = try packed(model, state: initial)
        let solver = try ColoredSolver(scene: scene, device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        try solver.updateMimic(1, enabled: false)
        try step(solver, frames: 1)
        var state = initial
        solver.readJointState(coordinates: &state.q, rates: &state.qd)
        XCTAssertEqual(Array(state.qd.prefix(2)), [1, -1])
        XCTAssertEqual(state.qd[2], state.qd[3], accuracy: 1e-5)
    }

    func testColoredMimicAndLoopEditsSurviveFullAndIndependentReset() throws {
        let model = mimicModel(enabled: false)
        var initial = SteelState(model: model)
        initial.qd = [1, -1]
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let input = try packed(model, state: initial)
        let mimic = try ColoredSolver(scene: input, device: device, keepsGPUWarm: false, batchWorlds: 2)
        try mimic.updateMimic(0, offset: 0.1, scale: -0.5)
        try mimic.reset(initialStateOf: input)
        try step(mimic, frames: 1)
        var q = initial.q, qd = initial.qd
        for world in 0..<2 {
            mimic.readJointState(coordinates: &q, rates: &qd, world: world)
            XCTAssertEqual(qd, initial.qd)
        }
        try mimic.updateMimic(0, enabled: true)
        try mimic.reset(worlds: [1: input])
        try step(mimic, frames: 1)
        mimic.readJointState(coordinates: &q, rates: &qd, world: 1)
        XCTAssertEqual(qd[1] + 0.5 * qd[0], 2, accuracy: 1e-4)

        let body = SteelBody(mass: 1, inertia: F3(repeating: 1))
        func single(_ type: SteelJointType) -> SteelArticulation {
            SteelArticulation(bodies: [body], joints: [SteelJoint(type: type, parent: -1, child: 0, armature: 0)])
        }
        let freeHinge = SteelLoopClosure(bodyA: -1, bodyB: 1, rA: .zero, rB: .zero, lockRotation: false,
                                         hingeAxes: (z, z))
        let denseHinge = SteelLoopClosure(bodyA: -1, bodyB: 0, rA: .zero, rB: .zero, lockRotation: false,
                                          hingeAxes: (z, z))
        var rods = SteelModel(articulations: [single(.ball), single(.free)], worlds: 1, gravity: .zero,
                              closures: [freeHinge, denseHinge])
        rods.groundEnabled = false
        var hingeState = SteelState(model: rods)
        let tilted = Quat(angle: 0.25, axis: y).vector
        hingeState.q.replaceSubrange(0..<4, with: [tilted.x, tilted.y, tilted.z, tilted.w])
        hingeState.qd[0] = 1
        hingeState.qd[6] = 1
        let frames = try packed(rods, state: hingeState)
        let hinge = try ColoredSolver(scene: frames, device: device, keepsGPUWarm: false, batchWorlds: 2)
        XCTAssertEqual(hinge.loopClosureCount, 2)
        // The input order is independent of their internal dense/inter-body packing order.
        try hinge.updateLoopClosure(0, enabled: false, parentAnchor: 0.1 * x, parentHingeAxis: x, childHingeAxis: x)
        try hinge.updateLoopClosure(1, parentHingeAxis: x, childHingeAxis: -x)
        try hinge.reset(initialStateOf: frames)
        try step(hinge, frames: 1)
        XCTAssertEqual(hinge.bodyFrame(1, world: 0).position.x, 0, accuracy: 1e-6)
        try hinge.updateLoopClosure(0, enabled: true)
        try hinge.reset(worlds: [1: frames])
        try step(hinge, frames: 60)
        for world in 0..<2 {
            XCTAssertEqual(hinge.bodyFrame(1, world: world).position.x, 0.1, accuracy: 1e-4)
            let denseAxis = Quat(vector: hinge.bodyFrame(0, world: world).orientation).act(x)
            XCTAssertGreaterThan(simd_dot(denseAxis, x), 0.9999)
            var cq = hingeState.q, rates = hingeState.qd
            hinge.readJointState(coordinates: &cq, rates: &rates, world: world)
            XCTAssertEqual(rates[0], 1, accuracy: 1e-4)
            XCTAssertEqual(rates[6], 1, accuracy: 1e-4)
        }
    }
}

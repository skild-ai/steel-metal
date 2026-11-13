import XCTest
import Metal
import simd
import SteelCore
import GPUSimDemos
@testable import SteelMetal

final class FPGSDampingTests: XCTestCase {
    func testScalarKineticKickUsesDampedMassResponse() throws {
        let compiled = try FPGSSceneCompiler.compile(from:Demos.pendulum(links:2,massRatio:1),budget:.cpu)
        var model = compiled.model
        model.gravity = .zero
        model.authoredLinearDamping = 30
        model.authoredAngularDamping = 60
        var state = compiled.initialState
        state.qd = [7,-3,4]
        let cpu = FPGSCPUSolver(model:model)
        let h: Float = 0.02
        cpu.prepareStep(state,dt:h)
        let actual = cpu.vHat
        let reference = FPGSCPUSolver(model:model)
        func acceleration(_ velocity:[Float]) -> [Float] {
            var sample = state; sample.qd = velocity
            reference.qdWork = velocity
            reference.forwardKinematics(sample)
            reference.inverseDynamics(sample,dt:h)
            reference.computeTau(sample,dt:h)
            reference.massMatrix(); reference.factorize()
            reference.solveInPlace(art:0,&reference.tau,base:0)
            return reference.tau
        }
        // Velocity reversal cancels quadratic inertial terms while retaining
        // the odd drag force, providing an independent force-kick target.
        let plus = acceleration(state.qd), minus = acceleration(state.qd.map { -$0 })
        for d in actual.indices {
            XCTAssertEqual(actual[d],state.qd[d]+0.5*h*(plus[d]-minus[d]),accuracy:1e-5)
        }
    }

    func testChangingRootDragRefreshesCachedMass() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let body = FPGSArticulation(bodies: [FPGSBody(mass: 1, inertia: F3(repeating: 1))],
            joints: [FPGSJoint(type: .free, parent: -1, child: 0, armature: 0)])
        var model = FPGSModel(articulations: [body, body], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var options = FPGSOptions(); options.angularDamping = 0
        options.massMatrixInterval = 100
        for mode: FPGSGPUSolveMode? in [nil, .serial, .colored] {
            var state = FPGSState(model: model); state.qd[5] = 4
            if let mode {
                let gpu = try FPGSMetalSolver(model: model, options: options,
                    capacity: FPGSCapacity(maxRowsPerWorld: 16), solveMode: mode)

                gpu.upload(state)
                try gpu.run(steps: 1, dt: 1/60)
                gpu.options.angularDamping = 3
                for _ in 0..<2 {
                    try gpu.run(steps: 1, dt: 1/60)
                }
                gpu.download(into: &state)
            } else {
                let cpu = FPGSCPUSolver(model: model, options: options)
                try cpu.stepChecked(&state, dt: 1/60)
                cpu.options.angularDamping = 3
                for _ in 0..<2 { try cpu.stepChecked(&state, dt: 1/60) }
            }
            XCTAssertEqual(state.qd[5], 4*exp(-6.0/60), accuracy: 3e-5)
        }
    }

    func testAngularDragDoesNotAccelerateCompositeCOM() throws {
        try checkAngularDragCOM(strong: false)
    }

    func testStrongMixedDragMomentumAccuracy() throws {
        try checkAngularDragCOM(strong: true)
    }

    private func checkAngularDragCOM(strong: Bool) throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let assembly = FPGSArticulation(bodies: [
            FPGSBody(mass: 0.01, inertia: F3(repeating: 0.01)),
            FPGSBody(mass: 100, inertia: F3(repeating: 0.01))], joints: [
                FPGSJoint(type: .free, parent: -1, child: 0, armature: 0),
                FPGSJoint(type: .fixed, parent: 0, child: 1,
                    parentAnchor: Transform(position: F3(10, 0, 0), rotation: Quat(real: 1, imag: .zero)))])
        let dummy = FPGSArticulation(bodies: [FPGSBody(mass: 1, inertia: F3(repeating: 1))],
            joints: [FPGSJoint(type: .free, parent: -1, child: 0, armature: 0)])
        let cases: [(Bool, Float, Float)] = strong
            ? [(false, 600, 3), (true, 3, 600)]
            : [(false, 0, 0), (false, 3, 0), (true, 3, 0)]
        for (authored, drag, linear) in cases {
            var model = FPGSModel(articulations: [assembly, dummy], worlds: 1, gravity: .zero)
            model.groundEnabled = false
            model.authoredAngularDamping = authored ? drag : 0
            model.authoredLinearDamping = linear
            var options = FPGSOptions(); options.angularDamping = authored ? 0 : drag
            options.iterations = 0; options.velocityIterations = 0
            var initial = FPGSState(model: model)
            // Slow rotation separates the drag defect from H02's nonlinear
            // integration error. The zero-drag control must pass these gates.
            initial.qd[1] = -0.4*100*10/100.01; initial.qd[5] = 0.4
            let reader = FPGSCPUSolver(model: model, options: options)
            func measure(_ state: FPGSState) -> (Float, F3) {
                reader.updateBodyMotion(state)
                var energy: Float = 0, momentum = F3.zero
                for b in 0..<2 {
                    let motion = reader.bodyV[b]
                    let v = motion.lin + cross(motion.ang, reader.bodyComWorld[b]-reader.articulationOrigin[0])
                    let w = reader.bodyQ[b].rotation.inverse.act(motion.ang)
                    energy += 0.5*(model.bodyMass[b]*dot(v,v)+dot(w,model.bodyInertia[b]*w))
                    momentum += model.bodyMass[b]*v
                }
                return (energy,momentum)
            }
            let before = measure(initial)
            let modes: [FPGSGPUSolveMode?] = [nil, .serial, .colored]
            for mode in modes {
                var state = initial
                if let mode {
                    let gpu = try FPGSMetalSolver(model: model, options: options,
                        capacity: FPGSCapacity(maxRowsPerWorld: 16), solveMode: mode)

                    gpu.upload(state)
                    try gpu.run(steps: 1, dt: 1/240)
                    gpu.download(into: &state)
                } else { try FPGSCPUSolver(model: model, options: options).stepChecked(&state, dt: 1/240) }
                let after = measure(state)
                print("ANGULAR_DRAG_COM mode=\(String(describing: mode)) authored=\(authored) drag=\(drag) linear=\(linear) energyBefore=\(before.0) after=\(after.0) momentumError=\(length(after.1-before.1))")
                XCTAssertLessThanOrEqual(after.0, before.0*1.001)
                XCTAssertLessThan(length(after.1-before.1), 0.01)
            }
        }
    }

    func testDragPayloadDemoStartsWithStationaryCOM() throws {
        for scale in [1, 4] {
            let scene = try XCTUnwrap(Demos.make("dragpayload", scale: scale))
            let compiled = try FPGSSceneCompiler.compile(from: scene, gravity: .zero)
            let model = compiled.model
            XCTAssertEqual(model.articulationCount, scale)
            XCTAssertEqual(model.dofCount, 7*scale)
            XCTAssertEqual(model.authoredAngularDamping, 3)
            let reader = FPGSCPUSolver(model: model)
            reader.updateBodyMotion(compiled.initialState)
            for art in 0..<scale {
                var momentum = F3.zero
                for b in 2*art..<2*art+2 {
                    let motion = reader.bodyV[b]
                    let v = motion.lin + cross(motion.ang, reader.bodyComWorld[b]-reader.articulationOrigin[art])
                    momentum += model.bodyMass[b]*v
                }
                XCTAssertLessThan(length(momentum), 1e-5)
            }
        }
    }

    func testDragPayloadDemoRetainsCOMWhileSpinDecays() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let compiled = try FPGSSceneCompiler.compile(from: Demos.dragPayload(scale: 2), gravity: .zero)
        let model = compiled.model
        let reader = FPGSCPUSolver(model: model)
        func centers(_ state: FPGSState) -> [F3] {
            reader.updateBodyMotion(state)
            return (0..<2).map { art in
                let a = 2*art, b = a+1
                return (model.bodyMass[a]*reader.bodyComWorld[a]+model.bodyMass[b]*reader.bodyComWorld[b])
                    / (model.bodyMass[a]+model.bodyMass[b])
            }
        }
        let initial = compiled.initialState, start = centers(initial)
        for mode: FPGSGPUSolveMode? in [nil, .serial, .colored] {
            var state = initial, maximumDrift: Float = 0
            let gpu = try mode.map { try FPGSMetalSolver(model: model,
                capacity: FPGSCapacity(maxRowsPerWorld: 16), solveMode: $0) }

            let cpu = gpu == nil ? FPGSCPUSolver(model: model) : nil
            gpu?.upload(state)
            for _ in 0..<480 {
                if let gpu {
                    try gpu.run(steps: 1, dt: 1/240)
                    gpu.download(into: &state)
                } else { try cpu!.stepChecked(&state, dt: 1/240) }
                let now = centers(state)
                for a in start.indices { maximumDrift = max(maximumDrift, length(now[a]-start[a])) }
            }
            print("DRAG_PAYLOAD mode=\(String(describing: mode)) maxCOMDrift=\(maximumDrift)")
            XCTAssertLessThan(maximumDrift, 0.001)
            for b in 0..<model.bodyCount { XCTAssertLessThan(length(reader.bodyV[b].ang), 0.2) }
        }
    }

    func testLinearDragPreservesStaticContactReaction() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let ball = FPGSSystemTests.freeSphere(radius: 0.1, mass: 2,
            friction: 0, restitution: 0, at: F3(0, 0, 0.1))
        let dummy = FPGSArticulation(bodies: [FPGSBody(mass: 1, inertia: F3(repeating: 1))],
            joints: [FPGSJoint(type: .free, parent: -1, child: 0, armature: 0)])
        for drag: Float in [0, 3, 600] {
            var model = FPGSModel(articulations: [ball, dummy], worlds: 1)
            model.authoredLinearDamping = drag
            var options = FPGSOptions(); options.angularDamping = 0
            options.contactRegularization = 0
            for mode: FPGSGPUSolveMode? in [nil, .serial, .colored] {
                let gpu = try mode.map { try FPGSMetalSolver(model: model, options: options,
                    capacity: FPGSCapacity(maxRowsPerWorld: 16), solveMode: $0) }

                let cpu = gpu == nil ? FPGSCPUSolver(model: model, options: options) : nil
                for rate: Float in [60, 120, 240] {
                    var state = FPGSState(model: model)
                    let impulse: Float
                    if let gpu {
                        gpu.upload(state, resetSolverHistory: true)
                        try gpu.run(steps: 1, dt: 1/rate)
                        gpu.download(into: &state)
                        impulse = gpu.debugSnapshot().positionImpulses[0]
                    } else {
                        try cpu!.stepChecked(&state, dt: 1/rate)
                        impulse = cpu!.rows[0].lambda[0]
                    }
                    let context = "\(String(describing: mode)) drag=\(drag) rate=\(rate)"
                    XCTAssertEqual(impulse*rate, 2*9.81, accuracy: 5e-4, context)
                    XCTAssertEqual(state.q[2], 0.1, accuracy: 3e-6, context)
                    XCTAssertEqual(state.qd[2], 0, accuracy: 3e-5, context)
                }
            }
        }
    }

    func testCOMDragOnOffsetRotorIsPassiveAndConverges() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let body = FPGSBody(mass: 1, inertia: F3(repeating: 1))
        let rotor = FPGSArticulation(bodies: [body], joints: [FPGSJoint(type: .revolute,
            parent: -1, child: 0,
            childAnchor: Transform(position: F3(-1, 0, 0), rotation: Quat(real: 1, imag: .zero)),
            axis: F3(0, 0, 1), armature: 0)])
        let dummy = FPGSArticulation(bodies: [body], joints: [FPGSJoint(type: .free,
            parent: -1, child: 0, armature: 0)])
        var model = FPGSModel(articulations: [rotor, dummy], worlds: 1, gravity: .zero)
        model.groundEnabled = false; model.authoredLinearDamping = 3
        var options = FPGSOptions(); options.angularDamping = 0
        options.iterations = 0; options.velocityIterations = 0
        for mode: FPGSGPUSolveMode? in [nil, .serial, .colored] {
            let gpu = try mode.map { try FPGSMetalSolver(model: model, options: options,
                capacity: FPGSCapacity(maxRowsPerWorld: 16), solveMode: $0) }

            for rate in [60, 120, 240] {
                var state = FPGSState(model: model); state.qd[0] = 4
                let cpu = gpu == nil ? FPGSCPUSolver(model: model, options: options) : nil
                gpu?.upload(state, resetSolverHistory: true)
                var previous: Float = 4, peakError: Float = 0
                for step in 1...rate/2 {
                    if let gpu {
                        try gpu.run(steps: 1, dt: 1/Float(rate))
                        gpu.download(into: &state)
                    } else { try cpu!.stepChecked(&state, dt: 1/Float(rate)) }
                    // H=I+m*l^2=2, C=r*m*l^2=3: angular decay is r/2.
                    let expected = Float(4*exp(-1.5*Double(step)/Double(rate)))
                    peakError = max(peakError, abs(state.qd[0]-expected))
                    XCTAssertGreaterThanOrEqual(state.qd[0], 0)
                    XCTAssertLessThanOrEqual(state.qd[0], previous)
                    previous = state.qd[0]
                }
                print("DAMPED_ROTOR mode=\(String(describing: mode)) rate=\(rate) peakVelocityError=\(peakError)")
                XCTAssertLessThan(peakError, 2e-4)
            }
        }
    }

    func testLinearDragRetainsConstantForceResponse() throws {
        try checkBodyDragForceResponse(angular: false)
    }

    func testAngularDragRetainsConstantTorqueResponse() throws {
        try checkBodyDragForceResponse(angular: true)
    }

    private func checkBodyDragForceResponse(angular: Bool) throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")

        let speeds: [Float] = [-4, 0, 4]
        let bodies = [Float(0.1), 1, 10].map { mass in
            FPGSArticulation(bodies: [FPGSBody(mass: mass, inertia: F3(repeating: mass))],
                joints: [FPGSJoint(type: .free, parent: -1, child: 0, armature: 0)])
        }
        for drag: Float in [0, 3, 600] {
          for acceleration: Float in [0, -9.81] {
            var model = FPGSModel(articulations: bodies, worlds: speeds.count,
                gravity: angular ? .zero : F3(0, 0, acceleration))
            model.groundEnabled = false
            model.authoredLinearDamping = angular ? 0 : drag
            model.authoredAngularDamping = angular ? drag : 0
            var options = FPGSOptions(); options.angularDamping = 0
            options.iterations = 0; options.velocityIterations = 0
            var initial = FPGSState(model: model)
            for w in speeds.indices {
                for a in bodies.indices {
                    initial.qd[w*18+a*6+(angular ? 5 : 2)] = speeds[w]
                    if angular { initial.appliedTau[w*18+a*6+5] = model.bodyInertia[w*3+a].z * acceleration }
                }
            }
            for mode: FPGSGPUSolveMode? in [nil, .serial, .colored] {
                let gpu = try mode.map { try FPGSMetalSolver(model: model, options: options,
                    capacity: FPGSCapacity(maxRowsPerWorld: 16), solveMode: $0) }

                let cpu = gpu == nil ? FPGSCPUSolver(model: model, options: options) : nil
                for rate: Float in [60, 120, 240] {
                    let h = 1/rate
                    var state = initial
                    if let gpu {
                        gpu.upload(initial, resetSolverHistory: true)
                        try gpu.run(steps: 1, dt: h)
                        gpu.download(into: &state)
                    } else { try cpu!.stepChecked(&state, dt: h) }
                    for w in speeds.indices {
                        let decay = exp(-Double(drag)*Double(h))
                        let response = drag == 0 ? Double(h) : -expm1(-Double(drag)*Double(h))/Double(drag)
                        let expected = Float(Double(speeds[w])*decay+Double(acceleration)*response)
                        for a in bodies.indices {
                            let context = "\(String(describing: mode)) drag=\(drag) rate=\(rate) g=\(acceleration) v=\(speeds[w]) body=\(a)"
                            // Existing relative mass-factor loading is 1e-5.
                            XCTAssertEqual(state.qd[w*18+a*6+(angular ? 5 : 2)], expected, accuracy: 5e-5, context)
                        }
                    }
                }
            }
          }
        }
    }
}

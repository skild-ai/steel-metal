import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

/// Rotor inertia belongs to relative angular motion, including joints cut
/// by the articulation forest. These references use the physical 2x2 mass
/// matrix directly, independently of the closure Schur implementation.
final class FPGSClosureArmatureTests: XCTestCase {
    private func model(armature: Float, worldPin: Bool = false) -> FPGSModel {
        func rotor(_ inertia: Float) -> FPGSArticulation {
            FPGSArticulation(bodies: [FPGSBody(mass: 1,
                inertia: F3(repeating: inertia), shape: .none)],
                joints: [FPGSJoint(type: .free, parent: -1, child: 0,
                    parentAnchor: Transform(position: F3(0, 0, 2), rotation: Quat(real: 1, imag: .zero)))])
        }
        var model = FPGSModel(articulations: [rotor(2), rotor(3)],
            worlds: 3, gravity: .zero,
            closures: [FPGSLoopClosure(bodyA: worldPin ? -1 : 0,
                bodyB: 1, rA: worldPin ? F3(0, 0, 2) : .zero,
                rB: .zero, lockRotation: false, armature: armature)])
        model.groundEnabled = false
        return model
    }

    private func options() -> FPGSOptions {
        var o = FPGSOptions()
        o.iterations = 1; o.velocityIterations = 1
        o.angularDamping = 0
        o.closureCompliance = 0; o.closureComplianceSoft = 0
        return o
    }

    func testRotorFractureUsesPhysicalTorqueAndResets() throws {
        for threshold: Float in [5, 10] {
            var m = model(armature: 4, worldPin: true)
            m.closureFracture = Array(repeating: threshold, count: 3)
            for mode: FPGSGPUSolveMode? in [nil, .serial, .colored] {
                if mode != nil && MTLCreateSystemDefaultDevice() == nil { continue }
                let h: Float = 1/240
                var state = FPGSState(model: m)
                for w in 0..<3 { state.appliedTau[w*12+11] = 10 }
                // Rotor reaction is a/(I+a)*torque = 40/7 Nm.
                let broken = threshold < 40.0/7
                let expected = h*10/7 + (broken ? h*10/3 : h*10/7)
                if let mode {
                    let gpu = try FPGSMetalSolver(model: m, options: options(), solveMode: mode)

                    gpu.upload(state); try gpu.run(steps: 2, dt: h)
                    gpu.download(into: &state)
                    XCTAssertEqual(gpu.brokenClosureCount, broken ? 3 : 0)
                    gpu.resetHistory()
                    XCTAssertEqual(gpu.brokenClosureCount, 0)
                } else {
                    let cpu = FPGSCPUSolver(model: m, options: options())
                    for _ in 0..<2 { cpu.step(&state, dt: h) }
                    XCTAssertEqual(cpu.brokenClosureCount, broken ? 3 : 0)
                    cpu.resetHistory()
                    XCTAssertEqual(cpu.brokenClosureCount, 0)
                }
                for w in 0..<3 { XCTAssertEqual(state.qd[w*12+11], expected, accuracy: 2e-6) }
            }
        }
    }

    func testWorldRotorIncludesArticulatedKinematicBias() throws {
        // A rotor from the world to an isotropic body is precisely an added
        // isotropic inertia on that body. With an intervening moving ball
        // joint, Jdot*v is nonzero; omitting it gives the wrong acceleration.
        let a: Float = 4
        func linked(_ rotor: Bool) -> FPGSModel {
            let articulation = FPGSArticulation(bodies: [
                FPGSBody(mass: 1, inertia: F3(repeating: 2)),
                FPGSBody(mass: 1, inertia: F3(repeating: rotor ? 3 : 3+a))],
                joints: [FPGSJoint(type: .ball, parent: -1, child: 0),
                         FPGSJoint(type: .ball, parent: 0, child: 1)])
            var m = FPGSModel(articulations: [articulation], worlds: 2, gravity: .zero,
                closures: rotor ? [FPGSLoopClosure(bodyA: -1, bodyB: 1,
                    rA: .zero, rB: .zero, lockRotation: false, armature: a)] : [])
            m.groundEnabled = false
            return m
        }
        let m = linked(true), referenceModel = linked(false)
        for mode: FPGSGPUSolveMode? in [nil, .serial, .colored] {
            if mode != nil && MTLCreateSystemDefaultDevice() == nil { continue }
            for rate: Float in [60, 240] {
                let h = 1/rate
                var initial = FPGSState(model: m)
                for w in 0..<2 {
                    for k in 0..<6 {
                        initial.qd[w*6+k] = [Float(1), 2, -0.5, -0.3, 0.7, 1.2][k]
                        initial.appliedTau[w*6+k] = [Float(0.7), -0.2, 0.3, -0.4, 0.8, 0.1][k]
                    }
                }
                var reference = initial
                let cpuReference = FPGSCPUSolver(model: referenceModel, options: options())
                cpuReference.step(&reference, dt: h)
                var actual = initial
                if let mode {
                    let gpu = try FPGSMetalSolver(model: m, options: options(), solveMode: mode)

                    gpu.upload(initial); try gpu.run(steps: 1, dt: h)
                    gpu.download(into: &actual)
                } else {
                    FPGSCPUSolver(model: m, options: options()).step(&actual, dt: h)
                }
                for k in actual.qd.indices {
                    XCTAssertEqual(actual.qd[k], reference.qd[k], accuracy: 2e-5,
                                   "\(String(describing: mode)) at \(rate) Hz, DOF \(k)")
                }
            }
        }
    }

    func testFreeRotorPrecessionRefinesAndPreservesMomentum() throws {
        let a: Float = 0.5
        let m = model(armature: a)
        let u = F3(1, 2, -0.5), v = F3(-0.3, 0.7, 1.2)
        let momentum = 2*u + 3*v
        let exactRelative = Quat(angle: a*simd_length(momentum)/(6+5*a),
                                 axis: simd_normalize(momentum)).act(v-u)
        for mode: FPGSGPUSolveMode? in [nil, .serial, .colored] {
            if mode != nil && MTLCreateSystemDefaultDevice() == nil { continue }
            var errors: [Float] = []
            for rate in [60, 240] {
                var state = FPGSState(model: m)
                for w in 0..<3 { for k in 0..<3 {
                    state.qd[w*12+3+k] = u[k]; state.qd[w*12+9+k] = v[k]
                } }
                let cpu = FPGSCPUSolver(model: m, options: options())
                let audit = FPGSIntegrationAuditTests()
                let initialEnergy = audit.measure(cpu, state).energy
                if let mode {
                    let gpu = try FPGSMetalSolver(model: m, options: options(), solveMode: mode)

                    gpu.upload(state); try gpu.run(steps: rate, dt: 1/Float(rate))
                    gpu.download(into: &state)
                } else {
                    for _ in 0..<rate { cpu.step(&state, dt: 1/Float(rate)) }
                }
                let finalEnergy = audit.measure(cpu, state).energy
                XCTAssertLessThan(abs(finalEnergy/initialEnergy-1), 0.002)
                let actualU = F3(state.qd[3], state.qd[4], state.qd[5])
                let actualV = F3(state.qd[9], state.qd[10], state.qd[11])
                XCTAssertLessThan(simd_length(2*actualU+3*actualV-momentum), 1e-4)
                errors.append(simd_length(actualV-actualU-exactRelative))
            }
            XCTAssertLessThan(errors[0], 0.004)
            XCTAssertLessThan(errors[1], errors[0]/3.5)
        }
    }

    func testRotorTorqueAndGyroscopicResponse() throws {
        try torqueResponse(mode: nil)
    }

    func testMetalRotorTorqueAndGyroscopicResponse() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        for mode in FPGSGPUSolveMode.allCases { try torqueResponse(mode: mode) }
    }

    private func torqueResponse(mode: FPGSGPUSolveMode?) throws {
        for pinned in [false, true] {
            for a: Float in [0.0001, 0.5, 20] {
                let m = model(armature: a, worldPin: pinned)
                for rate: Float in [60, 240] {
                    let h = 1 / rate
                    var initial = FPGSState(model: m)
                    for w in 0..<3 {
                        // Collinear motion checks acceleration; non-collinear
                        // motion needs the rotor's equal/opposite gyro torque.
                        let u = w == 0 ? F3.zero : F3(1, 2, -0.5)
                        let v = w == 0 ? F3.zero : F3(-0.3, 0.7, 1.2)
                        for k in 0..<3 {
                            initial.qd[w*12+3+k] = u[k]
                            initial.qd[w*12+9+k] = v[k]
                            initial.appliedTau[w*12+3+k] = F3(0.7, -0.2, 0.3)[k]
                            initial.appliedTau[w*12+9+k] = F3(-0.4, 0.8, 0.1)[k]
                        }
                    }
                    let o = options()
                    var actual = initial
                    if let mode {
                        let gpu = try FPGSMetalSolver(model: m, options: o, solveMode: mode)

                        gpu.upload(initial)
                        try gpu.run(steps: 1, dt: h)
                        gpu.download(into: &actual)
                    } else {
                        let cpu = FPGSCPUSolver(model: m, options: o)
                        cpu.step(&actual, dt: h)
                    }
                    check(actual, initial: initial, armature: a, pinned: pinned, h: h)
                }
            }
        }
    }

    private func check(_ state: FPGSState, initial: FPGSState,
                       armature a: Float, pinned: Bool, h: Float,
                       file: StaticString = #filePath, line: UInt = #line) {
        for w in 0..<3 {
            func vector(_ x: [Float], _ offset: Int) -> F3 {
                F3(x[w*12+offset], x[w*12+offset+1], x[w*12+offset+2])
            }
            let u = vector(initial.qd, 3), v = vector(initial.qd, 9)
            let cross = pinned ? F3.zero : simd_cross(u, v)
            let torqueA = vector(initial.appliedTau, 3) - a * cross
            let torqueB = vector(initial.appliedTau, 9) + a * cross
            let det = 6 + 5*a
            let du = pinned ? torqueA / 2
                : ((3+a)*torqueA + a*torqueB) / det
            let dv = pinned ? torqueB / (3+a)
                : (a*torqueA + (2+a)*torqueB) / det
            XCTAssertLessThan(simd_length(vector(state.qd, 3) - u - h*du),
                              3e-6, file: file, line: line)
            XCTAssertLessThan(simd_length(vector(state.qd, 9) - v - h*dv),
                              3e-6, file: file, line: line)
            if !pinned {
                let impulse = h*(vector(initial.appliedTau, 3) + vector(initial.appliedTau, 9))
                let change = 2*(vector(state.qd, 3)-u) + 3*(vector(state.qd, 9)-v)
                XCTAssertLessThan(simd_length(change-impulse), 8e-6,
                                  file: file, line: line)
            }
        }
    }
}

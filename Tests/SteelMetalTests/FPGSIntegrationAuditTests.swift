import XCTest
import simd
import SteelCore
@testable import SteelMetal

/// Contact-free diagnostics. Failed rates are recorded, never made to pass
/// through damping, impulse regularization or velocity clipping.
final class FPGSIntegrationAuditTests: XCTestCase {
    struct Sample {
        var kinetic: Double = 0
        var potential: Double = 0
        var momentum = SIMD3<Double>.zero
        var angularMomentum = SIMD3<Double>.zero
        var bodyKinetic: [Double] = []
        var positions: [[Double]] = []
        var rotations: [[Double]] = []
        var energy: Double { kinetic + potential }
    }

    func measure(_ cpu: FPGSCPUSolver, _ state: FPGSState) -> Sample {
        cpu.qdWork = state.qd
        cpu.forwardKinematics(state)
        cpu.inverseDynamics(state)
        let model = cpu.model
        func d(_ v: F3) -> SIMD3<Double> { SIMD3(Double(v.x), Double(v.y), Double(v.z)) }
        var result = Sample()
        for b in 0..<model.bodyCount {
            let art = Int(model.jointArticulation[b])
            let center = d(cpu.bodyComWorld[b])
            let w = d(cpu.bodyV[b].ang)
            let v = d(cpu.bodyV[b].lin) + simd_cross(w, center-d(cpu.articulationOrigin[art]))
            let mass = Double(model.bodyMass[b])
            let rotation = cpu.bodyQ[b].rotation
            let localW = d(rotation.inverse.act(cpu.bodyV[b].ang))
            let localAngularMomentum = d(model.bodyInertia[b]) * localW
            let kinetic = 0.5 * (mass * simd_dot(v, v) + simd_dot(localW, localAngularMomentum))
            result.bodyKinetic.append(kinetic)
            result.kinetic += kinetic
            result.potential -= mass * simd_dot(d(model.gravity), center)
            result.momentum += mass * v
            let spinMomentum = d(rotation.act(F3(Float(localAngularMomentum.x),
                Float(localAngularMomentum.y), Float(localAngularMomentum.z))))
            result.angularMomentum += spinMomentum + simd_cross(center, mass * v)
            result.positions.append([center.x, center.y, center.z])
            result.rotations.append([Double(rotation.imag.x), Double(rotation.imag.y),
                                     Double(rotation.imag.z), Double(rotation.real)])
        }
        // Authored rotor inertia belongs to energy; world momentum above is
        // rigid-body momentum only (anchored mechanisms exchange reactions).
        for i in state.qd.indices {
            result.kinetic += 0.5 * Double(model.armature[i]) * pow(Double(state.qd[i]), 2)
        }
        for c in model.closureArmature.indices where !cpu.closureBroken[c] {
            let a = Int(model.closureBodyA[c]), b = Int(model.closureBodyB[c])
            let relative = d(cpu.bodyV[b].ang - (a >= 0 ? cpu.bodyV[a].ang : .zero))
            result.kinetic += 0.5 * Double(model.closureArmature[c]) * simd_dot(relative, relative)
        }
        return result
    }

    func testEnergyMeasurementMatchesFreeBodyAnalytic() {
        let art = FPGSArticulation(bodies: [FPGSBody(mass: 2, inertia: F3(repeating: 0.2))],
            joints: [FPGSJoint(type: .free, parent: -1, child: 0)])
        let model = FPGSModel(articulations: [art], worlds: 1, gravity: .zero)
        var state = FPGSState(model: model)
        state.qd = [3, 0, 0, 0, 0, 2]
        let sample = measure(FPGSCPUSolver(model: model), state)
        XCTAssertEqual(sample.energy, 9.4, accuracy: 1e-7)
        XCTAssertEqual(sample.momentum.x, 6, accuracy: 1e-7)
        XCTAssertEqual(sample.angularMomentum.z, 0.4, accuracy: 1e-7)
    }

}

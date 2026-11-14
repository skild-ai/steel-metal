import XCTest
import Metal
import SteelCore
@testable import SteelMetal

final class SteelCooperativeDynamicsTests: XCTestCase {
    func testWideFactorsPredictorsAndModeSwitching() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "no Metal device")
        for ball in [false, true] {
            let count = ball ? 21 : 31
            let base = SteelChainTests.chain(links: count)
            var joints = base.joints
            if ball {
                joints = []
                for i in 0..<count {
                    let anchor = Transform(position: F3(0, 0, i == 0 ? 2 : -0.15),
                                           rotation: Quat(real: 1, imag: .zero))
                    joints.append(SteelJoint(type: .ball, parent: Int32(i - 1),
                        child: Int32(i), parentAnchor: anchor, armature: 0.01))
                }
            }
            var model = SteelModel(articulations: [SteelArticulation(
                bodies: base.bodies, joints: joints)], worlds: 2)
            model.groundEnabled = false
            var options = SteelOptions()
            options.massMatrixInterval = 3
            let serial = try SteelMetalSolver(model: model, options: options)
            let colored = try SteelMetalSolver(model: model, options: options, solveMode: .colored)
            if !ball { XCTAssertNotNil(colored.cooperativeDynamics) }
            if let pipeline = colored.cooperativeDynamics {
                XCTAssertLessThanOrEqual(pipeline.staticThreadgroupMemoryLength,
                                         colored.device.maxThreadgroupMemoryLength)
            }
            var initial = SteelState(model: model)
            for d in initial.qd.indices { initial.qd[d] = Float(d % 7 - 3) * 0.01 }
            serial.upload(initial); colored.upload(initial)
            func compare(_ a: MTLBuffer, _ b: MTLBuffer, _ count: Int, _ label: String) {
                let x = a.contents().assumingMemoryBound(to: Float.self)
                let y = b.contents().assumingMemoryBound(to: Float.self)
                var error: Double = 0, scale: Double = 0
                for i in 0..<count {
                    XCTAssertTrue(x[i].isFinite && y[i].isFinite, label)
                    error += pow(Double(x[i] - y[i]), 2)
                    scale += pow(Double(x[i]), 2)
                }
                XCTAssertLessThan(sqrt(error / max(scale, 1e-20)), 2e-4, label)
            }
            // Refresh, reuse and switching must all publish the same complete
            // factor representation consumed by response and predictor solves.
            for step in 0..<6 {
                if step == 3 { colored.solveMode = .serial }
                if step == 4 { colored.solveMode = .colored }
                try serial.run(steps: 1, dt: 1 / 1000)
                try colored.run(steps: 1, dt: 1 / 1000)
                compare(serial.bL, colored.bL, serial.bL.length / 4, "factor step \(step)")
                compare(serial.bVHat, colored.bVHat, model.dofCount, "predictor step \(step)")
            }
        }
    }
}

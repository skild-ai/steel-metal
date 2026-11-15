import XCTest
import Metal
import simd
import SteelCore
@testable import SteelMetal

/// Uniform translation of a free robot cannot change its internal inertial
/// forces. Mixed joints and offset frames expose cancellation that an isolated
/// free rotor does not exercise.
final class SteelCOMBiasTests: XCTestCase {
    func fixture() -> (SteelModel, SteelState, SteelOptions) {
        let identity = Quat(real: 1, imag: .zero)
        let bodies: [SteelBody] = (0..<5).map { (i: Int) -> SteelBody in
            let scale = Float(i + 1)
            return SteelBody(
                mass: scale * 0.7, inertia: F3(0.03, 0.05, 0.07) * scale, com: F3(0.07, -0.03, 0.05) * scale)
        }
        let joints = [
            SteelJoint(
                type: .free, parent: -1, child: 0,
                parentAnchor: Transform(position: F3(1, 2, 3), rotation: Quat(angle: 0.4, axis: F3(0, 0, 1)))),
            SteelJoint(
                type: .ball, parent: 0, child: 1,
                parentAnchor: Transform(position: F3(0.3, 0.2, 0.1), rotation: Quat(angle: 0.3, axis: F3(1, 0, 0))),
                childAnchor: Transform(position: F3(0.05, 0, -0.1), rotation: identity)),
            SteelJoint(
                type: .prismatic, parent: 1, child: 2,
                parentAnchor: Transform(position: F3(0.15, -0.1, 0.2), rotation: identity),
                childAnchor: Transform(position: F3(-0.1, 0.05, 0.01), rotation: Quat(angle: 0.2, axis: F3(0, 0, 1))),
                axis: simd_normalize(F3(0.4, 0.7, 0.2))),
            SteelJoint(
                type: .revolute, parent: 2, child: 3,
                parentAnchor: Transform(position: F3(0, 0.2, 0.1), rotation: Quat(angle: 0.2, axis: F3(1, 0, 0))),
                childAnchor: Transform(position: F3(0.03, 0.02, 0.04), rotation: identity), axis: F3(0, 1, 0)),
            SteelJoint(
                type: .fixed, parent: 1, child: 4,
                parentAnchor: Transform(position: F3(-0.2, 0, 0.15), rotation: identity)),
        ]
        var model = SteelModel(
            articulations: [SteelArticulation(bodies: bodies, joints: joints)], worlds: 1, gravity: .zero)
        model.groundEnabled = false
        var state = SteelState(model: model)
        state.qd = [0.2, -0.3, 0.1, 7, -3, 5, 0.8, -0.5, 0.2, 1.2, -0.7]
        state.q[Int(model.jointQStart[2])] = 0.21
        state.q[Int(model.jointQStart[3])] = 0.35
        var options = SteelOptions()
        options.angularDamping = 0
        options.iterations = 0
        options.velocityIterations = 0
        return (model, state, options)
    }
    func cpuAcceleration(_ model: SteelModel, _ options: SteelOptions, _ state: SteelState) -> [Float] {
        let cpu = SteelCPUSolver(model: model, options: options)
        cpu.qdWork = state.qd
        cpu.forwardKinematics(state)
        cpu.inverseDynamics(state)
        cpu.computeTau(state, dt: 0)
        cpu.massMatrix()
        cpu.factorize()
        cpu.solveInPlace(art: 0, &cpu.tau, base: 0)
        return cpu.tau
    }
    func testCOMBiasMatchesDifferentiatedMixedJointKinematics() {
        let (model, initial, options) = fixture()
        let cpu = SteelCPUSolver(model: model, options: options)
        cpu.updateBodyMotion(initial)
        let expected = cpu.bodyA
        let h: Float = 0.0002
        func velocities(_ sign: Float) -> [SpatialVector] {
            var state = initial
            cpu.integrate(
                &state, positionVelocity: initial.qd.map { $0 * sign },
                finalVelocity: initial.qd, dt: h)
            cpu.updateBodyMotion(state)
            return (0..<model.bodyCount).map { body in
                let v = cpu.bodyV[body]
                let offset = cpu.bodyComWorld[body] - cpu.articulationOrigin[0]
                return SpatialVector(lin: v.lin + simd_cross(v.ang, offset), ang: v.ang)
            }
        }
        let plus = velocities(1), minus = velocities(-1)
        for body in 0..<model.bodyCount {
            let linear = (plus[body].lin - minus[body].lin) / (2 * h)
            let angular = (plus[body].ang - minus[body].ang) / (2 * h)
            XCTAssertLessThan(
                length(linear - expected[body].lin) / max(1, length(expected[body].lin)), 0.002,
                "body \(body) COM acceleration")
            XCTAssertLessThan(
                length(angular - expected[body].ang) / max(1, length(expected[body].ang)), 0.002,
                "body \(body) angular acceleration")
        }
    }
    func testMixedRobotInertiaIsIndependentOfTranslationVelocity() throws {
        let (model, initial, options) = fixture()
        let reference = cpuAcceleration(model, options, initial)
        let boosts = [F3.zero, F3(1, 2, -3), F3(100, -300, 500), F3(10000, -20000, 30000)]
        for boost in boosts {
            var state = initial
            for k in 0..<3 { state.qd[k] += boost[k] }
            XCTAssertEqual(
                cpuAcceleration(model, options, state), reference,
                "uniform boost \(boost) changes inertial acceleration")
        }
        let gpu = try SteelMetalSolver(model: model, options: options, capacity: SteelCapacity(maxRowsPerWorld: 8))
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent()
        let shader =
            ProcessInfo.processInfo.environment["STEEL_COM_BIAS_SHADER"].map { URL(fileURLWithPath: $0) }
            ?? root.appendingPathComponent("Sources/SteelMetal/Shaders/steel.metal")
        let original = try String(contentsOf: shader)
        // Probe acceleration directly. Subtracting the boosted velocity from
        // an Euler predictor would itself introduce the cancellation we test.
        let predictor = "vHat[g] = qdWork[g] + x[d] * dt;"
        XCTAssertTrue(original.contains(predictor))
        let source = original.replacingOccurrences(of: predictor, with: "vHat[g] = x[d];")
        let compile = MTLCompileOptions()
        compile.preprocessorMacros = ["STEEL_BLOCK_DOFS": NSNumber(value: 32), "STEEL_MAX_ROWS": NSNumber(value: 8)]
        if #available(macOS 15.0, *) { compile.mathMode = .fast } else { compile.fastMathEnabled = true }
        let library = try gpu.device.makeLibrary(source: source, options: compile)
        let pipeline = try gpu.device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "steel_dynamics")))
        var records: [[String: Any]] = []
        var metalReference: [Float]?
        for boost in boosts {
            var state = initial
            for k in 0..<3 { state.qd[k] += boost[k] }
            gpu.upload(state)
            let command = try XCTUnwrap(gpu.queue.makeCommandBuffer()),
                encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
            var params = gpu.params(dt: 1 / 240, velocityPass: false)
            params.refreshMass = 1
            encoder.setComputePipelineState(pipeline)
            encoder.setBytes(&params, length: MemoryLayout<SteelMetalSolver.Params>.stride, index: 0)
            for (i, name) in [
                "topo", "dofParams", "jointXp", "jointXc", "jointAxis", "bodyMass", "bodyInertia", "bodyCom",
            ].enumerated() { encoder.setBuffer(gpu.bModel[name], offset: 0, index: i + 1) }
            for (i, buffer) in [
                gpu.bControls, gpu.bQ, gpu.bQd, gpu.bBodyQ, gpu.bBodyComWorld, gpu.bArtOrigin, gpu.bJointS, gpu.bBodyIs,
                gpu.bQdWork, gpu.bVHat, gpu.bL,
            ].enumerated() { encoder.setBuffer(buffer, offset: 0, index: i + 9) }
            encoder.setBuffer(gpu.bModel["bodyRadius"], offset: 0, index: 21)
            encoder.setBuffer(gpu.bBodySpeed, offset: 0, index: 22)
            encoder.dispatchThreads(
                MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed, "\(String(describing:command.error))")
            let actual = Array(
                UnsafeBufferPointer(
                    start: gpu.bVHat.contents().assumingMemoryBound(to: Float.self), count: model.dofCount))
            let drift = metalReference.map { zip(actual, $0).map { abs($0 - $1) }.max()! } ?? 0
            records.append([
                "boost": [boost.x, boost.y, boost.z], "cpuAcceleration": reference, "metalAcceleration": actual,
                "metalBoostDrift": drift,
            ])
            if let path = ProcessInfo.processInfo.environment["STEEL_COM_BIAS_OUTPUT"] {
                try JSONSerialization.data(withJSONObject: records, options: [.prettyPrinted, .sortedKeys]).write(
                    to: URL(fileURLWithPath: path))
            }
            print("COM_BIAS boost=\(boost) peakAccelerationDrift=\(drift)")
            if let metalReference {
                XCTAssertEqual(actual, metalReference, "uniform boost \(boost) changes Metal inertial acceleration")
            } else {
                metalReference = actual
            }
            let numerator = zip(actual, reference).reduce(0.0) { $0 + pow(Double($1.0 - $1.1), 2) }
            let denominator = reference.reduce(1.0) { $0 + Double($1 * $1) }
            XCTAssertLessThan(sqrt(numerator / denominator), 0.0002)
        }
    }
}

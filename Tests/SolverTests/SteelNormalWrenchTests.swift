// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest
import simd

@testable import Solver

final class SteelNormalWrenchTests: XCTestCase {
    struct Case {
        var W: simd_float3x3
        var b: SIMD3<Float>
        var polygon: [SIMD2<Float>]
    }
    func testCoupledSupportSatisfiesEveryWitnessAndDissipatesEnergy() throws {
        let square: [SIMD2<Float>] = [[-1, -1], [1, -1], [1, 1], [-1, 1]]
        var cases = [
            Case(
                W: simd_float3x3(diagonal: SIMD3(1, 100, 100)), b: SIMD3(0, -10, 0),
                polygon: square.map { $0 * 0.1 })
        ]
        cases.append(
            Case(
                W: matrix_identity_float3x3, b: SIMD3(-1, -2, -3),
                polygon: Array(repeating: .zero, count: 4)))
        cases.append(
            Case(W: matrix_identity_float3x3, b: SIMD3(-1, -2, -3), polygon: [SIMD2(0.03, -0.02)]))
        let polygons = [
            square, [SIMD2<Float>(-1, -0.5), SIMD2(1, -0.5), SIMD2(0, 1)],
            [SIMD2<Float>(-1, -1), SIMD2(2, -1), SIMD2(1.2, 1.3), SIMD2(-0.8, 1)],
            (0..<7).map {
                SIMD2<Float>(cos(Float($0) * 2 * Float.pi / 7), sin(Float($0) * 2 * Float.pi / 7))
            },
        ]
        // Fixed deterministic inputs cover interior, edge, vertex, separation,
        // coupled inertia and support widths down to a thin ledge.
        for polygon in polygons {
            for aspect: Float in [1, 0.1, 0.001, 0] {
                for index in 0..<32 {
                    let k = Float(index + 1)
                    let A = simd_float3x3(
                        columns: (
                            SIMD3(1, 0.2 * sin(k), 0.1 * cos(k)), SIMD3(0, 2 + abs(sin(k)), 0.3), SIMD3(0, 0, 4)
                        ))
                    let W = A.transpose * A
                    let b = SIMD3<Float>(sin(k) * 3, cos(k * 0.7) * 6, sin(k * 1.3) * 7)
                    cases.append(Case(W: W, b: b, polygon: polygon.map { SIMD2($0.x * aspect, $0.y) * 0.1 }))
                }
            }
        }
        let unitMassCases = cases
        for mass: Float in [1e-4, 1e4] {
            cases += unitMassCases.map { Case(W: $0.W * (1 / mass), b: $0.b, polygon: $0.polygon) }
        }
        for answers in [
            cases.map { c in
                c.polygon.withUnsafeBufferPointer { steelNormalWrench(c.W, c.b, vertices: $0) }
            },
            try solveMetal(cases),
        ] {
            XCTAssertEqual(answers[0].x, 0.5, accuracy: 1e-6)
            XCTAssertEqual(answers[0].y, 0.05, accuracy: 1e-6)
            XCTAssertEqual(answers[0].z, 0, accuracy: 1e-6)
            // Scalar normal then fixed-normal tipping leaves zero impulse here,
            // although one witness is closing at 1 m/s.
            XCTAssertEqual(max(-cases[0].b.x / cases[0].W[0][0], 0), 0)
            for (index, pair) in zip(cases, answers).enumerated() {
                let (input, lambda) = pair
                let W = simd_double3x3(
                    columns: (SIMD3<Double>(input.W[0]), SIMD3<Double>(input.W[1]), SIMD3<Double>(input.W[2]))
                )
                let x = SIMD3<Double>(lambda)
                let b = SIMD3<Double>(input.b)
                let velocity = W * x + b
                XCTAssertTrue(lambda.x >= 0 && lambda.x.isFinite, "case \(index)")
                let scale = max(1, simd_length(b), simd_length(W * x))
                // Dual feasibility is exactly non-closing velocity at ALL
                // support vertices, including vertices carrying no pressure.
                for point in input.polygon {
                    let witness = SIMD3<Double>(1, Double(point.y), -Double(point.x))
                    XCTAssertGreaterThanOrEqual(simd_dot(witness, velocity), -2e-5 * scale, "case \(index)")
                }
                // Feasible support and complementary normal work form a KKT
                // certificate independent of the solver's face enumeration.
                if x.x > 0 {
                    let cop = SIMD2<Double>(-x.z, x.y) / x.x
                    for axis in 0..<2 {
                        XCTAssertGreaterThanOrEqual(
                            cop[axis], Double(input.polygon.map { $0[axis] }.min()!) - 1e-6, "case \(index)")
                        XCTAssertLessThanOrEqual(
                            cop[axis], Double(input.polygon.map { $0[axis] }.max()!) + 1e-6, "case \(index)")
                    }
                    for i in input.polygon.indices {
                        let a = SIMD2<Double>(input.polygon[i])
                        let next = SIMD2<Double>(input.polygon[(i + 1) % input.polygon.count])
                        let edge = next - a
                        let d = cop - a
                        XCTAssertGreaterThanOrEqual(edge.x * d.y - edge.y * d.x, -1e-7, "case \(index)")
                    }
                } else {
                    XCTAssertEqual(lambda, .zero)
                }
                XCTAssertLessThan(
                    abs(simd_dot(x, velocity)), 2e-5 * max(1, simd_length(x)) * scale, "case \(index)")
                let energy = simd_dot(x, b + 0.5 * (W * x))
                XCTAssertLessThanOrEqual(energy, 1e-7 * scale, "case \(index)")
            }
        }

    }
    private func solveMetal(_ cases: [Case]) throws -> [SIMD3<Float>] {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let source =
            try SteelShaderResources.serialSource()
                + """
                kernel void normal_wrench_certificate_probe(const device float4* matrices [[buffer(0)]],
                    const device float4* linear [[buffer(1)]],const device float2* vertices [[buffer(2)]],
                    const device uint* counts [[buffer(3)]],device float4* output [[buffer(4)]],uint i [[thread_position_in_grid]]) {
                    float2 polygon[8];int count=int(counts[i]);
                    for(int k=0;k<count;++k)polygon[k]=vertices[8*i+k];
                    float3x3 W(matrices[3*i].xyz,matrices[3*i+1].xyz,matrices[3*i+2].xyz);
                    output[i]=float4(steel_normal_wrench(W,linear[i].xyz,polygon,count),0);
                }
                """
        let options = MTLCompileOptions()
        if #available(macOS 15.0, *) {
            options.mathMode = .fast
        } else {
            options.fastMathEnabled = true
        }
        let library = try device.makeLibrary(source: source, options: options)
        let pipeline = try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "normal_wrench_certificate_probe")))
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            try XCTUnwrap(
                values.withUnsafeBytes {
                    device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
                })
        }
        let matrices = try buffer(cases.flatMap { c in (0..<3).map { SIMD4(c.W[$0], 0) } })
        let linear = try buffer(cases.map { SIMD4($0.b, 0) })
        let vertices = try buffer(
            cases.flatMap { $0.polygon + Array(repeating: .zero, count: 8 - $0.polygon.count) })
        let counts = try buffer(cases.map { UInt32($0.polygon.count) })
        let output = try buffer(Array(repeating: SIMD4<Float>.zero, count: cases.count))
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(pipeline)
        for (i, b) in [matrices, linear, vertices, counts, output].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i)
        }
        encoder.dispatchThreads(
            MTLSize(width: cases.count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed, "\(String(describing:command.error))")
        let result = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        return cases.indices.map { SIMD3(result[$0].x, result[$0].y, result[$0].z) }
    }
    func testNormalCompletionKeepsFrictionInsideItsLoadBound() throws {
        for sample in 1...64 {
            let t = Float(sample)
            var model = SteelModel(
                articulations: [
                    SteelSystemTests.freeBox(
                        half: F3(repeating: 0.1), mass: 1, friction: 0.5, at: F3(0, 0, 0.1)),
                    SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, friction: 0, at: F3(4, 0, 3)),
                ], worlds: 1, gravity: .zero)
            model.bodyCom[0] = F3(0.03, -0.02, 0.01)
            model.bodyInertia[0] = F3(0.0004, 0.1, 0.02)
            var options = SteelOptions()
            // steel-metal's patch wrench, friction law (not Newton's defaults)
            options.patchWrenchContacts = true
            options.frictionModel = .steelMetal
            options.iterations = 1
            options.velocityIterations = 0
            options.angularDamping = 0
            options.beta = 0
            options.contactRegularization = 0
            let cpu = SteelCPUSolver(model: model, options: options)
            var state = SteelState(model: model)
            state.qd.replaceSubrange(
                0..<6,
                with: [
                    3 * sin(t), cos(t * 0.9), -2 * sin(t * 0.4), 20 * sin(t * 0.7), 10 * cos(t * 0.2),
                    8 * sin(t * 1.3),
                ])
            cpu.prepareStep(state, dt: 1 / 240)
            cpu.buildRows(state, contacts: cpu.collide(state, dt: 1 / 240), dt: 1 / 240)
            cpu.computeResponses(dt: 1 / 240)
            cpu.computeRhs(dt: 1 / 240)
            cpu.vOut = cpu.vHat
            cpu.gsSolve(
                world: 0, iterations: 1, closureIterationsPerIteration: 0, unbiased: false,
                resetLambda: true, dt: 1 / 240)
            let r = cpu.rows[0]
            XCTAssertEqual(r.count, 6)
            let force = max(r.lambda[0], 0)
            let friction = length(SIMD2(r.lambda[1], r.lambda[2]))
            let coefficient: Float = 0.5 * (0.5 + model.groundFriction)
            XCTAssertLessThanOrEqual(friction, coefficient * force + 2e-6, "sample \(sample)")
            let audit = SteelIntegrationAuditTests()
            let reader = SteelCPUSolver(model: model, options: options)
            let before = audit.measure(reader, state).energy
            var solved = state
            solved.qd = cpu.vOut
            XCTAssertLessThanOrEqual(
                audit.measure(reader, solved).energy, before * 1.00001, "sample \(sample)")
            let gpu = try SteelMetalSolver(model: model, options: options)
            gpu.upload(state)
            try gpu.run(steps: 1, dt: 1 / 240)
            let impulse = gpu.debugSnapshot().positionImpulses
            XCTAssertEqual(impulse.count, 6)
            XCTAssertLessThanOrEqual(
                length(SIMD2(impulse[1], impulse[2])),
                coefficient * max(impulse[0], 0) + 2e-6, "sample \(sample)")
        }
    }
    func testDisablingFrictionAlsoDisablesPatchSpinFriction() throws {
        let model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, friction: 0.8, at: F3(0, 0, 0.1)),
                SteelSystemTests.freeBox(half: F3(repeating: 0.1), mass: 1, friction: 0.8, at: F3(4, 0, 3)),
            ], worlds: 1)
        for metal in [false, true] {
            var options = SteelOptions()
            options.frictionEnabled = false
            options.angularDamping = 0
            options.contactRegularization = 0
            options.iterations = 2
            var state = SteelState(model: model)
            state.qd[5] = 5
            if metal {
                let gpu = try SteelMetalSolver(model: model, options: options)
                gpu.upload(state)
                try gpu.run(steps: 1, dt: 1 / 240)
                gpu.download(into: &state)
            } else {
                try SteelCPUSolver(model: model, options: options).stepChecked(&state, dt: 1 / 240)
            }
            XCTAssertEqual(state.qd[5], 5, accuracy: 1e-5, "\(metal ? "metal" : "cpu")")
        }
    }
    func testTippingPatchDoesNotLeaveAClosingSupportVertex() throws {
        for metal in [false, true] {
            for offset in [F3.zero, F3(0.03, -0.02, 0.01)] {
                var model = SteelModel(
                    articulations: [
                        SteelSystemTests.freeBox(
                            half: F3(repeating: 0.1), mass: 1, friction: 0, at: F3(0, 0, 0.1)),
                        SteelSystemTests.freeBox(
                            half: F3(repeating: 0.1), mass: 1, friction: 0, at: F3(4, 0, 3)),
                    ], worlds: 1, gravity: .zero)
                model.bodyCom[0] = offset
                var options = SteelOptions()
                options.iterations = 1
                options.velocityIterations = 0
                options.angularDamping = 0
                options.beta = 0
                options.contactRegularization = 0
                options.frictionEnabled = false
                let cpu = SteelCPUSolver(model: model, options: options)
                var state = SteelState(model: model)
                state.qd[3] = 10
                let v: [Float]
                if metal {
                    let gpu = try SteelMetalSolver(model: model, options: options)
                    gpu.upload(state)
                    try gpu.run(steps: 1, dt: 1 / 240)
                    let ptr = gpu.bVOut.contents().assumingMemoryBound(to: Float.self)
                    v = Array(UnsafeBufferPointer(start: ptr, count: model.dofCount))
                } else {
                    try cpu.stepChecked(&state, dt: 1 / 240)
                    v = cpu.vOut
                }
                let linear = F3(v[0], v[1], v[2])
                let angular = F3(v[3], v[4], v[5])
                for x: Float in [-0.1, 0.1] {
                    for y: Float in [-0.1, 0.1] {
                        XCTAssertGreaterThanOrEqual((linear + cross(angular, F3(x, y, -0.1) - offset)).z, -2e-5)
                    }
                }
                XCTAssertGreaterThan(linear.z, 0.1)
            }
        }
    }
}

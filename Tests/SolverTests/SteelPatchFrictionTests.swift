// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene
import XCTest
import simd
@testable import Solver

final class SteelPatchFrictionTests: XCTestCase {
    func testRankDeficientArticulatedResponsesKeepFeasibleFriction() throws {
        var cases = [Fixture](), expected = [Float]()
        let vertices: [SIMD2<Float>] = [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]]
        let u = SIMD3<Float>(1, 0, 10)
        let cap: Float = 0.6 * (1 + sqrt(Float(5))) / 2
        let W = simd_float3x3(columns: (u * u.x, u * u.y, u * u.z))
        for load: Float in [0.3, 2] {
            let result = steelPatchFriction(W, -load * u, vertices: vertices, normal: 1, center: .zero, friction: 0.6)
            XCTAssertEqual(dot(result.impulse, u), min(load, cap), accuracy: 2e-5)
            XCTAssertLessThan(result.gap, 2e-6)
            cases.append(Fixture(W: W, b: -load * u, vertices: vertices, normal: 1))
            expected.append(min(load, cap))
        }
        let zero = simd_float3x3(diagonal: .zero)
        let result = steelPatchFriction(zero, -u, vertices: vertices, normal: 1, center: .zero, friction: 0.6)
        XCTAssertEqual(dot(result.impulse, u), cap, accuracy: 2e-5)
        cases.append(Fixture(W: zero, b: -u, vertices: vertices, normal: 1))
        expected.append(cap)
        for (result, value) in zip(try solveMetal(cases), expected) {
            XCTAssertEqual(dot(result.impulse, u), value, accuracy: 2e-5)
            XCTAssertLessThan(result.gap, 2e-6)
        }
    }

    func testCompactWrenchMatchesIndependentCoulombKKTStates() throws {
        var cases = [Fixture](), answers = [SIMD3<Float>](), radii = [Float]()
        for radius: Float in [0.001, 0.1, 10] {
            let square: [SIMD2<Float>] = [
                [-radius, -radius], [radius, -radius], [radius, radius], [-radius, radius],
            ]
            for normal: Float in [1e-4, 1, 1e4] {
                let mu: Float = 0.6
                for sample in 1...24 {
                    let t = Float(sample),
                        A = simd_float3x3(
                            columns: (
                                SIMD3(1, 0.2 * sin(t), 0.1 * cos(t)), SIMD3(0, 2 + abs(sin(t)), 0.3), SIMD3(0, 0, 3)
                            ))
                    let S = simd_float3x3(diagonal: SIMD3(1, 1, 1 / radius))
                    let W = (S * A.transpose * A * S) * (1 / normal)
                    for mode in ["translation", "rotation", "combined", "static"] {
                        var velocity = SIMD3<Float>.zero
                        var expected = SIMD3<Float>.zero
                        if mode == "translation" {
                            velocity = SIMD3(0.6, -0.8, 0)
                            expected = -mu * normal * velocity
                        } else if mode == "rotation" {
                            velocity.z = 1 / radius
                            expected.z = -mu * normal * radius * sqrt(2)
                        } else if mode == "static" {
                            expected = SIMD3(0.1, -0.1, 0.1 * radius) * mu * normal
                        } else {
                            velocity = SIMD3(0.8, 0.2, 1 / radius)
                            // For a centered square the admissible pressure
                            // set is the segment between its two diagonal
                            // distributions. Choose the larger work endpoint,
                            // then apply saturated, opposing vertex friction.
                            var best: Float = -.infinity
                            for ids in [[0, 2], [1, 3]] {
                                var work: Float = 0, f = SIMD3<Float>.zero
                                for id in ids {
                                    let p = square[id]
                                    let v = SIMD2(velocity.x, velocity.y) + velocity.z * SIMD2(-p.y, p.x)
                                    work += length(v)
                                    let tangent = -0.5 * mu * normal * normalize(v)
                                    f += SIMD3(tangent.x, tangent.y, p.x * tangent.y - p.y * tangent.x)
                                }
                                if work > best {
                                    best = work
                                    expected = f
                                }
                            }
                        }
                        let b = velocity - W * expected
                        cases.append(Fixture(W: W, b: b, vertices: square, normal: normal))
                        answers.append(expected)
                        radii.append(radius)
                        let result = steelPatchFriction(
                            W, b, vertices: square, normal: normal, center: .zero, friction: mu)
                        let forceError =
                            length(SIMD2(result.impulse.x - expected.x, result.impulse.y - expected.y)) / (mu * normal)
                        let torqueError = abs(result.impulse.z - expected.z) / (mu * normal * radius)
                        XCTAssertLessThan(
                            forceError, 0.004, "radius=\(radius) N=\(normal) sample=\(sample) gap=\(result.gap)")
                        XCTAssertLessThan(torqueError, 0.004)
                        XCTAssertLessThan(
                            result.gap, 2e-6, "sample=\(sample) radius=\(radius) N=\(normal) iters=\(result.iterations)"
                        )
                        let f = SIMD3<Double>(result.impulse),
                            dW = simd_double3x3(columns: (SIMD3(W[0]), SIMD3(W[1]), SIMD3(W[2])))
                        XCTAssertLessThanOrEqual(dot(f, SIMD3<Double>(b) + 0.5 * dW * f), 1e-6 * Double(normal))
                        // Independent support-function bounds check combined
                        // force and torque; individual row caps are insufficient.
                        for angle in 0..<12 {
                            let a = Float(angle) * Float.pi / 6
                            let u = SIMD3<Float>(cos(a), sin(a), Float(angle - 6) / (3 * radius))
                            var cap: Float = 0
                            for ids in [[0, 2], [1, 3]] {
                                var sum: Float = 0
                                for id in ids {
                                    sum += length(SIMD2(u.x, u.y) + u.z * SIMD2(-square[id].y, square[id].x))
                                }
                                cap = max(cap, 0.5 * mu * normal * sum)
                            }
                            XCTAssertLessThanOrEqual(dot(result.impulse, u), cap + 2e-5 * mu * normal)
                        }
                    }
                }
            }
        }
        for (index, result) in try solveMetal(cases).enumerated() {
            let delta = result.impulse - answers[index], limit = cases[index].normal * cases[index].friction
            XCTAssertLessThan(length(SIMD2(delta.x, delta.y)) / limit, 0.004, "Metal case \(index)")
            XCTAssertLessThan(abs(delta.z) / (limit * radii[index]), 0.004, "Metal case \(index)")
            XCTAssertLessThan(result.gap, 2e-6, "Metal case \(index)")
        }
    }

    func testGeneralSupportEdgesAndVerticesUseActualPressure() throws {
        var cases = [Fixture](), expected = [SIMD3<Float>](), radii = [Float]()
        for count in [3, 8] {
            for radius: Float in [0.001, 0.1, 10] {
                let origin = SIMD2<Float>(0.3, -0.2) * radius
                var vertices = [SIMD2<Float>]()
                for i in 0..<count {
                    let a = Float(i) * 2 * Float.pi / Float(count)
                    vertices.append(origin + radius * SIMD2(cos(a), sin(a)))
                }
                for mode in ["interior", "edge", "vertex"] {
                    for sample in 1...8 {
                        var weights = Array(repeating: Float(0), count: count)
                        if mode == "edge" {
                            weights[0] = 0.3
                            weights[1] = 0.7
                        } else if mode == "vertex" {
                            weights[0] = 1
                        } else if count == 3 {
                            weights = [0.2, 0.3, 0.5]
                        } else {
                            weights = Array(repeating: 1 / Float(count), count: count)
                        }
                        let center = zip(vertices, weights).reduce(SIMD2<Float>.zero) { $0 + $1.0 * $1.1 }
                        let t = Float(sample)
                        var velocity = SIMD3<Float>(cos(t), sin(t), 0.6 / radius)
                        if count == 8 && mode == "interior" {
                            // All circle witnesses have equal spin speed; any
                            // admissible pressure has the same resultant wrench.
                            velocity = SIMD3(origin.y / radius, -origin.x / radius, 1 / radius)
                        }
                        var answer = SIMD3<Float>.zero
                        for (p, w) in zip(vertices, weights) {
                            let v = SIMD2(velocity.x, velocity.y) + velocity.z * SIMD2(-p.y, p.x)
                            let force = -0.6 * w * normalize(v)
                            answer += SIMD3(force.x, force.y, p.x * force.y - p.y * force.x)
                        }
                        let A = simd_float3x3(columns: (SIMD3(1, 0.2 * sin(t), 0.1), SIMD3(0, 2, 0.3), SIMD3(0, 0, 3)))
                        let S = simd_float3x3(diagonal: SIMD3(1, 1, 1 / radius)), W = S * A.transpose * A * S
                        cases.append(
                            Fixture(W: W, b: velocity - W * answer, vertices: vertices, normal: 1, center: center))
                        expected.append(answer)
                        radii.append(radius)
                    }
                }
            }
        }
        let cpu = cases.map {
            steelPatchFriction(
                $0.W, $0.b, vertices: $0.vertices, normal: $0.normal, center: $0.center, friction: $0.friction)
        }
        for results in [cpu, try solveMetal(cases)] {
            for (i, result) in results.enumerated() {
                let delta = result.impulse - expected[i]
                XCTAssertLessThan(length(SIMD2(delta.x, delta.y)), 0.004 * 0.6, "fixture \(i)")
                XCTAssertLessThan(abs(delta.z) / radii[i], 0.004 * 0.6, "fixture \(i)")
                XCTAssertLessThan(result.gap, 2e-6, "fixture \(i)")
            }
        }
    }

    struct Fixture {
        var W: simd_float3x3
        var b: SIMD3<Float>
        var vertices: [SIMD2<Float>]
        var normal: Float
        var center: SIMD2<Float> = .zero
        var friction: Float = 0.6
    }
    private func solveMetal(_ cases: [Fixture]) throws -> [SteelPatchFrictionResult] {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let source =
            try SteelShaderResources.serialSource() + """
                kernel void patch_friction_probe(const device float4* matrices [[buffer(0)]],
                    const device float4* linear [[buffer(1)]],const device float2* vertices [[buffer(2)]],
                    const device uint* counts [[buffer(3)]],const device float4* params [[buffer(4)]],
                    device float4* output [[buffer(5)]],uint i [[thread_position_in_grid]]) {
                    float2 p[8],coordinates[8];int count=int(counts[i]);float r=FLT_MIN,wr=FLT_MIN;
                    for(int k=0;k<count;k++){p[k]=vertices[8*i+k];r=max(r,length(p[k]-params[i].zw));wr=max(wr,length(p[k]));}
                    for(int k=0;k<count;k++)coordinates[k]=(p[k]-params[i].zw)/r;
                    float3x3 W(matrices[3*i].xyz,matrices[3*i+1].xyz,matrices[3*i+2].xyz);
                    float3 b=linear[i].xyz;
                    SteelPatchFrictionResult result=steel_patch_friction(W,b,p,count,params[i].x,params[i].zw,params[i].y);
                    float limit=params[i].x*params[i].y,scale=max(max(limit*(length(b.xy)+wr*fabs(b.z)),
                        limit*limit*(W[0][0]+W[1][1]+wr*wr*W[2][2])),FLT_MIN);
                    float3 g=W*result.impulse+b;
                    float gap=dot(g,result.impulse-steel_pf_support(-g,p,coordinates,count,limit))/scale;
                    output[2*i]=float4(result.impulse,gap);
                    output[2*i+1]=float4(float(result.iterations),float(result.sticking),0,0);
                }
                """
        let options = MTLCompileOptions()
        if #available(macOS 15.0, *) { options.mathMode = .fast } else { options.fastMathEnabled = true }
        let library = try device.makeLibrary(source: source, options: options)
        let pipeline = try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "patch_friction_probe")))
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            try XCTUnwrap(
                values.withUnsafeBytes {
                    device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)
                })
        }
        let matrices = try buffer(cases.flatMap { c in (0..<3).map { SIMD4(c.W[$0], 0) } })
        let linear = try buffer(cases.map { SIMD4($0.b, 0) })
        let vertices = try buffer(cases.flatMap { $0.vertices + Array(repeating: .zero, count: 8 - $0.vertices.count) })
        let counts = try buffer(cases.map { UInt32($0.vertices.count) })
        let parameters = try buffer(cases.map { SIMD4($0.normal, $0.friction, $0.center.x, $0.center.y) })
        let output = try buffer(Array(repeating: SIMD4<Float>.zero, count: cases.count * 2))
        let queue = try XCTUnwrap(device.makeCommandQueue()), command = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(pipeline)
        for (i, b) in [matrices, linear, vertices, counts, parameters, output].enumerated() {
            encoder.setBuffer(b, offset: 0, index: i)
        }
        encoder.dispatchThreads(
            MTLSize(width: cases.count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed, "\(String(describing:command.error))")
        let values = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        return cases.indices.map { i in
            SteelPatchFrictionResult(
                impulse: SIMD3(values[2 * i].x, values[2 * i].y, values[2 * i].z), gap: values[2 * i].w,
                iterations: Int(values[2 * i + 1].x), sticking: values[2 * i + 1].y != 0)
        }
    }

    func testCombinedSlidingAndSpinShareOneCoulombBudget() throws {
        var model = SteelModel(
            articulations: [
                SteelSystemTests.freeBox(
                    half: F3(repeating: 0.1), mass: 1, friction: 0.6, at: F3(0, 0, 0.1))
            ], worlds: 1)
        model.groundFriction = 0.6
        var options = SteelOptions()
        // steel-metal's patch wrench, friction law (not Newton's defaults)
        options.patchWrenchContacts = true
        options.frictionModel = .steelMetal
        options.contactRegularization = 0
        options.angularDamping = 0
        options.iterations = 12
        options.velocityIterations = 1
        let dt: Float = 1 / 240
        for backend in ["cpu", "serial"] {
            var state = SteelState(model: model)
            state.appliedTau[0] = 0.55 * 9.81
            state.appliedTau[5] = 0.075 * 9.81
            var impulse = F3.zero
            var normal: Float = 0, normalMomentX: Float = 0
            if backend == "cpu" {
                let cpu = SteelCPUSolver(model: model, options: options)
                cpu.step(&state, dt: dt)
                let r = cpu.rows[0]
                XCTAssertEqual(r.count, 6)
                for row in 0..<r.count {
                    let value = r.lambda[row], base = row * cpu.rowStride
                    impulse.x += r.J[base] * value
                    impulse.y += r.J[base + 3] * value
                    impulse.z += r.J[base + 5] * value
                    if r.type[row] == .contact { normal += value }
                    if row == 0 || row == 3 || row == 4 { normalMomentX += r.J[base + 3] * value }
                }
            } else {
                let gpu = try SteelMetalSolver(model: model, options: options)
                gpu.upload(state)
                try gpu.run(steps: 1, dt: dt)
                gpu.download(into: &state)
                let count = Int(gpu.bRowCount.contents().assumingMemoryBound(to: Int32.self).pointee)
                XCTAssertEqual(count, 6)
                let J = gpu.bRowJ.contents().assumingMemoryBound(to: Float.self)
                let lambda = gpu.bRowLambda.contents().assumingMemoryBound(to: Float.self)
                for row in 0..<count {
                    let value = lambda[row], base = row * gpu.rowStride
                    impulse.x += J[base] * value
                    impulse.y += J[base + 3] * value
                    impulse.z += J[base + 5] * value
                    if row == 0 || row == 3 || row == 4 { normalMomentX += J[base + 3] * value }
                }
                normal = lambda[0]
            }
            // For virtual vx=1 m/s, wz=10 rad/s, the square's corner
            // speeds are 1 and sqrt(5). The normal X moment fixes each
            // +/-Y side's total pressure, irrespective of its X distribution.
            // Pointwise circular Coulomb friction
            // therefore bounds the COM wrench's work by this expression.
            let work = abs(impulse.x + 10 * impulse.z)
            let upper = (normal + normalMomentX / 0.1) / 2
            let lower = (normal - normalMomentX / 0.1) / 2
            XCTAssertGreaterThanOrEqual(min(upper, lower), -1e-6)
            let bound = 0.6 * (upper + sqrt(Float(5)) * lower)
            print("COMBINED_FRICTION \(backend) work=\(work) bound=\(bound) vx=\(state.qd[0]) wz=\(state.qd[5])")
            XCTAssertLessThanOrEqual(work, bound + 2e-6, backend)
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

// Conditional maximum dissipation for the two tangent forces and spin torque.
// Normal pressure is nonnegative and must preserve the supplied center of
// pressure. Every support query and every convex-hull iterate is a sum of
// circular Coulomb witness forces; translation and spin share that budget.
struct SteelPatchFrictionResult {
    var impulse: SIMD3<Float>
    var gap: Float
    var iterations: Int
    var sticking: Bool = false
}

func steelPatchFrictionEvent(
    _ W: simd_float3x3, free: SIMD3<Float>, start: SIMD3<Float>,
    vertices: [SIMD2<Float>], normal: Float, center: SIMD2<Float>,
    dynamic: Float, stat: Float
) -> (impulse: SIMD3<Float>, sticking: Bool)? {
    guard normal > 0 else { return nil }
    let ray = steelPatchFriction(
        simd_float3x3(diagonal: .zero), start, vertices: vertices,
        normal: normal, center: center, friction: dynamic
    ).impulse
    let increment = free - start, change = increment + W * ray
    let radius = vertices.map(length).max() ?? 0
    let scale = SIMD3<Float>(1, 1, radius)
    guard let fraction = steelFrictionStopFraction(start: start * scale, change: change * scale) else { return nil }
    let holding = steelPatchFriction(
        W, increment, vertices: vertices,
        normal: normal, center: center, friction: stat)
    let remaining = 1 - fraction
    let rest =
        holding.sticking
        ? remaining * holding.impulse
        : steelPatchFriction(
            W,
            remaining * increment, vertices: vertices, normal: remaining * normal, center: center, friction: dynamic
        ).impulse
    return (fraction * ray + rest, holding.sticking)
}

func steelPatchFrictionFeasible(
    _ force: SIMD3<Float>, vertices: [SIMD2<Float>],
    center: SIMD2<Float>, limit: Float
) -> Bool {
    guard limit > 0, let weights = steelContactPressure(points: vertices, center: center) else { return false }
    let cop = zip(vertices, weights).reduce(SIMD2<Float>.zero) { $0 + $1.0 * $1.1 }
    let radius = vertices.map { length($0 - center) }.max() ?? 0
    guard length(cop - center) <= max(radius * 2e-5, 1e-10) else { return false }
    let variance = zip(vertices, weights).reduce(Float(0)) { $0 + length_squared($1.0 - cop) * $1.1 }
    let tangent = SIMD2(force.x, force.y) / limit
    let extra = force.z / limit - (cop.x * tangent.y - cop.y * tangent.x)
    guard variance > 0 || extra == 0 else { return false }
    let spin = variance > 0 ? extra / variance : 0
    return zip(vertices, weights).allSatisfy { p, w in
        w <= 0 || length(tangent + spin * SIMD2(-(p - cop).y, (p - cop).x)) <= 1
    }
}

func steelPatchFriction(
    _ W: simd_float3x3, _ b: SIMD3<Float>,
    vertices: [SIMD2<Float>], normal: Float,
    center: SIMD2<Float>, friction: Float
) -> SteelPatchFrictionResult {
    let limit = max(normal, 0) * max(friction, 0)
    guard limit > 0, !vertices.isEmpty else {
        return SteelPatchFrictionResult(impulse: .zero, gap: 0, iterations: 0)
    }
    let witnessRadius = max(vertices.map(length).max() ?? 0, Float.leastNormalMagnitude)
    func sticks(_ f: SIMD3<Float>) -> Bool {
        let response = W * f, residual = response + b
        let error = length(SIMD2(residual.x, residual.y)) + witnessRadius * abs(residual.z)
        let magnitude =
            length(SIMD2(response.x, response.y)) + witnessRadius * abs(response.z)
            + length(SIMD2(b.x, b.y)) + witnessRadius * abs(b.z)
        return error <= 2e-5 * magnitude
    }
    // An inverse supplies only an optional early-out. Articulation response
    // can be rank deficient; the general hull solve below needs no inverse.
    let scale = SIMD3(W[0][0], W[1][1], W[2][2]).squareRoot()
    let a = W[0][1] / (scale.x * scale.y)
    let c = W[0][2] / (scale.x * scale.z)
    let d = W[1][2] / (scale.y * scale.z)
    let l11 = sqrt(max(1 - a * a, 0)), l21 = (d - a * c) / l11
    let l22 = sqrt(max(1 - c * c - l21 * l21, 0))
    if scale.min() > 0, l11 > 0, l22 > 0 {
        var free = -b / scale
        free.y = (free.y - a * free.x) / l11
        free.z = (free.z - c * free.x - l21 * free.y) / l22
        free.z /= l22
        free.y = (free.y - l21 * free.z) / l11
        free.x -= a * free.y + c * free.z
        free /= scale
        if sticks(free), steelPatchFrictionFeasible(free, vertices: vertices, center: center, limit: limit) {
            return SteelPatchFrictionResult(impulse: free, gap: 0, iterations: 0, sticking: true)
        }
    }

    // Extreme pressures have at most three nonzero vertices (three moment
    // equalities). Normalize geometry before computing barycentric weights.
    let radius = max(vertices.map { length($0 - center) }.max() ?? 0, Float.leastNormalMagnitude)
    let p = vertices.map { ($0 - center) / radius }
    struct Pressure {
        var indices: SIMD3<Int>
        var weights: SIMD3<Float>
    }
    var pressures = [Pressure]()
    func add(_ ids: SIMD3<Int>, _ weights: SIMD3<Float>) {
        guard weights.min() >= -2e-6 else { return }
        let positive = simd_max(weights, .zero)
        pressures.append(Pressure(indices: ids, weights: positive / (positive.x + positive.y + positive.z)))
    }
    func cross2(_ a: SIMD2<Float>, _ b: SIMD2<Float>) -> Float { a.x * b.y - a.y * b.x }
    for i in p.indices {
        if length_squared(p[i]) <= 1e-12 { add(SIMD3(i, i, i), SIMD3(1, 0, 0)) }
        for j in (i + 1)..<p.count {
            let edge = p[j] - p[i], denom = length_squared(edge)
            if denom > 0 {
                let t = -dot(p[i], edge) / denom
                if t >= 0, t <= 1, length_squared(p[i] + t * edge) <= 1e-12 {
                    add(SIMD3(i, j, j), SIMD3(1 - t, t, 0))
                }
            }
            for k in (j + 1)..<p.count {
                let e = p[k] - p[i], area = cross2(edge, e)
                if abs(area) > 1e-8 {
                    let u = cross2(-p[i], e) / area, v = cross2(edge, -p[i]) / area
                    add(SIMD3(i, j, k), SIMD3(1 - u - v, u, v))
                }
            }
        }
    }
    guard !pressures.isEmpty else {
        return SteelPatchFrictionResult(impulse: .zero, gap: .infinity, iterations: 0)
    }
    func support(_ direction: SIMD3<Float>) -> SIMD3<Float> {
        var individual = [SIMD3<Float>](), speed = [Float]()
        for point in vertices {
            let v = SIMD2(direction.x, direction.y) + direction.z * SIMD2(-point.y, point.x)
            let magnitude = length(v), t = magnitude > 0 ? v / magnitude : SIMD2<Float>.zero
            speed.append(magnitude)
            individual.append(SIMD3(t.x, t.y, point.x * t.y - point.y * t.x))
        }
        var best = -Float.infinity, result = SIMD3<Float>.zero
        for q in pressures {
            let score =
                q.weights.x * speed[q.indices.x] + q.weights.y * speed[q.indices.y] + q.weights.z * speed[q.indices.z]
            if score > best {
                best = score
                result =
                    q.weights.x * individual[q.indices.x] + q.weights.y * individual[q.indices.y] + q.weights.z
                    * individual[q.indices.z]
            }
        }
        return limit * result
    }
    // Uniform tangential traction gives torque CoP x force and is always
    // feasible. Its exact two-axis disk solve is a useful initial point;
    // pure translation often finishes without a single hull expansion.
    let bx = SIMD3<Float>(1, 0, -center.y), by = SIMD3<Float>(0, 1, center.x)
    let initial = steelFrictionDisk(
        k00: dot(bx, W * bx), k11: dot(by, W * by), k01: dot(bx, W * by),
        b: SIMD2(dot(b, bx), dot(b, by)), radius: limit)
    var f = bx * initial.x + by * initial.y
    var simplex = [f]
    let energyScale = max(
        limit * (length(SIMD2(b.x, b.y)) + witnessRadius * abs(b.z)),
        limit * limit * (W[0][0] + W[1][1] + witnessRadius * witnessRadius * W[2][2]), Float.leastNormalMagnitude)
    var gap: Float = .infinity, iterations = 0
    for iteration in 0..<16 {
        iterations = iteration + 1
        let gradient = W * f + b, next = support(-gradient)
        gap = dot(gradient, f - next)
        if gap <= 2e-7 * energyScale { break }
        simplex.append(next)
        var best = Float.infinity, weights = SIMD4<Float>.zero
        let differences = simplex.map { $0 - f }
        let responses = differences.map { W * $0 }
        func consider(_ q: SIMD4<Float>) {
            guard q.min() >= -1e-6 else { return }
            let positive = simd_max(q, .zero),
                normalized = positive / (positive.x + positive.y + positive.z + positive.w)
            var delta = SIMD3<Float>.zero, response = SIMD3<Float>.zero
            for i in simplex.indices {
                delta += normalized[i] * differences[i]
                response += normalized[i] * responses[i]
            }
            // Compare incremental energies; do not subtract two large
            // distances. This also works for a semidefinite response.
            let energy = dot(delta, gradient + 0.5 * response)
            if energy < best {
                best = energy
                weights = normalized
            }
        }
        for i in simplex.indices {
            var q = SIMD4<Float>.zero
            q[i] = 1
            consider(q)
            let gi = gradient + responses[i]
            for j in (i + 1)..<simplex.count {
                let e = differences[j] - differences[i], We = responses[j] - responses[i]
                let aa = dot(e, We), ea = dot(e, gi)
                if aa > 0 {
                    let t = min(max(-ea / aa, 0), 1)
                    q = .zero
                    q[i] = 1 - t
                    q[j] = t
                    consider(q)
                }
                for k in (j + 1)..<simplex.count {
                    let d = differences[k] - differences[i], Wd = responses[k] - responses[i]
                    let dd = dot(d, Wd), ad = dot(e, Wd), ed = dot(d, gi)
                    let det = (-ad * ad).addingProduct(aa, dd)
                    if det > aa * dd * 1e-7 {
                        let u = (-ea * dd + ed * ad) / det, v = (-ed * aa + ea * ad) / det
                        q = .zero
                        q[i] = 1 - u - v
                        q[j] = u
                        q[k] = v
                        consider(q)
                    }
                }
            }
        }
        if simplex.count == 4 {
            let a = differences[1] - differences[0], e = differences[2] - differences[0],
                c = differences[3] - differences[0]
            let Wa = responses[1] - responses[0], Wb = responses[2] - responses[0], Wc = responses[3] - responses[0]
            let scales = SIMD3(dot(a, Wa), dot(e, Wb), dot(c, Wc)).squareRoot()
            let ab = dot(a, Wb) / (scales.x * scales.y), ac = dot(a, Wc) / (scales.x * scales.z)
            let bc = dot(e, Wc) / (scales.y * scales.z), l11 = sqrt(max(1 - ab * ab, 0))
            let l21 = (bc - ab * ac) / l11, l22 = sqrt(max(1 - ac * ac - l21 * l21, 0))
            if scales.min() > 0, l11 > 0, l22 > 0 {
                let g = gradient + responses[0]
                var x = -SIMD3(dot(a, g), dot(e, g), dot(c, g)) / scales
                x.y = (x.y - ab * x.x) / l11
                x.z = (x.z - ac * x.x - l21 * x.y) / l22
                x.z /= l22
                x.y = (x.y - l21 * x.z) / l11
                x.x -= ab * x.y + ac * x.z
                x /= scales
                let q = SIMD4(1 - x.x - x.y - x.z, x.x, x.y, x.z)
                if q.min() >= 0 {
                    let candidate = q.x * simplex[0] + q.y * simplex[1] + q.z * simplex[2] + q.w * simplex[3]
                    let actual = W * candidate + b
                    let candidateGap = dot(actual, candidate - support(-actual))
                    if candidateGap <= 2e-7 * energyScale {
                        return SteelPatchFrictionResult(
                            impulse: candidate, gap: candidateGap / energyScale,
                            iterations: iterations, sticking: sticks(candidate))
                    }
                }
            }
        }
        f = .zero
        var reduced = [SIMD3<Float>]()
        for i in simplex.indices {
            f += weights[i] * simplex[i]
            if weights[i] > 0 { reduced.append(simplex[i]) }
        }
        simplex = reduced
    }
    gap = dot(W * f + b, f - support(-(W * f + b)))
    return SteelPatchFrictionResult(impulse: f, gap: gap / energyScale, iterations: iterations, sticking: sticks(f))
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import XCTest
import simd
import Scene
@testable import Solver

/// Independent Cartesian-Jacobian reference for the contact-free ball-chain
/// fixture. Double arithmetic, no production dynamics/factorization calls.
/// Dense storage is intentional in this small accuracy oracle, not a GPU design.
struct SteelBallChainDoubleReference {
    typealias V = SIMD3<Double>
    struct State {
        var q: [simd_quatd]
        var v: [V]
    }
    let links: Int
    let mass: Double
    let inertia: V
    let length: Double = 0.25
    let trajectoryLoading: Double
    init(links: Int, trajectoryLoading: Double = 1e-5) {
        self.trajectoryLoading = trajectoryLoading
        self.links = links
        let body = SteelSpinEdgeTests.ballChain(links: links).bodies[0]
        mass = Double(body.mass)
        inertia = V(Double(body.inertia.x), Double(body.inertia.y), Double(body.inertia.z))
    }
    func initial() -> State {
        var v = [V](repeating: .zero, count: links)
        v[0].x = 12
        for j in 1..<links { v[j][j % 2] = Double(Float(0.24)) }
        return State(q: [simd_quatd](repeating: simd_quatd(real: 1, imag: .zero), count: links), v: v)
    }
    func geometry(_ state: State) -> [V] {
        var orientation = simd_quatd(real: 1, imag: V.zero), origin = V(0, 0, 3), result: [V] = []
        for j in 0..<links {
            if j > 0 { origin += orientation.act(V(0, 0, -length)) }
            orientation = orientation * state.q[j]
            result.append(origin + orientation.act(V(0, 0, -length / 2)))
        }
        return result
    }
    func acceleration(_ state: State, loading: Double = 1e-5) -> [V] {
        let n = 3 * links
        var matrix = [Double](repeating: 0, count: n * n), force = [Double](repeating: 0, count: n)
        var angular = [V](repeating: .zero, count: n), originLinear = angular
        var orientation = simd_quatd(real: 1, imag: V.zero)
        var omega = V.zero, alpha = V.zero, originBias = V.zero
        for body in 0..<links {
            // Parent origin -> this joint. qdd=0 determines convective bias;
            // Jacobian columns independently map every generalized velocity.
            if body > 0 {
                let arm = orientation.act(V(0, 0, -length))
                originBias += simd_cross(alpha, arm) + simd_cross(omega, simd_cross(omega, arm))
                for c in 0..<(3 * body) { originLinear[c] += simd_cross(angular[c], arm) }
            }
            let relative = orientation.act(state.v[body])
            alpha += simd_cross(omega, relative)
            omega += relative
            for axis in 0..<3 {
                var unit = V.zero
                unit[axis] = 1
                angular[3 * body + axis] = orientation.act(unit)
            }
            orientation = orientation * state.q[body]
            let arm = orientation.act(V(0, 0, -length / 2))
            let bias = originBias + simd_cross(alpha, arm) + simd_cross(omega, simd_cross(omega, arm))
            func inertiaAction(_ value: V) -> V { orientation.act(inertia * orientation.inverse.act(value)) }
            let torque = inertiaAction(alpha) + simd_cross(omega, inertiaAction(omega))
            let active = 3 * (body + 1)
            var linear = [V](repeating: .zero, count: active), angularMass = linear
            for c in 0..<active {
                linear[c] = originLinear[c] + simd_cross(angular[c], arm)
                angularMass[c] = inertiaAction(angular[c])
                force[c] -= mass * simd_dot(linear[c], bias) + simd_dot(angular[c], torque)
            }
            for r in 0..<active {
                for c in 0...r {
                    matrix[r * n + c] += mass * simd_dot(linear[r], linear[c]) + simd_dot(angular[r], angularMass[c])
                }
            }
        }
        // Match the existing 10-ppm diagonal mass loading when comparing to
        // production. loading=0 separately describes the ideal rigid chain.
        for r in 0..<n { matrix[r * n + r] *= 1 + loading }
        for r in 0..<n {
            for c in 0...r {
                var value = matrix[r * n + c]
                for k in 0..<c { value -= matrix[r * n + k] * matrix[c * n + k] }
                if r == c {
                    precondition(value > 0)
                    matrix[r * n + c] = sqrt(value)
                } else {
                    matrix[r * n + c] = value / matrix[c * n + c]
                }
            }
        }
        for r in 0..<n {
            for c in 0..<r { force[r] -= matrix[r * n + c] * force[c] }
            force[r] /= matrix[r * n + r]
        }
        for r in stride(from: n - 1, through: 0, by: -1) {
            for c in (r + 1)..<n { force[r] -= matrix[c * n + r] * force[c] }
            force[r] /= matrix[r * n + r]
        }
        return (0..<links).map { V(force[3 * $0], force[3 * $0 + 1], force[3 * $0 + 2]) }
    }
    func derivative(_ state: State) -> ([SIMD4<Double>], [V]) {
        (
            zip(state.q, state.v).map { q, v in (simd_quatd(real: 0, imag: v) * q).vector * 0.5 },
            acceleration(state, loading: trajectoryLoading)
        )
    }
    func offset(_ state: State, _ d: ([SIMD4<Double>], [V]), _ h: Double) -> State {
        State(
            q: state.q.indices.map { simd_quatd(vector: simd_normalize(state.q[$0].vector + h * d.0[$0])) },
            v: state.v.indices.map { state.v[$0] + h * d.1[$0] })
    }
    func step(_ state: inout State, _ h: Double) {
        let a = derivative(state), b = derivative(offset(state, a, h / 2))
        let c = derivative(offset(state, b, h / 2)), d = derivative(offset(state, c, h))
        var dq = [SIMD4<Double>](repeating: .zero, count: links)
        var dv = [V](repeating: .zero, count: links)
        for j in 0..<links {
            dq[j] = (a.0[j] + d.0[j]) / 6.0 + (b.0[j] + c.0[j]) / 3.0
            dv[j] = (a.1[j] + d.1[j]) / 6.0 + (b.1[j] + c.1[j]) / 3.0
        }
        state = offset(state, (dq, dv), h)
    }

    /// Independent Newton solve of the same Lie midpoint discretization.
    /// Separates finite-step phase error from Float/GPU implementation error.
    func midpoint(_ state: inout State, _ h: Double) -> Bool {
        let initial = state, n = 3 * links
        func pose(_ velocity: [V], _ dt: Double) -> [simd_quatd] {
            zip(initial.q, velocity).map { q, w in
                let speed = simd_length(w)
                return speed > 0 ? simd_normalize(simd_quatd(angle: speed * dt, axis: w / speed) * q) : q
            }
        }
        func residual(_ flat: [Double]) -> [Double] {
            let velocity = (0..<links).map { V(flat[3 * $0], flat[3 * $0 + 1], flat[3 * $0 + 2]) }
            let a = acceleration(State(q: pose(velocity, h / 2), v: velocity))
            return (0..<links).flatMap { j -> [Double] in
                let r = velocity[j] - initial.v[j] - h / 2 * a[j]
                return [r.x, r.y, r.z]
            }
        }
        var x = initial.v.flatMap { [$0.x, $0.y, $0.z] }
        for _ in 0..<16 {
            let r = residual(x), error = r.map(abs).max()!
            if error < 1e-11 * max(1, x.map(abs).max()!) {
                let velocity = (0..<links).map { V(x[3 * $0], x[3 * $0 + 1], x[3 * $0 + 2]) }
                state = State(q: pose(velocity, h), v: zip(velocity, initial.v).map { 2 * $0 - $1 })
                return true
            }
            var jac = [Double](repeating: 0, count: n * n), rhs = r.map { -($0) }
            for col in 0..<n {
                var candidate = x
                let delta = 1e-5 * max(1, abs(x[col]))
                candidate[col] += delta
                let plus = residual(candidate)
                candidate[col] -= 2 * delta
                let minus = residual(candidate)
                for row in 0..<n { jac[row * n + col] = (plus[row] - minus[row]) / (2 * delta) }
            }
            for col in 0..<n {
                let pivot = (col..<n).max { abs(jac[$0 * n + col]) < abs(jac[$1 * n + col]) }!
                guard abs(jac[pivot * n + col]) > 1e-14 else { return false }
                if pivot != col {
                    for k in 0..<n { jac.swapAt(pivot * n + k, col * n + k) }
                    rhs.swapAt(pivot, col)
                }
                for row in (col + 1)..<n {
                    let factor = jac[row * n + col] / jac[col * n + col]
                    for k in col..<n { jac[row * n + k] -= factor * jac[col * n + k] }
                    rhs[row] -= factor * rhs[col]
                }
            }
            for row in stride(from: n - 1, through: 0, by: -1) {
                for col in (row + 1)..<n { rhs[row] -= jac[row * n + col] * rhs[col] }
                rhs[row] /= jac[row * n + row]
            }
            var accepted = false
            for backtrack in 0..<10 {
                let fraction = pow(0.5, Double(backtrack))
                let candidate = zip(x, rhs).map { $0 + fraction * $1 }
                if residual(candidate).map(abs).max()! < error {
                    x = candidate
                    accepted = true
                    break
                }
            }
            if !accepted { return false }
        }
        return false
    }
}

final class SteelBallChainDoubleReferenceTests: XCTestCase {
    func testIndependentCartesianDynamicsMatchesProduction() {
        for links in [1, 2, 6, 12] {
            let oracle = SteelBallChainDoubleReference(links: links)
            var input = oracle.initial()
            for j in 0..<links {
                input.q[j] = simd_quatd(
                    angle: 0.13 * Double(j + 1), axis: simd_normalize(SIMD3<Double>(1, Double(j % 3), 0.3)))
            }
            let model = SteelModel(
                articulations: [SteelSpinEdgeTests.ballChain(links: links)], worlds: 1, gravity: .zero)
            var options = SteelOptions()
            options.angularDamping = 0
            let cpu = SteelCPUSolver(model: model, options: options)
            var state = SteelState(model: model)
            for j in 0..<links {
                for k in 0..<4 { state.q[4 * j + k] = Float(input.q[j].vector[k]) }
                for k in 0..<3 { state.qd[3 * j + k] = Float(input.v[j][k]) }
            }
            cpu.qdWork = state.qd
            cpu.forwardKinematics(state)
            cpu.inverseDynamics(state)
            cpu.computeTau(state, dt: 0)
            cpu.massMatrix()
            cpu.factorize()
            for art in 0..<model.articulationCount {
                cpu.solveInPlace(
                    art: art, &cpu.tau,
                    base: Int(model.articulationDofStart[art]))
            }
            let actual = cpu.tau
            let expected = oracle.acceleration(input, loading: Double(options.massMatrixRelativeLoad)).flatMap { [$0.x, $0.y, $0.z] }
            let numerator = zip(actual, expected).reduce(0.0) { $0 + pow(Double($1.0) - $1.1, 2) }
            let denominator = expected.reduce(1.0) { $0 + $1 * $1 }
            XCTAssertLessThan(sqrt(numerator / denominator), 0.002, "links=\(links)")
            print("DOUBLE_CHAIN_DYNAMICS links=\(links) relativeError=\(sqrt(numerator/denominator))")
        }
    }
    func testReferenceRefinement() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["STEEL_DOUBLE_CHAIN_OUTPUT"] else {
            throw XCTSkip("opt-in independent trajectory reference")
        }
        let links = Int(env["STEEL_DOUBLE_CHAIN_LINKS"] ?? "12")!
        let rates = (env["STEEL_DOUBLE_CHAIN_RATES"] ?? "960,1920").split(separator: ",").map { Int($0)! }
        let oracle = SteelBallChainDoubleReference(links: links)
        var records: [[String: Any]] = []
        for rate in rates {
            var state = oracle.initial()
            for _ in 0..<rate { oracle.step(&state, 1 / Double(rate)) }
            records.append([
                "links": links, "rate": rate, "seconds": 1, "loading": 1e-5,
                "q": state.q.flatMap { [$0.vector.x, $0.vector.y, $0.vector.z, $0.vector.w] },
                "qd": state.v.flatMap { [$0.x, $0.y, $0.z] },
                "com": oracle.geometry(state).flatMap { [$0.x, $0.y, $0.z] },
            ])
            try JSONSerialization.data(withJSONObject: records, options: [.sortedKeys, .prettyPrinted]).write(
                to: URL(fileURLWithPath: path))
            print("DOUBLE_CHAIN_REFERENCE links=\(links) rate=\(rate) complete")
        }
    }
    func testIndependentMidpointDiscretization() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["STEEL_DOUBLE_MIDPOINT_OUTPUT"] else {
            throw XCTSkip("opt-in midpoint discretization reference")
        }
        let links = Int(env["STEEL_DOUBLE_CHAIN_LINKS"] ?? "12")!
        let rates = (env["STEEL_DOUBLE_CHAIN_RATES"] ?? "60,120,240,480,960,1920").split(separator: ",").map {
            Int($0)!
        }
        let oracle = SteelBallChainDoubleReference(links: links)
        var records: [[String: Any]] = []
        for rate in rates {
            var state = oracle.initial(), completed = 0
            for _ in 0..<rate {
                guard oracle.midpoint(&state, 1 / Double(rate)) else { break }
                completed += 1
            }
            XCTAssertEqual(completed, rate)
            records.append([
                "links": links, "rate": rate, "completedSteps": completed,
                "q": state.q.flatMap { [$0.vector.x, $0.vector.y, $0.vector.z, $0.vector.w] },
                "qd": state.v.flatMap { [$0.x, $0.y, $0.z] },
            ])
            try JSONSerialization.data(withJSONObject: records, options: [.sortedKeys, .prettyPrinted]).write(
                to: URL(fileURLWithPath: path))
            print("DOUBLE_MIDPOINT links=\(links) rate=\(rate) completed=\(completed)")
        }
    }
}

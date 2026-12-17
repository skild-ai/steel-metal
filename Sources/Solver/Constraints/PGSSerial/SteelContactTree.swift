// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

// The direct kernel uses fixed articulation windows per world. Irregular
// layouts retain the ordinary solver, whose row blocks carry global indices.
func steelSupportsContactTreeLayout(_ model: SteelModel) -> Bool {
    guard model.worldCount > 0, model.articulationCount > 0,
        model.articulationCount % model.worldCount == 0,
        !model.bodyMotionParameters.contains(where: { $0.w != 0 })
    else { return false }
    let width = model.articulationCount / model.worldCount
    var free = 0
    for art in 0..<model.articulationCount {
        guard model.articulationWorld[art] == art / width else { return false }
        if model.articulationDofCount[art] == 6 && model.articulationRootIsFree[art] != 0 { free += 1 }
    }
    return free >= 2 * model.worldCount
}

// A full sticking patch between rigid six-DOF response owners is an invertible
// relative-twist constraint. An anchored contact tree therefore admits a direct
// velocity/reaction solve in linear work. Publish only components whose complete
// pressure/friction wrench and numerical response checks pass. Cycles, sliding,
// articulated endpoints and authored compliance retain the normal PGS path.
private struct SteelContactTree {
    let cpu: SteelCPUSolver
    let world: Int
    let dt: Float
    struct Edge {
        let row: Int
        let nodes: [Int]
        let J: [[Double]]
        let inactive: Bool
    }

    private func product(_ a: [Double], _ x: [Double], transpose: Bool = false) -> [Double] {
        var result = Array(repeating: Double(0), count: 6)
        for i in 0..<6 {
            for j in 0..<6 {
                let index = transpose ? j * 6 + i : i * 6 + j
                result[i] += a[index] * x[j]
            }
        }
        return result
    }
    // A patch endpoint maps COM translation/rotation to three contact linear
    // and three angular components. Its two diagonal 3x3 blocks are signed
    // orthogonal bases; the upper-right block carries the lever arm.
    private func inverse(_ a: [Double], _ b: [Double], transpose: Bool = false) -> [Double] {
        var x = [Double](repeating: 0, count: 6)
        if transpose {
            for i in 0..<3 { for d in 0..<3 { x[i] += a[i * 6 + d] * b[d] } }
            for i in 0..<3 {
                for d in 0..<3 {
                    var value = b[d + 3]
                    for k in 0..<3 { value -= a[k * 6 + d + 3] * x[k] }
                    x[i + 3] += a[(i + 3) * 6 + d + 3] * value
                }
            }
        } else {
            for d in 0..<3 { for i in 0..<3 { x[d + 3] += a[(i + 3) * 6 + d + 3] * b[i + 3] } }
            for d in 0..<3 {
                for i in 0..<3 {
                    var value = b[i]
                    for k in 0..<3 { value -= a[i * 6 + k + 3] * x[k + 3] }
                    x[d] += a[i * 6 + d] * value
                }
            }
        }
        return x
    }

    private func feasible(_ cpu: SteelCPUSolver, row: Int, lambda: [Double]) -> Bool {
        let r = cpu.rows[world], N = lambda[0]
        guard lambda.allSatisfy(\.isFinite) else { return false }
        guard N > 0 else { return lambda.allSatisfy { abs($0) < 1e-10 } }
        var vertices: [SIMD2<Float>]
        if r.type[row + 3] == .patchMoment {
            let x = r.mu[row + 4], y = r.mu[row + 3]
            vertices = [SIMD2(-x, -y), SIMD2(x, -y), SIMD2(x, y), SIMD2(-x, y)]
        } else {
            vertices = (0..<Int(r.patchSupportCount[row])).map { r.patchSupport[row * 8 + $0] }
        }
        guard vertices.count >= 3 else { return false }
        let cop = SIMD2(Float(-lambda[4] / N), Float(lambda[3] / N))
        guard let weights = steelContactPressure(points: vertices, center: cop) else { return false }
        let center = zip(vertices, weights).reduce(SIMD2<Float>.zero) { $0 + $1.0 * $1.1 }
        let radius = vertices.map(length).max() ?? 0
        guard length(center - cop) <= max(radius * 2e-5, 1e-9) else { return false }
        let tangent = SIMD2(Float(lambda[1] / N), Float(lambda[2] / N))
        let variance = zip(vertices, weights).reduce(Float(0)) { $0 + length_squared($1.0 - center) * $1.1 }
        let extra = Float(lambda[5] / N) - (center.x * tangent.y - center.y * tangent.x)
        guard variance > 0 || abs(extra) < 1e-9 else { return false }
        let spin = variance > 0 ? extra / variance : 0
        for (p, w) in zip(vertices, weights) where w > 0 {
            let d = p - center
            if length(tangent + spin * SIMD2(-d.y, d.x)) > r.mu[row + 1] * (1 + 2e-5) { return false }
        }
        return true
    }

    func solve(unbiased: Bool) -> Set<Int> {
        let model = cpu.model, r = cpu.rows[world], n = model.articulationCount / model.worldCount, boundary = n
        let artBase = world * n
        // Contact trees solve the exact zero-compliance kinematic tree equality J*v + rhs = 0.
        // Nonzero contactRegularization adds normal compliance alpha * lambda_n, so regularized
        // contacts fall back to PGS to preserve authored softness (reported via activeFeatures).
        guard cpu.options.frictionEnabled,
            cpu.options.contactRegularization == 0, r.count > 0
        else { return [] }
        let rhs = unbiased ? r.rhsUnbiased : r.rhs
        let owners = Dictionary(
            uniqueKeysWithValues: (0..<n).filter { model.articulationDofCount[artBase + $0] > 0 }
                .map { (Int(model.articulationDofStart[artBase + $0]), $0) })
        var edges: [Edge] = [], adj = Array(repeating: [Int](), count: n + 1),
            blocked = Array(repeating: false, count: n)
        var row = 0
        while row < r.count {
            let full =
                r.type[row] == .contact && row + 5 < r.count
                && r.type[row + 1] == .friction && r.type[row + 2] == .friction
                && (r.type[row + 3] == .patchMoment || r.type[row + 3] == .patchTipping)
                && (1...5).allSatisfy { r.parent[row + $0] == row }
            let inactive =
                !full && r.type[row] == .contact && row + 2 < r.count
                && r.type[row + 1] == .friction && r.type[row + 2] == .friction
                && r.parent[row + 1] == row && r.parent[row + 2] == row
                && r.phi[row] > SteelOptions.contactEndGapSlop
                && r.contactFlags[row] & SteelCPUSolver.contactImpact == 0
                && (0..<3).allSatisfy { r.lambda[row + $0] == 0 }
                && rhs[row] + cpu.rowDotVelocity(world, row, cpu.vHat) > 0
            // A feasible final impulse alone does not certify a kinetic
            // stop/restart phase with distinct static and dynamic materials.
            var nodes = [Int](), blocks = [[Double]](),
                valid =
                    (full
                        && r.contactFlags[row + 2] & SteelCPUSolver.contactStartedSliding == 0) || inactive
            for side in 0..<2 {
                let start = Int(r.blockStart[row][side]), width = Int(r.blockWidth[row][side])
                if width == 0 {
                    nodes.append(boundary)
                    blocks.append(Array(repeating: 0, count: 36))
                    continue
                }
                guard let owner = owners[start] else { return [] }
                nodes.append(owner)
                if inactive {
                    blocks.append(Array(repeating: 0, count: 36))
                    continue
                }
                if !full || width != 6 || model.articulationRootIsFree[artBase + owner] == 0 {
                    valid = false
                    continue
                }
                let J = (0..<36).map { Double(r.J[(row + $0 / 6) * cpu.rowStride + side * cpu.blockDofs + $0 % 6]) }
                blocks.append(J)
                for i in 0..<6 {
                    var e = Array(repeating: Double(0), count: 6)
                    e[i] = 1
                    if !zip(product(J, inverse(J, e)), e).allSatisfy({ abs($0 - $1) < 2e-5 }) { valid = false }
                }
            }
            if !valid || nodes[0] == nodes[1] {
                for node in nodes where node != boundary { blocked[node] = true }
            } else {
                for node in nodes { adj[node].append(edges.count) }
                edges.append(Edge(row: row, nodes: nodes, J: blocks, inactive: inactive))
            }
            row += full ? 6 : (inactive ? 3 : 1)
        }
        var visited = Array(repeating: false, count: n),
            v = Array(repeating: Array(repeating: Double(0), count: 6), count: n + 1)
        var lambda = Array(repeating: Float(0), count: r.count)
        var accepted = Set<Int>()
        var required = Array(repeating: Array(repeating: Double(0), count: 6), count: n + 1)
        var released = Array(repeating: false, count: n), component = Array(repeating: -1, count: n)
        for anchor in adj[boundary] where !edges[anchor].inactive {
            let rootSide = edges[anchor].nodes[0] == boundary ? 1 : 0, root = edges[anchor].nodes[rootSide]
            if visited[root] { continue }
            var order = [(edge: anchor, child: root, side: rootSide, parent: boundary)], valid = true, cursor = 0
            visited[root] = true
            component[root] = root
            while cursor < order.count {
                let item = order[cursor]
                cursor += 1
                if blocked[item.child] { valid = false }
                for id in adj[item.child] where id != item.edge && !edges[id].inactive {
                    let edge = edges[id], side = edge.nodes[0] == item.child ? 1 : 0, child = edge.nodes[side]
                    if child == boundary || visited[child] {
                        valid = false
                        continue
                    }
                    visited[child] = true
                    component[child] = root
                    order.append((id, child, side, item.child))
                }
            }
            // An omitted candidate may only join members of this solved
            // component or its static boundary. Otherwise later PGS work
            // could change that neighbor and invalidate the certificate.
            for item in order {
                for id in adj[item.child] where edges[id].inactive {
                    for node in edges[id].nodes where node != boundary {
                        if component[node] != root { valid = false }
                    }
                }
            }
            if !valid { continue }
            for item in order {
                let e = edges[item.edge], up = product(e.J[1 - item.side], v[item.parent])
                v[item.child] = inverse(e.J[item.side], (0..<6).map { -Double(rhs[e.row + $0]) - up[$0] })
            }
            for item in order {
                let art = item.child, start = Int(model.articulationDofStart[artBase + art]),
                    L = cpu.L[artBase + art].map(Double.init)
                let delta = (0..<6).map { v[art][$0] - Double(cpu.vHat[start + $0]) }
                required[art] = product(L, product(L, delta, transpose: true))
            }
            for item in order.reversed() {
                let e = edges[item.edge], force = inverse(e.J[item.side], required[item.child], transpose: true)
                if force[0] < 0
                    && adj[item.child].allSatisfy({ id in
                        if id == item.edge || edges[id].inactive { return true }
                        let child = edges[id].nodes[0] == item.child ? edges[id].nodes[1] : edges[id].nodes[0]
                        return child != boundary && released[child]
                    })
                {
                    // An outward-driven leaf needs no pulling reaction.
                    // Remove its old entire wrench and recheck separation
                    // after all ancestors have their final candidate motion.
                    released[item.child] = true
                    let start = Int(model.articulationDofStart[artBase + item.child])
                    v[item.child] = (0..<6).map { Double(cpu.vHat[start + $0]) }
                    for k in 0..<6 { lambda[e.row + k] = 0 }
                    continue
                }
                if !feasible(cpu, row: e.row, lambda: force) {
                    valid = false
                    break
                }
                for k in 0..<6 { lambda[e.row + k] = Float(force[k]) }
                let parentForce = product(e.J[1 - item.side], force, transpose: true)
                for k in 0..<6 { required[item.parent][k] -= parentForce[k] }
            }
            if !valid { continue }
            // Independently check the Float impulse against the inverse mass
            // response. Retain the direct velocity to avoid cancellation.
            for item in order {
                let art = item.child, start = Int(model.articulationDofStart[artBase + art])
                var realized = (0..<6).map { cpu.vHat[start + $0] }
                for id in adj[art] where !edges[id].inactive {
                    let e = edges[id], side = e.nodes[0] == art ? 0 : 1
                    for k in 0..<6 {
                        for d in 0..<6 {
                            realized[d] +=
                                r.Y[(e.row + k) * cpu.rowStride + side * cpu.blockDofs + d] * lambda[e.row + k]
                        }
                    }
                }
                required[art] = realized.map(Double.init)
            }
            // Bound the impulse/velocity discrepancy at any support witness,
            // in metres over this substep. Angular rows acquire the patch's
            // actual lever arm; metres/second and radians/second are not
            // compared against one shared dimensionless tolerance.
            for item in order {
                let e = edges[item.edge]
                var residual = (0..<6).map { Double(rhs[e.row + $0]) }
                for side in 0..<2 where e.nodes[side] != boundary {
                    let response = product(e.J[side], required[e.nodes[side]])
                    for d in 0..<6 { residual[d] += response[d] }
                }
                let radius: Float
                if r.type[e.row + 3] == .patchMoment {
                    radius = length(SIMD2(r.mu[e.row + 3], r.mu[e.row + 4]))
                } else {
                    radius =
                        (0..<Int(r.patchSupportCount[e.row])).map {
                            length(r.patchSupport[e.row * 8 + $0])
                        }.max() ?? 0
                }
                if released[item.child] {
                    var vertices: [SIMD2<Float>]
                    if r.type[e.row + 3] == .patchMoment {
                        let x = r.mu[e.row + 4], y = r.mu[e.row + 3]
                        vertices = [SIMD2(-x, -y), SIMD2(x, -y), SIMD2(x, y), SIMD2(-x, y)]
                    } else {
                        vertices = (0..<Int(r.patchSupportCount[e.row])).map { r.patchSupport[e.row * 8 + $0] }
                    }
                    for p in vertices {
                        let speed = residual[0] + Double(p.y) * residual[3] - Double(p.x) * residual[4]
                        if !speed.isFinite || speed * Double(dt) < -Double(SteelOptions.contactEndGapSlop) * 0.25 {
                            valid = false
                        }
                    }
                    continue
                }
                let linear = length(SIMD3(residual[0], residual[1], residual[2]))
                let angular = length(SIMD3(residual[3], residual[4], residual[5]))
                let error = (linear + Double(radius) * angular) * Double(dt)
                if !error.isFinite || error > Double(SteelOptions.contactEndGapSlop) * 0.25 { valid = false }
            }
            for item in order {
                for id in adj[item.child] where edges[id].inactive {
                    let e = edges[id]
                    var speed = Double(rhs[e.row])
                    for side in 0..<2 where e.nodes[side] != boundary {
                        for d in 0..<Int(r.blockWidth[e.row][side]) {
                            speed += Double(r.J[e.row * cpu.rowStride + side * cpu.blockDofs + d]) * v[e.nodes[side]][d]
                        }
                    }
                    if !speed.isFinite || speed * Double(dt) < -Double(SteelOptions.contactEndGapSlop) * 0.25 {
                        valid = false
                    }
                }
            }
            if !valid { continue }
            for item in order {
                let e = edges[item.edge], start = Int(model.articulationDofStart[artBase + item.child])
                for d in 0..<6 {
                    r.lambda[e.row + d] = lambda[e.row + d]
                    cpu.vOut[start + d] = Float(v[item.child][d])
                }
                accepted.formUnion(e.row..<e.row + 6)
                for id in adj[item.child] where edges[id].inactive {
                    accepted.formUnion(edges[id].row..<edges[id].row + 3)
                }
            }
        }
        return accepted
    }

}

extension SteelCPUSolver {
    @discardableResult
    func solveContactTrees(world: Int, unbiased: Bool, dt: Float) -> Set<Int> {
        guard contactTreeLayoutSupported,
            options.iterationBudget.positionIterations > 0,
            options.sanitizedContactRegularization == 0,
            usesPatchWrenches, options.frictionEnabled
        else { return [] }
        return SteelContactTree(cpu: self, world: world, dt: dt).solve(unbiased: unbiased)
    }
}

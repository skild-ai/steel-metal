// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Accelerate
import Scene
import simd

extension SteelCPUSolver {
    /// Assemble the unregularized kinetic metric in Double precision. A loaded
    /// mass matrix changes the free-flight equations in a configuration-dependent
    /// way, so the nonlinear scalar drift must use the physical metric.
    func factorizePhysicalMass(worlds: Set<Int>? = nil) {
        struct Inertia {
            var mass: Double
            var center: SIMD3<Double>
            var rotation: simd_double3x3
            mutating func add(_ other: Inertia) {
                let total = mass + other.mass
                let delta = other.center - center
                if total > 0 {
                    let weight = mass * other.mass / total
                    rotation +=
                        other.rotation + weight
                        * (simd_double3x3(diagonal: SIMD3(repeating: simd_dot(delta, delta)))
                            - simd_double3x3(columns: (delta * delta.x, delta * delta.y, delta * delta.z)))
                    center += delta * (other.mass / total)
                } else {
                    rotation += other.rotation
                }
                mass = total
            }
        }
        var composite = bodyIs.map { inertia in
            Inertia(
                mass: Double(inertia.mass), center: SIMD3<Double>(inertia.center),
                rotation: simd_double3x3(
                    columns: (
                        SIMD3<Double>(inertia.rotational.columns.0),
                        SIMD3<Double>(inertia.rotational.columns.1), SIMD3<Double>(inertia.rotational.columns.2)
                    )))
        }
        if preciseFactors.count != model.articulationCount {
            preciseFactors = Array(repeating: [], count: model.articulationCount)
        }
        for art in 0..<model.articulationCount {
            guard scalarDriftArts[art], worlds?.contains(Int(model.articulationWorld[art])) ?? true else { continue }
            let n = Int(model.articulationDofCount[art])
            let base = Int(model.articulationDofStart[art])
            let start = Int(model.articulationJointStart[art])
            let end = Int(model.articulationJointStart[art + 1])
            var matrix = [Double](repeating: 0, count: n * n)
            for j in stride(from: end - 1, through: start, by: -1) {
                let a = Int(model.jointAncestor[j])
                if a >= 0 {
                    let value = composite[Int(model.jointChild[j])]
                    composite[Int(model.jointChild[a])].add(value)
                }
            }
            for j in start..<end {
                let inertia = composite[Int(model.jointChild[j])]
                for di in Int(model.jointQdStart[j])..<Int(model.jointQdStart[j + 1]) {
                    let angular = SIMD3<Double>(jointS[di].ang)
                    let linear = SIMD3<Double>(jointS[di].lin) + simd_cross(angular, inertia.center)
                    let force = inertia.mass * linear, torque = inertia.rotation * angular
                    var a = j
                    while a >= 0 {
                        for dj in Int(model.jointQdStart[a])..<Int(model.jointQdStart[a + 1]) {
                            let w = SIMD3<Double>(jointS[dj].ang)
                            let v = SIMD3<Double>(jointS[dj].lin) + simd_cross(w, inertia.center)
                            let value = simd_dot(v, force) + simd_dot(w, torque)
                            matrix[(di - base) * n + dj - base] = value
                            matrix[(dj - base) * n + di - base] = value
                        }
                        a = Int(model.jointAncestor[a])
                    }
                }
            }
            for i in 0..<n { matrix[i * n + i] += Double(model.armature[base + i] + driveK[base + i]) }
            var factor = matrix
            // LAPACK column-major upper storage is our row-major lower triangle.
            var size = __CLPK_integer(n), triangle: Int8 = 85, info: __CLPK_integer = 0
            var leading = size
            if n > 0 { dpotrf_(&triangle, &size, &factor, &leading, &info) }
            if info != 0 {
                factor = [Double](repeating: 0, count: n * n)
                for j in 0..<n {
                    var pivot = matrix[j * n + j]
                    for k in 0..<j { pivot -= factor[j * n + k] * factor[j * n + k] }
                    factor[j * n + j] = max(pivot, 1e-14 * max(matrix[j * n + j], 1e-20)).squareRoot()
                    for i in (j + 1)..<n {
                        var v = matrix[i * n + j]
                        for k in 0..<j { v -= factor[i * n + k] * factor[j * n + k] }
                        factor[i * n + j] = v / factor[j * n + j]
                    }
                }
            }
            for i in 0..<n { for j in (i + 1)..<n { factor[i * n + j] = 0 } }
            preciseFactors[art] = factor
            L[art] = factor.map(Float.init)
        }
    }
    func solvePhysicalMassDouble(art: Int, values: inout [Double], base: Int, count: Int) {
        guard count > 0 else { return }
        var size = __CLPK_integer(count), one: __CLPK_integer = 1
        var triangle: Int8 = 85, info: __CLPK_integer = 0
        var leading = size, rhsLeading = size
        values.withUnsafeMutableBufferPointer { rhs in
            _ = preciseFactors[art].withUnsafeBufferPointer { factor in
                dpotrs_(
                    &triangle, &size, &one, UnsafeMutablePointer(mutating: factor.baseAddress!),
                    &leading, rhs.baseAddress! + base, &rhsLeading, &info)
            }
        }
        if info != 0 { for i in base..<base + count { values[i] = .nan } }
    }

    func solvePhysicalMass(art: Int, values: UnsafeMutablePointer<Float>, base: Int, count: Int) {
        var rhs = (0..<count).map { Double(values[base + $0]) }
        solvePhysicalMassDouble(art: art, values: &rhs, base: 0, count: count)
        for i in 0..<count { values[base + i] = Float(rhs[i]) }
    }
}

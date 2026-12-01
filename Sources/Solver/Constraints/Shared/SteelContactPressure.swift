// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

/// Nonnegative pressure coordinates on up to eight witnesses. The support
/// center is projected to their actual convex hull; no bounding rectangle is
/// substituted. A fan from the mean hull vertex distributes the center's
/// weight uniformly, giving continuous, piecewise-linear coordinates.
/// Coordinates are normalized before hull predicates, independently of units.
/// `relativeToCentroid` interprets `center` as an offset from the current
/// support area centroid, the origin used by the compressed patch wrench.
func steelContactPressure(points: [SIMD2<Float>], center: SIMD2<Float>, relativeToCentroid: Bool = false) -> [Float]? {
    guard !points.isEmpty, points.count <= SteelWarmLayout.contactsPerPair,
        points.allSatisfy({ $0.x.isFinite && $0.y.isFinite }),
        center.x.isFinite, center.y.isFinite
    else { return nil }
    let origin = points.reduce(.zero, +) / Float(points.count)
    let radius = points.map { length($0 - origin) }.max()!
    guard radius.isFinite else { return nil }
    if radius <= 1e-20 { return Array(repeating: 1 / Float(points.count), count: points.count) }
    let coordinates = points.map { ($0 - origin) / radius }
    var sorted = coordinates
    var hull = Array(repeating: SIMD2<Float>.zero, count: points.count * 2)
    let support = sorted.withUnsafeMutableBufferPointer { input in
        hull.withUnsafeMutableBufferPointer {
            steelBuildSupportHull(points: input, count: points.count, hull: $0)
        }
    }
    let count = support.count
    guard count > 0 else { return nil }
    let target = hull.withUnsafeBufferPointer {
        steelProjectToSupport(
            relativeToCentroid
                ? support.centroid + center / radius
                : (center - origin) / radius, vertices: $0.baseAddress!, count: count)
    }
    let indices = (0..<count).map { vertex in
        coordinates.indices.min {
            length_squared(coordinates[$0] - hull[vertex])
                < length_squared(coordinates[$1] - hull[vertex])
        }!
    }
    var weights = Array(repeating: Float(0), count: points.count)
    if count == 1 {
        weights[indices[0]] = 1
        return weights
    }
    if count == 2 {
        let edge = hull[1] - hull[0]
        let t = min(max(dot(target - hull[0], edge) / length_squared(edge), 0), 1)
        weights[indices[0]] = 1 - t
        weights[indices[1]] = t
        return weights
    }
    let mean = hull.prefix(count).reduce(.zero, +) / Float(count)
    func cross2(_ a: SIMD2<Float>, _ b: SIMD2<Float>) -> Float { a.x * b.y - a.y * b.x }
    for edge in 0..<count {
        let next = (edge + 1) % count, a = hull[edge] - mean, b = hull[next] - mean, p = target - mean
        let area = cross2(a, b)
        guard area > 1e-8 else { continue }
        let wb = cross2(p, b) / area, wc = cross2(a, p) / area, wa = 1 - wb - wc
        guard min(wa, min(wb, wc)) >= -2e-5 else { continue }
        let positive = simd_max(SIMD3(wa, wb, wc), .zero)
        let value = positive / (positive.x + positive.y + positive.z)
        for vertex in indices { weights[vertex] += value.x / Float(count) }
        weights[indices[edge]] += value.y
        weights[indices[next]] += value.z
        return weights
    }
    return nil
}

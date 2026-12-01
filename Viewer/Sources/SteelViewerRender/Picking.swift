// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import SteelCore

/// A body under the pointer.
public struct PickHit: Equatable {
    public var world: Int
    /// Per-world body index.
    public var body: Int
    /// The hit point in the simulation frame (world offset removed).
    public var point: SIMD3<Float>
    /// Distance along the ray.
    public var distance: Float
}

extension VisualScene {
    /// The nearest body-attached shape hit by the ray `origin + t * direction` (display frame)
    /// whose body `accepts(world, body)`, with `poses` world-major in solver order and `offsets`
    /// the worlds' display offsets. Shapes of other bodies and world-fixed shapes neither count
    /// nor hide what is behind them, as in the WebGPU viewer, which skips undraggable hits.
    /// Boxes, spheres, capsules and meshes are hit exactly; tori by sphere tracing their distance.
    public func pick(
        origin: SIMD3<Float>, direction: SIMD3<Float>, poses: [Transform], offsets: [SIMD3<Float>],
        accepts: (_ world: Int, _ body: Int) -> Bool
    ) -> PickHit? {
        let direction = simd_normalize(direction)
        var best: PickHit?
        for (world, offset) in offsets.enumerated() {
            let rayOrigin = origin - offset
            for shape in shapes {
                guard case .body(let body) = shape.attachment, poses.indices.contains(world * bodiesPerWorld + body),
                    accepts(world, body)
                else { continue }
                let frame = (poses[world * bodiesPerWorld + body] * shape.transform).inverse
                let o = frame.point(rayOrigin), d = frame.vector(direction)
                guard let t = shape.geometry.intersect(origin: o, direction: d), t < (best?.distance ?? .infinity)
                else { continue }
                best = PickHit(world: world, body: body, point: rayOrigin + t * direction, distance: t)
            }
        }
        return best
    }
}

extension VisualGeometry {
    /// Distance along a unit ray (in the shape frame) to the shape, or nil. A ray starting inside
    /// a solid hits it at once (distance 0).
    func intersect(origin o: SIMD3<Float>, direction d: SIMD3<Float>) -> Float? {
        switch self {
        case .box(let size):
            let half = size / 2
            var near = -Float.infinity, far = Float.infinity
            for axis in 0..<3 {
                if abs(d[axis]) < 1e-9 {
                    guard abs(o[axis]) <= half[axis] else { return nil }
                    continue
                }
                let a = (-half[axis] - o[axis]) / d[axis], b = (half[axis] - o[axis]) / d[axis]
                near = max(near, min(a, b))
                far = min(far, max(a, b))
            }
            return near <= far && far >= 0 ? max(near, 0) : nil
        case .sphere(let radius):
            return Self.sphere(center: .zero, radius: radius, origin: o, direction: d)
        case .capsule(let length, let radius):
            // The point of the axis segment closest to the ray, then that sphere.
            let w = o, b = simd_dot(d, SIMD3(0, 0, 1)), denominator = 1 - b * b
            let s = denominator > 1e-9 ? (simd_dot(w, SIMD3(0, 0, 1)) - b * simd_dot(d, w)) / denominator : 0
            let z = min(max(s, -length / 2), length / 2)
            return Self.sphere(center: SIMD3(0, 0, z), radius: radius, origin: o, direction: d)
        case .torus(let major, let minor):
            return Self.torus(major: major, minor: minor, origin: o, direction: d)
        case .mesh(let vertices, let triangles, _):
            guard Self.sphere(center: .zero, radius: boundingRadius, origin: o, direction: d) != nil else { return nil }
            var nearest: Float?
            for triangle in triangles {
                let t = Self.triangle(
                    vertices[Int(triangle.x)], vertices[Int(triangle.y)], vertices[Int(triangle.z)],
                    origin: o, direction: d)
                if let t, t < (nearest ?? .infinity) { nearest = t }
            }
            return nearest
        }
    }

    private static func sphere(
        center: SIMD3<Float>, radius: Float, origin: SIMD3<Float>, direction: SIMD3<Float>
    ) -> Float? {
        let m = origin - center
        let b = simd_dot(m, direction), c = simd_dot(m, m) - radius * radius
        let discriminant = b * b - c
        guard discriminant >= 0 else { return nil }
        let t = -b - discriminant.squareRoot()
        if t >= 0 { return t }
        return c <= 0 ? 0 : nil
    }

    /// Möller–Trumbore, both faces: visual meshes are not always closed or consistently wound.
    private static func triangle(
        _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>,
        origin: SIMD3<Float>, direction: SIMD3<Float>
    ) -> Float? {
        let e1 = b - a, e2 = c - a
        let p = simd_cross(direction, e2)
        let determinant = simd_dot(e1, p)
        guard abs(determinant) > 1e-12 else { return nil }
        let inverse = 1 / determinant
        let s = origin - a
        let u = simd_dot(s, p) * inverse
        guard u >= 0, u <= 1 else { return nil }
        let q = simd_cross(s, e1)
        let v = simd_dot(direction, q) * inverse
        guard v >= 0, u + v <= 1 else { return nil }
        let t = simd_dot(e2, q) * inverse
        return t >= 0 ? t : nil
    }

    /// Sphere tracing of the torus's exact distance function (the torus in the xy plane), from
    /// where the ray enters its bounding sphere until it leaves it.
    private static func torus(major: Float, minor: Float, origin: SIMD3<Float>, direction: SIMD3<Float>) -> Float? {
        let bound = major + minor
        let b = simd_dot(origin, direction), c = simd_dot(origin, origin) - bound * bound
        let discriminant = b * b - c
        guard discriminant >= 0 else { return nil }
        let exit = -b + discriminant.squareRoot()
        guard exit >= 0 else { return nil }
        var t = max(-b - discriminant.squareRoot(), 0)
        let tolerance = max(minor, 1e-4) * 1e-3
        for _ in 0..<256 {
            let p = origin + t * direction
            let distance = simd_length(SIMD2(simd_length(SIMD2(p.x, p.y)) - major, p.z)) - minor
            if distance < tolerance { return t }
            t += distance
            if t > exit { return nil }
        }
        return nil
    }
}

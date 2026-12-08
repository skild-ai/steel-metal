// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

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
    /// Boxes, spheres, capsules and meshes are hit exactly.
    public func pick(
        origin: SIMD3<Float>, direction: SIMD3<Float>, poses: [Transform], offsets: [SIMD3<Float>],
        accepts: (_ world: Int, _ body: Int) -> Bool
    ) -> PickHit? {
        guard let hit = pickShape(origin: origin, direction: direction, poses: poses, offsets: offsets, accepts: {
            guard case .body(let body) = $1.attachment else { return false }
            return accepts($0, body)
        }), case .body(let body) = shapes[hit.index].attachment else { return nil }
        return PickHit(world: hit.world, body: body, point: hit.point, distance: hit.distance)
    }

    /// Frontmost displayed shape, including fixed meshes. The point is in its world's coordinates.
    public func pickShape(
        origin: SIMD3<Float>, direction: SIMD3<Float>, poses: [Transform], offsets: [SIMD3<Float>],
        accepts: (Int, VisualShape) -> Bool = { _, _ in true }
    ) -> (world: Int, index: Int, point: SIMD3<Float>, distance: Float)? {
        let direction = simd_normalize(direction)
        var best: (world: Int, index: Int, point: SIMD3<Float>, distance: Float)?
        for (world, offset) in offsets.enumerated() {
            let rayOrigin = origin - offset
            for (index, shape) in shapes.enumerated() where accepts(world, shape) {
                var transform = shape.transform
                if case .body(let body) = shape.attachment {
                    let pose = world * bodiesPerWorld + body
                    guard poses.indices.contains(pose) else { continue }
                    transform = poses[pose] * transform
                }
                let frame = transform.inverse
                let o = frame.point(rayOrigin), d = frame.vector(direction)
                guard let t = shape.geometry.intersect(origin: o, direction: d), t < (best?.distance ?? .infinity)
                else { continue }
                best = (world, index, rayOrigin + t * direction, t)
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

}

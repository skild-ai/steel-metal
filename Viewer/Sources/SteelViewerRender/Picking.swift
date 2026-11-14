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
    /// The nearest body-attached shape hit by the ray `origin + t * direction` (display frame), with
    /// `poses` world-major in solver order and `offsets` the worlds' display offsets. Boxes and
    /// spheres are hit exactly, capsules as swept spheres, tori and meshes by their bounding sphere.
    public func pick(origin: SIMD3<Float>, direction: SIMD3<Float>, poses: [Transform],
                     offsets: [SIMD3<Float>]) -> PickHit? {
        let direction = simd_normalize(direction)
        var best: PickHit?
        for (world, offset) in offsets.enumerated() {
            let rayOrigin = origin - offset
            for shape in shapes {
                guard case .body(let body) = shape.attachment, poses.indices.contains(world * bodiesPerWorld + body) else { continue }
                let frame = (poses[world * bodiesPerWorld + body] * shape.transform).inverse
                let o = frame.point(rayOrigin), d = frame.vector(direction)
                guard let t = shape.geometry.intersect(origin: o, direction: d), t < (best?.distance ?? .infinity) else { continue }
                best = PickHit(world: world, body: body, point: rayOrigin + t * direction, distance: t)
            }
        }
        return best
    }
}

extension VisualGeometry {
    /// Distance along a unit ray (in the shape frame) to the shape, or nil.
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
        case .torus, .mesh:
            return Self.sphere(center: .zero, radius: boundingRadius, origin: o, direction: d)
        }
    }

    private static func sphere(center: SIMD3<Float>, radius: Float, origin: SIMD3<Float>, direction: SIMD3<Float>) -> Float? {
        let m = origin - center
        let b = simd_dot(m, direction), c = simd_dot(m, m) - radius * radius
        let discriminant = b * b - c
        guard discriminant >= 0 else { return nil }
        let t = -b - discriminant.squareRoot()
        if t >= 0 { return t }
        return c <= 0 ? 0 : nil
    }
}

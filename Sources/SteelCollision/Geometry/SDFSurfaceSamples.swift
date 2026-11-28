import simd
import SteelCore

/// Samples for the non-mesh side of a mesh collision. Sphere and capsule
/// witnesses lie on the swept core and use the analytic radius.
func sdfPrimitiveSamples(_ shape: BodyShape, size: F3) -> [F3] {
    switch shape {
    case .sphere:
        return [.zero]
    case .capsule:
        return (0...8).map { F3(0, 0, (Float($0) / 8 - 0.5) * size.x) }
    case .box:
        let half = 0.5 * size
        var points: [F3] = []
        for z in -2...2 {
            for y in -2...2 {
                for x in -2...2 where max(abs(x), abs(y), abs(z)) == 2 {
                    points.append(0.5 * half * F3(Float(x), Float(y), Float(z)))
                }
            }
        }
        return points
    case .torus:
        return (0..<24).flatMap { ring in
            let a = Float(ring) * (.pi / 12)
            return (0..<12).map { arc in
                let b = Float(arc) * (.pi / 6)
                let radius = size.x + size.y * cosf(b)
                return F3(radius * cosf(a), radius * sinf(a), size.y * sinf(b))
            }
        }
    case .cylinder, .cone, .ellipsoid:
        var points = [shape.curvedSupport(direction: F3(0, 0, 1), size: size),
                      shape.curvedSupport(direction: F3(0, 0, -1), size: size)]
        for ring in -3...3 {
            let pitch = Float(ring) * (.pi / 8)
            for step in 0..<24 {
                let yaw = Float(step) * (.pi / 12)
                let direction = F3(cosf(pitch) * cosf(yaw), cosf(pitch) * sinf(yaw), sinf(pitch))
                points.append(shape.curvedSupport(direction: direction, size: size))
            }
        }
        return points
    }
}

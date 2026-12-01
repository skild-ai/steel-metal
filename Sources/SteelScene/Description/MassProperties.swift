// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import SteelCore

/// Mass properties of solids at unit density: volume, centroid, and the inertia tensor about the
/// centroid (row-major 3x3, kg m^2 per kg/m^3). Multiply the inertia by the density (or by
/// `mass / volume`) for a body.
public enum MassProperties {
    /// A closed, consistently wound triangle mesh, by signed tetrahedra from the origin
    /// (Tonon 2004 / Eberly's polyhedral mass properties). An open or inside-out mesh gives a
    /// negative or meaningless volume; callers check `volume > 0`.
    public static func of(
        vertices: [SIMD3<Double>], triangles: [SIMD3<UInt32>]
    )
        -> (volume: Double, centroid: SIMD3<Double>, inertia: [Double])
    {
        var volume = 0.0
        var first = SIMD3<Double>.zero
        // Second moments about the origin: integrals of x^2, y^2, z^2, xy, yz, zx.
        var xx = 0.0, yy = 0.0, zz = 0.0, xy = 0.0, yz = 0.0, zx = 0.0
        for t in triangles {
            guard Int(t.x) < vertices.count, Int(t.y) < vertices.count, Int(t.z) < vertices.count else { continue }
            let a = vertices[Int(t.x)], b = vertices[Int(t.y)], c = vertices[Int(t.z)]
            let v = simd_dot(a, simd_cross(b, c)) / 6
            volume += v
            first += v * (a + b + c) / 4
            func second(_ i: Int, _ j: Int) -> Double {
                v / 20
                    * (2 * (a[i] * a[j] + b[i] * b[j] + c[i] * c[j])
                        + a[i] * b[j] + a[j] * b[i] + a[i] * c[j] + a[j] * c[i] + b[i] * c[j] + b[j] * c[i])
            }
            xx += second(0, 0)
            yy += second(1, 1)
            zz += second(2, 2)
            xy += second(0, 1)
            yz += second(1, 2)
            zx += second(2, 0)
        }
        guard volume != 0 else { return (0, .zero, [Double](repeating: 0, count: 9)) }
        let c = first / volume
        // Shift the second moments to the centroid.
        xx -= volume * c.x * c.x
        yy -= volume * c.y * c.y
        zz -= volume * c.z * c.z
        xy -= volume * c.x * c.y
        yz -= volume * c.y * c.z
        zx -= volume * c.z * c.x
        let inertia = [
            yy + zz, -xy, -zx,
            -xy, xx + zz, -yz,
            -zx, -yz, xx + yy,
        ]
        return (volume, c, inertia)
    }

    /// A primitive shape, centred on its frame (a cone's centroid is a quarter of the height above
    /// its base: returned in `centroid`). Planes and hulls: use `of(vertices:triangles:)`.
    public static func of(
        _ geometry: SceneDescription.Geometry
    ) -> (volume: Double, centroid: SIMD3<Double>, inertia: [Double])? {
        func diagonal(_ d: SIMD3<Double>) -> [Double] { [d.x, 0, 0, 0, d.y, 0, 0, 0, d.z] }
        switch geometry {
        case .sphere(let r):
            let v = 4.0 / 3 * .pi * r * r * r
            return (v, .zero, diagonal(SIMD3(repeating: 0.4 * v * r * r)))
        case .box(let h):
            let v = 8 * h.x * h.y * h.z
            let s = 4 * h * h
            return (v, .zero, diagonal(v / 12 * SIMD3(s.y + s.z, s.x + s.z, s.x + s.y)))
        case let .cylinder(r, h, b):
            let m = BodyShape.cylinder.curvedMassProperties(size: SIMD3(r, h, b))
            return (m.volume, .zero, diagonal(m.inertia))
        case let .ellipsoid(r):
            let m = BodyShape.ellipsoid.curvedMassProperties(size: r)
            return (m.volume, .zero, diagonal(m.inertia))
        case let .capsule(r, h):
            // Cylinder plus two hemispheres, each hemisphere's inertia moved to its offset centroid.
            let vc = Double.pi * r * r * 2 * h
            let vs = 4.0 / 3 * .pi * r * r * r
            let axial = 0.5 * vc * r * r + 0.4 * vs * r * r
            let hemisphereOffset = h + 3.0 / 8 * r
            let side =
                vc * (3 * r * r + 4 * h * h) / 12
                + vs * (0.4 * r * r - (3.0 / 8 * r) * (3.0 / 8 * r)) + vs * hemisphereOffset * hemisphereOffset
            return (vc + vs, .zero, diagonal(SIMD3(side, side, axial)))
        case let .cone(r, h):
            let height = 2 * h
            let v = Double.pi * r * r * height / 3
            let side = v * (3.0 / 20 * r * r + 3.0 / 80 * height * height)
            return (v, SIMD3(0, 0, -h + height / 4), diagonal(SIMD3(side, side, 0.3 * v * r * r)))
        case .convexHull(let hull):
            return hull.massProperties
        case .meshSDF(let field):
            guard field.topology.isClosedManifold else { return nil }
            let props = of(vertices: field.vertices.map { SIMD3<Double>($0) }, triangles: field.triangles)
            return (props.volume, props.centroid + SIMD3<Double>(field.center), props.inertia)
        case .rectangularPlane, .plane:
            return nil
        }
    }
}

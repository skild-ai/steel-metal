import simd

extension SceneDescription {
    /// The description with every length multiplied by `factor` (> 0): frames, centres of mass,
    /// shape sizes and hulls, visual meshes, gaps, prismatic limits and targets, free-joint
    /// positions, the camera. Masses are kept; inertias scale with `factor^2`. Drive and spring
    /// gains are kept (they act on the scaled coordinates).
    public func scaled(by factor: Double) -> SceneDescription {
        guard factor != 1 else { return self }
        let s = factor
        func pose(_ p: ScenePose) -> ScenePose { ScenePose(position: p.position * s, rotation: p.rotation) }
        func hull(_ h: ConvexHull) -> ConvexHull {
            ConvexHull(
                vertices: h.vertices.map { $0 * Float(s) },
                facePlanes: h.facePlanes.map { SIMD4($0.x, $0.y, $0.z, $0.w * Float(s)) },
                faceStart: h.faceStart, faceVertices: h.faceVertices)
        }
        func geometry(_ g: Geometry) -> Geometry {
            switch g {
            case .sphere(let r): return .sphere(radius: r * s)
            case let .capsule(r, h): return .capsule(radius: r * s, halfLength: h * s)
            case .box(let h): return .box(halfExtents: h * s)
            case let .cylinder(r, h): return .cylinder(radius: r * s, halfLength: h * s)
            case let .cone(r, h): return .cone(radius: r * s, halfLength: h * s)
            case .convexHull(let h): return .convexHull(hull(h))
            case .plane: return .plane
            }
        }
        var out = self
        out.bodies = bodies.map { b in
            var c = b
            c.centerOfMass *= s
            c.inertia = b.inertia.map { $0 * s * s }
            return c
        }
        out.joints = joints.map { j in
            var c = j
            c.parentFrame = pose(j.parentFrame)
            c.childFrame = pose(j.childFrame)
            let linear: Range<Int>
            switch j.kind {
            case .prismatic: linear = 0..<1
            case .free, .distance: linear = 0..<3
            case let .d6(l, _), let .cable(l, _): linear = 0..<l
            default: linear = 0..<0
            }
            for k in linear {
                if var p = c.position, p.indices.contains(k) {
                    p[k] *= s
                    c.position = p
                }
                if var v = c.velocity, v.indices.contains(k) {
                    v[k] *= s
                    c.velocity = v
                }
                if c.dofs.indices.contains(k) {
                    c.dofs[k].lower *= s
                    c.dofs[k].upper *= s
                    c.dofs[k].velocityLimit = c.dofs[k].velocityLimit.map { $0 * s }
                    c.dofs[k].drive?.targetPosition *= s
                    c.dofs[k].drive?.targetVelocity *= s
                }
            }
            return c
        }
        out.shapes = shapes.map { sh in
            var c = sh
            c.pose = pose(sh.pose)
            c.geometry = geometry(sh.geometry)
            c.gap *= s
            return c
        }
        out.visuals = visuals.map { v in
            var c = v
            c.pose = pose(v.pose)
            switch v.geometry {
            case .mesh(let m): c.geometry = .mesh(m.transformed(scale: SIMD3(repeating: s)))
            case .shape(let g): c.geometry = .shape(geometry(g))
            }
            return c
        }
        out.camera = camera.map { Camera(eye: $0.eye * s, target: $0.target * s) }
        return out
    }
}

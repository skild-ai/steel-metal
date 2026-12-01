// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import SteelCore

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
        var scaledMeshFields: [ObjectIdentifier: MeshSDF] = [:]
        func geometry(_ g: Geometry) -> Geometry {
            switch g {
            case .sphere(let r): return .sphere(radius: r * s)
            case let .capsule(r, h): return .capsule(radius: r * s, halfLength: h * s)
            case .box(let h): return .box(halfExtents: h * s)
            case let .cylinder(r, h, b): return .cylinder(radius: r * s, halfLength: h * s, barrelRadius: b * s)
            case let .ellipsoid(r): return .ellipsoid(radii: r * s)
            case let .cone(r, h): return .cone(radius: r * s, halfLength: h * s)
            case .convexHull(let h): return .convexHull(hull(h))
            case let .meshSDF(field):
                let key = ObjectIdentifier(field)
                if let scaled = scaledMeshFields[key] { return .meshSDF(scaled) }
                let scaled = field.scaled(by: Float(s))
                scaledMeshFields[key] = scaled
                return .meshSDF(scaled)
            case .rectangularPlane(let h): return .rectangularPlane(halfExtents: h * s)
            case .plane: return .plane
            }
        }
        var out = self
        out.bodies = bodies.map { b in
            var c = b
            c.centerOfMass *= s
            if let state = c.passthrough {
                c.passthrough = (pose(state.pose), .init(linear: state.twist.linear * Float(s), angular: state.twist.angular))
            }
            c.inertia = b.inertia.map { $0 * s * s }
            return c
        }
        func scaledMimic(_ mimic: Joint.Mimic, follower: Joint.Kind) -> Joint.Mimic {
            guard joints.indices.contains(mimic.leader) else { return mimic }
            let followerScale = follower == .prismatic ? s : 1
            let leaderScale = joints[mimic.leader].kind == .prismatic ? s : 1
            return .init(leader: mimic.leader, offset: mimic.offset * followerScale,
                         scale: mimic.scale * followerScale / leaderScale)
        }
        out.mimicConstraints = mimicConstraints.map { row in
            var result = row
            if joints.indices.contains(row.follower) { result.relationship = scaledMimic(row.relationship, follower: joints[row.follower].kind) }
            return result
        }
        out.joints = joints.map { j in
            var c = j
            c.mimic = j.mimic.map { scaledMimic($0, follower: j.kind) }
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
            c.surfaceMargin *= s
            c.minTorsionalPatchRadius *= s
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

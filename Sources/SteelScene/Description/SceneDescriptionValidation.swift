// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import SteelMetal

/// A description that is not self-consistent: an index out of range, an array of the wrong
/// length, a non-finite number. `path` names the element, for example `joints[3].dofs`.
public struct SceneDescriptionError: Error, Equatable, Sendable, CustomStringConvertible {
    public let path: String
    public let message: String

    public init(_ path: String, _ message: String) {
        self.path = path
        self.message = message
    }

    public var description: String { "\(path): \(message)" }
}

extension SceneDescription {
    /// Checks indices, array lengths and numbers. The compiler calls it first; it does not check
    /// physics support (that is `SceneCompiler`'s job).
    public func validate() throws {
        func check(_ ok: Bool, _ path: String, _ message: @autoclosure () -> String) throws {
            if !ok { throw SceneDescriptionError(path, message()) }
        }
        func finite(_ v: SIMD3<Double>) -> Bool { v.x.isFinite && v.y.isFinite && v.z.isFinite }
        func finite(_ p: ScenePose) -> Bool {
            finite(p.position) && p.rotation.vector.x.isFinite && p.rotation.vector.y.isFinite
                && p.rotation.vector.z.isFinite && p.rotation.vector.w.isFinite && simd_length(p.rotation.vector) > 0.5
        }
        try check(worldCount >= 1, "worldCount", "must be at least 1")
        try check(finite(gravity) && (worldGravities.isEmpty || worldGravities.count == worldCount && worldGravities.allSatisfy(finite)),
                  "worldGravities", "expected finite gravity and one acceleration per local world")
        try check(timing.frameDuration > 0 && timing.frameDuration.isFinite, "timing.frameDuration", "must be positive")
        try check(timing.substeps >= 1, "timing.substeps", "must be at least 1")
        for (i, b) in bodies.enumerated() {
            let path = "bodies[\(i)] (\(b.name))"
            try check(
                b.mass >= 0 && b.mass.isFinite, path + ".mass", "must be finite and non-negative, found \(b.mass)")
            try check(
                b.inertia.count == 9 && b.inertia.allSatisfy(\.isFinite), path + ".inertia",
                "needs 9 finite numbers (row-major 3x3)")
            if let state = b.passthrough {
                try check(finite(state.pose) && finite(SIMD3<Double>(state.twist.linear)) && finite(SIMD3<Double>(state.twist.angular)),
                          path + ".passthrough", "a finite pose and twist are required")
            }
            try check(finite(b.centerOfMass), path + ".centerOfMass", "must be finite")
            try check(
                (-1..<worldCount).contains(b.world), path + ".world",
                "world \(b.world) is out of range -1..<\(worldCount)")
        }
        for (i, j) in joints.enumerated() {
            let path = "joints[\(i)] (\(j.name))"
            try check(bodies.indices.contains(j.child), path + ".child", "body \(j.child) is out of range")
            if let p = j.parent {
                try check(bodies.indices.contains(p), path + ".parent", "body \(p) is out of range")
                try check(p != j.child, path + ".parent", "equals the child")
            }
            if let state = bodies[j.child].passthrough, !j.isLoopClosure {
                try check(j.kind == .fixed && j.parent == nil && j.childFrame.isIdentity && j.parentFrame == state.pose,
                          path, "a passthrough body must be fixed at its supplied pose")
            }
            try check(finite(j.parentFrame) && finite(j.childFrame), path, "has a non-finite or zero-rotation frame")
            try check(
                j.dofs.count == j.kind.dofCount, path + ".dofs",
                "a \(j.kind.name) joint has \(j.kind.dofCount) dofs, found \(j.dofs.count)")
            if let q = j.position {
                try check(
                    q.count == j.kind.coordinateCount && q.allSatisfy(\.isFinite), path + ".position",
                    "needs \(j.kind.coordinateCount) finite coordinates, found \(q.count)")
            }
            if let qd = j.velocity {
                try check(
                    qd.count == j.kind.dofCount && qd.allSatisfy(\.isFinite), path + ".velocity",
                    "needs \(j.kind.dofCount) finite velocities, found \(qd.count)")
            }
            for (k, d) in j.dofs.enumerated() {
                try check(
                    finite(d.axis) && simd_length(d.axis) > 0, path + ".dofs[\(k)].axis", "must be finite and nonzero")
                try check(!(d.lower > d.upper), path + ".dofs[\(k)]", "lower limit \(d.lower) exceeds upper \(d.upper)")
            }
            if let m = j.mimic {
                try check(
                    joints.indices.contains(m.leader), path + ".mimic.leader", "joint \(m.leader) is out of range")
            }
        }
        for (i, row) in importedEqualities.enumerated() {
            try check(row.hasProjection || !row.enabled, "equalities[\(i)]", "enabled MuJoCo equality has no matching Newton loop joint or mimic")
        }
        for (i, m) in mimicConstraints.enumerated() {
            try check(joints.indices.contains(m.follower), "mimicConstraints[\(i)].follower", "joint is out of range")
            try check(joints.indices.contains(m.relationship.leader), "mimicConstraints[\(i)].leader", "joint is out of range")
        }
        for (i, s) in shapes.enumerated() {
            let path = "shapes[\(i)] (\(s.name))"
            if let b = s.body { try check(bodies.indices.contains(b), path + ".body", "body \(b) is out of range") }
            try check(finite(s.pose), path + ".pose", "is not finite")
            try check(
                s.material.friction >= 0 && s.material.friction.isFinite, path + ".material.friction",
                "must be finite and non-negative")
            try check(s.material.contactStiffness.isFinite && s.material.contactStiffness >= 0,
                      path + ".material.contactStiffness", "must be finite and non-negative")
            try check(s.material.contactDamping.isFinite && s.material.contactDamping >= 0,
                      path + ".material.contactDamping", "must be finite and non-negative")
            try check(Float(s.gap).isFinite, path + ".gap", "must be finite")
            try check(Float(s.surfaceMargin).isFinite, path + ".surfaceMargin", "must be finite")
            try check(SteelContactTorsion.validRadius(s.minTorsionalPatchRadius),
                      path + ".minTorsionalPatchRadius", SteelContactTorsion.invalidRadius)
            try check(s.adhesion >= 0 && Float(s.adhesion).isFinite && s.adhesion <= Double(Float.greatestFiniteMagnitude) / 2,
                      path + ".adhesion", "must be finite and non-negative [N]")
            if let w = s.world {
                try check((-1..<worldCount).contains(w), path + ".world", "world \(w) is out of range")
            }
            switch s.geometry {
            case .sphere(let r): try check(r.isFinite && r > 0, path, "sphere radius must be positive and finite")
            case let .ellipsoid(r): try check(r.min() > 0 && (0..<3).allSatisfy { r[$0].isFinite }, path, "semi-axes must be positive and finite")
            case let .cylinder(r, h, b):
                try check(r.isFinite && r > 0 && h.isFinite && h >= 0 && b.isFinite && (b == 0 || b >= h),
                          path, "invalid cylinder radius, half-height or barrel radius")
            case let .capsule(r, h), let .cone(r, h):
                try check(r.isFinite && r > 0 && h.isFinite && h >= 0, path, "radius must be positive and half length non-negative")
            case .box(let h): try check(h.min() > 0 && (0..<3).allSatisfy { h[$0].isFinite }, path, "box half extents must be positive and finite")
            case .convexHull(let hull): try check(hull.vertices.count >= 4, path, "a hull needs at least 4 vertices")
            case .rectangularPlane(let h):
                try check(h.x.isFinite && h.y.isFinite && h.min() >= 0 && h.max() > 0,
                          path, "rectangle half extents must be finite and nonnegative, with a positive dimension")
            case .meshSDF, .plane: break
            }
        }
        for (i, p) in excludedShapePairs.enumerated() {
            try check(
                shapes.indices.contains(p.a) && shapes.indices.contains(p.b) && p.a != p.b,
                "excludedShapePairs[\(i)]", "(\(p.a), \(p.b)) is not a pair of distinct shapes")
        }
        for (i, v) in visuals.enumerated() {
            if let b = v.body {
                try check(bodies.indices.contains(b), "visuals[\(i)].body", "body \(b) is out of range")
            }
        }
        for (i, a) in actuators.enumerated() {
            try check(
                joints.indices.contains(a.joint) && joints[a.joint].dofs.indices.contains(a.dof),
                "actuators[\(i)] (\(a.name))", "joint \(a.joint) dof \(a.dof) does not exist")
        }
    }
}

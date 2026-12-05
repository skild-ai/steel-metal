// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Cross-field checks on a decoded `scene.json`: array lengths agree with their counts, indices are in
/// range, type codes are known, layouts agree with joint types, binary ranges fit `scene.bin`.
struct SceneValidator {
    let document: SceneDocument
    let binary: SceneBinary

    private func fail(_ field: String, _ message: String) -> SteelSceneError {
        SteelSceneError.invalid(field, message)
    }

    private func length<T>(_ array: [T], _ expected: Int, _ field: String, _ what: String) throws {
        guard array.count == expected else {
            throw fail(field, "has \(array.count) entries; \(expected) expected (\(what))")
        }
    }

    /// An optional per-item array may be absent or empty (the exporter writes [] when Newton lacks
    /// the attribute); otherwise it must have `expected` entries.
    private func optionalLength<T>(_ array: [T]?, _ expected: Int, _ field: String, _ what: String) throws {
        guard let array, !array.isEmpty else { return }
        try length(array, expected, field, what)
    }

    func validate() throws {
        let d = document
        guard d.fps > 0, d.fps.isFinite else { throw fail("fps", "must be positive, found \(d.fps)") }
        guard d.substeps >= 1 else { throw fail("substeps", "must be at least 1, found \(d.substeps)") }
        guard d.iterations >= 0 else { throw fail("iterations", "must not be negative, found \(d.iterations)") }
        if let (key, expected) = d.solver?.firstTypeMismatch() {
            throw SteelSceneError(
                .typeMismatch, file: "scene.json", field: "solver.\(key)", "expected a \(expected) value")
        }
        try checkTypeNames(
            d.jointTypeNames, "joint_type_names", SceneJointType.allCases.map { ($0.newtonName, $0.rawValue) })
        try checkTypeNames(d.geoTypeNames, "geo_type_names", SceneGeoType.allCases.map { ($0.newtonName, $0.rawValue) })
        try validateBodies()
        try validateJoints()
        for (index, actuator) in (d.metalActuators ?? []).enumerated() {
            guard (0..<d.joints.count).contains(actuator.joint),
                (0..<(d.joints.qdStart[actuator.joint + 1] - d.joints.qdStart[actuator.joint])).contains(actuator.dof)
            else { throw fail("steel_metal_actuators[\(index)]", "joint or dof is out of range") }
        }
        try validateShapes()
        try validateConstraintsAndTargets()
        try validateWorlds()
    }

    /// The conformance exporter's world layout: one entry per body and joint, each -1 or a world.
    private func validateWorlds() throws {
        guard let w = document.worlds else { return }
        guard w.count >= 1 else { throw fail("worlds.count", "must be at least 1, found \(w.count)") }
        if let field = w.gravity {
            try length(field, w.count, "worlds.gravity", "one vector per local world")
            guard field.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
                throw fail("worlds.gravity", "acceleration must be finite")
            }
        }
        try length(w.body, document.bodies.count, "worlds.body", "one per body")
        try length(w.joint, document.joints.count, "worlds.joint", "one per joint")
        for (name, array) in [("body", w.body), ("joint", w.joint), ("articulation", w.articulation ?? [])] {
            if let (i, bad) = array.enumerated().first(where: { $0.element < -1 || $0.element >= w.count }) {
                throw fail("worlds.\(name)[\(i)]", "world \(bad) is out of range (-1..<\(w.count))")
            }
        }
        for (i, s) in document.shapes.enumerated() where s.resolvedWorld < -1 || s.resolvedWorld >= w.count {
            throw fail("shapes[\(i)].world", "world \(s.resolvedWorld) is out of range (-1..<\(w.count))")
        }
    }

    /// The reader assumes Newton's current codes; a file written with different codes is rejected
    /// rather than silently misread. Names the reader does not know are allowed.
    private func checkTypeNames(_ names: [String: Int]?, _ field: String, _ known: [(String, Int)]) throws {
        guard let names else { return }
        for (name, code) in known {
            if let written = names[name], written != code {
                throw fail("\(field).\(name)", "is \(written); this reader expects Newton's code \(code)")
            }
        }
    }

    private func validateBodies() throws {
        let b = document.bodies
        let n = b.count
        guard n >= 0 else { throw fail("bodies.count", "is negative") }
        try length(b.mass, n, "bodies.mass", "one per body")
        try length(b.inertia, n, "bodies.inertia", "one per body")
        try length(b.com, n, "bodies.com", "one per body")
        try length(b.q, n, "bodies.q", "one per body")
        try optionalLength(b.twist, n, "bodies.twist", "one per body")
        try optionalLength(b.label, n, "bodies.label", "one per body")
        try optionalLength(b.kinematic, n, "bodies.kinematic", "one per body")
        try optionalLength(b.noGravity, n, "bodies.no_gravity", "one per body")
        try optionalLength(b.angularDamping, n, "bodies.angular_damping", "one per body")
        try optionalLength(b.maxLinearVelocity, n, "bodies.max_linear_velocity", "one per body")
        try optionalLength(b.maxAngularVelocity, n, "bodies.max_angular_velocity", "one per body")
        try optionalLength(b.maxDepenetrationVelocity, n, "bodies.max_depenetration_velocity", "one per body")
        try optionalLength(b.linearDamping, n, "bodies.linear_damping", "one per body")
        for i in 0..<n where !(b.mass[i] >= 0 && b.mass[i].isFinite) {
            throw fail("bodies.mass[\(i)]", "must be finite and non-negative, found \(b.mass[i])")
        }
    }

    private func validateJoints() throws {
        let j = document.joints
        let n = j.count
        let nb = document.bodies.count
        guard n >= 0 else { throw fail("joints.count", "is negative") }
        for (array, name) in [
            (j.type, "type"), (j.parent, "parent"), (j.child, "child"), (j.articulation, "articulation"),
        ] {
            try length(array, n, "joints.\(name)", "one per joint")
        }
        try length(j.xP, n, "joints.X_p", "one per joint")
        try length(j.xC, n, "joints.X_c", "one per joint")
        try optionalLength(j.dofDim, n, "joints.dof_dim", "one per joint")
        try optionalLength(j.enabled, n, "joints.enabled", "one per joint")
        try optionalLength(j.label, n, "joints.label", "one per joint")
        try optionalLength(j.mimicJoint, n, "joints.mimic_joint", "one per joint")
        try optionalLength(j.mimicCoeffs, n, "joints.mimic_coeffs", "one per joint")
        try length(j.qStart, n + 1, "joints.q_start", "joint count + 1")
        try length(j.qdStart, n + 1, "joints.qd_start", "joint count + 1")
        guard j.qStart.first == 0, j.qdStart.first == 0 else {
            throw fail(j.qStart.first != 0 ? "joints.q_start[0]" : "joints.qd_start[0]", "must be 0")
        }

        for k in 0..<n {
            guard let type = SceneJointType(rawValue: j.type[k]) else {
                throw fail("joints.type[\(k)]", "unknown joint type code \(j.type[k]) (Newton codes 0-7)")
            }
            guard j.parent[k] >= -1, j.parent[k] < nb else {
                throw fail("joints.parent[\(k)]", "body \(j.parent[k]) is out of range (-1..<\(nb))")
            }
            guard j.child[k] >= 0, j.child[k] < nb else {
                throw fail("joints.child[\(k)]", "body \(j.child[k]) is out of range (0..<\(nb))")
            }
            guard j.parent[k] != j.child[k] else { throw fail("joints.parent[\(k)]", "equals the child body") }
            guard j.articulation[k] >= -1 else {
                throw fail("joints.articulation[\(k)]", "must be -1 or an articulation index")
            }
            let nq = j.qStart[k + 1] - j.qStart[k]
            let nd = j.qdStart[k + 1] - j.qdStart[k]
            guard nq >= 0 else { throw fail("joints.q_start[\(k + 1)]", "decreases") }
            guard nd >= 0 else { throw fail("joints.qd_start[\(k + 1)]", "decreases") }
            if let fixed = type.fixedLayout {
                guard nq == fixed.coords, nd == fixed.dofs else {
                    throw fail(
                        "joints.q_start[\(k)]",
                        "a \(type.newtonName) joint has \(fixed.coords) coordinates and \(fixed.dofs) dofs; the starts give \(nq) and \(nd)"
                    )
                }
            } else if type == .d6, nq != nd {
                throw fail(
                    "joints.q_start[\(k)]",
                    "a D6 joint has one coordinate per dof; the starts give \(nq) coordinates and \(nd) dofs")
            }
            if let dims = j.dofDim, !dims.isEmpty {
                guard dims[k].linear >= 0, dims[k].angular >= 0, dims[k].linear + dims[k].angular == nd else {
                    throw fail(
                        "joints.dof_dim[\(k)]",
                        "(\(dims[k].linear), \(dims[k].angular)) does not add up to the joint's \(nd) dofs")
                }
            }
            if let leaders = j.mimicJoint, !leaders.isEmpty, !(leaders[k] >= -1 && leaders[k] < n) {
                throw fail("joints.mimic_joint[\(k)]", "joint \(leaders[k]) is out of range (-1..<\(n))")
            }
        }

        let nq = j.coordCount, nd = j.dofCount
        try length(j.q, nq, "joints.q", "q_start[count] coordinates")
        try optionalLength(j.targetQ, nq, "joints.target_q", "one per coordinate")
        try length(j.axis, nd, "joints.axis", "qd_start[count] dofs")
        for (array, name) in [
            (j.armature, "armature"), (j.ke, "ke"), (j.kd, "kd"), (j.effort, "effort"),
            (j.lower, "lower"), (j.upper, "upper"), (j.velLimit, "vel_limit"), (j.friction, "friction"),
        ] {
            try length(array, nd, "joints.\(name)", "one per dof")
        }
        for (array, name) in [
            (j.frictionLoadCoefficient, "friction_load_coefficient"), (j.springStiffness, "spring_stiffness"),
            (j.springRef, "spring_ref"), (j.passiveDamping, "passive_damping"), (j.targetQd, "target_qd"),
            (j.damping, "damping"),
        ] {
            try optionalLength(array, nd, "joints.\(name)", "one per dof")
        }
        try optionalLength(j.targetMode, nd, "joints.target_mode", "one per dof")
        try optionalLength(j.qd, nd, "joints.qd", "one per dof")
        if let modes = j.targetMode,
            let (i, bad) = modes.enumerated().first(where: { SceneTargetMode(rawValue: $0.element) == nil })
        {
            throw fail("joints.target_mode[\(i)]", "unknown JointTargetMode \(bad)")
        }
        if let starts = j.articulationStart, !starts.isEmpty {
            guard starts.first == 0, starts.last == n, zip(starts, starts.dropFirst()).allSatisfy({ $0 <= $1 }) else {
                throw fail("joints.articulation_start", "is not a monotone CSR from 0 to the joint count \(n)")
            }
        }
    }

    private func validateShapes() throws {
        let nb = document.bodies.count
        for (i, s) in document.shapes.enumerated() {
            let field = "shapes[\(i)]"
            guard s.body >= -1, s.body < nb else {
                throw fail(field + ".body", "body \(s.body) is out of range (-1..<\(nb))")
            }
            guard SceneGeoType(rawValue: s.type) != nil else {
                throw fail(field + ".type", "unknown geometry type code \(s.type) (Newton codes 0-11)")
            }
            if s.geoType == .heightField {
                throw fail(field + ".type", "heightfields (HFIELD) are not supported; model terrain as convex pieces")
            }
            guard s.isPlane || s.hull != nil || s.mesh != nil else {
                throw fail(field, "a non-plane shape needs a \"hull\" or \"mesh\"")
            }
            if s.mesh != nil, s.geoType != .mesh {
                throw fail(field + ".mesh", "collision mesh is only supported for MESH shapes")
            }
            if let resolution = s.sdfResolution {
                guard s.mesh != nil else {
                    throw fail(field + ".sdf_resolution", "requires a collision \"mesh\"")
                }
                guard (8...256).contains(resolution) else {
                    throw fail(field + ".sdf_resolution", "must be in 8...256, found \(resolution)")
                }
            }
            if let padding = s.sdfPadding {
                guard s.mesh != nil else {
                    throw fail(field + ".sdf_padding", "requires a collision \"mesh\"")
                }
                guard padding >= 0, Float(padding).isFinite else {
                    throw fail(field + ".sdf_padding", "must be finite and non-negative, found \(padding)")
                }
            }
            if let hull = s.hull {
                guard hull.facePlanes != nil else {
                    throw SteelSceneError(
                        .missingKey, file: "scene.json", field: field + ".hull.face_planes",
                        "required key \"face_planes\" is missing (collision hulls carry face planes)")
                }
            }
            if let prim = s.prim {
                guard prim.kind == 1 || prim.kind == 2 else {
                    throw fail(field + ".prim.kind", "must be 1 (sphere) or 2 (capsule), found \(prim.kind)")
                }
                guard prim.r > 0, prim.h >= 0 else {
                    throw fail(field + ".prim", "needs r > 0 and h >= 0, found r \(prim.r), h \(prim.h)")
                }
            }
            guard s.mu >= 0 else { throw fail(field + ".mu", "must not be negative, found \(s.mu)") }
            if let v = s.scale {
                let valid: Bool
                switch s.geoType {
                case .ellipsoid: valid = v.x > 0 && v.y > 0 && v.z > 0
                case .cylinder: valid = v.x > 0 && v.y >= 0 && (v.z == 0 || v.z >= v.y)
                case .cone: valid = v.x > 0 && v.y >= 0
                default: valid = true
                }
                if !valid || !(v.x.isFinite && v.y.isFinite && v.z.isFinite) {
                    throw fail(field + ".scale", "invalid primitive dimensions")
                }
            }
            if let box = s.box, !(box.x > 0 && box.y > 0 && box.z > 0) {
                throw fail(field + ".box", "half extents must be positive, found (\(box.x), \(box.y), \(box.z))")
            }
        }
    }

    private func validateConstraintsAndTargets() throws {
        let d = document
        let ns = d.shapes.count
        for (i, pair) in d.filters.enumerated() {
            guard pair.a >= 0, pair.a < ns, pair.b >= 0, pair.b < ns, pair.a != pair.b else {
                throw fail("filters[\(i)]", "(\(pair.a), \(pair.b)) is not a pair of distinct shapes in 0..<\(ns)")
            }
        }
        let nj = d.joints.count
        for (i, m) in (d.mimics ?? []).enumerated() {
            guard m.follower >= 0, m.follower < nj, m.leader >= 0, m.leader < nj else {
                throw fail("mimics[\(i)]", "follower \(m.follower) or leader \(m.leader) is out of range (0..<\(nj))")
            }
        }
        for (i, equality) in (d.equalities ?? []).enumerated() where equality.enabled {
            guard equality.hasProjection(in: d) else {
                throw fail("equalities[\(i)]", "enabled MuJoCo equality has no matching Newton loop joint or mimic")
            }
        }
        guard d.driven >= 0, d.targetFrames >= 0 else {
            throw fail(d.driven < 0 ? "driven" : "target_frames", "must not be negative")
        }
        guard d.driven <= d.joints.dofCount else {
            throw fail("driven", "\(d.driven) driven dofs, but the scene has \(d.joints.dofCount) dofs")
        }
        guard d.integralCount >= 0, d.integralCount <= d.driven else {
            throw fail("integral_count", "\(d.integralCount) must lie in 0...driven (\(d.driven))")
        }
        try binary.check(d.targets, field: "targets")
        // The exporter writes `target_frames` rows of max(driven, 1) columns.
        let columns = max(d.driven, 1)
        guard d.targets.n == d.targetFrames * columns else {
            throw fail(
                "targets.n",
                "is \(d.targets.n); target_frames (\(d.targetFrames)) x driven (\(columns)) = \(d.targetFrames * columns) expected"
            )
        }
    }

    /// The rendering part: visuals reference real bodies and their scene.bin ranges fit.
    static func validate(render: SceneRenderDocument, bodyCount nb: Int, binary: SceneBinary) throws {
        for (i, v) in render.visuals.enumerated() {
            let field = "visuals[\(i)]"
            guard v.body >= -1, v.body < nb else {
                throw SteelSceneError.invalid(field + ".body", "body \(v.body) is out of range (-1..<\(nb))")
            }
            guard v.mesh != nil || v.hull != nil else {
                throw SteelSceneError.invalid(field, "a visual needs a \"mesh\" or a \"hull\"")
            }
            if case let .inline(positions, indices, uvs, _, _) = v.mesh {
                try binary.check(positions, field: field + ".mesh.v")
                try binary.check(indices, field: field + ".mesh.i")
                if let uvs { try binary.check(uvs, field: field + ".mesh.uv") }
            }
            if let hull = v.hull {
                _ = try SceneConvexHull(hull, in: binary, field: field + ".hull")
            }
        }
    }
}

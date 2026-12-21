// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene

// The simulation part of `scene.json`, mirroring the keys Newton's exporter
// (steel-webgpu/tools/newton_export.py) writes and the loader (sim.js) reads. Keys keep their JSON
// spelling through `CodingKeys`. Unknown keys are ignored; keys the loader cannot do without are
// non-optional, so a file missing one fails to decode with a `missingKey` error. Optional keys are
// absent in older exports; the documented default is what sim.js uses in their place.
//
// Rendering-only data (visual meshes, colors, camera, viewer options) is deliberately not here: see
// `SceneRenderDocument`.

/// The simulation content of one `scene.json`.
public struct SceneDocument: Codable, Sendable {
    /// World gravity, m/s^2. The exporter always writes (0, 0, -9.81): Z is up.
    public var gravity: SceneVec3
    /// Frames per second of the scene clock (the exporter always writes 60). One frame is `1 / fps` s.
    public var fps: Double
    /// Substeps per frame. sim.js reads this top-level value (not `solver.substeps`).
    public var substeps: Int
    /// Solver iterations per substep. sim.js reads this top-level value (not `solver.iterations`).
    public var iterations: Int
    public var bodies: SceneBodies
    public var joints: SceneJoints
    /// Collision shapes (and planes). Index i here is what `filters` refers to; `sid` keeps Newton's
    /// original shape index.
    public var shapes: [SceneShape]
    /// Shape pairs (indices into `shapes`) that must not collide, each pair sorted, no duplicates.
    public var filters: [SceneShapePair]
    /// Equality-constraint mimics (Newton `constraint_mimic_*`). Absent in older exports (default []).
    public var mimics: [SceneMimic]?
    /// Original MuJoCo rows and their Newton projection links, when the exporter provides them.
    public var equalities: [SceneEquality]?
    /// Optional Metal authoring metadata. The actual drive parameters remain in the standard joint arrays.
    public var metalActuators: [SceneDescription.Actuator]?
    /// Native solver settings that the portable solver fields do not reproduce.
    public var metalSolver: [String: JSONValue]?
    /// Baked drive targets, float32 in `scene.bin`: `target_frames` rows of `driven` values.
    public var targets: BinRange
    public var targetFrames: Int
    /// How many leading dofs the baked targets drive (0 = no baked targets).
    public var driven: Int
    /// Hold each 60 Hz target sample for the whole frame instead of interpolating per substep.
    /// Absent in older exports (default false).
    public var targetsHeld: Bool?
    /// The first `integral_count` driven dofs get the loader's integral correction on top of the target.
    public var integralCount: Int
    /// The scene name.
    public var demo: String
    /// An optional per-substep demo controller, by `type` (only "fader" exists); null for none.
    public var control: JSONValue?
    /// Steel solver options. Absent: Steel's defaults throughout.
    public var solver: SceneSolverOptions?
    /// Free-form metadata (about, camera, task data). Not interpreted by the simulation.
    public var info: [String: JSONValue]?
    /// Newton's joint type names to codes at export time. When present the reader checks they match
    /// `SceneJointType`.
    public var jointTypeNames: [String: Int]?
    /// Newton's geometry type names to codes at export time; checked against `SceneGeoType`.
    public var geoTypeNames: [String: Int]?
    /// Newton’s world assignments for multi-world models. When absent, all entities belong to one world.
    public var worlds: SceneWorlds?
    /// Optional rod-root anchor attachments (`rod_anchors` from `newton_export.py`).
    public var rodAnchors: [SceneRodAnchor]?
    /// Optional rod-endpoint clamps (`rod_clamps` from `newton_export.py`).
    public var rodClamps: [SceneRodClamp]?
    /// Optional exported cable descriptors (`cables` from `newton_export.py`).
    public var cables: [JSONValue]?

    enum CodingKeys: String, CodingKey {
        case gravity, fps, substeps, iterations, bodies, joints, shapes, filters, mimics, equalities, targets, worlds
        case metalActuators = "steel_metal_actuators"
        case metalSolver = "steel_metal_solver"
        case targetFrames = "target_frames"
        case driven
        case targetsHeld = "targets_held"
        case integralCount = "integral_count"
        case demo, control, solver, info
        case jointTypeNames = "joint_type_names"
        case geoTypeNames = "geo_type_names"
        case rodAnchors = "rod_anchors"
        case rodClamps = "rod_clamps"
        case cables
    }
}

/// Optional rod-root anchor exported by `newton_export.py` (attaches a cable root to a host body or the world).
public struct SceneRodAnchor: Codable, Equatable, Sendable {
    public var body: Int
    public var anchorBody: Int
    public var offset: SceneVec3?
    public var pos: SceneVec3?
    public var quat: [Double]?
    public var twistSign: Double?

    enum CodingKeys: String, CodingKey {
        case body
        case anchorBody = "anchor_body"
        case offset, pos, quat
        case twistSign = "twist_sign"
    }
}

/// Optional rod-endpoint world or moving-body clamp exported by `newton_export.py` (with optional swivel or counter-twist axis).
public struct SceneRodClamp: Codable, Equatable, Sendable {
    public var body: Int
    public var anchorBody: Int?
    public var offset: SceneVec3?
    public var pos: SceneVec3?
    public var quat: [Double]?
    public var lockRotation: Bool?
    public var compliance: Double?
    public var twistAxis: SceneVec3?
    public var twistSign: Double?

    enum CodingKeys: String, CodingKey {
        case body
        case anchorBody = "anchor_body"
        case offset, pos, quat
        case lockRotation = "lock_rotation"
        case compliance
        case twistAxis = "twist_axis"
        case twistSign = "twist_sign"
    }
}

/// Newton's world layout (`model.world_count`, `body_world`, `joint_world`, `articulation_world`),
/// as the conformance exporter writes it. World -1 is global (shared by every world).
public struct SceneWorlds: Codable, Equatable, Sendable {
    /// Number of Newton worlds.
    public var count: Int
    /// Optional acceleration vector for each local world. Globals use the top-level gravity.
    public var gravity: [SceneVec3]?
    /// World of every body.
    public var body: [Int]
    /// World of every joint.
    public var joint: [Int]
    /// World of every articulation, by Newton articulation id. Optional in the exporter.
    public var articulation: [Int]?

    public init(count: Int, body: [Int], joint: [Int], articulation: [Int]? = nil) {
        self.count = count
        self.body = body
        self.joint = joint
        self.articulation = articulation
    }
}

/// Per-body arrays, all indexed by body (`count` entries each).
public struct SceneBodies: Codable, Sendable {
    public var count: Int
    /// Mass, kg. Zero for static or kinematic bodies is allowed.
    public var mass: [Double]
    /// Inertia tensor about the COM, in the body frame, kg m^2 (row-major 3x3).
    public var inertia: [SceneMatrix3]
    /// Center of mass in the body frame, m.
    public var com: [SceneVec3]
    /// Initial world pose of the body ORIGIN (not the COM), from Newton's forward kinematics.
    public var q: [SceneTransform]
    /// Initial COM linear and angular velocity, world frame. Absent in older exports (zeros).
    public var twist: [SceneTwist]?
    /// Newton body labels. Absent: none.
    public var label: [String]?
    /// Kinematic bodies (prescribed motion, infinite mass). Absent or empty: none.
    public var kinematic: [Bool]?
    /// Bodies gravity does not act on. Absent or empty: none.
    public var noGravity: [Bool]?
    /// Steel's per-body angular damping, 1/s. Absent: 0.05 for every body (sim.js default).
    public var angularDamping: [Double?]?
    /// Steel's per-body speed caps; null (Newton: non-finite) means unbounded.
    public var maxLinearVelocity: [Double?]?
    public var maxAngularVelocity: [Double?]?
    public var maxDepenetrationVelocity: [Double?]?
    /// Per-body linear damping, 1/s (Newton `body_linear_damping`; conformance exporter only).
    /// Absent: 0.
    public var linearDamping: [Double]?

    enum CodingKeys: String, CodingKey {
        case count, mass, inertia, com, q, twist, label, kinematic
        case linearDamping = "linear_damping"
        case noGravity = "no_gravity"
        case angularDamping = "angular_damping"
        case maxLinearVelocity = "max_linear_velocity"
        case maxAngularVelocity = "max_angular_velocity"
        case maxDepenetrationVelocity = "max_depenetration_velocity"
    }

    public func isKinematic(_ body: Int) -> Bool { kinematic?.indices.contains(body) == true && kinematic![body] }
    public func hasGravity(_ body: Int) -> Bool { !(noGravity?.indices.contains(body) == true && noGravity![body]) }
    public func initialTwist(_ body: Int) -> SceneTwist {
        twist?.indices.contains(body) == true ? twist![body] : SceneTwist(linear: .zero, angular: .zero)
    }
}

/// Newton's joint arrays. Three index spaces are involved:
/// - per joint (`count` entries): type, parent, child, X_p, X_c, dof_dim, articulation, label, mimic_*;
/// - per coordinate (`q_start.last` entries): q, target_q;
/// - per dof (`qd_start.last` entries): axis, armature, ke, kd, effort, lower, upper, vel_limit,
///   friction, passive_damping, target_qd, target_mode, damping, and the optional Steel arrays.
public struct SceneJoints: Codable, Sendable {
    public var count: Int
    /// `SceneJointType` codes.
    public var type: [Int]
    /// Parent body, or -1 for the world.
    public var parent: [Int]
    /// Child body.
    public var child: [Int]
    /// Joint frame in the parent body frame (world frame when parent is -1).
    public var xP: [SceneTransform]
    /// Joint frame in the child body frame.
    public var xC: [SceneTransform]
    /// Per-dof axis, in the joint frame.
    public var axis: [SceneVec3]
    /// Per-joint (linear, angular) dof counts. Absent in older exports.
    public var dofDim: [SceneDofDim]?
    /// Per-joint mimic leader joint (-1 none). Absent or empty: none.
    public var mimicJoint: [Int]?
    /// Per-joint mimic coefficients. Absent or empty: none.
    public var mimicCoeffs: [SceneMimicCoefficients]?
    /// CSR starts into the coordinate arrays (`count + 1` entries).
    public var qStart: [Int]
    /// CSR starts into the dof arrays (`count + 1` entries).
    public var qdStart: [Int]
    /// Articulation of each joint; -1 marks a joint outside every articulation (a loop closure).
    public var articulation: [Int]
    /// Initial `Model.joint_enabled` values. Absent or empty: all enabled.
    public var enabled: [Bool]?
    /// Initial coordinates: 1 per prismatic/revolute dof (m or rad), ball (qx qy qz qw), free
    /// (px py pz qx qy qz qw: the child body origin's world pose), one per D6 dof, none for fixed.
    public var q: [Double]
    /// Per-dof rotor inertia added to the mass-matrix diagonal (kg m^2 or kg).
    public var armature: [Double]
    /// Per-dof drive stiffness (N/m or N m/rad). 0 = no position drive.
    public var ke: [Double]
    /// Per-dof drive damping (N s/m or N m s/rad). 0 = no velocity drive.
    public var kd: [Double]
    /// Per-dof drive effort limit (N or N m).
    public var effort: [Double]
    /// Per-dof position limits; |value| >= 1e5 means that side is unlimited (Newton writes +-1e10).
    public var lower: [Double]
    public var upper: [Double]
    /// Per-dof velocity limit; >= 1e5 means unlimited (Newton's default is 1e6).
    public var velLimit: [Double]
    /// Per-dof Coulomb joint friction (N or N m), used when `solver.enable_joint_friction`.
    public var friction: [Double]
    /// Steel's load-dependent joint friction coefficient per dof. Absent or empty: 0.
    public var frictionLoadCoefficient: [Double]?
    /// Newton's passive joint spring per dof and its rest coordinate. Absent or empty: no spring.
    public var springStiffness: [Double]?
    public var springRef: [Double]?
    /// Newton's passive joint damping per dof (N s/m or N m s/rad). Absent: 0.
    public var passiveDamping: [Double]?
    /// Initial position targets, in COORDINATE layout (same length as `q`).
    public var targetQ: [Double]?
    /// Initial velocity targets, per dof.
    public var targetQd: [Double]?
    /// Newton `JointTargetMode` per dof. Written by the exporter, ignored by sim.js.
    public var targetMode: [Int]?
    /// A legacy duplicate of `kd` (Newton's joint_target_kd). Ignored by sim.js.
    public var damping: [Double]?
    /// Newton's `articulation_start`: CSR over joints, articulation count + 1 entries.
    public var articulationStart: [Int]?
    public var label: [String]?
    /// Initial joint velocities per dof (Newton `joint_qd`; conformance exporter only). Absent: the
    /// browser exporter writes none, and free roots take their body's `twist`.
    public var qd: [Double]?
    /// Per-coordinate structural rest positions for cable joints (same layout as `q`). Absent: neutral.
    public var restQ: [Double]?
    /// Per-joint Dahl hysteresis max elastic strain (rad). Absent: 0 (disabled).
    public var dahlEpsMax: [Double]?
    /// Per-joint Dahl hysteresis decay rate. Absent: 0 (disabled).
    public var dahlTau: [Double]?

    enum CodingKeys: String, CodingKey {
        case count, type, parent, child
        case xP = "X_p"
        case xC = "X_c"
        case axis
        case dofDim = "dof_dim"
        case mimicJoint = "mimic_joint"
        case mimicCoeffs = "mimic_coeffs"
        case qStart = "q_start"
        case qdStart = "qd_start"
        case articulation, enabled, q, armature, ke, kd, effort, lower, upper
        case velLimit = "vel_limit"
        case friction
        case frictionLoadCoefficient = "friction_load_coefficient"
        case springStiffness = "spring_stiffness"
        case springRef = "spring_ref"
        case passiveDamping = "passive_damping"
        case targetQ = "target_q"
        case targetQd = "target_qd"
        case targetMode = "target_mode"
        case damping
        case articulationStart = "articulation_start"
        case label, qd
        case restQ = "rest_q"
        case dahlEpsMax = "dahl_eps_max"
        case dahlTau = "dahl_tau"
    }

    /// Bounds beyond this magnitude mean "unlimited" (sim.js's threshold).
    public static let unlimitedThreshold = 1.0e5

    /// The joint's type. Valid after `Scene.load` (codes are checked there).
    public func kind(_ joint: Int) -> SceneJointType { SceneJointType(rawValue: type[joint])! }
    public func coordRange(_ joint: Int) -> Range<Int> { qStart[joint]..<qStart[joint + 1] }
    public func dofRange(_ joint: Int) -> Range<Int> { qdStart[joint]..<qdStart[joint + 1] }
    public var coordCount: Int { qStart.last ?? 0 }
    public var dofCount: Int { qdStart.last ?? 0 }

    /// True when both bounds of the dof are finite limits (in sim.js's sense).
    public func isLimited(dof: Int) -> Bool {
        lower[dof] > -Self.unlimitedThreshold && upper[dof] < Self.unlimitedThreshold
    }
    /// The velocity limit of a dof, or nil when it is unlimited.
    public func velocityLimit(dof: Int) -> Double? { velLimit[dof] < Self.unlimitedThreshold ? velLimit[dof] : nil }
    /// Passive damping of a dof (0 when absent).
    public func passiveDamping(dof: Int) -> Double { value(passiveDamping, dof) }
    public func springStiffness(dof: Int) -> Double { value(springStiffness, dof) }
    public func springRef(dof: Int) -> Double { value(springRef, dof) }
    public func frictionLoadCoefficient(dof: Int) -> Double { value(frictionLoadCoefficient, dof) }
    public func targetQd(dof: Int) -> Double { value(targetQd, dof) }

    /// The mimic leader and coefficients of a joint from the per-joint arrays, if it has one.
    public func mimic(of joint: Int) -> (leader: Int, coefficients: SceneMimicCoefficients)? {
        guard let leaders = mimicJoint, leaders.indices.contains(joint), leaders[joint] >= 0,
            let coeffs = mimicCoeffs, coeffs.indices.contains(joint)
        else { return nil }
        return (leaders[joint], coeffs[joint])
    }

    /// Joints grouped by articulation id in ascending id order, and the joints outside every
    /// articulation (loop closures), each in file order.
    public func articulationGroups() -> (articulations: [[Int]], loopJoints: [Int]) {
        var byId: [Int: [Int]] = [:]
        var loops: [Int] = []
        for j in 0..<count {
            if articulation[j] < 0 { loops.append(j) } else { byId[articulation[j], default: []].append(j) }
        }
        return (byId.keys.sorted().map { byId[$0]! }, loops)
    }

    private func value(_ array: [Double]?, _ dof: Int) -> Double {
        guard let array, array.indices.contains(dof) else { return 0 }
        return array[dof]
    }
}

/// Newton's analytic form of a sphere or capsule shape, kept next to its hull.
public struct ScenePrimitive: Codable, Equatable, Sendable {
    /// 1 = sphere, 2 = capsule.
    public var kind: Int
    /// Radius, m.
    public var r: Double
    /// Capsule half height of the cylindrical part (along the shape's local Z), m; 0 for spheres.
    public var h: Double
}

/// A convex hull in `scene.bin`, in the shape's local frame, scale applied.
public struct SceneHullRef: Codable, Hashable, Sendable {
    /// float32 x y z per vertex (`n == 3 * nv`).
    public var verts: BinRange
    /// float32 (nx, ny, nz, d) per face, outward unit normal with `n . x = d` on the face
    /// (`n == 4 * nf`). Collision hulls only; visual hulls do not have it.
    public var facePlanes: BinRange?
    /// uint32 CSR starts into `face_verts` (`n == nf + 1`).
    public var faceStart: BinRange
    /// uint32 vertex indices of each face polygon, counter-clockwise seen from outside.
    public var faceVerts: BinRange
    /// Vertex count. Absent for visual hulls written by older exports.
    public var nv: Int?
    public var nf: Int

    enum CodingKeys: String, CodingKey {
        case verts
        case facePlanes = "face_planes"
        case faceStart = "face_start"
        case faceVerts = "face_verts"
        case nv, nf
    }
}

/// One collision shape (or a plane).
public struct SceneShape: Codable, Sendable {
    public var label: String?
    /// Object the shape belongs to, as `shapes[].object` in the viewer's style table.
    public var object: String?
    public var color: SceneVec3?
    public var visible: Bool?
    /// Newton's shape index (the exporter drops non-colliding shapes, so it differs from the array
    /// index in general).
    public var sid: Int?
    /// Owning body, or -1 for static world geometry.
    public var body: Int
    /// Shape frame in the body frame (world frame when body is -1).
    public var xf: SceneTransform
    /// Newton `GeoType` code of the source shape.
    public var type: Int
    /// True for an infinite plane: the shape frame's XY plane, normal +Z of the frame.
    public var plane: Bool?
    /// The convex-hull collision geometry for non-plane shapes (optional when a `MESH` shape carries `mesh`).
    public var hull: SceneHullRef?
    /// Triangle mesh collision geometry for `MESH` shapes, in the shape's local frame (scale applied).
    /// When present, conversion cooks a `MeshSDF` instead of falling back to `hull`.
    public var mesh: SceneMeshRef?
    /// Optional `MeshSDF` grid resolution along the longest unpadded axis (8...256; default 96).
    public var sdfResolution: Int?
    /// Optional `MeshSDF` outward padding, in metres (>= 0; default 0.01).
    public var sdfPadding: Double?
    public var prim: ScenePrimitive?
    /// Coulomb friction coefficient.
    public var mu: Double
    /// Contact gap (speculative margin), m. Absent: 0.001.
    public var gap: Double?
    /// Outward offset of the physical contact surface, in metres.
    public var margin: Double?
    /// Steel per-shape adhesion [N]. Absent: 0.
    public var adhesion: Double?
    /// Absent: 0.
    public var restitution: Double?
    public var muTorsional: Double?
    public var muRolling: Double?
    /// Newton collision group: 0 collides with nothing; a positive group with itself and with
    /// negative groups; a negative group with everything except the same negative group. Absent: -1.
    /// See `SceneShape.groupsCollide`.
    public var group: Int?
    /// Newton world index; -1 (default) is shared by every world.
    public var world: Int?
    /// Steel contact dimension (3 = point friction, >= 4 adds torsional/rolling rows). Absent: 3.
    public var condim: Int?
    /// Contact stiffness and damping (Newton shape_material_ke/kd), used by compliant contact. Absent: 0.
    public var ke: Double?
    public var kd: Double?
    /// Steel's minimum torsional patch radius, m. Absent: 0.
    public var torsionRadius: Double?
    /// Box half extents, m (conformance exporter only). Absent: recovered from the hull bounds.
    public var box: SceneVec3?
    /// Newton shape_scale for analytic cylinders, cones, ellipsoids and finite planes.
    public var scale: SceneVec3?

    enum CodingKeys: String, CodingKey {
        case label, object, color, visible, sid, body, xf, type, plane, hull, mesh, prim, mu, gap, margin, adhesion,
            restitution, box, scale
        case sdfResolution = "sdf_resolution"
        case sdfPadding = "sdf_padding"
        case muTorsional = "mu_torsional"
        case muRolling = "mu_rolling"
        case group, world, condim, ke, kd
        case torsionRadius = "torsion_radius"
    }

    /// Cells across the longest side of the padded mesh box (the reference `sdf_max_resolution`).
    public static let defaultSDFResolution = 96
    /// Distance [m] the SDF box extends past the mesh bounds on every side (the reference SDF margin).
    public static let defaultSDFPadding = 0.01

    public var isPlane: Bool { plane == true }
    public var planeHalfExtents: SIMD2<Double>? {
        guard isPlane, let scale, scale.x != 0 || scale.y != 0 else { return nil }
        return SIMD2(scale.x, scale.y)
    }
    public var geoType: SceneGeoType? { isPlane ? .plane : SceneGeoType(rawValue: type) }
    /// Defaults as in sim.js.
    public var resolvedGap: Double { gap ?? 0.001 }
    public var resolvedGroup: Int { group ?? -1 }
    public var resolvedWorld: Int { world ?? -1 }
    public var resolvedCondim: Int { condim ?? 3 }
    public var resolvedSDFResolution: Int { sdfResolution ?? Self.defaultSDFResolution }
    public var resolvedSDFPadding: Double { sdfPadding ?? Self.defaultSDFPadding }

    /// Newton's collision-group rule (`test_group_pair`), as sim.js applies it.
    public static func groupsCollide(_ a: Int, _ b: Int) -> Bool {
        if a == 0 || b == 0 { return false }
        return a > 0 ? (a == b || b < 0) : a != b
    }

    /// Newton's world rule: shapes meet when they share a world or either one is global (-1).
    public static func worldsMeet(_ a: Int, _ b: Int) -> Bool { a < 0 || b < 0 || a == b }
}

/// MuJoCo type/target codes and source endpoints from Newton's equality table.
public struct SceneEquality: Codable, Sendable {
    public var type, target, targetKind, body1, body2, joint1, joint2: Int
    public var world: Int?
    public var torquescale: Double
    public var enabled: Bool

    enum CodingKeys: String, CodingKey {
        case type, target, targetKind = "target_kind", body1, body2, joint1, joint2, world, torquescale, enabled
    }

    public func hasProjection(in document: SceneDocument) -> Bool {
        switch targetKind {
        case 1: // Newton loop joint
            let j = document.joints
            guard j.articulation.indices.contains(target), j.parent.indices.contains(target),
                  j.child.indices.contains(target), j.type.indices.contains(target), j.articulation[target] < 0,
                  j.child[target] >= 0, type == 0 || type == 1 else { return false }
            let expected: SceneJointType = type == 0 || torquescale == 0 ? .ball : .fixed
            return j.type[target] == expected.rawValue &&
                ((body1 == j.parent[target] && body2 == j.child[target])
                || (body2 == j.parent[target] && body1 == j.child[target]))
        case 2: // Newton scalar mimic
            guard type == 2, let rows = document.mimics, rows.indices.contains(target) else { return false }
            return rows[target].follower == joint1 && rows[target].leader == joint2
        default:
            return false
        }
    }
}

/// An equality mimic: `q_follower = c0 + c1 * q_leader` for each coordinate of the follower joint.
public struct SceneMimic: Codable, Equatable, Sendable {
    public var follower: Int
    public var leader: Int
    public var c0: Double
    public var c1: Double
    public var enabled: Bool
}

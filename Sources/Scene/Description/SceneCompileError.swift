// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/// A scene feature the Steel solver model cannot represent exactly. Every rejection names one of
/// these, so a caller (or a test) can tell exactly which part of Newton's model was not compiled.
public enum SceneFeature: String, Sendable, CaseIterable, Equatable {
    /// D6 joints other than a single dof, DISTANCE and CABLE joints.
    case jointType
    /// A FREE joint below the root of its articulation.
    case freeJoint
    /// Articulation structure Steel cannot hold: several roots in one articulation, a joint whose
    /// parent is in another articulation, a body that is the child of no joint or of several.
    case articulationTopology
    /// Loop joints (articulation -1) other than BALL and FIXED, or loop joints with drives, limits,
    /// anisotropic armature/damping.
    case loopJoint
    /// Drives (ke/kd) on BALL or FREE dofs.
    case multiDofDrive
    /// Finite position limits on BALL or FREE dofs.
    case multiDofLimit
    /// Mimic joints and mimic constraints.
    case mimic
    /// Invalid joint friction, or Steel's load-dependent joint friction (not implemented).
    case jointFriction
    /// Passive spring with a nonzero rest coordinate (`spring_ref`), or on a FREE/FIXED joint.
    case passiveSpring
    /// Passive damping on FREE or FIXED joints.
    case passiveDamping
    /// An augmented (implicit) drive with a finite effort limit: Newton clamps only the explicit drive
    /// force; Steel turns a finite effort into a bounded row (Newton's `drive_mode="rows"`).
    case driveEffortLimit
    /// Kinematic (prescribed-motion) bodies.
    case kinematicBody
    /// Nonzero linear damping (Steel applies its linear drag to every body, Newton to free roots).
    case linearDamping
    /// Angular damping that differs between free-root bodies (Steel has one value).
    case angularDamping
    /// Per-body speed caps (`max_linear_velocity`, `max_angular_velocity`).
    case speedCap
    /// Per-body depenetration caps that differ between bodies.
    case depenetrationCap
    /// Collision geometry with no representation: on the built-in narrow phase anything but sphere,
    /// box and capsule; on the contact producer shapes without a hull (ellipsoid, height field).
    case shapeType
    /// More than one collision shape on a dynamic body.
    case multipleShapes
    /// A body shape that is not centered on the body origin and axis-aligned with its (principal) frame.
    case shapeOffset
    /// A plane that is not the z = 0 ground, or a plane on a dynamic body, or several planes.
    case plane
    /// Contact gaps that differ between shapes (Steel has one global margin).
    case contactGap
    /// Friction/restitution combine other than "average", torsional/rolling friction (condim >= 4,
    /// torsion radius), compliant contact.
    case contactMaterial
    /// Collision groups, filters or worlds that cannot be expressed as Steel body-pair exclusions
    /// (for example a body excluded from the ground plane only).
    case collisionFilter
    /// Multi-world structure Steel cannot replicate: global dynamic bodies, worlds with different
    /// topology, world-specific static geometry that differs between worlds.
    case worlds
    /// A Steel solver option without an Steel counterpart (or with a non-default value).
    case solverOption
    /// A convex hull with more vertices than SteelCollision's producers accept
    /// when explicitly budgeted; lenient: reduced from inside to that many
    /// support points, with the deviation reported.
    case hullSize
    /// A triangle-mesh collider exported without its triangles, which collides as its convex hull
    /// (the reference engine collides the concave mesh). Recorded in strict and lenient mode alike:
    /// the importer cannot tell a deliberately convex piece from a lost concave mesh.
    case meshHull
    /// A malformed scene (inconsistent arrays); the reader validates most of this already.
    case malformed
}

/// One feature of a scene that was not compiled exactly.
public struct SceneCompileIssue: Error, Sendable, Equatable, CustomStringConvertible {
    public let feature: SceneFeature
    /// Where in the scene: a JSON path such as `joints[3]` or `solver.friction_mode`.
    public let location: String
    public let detail: String

    public init(_ feature: SceneFeature, _ location: String, _ detail: String) {
        self.feature = feature
        self.location = location
        self.detail = detail
    }

    public var description: String { "\(feature.rawValue) at \(location): \(detail)" }
}

/// Why a scene could not be compiled. Thrown in strict mode at the first unsupported feature.
public enum SceneCompileError: Error, Sendable, Equatable, CustomStringConvertible {
    case unsupported(SceneCompileIssue)

    public var issue: SceneCompileIssue {
        switch self {
        case .unsupported(let issue): return issue
        }
    }

    public var feature: SceneFeature { issue.feature }

    public var description: String { "scene not compiled: \(issue)" }
}

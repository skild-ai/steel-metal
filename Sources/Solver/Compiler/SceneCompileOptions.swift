// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene

/// Where a compiled scene's contacts come from.
public enum SceneContactSource: String, Sendable, CaseIterable, Equatable {
    /// The built-in narrow phase when it represents the scene's collision geometry exactly (spheres,
    /// boxes and capsules, one per body at the body origin, static shapes, the z = 0 ground), else
    /// SteelCollision's contact producer.
    case automatic
    /// Steel's built-in narrow phase; geometry it cannot hold is rejected (strict) or approximated
    /// (lenient), see Documentation/Assets.md.
    case builtIn = "built-in"
    /// SteelCollision's producer (`CompiledScene.contacts`): convex hulls, several offset shapes per
    /// body, planes anywhere, Newton's group, world and shape-pair filtering.
    case producer
}

/// How the compiler treats scene features Steel cannot represent exactly, and how it shapes the
/// result.
public struct SceneCompileOptions: Sendable {
    /// Strict (default): the first unsupported feature throws `SceneCompileError.unsupported`.
    /// Lenient compilation can use the largest of several built-in contact gaps or reduce
    /// oversized hulls. Each approximation is listed in
    /// `CompiledScene.issues`. Features with no approximation at all (topology the tree cannot
    /// hold, CABLE joints, ...) throw in both modes.
    public var lenient: Bool
    /// Select one authored world, keeping shared static and prescribed scenery.
    public var sourceWorld: Int?
    /// Where contacts come from. Default `.automatic`.
    public var contacts: SceneContactSource
    /// Largest convex hull the producer gets; bigger hulls are reduced from inside (reported as
    /// `hullSize`). By default the full raw support map is retained.
    public var maxHullVertices: Int
    /// Allow per-world collider variation (including different shape counts, convex hulls, MeshSDFs,
    /// primitive sizes, poses, and materials) across worlds sharing one dynamics topology.
    /// Enabled automatically by `SceneCompiler.compileBatched`; defaults to `false` for strict
    /// backwards compatibility with `SceneCompiler.compile`.
    package var allowPerWorldColliders: Bool = false
    /// Allow heterogeneous articulation/body/DOF topologies across worlds in a single compiled model.
    package var allowHeterogeneousWorlds: Bool = false

    public init(
        lenient: Bool = false, contacts: SceneContactSource = .automatic,
        maxHullVertices: Int = SceneCompiler.defaultMaxHullVertices, sourceWorld: Int? = nil
    ) {
        self.lenient = lenient
        self.sourceWorld = sourceWorld
        self.contacts = contacts
        self.maxHullVertices = min(SceneCompiler.defaultMaxHullVertices, max(8, maxHullVertices))
    }
}

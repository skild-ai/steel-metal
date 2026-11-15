/// Where a compiled scene's contacts come from.
public enum SceneContactSource: String, Sendable, CaseIterable, Equatable {
    /// The built-in narrow phase when it represents the scene's collision geometry exactly (spheres,
    /// boxes and capsules, one per body at the body origin, static shapes, the z = 0 ground), else
    /// SteelCollision's contact producer.
    case automatic
    /// Steel's built-in narrow phase; geometry it cannot hold is rejected (strict) or approximated
    /// (lenient), see Documentation/Conformance.md.
    case builtIn = "built-in"
    /// SteelCollision's producer (`CompiledScene.contacts`): convex hulls, several offset shapes per
    /// body, planes anywhere, Newton's group, world and shape-pair filtering.
    case producer
}

/// How the compiler treats scene features Steel cannot represent exactly, and how it shapes the
/// result.
public struct SceneCompileOptions: Sendable {
    /// Strict (default): the first unsupported feature throws `SceneCompileError.unsupported`.
    /// Lenient: approximable features are approximated (DISTANCE -> FREE as sim.js does, mixed gaps
    /// -> the largest, oversized hulls reduced, ...) and every such decision is listed in
    /// `CompiledScene.issues`. Features with no approximation at all (topology the tree cannot
    /// hold, CABLE joints, ...) throw in both modes.
    public var lenient: Bool
    /// Where contacts come from. Default `.automatic`.
    public var contacts: SceneContactSource
    /// Largest convex hull the producer gets; bigger hulls are reduced from inside (reported as
    /// `hullSize`). Default `SceneCompiler.defaultMaxHullVertices` (64), which both producers
    /// accept; a Metal-only run can raise it to 256.
    public var maxHullVertices: Int

    public init(
        lenient: Bool = false, contacts: SceneContactSource = .automatic,
        maxHullVertices: Int = SceneCompiler.defaultMaxHullVertices
    ) {
        self.lenient = lenient
        self.contacts = contacts
        self.maxHullVertices = max(8, maxHullVertices)
    }
}

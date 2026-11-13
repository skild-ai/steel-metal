import Foundation
import SteelSceneIO

/// Keys the conformance exporter (Conformance/scene_export.py) adds to `scene.json` that
/// `SteelSceneIO.SceneDocument` does not decode. sim.js ignores them; the compiler needs them for
/// multi-world scenes, initial joint velocities, linear damping and exact box sizes.
///
/// Every key is optional: a scene exported for the browser has none of them, and the compiler then
/// falls back to the documented defaults (one world, joint velocities from free-root twists, no
/// linear damping, box half extents from the hull bounds).
public struct SceneExtensions: Decodable, Sendable {
    public struct Worlds: Decodable, Sendable {
        /// Number of Newton worlds.
        public var count: Int
        /// World of every body (`-1` = global).
        public var body: [Int]
        /// World of every joint (`-1` = global).
        public var joint: [Int]
        /// World of every articulation, indexed by Newton articulation id.
        public var articulation: [Int]?
    }

    struct Joints: Decodable {
        var qd: [Double]?
    }

    struct Bodies: Decodable {
        var linearDamping: [Double]?
        enum CodingKeys: String, CodingKey { case linearDamping = "linear_damping" }
    }

    struct Shape: Decodable {
        var box: [Double]?
    }

    var worldsKey: Worlds?
    var joints: Joints?
    var bodies: Bodies?
    var shapes: [Shape]?

    enum CodingKeys: String, CodingKey {
        case worldsKey = "worlds"
        case joints, bodies, shapes
    }

    public var worlds: Worlds? { worldsKey }
    /// Initial joint velocities per dof (`joints.qd`), if exported.
    public var jointQd: [Double]? { joints?.qd }
    /// Per-body linear damping [1/s], if exported.
    public var linearDamping: [Double]? { bodies?.linearDamping }
    /// Box half extents of shape `index`, if exported.
    public func boxHalfExtents(shape index: Int) -> SIMD3<Double>? {
        guard let shapes, shapes.indices.contains(index), let b = shapes[index].box, b.count == 3 else { return nil }
        return SIMD3(b[0], b[1], b[2])
    }

    public static let none = SceneExtensions(worldsKey: nil, joints: nil, bodies: nil, shapes: nil)

    /// Reads the extension keys from the scene folder's `scene.json`.
    public static func load(folder: URL) throws -> SceneExtensions {
        let url = folder.appendingPathComponent("scene.json")
        return try decode(Data(contentsOf: url))
    }

    /// Reads the extension keys from the contents of a `scene.json`.
    public static func decode(_ json: Data) throws -> SceneExtensions {
        try JSONDecoder().decode(SceneExtensions.self, from: json)
    }
}

import Foundation
import simd
import SteelCore
import SteelMetal

/// Writes a run's body poses as a JSON index plus a raw float32 file.
/// The layout is documented in Documentation/Demos.md ("Trajectory files").
///
/// `<directory>/trajectory.json` describes the scene (static geometry, the
/// dynamic bodies in recorded order and their collision shapes) and the frames;
/// `<directory>/trajectory.bin` holds little-endian float32 records
/// `[frame][world][body][7]` = position x y z, quaternion x y z w.
public final class DemoTrajectoryRecorder {
    public static let format = "steel-demo-trajectory"
    public static let version = 1
    public static let indexName = "trajectory.json"
    public static let dataName = "trajectory.bin"

    public let directory: URL
    private var handle: FileHandle?
    private var index: [String: Any] = [:]
    private var frameIndices: [Int] = []
    private var frameTimes: [Double] = []
    private var floatsPerFrame = 0
    private var writeError: Error?

    public init(directory: URL) {
        self.directory = directory
    }

    func begin(
        scene: PhysicsScene, compiled: SteelCompiledScene,
        configuration config: DemoRunConfiguration, frameDt: Float
    ) {
        // A run may restart (row-capacity growth): start the files afresh.
        try? handle?.close()
        handle = nil
        writeError = nil
        frameIndices = []
        frameTimes = []
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let data = directory.appendingPathComponent(Self.dataName)
            FileManager.default.createFile(atPath: data.path, contents: nil)
            handle = try FileHandle(forWritingTo: data)
            try handle?.truncate(atOffset: 0)
        } catch {
            writeError = error
        }
        let model = compiled.model
        let bodiesPerWorld = compiled.bodyMap.sceneBodyOfSteelBody.count
        floatsPerFrame = model.bodyCount * 7

        func colliders(of body: Int) -> [[String: Any]] {
            scene.colliders.filter { $0.body == body }.map { c in
                var entry: [String: Any] = [
                    "shape": Self.shapeName(c.shape),
                    "size": Self.array(c.size),
                    "localPosition": Self.array(c.localPosition),
                    "localRotation": Self.array(c.localRotation),
                    "collisionEnabled": c.collisionEnabled,
                ]
                if !c.convexHullVertices.isEmpty || c.convexAssetID != nil {
                    entry["convexHull"] = true
                }
                if let color = c.renderColor { entry["color"] = Self.array(color) }
                return entry
            }
        }
        func body(_ index: Int) -> [String: Any] {
            let b = scene.bodies[index]
            var entry: [String: Any] = [
                "sceneBody": index,
                "shape": Self.shapeName(b.shape),
                "size": Self.array(b.size),
                "colliders": colliders(of: index),
            ]
            if !b.isDynamic {
                entry["position"] = Self.array(b.position)
                entry["rotation"] = Self.array(b.rotation)
            }
            return entry
        }
        let dynamic = Set(compiled.bodyMap.sceneBodyOfSteelBody)
        index = [
            "format": Self.format,
            "version": Self.version,
            "demo": scene.name,
            "scale": config.scale,
            "backend": config.backend.description,
            "worlds": config.worlds,
            "bodiesPerWorld": bodiesPerWorld,
            "frameDt": Double(frameDt),
            "substeps": config.substeps,
            "recordEvery": config.recordEvery ?? 1,
            "gravity": Double(scene.settings.gravity),
            "upAxis": "z",
            "data": Self.dataName,
            "layout": "float32 little-endian [frame][world][body][7]: px py pz qx qy qz qw",
            "bodies": compiled.bodyMap.sceneBodyOfSteelBody.map(body),
            "staticBodies": scene.bodies.indices.filter { !dynamic.contains($0) }.map(body),
        ]
    }

    func append(_ frame: DemoFrame) {
        guard writeError == nil, let handle else { return }
        precondition(frame.poses.count * 7 == floatsPerFrame, "pose count does not match the model")
        var floats = [Float]()
        floats.reserveCapacity(floatsPerFrame)
        for pose in frame.poses {
            let q = pose.rotation.vector
            floats += [pose.position.x, pose.position.y, pose.position.z, q.x, q.y, q.z, q.w]
        }
        let data = floats.withUnsafeBytes { Data($0) }
        do { try handle.write(contentsOf: data) } catch {
            writeError = error
            return
        }
        frameIndices.append(frame.index)
        frameTimes.append(frame.time)
    }

    func finish(result: DemoRunResult) throws {
        try handle?.close()
        handle = nil
        if let writeError { throw writeError }
        index["frames"] = frameIndices.count
        index["frameIndices"] = frameIndices
        index["frameTimes"] = frameTimes
        index["framesSimulated"] = result.framesCompleted
        if let error = result.error { index["error"] = error }
        let json = try JSONSerialization.data(
            withJSONObject: index,
            options: [.prettyPrinted, .sortedKeys])
        try json.write(to: directory.appendingPathComponent(Self.indexName))
    }

    static func shapeName(_ shape: BodyShape) -> String {
        switch shape {
        case .box: return "box"
        case .sphere: return "sphere"
        case .capsule: return "capsule"
        case .torus: return "torus"
        case .cylinder: return "cylinder"
        case .cone: return "cone"
        case .ellipsoid: return "ellipsoid"
        }
    }

    static func array(_ v: F3) -> [Double] { [Double(v.x), Double(v.y), Double(v.z)] }
    static func array(_ q: Quat) -> [Double] {
        let v = q.vector
        return [Double(v.x), Double(v.y), Double(v.z), Double(v.w)]
    }
}

import Foundation
import XCTest
@testable import SteelSceneIO

/// The conformance exporter's extra keys (`worlds`, `joints.qd`, `shapes[].box`,
/// `bodies.linear_damping`), read in place from Conformance/golden/multi_world.
final class ExporterKeysTests: XCTestCase {
    static let multiWorld = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("Conformance/golden/multi_world")

    func testDecodesTheExtraKeys() throws {
        let scene = try SteelScene.load(from: Self.multiWorld)
        let worlds = try XCTUnwrap(scene.document.worlds)
        XCTAssertEqual(worlds.count, 4)
        XCTAssertEqual(worlds.body.count, scene.bodies.count)
        XCTAssertEqual(worlds.joint.count, scene.joints.count)
        XCTAssertEqual(scene.joints.qd?.count, scene.joints.dofCount)
        XCTAssertEqual(scene.bodies.linearDamping, [Double](repeating: 0, count: scene.bodies.count))
        XCTAssertEqual(scene.shapes[0].box?.x ?? 0, 0.1, accuracy: 1e-7)
    }

    func testRejectsInconsistentExtraKeys() throws {
        let data = try Data(contentsOf: Self.multiWorld.appendingPathComponent("scene.json"))
        let bin = try Data(contentsOf: Self.multiWorld.appendingPathComponent("scene.bin"))
        func load(_ edit: (inout [String: Any]) -> Void) throws {
            var json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
            edit(&json)
            _ = try SteelScene.load(
                json: JSONSerialization.data(withJSONObject: json), bin: bin, folder: Self.multiWorld)
        }
        XCTAssertThrowsError(
            try load { json in
                var w = json["worlds"] as? [String: Any] ?? [:]
                w["body"] = [0]
                json["worlds"] = w
            }
        ) { XCTAssertEqual(($0 as? SteelSceneError)?.field, "worlds.body") }
        XCTAssertThrowsError(
            try load { json in
                var w = json["worlds"] as? [String: Any] ?? [:]
                var bodies = w["body"] as? [Int] ?? []
                bodies[0] = 9
                w["body"] = bodies
                json["worlds"] = w
            }
        ) { XCTAssertEqual(($0 as? SteelSceneError)?.field, "worlds.body[0]") }
        XCTAssertThrowsError(
            try load { json in
                var j = json["joints"] as? [String: Any] ?? [:]
                j["qd"] = [0.0]
                json["joints"] = j
            }
        ) { XCTAssertEqual(($0 as? SteelSceneError)?.field, "joints.qd") }
        XCTAssertThrowsError(
            try load { json in
                var shapes = json["shapes"] as? [[String: Any]] ?? []
                shapes[0]["box"] = [0.1, -0.1, 0.1]
                json["shapes"] = shapes
            }
        ) { XCTAssertEqual(($0 as? SteelSceneError)?.field, "shapes[0].box") }
    }
}

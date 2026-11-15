import Foundation
@testable import SteelMetal
import SteelNewtonScene
import SteelSceneIO
import XCTest

/// Checks the packer against reference packings: for each scene, a folder holding `manifest.json`
/// (constants, buffer sizes, settings) and the initial bytes of every buffer that is not all zero.
///
/// Set `STEEL_COLORED_SCENES` to the folder of scene folders and `STEEL_COLORED_REFERENCE` to the
/// folder of reference packings to check every scene they share.
final class ColoredScenePackerTests: XCTestCase {
    func testPackingMatchesTheReferenceForEveryScene() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let scenes = environment["STEEL_COLORED_SCENES"], let reference = environment["STEEL_COLORED_REFERENCE"]
        else {
            throw XCTSkip("set STEEL_COLORED_SCENES and STEEL_COLORED_REFERENCE to compare against reference packings")
        }
        let names = try FileManager.default.contentsOfDirectory(atPath: reference).sorted().filter {
            FileManager.default.fileExists(atPath: "\(reference)/\($0)/manifest.json")
                && FileManager.default.fileExists(atPath: "\(scenes)/\($0)/scene.json")
        }
        XCTAssertFalse(names.isEmpty, "no scene has both a scene folder and a reference packing")
        var matched = 0
        for name in names {
            let differences = try Self.differences(
                scene: URL(fileURLWithPath: "\(scenes)/\(name)"),
                reference: URL(fileURLWithPath: "\(reference)/\(name)"))
            if differences.isEmpty {
                matched += 1
            } else {
                XCTFail("\(name): " + differences.prefix(6).joined(separator: "; "))
            }
        }
        print("packer: \(matched) of \(names.count) scenes match their reference packing")
    }

    static func differences(scene: URL, reference: URL) throws -> [String] {
        let packed = try ColoredScenePacker.pack(
            ColoredSceneInput(newtonScene: SteelScene.load(from: scene)), capacities: .reference, sequenced: nil)
        let manifest = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(contentsOf: reference.appendingPathComponent("manifest.json")))
                as? [String: Any])
        var differences: [String] = []
        let constants = try XCTUnwrap(manifest["constants"] as? [String: Any])
        let additions = ColoredScenePacker.additions
        func hasOwnLayout(_ key: String) -> Bool {
            additions.ownLayout.constants.contains(key) || key.hasPrefix(additions.ownLayout.constantPrefix)
        }
        for (key, value) in constants where !additions.omittedConstants.contains(key) && !hasOwnLayout(key) {
            guard let expected = (value as? NSNumber)?.doubleValue else {
                differences.append("constant \(key) is not a number in the reference")
                continue
            }
            guard let actual = packed.constants[key] else {
                differences.append("constant \(key) is missing")
                continue
            }
            if additions.narrowedSwitches.contains(key), actual == 0, expected == 1 { continue }
            if Float(actual) != Float(expected) {
                differences.append("constant \(key) is \(actual), reference \(expected)")
            }
        }
        for key in packed.constants.keys
        where constants[key] == nil && !additions.constants.contains(key) && !hasOwnLayout(key) {
            differences.append("constant \(key) is not in the reference")
        }
        let buffers = try XCTUnwrap(manifest["buffers"] as? [String: [String: Any]])
        for (name, entry) in buffers where !additions.omittedBuffers.contains(name) {
            guard let buffer = ColoredBuffer(rawValue: name), let contents = packed.buffers[buffer] else {
                differences.append("buffer \(name) is missing")
                continue
            }
            let referenceSize = (entry["size"] as? NSNumber)?.intValue ?? -1
            if !additions.ownLayout.buffers.contains(buffer), contents.size != referenceSize {
                differences.append("buffer \(name) has \(contents.size) bytes, reference \(referenceSize)")
            }
            let expected =
                try (entry["file"] as? String).map { try Data(contentsOf: reference.appendingPathComponent($0)) }
                ?? Data(count: contents.size)
            let actual = contents.initial ?? Data(count: contents.size)
            if actual != expected {
                let first =
                    zip(actual, expected).enumerated().first { $0.element.0 != $0.element.1 }?.offset
                    ?? min(actual.count, expected.count)
                differences.append("buffer \(name) differs first at byte \(first) (float or word \(first / 4))")
            }
        }
        for buffer in packed.buffers.keys where buffers[buffer.rawValue] == nil {
            differences.append("buffer \(buffer.rawValue) is not in the reference")
        }
        let settings = try XCTUnwrap(manifest["params"] as? [String: NSNumber])
        let expected = ColoredStepSettings(
            baumgarte: settings["baumgarte"]!.floatValue, maxDepenetration: settings["maxDepenetration"]!.floatValue,
            warmStartScale: settings["warmScale"]!.floatValue, targetFrames: settings["targetFrames"]!.uint32Value,
            drivenDofs: settings["driven"]!.uint32Value, integralCount: settings["integralCount"]!.uint32Value,
            regularization: settings["regularization"]!.floatValue)
        if packed.settings != expected { differences.append("settings are \(packed.settings), reference \(expected)") }
        if packed.substeps != (manifest["substeps"] as? NSNumber)?.intValue
            || packed.iterations != (manifest["iterations"] as? NSNumber)?.intValue
        {
            differences.append("substeps or iterations differ")
        }
        return differences
    }
}

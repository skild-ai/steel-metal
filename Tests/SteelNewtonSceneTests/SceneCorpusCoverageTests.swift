import Foundation
import SteelNewtonScene
import SteelDemos
import SteelNewtonScene
import SteelMetal
import SteelScene
import SteelSceneIO
import XCTest

/// The coverage report of Documentation/Assets.md: every scene folder of a steel-webgpu checkout
/// (STEEL_WEBGPU_SCENES = its assets/scenes folder) is loaded, compiled strictly and leniently,
/// and stepped 120 frames on the CPU oracle and on Metal (serial) from the lenient compilation.
/// Not run by default: the corpus bundles third-party models and is not part of this repository.
/// Run it in release (`swift test -c release --filter SceneCorpusCoverageTests`); set
/// STEEL_COVERAGE_OUT to a file path to also write the table as Markdown, and
/// STEEL_COVERAGE_SCENES to a comma-separated list to run a subset.
final class SceneCorpusCoverageTests: XCTestCase {
    static let frames = 120

    struct Row {
        var name: String
        var load = "-"
        var strict = "-"
        var contacts = "-"
        var lenient = "-"
        var cpu = "-"
        var metal = "-"
        var strictFeature: SceneFeature?
        var lenientFeatures: [SceneFeature] = []

        var markdown: String { "| `\(name)` | \(load) | \(strict) | \(contacts) | \(lenient) | \(cpu) | \(metal) |" }
    }

    func testCorpusCoverage() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["STEEL_WEBGPU_SCENES"] else {
            throw XCTSkip("set STEEL_WEBGPU_SCENES to a steel-webgpu assets/scenes folder")
        }
        let root = URL(fileURLWithPath: path)
        let subset = env["STEEL_COVERAGE_SCENES"].map { Set($0.split(separator: ",").map(String.init)) }
        let names = try FileManager.default.contentsOfDirectory(atPath: path).sorted().filter { name in
            FileManager.default.fileExists(
                atPath: root.appendingPathComponent(name).appendingPathComponent("scene.json").path)
                && subset.map { $0.contains(name) } != false
        }
        var rows: [Row] = []
        for name in names {
            let row = coverage(of: root.appendingPathComponent(name), name: name)
            print("COVERAGE \(row.markdown)")
            rows.append(row)
        }
        let table = Self.report(rows)
        print(table)
        if let out = env["STEEL_COVERAGE_OUT"] {
            try table.write(toFile: out, atomically: true, encoding: .utf8)
        }
        XCTAssertFalse(rows.isEmpty)
        // Every scene must load: a load failure is a reader bug, not a coverage gap.
        XCTAssertTrue(
            rows.allSatisfy { $0.load == "yes" }, rows.filter { $0.load != "yes" }.map(\.name).joined(separator: ", "))
    }

    func coverage(of folder: URL, name: String) -> Row {
        var row = Row(name: name)
        let scene: SteelScene
        do {
            scene = try SteelScene.load(from: folder)
            row.load = "yes"
        } catch {
            row.load = "no: \(error)"
            return row
        }
        do {
            let strict = try SceneCompiler.compile(scene)
            row.strict = "yes"
            row.contacts = strict.contactSource.rawValue
        } catch let error as SceneCompileError {
            row.strict = "`\(error.feature.rawValue)` (\(error.issue.location))"
            row.strictFeature = error.feature
        } catch {
            row.strict = "error: \(error)"
        }
        let compiled: CompiledScene
        do {
            compiled = try SceneCompiler.compile(scene, options: SceneCompileOptions(lenient: true))
            row.contacts = compiled.contactSource.rawValue
            let features = compiled.issues.map(\.feature)
            row.lenientFeatures = Array(Set(features))
            row.lenient =
                features.isEmpty
                ? "exact"
                : Dictionary(grouping: features, by: { $0 }).sorted { $0.key.rawValue < $1.key.rawValue }
                    .map { "`\($0.key.rawValue)`" + ($0.value.count > 1 ? " x\($0.value.count)" : "") }
                    .joined(separator: ", ")
        } catch let error as SceneCompileError {
            row.lenient = "no: `\(error.feature.rawValue)` (\(error.issue.location))"
            row.lenientFeatures = [error.feature]
            return row
        } catch {
            row.lenient = "no: \(error)"
            return row
        }
        row.cpu = step(compiled, .cpu)
        row.metal = step(compiled, .metal)
        return row
    }

    func step(_ compiled: CompiledScene, _ backend: DemoBackend) -> String {
        let clock = ContinuousClock()
        let start = clock.now
        do {
            let outcome = try CompiledSceneRunner(compiled: compiled, backend: backend).run(frames: Self.frames)
            let seconds = (clock.now - start).components
            let wall = Double(seconds.seconds) + Double(seconds.attoseconds) * 1e-18
            guard outcome.finite else { return "non-finite at frame \(outcome.frames)" }
            return String(format: "ok (%.1f s)", wall)
        } catch {
            let text = "\(error)"
            return "fails: "
                + String(text.prefix(140)).replacingOccurrences(of: "|", with: "/")
                .replacingOccurrences(of: "\n", with: " ")
        }
    }

    static func report(_ rows: [Row]) -> String {
        var lines = [
            "| Scene | Loads | Strict compile (first unsupported feature) | Contacts | Lenient compile (approximations) | CPU, \(frames) frames | Metal serial, \(frames) frames |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        lines += rows.map(\.markdown)
        let strictOK = rows.filter { $0.strict == "yes" }.count
        let lenientOK = rows.filter { !$0.lenient.hasPrefix("no") && $0.lenient != "-" }.count
        let cpuOK = rows.filter { $0.cpu.hasPrefix("ok") }.count
        let metalOK = rows.filter { $0.metal.hasPrefix("ok") }.count
        lines.append("")
        lines.append(
            "\(rows.count) scenes: \(rows.filter { $0.load == "yes" }.count) load, \(strictOK) compile strictly, "
                + "\(lenientOK) compile leniently, \(cpuOK) step on the CPU, \(metalOK) step on Metal.")
        var blocking: [SceneFeature: Int] = [:]
        for row in rows { if let f = row.strictFeature { blocking[f, default: 0] += 1 } }
        lines.append("")
        lines.append(
            "First strict rejection, by feature: "
                + blocking.sorted { $0.value > $1.value || ($0.value == $1.value && $0.key.rawValue < $1.key.rawValue) }
                .map { "`\($0.key.rawValue)` \($0.value)" }.joined(separator: ", "))
        var any: [SceneFeature: Int] = [:]
        for row in rows { for f in Set(row.lenientFeatures) { any[f, default: 0] += 1 } }
        lines.append("")
        lines.append(
            "Scenes approximated or rejected per feature (lenient): "
                + any.sorted { $0.value > $1.value || ($0.value == $1.value && $0.key.rawValue < $1.key.rawValue) }
                .map { "`\($0.key.rawValue)` \($0.value)" }.joined(separator: ", "))
        return lines.joined(separator: "\n") + "\n"
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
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

    private func stockScene(_ name: String) throws -> SteelScene {
        let env = ProcessInfo.processInfo.environment
        guard let root = env["STEEL_WEBGPU_SCENES"] else {
            throw XCTSkip("set STEEL_WEBGPU_SCENES to a steel-webgpu assets/scenes folder")
        }
        if let subset = env["STEEL_COVERAGE_SCENES"], !subset.split(separator: ",").contains(Substring(name)) {
            throw XCTSkip("\(name) is outside the selected corpus subset")
        }
        return try SteelScene.load(from: URL(fileURLWithPath: root).appendingPathComponent(name))
    }

    /// Rebuild contacts on each of 480 individual calls, then replay from the authored initial
    /// state with one contact set per four-step frame, as in the stock serial viewer.
    private func checkTrackedBody(
        _ scene: SteelScene, check: (SIMD3<Float>, SIMD3<Float>, String) -> Void
    ) throws {
        let tracked = try XCTUnwrap(scene.document.info?["tracked_body"]?.intValue)
        let compiled = try SceneCompiler.compile(scene, options: .init(lenient: true))
        let binding = try XCTUnwrap(compiled.contacts)
        let kinematics = SteelCPUSolver(model: compiled.model, options: compiled.options)
        let initial = compiled.bodyStates(kinematics.worldBodyStates(compiled.initialState))
        XCTAssertEqual(compiled.substeps, 4)
        XCTAssertTrue(initial.indices.contains(tracked))
        guard initial.indices.contains(tracked) else { return }
        for steps in [1, compiled.substeps] {
            let producer = try binding.makeGPUProducer()
            let solver = try SteelResidentSolver(
                model: compiled.model, initialState: compiled.initialState, producer: producer,
                bodyTargets: binding.bodyTargets, worldOrigins: binding.worldOrigins,
                options: compiled.options, capacity: compiled.capacity,
                articulatedContactResponse: compiled.articulatedContactResponse)
            solver.contactCadence = .perRun(maxSubsteps: steps)
            for _ in stride(from: 0, to: Self.frames * compiled.substeps, by: steps) {
                try solver.run(steps: steps, dt: Float(compiled.dt))
            }
            let context = "\(scene.folder.lastPathComponent), \(steps) substeps per detection"
            XCTAssertGreaterThan(producer.lastWorldPairDemand[0], 0, context)
            var state = compiled.initialState
            try solver.download(into: &state)
            XCTAssertTrue(state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite), context)
            let final = compiled.bodyStates(kinematics.worldBodyStates(state))
            check(initial[tracked].position, final[tracked].position, context)
        }
    }

    func testStockPlateRackSeatsInAuthoredSlotAtBothContactCadences() throws {
        let scene = try stockScene("plate_rack")
        let info = try XCTUnwrap(scene.document.info)
        let plate = try XCTUnwrap(info["tracked_body"]?.intValue)
        let slot = Float(try XCTUnwrap(info["plate_slot_x"]?.doubleValue))
        let halfWidth = Float(try XCTUnwrap(info["plate_slot_half_width"]?.doubleValue))
        func components(_ key: String, count: Int) throws -> [Float] {
            let values = try XCTUnwrap(info[key]?.arrayValue).compactMap(\.doubleValue).map(Float.init)
            return try XCTUnwrap(values.count == count ? values : nil, key)
        }
        let center = try components("plate_center_local", count: 3)
        let rack = try components("rack_origin", count: 3)
        let rotation = try components("plate_goal_rotation", count: 4)
        let goalNormal = simd_quatf(ix: rotation[0], iy: rotation[1], iz: rotation[2], r: rotation[3])
            .act(SIMD3(0, 0, 1))
        let stockInput = try ColoredSceneInput(newtonScene: scene)
        let freeJoint = try XCTUnwrap(stockInput.joints.firstIndex { $0.child == plate && $0.kind == .free })
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        for (fresh, shift) in [(true, 0.0), (false, 0.0), (true, -0.0005), (false, -0.0005)] {
            var input = stockInput
            input.bodies[plate].pose.position.x += shift
            input.joints[freeJoint].coordinates[0] += shift
            let solver = try ColoredSolver(
                scene: ColoredScenePacker.pack(input), device: device, keepsGPUWarm: false)
            solver.detectsContactsEverySubstep = fresh
            var peak = solver.bodyFrame(plate).position.z
            for _ in 0..<scene.document.targetFrames {
                let command = try solver.step()
                command.waitUntilCompleted()
                if let error = command.error { throw error }
                peak = max(peak, solver.bodyFrame(plate).position.z)
            }
            try solver.checkCapacity()
            let pose = solver.bodyFrame(plate)
            let q = simd_quatf(vector: pose.orientation)
            let point = pose.position + q.act(SIMD3(center[0], center[1], center[2]))
            let normal = q.act(SIMD3(0, 0, 1))
            let velocity = try solver.bodyTwists(world: 0)[plate]
            let cadence = fresh ? "fresh contacts" : "refreshed contacts"
            let context = "\(cadence), start shift \(shift * 1000) mm"
            XCTAssertGreaterThan(peak, 0.25, context)
            XCTAssertLessThan(abs(point.x - slot), halfWidth, context)
            XCTAssertLessThan(abs(pose.position.y - rack[1]), 0.04, context)
            XCTAssertTrue((0.07..<0.16).contains(pose.position.z), context)
            XCTAssertGreaterThan(abs(simd_dot(normal, goalNormal)), cos(15 * .pi / 180), context)
            XCTAssertLessThan(simd_length_squared(velocity.linear) + simd_length_squared(velocity.angular), 0.25 * 0.25, context)
        }
    }

    func testStockCupFoamSettlesInTheTrayAtBothContactCadences() throws {
        let scene = try stockScene("cup_unpacking")
        let foam = try XCTUnwrap(scene.document.info?["unpack_pieces"]?.arrayValue).compactMap(\.intValue)
        XCTAssertFalse(foam.isEmpty)
        let input = try ColoredSceneInput(newtonScene: scene)
        XCTAssertTrue(input.options.warmStart)
        XCTAssertTrue(input.shapes.contains { $0.torsionRadius > 0 })
        let solver = try ColoredSolver(scene: ColoredScenePacker.pack(input),
                                       device: XCTUnwrap(MTLCreateSystemDefaultDevice()), keepsGPUWarm: false)
        for fresh in [true, false] {
            let context = fresh ? "fresh contacts" : "refreshed contacts"
            solver.reset()
            solver.detectsContactsEverySubstep = fresh
            for _ in 0..<scene.document.targetFrames {
                let command = try solver.step()
                command.waitUntilCompleted()
                if let error = command.error { throw error }
            }
            try solver.checkCapacity()
            let inTray = foam.filter { body in
                let p = solver.bodyFrame(body).position
                return (0...0.36).contains(p.x) && (0...0.36).contains(p.y)
            }
            // The authored bins sit on the tabletop. Allow a few ejected pieces;
            // every piece remaining within the tray must be above its floor and asleep.
            XCTAssertGreaterThanOrEqual(inTray.count, foam.count - 6, context)
            XCTAssertTrue(inTray.allSatisfy { solver.bodyFrame($0).position.z >= 0.02 }, context)
            let awake = solver.bodyAwake()
            XCTAssertTrue(inTray.allSatisfy { !awake[$0] }, context)
        }
    }

    func testStockLavaFigureLandsInsidePotAtBothContactCadences() throws {
        let scene = try stockScene("lava_fall")
        let base = try XCTUnwrap(scene.shapes.firstIndex { $0.body < 0 && $0.geoType == .cylinder })
        let center = SIMD3<Float>(scene.shapes[base].xf.position)
        let baseHalfHeight = Float(try XCTUnwrap(scene.curvedScale(ofShape: base)).y)
        let radius = Float(try XCTUnwrap(scene.document.info?["pot_radius"]?.doubleValue))
        let rimHeight = Float(try XCTUnwrap(scene.document.info?["pot_height"]?.doubleValue))
        try checkTrackedBody(scene) { start, end, context in
            XCTAssertGreaterThan(start.z, rimHeight, context)
            XCTAssertLessThan(simd_length(SIMD2(end.x - center.x, end.y - center.y)), radius, context)
            XCTAssertGreaterThan(end.z, center.z + baseHalfHeight, context)
            XCTAssertLessThan(end.z, rimHeight, context)
        }
    }

    func testStockToyTrainRollsAlongItsLaneAtBothContactCadences() throws {
        let scene = try stockScene("toy_train")
        // Newton shape IDs 103 and 104 are the two parallel curb boxes along the parking lane.
        let rails = scene.shapes.indices.filter { [103, 104].contains(scene.shapes[$0].sid ?? -1) }
        XCTAssertEqual(rails.count, 2)
        guard rails.count == 2 else { return }
        let x = rails.map { Float(scene.shapes[$0].xf.position.x) }.sorted()
        let railHull = try XCTUnwrap(scene.hull(ofShape: rails[0]))
        let laneStart = Float(scene.shapes[rails[0]].xf.position.y) + (try XCTUnwrap(railHull.vertices.map(\.y).min()))
        let wheelRadius = Float(try XCTUnwrap(scene.document.info?["wheel_radius"]?.doubleValue))
        try checkTrackedBody(scene) { start, end, context in
            XCTAssertGreaterThan(end.x, x[0], context)
            XCTAssertLessThan(end.x, x[1], context)
            XCTAssertGreaterThan(end.y, laneStart, context)
            XCTAssertLessThan(end.y, start.y - wheelRadius, context)
            // The tracked chassis origin is at ground level when supported by its free wheels.
            XCTAssertLessThan(abs(end.z), 0.1 * wheelRadius, context)
        }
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

    func step(_ compiled: CompiledScene, _ backend: SteelBackend) -> String {
        let clock = ContinuousClock()
        let start = clock.now
        do {
            let outcome = try compiled.run(frames: Self.frames, on: backend)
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

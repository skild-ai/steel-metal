// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Foundation
import Scene
import Solver
import XCTest

final class SceneFolderSolverTests: XCTestCase {
    private func folder() -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }

    private func scene() -> SceneDescription {
        var scene = SceneDescription(name: "Free box")
        scene.bodies = [.box(name: "Box", mass: 1, halfExtents: .one)]
        scene.joints = [.free("Base", child: 0, pose: .translation(0, 0, 2))]
        scene.shapes = [.init(body: 0, geometry: .box(halfExtents: .one))]
        return scene
    }

    private func snapshot(_ options: SteelOptions) throws -> [String: JSONValue] {
        let encoder = JSONEncoder()
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "Infinity", negativeInfinity: "-Infinity", nan: "NaN")
        return try JSONDecoder().decode([String: JSONValue].self, from: encoder.encode(options))
    }

    func testDirectFolderCompilePreservesDefaultAndCustomSolverOptions() throws {
        var custom = scene()
        custom.solver.options.beta = 0.31
        custom.solver.options.contactSpeculativeScale = 0.75
        custom.solver.options.velocityLimitActivationFraction = 0.57
        custom.solver.options.contactWarmStart = false
        custom.solver.options.closureWarmStart = true
        custom.solver.options.impactModel = .steelBias
        custom.solver.options.frictionModel = .newtonFixedNormal
        custom.solver.options.massMatrixRelativeLoad = 0.003
        custom.solver.options.impactCompletionIterations = 5
        custom.solver.options.contactGapGate = 0.25
        custom.solver.options.sleepSteps = 77
        for authored in [scene(), custom] {
            let url = folder()
            let before = try SceneCompiler.compile(authored).options
            try SceneFolderWriter.write(authored, to: url)
            let reopened = try SteelScene.load(from: url)
            let after = try SceneCompiler.compile(reopened).options
            XCTAssertEqual(reopened.solver.number("baumgarte"), Double(before.beta))
            XCTAssertEqual(reopened.solver.number("contact_speculative_scale"), Double(before.contactSpeculativeScale))
            XCTAssertEqual(
                reopened.solver.number("velocity_limit_activation_fraction"),
                Double(before.velocityLimitActivationFraction))
            XCTAssertEqual(reopened.solver.bool("contact_warmstart"), before.contactWarmStart)
            XCTAssertEqual(try snapshot(before), try snapshot(after))
            let file = url.appendingPathComponent("scene.json")
            let doc = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: file))
            let native = try XCTUnwrap(doc["steel_metal_solver"]?.objectValue)
            XCTAssertNil(native["integrator"])
            XCTAssertEqual(native["frictionModel"], .string(before.frictionModel.rawValue))
            XCTAssertEqual(native["impactModel"], .string(before.impactModel.rawValue))
            XCTAssertNotNil(native["massMatrixRelativeLoad"])
            XCTAssertNil(native["beta"])
            XCTAssertNil(native["contactWarmStart"])
            XCTAssertEqual(native["closureWarmStart"], before.closureWarmStart ? .bool(true) : nil)
        }
    }

    func testPortableFieldsRemainEditableAndLegacyFoldersKeepNewtonDefaults() throws {
        let url = folder()
        var authored = scene()
        authored.solver.options.frictionModel = .steelMetal  // not Newton's default
        try SceneFolderWriter.write(authored, to: url)
        let file = url.appendingPathComponent("scene.json")
        var doc = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: file))
        var solver = try XCTUnwrap(doc["solver"]?.objectValue)
        solver["baumgarte"] = .number(0.375)
        solver["contact_warmstart"] = .bool(false)
        doc["solver"] = .object(solver)
        try JSONEncoder().encode(doc).write(to: file)
        let edited = try SceneCompiler.compile(SteelScene.load(from: url)).options
        XCTAssertEqual(edited.beta, 0.375)
        XCTAssertFalse(edited.contactWarmStart)
        XCTAssertEqual(edited.frictionModel, .steelMetal)

        doc.removeValue(forKey: "steel_metal_solver")
        doc.removeValue(forKey: "solver")
        try JSONEncoder().encode(doc).write(to: file)
        let legacy = try SceneCompiler.compile(SteelScene.load(from: url)).options
        XCTAssertEqual(legacy.beta, 0.2)
        XCTAssertEqual(legacy.contactSpeculativeScale, 1)
        XCTAssertEqual(legacy.velocityLimitActivationFraction, 0)
        XCTAssertFalse(legacy.contactWarmStart)
        XCTAssertFalse(legacy.closureWarmStart)
        XCTAssertEqual(legacy.frictionModel, .newtonFixedNormal)
        XCTAssertEqual(legacy.massMatrixRelativeLoad, 0)
    }

    func testMalformedNativeSettingsFailOnDirectCompile() throws {
        let url = folder()
        try SceneFolderWriter.write(scene(), to: url)
        let file = url.appendingPathComponent("scene.json")
        var doc = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: file))
        let invalid: [[String: JSONValue]] = [
            ["beta": .number(0.2)], ["impactModel": .string("unknown")], ["integrator": .string("kineticFlows")],
            ["notAnOption": .number(1)],
            ["constraintFamilies": .object(["articulation": .number(-1), "freeBody": .number(4)])],
        ]
        for fields in invalid {
            doc["steel_metal_solver"] = .object(fields)
            try JSONEncoder().encode(doc).write(to: file)
            XCTAssertThrowsError(try SceneCompiler.compile(SteelScene.load(from: url)))
        }
    }

    func testFoldersRecordingSemiImplicitEulerStillOpen() throws {
        let url = folder()
        try SceneFolderWriter.write(scene(), to: url)
        let file = url.appendingPathComponent("scene.json")
        var doc = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: file))
        var native = try XCTUnwrap(doc["steel_metal_solver"]?.objectValue)
        let expected = try snapshot(SceneCompiler.compile(SteelScene.load(from: url)).options)
        native["integrator"] = .string("semiImplicitEuler")
        doc["steel_metal_solver"] = .object(native)
        try JSONEncoder().encode(doc).write(to: file)
        XCTAssertEqual(try snapshot(SceneCompiler.compile(SteelScene.load(from: url)).options), expected)
    }

    func testStrictSerialImportAcceptsSleepMotionThreshold() throws {
        let url = folder()
        try SceneFolderWriter.write(scene(), to: url)
        let file = url.appendingPathComponent("scene.json")
        var doc = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: file))
        doc.removeValue(forKey: "steel_metal_solver")
        var solver = doc["solver"]?.objectValue ?? [:]
        solver["enable_sleeping"] = .bool(true)
        solver["sleep_motion_threshold"] = .number(0.001)
        doc["solver"] = .object(solver)
        try JSONEncoder().encode(doc).write(to: file)

        let compiled = try SceneCompiler.compile(SteelScene.load(from: url))
        XCTAssertTrue(compiled.options.sleepEnabled)
        XCTAssertEqual(compiled.options.sleepMotionThreshold, 0.001, accuracy: 1e-7)

        solver["sleep_motion_threshold"] = .number(-0.001)
        doc["solver"] = .object(solver)
        try JSONEncoder().encode(doc).write(to: file)
        XCTAssertThrowsError(try SceneCompiler.compile(SteelScene.load(from: url)))
    }
}

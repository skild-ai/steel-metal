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
        custom.solver.options.frictionModel = .patch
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
        authored.solver.options.frictionModel = .point  // not the default (.patch)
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
        XCTAssertEqual(edited.frictionModel, .point)

        doc.removeValue(forKey: "steel_metal_solver")
        doc.removeValue(forKey: "solver")
        try JSONEncoder().encode(doc).write(to: file)
        let legacy = try SceneCompiler.compile(SteelScene.load(from: url)).options
        XCTAssertEqual(legacy.beta, 0.2)
        XCTAssertEqual(legacy.contactSpeculativeScale, 1)
        XCTAssertEqual(legacy.velocityLimitActivationFraction, 0)
        XCTAssertFalse(legacy.contactWarmStart)
        XCTAssertFalse(legacy.closureWarmStart)
        XCTAssertEqual(legacy.frictionModel, .patch)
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

    func testExplicitFrictionModeRejectsConflictingLegacyAnchorBeta() throws {
        let url = folder()
        try SceneFolderWriter.write(scene(), to: url)
        let file = url.appendingPathComponent("scene.json")
        var base = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: file))
        base.removeValue(forKey: "steel_metal_solver")

        func loadWithSolver(_ solver: [String: JSONValue]) throws -> SteelScene {
            var doc = base
            doc["solver"] = .object(solver)
            try JSONEncoder().encode(doc).write(to: file)
            return try SteelScene.load(from: url)
        }

        // Conflicting explicit friction_mode + friction_anchor_beta must be rejected on both importers.
        for conflicting: [String: JSONValue] in [
            ["friction_mode": .string("point"), "friction_anchor_beta": .number(0.2)],
            ["friction_mode": .string("patch"), "friction_anchor_beta": .number(0)],
            ["friction_mode": .string("bisection"), "friction_anchor_beta": .number(0.2)],
        ] {
            let loaded = try loadWithSolver(conflicting)
            XCTAssertThrowsError(try SceneCompiler.compile(loaded))
            XCTAssertThrowsError(try ColoredSceneInput(newtonScene: loaded))
        }

        // Matching explicit modes and legacy fixed_normal / omitted modes must resolve as expected.
        let valid: [([String: JSONValue], SteelFrictionModel, ColoredSceneInput.FrictionMode)] = [
            (["friction_mode": .string("point"), "friction_anchor_beta": .number(0)], .point, .point),
            (["friction_mode": .string("patch"), "friction_anchor_beta": .number(0.2)], .patch, .patch),
            (["friction_mode": .string("fixed_normal"), "friction_anchor_beta": .number(0)], .point, .point),
            (["friction_mode": .string("fixed_normal"), "friction_anchor_beta": .number(0.2)], .patch, .patch),
            (["friction_anchor_beta": .number(0)], .point, .point),
            (["friction_anchor_beta": .number(0.2)], .patch, .patch),
        ]
        for (solver, expectedSerial, expectedColored) in valid {
            let loaded = try loadWithSolver(solver)
            XCTAssertEqual(try SceneCompiler.compile(loaded).options.frictionModel, expectedSerial)
            XCTAssertEqual(try ColoredSceneInput(newtonScene: loaded).options.frictionMode, expectedColored)
        }
    }

    func testContactTorsionDeviceAndRetiredNewtonFrictionDefaults() throws {
        let url = folder()
        try SceneFolderWriter.write(scene(), to: url)
        let file = url.appendingPathComponent("scene.json")
        var base = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: file))
        base.removeValue(forKey: "steel_metal_solver")
        if case .array(var shapes) = base["shapes"], !shapes.isEmpty, case .object(var shape0) = shapes[0] {
            shape0["torsion_radius"] = .number(0.01)
            shapes[0] = .object(shape0)
            base["shapes"] = .array(shapes)
        }

        func load(_ solver: [String: JSONValue]) throws -> SteelScene {
            var doc = base
            doc["solver"] = .object(solver)
            try JSONEncoder().encode(doc).write(to: file)
            return try SteelScene.load(from: url)
        }

        // Retired Newton friction defaults still import cleanly on both paths.
        let withDefaults = try load([
            "contact_torsion_device": .bool(true),
            "contact_friction_scale": .number(1.0),
            "contact_friction_position_iterations": .number(-1),
            "contact_friction_gap_max": .null,
            "contact_shared_anchor": .bool(false),
            "contact_friction_shared_anchor": .bool(false),
            "free_rigid_torsional_friction": .null,
            "free_rigid_rolling_friction": .null,
        ])
        XCTAssertNoThrow(try SceneCompiler.compile(withDefaults))
        XCTAssertNoThrow(try ColoredSceneInput(newtonScene: withDefaults))

        // contact_torsion_device=false and unset under Newton propagation selector fail closed.
        for bad: [String: JSONValue] in [
            ["solve_mode": .string("colored"), "articulated_contact_response": .string("propagation"), "contact_torsion_device": .bool(false)],
            ["solve_mode": .string("colored"), "articulated_contact_response": .string("propagation")],
        ] {
            let loaded = try load(bad)
            XCTAssertThrowsError(try NewtonSceneConversion.description(of: loaded, acceptsColoredSolveMode: true)) {
                XCTAssertTrue(String(describing: $0).contains("contact_torsion_device"), "\($0)")
            }
            XCTAssertThrowsError(try ColoredSceneInput(newtonScene: loaded)) {
                XCTAssertTrue(String(describing: $0).contains("contact_torsion_device"), "\($0)")
            }
        }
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

    func testPropagationIntervalAndClosureRankFloorMappingAndRejection() throws {
        let url = folder()
        try SceneFolderWriter.write(scene(), to: url)
        let file = url.appendingPathComponent("scene.json")
        var base = try JSONDecoder().decode([String: JSONValue].self, from: Data(contentsOf: file))
        base.removeValue(forKey: "steel_metal_solver")

        func loadWithSolver(_ solver: [String: JSONValue]) throws -> SteelScene {
            var doc = base
            doc["solver"] = .object(solver)
            try JSONEncoder().encode(doc).write(to: file)
            return try SteelScene.load(from: url)
        }

        // 1. propagation_interval = 1 vs 5 in serial propagation reflects distinctly in SteelOptions.
        let prop1 = try SceneCompiler.compile(loadWithSolver([
            "articulated_contact_response": .string("propagation"),
            "propagation_interval": .number(1),
        ])).options
        let prop5 = try SceneCompiler.compile(loadWithSolver([
            "articulated_contact_response": .string("propagation"),
            "propagation_interval": .number(5),
        ])).options
        XCTAssertEqual(prop1.propagationInterval, 1)
        XCTAssertEqual(prop5.propagationInterval, 5)
        XCTAssertNotEqual(try snapshot(prop1), try snapshot(prop5))

        // 2. closure_rank_floor = 0.0001 vs 0.0005 reflects distinctly in SteelOptions.
        let floor1 = try SceneCompiler.compile(loadWithSolver([
            "direct_loop_closure": .bool(true),
            "closure_rank_floor": .number(0.0001),
        ])).options
        let floor5 = try SceneCompiler.compile(loadWithSolver([
            "direct_loop_closure": .bool(true),
            "closure_rank_floor": .number(0.0005),
        ])).options
        XCTAssertTrue(floor1.closureDirectSolve)
        XCTAssertEqual(try XCTUnwrap(floor1.closureDirectPivotFloor), 0.0001, accuracy: 1e-8)
        XCTAssertEqual(try XCTUnwrap(floor5.closureDirectPivotFloor), 0.0005, accuracy: 1e-8)
        XCTAssertEqual(floor1.effectiveClosureDirectPivotFloor, 0.0001, accuracy: 1e-8)
        XCTAssertEqual(floor5.effectiveClosureDirectPivotFloor, 0.0005, accuracy: 1e-8)
        XCTAssertNotEqual(try snapshot(floor1), try snapshot(floor5))

        // 3. Reject unsupported propagation_interval combinations & invalid values (including UInt32 overflow).
        for bad: [String: JSONValue] in [
            ["articulated_contact_response": .string("immediate"), "propagation_interval": .number(3)],
            ["articulated_contact_response": .string("propagation"), "propagation_interval": .number(0)],
            ["articulated_contact_response": .string("propagation"), "propagation_interval": .number(-1)],
            ["articulated_contact_response": .string("propagation"), "propagation_interval": .number(4_294_967_296)],
            ["direct_loop_closure": .bool(true), "closure_rank_floor": .number(-0.0001)],
            ["direct_loop_closure": .bool(true), "closure_rank_floor": .number(0.005)], // >= default pivotShift (1e-3)
        ] {
            let loaded = try loadWithSolver(bad)
            XCTAssertThrowsError(try SceneCompiler.compile(loaded), "expected rejection for \(bad)")
        }

        // Upper boundary UInt32.max (4294967295) is accepted cleanly in serial propagation.
        let propMax = try SceneCompiler.compile(loadWithSolver([
            "articulated_contact_response": .string("propagation"),
            "propagation_interval": .number(4_294_967_295),
        ])).options
        XCTAssertEqual(propMax.propagationInterval, Int(UInt32.max))

        // Colored mode accepts propagation_interval=1 and rejects propagation_interval=3 and non-default closure_rank_floor.
        let coloredOk = try loadWithSolver([
            "solve_mode": .string("colored"),
            "articulated_contact_response": .string("propagation"),
            "propagation_interval": .number(1),
            "closure_rank_floor": .number(0.0001),
        ])
        XCTAssertNoThrow(try NewtonSceneConversion.description(of: coloredOk, acceptsColoredSolveMode: true))
        XCTAssertNoThrow(try ColoredSceneInput(newtonScene: coloredOk))

        let coloredBadInterval = try loadWithSolver([
            "solve_mode": .string("colored"),
            "articulated_contact_response": .string("propagation"),
            "propagation_interval": .number(3),
        ])
        XCTAssertThrowsError(try NewtonSceneConversion.description(of: coloredBadInterval, acceptsColoredSolveMode: true))
        XCTAssertThrowsError(try ColoredSceneInput(newtonScene: coloredBadInterval))

        let coloredBadFloor = try loadWithSolver([
            "solve_mode": .string("colored"),
            "articulated_contact_response": .string("propagation"),
            "closure_rank_floor": .number(0.0005),
        ])
        XCTAssertThrowsError(try ColoredSceneInput(newtonScene: coloredBadFloor))

        // 4. SceneFolderWriter round-trip preserves custom propagationInterval & closureDirectPivotFloor.
        let rtUrl = folder()
        var custom = scene()
        custom.solver.articulatedContactResponse = .propagation
        custom.solver.options.propagationInterval = 4
        custom.solver.options.closureDirectPivotFloor = 0.0004
        try SceneFolderWriter.write(custom, to: rtUrl)
        let reopened = try SceneCompiler.compile(SteelScene.load(from: rtUrl))
        XCTAssertEqual(reopened.options.propagationInterval, 4)
        XCTAssertEqual(try XCTUnwrap(reopened.options.closureDirectPivotFloor), 0.0004, accuracy: 1e-8)
    }
}

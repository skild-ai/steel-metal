// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Foundation
import Scene
import SteelViewer
@testable import SteelViewerEditor
import XCTest

final class EditorSolverRoundTripTests: XCTestCase {
    private func folder() -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }

    func testEachRobotKeepsItsNativeOptionsWhenTheFirstIsRemoved() throws {
        var firstModel = SceneDescription.editorBox(half: SIMD3(repeating: 0.01))
        var secondModel = firstModel
        firstModel.solver.options.impactCompletionIterations = 3
        firstModel.solver.options.frictionAnchorBeta = 0.33
        firstModel.solver.options.sleepSteps = 13
        firstModel.solver.options.sleepQuietTime = 0.2
        secondModel.solver = .init(options: SteelOptions(), articulatedContactResponse: .propagation)
        secondModel.solver.options.constraintFamilies = .init(articulation: 7, freeBody: 9, propagation: 8)
        secondModel.solver.options.observables = [.contactForce]
        secondModel.solver.options.pinchBlocks = true
        var scene = EditorScene()
        scene.addTable()
        let first = scene.addRobot(firstModel)
        scene.addRobot(secondModel)
        let url = folder()
        try scene.save(to: url)
        var opened = try EditorScene.load(from: url)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        for (before, after) in zip(scene.entities, opened.entities) {
            XCTAssertEqual(
                try encoder.encode(EditorSolverSettings(value: before.model.solver)),
                try encoder.encode(EditorSolverSettings(value: after.model.solver)))
        }
        let primary = opened.description.solver.options
        XCTAssertEqual(primary.impactCompletionIterations, 3)
        XCTAssertEqual(primary.frictionAnchorBeta, 0.33)
        XCTAssertEqual(primary.sleepSteps, 13)
        XCTAssertEqual(primary.sleepQuietTime, 0.2)
        XCTAssertEqual(primary.contactGapGate, .infinity)
        opened.remove(first)
        let next = opened.description.solver
        XCTAssertEqual(next.options.constraintFamilies, secondModel.solver.options.constraintFamilies)
        XCTAssertEqual(next.options.observables, [.contactForce])
        XCTAssertTrue(next.options.pinchBlocks)
        XCTAssertEqual(next.articulatedContactResponse, .propagation)
    }

    func testOldManifestUsesFolderSettingsAndRobotlessSceneUsesNativeDefaults() throws {
        var scene = EditorScene()
        scene.addTable()
        let baseOnly = folder()
        try scene.save(to: baseOnly)
        let noRobot = try EditorScene.load(from: baseOnly)
        XCTAssertEqual(noRobot.description.solver.options.iterations, SceneDescription.Solver.defaultOptions.iterations)
        var model = SceneDescription.editorBox(half: SIMD3(repeating: 0.01))
        model.solver.options.jointLimitActivationGap = 0.125
        scene.addRobot(model)
        let url = folder()
        try scene.save(to: url)
        let file = url.appendingPathComponent("editor.json")
        var doc = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: file)) as? [String: Any])
        var instances = try XCTUnwrap(doc["entities"] as? [[String: Any]])
        XCTAssertNil(instances[0]["solver"])
        instances[1].removeValue(forKey: "solver")
        doc["entities"] = instances
        try JSONSerialization.data(withJSONObject: doc).write(to: file)
        let legacy = try EditorScene.load(from: url)
        XCTAssertEqual(legacy.description.solver.options.jointLimitActivationGap, 0.125)
        XCTAssertEqual(legacy.description.solver.options.impactModel, .steelBias)
    }

    func testSnapshotPreservesColoredModeAndRestoresMissingOptionDefaults() throws {
        let original = SceneDescription.Solver(solveMode: .colored)
        let encoded = try JSONEncoder().encode(EditorSolverSettings(value: original))
        var raw = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        var options = try XCTUnwrap(raw["options"] as? [String: Any])
        options.removeValue(forKey: "contactWarmStart")
        options.removeValue(forKey: "pinchBlocks")
        options["integrator"] = "semiImplicitEuler"
        raw["options"] = options
        let data = try JSONSerialization.data(withJSONObject: raw)
        let restored = try JSONDecoder().decode(EditorSolverSettings.self, from: data).value
        XCTAssertEqual(restored.solveMode, .colored)
        XCTAssertEqual(restored.articulatedContactResponse, .propagation)
        XCTAssertEqual(restored.options.contactWarmStart, original.options.contactWarmStart)
        XCTAssertEqual(restored.options.pinchBlocks, original.options.pinchBlocks)
        XCTAssertEqual(restored.options.jointLimitActivationGap, original.options.jointLimitActivationGap)
        XCTAssertEqual(restored.options.contactGapGate, .infinity)
        options["integrator"] = "kineticFlows"
        raw["options"] = options
        let unsupported = try JSONSerialization.data(withJSONObject: raw)
        XCTAssertThrowsError(try JSONDecoder().decode(EditorSolverSettings.self, from: unsupported))
        options.removeValue(forKey: "integrator")
        var bad = original
        bad.options.contactRegularization = .nan
        XCTAssertThrowsError(try JSONEncoder().encode(EditorSolverSettings(value: bad)))
        options["constraintFamilies"] = ["articulation": -1, "freeBody": 4]
        raw["options"] = options
        let corrupted = try JSONSerialization.data(withJSONObject: raw)
        XCTAssertThrowsError(try JSONDecoder().decode(EditorSolverSettings.self, from: corrupted))
    }

    func testTwoLinkArmAndTiltedCubeReplayOnMetalAfterReopen() throws {
        let robot = try XCTUnwrap(EditorCatalog().robots.first { $0.name == "Two-link arm" })
        let model = try SceneEditor.importRobot(at: robot.url).scene
        var authored = EditorScene()
        authored.addTable()
        authored.addRobot(model)
        let cube = authored.addCube()
        XCTAssertTrue(
            authored.configure(
                cube, position: SIMD3(0.15, -0.10, 0.38), rotation: SIMD3(12, 19, 7),
                fixed: false, size: SIMD3(0.03, 0.035, 0.04)))
        let url = folder()
        try authored.save(to: url)
        let reopened = try EditorScene.load(from: url)
        let expected = authored.description, actual = reopened.description
        XCTAssertEqual(actual.solver.options.jointLimitActivationGap, expected.solver.options.jointLimitActivationGap)
        XCTAssertEqual(actual.solver.options.impactModel, expected.solver.options.impactModel)
        XCTAssertEqual(actual.solver.options.frictionModel, expected.solver.options.frictionModel)
        XCTAssertEqual(actual.solver.solveMode, expected.solver.solveMode)
        XCTAssertEqual(actual.solver.articulatedContactResponse, expected.solver.articulatedContactResponse)
        let before = try SimulationSession(content: .description(expected), backend: .metal)
        let after = try SimulationSession(content: .description(actual), backend: .metal)
        var maxQ: Float = 0, maxQD: Float = 0
        for _ in 0..<60 {
            try before.step()
            try after.step()
            XCTAssertEqual(before.state.q.count, after.state.q.count)
            XCTAssertEqual(before.state.qd.count, after.state.qd.count)
            for (a, b) in zip(before.state.q, after.state.q) {
                XCTAssertTrue(a.isFinite && b.isFinite)
                maxQ = max(maxQ, abs(a - b))
            }
            for (a, b) in zip(before.state.qd, after.state.qd) {
                XCTAssertTrue(a.isFinite && b.isFinite)
                maxQD = max(maxQD, abs(a - b))
            }
        }
        XCTAssertLessThanOrEqual(maxQ, 1e-5)
        XCTAssertLessThanOrEqual(maxQD, 1e-4)
    }
}

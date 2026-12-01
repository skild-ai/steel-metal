// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import SteelNewtonScene
import SteelScene
import SteelNewtonScene
@testable import SteelSceneIO
import XCTest
import SteelControl

final class BakedTargetPlaybackTests: XCTestCase {
    /// `Tests/SteelSceneIOTests/Fixtures/synthetic_driven`: two driven revolute joints, three 60 Hz rows.
    static let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("SteelSceneIOTests/Fixtures/synthetic_driven")

    func testMapsColumnsToTheDofsOfTheFirstSimulatedArticulation() throws {
        let scene = try SteelScene.load(from: Self.fixture)
        let compiled = try SceneCompiler.compile(scene, options: SceneCompileOptions(lenient: true))
        let dofs = try BakedTargetPlayback.drivenDofs(scene: scene, compiled: compiled)
        XCTAssertEqual(dofs.count, scene.targets.driven)
        XCTAssertEqual(dofs, (0..<scene.targets.driven).map { compiled.steelDofOfSceneDof[$0] })
    }

    func testInterpolatesAtTheMidpointLikeSimJS() throws {
        let scene = try SteelScene.load(from: Self.fixture)
        let compiled = try SceneCompiler.compile(scene, options: SceneCompileOptions(lenient: true))
        let playback = try BakedTargetPlayback(scene: scene, compiled: compiled)
        let layout = ControlLayout(model: compiled.model)
        try playback.prepare(for: layout)
        let arrays = Arrays(worlds: layout.worlds, coordinates: layout.coordinatesPerWorld, dofs: layout.dofsPerWorld)
        let dt = 1.0 / 240
        for substep in [0, 3, 5, 100] {
            let time = Double(substep) * dt
            arrays.run(playback, at: time, period: dt)
            let expected = scene.targets.sample(atFrame: (time + dt / 2) * 60 - 0.5)
            for (column, dof) in playback.dofs.enumerated() {
                XCTAssertEqual(
                    arrays.position[dof], expected[column], accuracy: 1e-6, "substep \(substep) column \(column)")
            }
        }
    }

    func testHeldTargetsUseTheFloorSample() throws {
        let targets = SceneTargets(frames: 3, driven: 1, held: true, integralCount: 0, values: [1, 2, 3])
        let playback = try BakedTargetPlayback(targets: targets, dofs: [0])
        let arrays = Arrays(worlds: 1, coordinates: 1, dofs: 1)
        arrays.run(playback, at: 1.5 / 60, period: 1.0 / 60)
        XCTAssertEqual(arrays.position, [2])
        arrays.run(playback, at: 10, period: 1.0 / 60)
        XCTAssertEqual(arrays.position, [3])
    }

    func testRejectsMismatchedColumns() {
        let targets = SceneTargets(frames: 2, driven: 2, held: false, integralCount: 0, values: [0, 0, 0, 0])
        XCTAssertThrowsError(try BakedTargetPlayback(targets: targets, dofs: [0]))
        let empty = SceneTargets(frames: 0, driven: 0, held: false, integralCount: 0, values: [])
        XCTAssertThrowsError(try BakedTargetPlayback(targets: empty, dofs: []))
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import simd
import Scene
import Solver
import XCTest
@testable import SteelViewer
@testable import SteelViewerRender

/// The window's player: the session steps on its own thread, the main thread only draws.
@MainActor
final class ConcurrentPlayerTests: XCTestCase {
    private func player(
        _ content: SimulationContent, backend: SteelBackend, playing: Bool = false
    ) throws -> ConcurrentSessionPlayer {
        let stage = try ViewerStage.session(content, backend: backend, playing: playing, concurrent: true)
        let player = try XCTUnwrap(stage.player as? ConcurrentSessionPlayer)
        addTeardownBlock { await MainActor.run { player.stop() } }
        return player
    }

    /// Polls the runner's snapshot (its thread does not need the main run loop).
    private func wait(
        _ player: ConcurrentSessionPlayer, timeout: Double = 20,
        until done: (SimulationRunner.Snapshot) -> Bool
    ) throws {
        let deadline = Date().addingTimeInterval(timeout)
        while !done(player.snapshot) {
            guard Date() < deadline else { return XCTFail("timed out; frame \(player.snapshot.frame)") }
            usleep(1000)
        }
    }

    private func maxDistance(_ a: [Transform], _ b: [Transform]) -> Float {
        zip(a, b).map { simd_distance($0.position, $1.position) }.max() ?? .infinity
    }

    func testSingleStepIsExactlyOneFrameAndAPausedSceneDoesNotDrift() throws {
        let content = Fixtures.probe()
        let player = try player(content, backend: .metal)
        player.stepOnce()
        try wait(player) { $0.frame == 1 }
        usleep(200_000)
        XCTAssertEqual(player.snapshot.frame, 1, "a paused scene does not drift")
        XCTAssertEqual(player.snapshot.time, Double(content.frameDt), accuracy: 1e-9)

        // The same frame as a session stepped on this thread, poses from the GPU publication.
        let reference = try SimulationSession(content: content, backend: .metal)
        try reference.step()
        player.advance(wallSeconds: 0)
        let shown = try XCTUnwrap(player.renderScene.shownPoses).poses()
        XCTAssertLessThan(maxDistance(shown, reference.bodyPoses()), 1e-5)

        for _ in 0..<3 { player.stepOnce() }
        try wait(player) { $0.frame == 4 }
        player.reset()
        try wait(player) { $0.frame == 0 }
        player.advance(wallSeconds: 0)
        let reset = try XCTUnwrap(player.renderScene.shownPoses).poses()
        let initial = try SimulationSession(content: content, backend: .metal).bodyPoses()
        XCTAssertLessThan(maxDistance(reset, initial), 1e-5, "reset shows the initial state")
    }

    func testPlayingFollowsTheWallClockAndSpeed() throws {
        let player = try player(Fixtures.probe(), backend: .cpu)
        let start = ContinuousClock.now
        player.isPlaying = true
        usleep(600_000)
        let elapsed = (ContinuousClock.now - start) / .seconds(1)
        XCTAssertEqual(player.snapshot.time, elapsed, accuracy: 0.15, "one simulated second per second")
        player.isPlaying = false
        try wait(player) { !$0.isPlaying }
        let paused = player.snapshot.time
        usleep(200_000)
        XCTAssertEqual(player.snapshot.time, paused, "pausing stops the clock")
        XCTAssertNil(player.status.realTimeFactor)
    }

    func testSettingsApplyBetweenFramesAndBadOnesAreRefused() throws {
        let content = Fixtures.probe()
        let player = try player(content, backend: .metal)
        var settings = player.snapshot.settings
        settings.substeps = 4
        settings.iterations = 3
        player.apply(settings)
        player.stepOnce()
        try wait(player) { $0.frame == 1 }
        XCTAssertEqual(player.snapshot.settings.substeps, 4)
        XCTAssertEqual(player.snapshot.statistics.substeps, 4)
        XCTAssertEqual(player.status.substeps, 4)

        settings.articulatedContactResponse = .propagation
        player.apply(settings)
        player.stepOnce()
        try wait(player) { $0.frame == 2 }
        XCTAssertEqual(player.snapshot.settings.articulatedContactResponse, .propagation)
        XCTAssertEqual(player.status.backend, "metal")
        XCTAssertEqual(player.status.solverPath, "metal, propagation response, built-in contacts")
        XCTAssertEqual(player.snapshot.lastApplied, "solver rebuilt from the current state (history cleared)")

        var bad = settings
        bad.substeps = 0
        player.apply(bad)
        player.stepOnce()
        try wait(player) { $0.frame == 3 }
        XCTAssertNotNil(player.snapshot.settingsError)
        XCTAssertEqual(player.snapshot.settings, settings, "a refused change leaves the settings as they were")
    }

    func testSolverPublishedPosesMatchKinematicsOnEveryBackend() throws {
        let content = try Fixtures.folder(Fixtures.sceneIO("ragdoll"), worlds: 2)
        for backend in SteelBackend.allCases {
            let session = try SimulationSession(content: content, backend: backend)
            try session.step(frames: 5)
            let scene = try RenderScene(
                device: try XCTUnwrap(MTLCreateSystemDefaultDevice()), visuals: content.visuals,
                worlds: content.worlds, poses: session.bodyPoses())
            let poses = try PoseRing(scene: scene).slots[0]
            try session.publishPoses(into: poses)
            XCTAssertLessThan(maxDistance(poses.poses(), session.bodyPoses()), 1e-4, "\(backend)")
        }
    }

    func testConvexGeometrySwitchKeepsPublishedPosesAndSolver() throws {
        // Only the colliders need an anchor. Both views must bind the same pose ring.
        let hull = try ConvexHull(points: [.zero, SIMD3(0.1, 0, 0), SIMD3(0, 0.1, 0), SIMD3(0, 0, 0.1)])
        var d = SceneDescription(name: "two pieces")
        d.bodies = [.box(name: "moving", mass: 1, halfExtents: SIMD3(repeating: 0.1))]
        d.joints = [.free("moving", child: 0, pose: .translation(0, 0, 1))]
        d.shapes = [
            .ground(), .init(body: 0, geometry: .convexHull(hull)),
            .init(body: 0, pose: .translation(0.2, 0, 0), geometry: .convexHull(hull)),
            .init(body: nil, pose: .translation(2, 0, 0), geometry: .convexHull(hull)),
        ]
        d.visuals = [.init(body: 0, geometry: .shape(.sphere(radius: 0.12)))]
        for i in 1..<d.shapes.count { d.shapes[i].visible = false }
        let content = try SimulationContent.description(d)
        let stage = try ViewerStage.session(content, backend: .metal, playing: false, concurrent: true)
        let player = try XCTUnwrap(stage.player as? ConcurrentSessionPlayer)
        defer { player.stop() }
        let settings = SettingsModel(stage: stage, player: player)
        XCTAssertFalse(settings.drawsCollision)
        XCTAssertEqual(player.renderScene.visuals.shapes.count, 1)
        player.stepOnce()
        try wait(player) { $0.frame == 1 }
        player.advance(wallSeconds: 0)
        let poses = try XCTUnwrap(player.renderScene.shownPoses)
        for collision in [true, false] {
            settings.reload(choices: settings.choices, drawsCollision: collision)
            XCTAssertNil(settings.reloadError)
            XCTAssertTrue(stage.player === player)
            XCTAssertTrue(player.renderScene.shownPoses === poses)
            XCTAssertEqual(player.snapshot.frame, 1)
            XCTAssertEqual(player.renderScene.visuals.shapes.count, collision ? 3 : 1)
            if collision {
                let pieces = player.renderScene.visuals.shapes.filter { $0.attachment == .body(0) }
                XCTAssertEqual(pieces.count, 2)
                XCTAssertNotEqual(pieces[0].color, pieces[1].color)
                guard case .mesh(let vertices, let triangles, _) = pieces[0].geometry else {
                    return XCTFail("expected hull")
                }
                XCTAssertEqual(vertices.count, 4)
                XCTAssertEqual(triangles.count, 4)
            }
        }
    }

    func testSettingsPanelReloadsWithOtherWorldsAndKeepsSolverSettings() throws {
        let content = try Fixtures.folder(Fixtures.sceneIO("ragdoll"))
        let stage = try ViewerStage.session(content, backend: .metal, playing: false, concurrent: true)
        XCTAssertNotNil(stage.settingsPanel, "the window's session has a settings panel")
        let player = try XCTUnwrap(stage.player as? ConcurrentSessionPlayer)
        let model = SettingsModel(stage: stage, player: player)
        model.change { $0.iterations = 4 }
        var choices = model.choices
        choices.worlds = 3
        model.reload(choices: choices, drawsCollision: false)
        XCTAssertNil(model.reloadError)
        let reloaded = try XCTUnwrap(stage.player as? ConcurrentSessionPlayer)
        addTeardownBlock { await MainActor.run { reloaded.stop() } }
        XCTAssertFalse(reloaded === player, "a new player for the rebuilt content")
        XCTAssertEqual(reloaded.content.worlds, 3)
        XCTAssertEqual(reloaded.renderScene.worlds, 3)
        XCTAssertEqual(reloaded.snapshot.settings.iterations, 4, "solver settings carry over")
        XCTAssertEqual(model.choices.worlds, 3)
    }
}

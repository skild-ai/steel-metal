import Foundation
import Metal
import simd
import SteelCore
import SteelDemos
import SteelMetal
import XCTest
@testable import SteelViewer
@testable import SteelViewerRender

/// The window's player: the session steps on its own thread, the main thread only draws.
@MainActor
final class ConcurrentPlayerTests: XCTestCase {
    private func player(_ content: SimulationContent, backend: DemoBackend, playing: Bool = false) throws -> ConcurrentSessionPlayer {
        let stage = try ViewerStage.session(content, backend: backend, playing: playing, concurrent: true)
        let player = try XCTUnwrap(stage.player as? ConcurrentSessionPlayer)
        addTeardownBlock { await MainActor.run { player.stop() } }
        return player
    }

    /// Polls the runner's snapshot (its thread does not need the main run loop).
    private func wait(_ player: ConcurrentSessionPlayer, timeout: Double = 20,
                      until done: (SimulationRunner.Snapshot) -> Bool) throws {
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
        let content = try SimulationContent.demo(named: "pyramid", configuration: Fixtures.configuration())
        let player = try player(content, backend: .metal(.serial))
        player.stepOnce()
        try wait(player) { $0.frame == 1 }
        usleep(200_000)
        XCTAssertEqual(player.snapshot.frame, 1, "a paused scene does not drift")
        XCTAssertEqual(player.snapshot.time, Double(content.frameDt), accuracy: 1e-9)

        // The same frame as a session stepped on this thread, poses from the GPU publication.
        let reference = try SimulationSession(content: content, backend: .metal(.serial))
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
        let initial = try SimulationSession(content: content, backend: .metal(.serial)).bodyPoses()
        XCTAssertLessThan(maxDistance(reset, initial), 1e-5, "reset shows the initial state")
    }

    func testPlayingFollowsTheWallClockAndSpeed() throws {
        let player = try player(Fixtures.probe(), backend: .cpu, playing: true)
        let start = Date()
        usleep(600_000)
        let elapsed = Date().timeIntervalSince(start)
        XCTAssertEqual(player.snapshot.time, elapsed, accuracy: 0.15, "one simulated second per second")
        player.isPlaying = false
        try wait(player) { !$0.isPlaying }
        let paused = player.snapshot.time
        usleep(200_000)
        XCTAssertEqual(player.snapshot.time, paused, "pausing stops the clock")
        XCTAssertNil(player.status.realTimeFactor)
    }

    func testSettingsApplyBetweenFramesAndBadOnesAreRefused() throws {
        let content = try SimulationContent.demo(named: "pyramid", configuration: Fixtures.configuration())
        let player = try player(content, backend: .metal(.serial))
        var settings = player.snapshot.settings
        settings.substeps = 4
        settings.iterations = 3
        player.apply(settings)
        player.stepOnce()
        try wait(player) { $0.frame == 1 }
        XCTAssertEqual(player.snapshot.settings.substeps, 4)
        XCTAssertEqual(player.snapshot.statistics.substeps, 4)
        XCTAssertEqual(player.status.substeps, 4)

        settings.select(solveMode: .colored)
        XCTAssertEqual(settings.articulatedContactResponse, .propagation, "Newton: colored requires propagation")
        player.apply(settings)
        player.stepOnce()
        try wait(player) { $0.frame == 2 }
        XCTAssertEqual(player.snapshot.settings.backend, .metal(.colored))
        XCTAssertEqual(player.status.backend, "metal-colored")
        XCTAssertEqual(player.status.solverPath, "metal-colored, propagation response, built-in contacts")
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
        let content = try SimulationContent.demo(named: "robotdrop", configuration: Fixtures.configuration(worlds: 2))
        for backend in DemoBackend.all {
            let session = try SimulationSession(content: content, backend: backend)
            try session.step(frames: 5)
            let scene = try RenderScene(device: try XCTUnwrap(MTLCreateSystemDefaultDevice()), visuals: content.visuals,
                                        worlds: content.worlds, poses: session.bodyPoses())
            let poses = try PoseRing(scene: scene).slots[0]
            try session.publishPoses(into: poses, fromSolver: true)
            XCTAssertLessThan(maxDistance(poses.poses(), session.bodyPoses()), 1e-4, "\(backend)")
        }
    }

    func testSettingsPanelReloadsWithOtherWorldsAndKeepsSolverSettings() throws {
        let content = try SimulationContent.demo(named: "pyramid", configuration: Fixtures.configuration())
        let stage = try ViewerStage.session(content, backend: .metal(.serial), playing: false, concurrent: true)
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

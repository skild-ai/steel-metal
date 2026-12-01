// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Combine
import Foundation
import SteelMetal
import SteelViewerRender

/// The settings panel's state: the session's settings as last applied, the render quality and the
/// content choices, refreshed from the runner a few times a second. The panel only edits values;
/// the session applies them between frames (`SimulationSession.apply(_:)`), so all of it is
/// testable without a window.
@MainActor
public final class SettingsModel: ObservableObject {
    public let stage: ViewerStage
    @Published public private(set) var settings: SimulationSettings
    @Published public private(set) var settingsError: String?
    /// The solver path actually running and what the last change did.
    @Published public private(set) var solverPath = ""
    @Published public private(set) var lastApplied: String?
    @Published public private(set) var reloadError: String?
    @Published public var quality: RenderQuality {
        didSet { if quality != oldValue { stage.quality = quality } }
    }
    @Published public private(set) var choices: ContentChoices
    @Published public private(set) var drawsCollision = false
    private var timer: Timer?
    /// The content as loaded or last reloaded (with its own visuals, not the collision shapes).
    private var baseContent: SimulationContent

    public init(stage: ViewerStage, player: ConcurrentSessionPlayer) {
        self.stage = stage
        let snapshot = player.snapshot
        settings = snapshot.settings
        baseContent = player.content
        quality = stage.quality
        choices = player.content.choices
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.refresh() }
        }
    }

    deinit { timer?.invalidate() }

    var player: ConcurrentSessionPlayer? { stage.player as? ConcurrentSessionPlayer }
    public var content: SimulationContent { baseContent }

    /// Applies a change to the settings (between two simulation frames).
    public func change(_ edit: (inout SimulationSettings) -> Void) {
        var new = settings
        edit(&new)
        guard new != settings else { return }
        settings = new
        player?.apply(new)
    }

    func refresh() {
        guard let player else { return }
        let snapshot = player.snapshot
        if snapshot.settings != settings { settings = snapshot.settings }
        if snapshot.settingsError != settingsError { settingsError = snapshot.settingsError }
        if snapshot.solverPath != solverPath { solverPath = snapshot.solverPath }
        if snapshot.lastApplied != lastApplied { lastApplied = snapshot.lastApplied }
    }

    /// Builds the content again with `choices` and draws its visuals or its collision shapes;
    /// this resets the simulation. The current solver settings are carried over where they fit.
    public func reload(choices new: ContentChoices, drawsCollision collision: Bool) {
        guard let current = player else { return }
        do {
            var content = baseContent
            if new != choices {
                guard baseContent.canReload else { return }
                content = try baseContent.reloaded(new)
            }
            var shown = content
            if collision, let shapes = content.collisionVisuals { shown.visuals = shapes }
            // Another mode starts from the content's own settings, on Metal for the colored step,
            // keeping only the gravity scale; the same mode keeps the current settings.
            var next = settings
            if new.mode != choices.mode {
                next = SimulationSettings(content: content, backend: new.mode == .colored ? .metal : settings.backend)
                next.gravityScale = settings.gravityScale
            }
            let player = try ConcurrentSessionPlayer.make(
                shown, settings: next, playing: current.isPlaying,
                speed: current.speed, textures: stage.textures)
            try stage.replace(player: player)
            settings = next
            baseContent = content
            choices = new
            drawsCollision = collision
            reloadError = nil
        } catch {
            reloadError = "\(error)"
        }
    }
}

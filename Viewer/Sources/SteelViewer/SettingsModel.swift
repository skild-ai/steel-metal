// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Combine
import Foundation
import Scene
import Solver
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
        didSet {
            if quality != oldValue {
                stage.quality = quality
                if stage.quality != quality { quality = stage.quality }
            }
        }
    }
    @Published public private(set) var choices: ContentChoices
    @Published public private(set) var drawsCollision = false
    @Published private(set) var selectedObject: InspectedObject?
    @Published private(set) var frictionOverrides: [ContactObject: Float]
    private var timer: Timer?
    /// The content as loaded or last reloaded (with its own visuals, not the collision shapes).
    private var baseContent: SimulationContent

    public init(stage: ViewerStage, player: ConcurrentSessionPlayer) {
        self.stage = stage
        let snapshot = player.snapshot
        settings = snapshot.settings
        frictionOverrides = snapshot.frictionOverrides
        baseContent = player.content
        quality = stage.quality
        choices = player.content.choices
        drawsCollision = player.drawsCollision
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

    func click(at ray: PointerRay, doubleClick: Bool) {
        guard doubleClick || selectedObject != nil, let player else { return }
        let hit = player.object(at: ray, showsGround: stage.rendererOptions.showsGroundPlane)
        if doubleClick, let hit {
            selectedObject = hit
            stage.showsSettings = true
        } else if hit == nil || hit?.isGround == true {
            selectedObject = nil
        }
    }

    func setFriction(_ value: Float?, for selection: InspectedObject) {
        guard selection == selectedObject, let object = selection.object, let player,
            player.objectFriction[object] != nil, frictionOverrides[object] != value
        else { return }
        frictionOverrides[object] = value
        player.runner.send(.setFriction(object, value))
    }

    func refresh() {
        guard let player else { return }
        let snapshot = player.snapshot
        if snapshot.settings != settings { settings = snapshot.settings }
        if snapshot.settingsError != settingsError { settingsError = snapshot.settingsError }
        if snapshot.solverPath != solverPath { solverPath = snapshot.solverPath }
        if snapshot.lastApplied != lastApplied { lastApplied = snapshot.lastApplied }
    }

    /// Switches drawing and picking while the runner keeps the current simulation.
    public func showCollisionShapes(_ on: Bool) {
        guard let player else { return }
        do {
            try player.showCollisionShapes(on)
            stage.refreshSceneOptions()
            if quality != stage.quality { quality = stage.quality }
            drawsCollision = on
            reloadError = nil
        } catch {
            reloadError = "\(error)"
        }
    }

    /// Rebuilds content for new solver choices and carries over the current display and settings.
    public func reload(choices new: ContentChoices, drawsCollision collision: Bool) {
        guard new != choices else { return showCollisionShapes(collision) }
        guard let current = player, baseContent.canReload else { return }
        do {
            let content = try baseContent.reloaded(new)
            // Another mode starts from the content's own settings, on Metal for the colored step,
            // keeping only the gravity scale; the same mode keeps the current settings.
            var next = settings
            if new.mode != choices.mode {
                next = SimulationSettings(content: content, backend: new.mode == .colored ? .metal : settings.backend)
                next.gravityScale = settings.gravityScale
            }
            let player = try ConcurrentSessionPlayer.make(
                content, settings: next, playing: current.isPlaying,
                speed: current.speed, textures: stage.textures, drawsCollision: collision)
            try stage.replace(player: player)
            if quality != stage.quality { quality = stage.quality }
            selectedObject = nil
            frictionOverrides = player.snapshot.frictionOverrides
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

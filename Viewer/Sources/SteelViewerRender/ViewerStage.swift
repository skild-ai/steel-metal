// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import SwiftUI
import MetalSimRenderer

/// Connects a `Player` to the renderer: before every frame the renderer draws (in a window or
/// headless), the stage lets the player advance by the elapsed wall-clock time.
@MainActor
public final class ViewerStage: ObservableObject, GPUSimRendererSource {
    public private(set) var player: Player
    public let renderer: GPUSimRenderer
    /// The last failure the renderer reported.
    public private(set) var rendererError: String?
    private var lastDraw: ContinuousClock.Instant?

    /// The images every scene this stage draws may use (the renderer's material library).
    public let textures: SceneTextures
    /// Whether this GPU supports HQ ray tracing (`metal-sim-renderer` `qualityBeta`).
    public let deviceSupportsHQ: Bool
    /// Whether both this GPU and the active scene support HQ ray tracing.
    @Published public private(set) var supportsHQ: Bool
    /// Whether this GPU supports Open Image Denoise 3 in HQ mode.
    public let supportsOIDN3: Bool

    /// Creates a renderer for the player's scene, with its textures, and points the
    /// camera at the scene's default view.
    public init(
        player: Player, device: MTLDevice,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws {
        self.player = player
        textures = player.renderScene.textures
        let gpuHQ = GPUSimRenderer.supportsHQ(device: device)
        deviceSupportsHQ = gpuHQ
        let sceneHQ = player.renderableScene.renderSupportsRayTracing
        supportsHQ = gpuHQ && sceneHQ
        supportsOIDN3 = GPUSimRenderer.supportsOIDN3(device: device)
        let initialQuality = try RenderQuality.fromEnvironment(environment)
        if initialQuality.mode == .hq && !(gpuHQ && sceneHQ) {
            throw ViewerError.rendering(
                gpuHQ
                    ? "HQ ray tracing is not supported for this scene"
                    : "HQ ray tracing is not supported on this GPU")
        }
        do {
            renderer = try GPUSimRenderer(device: device, scene: nil, materials: textures.library)
        } catch {
            throw ViewerError.rendering("cannot create the renderer: \(error)")
        }
        quality = initialQuality
        rendererOptions = GPUSimRenderOptions(showsGroundPlane: player.renderScene.visuals.showsGround)
        quality.apply(to: &rendererOptions, sceneHasGround: player.renderScene.visuals.showsGround)
        renderer.source = self
        renderer.automaticallyFramesScene = false
        resetCamera()
    }

    public var rendererOptions: GPUSimRenderOptions
    /// The Fast/HQ render switches; the window's view reads `resolutionScale`.
    public var quality: RenderQuality {
        didSet {
            if quality.mode == .hq && !supportsHQ {
                quality.mode = .fast
            }
            quality.apply(to: &rendererOptions, sceneHasGround: player.renderScene.visuals.showsGround)
            if quality.resolutionScale != oldValue.resolutionScale { resolutionDidChange?() }
        }
    }
    public var renderScene: (any GPUSimRenderableScene)? { player.renderableScene }

    public func rendererWillDrawFrame() {
        beforeFrame?()
        let now = ContinuousClock.now
        let elapsed = lastDraw.map { now - $0 } ?? .zero
        lastDraw = now
        player.advance(wallSeconds: Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18)
        lastAdvanceSeconds = (ContinuousClock.now - now) / .seconds(1)
    }

    /// Main-thread seconds the last `rendererWillDrawFrame` spent in the player.
    public private(set) var lastAdvanceSeconds = 0.0
    /// Renderer milliseconds per frame (CPU draw call plus GPU execution), smoothed.
    public private(set) var renderMilliseconds: Double?

    /// Records a drawn frame whose draw call spent `rendererSeconds` in the renderer itself.
    func didDraw(rendererSeconds: Double) {
        let gpu = renderer.lastFrameGPUMilliseconds / 1000
        let sample = (rendererSeconds + gpu) * 1000
        renderMilliseconds = renderMilliseconds.map { $0 + (sample - $0) * 0.1 } ?? sample
    }
    /// Called first thing before every drawn frame (window diagnostics such as GPU capture).
    public var beforeFrame: (() -> Void)?

    public func rendererDidFail(_ message: String) { rendererError = message }

    /// Plays something else from the next frame on (content rebuilt with other choices); the old
    /// player is stopped. The camera stays. The new scene must have been built with this stage's
    /// `textures`, since the renderer keeps its material library.
    public func replace(player new: Player) throws {
        guard new.renderScene.textures === textures else {
            throw ViewerError.rendering("the new scene was built with other textures than the renderer holds")
        }
        player.stop()
        player = new
        refreshSceneOptions()
    }

    /// Reapplies scene-dependent options and HQ support after the player changes its drawing.
    public func refreshSceneOptions() {
        let canUseHQ = deviceSupportsHQ && player.renderableScene.renderSupportsRayTracing
        if supportsHQ != canUseHQ { supportsHQ = canUseHQ }
        if quality.mode == .hq && !supportsHQ {
            quality.mode = .fast
        }
        quality.apply(to: &rendererOptions, sceneHasGround: player.renderScene.visuals.showsGround)
    }

    /// Called when `quality.resolutionScale` changes (the window's view resizes its drawable).
    var resolutionDidChange: (() -> Void)?

    /// The settings panel's content, when the player has settings (installed by `SteelViewer`).
    public var settingsPanel: (() -> AnyView)?
    @Published public var showsSettings = false
    /// A completed primary click in the viewport. Drags are handled by the camera or mouse spring.
    public var objectClicked: ((_ ray: PointerRay, _ doubleClick: Bool) -> Void)?

    /// The camera the stage started with: the scene's view, framing every world.
    public func resetCamera() {
        OrbitCamera(player.renderScene.camera).apply(to: renderer)
    }
}

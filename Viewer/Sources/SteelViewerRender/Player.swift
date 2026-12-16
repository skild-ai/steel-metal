// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import MetalSimRenderer

/// Advances playback between drawn frames and keeps the render poses current.
/// The window and headless renderer use the same interface.
@MainActor
public protocol Player: AnyObject {
    var renderScene: RenderScene { get }
    var renderableScene: any GPUSimRenderableScene { get }
    var isPlaying: Bool { get set }
    /// Simulated seconds per wall-clock second while playing (1 = real time).
    var speed: Double { get set }
    /// Whether `speed` has an effect (an external loop runs at its own pace).
    var supportsSpeed: Bool { get }
    /// Called before every drawn frame with the wall-clock seconds since the previous one.
    func advance(wallSeconds: Double)
    /// Advances one frame at the next draw, also while paused.
    func stepOnce()
    func reset()
    var status: PlayerStatus { get }

    // Mouse spring (see `PointerPull`); picking uses the poses on screen.
    /// Whether `ray` hits a body that may be pulled (the pointer then shows an open hand).
    func canPull(at ray: PointerRay) -> Bool
    /// Grabs the pullable body `ray` hits first; false when it hits none.
    func grab(_ ray: PointerRay) -> Bool
    /// Moves the target to where `ray` meets the drag plane.
    func drag(_ ray: PointerRay)
    /// Moves the drag plane towards the camera or away from it by a wheel turn of `wheelPixels`.
    func changePullDepth(wheelPixels: Float, eye: SIMD3<Float>)
    /// Lets go.
    func release()
    /// The grab point on the body as drawn, and the target, while a body is held.
    var pullLine: PullLine? { get }
    /// Stops background work (a simulation thread) when the viewer closes.
    func stop()

    // Interactive arm keyboard control (WASDQE end-effector + R/F gripper).
    /// Whether the loaded scene contains a controllable robot arm.
    var hasArmControl: Bool { get }
    /// Updates the continuous arm velocity / gripper input from held keys.
    func setArmControlInput(_ input: ArmControlInput)
    /// Triggers a one-shot arm action (toggle gripper, resync target, cycle arm).
    func performArmControlAction(_ action: ArmControlAction)
}

extension Player {
    public var renderableScene: any GPUSimRenderableScene { renderScene.scene }
    /// Players without a mouse spring pull nothing.
    public func canPull(at ray: PointerRay) -> Bool { false }
    public func grab(_ ray: PointerRay) -> Bool { false }
    public func drag(_ ray: PointerRay) {}
    public func changePullDepth(wheelPixels: Float, eye: SIMD3<Float>) {}
    public func release() {}
    public var pullLine: PullLine? { nil }
    public func stop() {}
    public var hasArmControl: Bool { false }
    public func setArmControlInput(_ input: ArmControlInput) {}
    public func performArmControlAction(_ action: ArmControlAction) {}
}

/// What the heads-up display shows.
public struct PlayerStatus: Equatable {
    public var title: String
    public var backend: String
    public var worlds: Int
    /// Simulated seconds.
    public var time: Double
    public var frame: Int
    /// Solver substeps per frame.
    public var substeps: Int?
    /// Wall-clock milliseconds to step one frame (all its substeps, all worlds), smoothed.
    public var millisecondsPerFrame: Double?
    /// Simulated seconds advanced per wall-clock second, measured while playing (1 = real time);
    /// nil when not measured (paused, or an external loop).
    public var realTimeFactor: Double?
    /// Milliseconds the renderer spends on a frame: CPU encoding plus GPU execution (set by the stage).
    public var renderMilliseconds: Double?
    public var isPlaying: Bool
    public var speed: Double
    /// The error that stopped the simulation, if any.
    public var error: String?
    /// Approximations made when loading, listed in the settings panel.
    public var notes: [String]
    /// The solver path actually running (backend, mode, response, contacts); nil when unknown.
    public var solverPath: String?
    /// The render path actually running (set by the stage).
    public var renderPath: String?
    /// What the simulation did on its own that changes what runs (for example row-capacity regrowth).
    public var notices: [String] = []
    /// Whether the mouse spring may pull any body.
    public var canPull = false
    /// Interactive keyboard arm controller status when an arm is present in the scene.
    public var armControl: ArmControlStatus?

    public init(
        title: String, backend: String, worlds: Int, time: Double, frame: Int,
        isPlaying: Bool, speed: Double, error: String?, notes: [String]
    ) {
        self.title = title
        self.backend = backend
        self.worlds = worlds
        self.time = time
        self.frame = frame
        self.isPlaying = isPlaying
        self.speed = speed
        self.error = error
        self.notes = notes
    }

    /// Playing, measured, and slower than the requested speed (by more than 5%).
    public var isBehindRealTime: Bool {
        guard isPlaying, let realTimeFactor else { return false }
        return realTimeFactor < 0.95 * speed
    }
}

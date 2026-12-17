// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Scene
import SteelViewerRender

/// Plays a `SimulationSession` on its own thread (`SimulationRunner`) while the window draws the
/// most recently completed poses at the display's rate.
///
/// The main thread never waits for the simulation: each drawn frame takes the latest published
/// poses from the `PoseRing` (if there are new ones) and hands them to the renderer, which reads
/// them in place. Commands (play, pause, step, reset, speed, the mouse spring, settings) go to the
/// runner and take effect between simulation frames, in order.
@MainActor
public final class ConcurrentSessionPlayer: Player {
    public private(set) var renderScene: RenderScene
    public private(set) var drawsCollision: Bool
    private var alternateScene: RenderScene?
    /// The content being played (immutable; the session itself belongs to the runner's thread).
    public let content: SimulationContent
    /// Per body, whether the mouse spring may pull it (fixed for the session's lifetime).
    private let draggable: [Bool]
    private let canPullAny: Bool
    private let hasArm: Bool
    public let supportsSpeed = true
    let objectFriction: [ContactObject: ClosedRange<Float>]
    let runner: SimulationRunner
    let ring: PoseRing
    private var shownPublication: UInt64 = 0
    private var playing: Bool
    private var requestedSpeed = 1.0
    private var drawError: String?
    /// The body held by the pointer.
    private var pull: PointerPull?

    /// Takes ownership of `session`: from here on only the runner's thread touches it.
    public init(
        session: SimulationSession, content: SimulationContent, renderScene: RenderScene, playing: Bool,
        drawsCollision: Bool = false
    ) throws {
        self.renderScene = renderScene
        self.drawsCollision = drawsCollision
        self.content = content
        self.objectFriction = session.objectFriction
        draggable = (0..<session.bodiesPerWorld * session.worlds).map { session.canGrab(body: $0) }
        canPullAny = draggable.contains(true)
        hasArm = session.hasArmControl
        ring = try PoseRing(scene: renderScene)
        runner = SimulationRunner(session: session, ring: ring, playing: playing)
        self.playing = playing
        runner.start()
        showLatestPoses()
    }

    /// Changes only the geometry consumed by the renderer and mouse picker.
    public func showCollisionShapes(_ on: Bool) throws {
        guard on != drawsCollision else { return }
        guard let collision = content.collisionVisuals else {
            throw ViewerError.rendering("the scene has no collision geometry to display")
        }
        let next = try alternateScene ?? renderScene.replacingVisuals(with: on ? collision : content.visuals)
        if let poses = ring.current { try next.show(poses) }
        alternateScene = renderScene
        renderScene = next
        drawsCollision = on
    }

    /// Stops the simulation thread (the window calls this when it closes).
    public func stop() { runner.stop() }

    public var isPlaying: Bool {
        get { playing }
        set {
            playing = newValue
            runner.send(.setPlaying(newValue))
        }
    }

    public var speed: Double {
        get { requestedSpeed }
        set {
            requestedSpeed = min(max(newValue, SessionPlayer.speeds.lowerBound), SessionPlayer.speeds.upperBound)
            runner.send(.setSpeed(requestedSpeed))
        }
    }

    /// Draws the latest poses; the simulation runs on regardless of `wallSeconds`.
    public func advance(wallSeconds: Double) {
        showLatestPoses()
    }

    private func showLatestPoses() {
        guard let latest = ring.takeLatest(after: shownPublication) else { return }
        shownPublication = latest.publication
        do {
            try renderScene.show(latest.poses)
        } catch {
            drawError = "\(error)"
        }
    }

    public func stepOnce() { runner.send(.step(frames: 1)) }

    public func reset() {
        pull = nil
        drawError = nil
        runner.send(.reset)
    }

    /// Changes the solver settings between two frames (see `SimulationSession.apply(_:)`).
    public func apply(_ settings: SimulationSettings) { runner.send(.apply(settings)) }

    /// The runner's view of the session.
    public var snapshot: SimulationRunner.Snapshot { runner.snapshot }

    public var status: PlayerStatus {
        let snapshot = runner.snapshot
        let stats = snapshot.statistics
        func known(_ value: Double) -> Double? { value.isFinite ? value : nil }
        var status = PlayerStatus(
            title: content.name, backend: snapshot.settings.solverName,
            worlds: content.worlds, time: snapshot.time, frame: snapshot.frame,
            isPlaying: playing, speed: requestedSpeed,
            error: snapshot.error ?? drawError, notes: content.notes)
        status.substeps = snapshot.settings.substeps
        status.solverPath = snapshot.solverPath
        status.notices = snapshot.notices
        status.millisecondsPerFrame = known(stats.millisecondsPerFrame)
        status.realTimeFactor = snapshot.isPlaying ? snapshot.realTimeFactor : nil
        status.canPull = canPullAny
        status.armControl = snapshot.armControl
        return status
    }

    // MARK: Mouse spring: picking uses the poses on screen.

    /// The pull `ray` would start on the poses on screen; nil before the first poses are shown.
    private func pull(at ray: PointerRay) -> PointerPull? {
        guard let shown = ring.current else { return nil }
        return renderScene.pull(ray, poses: shown.poses()) { draggable.indices.contains($0) && draggable[$0] }
    }

    public func canPull(at ray: PointerRay) -> Bool { pull(at: ray) != nil }

    public func grab(_ ray: PointerRay) -> Bool {
        guard let found = pull(at: ray) else { return false }
        runner.send(.grab(MouseSpring(found)))
        pull = found
        return true
    }

    public func drag(_ ray: PointerRay) {
        pull?.follow(ray)
        if let pull { runner.send(.drag(pull.target)) }
    }

    public func changePullDepth(wheelPixels: Float, eye: SIMD3<Float>) {
        pull?.changeDepth(wheelPixels: wheelPixels, eye: eye)
        if let pull { runner.send(.drag(pull.target)) }
    }

    public func release() {
        runner.send(.release)
        pull = nil
    }

    public var pullLine: PullLine? {
        guard let pull, let shown = ring.current else { return nil }
        return pull.line(pose: shown.pose(pull.body))
    }

    public var hasArmControl: Bool { hasArm }
    public func setArmControlInput(_ input: ArmControlInput) { runner.send(.setArmControlInput(input)) }
    public func performArmControlAction(_ action: ArmControlAction) { runner.send(.performArmControlAction(action)) }
}

extension ConcurrentSessionPlayer {
    /// A player for `content` with a fresh session and render scene and `settings` applied, its
    /// meshes showing `textures` (those of the renderer that will draw it); throws when the
    /// settings do not fit the content (nothing is substituted).
    public static func make(
        _ content: SimulationContent, settings: SimulationSettings, playing: Bool, speed: Double,
        textures: SceneTextures, drawsCollision: Bool = false
    ) throws -> ConcurrentSessionPlayer {
        let session = try SimulationSession(content: content, backend: settings.backend)
        do {
            try session.apply(settings)
        } catch {
            throw ViewerError.invalidArgument("the current solver settings do not fit the rebuilt scene: \(error)")
        }
        let scene = try content.makeRenderScene(
            device: textures.device, poses: session.bodyPoses(),
            collision: drawsCollision, textures: textures)
        let player = try ConcurrentSessionPlayer(
            session: session, content: content, renderScene: scene, playing: playing, drawsCollision: drawsCollision)
        player.speed = speed
        return player
    }
}

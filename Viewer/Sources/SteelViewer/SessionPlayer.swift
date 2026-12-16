// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import MetalSimRenderer
import Scene
import SteelViewerRender

/// Plays a `SimulationSession` on the main thread, inside the draw callback: each drawn frame steps
/// as many simulation frames as wall-clock time owes, at most `maximumFramesPerDraw`. Used for
/// headless capture and tests, where frames are stepped explicitly and synchronously (and poses
/// come from forward kinematics of the host state, as they always have); the window uses
/// `ConcurrentSessionPlayer`, which steps on a thread of its own.
@MainActor
public final class SessionPlayer: Player {
    public let session: SimulationSession
    public let renderScene: RenderScene
    public var isPlaying: Bool
    public var speed: Double = 1 {
        didSet { speed = min(max(speed, Self.speeds.lowerBound), Self.speeds.upperBound) }
    }
    public let supportsSpeed = true
    public private(set) var error: String?

    public static let speeds: ClosedRange<Double> = 0.05...8
    public static let maximumFramesPerDraw = 8
    /// Longest wall-clock gap counted between two draws (a stalled window does not fast-forward).
    static let maximumWallSeconds = 0.1

    /// Simulated seconds owed to real time.
    private var owed = 0.0
    private var requestedSteps = 0

    /// The body poses drawn last (world-major); picking and the drag marks use them.
    private var shownPoses: [Transform]
    /// Whether the session lets the mouse spring pull any body.
    private let canPullAny: Bool

    public init(session: SimulationSession, renderScene: RenderScene, playing: Bool) {
        self.session = session
        self.renderScene = renderScene
        isPlaying = playing
        shownPoses = session.bodyPoses()
        canPullAny = (0..<session.worlds * session.bodiesPerWorld).contains(where: session.canGrab(body:))
    }

    public func advance(wallSeconds: Double) {
        var frames = requestedSteps
        requestedSteps = 0
        if isPlaying, error == nil {
            let frameDt = Double(session.frameDt)
            owed += min(max(wallSeconds, 0), Self.maximumWallSeconds) * speed
            let due = Int(owed / frameDt)
            frames += min(due, Self.maximumFramesPerDraw)
            owed = due > Self.maximumFramesPerDraw ? 0 : owed - Double(due) * frameDt
        }
        guard frames > 0, error == nil else { return }
        do {
            try session.step(frames: frames)
            shownPoses = session.bodyPoses()
            try renderScene.update(poses: shownPoses)
        } catch {
            self.error = "\(error)"
            isPlaying = false
        }
    }

    public func stepOnce() { requestedSteps += 1 }

    // MARK: Mouse spring: picking uses the poses on screen.

    /// The body held by the pointer.
    private var pull: PointerPull?

    public func canPull(at ray: PointerRay) -> Bool {
        renderScene.pull(ray, poses: shownPoses, draggable: session.canGrab(body:)) != nil
    }

    public func grab(_ ray: PointerRay) -> Bool {
        guard let found = renderScene.pull(ray, poses: shownPoses, draggable: session.canGrab(body:)) else {
            return false
        }
        do {
            try session.grab(MouseSpring(found))
        } catch {
            self.error = "\(error)"
            return false
        }
        pull = found
        return true
    }

    public func drag(_ ray: PointerRay) {
        pull?.follow(ray)
        if let pull { session.drag(to: pull.target) }
    }

    public func changePullDepth(wheelPixels: Float, eye: SIMD3<Float>) {
        pull?.changeDepth(wheelPixels: wheelPixels, eye: eye)
        if let pull { session.drag(to: pull.target) }
    }

    public func release() {
        session.release()
        pull = nil
    }

    public var pullLine: PullLine? { pull.map { $0.line(pose: shownPoses[$0.body]) } }

    public var hasArmControl: Bool { session.hasArmControl }
    public func setArmControlInput(_ input: ArmControlInput) { session.setArmControlInput(input) }
    public func performArmControlAction(_ action: ArmControlAction) { session.performArmControlAction(action) }

    public func reset() {
        pull = nil
        do {
            try session.reset()
            shownPoses = session.bodyPoses()
            try renderScene.update(poses: shownPoses)
            error = nil
        } catch {
            self.error = "\(error)"
            isPlaying = false
        }
        owed = 0
        requestedSteps = 0
    }

    /// Changes the solver settings now (see `SimulationSession.apply(_:)`).
    public func apply(_ settings: SimulationSettings) throws { try session.apply(settings) }

    public var status: PlayerStatus {
        let stats = session.statistics
        func known(_ value: Double) -> Double? { value.isFinite ? value : nil }
        var status = PlayerStatus(
            title: session.name, backend: session.settings.solverName,
            worlds: session.worlds, time: session.time, frame: session.frame,
            isPlaying: isPlaying, speed: speed,
            error: error ?? session.failure?.description, notes: session.notes)
        status.substeps = session.settings.substeps
        status.solverPath = session.solverPath
        status.notices = session.notices
        status.millisecondsPerFrame = known(stats.millisecondsPerFrame)
        status.canPull = canPullAny
        status.armControl = session.armControlStatus
        return status
    }
}

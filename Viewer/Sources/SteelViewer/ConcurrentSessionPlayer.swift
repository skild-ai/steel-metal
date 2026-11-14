import Metal
import simd
import SteelCore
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
    public let renderScene: RenderScene
    /// The content being played (immutable; the session itself belongs to the runner's thread).
    public let content: ViewerContent
    private let bodiesPerWorld: Int
    /// Per body, whether the mouse spring may pull it (fixed for the session's lifetime).
    private let draggable: [Bool]
    public let supportsSpeed = true
    private let runner: SimulationRunner
    private let ring: PoseRing
    private var shownPublication: UInt64 = 0
    private var playing: Bool
    private var requestedSpeed = 1.0
    private var drawError: String?
    /// The plane the grabbed point moves in: through the grab point, facing the camera.
    private var grabPlane: (point: SIMD3<Float>, normal: SIMD3<Float>, offset: SIMD3<Float>)?

    /// Takes ownership of `session`: from here on only the runner's thread touches it.
    public init(session: any PlayableSession, content: ViewerContent, renderScene: RenderScene, playing: Bool) throws {
        self.renderScene = renderScene
        self.content = content
        bodiesPerWorld = session.bodiesPerWorld
        draggable = (0..<session.bodiesPerWorld * session.worlds).map { session.canGrab(body: $0) }
        ring = try PoseRing(scene: renderScene)
        runner = SimulationRunner(session: session, ring: ring, playing: playing)
        self.playing = playing
        runner.start()
        showLatestPoses()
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
        FrameProfile.measure(.poses) { showLatestPoses() }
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
        grabPlane = nil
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
        var status = PlayerStatus(title: content.name, backend: snapshot.settings.backend.description,
                                  worlds: content.worlds, time: snapshot.time, frame: snapshot.frame,
                                  isPlaying: playing, speed: requestedSpeed,
                                  error: snapshot.error ?? drawError, notes: content.notes)
        status.substeps = snapshot.settings.substeps
        status.solverPath = snapshot.solverPath
        status.notices = snapshot.notices
        status.millisecondsPerFrame = known(stats.millisecondsPerFrame)
        status.realTimeFactor = snapshot.isPlaying ? snapshot.realTimeFactor : nil
        return status
    }

    // MARK: Mouse spring: picking uses the poses on screen.

    public func grab(rayOrigin: SIMD3<Float>, rayDirection: SIMD3<Float>) -> Bool {
        guard let shown = ring.current else { return false }
        let poses = shown.poses()
        let offsets = renderScene.worlds > 1 ? renderScene.scene.worldOffsets : [.zero]
        guard let hit = renderScene.visuals.pick(origin: rayOrigin, direction: rayDirection, poses: poses, offsets: offsets)
        else { return false }
        let body = hit.world * bodiesPerWorld + hit.body
        guard draggable.indices.contains(body), draggable[body] else { return false }
        runner.send(.grab(MouseSpring(body: body, localAnchor: poses[body].inverse.point(hit.point), target: hit.point)))
        grabPlane = (hit.point, -simd_normalize(rayDirection), offsets[hit.world])
        return true
    }

    public func drag(rayOrigin: SIMD3<Float>, rayDirection: SIMD3<Float>) {
        guard let plane = grabPlane else { return }
        let origin = rayOrigin - plane.offset
        let denominator = simd_dot(rayDirection, plane.normal)
        guard abs(denominator) > 1e-6 else { return }
        let t = simd_dot(plane.point - origin, plane.normal) / denominator
        guard t > 0 else { return }
        runner.send(.drag(origin + t * rayDirection))
    }

    public func release() {
        runner.send(.release)
        grabPlane = nil
    }
}

extension ConcurrentSessionPlayer {
    /// A player for `content` with a fresh session and render scene and `settings` applied; throws
    /// when the settings do not fit the content (nothing is substituted).
    public static func make(_ content: ViewerContent, settings: SimulationSettings, playing: Bool, speed: Double,
                            device: MTLDevice) throws -> ConcurrentSessionPlayer {
        let session = try content.makeSession(backend: settings.backend)
        do {
            try session.apply(settings)
        } catch {
            throw ViewerError.invalidArgument("the current solver settings do not fit the rebuilt scene: \(error)")
        }
        let scene = try RenderScene(device: device, visuals: content.visuals, worlds: content.worlds,
                                    poses: session.bodyPoses())
        let player = try ConcurrentSessionPlayer(session: session, content: content, renderScene: scene, playing: playing)
        player.speed = speed
        return player
    }
}

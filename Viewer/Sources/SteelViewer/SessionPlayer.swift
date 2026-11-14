import simd
import SteelCore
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

    public init(session: SimulationSession, renderScene: RenderScene, playing: Bool) {
        self.session = session
        self.renderScene = renderScene
        isPlaying = playing
    }

    public func advance(wallSeconds: Double) {
        var frames = requestedSteps
        requestedSteps = 0
        if isPlaying, error == nil {
            let frameDt = Double(session.content.frameDt)
            owed += min(max(wallSeconds, 0), Self.maximumWallSeconds) * speed
            let due = Int(owed / frameDt)
            frames += min(due, Self.maximumFramesPerDraw)
            owed = due > Self.maximumFramesPerDraw ? 0 : owed - Double(due) * frameDt
        }
        guard frames > 0, error == nil else { return }
        do {
            try session.step(frames: frames)
            let poses = FrameProfile.measure(.kinematics) { session.bodyPoses() }
            try FrameProfile.measure(.poses) { try renderScene.update(poses: poses) }
        } catch {
            self.error = "\(error)"
            isPlaying = false
        }
    }

    public func stepOnce() { requestedSteps += 1 }

    /// The plane the grabbed point moves in: through the grab point, facing the camera.
    private var grabPlane: (point: SIMD3<Float>, normal: SIMD3<Float>, offset: SIMD3<Float>)?

    public func grab(rayOrigin: SIMD3<Float>, rayDirection: SIMD3<Float>) -> Bool {
        let poses = session.bodyPoses()
        let offsets = renderScene.worlds > 1 ? renderScene.scene.worldOffsets : [.zero]
        guard let hit = renderScene.visuals.pick(origin: rayOrigin, direction: rayDirection, poses: poses, offsets: offsets)
        else { return false }
        let body = hit.world * session.bodiesPerWorld + hit.body
        guard session.canGrab(body: body) else { return false }
        do {
            try session.grab(MouseSpring(body: body, localAnchor: poses[body].inverse.point(hit.point), target: hit.point))
        } catch {
            return false
        }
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
        session.drag(to: origin + t * rayDirection)
    }

    public func release() {
        session.release()
        grabPlane = nil
    }

    public func reset() {
        grabPlane = nil
        do {
            try session.reset()
            try renderScene.update(poses: session.bodyPoses())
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
        var status = PlayerStatus(title: session.content.name, backend: session.currentBackend.description,
                                  worlds: session.content.worlds, time: session.time, frame: session.frame,
                                  isPlaying: isPlaying, speed: speed,
                                  error: error ?? session.failure?.description, notes: session.content.notes)
        status.substeps = session.settings.substeps
        status.millisecondsPerFrame = known(stats.millisecondsPerFrame)
        status.gpuMillisecondsPerFrame = stats.gpuMillisecondsPerFrame.flatMap(known)
        status.capacityFactor = known(stats.capacityFactor)
        return status
    }
}

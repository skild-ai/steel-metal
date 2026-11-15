import Foundation

/// Per-frame timing of the viewer loop, for diagnosing pacing (debug only).
///
/// Enabled by the environment variable `STEEL_VIEWER_PROFILE`: its value is the number of seconds
/// after which a window closes itself and the report is printed (0 or empty: report when the window
/// closes). Phases are summed over the measurement and divided by the frames drawn; the first two
/// seconds are skipped so start-up (shader compilation) does not count. Thread-safe: the
/// simulation thread and the main thread both record.
public final class FrameProfile: @unchecked Sendable {
    /// What a frame spends its time on.
    public enum Phase: String, CaseIterable, Sendable {
        /// Solver stepping (all substeps of all simulation frames advanced for one drawn frame).
        case step
        /// Copying the solver state back to the host.
        case download
        /// CPU forward kinematics for body poses.
        case kinematics
        /// Getting poses to the renderer (copy into the pose scene or GPU publication).
        case poses
        /// The renderer's draw call on the main thread minus the player's callback: encoding, plus
        /// any wait inside it (the frames-in-flight semaphore).
        case render
        /// Main-thread wait for the next drawable (display back-pressure), before the draw call.
        case drawableWait
        /// GPU execution time of the rendered frame.
        case renderGPU
        /// Main-thread time inside the player's per-frame callback.
        case advance
    }

    /// The profile of this process, when `STEEL_VIEWER_PROFILE` is set.
    public static let shared: FrameProfile? = {
        guard let value = ProcessInfo.processInfo.environment["STEEL_VIEWER_PROFILE"] else { return nil }
        return FrameProfile(duration: Double(value) ?? 0)
    }()

    /// Seconds of measurement after the warm-up, after which a window closes (0: never).
    public let duration: Double
    static let warmUp = 2.0

    private let lock = NSLock()
    private let start = ContinuousClock.now
    private var measuring: ContinuousClock.Instant?
    private var totals: [Phase: Double] = [:]
    private var frames = 0
    private var simulated = 0.0
    private var lastFrame: ContinuousClock.Instant?
    private var intervals: [Double] = []

    public init(duration: Double) { self.duration = duration }

    /// Adds `seconds` to `phase` (ignored during the warm-up).
    public func add(_ phase: Phase, seconds: Double) {
        lock.withLock { if measuring != nil { totals[phase, default: 0] += seconds } }
    }

    /// Times `body` as `phase`.
    public func measure<T>(_ phase: Phase, _ body: () throws -> T) rethrows -> T {
        let begin = ContinuousClock.now
        defer { add(phase, seconds: Self.seconds(ContinuousClock.now - begin)) }
        return try body()
    }

    /// Times `body` as `phase` in the shared profile, or just runs it when not profiling.
    public static func measure<T>(_ phase: Phase, _ body: () throws -> T) rethrows -> T {
        guard let shared else { return try body() }
        return try shared.measure(phase, body)
    }

    /// Records simulated seconds advanced.
    public func simulated(seconds: Double) {
        lock.withLock { if measuring != nil { simulated += seconds } }
    }

    /// Records that a frame was drawn now. Returns true once the measurement is complete.
    @discardableResult
    public func frameDrawn() -> Bool {
        let now = ContinuousClock.now
        return lock.withLock {
            if measuring == nil {
                guard now - start >= .seconds(Self.warmUp) else { return false }
                measuring = now
                lastFrame = now
                return false
            }
            frames += 1
            if let lastFrame { intervals.append(Self.seconds(now - lastFrame)) }
            lastFrame = now
            guard duration > 0, let measuring else { return false }
            return Self.seconds(now - measuring) >= duration
        }
    }

    /// Averages per drawn frame, one line.
    public func report() -> String {
        lock.withLock {
            guard let measuring, let lastFrame, frames > 0 else { return "profile: no frames measured" }
            let wall = Self.seconds(lastFrame - measuring)
            var parts = [
                String(format: "frames %d in %.2f s", frames, wall),
                String(
                    format: "display %.2f ms (%.1f fps; p50 %.1f, p95 %.1f, p99 %.1f, max %.1f ms)",
                    wall * 1000 / Double(frames), Double(frames) / wall, percentile(0.5) * 1000,
                    percentile(0.95) * 1000, percentile(0.99) * 1000, (intervals.max() ?? 0) * 1000),
                String(format: "real-time factor %.3f", simulated / wall),
            ]
            for phase in Phase.allCases {
                guard let total = totals[phase] else { continue }
                parts.append(String(format: "%@ %.2f ms", phase.rawValue, total * 1000 / Double(frames)))
            }
            return "profile: " + parts.joined(separator: ", ")
        }
    }

    /// The `p` quantile of the display intervals (call with the lock held).
    private func percentile(_ p: Double) -> Double {
        let sorted = intervals.sorted()
        guard !sorted.isEmpty else { return 0 }
        return sorted[min(sorted.count - 1, Int(p * Double(sorted.count)))]
    }

    /// A duration in seconds.
    public static func seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) * 1e-18
    }
}

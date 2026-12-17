// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import SteelViewerRender

/// Runs a `SimulationSession` on a thread of its own, paced by the wall clock, and publishes body
/// poses into a `PoseRing` for the main thread to draw.
///
/// Threading: the runner's thread is the only one that touches the session. The main thread talks
/// to it through `send(_:)` (commands, executed in order between frames) and reads `snapshot`
/// (status after the last frame); both go through one lock. Poses travel through the ring, which
/// never blocks either side. While playing, the runner steps one frame whenever wall-clock time
/// times `speed` owes one; when the solver is slower than that it steps back to back, drops the
/// time it cannot make up beyond `maximumLag`, and reports the real-time factor it achieves.
public final class SimulationRunner: @unchecked Sendable {
    /// What the main thread asks for. Commands run in the order sent, between frames.
    public enum Command: Sendable {
        case setPlaying(Bool)
        case setSpeed(Double)
        /// Advance exactly this many frames, also while paused.
        case step(frames: Int)
        case reset
        case grab(MouseSpring)
        case drag(F3)
        case release
        case apply(SimulationSettings)
        case setFriction(ContactObject, Float?)
        case setArmControlInput(ArmControlInput)
        case performArmControlAction(ArmControlAction)
    }

    /// The session's status after the last frame, for the HUD.
    public struct Snapshot: Sendable {
        public var time = 0.0
        public var frame = 0
        public var statistics = SessionStatistics()
        public var settings: SimulationSettings
        /// Simulated seconds per wall-clock second over the last measurement window while playing.
        public var realTimeFactor: Double?
        public var isPlaying: Bool
        public var speed: Double
        /// Why the session stopped, or why the last settings change was refused.
        public var error: String?
        public var settingsError: String?
        public var frictionOverrides: [ContactObject: Float] = [:]
        /// The path actually running (`SimulationSession.solverPath`).
        public var solverPath = ""
        /// What the session did on its own (`SimulationSession.notices`).
        public var notices: [String] = []
        /// What the last settings change did (`SimulationSession.lastApplied`).
        public var lastApplied: String?
        /// Interactive arm controller status, when a controllable arm is present.
        public var armControl: ArmControlStatus?
    }

    /// Wall-clock time the simulation may fall behind before the excess is dropped (it then runs as
    /// fast as it can, slower than real time, without trying to catch up later).
    public static let maximumLag = 0.1
    /// Length of a real-time factor measurement window.
    static let measurementWindow = 0.5

    private let session: SimulationSession
    private let ring: PoseRing
    private let condition = NSCondition()
    // Guarded by `condition`.
    private var commands: [Command] = []
    private var stopped = false
    private var shared: Snapshot
    private var thread: Thread?

    /// - Parameters:
    public init(session: SimulationSession, ring: PoseRing, playing: Bool) {
        self.session = session
        self.ring = ring
        shared = Snapshot(
            time: session.time, frame: session.frame, statistics: session.statistics,
            settings: session.settings, isPlaying: playing, speed: 1)
        shared.frictionOverrides = session.frictionOverrides
        shared.solverPath = session.solverPath
        shared.armControl = session.armControlStatus
        commands = [.setPlaying(playing)]
    }

    deinit { stop() }

    /// Publishes the current poses and starts the thread.
    public func start() {
        condition.withLock {
            guard thread == nil, !stopped else { return }
            let thread = Thread { [self] in run() }
            thread.name = "steel-viewer simulation"
            thread.qualityOfService = .userInteractive
            self.thread = thread
            thread.start()
        }
    }

    /// Stops the thread after the frame in progress and waits for it.
    public func stop() {
        condition.withLock {
            stopped = true
            condition.broadcast()
            while thread != nil && !threadFinished { condition.wait() }
        }
    }

    /// Queues a command for the simulation thread.
    public func send(_ command: Command) {
        condition.withLock {
            commands.append(command)
            condition.broadcast()
        }
    }

    /// The status after the last frame and command.
    public var snapshot: Snapshot { condition.withLock { shared } }

    /// Whether every command sent so far has been carried out (for tests and headless use).
    public var isIdle: Bool { condition.withLock { commands.isEmpty && !busy } }

    // MARK: The simulation thread

    private var threadFinished = false
    private var busy = false

    private func run() {
        var playing = false, speed = 1.0
        var owed = 0.0
        var lastTick = ContinuousClock.now
        var window = (start: ContinuousClock.now, simulated: 0.0)
        var failed = false
        publish()
        while true {
            let frameDt = Double(session.frameDt)
            // Wait for a command, or until the next frame is due while playing.
            let pending: [Command] = condition.withLock {
                while !stopped && commands.isEmpty {
                    if playing && !failed {
                        let due = (frameDt - owed) / max(speed, 1e-9)
                        if due <= 0 { break }
                        let elapsed = (ContinuousClock.now - lastTick) / .seconds(1)
                        if elapsed * speed + owed >= frameDt { break }
                        _ = condition.wait(until: Date(timeIntervalSinceNow: due - elapsed))
                    } else {
                        condition.wait()
                    }
                }
                let taken = commands
                commands = []
                busy = true
                return stopped ? [] : taken
            }
            if condition.withLock({ stopped }) { break }

            for command in pending {
                switch command {
                case .setPlaying(let value):
                    if value != playing {
                        lastTick = .now
                        owed = 0
                        window = (.now, 0)
                    }
                    playing = value
                case .setSpeed(let value):
                    speed = value
                    window = (.now, 0)
                case .step(let frames):
                    failed = !step(frames: frames) || failed
                case .reset:
                    do {
                        try session.reset()
                        failed = false
                        owed = 0
                        lastTick = .now
                        window = (.now, 0)
                        publish()
                    } catch {
                        failed = true
                    }
                case .grab(let spring): try? session.grab(spring)
                case .drag(let target): session.drag(to: target)
                case .release: session.release()
                case .setFriction(let object, let value):
                    do {
                        try session.setContactFriction(value, for: object)
                        condition.withLock { shared.frictionOverrides = session.frictionOverrides }
                        setSettingsError(nil)
                    } catch {
                        setSettingsError("\(error)")
                    }
                case .apply(let settings):
                    do {
                        try session.apply(settings)
                        setSettingsError(nil)
                    } catch {
                        setSettingsError("\(error)")
                    }
                case .setArmControlInput(let input):
                    session.setArmControlInput(input)
                case .performArmControlAction(let action):
                    session.performArmControlAction(action)
                    let armStatus = session.armControlStatus
                    condition.withLock { shared.armControl = armStatus }
                }
            }

            if playing && !failed {
                let now = ContinuousClock.now
                owed += (now - lastTick) / .seconds(1) * speed
                lastTick = now
                owed = min(owed, Self.maximumLag * speed)
                if owed >= frameDt {
                    failed = !step(frames: 1)
                    owed -= frameDt
                    window.simulated += frameDt
                }
                let elapsed = (ContinuousClock.now - window.start) / .seconds(1)
                if elapsed >= Self.measurementWindow {
                    let factor = window.simulated / elapsed
                    window = (.now, 0)
                    condition.withLock { shared.realTimeFactor = factor }
                }
            }
            condition.withLock {
                shared.isPlaying = playing
                shared.speed = speed
                if !playing { shared.realTimeFactor = nil }
                busy = false
            }
        }
        condition.withLock {
            threadFinished = true
            busy = false
            condition.broadcast()
        }
    }

    /// Steps and publishes; false when the session failed.
    private func step(frames: Int) -> Bool {
        do {
            try session.step(frames: frames)
            publish()
            return true
        } catch {
            publish()
            return false
        }
    }

    /// Writes the poses into a free slot and updates the snapshot.
    private func publish() {
        if session.failure == nil {
            let slot = ring.beginWrite()
            do {
                try session.publishPoses(into: slot)
                ring.endWrite()
            } catch {
                ring.cancelWrite()
            }
        }
        let time = session.time, frame = session.frame, statistics = session.statistics
        let settings = session.settings, failure = session.failure.map { "\($0)" }
        let path = session.solverPath, notices = session.notices, applied = session.lastApplied
        let armStatus = session.armControlStatus
        condition.withLock {
            shared.solverPath = path
            shared.notices = notices
            shared.lastApplied = applied
            shared.time = time
            shared.frame = frame
            shared.statistics = statistics
            shared.settings = settings
            shared.error = failure
            shared.armControl = armStatus
        }
    }

    private func setSettingsError(_ message: String?) {
        let settings = session.settings, path = session.solverPath, applied = session.lastApplied
        condition.withLock {
            shared.solverPath = path
            shared.lastApplied = applied
            shared.settingsError = message
            shared.settings = settings
        }
    }
}

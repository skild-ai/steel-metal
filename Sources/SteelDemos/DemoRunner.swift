import Foundation
import simd
import SteelCore
import SteelMetal

/// Where a demo runs. Metal modes come from `FPGSGPUSolveMode`, so a new
/// solve mode appears here (and in the CLI) without edits.
public enum DemoBackend: Hashable, Sendable, CustomStringConvertible {
    /// `FPGSCPUSolver`, the inspectable reference implementation.
    case cpu
    /// `FPGSMetalSolver` with the given GPU schedule.
    case metal(FPGSGPUSolveMode)

    public static var all: [DemoBackend] {
        [.cpu] + FPGSGPUSolveMode.allCases.map { .metal($0) }
    }

    public var description: String {
        switch self {
        case .cpu: return "cpu"
        case .metal(let mode): return "metal-\(mode.rawValue)"
        }
    }

    /// Accepts `cpu`, `metal-<mode>` and a bare `<mode>` for Metal.
    public init?(name: String) {
        let lowered = name.lowercased()
        if lowered == "cpu" { self = .cpu; return }
        let modeName = lowered.hasPrefix("metal-") ? String(lowered.dropFirst(6)) : lowered
        guard let mode = FPGSGPUSolveMode(rawValue: modeName) else { return nil }
        self = .metal(mode)
    }
}

/// Solver settings for one headless run. The defaults reproduce the FPGS
/// preset of avbd-metal's demo app: four solver substeps per authored scene
/// step, six position iterations, one velocity iteration, one impact
/// completion sweep, point contacts instead of coupled patch wrenches.
public struct DemoRunConfiguration: Sendable {
    public var backend: DemoBackend = .metal(.serial)
    /// avbd-metal size picker: 1 = small (original), 2, 4, 8, 16.
    public var scale = 1
    /// Independent copies of the scene, batched in one model.
    public var worlds = 1
    /// Scene frames to simulate; each frame is `substeps` solver steps.
    public var frames = 120
    /// Frame length in seconds; nil = the scene's authored `settings.dt`.
    public var frameDt: Float?
    public var substeps = 4
    public var iterations = 6
    public var velocityIterations = 1
    public var impactCompletionIterations: Int? = 1
    public var patchWrenchContacts = false
    /// Frames per Metal command buffer when no trajectory is recorded.
    public var framesPerSubmission = 60
    /// Record body poses every `recordEvery` frames (nil = do not record).
    public var recordEvery: Int?
    public var params: [String: Float] = [:]
    /// Constraint rows per world; nil = the compiler's recommendation. The
    /// runner grows it (and restarts) if a step overflows it.
    public var rowsPerWorld: Int?
    /// Built-in narrow phase or SteelCollision's producers (the default
    /// uses the producer wherever the built-in one is inexact).
    public var contacts: DemoContactSource = .automatic

    public init() {}

    public func options() -> FPGSOptions {
        var options = FPGSOptions()
        options.iterations = max(1, iterations)
        options.velocityIterations = max(0, velocityIterations)
        options.impactCompletionIterations = impactCompletionIterations
        options.patchWrenchContacts = patchWrenchContacts
        return options
    }
}

/// End-of-run state of the dynamic bodies over all worlds.
public struct DemoStateSummary: Sendable {
    public var time: Double
    public var dynamicBodies: Int
    public var finite: Bool
    public var lowestZ: Float
    public var highestZ: Float
    public var meanPosition: F3
    public var maxLinearSpeed: Float
    public var maxAngularSpeed: Float
    public var brokenClosures: Int
    public var peakRowUsage: Int
    public var rowCapacity: Int
}

public struct DemoRunResult: Sendable {
    public var demo: String
    public var configuration: DemoRunConfiguration
    public var contactSupport: DemoContactSupport
    /// Whether contacts came from SteelCollision's producer.
    public var usesContactProducer = false
    public var warnings: [String]
    public var bodiesPerWorld: Int
    public var dofsPerWorld: Int
    public var frameDt: Float
    public var framesCompleted: Int
    public var compileSeconds: Double
    public var setupSeconds: Double
    /// Wall time spent stepping (excludes compilation, solver construction,
    /// state download and trajectory recording).
    public var stepSeconds: Double
    /// GPU execution time summed over command buffers (Metal only).
    public var gpuSeconds: Double?
    /// The first failure; the run stops at it.
    public var failure: DemoRunFailure?
    /// Times the run restarted with a larger row capacity after an overflow.
    public var rowCapacityRegrowths = 0
    public var summary: DemoStateSummary?

    public var error: String? { failure?.description }

    public var solverSteps: Int { framesCompleted * max(1, configuration.substeps) }
    public var msPerFrame: Double {
        framesCompleted > 0 ? stepSeconds * 1000 / Double(framesCompleted) : .nan
    }
    public var msPerSolverStep: Double {
        solverSteps > 0 ? stepSeconds * 1000 / Double(solverSteps) : .nan
    }
    /// Solver steps times worlds per wall-clock second.
    public var worldStepsPerSecond: Double {
        stepSeconds > 0 ? Double(solverSteps * configuration.worlds) / stepSeconds : .nan
    }
    /// Simulated seconds per wall-clock second for one world.
    public var realTimeFactor: Double {
        stepSeconds > 0 ? Double(framesCompleted) * Double(frameDt) / stepSeconds : .nan
    }
}

/// Why a run stopped early.
public enum DemoRunFailure: Sendable, CustomStringConvertible {
    /// `FPGSSceneCompiler` rejected the scene.
    case compile(String)
    /// The model exceeds a fixed Metal kernel limit for this schedule
    /// (`FPGSMetalModelError`), for example a world too wide for serial solving.
    case metalModelLimit(String)
    /// Metal device, pipeline or buffer setup failed.
    case setup(String)
    /// A solver step failed (row capacity, non-finite state, execution error).
    case step(frame: Int, String)
    /// The trajectory could not be written.
    case trajectory(String)

    public var description: String {
        switch self {
        case .compile(let message): return "compile: \(message)"
        case .metalModelLimit(let message): return "Metal model limit: \(message)"
        case .setup(let message): return "setup: \(message)"
        case .step(let frame, let message): return "frame \(frame): \(message)"
        case .trajectory(let message): return "trajectory: \(message)"
        }
    }
}

public enum DemoRunError: Error, CustomStringConvertible {
    case unknownDemo(String)
    case unavailable(String, String)
    case invalidConfiguration(String)

    public var description: String {
        switch self {
        case .unknownDemo(let name):
            return "unknown demo \"\(name)\"; run `steel-demo list`"
        case .unavailable(let name, let reason):
            return "\(name) cannot run here: \(reason)"
        case .invalidConfiguration(let message):
            return message
        }
    }
}

/// Body poses of one recorded frame, in FPGS body order over all worlds.
public struct DemoFrame {
    public var index: Int
    public var time: Double
    public var poses: [Transform]
}

public enum DemoRunner {
    /// Compile `entry`'s scene for the configured backend and step it.
    /// Solver errors are captured in the result rather than thrown; only an
    /// invalid request throws.
    public static func run(_ entry: DemoCatalogEntry,
                           configuration config: DemoRunConfiguration,
                           recorder: DemoTrajectoryRecorder? = nil) throws -> DemoRunResult {
        let scene = entry.makeScene(scale: config.scale, params: config.params)
        return try run(scene: scene, name: entry.name, configuration: config, recorder: recorder)
    }

    public static func run(scene: PhysicsScene, name: String,
                           configuration config: DemoRunConfiguration,
                           recorder: DemoTrajectoryRecorder? = nil) throws -> DemoRunResult {
        guard config.worlds >= 1 else { throw DemoRunError.invalidConfiguration("worlds must be at least 1") }
        guard config.frames >= 0 else { throw DemoRunError.invalidConfiguration("steps must be nonnegative") }
        guard config.substeps >= 1 else { throw DemoRunError.invalidConfiguration("substeps must be at least 1") }
        let support = DemoContactSupport.classify(scene)
        let useProducer = config.contacts.usesProducer(support)
        if case .requiresExternalContacts(let why) = support, !useProducer {
            throw DemoRunError.unavailable(name, why)
        }
        let frameDt = config.frameDt ?? scene.settings.dt
        guard frameDt.isFinite, frameDt > 0 else {
            throw DemoRunError.invalidConfiguration("dt must be finite and positive")
        }
        let dt = frameDt / Float(config.substeps)
        var result = DemoRunResult(
            demo: name, configuration: config, contactSupport: support, warnings: [],
            bodiesPerWorld: 0, dofsPerWorld: 0, frameDt: frameDt, framesCompleted: 0,
            compileSeconds: 0, setupSeconds: 0, stepSeconds: 0, gpuSeconds: nil,
            failure: nil, summary: nil)
        result.usesContactProducer = useProducer

        let budget: FPGSSceneCompiler.TreeBudget = config.backend == .cpu ? .cpu : .metal
        let clock = ContinuousClock()
        let compileStart = clock.now
        let compiled: FPGSCompiledScene
        do {
            compiled = try FPGSSceneCompiler.compile(
                from: scene, worlds: config.worlds,
                gravity: F3(0, 0, scene.settings.gravity), budget: budget)
        } catch {
            result.failure = .compile("\(error)")
            return result
        }
        result.compileSeconds = seconds(clock.now - compileStart)
        result.warnings = compiled.support.warnings.map(\.message)
        result.bodiesPerWorld = compiled.bodyMap.sceneBodyOfFPGSBody.count
        result.dofsPerWorld = compiled.model.dofCount / max(compiled.model.worldCount, 1)
        let rows = config.rowsPerWorld ?? compiled.recommendedRowsPerWorld
        var capacity = FPGSCapacity(maxRowsPerWorld: max(1, rows))
        // Like avbd-metal's app, grow the row capacity when a step overflows
        // it, and restart from the initial state so the run stays exact.
        for _ in 0..<8 {
            let outcome = useProducer
                ? attemptWithProducer(result, scene: scene, compiled: compiled, configuration: config,
                                      capacity: capacity, dt: dt, frameDt: frameDt, recorder: recorder)
                : attempt(result, scene: scene, compiled: compiled, configuration: config,
                          capacity: capacity, dt: dt, frameDt: frameDt, recorder: recorder)
            switch outcome {
            case .done(let finished):
                return finished
            case .overflow(let demanded):
                let current = capacity.maxRowsPerWorld
                capacity = FPGSCapacity(maxRowsPerWorld: max(demanded, current + current / 2))
                result.rowCapacityRegrowths += 1
            }
        }
        result.failure = .step(frame: 0, "row capacity still exceeded at \(capacity.maxRowsPerWorld) rows per world")
        return result
    }

    enum Attempt {
        case done(DemoRunResult)
        case overflow(demanded: Int)
    }

    /// One run at a fixed row capacity. A row-capacity overflow is reported
    /// to the caller, which retries from the initial state with more rows.
    private static func attempt(_ partial: DemoRunResult, scene: PhysicsScene,
                                compiled: FPGSCompiledScene,
                                configuration config: DemoRunConfiguration,
                                capacity: FPGSCapacity, dt: Float, frameDt: Float,
                                recorder: DemoTrajectoryRecorder?) -> Attempt {
        var result = partial
        let clock = ContinuousClock()
        let model = compiled.model
        let options = config.options()
        var overflow: Int?
        // Forward kinematics only: no built-in pair storage.
        let kinematics = FPGSCPUSolver(model: model, options: options,
                                       capacity: FPGSCapacity(maxRowsPerWorld: 64),
                                       contactStorage: .externalOnly)
        var state = compiled.initialState
        recorder?.begin(scene: scene, compiled: compiled, configuration: config, frameDt: frameDt)
        func record(_ frame: Int) {
            guard let recorder, let every = config.recordEvery, every > 0,
                  frame % every == 0 else { return }
            recorder.append(DemoFrame(index: frame, time: state.time,
                                      poses: kinematics.worldPoses(state)))
        }
        var peakRows = 0
        var brokenClosures = 0

        switch config.backend {
        case .cpu:
            let setupStart = clock.now
            let solver = FPGSCPUSolver(model: model, options: options, capacity: capacity)
            result.setupSeconds = seconds(clock.now - setupStart)
            record(0)
            var stepping = Duration.zero
            frames: for frame in 0..<config.frames {
                let start = clock.now
                for _ in 0..<config.substeps {
                    do {
                        try solver.stepChecked(&state, dt: dt)
                    } catch FPGSStepError.rowCapacityExceeded(let usage) {
                        overflow = usage.map { $0.demanded }.max() ?? 0
                        stepping += clock.now - start
                        break frames
                    } catch {
                        result.failure = .step(frame: frame, "\(error)")
                        stepping += clock.now - start
                        break frames
                    }
                    peakRows = max(peakRows, solver.rowCapacityUsage.map(\.demanded).max() ?? 0)
                }
                stepping += clock.now - start
                result.framesCompleted = frame + 1
                record(frame + 1)
            }
            result.stepSeconds = seconds(stepping)
            brokenClosures = solver.brokenClosureCount
        case .metal(let mode):
            let setupStart = clock.now
            let solver: FPGSMetalSolver
            do {
                solver = try FPGSMetalSolver(model: model, options: options, capacity: capacity,
                                             solveMode: mode)
                try solver.uploadChecked(state, resetSolverHistory: true)
            } catch let error as FPGSMetalModelError {
                result.failure = .metalModelLimit("\(error)")
                return .done(finish(result, state: state, kinematics: kinematics,
                                    peakRows: peakRows, rowCapacity: capacity.maxRowsPerWorld,
                                    brokenClosures: brokenClosures, recorder: recorder))
            } catch {
                result.failure = .setup("\(error)")
                return .done(finish(result, state: state, kinematics: kinematics,
                                    peakRows: peakRows, rowCapacity: capacity.maxRowsPerWorld,
                                    brokenClosures: brokenClosures, recorder: recorder))
            }
            result.setupSeconds = seconds(clock.now - setupStart)
            record(0)
            let chunk = config.recordEvery.map { max(1, $0) } ?? max(1, config.framesPerSubmission)
            var stepping = Duration.zero
            var gpu = 0.0
            var frame = 0
            while frame < config.frames {
                let count = min(chunk, config.frames - frame)
                let start = clock.now
                do {
                    try solver.run(steps: count * config.substeps, dt: dt)
                } catch let error as FPGSMetalModelError {
                    stepping += clock.now - start
                    result.failure = .metalModelLimit("\(error)")
                    break
                } catch FPGSMetalRunError.rowCapacityExceeded(let usage) {
                    overflow = usage.map { $0.demanded }.max() ?? 0
                    break
                } catch {
                    stepping += clock.now - start
                    result.failure = .step(frame: frame, "\(error) (within frames \(frame)..<\(frame + count))")
                    break
                }
                stepping += clock.now - start
                gpu += solver.lastGPUTime
                peakRows = max(peakRows, solver.rowCapacityUsage.map(\.demanded).max() ?? 0)
                frame += count
                result.framesCompleted = frame
                if config.recordEvery != nil {
                    solver.download(into: &state)
                    record(frame)
                }
            }
            solver.download(into: &state)
            result.stepSeconds = seconds(stepping)
            result.gpuSeconds = gpu
            brokenClosures = solver.brokenClosureCount
        }
        if let overflow { return .overflow(demanded: overflow) }
        return .done(finish(result, state: state, kinematics: kinematics, peakRows: peakRows,
                            rowCapacity: capacity.maxRowsPerWorld,
                            brokenClosures: brokenClosures, recorder: recorder))
    }

    static func finish(_ partial: DemoRunResult, state: FPGSState,
                       kinematics: FPGSCPUSolver, peakRows: Int, rowCapacity: Int,
                       brokenClosures: Int,
                       recorder: DemoTrajectoryRecorder?) -> DemoRunResult {
        var result = partial
        result.summary = summarize(state, kinematics: kinematics, peakRows: peakRows,
                                   rowCapacity: rowCapacity, brokenClosures: brokenClosures)
        if let recorder {
            do { try recorder.finish(result: result) } catch {
                if result.failure == nil { result.failure = .trajectory("\(error)") }
            }
        }
        return result
    }

    static func summarize(_ state: FPGSState, kinematics: FPGSCPUSolver,
                          peakRows: Int, rowCapacity: Int,
                          brokenClosures: Int) -> DemoStateSummary {
        let finite = state.q.allSatisfy(\.isFinite) && state.qd.allSatisfy(\.isFinite)
        var summary = DemoStateSummary(
            time: state.time, dynamicBodies: kinematics.model.bodyCount, finite: finite,
            lowestZ: .nan, highestZ: .nan, meanPosition: F3(repeating: .nan),
            maxLinearSpeed: .nan, maxAngularSpeed: .nan,
            brokenClosures: brokenClosures, peakRowUsage: peakRows, rowCapacity: rowCapacity)
        guard finite, kinematics.model.bodyCount > 0 else { return summary }
        let bodies = kinematics.worldBodyStates(state)
        var low = Float.infinity, high = -Float.infinity, sum = F3.zero
        var linear: Float = 0, angular: Float = 0
        for body in bodies {
            low = min(low, body.pose.position.z)
            high = max(high, body.pose.position.z)
            sum += body.pose.position
            linear = max(linear, simd_length(body.linearVelocity))
            angular = max(angular, simd_length(body.angularVelocity))
        }
        summary.lowestZ = low
        summary.highestZ = high
        summary.meanPosition = sum / Float(bodies.count)
        summary.maxLinearSpeed = linear
        summary.maxAngularSpeed = angular
        summary.finite = [low, high, linear, angular].allSatisfy(\.isFinite)
        return summary
    }

    static func seconds(_ duration: Duration) -> Double {
        let parts = duration.components
        return Double(parts.seconds) + Double(parts.attoseconds) * 1e-18
    }
}

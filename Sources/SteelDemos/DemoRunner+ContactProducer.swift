import Foundation
import simd
import SteelCollision
import SteelCore
import SteelMetal

/// Where a run takes its contacts from.
public enum DemoContactSource: String, Hashable, Sendable, CaseIterable {
    /// The producer when the built-in narrow phase does not cover the scene
    /// exactly (`DemoContactSupport.classify` is not `.builtIn`).
    case automatic
    /// FPGS's built-in analytic narrow phase.
    case builtIn = "built-in"
    /// SteelCollision's producers: `RigidContactCPUProducer` for the CPU
    /// backend, `RigidContactGPUProducer` for Metal, fresh every substep.
    case producer

    func usesProducer(_ support: DemoContactSupport) -> Bool {
        switch self {
        case .automatic: return support != .builtIn
        case .builtIn: return false
        case .producer: return true
        }
    }
}

/// The collision scene of a run and the FPGS-body to collision-body mapping.
/// Several worlds replicate the scene in place; the producers' world filter
/// keeps the copies apart.
struct DemoCollisionLayout {
    let scene: PhysicsScene
    /// Collision-scene body of every FPGS body, all worlds, world-major.
    let bodyTargets: [Int]
    let identities: [RigidContactShapeIdentity]?
    let worldOrigins: [F3]

    init(scene authored: PhysicsScene, compiled: FPGSCompiledScene, worlds: Int) throws {
        let local = compiled.bodyMap.sceneBodyOfFPGSBody
        guard worlds > 1 else {
            scene = authored
            bodyTargets = local
            identities = nil
            worldOrigins = [.zero]
            return
        }
        guard compiled.model.kinematicRotations.isEmpty else {
            throw DemoRunError.invalidConfiguration(
                "prescribed rotating surfaces run with the contact producer in one world only")
        }
        let (replicated, replicas) = authored.replicated(count: worlds, spacing: .zero)
        scene = replicated
        bodyTargets = replicas.flatMap { replica in local.map { replica.body($0) } }
        identities = replicas.flatMap { replica in
            authored.colliders.indices.map {
                RigidContactShapeIdentity(shape: Int32($0), world: Int32(replica.index))
            }
        }
        worldOrigins = Array(repeating: .zero, count: worlds)
    }
}

extension DemoRunner {
    /// Pair capacity per collider of the Metal producer, as avbd-metal's demo
    /// app configured it for dense FPGS scenes.
    static let producerPairsPerBody = 48
    /// Contact slots per pair in the CPU stream (one manifold's worth).
    static let contactsPerPair = 8

    /// One run at a fixed row capacity with fresh producer contacts every
    /// substep. Mirrors `attempt`; the solver consumes the external stream.
    static func attemptWithProducer(
        _ partial: DemoRunResult, scene: PhysicsScene, compiled: FPGSCompiledScene,
        configuration config: DemoRunConfiguration, capacity: FPGSCapacity, dt: Float,
        frameDt: Float, recorder: DemoTrajectoryRecorder?
    ) -> Attempt {
        var result = partial
        let clock = ContinuousClock()
        let model = compiled.model
        let options = config.options()
        var overflow: Int?
        let kinematics = FPGSCPUSolver(model: model, options: options,
                                       capacity: FPGSCapacity(maxRowsPerWorld: 64),
                                       contactStorage: .externalOnly)
        var state = compiled.initialState
        recorder?.begin(scene: scene, compiled: compiled, configuration: config, frameDt: frameDt)
        func record(_ frame: Int) {
            guard let recorder, let every = config.recordEvery, every > 0,
                  frame % every == 0 else { return }
            recorder.append(DemoFrame(index: frame, time: state.time, poses: kinematics.worldPoses(state)))
        }
        var peakRows = 0
        var brokenClosures = 0
        func finished() -> Attempt {
            if let overflow { return .overflow(demanded: overflow) }
            return .done(finish(result, state: state, kinematics: kinematics, peakRows: peakRows,
                                rowCapacity: capacity.maxRowsPerWorld, brokenClosures: brokenClosures,
                                recorder: recorder))
        }

        let setupStart = clock.now
        let layout: DemoCollisionLayout
        do {
            layout = try DemoCollisionLayout(scene: scene, compiled: compiled, worlds: config.worlds)
        } catch {
            result.failure = .setup("\(error)")
            return finished()
        }
        func poses() -> BodyPoseStream { kinematics.bodyPoseStream(state, sceneBodyOfFPGSBody: layout.bodyTargets) }
        var stepping = Duration.zero

        switch config.backend {
        case .cpu:
            let solver = FPGSCPUSolver(model: model, options: options, capacity: capacity)
            let producer: RigidContactCPUProducer
            do {
                producer = try RigidContactCPUProducer(scene: layout.scene)
                if let identities = layout.identities {
                    try producer.configureRigidContactExport(shapes: identities, worldOrigins: layout.worldOrigins)
                }
            } catch {
                result.failure = .setup("\(error)")
                return finished()
            }
            let contactCapacity = capacity.maxContactPairsPerWorld * Self.contactsPerPair * config.worlds
            result.setupSeconds = seconds(clock.now - setupStart)
            record(0)
            frames: for frame in 0..<config.frames {
                let start = clock.now
                for _ in 0..<config.substeps {
                    do {
                        let contacts = try producer.detect(poses: poses(), capacity: contactCapacity)
                        try solver.step(&state, contacts: contacts, dt: dt)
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
            let solver: FPGSMetalSolver
            let producer: RigidContactGPUProducer
            do {
                solver = try FPGSMetalSolver(model: model, options: options, capacity: capacity, solveMode: mode)
                try solver.uploadChecked(state, resetSolverHistory: true)
                producer = try RigidContactGPUProducer(scene: layout.scene,
                                                       maxPairsPerBody: Self.producerPairsPerBody)
                if let identities = layout.identities {
                    try producer.configureRigidContactExport(shapes: identities, worldOrigins: layout.worldOrigins)
                }
            } catch let error as FPGSMetalModelError {
                result.failure = .metalModelLimit("\(error)")
                return finished()
            } catch {
                result.failure = .setup("\(error)")
                return finished()
            }
            result.setupSeconds = seconds(clock.now - setupStart)
            record(0)
            var gpu = 0.0
            frames: for frame in 0..<config.frames {
                let start = clock.now
                for _ in 0..<config.substeps {
                    do {
                        // Poses go to the producer through the host: this
                        // loop reads the state back every substep.
                        producer.setDrivenBodyStates(poses().records)
                        let contacts = try producer.detectRigidContactsMetal()
                        try solver.run(steps: 1, dt: dt, metalContacts: contacts)
                        solver.download(into: &state)
                    } catch FPGSMetalRunError.rowCapacityExceeded(let usage) {
                        overflow = usage.map { $0.demanded }.max() ?? 0
                        stepping += clock.now - start
                        break frames
                    } catch {
                        result.failure = .step(frame: frame, "\(error)")
                        stepping += clock.now - start
                        break frames
                    }
                    gpu += solver.lastGPUTime
                    peakRows = max(peakRows, solver.rowCapacityUsage.map(\.demanded).max() ?? 0)
                }
                stepping += clock.now - start
                result.framesCompleted = frame + 1
                record(frame + 1)
            }
            result.stepSeconds = seconds(stepping)
            result.gpuSeconds = gpu
            brokenClosures = solver.brokenClosureCount
        }
        return finished()
    }
}

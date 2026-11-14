import simd
import SteelCollision
import SteelCore
import SteelMetal

/// Where a run takes its contacts from.
public enum DemoContactSource: String, Hashable, Sendable, CaseIterable {
    /// The producer when the built-in narrow phase does not cover the scene
    /// exactly (`DemoContactSupport.classify` is not `.builtIn`).
    case automatic
    /// Steel's built-in analytic narrow phase.
    case builtIn = "built-in"
    /// SteelCollision's producers: `RigidContactCPUProducer` for the CPU
    /// backend, `RigidContactGPUProducer` for Metal, fresh every substep.
    case producer

    public func usesProducer(_ support: DemoContactSupport) -> Bool {
        switch self {
        case .automatic: return support != .builtIn
        case .builtIn: return false
        case .producer: return true
        }
    }
}

/// The collision scene of a compiled demo or scene folder bound to the solver's body layout
/// (`RigidContactBinding`), from which `DemoSolver` builds the producer of its backend.
/// Several worlds replicate the scene in place; the producers' world filter keeps the copies apart.
public struct DemoContacts {
    public let binding: RigidContactBinding

    /// Pair capacity per collider of the Metal producer, as avbd-metal's demo
    /// app configured it for dense Steel scenes.
    static let producerPairsPerBody = 48

    /// Contacts for a solver whose model was compiled from another source, for example a scene
    /// folder (`SteelScene.CompiledScene.contacts`).
    public init(binding: RigidContactBinding) {
        self.binding = binding
    }

    /// - Parameters:
    ///   - scene: the authored single-world scene the model was compiled from.
    public init(scene authored: PhysicsScene, compiled: SteelCompiledScene) throws {
        let worlds = compiled.model.worldCount
        if worlds > 1, !compiled.model.kinematicRotations.isEmpty {
            throw DemoRunError.invalidConfiguration(
                "prescribed rotating surfaces run with the contact producer in one world only")
        }
        binding = try RigidContactBinding(template: authored, bodyOfSolverBody: compiled.bodyMap.sceneBodyOfSteelBody,
                                          worlds: worlds)
    }

    /// Collision-scene body of every Steel body, all worlds, world-major.
    var bodyTargets: [Int] { binding.bodyTargets }
    var worldOrigins: [F3] { binding.worldOrigins }

    /// SteelCollision's Metal producer for this scene, configured for the solver's worlds.
    func makeGPUProducer() throws -> RigidContactGPUProducer {
        try binding.makeGPUProducer(maxPairsPerBody: DemoContacts.producerPairsPerBody)
    }
}

/// The producer of one `DemoSolver`, and the forward kinematics that publish
/// the solver state to it.
final class DemoContactFeed {
    private let contacts: DemoContacts
    private let kinematics: SteelCPUSolver
    private let cpu: RigidContactCPUProducer?
    private let gpu: RigidContactGPUProducer?
    private let contactCapacity: Int

    init(_ contacts: DemoContacts, model: SteelModel, options: SteelOptions, capacity: SteelCapacity,
         backend: DemoBackend) throws {
        self.contacts = contacts
        kinematics = SteelCPUSolver(model: model, options: options,
                                   capacity: SteelCapacity(maxRowsPerWorld: 64), contactStorage: .externalOnly)
        contactCapacity = capacity.maxContactPairsPerWorld * collisionContactsPerPair * model.worldCount
        switch backend {
        case .cpu:
            cpu = try contacts.binding.makeCPUProducer()
            gpu = nil
        case .metal:
            cpu = nil
            gpu = try contacts.makeGPUProducer()
        case .colored:
            throw DemoBackendError.coloredNeedsSceneFolder
        }
    }

    private func poses(_ state: SteelState) -> BodyPoseStream {
        kinematics.bodyPoseStream(state, sceneBodyOfSteelBody: contacts.binding.bodyTargets)
    }

    /// Contacts at `state` for the CPU oracle.
    func hostContacts(_ state: SteelState) throws -> RigidContactStream {
        guard let cpu else { preconditionFailure("the Metal backend uses deviceContacts") }
        return try cpu.detect(poses: poses(state), capacity: contactCapacity)
    }

    /// Contacts at `state` for the Metal solver, for one step of `dt`: the
    /// speculative look-ahead covers exactly the step the contacts serve,
    /// since they are regenerated before every solver step.
    func deviceContacts(_ state: SteelState, dt: Float) throws -> RigidContactMetalStream {
        guard let gpu else { preconditionFailure("the CPU backend uses hostContacts") }
        gpu.timeStep = dt
        try gpu.setBodyStates(poses(state).records)
        return try gpu.detectRigidContactsMetal()
    }
}

/// Contact slots per pair in the CPU stream (one manifold's worth).
private let collisionContactsPerPair = 8

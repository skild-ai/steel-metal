import simd
import SteelCollision
import SteelCore
import SteelMetal

/// The collision scene of a compiled scene bound to the solver's body layout
/// (`RigidContactBinding`), from which `DemoSolver` builds the producer of its backend.
/// Several worlds replicate the scene in place; the producers' world filter keeps the copies apart.
public struct DemoContacts {
    public let binding: RigidContactBinding

    /// Pair capacity per collider of the Metal producer, as avbd-metal's demo
    /// app configured it for dense Steel scenes.
    public static let producerPairsPerBody = 48

    /// Contacts for a solver whose model was compiled from another source, for example a scene
    /// folder (`SteelScene.CompiledScene.contacts`).
    public init(binding: RigidContactBinding) {
        self.binding = binding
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
    private let cpu: RigidContactCPUProducer
    private let contactCapacity: Int

    init(_ contacts: DemoContacts, model: SteelModel, options: SteelOptions, capacity: SteelCapacity) throws {
        self.contacts = contacts
        kinematics = SteelCPUSolver(
            model: model, options: options,
            capacity: SteelCapacity(maxRowsPerWorld: 64), contactStorage: .externalOnly)
        contactCapacity = capacity.maxContactPairsPerWorld * collisionContactsPerPair * model.worldCount
        cpu = try contacts.binding.makeCPUProducer()
    }

    func hostContacts(_ state: SteelState) throws -> RigidContactStream {
        let poses = kinematics.bodyPoseStream(state, sceneBodyOfSteelBody: contacts.binding.bodyTargets)
        return try cpu.detect(poses: poses, capacity: contactCapacity)
    }
}

/// Contact slots per pair in the CPU stream (one manifold's worth).
private let collisionContactsPerPair = 8

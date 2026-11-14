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

    public func usesProducer(_ support: DemoContactSupport) -> Bool {
        switch self {
        case .automatic: return support != .builtIn
        case .builtIn: return false
        case .producer: return true
        }
    }
}

/// The collision scene of a compiled demo and the FPGS-body to collision-body
/// mapping, from which `DemoSolver` builds the producer of its backend.
/// Several worlds replicate the scene in place; the producers' world filter
/// keeps the copies apart.
public struct DemoContacts {
    let scene: PhysicsScene
    /// Collision-scene body of every FPGS body, all worlds, world-major.
    let bodyTargets: [Int]
    let identities: [RigidContactShapeIdentity]?
    let worldOrigins: [F3]

    /// Pair capacity per collider of the Metal producer, as avbd-metal's demo
    /// app configured it for dense FPGS scenes.
    static let producerPairsPerBody = 48

    /// - Parameters:
    ///   - scene: the authored single-world scene the model was compiled from.
    public init(scene authored: PhysicsScene, compiled: FPGSCompiledScene) throws {
        let local = compiled.bodyMap.sceneBodyOfFPGSBody
        let worlds = compiled.model.worldCount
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
        var (replicated, replicas) = authored.replicated(count: worlds, spacing: .zero)
        // Static geometry that no joint, spring or exclusion refers to is the
        // same in every world: the first replica's copy is shared (world -1)
        // and the others are disabled, so the broad phase tests one ground
        // against every world instead of one ground per world.
        var related = Set<Int>()
        for joint in authored.joints { related.insert(joint.bodyA); related.insert(joint.bodyB) }
        for spring in authored.springs { related.insert(spring.bodyA); related.insert(spring.bodyB) }
        for pair in authored.collisionExclusions { related.insert(pair.bodyA); related.insert(pair.bodyB) }
        let shared = authored.colliders.map { collider in
            !authored.bodies[collider.body].isDynamic && !related.contains(collider.body)
        }
        for replica in replicas.dropFirst() {
            for c in authored.colliders.indices where shared[c] {
                replicated.colliders[replica.collider(c)].collisionEnabled = false
            }
        }
        scene = replicated
        bodyTargets = replicas.flatMap { replica in local.map { replica.body($0) } }
        identities = replicas.flatMap { replica in
            authored.colliders.indices.map {
                RigidContactShapeIdentity(shape: Int32($0), world: shared[$0] ? -1 : Int32(replica.index))
            }
        }
        worldOrigins = Array(repeating: .zero, count: worlds)
    }
}

extension DemoContacts {
    /// SteelCollision's Metal producer for this scene, configured for the
    /// solver's worlds.
    func makeGPUProducer() throws -> RigidContactGPUProducer {
        let producer = try RigidContactGPUProducer(scene: scene, maxPairsPerBody: DemoContacts.producerPairsPerBody)
        if let identities {
            try producer.configureRigidContactExport(shapes: identities, worldOrigins: worldOrigins)
        }
        return producer
    }
}

/// The producer of one `DemoSolver`, and the forward kinematics that publish
/// the solver state to it.
final class DemoContactFeed {
    private let contacts: DemoContacts
    private let kinematics: FPGSCPUSolver
    private let cpu: RigidContactCPUProducer?
    private let gpu: RigidContactGPUProducer?
    private let contactCapacity: Int

    init(_ contacts: DemoContacts, model: FPGSModel, options: FPGSOptions, capacity: FPGSCapacity,
         backend: DemoBackend) throws {
        self.contacts = contacts
        kinematics = FPGSCPUSolver(model: model, options: options,
                                   capacity: FPGSCapacity(maxRowsPerWorld: 64), contactStorage: .externalOnly)
        contactCapacity = capacity.maxContactPairsPerWorld * collisionContactsPerPair * model.worldCount
        switch backend {
        case .cpu:
            let producer = try RigidContactCPUProducer(scene: contacts.scene)
            if let identities = contacts.identities {
                try producer.configureRigidContactExport(shapes: identities, worldOrigins: contacts.worldOrigins)
            }
            cpu = producer
            gpu = nil
        case .metal:
            cpu = nil
            gpu = try contacts.makeGPUProducer()
        }
    }

    private func poses(_ state: FPGSState) -> BodyPoseStream {
        kinematics.bodyPoseStream(state, sceneBodyOfFPGSBody: contacts.bodyTargets)
    }

    /// Contacts at `state` for the CPU oracle.
    func hostContacts(_ state: FPGSState) throws -> RigidContactStream {
        guard let cpu else { preconditionFailure("the Metal backend uses deviceContacts") }
        return try cpu.detect(poses: poses(state), capacity: contactCapacity)
    }

    /// Contacts at `state` for the Metal solver, for one step of `dt`: the
    /// speculative look-ahead covers exactly the step the contacts serve,
    /// since they are regenerated before every solver step.
    func deviceContacts(_ state: FPGSState, dt: Float) throws -> RigidContactMetalStream {
        guard let gpu else { preconditionFailure("the CPU backend uses hostContacts") }
        gpu.timeStep = dt
        try gpu.setBodyStates(poses(state).records)
        return try gpu.detectRigidContactsMetal()
    }
}

/// Contact slots per pair in the CPU stream (one manifold's worth).
private let collisionContactsPerPair = 8

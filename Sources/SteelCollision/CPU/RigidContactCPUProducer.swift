import simd
import SteelCore

/// CPU producer of the backend-neutral rigid contact stream, and the oracle
/// for `RigidContactGPUProducer`.
///
/// Callers publish authored-body poses and receive geometry and material
/// contacts that any impulse backend can consume. A deterministic
/// sweep-and-prune broad phase keeps the single-world path out of the
/// quadratic all-pairs loop. Ported from avbd-metal's
/// `RigidContactCPUProducer`, minus the AVBD CPU solver it borrowed its
/// collision world from.
public final class RigidContactCPUProducer {
    public enum ProducerError: Error, CustomStringConvertible {
        case invalidCapacity(Int)
        case invalidMargin(Float)
        case invalidTimeStep(Float)
        case invalidBodyPose(index: Int)
        case duplicateBodyPose(index: Int)
        case missingBodyPose(index: Int)
        case invalidContactNormal(shapeA: Int, shapeB: Int)
        case convexQuery(colliderA: Int, colliderB: Int, failure: ConvexNarrowPhase.Failure)

        public var description: String {
            switch self {
            case .invalidCapacity(let capacity):
                return "contact capacity must be nonnegative, got \(capacity)"
            case .invalidTimeStep(let dt):
                return "contact refresh step must be finite and positive, got \(dt)"
            case .invalidMargin(let margin):
                return "contact margin must be finite and nonnegative, got \(margin)"
            case .invalidBodyPose(let index):
                return "body-pose stream contains an invalid pose for body \(index)"
            case .duplicateBodyPose(let index):
                return "body-pose stream contains body \(index) more than once"
            case .missingBodyPose(let index):
                return "body-pose stream is missing dynamic scene body \(index)"
            case let .invalidContactNormal(shapeA, shapeB):
                return "contact manifold for colliders \(shapeA)/\(shapeB) has a non-finite or zero normal"
            case let .convexQuery(colliderA, colliderB, failure):
                return "convex query failed for colliders \(colliderA) and \(colliderB): \(failure)"
            }
        }
    }

    private struct Proxy {
        let shapeIndex: Int
        let collider: SceneCollider
        let geometry: CPUCollider
    }

    private struct Endpoint {
        let proxy: Int
        let minimum: F3
        let maximum: F3
    }

    private struct ExportedContact {
        let record: RigidContactRecord
        let material: RigidContactMaterial
    }

    private let scene: PhysicsScene
    private var bodyPoses: [Transform]
    private var bodyVelocities: [(linear: F3, angular: F3)]
    private var proxies: [Proxy] = []
    private var policy: CollisionPairPolicy
    private var layout: ContactExportLayout
    private let dynamicBodies: [Int]
    private var poseSeenGeneration: [UInt32]
    private var poseGeneration: UInt32 = 0
    private var endpoints: [Endpoint] = []
    private var exported: [ExportedContact] = []
    private var contacts: [CPUContactPoint] = []

    /// Contacts each world demanded in the last `detect`, before any capacity
    /// clipping (index = world of the export layout).
    public private(set) var lastWorldContactDemand: [Int] = []
    /// Torus/hull pairs are validated once the export worlds are known.
    private var torusHullPairsChecked = false

    public init(scene: PhysicsScene, filter: RigidCollisionFilter = RigidCollisionFilter()) throws {
        try scene.validateCollisionGeometry()
        self.scene = scene
        policy = try CollisionPairPolicy(scene: scene, filter: filter)
        layout = .identity(colliderCount: scene.colliders.count)
        bodyPoses = scene.bodies.map {
            Transform(position: $0.position, rotation: $0.rotation)
        }
        bodyVelocities = scene.bodies.map { ($0.velocity, $0.angularVelocity) }
        dynamicBodies = scene.bodies.indices.filter { scene.bodies[$0].isDynamic }
        poseSeenGeneration = Array(repeating: 0, count: scene.bodies.count)
        endpoints.reserveCapacity(scene.colliders.count)
        exported.reserveCapacity(scene.colliders.count * 4)
        contacts.reserveCapacity(8)

        for (shapeIndex, collider) in scene.colliders.enumerated()
        where collider.collisionEnabled && policy.participates(shapeIndex) {
            proxies.append(
                Proxy(
                    shapeIndex: shapeIndex, collider: collider,
                    geometry: CPUCollider(index: shapeIndex, collider: collider, assets: scene.convexAssets)))
        }
    }

    /// Map producer colliders to the solver's replica-local shapes and worlds,
    /// as `RigidContactGPUProducer.configureRigidContactExport` does. Worlds
    /// also filter pairs: colliders of two different worlds never meet.
    public func configureRigidContactExport(
        shapes: [RigidContactShapeIdentity],
        worldOrigins: [F3]
    ) throws {
        let layout = try ContactExportLayout(identities: shapes, worldOrigins: worldOrigins, scene: scene)
        var policy = self.policy
        policy.worlds = layout.identities.map(\.world)
        try scene.validateTorusHullPairs(policy: policy)
        self.layout = layout
        self.policy = policy
        torusHullPairsChecked = true
    }

    /// Produce current contacts and bound the next refresh using pair
    /// clearance and relative surface motion. The bound uses current velocity;
    /// it is an adaptive discrete-contact policy, not swept collision detection.
    public func detect(
        poses: BodyPoseStream, capacity: Int, maximumTimeStep: Float,
        margin: Float? = nil
    ) throws -> (contacts: RigidContactStream, timeStep: Float) {
        guard maximumTimeStep.isFinite, maximumTimeStep > 0 else {
            throw ProducerError.invalidTimeStep(maximumTimeStep)
        }
        let stream = try detect(poses: poses, capacity: capacity, margin: margin)
        let contactMargin = margin ?? scene.settings.collisionMargin
        guard contactMargin > 0 else { return (stream, maximumTimeStep) }
        var linear = [F3](repeating: .zero, count: scene.bodies.count)
        var angular = [Float](repeating: 0, count: scene.bodies.count)
        for pose in poses.records {
            let speed = length(pose.linearVelocity) + length(pose.angularVelocity)
            guard speed.isFinite else { throw ProducerError.invalidBodyPose(index: pose.body) }
            linear[pose.body] = pose.linearVelocity
            angular[pose.body] = length(pose.angularVelocity)
        }
        let rotationSpeed = proxies.map { proxy in
            angular[proxy.collider.body]
                * (length(
                    proxy.geometry.localPosition
                        + proxy.geometry.localRotation.act(proxy.geometry.localBoundsCenter))
                    + proxy.geometry.boundingRadius)
        }
        let speed = proxies.indices.map { length(linear[proxies[$0].collider.body]) + rotationSpeed[$0] }
        let maximumSpeed = speed.max() ?? 0
        var step = maximumTimeStep
        for left in endpoints.indices {
            let a = endpoints[left], pa = proxies[a.proxy], bodyA = pa.collider.body
            let reach = (speed[a.proxy] + maximumSpeed) * maximumTimeStep + contactMargin
            for right in (left + 1)..<endpoints.count {
                let b = endpoints[right]
                if b.minimum.x > a.maximum.x + reach { break }
                let pb = proxies[b.proxy], bodyB = pb.collider.body
                if bodyA == bodyB || (!scene.bodies[bodyA].isDynamic && !scene.bodies[bodyB].isDynamic)
                    || !policy.pairAllowed(
                        colliderA: pa.shapeIndex, colliderB: pb.shapeIndex,
                        bodyA: bodyA, bodyB: bodyB)
                {
                    continue
                }
                let closingBound =
                    length(linear[bodyA] - linear[bodyB])
                    + rotationSpeed[a.proxy] + rotationSpeed[b.proxy]
                guard closingBound > 0 else { continue }
                let gap = length(simd_max(F3.zero, simd_max(a.minimum - b.maximum, b.minimum - a.maximum)))
                step = min(step, 0.5 * max(gap, contactMargin) / closingBound)
            }
        }
        guard step.isFinite, step > 0 else { throw ProducerError.invalidTimeStep(step) }
        return (stream, step)
    }

    /// Rebuild contacts at the supplied poses. Every dynamic body in the
    /// authored scene must be present; static bodies keep their authored pose
    /// unless a record moves them. Witnesses are in owner-body local
    /// coordinates (static owners: replica-local world coordinates) and
    /// normals are evaluated in world space for this exact pose.
    public func detect(
        poses: BodyPoseStream, capacity: Int,
        margin: Float? = nil
    ) throws -> RigidContactStream {
        guard capacity >= 0 else { throw ProducerError.invalidCapacity(capacity) }
        if !torusHullPairsChecked {
            try scene.validateTorusHullPairs(policy: policy)
            torusHullPairsChecked = true
        }
        let contactMargin = margin ?? scene.settings.collisionMargin
        guard contactMargin.isFinite, contactMargin >= 0 else {
            throw ProducerError.invalidMargin(contactMargin)
        }

        poseGeneration &+= 1
        if poseGeneration == 0 {
            poseSeenGeneration = Array(repeating: 0, count: scene.bodies.count)
            poseGeneration = 1
        }
        for record in poses.records {
            guard scene.bodies.indices.contains(record.body) else {
                throw ProducerError.invalidBodyPose(index: record.body)
            }
            guard poseSeenGeneration[record.body] != poseGeneration else {
                throw ProducerError.duplicateBodyPose(index: record.body)
            }
            let q = record.rotation
            let normSquared = q.real * q.real + simd_length_squared(q.imag)
            guard record.position.x.isFinite, record.position.y.isFinite,
                record.position.z.isFinite, normSquared.isFinite,
                normSquared > 1e-12
            else {
                throw ProducerError.invalidBodyPose(index: record.body)
            }
            poseSeenGeneration[record.body] = poseGeneration
            bodyPoses[record.body] = Transform(position: record.position, rotation: record.rotation.normalized)
            bodyVelocities[record.body] = (record.linearVelocity, record.angularVelocity)
        }
        for body in dynamicBodies where poseSeenGeneration[body] != poseGeneration {
            throw ProducerError.missingBodyPose(index: body)
        }

        endpoints.removeAll(keepingCapacity: true)
        for (index, proxy) in proxies.enumerated() {
            let bounds = proxy.geometry.worldBounds(owner(proxy.collider.body))
            endpoints.append(Endpoint(proxy: index, minimum: bounds.min, maximum: bounds.max))
        }
        endpoints.sort {
            $0.minimum.x == $1.minimum.x
                ? proxies[$0.proxy].shapeIndex < proxies[$1.proxy].shapeIndex
                : $0.minimum.x < $1.minimum.x
        }

        exported.removeAll(keepingCapacity: true)
        var basis = (F3.zero, F3.zero, F3.zero)
        var pairIndex = 0

        for left in endpoints.indices {
            let endpointA = endpoints[left]
            for right in endpoints.index(after: left)..<endpoints.endIndex {
                let endpointB = endpoints[right]
                if endpointB.minimum.x > endpointA.maximum.x + contactMargin { break }
                guard endpointA.minimum.y <= endpointB.maximum.y + contactMargin,
                    endpointB.minimum.y <= endpointA.maximum.y + contactMargin,
                    endpointA.minimum.z <= endpointB.maximum.z + contactMargin,
                    endpointB.minimum.z <= endpointA.maximum.z + contactMargin
                else { continue }
                let rawA = proxies[endpointA.proxy]
                let rawB = proxies[endpointB.proxy]
                let bodyAIndex = rawA.collider.body
                let bodyBIndex = rawB.collider.body
                if bodyAIndex == bodyBIndex { continue }
                if !scene.bodies[bodyAIndex].isDynamic && !scene.bodies[bodyBIndex].isDynamic { continue }
                guard
                    policy.pairAllowed(
                        colliderA: rawA.shapeIndex, colliderB: rawB.shapeIndex,
                        bodyA: bodyAIndex, bodyB: bodyBIndex)
                else { continue }

                // Canonical collider order makes contact runs deterministic
                // independent of sweep ordering.
                let a = rawA.shapeIndex < rawB.shapeIndex ? rawA : rawB
                let b = rawA.shapeIndex < rawB.shapeIndex ? rawB : rawA
                let ownerA = a.collider.body
                let ownerB = b.collider.body
                contacts.removeAll(keepingCapacity: true)
                let count: Int
                switch CPUNarrowPhase.collideColliders(
                    assets: scene.convexAssets,
                    bodyA: owner(ownerA), colliderA: a.geometry,
                    bodyB: owner(ownerB), colliderB: b.geometry,
                    margin: contactMargin, &contacts, &basis)
                {
                case .success(let value):
                    count = value
                case .failure(let failure):
                    throw ProducerError.convexQuery(
                        colliderA: a.shapeIndex, colliderB: b.shapeIndex,
                        failure: failure)
                }
                guard count > 0 else { continue }
                let normal = -basis.0
                let normalLengthSquared = simd_length_squared(normal)
                guard normalLengthSquared.isFinite, normalLengthSquared > 1e-12 else {
                    throw ProducerError.invalidContactNormal(shapeA: a.shapeIndex, shapeB: b.shapeIndex)
                }
                let identity = try layout.map(a.shapeIndex, b.shapeIndex, pair: pairIndex)
                pairIndex += 1

                // Both Coulomb coefficients travel with the contact so an
                // impulse backend can keep its own static-friction anchors.
                let friction = scene.settings.frictionCombineMode.combine(
                    a.collider.dynamicFriction, b.collider.dynamicFriction)
                let staticFriction = scene.settings.frictionCombineMode.combine(
                    a.collider.friction, b.collider.friction)
                let restitution = scene.settings.restitutionCombineMode.combine(
                    a.collider.restitution, b.collider.restitution)
                for contact in contacts.prefix(count) {
                    let worldA = witnessWorld(contact.rA, proxy: a)
                    let worldB = witnessWorld(contact.rB, proxy: b)
                    exported.append(
                        ExportedContact(
                            record: RigidContactRecord(
                                shapeA: identity.shapeA, shapeB: identity.shapeB,
                                worldIndex: identity.world, feature: contact.featureKey,
                                pointA: witnessStorage(worldA, owner: ownerA, origin: identity.origin),
                                thicknessA: 0,
                                pointB: witnessStorage(worldB, owner: ownerB, origin: identity.origin),
                                thicknessB: 0,
                                normal: normal, friction: friction),
                            material: RigidContactMaterial(
                                restitution: restitution,
                                staticFriction: staticFriction)))
                }
            }
        }

        exported.sort {
            let a = $0.record, b = $1.record
            if a.worldIndex != b.worldIndex { return a.worldIndex < b.worldIndex }
            if a.shapeA != b.shapeA { return a.shapeA < b.shapeA }
            if a.shapeB != b.shapeB { return a.shapeB < b.shapeB }
            return a.feature < b.feature
        }
        var demand = [Int](repeating: 0, count: layout.worldOrigins.count)
        for contact in exported { demand[Int(contact.record.worldIndex)] += 1 }
        lastWorldContactDemand = demand
        // CPU consumers need compact arrays, not a worst-case pool. The
        // caller's cap survives through candidateCount so overflow still
        // fails loudly at the solver boundary.
        var stream = RigidContactStream(capacity: min(capacity, exported.count))
        for contact in exported {
            stream.append(contact.record, material: contact.material)
        }
        return stream
    }

    private func owner(_ body: Int) -> CollisionProxy {
        CollisionProxy(
            position: bodyPoses[body].position, rotation: bodyPoses[body].rotation,
            velocity: bodyVelocities[body].linear, angularVelocity: bodyVelocities[body].angular)
    }

    private func witnessWorld(_ stored: F3, proxy: Proxy) -> F3 {
        let pose = bodyPoses[proxy.collider.body]
        return pose.position
            + (proxy.geometry.usesWorldSpaceRoundAnchor
                ? stored : pose.rotation.act(stored))
    }

    private func witnessStorage(_ world: F3, owner: Int, origin: F3) -> F3 {
        guard scene.bodies[owner].isDynamic else { return world - origin }
        return bodyPoses[owner].inverse.point(world)
    }
}

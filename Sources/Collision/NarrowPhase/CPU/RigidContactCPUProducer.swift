// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene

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
        /// The collider's centre in its body frame and its bounding radius as the Metal producer
        /// uploads them, which bound the pair's closing speed when contacts are predicted.
        let predictionCenter: F3
        let predictionRadius: Float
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

    private let largestAuthoredGap: Float
    private let largestSurfaceMargin: Float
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

    public init(scene: PhysicsScene, filter: RigidCollisionFilter = RigidCollisionFilter()) throws {
        try scene.validateCollisionGeometry()
        if let cap = scene.settings.speculativeContactGapMax, !cap.isFinite || cap < 0 { throw ProducerError.invalidMargin(cap) }
        self.scene = scene
        largestSurfaceMargin = max(0, scene.colliders.map(\.surfaceMargin).max() ?? 0)
        largestAuthoredGap = scene.colliders.map { ($0.contactGap ?? scene.settings.collisionMargin / 2) + $0.surfaceMargin }.max() ?? 0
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

        let convex = scene.settings.speculativeContactGapMax == nil
            ? nil : try ConvexGPUUploadBuilder.makeConvexGPUUpload(scene: scene)
        for (shapeIndex, collider) in scene.colliders.enumerated()
        where collider.collisionEnabled && policy.participates(shapeIndex) {
            let geometry = CPUCollider(index: shapeIndex, collider: collider, assets: scene.convexAssets)
            proxies.append(Proxy(
                shapeIndex: shapeIndex, collider: collider, geometry: geometry,
                predictionCenter: convex?.colliderLocalPositions[shapeIndex] ?? collider.localPosition,
                predictionRadius: convex.map { RigidContactGPUProducer.radius(collider, index: shapeIndex, convex: $0) } ?? 0))
        }
    }

    /// A clipped face starts with four corner witnesses. The final count depends on motion.
    package static let faceManifoldPoints = 4

    /// Estimate the initial contact density once during scene compilation. Reuse the
    /// producer's authored transforms, margins and filters without running the narrow phase.
    package func initialManifoldPointEstimate() -> Int {
        let margin = max(scene.settings.collisionMargin + 2 * largestSurfaceMargin, 2 * largestAuthoredGap,
            scene.settings.speculativeContactGapMax.map { $0 + 2 * largestSurfaceMargin } ?? 0)
        let bounds = proxies.enumerated().map { i, proxy in
            let box = proxy.geometry.worldBounds(owner(proxy.collider.body))
            return Endpoint(proxy: i, minimum: box.min, maximum: box.max)
        }.sorted { $0.minimum.x < $1.minimum.x }

        var points = 0
        for left in bounds.indices {
            let a = bounds[left], first = proxies[a.proxy]
            for right in (left + 1)..<bounds.count {
                let b = bounds[right]
                if b.minimum.x > a.maximum.x + margin { break }
                if a.minimum.y > b.maximum.y + margin || b.minimum.y > a.maximum.y + margin
                    || a.minimum.z > b.maximum.z + margin || b.minimum.z > a.maximum.z + margin { continue }
                let second = proxies[b.proxy], ownerA = first.collider.body, ownerB = second.collider.body
                guard ownerA != ownerB, scene.bodies[ownerA].isDynamic || scene.bodies[ownerB].isDynamic,
                    policy.pairAllowed(colliderA: first.shapeIndex, colliderB: second.shapeIndex, bodyA: ownerA, bodyB: ownerB)
                else { continue }
                let round = (first.geometry.shape == .sphere && !first.geometry.hasConvexHull)
                    || (second.geometry.shape == .sphere && !second.geometry.hasConvexHull)
                points += round ? 1 : Self.faceManifoldPoints
            }
        }
        return points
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
        self.layout = layout
        self.policy = policy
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
        let stream = try detect(poses: poses, capacity: capacity, margin: margin, predictionHorizon: maximumTimeStep)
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
        margin: Float? = nil, predictionHorizon: Float? = nil
    ) throws -> RigidContactStream {
        guard capacity >= 0 else { throw ProducerError.invalidCapacity(capacity) }
        let contactMargin = margin ?? scene.settings.collisionMargin
        guard contactMargin.isFinite, contactMargin >= 0 else {
            throw ProducerError.invalidMargin(contactMargin)
        }

        let cap = scene.settings.speculativeContactGapMax
        let horizon = predictionHorizon ?? scene.settings.dt
        if cap != nil && (!horizon.isFinite || horizon < 0) { throw ProducerError.invalidTimeStep(horizon) }
        let broadMargin = max(contactMargin + 2 * largestSurfaceMargin, 2 * largestAuthoredGap,
            cap.map { $0 + 2 * largestSurfaceMargin } ?? 0)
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
                if endpointB.minimum.x > endpointA.maximum.x + broadMargin { break }
                guard endpointA.minimum.y <= endpointB.maximum.y + broadMargin,
                    endpointB.minimum.y <= endpointA.maximum.y + broadMargin,
                    endpointA.minimum.z <= endpointB.maximum.z + broadMargin,
                    endpointB.minimum.z <= endpointA.maximum.z + broadMargin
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
                let baseGap = (a.collider.contactGap ?? contactMargin / 2) + (b.collider.contactGap ?? contactMargin / 2)
                var reach = baseGap
                if let cap {
                    // As the Metal pair margins: the colliders' relative speed plus each one's
                    // spin times its bounding radius, over the step, capped, at least the gaps.
                    let poseA = bodyPoses[ownerA], poseB = bodyPoses[ownerB]
                    let va = bodyVelocities[ownerA], vb = bodyVelocities[ownerB]
                    let centerA = poseA.position + poseA.rotation.act(a.predictionCenter)
                    let centerB = poseB.position + poseB.rotation.act(b.predictionCenter)
                    let velocityA = va.linear + simd_cross(va.angular, centerA - poseA.position)
                    let velocityB = vb.linear + simd_cross(vb.angular, centerB - poseB.position)
                    let speed = simd_length(velocityB - velocityA) + simd_length(va.angular) * a.predictionRadius
                        + simd_length(vb.angular) * b.predictionRadius
                    reach = max(baseGap, min(cap, speed * horizon)).nextUp
                }
                let margin = max(0, reach + a.collider.surfaceMargin + b.collider.surfaceMargin)
                let count: Int
                if a.geometry.meshSDF != nil || b.geometry.meshSDF != nil {
                    CPUNarrowPhase.collideMeshSDF(
                        a.geometry, owner(ownerA), b.geometry, owner(ownerB),
                        margin: margin, surfaceMargins: a.collider.surfaceMargin + b.collider.surfaceMargin,
                        assets: scene.convexAssets, contacts: &contacts)
                    count = contacts.count
                } else {
                    switch CPUNarrowPhase.collideColliders(
                        assets: scene.convexAssets,
                        bodyA: owner(ownerA), colliderA: a.geometry,
                        bodyB: owner(ownerB), colliderB: b.geometry,
                        margin: margin, &contacts, &basis) {
                    case .success(let value):
                        count = value
                    case .failure(let failure):
                        throw ProducerError.convexQuery(
                            colliderA: a.shapeIndex, colliderB: b.shapeIndex, failure: failure)
                    }
                }
                guard count > 0 else { continue }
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
                let radiusA = a.geometry.contactCoreRadius, radiusB = b.geometry.contactCoreRadius
                for contact in contacts.prefix(count) {
                    let normal = contact.normalAB ?? -basis.0
                    let normalLengthSquared = simd_length_squared(normal)
                    guard normalLengthSquared.isFinite, normalLengthSquared > 1e-12 else {
                        throw ProducerError.invalidContactNormal(shapeA: a.shapeIndex, shapeB: b.shapeIndex)
                    }
                    let surfaceA = witnessWorld(contact.rA, proxy: a), surfaceB = witnessWorld(contact.rB, proxy: b)
                    let worldA = surfaceA + normal * a.collider.surfaceMargin
                    let worldB = surfaceB - normal * b.collider.surfaceMargin
                    if cap == nil && simd_dot(normal, worldB - worldA) > baseGap && baseGap + a.collider.surfaceMargin + b.collider.surfaceMargin < 0 { continue }
                    if let cap {
                        let va = bodyVelocities[ownerA], vb = bodyVelocities[ownerB]
                        let velocityA = va.linear + simd_cross(va.angular, surfaceA-bodyPoses[ownerA].position)
                        let velocityB = vb.linear + simd_cross(vb.angular, surfaceB-bodyPoses[ownerB].position)
                        let predicted = min(cap, max(0,simd_dot(normal,velocityA-velocityB))*horizon)
                        if simd_dot(normal,worldB-worldA) > max(baseGap,predicted) { continue }
                    }
                    exported.append(
                        ExportedContact(
                            record: RigidContactRecord(
                                shapeA: identity.shapeA, shapeB: identity.shapeB,
                                worldIndex: identity.world, feature: contact.featureKey,
                                pointA: witnessStorage(surfaceA - normal * radiusA, owner: ownerA, origin: identity.origin),
                                thicknessA: radiusA + a.collider.surfaceMargin,
                                pointB: witnessStorage(surfaceB + normal * radiusB, owner: ownerB, origin: identity.origin),
                                thicknessB: radiusB + b.collider.surfaceMargin,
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

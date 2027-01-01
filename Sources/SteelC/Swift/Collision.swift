// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// The collision pipeline behind a C model: SteelCollision's Metal producer,
// built from the model's shapes, running inside the resident loop.
import CSteel
import Foundation
import Metal
import Collision
import Scene
import Solver

/// Value snapshot used by both collision producers if the author later edits the builder.
struct SteelCollisionGeometry {
    let links: [SteelLinkRecord]
    let shapes: [SteelShapeRecord]
    let filters: [(Int, Int)]
    let ground: (enabled: Bool, friction: Float, restitution: Float)
    let groundContactGap: Float?
    let groundSurfaceMargin: Float
    init(_ builder: SteelModelBuilder) {
        links = builder.links; shapes = builder.shapes; filters = builder.filters; ground = builder.ground
        groundContactGap = builder.groundContactGap; groundSurfaceMargin = builder.groundSurfaceMargin
    }
}

/// Map collision-scene configuration failures to C invalid-argument errors.
func mapCollisionProducerError<T>(_ body: () throws -> T) throws -> T {
    do {
        return try body()
    } catch let error as CollisionSceneError {
        throw SteelCError.invalid("collision shapes: \(error)")
    } catch let error as CollisionConfigurationError {
        throw SteelCError.invalid("collision shapes: \(error)")
    }
}

/// Shared `PhysicsScene` and identity-map construction used by both Metal (`RigidContactGPUProducer`)
/// and CPU (`RigidContactCPUProducer`) external collision pipelines.
struct SteelCollisionSceneData {
    let scene: PhysicsScene
    let filter: RigidCollisionFilter
    let identities: [RigidContactShapeIdentity]
    let bodyTargets: [Int]
    let contactBodyOfShape: [Int32]
    let patchLeaves: [SteelContactPatchLeaf]

    init(
        builder: SteelCollisionGeometry,
        worlds: Int,
        dt: Float,
        margin: Float,
        linkFriction: [Float]?,
        name: String
    ) {
        let links = builder.links, shapes = builder.shapes
        let perWorld = links.count
        var scene = PhysicsScene(name: name)
        scene.settings.dt = dt
        scene.settings.collisionMargin = margin
        // The built-in narrow phase averages both coefficients.
        scene.settings.frictionCombineMode = .average
        scene.settings.restitutionCombineMode = .average
        var identities: [RigidContactShapeIdentity] = []
        for w in 0..<worlds {
            let base = scene.bodies.count
            for _ in 0..<perWorld {
                // Poses and velocities are published by the solver every
                // substep; only the dynamic flag (mass > 0) matters here.
                scene.addBody(
                    size: F3(repeating: 0.1), density: 0, friction: 0.8, position: .zero, mass: 1,
                    diagonalInertia: F3(repeating: 1),
                    collisionEnabled: false)
            }
            for (index, shape) in shapes.enumerated() {
                let body = base + shape.link
                let friction = linkFriction?[w * perWorld + shape.link] ?? shape.friction
                let position = shape.pose.position, rotation = shape.pose.rotation
                if shape.type == steel_shape_type(STEEL_SHAPE_CONVEX_HULL) {
                    scene.addConvexCollider(
                        body: body, vertices: shape.vertices, friction: friction,
                        restitution: shape.restitution, localPosition: position,
                        localRotation: rotation, collisionGroup: shape.group)
                } else {
                    let (size, kind): (F3, BodyShape)
                    switch shape.type {
                    case steel_shape_type(STEEL_SHAPE_PLANE): (size, kind) = (F3(2 * shape.size.x, 2 * shape.size.y, 0), .box)
                    case steel_shape_type(STEEL_SHAPE_SPHERE): (size, kind) = (F3(repeating: 2 * shape.size.x), .sphere)
                    case steel_shape_type(STEEL_SHAPE_BOX): (size, kind) = (2 * shape.size, .box)
                    case steel_shape_type(STEEL_SHAPE_CYLINDER): (size, kind) = (shape.size, .cylinder)
                    case steel_shape_type(STEEL_SHAPE_CONE): (size, kind) = (shape.size, .cone)
                    case steel_shape_type(STEEL_SHAPE_ELLIPSOID): (size, kind) = (shape.size, .ellipsoid)
                    case steel_shape_type(STEEL_SHAPE_CAPSULE):
                        (size, kind) = (F3(2 * shape.size.y, shape.size.x, 0), .capsule)
                    default: preconditionFailure("shape type \(shape.type) was rejected when the shape was added")
                    }
                    scene.addCollider(
                        body: body, size: size, friction: friction, restitution: shape.restitution,
                        localPosition: position, localRotation: rotation, shape: kind,
                        convexAssetID: nil, collisionGroup: shape.group)
                }
                scene.colliders[scene.colliders.count - 1].isInfinitePlane =
                    shape.type == steel_shape_type(STEEL_SHAPE_PLANE)
                    && shape.size.x == 0 && shape.size.y == 0
                scene.colliders[scene.colliders.count - 1].contactGap = shape.contactGap
                scene.colliders[scene.colliders.count - 1].surfaceMargin = shape.surfaceMargin
                identities.append(RigidContactShapeIdentity(shape: Int32(index), world: Int32(w)))
            }
            for (index, link) in links.enumerated() where link.parent >= 0 {
                scene.addCollisionExclusion(bodyA: base + link.parent, bodyB: base + index)
            }
        }
        var contactBodies = shapes.map { Int32($0.link) }
        if builder.ground.enabled {
            scene.addBody(
                size: F3(repeating: 1), density: 0, friction: builder.ground.friction,
                restitution: builder.ground.restitution, position: .zero)
            scene.colliders[scene.colliders.count - 1].isInfinitePlane = true
            scene.colliders[scene.colliders.count - 1].contactGap = builder.groundContactGap
            scene.colliders[scene.colliders.count - 1].surfaceMargin = builder.groundSurfaceMargin
            identities.append(RigidContactShapeIdentity(shape: Int32(shapes.count), world: -1))
            contactBodies.append(-1)
        }
        let shapeCount = shapes.count
        var excludedShapePairs: [SIMD2<Int32>] = []
        excludedShapePairs.reserveCapacity(worlds * builder.filters.count)
        for w in 0..<worlds {
            let base = w * shapeCount
            for pair in builder.filters {
                excludedShapePairs.append(SIMD2(Int32(base + pair.0), Int32(base + pair.1)))
            }
        }
        self.scene = scene
        self.filter = RigidCollisionFilter(excludedShapePairs: excludedShapePairs)
        self.identities = identities
        self.bodyTargets = Array(0..<(worlds * perWorld))
        self.contactBodyOfShape = contactBodies
        self.patchLeaves = identities.enumerated().compactMap { i, identity in
            guard identity.world <= 0 else { return nil }
            return SteelContactPatchLeaf(scene.colliders[i], in: scene, owner: contactBodies[Int(identity.shape)])
        }
    }

    static func sceneWithLinkFriction(from binding: RigidContactBinding, linkFriction: [Float]?) -> PhysicsScene {
        var scene = binding.scene
        if let linkFriction {
            var steelOfSceneBody: [Int: Int] = [:]
            for (steel, body) in binding.bodyTargets.enumerated() { steelOfSceneBody[body] = steel }
            for c in scene.colliders.indices {
                if let steel = steelOfSceneBody[scene.colliders[c].body] {
                    scene.colliders[c].friction = linkFriction[steel]
                    scene.colliders[c].dynamicFriction = linkFriction[steel]
                }
            }
        }
        return scene
    }
}

/// The producer and the solver-side maps of one sim's collision scene.
struct SteelCollisionPipeline {
    let producer: RigidContactGPUProducer
    /// Producer body of every Steel body, world-major.
    let bodyTargets: [Int]
    /// Collider (shape id) -> Steel body of its world, -1 for the ground.
    let contactBodyOfShape: [Int32]
    let origins: [F3]
    let sources: [Int]
    let patchLeaves: [SteelContactPatchLeaf]

    init(
        producer: RigidContactGPUProducer, bodyTargets: [Int], contactBodyOfShape: [Int32],
        patchLeaves: [SteelContactPatchLeaf], origins: [F3], sources: [Int]
    ) {
        self.origins = origins; self.sources = sources
        self.patchLeaves = patchLeaves
        self.producer = producer
        self.bodyTargets = bodyTargets
        self.contactBodyOfShape = contactBodyOfShape
    }

    /// One scene holds every world: per world one body per link with its
    /// shapes (shape id = model-wide shape index, world = w), a link never
    /// colliding with its parent; the ground is shared by all worlds.
    init(
        builder: SteelCollisionGeometry, worlds: Int, dt: Float, margin: Float, linkFriction: [Float]?,
        device: MTLDevice, contactPairBudget: Int? = nil
    ) throws {
        let built = SteelCollisionSceneData(
            builder: builder, worlds: worlds, dt: dt, margin: margin,
            linkFriction: linkFriction, name: "steel-c")
        let gpuProducer = try mapCollisionProducerError {
            let p = try RigidContactGPUProducer(
                scene: built.scene, device: device, maxPairsPerBody: 32,
                contactPairBudget: contactPairBudget, filter: built.filter)
            try p.configureRigidContactExport(
                shapes: built.identities,
                worldOrigins: Array(repeating: .zero, count: worlds))
            return p
        }
        self.init(
            producer: gpuProducer, bodyTargets: built.bodyTargets,
            contactBodyOfShape: built.contactBodyOfShape, patchLeaves: built.patchLeaves,
            origins: Array(repeating: .zero, count: worlds), sources: [])
    }
}

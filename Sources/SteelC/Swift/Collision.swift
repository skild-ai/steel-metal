// The collision pipeline behind a C model: SteelCollision's Metal producer,
// built from the model's shapes, running inside the resident loop.
import CSteel
import Foundation
import Metal
import SteelCollision
import SteelCore
import SteelMetal

/// The producer and the solver-side maps of one sim's collision scene.
struct SteelCollisionPipeline {
    let producer: RigidContactGPUProducer
    /// Producer body of every Steel body, world-major.
    let bodyTargets: [Int]
    /// Collider (shape id) -> Steel body of its world, -1 for the ground.
    let contactBodyOfShape: [Int32]
    let patchLeaves: [SteelContactPatchLeaf]

    init(producer: RigidContactGPUProducer, bodyTargets: [Int], contactBodyOfShape: [Int32], patchLeaves: [SteelContactPatchLeaf]) {
        self.patchLeaves = patchLeaves
        self.producer = producer
        self.bodyTargets = bodyTargets
        self.contactBodyOfShape = contactBodyOfShape
    }

    /// One scene holds every world: per world one body per link with its
    /// shapes (shape id = model-wide shape index, world = w), a link never
    /// colliding with its parent; the ground is shared by all worlds.
    init(builder: SteelModelBuilder, worlds: Int, dt: Float, margin: Float, linkFriction: [Float]?, device: MTLDevice) throws {
        let links = builder.links, shapes = builder.shapes
        let perWorld = links.count
        var scene = PhysicsScene(name: "steel-c")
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
                    default: (size, kind) = (F3(shape.size.x, shape.size.y, 0), .torus)
                    }
                    scene.addCollider(
                        body: body, size: size, friction: friction, restitution: shape.restitution,
                        localPosition: position, localRotation: rotation, shape: kind,
                        convexAssetID: nil, collisionGroup: shape.group)
                }
                scene.colliders[scene.colliders.count - 1].isInfinitePlane = shape.type == steel_shape_type(STEEL_SHAPE_PLANE)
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
        for terrain in builder.heightfields {
            let body = scene.bodies.count
            scene.bodies.append(SceneBody(size: F3(repeating: 1), density: 0, friction: terrain.friction, position: .zero))
            terrain.field.forEachPrism { center, hull in
                let offset = terrain.pose.act(SIMD3<Double>(center))
                let index = scene.addConvexCollider(
                    body: body, vertices: hull.vertices, friction: terrain.friction, restitution: terrain.restitution,
                    localPosition: F3(offset), localRotation: terrain.pose.transform.rotation)
                scene.colliders[index].contactGap = terrain.gap
                identities.append(RigidContactShapeIdentity(shape: Int32(contactBodies.count), world: -1))
                contactBodies.append(-1)
            }
        }
        let filter = RigidCollisionFilter(
            excludedShapePairs: (0..<worlds).flatMap { w in
                builder.filters.map { SIMD2(Int32(w * shapes.count + $0.0), Int32(w * shapes.count + $0.1)) }
            })
        do {
            producer = try RigidContactGPUProducer(scene: scene, device: device, maxPairsPerBody: 32, filter: filter)
            try producer.configureRigidContactExport(
                shapes: identities,
                worldOrigins: Array(repeating: .zero, count: worlds))
        } catch let error as CollisionSceneError {
            throw SteelCError.invalid("collision shapes: \(error)")
        } catch let error as CollisionConfigurationError {
            throw SteelCError.invalid("collision shapes: \(error)")
        }
        bodyTargets = Array(0..<(worlds * perWorld))
        contactBodyOfShape = contactBodies
        patchLeaves = identities.enumerated().compactMap { i, identity in
            guard identity.world <= 0 else { return nil }
            return SteelContactPatchLeaf(scene.colliders[i], in: scene, owner: contactBodies[Int(identity.shape)])
        }
    }
}

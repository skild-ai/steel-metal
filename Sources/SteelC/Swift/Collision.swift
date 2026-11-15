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

    /// Ground half extent (the producer has no infinite plane): a static box
    /// whose top face is z = 0.
    static let groundHalfExtent: Float = 200

    init(producer: RigidContactGPUProducer, bodyTargets: [Int], contactBodyOfShape: [Int32]) {
        self.producer = producer
        self.bodyTargets = bodyTargets
        self.contactBodyOfShape = contactBodyOfShape
    }

    /// One scene holds every world: per world one body per link with its
    /// shapes (shape id = model-wide shape index, world = w), a link never
    /// colliding with its parent; the ground is shared by all worlds.
    init(builder: SteelModelBuilder, worlds: Int, dt: Float, linkFriction: [Float]?, device: MTLDevice) throws {
        let links = builder.links, shapes = builder.shapes
        let perWorld = links.count
        var scene = PhysicsScene(name: "steel-c")
        scene.settings.dt = dt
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
                    case steel_shape_type(STEEL_SHAPE_SPHERE): (size, kind) = (F3(repeating: 2 * shape.size.x), .sphere)
                    case steel_shape_type(STEEL_SHAPE_BOX): (size, kind) = (2 * shape.size, .box)
                    case steel_shape_type(STEEL_SHAPE_CAPSULE):
                        (size, kind) = (F3(2 * shape.size.y, shape.size.x, 0), .capsule)
                    default: (size, kind) = (F3(shape.size.x, shape.size.y, 0), .torus)
                    }
                    scene.addCollider(
                        body: body, size: size, friction: friction, restitution: shape.restitution,
                        localPosition: position, localRotation: rotation, shape: kind,
                        convexAssetID: nil, collisionGroup: shape.group)
                }
                identities.append(RigidContactShapeIdentity(shape: Int32(index), world: Int32(w)))
            }
            for (index, link) in links.enumerated() where link.parent >= 0 {
                scene.addCollisionExclusion(bodyA: base + link.parent, bodyB: base + index)
            }
        }
        var contactBodies = shapes.map { Int32($0.link) }
        if builder.ground.enabled {
            let h = Self.groundHalfExtent
            scene.addBody(
                size: F3(2 * h, 2 * h, 2), density: 0, friction: builder.ground.friction,
                restitution: builder.ground.restitution, position: F3(0, 0, -1))
            identities.append(RigidContactShapeIdentity(shape: Int32(shapes.count), world: -1))
            contactBodies.append(-1)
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
    }
}

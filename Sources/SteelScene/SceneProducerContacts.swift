// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import SteelCollision
import SteelCore
import SteelMetal

/// The scene's collision shapes as SteelCollision colliders of one world (the template every
/// world replicates), in collider order.
struct ProducerShapePlan {
    struct Collider {
        var sceneShape: Int
        /// Owning description body, nil for static geometry.
        var sceneBody: Int?
        var shape: BodyShape
        var size: F3
        /// In the Steel (principal) body frame for body shapes, in the world for static ones.
        var pose: Transform
        var hull: [F3]
        var faceLoops: ConvexFaceLoops?
        var meshSDF: MeshSDF?
        var friction: Float
        var restitution: Float
        var group: Int32
        var angularFriction: SIMD2<Float> = .zero
    }

    var colliders: [Collider] = []
    var margin: Float = 0.004
    /// Shape-pair exclusions as collider index pairs.
    var excludedPairs: [SIMD2<Int32>] = []

}

extension CompileBuilder {
    /// Features only the built-in narrow phase lacks: under `.automatic` any of them switches the
    /// scene to the producer.
    static let builtInOnlyFeatures: Set<SceneFeature> = [
        .shapeType, .multipleShapes, .shapeOffset, .plane, .collisionFilter,
    ]
    /// Most shaped bodies the built-in all-pairs narrow phase takes under `.automatic`
    /// (dominoes, 480 boxes: 115k pairs and 6.9M rows per world built in, against a few
    /// thousand candidate pairs from the producer's broad phase; Documentation/Performance.md).
    static let builtInMaxShapedBodies = 64

    /// Resolves `options.contacts`: `.automatic` dry-runs the built-in shape plan and picks the
    /// producer when that plan would approximate or reject the scene's geometry.
    mutating func contactSource(frames: [BodyFrame]) throws -> SceneContactSource {
        switch options.contacts {
        case .builtIn, .producer: return options.contacts
        case .automatic:
            if d.shapes.contains(where: { ($0.surfaceMargin != 0 || $0.gap < 0) && $0.collisionGroup != 0 }) { return .producer }
            deferred = []
            defer { deferred = nil }
            let plan = try planShapes(frames: frames)
            try checkBuiltInGround(plan)
            let found = deferred ?? []
            // The built-in narrow phase has no broad phase: it visits every body pair and sizes
            // rows for all of them (O(bodies^2)); larger scenes take the producer's broad phase.
            let shapedBodies = plan.active.filter { d.shapes[$0].body != nil }.count
            if shapedBodies > Self.builtInMaxShapedBodies { return .producer }
            return found.contains { Self.builtInOnlyFeatures.contains($0.feature) } ? .producer : .builtIn
        }
    }

    /// The analytic ground collides with every body and has one material: a shape filtered against
    /// a ground plane, or planes with different materials, need the producer.
    mutating func checkBuiltInGround(_ plan: ShapePlan) throws {
        let filtered = Set(d.excludedShapePairs)
        for ground in plan.grounds {
            let g = d.shapes[ground.sceneShape]
            for i in plan.active where d.shapes[i].body != nil {
                let s = d.shapes[i]
                let ws = shapeWorld(s), wg = shapeWorld(g)
                let meets =
                    SceneDescription.Shape.groupsCollide(s.collisionGroup, g.collisionGroup)
                    && (ws < 0 || wg < 0 || ws == wg)
                    && !filtered.contains(SceneDescription.ShapePair(i, ground.sceneShape))
                if !meets {
                    try report(
                        .collisionFilter, "shapes[\(i)]",
                        "shape does not collide with the ground plane shapes[\(ground.sceneShape)]")
                    return
                }
            }
        }
        if d.worldCount == 1, plan.grounds.count > 1 {
            try report(.plane, "shapes[\(plan.grounds[1].sceneShape)]", "the built-in ground represents one plane")
            return
        }
        if let g = plan.grounds.first,
            let other = plan.grounds.dropFirst().first(where: {
                $0.friction != g.friction || $0.restitution != g.restitution
            })
        {
            try report(.plane, "shapes[\(other.sceneShape)]", "several ground planes with different materials")
        }
    }

    // MARK: - Plan

    /// Every colliding shape of world 0 (and the shared static ones) as a producer collider.
    mutating func planProducerShapes(frames: [BodyFrame]) throws -> ProducerShapePlan {
        var plan = ProducerShapePlan()
        var gaps: Set<Double> = []
        var colliderOfShape: [Int: Int32] = [:]
        var perWorld = [Int](repeating: 0, count: d.worldCount)
        for (i, s) in d.shapes.enumerated() {
            if s.collisionGroup == 0 { continue }  // collides with nothing
            let w = shapeWorld(s)
            if w >= 0 { perWorld[w] += 1 }
            // Template: world 0's shapes and the shared statics.
            guard w <= 0 else { continue }
            var restitution = Float(s.material.restitution)
            if !(0...1).contains(restitution) {
                try report(
                    .contactMaterial, "shapes[\(i)] (\(s.name)).material.restitution",
                    "restitution \(restitution) outside [0, 1] (lenient: clamped)")
                restitution = min(max(restitution, 0), 1)
            }
            guard var collider = try producerCollider(i, frames: frames) else { continue }
            collider.angularFriction = try angularFriction(i)
            collider.friction = Float(s.material.friction)
            collider.restitution = restitution
            collider.group = Int32(clamping: s.collisionGroup)
            gaps.insert(s.gap)
            colliderOfShape[i] = Int32(plan.colliders.count)
            plan.colliders.append(collider)
        }
        if let other = perWorld.indices.dropFirst().first(where: { perWorld[$0] != perWorld[0] }) {
            throw fail(
                .worlds, "shapes",
                "world \(other) has \(perWorld[other]) colliding shapes, world 0 has \(perWorld[0]); worlds replicate one template"
            )
        }
        if let g = gaps.max() { plan.margin = Float(2 * max(0, g)) }
        plan.excludedPairs = d.excludedShapePairs.compactMap { pair in
            guard let a = colliderOfShape[pair.a], let b = colliderOfShape[pair.b] else { return nil }
            return SIMD2(a, b)
        }
        return plan
    }

    /// The collider of shape `i` (material filled in by the caller), or nil when it is left out.
    mutating func producerCollider(_ i: Int, frames: [BodyFrame]) throws -> ProducerShapePlan.Collider? {
        let s = d.shapes[i]
        let loc = "shapes[\(i)] (\(s.name))"
        func collider(
            _ shape: BodyShape, _ size: F3, _ local: Transform = .identity, hull: [F3] = []
        ) -> ProducerShapePlan.Collider {
            let pose = (s.body.map { frames[$0].toPrincipal(s.pose) } ?? s.pose.transform) * local
            return ProducerShapePlan.Collider(
                sceneShape: i, sceneBody: s.body, shape: shape, size: size, pose: pose,
                hull: hull, friction: 0, restitution: 0, group: 0)
        }
        func hullCollider(_ points: [F3]) throws -> ProducerShapePlan.Collider {
            let vertices = try hullVertices(points, location: loc)
            var lo = F3(repeating: .infinity), hi = F3(repeating: -.infinity)
            for v in vertices {
                lo = simd_min(lo, v)
                hi = simd_max(hi, v)
            }
            return collider(.box, simd_max(hi - lo, F3(repeating: 1e-6)), hull: vertices)
        }
        switch s.geometry {
        case .rectangularPlane(let h):
            return collider(.box, F3(Float(2 * h.x), Float(2 * h.y), 0))
        case .plane:
            return collider(.box, .zero)
        case .sphere(let r):
            return collider(.sphere, F3(repeating: Float(2 * r)))
        case let .capsule(r, h):
            return collider(.capsule, F3(Float(2 * h), Float(r), Float(r)))
        case .box(let h):
            return collider(.box, SIMD3<Float>(2 * h))
        case let .cylinder(r, h, b): return collider(.cylinder, F3(Float(r), Float(h), Float(b)))
        case let .cone(r, h): return collider(.cone, F3(Float(r), Float(h), 0))
        case let .ellipsoid(r): return collider(.ellipsoid, F3(r))
        case .meshSDF(let field):
            var result = collider(.box, field.size)
            result.meshSDF = field
            return result
        case .convexHull(let hull):
            var result = try hullCollider(hull.vertices)
            // Small inline hulls retain their existing canonical feature ordering. Larger
            // Newton exports already carry indexed faces; rebuilding these from their vertex
            // clouds would discard the source polygons and require quadratic preprocessing.
            if result.hull.count > ConvexAssetLimits.maximumVerticesPerHull {
                let supplied = result.hull.count == hull.vertices.count && !hull.facePlanes.isEmpty
                let polyhedron = supplied ? hull : try ConvexHull(points: result.hull)
                result.hull = polyhedron.vertices
                result.faceLoops = ConvexFaceLoops(planes: polyhedron.facePlanes,
                    starts: polyhedron.faceStart, indices: polyhedron.faceVertices)
            }
            return result
        }
    }

    /// Hull vertices within `options.maxHullVertices`: reduced from inside (reported as `hullSize`)
    /// when there are more.
    mutating func hullVertices(_ points: [F3], location: String) throws -> [F3] {
        let limit = options.maxHullVertices
        guard points.count > limit else { return points }
        let hull = try ConvexHullBuilder.hull(of: points)
        guard hull.vertices.count > limit else { return hull.vertices }
        let (reduced, deviation) = try ConvexHullBuilder.reduced(hull, maxVertices: limit)
        try report(
            .hullSize, "\(location).geometry",
            "\(hull.vertices.count) hull vertices; the producers take at most \(limit) (lenient: reduced to \(reduced.vertices.count) support points, original vertices up to \(String(format: "%.2g", deviation)) m outside)"
        )
        return reduced.vertices
    }

    // MARK: - Binding

    /// The template collision scene (one body per Steel body of world 0, one static body holding the
    /// static colliders) bound to the model; writes `model.contactBodyOfShape`.
    func contactBinding(
        _ plan: ProducerShapePlan, localBodies: [Int], options: SteelOptions,
        model: inout SteelModel
    ) throws -> RigidContactBinding {
        var template = PhysicsScene(name: d.name)
        template.settings.collisionMargin = plan.margin
        // The producer combines the two shapes' coefficients as the solver options say.
        switch options.frictionCombine {
        case .average: template.settings.frictionCombineMode = .average
        case .min: template.settings.frictionCombineMode = .minimum
        case .multiply: template.settings.frictionCombineMode = .multiply
        case .max: template.settings.frictionCombineMode = .maximum
        }
        switch options.restitutionCombine {
        case .average: template.settings.restitutionCombineMode = .average
        case .min: template.settings.restitutionCombineMode = .minimum
        case .multiply: template.settings.restitutionCombineMode = .multiply
        case .max: template.settings.restitutionCombineMode = .maximum
        }
        let localOfScene = Dictionary(uniqueKeysWithValues: localBodies.enumerated().map { ($0.element, $0.offset) })
        for _ in localBodies {
            template.bodies.append(
                SceneBody(
                    size: F3(repeating: 0.1), density: 0, friction: 0, position: .zero,
                    mass: 1, diagonalInertia: F3(repeating: 1)))
        }
        let staticBody = localBodies.count
        if plan.colliders.contains(where: { $0.sceneBody == nil }) {
            template.bodies.append(SceneBody(size: F3(repeating: 0.1), density: 0, friction: 0, position: .zero))
        }
        var groups: [Int32] = []
        var bodyOfShape: [Int32] = []
        for c in plan.colliders {
            let owner: Int
            if let body = c.sceneBody {
                guard let local = localOfScene[body] else {
                    throw fail(.malformed, "shapes[\(c.sceneShape)].body", "body \(body) is not in world 0's trees")
                }
                owner = local
                bodyOfShape.append(Int32(local))
            } else {
                owner = staticBody
                bodyOfShape.append(-1)
            }
            let collider: SceneCollider
            if let field = c.meshSDF {
                collider = SceneCollider(body: owner, meshSDF: field, friction: c.friction, restitution: c.restitution,
                    localPosition: c.pose.position, localRotation: c.pose.rotation)
            } else {
                collider = SceneCollider(
                    body: owner, size: c.size, friction: c.friction, restitution: c.restitution,
                    localPosition: c.pose.position, localRotation: c.pose.rotation, shape: c.shape,
                    convexHullVertices: c.hull, convexAssetID: nil)
            }
            template.colliders.append(collider)
            template.colliders[template.colliders.count - 1].convexFaceLoops = c.faceLoops
            template.colliders[template.colliders.count - 1].isInfinitePlane = d.shapes[c.sceneShape].geometry == .plane
            template.colliders[template.colliders.count - 1].contactGap = Float(d.shapes[c.sceneShape].gap)
            template.colliders[template.colliders.count - 1].surfaceMargin = Float(d.shapes[c.sceneShape].surfaceMargin)
            groups.append(c.group)
        }
        model.contactBodyOfShape = bodyOfShape
        model.setContactPatchLeaves(from: template)
        for (i, c) in plan.colliders.enumerated() where d.shapes[c.sceneShape].material.contactDimension != nil {
            model.externalAngularMaterial[i] = d.shapes[c.sceneShape].material.angular
        }
        model.contactShapeGaps = plan.colliders.map { Float(d.shapes[$0.sceneShape].gap) }
        let sources = plan.colliders.map { d.shapes[$0.sceneShape].sourceShape ?? $0.sceneShape }
        if !sources.elementsEqual(sources.indices) { model.contactShapeSources = sources }
        if plan.colliders.contains(where: { $0.angularFriction != .zero }) {
            model.contactShapeAngularFriction = plan.colliders.map(\.angularFriction)
        }
        if plan.colliders.contains(where: { d.shapes[$0.sceneShape].adhesion > 0 }) {
            model.contactShapeAdhesion = plan.colliders.map { collider in
                let shape = d.shapes[collider.sceneShape]
                return SIMD2(Float(shape.adhesion), Float(shape.gap))
            }
        }
        if plan.colliders.contains(where: { d.shapes[$0.sceneShape].minTorsionalPatchRadius != 0 }) {
            model.contactShapeTorsionRadius = plan.colliders.map { Float(d.shapes[$0.sceneShape].minTorsionalPatchRadius) }
        }
        model.setContactReductionMaterials(plan.colliders.map { collider in
            let shape = d.shapes[collider.sceneShape], m = shape.material
            return SteelContactReductionMaterial(friction: Float(m.friction), restitution: Float(m.restitution),
                angular: m.angular, adhesion: Float(shape.adhesion), torsionRadius: Float(shape.minTorsionalPatchRadius), generationGap: shape.gap)
        })
        let filter = RigidCollisionFilter(groupRule: .newton(groups: groups), excludedShapePairs: plan.excludedPairs)
        return try RigidContactBinding(
            template: template, bodyOfSolverBody: Array(localBodies.indices),
            worlds: d.worldCount, filter: filter)
    }

    /// Rows for producer contacts, as `SteelSceneCompiler` recommends for its scenes (60 per body,
    /// closures on top); contact pairs as many as rows. A session grows it on overflow.
    static func producerCapacity(model: SteelModel, closuresPerWorld: Int) -> SteelCapacity {
        let rows = max(64, model.bodyCount / max(model.worldCount, 1) * 60 + 6 * closuresPerWorld)
        return SteelCapacity(maxRowsPerWorld: rows, maxContactPairsPerWorld: rows)
    }
}

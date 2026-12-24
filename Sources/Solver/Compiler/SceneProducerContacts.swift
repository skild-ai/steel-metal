// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Collision
import Scene

/// The scene's collision shapes as SteelCollision colliders, either for one template world
/// (replicated across identical worlds) or across all worlds when per-world collider geometry,
/// materials, poses, hulls, MeshSDFs, or shape counts vary.
struct ProducerShapePlan {
    struct Collider {
        var sceneShape: Int
        /// Owning description body, nil for static geometry.
        var sceneBody: Int?
        /// World of this collider: -1 for shared statics, 0..<worldCount for world-local shapes.
        var world: Int = 0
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
    /// True when `colliders` spans all worlds directly (shared statics first, then per-world colliders)
    /// rather than a single replicated template world.
    var isGlobalPerWorld: Bool = false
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

    /// True when a multi-world scene's colliding shapes vary across worlds (in count, geometry,
    /// pose, material, gap, adhesion, torsion, groups, or exclusions) and must be bound globally
    /// per world rather than cloning world 0's template.
    private func needsPerWorldProducerColliders(frames: [BodyFrame], worlds: [World]) -> Bool {
        guard d.worldCount > 1 else { return false }
        if options.allowHeterogeneousWorlds { return true }
        let localBodyOfScene: [Int: (world: Int, local: Int)] = {
            var map: [Int: (Int, Int)] = [:]
            for (w, world) in worlds.enumerated() {
                for (l, sb) in world.sceneBody.enumerated() { map[sb] = (w, l) }
            }
            return map
        }()
        var shapesByWorld = [[Int]](repeating: [], count: d.worldCount)
        for (i, s) in d.shapes.enumerated() where s.collisionGroup != 0 {
            let w = shapeWorld(s)
            if w >= 0 { shapesByWorld[w].append(i) }
        }
        let ref = shapesByWorld[0]
        for w in 1..<d.worldCount {
            let cur = shapesByWorld[w]
            if cur.count != ref.count { return true }
            for (a, b) in zip(ref, cur) {
                let sa = d.shapes[a], sb = d.shapes[b]
                let ba = sa.body.flatMap { localBodyOfScene[$0]?.local } ?? -1
                let bb = sb.body.flatMap { localBodyOfScene[$0]?.local } ?? -1
                if ba != bb { return true }
                if sa.geometry != sb.geometry { return true }
                if sa.material != sb.material { return true }
                if sa.gap != sb.gap || sa.surfaceMargin != sb.surfaceMargin
                    || sa.adhesion != sb.adhesion || sa.minTorsionalPatchRadius != sb.minTorsionalPatchRadius
                    || sa.collisionGroup != sb.collisionGroup
                {
                    return true
                }
                let poseA = sa.body.map { frames[$0].toPrincipal(sa.pose) } ?? sa.pose.transform
                let poseB = sb.body.map { frames[$0].toPrincipal(sb.pose) } ?? sb.pose.transform
                if poseA != poseB { return true }
            }
        }
        // Check whether excludedShapePairs differ across worlds.
        if !d.excludedShapePairs.isEmpty {
            var localSlotOfShape: [Int: (world: Int, slot: Int)] = [:]
            var sharedSlot = 0
            for (i, s) in d.shapes.enumerated() where s.collisionGroup != 0 && shapeWorld(s) < 0 {
                localSlotOfShape[i] = (-1, sharedSlot)
                sharedSlot += 1
            }
            for w in 0..<d.worldCount {
                for (slot, si) in shapesByWorld[w].enumerated() {
                    localSlotOfShape[si] = (w, sharedSlot + slot)
                }
            }
            var exclusionsByWorld = [Set<UInt64>](repeating: [], count: d.worldCount)
            for pair in d.excludedShapePairs {
                guard let ia = localSlotOfShape[pair.a], let ib = localSlotOfShape[pair.b] else { continue }
                if ia.world < 0 && ib.world < 0 { continue }
                if ia.world >= 0 && ib.world >= 0 && ia.world != ib.world { continue }
                let w = ia.world >= 0 ? ia.world : ib.world
                let lo = UInt64(min(ia.slot, ib.slot)), hi = UInt64(max(ia.slot, ib.slot))
                exclusionsByWorld[w].insert((lo << 32) | hi)
            }
            if exclusionsByWorld.dropFirst().contains(where: { $0 != exclusionsByWorld[0] }) {
                return true
            }
        }
        return false
    }

    /// Every colliding shape of world 0 (and the shared static ones) as a producer collider,
    /// OR all worlds' colliders directly when L1 parameters / hulls / MeshSDFs / counts vary across worlds.
    mutating func planProducerShapes(frames: [BodyFrame], worlds: [World]) throws -> ProducerShapePlan {
        let perWorldAll = needsPerWorldProducerColliders(frames: frames, worlds: worlds)
        if !perWorldAll {
            return try planTemplateProducerShapes(frames: frames)
        }
        var plan = ProducerShapePlan()
        plan.isGlobalPerWorld = true
        var gaps: Set<Double> = []
        var colliderOfShape: [Int: Int32] = [:]
        var perWorldCounts = [Int](repeating: 0, count: d.worldCount)

        func buildCollider(_ i: Int, world: Int) throws -> ProducerShapePlan.Collider? {
            let s = d.shapes[i]
            var restitution = Float(s.material.restitution)
            if !(0...1).contains(restitution) {
                try report(
                    .contactMaterial, "shapes[\(i)] (\(s.name)).material.restitution",
                    "restitution \(restitution) outside [0, 1] (lenient: clamped)")
                restitution = min(max(restitution, 0), 1)
            }
            guard var collider = try producerCollider(i, frames: frames) else { return nil }
            collider.world = world
            collider.angularFriction = try angularFriction(i)
            collider.friction = Float(s.material.friction)
            collider.restitution = restitution
            collider.group = Int32(clamping: s.collisionGroup)
            gaps.insert(s.gap)
            return collider
        }

        // Shared static colliders first (`world == -1`) so their shape IDs form a clean disjoint prefix.
        for (i, s) in d.shapes.enumerated() where s.collisionGroup != 0 && shapeWorld(s) < 0 {
            guard let collider = try buildCollider(i, world: -1) else { continue }
            colliderOfShape[i] = Int32(plan.colliders.count)
            plan.colliders.append(collider)
        }
        // Per-world colliders in world order.
        var shapeIndicesByWorld = [[Int]](repeating: [], count: d.worldCount)
        for (i, s) in d.shapes.enumerated() where s.collisionGroup != 0 {
            let w = shapeWorld(s)
            if w >= 0 {
                perWorldCounts[w] += 1
                shapeIndicesByWorld[w].append(i)
            }
        }
        if !options.allowPerWorldColliders && !options.allowHeterogeneousWorlds,
           let other = perWorldCounts.indices.dropFirst().first(where: { perWorldCounts[$0] != perWorldCounts[0] })
        {
            throw fail(
                .worlds, "shapes",
                "world \(other) has \(perWorldCounts[other]) colliding shapes, world 0 has \(perWorldCounts[0]); worlds replicate one template"
            )
        }
        for w in 0..<d.worldCount {
            for i in shapeIndicesByWorld[w] {
                guard let collider = try buildCollider(i, world: w) else { continue }
                colliderOfShape[i] = Int32(plan.colliders.count)
                plan.colliders.append(collider)
            }
        }
        if let g = gaps.max() { plan.margin = Float(2 * max(0, g)) }
        plan.excludedPairs = d.excludedShapePairs.compactMap { pair in
            guard let a = colliderOfShape[pair.a], let b = colliderOfShape[pair.b], a != b else { return nil }
            return SIMD2(a, b)
        }
        return plan
    }

    /// Template fast path: every colliding shape of world 0 (and the shared static ones).
    private mutating func planTemplateProducerShapes(frames: [BodyFrame]) throws -> ProducerShapePlan {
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
            collider.world = w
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
            let polyhedron = try producerHull(hull, location: loc)
            var lo = F3(repeating: .infinity), hi = F3(repeating: -.infinity)
            for vertex in polyhedron.vertices {
                lo = simd_min(lo, vertex)
                hi = simd_max(hi, vertex)
            }
            var result = collider(.box, simd_max(hi - lo, F3(repeating: 1e-6)), hull: polyhedron.vertices)
            result.faceLoops = ConvexFaceLoops(planes: polyhedron.facePlanes,
                starts: polyhedron.faceStart, indices: polyhedron.faceVertices)
            return result
        }
    }

    /// Keep the authored boundary unless the caller explicitly requests a smaller support map.
    mutating func producerHull(_ source: ConvexHull, location: String) throws -> ConvexHull {
        let limit = options.maxHullVertices
        guard source.vertices.count > limit else { return try source.collisionBoundary() }
        let hull = try ConvexHullBuilder.hull(of: source.vertices)
        guard hull.vertices.count > limit else { return hull }
        let (reduced, deviation) = try ConvexHullBuilder.reduced(hull, maxVertices: limit)
        try report(
            .hullSize, "\(location).geometry",
            "\(hull.vertices.count) hull vertices; the producers take at most \(limit) (lenient: reduced to \(reduced.vertices.count) support points, original vertices up to \(String(format: "%.2g", deviation)) m outside)"
        )
        return reduced
    }

    // MARK: - Binding

    /// Build a collision binding for either a replicated template world or a global per-world
    /// multi-asset / heterogeneous collision scene; writes `model.contactBodyOfShape`.
    func contactBinding(
        _ plan: ProducerShapePlan, localBodies: [Int], steelBodyOfSceneBody: [Int], options: SteelOptions,
        model: inout SteelModel
    ) throws -> RigidContactBinding {
        if plan.isGlobalPerWorld {
            return try globalPerWorldContactBinding(
                plan, steelBodyOfSceneBody: steelBodyOfSceneBody, options: options, model: &model)
        }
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

    /// Multi-world collision binding storing each world's exact colliders (sizes, local poses,
    /// materials, hulls, MeshSDFs, and variable compound leaf counts) while sharing `world == -1`
    /// static colliders once.
    private func globalPerWorldContactBinding(
        _ plan: ProducerShapePlan, steelBodyOfSceneBody: [Int], options: SteelOptions,
        model: inout SteelModel
    ) throws -> RigidContactBinding {
        var scene = PhysicsScene(name: d.name)
        scene.settings.collisionMargin = plan.margin
        switch options.frictionCombine {
        case .average: scene.settings.frictionCombineMode = .average
        case .min: scene.settings.frictionCombineMode = .minimum
        case .multiply: scene.settings.frictionCombineMode = .multiply
        case .max: scene.settings.frictionCombineMode = .maximum
        }
        switch options.restitutionCombine {
        case .average: scene.settings.restitutionCombineMode = .average
        case .min: scene.settings.restitutionCombineMode = .minimum
        case .multiply: scene.settings.restitutionCombineMode = .multiply
        case .max: scene.settings.restitutionCombineMode = .maximum
        }
        for _ in 0..<model.bodyCount {
            scene.bodies.append(
                SceneBody(
                    size: F3(repeating: 0.1), density: 0, friction: 0, position: .zero,
                    mass: 1, diagonalInertia: F3(repeating: 1)))
        }
        // Static bodies: one shared (`world == -1`) and one per world that has world-local statics,
        // because `ContactExportLayout` requires every collider on a given body to share one `world`.
        let sharedStaticBody: Int? = plan.colliders.contains(where: { $0.sceneBody == nil && $0.world < 0 })
            ? scene.bodies.count : nil
        if sharedStaticBody != nil {
            scene.bodies.append(SceneBody(size: F3(repeating: 0.1), density: 0, friction: 0, position: .zero))
        }
        var localStaticBodyByWorld: [Int: Int] = [:]
        for c in plan.colliders where c.sceneBody == nil && c.world >= 0 {
            if localStaticBodyByWorld[c.world] == nil {
                localStaticBodyByWorld[c.world] = scene.bodies.count
                scene.bodies.append(SceneBody(size: F3(repeating: 0.1), density: 0, friction: 0, position: .zero))
            }
        }

        var groups: [Int32] = []
        var bodyOfShape: [Int32] = []
        var identities: [RigidContactShapeIdentity] = []
        groups.reserveCapacity(plan.colliders.count)
        bodyOfShape.reserveCapacity(plan.colliders.count)
        identities.reserveCapacity(plan.colliders.count)

        for (idx, c) in plan.colliders.enumerated() {
            let owner: Int
            if let sceneBody = c.sceneBody {
                let globalSteelBody = steelBodyOfSceneBody[sceneBody]
                guard globalSteelBody >= 0 else {
                    throw fail(.malformed, "shapes[\(c.sceneShape)].body", "body \(sceneBody) is not in compiled trees")
                }
                owner = globalSteelBody
                bodyOfShape.append(Int32(globalSteelBody))
            } else if c.world < 0 {
                owner = sharedStaticBody!
                bodyOfShape.append(-1)
            } else {
                owner = localStaticBodyByWorld[c.world]!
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
            scene.colliders.append(collider)
            scene.colliders[scene.colliders.count - 1].convexFaceLoops = c.faceLoops
            scene.colliders[scene.colliders.count - 1].isInfinitePlane = d.shapes[c.sceneShape].geometry == .plane
            scene.colliders[scene.colliders.count - 1].contactGap = Float(d.shapes[c.sceneShape].gap)
            scene.colliders[scene.colliders.count - 1].surfaceMargin = Float(d.shapes[c.sceneShape].surfaceMargin)
            groups.append(c.group)
            identities.append(RigidContactShapeIdentity(shape: Int32(idx), world: Int32(c.world)))
        }

        model.contactBodyOfShape = bodyOfShape
        model.contactBodyOfShapeIsGlobal = true
        model.setContactPatchLeaves(from: scene)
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
            heterogeneousScene: scene,
            bodyTargets: Array(0..<model.bodyCount),
            identities: identities,
            worldOrigins: Array(repeating: .zero, count: d.worldCount),
            filter: filter,
            worldCount: d.worldCount)
    }

    /// Rows and contact pairs for producer contacts, delegating to `SteelCapacity.recommended(for:)`
    /// plus loop-closure rows so large scenes stay within the sparse auto-size bounds instead of
    /// allocating an unbounded 60-rows-per-body capacity. A session grows on overflow if needed.
    /// Scenes with MeshSDF colliders raise the virtual row floor to 1024 since a single MeshSDF pair
    /// can emit up to 240 contacts (~720 rows).
    static func producerCapacity(
        model: SteelModel, closuresPerWorld: Int, hasMeshSDF: Bool = false
    ) -> SteelCapacity {
        let base = SteelCapacity.recommended(for: model)
        let rowFloor = hasMeshSDF ? 1024 : 0
        return SteelCapacity(
            maxRowsPerWorld: max(base.maxRowsPerWorld + 6 * closuresPerWorld, rowFloor),
            maxContactPairsPerWorld: base.maxContactPairsPerWorld,
            constraintFamilies: base.constraintFamilies)
    }
}

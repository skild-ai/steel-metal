import simd
import SteelCore
import SteelMetal

/// The scene's shapes on Steel's built-in narrow phase: one analytic shape per body at the body
/// origin, static shapes at their poses, the z = 0 ground.
struct ShapePlan {
    struct BodyShape {
        var shape: SteelShape
        var friction: Float
        var restitution: Float
        var sceneShape: Int
    }
    struct Static {
        var world: Int
        var shape: SteelShape
        var pose: Transform
        var friction: Float
        var restitution: Float
        var sceneShape: Int
    }
    struct Ground {
        var world: Int
        var friction: Float
        var restitution: Float
        var sceneShape: Int
    }

    /// Dynamic body shape per description body.
    var bodyShape: [Int: BodyShape] = [:]
    /// Free-rigid (torsional, rolling) friction per description body, m.
    var angularFriction: [Int: SIMD2<Float>] = [:]
    var groundAngularFriction: SIMD2<Float> = .zero
    /// Per static shape, by description shape.
    var staticAngularFriction: [Int: SIMD2<Float>] = [:]
    var statics: [Static] = []
    var grounds: [Ground] = []
    var margin: Float = 0.004
    /// Shapes that take part in collision.
    var active: Set<Int> = []
}

extension CompileBuilder {
    /// The shape's free-rigid torsional and rolling friction [m] (Documentation/Friction.md),
    /// checked finite and non-negative (lenient: clamped).
    mutating func angularFriction(_ i: Int) throws -> SIMD2<Float> {
        let m = d.shapes[i].material
        let ok =
            m.torsionalFriction.isFinite && m.torsionalFriction >= 0 && m.rollingFriction.isFinite
            && m.rollingFriction >= 0
        if !ok {
            try report(
                .contactMaterial, "shapes[\(i)] (\(d.shapes[i].name)).material",
                "torsional/rolling friction must be finite and non-negative (lenient: 0)")
            return .zero
        }
        guard [3, 4, 6].contains(m.angular.resolvedDimension) else {
            throw fail(.contactMaterial, "shapes[\(i)].material.contactDimension", "expected 3, 4, or 6")
        }
        return m.angular.effective
    }

    mutating func planShapes(frames: [BodyFrame]) throws -> ShapePlan {
        var plan = ShapePlan()
        var gaps: Set<Double> = []
        for (i, s) in d.shapes.enumerated() {
            let loc = "shapes[\(i)] (\(s.name))"
            if s.collisionGroup == 0 { continue }  // collides with nothing
            if s.surfaceMargin != 0 || s.gap < 0 {
                try report(.shapeOffset, loc, "physical surface margins and negative generation gaps require the external producer")
            }
            let angular = try angularFriction(i)
            let friction = Float(s.material.friction)
            let restitution = Float(s.material.restitution)
            let w = shapeWorld(s)
            var shape: SteelShape
            switch s.geometry {
            case .plane:
                guard s.body == nil else {
                    try report(.plane, loc, "a plane on a dynamic body")
                    continue
                }
                let level = simd_length(s.pose.position) <= 1e-9 && abs(abs(s.pose.rotation.real) - 1) <= 1e-12
                plan.staticAngularFriction[i] = angular
                if level {
                    plan.grounds.append(.init(world: w, friction: friction, restitution: restitution, sceneShape: i))
                } else {
                    try report(
                        .plane, loc,
                        "a transformed plane requires the analytic producer (lenient forced built-in mode uses a 200 m wide box)")
                    let below = Transform(position: F3(0, 0, -1), rotation: Quat(real: 1, imag: .zero))
                    plan.statics.append(
                        .init(world: w, shape: .box(F3(100, 100, 1)), pose: s.pose.transform * below,
                              friction: friction, restitution: restitution, sceneShape: i))
                }
                gaps.insert(s.gap)
                plan.active.insert(i)
                continue
            case .sphere(let r): shape = .sphere(radius: Float(r))
            case let .capsule(r, h): shape = .capsule(radius: Float(r), halfLength: Float(h))
            case .box(let h): shape = .box(SIMD3<Float>(h))
            case .rectangularPlane, .heightfield, .cylinder, .cone, .ellipsoid, .convexHull:
                try report(
                    .shapeType, "\(loc).geometry",
                    "\(s.geometry.name) collision needs the contact producer; the built-in narrow phase has sphere, box and capsule only"
                )
                continue
            }
            gaps.insert(s.gap)
            guard let body = s.body else {
                plan.staticAngularFriction[i] = angular
                plan.statics.append(
                    .init(
                        world: w, shape: shape, pose: s.pose.transform, friction: friction,
                        restitution: restitution, sceneShape: i))
                plan.active.insert(i)
                continue
            }
            // A body's shape sits on the body origin, axis-aligned with the Steel body frame.
            let local = frames[body].toPrincipal(s.pose)
            guard simd_length(local.position) <= 1e-6, let aligned = align(shape, local.rotation) else {
                try report(
                    .shapeOffset, "\(loc).pose",
                    "shape is offset or rotated relative to body \(body)'s (principal) frame; the built-in narrow phase centres one shape on the body origin"
                )
                continue
            }
            if let existing = plan.bodyShape[body] {
                try report(
                    .multipleShapes, loc,
                    "body \(body) already has shape \(existing.sceneShape); the built-in narrow phase holds one shape per body (lenient: extra shapes dropped)"
                )
                continue
            }
            plan.bodyShape[body] = .init(shape: aligned, friction: friction, restitution: restitution, sceneShape: i)
            plan.angularFriction[body] = angular
            plan.active.insert(i)
        }
        // A pair's gap is the sum of the two shapes' gaps.
        if let g = gaps.max() { plan.margin = Float(2 * g) }
        return plan
    }

    /// Expresses a shape whose frame is rotated by `r` relative to the body frame as an axis-aligned
    /// shape of the body frame, when the rotation is a symmetry-preserving axis permutation.
    func align(_ shape: SteelShape, _ r: Quat) -> SteelShape? {
        let m = simd_float3x3(r)
        let tol: Float = 1e-5
        switch shape {
        case .none, .sphere: return shape
        case .capsule:
            return abs(abs(m.columns.2.z) - 1) <= tol ? shape : nil
        case .box(let half):
            var out = F3.zero
            for c in 0..<3 {
                let col = m[c]
                guard let axis = (0..<3).first(where: { abs(abs(col[$0]) - 1) <= tol }) else { return nil }
                out[axis] = half[c]
            }
            return out.min() > 0 ? .box(out) : nil
        }
    }

    /// Group, world and shape-pair rules evaluated per pair -> body-pair / body-static exclusions.
    mutating func collisionFilters(_ world: inout World, world w: Int, plan: ShapePlan) throws {
        let filtered = Set(d.excludedShapePairs)
        let localOf = Dictionary(uniqueKeysWithValues: world.sceneBody.enumerated().map { ($0.element, $0.offset) })
        let shapes = plan.active.filter { i in
            let sw = shapeWorld(d.shapes[i])
            return d.worldCount == 1 || sw < 0 || sw == w
        }.sorted()
        let staticIndex = staticIndices(plan)
        func collides(_ i: Int, _ j: Int) -> Bool {
            let a = d.shapes[i], b = d.shapes[j]
            let wa = shapeWorld(a), wb = shapeWorld(b)
            return SceneDescription.Shape.groupsCollide(a.collisionGroup, b.collisionGroup)
                && (wa < 0 || wb < 0 || wa == wb)
                && !filtered.contains(SceneDescription.ShapePair(i, j))
        }
        let isGround = Set(plan.grounds.map(\.sceneShape))
        for (x, i) in shapes.enumerated() {
            for j in shapes[(x + 1)...] {
                let a = d.shapes[i], b = d.shapes[j]
                if a.body == nil && b.body == nil { continue }
                if a.body == b.body { continue }
                if collides(i, j) { continue }
                let (dyn, other) = a.body != nil ? (i, j) : (j, i)
                guard let dynBody = d.shapes[dyn].body, let la = localOf[dynBody] else { continue }
                if let otherBody = d.shapes[other].body {
                    guard let lb = localOf[otherBody] else { continue }
                    world.exclusions.insert(UInt64(UInt32(min(la, lb))) << 32 | UInt64(UInt32(max(la, lb))))
                } else if isGround.contains(other) {
                    try report(
                        .collisionFilter, "shapes[\(dyn)]",
                        "shape does not collide with the ground plane shapes[\(other)]; the built-in ground collides with every body"
                    )
                } else if let k = staticIndex[other] {
                    world.staticExclusions.insert(UInt64(UInt32(la)) << 32 | UInt64(UInt32(k)))
                }
            }
        }
    }

    /// Static shape -> index in the compiled (deduplicated) static list (world copies map to the
    /// shared one).
    func staticIndices(_ plan: ShapePlan) -> [Int: Int] {
        var out: [Int: Int] = [:]
        var shared: [ShapePlan.Static] = []
        for s in plan.statics where d.worldCount == 1 || s.world <= 0 {
            out[s.sceneShape] = shared.count
            shared.append(s)
        }
        for s in plan.statics where d.worldCount > 1 && s.world > 0 {
            out[s.sceneShape] = shared.firstIndex {
                $0.shape == s.shape && $0.pose == s.pose
                    && $0.friction == s.friction && $0.restitution == s.restitution
            }
        }
        return out
    }

    mutating func applyStatics(_ plan: ShapePlan, model: inout SteelModel) throws {
        let worldCount = d.worldCount
        if let g = plan.grounds.first {
            for other in plan.grounds.dropFirst()
            where other.friction != g.friction || other.restitution != g.restitution {
                try report(
                    .plane, "shapes[\(other.sceneShape)]",
                    "several ground planes with different materials; the built-in ground is one")
            }
            if worldCount > 1 {
                let worlds = Set(plan.grounds.map(\.world))
                if !worlds.contains(-1) && worlds != Set(0..<worldCount) {
                    throw fail(.worlds, "shapes[\(g.sceneShape)]", "a ground plane present in some worlds only")
                }
            } else if plan.grounds.count > 1 {
                try report(
                    .plane, "shapes[\(plan.grounds[1].sceneShape)]", "several ground planes; the built-in ground is one"
                )
            }
            model.groundEnabled = true
            model.groundContactShape = Int32(g.sceneShape)
            model.groundFriction = g.friction
            model.groundRestitution = g.restitution
            model.groundContactGap = Float(d.shapes[g.sceneShape].gap)
            model.groundAdhesion = Float(d.shapes[g.sceneShape].adhesion)
            model.groundTorsionRadius = Float(d.shapes[g.sceneShape].minTorsionalPatchRadius)
            model.groundAngularFriction = plan.staticAngularFriction[g.sceneShape] ?? .zero
            if d.shapes[g.sceneShape].material.contactDimension != nil {
                model.builtinAngularMaterial[-1] = d.shapes[g.sceneShape].material.angular
            }
        } else {
            model.groundEnabled = false
        }
        let index = staticIndices(plan)
        for s in plan.statics where worldCount > 1 && s.world > 0 && index[s.sceneShape] == nil {
            throw fail(
                .worlds, "shapes[\(s.sceneShape)]",
                "world \(s.world) has static geometry that world 0 does not have; static shapes are shared by every world"
            )
        }
        if worldCount > 1 {
            let base = Set(plan.statics.filter { $0.world == 0 }.compactMap { index[$0.sceneShape] })
            for w in 1..<worldCount
            where Set(plan.statics.filter { $0.world == w }.compactMap { index[$0.sceneShape] }) != base {
                throw fail(
                    .worlds, "shapes",
                    "world \(w)'s static geometry differs from world 0's; static shapes are shared by every world")
            }
        }
        for s in plan.statics where worldCount == 1 || s.world <= 0 {
            model.contactShapeOfStatic.append(Int32(s.sceneShape))
            if d.shapes[s.sceneShape].material.contactDimension != nil {
                model.builtinAngularMaterial[-2 - model.staticShapes.count] = d.shapes[s.sceneShape].material.angular
            }
            model.staticShapes.append(s.shape)
            model.staticPoses.append(s.pose)
            model.staticFriction.append(s.friction)
            model.staticRestitution.append(s.restitution)
            model.staticTorsionRadius.append(Float(d.shapes[s.sceneShape].minTorsionalPatchRadius))
            model.staticContactGaps.append(Float(d.shapes[s.sceneShape].gap))
            model.staticAdhesion.append(Float(d.shapes[s.sceneShape].adhesion))
            model.staticAngularFriction.append(plan.staticAngularFriction[s.sceneShape] ?? .zero)
        }
    }

    static func capacity(model: SteelModel, closuresPerWorld: Int) -> SteelCapacity {
        let perWorld = model.bodyCount / model.worldCount
        let shaped = (0..<perWorld).filter { model.bodyShape[$0] != .none }.count
        let partners = model.staticShapes.count + (model.groundEnabled ? 1 : 0) + max(shaped - 1, 0)
        let pairs = max(shaped * partners, 1)
        let dofs = max(2 * model.maxWorldDofs, potentialJointRows(model))
        let rows = pairs * SteelWarmLayoutRows.perPair + dofs + 6 * closuresPerWorld
        return SteelCapacity(maxRowsPerWorld: max(64, rows), maxContactPairsPerWorld: max(pairs, 1))
    }

    /// A D6 can simultaneously carry bounds, a motor, friction and speed rows.
    private static func potentialJointRows(_ model: SteelModel) -> Int {
        var rows = [Int](repeating: 0, count: model.worldCount)
        for j in 0..<model.jointCount {
            let art = Int(model.jointArticulation[j]), world = Int(model.articulationWorld[art])
            let ds = Int(model.jointQdStart[j]), de = Int(model.jointQdStart[j + 1])
            let type = SteelJointType(rawValue: model.jointType[j])
            if type == .distance {
                if model.limitUpper[ds] == 0 {
                    rows[world] += 6
                } else {
                    if model.limitLower[ds].isFinite && model.limitLower[ds] > 0 { rows[world] += 1 }
                    if model.limitUpper[ds].isFinite && model.limitUpper[ds] >= 0 { rows[world] += 1 }
                }
                continue
            }
            if type == .free {
                let body = Int(model.jointChild[j])
                if model.articulationJointStart[art + 1] == j + 1 && model.bodyMotionParameters[body].w == 0 {
                    let caps = model.bodySpeedLimits[body]
                    if caps.x > 0 && caps.x.isFinite { rows[world] += 6 }
                    if caps.y > 0 && caps.y.isFinite { rows[world] += 6 }
                }
                continue
            }
            for d in ds..<de {
                if model.limitLower[d].isFinite { rows[world] += 1 }
                if model.limitUpper[d].isFinite { rows[world] += 1 }
                if model.velocityLimit[d].isFinite { rows[world] += 2 }
                if model.jointFriction[d] > 0 || model.jointFrictionLoadCoefficient[d] > 0 { rows[world] += 1 }
                if model.effortLimit[d].isFinite && !model.clampsExplicitDriveEffort[d]
                    && (model.targetKe[d] > 0 || model.targetKd[d] > 0) { rows[world] += 1 }
            }
        }
        return rows.max() ?? 0
    }

}

import Foundation
import simd
import SteelCore
import SteelMetal
import SteelSceneIO

/// How strictly the compiler treats scene features FPGS cannot represent exactly.
public struct SceneCompileOptions: Sendable {
    /// Strict (default): the first unsupported feature throws `SceneCompileError.unsupported`.
    /// Lenient: approximable features are approximated (offset ground plane -> static box,
    /// DISTANCE -> FREE as sim.js does, a body's extra shapes dropped, mixed gaps -> the largest, ...)
    /// and every such decision is listed in `CompiledScene.issues`. Features with no approximation
    /// at all (topology the tree cannot hold, CABLE joints, ...) throw in both modes.
    public var lenient: Bool

    public init(lenient: Bool = false) {
        self.lenient = lenient
    }
}

/// Compiles a loaded scene folder (`SteelSceneIO.SteelScene`) directly into the FPGS solver model
/// (Documentation/SceneToModel.md, route 1). See Documentation/Conformance.md for the list of
/// rejected features.
public enum SceneCompiler {
    /// Newton's "unlimited" bound for joint position limits (`newton.core.types.MAXVAL`): a bound
    /// with |value| >= this is no limit; anything smaller is a real limit row in Steel.
    public static let unlimitedPositionBound = 1.0e10
    /// Steel's velocity-limit sentinel (`JOINT_VELOCITY_LIMIT_UNSET`): >= this or <= 0 is unlimited.
    public static let unlimitedVelocityBound = 1.0e6
    /// Effort limits at or above this are treated as unbounded for augmented drives. Newton's builder
    /// default is 1e6; Steel clamps the explicit drive force at the limit, which a limit this large
    /// never reaches in practice. Smaller finite limits are rejected for augmented drives.
    public static let unboundedEffort = 1.0e5
    /// Stand-in for Steel's unbounded depenetration speed (FPGS default 1 m/s). Finite on purpose:
    /// the Metal shaders are compiled with fast math.
    public static let unboundedDepenetrationVelocity: Float = 1.0e6

    /// Compiles `scene`. `extensions` holds the conformance exporter's extra keys (`worlds`,
    /// `joints.qd`, `shapes[].box`, `bodies.linear_damping`); by default they are read from the
    /// scene folder's `scene.json` when it exists.
    public static func compile(_ scene: SteelScene, extensions: SceneExtensions? = nil,
                               options: SceneCompileOptions = SceneCompileOptions()) throws -> CompiledScene {
        let ext = try extensions ?? {
            let url = scene.folder.appendingPathComponent("scene.json")
            guard FileManager.default.fileExists(atPath: url.path) else { return .none }
            return try SceneExtensions.load(folder: scene.folder)
        }()
        var builder = Builder(scene: scene, ext: ext, lenient: options.lenient)
        return try builder.build()
    }
}

// MARK: - Conversions

extension SceneTransform {
    var fpgs: Transform {
        Transform(position: F3(Float(position.x), Float(position.y), Float(position.z)),
                  rotation: Quat(ix: Float(rotation.x), iy: Float(rotation.y), iz: Float(rotation.z),
                                 r: Float(rotation.w)))
    }
    var quatd: simd_quatd { simd_quatd(ix: rotation.x, iy: rotation.y, iz: rotation.z, r: rotation.w) }
    var isIdentity: Bool { position == .zero && rotation == SIMD4(0, 0, 0, 1) }
}

/// A body's principal frame P relative to its Newton frame B (same origin, rotated).
struct BodyFrame {
    var axes: PrincipalAxes
    var qBP: simd_quatd { axes.quaternion }

    /// `T_BP^-1 * x`: a transform given in B, expressed in P. Exact passthrough for the identity.
    func toPrincipal(_ x: SceneTransform) -> Transform {
        if axes.isIdentity { return x.fpgs }
        let qInv = qBP.inverse
        let p = qInv.act(x.position)
        let q = (qInv * x.quatd).normalized
        return Transform(position: F3(Float(p.x), Float(p.y), Float(p.z)),
                         rotation: Quat(ix: Float(q.imag.x), iy: Float(q.imag.y), iz: Float(q.imag.z), r: Float(q.real)))
    }

    func toPrincipal(point p: SIMD3<Double>) -> F3 {
        let r = axes.isIdentity ? p : qBP.inverse.act(p)
        return F3(Float(r.x), Float(r.y), Float(r.z))
    }

    var rotationFloat: Quat {
        if axes.isIdentity { return Quat(real: 1, imag: .zero) }
        let q = qBP
        return Quat(ix: Float(q.imag.x), iy: Float(q.imag.y), iz: Float(q.imag.z), r: Float(q.real))
    }
}

// MARK: - Builder

private struct Builder {
    let scene: SteelScene
    let ext: SceneExtensions
    let lenient: Bool
    var issues: [SceneCompileIssue] = []

    var doc: SceneDocument { scene.document }
    var joints: SceneJoints { scene.joints }
    var bodies: SceneBodies { scene.bodies }

    init(scene: SteelScene, ext: SceneExtensions, lenient: Bool) {
        self.scene = scene
        self.ext = ext
        self.lenient = lenient
    }

    /// Strict: throw. Lenient: record and continue with the documented approximation.
    mutating func report(_ feature: SceneFeature, _ location: String, _ detail: String) throws {
        let issue = SceneCompileIssue(feature, location, detail)
        if !lenient { throw SceneCompileError.unsupported(issue) }
        issues.append(issue)
    }

    /// Unrepresentable in either mode.
    func fail(_ feature: SceneFeature, _ location: String, _ detail: String) -> SceneCompileError {
        .unsupported(SceneCompileIssue(feature, location, detail))
    }

    // Per-world compilation result (replica-local indices).
    struct World {
        var articulations: [FPGSArticulation] = []
        /// Local FPGS body -> scene body.
        var sceneBody: [Int] = []
        /// Local FPGS joint -> scene joint.
        var sceneJoint: [Int] = []
        /// FPGS joint type per local joint (for the topology comparison).
        var signature: [[Int32]] = []
        var closures: [FPGSLoopClosure] = []
        var closureSignature: [[Int32]] = []
        var exclusions: Set<UInt64> = []
        var staticExclusions: Set<UInt64> = []
    }

    struct ShapePlan {
        /// Dynamic body shape per scene body (nil: none).
        var bodyShape: [Int: (shape: FPGSShape, friction: Float, restitution: Float, sceneShape: Int)] = [:]
        /// Static shapes: (world, shape, pose, friction, restitution, scene shape).
        var statics: [(world: Int, shape: FPGSShape, pose: Transform, friction: Float, restitution: Float, sceneShape: Int)] = []
        var grounds: [(world: Int, friction: Float, restitution: Float, sceneShape: Int)] = []
        /// Free-rigid (torsional, rolling) friction [m] per scene shape, gated by condim 4 / 6.
        var angular: [Int: SIMD2<Float>] = [:]
        var margin: Float = 0.004
        /// Scene shapes that take part in collision (group != 0, valid geometry).
        var active: Set<Int> = []
    }

    // MARK: build

    mutating func build() throws -> CompiledScene {
        let dt = scene.substepDuration
        var settings = try SceneCompiler.solverSettings(scene, dt: dt) { issue in
            try self.report(issue.feature, issue.location, issue.detail)
        }

        // Worlds.
        let worldCount = ext.worlds?.count ?? 1
        guard worldCount >= 1 else { throw fail(.malformed, "worlds.count", "must be at least 1") }
        let bodyWorlds = worldCount == 1 ? [Int](repeating: 0, count: bodies.count) : (ext.worlds?.body ?? [])
        let jointWorlds = worldCount == 1 ? [Int](repeating: 0, count: joints.count) : (ext.worlds?.joint ?? [])
        func bodyWorld(_ b: Int) -> Int { bodyWorlds[b] }
        func jointWorld(_ j: Int) -> Int { jointWorlds[j] }
        if worldCount > 1 {
            let w = ext.worlds!
            guard w.body.count == bodies.count, w.joint.count == joints.count else {
                throw fail(.malformed, "worlds", "body/joint world arrays do not match the body/joint counts")
            }
            if let b = w.body.firstIndex(where: { $0 < 0 || $0 >= worldCount }) {
                throw fail(.worlds, "worlds.body[\(b)]", "a global (world -1) dynamic body in a \(worldCount)-world scene: FPGS replicates every body per world")
            }
            if let j = w.joint.firstIndex(where: { $0 < 0 || $0 >= worldCount }) {
                throw fail(.worlds, "worlds.joint[\(j)]", "a global (world -1) joint in a \(worldCount)-world scene")
            }
        }

        try checkGlobalBodyFeatures(&settings)

        // Inertia frames.
        let frames: [BodyFrame] = (0..<bodies.count).map { BodyFrame(axes: PrincipalAxes(rowMajor: bodies.inertia[$0].m)) }

        let plan = try planShapes(frames: frames, settings: settings, worldCount: worldCount, bodyWorld: bodyWorld)
        settings.options.contactMargin = plan.margin

        // Articulations per world.
        let (groups, loops) = joints.articulationGroups()
        var worlds = [World](repeating: World(), count: worldCount)
        for group in groups {
            let w = jointWorld(group[0])
            if let other = group.first(where: { jointWorld($0) != w }) {
                throw fail(.worlds, "joints[\(other)]", "articulation spans several worlds")
            }
            try addArticulation(group, to: &worlds[w], frames: frames, plan: plan, settings: settings)
        }
        for j in loops {
            try addLoopJoint(j, to: &worlds[jointWorld(j)], frames: frames, settings: settings)
        }
        // Every body must belong to a tree.
        var placed = Set<Int>()
        for world in worlds { placed.formUnion(world.sceneBody) }
        if let orphan = (0..<bodies.count).first(where: { !placed.contains($0) }) {
            throw fail(.articulationTopology, "bodies[\(orphan)]", "body is the child of no articulation joint")
        }
        for (w, world) in worlds.enumerated() where world.articulations.isEmpty {
            throw fail(.worlds, "worlds", "world \(w) has no articulation")
        }

        // Collision filters per world (replica-local body indices).
        for w in 0..<worldCount {
            try collisionFilters(&worlds[w], world: w, worldCount: worldCount, plan: plan, bodyWorld: bodyWorld)
        }
        // Every world must replicate world 0's topology.
        for w in 1..<max(worldCount, 1) {
            if worlds[w].signature != worlds[0].signature || worlds[w].closureSignature != worlds[0].closureSignature {
                throw fail(.worlds, "worlds", "world \(w) has a different articulation topology than world 0; FPGS replicates one template")
            }
            if worlds[w].exclusions != worlds[0].exclusions || worlds[w].staticExclusions != worlds[0].staticExclusions {
                throw fail(.worlds, "worlds", "world \(w) has different collision filters than world 0")
            }
        }

        // Model.
        var model = FPGSModel(articulations: worlds[0].articulations, worlds: worldCount,
                              gravity: F3(Float(doc.gravity.x), Float(doc.gravity.y), Float(doc.gravity.z)),
                              closures: worlds[0].closures)
        let bodiesPerWorld = worlds[0].sceneBody.count
        let jointsPerWorld = worlds[0].sceneJoint.count
        precondition(model.bodyCount == bodiesPerWorld * worldCount && model.jointCount == jointsPerWorld * worldCount)

        // Per-world values (worlds may differ in everything but topology).
        for (w, world) in worlds.enumerated() {
            var localJoint = 0
            var localBody = 0
            for art in world.articulations {
                for joint in art.joints {
                    let g = w * jointsPerWorld + localJoint
                    let freeRoot = joint.type == .free && joint.parent < 0
                    model.jointXp[g] = freeRoot ? .identity : joint.parentAnchor
                    model.jointXc[g] = joint.childAnchor
                    model.jointAxis[g] = simd_normalize(joint.axis)
                    localJoint += 1
                }
                for body in art.bodies {
                    let g = w * bodiesPerWorld + localBody
                    model.bodyMass[g] = body.mass
                    model.bodyInertia[g] = body.inertia
                    model.bodyCom[g] = body.com
                    model.bodyShape[g] = body.shape
                    model.bodyFriction[g] = body.friction
                    model.bodyRestitution[g] = body.restitution
                    model.bodyAngularFriction[g] = SIMD2(body.torsionalFriction, body.rollingFriction)
                    model.bodyGravityScale[g] = body.gravityScale
                    localBody += 1
                }
            }
            for (c, closure) in world.closures.enumerated() {
                let g = w * world.closures.count + c
                model.closureRA[g] = closure.rA
                model.closureRB[g] = closure.rB
                model.closureRestRotation[g] = closure.restRotation
                model.closureArmature[g] = closure.armature
                model.closureDamping[g] = closure.passiveDamping
            }
        }

        // Per-dof data, initial coordinates and velocities straight from the scene arrays.
        let sceneQd = try initialJointVelocities()
        var fpgsCoordOfSceneCoord = [Int](repeating: -1, count: joints.coordCount)
        var fpgsDofOfSceneDof = [Int](repeating: -1, count: joints.dofCount)
        var sceneJointOfFPGSJoint = [Int](repeating: -1, count: model.jointCount)
        var sceneBodyOfFPGSBody = [Int](repeating: -1, count: model.bodyCount)
        for (w, world) in worlds.enumerated() {
            for (l, sj) in world.sceneJoint.enumerated() {
                let g = w * jointsPerWorld + l
                sceneJointOfFPGSJoint[g] = sj
                let cs = Int(model.jointQStart[g]), nc = Int(model.jointQStart[g + 1]) - cs
                let ds = Int(model.jointQdStart[g]), nd = Int(model.jointQdStart[g + 1]) - ds
                guard nc == joints.coordRange(sj).count, nd == joints.dofRange(sj).count else {
                    throw fail(.malformed, "joints[\(sj)]", "coordinate/dof count \(joints.coordRange(sj).count)/\(joints.dofRange(sj).count) does not match its type")
                }
                for k in 0..<nc {
                    let sc = joints.qStart[sj] + k
                    fpgsCoordOfSceneCoord[sc] = cs + k
                    model.initialQ[cs + k] = Float(joints.q[sc])
                }
                for k in 0..<nd {
                    let sd = joints.qdStart[sj] + k
                    fpgsDofOfSceneDof[sd] = ds + k
                    model.initialQd[ds + k] = Float(sceneQd[sd])
                    model.armature[ds + k] = Float(joints.armature[sd])
                }
                try writeDofs(of: sj, type: FPGSJointType(rawValue: model.jointType[g])!, dofStart: ds,
                              model: &model, settings: settings)
            }
            for (l, sb) in world.sceneBody.enumerated() {
                sceneBodyOfFPGSBody[w * bodiesPerWorld + l] = sb
            }
        }
        model.collisionExcluded = worlds[0].exclusions
        model.collisionExcludedStatic = worlds[0].staticExclusions
        var fpgsBodyOfSceneBody = [Int](repeating: -1, count: bodies.count)
        for (g, sb) in sceneBodyOfFPGSBody.enumerated() { fpgsBodyOfSceneBody[sb] = g }

        // Statics, ground, damping.
        try applyStatics(plan, worldCount: worldCount, model: &model)
        model.authoredAngularDamping = 0   // Newton damps free roots only (FPGSOptions.angularDamping)
        model.authoredLinearDamping = 0

        // Coordinates/dofs world maps and quaternion runs.
        var worldOfCoord = [Int](repeating: 0, count: joints.coordCount)
        var worldOfDof = [Int](repeating: 0, count: joints.dofCount)
        var quats: [Int] = []
        for j in 0..<joints.count {
            let w = jointWorld(j)
            for c in joints.coordRange(j) { worldOfCoord[c] = max(w, 0) }
            for d in joints.dofRange(j) { worldOfDof[d] = max(w, 0) }
            switch joints.kind(j) {
            case .ball: quats.append(joints.qStart[j])
            case .free, .distance: quats.append(joints.qStart[j] + 3)
            default: break
            }
        }

        let state = FPGSState(model: model)
        let principal = sceneBodyOfFPGSBody.map { frames[$0].rotationFloat }
        let capacity = Self.capacity(model: model, closuresPerWorld: worlds[0].closures.count)
        return CompiledScene(
            model: model, settings: settings, initialState: state, dt: dt, substeps: doc.substeps,
            worldCount: worldCount, capacity: capacity, issues: issues,
            sceneBodyOfFPGSBody: sceneBodyOfFPGSBody, fpgsBodyOfSceneBody: fpgsBodyOfSceneBody,
            sceneJointOfFPGSJoint: sceneJointOfFPGSJoint,
            fpgsCoordOfSceneCoord: fpgsCoordOfSceneCoord, fpgsDofOfSceneDof: fpgsDofOfSceneDof,
            worldOfSceneCoord: worldOfCoord, worldOfSceneDof: worldOfDof, sceneQuaternionStarts: quats,
            principalRotation: principal, fpgsCom: model.bodyCom)
    }

    static func capacity(model: FPGSModel, closuresPerWorld: Int) -> FPGSCapacity {
        let perWorld = model.bodyCount / model.worldCount
        let shaped = (0..<perWorld).filter { model.bodyShape[$0] != .none }.count
        let partners = model.staticShapes.count + (model.groundEnabled ? 1 : 0) + max(shaped - 1, 0)
        let pairs = max(shaped * partners, 1)
        let dofs = model.maxWorldDofs
        let rows = pairs * FPGSWarmLayoutRows.perPair + 2 * dofs + 6 * closuresPerWorld
        return FPGSCapacity(maxRowsPerWorld: max(64, rows), maxContactPairsPerWorld: max(pairs, 1))
    }

    // MARK: bodies

    mutating func checkGlobalBodyFeatures(_ settings: inout CompiledSolverSettings) throws {
        for b in 0..<bodies.count where bodies.isKinematic(b) {
            try report(.kinematicBody, "bodies.kinematic[\(b)]", "FPGS has no prescribed-motion bodies")
        }
        if let caps = bodies.maxLinearVelocity, let b = caps.firstIndex(where: { $0 != nil && $0!.isFinite }) {
            try report(.speedCap, "bodies.max_linear_velocity[\(b)]", "FPGS has no per-body speed caps")
        }
        if let caps = bodies.maxAngularVelocity, let b = caps.firstIndex(where: { $0 != nil && $0!.isFinite }) {
            try report(.speedCap, "bodies.max_angular_velocity[\(b)]", "FPGS has no per-body speed caps")
        }
        if let caps = bodies.maxDepenetrationVelocity {
            let finite = Set(caps.compactMap { $0 }.filter(\.isFinite))
            if finite.count == 1, caps.allSatisfy({ $0 != nil }) {
                settings.options.maxDepenetrationVelocity = Float(finite.first!)
            } else if !finite.isEmpty {
                try report(.depenetrationCap, "bodies.max_depenetration_velocity", "per-body caps differ; FPGS has one global cap")
            }
        }
        if !doc.mimics.isNilOrEmpty, doc.mimics!.contains(where: \.enabled) {
            try report(.mimic, "mimics", "FPGS has no mimic constraints")
        }
        if let leaders = joints.mimicJoint, let j = leaders.firstIndex(where: { $0 >= 0 }) {
            try report(.mimic, "joints.mimic_joint[\(j)]", "FPGS has no mimic joints")
        }
        // Damping of free roots: Newton applies `w *= max(1 - d dt, 0)` to free-root bodies only.
        var angular: Set<Double> = []
        for j in 0..<joints.count where joints.kind(j) == .free || joints.kind(j) == .distance {
            let b = joints.child[j]
            let d = (bodies.angularDamping?.indices.contains(b) == true ? bodies.angularDamping![b] : nil) ?? 0.05
            angular.insert(d)
            if let lin = ext.linearDamping, lin.indices.contains(b), lin[b] != 0 {
                try report(.linearDamping, "bodies.linear_damping[\(b)]", "FPGS applies its linear drag to every body of an articulation, Newton to free roots only")
            }
        }
        if angular.count > 1 {
            try report(.angularDamping, "bodies.angular_damping", "free roots have different angular damping \(angular.sorted()); FPGS has one value")
        }
        if let d = angular.max() { settings.options.angularDamping = Float(d) }
    }

    // MARK: shapes

    mutating func planShapes(frames: [BodyFrame], settings: CompiledSolverSettings, worldCount: Int,
                             bodyWorld: (Int) -> Int) throws -> ShapePlan {
        var plan = ShapePlan()
        var gaps: Set<Double> = []
        for (i, s) in scene.shapes.enumerated() {
            let loc = "shapes[\(i)]"
            if s.resolvedGroup == 0 { continue }   // collides with nothing
            // Steel's free-rigid angular friction (steel:condim, MuJoCo's 3/4/6): torsional from 4,
            // rolling from 6, used on contacts between free bodies or a free body and static geometry.
            let condim = s.resolvedCondim
            if ![3, 4, 6].contains(condim) {
                try report(.contactMaterial, "\(loc).condim", "steel:condim must be 3, 4 or 6, got \(condim)")
            }
            let torsional = condim >= 4 ? s.muTorsional ?? 0 : 0
            let rolling = condim >= 6 ? s.muRolling ?? 0 : 0
            if !(torsional.isFinite && torsional >= 0 && rolling.isFinite && rolling >= 0) {
                try report(.contactMaterial, "\(loc).mu_torsional", "torsional/rolling coefficients must be finite and non-negative")
            }
            plan.angular[i] = SIMD2(Float(max(torsional, 0)), Float(max(rolling, 0)))
            if let r = s.torsionRadius, r > 0 {
                try report(.contactMaterial, "\(loc).torsion_radius", "Steel's contact torsion patch radius is not in FPGS")
            }
            // Steel scales every shape's coefficient by contact_friction_scale and clamps each
            // restitution to [0, 1] (non-finite as 0) before combining (kernels.py
            // mixed_contact_restitution).
            let friction = Float(s.mu * settings.frictionScale)
            let authoredRestitution = s.restitution ?? 0
            let restitution = settings.restitution && authoredRestitution.isFinite
                ? Float(min(max(authoredRestitution, 0), 1)) : 0
            let w = s.resolvedWorld
            if worldCount > 1 && s.body >= 0 && w != bodyWorld(s.body) {
                throw fail(.worlds, "\(loc).world", "shape world \(w) differs from its body's world \(bodyWorld(s.body))")
            }

            if s.isPlane {
                guard s.body < 0 else {
                    try report(.plane, loc, "a plane on a dynamic body"); continue
                }
                let xf = s.xf
                let level = simd_length(xf.position) <= 1e-9
                    && abs(abs(xf.rotation.w) - 1) <= 1e-12
                if level {
                    plan.grounds.append((w, friction, restitution, i))
                } else {
                    try report(.plane, loc, "plane not at z = 0 with +Z normal; FPGS's analytic ground is the z = 0 plane (lenient: a 200 m x 200 m x 2 m static box under it)")
                    let box = Transform(position: F3(0, 0, -1), rotation: Quat(real: 1, imag: .zero))
                    plan.statics.append((w, .box(F3(100, 100, 1)), xf.fpgs * box, friction, restitution, i))
                }
                gaps.insert(s.resolvedGap)
                plan.active.insert(i)
                continue
            }
            guard let geo = s.geoType else { throw fail(.malformed, "\(loc).type", "unknown geometry type \(s.type)") }
            // Shape geometry in its own frame.
            var shape: FPGSShape
            switch geo {
            case .sphere:
                guard let r = s.prim?.r ?? hullRadius(i) else { throw fail(.malformed, loc, "sphere without radius") }
                shape = .sphere(radius: Float(r))
            case .capsule:
                guard let p = s.prim, p.kind == 2 else { throw fail(.malformed, "\(loc).prim", "capsule without its analytic form") }
                shape = .capsule(radius: Float(p.r), halfLength: Float(p.h))
            case .box:
                guard let half = ext.boxHalfExtents(shape: i) ?? hullHalfExtents(i) else {
                    throw fail(.malformed, loc, "box without size or hull")
                }
                shape = .box(F3(Float(half.x), Float(half.y), Float(half.z)))
            default:
                try report(.shapeType, "\(loc).type", "\(geo.newtonName) collision needs a convex contact producer; the built-in narrow phase has sphere, box and capsule only")
                continue
            }
            gaps.insert(s.resolvedGap)
            if s.body < 0 {
                plan.statics.append((w, shape, s.xf.fpgs, friction, restitution, i))
                plan.active.insert(i)
                continue
            }
            // A dynamic body's shape sits on the body origin, axis-aligned with the FPGS body frame.
            let local = frames[s.body].toPrincipal(s.xf)
            guard simd_length(local.position) <= 1e-6, let aligned = align(shape, local.rotation) else {
                try report(.shapeOffset, "\(loc).xf", "shape is offset or rotated relative to body \(s.body)'s (principal) frame; the built-in narrow phase centers one shape on the body origin")
                continue
            }
            shape = aligned
            if let existing = plan.bodyShape[s.body] {
                try report(.multipleShapes, loc, "body \(s.body) already has shape \(existing.sceneShape); FPGS holds one shape per body (lenient: extra shapes dropped)")
                continue
            }
            plan.bodyShape[s.body] = (shape, friction, restitution, i)
            plan.active.insert(i)
        }
        if gaps.count > 1 {
            try report(.contactGap, "shapes[].gap", "shapes use different contact gaps \(gaps.sorted()); FPGS has one global margin (lenient: twice the largest)")
        }
        // Newton's pair gap is the sum of the two shapes' gaps.
        if let g = gaps.max() { plan.margin = Float(2 * g) }
        return plan
    }

    /// Expresses a shape whose frame is rotated by `r` relative to the body frame as an axis-aligned
    /// shape of the body frame, when the rotation is a symmetry-preserving axis permutation.
    func align(_ shape: FPGSShape, _ r: Quat) -> FPGSShape? {
        let m = simd_float3x3(r)
        let tol: Float = 1e-5
        switch shape {
        case .none: return shape
        case .sphere: return shape
        case .capsule:
            // The capsule axis (shape z) must be the body z axis (either sign).
            return abs(abs(m.columns.2.z) - 1) <= tol ? shape : nil
        case .box(let half):
            // Each shape axis must map onto one body axis.
            var out = F3.zero
            for c in 0..<3 {
                let col = m[c]
                guard let axis = (0..<3).first(where: { abs(abs(col[$0]) - 1) <= tol }) else { return nil }
                out[axis] = half[c]
            }
            return out.min() > 0 ? .box(out) : nil
        }
    }

    func hullHalfExtents(_ shape: Int) -> SIMD3<Double>? {
        guard let hull = scene.hull(ofShape: shape), !hull.vertices.isEmpty else { return nil }
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
        for v in hull.vertices { lo = simd_min(lo, v); hi = simd_max(hi, v) }
        guard simd_length(lo + hi) <= 1e-5 * max(simd_length(hi - lo), 1) else { return nil }   // not centered
        let h = 0.5 * (hi - lo)
        return SIMD3(Double(h.x), Double(h.y), Double(h.z))
    }

    func hullRadius(_ shape: Int) -> Double? {
        guard let hull = scene.hull(ofShape: shape), !hull.vertices.isEmpty else { return nil }
        return Double(hull.vertices.map { simd_length($0) }.max()!)
    }

    // MARK: articulations

    mutating func addArticulation(_ group: [Int], to world: inout World, frames: [BodyFrame],
                                  plan: ShapePlan, settings: CompiledSolverSettings) throws {
        var local: [Int: Int32] = [:]
        var fjoints: [FPGSJoint] = []
        var fbodies: [FPGSBody] = []
        var signature: [Int32] = []
        for (k, j) in group.enumerated() {
            let loc = "joints[\(j)]"
            let child = joints.child[j]
            let parent = joints.parent[j]
            guard local[child] == nil else {
                throw fail(.articulationTopology, loc, "body \(child) is the child of two joints")
            }
            let parentLocal: Int32
            if k == 0 {
                guard parent < 0 else {
                    throw fail(.articulationTopology, loc, "articulation root joint has parent body \(parent); FPGS roots every tree at the world")
                }
                parentLocal = -1
            } else {
                guard parent >= 0 else {
                    throw fail(.articulationTopology, loc, "a second world-rooted joint inside articulation \(joints.articulation[j])")
                }
                guard let p = local[parent] else {
                    throw fail(.articulationTopology, loc, "parent body \(parent) is not an earlier body of the same articulation")
                }
                parentLocal = p
            }
            let type = try jointType(j, isRoot: k == 0)
            if type == .free && !joints.xP[j].isIdentity {
                throw fail(.freeJoint, "\(loc).X_p", "free root with a non-identity parent anchor; FPGS keeps the world pose in q with X_p = identity")
            }
            local[child] = Int32(k)
            let ds = joints.qdStart[j]
            let nd = joints.dofRange(j).count
            let scalar = type == .revolute || type == .prismatic
            let parentAnchor = parent >= 0 ? frames[parent].toPrincipal(joints.xP[j]) : joints.xP[j].fpgs
            let childAnchor = frames[child].toPrincipal(joints.xC[j])
            let axis: F3 = scalar ? F3(Float(joints.axis[ds].x), Float(joints.axis[ds].y), Float(joints.axis[ds].z)) : F3(0, 0, 1)
            let passive = try passiveMaterial(j, type: type)
            // Per-dof drive/limit values are written into the model arrays afterwards (writeDofs);
            // the joint carries the first dof's values so FPGSModel sizes and validates them.
            fjoints.append(FPGSJoint(
                type: type, parent: parentLocal, child: Int32(k),
                parentAnchor: parentAnchor, childAnchor: childAnchor, axis: axis,
                armature: nd > 0 ? Float(joints.armature[ds]) : 0,
                passiveStiffness: passive.stiffness, passiveDamping: passive.damping))
            signature.append(type.rawValue)
            signature.append(parentLocal)

            // The child body.
            let b = child
            let axes = frames[b].axes
            let shape = plan.bodyShape[b]
            fbodies.append(FPGSBody(
                mass: Float(bodies.mass[b]),
                inertia: F3(Float(axes.moments.x), Float(axes.moments.y), Float(axes.moments.z)),
                com: frames[b].toPrincipal(point: bodies.com[b].simd),
                shape: shape?.shape ?? .none,
                friction: shape?.friction ?? 0.8,
                restitution: shape?.restitution ?? 0,
                gravityScale: bodies.hasGravity(b) ? 1 : 0))
            let angular = shape.flatMap { plan.angular[$0.sceneShape] } ?? .zero
            fbodies[fbodies.count - 1].torsionalFriction = angular.x
            fbodies[fbodies.count - 1].rollingFriction = angular.y
            world.sceneBody.append(b)
            world.sceneJoint.append(j)
        }
        world.articulations.append(FPGSArticulation(bodies: fbodies, joints: fjoints))
        world.signature.append(signature)
    }

    /// Newton joint type -> FPGS joint type.
    mutating func jointType(_ j: Int, isRoot: Bool) throws -> FPGSJointType {
        let loc = "joints[\(j)].type"
        let type: FPGSJointType
        switch joints.kind(j) {
        case .prismatic: type = .prismatic
        case .revolute: type = .revolute
        case .ball: type = .ball
        case .fixed: type = .fixed
        case .free: type = .free
        case .distance:
            try report(.jointType, loc, "DISTANCE joint: FPGS has no distance limits (lenient: stepped as FREE, as sim.js does)")
            type = .free
        case .d6:
            let dim = joints.dofDim?[j] ?? SceneDofDim(linear: -1, angular: -1)
            switch (dim.linear, dim.angular) {
            case (0, 0): type = .fixed
            case (1, 0): type = .prismatic
            case (0, 1): type = .revolute
            default:
                throw fail(.jointType, loc, "D6 joint with \(dim.linear) linear and \(dim.angular) angular dofs has no FPGS equivalent (only single-dof D6 joints compile)")
            }
        case .cable:
            throw fail(.jointType, loc, "CABLE joints have no FPGS equivalent")
        }
        if type == .free && !isRoot {
            throw fail(.freeJoint, loc, "FREE joint below the articulation root; FPGS supports free joints only at roots")
        }
        return type
    }

    mutating func passiveMaterial(_ j: Int, type: FPGSJointType) throws -> (stiffness: Float, damping: Float) {
        let range = joints.dofRange(j)
        guard !range.isEmpty else { return (0, 0) }
        let k = range.map { joints.springStiffness(dof: $0) }
        let d = range.map { joints.passiveDamping(dof: $0) }
        let ref = range.map { joints.springRef(dof: $0) }
        let loc = "joints[\(j)]"
        if type == .free || type == .fixed {
            if k.contains(where: { $0 != 0 }) { try report(.passiveSpring, "\(loc).spring_stiffness", "passive spring on a \(type) joint") }
            if d.contains(where: { $0 != 0 }) { try report(.passiveDamping, "\(loc).passive_damping", "passive damping on a \(type) joint") }
            return (0, 0)
        }
        if zip(k, ref).contains(where: { $0 != 0 && $1 != 0 }) {
            try report(.passiveSpring, "\(loc).spring_ref", "spring with a nonzero rest coordinate; FPGS springs rest at q = 0")
        }
        if Set(k).count > 1 || Set(d).count > 1 {
            try report(.passiveSpring, loc, "anisotropic passive spring/damping on a ball joint; FPGS ball material is isotropic")
        }
        return (Float(k[0]), Float(d[0]))
    }

    /// Drive gains, targets, effort and limits of one joint's dofs, with Newton's sentinels.
    mutating func writeDofs(of j: Int, type: FPGSJointType, dofStart ds: Int, model: inout FPGSModel,
                            settings: CompiledSolverSettings) throws {
        let loc = "joints[\(j)]"
        let range = joints.dofRange(j)
        let scalar = type == .revolute || type == .prismatic
        for (k, sd) in range.enumerated() {
            let fd = ds + k
            // Dry joint friction (Steel enable_joint_friction): rows on prismatic, revolute and ball
            // DOFs (D6 compiles to these). Steel rejects friction on other joint types; its
            // load-dependent term is not implemented here.
            let friction = settings.jointFriction ? joints.friction[sd] : 0
            if friction != 0 {
                if !(friction.isFinite && friction > 0) || type == .free || type == .fixed {
                    throw fail(.jointFriction, "\(loc).friction", "joint friction \(friction) on a \(type) dof; Steel accepts finite non-negative friction on prismatic, revolute, ball and D6 dofs")
                }
            }
            if settings.jointFriction && joints.frictionLoadCoefficient(dof: sd) > 0 {
                try report(.jointFriction, "\(loc).friction_load_coefficient", "Steel's load-dependent joint friction (steel:joint_friction_load_coefficient) is not implemented (lenient: constant friction)")
            }
            model.jointFriction[fd] = Float(max(friction, 0))
            let ke = joints.ke[sd], kd = joints.kd[sd]
            let driven = ke > 0 || kd > 0
            let lower = joints.lower[sd], upper = joints.upper[sd]
            let limited = abs(lower) < SceneCompiler.unlimitedPositionBound || abs(upper) < SceneCompiler.unlimitedPositionBound
            if !scalar {
                if driven { try report(.multiDofDrive, "\(loc).ke", "drive on a \(type) dof; FPGS drives revolute and prismatic dofs only") }
                if settings.jointLimits && limited && type != .fixed {
                    try report(.multiDofLimit, "\(loc).lower", "finite limit on a \(type) dof; FPGS limits single-dof joints only")
                }
                model.targetKe[fd] = 0; model.targetKd[fd] = 0
                model.effortLimit[fd] = .infinity
                continue
            }
            model.targetKe[fd] = Float(max(ke, 0))
            model.targetKd[fd] = Float(max(kd, 0))
            model.initialTargetPos[fd] = Float(joints.targetQ?[joints.qStart[j] + k] ?? 0)
            model.initialTargetVel[fd] = Float(joints.targetQd(dof: sd))
            let effort = joints.effort[sd]
            if settings.driveMode == "rows" {
                if driven && !(effort > 0) {
                    try report(.driveEffortLimit, "\(loc).effort", "drive_mode=\"rows\" with a non-positive effort limit")
                }
                model.effortLimit[fd] = effort > 0 ? Float(effort) : .infinity
            } else {
                if driven && effort > 0 && effort < SceneCompiler.unboundedEffort {
                    try report(.driveEffortLimit, "\(loc).effort", "augmented drive with effort limit \(effort): Steel clamps only the explicit drive force, FPGS would solve a bounded drive row (lenient: unbounded)")
                }
                model.effortLimit[fd] = .infinity
            }
            if settings.jointLimits {
                model.limitLower[fd] = abs(lower) < SceneCompiler.unlimitedPositionBound ? Float(lower) : -.infinity
                model.limitUpper[fd] = abs(upper) < SceneCompiler.unlimitedPositionBound ? Float(upper) : .infinity
            } else {
                model.limitLower[fd] = -.infinity
                model.limitUpper[fd] = .infinity
            }
            let v = joints.velLimit[sd]
            model.velocityLimit[fd] = settings.jointVelocityLimits && v > 0 && v < SceneCompiler.unlimitedVelocityBound
                ? Float(v) : .infinity
        }
    }

    // MARK: loop joints

    mutating func addLoopJoint(_ j: Int, to world: inout World, frames: [BodyFrame], settings: CompiledSolverSettings) throws {
        let loc = "joints[\(j)]"
        let kind = joints.kind(j)
        guard kind == .ball || kind == .fixed else {
            throw fail(.loopJoint, loc, "\(kind.newtonName) loop joint; FPGS closures are ball or weld only")
        }
        let range = joints.dofRange(j)
        for sd in range {
            if joints.ke[sd] > 0 || joints.kd[sd] > 0 { try report(.loopJoint, "\(loc).ke", "drive on a loop joint") }
            if settings.jointLimits && (abs(joints.lower[sd]) < SceneCompiler.unlimitedPositionBound
                                        || abs(joints.upper[sd]) < SceneCompiler.unlimitedPositionBound) {
                try report(.loopJoint, "\(loc).lower", "limit on a loop joint")
            }
        }
        let armature = range.map { joints.armature[$0] }
        let damping = range.map { joints.passiveDamping(dof: $0) }
        if Set(armature).count > 1 || Set(damping).count > 1 {
            try report(.loopJoint, loc, "anisotropic armature/damping on a ball loop joint")
        }
        let parent = joints.parent[j], child = joints.child[j]
        guard let bLocal = world.sceneBody.firstIndex(of: child) else {
            throw fail(.loopJoint, loc, "loop joint child body \(child) is not in the joint's world")
        }
        var aLocal: Int32 = -1
        var xp = joints.xP[j].fpgs
        if parent >= 0 {
            guard let a = world.sceneBody.firstIndex(of: parent) else {
                throw fail(.loopJoint, loc, "loop joint parent body \(parent) is not in the joint's world")
            }
            aLocal = Int32(a)
            xp = frames[parent].toPrincipal(joints.xP[j])
        }
        let xc = frames[child].toPrincipal(joints.xC[j])
        let lock = kind == .fixed
        world.closures.append(FPGSLoopClosure(
            bodyA: aLocal, bodyB: Int32(bLocal), rA: xp.position, rB: xc.position, lockRotation: lock,
            armature: lock ? 0 : Float(armature.first ?? 0),
            passiveDamping: lock ? 0 : Float(damping.first ?? 0),
            // The weld holds the joint frames together: R_A X_p.q == R_B X_c.q.
            restRotation: (xp.rotation * xc.rotation.inverse).normalized))
        world.closureSignature.append([aLocal, Int32(bLocal), lock ? 1 : 0])
    }

    // MARK: collision filters

    mutating func collisionFilters(_ world: inout World, world w: Int, worldCount: Int, plan: ShapePlan,
                                   bodyWorld: (Int) -> Int) throws {
        let filtered = Set(scene.document.filters.map { [min($0.a, $0.b), max($0.a, $0.b)] })
        let localOf = Dictionary(uniqueKeysWithValues: world.sceneBody.enumerated().map { ($0.element, $0.offset) })
        // Shapes visible to this world.
        let shapes = plan.active.filter { i in
            let s = scene.shapes[i]
            return worldCount == 1 || s.resolvedWorld < 0 || s.resolvedWorld == w
        }.sorted()
        // Static shape index in the compiled (deduplicated) static list.
        let staticIndex = staticIndices(plan, worldCount: worldCount)
        func collides(_ i: Int, _ j: Int) -> Bool {
            let a = scene.shapes[i], b = scene.shapes[j]
            return SceneShape.groupsCollide(a.resolvedGroup, b.resolvedGroup)
                && SceneShape.worldsMeet(a.resolvedWorld, b.resolvedWorld)
                && !filtered.contains([min(i, j), max(i, j)])
        }
        let isGround = Set(plan.grounds.map(\.sceneShape))
        for (x, i) in shapes.enumerated() {
            for j in shapes[(x + 1)...] {
                let a = scene.shapes[i], b = scene.shapes[j]
                if a.body < 0 && b.body < 0 { continue }
                if a.body == b.body { continue }
                if collides(i, j) { continue }
                let (dyn, other) = a.body >= 0 ? (i, j) : (j, i)
                guard let la = localOf[scene.shapes[dyn].body] else { continue }
                let otherShape = scene.shapes[other]
                if otherShape.body >= 0 {
                    guard let lb = localOf[otherShape.body] else { continue }
                    let lo = UInt64(UInt32(min(la, lb))), hi = UInt64(UInt32(max(la, lb)))
                    world.exclusions.insert(lo << 32 | hi)
                } else if isGround.contains(other) {
                    try report(.collisionFilter, "shapes[\(dyn)]", "shape does not collide with the ground plane shapes[\(other)]; FPGS's analytic ground collides with every body")
                } else if let k = staticIndex[other] {
                    world.staticExclusions.insert(UInt64(UInt32(la)) << 32 | UInt64(UInt32(k)))
                }
            }
        }
    }

    /// Scene static shape -> index in the compiled static list (world-specific copies map to the
    /// shared one).
    func staticIndices(_ plan: ShapePlan, worldCount: Int) -> [Int: Int] {
        var out: [Int: Int] = [:]
        var shared: [(shape: FPGSShape, pose: Transform, friction: Float, restitution: Float)] = []
        for s in plan.statics where worldCount == 1 || s.world < 0 || s.world == 0 {
            out[s.sceneShape] = shared.count
            shared.append((s.shape, s.pose, s.friction, s.restitution))
        }
        // Copies in other worlds: the shared static with the same geometry, pose and material.
        for s in plan.statics where worldCount > 1 && s.world > 0 {
            out[s.sceneShape] = shared.firstIndex { $0.shape == s.shape && $0.pose == s.pose
                && $0.friction == s.friction && $0.restitution == s.restitution }
        }
        return out
    }

    mutating func applyStatics(_ plan: ShapePlan, worldCount: Int, model: inout FPGSModel) throws {
        // Ground: one plane, global or identical in every world.
        if let g = plan.grounds.first {
            for other in plan.grounds.dropFirst() where other.friction != g.friction || other.restitution != g.restitution {
                try report(.plane, "shapes[\(other.sceneShape)]", "several ground planes with different materials; FPGS has one analytic ground")
            }
            if worldCount > 1 {
                let worlds = Set(plan.grounds.map(\.world))
                if !worlds.contains(-1) && worlds != Set(0..<worldCount) {
                    throw fail(.worlds, "shapes[\(g.sceneShape)]", "a ground plane present in some worlds only")
                }
            } else if plan.grounds.count > 1 {
                try report(.plane, "shapes[\(plan.grounds[1].sceneShape)]", "several ground planes; FPGS has one analytic ground")
            }
            model.groundEnabled = true
            model.groundFriction = g.friction
            model.groundRestitution = g.restitution
            model.groundAngularFriction = plan.angular[g.sceneShape] ?? .zero
        } else {
            model.groundEnabled = false
        }
        // Static shapes: global ones plus world 0's; every other world must have identical copies.
        let index = staticIndices(plan, worldCount: worldCount)
        for s in plan.statics where worldCount > 1 && s.world > 0 && index[s.sceneShape] == nil {
            throw fail(.worlds, "shapes[\(s.sceneShape)]", "world \(s.world) has static geometry that world 0 does not have; FPGS static shapes are shared by every world")
        }
        if worldCount > 1 {
            for w in 1..<worldCount {
                let mine = Set(plan.statics.filter { $0.world == w }.compactMap { index[$0.sceneShape] })
                let base = Set(plan.statics.filter { $0.world == 0 }.compactMap { index[$0.sceneShape] })
                if mine != base {
                    throw fail(.worlds, "shapes", "world \(w)'s static geometry differs from world 0's; FPGS static shapes are shared by every world")
                }
            }
        }
        for s in plan.statics where worldCount == 1 || s.world < 0 || s.world == 0 {
            model.staticShapes.append(s.shape)
            model.staticPoses.append(s.pose)
            model.staticFriction.append(s.friction)
            model.staticRestitution.append(s.restitution)
            model.staticAngularFriction.append(plan.angular[s.sceneShape] ?? .zero)
        }
    }

    // MARK: initial velocities

    func initialJointVelocities() throws -> [Double] {
        if let qd = ext.jointQd {
            guard qd.count == joints.dofCount else {
                throw fail(.malformed, "joints.qd", "\(qd.count) entries, expected \(joints.dofCount)")
            }
            return qd
        }
        // Browser exports have no joint velocities: free roots take their body's twist (COM linear,
        // angular, world), which is Newton's free-joint qd for an identity parent anchor.
        var qd = [Double](repeating: 0, count: joints.dofCount)
        for j in 0..<joints.count where joints.kind(j) == .free && joints.parent[j] < 0 {
            let t = bodies.initialTwist(joints.child[j])
            let ds = joints.qdStart[j]
            for k in 0..<3 { qd[ds + k] = t.linear[k]; qd[ds + 3 + k] = t.angular[k] }
        }
        return qd
    }
}

/// Rows a contact pair can emit (8 points x 3 rows + a 6-row patch block), as FPGSWarmLayout.
enum FPGSWarmLayoutRows {
    static let perPair = 8 * 3 + 6
}

private extension Optional where Wrapped: Collection {
    var isNilOrEmpty: Bool { self?.isEmpty ?? true }
}

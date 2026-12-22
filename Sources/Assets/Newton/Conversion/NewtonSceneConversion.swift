// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Geometry
import Solver
import Scene

/// Converts a Newton scene folder (`Assets.SteelScene`, exported for steel-webgpu) into the
/// native `SceneDescription`: Newton's type codes, sentinels (`+-1e10` limits, `1e6` effort and
/// velocity limits), solver option names, the conformance exporter's extra keys and the
/// rendering-only data. Newton-specific features the description has no field for (contact
/// dimension, torsion radius, Steel algorithm switches, a drive mode that clamps only the explicit
/// part of a drive) are reported here with the compiler's `SceneFeature`s.
///
/// Newton's articulation ids are not needed: the compiler derives the trees from the joints
/// (articulation -1 marks a loop closure), so an articulation holding several world-rooted trees
/// (linkages) compiles as those trees.
///
/// Indices are kept: description body, joint and shape `i` is the folder's body, joint and shape
/// `i`, and the coordinate and dof layouts are Newton's, so `CompiledScene`'s maps read as Newton
/// `joint_q` / `joint_qd` / `body_q`.
public enum NewtonSceneConversion {
    /// Newton's "unlimited" position bound (`newton.core.types.MAXVAL`): |value| >= this is no limit.
    public static let unlimitedPositionBound = 1.0e10
    /// Steel's velocity-limit sentinel (`JOINT_VELOCITY_LIMIT_UNSET`): >= this or <= 0 is unlimited.
    public static let unlimitedVelocityBound = 1.0e6
    /// Newton's default per-body angular damping of free bodies (`steel:rigid_body_angular_damping`).
    public static let defaultAngularDamping = 0.05

    /// The description of `scene` and the Newton-level approximations made (lenient), or the first
    /// one as a `SceneCompileError` (strict). Triangle-mesh colliders without triangle data are
    /// recorded in `issues` in both modes (`SceneFeature.meshHull`), as one entry for the scene.
    public static func description(
        of scene: SteelScene, lenient: Bool = false, acceptsColoredSolveMode: Bool = false
    ) throws
        -> (description: SceneDescription, issues: [SceneCompileIssue])
    {
        var converter = NewtonSceneConverter(scene: scene, lenient: lenient, acceptsColoredSolveMode: acceptsColoredSolveMode)
        let description = try converter.convert()
        return (description, converter.issues)
    }
}

extension SceneCompiler {
    /// Compiles a Newton scene folder: `NewtonSceneConversion` then the native compiler, with the
    /// issues of both in `issues`.
    public static func compile(
        _ scene: SteelScene, options: SceneCompileOptions = SceneCompileOptions()
    ) throws
        -> CompiledScene
    {
        let (description, issues) = try NewtonSceneConversion.description(of: scene, lenient: options.lenient)
        var compiled = try compile(description, options: options)
        compiled.issues = issues + compiled.issues
        return compiled
    }

    /// Stand-in for Steel's unbounded depenetration speed, used by the solver-option mapping.
    public static let unboundedDepenetrationVelocity: Float = 1.0e6
}

/// Newton's names for the description's layout maps.
extension CompiledScene {
    public func newtonJointQ(_ state: SteelState) -> [Float] { jointQ(state) }
    public func newtonJointQd(_ state: SteelState) -> [Float] { jointQd(state) }
    public func newtonBodyStates(_ steel: [SteelBodyState]) -> [SceneBodyState] { bodyStates(steel) }
    public func write(
        newtonJointQ q: [Float], jointQd qd: [Float], into state: inout SteelState, worlds: Set<Int>? = nil
    ) {
        write(jointQ: q, jointQd: qd, into: &state, worlds: worlds)
    }
}

struct NewtonMeshSDFCache {
    private struct Key: Hashable {
        let meshIndex: Int
        let resolution: Int
        let paddingBits: UInt32
    }

    private var fields: [Key: MeshSDF] = [:]

    mutating func field(forShape index: Int, in scene: SteelScene) throws -> MeshSDF? {
        guard let meshIndex = scene.shapeMesh[index] else { return nil }
        let shape = scene.shapes[index]
        let resolution = shape.resolvedSDFResolution
        let rawPadding = Float(shape.resolvedSDFPadding)
        let padding = rawPadding == 0 ? Float(0) : rawPadding
        let key = Key(meshIndex: meshIndex, resolution: resolution, paddingBits: padding.bitPattern)
        if let cached = fields[key] { return cached }
        let mesh = scene.meshes[meshIndex]
        let soup = SurfaceMesh(
            vertices: mesh.vertices,
            normals: Array(repeating: .zero, count: mesh.vertices.count),
            triangles: mesh.triangles.map { (Int($0.x), Int($0.y), Int($0.z)) })
        // The reference grid: the mesh bounds grown by the padding, `resolution` cells across the
        // longest padded side, samples on the padded box faces.
        let field = try MeshSDF(mesh: soup, maxResolution: resolution, margin: padding)
        fields[key] = field
        return field
    }
}

struct NewtonSceneConverter {
    let scene: SteelScene
    let lenient: Bool
    let acceptsColoredSolveMode: Bool
    var issues: [SceneCompileIssue] = []
    var meshSDFs = NewtonMeshSDFCache()

    var doc: SceneDocument { scene.document }
    var joints: SceneJoints { scene.joints }
    var bodies: SceneBodies { scene.bodies }

    init(scene: SteelScene, lenient: Bool, acceptsColoredSolveMode: Bool = false) {
        self.acceptsColoredSolveMode = acceptsColoredSolveMode
        self.scene = scene
        self.lenient = lenient
    }

    mutating func report(_ feature: SceneFeature, _ location: String, _ detail: String) throws {
        let issue = SceneCompileIssue(feature, location, detail)
        if !lenient { throw SceneCompileError.unsupported(issue) }
        issues.append(issue)
    }

    func fail(_ feature: SceneFeature, _ location: String, _ detail: String) -> SceneCompileError {
        .unsupported(SceneCompileIssue(feature, location, detail))
    }

    /// Recorded in both modes: a substitution that changes the physics but that the importer cannot
    /// tell from an intended one, so strict mode must not reject it.
    mutating func note(_ feature: SceneFeature, _ location: String, _ detail: String) {
        issues.append(SceneCompileIssue(feature, location, detail))
    }

    mutating func convert() throws -> SceneDescription {
        var d = SceneDescription(name: doc.demo)
        d.gravity = doc.gravity.simd
        d.worldGravities = doc.worlds?.gravity?.map(\.simd) ?? []
        d.timing = .init(frameDuration: 1 / doc.fps, substeps: doc.substeps)
        let settings = try SceneCompiler.solverSettings(scene, dt: scene.substepDuration, acceptsColoredSolveMode: acceptsColoredSolveMode) { issue in
            try self.report(issue.feature, issue.location, issue.detail)
        }
        // Resolve an omitted response after world selection. Only some of a
        // folder's worlds may contain loops that need immediate response.
        let inferred = settings.solveMode == .colored && !scene.solver.hasExplicitResponse
        let response: SteelArticulatedContactResponse = settings.articulatedContactResponse == "propagation"
            ? .propagation : .immediate
        d.solver = .init(
            options: settings.options,
            articulatedContactResponse: inferred ? nil : response,
            solveMode: settings.solveMode
        )
        d.worldCount = try worldCount()
        d.importedEqualities = (doc.equalities ?? []).map {
            .init(hasProjection: $0.hasProjection(in: doc), enabled: $0.enabled, world: $0.world ?? 0)
        }
        d.bodies = convertBodies()
        d.joints = try (0..<joints.count).map { try convertJoint($0, settings: settings) }
        // Newton's legacy equality entries replace all joint-owned mimics on the
        // same follower, even if the legacy entry is disabled.
        for (i, m) in (doc.mimics ?? []).enumerated() {
            d.joints[m.follower].mimic = nil
            let follower = d.joints[m.follower].kind, leader = d.joints[m.leader].kind
            guard (follower == .revolute || follower == .prismatic),
                (leader == .revolute || leader == .prismatic)
            else {
                try report(.mimic, "mimics[\(i)]", "Newton equality mimics require revolute or prismatic joints")
                continue
            }
            d.mimicConstraints.append(
                .init(follower: m.follower, leader: m.leader, offset: m.c0, scale: m.c1, enabled: m.enabled))
        }
        d.shapes = try (0..<scene.shapes.count).map { try convertShape($0, settings: settings) }
        if let issue = scene.hullOnlyMeshIssue { note(issue.feature, issue.location, issue.detail) }
        d.excludedShapePairs = doc.filters.map { SceneDescription.ShapePair($0.a, $0.b) }
        d.actuators = doc.metalActuators ?? []
        applyRodAttachments(to: &d)
        d.visuals = try NewtonSceneVisuals.visuals(of: scene)
        d.camera = scene.rendering.document.camera.map { .init(eye: $0.eye.simd, target: $0.target.simd) }
        return d.resolvingPassthroughBodies()
    }

    func worldCount() throws -> Int {
        guard let w = doc.worlds, w.count > 1 else { return 1 }
        for j in 0..<joints.count {
            guard w.joint[j] == w.body[joints.child[j]] else {
                throw fail(.worlds, "worlds.joint[\(j)]", "joint and child body belong to different worlds")
            }
        }
        return w.count
    }

    func convertBodies() -> [SceneDescription.Body] {
        let worlds = (doc.worlds?.count ?? 1) > 1 ? doc.worlds?.body : nil
        let attached = Set((0..<joints.count).filter { joints.articulation[$0] >= 0 }.map { joints.child[$0] })
        var freeRoot = Set<Int>()
        for j in 0..<joints.count where joints.kind(j) == .free || joints.kind(j) == .distance {
            freeRoot.insert(joints.child[j])
        }
        return (0..<bodies.count).map { b in
            var body = SceneDescription.Body(
                name: element(bodies.label, b) ?? "body\(b)",
                mass: bodies.mass[b], inertia: bodies.inertia[b].m,
                centerOfMass: bodies.com[b].simd)
            body.world = worlds?[b] ?? 0
            if doc.worlds?.body[b] == -1 && doc.worlds?.gravity != nil { body.sourceGravity = doc.gravity.simd }
            if !attached.contains(b) {
                let twist = bodies.initialTwist(b)
                body.passthrough = (pose(bodies.q[b]), .init(linear: SIMD3<Float>(twist.linear), angular: SIMD3<Float>(twist.angular)))
            }
            body.affectedByGravity = bodies.hasGravity(b)
            body.kinematic = bodies.isKinematic(b)
            if freeRoot.contains(b) {
                body.angularDamping = element(bodies.angularDamping, b) ?? nil
                // Newton damps free roots only; on other bodies the value has no effect.
                body.linearDamping = element(bodies.linearDamping, b) ?? 0
            }
            body.maxLinearSpeed = element(bodies.maxLinearVelocity, b) ?? nil
            body.maxAngularSpeed = element(bodies.maxAngularVelocity, b) ?? nil
            body.maxDepenetrationSpeed = element(bodies.maxDepenetrationVelocity, b) ?? nil
            return body
        }
    }

    mutating func convertJoint(_ j: Int, settings: CompiledSolverSettings) throws -> SceneDescription.Joint {
        let kind: SceneDescription.Joint.Kind
        switch joints.kind(j) {
        case .prismatic: kind = .prismatic
        case .revolute: kind = .revolute
        case .ball: kind = .ball
        case .fixed: kind = .fixed
        case .free: kind = .free
        case .distance: kind = .distance
        case .d6, .cable:
            let n = joints.dofRange(j).count
            let dim = element(joints.dofDim, j) ?? SceneDofDim(linear: 0, angular: n)
            kind =
                joints.kind(j) == .d6
                ? .d6(linear: dim.linear, angular: dim.angular)
                : .cable(linear: dim.linear, angular: dim.angular)
        }
        var joint = SceneDescription.Joint(
            name: element(joints.label, j) ?? "joint\(j)", kind: kind,
            parent: joints.parent[j] >= 0 ? joints.parent[j] : nil, child: joints.child[j],
            parentFrame: pose(joints.xP[j]), childFrame: pose(joints.xC[j]))
        joint.isLoopClosure = joints.articulation[j] < 0
        joint.loopEnabled = element(joints.enabled, j) ?? true
        if !joint.isLoopClosure && !joint.loopEnabled {
            throw fail(.jointType, "joints.enabled[\(j)]", "Steel supports disabling only loop-closing joints")
        }
        if !joint.isLoopClosure { joint.sourceArticulation = joints.articulation[j] }
        joint.position = Array(joints.q[joints.coordRange(j)])
        if case let .cable(linear, _) = kind {
            if let rest = joints.restQ, rest.count == joints.q.count {
                joint.restPosition = Array(rest[joints.coordRange(j)])
            } else if doc.cables != nil, let pos = joint.position, pos.count >= 4 {
                // Exports with `cables` and no `rest_q` treat the initial joint rotation as the
                // cable's stress-free rest shape (matching `steel-webgpu` `compileRodTree`).
                let rot = Array(pos.suffix(4))
                joint.restPosition = linear > 0 ? [0, 0, 0] + rot : rot
            }
            joint.dahlEpsMax = element(joints.dahlEpsMax, j) ?? 0
            joint.dahlTau = element(joints.dahlTau, j) ?? 0
        }
        joint.velocity = initialVelocity(j)
        if let (leader, c) = joints.mimic(of: j) { joint.mimic = .init(leader: leader, offset: c.c0, scale: c.c1) }
        let scalar =
            kind == .revolute || kind == .prismatic || kind == .d6(linear: 1, angular: 0)
            || kind == .d6(linear: 0, angular: 1)
        joint.dofs = joints.dofRange(j).enumerated().map { k, sd in
            var dof = SceneDescription.Dof(axis: joints.axis[sd].simd)
            dof.armature = joints.armature[sd]
            dof.passiveStiffness = joints.springStiffness(dof: sd)
            dof.springReference = joints.springRef(dof: sd)
            dof.passiveDamping = joints.passiveDamping(dof: sd)
            dof.friction = settings.jointFriction ? joints.friction[sd] : 0
            dof.frictionLoadCoefficient = settings.jointFriction ? joints.frictionLoadCoefficient(dof: sd) : 0
            let ke = joints.ke[sd], kd = joints.kd[sd]
            if case .cable = kind {
                // Newton stores rod material stiffness/damping in joint_target_ke / joint_target_kd
                // without enabling drive rows (actuator_mode = NONE).
                dof.passiveStiffness = max(dof.passiveStiffness, ke)
                dof.passiveDamping = max(dof.passiveDamping, kd)
                return dof
            }
            let driven = ke > 0 || kd > 0
            if scalar || driven {
                var drive = SceneDescription.Drive(
                    stiffness: ke, damping: kd,
                    targetPosition: joints.targetQ?[joints.qStart[j] + k] ?? joints.q[joints.qStart[j] + k],
                    targetVelocity: joints.targetQd(dof: sd))
                let effort = joints.effort[sd], maximum = Double(Float.greatestFiniteMagnitude)
                let finiteBound = effort > 0 && effort.isFinite ? min(effort, maximum) : nil
                if settings.driveMode == "rows" {
                    drive.maxForce = finiteBound ?? maximum
                } else {
                    drive.maxForce = finiteBound
                    drive.clampsExplicitEffort = true
                }
                dof.drive = drive
            }
            if settings.jointLimits || (kind == .distance && k == 0) {
                let lower = joints.lower[sd], upper = joints.upper[sd]
                let radial = kind == .distance && k == 0
                if abs(lower) < NewtonSceneConversion.unlimitedPositionBound && (!radial || lower >= 0) {
                    dof.lower = lower
                }
                if abs(upper) < NewtonSceneConversion.unlimitedPositionBound && (!radial || upper >= 0) {
                    dof.upper = upper
                }
            }
            let v = joints.velLimit[sd]
            if settings.jointVelocityLimits && v > 0 && v < NewtonSceneConversion.unlimitedVelocityBound {
                dof.velocityLimit = v
            }
            return dof
        }
        return joint
    }

    /// An older export may supply only the body's world COM twist. Newton stores free
    /// generalized velocities in the parent attachment's axes.
    func initialVelocity(_ j: Int) -> [Double] {
        let range = joints.dofRange(j)
        if let qd = joints.qd, qd.count == joints.dofCount { return Array(qd[range]) }
        if joints.kind(j) == .free && joints.parent[j] < 0 {
            let twist = bodies.initialTwist(joints.child[j]), axes = pose(joints.xP[j]).rotation.inverse
            let linear = axes.act(twist.linear), angular = axes.act(twist.angular)
            return [linear.x, linear.y, linear.z, angular.x, angular.y, angular.z]
        }
        return [Double](repeating: 0, count: range.count)
    }

    mutating func convertShape(_ i: Int, settings: CompiledSolverSettings) throws -> SceneDescription.Shape {
        let s = scene.shapes[i]
        let loc = "shapes[\(i)]"
        // Steel's free-rigid angular friction (steel:condim, MuJoCo's 3/4/6): torsional from 4,
        // rolling from 6.
        let condim = s.resolvedCondim
        if ![3, 4, 6].contains(condim) {
            try report(.contactMaterial, "\(loc).condim", "steel:condim must be 3, 4 or 6, got \(condim)")
        }
        if let worlds = doc.worlds, worlds.count > 1, s.body >= 0, s.resolvedWorld != worlds.body[s.body] {
            throw fail(
                .worlds, "\(loc).world",
                "shape world \(s.resolvedWorld) differs from its body's world \(worlds.body[s.body])")
        }
        let authored = s.restitution ?? 0
        let restitution = settings.restitution && authored.isFinite ? min(max(authored, 0), 1) : 0
        var shape = SceneDescription.Shape(
            name: s.label ?? "shape\(i)", body: s.body >= 0 ? s.body : nil, pose: pose(s.xf),
            geometry: try geometry(i),
            material: .init(friction: s.mu, restitution: restitution))
        shape.material.contactDimension = condim
        shape.material.torsionalFriction = s.muTorsional ?? 0
        shape.material.rollingFriction = s.muRolling ?? 0
        shape.material.contactStiffness = s.ke ?? 0
        shape.material.contactDamping = s.kd ?? 0
        shape.hullRepresentsPrimitive = s.geoType != .mesh && s.geoType != .convexMesh
        shape.gap = s.resolvedGap
        shape.surfaceMargin = s.margin ?? 0
        shape.adhesion = s.adhesion ?? 0
        shape.minTorsionalPatchRadius = s.torsionRadius ?? 0
        shape.collisionGroup = s.resolvedGroup
        shape.world = s.body < 0 && s.resolvedWorld >= 0 ? s.resolvedWorld : nil
        // Newton marks the shapes it draws (VISIBLE). Exports without the flag leave a body's shapes
        // hidden under its visuals, as steel-webgpu's viewer does; an explicit flag always wins.
        let styles = scene.rendering.document.shapeStyles
        let hasVisuals = s.body >= 0 && scene.rendering.document.visuals.contains { $0.body == s.body }
        shape.visible = !hasVisuals
        if styles.indices.contains(i) {
            shape.object = styles[i].object
            shape.color = styles[i].color?.simd
            shape.visible = styles[i].visible ?? !hasVisuals
        }
        return shape
    }

    /// Spheres and capsules from their analytic form, boxes from their extents (exported or the
    /// centred hull's bounds), triangle meshes with `mesh` data as cooked `MeshSDF`, and everything
    /// else as the exported hull. A triangle mesh without `mesh` data collides as its hull, which
    /// `SteelScene.hullOnlyMeshIssue` reports.
    mutating func geometry(_ i: Int) throws -> SceneDescription.Geometry {
        let s = scene.shapes[i]
        let loc = "shapes[\(i)]"
        if let h = s.planeHalfExtents { return .rectangularPlane(halfExtents: h) }
        if s.isPlane { return .plane }
        guard let geo = s.geoType else { throw fail(.malformed, "\(loc).type", "unknown geometry type \(s.type)") }
        let hull = scene.hull(ofShape: i)
        switch geo {
        case .heightField: throw fail(.shapeType, loc, "heightfields are not supported")
        case .sphere:
            if let r = s.prim?.r { return .sphere(radius: r) }
            if let hull, let r = hull.vertices.map({ simd_length($0) }).max() { return .sphere(radius: Double(r)) }
            throw fail(.malformed, loc, "sphere without radius")
        case .cylinder, .cone, .ellipsoid:
            guard let v = scene.curvedScale(ofShape: i) else { throw fail(.malformed, loc, "missing curved shape dimensions") }
            if geo == .ellipsoid { return .ellipsoid(radii: v) }
            return geo == .cone ? .cone(radius: v.x, halfLength: v.y) : .cylinder(radius: v.x, halfLength: v.y, barrelRadius: v.z)
        case .capsule:
            guard let p = s.prim, p.kind == 2 else {
                throw fail(.malformed, "\(loc).prim", "capsule without its analytic form")
            }
            return .capsule(radius: p.r, halfLength: p.h)
        case .box:
            if let b = s.box { return .box(halfExtents: b.simd) }
            if let half = hull.flatMap(centeredHalfExtents) { return .box(halfExtents: half) }
            fallthrough
        case .mesh:
            if geo == .mesh, scene.shapeMesh[i] != nil {
                do {
                    if let field = try meshSDFs.field(forShape: i, in: scene) {
                        return .meshSDF(field)
                    }
                } catch {
                    throw fail(.malformed, "\(loc).mesh", "could not cook collision mesh SDF: \(error)")
                }
            }
            fallthrough
        default:
            guard let hull else { throw fail(.malformed, loc, "a non-plane shape without a hull") }
            return .convexHull(hull)
        }
    }

    func centeredHalfExtents(_ hull: SceneConvexHull) -> SIMD3<Double>? {
        guard !hull.vertices.isEmpty else { return nil }
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
        for v in hull.vertices {
            lo = simd_min(lo, v)
            hi = simd_max(hi, v)
        }
        guard simd_length(lo + hi) <= 1e-5 * max(simd_length(hi - lo), 1) else { return nil }
        return SIMD3<Double>(0.5 * (hi - lo))
    }

    func pose(_ x: SceneTransform) -> ScenePose {
        ScenePose(
            position: x.position,
            rotation: simd_quatd(ix: x.rotation.x, iy: x.rotation.y, iz: x.rotation.z, r: x.rotation.w))
    }

    func quat(_ values: [Double]?) -> simd_quatd? {
        guard let values, values.count == 4 else { return nil }
        let q = simd_quatd(ix: values[0], iy: values[1], iz: values[2], r: values[3])
        return simd_length(q.vector) > 1e-12 ? q.normalized : nil
    }

    /// Converts exported `rod_anchors`, `rod_clamps`, and VBD-style zero-mass pinned cable bodies
    /// into native `SceneDescription` fixed/revolute joints and weld loop closures so both
    /// `SteelMetalRodTree` and CPU/colored solvers simulate them accurately.
    func applyRodAttachments(to d: inout SceneDescription) {
        var cableBodies = Set<Int>()
        for joint in d.joints {
            if case .cable = joint.kind {
                if let p = joint.parent { cableBodies.insert(p) }
                cableBodies.insert(joint.child)
            }
        }
        guard !cableBodies.isEmpty else { return }

        var massSum = 0.0
        var ixSum = 0.0, iySum = 0.0, izSum = 0.0
        var dynCount = 0
        var zeroMassCableBodies: [Int] = []
        for b in cableBodies.sorted() where d.bodies.indices.contains(b) {
            let m = d.bodies[b].mass
            if m <= 0 {
                zeroMassCableBodies.append(b)
            } else if m < 1e5 {
                massSum += m
                ixSum += max(d.bodies[b].inertia[0], 1e-8)
                iySum += max(d.bodies[b].inertia[4], 1e-8)
                izSum += max(d.bodies[b].inertia[8], 1e-8)
                dynCount += 1
            }
        }
        let avgMass = dynCount > 0 ? massSum / Double(dynCount) : 0.02
        let avgIx = dynCount > 0 ? ixSum / Double(dynCount) : 1e-5
        let avgIy = dynCount > 0 ? iySum / Double(dynCount) : 1e-5
        let avgIz = dynCount > 0 ? izSum / Double(dynCount) : 1e-5
        var handled = Set<Int>()
        for anchor in doc.rodAnchors ?? [] {
            guard d.bodies.indices.contains(anchor.body),
                  let j = d.joints.firstIndex(where: { !$0.isLoopClosure && $0.child == anchor.body })
            else { continue }
            handled.insert(anchor.body)
            let bq = pose(bodies.q[anchor.body])
            let anchorPos = anchor.offset?.simd ?? anchor.pos?.simd
            let anchorRot = quat(anchor.quat)
            if anchor.anchorBody >= 0 && d.bodies.indices.contains(anchor.anchorBody) {
                let parentQ = pose(bodies.q[anchor.anchorBody])
                let rel = parentQ.inverse * bq
                let xp = ScenePose(position: anchorPos ?? rel.position, rotation: anchorRot ?? rel.rotation)
                var fixed = SceneDescription.Joint.fixed(
                    d.joints[j].name, parent: anchor.anchorBody, child: anchor.body,
                    parentFrame: xp, childFrame: .identity)
                fixed.sourceArticulation = d.joints.first {
                    !$0.isLoopClosure && $0.child == anchor.anchorBody
                }?.sourceArticulation
                d.joints[j] = fixed
            } else {
                let xp = ScenePose(position: anchorPos ?? bq.position, rotation: anchorRot ?? bq.rotation)
                let twistSign = anchor.twistSign ?? 0
                if abs(twistSign) > 0 {
                    var dof = SceneDescription.Dof(axis: SIMD3<Double>(0, 0, 1))
                    dof.armature = 1.0
                    dof.drive = SceneDescription.Drive(
                        stiffness: 1e6, damping: 1e3, targetPosition: 0, targetVelocity: 0, maxForce: 1e9)
                    var rev = SceneDescription.Joint(
                        name: "rod_anchor_twist_\(anchor.body)", kind: .revolute,
                        parent: nil, child: anchor.body, parentFrame: xp, childFrame: .identity, dofs: [dof])
                    rev.position = [0]
                    rev.velocity = [0]
                    rev.sourceArticulation = d.joints[j].sourceArticulation
                    d.joints[j] = rev
                } else {
                    var fixed = SceneDescription.Joint.fixed(
                        d.joints[j].name, parent: nil, child: anchor.body,
                        parentFrame: xp, childFrame: .identity)
                    fixed.sourceArticulation = d.joints[j].sourceArticulation
                    d.joints[j] = fixed
                }
            }
        }

        for clamp in doc.rodClamps ?? [] {
            guard d.bodies.indices.contains(clamp.body) else { continue }
            handled.insert(clamp.body)
            let bq = pose(bodies.q[clamp.body])
            let lockRot = clamp.lockRotation ?? true
            if let ab = clamp.anchorBody, ab >= 0, d.bodies.indices.contains(ab) {
                let parentQ = pose(bodies.q[ab])
                let childCom = bodies.com[clamp.body].simd
                let childComWorld = bq.position + bq.rotation.act(childCom)
                let relPos = parentQ.rotation.inverse.act(childComWorld - parentQ.position)
                let parentFrame = ScenePose(
                    position: clamp.offset?.simd ?? relPos,
                    rotation: quat(clamp.quat) ?? (parentQ.rotation.inverse * bq.rotation))
                let childFrame = ScenePose(position: childCom, rotation: simd_quatd(ix: 0, iy: 0, iz: 0, r: 1))
                let ballDofs = [
                    SceneDescription.Dof(axis: SIMD3<Double>(1, 0, 0)),
                    SceneDescription.Dof(axis: SIMD3<Double>(0, 1, 0)),
                    SceneDescription.Dof(axis: SIMD3<Double>(0, 0, 1)),
                ]
                var closure = lockRot
                    ? SceneDescription.Joint.fixed(
                        "rod_clamp_\(clamp.body)", parent: ab, child: clamp.body,
                        parentFrame: parentFrame, childFrame: childFrame)
                    : SceneDescription.Joint(
                        name: "rod_clamp_\(clamp.body)", kind: .ball,
                        parent: ab, child: clamp.body,
                        parentFrame: parentFrame, childFrame: childFrame, dofs: ballDofs)
                closure.isLoopClosure = true
                d.joints.append(closure)
            } else {
                let clampPose = ScenePose(position: clamp.pos?.simd ?? bq.position, rotation: quat(clamp.quat) ?? bq.rotation)
                let twistSign = clamp.twistSign ?? 0
                if abs(twistSign) > 0 {
                    let rotorIndex = d.bodies.count
                    var rotor = SceneDescription.Body(
                        name: "rod_clamp_rotor_\(clamp.body)",
                        mass: 1.0, inertia: [0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1])
                    rotor.world = d.bodies[clamp.body].world
                    rotor.affectedByGravity = false
                    rotor.visible = false
                    d.bodies.append(rotor)

                    var localAxis = SIMD3<Double>(0, 0, 1)
                    if let wa = clamp.twistAxis?.simd, simd_length(wa) > 1e-8 {
                        localAxis = simd_normalize(clampPose.rotation.inverse.act(wa))
                    }
                    var dof = SceneDescription.Dof(axis: localAxis)
                    dof.armature = 1.0
                    dof.drive = SceneDescription.Drive(
                        stiffness: 1e6, damping: 1e3, targetPosition: 0, targetVelocity: 0, maxForce: 1e9)
                    var rev = SceneDescription.Joint(
                        name: "rod_clamp_twist_\(clamp.body)", kind: .revolute,
                        parent: nil, child: rotorIndex, parentFrame: clampPose, childFrame: .identity, dofs: [dof])
                    rev.position = [0]
                    rev.velocity = [0]
                    d.joints.append(rev)

                    var weld = SceneDescription.Joint.fixed(
                        "rod_clamp_weld_\(clamp.body)", parent: rotorIndex, child: clamp.body,
                        parentFrame: .identity, childFrame: .identity)
                    weld.isLoopClosure = true
                    d.joints.append(weld)
                } else {
                    let ballDofs = [
                        SceneDescription.Dof(axis: SIMD3<Double>(1, 0, 0)),
                        SceneDescription.Dof(axis: SIMD3<Double>(0, 1, 0)),
                        SceneDescription.Dof(axis: SIMD3<Double>(0, 0, 1)),
                    ]
                    var closure = lockRot
                        ? SceneDescription.Joint.fixed(
                            "rod_clamp_\(clamp.body)", parent: nil, child: clamp.body,
                            parentFrame: clampPose, childFrame: .identity)
                        : SceneDescription.Joint(
                            name: "rod_clamp_\(clamp.body)", kind: .ball,
                            parent: nil, child: clamp.body,
                            parentFrame: clampPose, childFrame: ScenePose(position: bodies.com[clamp.body].simd, rotation: simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)),
                            dofs: ballDofs)
                    closure.isLoopClosure = true
                    d.joints.append(closure)
                }
            }
            if let compliance = clamp.compliance, compliance.isFinite, compliance >= 0 {
                d.solver.options.closureCompliance = min(d.solver.options.closureCompliance, Float(compliance))
            }
            d.solver.options.closureMaxRecoveryVelocity = max(d.solver.options.closureMaxRecoveryVelocity, 40.0)
        }

        // A held body carries the cable's average mass in place of an exporter's pin sentinel (zero, or 1e5 kg
        // and more): zero-mass bodies are all held, by name here or by the pin below. A heavy body that nothing
        // holds keeps its authored mass.
        for b in cableBodies where d.bodies.indices.contains(b) {
            let m = d.bodies[b].mass
            guard m <= 0 || (m >= 1e5 && handled.contains(b)) else { continue }
            d.bodies[b].mass = avgMass
            d.bodies[b].inertia = [avgIx, 0, 0, 0, avgIy, 0, 0, 0, avgIz]
        }

        // Pin any remaining VBD-style zero-mass cable bodies (e.g. Y-junction suspended tip) to the world.
        for b in zeroMassCableBodies where !handled.contains(b) {
            let bq = pose(bodies.q[b])
            if let j = d.joints.firstIndex(where: { !$0.isLoopClosure && $0.child == b && $0.parent == nil && $0.kind == .free }) {
                var fixed = SceneDescription.Joint.fixed(
                    d.joints[j].name, parent: nil, child: b, parentFrame: bq, childFrame: .identity)
                fixed.sourceArticulation = d.joints[j].sourceArticulation
                d.joints[j] = fixed
            } else {
                var weld = SceneDescription.Joint.fixed(
                    "rod_pin_\(b)", parent: nil, child: b, parentFrame: bq, childFrame: .identity)
                weld.isLoopClosure = true
                d.joints.append(weld)
                d.solver.options.closureCompliance = min(d.solver.options.closureCompliance, 1e-5)
            }
        }
    }
}

/// `array[index]` when the optional array has that index.
func element<T>(_ array: [T]?, _ index: Int) -> T? {
    guard let array, array.indices.contains(index) else { return nil }
    return array[index]
}

/// Newton's name for a description body state (`body_q` frame, COM velocity).
public typealias NewtonBodyState = SceneBodyState

extension SteelScene {
    /// The triangle-mesh shapes with a hull but no triangle data: they collide as the hull, which
    /// is convex where the reference engine's mesh may not be.
    func hullOnlyMeshShapes() -> [Int] {
        shapes.indices.filter { shapes[$0].geoType == .mesh && shapeMesh[$0] == nil && shapeHull[$0] != nil }
    }

    /// One `meshHull` issue naming every hull-only mesh shape, or nil when there is none. Both
    /// importers record it in strict and lenient mode alike: the data cannot tell a deliberately
    /// convex piece from a mesh whose triangles were lost.
    var hullOnlyMeshIssue: SceneCompileIssue? {
        let indices = hullOnlyMeshShapes()
        guard !indices.isEmpty else { return nil }
        let n = indices.count
        return SceneCompileIssue(
            .meshHull, "shapes",
            "\(n) mesh collider\(n == 1 ? " has" : "s have") no triangle data and collide\(n == 1 ? "s" : "") "
                + "as \(n == 1 ? "its convex hull" : "their convex hulls"), which fills holes and cavities: "
                + "shapes \(Self.indexRanges(indices))")
    }

    /// `[0, 3...7, 9]`: sorted indices with consecutive runs folded.
    static func indexRanges(_ indices: [Int]) -> String {
        var parts: [String] = []
        var k = 0
        while k < indices.count {
            var end = k
            while end + 1 < indices.count && indices[end + 1] == indices[end] + 1 { end += 1 }
            parts.append(end == k ? "\(indices[k])" : "\(indices[k])...\(indices[end])")
            k = end + 1
        }
        return "[" + parts.joined(separator: ", ") + "]"
    }
}

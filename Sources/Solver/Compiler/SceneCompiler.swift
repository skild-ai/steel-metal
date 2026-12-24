// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Collision
import Scene

/// Compiles a `SceneDescription` into the Steel solver model, and into the inputs of SteelCollision's
/// contact producer when the built-in narrow phase cannot represent the scene's collision geometry
/// (Documentation/Assets.md lists what is compiled and what is rejected).
public enum SceneCompiler {
    /// Compile heterogeneous local worlds as independently step-able regular solver models. Each
    /// model retains its own coordinate and contact layout. Use `compile` for a uniform GPU batch.
    public static func compileIndependentWorlds(
        _ description: SceneDescription, options: SceneCompileOptions = SceneCompileOptions()
    ) throws -> [CompiledScene] {
        guard description.worldCount > 0 else { throw SceneDescriptionError("worldCount", "must be at least 1") }
        return try (0..<description.worldCount).map { world in
            var options = options
            options.sourceWorld = world
            return try compile(description, options: options)
        }
    }

    /// Raw hulls retain their support vertices unless the caller chooses an approximation budget.
    public static let defaultMaxHullVertices = SceneCollider.maximumRawHullVertices

    /// Compiles `description`. When the result's `contacts` is not nil, the solver must take its
    /// contacts from SteelCollision's producer built from it (see `SceneContactSource`).
    ///
    /// Throws `SceneCompileError` naming the first unsupported feature (strict) or a feature with
    /// no approximation (both modes), and `.malformed` for a description that fails `validate()`.
    public static func compile(
        _ description: SceneDescription,
        options: SceneCompileOptions = SceneCompileOptions()
    ) throws -> CompiledScene {
        var source = description
        var preIssues: [SceneCompileIssue] = []
        if let world = options.sourceWorld, options.lenient {
            var localIndex = 0
            for i in source.importedEqualities.indices {
                let row = source.importedEqualities[i]
                let inWorld = row.world == world || row.world < 0
                if row.enabled && !row.hasProjection {
                    if inWorld {
                        preIssues.append(SceneCompileIssue(
                            .loopJoint, "equalities[\(localIndex)]",
                            "active equality has no Newton loop joint or mimic (lenient: left disabled)"))
                    }
                    source.importedEqualities[i].enabled = false
                }
                if inWorld { localIndex += 1 }
            }
        }
        let input = try options.sourceWorld.map { try source.localWorld($0) } ?? source
        var builder = CompileBuilder(description: input.resolvingPassthroughBodies(), options: options)
        builder.issues.append(contentsOf: preIssues)
        return try builder.build()
    }
}

/// One compilation: the description, the options, and the issues found so far.
struct CompileBuilder {
    var d: SceneDescription
    let options: SceneCompileOptions
    var lenient: Bool { options.lenient }
    var issues: [SceneCompileIssue] = []
    /// While not nil, `report` collects issues here instead of throwing or recording them (a dry run
    /// of the built-in shape plan, to decide between built-in contacts and the producer).
    var deferred: [SceneCompileIssue]?

    init(description: SceneDescription, options: SceneCompileOptions) {
        d = description
        self.options = options
    }

    /// Strict: throw. Lenient: record and continue with the documented approximation.
    mutating func report(_ feature: SceneFeature, _ location: String, _ detail: String) throws {
        let issue = SceneCompileIssue(feature, location, detail)
        if deferred != nil {
            deferred?.append(issue)
            return
        }
        if !lenient { throw SceneCompileError.unsupported(issue) }
        issues.append(issue)
    }

    /// Unrepresentable in either mode.
    func fail(_ feature: SceneFeature, _ location: String, _ detail: String) -> SceneCompileError {
        .unsupported(SceneCompileIssue(feature, location, detail))
    }

    func bodyWorld(_ b: Int) -> Int { d.bodies[b].world }

    /// World of a shape: its body's, or the static shape's own (-1 shared).
    func shapeWorld(_ s: SceneDescription.Shape) -> Int {
        if let b = s.body { return d.bodies[b].world }
        return s.world ?? -1
    }

    /// Per-world compilation result (replica-local indices).
    struct World {
        var articulations: [SteelArticulation] = []
        /// Local Steel body -> description body.
        var sceneBody: [Int] = []
        /// Local Steel joint -> description joint.
        var sceneJoint: [Int] = []
        /// Steel joint type and parent per local joint (for the topology comparison).
        var signature: [[Int32]] = []
        var closures: [SteelLoopClosure] = []
        var closureSignature: [[Int32]] = []
        var exclusions: Set<UInt64> = []
        var staticExclusions: Set<UInt64> = []
    }

    // MARK: build

    mutating func build() throws -> CompiledScene {
        // An importer lists every equality it read, converted or not. One that is active but has no
        // loop joint or mimic is unsupported: strict mode stops, lenient mode leaves it disabled.
        for (i, row) in d.importedEqualities.enumerated() where row.enabled && !row.hasProjection {
            try report(.loopJoint, "equalities[\(i)]", "active equality has no Newton loop joint or mimic (lenient: left disabled)")
            d.importedEqualities[i].enabled = false
        }
        do { try d.validate() } catch let error as SceneDescriptionError {
            throw fail(.malformed, error.path, error.message)
        }
        if let global = d.bodies.firstIndex(where: { $0.world < 0 }) {
            throw fail(.worlds, "bodies[\(global)]", "shared moving bodies require local-world compilation or a combined colored scene")
        }
        let worldCount = d.worldCount
        var solverOptions = d.solver.options
        let frames = d.bodies.map { BodyFrame(axes: PrincipalAxes(rowMajor: $0.inertia)) }
        let topology = try deriveTopology()

        let source = try contactSource(frames: frames)
        var plan = ShapePlan()
        var producerPlan: ProducerShapePlan?
        if source == .builtIn {
            plan = try planShapes(frames: frames)
        }

        var worlds = [World](repeating: World(), count: worldCount)
        for tree in topology.trees {
            try addArticulation(tree, to: &worlds[bodyWorld(d.joints[tree[0]].child)], frames: frames, plan: plan)
        }
        for j in topology.loops {
            try addLoopJoint(j, to: &worlds[bodyWorld(d.joints[j].child)], frames: frames)
        }
        for (w, world) in worlds.enumerated() where world.articulations.isEmpty {
            throw fail(.worlds, "worldCount", "world \(w) has no bodies")
        }
        if source == .producer {
            let p = try planProducerShapes(frames: frames, worlds: worlds)
            plan.margin = p.margin
            producerPlan = p
        }
        solverOptions.contactMargin = plan.margin
        for w in 0..<worldCount where source == .builtIn {
            try collisionFilters(&worlds[w], world: w, plan: plan)
        }
        if !options.allowHeterogeneousWorlds {
            for w in 1..<max(worldCount, 1) {
                if worlds[w].signature != worlds[0].signature || worlds[w].closureSignature != worlds[0].closureSignature {
                    throw fail(
                        .worlds, "worlds",
                        "world \(w) has a different articulation topology than world 0; Steel replicates one template")
                }
                if worlds[w].exclusions != worlds[0].exclusions || worlds[w].staticExclusions != worlds[0].staticExclusions
                {
                    throw fail(.worlds, "worlds", "world \(w) has different collision filters than world 0")
                }
            }
        }

        var model: SteelModel
        if options.allowHeterogeneousWorlds {
            model = SteelModel(
                worldArticulations: worlds.map(\.articulations),
                worldClosures: worlds.map(\.closures),
                gravity: SIMD3<Float>(d.gravity))
        } else {
            model = SteelModel(
                articulations: worlds[0].articulations, worlds: worldCount,
                gravity: SIMD3<Float>(d.gravity), closures: worlds[0].closures)
        }
        if !d.worldGravities.isEmpty { try model.setWorldGravity(d.worldGravities.map(SIMD3<Float>.init)) }
        writePerWorldValues(worlds, into: &model)
        if source == .builtIn {
            for (w, world) in worlds.enumerated() {
                let bBase = Int(model.worldBodyStart[w])
                for (i, b) in world.sceneBody.enumerated() {
                    guard let s = plan.bodyShape[b]?.sceneShape, d.shapes[s].material.contactDimension != nil else { continue }
                    model.builtinAngularMaterial[bBase + i] = d.shapes[s].material.angular
                }
            }
            model.bodyContactGaps = worlds.flatMap { world in
                world.sceneBody.map { body in plan.bodyShape[body].map { Float(d.shapes[$0.sceneShape].gap) } }
            }
        }
        if source == .builtIn, d.shapes.contains(where: { $0.minTorsionalPatchRadius != 0 }) {
            model.bodyTorsionRadius = worlds.flatMap { world in
                world.sceneBody.map { body in
                    Float(plan.bodyShape[body].map { d.shapes[$0.sceneShape].minTorsionalPatchRadius } ?? 0)
                }
            }
        }
        if source == .builtIn, d.shapes.contains(where: { $0.adhesion > 0 }) {
            model.bodyAdhesion = worlds.flatMap { world in
                world.sceneBody.map { body in
                    Float(plan.bodyShape[body].map { d.shapes[$0.sceneShape].adhesion } ?? 0)
                }
            }
        }

        // Coordinates, dofs and maps, from the description's joint arrays.
        let coordStarts = d.coordinateStarts, dofStarts = d.dofStarts
        var steelCoordOfSceneCoord = [Int](repeating: -1, count: coordStarts[d.joints.count])
        var steelDofOfSceneDof = [Int](repeating: -1, count: dofStarts[d.joints.count])
        var sceneJointOfSteelJoint = [Int](repeating: -1, count: model.jointCount)
        var sceneBodyOfSteelBody = [Int](repeating: -1, count: model.bodyCount)
        for (w, world) in worlds.enumerated() {
            let jBase = Int(model.worldJointStart[w])
            let bBase = Int(model.worldBodyStart[w])
            for (l, sj) in world.sceneJoint.enumerated() {
                let g = jBase + l
                sceneJointOfSteelJoint[g] = sj
                let joint = d.joints[sj]
                let cs = Int(model.jointQStart[g]), nc = Int(model.jointQStart[g + 1]) - cs
                let ds = Int(model.jointQdStart[g]), nd = Int(model.jointQdStart[g + 1]) - ds
                guard nc == joint.kind.coordinateCount, nd == joint.dofs.count else {
                    throw fail(
                        .malformed, "joints[\(sj)]",
                        "coordinate/dof count \(joint.kind.coordinateCount)/\(joint.dofs.count) does not match the compiled joint type"
                    )
                }
                let q = joint.position ?? joint.kind.neutralCoordinates
                let qd = joint.velocity ?? [Double](repeating: 0, count: nd)
                for k in 0..<nc {
                    steelCoordOfSceneCoord[coordStarts[sj] + k] = cs + k
                    model.initialQ[cs + k] = Float(q[k])
                }
                for k in 0..<nd {
                    steelDofOfSceneDof[dofStarts[sj] + k] = ds + k
                    model.initialQd[ds + k] = Float(qd[k])
                    model.armature[ds + k] = Float(joint.dofs[k].armature)
                }
                guard let type = SteelJointType(rawValue: model.jointType[g]) else {
                    throw fail(.malformed, "joints[\(sj)]", "unknown compiled joint type")
                }
                try writeDofs(of: sj, type: type, dofStart: ds, model: &model)
            }
            for (l, sb) in world.sceneBody.enumerated() { sceneBodyOfSteelBody[bBase + l] = sb }
        }
        var disabledRadii: [Int: Float] = [:]
        for shape in d.shapes where shape.collisionGroup == 0 {
            guard let body = shape.body else { continue }
            let reach = Float(simd_length(shape.pose.position) + shape.geometry.patchRadius)
            guard reach.isFinite else {
                throw fail(.malformed, "shapes", "collision-disabled shape bound must be representable")
            }
            disabledRadii[body] = max(disabledRadii[body, default: 0], reach)
        }
        if !disabledRadii.isEmpty {
            model.nonCollidingPatchRadii = sceneBodyOfSteelBody.map { disabledRadii[$0, default: 0] }
        }
        // Use the compiled coordinate maps so mimic rows follow articulation reordering.
        var mimicRowsByWorld = [[SceneDescription.MimicConstraint]](repeating: [], count: worldCount)
        for (j, joint) in d.joints.enumerated() {
            guard let mimic = joint.mimic else { continue }
            mimicRowsByWorld[bodyWorld(joint.child)].append(
                .init(follower: j, leader: mimic.leader, offset: mimic.offset, scale: mimic.scale))
        }
        for mimic in d.mimicConstraints {
            mimicRowsByWorld[bodyWorld(d.joints[mimic.follower].child)].append(mimic)
        }
        for entries in mimicRowsByWorld {
            try addMimicRows(
                entries, coordinates: steelCoordOfSceneCoord, dofs: steelDofOfSceneDof,
                coordinateStarts: coordStarts, dofStarts: dofStarts, to: &model)
        }
        let response = d.solver.response(hasClosures: !model.closureBodyA.isEmpty)
        let cablePropagation = response == .propagation && model.jointType.contains(SteelJointType.cable.rawValue)
        if d.solver.solveMode == .serial || response == .immediate,
            let reason = model.serialOptionsUnsupportedReason(
                solverOptions, response: response, allowPropagationNesterov: cablePropagation)
        {
            try report(.solverOption, "solver", reason)
            if solverOptions.nesterovMomentum && response != .immediate && !cablePropagation {
                solverOptions.nesterovMomentum = false
            }
            if solverOptions.propagationInterval < 1 || solverOptions.propagationInterval > Int(UInt32.max) {
                solverOptions.propagationInterval = min(max(solverOptions.propagationInterval, 1), Int(UInt32.max))
            }
            if solverOptions.propagationInterval > 1 && response != .propagation {
                solverOptions.propagationInterval = 1
            }
        }
        if options.allowHeterogeneousWorlds && !model.isUniformWorldLayout {
            var globalExcl = Set<UInt64>()
            var globalStaticExcl = Set<UInt64>()
            for (w, world) in worlds.enumerated() {
                let base = UInt64(model.worldBodyStart[w])
                for pair in world.exclusions {
                    let lo = (pair >> 32) + base, hi = (pair & 0xFFFF_FFFF) + base
                    globalExcl.insert((min(lo, hi) << 32) | max(lo, hi))
                }
                for pair in world.staticExclusions {
                    let b = (pair >> 32) + base, s = pair & 0xFFFF_FFFF
                    globalStaticExcl.insert((b << 32) | s)
                }
            }
            model.collisionExcluded = globalExcl
            model.collisionExcludedStatic = globalStaticExcl
            model.collisionExcludedIsGlobal = true
        } else {
            model.collisionExcluded = worlds[0].exclusions
            model.collisionExcludedStatic = worlds[0].staticExclusions
        }
        var steelBodyOfSceneBody = [Int](repeating: -1, count: d.bodies.count)
        for (g, sb) in sceneBodyOfSteelBody.enumerated() {
            steelBodyOfSceneBody[sb] = g
            if let state = d.bodies[sb].passthrough { model.passthroughTwists[g] = state.twist }
        }

        if d.bodies.contains(where: { $0.sourceGravity != nil }) {
            model.articulationGravities = model.articulationWorld.indices.map { art in
                let root = Int(model.jointChild[Int(model.articulationJointStart[art])])
                let local = Int(model.articulationWorld[art])
                let uniform = d.worldGravities.isEmpty ? d.gravity : d.worldGravities[local]
                return SIMD3<Float>(d.bodies[sceneBodyOfSteelBody[root]].sourceGravity ?? uniform)
            }
        }

        var contacts: RigidContactBinding?
        if let producerPlan {
            model.groundEnabled = false
            contacts = try contactBinding(
                producerPlan, localBodies: worlds[0].sceneBody,
                steelBodyOfSceneBody: steelBodyOfSceneBody,
                options: solverOptions, model: &model)
        } else {
            model.contactShapeOfBody = worlds[0].sceneBody.map { b in
                plan.bodyShape[b].map { Int32($0.sceneShape) } ?? -1
            }
            try applyStatics(plan, model: &model)
        }
        model.authoredAngularDamping = 0  // free roots only, through SteelOptions.angularDamping
        model.authoredLinearDamping = 0

        var worldOfCoord = [Int](repeating: 0, count: steelCoordOfSceneCoord.count)
        var worldOfDof = [Int](repeating: 0, count: steelDofOfSceneDof.count)
        var quats: [Int] = [], closureCoordinates: [Int: Float] = [:], closureRates: [Int: Float] = [:]
        for (j, joint) in d.joints.enumerated() {
            let w = bodyWorld(joint.child)
            if joint.isLoopClosure {
                for (k, value) in (joint.position ?? joint.kind.neutralCoordinates).enumerated() {
                    closureCoordinates[coordStarts[j] + k] = Float(value)
                }
                for (k, value) in (joint.velocity ?? []).enumerated() {
                    closureRates[dofStarts[j] + k] = Float(value)
                }
            }
            for c in coordStarts[j]..<coordStarts[j + 1] { worldOfCoord[c] = w }
            for k in dofStarts[j]..<dofStarts[j + 1] { worldOfDof[k] = w }
            switch joint.kind {
            case .ball: quats.append(coordStarts[j])
            case .free, .distance: quats.append(coordStarts[j] + 3)
            case let .cable(l, a) where a == 3: quats.append(coordStarts[j] + l)
            default: break
            }
        }

        let hasMeshSDF = producerPlan?.colliders.contains(where: { $0.meshSDF != nil }) ?? false
        let maxClosuresPerWorld = worlds.map(\.closures.count).max() ?? 0
        let capacity =
            producerPlan == nil
            ? Self.capacity(model: model, closuresPerWorld: maxClosuresPerWorld)
            : Self.producerCapacity(model: model, closuresPerWorld: maxClosuresPerWorld, hasMeshSDF: hasMeshSDF)
        return CompiledScene(
            model: model, options: solverOptions, solveMode: d.solver.solveMode,
            articulatedContactResponse: response,
            initialState: SteelState(model: model), dt: d.timing.stepDuration, substeps: d.timing.substeps,
            worldCount: worldCount, capacity: capacity, issues: issues,
            sceneBodyOfSteelBody: sceneBodyOfSteelBody, steelBodyOfSceneBody: steelBodyOfSceneBody,
            sceneJointOfSteelJoint: sceneJointOfSteelJoint,
            steelCoordOfSceneCoord: steelCoordOfSceneCoord, steelDofOfSceneDof: steelDofOfSceneDof,
            closureCoordinates: closureCoordinates, closureRates: closureRates,
            worldOfSceneCoord: worldOfCoord, worldOfSceneDof: worldOfDof, sceneQuaternionStarts: quats,
            principalRotation: sceneBodyOfSteelBody.map { frames[$0].rotationFloat }, contacts: contacts,
            jointNames: d.joints.map(\.name), bodyNames: d.bodies.map(\.name),
            sceneDofStarts: dofStarts, steelCom: model.bodyCom)
    }

    /// Joint frames, axes and body values of every world (worlds may differ in all but topology,
    /// or even in topology when `allowHeterogeneousWorlds` is set).
    func writePerWorldValues(_ worlds: [World], into model: inout SteelModel)
    {
        for (w, world) in worlds.enumerated() {
            let jBase = Int(model.worldJointStart[w])
            let bBase = Int(model.worldBodyStart[w])
            let cBase = Int(model.closureWorldStart[w])
            var localJoint = 0
            var localBody = 0
            for art in world.articulations {
                for joint in art.joints {
                    let g = jBase + localJoint
                    // Description coordinates are relative to the joint, including a world-rooted
                    // free joint. Its parent frame remains independent of its initial coordinates.
                    model.jointXp[g] = joint.parentAnchor
                    model.jointXc[g] = joint.childAnchor
                    model.jointAxis[g] = simd_normalize(joint.axis)
                    if joint.type == .d6 {
                        let start = Int(model.jointQdStart[g])
                        for (k, axis) in joint.d6Axes.enumerated() {
                            model.jointDofAxis[start + k] = simd_normalize(axis)
                        }
                    }
                    if joint.type == .cable {
                        model.jointRestQ[g] = joint.restRotation.normalized
                        model.jointDahlEpsMax[g] = joint.dahlEpsMax
                        model.jointDahlTau[g] = joint.dahlTau
                    }
                    localJoint += 1
                }
                for body in art.bodies {
                    let g = bBase + localBody
                    model.bodyMass[g] = body.mass
                    model.bodyInertia[g] = body.inertia
                    model.bodyCom[g] = body.com
                    model.bodyShape[g] = body.shape
                    model.bodyFriction[g] = body.friction
                    model.bodyRestitution[g] = body.restitution
                    model.bodyAngularFriction[g] = SIMD2(body.torsionalFriction, body.rollingFriction)
                    model.bodyGravityScale[g] = body.gravityScale
                    model.bodyMotionParameters[g] = SIMD4(
                        body.angularDamping, body.linearDamping, body.maxDepenetrationSpeed, body.kinematic ? 1 : 0)
                    model.bodySpeedLimits[g] = SIMD2(body.maxLinearSpeed, body.maxAngularSpeed)
                    localBody += 1
                }
            }
            for (c, closure) in world.closures.enumerated() {
                let g = cBase + c
                model.closureRA[g] = closure.rA
                model.closureRB[g] = closure.rB
                model.closureRestRotation[g] = closure.restRotation
                model.closureHingeAxisA[g] = closure.hingeAxes?.parent ?? .zero
                model.closureHingeAxisB[g] = closure.hingeAxes?.child ?? .zero
                model.closureArmature[g] = closure.armature
                model.closureDamping[g] = closure.passiveDamping
                model.closureEnabled[g] = closure.enabled
            }
        }
    }
}

/// Rows a contact pair can emit (8 points x 3 rows + a 6-row patch block), as SteelWarmLayout.
enum SteelWarmLayoutRows {
    static let perPair = 8 * 3 + 6
}

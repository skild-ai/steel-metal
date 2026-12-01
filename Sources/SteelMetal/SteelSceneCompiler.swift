// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import SteelCore
import SteelCollision

public struct SteelSupportIssue: Sendable, Equatable {
    public enum Code: Sendable, Equatable {
        case unsupportedFeatures
        case perBodyGravity
        case authoredVelocity
        case jointSemantics
        case motorSemantics
    }

    public let code: Code
    public let message: String

    public init(_ code: Code, _ message: String) {
        self.code = code
        self.message = message
    }
}

public struct SteelSupportReport: Sendable, Equatable {
    public var errors: [SteelSupportIssue]
    public var warnings: [SteelSupportIssue]

    public var supported: Bool { errors.isEmpty }
    public var summary: String {
        let issues = errors.isEmpty ? warnings : errors
        let text = issues.prefix(3).map(\.message).joined(separator: "; ")
        return issues.count > 3 ? text + "; \(issues.count - 3) more issues" : text
    }

    public init(
        errors: [SteelSupportIssue] = [],
        warnings: [SteelSupportIssue] = []
    ) {
        self.errors = errors
        self.warnings = warnings
    }
}

/// Replica-local body mapping. Steel stores bodies articulation-first, so its
/// dense body index generally differs from the authored scene index.
public struct SteelBodyMap: Sendable, Equatable {
    public let sceneBodyOfSteelBody: [Int]
    public let steelBodyOfSceneBody: [Int: Int]

    public init(sceneBodyOfSteelBody: [Int]) {
        self.sceneBodyOfSteelBody = sceneBodyOfSteelBody
        steelBodyOfSceneBody = Dictionary(
            uniqueKeysWithValues:
                sceneBodyOfSteelBody.enumerated().map { ($0.element, $0.offset) })
    }
}

/// The sole production result of scene compilation. The model, initial
/// generalized state, renderer mapping, support report, and row capacity
/// all describe the same spanning-forest pass.
public struct SteelCompiledScene {
    public let model: SteelModel
    public let initialState: SteelState
    public let bodyMap: SteelBodyMap
    public let support: SteelSupportReport
    public let recommendedRowsPerWorld: Int
}

/// Compile a backend-agnostic `PhysicsScene` into an Steel model. This is the
/// Steel analogue of the AVBD GPU solver's scene upload: ONE authored scene,
/// two engines. Feature support is explicit — hosts ask `supports(scene:)`
/// before offering the backend for a scene.
public enum SteelSceneCompiler {

    /// Features the v1 Steel backend can honor.
    public static let supportedFeatures: SceneFeatures = [
        .rigidBodies, .hingeJoints, .sphericalJoints, .weldJoints,
        .restitution, .capsules, .tori, .convexHulls,
        .customStaticGeometry, .kinematicSurfaces,
    ]

    public static func supports(_ scene: PhysicsScene) -> Bool {
        supportReport(for: scene).supported
    }

    public static func supportReport(
        for scene: PhysicsScene,
        budget: TreeBudget = .metal
    ) -> SteelSupportReport {
        var errors: [SteelSupportIssue] = []
        let missing = scene.requiredFeatures.subtracting(supportedFeatures)
        if !missing.isEmpty {
            errors.append(
                SteelSupportIssue(
                    .unsupportedFeatures,
                    "scene requires unsupported features (raw: \(missing.rawValue))"))
        }

        var spinnerBodies = Set<Int>()
        for spinner in scene.spinners {
            guard scene.bodies.indices.contains(spinner.body),
                !scene.bodies[spinner.body].isDynamic,
                spinner.omega.isFinite, simd_length_squared(spinner.axis).isFinite,
                abs(simd_length_squared(spinner.axis) - 1) < 1e-4,
                spinnerBodies.insert(spinner.body).inserted
            else {
                errors.append(
                    SteelSupportIssue(
                        .unsupportedFeatures,
                        "spinner requires one finite rotation on a static body"))
                continue
            }
            if scene.joints.contains(where: {
                isConstraining($0) && ($0.bodyA == spinner.body || $0.bodyB == spinner.body)
            }) {
                errors.append(
                    SteelSupportIssue(
                        .jointSemantics,
                        "moving joint anchors on spinner body \(spinner.body) are not yet supported"))
            }
        }

        // Collider layout and collision-domain filtering belong to the
        // external contact producer. Steel maps every scene shape back to its
        // reduced-coordinate owner, so compound/offset shapes do not alter
        // the articulation model and must not be rejected here.
        for (index, body) in scene.bodies.enumerated()
        where body.isDynamic && (!body.gravityScale.isFinite || body.gravityScale < 0) {
            errors.append(
                SteelSupportIssue(
                    .perBodyGravity,
                    "dynamic body \(index) has invalid gravityScale \(body.gravityScale)"))
        }
        for (index, joint) in scene.joints.enumerated() {
            guard scene.bodies.indices.contains(joint.bodyB),
                joint.bodyA == -1 || scene.bodies.indices.contains(joint.bodyA)
            else {
                errors.append(
                    SteelSupportIssue(
                        .jointSemantics,
                        "joint \(index) references an invalid body"))
                continue
            }
            if let axis = joint.prismaticAxis,
                !axis.x.isFinite || !axis.y.isFinite || !axis.z.isFinite
                    || simd_length_squared(axis) <= 1e-12 || joint.hingeAxis != nil
            {
                errors.append(
                    SteelSupportIssue(
                        .jointSemantics,
                        "joint \(index) requires a finite, nonzero prismatic axis and no hinge axis"))
                continue
            }
            if let limits = joint.translationLimits,
                joint.prismaticAxis == nil || !limits.lowerBound.isFinite || !limits.upperBound.isFinite
            {
                errors.append(
                    SteelSupportIssue(
                        .jointSemantics,
                        "joint \(index) requires finite translation limits on a prismatic joint"))
                continue
            }
            if !joint.passiveDamping.isFinite || joint.passiveDamping < 0
                || (joint.passiveDamping > 0
                    && (joint.hingeAxis != nil || joint.prismaticAxis != nil
                        || joint.stiffnessAng != 0 || joint.stiffnessLin != .infinity))
            {
                errors.append(
                    SteelSupportIssue(
                        .jointSemantics,
                        "joint \(index) has invalid passive ball-joint damping"))
            }
            let hardLinear = joint.stiffnessLin == .infinity
            let hardAngular = joint.stiffnessAng == .infinity
            let marker =
                joint.stiffnessLin == 0 && joint.stiffnessAng == 0
                && joint.hingeAxis == nil && joint.prismaticAxis == nil
            let representable =
                marker
                || (hardLinear
                    && (joint.hingeAxis != nil || joint.prismaticAxis != nil
                        ? hardAngular
                        : (joint.stiffnessAng == 0 || hardAngular)))
            if !representable {
                errors.append(
                    SteelSupportIssue(
                        .jointSemantics,
                        "joint \(index) uses finite or partial stiffness not representable by a hard Steel tree/closure"
                    ))
            }
            if joint.motorTorque > 0
                && (joint.motorMode != .implicitPositionPD
                    || joint.motorRate != 0 || (joint.hingeAxis == nil && joint.prismaticAxis == nil))
            {
                errors.append(
                    SteelSupportIssue(
                        .motorSemantics,
                        "joint \(index) requires an implicit position motor on a hinge or slider with a fixed target"))
            }
        }
        guard errors.isEmpty else { return SteelSupportReport(errors: errors) }
        var normalized = scene
        normalized.joints = scene.joints.map { dynamicChildJoint(scene, $0) }
        for index in spanningForest(normalized, budget: budget).closures {
            if let feature = closureLimitation(normalized.joints[index]) {
                errors.append(
                    SteelSupportIssue(
                        .jointSemantics,
                        "joint \(index) cannot fit the articulation forest: loop closures cannot preserve \(feature)"))
            }
        }
        return SteelSupportReport(errors: errors)
    }

    /// A joint that constrains nothing (zero linear and angular stiffness)
    /// is a marker/damper, not a topology edge.
    static func isConstraining(_ joint: SceneJoint) -> Bool {
        joint.stiffnessLin > 0 || joint.stiffnessAng > 0 || joint.hingeAxis != nil || joint.prismaticAxis != nil
    }

    /// Featherstone requires the constrained child to be dynamic. Scene
    /// joints are physically symmetric and may be authored in either order,
    /// so reverse a dynamic-to-static joint before building topology. Flip a
    /// hinge axis while changing sides to preserve the authored coordinate
    /// sign, including its motor target and limits. Static-to-static joints
    /// constrain no solver state.
    static func dynamicChildJoint(
        _ scene: PhysicsScene,
        _ authored: SceneJoint
    ) -> SceneJoint {
        if scene.bodies[authored.bodyB].isDynamic { return authored }
        guard authored.bodyA >= 0,
            scene.bodies[authored.bodyA].isDynamic
        else { return authored }

        var reversed = authored
        reversed.bodyA = authored.bodyB
        reversed.bodyB = authored.bodyA
        reversed.rA = authored.rB
        reversed.rB = authored.rA
        if let axis = authored.hingeAxis {
            let worldAxis = scene.bodies[authored.bodyB].rotation.act(axis)
            reversed.hingeAxis = scene.bodies[authored.bodyA].rotation.inverse
                .act(-worldAxis)
        }
        if let axis = authored.prismaticAxis {
            let worldAxis = scene.bodies[authored.bodyA].rotation.act(axis)
            reversed.prismaticAxis = scene.bodies[authored.bodyB].rotation.inverse.act(-worldAxis)
        }
        return reversed
    }

    /// Joints anchored on STATIC bodies are world joints: Featherstone has
    /// no static-body notion, so the anchor folds into world space.
    static func normalizedParent(
        _ scene: PhysicsScene, _ joint: SceneJoint
    )
        -> (bodyA: Int, rA: F3)
    {
        guard joint.bodyA >= 0 else { return (-1, joint.rA) }
        let parent = scene.bodies[joint.bodyA]
        guard !parent.isDynamic else { return (joint.bodyA, joint.rA) }
        return (-1, parent.rotation.act(joint.rA) + parent.position)
    }

    /// Tree formation budgets. Reserve six DOFs and a joint for a possible free root.
    /// Keeping welds and joints in the tree enforces them directly during impact.
    public struct TreeBudget: Sendable {
        public var jointDofs: Int
        public var joints: Int
        fileprivate var compactCycles = false

        public init(jointDofs: Int, joints: Int) {
            self.jointDofs = jointDofs
            self.joints = joints
        }

        /// The static budget follows the topology's Int32 indices. At construction
        /// Metal also checks the selected device's factor and threadgroup storage.
        public static let maximumMetal = TreeBudget(
            jointDofs: Int(Int32.max) - 6, joints: Int(Int32.max) - 1)
        /// Synthesize compact trees inside closed mechanisms. An open chain keeps its full depth.
        public static let metal: TreeBudget = {
            var budget = maximumMetal
            budget.compactCycles = true
            return budget
        }()
        fileprivate static let compactMetal = TreeBudget(jointDofs: 64 - 6, joints: 32 - 1)
        public static let cpu = maximumMetal
    }
    /// Two distinct hard point coincidences between the same bodies leave
    /// exactly rotation about their common line. Use that minimal coordinate
    /// only when the edge joins the tree; loop/fracture semantics stay explicit.
    private static func pairedBallHinges(
        _ scene: PhysicsScene, order: [Int]
    )
        -> [Int: (other: Int, joint: SceneJoint)]
    {
        var groups: [SIMD2<Int>: [Int]] = [:]
        for j in scene.joints.indices {
            let c = scene.joints[j]
            guard c.bodyA != c.bodyB else { continue }
            groups[SIMD2(min(c.bodyA, c.bodyB), max(c.bodyA, c.bodyB)), default: []].append(j)
        }
        let rank = Dictionary(uniqueKeysWithValues: order.enumerated().map { ($0.element, $0.offset) })
        func eligible(_ j: SceneJoint) -> Bool {
            j.stiffnessLin == .infinity && j.stiffnessAng == 0
                && j.hingeAxis == nil && j.prismaticAxis == nil && j.translationLimits == nil
                && j.fracture == .infinity && j.motorTorque == 0 && j.limitLo >= j.limitHi
        }
        func rotation(_ body: Int) -> Quat {
            body < 0 ? Quat(real: 1, imag: .zero) : scene.bodies[body].rotation
        }
        var result: [Int: (other: Int, joint: SceneJoint)] = [:]
        for group in groups.values where group.count == 2 {
            let sorted = group.sorted { rank[$0]! < rank[$1]! }
            let first = scene.joints[sorted[0]], other = scene.joints[sorted[1]]
            guard eligible(first), eligible(other) else { continue }
            let sameOrder = first.bodyA == other.bodyA
            let deltaA = (sameOrder ? other.rA : other.rB) - first.rA
            let deltaB = (sameOrder ? other.rB : other.rA) - first.rB
            let lengthA = simd_length(deltaA), lengthB = simd_length(deltaB)
            guard min(lengthA, lengthB) > 1e-6 else { continue }
            let tolerance = 32 * Float.ulpOfOne * max(lengthA, lengthB)
            guard
                simd_length(
                    rotation(first.bodyA).act(deltaA)
                        - rotation(first.bodyB).act(deltaB)) <= tolerance
            else { continue }
            let armature = first.armature + other.armature
            guard armature.isFinite else { continue }
            var hinge = first
            hinge.hingeAxis = deltaB / lengthB  // SceneJoint's axis is child-local.
            hinge.stiffnessAng = .infinity
            hinge.armature = armature
            result[sorted[0]] = (sorted[1], hinge)
        }
        return result
    }

    /// Find connected mechanisms with a redundant edge before selecting a spanning tree.
    /// All static attachments of a component meet the same fixed world. A pair of point
    /// constraints that already represents a single hinge contributes just one edge.
    private static func cyclicBodies(
        _ scene: PhysicsScene, absorbed: Set<Int>
    ) -> Set<Int> {
        var neighbours = [[Int]](repeating: [], count: scene.bodies.count)
        var anchors = [Int](repeating: 0, count: scene.bodies.count)
        for (index, joint) in scene.joints.enumerated() where !absorbed.contains(index) && isConstraining(joint) {
            let child = joint.bodyB
            guard scene.bodies[child].isDynamic else { continue }
            let parent = normalizedParent(scene, joint).bodyA
            if parent < 0 {
                anchors[child] += 1
            } else {
                neighbours[parent].append(child)
                neighbours[child].append(parent)
            }
        }
        var visited = [Bool](repeating: false, count: scene.bodies.count)
        var cyclic = Set<Int>()
        for start in neighbours.indices where !visited[start] {
            var component = [start], cursor = 0, degree = 0, fixed = 0
            visited[start] = true
            while cursor < component.count {
                let body = component[cursor]
                cursor += 1
                degree += neighbours[body].count
                fixed += anchors[body]
                for next in neighbours[body] where !visited[next] {
                    visited[next] = true
                    component.append(next)
                }
            }
            if degree / 2 + max(0, fixed - 1) >= component.count {
                cyclic.formUnion(component)
            }
        }
        return cyclic
    }

    /// Split the scene's constraining joints into a spanning forest (tree
    /// joints, one inbound per body, acyclic, size-capped) and the
    /// remaining loop closures. Reserve tree slots for features that a
    /// closure cannot represent; authored order breaks ties deterministically.
    static func spanningForest(
        _ scene: PhysicsScene,
        budget: TreeBudget = .metal
    )
        -> (tree: [Int], closures: [Int], joints: [SceneJoint])
    {
        var selectedJoints = scene.joints
        var absorbed = Set<Int>()
        var tree: [Int] = []
        var closures: [Int] = []
        var parentOf = [Int: Int]()  // body → tree parent body
        var treeDofs = [Int: Int]()  // root body → Σ joint dofs
        var treeJoints = [Int: Int]()  // root body → joint count
        var usedCompactCut = false

        func rootOf(_ body: Int) -> Int {
            var cur = body
            var hops = 0
            while let p = parentOf[cur], p >= 0, hops <= scene.joints.count {
                cur = p
                hops += 1
            }
            return cur
        }
        func dofs(of joint: SceneJoint) -> Int {
            if joint.hingeAxis != nil || joint.prismaticAxis != nil { return 1 }
            return joint.stiffnessAng > 0 ? 0 : 3  // weld : ball
        }

        func treePriority(_ joint: SceneJoint) -> Int {
            if closureLimitation(joint) != nil { return 2 }
            // Rotor inertia is cheaper in the tree, but can be preserved
            // in a closure. It must not displace a tree-only hinge.
            return joint.stiffnessAng == 0 && joint.armature != 0 ? 1 : 0
        }
        let order = scene.joints.indices.sorted { a, b in
            let priorityA = treePriority(scene.joints[a])
            let priorityB = treePriority(scene.joints[b])
            return priorityA == priorityB ? a < b : priorityA > priorityB
        }
        let pairedHinges = pairedBallHinges(scene, order: order)
        let cyclic = budget.compactCycles
            ? cyclicBodies(scene, absorbed: Set(pairedHinges.values.map(\.other))) : []
        for j in order {
            if absorbed.contains(j) { continue }
            let joint = pairedHinges[j]?.joint ?? scene.joints[j]
            guard isConstraining(joint) else { continue }
            guard scene.bodies[joint.bodyB].isDynamic else { continue }
            // A Featherstone tree has immutable topology. Finite-strength
            // joints therefore stay outside it as bilateral closures; once
            // their solved wrench exceeds the authored threshold the solver
            // can disable them without rebuilding the articulation graph.
            if joint.fracture.isFinite {
                closures.append(j)
                continue
            }
            let (bodyA, _) = normalizedParent(scene, joint)
            let child = joint.bodyB
            if parentOf[child] != nil {
                closures.append(j)  // second inbound joint
                continue
            }
            if bodyA >= 0, rootOf(bodyA) == child {
                closures.append(j)  // cycle
                continue
            }
            let root = bodyA >= 0 ? rootOf(bodyA) : child
            let jd = dofs(of: joint)
            // The child may be the ROOT of its own already-built subtree
            // (chains authored child-first): admitting this joint MERGES the
            // trees, so the child's accumulated budget must fold into the
            // root's or merged trees silently exceed the selected block cap.
            let mergedDofs = root == child ? 0 : treeDofs[child, default: 0]
            let mergedJoints = root == child ? 0 : treeJoints[child, default: 0]
            let newDofs = treeDofs[root, default: 0] + jd + mergedDofs
            let newJoints = treeJoints[root, default: 0] + 1 + mergedJoints
            // Prefer the compact factors only where a loop already needs a bilateral solve.
            // A tree-only joint retains access to the hardware capacity.
            let compact = cyclic.contains(child) && closureLimitation(joint) == nil
            let tooLargeForCompact = compact && (newDofs > TreeBudget.compactMetal.jointDofs
                || newJoints > TreeBudget.compactMetal.joints)
            if tooLargeForCompact || newDofs > budget.jointDofs || newJoints > budget.joints {
                usedCompactCut = usedCompactCut || tooLargeForCompact
                closures.append(j)  // tree budget exhausted
                continue
            }
            parentOf[child] = bodyA
            treeDofs[root] = newDofs
            treeJoints[root] = newJoints
            if root != child {
                treeDofs[child] = nil
                treeJoints[child] = nil
            }
            if let pair = pairedHinges[j] {
                selectedJoints[j] = pair.joint
                absorbed.insert(pair.other)
            }
            tree.append(j)
        }
        // A lane owns an active articulation in the colored solve. Prefer larger trees
        // when compact cuts would make one lane revisit several coupled components.
        if usedCompactCut && treeJoints.count > ColoredStepCode.solveThreads {
            var expanded = budget
            expanded.compactCycles = false
            return spanningForest(scene, budget: expanded)
        }
        return (tree, closures, selectedJoints)
    }

    /// Ball closures preserve point coincidence and relative rotor inertia;
    /// weld closures preserve the authored relative orientation.
    private static func closureLimitation(_ joint: SceneJoint) -> String? {
        if joint.prismaticAxis != nil { return "prismatic axes, limits and drives" }
        if joint.hingeAxis != nil { return "hinge axes, limits and drives" }
        return nil
    }

    public enum CompileError: Error, CustomStringConvertible {
        case unsupported(SteelSupportReport)
        public var description: String {
            switch self {
            case .unsupported(let report):
                return report.summary
            }
        }
    }

    /// A joint that could not join the spanning forest, expressed as a
    /// bilateral point-coincidence constraint between two scene bodies
    /// (bodyA may be -1 = world). Weld closures additionally lock relative
    /// rotation.
    struct LoopClosure {
        var bodyA: Int
        var bodyB: Int
        var rA: F3
        var rB: F3
        var lockRotation: Bool
        var armature: Float
        var passiveDamping: Float = 0
        var restRotation: Quat
        var fracture: Float
        var fractureLinear: Bool
    }

    /// Compilation result carrying the Steel-global-body → scene-body map
    /// (render bridges need it: compilers reorder bodies tree-first).
    struct Compilation {
        var articulations: [SteelArticulation]
        var sceneBodyOf: [Int]
        var closures: [LoopClosure]
    }

    static func compilation(
        from scene: PhysicsScene,
        budget: TreeBudget = .metal
    )
        throws -> Compilation
    {
        let support = supportReport(for: scene, budget: budget)
        guard support.supported else { throw CompileError.unsupported(support) }
        return try compilationUnchecked(from: scene, budget: budget)
    }

    private static func compilationUnchecked(
        from scene: PhysicsScene,
        budget: TreeBudget
    )
        throws -> Compilation
    {
        var map: [Int] = []
        var closures: [LoopClosure] = []
        let arts = try articulations(
            from: scene, sceneBodyOf: &map,
            closures: &closures, budget: budget)
        return Compilation(
            articulations: arts, sceneBodyOf: map,
            closures: closures)
    }

    /// Build one articulation set from the scene's dynamic bodies + joints.
    /// Joint trees follow the scene's joint order (parents authored first);
    /// jointless dynamic bodies become free-rigid articulations. Static
    /// geometry must be the ground slab (validated by `requiredFeatures`).
    private static func articulations(
        from authoredScene: PhysicsScene,
        sceneBodyOf: inout [Int],
        closures: inout [LoopClosure],
        budget: TreeBudget = .metal
    )
        throws -> [SteelArticulation]
    {
        var scene = authoredScene
        scene.joints = authoredScene.joints.map {
            dynamicChildJoint(authoredScene, $0)
        }
        let forest = spanningForest(scene, budget: budget)
        scene.joints = forest.joints
        let treeSet = Set(forest.tree)
        // Redundant weld-cycle elimination: a closure whose two bodies are
        // already RIGIDLY connected through the tree (an all-weld path) adds
        // nothing — the tree locks their relative pose by construction — but
        // as a PGS row it visibly loses fights against demolition-scale
        // contact impulses. Drop it. (Cut cycles through BALL/HINGE paths
        // stay: those constrain real relative motion.)
        var treeParent = [Int: (parent: Int, weld: Bool)]()
        for j in forest.tree {
            let joint = scene.joints[j]
            let (bodyA, _) = normalizedParent(scene, joint)
            let weld = joint.hingeAxis == nil && joint.prismaticAxis == nil && joint.stiffnessAng > 0
            treeParent[joint.bodyB] = (bodyA, weld)
        }
        func weldChainToRoot(_ body: Int) -> [Int: Bool]? {
            // body → all-weld-so-far, walking up; nil entry break on non-weld.
            var chain: [Int: Bool] = [body: true]
            var cur = body
            var allWeld = true
            while let (p, weld) = treeParent[cur], p >= 0 {
                allWeld = allWeld && weld
                chain[p] = allWeld
                cur = p
            }
            return chain
        }
        func rigidlyConnected(_ a: Int, _ b: Int) -> Bool {
            guard a >= 0, b >= 0 else { return false }
            guard let chainA = weldChainToRoot(a),
                let chainB = weldChainToRoot(b)
            else { return false }
            // Common ancestor reachable from BOTH via all-weld paths.
            for (body, weldA) in chainA {
                if let weldB = chainB[body], weldA, weldB { return true }
            }
            return false
        }
        for j in forest.closures {
            let joint = scene.joints[j]
            let (bodyA, rA) = normalizedParent(scene, joint)
            let isWeld = joint.hingeAxis == nil && joint.prismaticAxis == nil && joint.stiffnessAng > 0
            if isWeld, rigidlyConnected(bodyA, joint.bodyB) { continue }
            let qA =
                bodyA >= 0
                ? scene.bodies[bodyA].rotation
                : Quat(real: 1, imag: .zero)
            let qB = scene.bodies[joint.bodyB].rotation
            closures.append(
                LoopClosure(
                    bodyA: bodyA, bodyB: joint.bodyB,
                    rA: rA, rB: joint.rB,
                    lockRotation: isWeld,
                    armature: isWeld ? 0 : joint.armature,
                    passiveDamping: joint.passiveDamping,
                    restRotation: (qA.inverse * qB).normalized,
                    fracture: joint.fracture,
                    fractureLinear: joint.fractureLinear))
        }

        func inertia(of body: SceneBody) -> (Float, F3) {
            if let m = body.mass, let d = body.diagonalInertia { return (m, d) }
            switch body.shape {
            case .sphere:
                let r = body.size.x / 2
                let m = max(body.density * 4 / 3 * .pi * r * r * r, 1e-6)
                let i = 0.4 * m * r * r
                return (m, F3(repeating: i))
            case .capsule:
                // Cylinder + hemispherical caps, axis local Z.
                let r = body.size.y
                let h = body.size.x
                let mc = body.density * .pi * r * r * h
                let ms = body.density * 4 / 3 * .pi * r * r * r
                let m = max(mc + ms, 1e-6)
                let iz = 0.5 * mc * r * r + 0.4 * ms * r * r
                let ix =
                    mc * (h * h / 12 + r * r / 4)
                    + ms * (0.4 * r * r + h * h / 4 + 3 / 8 * r * h)
                return (m, F3(ix, ix, iz))
            case .cylinder, .cone, .ellipsoid:
                let moments = body.shape.curvedMassProperties(size: SIMD3<Double>(body.size))
                return (Float(moments.volume) * body.density, F3(moments.inertia) * body.density)
            case .torus:
                let major = body.size.x
                let minor = body.size.y
                let m = max(
                    2 * .pi * .pi * major * minor * minor
                        * body.density, 1e-6)
                let diameter =
                    m
                    * (major * major / 2
                        + 5 * minor * minor / 8)
                let axis =
                    m
                    * (major * major
                        + 3 * minor * minor / 4)
                return (m, F3(diameter, diameter, axis))
            default:
                let m = max(body.density * body.size.x * body.size.y * body.size.z, 1e-6)
                let h = body.size / 2
                return (
                    m,
                    F3(
                        m / 12 * (4 * h.y * h.y + 4 * h.z * h.z),
                        m / 12 * (4 * h.x * h.x + 4 * h.z * h.z),
                        m / 12 * (4 * h.x * h.x + 4 * h.y * h.y))
                )
            }
        }
        func shape(_ kind: BodyShape, size: F3) -> SteelShape {
            switch kind {
            case .sphere: return .sphere(radius: size.x / 2)
            case .capsule:
                return .capsule(
                    radius: size.y,
                    halfLength: size.x / 2)
            case .box: return .box(size / 2)
            case .torus, .cylinder, .cone, .ellipsoid: return .none
            }
        }
        func steelBody(_ i: Int) -> SteelBody {
            let b = scene.bodies[i]
            precondition(
                b.isDynamic,
                "static scene body cannot become an Steel link")
            let (m, d) = inertia(of: b)
            let collider = scene.colliders.first {
                $0.body == i && $0.collisionEnabled
            }
            return SteelBody(
                mass: m, inertia: d, com: .zero,
                shape: collider.map { shape($0.shape, size: $0.size) }
                    ?? .none,
                friction: collider?.friction ?? b.friction,
                restitution: collider?.restitution ?? b.restitution,
                gravityScale: b.gravityScale)
        }

        var jointed = Set<Int>()
        var childJoints: [Int: [Int]] = [:]  // parent scene body → TREE joints
        var rootJoints: [Int] = []
        for (j, joint) in scene.joints.enumerated() where treeSet.contains(j) {
            jointed.insert(joint.bodyB)
            let (bodyA, _) = normalizedParent(scene, joint)
            if bodyA >= 0 {
                childJoints[bodyA, default: []].append(j)
            } else {
                rootJoints.append(j)
            }
        }

        var articulations: [SteelArticulation] = []

        func buildTree(rootBody: Int, rootJoint: Int?) {
            var bodies: [SteelBody] = []
            var joints: [SteelJoint] = []
            var localOf: [Int: Int32] = [:]

            func addBody(_ sceneBody: Int) -> Int32 {
                let l = Int32(bodies.count)
                localOf[sceneBody] = l
                bodies.append(steelBody(sceneBody))
                sceneBodyOf.append(sceneBody)
                return l
            }
            func jointFrom(_ j: Int, parentLocal: Int32, childLocal: Int32) -> SteelJoint {
                let joint = scene.joints[j]
                let (bodyA, rAn) = normalizedParent(scene, joint)
                let child = joint.bodyB
                let qc = scene.bodies[child].rotation
                let qp =
                    bodyA >= 0
                    ? scene.bodies[bodyA].rotation
                    : Quat(real: 1, imag: .zero)
                let rel = (qp.conjugate * qc).normalized
                if let axis = joint.prismaticAxis {
                    let parentAxis =
                        joint.bodyA >= 0 && bodyA < 0
                        ? scene.bodies[joint.bodyA].rotation.act(axis) : axis
                    let motorEnabled = joint.motorTorque > 0
                    return SteelJoint(
                        type: .prismatic, parent: parentLocal, child: childLocal,
                        parentAnchor: Transform(position: rAn, rotation: Quat(real: 1, imag: .zero)),
                        childAnchor: Transform(position: joint.rB, rotation: rel.conjugate.normalized),
                        axis: parentAxis, armature: joint.armature,
                        targetKe: motorEnabled ? joint.motorStiffness : 0,
                        targetKd: motorEnabled ? joint.motorDamping : 0,
                        targetPosition: motorEnabled ? joint.motorTarget : 0,
                        effortLimit: motorEnabled ? joint.motorTorque : .infinity,
                        limitLower: joint.translationLimits?.lowerBound ?? -.infinity,
                        limitUpper: joint.translationLimits?.upperBound ?? .infinity)
                }
                if let axis = joint.hingeAxis {
                    let motorEnabled = joint.motorTorque > 0
                    return SteelJoint(
                        type: .revolute, parent: parentLocal, child: childLocal,
                        parentAnchor: Transform(
                            position: rAn,
                            rotation: Quat(real: 1, imag: .zero)),
                        childAnchor: Transform(
                            position: joint.rB,
                            rotation: rel.conjugate.normalized),
                        axis: rel.act(axis),
                        armature: joint.armature,
                        targetKe: motorEnabled ? joint.motorStiffness : 0,
                        targetKd: motorEnabled ? joint.motorDamping : 0,
                        targetPosition: motorEnabled ? joint.motorTarget : 0,
                        effortLimit: joint.motorTorque > 0 ? joint.motorTorque : .infinity,
                        limitLower: joint.limitLo < joint.limitHi ? joint.limitLo : -.infinity,
                        limitUpper: joint.limitLo < joint.limitHi ? joint.limitHi : .infinity)
                }
                // Axis-less scene joints: stiffnessAng == 0 leaves rotation
                // free (a point/ball constraint — rope links); a stiff
                // angular term is a weld.
                return SteelJoint(
                    type: joint.stiffnessAng > 0 ? .fixed : .ball,
                    parent: parentLocal, child: childLocal,
                    parentAnchor: Transform(
                        position: rAn,
                        rotation: Quat(real: 1, imag: .zero)),
                    childAnchor: Transform(
                        position: joint.rB,
                        rotation: rel.conjugate.normalized),
                    armature: joint.armature, passiveDamping: joint.passiveDamping)
            }

            let rootLocal = addBody(rootBody)
            if let rj = rootJoint {
                joints.append(jointFrom(rj, parentLocal: -1, childLocal: rootLocal))
            } else {
                let b = scene.bodies[rootBody]
                joints.append(
                    SteelJoint(
                        type: .free, parent: -1, child: rootLocal,
                        parentAnchor: Transform(
                            position: b.position,
                            rotation: b.rotation)))
            }
            // Depth-first over authored joint order.
            var stack = childJoints[rootBody, default: []].reversed().map { $0 }
            while let j = stack.popLast() {
                let joint = scene.joints[j]
                let (bodyA, _) = normalizedParent(scene, joint)
                let parentLocal = localOf[bodyA]!
                let childLocal = addBody(joint.bodyB)
                joints.append(
                    jointFrom(
                        j, parentLocal: parentLocal,
                        childLocal: childLocal))
                stack.append(contentsOf: childJoints[joint.bodyB, default: []].reversed())
            }
            articulations.append(SteelArticulation(bodies: bodies, joints: joints))
        }

        // World-rooted trees first, then free trees, then free rigids —
        // deterministic authored order within each family.
        for j in rootJoints { buildTree(rootBody: scene.joints[j].bodyB, rootJoint: j) }
        for (i, body) in scene.bodies.enumerated()
        where body.isDynamic && !body.isParticle && !jointed.contains(i)
            && childJoints[i] == nil
        {
            buildTree(rootBody: i, rootJoint: nil)
        }
        // Free-based trees: a jointless dynamic body that PARENTS joints.
        for (i, body) in scene.bodies.enumerated()
        where body.isDynamic && !jointed.contains(i) && childJoints[i] != nil {
            buildTree(rootBody: i, rootJoint: nil)
        }
        return articulations
    }

    /// Compile exactly once for the selected backend budget. Every consumer
    /// receives data derived from this same forest and body ordering.
    public static func compile(
        from scene: PhysicsScene, worlds: Int = 1,
        gravity: F3 = F3(0, 0, -9.81),
        budget: TreeBudget = .metal
    )
        throws -> SteelCompiledScene
    {
        var support = supportReport(for: scene, budget: budget)
        guard support.supported else { throw CompileError.unsupported(support) }
        let compiled = try compilationUnchecked(from: scene, budget: budget)
        var model = makeModel(
            from: scene, compiled: compiled, worlds: worlds,
            gravity: gravity)

        let bodiesPerWorld = compiled.sceneBodyOf.count
        var velocityBodies = Set<Int>()
        for j in 0..<model.jointCount
        where model.jointParent[j] < 0
            && SteelJointType(rawValue: model.jointType[j]) == .free
        {
            let child = Int(model.jointChild[j])
            let local = child % max(bodiesPerWorld, 1)
            guard compiled.sceneBodyOf.indices.contains(local) else { continue }
            let sceneBody = compiled.sceneBodyOf[local]
            velocityBodies.insert(sceneBody)
            let velocity = scene.bodies[sceneBody].velocity
            let ds = Int(model.jointQdStart[j])
            model.initialQd[ds] = velocity.x
            model.initialQd[ds + 1] = velocity.y
            model.initialQd[ds + 2] = velocity.z
            let angularVelocity = scene.bodies[sceneBody].angularVelocity
            model.initialQd[ds + 3] = angularVelocity.x
            model.initialQd[ds + 4] = angularVelocity.y
            model.initialQd[ds + 5] = angularVelocity.z
        }
        for (index, body) in scene.bodies.enumerated()
        where body.isDynamic && simd_length(body.velocity) > 0
            && !velocityBodies.contains(index)
        {
            support.warnings.append(
                SteelSupportIssue(
                    .authoredVelocity,
                    "body \(index)'s authored linear velocity is not representable by its constrained root and was ignored"
                ))
        }
        for (index, body) in scene.bodies.enumerated()
        where body.isDynamic && simd_length(body.angularVelocity) > 0
            && !velocityBodies.contains(index)
        {
            support.warnings.append(
                SteelSupportIssue(
                    .authoredVelocity,
                    "body \(index)'s authored angular velocity is not representable by its constrained root and was ignored"
                ))
        }

        let closureRows = compiled.closures.reduce(0) {
            $0 + ($1.lockRotation || $1.armature > 0 || $1.passiveDamping > 0 ? 6 : 3)
        }
        // Keep the existing allowance for collisions that develop later. A packed starting
        // configuration can already have more face contacts than the per-body estimate.
        // Three rows encode a normal and its two tangent directions. Small scenes whose
        // entire pair graph fits in the allowance need no initial broad phase.
        let baseline = bodiesPerWorld * 60
        let colliders = scene.colliders.count
        var contactRows = baseline
        let rowsPerPoint = 3
        let rowsPerFacePair = rowsPerPoint * RigidContactCPUProducer.faceManifoldPoints
        if colliders * max(0, colliders - 1) / 2 * rowsPerFacePair > baseline,
            let producer = try? RigidContactCPUProducer(scene: scene)
        {
            contactRows = max(baseline, rowsPerPoint * producer.initialManifoldPointEstimate())
        }
        let recommendedRowsPerWorld = max(64, contactRows + closureRows)
        let state = SteelState(model: model)
        return SteelCompiledScene(
            model: model, initialState: state,
            bodyMap: SteelBodyMap(sceneBodyOfSteelBody: compiled.sceneBodyOf),
            support: support,
            recommendedRowsPerWorld: recommendedRowsPerWorld)
    }

    static func model(
        from scene: PhysicsScene, worlds: Int,
        gravity: F3 = F3(0, 0, -9.81),
        budget: TreeBudget = .metal
    ) throws -> SteelModel {
        try compile(
            from: scene, worlds: worlds, gravity: gravity,
            budget: budget
        ).model
    }

    private static func makeModel(
        from scene: PhysicsScene,
        compiled: Compilation, worlds: Int,
        gravity: F3
    ) -> SteelModel {
        func shape(_ kind: BodyShape, size: F3) -> SteelShape {
            switch kind {
            case .sphere: return .sphere(radius: size.x / 2)
            case .capsule:
                return .capsule(
                    radius: size.y,
                    halfLength: size.x / 2)
            case .box: return .box(size / 2)
            case .torus, .cylinder, .cone, .ellipsoid: return .none
            }
        }

        // Static colliders retain their authored pose and material. A single
        // horizontal box whose top is z=0 becomes the analytic ground plane;
        // without such a collider no implicit plane is generated.
        var ground: SceneCollider?
        var groundShape: Int32 = -1
        var staticShapes: [SteelShape] = []
        var staticPoses: [Transform] = []
        var staticFriction: [Float] = []
        var staticRestitution: [Float] = []
        var staticIndicesOfScene: [Int: [Int]] = [:]
        var contactShapeOfStatic: [Int32] = []
        for (colliderIndex, collider) in scene.colliders.enumerated()
        where collider.collisionEnabled {
            guard scene.bodies.indices.contains(collider.body) else { continue }
            let body = scene.bodies[collider.body]
            guard !body.isDynamic && !body.isParticle else { continue }
            let pose =
                Transform(position: body.position, rotation: body.rotation)
                * Transform(
                    position: collider.localPosition,
                    rotation: collider.localRotation)
            let horizontal =
                simd_length(pose.rotation.imag) < 1e-6
                && abs(abs(pose.rotation.real) - 1) < 1e-6
            let top = pose.position.z + collider.size.z / 2
            if ground == nil, collider.shape == .box, horizontal,
                abs(top) <= 1e-4
            {
                ground = collider
                groundShape = Int32(colliderIndex)
                continue
            }
            let index = staticShapes.count
            staticIndicesOfScene[collider.body, default: []].append(index)
            staticShapes.append(shape(collider.shape, size: collider.size))
            staticPoses.append(pose)
            staticFriction.append(collider.friction)
            staticRestitution.append(collider.restitution)
            contactShapeOfStatic.append(Int32(colliderIndex))
        }
        var localOfScene: [Int: Int32] = [:]
        for (local, sceneBody) in compiled.sceneBodyOf.enumerated() {
            localOfScene[sceneBody] = Int32(local)
        }
        let closures = compiled.closures.compactMap { c -> SteelLoopClosure? in
            guard let b = localOfScene[c.bodyB] else { return nil }
            let a: Int32
            if c.bodyA < 0 { a = -1 } else if let mapped = localOfScene[c.bodyA] { a = mapped } else { return nil }
            return SteelLoopClosure(
                bodyA: a, bodyB: b, rA: c.rA, rB: c.rB,
                lockRotation: c.lockRotation,
                armature: c.armature, passiveDamping: c.passiveDamping,
                restRotation: c.restRotation,
                fracture: c.fracture,
                fractureLinear: c.fractureLinear)
        }
        var model = SteelModel(
            articulations: compiled.articulations,
            worlds: worlds, gravity: gravity,
            closures: closures)
        // Slider coordinates are absolute signed anchor displacements, not
        // deltas from the spawn pose. Preserve nonzero authored positions,
        // including static-parent folding and reversed dynamic/static joints.
        func authoredPose(_ body: Int32) -> Transform {
            guard body >= 0 else { return .identity }
            let b = scene.bodies[compiled.sceneBodyOf[Int(body) % compiled.sceneBodyOf.count]]
            return Transform(position: b.position, rotation: b.rotation)
        }
        for j in 0..<model.jointCount where model.jointType[j] == SteelJointType.prismatic.rawValue {
            let parent = authoredPose(model.jointParent[j]) * model.jointXp[j]
            let child = authoredPose(model.jointChild[j]) * model.jointXc[j]
            model.initialQ[Int(model.jointQStart[j])] = simd_dot(
                parent.rotation.act(model.jointAxis[j]), child.position - parent.position)
        }
        model.authoredLinearDamping = max(
            scene.settings.rigidLinearDamping, 0)
        model.authoredAngularDamping = max(
            scene.settings.rigidAngularDamping, 0)
        model.groundEnabled = ground != nil
        model.groundFriction = ground?.friction ?? 0.8
        model.groundRestitution = ground?.restitution ?? 0
        model.staticShapes = staticShapes
        model.staticPoses = staticPoses
        model.staticFriction = staticFriction
        model.staticRestitution = staticRestitution
        model.contactBodyOfShape = scene.colliders.map { collider in
            guard collider.collisionEnabled,
                scene.bodies.indices.contains(collider.body)
            else {
                return Int32.min
            }
            return localOfScene[collider.body] ?? -1
        }
        model.setContactPatchLeaves(from: scene)
        var disabledRadii: [Int32: Float] = [:]
        for collider in scene.colliders where !collider.collisionEnabled {
            guard let body = localOfScene[collider.body] else { continue }
            let leaf = SteelContactPatchLeaf(collider, in: scene, owner: body)
            disabledRadii[body] = max(disabledRadii[body, default: 0], simd_length(leaf.center) + leaf.radius)
        }
        if !disabledRadii.isEmpty {
            model.nonCollidingPatchRadii = (0..<worlds).flatMap { _ in
                compiled.sceneBodyOf.indices.map { disabledRadii[Int32($0), default: 0] }
            }
        }
        model.setContactReductionMaterials(scene.colliders.map { c in
            SteelContactReductionMaterial(friction: c.friction, dynamicFriction: c.dynamicFriction,
                                          restitution: c.restitution, angular: .init(SIMD2(c.torsionalFriction, 0)))
        })
        model.kinematicRotations = scene.spinners.map { spinner in
            let body = scene.bodies[spinner.body]
            return SteelKinematicRotation(
                sceneBody: spinner.body,
                initialPose: Transform(position: body.position, rotation: body.rotation),
                angularVelocity: spinner.axis * spinner.omega)
        }
        if !scene.spinners.isEmpty {
            let indexOfBody = Dictionary(
                uniqueKeysWithValues:
                    scene.spinners.enumerated().map { ($0.element.body, Int32($0.offset)) })
            model.kinematicRotationOfShape = scene.colliders.map {
                indexOfBody[$0.body] ?? -1
            }
        }
        model.contactShapeOfBody = compiled.sceneBodyOf.map { sceneBody in
            Int32(
                scene.colliders.firstIndex {
                    $0.body == sceneBody && $0.collisionEnabled
                } ?? -1)
        }
        model.contactShapeOfStatic = contactShapeOfStatic
        model.groundContactShape = groundShape
        // Collision exclusions: jointed/springed pairs never collide
        // (mirrors AVBD; stiffness-0 marker joints exist for exactly this).
        var excl: Set<UInt64> = []
        var exclStatic: Set<UInt64> = []
        func exclude(_ a: Int, _ b: Int) {
            guard a >= 0, b >= 0 else { return }
            let la = localOfScene[a]
            let lb = localOfScene[b]
            if let la, let lb {
                let lo = min(la, lb), hi = max(la, lb)
                excl.insert(UInt64(UInt32(lo)) << 32 | UInt64(UInt32(hi)))
            } else if let lb, let indices = staticIndicesOfScene[a] {
                for si in indices {
                    exclStatic.insert(UInt64(UInt32(lb)) << 32 | UInt64(UInt32(si)))
                }
            } else if let la, let indices = staticIndicesOfScene[b] {
                for si in indices {
                    exclStatic.insert(UInt64(UInt32(la)) << 32 | UInt64(UInt32(si)))
                }
            }
        }
        for j in scene.joints { exclude(j.bodyA, j.bodyB) }
        for s in scene.springs { exclude(s.bodyA, s.bodyB) }
        for e in scene.collisionExclusions { exclude(e.bodyA, e.bodyB) }
        model.collisionExcluded = excl
        model.collisionExcludedStatic = exclStatic
        return model
    }
}

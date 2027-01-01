// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Scene
import SteelRefBase
import SteelRefSolver

/// Optional changes to the two joint attachment frames.
public struct SteelLinkFrameUpdate: Sendable, Equatable {
    public var parent: Transform?, child: Transform?
    public init(parent: Transform? = nil, child: Transform? = nil) {
        self.parent = parent
        self.child = child
    }

    func validate() throws {
        func finite(_ v: F3) -> Bool { v.x.isFinite && v.y.isFinite && v.z.isFinite }
        guard parent != nil || child != nil else {
            throw SteelConfigurationError.unsupported("supply a joint attachment frame")
        }
        for frame in [parent, child].compactMap({ $0 }) {
            guard finite(frame.position), abs(simd_length_squared(frame.rotation.vector) - 1) < 0.0001 else {
                throw SteelConfigurationError.unsupported("a joint frame requires a finite position and unit quaternion")
            }
        }
    }
}

func steelValidateBodyInertia(mass: Float, inertia: F3) throws {
    guard mass.isFinite, mass > 0, inertia.x.isFinite, inertia.y.isFinite, inertia.z.isFinite,
          inertia.min() > 0 else {
        throw SteelConfigurationError.unsupported("body mass and principal moments must be positive and finite")
    }
}

/// New mass properties of a body; nil keeps the current value. `com` and `inertia` are given in a
/// frame B fixed to the body at its origin: the frame the body was authored in (see
/// `SteelMetalSolver.setBodyMassProperties`).
public struct SteelMassPropertiesUpdate: Sendable, Equatable {
    /// kg, positive.
    public var mass: Float?
    /// Centre of mass in B, m.
    public var com: F3?
    /// Rotational inertia about the centre of mass in B, kg m^2: symmetric positive definite.
    public var inertia: simd_float3x3?

    public init(mass: Float? = nil, com: F3? = nil, inertia: simd_float3x3? = nil) {
        self.mass = mass
        self.com = com
        self.inertia = inertia
    }

    /// Throws `SteelConfigurationError.unsupported` naming the first invalid value.
    public func validate() throws { _ = try principalAxes() }

    /// The tensor's principal moments and axes, as `SceneCompiler` computes them; nil without a tensor.
    func principalAxes() throws -> PrincipalAxes? {
        guard mass != nil || com != nil || inertia != nil else {
            throw SteelConfigurationError.unsupported("supply a mass, centre of mass or inertia tensor")
        }
        guard mass.map({ $0.isFinite && $0 > 0 }) ?? true else {
            throw SteelConfigurationError.unsupported("body mass must be positive and finite")
        }
        guard com.map({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) ?? true else {
            throw SteelConfigurationError.unsupported("the centre of mass must be finite")
        }
        guard let inertia else { return nil }
        let rowMajor = (0..<3).flatMap { r in (0..<3).map { c in Double(inertia[c][r]) } }
        let scale = rowMajor.map(abs).max() ?? 0
        guard rowMajor.allSatisfy(\.isFinite) else {
            throw SteelConfigurationError.unsupported("the inertia tensor must be finite")
        }
        guard [(1, 3), (2, 6), (5, 7)].allSatisfy({ abs(rowMajor[$0.0] - rowMajor[$0.1]) <= 1e-5 * scale }) else {
            throw SteelConfigurationError.unsupported("the inertia tensor must be symmetric")
        }
        let axes = PrincipalAxes(rowMajor: rowMajor)
        let moments = SIMD3<Float>(axes.moments)
        guard axes.moments.min() > 0, moments.min() > 0, moments.max().isFinite else {
            throw SteelConfigurationError.unsupported("the inertia tensor must be positive definite")
        }
        return axes
    }
}

/// Set only the supplied entries for one authored DOF: rotor inertia, drive gains, drive effort
/// bound and dry friction. Drive targets continue to come from per-step control.
public struct SteelJointDOFUpdate: Sendable {
    public var armature, stiffness, damping, effortLimit, friction: Float?
    public init(armature: Float? = nil, stiffness: Float? = nil, damping: Float? = nil,
                effortLimit: Float? = nil, friction: Float? = nil) {
        self.armature = armature
        self.stiffness = stiffness
        self.damping = damping
        self.effortLimit = effortLimit
        self.friction = friction
    }

    func validateCoordinate(scalar: Bool, ball: Bool) throws {
        if effortLimit != nil || stiffness != nil || damping != nil {
            guard scalar else { throw SteelConfigurationError.unsupported("drive gains and effort require a scalar-coordinate DOF") }
        }
        if friction != nil {
            guard scalar || ball else { throw SteelConfigurationError.unsupported("joint friction requires a hinge, slider, ball or D6 degree of freedom") }
        }
    }

    func massAndFriction(_ current: F3) -> F3 {
        F3(armature ?? current.x, friction ?? current.y, current.z)
    }

    func validate() throws {
        guard effortLimit.map({ !$0.isNaN }) ?? true else {
            throw SteelConfigurationError.unsupported("a drive effort limit cannot be NaN")
        }
        guard [armature, stiffness, damping, friction].compactMap({ $0 }).allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            throw SteelConfigurationError.unsupported("DOF coefficients must be finite and nonnegative")
        }
    }
}

func steelValidateContactMaterial(friction: Float?, restitution: Float?) throws {
    guard friction.map({ $0.isFinite && $0 >= 0 }) ?? true,
          restitution.map({ $0.isFinite && (0...1).contains($0) }) ?? true else {
        throw SteelConfigurationError.unsupported("friction must be finite and nonnegative; restitution must be in [0, 1]")
    }
}

/// Resolve the target world indices for a live model edit (`nil` selects every world).
func steelResolveEditWorlds(
    _ world: Int?,
    worldCount: Int,
    errorFactory: (String) -> Error = { SteelConfigurationError.unsupported($0) },
    message: String = "invalid world index"
) throws -> [Int] {
    if let world {
        guard (0..<worldCount).contains(world) else { throw errorFactory(message) }
        return [world]
    }
    return Array(0..<worldCount)
}

/// Shared collision visibility query for waking bodies that can see a support collider
/// (including global shapes and cross-world domains in combined scenes).
enum SteelCollisionVisibility {
    static func visibleBodies(
        owner: Int,
        leaves: [Int],
        bodyCount: Int,
        shapeBodies: [Int],
        shapeWorlds: [Int],
        domainOfLeaf: ((Int) -> UInt32)?
    ) -> [Int] {
        let visible = Set(leaves.map { shapeWorlds[$0] })
        if visible.contains(-1) && domainOfLeaf == nil {
            return Array(0..<bodyCount)
        }
        let supportDomain = leaves.first.flatMap { domainOfLeaf?($0) } ?? 0
        var owners: Set<Int> = owner < 0 ? [] : [owner]
        for i in shapeBodies.indices where shapeBodies[i] >= 0 {
            let w = shapeWorlds[i]
            guard w < 0 || visible.contains(-1) || visible.contains(w) else { continue }
            let other = domainOfLeaf?(i) ?? 0
            if min(supportDomain, other) == 1 && max(supportDomain, other) > 2 { continue }
            owners.insert(shapeBodies[i])
        }
        return owners.sorted()
    }
}

extension SteelModel {
    /// A local body's collider slot (body -1 selects static colliders), expanded into the
    /// collision producer's leaf identities for compound colliders represented by several convex pieces.
    func editedCollider(body: Int, slot: Int) throws -> SteelEditedCollider {
        try SteelEditedCollider(body: body, slot: slot, owners: contactBodyOfShape, sources: contactShapeSources)
    }

    func builtinColliderID(body: Int, slot: Int) -> Int {
        builtInShapeID(body: body >= 0 ? body : (groundEnabled ? -1 : -2) - slot)
    }

    fileprivate mutating func setBuiltinMaterial(body: Int, slot: Int, worlds: Set<Int>, friction: Float?, restitution: Float?) throws {
        try steelValidateContactMaterial(friction: friction, restitution: restitution)
        guard body >= -1, slot >= 0, worlds.allSatisfy({ (0..<worldCount).contains($0) }) else {
            throw SteelConfigurationError.unsupported("invalid body, slot or world for contact material")
        }
        if body < 0 {
            guard worlds.count == worldCount else { throw SteelConfigurationError.unsupported("shared static material requires every world") }
            if groundEnabled && slot == 0 {
                if let friction { groundFriction = friction }
                if let restitution { groundRestitution = restitution }
            } else {
                let index = slot - (groundEnabled ? 1 : 0)
                guard staticShapes.indices.contains(index) else { throw SteelConfigurationError.unsupported("unknown static collider") }
                if let friction { staticFriction[index] = friction }
                if let restitution { staticRestitution[index] = restitution }
            }
        } else {
            guard slot == 0 else { throw SteelConfigurationError.unsupported("unknown built-in collider") }
            for w in worlds {
                let g = Int(worldBodyStart[w]) + body
                guard g < Int(worldBodyStart[w + 1]) else {
                    throw SteelConfigurationError.unsupported("invalid body, slot or world for contact material")
                }
                guard bodyShape[g] != .none else { throw SteelConfigurationError.unsupported("unknown built-in collider") }
            }
            for w in worlds {
                let g = Int(worldBodyStart[w]) + body
                if let friction { bodyFriction[g] = friction }
                if let restitution { bodyRestitution[g] = restitution }
            }
        }
    }
    var sleepNodes: [SIMD2<UInt32>] {
        let model = self, prescribed = kinematicArticulations
        var constrained = Set<Int32>()
        if !model.mimicConstraints.isEmpty {
            let owners = model.dofJoint
            for mimic in model.mimicConstraints {
                constrained.insert(model.jointArticulation[Int(owners[mimic.followerDof])])
                constrained.insert(model.jointArticulation[Int(owners[mimic.leaderDof])])
            }
        }
        let owners = model.dofJoint
        return (0..<model.articulationCount).map { art -> SIMD2<UInt32> in
            let dofs = Int(model.articulationDofStart[art])..<Int(model.articulationDofStart[art + 1])
            let driven = dofs.contains { d in
                if model.targetKe[d] > 0 || model.targetKd[d] > 0 { return true }
                // Cable passiveStiffness is internal rod elasticity, not an external actuator.
                return model.passiveStiffness[d] > 0 && model.jointType[Int(owners[d])] != SteelJointType.cable.rawValue
            }
            let fixedBoundary = prescribed[art] || dofs.isEmpty
            let root = model.jointType[Int(model.articulationJointStart[art])]
            let eligible = !fixedBoundary && !driven && !constrained.contains(Int32(art))
            var support: UInt32 = root != SteelJointType.free.rawValue ? 1 : 0
            if fixedBoundary { support |= 2 }
            if root == SteelJointType.fixed.rawValue { support |= 4 }
            return SIMD2(eligible ? 1 : 0, support)
        }
    }

    var frictionLoadArticulations: [Int] {
        (0..<articulationCount).filter { a in
            let first = Int(articulationDofStart[a]), end = first + Int(articulationDofCount[a])
            return jointFrictionLoadCoefficient[first..<end].contains { $0 > 0 }
        }
    }

    var speedLimitedArticulations: [Int] {
        (0..<articulationCount).filter { art in
            let ds = Int(articulationDofStart[art]), de = ds + Int(articulationDofCount[art])
            return velocityLimit[ds..<de].contains { $0 > 0 && $0.isFinite }
        }
    }

    var hasScalarPositionLimits: Bool {
        let owners = dofJoint
        return limitLower.indices.contains { d in
            guard let type = SteelJointType(rawValue: jointType[Int(owners[d])]) else { return false }
            return type.hasScalarCoordinates && (limitLower[d].isFinite || limitUpper[d].isFinite)
        }
    }

    var hasLimitedDrive: Bool {
        velocityLimit.indices.contains { d in
            velocityLimit[d] > 0 && velocityLimit[d].isFinite && !clampsExplicitDriveEffort[d]
                && effortLimit[d] > 0 && effortLimit[d].isFinite && (targetKe[d] > 0 || targetKd[d] > 0)
        }
    }

    fileprivate func replacingDOFs(_ dofs: [Int], _ update: SteelJointDOFUpdate) throws -> Self {
        try update.validate()
        guard dofs.allSatisfy({ armature.indices.contains($0) }) else {
            throw SteelConfigurationError.unsupported("joint DOF out of range")
        }
        var edited = self
        let owner = dofJoint
        for d in dofs {
            let joint = Int(owner[d])
            guard let type = SteelJointType(rawValue: jointType[joint]) else {
                throw SteelConfigurationError.unsupported("unknown joint type for DOF update")
            }
            try update.validateCoordinate(scalar: type.hasScalarCoordinates, ball: type == .ball)
            if !jointIsPrescribed(joint) {
                let value = update.massAndFriction(F3(armature[d], jointFriction[d], jointFrictionLoadCoefficient[d]))
                edited.armature[d] = value.x
                edited.jointFriction[d] = value.y
            }
            if let cap = update.effortLimit {
                edited.effortLimit[d] = SteelModel.driveEffortBound(cap, augmented: clampsExplicitDriveEffort[d])
            }
            if let v = update.stiffness { edited.targetKe[d] = v }
            if let v = update.damping { edited.targetKd[d] = v }
        }
        return edited
    }

    fileprivate func replacingFrames(_ bodies: [Int], _ update: SteelLinkFrameUpdate) throws -> Self {
        try update.validate()
        var edited = self
        for b in bodies {
            guard bodyMass.indices.contains(b), let j = jointChild.firstIndex(of: Int32(b)) else {
                throw SteelConfigurationError.unsupported("body has no joint")
            }
            if let p = update.parent { edited.jointXp[j] = p }
            if let c = update.child { edited.jointXc[j] = c }
        }
        return edited
    }

    fileprivate func replacingBodyInertia(_ bodies: [Int], mass: Float, inertia: F3) throws -> Self {
        try steelValidateBodyInertia(mass: mass, inertia: inertia)
        guard bodies.allSatisfy({ bodyMass.indices.contains($0) && bodyMass[$0] > 0 }) else {
            throw SteelConfigurationError.unsupported("inertial update requires an existing massive body")
        }
        var edited = self
        for b in bodies {
            edited.bodyMass[b] = mass
            edited.bodyInertia[b] = inertia
        }
        return edited
    }

    /// `update` applied to `bodies`, whose compiled frames have the orientations `frames` in the
    /// frame B of the update. A tensor puts each body's compiled frame on its principal axes, as
    /// `SceneCompiler` does: a body whose axes change has its joint frames and centre of mass
    /// re-expressed (`rotated`) from `authored`, which keeps them in B across edits so that
    /// successive turns do not accumulate rounding. `frame` is the new compiled frame's orientation in B.
    fileprivate func replacingMassProperties(
        _ bodies: [Int], _ update: SteelMassPropertiesUpdate, frames: [Quat], authored: [Int: SteelAuthoredBodyFrames]
    ) throws -> (model: Self, frame: Quat?, rotated: [Int], authored: [Int: SteelAuthoredBodyFrames]) {
        let axes = try update.principalAxes()
        guard frames.count == bodies.count, Set(bodies).count == bodies.count,
              bodies.allSatisfy({ bodyMass.indices.contains($0) && bodyMass[$0] > 0 }) else {
            throw SteelConfigurationError.unsupported(
                "a mass property update requires distinct existing massive bodies")
        }
        let principal = axes.map { BodyFrame(axes: $0) }
        let perWorld = bodyCount / worldCount
        var edited = self, rotated: [Int] = [], kept = authored
        for (b, old) in zip(bodies, frames) {
            let j = jointChild.firstIndex(of: Int32(b))!
            guard !jointIsPrescribed(j), passthroughTwists[b] == nil else {
                throw SteelConfigurationError.unsupported("a prescribed body keeps its mass properties")
            }
            let current = SteelCompiledBodyFrame(old)
            var saved = authored[b].map { $0.frame.vector == old.vector ? $0 : $0.rebased(compiledFrame: old) }
                ?? SteelAuthoredBodyFrames(
                    child: current.authored(jointXc[j]), com: current.authored(bodyCom[b]),
                    parents: Dictionary(uniqueKeysWithValues: jointParent.indices.filter { jointParent[$0] == Int32(b) }
                        .map { ($0, current.authored(jointXp[$0])) }),
                    frame: old)
            if let com = update.com { saved.com = SIMD3<Double>(com) }
            if let mass = update.mass { edited.bodyMass[b] = mass }
            if let axes { edited.bodyInertia[b] = SIMD3<Float>(axes.moments) }
            // `next` is the compiled frame after the update, oriented by `principal` in B when it turns.
            let next = principal.flatMap { $0.rotationFloat.vector == old.vector ? nil : $0 }
            saved.frame = next?.rotationFloat ?? old
            kept[b] = saved
            if let com = update.com {
                edited.bodyCom[b] = principal?.toPrincipal(point: saved.com) ?? current.compiled(com)
            } else if let next {
                edited.bodyCom[b] = next.toPrincipal(point: saved.com)
            }
            guard let next else { continue }
            let hasAuthoredClosure = closureBodyA.indices.contains { c in
                let reserved = c < closureStartsReleased.count && closureStartsReleased[c] != 0
                return !reserved && (closureBodyA[c] == Int32(b) || closureBodyB[c] == Int32(b))
            }
            guard !hasAuthoredClosure else {
                throw SteelConfigurationError.unsupported("a body with a loop closure keeps its principal axes")
            }
            let expectedBody = contactBodyOfShapeIsGlobal ? b : (b % perWorld)
            guard !contactBodyOfShape.contains(where: { Int($0) == expectedBody }) else {
                throw SteelConfigurationError.unsupported(
                    "a body with collision-pipeline shapes keeps its principal axes; its shapes are compiled in them")
            }
            // A built-in shape is centred on the body origin, aligned with the compiled frame.
            let turn = ScenePose(rotation: next.qBP.inverse * current.qBP).transform.rotation
            switch bodyShape[b] {
            case .none, .sphere: break
            case .capsule where CompileBuilder.align(bodyShape[b], turn) != nil: break
            default:
                throw SteelConfigurationError.unsupported(
                    "body \(b)'s built-in box or capsule cannot follow its new principal axes; "
                        + "a sphere, or a capsule turned about its axis, can")
            }
            edited.jointXc[j] = next.toPrincipal(saved.child)
            for (k, pose) in saved.parents { edited.jointXp[k] = next.toPrincipal(pose) }
            rotated.append(b)
        }
        return (edited, principal?.rotationFloat, rotated, kept)
    }
}

/// The model values one world's carried history was built from, compared bitwise when history
/// moves between worlds or comes back from a snapshot (`SteelResidentSolver.branch`/`restore`).
struct SteelWorldModelKey: Equatable {
    /// What the mass factor depends on: mass properties, damping, joint frames and axes, armature
    /// and drive gains.
    var mass: [UInt32]
    /// The compiled link frames, in which contact anchors, witnesses and staged contacts are kept.
    var frames: [UInt32]
}

extension SteelModel {
    /// The joints whose child body is in each world.
    var jointsByWorld: [[Int]] {
        var joints = Array(repeating: [Int](), count: worldCount)
        for j in jointChild.indices { joints[Int(bodyWorld[Int(jointChild[j])])].append(j) }
        return joints
    }

    /// `joints`: the world's joints (`jointsByWorld`).
    func worldModelKey(_ world: Int, joints: [Int]) -> SteelWorldModelKey {
        let bodies = Int(worldBodyStart[world])..<Int(worldBodyStart[world + 1])
        let dofs = joints.flatMap { Int(jointQdStart[$0])..<Int(jointQdStart[$0 + 1]) }
        func bits(_ v: F3) -> [UInt32] { [v.x.bitPattern, v.y.bitPattern, v.z.bitPattern] }
        func bits(_ x: Transform) -> [UInt32] { bits(x.position) + x.rotation.vector.indices.map { x.rotation.vector[$0].bitPattern } }
        let frames = joints.flatMap { bits(jointXp[$0]) + bits(jointXc[$0]) }
        var mass = frames
        for b in bodies {
            mass += [bodyMass[b].bitPattern] + bits(bodyInertia[b]) + bits(bodyCom[b])
            mass += (0..<4).map { bodyMotionParameters[b][$0].bitPattern }
        }
        for d in dofs {
            mass += bits(jointDofAxis[d])
            mass += [armature[d], targetKe[d], targetKd[d], passiveStiffness[d], passiveDamping[d]].map(\.bitPattern)
        }
        return SteelWorldModelKey(mass: mass, frames: frames)
    }
}

/// A body's own joint frame, the frames of the joints it carries, and its centre of mass, in the
/// frame B its mass properties are given in.
struct SteelAuthoredBodyFrames {
    var child: ScenePose
    var com: SIMD3<Double>
    var parents: [Int: ScenePose]
    /// The orientation of the body's compiled frame in B.
    var frame: Quat

    /// The same frames in the basis in which the compiled frame has the orientation `compiledFrame`
    /// (an update given in another frame, such as the compiled frame itself).
    func rebased(compiledFrame: Quat) -> Self {
        let q = simd_quatd(vector: SIMD4<Double>(compiledFrame.vector))
            * simd_quatd(vector: SIMD4<Double>(frame.vector)).inverse
        func pose(_ x: ScenePose) -> ScenePose {
            ScenePose(position: q.act(x.position), rotation: (q * x.rotation).normalized)
        }
        return Self(child: pose(child), com: q.act(com), parents: parents.mapValues(pose), frame: compiledFrame)
    }
}

/// A body's compiled frame P, oriented by `qBP` in the frame B its mass properties are given in.
/// Conversions are exact when P is B, and otherwise exact to the float rounding of compiled values.
struct SteelCompiledBodyFrame {
    let qBP: simd_quatd
    let isIdentity: Bool

    init(_ q: Quat) {
        qBP = simd_quatd(vector: SIMD4<Double>(q.vector))
        isIdentity = q.vector == Quat(real: 1, imag: .zero).vector
    }

    /// A compiled pose in B.
    func authored(_ x: Transform) -> ScenePose {
        let pose = ScenePose(
            position: SIMD3<Double>(x.position), rotation: simd_quatd(vector: SIMD4<Double>(x.rotation.vector)))
        return isIdentity ? pose : ScenePose(position: qBP.act(pose.position), rotation: qBP * pose.rotation)
    }

    /// A compiled point in B.
    func authored(_ point: F3) -> SIMD3<Double> {
        isIdentity ? SIMD3<Double>(point) : qBP.act(SIMD3<Double>(point))
    }

    /// A point of B in P.
    func compiled(_ point: F3) -> F3 {
        isIdentity ? point : SIMD3<Float>(qBP.inverse.act(SIMD3<Double>(point)))
    }

    /// The diagonal of a symmetric tensor of B expressed in P, when it is diagonal there to float
    /// rounding (off-diagonal terms within 1e-5 of its largest entry, the symmetry tolerance of
    /// `SteelMassPropertiesUpdate`); nil otherwise.
    func diagonal(of tensor: simd_float3x3) -> F3? {
        let r = simd_matrix3x3(qBP)
        let b = simd_double3x3(columns: (
            SIMD3<Double>(tensor.columns.0), SIMD3<Double>(tensor.columns.1), SIMD3<Double>(tensor.columns.2)))
        let p = r.transpose * b * r
        let scale = (0..<3).flatMap { c in (0..<3).map { abs(p[c][$0]) } }.max() ?? 0
        guard [(0, 1), (0, 2), (1, 2)].allSatisfy({ abs(p[$0.0][$0.1]) <= 1e-5 * scale && abs(p[$0.1][$0.0]) <= 1e-5 * scale })
        else { return nil }
        return F3(Float(p[0][0]), Float(p[1][1]), Float(p[2][2]))
    }
}

extension SteelCPUSolver {
    public func updateLinkFrames(_ bodies: [Int], _ update: SteelLinkFrameUpdate) throws {
        let updated = try model.replacingFrames(bodies, update)
        let b32 = bodies.map(Int32.init)
        var pVal = update.parent.map(toCRef) ?? steel_ref_transform()
        var cVal = update.child.map(toCRef) ?? steel_ref_transform()
        let rc: Int32 = b32.withUnsafeBufferPointer { pB in
            withUnsafePointer(to: &pVal) { pP in
                withUnsafePointer(to: &cVal) { pC in
                    steel_ref_update_link_frames(
                        refSolver, pB.baseAddress, Int32(b32.count),
                        update.parent != nil ? pP : nil,
                        update.child != nil ? pC : nil)
                }
            }
        }
        try checkSteelRefStatus(rc, "updateLinkFrames")
        model = updated
    }

    public func updateShapeMaterial(body: Int, slot: Int = 0, world: Int? = nil, friction: Float? = nil, restitution: Float? = nil) throws {
        let worlds = world.map { Set([$0]) } ?? Set(0..<model.worldCount)
        var updated = model
        try updated.setBuiltinMaterial(body: body, slot: slot, worlds: worlds, friction: friction, restitution: restitution)
        var fVal = friction ?? 0
        var rVal = restitution ?? 0
        let rc: Int32 = withUnsafePointer(to: &fVal) { pF in
            withUnsafePointer(to: &rVal) { pR in
                steel_ref_update_shape_material(
                    refSolver, Int32(body), Int32(slot), Int32(world ?? -1),
                    friction != nil ? pF : nil,
                    restitution != nil ? pR : nil)
            }
        }
        try checkSteelRefStatus(rc, "updateShapeMaterial")
        model = updated
    }

    public func updateJointDOFs(_ dofs: [Int], _ update: SteelJointDOFUpdate) throws {
        let updated = try model.replacingDOFs(dofs, update)
        let d32 = dofs.map(Int32.init)
        var armVal = update.armature ?? 0
        var keVal = update.stiffness ?? 0
        var kdVal = update.damping ?? 0
        var effVal = update.effortLimit ?? 0
        var fricVal = update.friction ?? 0
        let rc: Int32 = d32.withUnsafeBufferPointer { pD in
            withUnsafePointer(to: &armVal) { pArm in
                withUnsafePointer(to: &keVal) { pKe in
                    withUnsafePointer(to: &kdVal) { pKd in
                        withUnsafePointer(to: &effVal) { pEff in
                            withUnsafePointer(to: &fricVal) { pFric in
                                steel_ref_update_joint_dofs(
                                    refSolver, pD.baseAddress, Int32(d32.count),
                                    update.armature != nil ? pArm : nil,
                                    update.stiffness != nil ? pKe : nil,
                                    update.damping != nil ? pKd : nil,
                                    update.effortLimit != nil ? pEff : nil,
                                    update.friction != nil ? pFric : nil)
                            }
                        }
                    }
                }
            }
        }
        try checkSteelRefStatus(rc, "updateJointDOFs")
        model = updated
    }

    public func setBodyInertia(_ bodies: [Int], mass: Float, inertia: F3) throws {
        let updated = try model.replacingBodyInertia(bodies, mass: mass, inertia: inertia)
        let b32 = bodies.map(Int32.init)
        let rc = b32.withUnsafeBufferPointer { pB in
            steel_ref_set_body_inertia(refSolver, pB.baseAddress, Int32(b32.count), mass, toCRef(inertia))
        }
        try checkSteelRefStatus(rc, "setBodyInertia")
        model = updated
    }
}

extension SteelMetalSolver {
    public func updateLinkFrames(_ bodies: [Int], _ update: SteelLinkFrameUpdate) throws {
        model = try model.replacingFrames(bodies, update)
        for b in bodies {
            let j = model.jointChild.firstIndex(of: Int32(b))!
            if let p = update.parent { writeJointFrame(p, "jointXp", j) }
            if let c = update.child { writeJointFrame(c, "jointXc", j) }
            // The next mass-property edit takes the edited frames from the model.
            authoredBodyFrames[b] = nil
            authoredBodyFrames[Int(model.jointParent[j])] = nil
        }
        finishModelEdit(.frames, bodies: bodies)
    }

    private func writeJointFrame(_ transform: Transform, _ table: String, _ joint: Int) {
        let records = bModel[table]!.contents().assumingMemoryBound(to: XFormGPU.self)
        records[joint] = XFormGPU(p: SIMD4(transform.position, 0), q: transform.rotation.vector)
    }

    public func updateShapeMaterial(body: Int, slot: Int = 0, world: Int? = nil, friction: Float? = nil, restitution: Float? = nil) throws {
        if rodTree != nil, let r = restitution, r > 0 {
            throw SteelConfigurationError.unsupported("nonzero restitution is not supported on the active RodTree fast path; rebuild the solver")
        }
        let worlds = world.map { Set([$0]) } ?? Set(0..<model.worldCount)
        try model.setBuiltinMaterial(body: body, slot: slot, worlds: worlds, friction: friction, restitution: restitution)
        if body >= 0 {
            let mu = bModel["bodyFriction"]!.contents().assumingMemoryBound(to: Float.self)
            let bounce = bModel["bodyRestitution"]!.contents().assumingMemoryBound(to: Float.self)
            for w in worlds {
                let g = Int(model.worldBodyStart[w]) + body
                mu[g] = model.bodyFriction[g]
                bounce[g] = model.bodyRestitution[g]
            }
        } else if !model.groundEnabled || slot > 0 {
            let index = slot - (model.groundEnabled ? 1 : 0)
            bModel["staticFriction"]!.contents().assumingMemoryBound(to: Float.self)[index] = model.staticFriction[index]
            bModel["staticRestitution"]!.contents().assumingMemoryBound(to: Float.self)[index] = model.staticRestitution[index]
        }
        finishShapeEdit(.material(model.builtinColliderID(body: body, slot: slot)), worlds: worlds, body: body)
    }

    func finishShapeEdit(_ edit: SteelLiveModelEdit, worlds: Set<Int>, body: Int) {
        edit.finish(refreshMass: invalidateMassMatrix, invalidate: { invalidateContactHistory($0, worlds: worlds) }, wake: {
            guard options.sleepEnabled else { return }
            let targets = worlds.flatMap { w -> [Int] in
                let first = Int(model.worldBodyStart[w]), last = Int(model.worldBodyStart[w + 1])
                if body < 0 { return Array(first..<last) }
                let g = first + body
                return g < last ? [g] : []
            }
            wake(bodies: targets, holdSteps: 1)
        })
    }

    public func updateJointDOFs(_ dofs: [Int], _ update: SteelJointDOFUpdate) throws {
        let edited = try model.replacingDOFs(dofs, update)
        if rodTree != nil && !SteelMetalRodTree.isEligible(
            model: edited, options: options, response: articulatedContactResponse, observables: observables)
        {
            throw SteelConfigurationError.unsupported("joint DOF edit is not supported on the active RodTree fast path; rebuild the solver")
        }
        guard hasCompiledLimitedDrive || !edited.hasLimitedDrive else {
            throw SteelConfigurationError.unsupported("activating a velocity-limited drive requires rebuilding this solver")
        }
        model = edited
        if update.stiffness != nil || update.damping != nil || update.effortLimit != nil {
            clampsDrivenVelocities = edited.hasLimitedDrive
        }
        let params = bModel["dofParams"]!.contents().assumingMemoryBound(to: Float.self)
        let owners = model.dofJoint, n = model.dofCount
        let bodies = dofs.map { Int(model.jointChild[Int(owners[$0])]) }
        for d in dofs {
            params[d] = model.armature[d]
            params[n + d] = model.targetKe[d]
            params[2 * n + d] = model.targetKd[d]
            params[3 * n + d] = model.clampsExplicitDriveEffort[d] ? -model.effortLimit[d] : model.effortLimit[d]
            params[9 * n + d] = model.jointFriction[d]
        }
        if options.sleepEnabled && (update.stiffness != nil || update.damping != nil) {
            let records = bModel["sleepNodes"]!.contents().assumingMemoryBound(to: SIMD2<UInt32>.self)
            for (i, value) in model.sleepNodes.enumerated() { records[i] = value }
        }
        finishModelEdit(.joint(update), bodies: bodies)
    }

    /// Updates the model tables in place. Call between completed GPU runs. Factor refresh is
    /// forced even when the simulation normally reuses its factor for several steps.
    public func setBodyInertia(_ bodies: [Int], mass: Float, inertia: F3) throws {
        model = try model.replacingBodyInertia(bodies, mass: mass, inertia: inertia)
        let masses = bModel["bodyMass"]!.contents().assumingMemoryBound(to: Float.self)
        let tensors = bModel["bodyInertia"]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for b in bodies {
            masses[b] = mass
            tensors[b] = SIMD4(inertia, tensors[b].w)
        }
        finishModelEdit(.inertia, bodies: bodies)
    }

    /// Replace the mass, centre of mass or rotational inertia of `bodies` (nil fields keep theirs)
    /// in place. Call between completed GPU runs. `principalRotations[i]` orients body i's compiled
    /// frame in the frame B the update is given in (`CompiledScene.principalRotation`); without it B
    /// is the compiled frame. The compiled frame follows the tensor's principal axes, as
    /// `SceneCompiler` puts it: when they change, the body's joint frames and centre of mass are
    /// re-expressed in the new frame, and its pose then refers to that frame. Such a body may carry
    /// a built-in sphere, or a capsule turned about its axis, but no other collision shape, and must
    /// not be an endpoint of an authored loop closure or an active grasp/coupling slot.
    /// The state and time persist. Clears the contact warm starts of the edited worlds, and all
    /// contact history of a body whose frame turns.
    /// - Returns: the orientation of the new compiled frame in B, or nil without a tensor.
    @discardableResult
    public func setBodyMassProperties(
        _ bodies: [Int], _ update: SteelMassPropertiesUpdate, principalRotations: [Quat]? = nil
    ) throws -> Quat? {
        let frames = principalRotations ?? Array(repeating: Quat(real: 1, imag: .zero), count: bodies.count)
        let edit = try model.replacingMassProperties(bodies, update, frames: frames, authored: authoredBodyFrames)
        guard !edit.rotated.contains(where: { liveClosurePreventsTurn(of: Int32($0)) }) else {
            throw SteelConfigurationError.unsupported("a body with a loop closure keeps its principal axes")
        }
        model = edit.model
        authoredBodyFrames = edit.authored
        let masses = bModel["bodyMass"]!.contents().assumingMemoryBound(to: Float.self)
        let tensors = bModel["bodyInertia"]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let centres = bModel["bodyCom"]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for b in bodies {
            masses[b] = model.bodyMass[b]
            tensors[b] = SIMD4(model.bodyInertia[b], tensors[b].w)
            centres[b] = SIMD4(model.bodyCom[b], centres[b].w)
        }
        for b in edit.rotated {
            let j = model.jointChild.firstIndex(of: Int32(b))!
            writeJointFrame(model.jointXc[j], "jointXc", j)
            for k in model.jointParent.indices where model.jointParent[k] == Int32(b) {
                writeJointFrame(model.jointXp[k], "jointXp", k)
            }
        }
        finishModelEdit(.inertia, bodies: bodies)
        clearContactHistory(touching: edit.rotated)
        return edit.frame
    }

    private func finishModelEdit(_ edit: SteelLiveModelEdit, bodies: [Int]) {
        let worlds = Set(bodies.map { Int(model.bodyWorld[$0]) })
        edit.finish(refreshMass: { invalidateMassMatrix(worlds: worlds) }, invalidate: {
            invalidateContactHistory($0, worlds: worlds)
        }, wake: { wake(bodies: bodies, holdSteps: 1) })
    }

    /// Contact witnesses, anchors and staged offsets are kept in body frames, so a body whose frame
    /// turns loses all history of its pairs, not only the impulses. Only built-in pairs can touch
    /// such a body: one with collision-pipeline shapes keeps its frame.
    private func clearContactHistory(touching bodies: [Int]) {
        guard !bodies.isEmpty, contactStorage == .compatible else { return }
        let touched = Set(bodies.map(Int32.init))
        let a = bModel["pairBodyA"]!.contents().assumingMemoryBound(to: Int32.self)
        let b = bModel["pairBodyB"]!.contents().assumingMemoryBound(to: Int32.self)
        for pair in 0..<pairCount where touched.contains(a[pair]) || touched.contains(b[pair]) {
            clearPairHistory(pair)
        }
    }

    private func invalidateContactHistory(_ edit: SteelEditedContactHistory, worlds: Set<Int>) {
        let sources = model.contactShapeSources
        invalidateContactHistory(worlds: worlds, affectsShapes: { _, a, b in
            edit.affects(a, b, sources: sources)
        }, affectsBuiltInBodies: { a, b in
            edit.affects(model.builtInShapeID(body: a), model.builtInShapeID(body: b))
        })
    }

    func invalidateContactHistory(bodies changedBodies: Set<Int>) {
        guard !changedBodies.isEmpty else { return }
        let worlds = Set(changedBodies.map { Int(model.bodyWorld[$0]) })
        let bodiesPerWorld = model.contactBodyOfShapeIsGlobal ? 0 : model.bodyCount / max(model.worldCount, 1)
        let bodyOfShape = model.contactBodyOfShape
        func shapeTouchesChanged(_ shape: Int, world: Int) -> Bool {
            guard shape >= 0, bodyOfShape.indices.contains(shape) else { return false }
            let local = bodyOfShape[shape]
            guard local >= 0 else { return false }
            return changedBodies.contains(Int(local) + world * bodiesPerWorld)
        }
        invalidateContactHistory(worlds: worlds, affectsShapes: { world, shapeA, shapeB in
            shapeTouchesChanged(shapeA, world: world) || shapeTouchesChanged(shapeB, world: world)
        }, affectsBuiltInBodies: { bodyA, bodyB in
            changedBodies.contains(bodyA) || (bodyB >= 0 && changedBodies.contains(bodyB))
        })
    }

    private func invalidateContactHistory(
        worlds: Set<Int>,
        affectsShapes: (Int, Int, Int) -> Bool,
        affectsBuiltInBodies: (Int, Int) -> Bool
    ) {
        invalidateCompoundPatchHistory(worlds: worlds, affects: affectsShapes)
        if let residentContactPreparation {
            residentContactPreparation.invalidateContactHistory(worlds: worlds, affects: affectsShapes)
            return
        }
        if lastRunUsedExternalContacts == true || contactStorage == .externalOnly {
            for (key, id) in externalPairIdentities where worlds.contains(Int(key.world))
                && affectsShapes(Int(key.world), Int(key.shapeA), Int(key.shapeB)) {
                invalidateContactHistory(pair: Int(id))
            }
        } else if pairCount > 0, let startsBuf = bModel["worldPairStart"],
                  let pairABuf = bModel["pairBodyA"], let pairBBuf = bModel["pairBodyB"] {
            let starts = startsBuf.contents().assumingMemoryBound(to: Int32.self)
            let a = pairABuf.contents().assumingMemoryBound(to: Int32.self)
            let b = pairBBuf.contents().assumingMemoryBound(to: Int32.self)
            for w in worlds {
                for id in Int(starts[w])..<Int(starts[w + 1]) where affectsBuiltInBodies(Int(a[id]), Int(b[id])) {
                    invalidateContactHistory(pair: id)
                }
            }
        }
    }

    func invalidateContactHistory(pair id: Int) {
        let rows = SteelWarmLayout.rowsPerPair
        let warmBytes = rows * 4
        if bWarmStore.storageMode == .private {
            let warmSlot: Int
            if usesSparseWarmStore {
                let cap = max(capacity.maxContactPairsPerWorld, 1)
                let w = id / cap
                let slot = id - w * cap
                if slot < mappedPairSlots {
                    warmSlot = slot * model.worldCount + w
                } else {
                    warmSlot = -1
                }
            } else {
                warmSlot = id
            }
            if warmSlot >= 0, let cmd = queue.makeCommandBuffer() {
                syncSparseMappings(to: cmd)
                if let blit = cmd.makeBlitCommandEncoder() {
                    blit.fill(buffer: bWarmStore, range: (warmSlot * warmBytes)..<((warmSlot + 1) * warmBytes), value: 0)
                    blit.endEncoding()
                }
                cmd.commit()
                cmd.waitUntilCompleted()
            }
        } else {
            memset(bWarmStore.contents() + id * warmBytes, 0, warmBytes)
        }
        do {
            let stride = Self.frictionPatchPairStride
            let slotIndex: Int
            if usesSparsePairSlots {
                let cap = max(capacity.maxContactPairsPerWorld, 1)
                let w = id / cap
                let slot = id - w * cap
                guard slot < mappedPairSlots else { return }
                slotIndex = slot * model.worldCount + w
            } else {
                slotIndex = id
            }
            if bFrictionPatches.storageMode == .private {
                guard let staging = device.makeBuffer(length: stride, options: .storageModeShared),
                      let cmd1 = queue.makeCommandBuffer()
                else { return }
                syncSparseMappings(to: cmd1)
                if let blit = cmd1.makeBlitCommandEncoder() {
                    blit.copy(from: bFrictionPatches, sourceOffset: slotIndex * stride, to: staging, destinationOffset: 0, size: stride)
                    blit.endEncoding()
                }
                cmd1.commit()
                cmd1.waitUntilCompleted()
                invalidateNewtonAnchors(staging.contents())
                if let cmd2 = queue.makeCommandBuffer(), let blit = cmd2.makeBlitCommandEncoder() {
                    blit.copy(from: staging, sourceOffset: 0, to: bFrictionPatches, destinationOffset: slotIndex * stride, size: stride)
                    blit.endEncoding()
                    cmd2.commit()
                    cmd2.waitUntilCompleted()
                }
            } else {
                invalidateNewtonAnchors(bFrictionPatches.contents() + slotIndex * stride)
            }
        }
    }

    private func invalidateCompoundPatchHistory(worlds: Set<Int>, affects: (Int, Int, Int) -> Bool) {
        guard let saved = compoundPatches?.history else { return }
        let stride = CompoundPatches.savedStride, count = capacity.maxContactPairsPerWorld
        if saved.storageMode == .private {
            let activeSlots = mappedPairSlots
            let totalBytes = model.worldCount * activeSlots * stride
            guard totalBytes > 0,
                  let staging = device.makeBuffer(length: totalBytes, options: .storageModeShared),
                  let cmd1 = queue.makeCommandBuffer()
            else { return }
            syncSparseMappings(to: cmd1)
            if let blit = cmd1.makeBlitCommandEncoder() {
                blit.copy(from: saved, sourceOffset: 0, to: staging, destinationOffset: 0, size: totalBytes)
                blit.endEncoding()
            }
            cmd1.commit()
            cmd1.waitUntilCompleted()
            let step = usesSparsePairSlots ? model.worldCount * stride : stride
            var modified = false
            for w in worlds {
                let base = staging.contents() + (usesSparsePairSlots ? w * stride : w * activeSlots * stride)
                let header = base.assumingMemoryBound(to: SIMD4<UInt32>.self)
                for i in 0..<min(Int(header[2].z), activeSlots) {
                    let pair = base + i * step
                    let record = pair.assumingMemoryBound(to: SIMD4<Int32>.self)
                    guard affects(w, Int(record[0].z), Int(record[0].w)) else { continue }
                    invalidateNewtonAnchors(pair + 48)
                    modified = true
                }
            }
            if modified, let cmd2 = queue.makeCommandBuffer(), let blit = cmd2.makeBlitCommandEncoder() {
                blit.copy(from: staging, sourceOffset: 0, to: saved, destinationOffset: 0, size: totalBytes)
                blit.endEncoding()
                cmd2.commit()
                cmd2.waitUntilCompleted()
            }
            return
        }
        for w in worlds {
            let base = saved.contents() + w * count * stride
            // SavedCompoundPair starts with the key, material, and state. Only entry zero holds the count.
            let header = base.assumingMemoryBound(to: SIMD4<UInt32>.self)
            for i in 0..<min(Int(header[2].z), count) {
                let pair = base + i * stride
                let record = pair.assumingMemoryBound(to: SIMD4<Int32>.self)
                guard affects(w, Int(record[0].z), Int(record[0].w)) else { continue }
                invalidateNewtonAnchors(pair + 48)
            }
        }
    }

    private func invalidateNewtonAnchors(_ pair: UnsafeMutableRawPointer) {
        // Keep the two previous poses, build stamp, support records and witnesses.
        let records = (pair + 96).assumingMemoryBound(to: SIMD4<Float>.self)
        for slot in 0..<Self.slotsPerPair {
            for field in 1...3 { records[7 * slot + field].w = 0 } // local friction impulse
        }
    }
}

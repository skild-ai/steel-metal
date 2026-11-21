import Metal
import simd
import SteelCore

// Newton converts the two authored rotational axes through a quaternion made from the
// columns [a, b, a×b]. This differs from Gram–Schmidt for a nonorthogonal pair.
struct SteelD6AngularPair: Sendable {
    var first, second: F3
    init(_ first: F3, _ second: F3) { self.first = first; self.second = second }

    var basis: Self {
        let m = simd_float3x3(columns: (first, second, simd_cross(first, second)))
        let trace = m[0][0] + m[1][1] + m[2][2]
        var q = SIMD4<Float>.zero
        if trace >= 0 {
            q = SIMD4(m[1][2] - m[2][1], m[2][0] - m[0][2], m[0][1] - m[1][0], 1 + trace)
        } else {
            var i = m[1][1] > m[0][0] ? 1 : 0
            if m[2][2] > m[i][i] { i = 2 }
            let j = (i + 1) % 3, k = (i + 2) % 3
            q[i] = 1 + m[i][i] - m[j][j] - m[k][k]
            q[j] = m[i][j] + m[j][i]
            q[k] = m[i][k] + m[k][i]
            q.w = m[j][k] - m[k][j]
        }
        let rotation = Quat(vector: simd_normalize(q))
        return Self(rotation.act(F3(1, 0, 0)), rotation.act(F3(0, 1, 0)))
    }
}

/// Per-body drag and bounds on world-axis free-body velocities and contact correction.
public struct SteelBodyMotionUpdate: Sendable {
    public var linearDamping, angularDamping, maxLinearSpeed, maxAngularSpeed, maxDepenetrationSpeed: Float?

    public init(linearDamping: Float? = nil, angularDamping: Float? = nil,
                maxLinearSpeed: Float? = nil, maxAngularSpeed: Float? = nil, maxDepenetrationSpeed: Float? = nil) {
        self.linearDamping = linearDamping
        self.angularDamping = angularDamping
        self.maxLinearSpeed = maxLinearSpeed
        self.maxAngularSpeed = maxAngularSpeed
        self.maxDepenetrationSpeed = maxDepenetrationSpeed
    }

    public func validate() throws {
        let rates = [linearDamping, angularDamping].compactMap { $0 }
        let bounds = [maxLinearSpeed, maxAngularSpeed, maxDepenetrationSpeed].compactMap { $0 }
        guard !rates.isEmpty || !bounds.isEmpty, rates.allSatisfy({ $0.isFinite && $0 >= 0 }),
              bounds.allSatisfy({ $0 >= 0 }) else {
            throw SteelConfigurationError.unsupported("supply finite nonnegative damping or a nonnegative speed limit")
        }
    }

    // The native body tables use zero for an unbounded speed.
    static func bound(_ v: Float) -> Float { v.isFinite ? v : 0 }

    // Zero in the depenetration column means "the global cap", so an unbounded edit stores a
    // large finite cap (fast math keeps away from infinities), as colored's no-cap value does.
    static let unboundedDepenetration: Float = 1e20
    static func depenetrationBound(_ v: Float) -> Float { v > 0 && v.isFinite ? v : unboundedDepenetration }
}

/// Optional changes to the body-local center of mass and the two joint attachment frames.
public struct SteelLinkFrameUpdate: Sendable, Equatable {
    public var parent: Transform?, child: Transform?, com: F3?
    public init(parent: Transform? = nil, child: Transform? = nil, com: F3? = nil) {
        self.parent = parent
        self.child = child
        self.com = com
    }

    func validate() throws {
        func finite(_ v: F3) -> Bool { v.x.isFinite && v.y.isFinite && v.z.isFinite }
        guard parent != nil || child != nil || com != nil, com.map(finite) ?? true else {
            throw SteelConfigurationError.unsupported("supply a finite COM or joint attachment frame")
        }
        for frame in [parent, child].compactMap({ $0 }) {
            guard finite(frame.position), abs(simd_length_squared(frame.rotation.vector) - 1) < 0.0001 else {
                throw SteelConfigurationError.unsupported("a joint frame requires a finite position and unit quaternion")
            }
        }
    }
}

/// A positive, symmetric body-frame inertia about the center of mass.
package struct SteelBodyInertiaTensor {
    let moments: F3
    let axes: Quat

    package init(mass: Float, tensor: simd_float3x3) throws {
        let values = (0..<3).flatMap { r in (0..<3).map { c in Double(tensor[c][r]) } }
        let scale = values.map(abs).max() ?? 0
        guard values.allSatisfy(\.isFinite), abs(values[1] - values[3]) <= 2e-6 * scale,
              abs(values[2] - values[6]) <= 2e-6 * scale, abs(values[5] - values[7]) <= 2e-6 * scale else {
            throw SteelConfigurationError.unsupported("inertia must be a finite symmetric 3 by 3 tensor")
        }
        let decomposition = PrincipalAxes(rowMajor: values)
        moments = F3(decomposition.moments)
        axes = Quat(vector: SIMD4<Float>(decomposition.quaternion.vector))
        try steelValidateBodyInertia(mass: mass, inertia: moments)
        guard (1 / moments.min()).isFinite else {
            throw SteelConfigurationError.unsupported("inverse inertia must be finite")
        }
    }

    var inverse: simd_float3x3 {
        let r = simd_float3x3(axes)
        return r * simd_float3x3(diagonal: 1 / moments) * r.transpose
    }
}

func steelValidateBodyInertia(mass: Float, inertia: F3) throws {
    guard mass.isFinite, mass > 0, inertia.x.isFinite, inertia.y.isFinite, inertia.z.isFinite,
          inertia.min() > 0 else {
        throw SteelConfigurationError.unsupported("body mass and principal moments must be positive and finite")
    }
}

/// Set only the supplied entries for one authored DOF. Springs use the unactuated joint
/// coordinate; drive targets continue to come from per-step control.
public struct SteelJointDOFUpdate: Sendable {
    public var armature, stiffness, damping, passiveStiffness, passiveDamping, springReference: Float?
    public var lower, upper, velocityLimit, effortLimit, friction, frictionLoadCoefficient: Float?
    public var axis: F3?
    var normalizedAxis: F3? { axis.map { simd_normalize($0 / abs($0).max()) } }
    public init(armature: Float? = nil, stiffness: Float? = nil, damping: Float? = nil,
                passiveStiffness: Float? = nil, passiveDamping: Float? = nil, springReference: Float? = nil,
                lower: Float? = nil, upper: Float? = nil, velocityLimit: Float? = nil, effortLimit: Float? = nil,
                friction: Float? = nil, frictionLoadCoefficient: Float? = nil, axis: F3? = nil) {
        self.armature = armature
        self.stiffness = stiffness
        self.damping = damping
        self.passiveStiffness = passiveStiffness
        self.passiveDamping = passiveDamping
        self.springReference = springReference
        self.lower = lower
        self.upper = upper
        self.velocityLimit = velocityLimit
        self.effortLimit = effortLimit
        self.friction = friction
        self.frictionLoadCoefficient = frictionLoadCoefficient
        self.axis = axis
    }

    func validateCoordinate(scalar: Bool, ball: Bool, currentLower: Float, currentUpper: Float, ballSpring: Bool = false,
                            supportsPassiveDamping: Bool = true) throws {
        if passiveDamping != nil, !supportsPassiveDamping {
            throw SteelConfigurationError.unsupported("standalone free body has no passive joint damping row")
        }
        if lower != nil || upper != nil || velocityLimit != nil || effortLimit != nil || axis != nil {
            guard scalar else { throw SteelConfigurationError.unsupported("joint axes, limits and drive effort require a scalar-coordinate DOF") }
        }
        if lower != nil || upper != nil {
            guard (lower ?? currentLower) <= (upper ?? currentUpper) else {
                throw SteelConfigurationError.unsupported("joint lower limit exceeds upper limit")
            }
        }
        if friction != nil || frictionLoadCoefficient != nil {
            guard scalar || ball else { throw SteelConfigurationError.unsupported("joint friction requires a hinge, slider, ball or D6 degree of freedom") }
        }
        if stiffness != nil || damping != nil || (passiveStiffness != nil && !ballSpring) || springReference != nil {
            guard scalar else { throw SteelConfigurationError.unsupported("position drives and springs require a scalar-coordinate DOF") }
        }
    }

    func massAndFriction(_ current: F3) -> F3 {
        F3(armature ?? current.x, friction ?? current.y, frictionLoadCoefficient ?? current.z)
    }

    func validate() throws {
        guard axis.map({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite && abs($0).max() > 0 }) ?? true else {
            throw SteelConfigurationError.unsupported("a joint axis must be a nonzero finite direction")
        }
        guard effortLimit.map({ !$0.isNaN }) ?? true else {
            throw SteelConfigurationError.unsupported("a drive effort limit cannot be NaN")
        }
        guard lower.map({ !$0.isNaN && $0 < .infinity }) ?? true,
              upper.map({ !$0.isNaN && $0 > -.infinity }) ?? true,
              velocityLimit.map({ !$0.isNaN && $0 > 0 }) ?? true else {
            throw SteelConfigurationError.unsupported("invalid lower, upper or positive velocity limit")
        }
        let coefficients = [armature, stiffness, damping, passiveStiffness, passiveDamping, friction, frictionLoadCoefficient].compactMap { $0 }
        guard coefficients.allSatisfy({ $0.isFinite && $0 >= 0 }), springReference?.isFinite != false else {
            throw SteelConfigurationError.unsupported("DOF coefficients must be finite and nonnegative; the reference must be finite")
        }
    }
}

func steelValidateContactMaterial(friction: Float?, restitution: Float?) throws {
    guard friction.map({ $0.isFinite && $0 >= 0 }) ?? true,
          restitution.map({ $0.isFinite && (0...1).contains($0) }) ?? true else {
        throw SteelConfigurationError.unsupported("friction must be finite and nonnegative; restitution must be in [0, 1]")
    }
}

extension SteelModel {
    /// A local body's collider slot (body -1 selects static colliders), expanded into the
    /// collision producer's leaf identities for terrains represented by multiple convex pieces.
    func editedCollider(body: Int, slot: Int) throws -> SteelEditedCollider {
        try SteelEditedCollider(body: body, slot: slot, owners: contactBodyOfShape, sources: contactShapeSources)
    }

    func builtinColliderID(body: Int, slot: Int) -> Int {
        builtInShapeID(body: body >= 0 ? body : (groundEnabled ? -1 : -2) - slot)
    }

    fileprivate mutating func setBuiltinMaterial(body: Int, slot: Int, worlds: Set<Int>, friction: Float?, restitution: Float?) throws {
        try steelValidateContactMaterial(friction: friction, restitution: restitution)
        let count = bodyCount / worldCount
        guard body >= -1, body < count, slot >= 0, worlds.allSatisfy({ (0..<worldCount).contains($0) }) else {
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
            guard slot == 0 && bodyShape[body] != .none else { throw SteelConfigurationError.unsupported("unknown built-in collider") }
            for w in worlds {
                if let friction { bodyFriction[w * count + body] = friction }
                if let restitution { bodyRestitution[w * count + body] = restitution }
            }
        }
    }
    var sleepNodes: [SIMD2<UInt32>] {
        let model = self, prescribed = kinematicArticulations
        var constrained = Set((model.closureBodyA + model.closureBodyB).filter { $0 >= 0 }.map {
            model.jointArticulation[Int($0)]
        })
        if !model.mimicConstraints.isEmpty {
            let owners = model.dofJoint
            for mimic in model.mimicConstraints {
                constrained.insert(model.jointArticulation[Int(owners[mimic.followerDof])])
                constrained.insert(model.jointArticulation[Int(owners[mimic.leaderDof])])
            }
        }
        return (0..<model.articulationCount).map { art -> SIMD2<UInt32> in
            let dofs = Int(model.articulationDofStart[art])..<Int(model.articulationDofStart[art + 1])
            let driven = dofs.contains { model.targetKe[$0] > 0 || model.targetKd[$0] > 0 || model.passiveStiffness[$0] > 0 }
            let fixedBoundary = prescribed[art] || dofs.isEmpty
            let root = model.jointType[Int(model.articulationJointStart[art])]
            let eligible = !fixedBoundary && !driven && !constrained.contains(Int32(art))
            var support: UInt32 = root != SteelJointType.free.rawValue && root != SteelJointType.distance.rawValue ? 1 : 0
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

    fileprivate func checkedSpecialization(_ edited: Self) throws -> Self {
        if !kineticFlowsDisabled {
            guard freeRotationFlows == edited.freeRotationFlows,
                  centroidalTranslationFlows == edited.centroidalTranslationFlows,
                  scalarKineticArticulations == edited.scalarKineticArticulations,
                  SteelLinkedFlow.eligibility(self) == SteelLinkedFlow.eligibility(edited) else {
                throw SteelConfigurationError.unsupported("model update changes the compiled kinetic flow")
            }
        }
        return edited
    }

    fileprivate func replacingDOFs(_ dofs: [Int], _ update: SteelJointDOFUpdate, nativeBallSpring: Bool) throws -> Self {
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
            try update.validateCoordinate(scalar: type.hasScalarCoordinates, ball: type == .ball,
                                          currentLower: limitLower[d], currentUpper: limitUpper[d],
                                          ballSpring: type == .ball && nativeBallSpring)
            if let v = update.lower { edited.limitLower[d] = v }
            if let v = update.upper { edited.limitUpper[d] = v }
            if let v = update.velocityLimit { edited.velocityLimit[d] = v }
            if jointIsPrescribed(joint) {
                if let raw = edited.prescribedDOFProperties[d] { edited.prescribedDOFProperties[d] = update.massAndFriction(raw) }
            } else {
                let value = update.massAndFriction(F3(armature[d], jointFriction[d], jointFrictionLoadCoefficient[d]))
                edited.armature[d] = value.x
                edited.jointFriction[d] = value.y
                edited.jointFrictionLoadCoefficient[d] = value.z
            }
            if let axis = update.normalizedAxis {
                let j = joint
                if type == .d6 {
                    edited.jointDofAxis[d] = axis
                    if !edited.solveDofAxes.isEmpty { edited.solveDofAxes[d] = axis }
                    edited.refreshD6Axes(j)
                } else {
                    edited.jointAxis[j] = axis
                }
            }
            if let cap = update.effortLimit {
                edited.effortLimit[d] = SteelModel.driveEffortBound(cap, augmented: clampsExplicitDriveEffort[d])
            }
            if let v = update.stiffness { edited.targetKe[d] = v }
            if let v = update.damping { edited.targetKd[d] = v }
            if let v = update.passiveStiffness { edited.passiveStiffness[d] = v }
            if let v = update.passiveDamping { edited.passiveDamping[d] = v }
            if let v = update.springReference { edited.springReference[d] = v }
        }
        return try checkedSpecialization(edited)
    }
    fileprivate func replacingPrescription(_ bodies: [Int], edit: SteelBodyPrescriptionEdit) throws -> Self {
        var edited = self
        for b in bodies {
            guard bodyMass.indices.contains(b), let j = jointChild.firstIndex(of: Int32(b)) else {
                throw SteelConfigurationError.unsupported("invalid prescribed body")
            }
            guard edit.changes(jointIsPrescribed(j)) else { continue }
            try edit.validate(initiallyElided: initiallyElidedBodies.contains(b), crossArticulationParent:
                closureBodyA.indices.contains { c in
                    guard closureBodyA[c] == Int32(b), closureBodyB[c] >= 0 else { return false }
                    return jointArticulation[Int(closureBodyB[c])] != jointArticulation[j]
                })
            edited.bodyMotionParameters[b].w = edit.prescribed ? 1 : 0
            for d in Int(jointQdStart[j])..<Int(jointQdStart[j + 1]) {
                let values = edit.response(current: F3(armature[d], jointFriction[d], jointFrictionLoadCoefficient[d]),
                                           saved: &edited.prescribedDOFProperties[d])
                edited.armature[d] = values.x
                edited.jointFriction[d] = values.y
                edited.jointFrictionLoadCoefficient[d] = values.z
            }
        }
        return try checkedSpecialization(edited)
    }

    fileprivate func replacingBodyGravity(_ bodies: [Int], enabled: Bool) throws -> Self {
        guard bodies.allSatisfy({ bodyGravityScale.indices.contains($0) }) else {
            throw SteelConfigurationError.unsupported("invalid gravity body")
        }
        var edited = self
        for b in bodies { edited.bodyGravityScale[b] = enabled ? 1 : 0 }
        return try checkedSpecialization(edited)
    }

    fileprivate func replacingFrames(_ bodies: [Int], _ update: SteelLinkFrameUpdate) throws -> Self {
        try update.validate()
        var edited = self
        for b in bodies {
            guard bodyMass.indices.contains(b), let j = jointChild.firstIndex(of: Int32(b)) else {
                throw SteelConfigurationError.unsupported("body has no joint")
            }
            if update.parent != nil || update.child != nil {
                if let p = update.parent { edited.jointXp[j] = p }
                if let c = update.child { edited.jointXc[j] = c }
            }
            if let com = update.com { edited.bodyCom[b] = com }
        }
        return try checkedSpecialization(edited)
    }

    fileprivate func replacingBodyMotion(_ bodies: [Int], _ update: SteelBodyMotionUpdate) throws -> Self {
        try update.validate()
        guard bodies.allSatisfy(bodyMotionParameters.indices.contains) else {
            throw SteelConfigurationError.unsupported("body index out of range")
        }
        var edited = self
        for b in bodies {
            if let v = update.linearDamping { edited.bodyMotionParameters[b].y = v }
            if let v = update.angularDamping { edited.bodyMotionParameters[b].x = v }
            if let v = update.maxDepenetrationSpeed { edited.bodyMotionParameters[b].z = SteelBodyMotionUpdate.depenetrationBound(v) }
            if let v = update.maxLinearSpeed { edited.bodySpeedLimits[b].x = SteelBodyMotionUpdate.bound(v) }
            if let v = update.maxAngularSpeed { edited.bodySpeedLimits[b].y = SteelBodyMotionUpdate.bound(v) }
            guard update.maxLinearSpeed != nil || update.maxAngularSpeed != nil,
                  let j = standaloneFreeJoint(body: b) else { continue }
            let start = Int(jointQdStart[j])
            for k in 0..<6 {
                let value = k < 3 ? update.maxLinearSpeed : update.maxAngularSpeed
                if let value { edited.velocityLimit[start + k] = value > 0 ? value : .infinity }
            }
        }
        return try checkedSpecialization(edited)
    }

    fileprivate func standaloneFreeJoint(body: Int) -> Int? {
        guard let j = jointChild.firstIndex(of: Int32(body)), jointType[j] == SteelJointType.free.rawValue else { return nil }
        let art = Int(jointArticulation[j])
        return articulationJointStart[art + 1] - articulationJointStart[art] == 1 ? j : nil
    }

    fileprivate func replacingBodyInertia(_ bodies: [Int], mass: Float, inertia: F3, axes: Quat) throws -> Self {
        try steelValidateBodyInertia(mass: mass, inertia: inertia)
        guard bodies.allSatisfy({ bodyMass.indices.contains($0) && bodyMass[$0] > 0 }) else {
            throw SteelConfigurationError.unsupported("inertial update requires an existing massive body")
        }
        let identity = Quat(real: 1, imag: .zero)
        guard kineticFlowsDisabled || axes.vector == identity.vector else {
            throw SteelConfigurationError.unsupported("changing principal axes requires the semi-implicit integrator")
        }
        var edited = self
        if edited.bodyInertiaAxes.isEmpty && axes.vector != identity.vector {
            edited.bodyInertiaAxes = Array(repeating: identity, count: bodyCount)
        }
        for b in bodies {
            edited.bodyMass[b] = mass
            edited.bodyInertia[b] = inertia
            if !edited.bodyInertiaAxes.isEmpty { edited.bodyInertiaAxes[b] = axes }
        }
        if !edited.bodyInertiaAxes.isEmpty && edited.bodyInertiaAxes.allSatisfy({ $0.vector == identity.vector }) {
            edited.bodyInertiaAxes.removeAll()
        }
        return try checkedSpecialization(edited)
    }
}

extension SteelCPUSolver {
    public func updateBodyMotion(_ bodies: [Int], _ update: SteelBodyMotionUpdate) throws {
        model = try model.replacingBodyMotion(bodies, update)
        speedLimitedArticulations = model.speedLimitedArticulations
    }

    public func setBodyPrescribed(_ bodies: [Int], prescribed: Bool) throws {
        let edit = SteelBodyPrescriptionEdit(prescribed: prescribed)
        let updated = try model.replacingPrescription(bodies, edit: edit)
        let bodies = bodies.filter { edit.changes(model.bodyMotionParameters[$0].w != 0) }
        guard !bodies.isEmpty else { return }
        model = updated
        bodyHasResponseDof = model.bodyHasResponseDof
        kinematicArticulations = model.kinematicArticulations
        frictionLoadArticulations = model.frictionLoadArticulations
        prescribedDofs = (0..<model.jointCount).filter(model.jointIsPrescribed).flatMap {
            Int(model.jointQdStart[$0])..<Int(model.jointQdStart[$0 + 1])
        }
        speedLimitedArticulations = model.speedLimitedArticulations
        finishModelEdit(.prescription, bodies: bodies)
    }

    public func setBodyGravity(_ bodies: [Int], enabled: Bool) throws {
        model = try model.replacingBodyGravity(bodies, enabled: enabled)
    }

    public func updateLinkFrames(_ bodies: [Int], _ update: SteelLinkFrameUpdate) throws {
        model = try model.replacingFrames(bodies, update)
        finishModelEdit(.frames(update), bodies: bodies)
    }

    public func updateShapeMaterial(body: Int, slot: Int = 0, world: Int? = nil, friction: Float? = nil, restitution: Float? = nil) throws {
        let worlds = world.map { Set([$0]) } ?? Set(0..<model.worldCount)
        try model.setBuiltinMaterial(body: body, slot: slot, worlds: worlds, friction: friction, restitution: restitution)
        let edit = SteelLiveModelEdit.material(model.builtinColliderID(body: body, slot: slot))
        edit.finish(refreshMass: invalidateMassMatrix, invalidate: { invalidateContactHistory($0, worlds: worlds) }, wake: {})
    }

    public func updateJointDOFs(_ dofs: [Int], _ update: SteelJointDOFUpdate) throws {
        guard !jointFrictionLoad.isEmpty || (update.frictionLoadCoefficient ?? 0) == 0 else {
            throw SteelConfigurationError.unsupported("load-dependent joint friction coefficients were zero at construction")
        }
        model = try model.replacingDOFs(dofs, update, nativeBallSpring: options.integrator != .semiImplicitEuler)
        if update.frictionLoadCoefficient != nil { frictionLoadArticulations = model.frictionLoadArticulations }
        if update.velocityLimit != nil { speedLimitedArticulations = model.speedLimitedArticulations }
        let owners = model.dofJoint
        finishModelEdit(.joint(update), bodies: dofs.map { Int(model.jointChild[Int(owners[$0])]) })
    }

    public func setBodyInertia(_ bodies: [Int], mass: Float, tensor: simd_float3x3) throws {
        let value = try SteelBodyInertiaTensor(mass: mass, tensor: tensor)
        try setBodyInertia(bodies, mass: mass, inertia: value.moments, axes: value.axes)
    }

    public func setBodyInertia(_ bodies: [Int], mass: Float, inertia: F3) throws {
        try setBodyInertia(bodies, mass: mass, inertia: inertia, axes: Quat(real: 1, imag: .zero))
    }

    private func setBodyInertia(_ bodies: [Int], mass: Float, inertia: F3, axes: Quat) throws {
        model = try model.replacingBodyInertia(bodies, mass: mass, inertia: inertia, axes: axes)
        finishModelEdit(.inertia, bodies: bodies)
    }

    private func finishModelEdit(_ edit: SteelLiveModelEdit, bodies: [Int]) {
        edit.finish(refreshMass: invalidateMassMatrix, invalidate: {
            invalidateContactHistory($0, worlds: Set(bodies.map { Int(model.bodyWorld[$0]) }))
        }, wake: {})
    }

    private func invalidateContactHistory(_ edit: SteelEditedContactHistory, worlds: Set<Int>) {
        for i in previousMatchWitnesses.indices {
            let pair = previousMatchWitnesses[i].pair
            if worlds.contains(Int(pair.x)), edit.affects(Int(pair.y), Int(pair.z)) { previousMatchWitnesses[i].impulse = .zero }
        }
        let rows = SteelWarmLayout.rowsPerPair
        func clearImpulse(_ identity: Int) {
            for i in identity * rows..<(identity + 1) * rows { warmLambda[i] = 0 }
        }
        for p in pairBodyA.indices where worlds.contains(model.pairWorld(pairBodyA[p], pairBodyB[p]))
            && edit.affects(model.builtInShapeID(body: Int(pairBodyA[p])), model.builtInShapeID(body: Int(pairBodyB[p]))) { clearImpulse(p) }
        for (key, id) in externalPairIdentity where worlds.contains(Int(key.world))
            && edit.affects(Int(key.shapeA), Int(key.shapeB), sources: model.contactShapeSources) { clearImpulse(id) }
        for pair in Array(frictionPatchHistory.keys) where worlds.contains(pair.world) {
            var history = frictionPatchHistory[pair]!
            for i in history.records.indices {
                let shapes = history.records[i].shapes
                let affects = shapes.map { edit.affects(Int($0.x), Int($0.y), sources: model.contactShapeSources) }
                    ?? edit.affects(model.builtInShapeID(body: pair.bodyA), model.builtInShapeID(body: pair.bodyB))
                if affects { history.records[i].tangentImpulse = .zero }
            }
            frictionPatchHistory[pair] = history
        }
    }
}

extension SteelMetalSolver {
    public func updateBodyMotion(_ bodies: [Int], _ update: SteelBodyMotionUpdate) throws {
        let edited = try model.replacingBodyMotion(bodies, update)
        let comBuffer = bModel["bodyCom"]!
        let hasDampingTable = comBuffer.length >= 2 * model.bodyCount * MemoryLayout<SIMD4<Float>>.stride
        guard hasDampingTable || (update.linearDamping == nil && update.angularDamping == nil),
              bModel["bodyMotionParams"] != nil || update.maxDepenetrationSpeed == nil else {
            throw SteelConfigurationError.unsupported("live body damping and correction bounds require Newton integration or authored tables")
        }
        model = edited
        usesBodyCorrectionLimits = model.bodyMotionParameters.contains { $0.z > 0 }
        let com = comBuffer.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let correction = bModel["bodyMotionParams"]?.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let params = bModel["dofParams"]!.contents().assumingMemoryBound(to: Float.self)
        for b in bodies {
            if hasDampingTable { com[model.bodyCount + b] = model.bodyMotionParameters[b] }
            correction?[b] = model.bodyMotionParameters[b]
            if update.maxLinearSpeed != nil || update.maxAngularSpeed != nil, let j = model.standaloneFreeJoint(body: b) {
                for d in Int(model.jointQdStart[j])..<Int(model.jointQdStart[j + 1]) {
                    params[4 * model.dofCount + d] = model.velocityLimit[d]
                }
            }
        }
        finishModelEdit(.bodyMotion, bodies: bodies)
    }

    public func setBodyPrescribed(_ bodies: [Int], prescribed: Bool) throws {
        guard supportsPrescription else {
            throw SteelConfigurationError.unsupported("live prescription requires Newton integration")
        }
        let edit = SteelBodyPrescriptionEdit(prescribed: prescribed)
        let updated = try model.replacingPrescription(bodies, edit: edit)
        let bodies = bodies.filter { edit.changes(model.bodyMotionParameters[$0].w != 0) }
        guard !bodies.isEmpty else { return }
        model = updated
        hasPrescribedMotion = model.bodyMotionParameters.contains { $0.w != 0 }
        bodyHasResponseDof = model.bodyHasResponseDof
        let response = bModel["bodyResponds"]!.contents().assumingMemoryBound(to: UInt32.self)
        for b in bodyHasResponseDof.indices { response[b] = bodyHasResponseDof[b] ? 1 : 0 }
        let flagTable = bModel["artRootIsFree"]!.contents().assumingMemoryBound(to: Int32.self)
        let topo = bModel["topo"]!.contents().assumingMemoryBound(to: Int32.self)
        let rootBase = model.articulationJointStart.count + model.articulationDofStart.count + model.articulationDofCount.count
        for (a, isolated) in model.kinematicArticulations.enumerated() {
            flagTable[a] = isolated ? flagTable[a] | 16 : flagTable[a] & ~16
            topo[rootBase + a] = flagTable[a]
        }
        let centres = bModel["bodyCom"]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let params = bModel["dofParams"]!.contents().assumingMemoryBound(to: Float.self)
        let n = model.dofCount
        for b in bodies {
            centres[b].w = model.bodyMotionParameters[b].w
            let j = model.jointChild.firstIndex(of: Int32(b))!
            for d in Int(model.jointQdStart[j])..<Int(model.jointQdStart[j + 1]) {
                params[d] = model.armature[d]
                params[9 * n + d] = model.jointFriction[d]
                if bModel["dofParams"]!.length >= 12 * n * 4 {
                    params[11 * n + d] = model.jointFrictionLoadCoefficient[d]
                }
            }
        }
        if options.sleepEnabled {
            let records = bModel["sleepNodes"]!.contents().assumingMemoryBound(to: SIMD2<UInt32>.self)
            for (i, value) in model.sleepNodes.enumerated() { records[i] = value }
        }
        finishModelEdit(.prescription, bodies: bodies)
    }

    public func setBodyGravity(_ bodies: [Int], enabled: Bool) throws {
        model = try model.replacingBodyGravity(bodies, enabled: enabled)
        let records = bModel["bodyInertia"]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for b in bodies { records[b].w = model.bodyGravityScale[b] }
        hasLiveBodyGravity = model.bodyGravityScale.contains { $0 != 1 }
        finishModelEdit(.gravity, bodies: bodies)
    }

    public func updateLinkFrames(_ bodies: [Int], _ update: SteelLinkFrameUpdate) throws {
        model = try model.replacingFrames(bodies, update)
        func write(_ transform: Transform, _ table: String, _ joint: Int) {
            let records = bModel[table]!.contents().assumingMemoryBound(to: XFormGPU.self)
            records[joint] = XFormGPU(p: SIMD4(transform.position, 0), q: transform.rotation.vector)
        }
        let centres = bModel["bodyCom"]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for b in bodies {
            let j = model.jointChild.firstIndex(of: Int32(b))!
            if let p = update.parent { write(p, "jointXp", j) }
            if let c = update.child { write(c, "jointXc", j) }
            if let com = update.com { centres[b] = SIMD4(com, centres[b].w) }
        }
        finishModelEdit(.frames(update), bodies: bodies)
    }

    public func updateShapeMaterial(body: Int, slot: Int = 0, world: Int? = nil, friction: Float? = nil, restitution: Float? = nil) throws {
        try updateShapeMaterial(body: body, slot: slot, world: world, update: .init(friction: friction, restitution: restitution))
    }

    public func updateShapeMaterial(body: Int, slot: Int = 0, world: Int? = nil, update: SteelShapeMaterialUpdate) throws {
        try update.validate()
        let worlds = world.map { Set([$0]) } ?? Set(0..<model.worldCount)
        var edited = model
        try edited.setBuiltinMaterial(body: body, slot: slot, worlds: worlds, friction: update.friction, restitution: update.restitution)
        if update.hasExtendedFields {
            try checkMaterialRows(update)
            let count = edited.bodyCount / edited.worldCount
            let keys = body >= 0 ? worlds.map { $0 * count + body } : [-1 - slot - (edited.groundEnabled ? 0 : 1)]
            for key in keys {
                let raw = edited.rawBuiltinAngular(key).applying(update)
                try raw.validateRows(available: supportsFreeAngularMaterials, fixedNormal: options.frictionModel.coupledMode == 0)
                edited.builtinAngularMaterial[key] = raw
                if let radius = update.minTorsionalPatchRadius {
                    if key >= 0 {
                        if edited.bodyTorsionRadius.isEmpty { edited.bodyTorsionRadius = Array(repeating: 0, count: edited.bodyCount) }
                        edited.bodyTorsionRadius[key] = radius
                    } else if key == -1 {
                        edited.groundTorsionRadius = radius
                    } else {
                        if edited.staticTorsionRadius.isEmpty { edited.staticTorsionRadius = Array(repeating: 0, count: edited.staticShapes.count) }
                        edited.staticTorsionRadius[-2 - key] = radius
                    }
                }
                if key >= 0 {
                    edited.bodyAngularFriction[key] = raw.effective
                    if let adhesion = update.adhesion {
                        if edited.bodyAdhesion.isEmpty { edited.bodyAdhesion = Array(repeating: 0, count: edited.bodyCount) }
                        edited.bodyAdhesion[key] = adhesion
                    }
                } else if key == -1 {
                    edited.groundAngularFriction = raw.effective
                    if let adhesion = update.adhesion { edited.groundAdhesion = adhesion }
                } else {
                    let i = -2 - key
                    if edited.staticAngularFriction.isEmpty { edited.staticAngularFriction = Array(repeating: .zero, count: edited.staticShapes.count) }
                    edited.staticAngularFriction[i] = raw.effective
                    if let adhesion = update.adhesion {
                        if edited.staticAdhesion.isEmpty { edited.staticAdhesion = Array(repeating: 0, count: edited.staticShapes.count) }
                        edited.staticAdhesion[i] = adhesion
                    }
                }
            }
            for key in keys {
                if let radius = update.minTorsionalPatchRadius {
                    let i = key >= 0 ? key : edited.bodyCount - 1 - key
                    bModel["torsionRadii"]?.contents().assumingMemoryBound(to: Float.self)[i] = radius
                }
                if key >= 0 {
                    let a = bModel["bodyAngularFriction"]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
                    a[key].x = edited.bodyAngularFriction[key].x
                    a[key].y = edited.bodyAngularFriction[key].y
                    if let force = update.adhesion { bModel["bodyAdhesion"]?.contents().assumingMemoryBound(to: Float.self)[key] = force }
                } else if key < -1 {
                    let i = -2 - key
                    bModel["staticAngularFriction"]!.contents().assumingMemoryBound(to: SIMD2<Float>.self)[i] = edited.staticAngularFriction[i]
                    if let force = update.adhesion { bModel["staticAdhesion"]?.contents().assumingMemoryBound(to: Float.self)[i] = force }
                }
            }
            builtinAdhesiveCount = (edited.groundAdhesion > 0 ? 1 : 0) + edited.bodyAdhesion.filter { $0 > 0 }.count
                + edited.staticAdhesion.filter { $0 > 0 }.count
        }
        model = edited
        if body >= 0 {
            let count = model.bodyCount / model.worldCount
            let mu = bModel["bodyFriction"]!.contents().assumingMemoryBound(to: Float.self)
            let bounce = bModel["bodyRestitution"]!.contents().assumingMemoryBound(to: Float.self)
            for w in worlds { mu[w * count + body] = model.bodyFriction[w * count + body]; bounce[w * count + body] = model.bodyRestitution[w * count + body] }
        } else if !model.groundEnabled || slot > 0 {
            let index = slot - (model.groundEnabled ? 1 : 0)
            bModel["staticFriction"]!.contents().assumingMemoryBound(to: Float.self)[index] = model.staticFriction[index]
            bModel["staticRestitution"]!.contents().assumingMemoryBound(to: Float.self)[index] = model.staticRestitution[index]
        }
        finishShapeEdit(.material(model.builtinColliderID(body: body, slot: slot)), worlds: worlds, body: body)
    }

    func finishShapeEdit(_ edit: SteelLiveModelEdit, worlds: Set<Int>, body: Int) {
        let perWorld = model.bodyCount / model.worldCount
        edit.finish(refreshMass: invalidateMassMatrix, invalidate: { invalidateContactHistory($0, worlds: worlds) }, wake: {
            guard options.sleepEnabled else { return }
            let targets = worlds.flatMap { w -> [Int] in
                let first = w * perWorld, index = body < 0 ? -1 : first + body
                let support = index < 0 || model.bodyMotionParameters[index].w != 0 || !bodyHasResponseDof[index]
                return edit.wakeTargets(owner: index, isSupport: support) { Array(first..<(first + perWorld)) }
            }
            wake(bodies: targets, holdSteps: 1)
        })
    }

    public func updateJointDOFs(_ dofs: [Int], _ update: SteelJointDOFUpdate) throws {
        let edited = try model.replacingDOFs(dofs, update, nativeBallSpring: options.integrator != .semiImplicitEuler)
        guard hasCompiledPassiveMaterial || !edited.passiveStiffness.contains(where: { $0 > 0 })
            && !edited.passiveDamping.contains(where: { $0 > 0 }) else {
            throw SteelConfigurationError.unsupported("activating passive joint material requires rebuilding this solver")
        }
        guard hasCompiledLimitedDrive || !edited.hasLimitedDrive else {
            throw SteelConfigurationError.unsupported("activating a velocity-limited drive requires rebuilding this solver")
        }
        if update.velocityLimit != nil && !hasCompiledVelocityPrescale && !edited.speedLimitedArticulations.isEmpty {
            throw SteelConfigurationError.unsupported("activating the first velocity limit requires rebuilding this solver")
        }
        guard hasCompiledFrictionLoad || (update.frictionLoadCoefficient ?? 0) == 0 else {
            throw SteelConfigurationError.unsupported("load-dependent joint friction coefficients were zero at construction")
        }
        model = edited
        if update.passiveStiffness != nil || update.passiveDamping != nil {
            usesPassiveMaterial = edited.passiveStiffness.contains { $0 > 0 } || edited.passiveDamping.contains { $0 > 0 }
        }
        if update.velocityLimit != nil {
            prescalesJointVelocities = edited.velocityLimit.contains { $0 > 0 && $0.isFinite }
        }
        if update.velocityLimit != nil || update.stiffness != nil || update.damping != nil || update.effortLimit != nil {
            clampsDrivenVelocities = edited.hasLimitedDrive
        }
        if update.lower != nil || update.upper != nil { hasJointPositionLimits = edited.hasScalarPositionLimits }
        let params = bModel["dofParams"]!.contents().assumingMemoryBound(to: Float.self)
        let owners = model.dofJoint, n = model.dofCount
        let bodies = dofs.map { Int(model.jointChild[Int(owners[$0])]) }
        if let axis = update.normalizedAxis {
            let records = bModel["jointAxis"]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            for j in Set(dofs.map { Int(owners[$0]) }) {
                if model.jointType[j] == SteelJointType.d6.rawValue {
                    for d in Int(model.jointQdStart[j])..<Int(model.jointQdStart[j + 1]) {
                        records[model.jointCount + d] = SIMD4(model.solveAxis(d), 0)
                    }
                } else { records[j] = SIMD4(axis, records[j].w) }
            }
        }
        for d in dofs {
            params[d] = model.armature[d]
            params[n + d] = model.targetKe[d]
            params[2 * n + d] = model.targetKd[d]
            params[3 * n + d] = model.clampsExplicitDriveEffort[d] ? -model.effortLimit[d] : model.effortLimit[d]
            params[4 * n + d] = model.velocityLimit[d]
            params[5 * n + d] = model.limitLower[d]
            params[6 * n + d] = model.limitUpper[d]
            params[7 * n + d] = model.passiveStiffness[d]
            params[8 * n + d] = model.passiveDamping[d]
            params[9 * n + d] = model.jointFriction[d]
            if hasCompiledFrictionLoad { params[11 * n + d] = model.jointFrictionLoadCoefficient[d] }
            params[10 * n + d] = model.springReference[d]
        }
        if options.sleepEnabled {
            let records = bModel["sleepNodes"]!.contents().assumingMemoryBound(to: SIMD2<UInt32>.self)
            for (i, value) in model.sleepNodes.enumerated() { records[i] = value }
        }
        finishModelEdit(.joint(update), bodies: bodies)
    }

    /// Updates the model tables in place. Call between completed GPU runs. Factor refresh is
    /// forced even when the simulation normally reuses its factor for several steps.
    public func setBodyInertia(_ bodies: [Int], mass: Float, tensor: simd_float3x3) throws {
        let value = try SteelBodyInertiaTensor(mass: mass, tensor: tensor)
        try setBodyInertia(bodies, mass: mass, inertia: value.moments, axes: value.axes)
    }

    public func setBodyInertia(_ bodies: [Int], mass: Float, inertia: F3) throws {
        try setBodyInertia(bodies, mass: mass, inertia: inertia, axes: Quat(real: 1, imag: .zero))
    }

    private func setBodyInertia(_ bodies: [Int], mass: Float, inertia: F3, axes: Quat) throws {
        let edited = try model.replacingBodyInertia(bodies, mass: mass, inertia: inertia, axes: axes)
        if !edited.bodyInertiaAxes.isEmpty {
            let planeBytes = edited.bodyCount * MemoryLayout<SIMD4<Float>>.stride
            let current = bModel["bodyInertia"]!
            if current.length < 2 * planeBytes {
                guard let expanded = device.makeBuffer(length: 2 * planeBytes, options: .storageModeShared) else {
                    throw SteelMetalRunError.scratchAllocationFailed(name: "principal inertia axes", bytes: 2 * planeBytes)
                }
                memcpy(expanded.contents(), current.contents(), planeBytes)
                bModel["bodyInertia"] = expanded
            }
            let rotations = (bModel["bodyInertia"]!.contents() + planeBytes).assumingMemoryBound(to: SIMD4<Float>.self)
            if model.bodyInertiaAxes.isEmpty {
                for (b, rotation) in edited.bodyInertiaAxes.enumerated() { rotations[b] = rotation.vector }
            } else {
                for b in bodies { rotations[b] = axes.vector }
            }
        }
        model = edited
        let masses = bModel["bodyMass"]!.contents().assumingMemoryBound(to: Float.self)
        let tensors = bModel["bodyInertia"]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for b in bodies {
            masses[b] = mass
            tensors[b] = SIMD4(inertia, tensors[b].w)
        }
        finishModelEdit(.inertia, bodies: bodies)
    }

    private func finishModelEdit(_ edit: SteelLiveModelEdit, bodies: [Int]) {
        edit.finish(refreshMass: invalidateMassMatrix, invalidate: {
            invalidateContactHistory($0, worlds: Set(bodies.map { Int(model.bodyWorld[$0]) }))
        }, wake: { wake(bodies: bodies, holdSteps: 1) })
    }

    private func invalidateContactHistory(_ edit: SteelEditedContactHistory, worlds: Set<Int>) {
        invalidateCompoundPatchHistory(edit, worlds: worlds)
        if let residentContactPreparation {
            residentContactPreparation.invalidateContactHistory(edit, worlds: worlds)
            return
        }
        contactMatcher?.invalidate(edit, worlds: worlds)
        if lastRunUsedExternalContacts == true || contactStorage == .externalOnly {
            for (key, id) in externalPairIdentities where worlds.contains(Int(key.world))
                && edit.affects(Int(key.shapeA), Int(key.shapeB), sources: model.contactShapeSources) {
                invalidateContactHistory(pair: Int(id), edit: edit)
            }
        } else {
            let starts = bModel["worldPairStart"]!.contents().assumingMemoryBound(to: Int32.self)
            let a = bModel["pairBodyA"]!.contents().assumingMemoryBound(to: Int32.self)
            let b = bModel["pairBodyB"]!.contents().assumingMemoryBound(to: Int32.self)
            for w in worlds {
                for id in Int(starts[w])..<Int(starts[w + 1]) where
                    edit.affects(model.builtInShapeID(body: Int(a[id])), model.builtInShapeID(body: Int(b[id]))) {
                    invalidateContactHistory(pair: id, edit: edit)
                }
            }
        }
    }

    func invalidateContactHistory(pair id: Int, edit: SteelEditedContactHistory) {
        let rows = SteelWarmLayout.rowsPerPair
        memset(bWarmStore.contents() + id * rows * 4, 0, rows * 4)
        if edit.retireWitnesses {
            clearPatchHistory(pair: id)
            if let normals = bNewtonWarmNormals {
                memset(normals.contents() + id * Self.slotsPerPair * 16, 0, Self.slotsPerPair * 16)
            }
        } else if options.frictionModel != .steelMetal {
            let pair = bFrictionPatches.contents() + id * Self.frictionPatchPairStride
            invalidateNewtonAnchors(pair, retireWitnesses: false)
        }
    }

    private func invalidateCompoundPatchHistory(_ edit: SteelEditedContactHistory, worlds: Set<Int>) {
        guard let saved = compoundPatches?.history else { return }
        let stride = CompoundPatches.savedStride, count = capacity.maxContactPairsPerWorld
        for w in worlds {
            let base = saved.contents() + w * count * stride
            // SavedCompoundPair starts with the key, material, and state. Only entry zero holds the count.
            let header = base.assumingMemoryBound(to: SIMD4<UInt32>.self)
            for i in 0..<min(Int(header[2].z), count) {
                let pair = base + i * stride
                let record = pair.assumingMemoryBound(to: SIMD4<Int32>.self)
                guard edit.affects(Int(record[0].z), Int(record[0].w), sources: model.contactShapeSources) else { continue }
                if edit.retireWitnesses { record[2].y = 0 } // A changed leaf cannot repeat the frozen footprint.
                invalidateNewtonAnchors(pair + 48, retireWitnesses: edit.retireWitnesses)
            }
        }
    }

    private func invalidateNewtonAnchors(_ pair: UnsafeMutableRawPointer, retireWitnesses: Bool) {
        // Keep the two previous poses, build stamp, and unaffected support records.
        let records = (pair + 96).assumingMemoryBound(to: SIMD4<Float>.self)
        for slot in 0..<Self.slotsPerPair {
            let at = 7 * slot
            if retireWitnesses { records[at + 6].x = 0 } // FrictionAnchorRecord.meta.x (valid)
            for field in 1...3 { records[at + field].w = 0 } // local friction impulse
        }
    }
}

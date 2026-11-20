import Foundation

/// Newton `SolverSteel(solve_mode=...)`: how a substep's rows are swept.
public enum SteelSolveMode: String, Codable, Sendable, CaseIterable, Hashable {
    /// Each world's rows in order, one SIMD group per world: batches of worlds. `SteelMetalSolver`
    /// and `SteelCPUSolver`, on a compiled model.
    case serial
    /// Contacts that share no body at the same time: one world, as fast as a frame can go.
    /// `ColoredSolver`, on a scene packed by `ColoredScenePacker` (Documentation/Colored.md).
    case colored
}

/// Newton `SolverSteel(articulated_contact_response=...)`: how contacts of
/// articulated bodies are solved.
public enum SteelArticulatedContactResponse: String, Sendable, CaseIterable, Hashable {
    /// Dense rows over the articulation's generalized coordinates,
    /// `Y = H^-1 J^T` per row; every row updates the generalized velocity
    /// immediately. Newton's default.
    case immediate
    /// Contact rows act on the touched bodies. Each body sees its own response
    /// from the factorization of its tree, with Newton's mass splitting where
    /// several contact-bearing bodies share a joint; after each sweep the
    /// accumulated impulses are propagated through the trees to the joint
    /// velocities. Joint limits, drives and velocity limits stay dense, as do
    /// contacts between two links of one articulation.
    case propagation
}

/// A configuration this backend does not support. Never silently replaced by
/// another one.
public enum SteelConfigurationError: Error, Equatable, CustomStringConvertible {
    /// The option or model is not supported here (Newton raises
    /// `NotImplementedError` for some of the same cases, e.g. loop closures
    /// with propagation).
    case unsupported(String)

    public var description: String {
        switch self {
        case .unsupported(let reason): return reason
        }
    }
}

/// The contact response of the serial solvers (`SteelSolveMode.serial`), which sweep each world's
/// rows in order, one SIMD group per world on Metal (Documentation/Modes.md).
public struct SteelSolverConfiguration: Sendable, Hashable, CustomStringConvertible {
    public var articulatedContactResponse: SteelArticulatedContactResponse

    public init(articulatedContactResponse: SteelArticulatedContactResponse = .immediate) {
        self.articulatedContactResponse = articulatedContactResponse
    }

    /// Newton's default: dense rows, `articulated_contact_response="immediate"`.
    public static let immediate = SteelSolverConfiguration(articulatedContactResponse: .immediate)
    /// Body-space contact rows, `articulated_contact_response="propagation"`.
    public static let propagation = SteelSolverConfiguration(articulatedContactResponse: .propagation)
    /// Newton's constructor defaults.
    public static let newtonDefault = immediate
    /// Every configuration this backend runs.
    public static let all: [SteelSolverConfiguration] = [immediate, propagation]

    public var description: String { articulatedContactResponse.rawValue }
}

enum SteelSweepPhase: Int { case internalRows, contact, velocityLimit }

extension SteelRowSchedule {
    func phase(sweep: Int, iterations: Int) -> (iteration: Int, phase: SteelSweepPhase?) {
        switch self {
        case .interleaved: return (sweep, nil)
        case .contactThenInternal:
            if sweep < iterations { return (sweep, .contact) }
            let tail = sweep - iterations
            return (tail / 2, tail.isMultiple(of: 2) ? .internalRows : .velocityLimit)
        case .phased:
            return (sweep / 3, SteelSweepPhase(rawValue: sweep % 3))
        }
    }
}

extension SteelModel {
    static let bilateralRowCapacity = 8

    /// Newton classifies only a single world-rooted FREE joint as a free rigid body.
    func usesFreeRigidContactRoute(body: Int) -> Bool {
        let art = Int(jointArticulation[body])
        return articulationRootIsFree[art] != 0 && articulationJointStart[art + 1] - articulationJointStart[art] == 1
    }

    /// Reasons this model cannot use the propagation response, or nil.
    /// Newton rejects loop-closing joints with propagation as well.
    func propagationUnsupportedReason() -> String? {
        if !closureBodyA.isEmpty {
            return "loop-closing joints are not supported with articulated contact response 'propagation' "
                + "(Newton raises NotImplementedError for the same case)"
        }
        return nil
    }

    /// A mimic row needs an independent scalar coordinate and its corresponding DOF on each side.
    func mimicUnsupportedReason() -> String? {
        if mimicConstraints.isEmpty { return nil }
        let owners = dofJoint
        for mimic in mimicConstraints {
            guard owners.indices.contains(mimic.followerDof), owners.indices.contains(mimic.leaderDof),
                mimic.followerDof != mimic.leaderDof, mimic.offset.isFinite, mimic.scale.isFinite
            else { return "invalid mimic DOF indices or coefficients" }
            let follower = Int(owners[mimic.followerDof]), leader = Int(owners[mimic.leaderDof])
            guard SteelJointType(rawValue: jointType[follower])?.hasScalarCoordinates == true,
                SteelJointType(rawValue: jointType[leader])?.hasScalarCoordinates == true,
                mimic.followerCoordinate == Int(jointQStart[follower] - jointQdStart[follower]) + mimic.followerDof,
                mimic.leaderCoordinate == Int(jointQStart[leader] - jointQdStart[leader]) + mimic.leaderDof,
                articulationWorld[Int(jointArticulation[follower])] == articulationWorld[Int(jointArticulation[leader])]
            else { return "mimic endpoints must be corresponding scalar coordinates and DOFs in one world" }
        }
        return nil
    }

    /// Checks combinations of serial solver options whose row schedules are incompatible.
    public func serialOptionsUnsupportedReason(
        _ options: SteelOptions, response: SteelArticulatedContactResponse
    ) -> String? {
        if let cap = options.speculativeContactGapMax, !cap.isFinite || cap < 0 { return "speculative_contact_gap_max must be finite and nonnegative" }
        if options.contactMatching != .disabled {
            guard options.matchPositionThreshold.isFinite && options.matchPositionThreshold >= 0,
                  (-1...1).contains(options.matchNormalDotThreshold) else { return "invalid contact matching thresholds" }
            if options.contactMatching == .sticky && options.contactReductionPolicy == .spatialExtremes {
                return "sticky contact matching is incompatible with body-pair reduction"
            }
        }
        if options.massMatrixInterval < 1 { return "update_mass_matrix_interval must be >= 1" }
        if !contactShapeAngularFriction.isEmpty && (contactShapeAngularFriction.count != contactBodyOfShape.count
            || contactShapeAngularFriction.contains { !$0.x.isFinite || !$0.y.isFinite || $0.x < 0 || $0.y < 0 }) {
            return "external angular friction requires finite, nonnegative coefficients per shape"
        }
        if options.rowSchedule != .interleaved {
            if options.contactCompliance || hasContactTorsion || options.nesterovMomentum {
                return "contact compliance, articulated contact torsion and Nesterov momentum require row_schedule=interleaved"
            }
            if options.freeRigidTorsionalFriction != nil || options.freeRigidRollingFriction != nil
                || groundAngularFriction != .zero || bodyAngularFriction.contains(where: { $0 != .zero })
                || staticAngularFriction.contains(where: { $0 != .zero })
                || contactShapeAngularFriction.contains(where: { $0 != .zero }) {
                return "free-rigid angular friction requires row_schedule=interleaved"
            }
        }
        func invalidGap(_ value: Float?) -> Bool { value.map { !$0.isFinite || $0 < 0 } ?? false }
        if (!bodyContactGaps.isEmpty && bodyContactGaps.count != bodyCount)
            || (!staticContactGaps.isEmpty && staticContactGaps.count != staticShapes.count)
            || bodyContactGaps.contains(where: invalidGap)
            || staticContactGaps.contains(where: invalidGap) || invalidGap(groundContactGap) {
            return "collision gaps must be finite and nonnegative, with one entry per shape"
        }
        if options.contactCompliance {
            return "contact_compliance requires per-contact hydroelastic material arrays; serial rigid contact streams lack stiffness, damping and friction arrays"
        }
        if options.contactGapGate.isNaN || options.contactGapGate < 0 {
            return "contact_gap_gate must be nonnegative"
        }
        if options.contactFrictionPositionIterations < -1 || options.contactFrictionPositionIterations > Int(Int32.max) {
            return "contact_friction_position_iterations must be -1 or a nonnegative 32-bit integer"
        }
        if options.contactFrictionPositionIterations >= 0 && options.contactWarmStart {
            return "delayed friction requires contact_warmstart=false"
        }
        if options.contactFrictionGapMax.isNaN || !options.contactWarmStartDecay.isFinite || options.contactWarmStartDecay < 0 {
            return "contact_friction_gap_max must be a number and contact_warmstart_decay must be finite and nonnegative"
        }
        if options.frictionModel == .steelMetal && (options.contactFrictionPositionIterations >= 0 || options.contactFrictionGapMax != .infinity) {
            return "Newton friction scheduling and gap filtering require a Newton friction law"
        }
        if options.nesterovMomentum && response != .immediate {
            return "nesterov_momentum requires articulated_contact_response='immediate'"
        }
        if options.propagationSameArticulationRows && response != .propagation {
            return "propagation_same_articulation_rows requires articulated_contact_response='propagation'"
        }
        return nil
    }

    /// A requested pre-elimination that falls back to the ordinary bilateral sweep.
    public func bilateralPreeliminationFallbackReason(
        _ options: SteelOptions, response: SteelArticulatedContactResponse
    ) -> String? {
        if !options.enableBilateralPreelimination { return nil }
        if closureBodyA.isEmpty && (!options.bilateralPreeliminationIncludeMimics || mimicConstraints.isEmpty) {
            return nil
        }
        if response != .immediate || options.velocityIterations > 0 {
            return "enable_bilateral_preelimination requires immediate response and no velocity iterations"
        }
        if options.integrator != .semiImplicitEuler || options.impactModel != .steelBias {
            return "enable_bilateral_preelimination requires Newton integration and impact bias"
        }
        let dofJoint = dofJoint
        var rows = [Int](repeating: 0, count: articulationCount)
        if options.bilateralPreeliminationIncludeMimics {
            for mimic in mimicConstraints {
                let a = jointArticulation[Int(dofJoint[mimic.followerDof])]
                let b = jointArticulation[Int(dofJoint[mimic.leaderDof])]
                guard a == b else { return "pre-eliminated mimic rows require a shared mass factor" }
                rows[Int(a)] += 1
            }
        }
        for c in closureBodyA.indices {
            let parent = Int(closureBodyA[c]), child = Int(closureBodyB[c])
            guard parent >= 0, bodyMotionParameters[parent].w == 0,
                jointArticulation[parent] == jointArticulation[child] else {
                return "pre-eliminated loop closures require both endpoints in the same dynamic articulation"
            }
            guard closureArmature[c] == 0, closureDamping[c] == 0 else {
                return "pre-elimination and Steel Metal's physical loop rotor extension cannot be combined"
            }
            rows[Int(jointArticulation[child])] += closureLockRotation[c] != 0 ? 6 : (closureHingeAxisA[c] == .zero ? 3 : 5)
        }
        if rows.contains(where: { $0 > Self.bilateralRowCapacity }) {
            return "enable_bilateral_preelimination supports up to \(Self.bilateralRowCapacity) bilateral rows per articulation"
        }
        return nil
    }

    /// Per global DOF: the joint that owns it.
    var dofJoint: [Int32] {
        var result = [Int32](repeating: -1, count: dofCount)
        for j in 0..<jointCount {
            for d in Int(jointQdStart[j])..<Int(jointQdStart[j + 1]) { result[d] = Int32(j) }
        }
        return result
    }

    /// Per global DOF: the articulation-local index of its parent DOF in the
    /// kinematic tree (previous DOF of the same joint, else the last DOF of
    /// the nearest ancestor joint that has DOFs), or -1 at the root.
    /// Parents precede children, as the tree factorization requires.
    var dofParentLocal: [Int32] {
        var result = [Int32](repeating: -1, count: dofCount)
        for art in 0..<articulationCount {
            let base = Int(articulationDofStart[art])
            for j in Int(articulationJointStart[art])..<Int(articulationJointStart[art + 1]) {
                let start = Int(jointQdStart[j]), end = Int(jointQdStart[j + 1])
                guard start < end else { continue }
                var ancestor = Int(jointAncestor[j])
                var parentDof = -1
                while ancestor >= 0 {
                    let aEnd = Int(jointQdStart[ancestor + 1])
                    if aEnd > Int(jointQdStart[ancestor]) {
                        parentDof = aEnd - 1 - base
                        break
                    }
                    ancestor = Int(jointAncestor[ancestor])
                }
                result[start] = Int32(parentDof)
                for d in (start + 1)..<end { result[d] = Int32(d - 1 - base) }
            }
        }
        return result
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Newton `SolverSteel(solve_mode=...)`: how a substep's rows are swept.
public enum SteelSolveMode: String, Codable, Sendable, CaseIterable, Hashable {
    /// Each world's rows in order, one SIMD group per world: batches of worlds. `SteelMetalSolver`
    /// and `SteelCPUSolver`, on a compiled model.
    case serial
    /// Independent blocks may run together. Immediate response conflicts on articulations,
    /// propagation on responding bodies (Documentation/Modes.md).
    case colored

    /// Preserve the existing scene default unless the authored closure solver
    /// requires generalized-coordinate rows. An explicit response wins.
    package func defaultResponse(for options: SteelOptions?, hasClosures: Bool) -> SteelArticulatedContactResponse {
        if self == .serial || (hasClosures && options?.requiresImmediateClosures == true) {
            return .immediate
        }
        return .propagation
    }
}

extension SteelOptions {
    package var requiresImmediateClosures: Bool {
        closureDirectSolve || closureEigenbasis || closureWarmStart
    }
}

/// Newton `SolverSteel(articulated_contact_response=...)`: how contacts of
/// articulated bodies are solved.
public enum SteelArticulatedContactResponse: String, Sendable, Codable, CaseIterable, Hashable {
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

/// Schedule and response for the compiled-model solvers. Colored immediate preserves
/// serial dependencies. Colored propagation uses the separate packed ColoredSolver.
public struct SteelSolverConfiguration: Sendable, Hashable, CustomStringConvertible {
    public var solveMode: SteelSolveMode
    public var articulatedContactResponse: SteelArticulatedContactResponse

    public init(solveMode: SteelSolveMode = .serial, articulatedContactResponse: SteelArticulatedContactResponse = .immediate) {
        self.solveMode = solveMode
        self.articulatedContactResponse = articulatedContactResponse
    }

    /// Newton's default: dense rows, `articulated_contact_response="immediate"`.
    public static let immediate = SteelSolverConfiguration(articulatedContactResponse: .immediate)
    /// Body-space contact rows, `articulated_contact_response="propagation"`.
    public static let propagation = SteelSolverConfiguration(articulatedContactResponse: .propagation)
    /// Newton's constructor defaults.
    public static let newtonDefault = immediate
    /// Ordered independent units with the same immediate response and direct closures.
    public static let coloredImmediate = SteelSolverConfiguration(solveMode: .colored)
    /// Every configuration supported by SteelMetalSolver.
    public static let all: [SteelSolverConfiguration] = [immediate, propagation, coloredImmediate]

    public var description: String {
        solveMode == .serial ? articulatedContactResponse.rawValue : "colored " + articulatedContactResponse.rawValue
    }
}


extension SteelModel {

    /// Newton classifies only a single world-rooted FREE joint as a free rigid body.
    package func usesFreeRigidContactRoute(body: Int) -> Bool {
        let art = Int(jointArticulation[body])
        return articulationRootIsFree[art] != 0 && articulationJointStart[art + 1] - articulationJointStart[art] == 1
    }

    /// Reasons this model cannot use the propagation response, or nil.
    /// Newton rejects loop-closing joints with propagation as well.
    package func propagationUnsupportedReason() -> String? {
        if !closureBodyA.isEmpty {
            return "loop-closing joints are not supported with articulated contact response 'propagation' "
                + "(Newton raises NotImplementedError for the same case)"
        }
        return nil
    }

    /// Newton integrates passive springs on scalar coordinates only: a ball joint takes passive
    /// damping but no passive stiffness, so an authored one is rejected rather than dropped.
    public func passiveMaterialUnsupportedReason() -> String? {
        for j in 0..<jointCount where jointType[j] == SteelJointType.ball.rawValue {
            let dofs = Int(jointQdStart[j])..<Int(jointQdStart[j + 1])
            if passiveStiffness[dofs].contains(where: { $0 != 0 }) {
                return "joint \(j): a ball joint takes passive damping but no passive stiffness"
            }
        }
        return nil
    }

    /// A mimic row needs an independent scalar coordinate and its corresponding DOF on each side.
    package func mimicUnsupportedReason() -> String? {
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
        _ options: SteelOptions, response: SteelArticulatedContactResponse,
        allowPropagationNesterov: Bool = false
    ) -> String? {
        if options.closureWarmStart && !closureBodyA.isEmpty && response != .immediate {
            return "closureWarmStart requires immediate response for models with closures"
        }
        if let cap = options.speculativeContactGapMax, !cap.isFinite || cap < 0 { return "speculative_contact_gap_max must be finite and nonnegative" }
        if let reason = options.contactPreparationError { return reason }
        if options.massMatrixInterval < 1 { return "update_mass_matrix_interval must be >= 1" }
        if options.scaleSaturatedDrives && options.massMatrixInterval > 1 {
            return "scaleSaturatedDrives (drive_mode=\"scaled\") requires massMatrixInterval == 1"
        }
        if options.contactSurfaceNormalVelocity {
            return "contact_surface_normal_velocity is not supported: steel-metal has no surface-velocity input buffer"
        }
        if options.propagationInterval < 1 || options.propagationInterval > Int(UInt32.max) {
            return "propagation_interval must be in 1...\(UInt32.max)"
        }
        if options.propagationInterval > 1 && response != .propagation {
            return "propagation_interval > 1 requires articulated_contact_response='propagation'"
        }
        if let floor = options.closureDirectPivotFloor, !floor.isFinite || floor < 0 {
            return "closureDirectPivotFloor must be finite and nonnegative"
        }
        if !contactShapeAngularFriction.isEmpty && (contactShapeAngularFriction.count != contactBodyOfShape.count
            || contactShapeAngularFriction.contains { !$0.x.isFinite || !$0.y.isFinite || $0.x < 0 || $0.y < 0 }) {
            return "external angular friction requires finite, nonnegative coefficients per shape"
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
        if !options.contactWarmStartDecay.isFinite || options.contactWarmStartDecay < 0 {
            return "contact_warmstart_decay must be finite and nonnegative"
        }
        if options.nesterovMomentum && response != .immediate && !allowPropagationNesterov {
            return "nesterov_momentum requires articulated_contact_response='immediate' in serial solve mode (use solve_mode='colored' with contact_response='propagation' or 'auto' for colored Nesterov)"
        }
        if options.observables.contains(.bodyParentForce) {
            if !closureBodyA.isEmpty { return "body_parent_f does not account for loop-closure loads" }
        }
        if options.closureDirectSolve {
            if !options.closureDirectEps.isFinite || options.closureDirectEps <= 0 {
                return "closureDirectEps must be finite and positive"
            }
            if options.closureDirectRefinements < 0 || options.closureDirectRefinements > 64
                || options.closureDirectResponseRefinements < 0 || options.closureDirectResponseRefinements > 64
            {
                return "closureDirectRefinements and closureDirectResponseRefinements must be in 0...64"
            }
            let pivotFloor = options.effectiveClosureDirectPivotFloor
            if !options.closureDirectPivotShift.isFinite || options.closureDirectPivotShift <= pivotFloor {
                return "closureDirectPivotShift (\(options.closureDirectPivotShift)) must be finite and greater than the pivot floor (\(pivotFloor))"
            }
        }
        return nil
    }

    /// Per global DOF: the joint that owns it.
    package var dofJoint: [Int32] {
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
    package var dofParentLocal: [Int32] {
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

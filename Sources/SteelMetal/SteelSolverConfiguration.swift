import Foundation

/// Newton `SolverSteel(solve_mode=...)`: how a substep's rows are swept.
public enum SteelSolveMode: String, Sendable, CaseIterable, Hashable {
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

extension SteelModel {
    /// Reasons this model cannot use the propagation response, or nil.
    /// Newton rejects loop-closing joints with propagation as well.
    func propagationUnsupportedReason() -> String? {
        if !closureBodyA.isEmpty {
            return "loop-closing joints are not supported with articulated contact response 'propagation' "
                + "(Newton raises NotImplementedError for the same case)"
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

import Foundation

/// Newton `SolverSteel(solve_mode=...)`: the Gauss-Seidel sweep order.
///
/// - `serial` (Newton's default) is the **throughput** path: one SIMD group
///   per world walks that world's rows in order, and one launch covers the
///   whole batch and every sweep of a pass.
/// - `colored` is the **latency** path: within one world, contacts that share
///   no responding body are solved concurrently, one batch after another.
///
/// The same type is the historical `SteelGPUSolveMode`; see
/// `SteelSolverConfiguration` for the combinations Newton accepts.
public typealias SteelSolveMode = SteelGPUSolveMode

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

/// A configuration Newton rejects, or one this backend does not support yet.
/// Never silently replaced by another mode.
public enum SteelConfigurationError: Error, Equatable, CustomStringConvertible {
    /// Newton raises `ValueError`: `solve_mode="colored"` colors the
    /// propagation rows and requires `articulated_contact_response="propagation"`.
    case coloredRequiresPropagation
    /// The combination is valid in Newton but this model or option set is not
    /// supported by it here (Newton raises `NotImplementedError` for some of
    /// the same cases, e.g. loop closures with propagation).
    case unsupported(String)

    public var description: String {
        switch self {
        case .coloredRequiresPropagation:
            return "solve mode 'colored' colors the propagation contact rows and requires "
                + "articulated contact response 'propagation'; use solve mode 'serial' with "
                + "articulated contact response 'immediate'"
        case .unsupported(let reason):
            return reason
        }
    }
}

/// The solve schedule of Newton's `SolverSteel`, validated by Newton's rule:
/// `colored` requires `propagation`. Defaults are Newton's defaults
/// (`serial`, `immediate`).
///
/// | Combination | Use |
/// | --- | --- |
/// | `serial` + `immediate` | throughput: large batches of small worlds (training) |
/// | `serial` + `propagation` | throughput, with body-space contact rows |
/// | `colored` + `propagation` | latency: one or few worlds with many contacts |
///
/// `SteelMetalSolver(solveMode: .colored)` without a configuration keeps the
/// historical colored schedule of dense (immediate) rows, which Newton does
/// not offer; it is retained for source compatibility only.
public struct SteelSolverConfiguration: Sendable, Hashable, CustomStringConvertible {
    public let solveMode: SteelSolveMode
    public let articulatedContactResponse: SteelArticulatedContactResponse

    /// Throws `SteelConfigurationError.coloredRequiresPropagation` for
    /// `colored` + `immediate`, as Newton raises `ValueError`.
    public init(solveMode: SteelSolveMode = .serial,
                articulatedContactResponse: SteelArticulatedContactResponse = .immediate) throws {
        if solveMode == .colored && articulatedContactResponse != .propagation {
            throw SteelConfigurationError.coloredRequiresPropagation
        }
        self.solveMode = solveMode
        self.articulatedContactResponse = articulatedContactResponse
    }

    private init(validated solveMode: SteelSolveMode,
                 _ response: SteelArticulatedContactResponse) {
        self.solveMode = solveMode
        articulatedContactResponse = response
    }

    /// Newton's default, the throughput-focused path: `serial` + `immediate`.
    public static let throughput = SteelSolverConfiguration(validated: .serial, .immediate)
    /// Body-space contact rows with the serial sweep: `serial` + `propagation`.
    public static let serialPropagation = SteelSolverConfiguration(validated: .serial, .propagation)
    /// The latency-focused path: `colored` + `propagation`.
    public static let latency = SteelSolverConfiguration(validated: .colored, .propagation)
    /// Newton's constructor defaults.
    public static let newtonDefault = throughput
    /// Every combination Newton accepts.
    public static let all: [SteelSolverConfiguration] = [throughput, serialPropagation, latency]

    public var description: String {
        "\(solveMode.rawValue)+\(articulatedContactResponse.rawValue)"
    }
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
                    if aEnd > Int(jointQdStart[ancestor]) { parentDof = aEnd - 1 - base; break }
                    ancestor = Int(jointAncestor[ancestor])
                }
                result[start] = Int32(parentDof)
                for d in (start + 1)..<end { result[d] = Int32(d - 1 - base) }
            }
        }
        return result
    }
}

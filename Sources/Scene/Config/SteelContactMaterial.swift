// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd

/// Contact friction law of the solve (Documentation/Friction.md).
public enum SteelFrictionModel: String, Sendable, Codable, CaseIterable, Hashable {
    /// Fixed-normal Coulomb friction with persistent friction patches (β = 0.2):
    /// compatible contacts of a body pair form a region whose friction acts at up to
    /// two persistent anchors sharing the region's normal load.
    case patch
    /// Fixed-normal Coulomb friction at each contact's own witness points without
    /// persistent anchors (β = 0).
    case point
    /// Coupled point-cone friction solved by bisection.
    case bisection
    /// Coupled point-cone friction solved by bisection with De Saxcé shift.
    case bisectionDeSaxce
    /// Coupled point-cone friction solved by semi-smooth Newton.
    case coulombNewton

    package var coupledMode: UInt32 {
        switch self {
        case .patch, .point: 0
        case .bisection: 1
        case .bisectionDeSaxce: 2
        case .coulombNewton: 3
        }
    }

    package var isFixedNormal: Bool { coupledMode == 0 }
    package var usesPersistentPatches: Bool { self == .patch }
    /// Fixed positional anchor gain for persistent friction patches (Newton default 0.2).
    package static let patchAnchorBeta: Float = 0.2
}

package enum SteelContactTorsion {
    package static func validRadius(_ radius: Double) -> Bool {
        radius == 0 || (radius > 0 && Float(radius).isNormal)
    }

    package static let invalidRadius = "torsional patch radius must be zero or a positive normal float32 [m]"

    package static func requireFixedNormal(_ options: SteelOptions) throws {
        guard options.frictionModel.isFixedNormal else {
            throw SteelConfigurationError.unsupported("articulated contact torsion requires fixed-normal friction")
        }
    }

    package static let needsArticulation = "articulated contact torsion needs an articulated contact partner; use torsional friction for independent free bodies"

    package static func unsupportedReason(fixedNormal: Bool, adhesive: Bool, compliant: Bool,
                                  propagation: Bool, iterations: Int, velocityIterations: Double) -> String? {
        if iterations <= 0 { return "articulated contact torsion requires positive solver iterations" }
        if !fixedNormal { return "articulated contact torsion requires fixed-normal friction" }
        if adhesive || compliant { return "articulated contact torsion requires rigid contacts without adhesion" }
        if propagation && velocityIterations != 0 { return "propagated articulated contact torsion requires velocity_iterations=0" }
        return nil
    }
}

extension SteelOptions {
    package func metalContactUnsupportedReason(
        model: SteelModel, adhesive: Bool, torsion: Bool, response: SteelArticulatedContactResponse,
        allowPropagationSleep: Bool = false
    ) -> String? {
        if sleepEnabled && response == .propagation && !allowPropagationSleep {
            return "sleeping with propagation requires the colored solver"
        }
        if torsion, let reason = SteelContactTorsion.unsupportedReason(
            fixedNormal: frictionModel.isFixedNormal, adhesive: adhesive,
            compliant: contactCompliance, propagation: response == .propagation,
            iterations: iterations, velocityIterations: Double(velocityIterations)) { return reason }
        if adhesive {
            if sleepEnabled {
                return "adhesion requires sleeping to be disabled so contacts can apply tension"
            }
            if let h = contactHertz, h.isFinite, h > 0 {
                return "adhesion requires rigid contacts (contactHertz disabled). The pull shifts the rigid cone and must not soften its rest contact"
            }
        }
        if frictionModel.coupledMode != 0 {
            if response != .immediate {
                return "coupled friction requires immediate contact response in the serial solver"
            }
            if let h = contactHertz, h.isFinite, h > 0 {
                return "coupled friction requires rigid contacts (contactHertz disabled)"
            }
            if model.groundAngularFriction != .zero
                || model.bodyAngularFriction.contains(where: { $0 != .zero })
                || model.staticAngularFriction.contains(where: { $0 != .zero })
                || model.contactShapeAngularFriction.contains(where: { $0 != .zero })
            {
                return "torsional and rolling friction require fixed-normal friction"
            }
        }
        return nil
    }
}

/// `friction_combine` / `restitution_combine`, PhysX's material combine modes;
/// `kernels.py` `combine_coefficient_pair`).
public enum SteelMaterialCombine: Int32, Sendable, Codable, CaseIterable, Hashable {
    case average = 0
    case min = 1
    case multiply = 2
    case max = 3

    /// The combined coefficient of a pair with both shapes present. A contact
    /// with one shape keeps that shape's coefficient (Steel's static geometry
    /// and ground always carry a coefficient, so every built-in pair has two).
    public func combine(_ a: Float, _ b: Float) -> Float {
        switch self {
        case .average: return (a + b) / 2
        case .min: return Swift.min(a, b)
        case .multiply: return a * b
        case .max: return Swift.max(a, b)
        }
    }
}

import simd

/// Contact friction law of the solve (Documentation/Friction.md).
public enum SteelFrictionModel: String, Sendable, CaseIterable, Hashable {
    /// steel-metal's own law: coupled tangent disk with a static/kinetic band,
    /// slip events, Steel's material anchors and (with `patchWrenchContacts`)
    /// patch-wrench rows.
    case steelMetal
    /// Newton `SolverSteel` with `friction_mode="fixed_normal"`: every contact
    /// keeps its normal row; friction is a coupled tangent pair on the Coulomb
    /// disk of the current normal load (`friction.py`,
    /// `friction_pair_candidate`), one coefficient (no static band). With a
    /// positive `SteelOptions.frictionAnchorBeta` the pair acts at up to two
    /// persistent anchors per contact region that share the region's normal
    /// load (`friction_patches.py`); with zero it acts at every contact's own
    /// witness points on that contact's own normal impulse (point friction).
    case newtonFixedNormal
    case newtonBisection
    case newtonBisectionDeSaxce
    case newtonCoulombNewton

    var coupledMode: UInt32 {
        switch self {
        case .steelMetal, .newtonFixedNormal: 0
        case .newtonBisection: 1
        case .newtonBisectionDeSaxce: 2
        case .newtonCoulombNewton: 3
        }
    }
}

package enum SteelContactTorsion {
    package static func validRadius(_ radius: Double) -> Bool {
        radius == 0 || (radius > 0 && Float(radius).isNormal)
    }

    package static let invalidRadius = "torsional patch radius must be zero or a positive normal float32 [m]"

    package static func requireFixedNormal(_ options: SteelOptions) throws {
        guard options.frictionEnabled && options.frictionModel == .newtonFixedNormal else {
            throw SteelConfigurationError.unsupported("articulated contact torsion requires enabled fixed-normal Newton friction")
        }
    }

    static let mixedPatch = "a persistent friction patch mixes contacts with positive and zero torsional radii; set a radius on every participating pair or select point friction with friction_anchor_beta=0"
    static let needsArticulation = "articulated contact torsion needs an articulated contact partner; use torsional friction for independent free bodies"

    static func unsupportedReason(fixedNormal: Bool, warmStart: Bool, adhesive: Bool, compliant: Bool,
                                  schedule: SteelRowSchedule, propagation: Bool, iterations: Int, velocityIterations: Double) -> String? {
        if iterations <= 0 { return "articulated contact torsion requires positive solver iterations" }
        if !fixedNormal { return "articulated contact torsion requires fixed-normal Newton friction" }
        if warmStart { return "articulated contact torsion requires contact_warmstart=false" }
        if adhesive || compliant { return "articulated contact torsion requires rigid contacts without adhesion" }
        if schedule != .interleaved { return "articulated contact torsion requires row_schedule=interleaved" }
        if propagation && velocityIterations != 0 { return "propagated articulated contact torsion requires velocity_iterations=0" }
        return nil
    }
}

extension SteelOptions {
    func metalContactUnsupportedReason(
        model: SteelModel, adhesive: Bool, torsion: Bool, response: SteelArticulatedContactResponse
    ) -> String? {
        if sleepEnabled && response == .propagation {
            return "sleeping with propagation requires the colored solver"
        }
        if torsion && !frictionEnabled { return "articulated contact torsion requires frictionEnabled=true" }
        if torsion, let reason = SteelContactTorsion.unsupportedReason(
            fixedNormal: frictionModel == .newtonFixedNormal, warmStart: contactWarmStart, adhesive: adhesive,
            compliant: contactCompliance, schedule: rowSchedule, propagation: response == .propagation,
            iterations: iterations, velocityIterations: Double(velocityIterations)) { return reason }
        if adhesive {
            if frictionModel == .steelMetal {
                return "adhesion requires a Newton friction law. The Steel Metal pressure patch uses compressive loads"
            }
            if sleepEnabled {
                return "adhesion requires sleeping to be disabled so contacts can apply tension"
            }
            if contactRegularization != 0 {
                return "adhesion requires zero contact regularization. The pull shifts the rigid cone and must not soften its rest contact"
            }
        }
        if frictionModel.coupledMode != 0 {
            if response != .immediate {
                return "coupled friction requires immediate contact response in the serial solver"
            }
            if contactRegularization != 0 {
                return "coupled friction requires zero contact regularization"
            }
            if frictionAnchorBeta > 0 {
                return "coupled friction requires point friction with frictionAnchorBeta set to zero"
            }
            if freeRigidTorsionalFriction != nil || freeRigidRollingFriction != nil
                || model.groundAngularFriction != .zero
                || model.bodyAngularFriction.contains(where: { $0 != .zero })
                || model.staticAngularFriction.contains(where: { $0 != .zero })
                || model.contactShapeAngularFriction.contains(where: { $0 != .zero })
            {
                return "torsional and rolling friction require the fixed-normal friction law"
            }
        }
        return nil
    }
}

/// `friction_combine` / `restitution_combine`, PhysX's material combine modes;
/// `kernels.py` `combine_coefficient_pair`).
public enum SteelMaterialCombine: Int32, Sendable, CaseIterable, Hashable {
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

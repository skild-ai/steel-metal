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

extension SteelOptions {
    func metalContactUnsupportedReason(
        model: SteelModel, adhesive: Bool, torsion: Bool, response: SteelArticulatedContactResponse
    ) -> String? {
        if sleepEnabled && response == .propagation {
            return "sleeping with propagation requires the colored solver"
        }
        if torsion {
            if frictionModel != .newtonFixedNormal || contactWarmStart || adhesive {
                return "articulated contact torsion requires fixed-normal Newton friction, no contact warm start, and no adhesion"
            }
            if response == .propagation && velocityIterations > 0 {
                return "propagated articulated contact torsion requires zero velocity iterations"
            }
        }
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

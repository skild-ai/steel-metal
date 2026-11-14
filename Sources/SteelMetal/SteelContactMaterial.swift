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
}

/// How a contact combines the two coefficients of its shapes (Newton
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

import SteelCore
import simd

/// A compiled scalar mimic row's coefficients.
struct SteelMimicParameters {
    var offset: Float
    var scale: Float
    var enabled: Bool
}

/// A compiled loop closure's anchors, hinge axes and weld rest rotation.
struct SteelClosureParameters {
    var enabled: Bool
    var parentAnchor: F3
    var childAnchor: F3
    var parentHingeAxis: F3
    var childHingeAxis: F3
    var restRotation: Quat
}

extension SteelCPUSolver {
    func mimicParameters(_ index: Int) -> SteelMimicParameters {
        let source = model.mimicConstraints[index]
        return SteelMimicParameters(offset: source.offset, scale: source.scale, enabled: source.enabled)
    }
}

extension SteelModel {
    func closureIsInitiallyEnabled(_ index: Int) -> Bool {
        !closureEnabled.indices.contains(index) || closureEnabled[index]
    }

    func closureParameters(_ index: Int) -> SteelClosureParameters {
        SteelClosureParameters(
            enabled: closureIsInitiallyEnabled(index), parentAnchor: closureRA[index], childAnchor: closureRB[index],
            parentHingeAxis: closureHingeAxisA[index], childHingeAxis: closureHingeAxisB[index],
            restRotation: closureRestRotation[index])
    }
}

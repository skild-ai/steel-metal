/// Replaces selected shape properties at a simulation step boundary.
/// Adhesion is a pull-off force in newtons. Angular friction coefficients are lengths in metres.
public struct SteelShapeMaterialUpdate: Sendable {
    public var friction, restitution, adhesion, torsionalFriction, rollingFriction: Float?
    public var contactDimension: Int?
    public var minTorsionalPatchRadius: Float?
    var liveGenerationGap: Float?

    public init(friction: Float? = nil, restitution: Float? = nil, adhesion: Float? = nil,
                torsionalFriction: Float? = nil, rollingFriction: Float? = nil, contactDimension: Int? = nil,
                minTorsionalPatchRadius: Float? = nil) {
        self.friction = friction
        self.restitution = restitution
        self.adhesion = adhesion
        self.torsionalFriction = torsionalFriction
        self.rollingFriction = rollingFriction
        self.contactDimension = contactDimension
        self.minTorsionalPatchRadius = minTorsionalPatchRadius
    }

    var hasExtendedFields: Bool {
        adhesion != nil || torsionalFriction != nil || rollingFriction != nil || contactDimension != nil || minTorsionalPatchRadius != nil || liveGenerationGap != nil
    }

    func validateRows(adhesive: Bool, torsion: Bool, terrain: Bool) throws {
        if (adhesion ?? 0) > 0 && !adhesive {
            throw SteelConfigurationError.unsupported("positive adhesion requires adhesion enabled at construction")
        }
        if (minTorsionalPatchRadius ?? 0) > 0 {
            guard torsion else { throw SteelConfigurationError.unsupported("articulated contact torsion requires a positive patch radius at construction") }
            guard !terrain else { throw SteelConfigurationError.unsupported("heightfield shapes do not support torsional patch radii") }
        }
    }

    public func validate() throws {
        try steelValidateContactMaterial(friction: friction, restitution: restitution)
        guard adhesion.map({ $0.isFinite && $0 >= 0 && $0 <= .greatestFiniteMagnitude / 2 }) ?? true,
              [torsionalFriction, rollingFriction].compactMap({ $0 }).allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            throw SteelConfigurationError.unsupported("adhesion and angular friction must be finite and nonnegative")
        }
        if let radius = minTorsionalPatchRadius, !SteelContactTorsion.validRadius(Double(radius)) {
            throw SteelConfigurationError.unsupported(SteelContactTorsion.invalidRadius)
        }
        if let contactDimension, ![3, 4, 6].contains(contactDimension) {
            throw SteelConfigurationError.unsupported("contact dimension must be 3, 4 or 6")
        }
    }
}

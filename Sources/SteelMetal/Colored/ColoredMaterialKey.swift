/// Shape values used to group contacts on one body. Newton scene files distinguish an omitted
/// property from an explicitly authored zero, including after another property is edited.
public struct ColoredMaterialKey: Sendable {
    var friction, restitution, torsionalFriction, rollingFriction, contactDimension, adhesion, torsionRadius: Double?
    var generationGap: Double?
    var other: [Double?]

    public init(friction: Double?, restitution: Double?, torsionalFriction: Double?, rollingFriction: Double?,
                contactDimension: Double?, adhesion: Double?, torsionRadius: Double? = nil, other: [Double?]) {
        self.friction = friction
        self.restitution = restitution
        self.torsionalFriction = torsionalFriction
        self.rollingFriction = rollingFriction
        self.contactDimension = contactDimension
        self.adhesion = adhesion
        self.torsionRadius = torsionRadius
        self.other = other
    }

    var components: [Double?] {
        [friction, restitution, torsionalFriction, rollingFriction, contactDimension, adhesion, torsionRadius, generationGap] + other
    }

    mutating func apply(_ update: SteelShapeMaterialUpdate) {
        if let value = update.friction { friction = Double(value) }
        if let value = update.restitution { restitution = Double(value) }
        if let value = update.torsionalFriction { torsionalFriction = Double(value) }
        if let value = update.rollingFriction { rollingFriction = Double(value) }
        if let value = update.contactDimension { contactDimension = Double(value) }
        if let value = update.adhesion { adhesion = Double(value) }
        if let value = update.minTorsionalPatchRadius { torsionRadius = Double(value) }
    }
}

/// Settings Newton reads at a step boundary. A change preserves the resident state and contact history.
public struct SteelRuntimeSettings: Sendable {
    public var baumgarte, relaxation, warmStartDecay, restitutionSpeed: Float?
    public var speculativeScale, contactGap, frictionGap: Float?
    public var activeVelocityDrives: Bool?
    public init() {}

    init(from options: SteelOptions) {
        baumgarte = options.beta
        relaxation = options.omega
        activeVelocityDrives = options.activeVelocityDrives
        warmStartDecay = options.contactWarmStartDecay
        restitutionSpeed = options.restitutionVelocityThreshold
        speculativeScale = options.contactSpeculativeScale
        contactGap = options.contactGapGate
        frictionGap = options.contactFrictionGapMax
    }

    func apply(to options: inout SteelOptions) throws {
        guard [baumgarte, relaxation].compactMap({ $0 }).allSatisfy(\.isFinite),
              [warmStartDecay, restitutionSpeed, speculativeScale].compactMap({ $0 }).allSatisfy({ $0 >= 0 && $0.isFinite }),
              contactGap.map({ $0 >= 0 }) ?? true, frictionGap.map({ !$0.isNaN }) ?? true else {
            throw SteelConfigurationError.unsupported("invalid runtime solver setting")
        }
        if let frictionGap, (frictionGap == .infinity) != (options.contactFrictionGapMax == .infinity) {
            throw SteelConfigurationError.unsupported("changing whether every contact has friction requires a new solver")
        }
        if let baumgarte { options.beta = baumgarte }
        if let relaxation { options.omega = relaxation }
        if let warmStartDecay { options.contactWarmStartDecay = warmStartDecay }
        if let restitutionSpeed { options.restitutionVelocityThreshold = restitutionSpeed }
        if let speculativeScale { options.contactSpeculativeScale = speculativeScale }
        if let contactGap { options.contactGapGate = contactGap }
        if let frictionGap { options.contactFrictionGapMax = frictionGap }
        if let activeVelocityDrives { options.activeVelocityDrives = activeVelocityDrives }
    }
}

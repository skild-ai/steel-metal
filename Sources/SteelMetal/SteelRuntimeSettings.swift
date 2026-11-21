/// Settings a solver can change at a step boundary. A change preserves the resident state and
/// contact history. Every other setting is fixed when the solver is built.
public struct SteelRuntimeSettings: Sendable {
    public var iterations: Int?
    public init(iterations: Int? = nil) { self.iterations = iterations }

    func apply(to options: inout SteelOptions) throws {
        if let iterations {
            guard iterations >= 1 else { throw SteelConfigurationError.unsupported("iterations must be positive") }
            options.iterations = iterations
        }
    }
}

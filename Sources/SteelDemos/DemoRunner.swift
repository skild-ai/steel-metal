/// Backend used to run a loaded scene.
public enum DemoBackend: String, Hashable, Sendable, CaseIterable, CustomStringConvertible {
    /// `SteelCPUSolver`, the inspectable reference implementation.
    case cpu
    /// `SteelMetalSolver` (or the resident loop with a contact producer).
    case metal

    public static var all: [DemoBackend] { allCases }

    public var description: String { rawValue }

    /// Accepts `cpu` and `metal`, in any case.
    public init?(name: String) {
        self.init(rawValue: name.lowercased())
    }
}

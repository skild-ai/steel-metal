import SteelCore
import SteelDemos
import SteelMetal

/// The solver settings a running session can change: what the settings panel edits and
/// `SimulationSession.apply(_:)` applies.
///
/// Substeps and iteration counts apply from the next frame. The backend (solve mode), the
/// articulated contact response, the options preset and gravity rebuild the solver from the current
/// state (positions and velocities are kept; warm starts and other solver history are cleared).
public struct SimulationSettings: Equatable, Sendable {
    /// Which `SteelOptions` the iteration counts are applied to.
    public enum Preset: String, CaseIterable, Sendable {
        /// The options the content was loaded with (the demo's or the scene's).
        case loaded
        /// Newton `SolverSteel`'s defaults (`SteelOptions.newtonSteel`).
        case newtonSteel
    }

    /// Solver substeps per frame; a positive multiple of the content's control substeps.
    public var substeps: Int
    public var iterations: Int
    public var velocityIterations: Int
    public var backend: DemoBackend
    public var articulatedContactResponse: SteelArticulatedContactResponse
    public var preset: Preset
    /// Multiplies the model's gravity (0 turns it off).
    public var gravityScale: Float

    /// The content's own settings on `backend`.
    public init(content: SimulationContent, backend: DemoBackend) {
        substeps = content.substeps
        iterations = content.options.iterations
        velocityIterations = content.options.velocityIterations
        self.backend = backend
        articulatedContactResponse = .immediate
        preset = .loaded
        gravityScale = 1
    }

    public static let iterationRange = 1...64
    public static let velocityIterationRange = 0...32
    public static let substepRange = 1...32
    public static let gravityScales: ClosedRange<Float> = 0...2

    /// The substep counts the content allows: multiples of its control period, up to 32.
    public static func substepChoices(controlSubsteps: Int) -> [Int] {
        Array(stride(from: max(controlSubsteps, 1), through: substepRange.upperBound, by: max(controlSubsteps, 1)))
    }

    /// Whether going from `old` to these settings needs a new solver.
    public func rebuildsSolver(from old: SimulationSettings) -> Bool {
        backend != old.backend || articulatedContactResponse != old.articulatedContactResponse
            || preset != old.preset || gravityScale != old.gravityScale
    }

    /// The solver options: the preset's, with these iteration counts.
    public func options(loaded: SteelOptions) -> SteelOptions {
        var options = preset == .newtonSteel ? SteelOptions.newtonSteel : loaded
        options.iterations = iterations
        options.velocityIterations = velocityIterations
        return options
    }

    /// The model with gravity scaled.
    public func model(_ model: SteelModel) -> SteelModel {
        guard gravityScale != 1 else { return model }
        var scaled = model
        scaled.gravity = model.gravity * gravityScale
        return scaled
    }

    /// Settings the session accepts: counts in range and substeps a multiple of the control period.
    /// Newton's rule (`colored` requires `propagation`) is enforced by `newtonCompatible`; the
    /// historical colored schedule of dense rows (`metal-colored` from the command line) remains
    /// accepted.
    public func validate(controlSubsteps: Int) throws {
        guard Self.substepRange.contains(substeps), substeps % max(controlSubsteps, 1) == 0 else {
            throw ViewerError.invalidArgument("substeps must be a multiple of \(controlSubsteps) between 1 and \(Self.substepRange.upperBound)")
        }
        guard Self.iterationRange.contains(iterations), Self.velocityIterationRange.contains(velocityIterations) else {
            throw ViewerError.invalidArgument("iterations must be in \(Self.iterationRange), velocity iterations in \(Self.velocityIterationRange)")
        }
        guard gravityScale.isFinite, Self.gravityScales.contains(gravityScale) else {
            throw ViewerError.invalidArgument("gravity scale must be in \(Self.gravityScales)")
        }
    }

    /// Whether the solve mode and the articulated contact response form a combination Newton
    /// accepts (`colored` requires `propagation`).
    public var isNewtonCombination: Bool {
        guard case .metal(.colored) = backend else { return true }
        return articulatedContactResponse == .propagation
    }

    /// Selects a solve mode, keeping Newton's rule: `colored` switches the response to propagation.
    public mutating func select(solveMode: SteelGPUSolveMode) {
        backend = .metal(solveMode)
        if solveMode == .colored { articulatedContactResponse = .propagation }
    }

    /// Selects a response, keeping Newton's rule: `immediate` switches a colored solve to serial.
    public mutating func select(response: SteelArticulatedContactResponse) {
        articulatedContactResponse = response
        if response == .immediate, case .metal(.colored) = backend { backend = .metal(.serial) }
    }
}

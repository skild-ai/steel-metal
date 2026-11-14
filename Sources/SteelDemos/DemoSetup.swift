import SteelCore
import SteelMetal

/// A demo scene checked against a run configuration and ready to compile: the part a headless run
/// (`DemoRunner`) and an interactive session (the viewer) share.
public struct DemoSetup {
    public let name: String
    public let scene: PhysicsScene
    public let configuration: DemoRunConfiguration
    public let contactSupport: DemoContactSupport
    /// Scene frame length in seconds: the configured one, or the scene's authored `settings.dt`.
    public let frameDt: Float

    /// Throws `DemoRunError` for an invalid configuration or a scene this repository cannot step.
    public init(scene: PhysicsScene, name: String, configuration config: DemoRunConfiguration) throws {
        guard config.worlds >= 1 else { throw DemoRunError.invalidConfiguration("worlds must be at least 1") }
        guard config.frames >= 0 else { throw DemoRunError.invalidConfiguration("steps must be nonnegative") }
        guard config.substeps >= 1 else { throw DemoRunError.invalidConfiguration("substeps must be at least 1") }
        let support = DemoContactSupport.classify(scene)
        if case .requiresExternalContacts(let why) = support {
            throw DemoRunError.unavailable(name, why)
        }
        let frameDt = config.frameDt ?? scene.settings.dt
        guard frameDt.isFinite, frameDt > 0 else {
            throw DemoRunError.invalidConfiguration("dt must be finite and positive")
        }
        self.name = name
        self.scene = scene
        configuration = config
        contactSupport = support
        self.frameDt = frameDt
    }

    /// Builds the catalogued demo's scene at the configured scale and parameters.
    public init(entry: DemoCatalogEntry, configuration config: DemoRunConfiguration) throws {
        try self.init(scene: entry.makeScene(scale: config.scale, params: config.params), name: entry.name,
                      configuration: config)
    }

    /// Solver step length: the frame divided into `substeps`.
    public var solverDt: Float { frameDt / Float(configuration.substeps) }

    /// Compiles the scene for the configured worlds; the CPU oracle gets the larger tree budget.
    public func compile() throws -> FPGSCompiledScene {
        let budget: FPGSSceneCompiler.TreeBudget = configuration.backend == .cpu ? .cpu : .metal
        return try FPGSSceneCompiler.compile(from: scene, worlds: configuration.worlds,
                                             gravity: F3(0, 0, scene.settings.gravity), budget: budget)
    }

    /// The configured row capacity, or the compiler's recommendation.
    public func initialCapacity(for compiled: FPGSCompiledScene) -> FPGSCapacity {
        FPGSCapacity(maxRowsPerWorld: max(1, configuration.rowsPerWorld ?? compiled.recommendedRowsPerWorld))
    }

    /// The capacity to retry with after a step demanded `demanded` rows: at least that, and at
    /// least half again the current one.
    public static func grown(_ capacity: FPGSCapacity, demanded: Int) -> FPGSCapacity {
        let current = capacity.maxRowsPerWorld
        return FPGSCapacity(maxRowsPerWorld: max(demanded, current + current / 2))
    }
}

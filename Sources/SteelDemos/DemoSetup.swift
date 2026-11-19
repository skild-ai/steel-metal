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
    /// Whether contacts come from SteelCollision's producer (`DemoRunConfiguration.contacts`).
    public let usesContactProducer: Bool

    /// Throws `DemoRunError` for an invalid configuration or a scene this repository cannot step.
    public init(scene: PhysicsScene, name: String, configuration config: DemoRunConfiguration) throws {
        guard config.worlds >= 1 else { throw DemoRunError.invalidConfiguration("worlds must be at least 1") }
        guard config.frames >= 0 else { throw DemoRunError.invalidConfiguration("steps must be nonnegative") }
        guard config.substeps >= 1 else { throw DemoRunError.invalidConfiguration("substeps must be at least 1") }
        let support = DemoContactSupport.classify(scene)
        let useProducer = config.contacts.usesProducer(support)
        if case .requiresExternalContacts(let why) = support, !useProducer {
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
        usesContactProducer = useProducer
        self.frameDt = frameDt
    }

    /// Builds the catalogued demo's scene at the configured scale and parameters.
    public init(entry: DemoCatalogEntry, configuration config: DemoRunConfiguration) throws {
        try self.init(
            scene: entry.makeScene(scale: config.scale, params: config.params), name: entry.name,
            configuration: config)
    }

    /// Solver step length: the frame divided into `substeps`.
    public var solverDt: Float { frameDt / Float(configuration.substeps) }

    /// Compiles the scene for the configured worlds; the CPU oracle gets the larger tree budget.
    public func compile() throws -> SteelCompiledScene {
        let budget: SteelSceneCompiler.TreeBudget = configuration.backend == .cpu ? .cpu : .metal
        return try SteelSceneCompiler.compile(
            from: scene, worlds: configuration.worlds,
            gravity: F3(0, 0, scene.settings.gravity), budget: budget)
    }

    /// What `DemoSolver` needs to build the contact producer for `compiled`, or nil when the
    /// built-in narrow phase is used.
    public func contacts(for compiled: SteelCompiledScene) throws -> DemoContacts? {
        usesContactProducer ? try DemoContacts(scene: scene, compiled: compiled) : nil
    }

    /// The configured row capacity, or the compiler's recommendation.
    public func initialCapacity(for compiled: SteelCompiledScene) -> SteelCapacity {
        SteelCapacity(maxRowsPerWorld: max(1, configuration.rowsPerWorld ?? compiled.recommendedRowsPerWorld))
    }

    /// The capacity to retry with after a step demanded `demanded` rows: at least that, and at
    /// least half again the current one.
    public static func grown(_ capacity: SteelCapacity, demanded: Int) -> SteelCapacity {
        let current = capacity.maxRowsPerWorld
        let rows = max(demanded, current + current / 2)
        // Keep the default coupled budget, but preserve independently sized contact storage.
        let pairs = capacity.maxContactPairsPerWorld == current ? rows : capacity.maxContactPairsPerWorld
        return SteelCapacity(maxRowsPerWorld: rows, maxContactPairsPerWorld: pairs)
    }
}

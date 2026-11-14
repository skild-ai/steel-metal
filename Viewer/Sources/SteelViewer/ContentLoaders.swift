import Foundation
import SteelDemos
import SteelAssets
import SteelScene

/// What a file loader gets from the command line.
public struct ContentLoadRequest: Sendable {
    public enum Base: String, Sendable { case asAuthored = "as-authored", fixed, floating }
    public var url: URL
    /// Worlds to replicate the loaded scene into.
    public var worlds = 1
    /// Fixed or floating root, for formats that leave it open (URDF: fixed by default; MJCF: as
    /// authored).
    public var base: Base = .asAuthored
    /// Run the content's own controller (baked targets of a scene folder), if it has one.
    public var runsController = true

    public init(url: URL) { self.url = url }
}

/// The file formats `steel-viewer` opens, by command (`steel-viewer urdf <file>`). URDF, MJCF and
/// USDA are built in; other front ends (the Newton scene-folder adapter) register theirs, so this
/// target does not depend on them.
public enum ContentLoaders {
    public typealias Loader = (ContentLoadRequest) throws -> SimulationContent
    /// Loads the same source for the colored backend, which packs it itself.
    public typealias ColoredLoader = (ContentLoadRequest) throws -> ColoredSceneContent

    public struct Entry {
        public var command: String
        /// What the command opens, for the usage text.
        public var summary: String
        public var loader: Loader
        /// Nil for formats the colored backend cannot run.
        public var coloredLoader: ColoredLoader?

        /// The command's content for `backend`.
        public func content(_ request: ContentLoadRequest, backend: DemoBackend) throws -> ViewerContent {
            guard backend == .colored else { return .model(try loader(request)) }
            guard let coloredLoader else {
                throw ViewerError.invalidArgument("the colored backend runs scene folders (steel-viewer scene <folder>); `\(command)` content is not one")
            }
            return .colored(try coloredLoader(request))
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var registered: [Entry] = builtIn

    /// Adds (or replaces) the loader for `command`.
    public static func register(_ command: String, summary: String, coloredLoader: ColoredLoader? = nil, loader: @escaping Loader) {
        lock.lock(); defer { lock.unlock() }
        registered.removeAll { $0.command == command }
        registered.append(Entry(command: command, summary: summary, loader: loader, coloredLoader: coloredLoader))
    }

    public static var entries: [Entry] {
        lock.lock(); defer { lock.unlock() }
        return registered
    }

    public static func entry(_ command: String) -> Entry? { entries.first { $0.command == command } }

    static let builtIn: [Entry] = [
        Entry(command: "urdf", summary: "a URDF robot (fixed base unless --floating)") { request in
            var options = URDFImporter.Options()
            options.base = request.base == .floating ? .floating : .fixed
            if options.base == .floating { options.basePose = .translation(0, 0, 1) }
            let asset = try URDFImporter(options: options).load(request.url)
            return try SimulationContent.asset(asset, name: request.url.lastPathComponent, worlds: request.worlds)
        },
        Entry(command: "mjcf", summary: "a MuJoCo MJCF model (base as authored unless --fixed or --floating)") { request in
            var options = MJCFImporter.Options()
            switch request.base {
            case .asAuthored: options.base = .asAuthored
            case .fixed: options.base = .fixed
            case .floating: options.base = .floating
            }
            let asset = try MJCFImporter(options: options).load(request.url)
            return try SimulationContent.asset(asset, name: request.url.lastPathComponent, worlds: request.worlds)
        },
        Entry(command: "usd", summary: "a USDA file with UsdPhysics rigid bodies and joints (text .usda only)") { request in
            let asset = try USDAImporter().load(request.url)
            return try SimulationContent.asset(asset, name: request.url.lastPathComponent, worlds: request.worlds)
        },
    ]
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Assets
import Solver
import Scene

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
    /// Prefer colored propagation over an authored immediate response when opening a non-colored
    /// scene folder in colored mode (explicit gallery override matching the WebGPU gallery).
    public var preferColoredPropagation = false

    public init(url: URL) { self.url = url }
}

/// The file and scene-folder formats `steel-viewer` opens by command.
public enum ContentLoaders {
    public typealias Loader = (ContentLoadRequest) throws -> SimulationContent
    /// Loads the same source as its own scene for the colored step, where the source describes
    /// more than a compiled model keeps (a scene folder's exact geometry, a description's hulls).
    public typealias ColoredLoader = (ContentLoadRequest) throws -> SimulationContent

    public struct Entry {
        public var command: String
        /// What the command opens, for the usage text.
        public var summary: String
        public var loader: Loader
        /// Nil where the compiled model is all the colored step needs.
        public var coloredLoader: ColoredLoader?

        /// The command's content for `mode`: in the colored mode the source's own scene where
        /// there is one, otherwise the compiled model, which the colored step packs too. It loads
        /// again from the same source for other choices, the mode among them.
        public func content(_ request: ContentLoadRequest, mode: SteelSolveMode) throws -> SimulationContent {
            var content: SimulationContent
            if mode == .colored, let coloredLoader {
                content = try coloredLoader(request)
            } else {
                content = try loader(request)
                content.mode = mode
            }
            content.reload = { choices in
                var changed = request
                changed.worlds = choices.worlds
                return try self.content(changed, mode: choices.mode)
            }
            return content
        }
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var registered: [Entry] = builtIn

    /// Adds (or replaces) the loader for `command`.
    public static func register(
        _ command: String, summary: String, coloredLoader: ColoredLoader? = nil, loader: @escaping Loader
    ) {
        lock.lock()
        defer { lock.unlock() }
        registered.removeAll { $0.command == command }
        registered.append(Entry(command: command, summary: summary, loader: loader, coloredLoader: coloredLoader))
    }

    public static var entries: [Entry] {
        lock.lock()
        defer { lock.unlock() }
        return registered
    }

    public static func entry(_ command: String) -> Entry? { entries.first { $0.command == command } }

    /// Both modes open the same asset. Each adapter packages it in its solver's body and state layout.
    private static func entry(
        _ command: String, summary: String, load: @escaping (ContentLoadRequest, SteelSolveMode) throws -> SimulationContent
    ) -> Entry {
        Entry(command: command, summary: summary,
              loader: { try load($0, .serial) }, coloredLoader: { try load($0, .colored) })
    }

    private static func importer(
        _ command: String, summary: String, load: @escaping (ContentLoadRequest) throws -> ImportedAsset
    ) -> Entry {
        entry(command, summary: summary) { request, mode in
            if mode == .colored && request.worlds != 1 {
                throw ViewerError.invalidArgument("the colored step runs one world; \(request.worlds) were asked for")
            }
            let asset = try load(request)
            let name = request.url.lastPathComponent
            switch mode {
            case .serial:
                return try SimulationContent.asset(asset, name: name, worlds: request.worlds)
            case .colored:
                do {
                    return SimulationContent(
                        name: name, scene: try SceneCompiler.coloredInput(asset.scene),
                        visuals: VisualScene(description: asset.scene),
                        collisionVisuals: VisualScene(description: asset.scene, collisionOnly: true),
                        notes: asset.report.ignored.map { "ignored: \($0)" }
                            + asset.report.conversions.map { "converted: \($0)" })
                } catch {
                    throw ViewerError.load("\(request.url.path): \(error)")
                }
            }
        }
    }

    static let builtIn: [Entry] = [
        entry("scene", summary: "a Newton scene folder (scene.json + scene.bin)", load: NewtonSceneFolderLoader.load),
        importer("urdf", summary: "a URDF robot (fixed base unless --floating)") { request in
            var options = URDFImporter.Options()
            options.base = request.base == .floating ? .floating : .fixed
            if options.base == .floating { options.basePose = .translation(0, 0, 1) }
            return try URDFImporter(options: options).load(request.url)
        },
        importer("mjcf", summary: "a MuJoCo MJCF model (base as authored unless --fixed or --floating)") { request in
            var options = MJCFImporter.Options()
            switch request.base {
            case .asAuthored: options.base = .asAuthored
            case .fixed: options.base = .fixed
            case .floating: options.base = .floating
            }
            return try MJCFImporter(options: options).load(request.url)
        },
        importer("usd", summary: "a USDA file with UsdPhysics rigid bodies and joints (text .usda only)") { request in
            try USDAImporter().load(request.url)
        },
    ]
}

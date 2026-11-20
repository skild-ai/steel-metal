import Foundation
import SteelMetal
import SteelViewerRender

/// A directory of scene folders and its `index.json`: the list the WebGPU viewer's gallery and
/// scene picker read (written by steel-webgpu's `tools/scenes.py`, with curated titles, categories
/// and descriptions). Scenes appear in the index's order; folders it does not list are not shown.
public struct SceneIndex {
    public struct Entry: Decodable, Equatable, Identifiable {
        /// The scene's folder name.
        public var name: String
        public var title: String
        public var about: String
        public var category: String?
        /// Native solver for this card. External WebGPU catalogs default to colored.
        public var mode: SteelSolveMode?
        public var solveMode: SteelSolveMode { mode ?? .colored }
        /// A one-line description for the card; the card shows `about` when there is none.
        public var short: String?

        public var id: String { name }
    }

    public struct Category: Identifiable {
        public var name: String
        public var entries: [Entry]
        public var id: String { name }
    }

    public let directory: URL
    public let entries: [Entry]

    private var folders: [String: URL] = [:]

    /// Website examples ship with the viewer. When a catalog is supplied, its own cards remain
    /// available and take precedence if it supplies a scene with the same name.
    public init(galleryDirectory: URL?) throws {
        guard let resources = Bundle.module.url(forResource: "SkildExamples", withExtension: nil) else {
            throw ViewerError.load("the viewer bundle is missing SkildExamples")
        }
        let bundled = try SceneIndex(directory: resources)
        guard let galleryDirectory, galleryDirectory.standardizedFileURL != bundled.directory else {
            self = bundled
            return
        }
        let external = try SceneIndex(directory: galleryDirectory)
        let existing = Set(external.entries.map(\.name))
        let additions = bundled.entries.filter { !existing.contains($0.name) }
        directory = external.directory
        entries = additions + external.entries
        for entry in additions { folders[entry.name] = bundled.folder(of: entry) }
    }

    /// Reads `directory/index.json`.
    public init(directory: URL) throws {
        self.directory = directory.standardizedFileURL
        let file = self.directory.appendingPathComponent("index.json")
        let data: Data
        do {
            data = try Data(contentsOf: file)
        } catch {
            throw ViewerError.load("\(file.path): \(error.localizedDescription)")
        }
        do {
            entries = try JSONDecoder().decode([Entry].self, from: data)
        } catch {
            throw ViewerError.load("\(file.path) is not a list of scenes: \(error)")
        }
        if entries.isEmpty { throw ViewerError.load("\(file.path) lists no scenes") }
    }

    public func folder(of entry: Entry) -> URL {
        folders[entry.name] ?? directory.appendingPathComponent(entry.name, isDirectory: true)
    }

    /// The entries grouped by category, categories in order of first appearance and entries in
    /// index order; entries without a category go under "Scenes", as in the WebGPU viewer.
    public var categories: [Category] {
        var groups: [Category] = []
        for entry in entries {
            let name = entry.category ?? "Scenes"
            if let index = groups.firstIndex(where: { $0.name == name }) {
                groups[index].entries.append(entry)
            } else {
                groups.append(Category(name: name, entries: [entry]))
            }
        }
        return groups
    }
}

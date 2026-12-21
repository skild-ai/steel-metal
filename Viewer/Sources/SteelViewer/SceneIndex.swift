// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Solver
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
            var decoded = try JSONDecoder().decode([Entry].self, from: data)
            for i in decoded.indices where decoded[i].mode == nil {
                if Self.prefersSerial(folder: self.directory.appendingPathComponent(decoded[i].name, isDirectory: true)) {
                    decoded[i].mode = .serial
                }
            }
            entries = decoded
        } catch {
            throw ViewerError.load("\(file.path) is not a list of scenes: \(error)")
        }
        if entries.isEmpty { throw ViewerError.load("\(file.path) lists no scenes") }
    }

    /// Probes a scene folder's `scene.json` to route cable scenes (for `SteelMetalRodTree`) and
    /// `propagation_interval > 1` scenes to `.serial` when `index.json` leaves `mode` unset.
    private static func prefersSerial(folder: URL) -> Bool {
        struct Probe: Decodable {
            struct Joints: Decodable { let type: [Int]? }
            struct Solver: Decodable {
                let solveMode: String?
                let propagationInterval: Double?
                enum CodingKeys: String, CodingKey {
                    case solveMode = "solve_mode"
                    case propagationInterval = "propagation_interval"
                }
            }
            let joints: Joints?
            let solver: Solver?
        }
        let file = folder.appendingPathComponent("scene.json")
        guard let data = try? Data(contentsOf: file),
              let probe = try? JSONDecoder().decode(Probe.self, from: data)
        else { return false }
        if let explicit = probe.solver?.solveMode {
            return explicit == "serial"
        }
        if let interval = probe.solver?.propagationInterval, interval > 1 {
            return true
        }
        if let types = probe.joints?.type, types.contains(7) {
            return true
        }
        return false
    }

    public func folder(of entry: Entry) -> URL {
        directory.appendingPathComponent(entry.name, isDirectory: true)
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

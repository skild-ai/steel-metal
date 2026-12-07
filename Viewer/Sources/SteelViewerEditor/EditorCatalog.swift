// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Foundation
import SteelViewer

struct EditorCatalog {
    struct Robot: Identifiable {
        let name: String
        let url: URL
        let assets: CatalogRobotAssets?
        let preferredModel: URL?
        var id: URL { url.isFileURL ? url.standardizedFileURL : url }

        func resolvedURL() async throws -> URL {
            if let assets { return try await assets.modelURL(preferred: preferredModel) }
            return url
        }

        func load() async throws -> ImportedAsset {
            let file = try await resolvedURL()
            let fixed = assets?.fixedBase ?? true
            return try await Task.detached(priority: .userInitiated) {
                try SceneEditor.importRobot(at: file, fixedBase: fixed)
            }.value
        }

        init(name: String, url: URL, assets: CatalogRobotAssets? = nil, preferredModel: URL? = nil) {
            self.assets = assets
            self.preferredModel = preferredModel
            self.name = name
            self.url = url
        }

        init(file: URL) {
            self.init(name: file.deletingPathExtension().lastPathComponent, url: file)
        }
    }

    struct Object: Identifiable {
        let name: String
        let insert: (inout EditorScene) -> UUID
        var id: String { name }
    }

    static let so101 = Robot(name: "SO-101", url: CatalogRobotAssets.so101.upstreamModel, assets: .so101)
    static let g1 = Robot(name: "Unitree G1", url: CatalogRobotAssets.g1.upstreamModel, assets: .g1)
    static let table = Object(name: "Table", insert: { $0.addTable() })
    static let cube = Object(name: "Cube", insert: { $0.addCube() })
    static let objects = [table, cube]

    private(set) var robots: [Robot]

    init(suggestedRobot: URL? = nil) throws {
        struct Entry: Decodable {
            let name: String
            let file: String
        }
        guard let index = Bundle.module.url(forResource: "catalog", withExtension: "json", subdirectory: "Robots")
        else {
            throw ViewerError.rendering("The bundled robot catalog is missing.")
        }
        let entries = try JSONDecoder().decode([Entry].self, from: Data(contentsOf: index))
        robots =
            [Self.so101, Self.g1]
            + entries.map {
                Robot(name: $0.name, url: index.deletingLastPathComponent().appendingPathComponent($0.file))
            }
        if let suggestedRobot {
            if suggestedRobot.lastPathComponent == CatalogRobotAssets.so101.modelPath {
                robots[0] = Robot(
                    name: Self.so101.name, url: Self.so101.url, assets: .so101, preferredModel: suggestedRobot)
            }
            // A caller may have edited a model with the same filename as the pinned catalog asset.
            remember(Robot(file: suggestedRobot))
        }
    }

    mutating func remember(_ robot: Robot) {
        if !robots.contains(where: { $0.id == robot.id }) { robots.append(robot) }
    }
}

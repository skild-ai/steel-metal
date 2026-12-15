// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Darwin
import Foundation
import Scene
import SteelViewer

/// scene.json and scene.bin are an ordinary standalone simulation. editor.json records the editable
/// instances. Each imported instance has an additional JSON description in its original coordinates,
/// sharing all mesh and hull bytes with scene.bin. Table and box geometry comes from their parameters.
extension EditorScene {
    func save(to folder: URL) throws {
        let fm = FileManager.default
        guard !fm.fileExists(atPath: folder.path) else { throw CocoaError(.fileWriteFileExists) }
        let staging = folder.deletingLastPathComponent().appendingPathComponent(".steel-editor-" + UUID().uuidString)
        try SceneFolderWriter.write(description, to: staging)
        defer { try? fm.removeItem(at: staging) }
        let root = try FolderGeometryReferences(json: Data(contentsOf: staging.appendingPathComponent("scene.json")))
        var shape = 1, visual = 0
        for entity in entities {
            let shapes = entity.model.shapes.map { item in
                if item.isEditorFloor { return 0 }
                defer { shape += 1 }
                return shape
            }
            let visuals = visual..<(visual + entity.model.visuals.count)
            visual = visuals.upperBound
            guard entity.kind != .table && entity.boxSize == nil else { continue }
            let temporary = staging.appendingPathComponent("local-model")
            try SceneFolderWriter.write(entity.model, to: temporary)
            let local = try Data(contentsOf: temporary.appendingPathComponent("scene.json"))
            let json = try root.rebinding(local, shapes: shapes, visuals: visuals)
            try json.write(to: staging.appendingPathComponent(entity.id.uuidString + ".json"))
            try fm.removeItem(at: temporary)
        }
        for assets in [CatalogRobotAssets.so101, .g1]
        where entities.contains(where: { $0.catalogSource == assets.upstreamModel }) {
            let notices = staging.appendingPathComponent("ThirdPartyNotices/" + assets.name)
            try fm.createDirectory(at: notices, withIntermediateDirectories: true)
            for (name, ext, destination) in [
                (assets.name, "md", "SOURCE.md"), (assets.name + "-LICENSE", "txt", "LICENSE"),
            ] {
                guard let source = Bundle.module.url(forResource: name, withExtension: ext, subdirectory: "Robots")
                else {
                    throw ViewerError.load("The bundled \(assets.name) notice is missing: \(name).\(ext).")
                }
                try fm.copyItem(at: source, to: notices.appendingPathComponent(destination))
            }
        }
        let manifest = EditorDocument(version: 1, entities: entities.map(EditorDocument.Instance.init))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(to: staging.appendingPathComponent("editor.json"))
        // Publish the complete folder in one rename. Another save may have won the destination.
        guard renamex_np(staging.path, folder.path, UInt32(RENAME_EXCL)) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
    }

    static func load(from folder: URL) throws -> Self {
        let root = folder.resolvingSymlinksInPath().standardizedFileURL
        func file(_ name: String) throws -> URL {
            let url = root.appendingPathComponent(name)
            let values = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            guard values.isRegularFile == true, values.isSymbolicLink != true else {
                throw ViewerError.load("Expected a regular file in the scene folder: \(name).")
            }
            return url
        }
        guard FileManager.default.fileExists(atPath: root.appendingPathComponent("editor.json").path) else {
            throw ViewerError.load("This folder has no editor.json. Open a scene saved by the scene editor.")
        }
        let manifest = try JSONDecoder().decode(EditorDocument.self, from: Data(contentsOf: file("editor.json")))
        try manifest.validate()
        let binary = try Data(contentsOf: file("scene.bin"), options: .mappedIfSafe)
        let simulation = try Data(contentsOf: file("scene.json"))
        try FolderGeometryReferences(json: simulation).checkEmbedded()
        _ = try SteelScene.load(json: simulation, bin: binary, folder: root)
        let entities = try manifest.entities.map { entry -> SceneEntity in
            var model: SceneDescription
            if entry.kind == .table {
                model = .worktable
            } else if let size = entry.boxSize {
                model = .editorBox(half: size / 2)
            } else {
                let json = try Data(contentsOf: file(entry.id.uuidString + ".json"))
                // SteelScene supports external mesh paths in general. Editor documents exclusively
                // use inline binary ranges, including for collision shapes that the loader reads eagerly.
                let references = try FolderGeometryReferences(json: json)
                try references.checkEmbedded()
                let asset = try SteelScene.load(json: json, bin: binary, folder: root)
                model = try NewtonSceneConversion.description(of: asset, lenient: true).description
                // Older manifests have only the Newton folder's solver settings.
                if let solver = entry.solver { model.solver = solver.value }
            }
            return SceneEntity(
                id: entry.id, kind: entry.kind, name: entry.name, halfFootprint: entry.halfFootprint,
                model: model, position: entry.position, support: entry.support,
                rotationDegrees: entry.rotationDegrees, fixedBase: entry.fixedBase, boxSize: entry.boxSize,
                catalogSource: entry.catalogSource)
        }
        return Self(entities: entities)
    }
}

private struct EditorDocument: Codable {
    var version: Int
    var entities: [Instance]

    struct Instance: Codable {
        var id: UUID
        var kind: SceneEntity.Kind
        var name: String
        var halfFootprint: SIMD2<Double>
        var position: SIMD3<Double>
        var support: UUID?
        var rotationDegrees: SIMD3<Double>
        var fixedBase: Bool?
        var boxSize: SIMD3<Double>?
        var catalogSource: URL?
        var solver: EditorSolverSettings?

        init(_ entity: SceneEntity) {
            id = entity.id
            kind = entity.kind
            name = entity.name
            halfFootprint = entity.halfFootprint
            position = entity.position
            support = entity.support
            rotationDegrees = entity.rotationDegrees
            fixedBase = entity.fixedBase
            boxSize = entity.boxSize
            catalogSource = entity.catalogSource
            if entity.kind != .table && entity.boxSize == nil {
                solver = EditorSolverSettings(value: entity.model.solver)
            }
        }
    }

    func validate() throws {
        guard version == 1 else { throw ViewerError.load("Unsupported editor document version \(version).") }
        let tables = Set(entities.filter { $0.kind == .table }.map(\.id))
        guard Set(entities.map(\.id)).count == entities.count,
            entities.allSatisfy({ e in
                e.halfFootprint.min() >= 0 && (e.boxSize.map { e.kind == .object && $0.min() > 0 } ?? true)
                    && (e.support.map { tables.contains($0) && e.kind != .table } ?? true)
            })
        else { throw ViewerError.load("Invalid entity identifiers, dimensions or supports in editor.json.") }
    }
}

/// Composition appends each instance's geometry in authoring order, folding the common floor into
/// shape zero. Only the binary ranges must change between the local and composed descriptions.
private struct FolderGeometryReferences {
    typealias Record = [String: Any]
    let document: Record
    let shapes: [Record]
    let visuals: [Record]

    init(json: Data) throws {
        guard let document = try JSONSerialization.jsonObject(with: json) as? Record,
            let shapes = document["shapes"] as? [Record], let visuals = document["visuals"] as? [Record]
        else { throw ViewerError.load("Invalid geometry records in the scene document.") }
        self.document = document
        self.shapes = shapes
        self.visuals = visuals
    }

    func checkEmbedded() throws {
        for record in shapes + visuals {
            if let mesh = record["mesh"] as? Record, mesh["file"] != nil || mesh["texture"] != nil {
                throw ViewerError.load("Editor scene geometry must be embedded in scene.bin.")
            }
        }
    }

    func rebinding(_ json: Data, shapes indices: [Int], visuals range: Range<Int>) throws -> Data {
        let local = try Self(json: json)
        guard local.shapes.count == indices.count, indices.allSatisfy(shapes.indices.contains),
            range.lowerBound >= 0, range.upperBound <= visuals.count, range.count == local.visuals.count
        else { throw ViewerError.load("The saved geometry does not match its editable instance.") }
        func bind(_ record: Record, _ shared: Record) -> Record {
            var copy = record
            for key in ["mesh", "hull"] { copy[key] = shared[key] }
            return copy
        }
        var result = local.document
        result["shapes"] = zip(local.shapes, indices.map { shapes[$0] }).map(bind)
        result["visuals"] = zip(local.visuals, visuals[range]).map(bind)
        return try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys])
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

extension SceneFolderWriter {
    /// Packages an existing Newton folder, retaining playback, UVs, textures and unknown JSON keys.
    /// For scenes referencing sibling asset directories, pass the allowed common ancestor as assetRoot.
    public static func write(from source: URL, to destination: URL, assetRoot: URL? = nil) throws {
        let source = source.standardizedFileURL.resolvingSymlinksInPath()
        let root = (assetRoot ?? source).standardizedFileURL.resolvingSymlinksInPath()
        func resolve(_ path: String, within allowed: URL) throws -> URL {
            guard !path.isEmpty, !path.hasPrefix("/"), !path.contains("\\"), !path.contains("\0"),
                URLComponents(string: path)?.scheme == nil
            else { throw SteelSceneError.invalid("assets", "expected a relative file path: \(path)") }
            let url = source.appendingPathComponent(path).standardizedFileURL.resolvingSymlinksInPath()
            guard url.pathComponents.starts(with: allowed.pathComponents),
                try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true
            else {
                throw SteelSceneError.invalid(
                    "assets", "file is outside the selected asset root or is not regular: \(path)")
            }
            return url
        }
        guard source.pathComponents.starts(with: root.pathComponents) else {
            throw SteelSceneError.invalid("assets", "the asset root must contain the scene folder")
        }
        let json = try Data(contentsOf: resolve("scene.json", within: source))
        let binary = try resolve("scene.bin", within: source)
        try publish(to: destination) { staging in
            var copies = [URL: String]()
            func copy(_ path: String) throws -> String {
                let original = try resolve(path, within: root)
                if let copied = copies[original] { return copied }
                let directory = staging.appendingPathComponent("assets")
                if copies.isEmpty {
                    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
                }
                let ext = original.pathExtension
                let filename = String(copies.count) + (ext.isEmpty ? "" : "." + ext)
                try FileManager.default.copyItem(at: original, to: directory.appendingPathComponent(filename))
                let relative = "assets/" + filename
                copies[original] = relative
                return relative
            }
            typealias Object = [String: Any]
            guard var document = try JSONSerialization.jsonObject(with: json) as? Object else {
                throw SteelSceneError.invalid("scene.json", "expected a scene object")
            }
            // Both paths resolve relative to the scene folder, including textures on file-backed meshes.
            for field in ["shapes", "visuals"] {
                guard var rows = document[field] as? [Object] else { continue }
                for i in rows.indices {
                    guard var mesh = rows[i]["mesh"] as? Object else { continue }
                    for key in ["file", "texture"] {
                        if let path = mesh[key] as? String { mesh[key] = try copy(path) }
                    }
                    rows[i]["mesh"] = mesh
                }
                document[field] = rows
            }
            try FileManager.default.copyItem(at: binary, to: staging.appendingPathComponent("scene.bin"))
            let output =
                copies.isEmpty ? json : try JSONSerialization.data(withJSONObject: document, options: [.sortedKeys])
            try output.write(to: staging.appendingPathComponent("scene.json"))
        }
    }
}

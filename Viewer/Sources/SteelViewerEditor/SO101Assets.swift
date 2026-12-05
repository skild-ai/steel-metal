// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CryptoKit
import Foundation
import SteelViewer

enum SO101Assets {
    static let revision = "141aea7bcac2744d92998e30268c413202a56f96"
    static let repository = URL(string: "https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/")!
        .appendingPathComponent(revision)
    static let modelFile = "so101_new_calib.xml"
    static let upstreamModel = repository.appendingPathComponent("Simulation/SO101").appendingPathComponent(modelFile)

    static func modelURL(preferred: URL? = nil) async throws -> URL {
        let caches = try FileManager.default.url(
            for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        let directory = caches.appendingPathComponent("SteelViewer/SO101").appendingPathComponent(revision)
        guard
            let manifest = Bundle.module.url(forResource: "so101-hashes", withExtension: "json", subdirectory: "Robots")
        else { throw ViewerError.rendering("The SO-101 download manifest is missing.") }
        let hashes = try JSONDecoder().decode([String: String].self, from: Data(contentsOf: manifest))
        if let preferred, preferred.lastPathComponent == modelFile {
            let root = preferred.deletingLastPathComponent()
            let matches = hashes.filter { $0.key != "LICENSE" }.allSatisfy { path, expected in
                guard let data = try? Data(contentsOf: root.appendingPathComponent(path)) else { return false }
                return digest(data) == expected
            }
            if matches { return preferred }
        }
        try await prepare(directory: directory, hashes: hashes) { source in
            let (data, response) = try await URLSession.shared.data(from: source)
            guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                throw ViewerError.rendering("Could not download SO-101 file \(source.lastPathComponent).")
            }
            return data
        }
        return directory.appendingPathComponent(modelFile)
    }

    /// Atomic per-file publication allows interrupted downloads to resume and concurrent windows to share the cache.
    static func prepare(directory: URL, hashes: [String: String], fetch: (URL) async throws -> Data) async throws {
        try FileManager.default.createDirectory(
            at: directory.appendingPathComponent("assets"), withIntermediateDirectories: true)
        for (path, expected) in hashes.sorted(by: { $0.key < $1.key }) {
            try Task.checkCancellation()
            let local = directory.appendingPathComponent(path)
            if let data = try? Data(contentsOf: local), digest(data) == expected { continue }
            let remote = path == "LICENSE" ? repository : upstreamModel.deletingLastPathComponent()
            let data = try await fetch(remote.appendingPathComponent(path))
            guard digest(data) == expected else {
                throw ViewerError.rendering("SO-101 integrity check failed for \(path).")
            }
            try data.write(to: local, options: .atomic)
        }
    }

    private static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

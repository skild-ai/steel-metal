// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CryptoKit
import Foundation
import SteelViewer

struct CatalogRobotAssets {
    let name: String
    let revision: String
    let root: URL
    let modelPath: String
    let license: URL
    let manifest: String
    let fixedBase: Bool

    var upstreamModel: URL { root.appendingPathComponent(modelPath) }

    static let so101: Self = {
        let revision = "141aea7bcac2744d92998e30268c413202a56f96"
        let repo = URL(string: "https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/")!.appendingPathComponent(
            revision)
        return Self(
            name: "SO101", revision: revision, root: repo.appendingPathComponent("Simulation/SO101"),
            modelPath: "so101_new_calib.xml", license: repo.appendingPathComponent("LICENSE"), manifest: "so101-hashes",
            fixedBase: true)
    }()

    static let g1: Self = {
        let revision = "50157c6f6a19a179d7205586a6609da84f01665c"
        let root = URL(string: "https://raw.githubusercontent.com/newton-physics/newton-assets/")!
            .appendingPathComponent(revision).appendingPathComponent("unitree_g1")
        return Self(
            name: "G1", revision: revision, root: root, modelPath: "mjcf/g1_29dof_rev_1_0.xml",
            license: root.appendingPathComponent("LICENSE"), manifest: "g1-hashes", fixedBase: false)
    }()

    func modelURL(preferred: URL? = nil) async throws -> URL {
        let caches = try FileManager.default.url(
            for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        let directory = caches.appendingPathComponent("SteelViewer/" + name).appendingPathComponent(revision)
        guard
            let index = Bundle.module.url(forResource: manifest, withExtension: "json", subdirectory: "Robots")
        else { throw ViewerError.rendering("The \(name) download manifest is missing.") }
        let hashes = try JSONDecoder().decode([String: String].self, from: Data(contentsOf: index))
        if let preferred, preferred.lastPathComponent == modelPath {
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
                throw ViewerError.rendering("Could not download \(name) file \(source.lastPathComponent).")
            }
            return data
        }
        return directory.appendingPathComponent(modelPath)
    }

    /// Atomic per-file publication allows interrupted downloads to resume and concurrent windows to share the cache.
    func prepare(directory: URL, hashes: [String: String], fetch: (URL) async throws -> Data) async throws {
        for (path, expected) in hashes.sorted(by: { $0.key < $1.key }) {
            try Task.checkCancellation()
            let local = directory.appendingPathComponent(path)
            if let data = try? Data(contentsOf: local), digest(data) == expected { continue }
            let remote = path == "LICENSE" ? license : root.appendingPathComponent(path)
            let data = try await fetch(remote)
            guard digest(data) == expected else {
                throw ViewerError.rendering("\(name) integrity check failed for \(path).")
            }
            try FileManager.default.createDirectory(
                at: local.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: local, options: .atomic)
        }
    }

    private func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

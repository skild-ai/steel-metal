// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Foundation
@testable import SteelViewerEditor
import XCTest

final class EditorCatalogTests: XCTestCase {
    func testBundledRobotsCanBeImportedFromTheirCatalogURLs() throws {
        let catalog = try EditorCatalog()
        XCTAssertFalse(catalog.robots.isEmpty)
        XCTAssertEqual(Set(catalog.robots.map(\.id)).count, catalog.robots.count)
        var options = MJCFImporter.Options()
        options.base = .fixed
        XCTAssertEqual(catalog.robots.first?.id, EditorCatalog.so101.id)
        let humanoid = try XCTUnwrap(catalog.robots.first { $0.name == "Unitree G1" })
        XCTAssertEqual(humanoid.id, CatalogRobotAssets.g1.upstreamModel)
        XCTAssertEqual(humanoid.assets?.fixedBase, false)
        for robot in catalog.robots where robot.url.isFileURL {
            let scene = try MJCFImporter(options: options).load(robot.url).scene
            XCTAssertFalse(scene.bodies.isEmpty, robot.name)
        }
    }

    func testSO101CacheRejectsChangedBytesAndWorksOfflineAfterDownload() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let hashes = ["assets/part.stl": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"]
        let path = directory.appendingPathComponent("assets/part.stl")
        do {
            try await CatalogRobotAssets.so101.prepare(directory: directory, hashes: hashes) { _ in Data("wrong".utf8) }
            XCTFail("Expected a checksum error")
        } catch {
            XCTAssertFalse(FileManager.default.fileExists(atPath: path.path))
        }
        let valid = Data("abc".utf8)
        try await CatalogRobotAssets.so101.prepare(directory: directory, hashes: hashes) { source in
            XCTAssertTrue(source.path.hasSuffix("/Simulation/SO101/assets/part.stl"))
            return valid
        }
        try await CatalogRobotAssets.so101.prepare(directory: directory, hashes: hashes) { _ in
            XCTFail("A valid cached model should work offline")
            throw URLError(.notConnectedToInternet)
        }
        try Data("bad".utf8).write(to: path)
        try await CatalogRobotAssets.so101.prepare(directory: directory, hashes: hashes) { _ in valid }
        XCTAssertEqual(try Data(contentsOf: path), valid)
    }

    func testRememberingTheSameLocalModelKeepsOneMenuEntry() throws {
        let file = URL(fileURLWithPath: "/models/arm.xml")
        var catalog = try EditorCatalog(suggestedRobot: file)
        let count = catalog.robots.count
        catalog.remember(.init(file: file))
        XCTAssertEqual(catalog.robots.count, count)
        XCTAssertEqual(catalog.robots.last?.url, file)
    }
}

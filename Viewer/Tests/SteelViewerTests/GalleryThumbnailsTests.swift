// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import AppKit
import Foundation
import Solver
@testable import SteelViewer
@testable import SteelViewerRender
import XCTest

private final class Locked<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Value

    init(_ value: Value) { self.value = value }

    func withLock<T>(_ body: (inout Value) -> T) -> T {
        lock.withLock { body(&value) }
    }
}

@MainActor
final class GalleryThumbnailsTests: XCTestCase {
    private static let onePixelPNG: Data = {
        let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: 2, pixelsHigh: 2, bitsPerSample: 8, samplesPerPixel: 4,
            hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        return rep.representation(using: .png, properties: [:])!
    }()

    private func makeFixtureDirectory(names: [String]) throws -> (dir: URL, cache: URL, viewer: URL) {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("steel-gallery-test-\(UUID().uuidString)", isDirectory: true)
        let scenesDir = root.appendingPathComponent("scenes", isDirectory: true)
        let cacheDir = root.appendingPathComponent("cache", isDirectory: true)
        let viewer = root.appendingPathComponent("steel-viewer")
        try FileManager.default.createDirectory(at: scenesDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        try Data().write(to: viewer)

        let entries = names.map { name in
            ["name": name, "title": name, "about": "about \(name)"]
        }
        let json = try JSONSerialization.data(withJSONObject: entries)
        try json.write(to: scenesDir.appendingPathComponent("index.json"))
        for name in names {
            let folder = scenesDir.appendingPathComponent(name, isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try Data("{}".utf8).write(to: folder.appendingPathComponent("scene.json"))
            try Data().write(to: folder.appendingPathComponent("scene.bin"))
        }
        return (scenesDir, cacheDir, viewer)
    }

    private func waitUntil(timeout: TimeInterval = 5, _ condition: () -> Bool) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() {
            if Date() >= deadline {
                XCTFail("timed out waiting for condition")
                return
            }
            try await Task.sleep(nanoseconds: 5_000_000)
        }
    }

    func testVisibleCardsRenderInGalleryOrderNotReversed() async throws {
        let names = (0..<6).map { "scene_\($0)" }
        let (dir, cache, viewer) = try makeFixtureDirectory(names: names)
        defer { try? FileManager.default.removeItem(at: dir.deletingLastPathComponent()) }

        let index = try SceneIndex(directory: dir)
        let rendered = Locked<[String]>([])
        let png = Self.onePixelPNG
        let thumbnails = try GalleryThumbnails(index: index, viewer: viewer, cache: cache) { entry, partial, _, _ in
            rendered.withLock { $0.append(entry.name) }
            do {
                try png.write(to: partial)
                return nil
            } catch {
                return error.localizedDescription
            }
        }
        // Simulate LazyVGrid firing .onAppear top-to-bottom for all visible cards.
        for name in names { thumbnails.cardAppeared(name) }
        thumbnails.resume()
        try await waitUntil { thumbnails.images.count == names.count }

        XCTAssertEqual(
            rendered.withLock { $0 }, names,
            "visible cards must render top-to-bottom, not reversed by .onAppear")
        for name in names {
            guard case .ready = thumbnails.images[name] else {
                return XCTFail("expected \(name) to be ready")
            }
        }
    }

    func testScrolledVisibleCardsPrioritizedOverOffscreenCards() async throws {
        let names = (0..<6).map { "scene_\($0)" }
        let (dir, cache, viewer) = try makeFixtureDirectory(names: names)
        defer { try? FileManager.default.removeItem(at: dir.deletingLastPathComponent()) }

        let index = try SceneIndex(directory: dir)
        let rendered = Locked<[String]>([])
        let png = Self.onePixelPNG
        let thumbnails = try GalleryThumbnails(index: index, viewer: viewer, cache: cache) { entry, partial, _, _ in
            rendered.withLock { $0.append(entry.name) }
            try? png.write(to: partial)
            return nil
        }
        // Only scenes 3 and 4 are in view; 0..2 and 5 are offscreen.
        thumbnails.cardAppeared("scene_4")
        thumbnails.cardAppeared("scene_3")
        thumbnails.resume()
        try await waitUntil { thumbnails.images.count == names.count }

        XCTAssertEqual(
            rendered.withLock { $0 }, ["scene_3", "scene_4", "scene_0", "scene_1", "scene_2", "scene_5"])
    }

    func testPauseMidRenderRequeuesWithoutFailing() async throws {
        let names = ["scene_0", "scene_1"]
        let (dir, cache, viewer) = try makeFixtureDirectory(names: names)
        defer { try? FileManager.default.removeItem(at: dir.deletingLastPathComponent()) }

        let index = try SceneIndex(directory: dir)
        let png = Self.onePixelPNG
        let state = Locked<(attempts: [String: Int], startedFirst: Bool)>(([:], false))
        let thumbnails = try GalleryThumbnails(index: index, viewer: viewer, cache: cache) {
            entry, partial, token, _ in
            let count = state.withLock { s -> Int in
                let next = (s.attempts[entry.name] ?? 0) + 1
                s.attempts[entry.name] = next
                if entry.name == "scene_0", next == 1 { s.startedFirst = true }
                return next
            }

            if entry.name == "scene_0", count == 1 {
                // Wait until pause() cancels this render token.
                while !token.isCancelled {
                    try? await Task.sleep(nanoseconds: 2_000_000)
                }
                try? Data("partial".utf8).write(to: partial)
                return "interrupted"
            }
            try? png.write(to: partial)
            return nil
        }

        thumbnails.resume()
        try await waitUntil { state.withLock { $0.startedFirst } }
        thumbnails.pause()
        // Allow the cancelled task to unwind and re-queue scene_0.
        try await Task.sleep(nanoseconds: 50_000_000)
        XCTAssertNil(thumbnails.images["scene_0"], "interrupted render must not be marked failed")
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: cache.appendingPathComponent("scene_0.partial.png").path),
            "partial file must be cleaned up on cancellation")

        thumbnails.resume()
        try await waitUntil { thumbnails.images.count == 2 }
        for name in names {
            guard case .ready = thumbnails.images[name] else {
                return XCTFail("expected \(name) to be ready after resume")
            }
        }
    }

    func testStalePartialFilesCleanedOnInit() throws {
        let names = ["scene_0"]
        let (dir, cache, viewer) = try makeFixtureDirectory(names: names)
        defer { try? FileManager.default.removeItem(at: dir.deletingLastPathComponent()) }

        let stale1 = cache.appendingPathComponent("scene_0.partial.png")
        let stale2 = cache.appendingPathComponent(".scene_0.partial.png-clTx")
        try Data("junk".utf8).write(to: stale1)
        try Data("junk".utf8).write(to: stale2)

        let index = try SceneIndex(directory: dir)
        _ = try GalleryThumbnails(index: index, viewer: viewer, cache: cache)
        XCTAssertFalse(FileManager.default.fileExists(atPath: stale1.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: stale2.path))
    }

    func testPreviewMatchesSessionFrameZero() throws {
        let loader = try XCTUnwrap(ContentLoaders.entry("scene"))
        let url = Fixtures.sceneIO("ragdoll")
        for mode in [SteelSolveMode.serial, .colored] {
            let content = try loader.content(ContentLoadRequest(url: url), mode: mode)
            let previewCapture = try HeadlessCapture(
                stage: try ViewerStage.preview(of: content), width: 240, height: 150)
            let sessionCapture = try HeadlessCapture(
                stage: try ViewerStage.session(content, backend: .metal, playing: false), width: 240, height: 150)
            let previewFrame = try previewCapture.render()
            let sessionFrame = try sessionCapture.render()
            XCTAssertEqual(previewFrame.width, sessionFrame.width)
            XCTAssertEqual(previewFrame.height, sessionFrame.height)
            XCTAssertEqual(
                previewFrame.pixels, sessionFrame.pixels,
                "preview frame 0 must match full session frame 0 in \(mode) mode")
        }
    }
}

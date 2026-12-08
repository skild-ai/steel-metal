// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import AppKit
import CryptoKit
import Foundation
import SteelViewerRender

/// The gallery's card images: each scene's initial state, rendered by the viewer's own headless
/// capture (`steel-viewer scene <folder> --mode <card mode> --headless --frames 0`) and cached as a
/// PNG under the user's caches directory. A cached image is used while it is newer than the
/// scene's `scene.json` and `scene.bin`; delete the cache folder to render every scene again.
///
/// Scenes render one at a time, cards that came into view first, each in a process of its own:
/// the window stays responsive while a scene packs and compiles, and a scene that stops its process
/// (the colored step stops on a capacity overflow) fails only its own card, with the reason.
@MainActor
final class GalleryThumbnails: ObservableObject {
    enum Thumbnail {
        case ready(NSImage)
        case failed(String)
    }

    /// The WebGPU gallery's preview size, 16:10.
    static let width = 720
    static let height = 450

    @Published private(set) var images: [String: Thumbnail] = [:]
    /// Where the images of this scene directory are cached.
    let cache: URL
    private let index: SceneIndex
    private let viewer: URL
    private var queue: [SceneIndex.Entry] = []
    private var running: Process?
    /// Set when a scene is opened while an image renders: that render is stopped and redone later.
    private var interrupted = false
    private var paused = true

    /// `viewer` is the `steel-viewer` executable that renders the images.
    init(index: SceneIndex, viewer: URL) throws {
        self.index = index
        self.viewer = viewer
        let manager = FileManager.default
        let digest = SHA256.hash(data: Data(index.directory.path.utf8)).prefix(6).map { String(format: "%02x", $0) }
            .joined()
        do {
            cache = try manager.url(for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
                .appendingPathComponent(
                    "steel-viewer/thumbnails/\(index.directory.lastPathComponent)-\(digest)", isDirectory: true)
            try manager.createDirectory(at: cache, withIntermediateDirectories: true)
        } catch {
            throw ViewerError.rendering("cannot create the thumbnail cache: \(error.localizedDescription)")
        }
        for entry in index.entries {
            if isCurrent(entry), let image = NSImage(contentsOf: file(of: entry)) {
                images[entry.name] = .ready(image)
            } else {
                queue.append(entry)
            }
        }
    }

    /// Renders the missing images, one after another.
    func resume() {
        paused = false
        renderNext()
    }

    /// Stops rendering: the image in progress is abandoned and queued again, so an opening scene
    /// never waits behind a second viewer compiling another scene's shaders.
    func pause() {
        paused = true
        if let running, running.isRunning {
            interrupted = true
            running.terminate()
        }
    }

    /// Ends the rendering process, when the window closes.
    func stop() {
        paused = true
        running?.terminate()
    }

    /// Renders `name` next, when it is still waiting (a card came into view).
    func prioritize(_ name: String) {
        guard let position = queue.firstIndex(where: { $0.name == name }) else { return }
        queue.insert(queue.remove(at: position), at: 0)
    }

    private func file(of entry: SceneIndex.Entry) -> URL { cache.appendingPathComponent("\(entry.name).png") }

    /// Whether the cached image is newer than the scene's files.
    private func isCurrent(_ entry: SceneIndex.Entry) -> Bool {
        func modified(_ url: URL) -> Date? {
            try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate
        }
        guard let rendered = modified(file(of: entry)) else { return false }
        guard let built = modified(viewer), built <= rendered else { return false }
        let folder = index.folder(of: entry)
        return ["scene.json", "scene.bin"].allSatisfy { name in
            modified(folder.appendingPathComponent(name)).map { $0 <= rendered } ?? false
        }
    }

    private func renderNext() {
        guard !paused, running == nil, !queue.isEmpty else { return }
        let entry = queue.removeFirst()
        // Written beside the cached image and moved over it once complete, so a render that is
        // stopped part way never leaves a cached image behind.
        let partial = cache.appendingPathComponent("\(entry.name).partial.png")
        let process = Process()
        process.executableURL = viewer
        process.arguments = [
            "scene", index.folder(of: entry).path, "--mode", entry.solveMode.rawValue, "--headless", "--frames", "0",
            "--size", "\(Self.width)x\(Self.height)", "--output", partial.path,
        ]
        process.standardOutput = FileHandle.nullDevice
        let errors = Pipe()
        process.standardError = errors
        running = process
        Task {
            let failure = await Self.run(process, errors: errors)
            running = nil
            if interrupted {
                interrupted = false
                try? FileManager.default.removeItem(at: partial)
                queue.insert(entry, at: 0)
            } else {
                images[entry.name] = failure.map(Thumbnail.failed) ?? store(partial, for: entry)
            }
            renderNext()
        }
    }

    private func store(_ partial: URL, for entry: SceneIndex.Entry) -> Thumbnail {
        let final = file(of: entry)
        let manager = FileManager.default
        do {
            if manager.fileExists(atPath: final.path) { try manager.removeItem(at: final) }
            try manager.moveItem(at: partial, to: final)
        } catch {
            return .failed("cannot cache \(final.path): \(error.localizedDescription)")
        }
        guard let image = NSImage(contentsOf: final) else { return .failed("cannot read \(final.path)") }
        return .ready(image)
    }

    /// Runs `process` to the end off the main thread; nil when it succeeded, else why it failed.
    private nonisolated static func run(_ process: Process, errors: Pipe) async -> String? {
        await Task.detached {
            do {
                try process.run()
            } catch {
                return "cannot start \(process.executableURL?.path ?? "steel-viewer"): \(error.localizedDescription)"
            }
            let output = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            process.waitUntilExit()
            if process.terminationReason == .exit, process.terminationStatus == 0 { return nil }
            // The viewer's message comes first; the usage text, when printed, follows a blank line.
            let message = output.components(separatedBy: "\n\n")[0]
                .replacingOccurrences(of: "steel-viewer: ", with: "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let reason =
                process.terminationReason == .uncaughtSignal
                ? "the render process stopped on signal \(process.terminationStatus)"
                : "the render process exited with status \(process.terminationStatus)"
            return message.isEmpty ? reason : "\(reason): \(message)"
        }.value
    }
}

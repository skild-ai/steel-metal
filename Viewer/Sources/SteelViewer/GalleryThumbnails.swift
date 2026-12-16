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
/// Scenes render one at a time, visible cards first in gallery order, each in a process of its own:
/// the window stays responsive while a scene loads, and a scene that fails or times out fails only
/// its own card, with the reason.
@MainActor
final class GalleryThumbnails: ObservableObject {
    enum Thumbnail {
        case ready(NSImage)
        case failed(String)
    }

    /// Per-render cancellation and timeout coordinator shared between the main actor and the
    /// detached render task.
    final class RenderToken: @unchecked Sendable {
        private let lock = NSLock()
        private var cancelled = false
        private var timedOut = false
        private var process: Process?

        var isCancelled: Bool {
            lock.lock()
            defer { lock.unlock() }
            return cancelled
        }

        var isTimedOut: Bool {
            lock.lock()
            defer { lock.unlock() }
            return timedOut
        }

        /// Starts `process` unless this token has already been cancelled. Returns `false` if
        /// cancelled before launch.
        func start(_ process: Process) throws -> Bool {
            lock.lock()
            if cancelled {
                lock.unlock()
                return false
            }
            self.process = process
            do {
                try process.run()
                lock.unlock()
                return true
            } catch {
                self.process = nil
                lock.unlock()
                throw error
            }
        }

        func cancel() {
            lock.lock()
            cancelled = true
            let running = process
            lock.unlock()
            if let running, running.isRunning { running.terminate() }
        }

        func terminateForTimeout() {
            lock.lock()
            if cancelled {
                lock.unlock()
                return
            }
            timedOut = true
            let running = process
            lock.unlock()
            if let running, running.isRunning { running.terminate() }
        }
    }

    typealias Runner = @Sendable (SceneIndex.Entry, URL, RenderToken, TimeInterval) async -> String?

    /// The WebGPU gallery's preview size, 16:10.
    nonisolated static let width = 720
    nonisolated static let height = 450
    /// Upper bound on a single thumbnail render so a hung child cannot stall the remaining cards.
    nonisolated static let defaultTimeout: TimeInterval = 30

    @Published private(set) var images: [String: Thumbnail] = [:]
    /// Where the images of this scene directory are cached.
    let cache: URL
    private let index: SceneIndex
    private let viewer: URL
    private let order: [String: Int]
    private let timeout: TimeInterval
    private let runner: Runner
    private var queue: [SceneIndex.Entry] = []
    private var visible: Set<String> = []
    private var activeToken: RenderToken?
    private var paused = true

    /// `viewer` is the `steel-viewer` executable that renders the images.
    convenience init(index: SceneIndex, viewer: URL) throws {
        let manager = FileManager.default
        let digest = SHA256.hash(data: Data(index.directory.path.utf8)).prefix(6).map { String(format: "%02x", $0) }
            .joined()
        let cache: URL
        do {
            cache = try manager.url(for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
                .appendingPathComponent(
                    "steel-viewer/thumbnails/\(index.directory.lastPathComponent)-\(digest)", isDirectory: true)
        } catch {
            throw ViewerError.rendering("cannot create the thumbnail cache: \(error.localizedDescription)")
        }
        try self.init(index: index, viewer: viewer, cache: cache, timeout: Self.defaultTimeout, runner: nil)
    }

    init(
        index: SceneIndex, viewer: URL, cache: URL, timeout: TimeInterval = defaultTimeout, runner: Runner? = nil
    ) throws {
        self.index = index
        self.viewer = viewer
        self.cache = cache
        self.timeout = timeout
        self.order = Dictionary(uniqueKeysWithValues: index.entries.enumerated().map { ($1.name, $0) })
        let folderForEntry = index.folder(of:)
        self.runner = runner ?? { entry, partial, token, timeout in
            await Self.renderProcess(
                viewer: viewer, folder: folderForEntry(entry), mode: entry.solveMode.rawValue,
                partial: partial, token: token, timeout: timeout)
        }
        let manager = FileManager.default
        do {
            try manager.createDirectory(at: cache, withIntermediateDirectories: true)
        } catch {
            throw ViewerError.rendering("cannot create the thumbnail cache: \(error.localizedDescription)")
        }
        // Remove any `.partial.png` leftovers from an earlier interrupted run.
        if let contents = try? manager.contentsOfDirectory(at: cache, includingPropertiesForKeys: nil) {
            for item in contents where item.lastPathComponent.contains(".partial.png") {
                try? manager.removeItem(at: item)
            }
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
    /// never waits behind a second viewer.
    func pause() {
        paused = true
        activeToken?.cancel()
    }

    /// Ends the rendering process, when the window closes.
    func stop() {
        paused = true
        activeToken?.cancel()
    }

    /// Marks `name` as visible in the gallery viewport; visible cards render before offscreen ones,
    /// in gallery order (top-to-bottom, left-to-right).
    func cardAppeared(_ name: String) {
        visible.insert(name)
    }

    /// Marks `name` as no longer visible in the gallery viewport.
    func cardDisappeared(_ name: String) {
        visible.remove(name)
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

    private func rank(of entry: SceneIndex.Entry) -> Int {
        order[entry.name] ?? Int.max
    }

    /// Picks the next entry to render: the earliest visible card in gallery order, or the earliest
    /// queued card when no visible card is pending.
    private func popNextEntry() -> SceneIndex.Entry? {
        guard !queue.isEmpty else { return nil }
        var bestIndex: Int?
        var bestIsVisible = false
        var bestRank = Int.max
        for (i, entry) in queue.enumerated() {
            let isVisible = visible.contains(entry.name)
            let entryRank = rank(of: entry)
            if bestIndex == nil || (isVisible && !bestIsVisible)
                || (isVisible == bestIsVisible && entryRank < bestRank)
            {
                bestIndex = i
                bestIsVisible = isVisible
                bestRank = entryRank
            }
        }
        return bestIndex.map { queue.remove(at: $0) }
    }

    private func requeue(_ entry: SceneIndex.Entry) {
        guard !queue.contains(where: { $0.name == entry.name }) else { return }
        let entryRank = rank(of: entry)
        if let position = queue.firstIndex(where: { rank(of: $0) > entryRank }) {
            queue.insert(entry, at: position)
        } else {
            queue.append(entry)
        }
    }

    private func renderNext() {
        guard !paused, activeToken == nil, let entry = popNextEntry() else { return }
        // Written beside the cached image and moved over it once complete, so a render that is
        // stopped part way never leaves a cached image behind.
        let partial = cache.appendingPathComponent("\(entry.name).partial.png")
        try? FileManager.default.removeItem(at: partial)
        let token = RenderToken()
        activeToken = token
        let runner = self.runner
        let timeout = self.timeout
        Task {
            let failure = await runner(entry, partial, token, timeout)
            if activeToken === token { activeToken = nil }
            if token.isCancelled {
                try? FileManager.default.removeItem(at: partial)
                requeue(entry)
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
            try? manager.removeItem(at: partial)
            return .failed("cannot cache \(final.path): \(error.localizedDescription)")
        }
        guard let image = NSImage(contentsOf: final) else { return .failed("cannot read \(final.path)") }
        return .ready(image)
    }

    /// Runs `steel-viewer` to the end off the main thread; nil when it succeeded, else why it failed.
    private nonisolated static func renderProcess(
        viewer: URL, folder: URL, mode: String, partial: URL, token: RenderToken, timeout: TimeInterval
    ) async -> String? {
        await Task.detached {
            let process = Process()
            process.executableURL = viewer
            process.arguments = [
                "scene", folder.path, "--mode", mode, "--headless", "--frames", "0",
                "--size", "\(Self.width)x\(Self.height)", "--output", partial.path,
            ]
            process.standardOutput = FileHandle.nullDevice
            let errors = Pipe()
            process.standardError = errors
            do {
                guard try token.start(process) else { return nil }
            } catch {
                return "cannot start \(viewer.path): \(error.localizedDescription)"
            }
            let watchdog = DispatchWorkItem { token.terminateForTimeout() }
            DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + timeout, execute: watchdog)
            let output = String(decoding: errors.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            process.waitUntilExit()
            watchdog.cancel()
            if token.isCancelled { return nil }
            if token.isTimedOut { return "thumbnail render timed out after \(Int(timeout))s" }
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

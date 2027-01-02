// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import SteelViewerRender
import SwiftUI

/// The native gallery shows the scenes in a supplied index as cards, grouped
/// by category, as in the WebGPU viewer's gallery. A card opens its scene with its selected solver in
/// the same window; the scene's Menu button comes back here, with the scene paused, and Close (or
/// Escape, or the scene's own card) returns to it.
@MainActor
public final class SceneGallery: ObservableObject {
    public struct OpenScene {
        public let entry: SceneIndex.Entry
        public let model: PlayerModel
    }

    public let index: SceneIndex
    let thumbnails: GalleryThumbnails
    /// The open scene, shown unless the gallery covers it.
    @Published public private(set) var scene: OpenScene?
    @Published public private(set) var showsGallery = true
    /// The scene being loaded.
    @Published public private(set) var loading: SceneIndex.Entry?
    /// Why the last scene picked could not be opened.
    @Published public private(set) var failure: String?
    /// Called with the window title for what is shown.
    public var onTitleChange: (String) -> Void = { _ in }

    private let load: (SceneIndex.Entry) throws -> SimulationContent
    /// Whether the scene was playing when the gallery covered it.
    private var resumesPlaying = false

    /// `viewer` is the `steel-viewer` executable (it renders the thumbnails); `load` reads a scene
    /// folder into simulation content.
    public convenience init(index: SceneIndex, viewer: URL, load: @escaping (URL) throws -> SimulationContent) throws {
        try self.init(index: index, viewer: viewer, loadEntry: { try load(index.folder(of: $0)) })
    }

    /// Uses the registered Newton scene loader and the solver each gallery card requests.
    public convenience init(index: SceneIndex, viewer: URL) throws {
        guard let loader = ContentLoaders.entry("scene") else {
            throw ViewerError.invalidArgument("no loader for scene folders")
        }
        try self.init(index: index, viewer: viewer, loadEntry: { entry in
            var request = ContentLoadRequest(url: index.folder(of: entry))
            request.preferColoredPropagation = true
            return try loader.content(request, mode: entry.solveMode)
        })
    }

    private init(index: SceneIndex, viewer: URL, loadEntry: @escaping (SceneIndex.Entry) throws -> SimulationContent) throws {
        self.index = index
        self.load = loadEntry
        thumbnails = try GalleryThumbnails(index: index, viewer: viewer)
        thumbnails.resume()
    }

    /// What is shown: "Scenes", or the open scene's title.
    public var title: String {
        guard let scene, !showsGallery else { return "Scenes" }
        return scene.entry.title
    }

    /// Opens `entry`'s scene, or returns to it when it is the open one. The folder is read, packed
    /// and compiled off the main thread; the stage is made on it.
    public func pick(_ entry: SceneIndex.Entry) {
        guard loading == nil else { return }
        if entry.name == scene?.entry.name { return closeGallery() }
        loading = entry
        failure = nil
        thumbnails.pause()
        let load = self.load
        Task {
            do {
                let (content, session) = try await Task.detached {
                    let content = try load(entry)
                    return (content, try SimulationSession(content: content, backend: .metal))
                }.value
                let stage = try ViewerStage.session(session, of: content, playing: true, concurrent: true)
                scene?.model.stage.player.stop()
                scene = OpenScene(entry: entry, model: PlayerModel(stage: stage))
                showsGallery = false
            } catch {
                failure = "\(entry.title) (\(entry.name)): \(error)"
                thumbnails.resume()
            }
            loading = nil
            onTitleChange(title)
        }
    }

    /// Covers the open scene with the gallery, pausing it.
    public func showGallery() {
        guard let player = scene?.model.stage.player else { return }
        resumesPlaying = player.isPlaying
        player.isPlaying = false
        showsGallery = true
        thumbnails.resume()
        onTitleChange(title)
    }

    /// Returns to the open scene, playing again if it was.
    public func closeGallery() {
        guard let player = scene?.model.stage.player else { return }
        thumbnails.pause()
        player.isPlaying = resumesPlaying
        showsGallery = false
        onTitleChange(title)
    }

    /// Stops the scene's simulation thread and the thumbnail rendering, when the window closes.
    public func stop() {
        thumbnails.stop()
        scene?.model.stage.player.stop()
    }
}

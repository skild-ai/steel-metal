// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Metal
import simd
import Scene
import SteelViewer
import SwiftUI

@MainActor
final class SceneEditor: ObservableObject {
    let stage: ViewerStage
    enum SaveStatus: Equatable {
        case untitled, modified, saved(URL)
    }

    // Imported assets are immutable for the life of an instance. The editor changes
    // membership, ordering and these authored properties; playback changes none of them.
    private struct SavedItem: Equatable {
        let id: UUID
        let position, rotation: SIMD3<Double>
        let size: SIMD3<Double>?
        let fixed: Bool?
        let support: UUID?

        init(_ item: SceneEntity) {
            id = item.id
            position = item.position
            rotation = item.rotationDegrees
            size = item.boxSize
            fixed = item.fixedBase
            support = item.support
        }
    }

    private var documentID = UUID()
    @Published private var folderCopy: (url: URL, items: [SavedItem])?
    var savedFolder: URL? { folderCopy?.url }
    var saveStatus: SaveStatus {
        guard let folderCopy else { return scene.isEmpty ? .untitled : .modified }
        let matches = scene.entities.elementsEqual(folderCopy.items) { SavedItem($0) == $1 }
        return matches ? .saved(folderCopy.url) : .modified
    }

    @Published private(set) var scene = EditorScene()
    @Published private(set) var selectedID: UUID?
    var selectedName: String? { selectedID.flatMap { scene.entity($0)?.name } }
    @Published private(set) var preview: PlayerModel?
    private(set) var jointControls: RobotJointControls?
    @Published var placeOnFloor = false
    @Published private(set) var placementMessage: String?
    @Published var error: String?

    private var editPlayer: SessionPlayer?
    private var poses: [Transform] = []

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw ViewerError.rendering("No Metal device") }
        stage = try ViewerStage(player: EmptyScenePlayer(device: device), device: device)
    }

    func newScene() throws {
        try replaceScene(EditorScene())
        documentID = UUID()
        folderCopy = nil
        preview = nil
    }

    func select(_ id: UUID?) {
        guard preview == nil else { return }
        placeOnFloor = false
        placementMessage = nil
        selectedID = id.flatMap { scene.entity($0)?.id }
    }

    func addObject(_ entry: EditorCatalog.Object) throws {
        guard preview == nil else { return }
        var changed = scene
        _ = entry.insert(&changed)
        try replaceScene(changed, frameContents: true)
    }

    func deleteSelection() throws {
        guard preview == nil, let selectedID else { return }
        var changed = scene
        changed.remove(selectedID)
        try replaceScene(changed)
    }

    func addRobot(_ url: URL, name: String? = nil) throws {
        guard preview == nil else { return }
        try addRobot(Self.importRobot(at: url), name: name ?? url.deletingPathExtension().lastPathComponent)
    }

    nonisolated static func importRobot(at url: URL, fixedBase: Bool = true) throws -> ImportedAsset {
        var options = MJCFImporter.Options()
        options.groundIfMissing = false
        options.base = fixedBase ? .fixed : .asAuthored
        return try MJCFImporter(options: options).load(url)
    }

    func saveScene(to folder: URL) async throws {
        let authored = scene, savingDocument = documentID
        try await Task.detached(priority: .userInitiated) { try authored.save(to: folder) }.value
        if documentID == savingDocument { folderCopy = (folder, authored.entities.map(SavedItem.init)) }
    }

    func openScene(_ loaded: EditorScene, from folder: URL? = nil) throws {
        try replaceScene(loaded, frameContents: true)
        documentID = UUID()
        folderCopy = folder.map { ($0, loaded.entities.map(SavedItem.init)) }
        preview = nil
    }

    func addRobot(_ imported: ImportedAsset, name: String, catalogSource: URL? = nil) throws {
        guard preview == nil else { return }
        var changed = scene
        let asset = imported.scene
        guard !asset.bodies.isEmpty || asset.shapes.contains(where: { $0.geometry != .plane }) || !asset.visuals.isEmpty
        else {
            throw ViewerError.rendering("This MJCF contains no objects to add.")
        }
        _ = changed.addRobot(asset, name: name, catalogSource: catalogSource, report: imported.report)
        try replaceScene(changed, frameContents: true)
    }

    private func editPlayer(for scene: EditorScene) throws -> SessionPlayer {
        let content = try SimulationContent.description(scene.description)
        let session = try SimulationSession(content: content, backend: .metal)
        let device = stage.renderer.device
        let render = try RenderScene(
            device: device, visuals: content.visuals,
            worlds: 1, poses: session.bodyPoses(), textures: stage.textures)
        return SessionPlayer(session: session, renderScene: render, playing: false)
    }

    private func replaceScene(_ changed: EditorScene, frameContents: Bool = false) throws {
        if changed.isEmpty {
            try stage.replace(player: EmptyScenePlayer(device: stage.renderer.device, textures: stage.textures))
            stage.resetCamera()
            editPlayer = nil
            poses = []
            scene = changed
            selectedID = nil
            return
        }
        let replacement = try editPlayer(for: changed)
        try stage.replace(player: replacement)
        if frameContents { stage.resetCamera() }
        editPlayer = replacement
        poses = replacement.session.bodyPoses()
        scene = changed
        placeOnFloor = false
        selectedID = nil
    }

    /// Move each affected body rigidly with its instance, preserving the authored articulation.
    /// Keep the edit renderer paused at those poses. Playback compiles the new authored scene.
    private func applyPlacement(_ changed: EditorScene, player: SessionPlayer) throws {
        var updated = poses
        let bodies = player.session.content.solverBodyOfDescriptionBody
        var bodyStart = 0
        for (before, after) in zip(scene.entities, changed.entities) {
            if before.position != after.position || before.rotationDegrees != after.rotationDegrees {
                let delta = (after.placement * before.placement.inverse).transform
                // World-attached planes have no pose slot to update.
                if after.model.shapes.contains(where: { $0.body == nil && !$0.isEditorFloor }) {
                    try replaceScene(changed)
                    return
                }
                for body in bodyStart..<(bodyStart + after.model.bodies.count) {
                    let solverBody = bodies[body]
                    if updated.indices.contains(solverBody) { updated[solverBody] = delta * updated[solverBody] }
                }
            }
            bodyStart += after.model.bodies.count
        }
        try player.renderScene.update(poses: updated)
        poses = updated
        scene = changed
        placeOnFloor = false
        selectedID = nil
    }

    func rotateSelection(to angles: SIMD3<Double>) throws {
        guard preview == nil, let id = selectedID, let player = editPlayer,
            scene.entity(id)?.rotationDegrees != angles
        else { return }
        var changed = scene
        guard changed.rotate(id, to: angles) else {
            throw ViewerError.rendering("The rotated item needs more clearance.")
        }
        try applyPlacement(changed, player: player)
        selectedID = id
    }

    func configureSelection(position: SIMD3<Double>, rotation: SIMD3<Double>, fixed: Bool?, size: SIMD3<Double>?) throws
    {
        guard preview == nil, let selectedID else { return }
        var changed = scene
        guard changed.configure(selectedID, position: position, rotation: rotation, fixed: fixed, size: size)
        else {
            throw ViewerError.rendering(
                "Check the dimensions and position. The box must clear the floor and table geometry.")
        }
        if let before = scene.entity(selectedID), let after = changed.entity(selectedID),
            before.position == after.position, before.rotationDegrees == after.rotationDegrees,
            before.fixedBase == after.fixedBase, before.boxSize == after.boxSize, before.support == after.support
        {
            return
        }
        if let player = editPlayer, let before = scene.entity(selectedID),
            before.fixedBase == fixed, before.boxSize == size
        {
            try applyPlacement(changed, player: player)
        } else {
            try replaceScene(changed)
        }
        self.selectedID = selectedID
    }

    func click(_ ray: PointerRay) throws {
        guard preview == nil, let editPlayer else { return }
        let render = editPlayer.renderScene
        placementMessage = nil
        let hit = render.visuals.pick(
            origin: ray.origin, direction: ray.direction, poses: poses,
            offsets: render.worldOffsets, accepts: { _, _ in true })
        let bodyMap = editPlayer.session.content.solverBodyOfDescriptionBody
        let target = hit.flatMap { bodyMap.firstIndex(of: $0.body) }.flatMap { scene.entity(forBody: $0) }

        var changed = scene
        if let target, target.id == selectedID {
            select(nil)
            return
        }
        if let hit, let target, !placeOnFloor {
            if target.kind == .table, let selectedID, scene.entity(selectedID)?.kind != .table {
                if changed.move(selectedID, to: SIMD3<Double>(hit.point), on: target.id) {
                    try applyPlacement(changed, player: editPlayer)
                } else {
                    placementMessage = "Click the top surface, or enable floor placement to reach underneath."
                }
            } else {
                select(target.id)
            }
        } else if let selectedID, ray.direction.z < -1e-6 {
            let origin = ray.origin - render.worldOffsets[0]
            let distance = -origin.z / ray.direction.z
            guard distance >= 0 else { return }
            let point = origin + distance * ray.direction
            if changed.move(selectedID, to: SIMD3(Double(point.x), Double(point.y), 0), on: nil) {
                try applyPlacement(changed, player: editPlayer)
            } else {
                placementMessage = "This spot is obstructed. Choose a clear area on the floor."
            }
        }
    }

    func togglePreview() throws {
        guard let editPlayer else { return }
        if preview == nil {
            let authored = scene
            var controls: RobotJointControls?
            let content = try SimulationContent.description(authored.description) { compiled in
                let panel = RobotJointControls(scene: authored, compiled: compiled)
                controls = panel.joints.isEmpty ? nil : panel
                return controls
            }
            let playback = try ConcurrentSessionPlayer.make(
                content, settings: SimulationSettings(content: content, backend: .metal),
                playing: true, speed: 1, textures: stage.textures)
            try stage.replace(player: playback)
            jointControls = controls
            preview = PlayerModel(stage: stage)
        } else {
            try stage.replace(player: editPlayer)
            jointControls = nil
            preview = nil
        }
        selectedID = nil
    }

    /// Also release the preview's simulation thread when closing the editor window during playback.
    func stopPreview() {
        preview?.stage.player.stop()
        preview = nil
    }
}

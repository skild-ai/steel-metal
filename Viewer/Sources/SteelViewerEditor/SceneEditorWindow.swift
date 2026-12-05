// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import AppKit
import SteelViewer
import SwiftUI
import UniformTypeIdentifiers

@MainActor
public enum SceneEditorWindow {
    public static func run(suggestedRobot: URL?) throws {
        let editor = try SceneEditor()
        let catalog = try EditorCatalog(suggestedRobot: suggestedRobot)
        ViewerWindow.run(title: "Scene Editor — steel-viewer") { _ in
            EditorView(editor: editor, catalog: catalog)
        }
        editor.stopPreview()
    }
}

struct EditorView: View {
    @ObservedObject var editor: SceneEditor
    @ViewState var catalog: EditorCatalog
    @ViewState private var confirmsNewScene = false
    @ViewState private var operation: String?
    @ViewState private var operationTask: Task<Void, Never>?

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Button("New Scene") { confirmsNewScene = true }
                    .keyboardShortcut("n", modifiers: .command)
                    .disabled(editor.scene.isEmpty)
                Button("Open…") { openScene() }
                    .keyboardShortcut("o", modifiers: .command)
                Button("Save As…") { saveScene() }
                    .keyboardShortcut("s", modifiers: [.command, .shift])
                    .disabled(editor.scene.isEmpty)
                if editor.preview == nil {
                    Menu("Add Robot") {
                        ForEach(catalog.robots) { robot in
                            Button(robot.name) { loadRobot(robot) }
                        }
                        Divider()
                        Button("Import MJCF…") { importRobot() }
                    }
                    .fixedSize()
                    Menu("Add Object") {
                        ForEach(EditorCatalog.objects) { object in
                            Button(object.name) { attempt { try editor.addObject(object) } }
                        }
                    }
                    .fixedSize()
                    Divider().frame(height: 16)
                    Button("Delete", systemImage: "trash") { deleteSelection() }
                        .keyboardShortcut(.delete, modifiers: [])
                        .disabled(editor.selectedID == nil)
                }
                Spacer()
                Button(editor.preview == nil ? "Play" : "Return to Edit") { attempt { try editor.togglePreview() } }
                    .disabled(editor.scene.isEmpty)
            }
            .padding(10)
            Divider()
            if let preview = editor.preview {
                ViewerView(model: preview)
            } else {
                HStack(spacing: 0) {
                    if !editor.scene.isEmpty {
                        VStack(alignment: .leading, spacing: 0) {
                            List(selection: Binding(get: { editor.selectedID }, set: { editor.select($0) })) {
                                Section("Scene") {
                                    ForEach(editor.scene.entities) { item in
                                        Text(item.name).tag(item.id)
                                    }
                                }
                            }
                            .accessibilityLabel("Scene items")
                            .listStyle(.sidebar)
                            .onDeleteCommand(perform: deleteSelection)
                            if let id = editor.selectedID, editor.scene.entity(id)?.kind != .table {
                                Divider()
                                SelectionInspector(editor: editor).padding(10)
                            }
                        }
                        .frame(width: 248)
                        Divider()
                    }
                    ViewerCanvas(stage: editor.stage, onDelete: editor.selectedID == nil ? nil : deleteSelection) {
                        ray in attempt { try editor.click(ray) }
                    }
                    .overlay(alignment: .bottom) {
                        if let name = editor.selectedName {
                            Text(
                                editor.placementMessage
                                    ?? (editor.placeOnFloor
                                        ? "Click the floor location for \(name)."
                                        : "\(name) selected. Click a surface to place, or click it again to deselect.")
                            )
                            .padding(8).background(.regularMaterial, in: Capsule()).padding(10)
                            .allowsHitTesting(false)
                        }
                    }
                }
            }
        }
        .frame(minWidth: 790, minHeight: 480)
        .disabled(operation != nil)
        .overlay {
            if let operation {
                HStack {
                    ProgressView().controlSize(.small)
                    Text(operation)
                }
                .padding().background(.regularMaterial, in: RoundedRectangle(cornerRadius: 10))
            }
        }
        .onDisappear { operationTask?.cancel() }
        .confirmationDialog(
            "Discard this scene and start a new one?", isPresented: $confirmsNewScene, titleVisibility: .visible
        ) {
            Button("Discard and Start New Scene", role: .destructive) { attempt { try editor.newScene() } }
            Button("Cancel", role: .cancel) {}
        }
        .alert(
            "Scene editor", isPresented: Binding(get: { editor.error != nil }, set: { if !$0 { editor.error = nil } })
        ) {
            Button("OK") { editor.error = nil }
        } message: {
            Text(editor.error ?? "")
        }
    }

    private func attempt(_ operation: () throws -> Void) {
        do { try operation() } catch { editor.error = String(describing: error) }
    }

    private func deleteSelection() {
        attempt { try editor.deleteSelection() }
    }

    private func importRobot() {
        let panel = NSOpenPanel()
        panel.title = "Import a fixed-base MJCF robot"
        panel.allowedContentTypes = [.xml]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        loadRobot(EditorCatalog.Robot(file: url))
    }

    private func loadRobot(_ robot: EditorCatalog.Robot) {
        perform("Loading \(robot.name)…") {
            let url = try await robot.resolvedURL()
            let asset = try await Task.detached(priority: .userInitiated) { try SceneEditor.importRobot(at: url) }.value
            try Task.checkCancellation()
            try editor.addRobot(
                asset, name: robot.name, catalogSource: robot.id == EditorCatalog.so101.id ? robot.id : nil)
            catalog.remember(robot)
        }
    }

    private func saveScene() {
        let panel = NSSavePanel()
        panel.title = "Save the authored scene to a new folder"
        panel.nameFieldLabel = "Scene folder:"
        panel.nameFieldStringValue = "Untitled Scene"
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let authored = editor.scene
        perform("Saving scene…") {
            try await Task.detached(priority: .userInitiated) { try authored.save(to: url) }.value
        }
    }

    private func openScene() {
        let panel = NSOpenPanel()
        panel.title = "Open a saved editor scene folder"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        if !editor.scene.isEmpty {
            let alert = NSAlert()
            alert.messageText = "Replace the current scene?"
            alert.informativeText = "Opening another scene will discard unsaved changes."
            alert.addButton(withTitle: "Cancel")
            alert.addButton(withTitle: "Open Scene")
            guard alert.runModal() == .alertSecondButtonReturn else { return }
        }
        perform("Opening scene…") {
            let loaded = try await Task.detached(priority: .userInitiated) { try EditorScene.load(from: url) }.value
            try Task.checkCancellation()
            try editor.openScene(loaded)
        }
    }

    private func perform(_ message: String, action: @escaping @MainActor () async throws -> Void) {
        guard operation == nil else { return }
        operation = message
        operationTask = Task { @MainActor in
            defer {
                operation = nil
                operationTask = nil
            }
            do { try await action() } catch is CancellationError {} catch { editor.error = String(describing: error) }
        }
    }
}

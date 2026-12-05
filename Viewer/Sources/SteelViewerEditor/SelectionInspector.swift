// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

struct SelectionInspector: View {
    @ObservedObject var editor: SceneEditor

    var body: some View {
        if editor.preview == nil, let id = editor.selectedID, let entity = editor.scene.entity(id),
            entity.kind != .table
        {
            VStack(alignment: .leading, spacing: 8) {
                TransformFields(editor: editor, entity: entity)
                if let report = entity.importReport {
                    ImportReportInspector(name: entity.name, report: report)
                }
            }.id(id)
        }
    }
}

private final class TransformDraft: ObservableObject {
    @Published var position: SIMD3<Double>
    @Published var rotation: SIMD3<Double>
    @Published var size: SIMD3<Double>
    @Published var fixed: Bool

    init(_ entity: SceneEntity) {
        position = entity.position
        rotation = entity.rotationDegrees
        size = entity.boxSize ?? .zero
        fixed = entity.fixedBase ?? false
    }
}

private struct TransformFields: View {
    @ObservedObject var editor: SceneEditor
    @StateObject private var draft: TransformDraft
    let entity: SceneEntity

    init(editor: SceneEditor, entity: SceneEntity) {
        self.editor = editor
        self.entity = entity
        _draft = StateObject(wrappedValue: TransformDraft(entity))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            vectorFields("Position (m)", value: $draft.position)
            vectorFields("Rotation (°)", value: $draft.rotation)
            if entity.boxSize != nil { vectorFields("Box size (m)", value: $draft.size) }
            if entity.fixedBase != nil {
                Picker("Base", selection: $draft.fixed) {
                    Text("Fixed").tag(true)
                    Text("Free").tag(false)
                }.pickerStyle(.segmented)
            }
            Button("Apply changes") {
                do {
                    try editor.configureSelection(
                        position: draft.position, rotation: draft.rotation,
                        fixed: entity.fixedBase == nil ? nil : draft.fixed,
                        size: entity.boxSize == nil ? nil : draft.size)
                } catch { editor.error = String(describing: error) }
            }
            Toggle("Place on floor through objects", isOn: $editor.placeOnFloor)
                .help("Click the floor underneath the pointer, even when the tabletop hides it.")
        }
    }

    private func vectorFields(_ title: String, value: Binding<SIMD3<Double>>) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(.caption)
            HStack(spacing: 5) {
                ForEach(0..<3) { i in
                    let axis = ["X", "Y", "Z"][i]
                    Text(axis).font(.caption2)
                    TextField(
                        axis,
                        value: Binding(
                            get: { value.wrappedValue[i] },
                            set: { value.wrappedValue[i] = $0 }), format: .number.precision(.fractionLength(0...8))
                    )
                    .accessibilityLabel("\(title) \(axis)")
                }
            }
        }
    }
}

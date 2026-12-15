// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import SteelViewer
import SwiftUI

struct SelectionInspector: View {
    @ObservedObject var editor: SceneEditor

    var body: some View {
        if editor.preview == nil, let id = editor.selectedID, let entity = editor.scene.entity(id) {
            OrientationControls(editor: editor, entity: entity)
            if entity.kind != .table {
                TransformFields(editor: editor, entity: entity).id(id)
            }
            if entity.kind == .robot, entity.model.actuators.contains(where: { $0.kind == .position }) {
                Text("Press Play to move the joints.").font(.caption)
            }
            if let report = entity.importReport {
                ImportReportInspector(name: entity.name, report: report)
            }
        }
    }
}

private struct OrientationControls: View {
    @ObservedObject var editor: SceneEditor
    let entity: SceneEntity
    @ViewState private var axis = 0

    private var angle: Double { entity.rotationDegrees[axis] }

    private func rotate(to angle: Double) {
        // Preserve the other components, including edits made since the last redraw.
        guard let current = editor.scene.entity(entity.id), editor.selectedID == entity.id else { return }
        var angles = current.rotationDegrees
        angles[axis] = angle
        do { try editor.rotateSelection(to: angles) } catch { editor.error = String(describing: error) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Picker("Rotation", selection: $axis) {
                Text("X").tag(0)
                Text("Y").tag(1)
                Text("Z").tag(2)
            }.pickerStyle(.segmented)
            Slider(
                value: Binding(get: { wrapped(angle) }, set: { rotate(to: $0) }),
                in: -180...180, step: 1
            ).accessibilityLabel("Rotation about " + ["X", "Y", "Z"][axis])
            HStack {
                Button("−90°") { rotate(to: wrapped(angle - 90)) }
                TextField(
                    "Angle", value: Binding(get: { angle }, set: { rotate(to: $0) }),
                    format: .number.precision(.fractionLength(0...8))
                )
                .accessibilityLabel("Angle in degrees")
                Text("°")
                Button("+90°") { rotate(to: wrapped(angle + 90)) }
            }
        }
        .padding(.bottom, 6)
    }

    private func wrapped(_ angle: Double) -> Double {
        let degrees = angle.truncatingRemainder(dividingBy: 360)
        if degrees > 180 { return degrees - 360 }
        if degrees < -180 { return degrees + 360 }
        return degrees
    }
}

struct UnappliedTransformPreference: PreferenceKey {
    static let defaultValue = false
    static func reduce(value: inout Bool, nextValue: () -> Bool) { value = value || nextValue() }
}

final class TransformDraft: ObservableObject {
    @Published var position: [String]
    @Published var size: [String]
    @Published var fixed: Bool

    init(_ entity: SceneEntity) {
        position = Self.fields(entity.position)
        size = Self.fields(entity.boxSize ?? .zero)
        fixed = entity.fixedBase ?? false
    }

    private static func fields(_ vector: SIMD3<Double>) -> [String] {
        [vector.x, vector.y, vector.z].map {
            String($0).replacingOccurrences(of: ".", with: Locale.current.decimalSeparator ?? ".")
        }
    }

    private func vector(_ fields: [String]) -> SIMD3<Double>? {
        let numbers = fields.compactMap {
            Double(
                $0.trimmingCharacters(in: .whitespaces)
                    .replacingOccurrences(of: Locale.current.decimalSeparator ?? ".", with: "."))
        }
        guard numbers.count == 3, numbers.allSatisfy(\.isFinite) else { return nil }
        return SIMD3(numbers[0], numbers[1], numbers[2])
    }

    func differs(from entity: SceneEntity) -> Bool {
        vector(position) != entity.position || (entity.boxSize != nil && vector(size) != entity.boxSize)
            || (entity.fixedBase != nil && fixed != entity.fixedBase)
    }

    @MainActor func apply(to entity: SceneEntity, in editor: SceneEditor) throws {
        guard editor.selectedID == entity.id else { return }
        guard let location = vector(position), let dimensions = vector(size) else {
            throw ViewerError.rendering("Enter a finite number in each field.")
        }
        try editor.configureSelection(
            position: location, rotation: entity.rotationDegrees,
            fixed: entity.fixedBase == nil ? nil : fixed, size: entity.boxSize == nil ? nil : dimensions)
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
            if entity.boxSize != nil { vectorFields("Box size (m)", value: $draft.size) }
            if entity.fixedBase != nil {
                Picker("Base", selection: $draft.fixed) {
                    Text("Fixed").tag(true)
                    Text("Free").tag(false)
                }.pickerStyle(.segmented)
            }
            Button("Apply changes") {
                do {
                    try draft.apply(to: entity, in: editor)
                } catch { editor.error = String(describing: error) }
            }
            .disabled(!draft.differs(from: entity))
            Toggle("Place on floor through objects", isOn: $editor.placeOnFloor)
                .help("Click the floor underneath the pointer, even when the tabletop hides it.")
        }
        .preference(key: UnappliedTransformPreference.self, value: draft.differs(from: entity))
    }

    private func vectorFields(_ title: String, value: Binding<[String]>) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(.caption)
            HStack(spacing: 5) {
                ForEach(0..<3) { i in
                    let axis = ["X", "Y", "Z"][i]
                    Text(axis).font(.caption2)
                    TextField(
                        axis,
                        text: Binding(get: { value.wrappedValue[i] }, set: { value.wrappedValue[i] = $0 })
                    )
                    .accessibilityLabel("\(title) \(axis)")
                }
            }
        }
    }
}

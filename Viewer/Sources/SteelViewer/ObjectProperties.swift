// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Scene
import SteelViewerRender
import SwiftUI

/// A selected scene object is independent of which of its properties the solver can edit.
struct InspectedObject: Hashable {
    let name: String
    let object: ContactObject?
    let world: Int?
    var isGround = false

    var detail: String {
        let kind = if case .body = object { "Rigid body" } else { "Fixed" }
        return world.map { "\(kind) · World \($0 + 1)" } ?? kind
    }
}

extension ConcurrentSessionPlayer {
    func object(at ray: PointerRay, showsGround: Bool) -> InspectedObject? {
        guard let shown = ring.current else { return nil }
        let scene = renderScene.visuals
        let hit = scene.pickShape(
            origin: ray.origin, direction: ray.direction, poses: shown.poses(), offsets: renderScene.worldOffsets)
        // The displayed ground lies at z = 0 independently of the asset's floor height.
        if showsGround, scene.showsGround, ray.direction.z < 0 {
            let distance = -ray.origin.z / ray.direction.z
            if distance >= 0, distance < (hit?.distance ?? .infinity) {
                return InspectedObject(name: "Ground", object: scene.groundObject, world: nil, isGround: true)
            }
        }
        guard let hit else { return nil }
        let shape = scene.shapes[hit.index]
        let name: String
        if let label = shape.objectName {
            name = label
        } else {
            switch shape.contactObject {
            case .body(let body): name = "Body \(body)"
            case .fixedShape(let index): name = "Collider \(index)"
            case .fixedObject(let label): name = label
            case nil: name = "Shape \(hit.index)"
            }
        }
        return InspectedObject(name: name, object: shape.contactObject, world: renderScene.worlds > 1 ? hit.world : nil)
    }
}

struct ObjectProperties: View {
    @ObservedObject var model: SettingsModel

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Object Properties").font(.headline)
            if let selection = model.selectedObject {
                HStack {
                    Text(selection.name).fontWeight(.medium).lineLimit(1).help(selection.name)
                    Spacer()
                    Text(selection.detail).font(.caption).foregroundStyle(.secondary)
                }
                if let object = selection.object, let original = model.player?.objectFriction[object] {
                    FrictionEditor(original: original, override: model.frictionOverrides[object]) {
                        model.setFriction($0, for: selection)
                    }
                    .id(selection)
                } else {
                    Text(model.content.mode != .colored || model.content.worlds != 1
                        ? "Friction editing requires single-world Colored mode."
                        : "This surface has no collision material.")
                        .font(.caption).foregroundStyle(.secondary)
                }
            } else {
                Text("Double-click an object to inspect it.")
                    .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct FrictionEditor: View {
    let original: ClosedRange<Float>
    let override: Float?
    let change: (Float?) -> Void

    @ViewState private var text: String
    @ViewState private var sliderMaximum: Double
    @ViewState private var invalid = false
    @FocusState private var editing: Bool

    init(original: ClosedRange<Float>, override: Float?, change: @escaping (Float?) -> Void) {
        self.original = original
        self.override = override
        self.change = change
        let value = override ?? (original.lowerBound == original.upperBound ? original.lowerBound : nil)
        _text = State(initialValue: value.map(Self.format) ?? "")
        _sliderMaximum = State(initialValue: max(2, Double(override ?? original.upperBound)))
    }

    private static func format(_ value: Float) -> String {
        let raw = String(value)
        let compact = raw.hasSuffix(".0") ? String(raw.dropLast(2)) : raw
        return compact.replacingOccurrences(of: ".", with: Locale.current.decimalSeparator ?? ".")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 8) {
                Text("Friction")
                Spacer()
                TextField("Mixed", text: $text)
                    .accessibilityLabel("Friction coefficient")
                    .multilineTextAlignment(.trailing).monospacedDigit().frame(width: 82)
                    .focused($editing)
                    .onSubmit { commit() }
                    .onChange(of: editing) { _, focused in if !focused { commit() } }
                Button {
                    change(nil)
                    show(override: nil)
                } label: {
                    Image(systemName: "arrow.counterclockwise")
                }
                .buttonStyle(.borderless).disabled(override == nil)
                .accessibilityLabel("Restore asset friction")
                .help("Restore asset friction")
            }
            Slider(value: Binding(
                get: { Double(override ?? original.lowerBound) },
                set: { value in
                    let coefficient = Float((value * 100).rounded() / 100)
                    text = Self.format(coefficient)
                    invalid = false
                    change(coefficient)
                }), in: 0...sliderMaximum)
                .accessibilityLabel("Friction")
            if invalid {
                Text("Enter a finite number of zero or greater.").font(.caption).foregroundStyle(.red)
            }
        }
    }

    private func show(override: Float?) {
        let value = override ?? (original.lowerBound == original.upperBound ? original.lowerBound : nil)
        text = value.map(Self.format) ?? ""
        sliderMaximum = max(2, Double(override ?? original.upperBound))
        invalid = false
    }

    private func commit() {
        let current = override ?? (original.lowerBound == original.upperBound ? original.lowerBound : nil)
        if text == (current.map(Self.format) ?? "") { invalid = false; return }
        let input = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let number = input.replacingOccurrences(of: Locale.current.decimalSeparator ?? ".", with: ".")
        guard let value = Float(number), value.isFinite, value >= 0 else {
            invalid = true
            return
        }
        change(value)
        show(override: value)
    }
}

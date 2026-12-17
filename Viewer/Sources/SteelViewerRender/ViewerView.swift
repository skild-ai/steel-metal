// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import SwiftUI

// Use the property wrapper with Command Line Tools SDKs that omit the SwiftUI State macro plug-in.
package typealias ViewState<Value> = SwiftUI.State<Value>

/// The window's content: the Metal view, the HUD (top left) and the playback controls (bottom).
/// Keys: space plays and pauses, the right arrow steps one frame, R resets, C resets the camera.
/// With `onMenu`, the controls start with a Menu button (the gallery uses it to go back).
public struct ViewerView: View {
    @ObservedObject var model: PlayerModel
    let onMenu: (() -> Void)?
    @ObservedObject private var viewerStage: ViewerStage

    public init(model: PlayerModel, onMenu: (() -> Void)? = nil) {
        self.model = model
        self.viewerStage = model.stage
        self.onMenu = onMenu
    }

    public var body: some View {
        HStack(spacing: 0) {
            stage
            if viewerStage.showsSettings, let panel = model.stage.settingsPanel {
                Divider()
                panel()
            }
        }
    }

    private var stage: some View {
        ZStack {
            ViewerCanvas(stage: model.stage)
            VStack(alignment: .leading) {
                HUDView(status: model.status)
                Spacer()
                HStack {
                    Spacer()
                    ControlBar(model: model, onMenu: onMenu)
                    Spacer()
                    if model.stage.settingsPanel != nil {
                        let armActive = model.status.armControl != nil
                        Button {
                            viewerStage.showsSettings.toggle()
                        } label: {
                            Image(systemName: "slider.horizontal.3")
                        }
                        .keyboardShortcut(armActive ? "," : "s", modifiers: armActive ? .command : [])
                        .help(armActive ? "Settings (⌘,)" : "Settings (S)")
                        .padding(8)
                        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 8))
                    }
                }
            }
            .padding(12)
        }
        .frame(minWidth: 640, minHeight: 420)
    }
}

package struct ViewerCanvas: View {
    package init(stage: ViewerStage, onDelete: (() -> Void)? = nil, onClick: ((PointerRay) -> Void)? = nil) {
        self.stage = stage
        self.onDelete = onDelete
        self.onClick = onClick
    }

    let onDelete: (() -> Void)?
    let onClick: ((PointerRay) -> Void)?
    let stage: ViewerStage

    package var body: some View { MetalView(stage: stage, onDelete: onDelete, onClick: onClick) }
}

private struct MetalView: NSViewRepresentable {
    let stage: ViewerStage
    let onDelete: (() -> Void)?
    let onClick: ((PointerRay) -> Void)?

    func makeNSView(context: Context) -> OrbitMTKView { OrbitMTKView(stage: stage) }
    func updateNSView(_ view: OrbitMTKView, context: Context) {
        view.onDelete = onDelete
        view.onClick = onClick
        view.isPaused = onClick != nil
        view.enableSetNeedsDisplay = onClick != nil
        if onClick != nil { view.needsDisplay = true }
    }
}

private struct HUDView: View {
    let status: PlayerStatus

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            ForEach(HUDText.lines(status), id: \.self) { Text($0) }
            if let arm = status.armControl {
                if arm.active {
                    Text(HUDText.armControlLine(arm)).foregroundStyle(.primary)
                }
                Text(HUDText.armControlHint(arm)).foregroundStyle(.secondary)
            }
            if let error = status.error {
                Text(error).foregroundStyle(.red).frame(maxWidth: 240, alignment: .leading)
            }
        }
        .font(.system(.caption, design: .monospaced))
        .padding(8)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 8))
    }
}

private struct ControlBar: View {
    @ObservedObject var model: PlayerModel
    let onMenu: (() -> Void)?
    private static let speeds: [Double] = [0.1, 0.25, 0.5, 1, 2, 4]

    var body: some View {
        HStack(spacing: 10) {
            if let onMenu {
                Button("Menu", action: onMenu)
                    .help("Back to the scene gallery")
            }
            Button(action: model.togglePlaying) {
                Image(systemName: model.status.isPlaying ? "pause.fill" : "play.fill").frame(width: 18)
            }
            .keyboardShortcut(.space, modifiers: [])
            .help("Play or pause (space)")
            Button(action: model.stepOnce) { Image(systemName: "forward.frame.fill") }
                .keyboardShortcut(.rightArrow, modifiers: [])
                .help("Step one frame (right arrow)")
            let armActive = model.status.armControl != nil
            Button(action: model.reset) { Image(systemName: "arrow.counterclockwise") }
                .keyboardShortcut("r", modifiers: armActive ? .command : [])
                .help(armActive ? "Reset the simulation (⌘R)" : "Reset the simulation (R)")
            Button(action: model.resetCamera) { Image(systemName: "camera.metering.center.weighted") }
                .keyboardShortcut("c", modifiers: [])
                .help("Reset the camera (C)")
            if model.stage.player.supportsSpeed {
                Picker("Speed", selection: Binding(get: { model.status.speed }, set: model.setSpeed)) {
                    ForEach(Self.speeds, id: \.self) { Text(Self.label($0)).tag($0) }
                }
                .pickerStyle(.segmented)
                .frame(width: 300)
                .help("Simulation speed relative to real time")
            }
        }
        .padding(8)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 8))
    }

    static func label(_ speed: Double) -> String {
        speed < 1 ? "\(speed.formatted())x" : "\(Int(speed))x"
    }
}

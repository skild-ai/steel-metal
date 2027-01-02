// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Solver
import SteelViewerRender
import SwiftUI

/// The window's collapsible settings panel: solver settings applied live, content choices that
/// reload (and reset) the scene, render quality, and the notes from loading. It edits values only;
/// `SettingsModel` hands them to the session.
struct SettingsPanel: View {
    @ObservedObject var model: SettingsModel

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ObjectProperties(model: model)
                .padding(14)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    solver
                    Divider()
                    scene
                    Divider()
                    rendering
                    if !model.content.notes.isEmpty {
                        Divider()
                        notes
                    }
                }
                .padding(12)
            }
        }
        .font(.system(.callout))
        .frame(width: 300)
        .background(.regularMaterial)
    }

    // MARK: Solver (applied between frames)

    private var solver: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Solver").font(.headline)
            let choices = SimulationSettings.substepChoices(controlCadence: model.content.controlCadence)
            Stepper(
                value: Binding(
                    get: { model.settings.substeps },
                    set: { value in model.change { $0.substeps = Self.nearest(value, in: choices) } }),
                in: (choices.first ?? 1)...(choices.last ?? 32), step: choices.count > 1 ? choices[1] - choices[0] : 1
            ) {
                Text("Substeps per frame: \(model.settings.substeps)")
            }
            Stepper(
                value: Binding(
                    get: { model.settings.iterations }, set: { value in model.change { $0.iterations = value } }),
                in: SimulationSettings.iterationRange
            ) {
                Text("Iterations: \(model.settings.iterations)")
            }
            Stepper(
                value: Binding(
                    get: { model.settings.velocityIterations },
                    set: { value in model.change { $0.velocityIterations = value } }),
                in: SimulationSettings.velocityIterationRange
            ) {
                Text("Velocity iterations: \(model.settings.velocityIterations)")
            }
            Picker(
                "Backend",
                selection: Binding(
                    get: { model.settings.backend },
                    set: { backend in model.change { $0.backend = backend } })
            ) {
                ForEach(SteelBackend.allCases.filter { model.content.runs(on: $0) }, id: \.self) {
                    Text(Self.backendLabel($0)).tag($0)
                }
            }
            if case .model = model.content.source {
                Picker(
                    "Contact response",
                    selection: Binding(
                        get: { model.settings.articulatedContactResponse },
                        set: { response in model.change { $0.articulatedContactResponse = response } })
                ) {
                    ForEach(SteelArticulatedContactResponse.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
            }
            Picker(
                "Options",
                selection: Binding(
                    get: { model.settings.preset }, set: { preset in model.change { $0.preset = preset } })
            ) {
                Text("as loaded").tag(SimulationSettings.Preset.loaded)
                Text("defaults").tag(SimulationSettings.Preset.defaults)
            }
            HStack {
                Text("Gravity")
                Slider(
                    value: Binding(
                        get: { Double(model.settings.gravityScale) },
                        set: { value in model.change { $0.gravityScale = Float((value * 20).rounded() / 20) } }),
                    in: 0...2)
                Text(String(format: "%.2fx", model.settings.gravityScale)).monospacedDigit().frame(
                    width: 44, alignment: .trailing)
            }
            let maxHertz = max(Double(SimulationSettings.contactHertzRange.upperBound),
                               Double(model.content.options.contactHertz ?? 0))
            HStack {
                Text("Contact Hz")
                Slider(
                    value: Binding(
                        get: { min(max(Double(model.settings.contactHertz), 0), maxHertz) },
                        set: { value in
                            let quantized = value.rounded()
                            model.change { $0.contactHertz = Float(quantized) }
                        }),
                    in: 0...maxHertz)
                Text(model.settings.contactHertz > 0 ? String(format: "%.0f", model.settings.contactHertz) : "rigid")
                    .monospacedDigit().frame(width: 44, alignment: .trailing)
            }
            if model.settings.contactHertz > 0 {
                let maxDamping = max(Double(SimulationSettings.contactDampingRatioRange.upperBound),
                                     Double(model.content.options.contactDampingRatio))
                HStack {
                    Text("Contact damping")
                    Slider(
                        value: Binding(
                            get: { min(max(Double(model.settings.contactDampingRatio), 0), maxDamping) },
                            set: { value in
                                let quantized = (value * 20).rounded() / 20
                                model.change { $0.contactDampingRatio = Float(quantized) }
                            }),
                        in: 0...maxDamping)
                    Text(String(format: "%.2f", model.settings.contactDampingRatio)).monospacedDigit().frame(
                        width: 44, alignment: .trailing)
                }
            }
            if model.settings.mode == .colored || model.settings.articulatedContactResponse == .immediate {
                Toggle(
                    "Nesterov momentum",
                    isOn: Binding(
                        get: { model.settings.nesterovMomentum },
                        set: { value in model.change { $0.nesterovMomentum = value } }))
            }
            if let error = model.settingsError {
                Text("Couldn’t apply settings: \(error)").font(.caption).foregroundStyle(.red)
            }
        }
    }

    // MARK: Scene (reloads and resets)

    private var scene: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Scene").font(.headline)
            if model.content.canReload {
                Picker(
                    "Solve mode",
                    selection: Binding(
                        get: { model.choices.mode },
                        set: { value in
                            var choices = model.choices
                            choices.mode = value
                            model.reload(choices: choices, drawsCollision: model.drawsCollision)
                        })
                ) {
                    Text("Serial").tag(SteelSolveMode.serial)
                    Text("Colored").tag(SteelSolveMode.colored)
                }
                Stepper(
                    value: Binding(
                        get: { model.choices.worlds },
                        set: { worlds in
                            var choices = model.choices
                            choices.worlds = worlds
                            model.reload(choices: choices, drawsCollision: model.drawsCollision)
                        }), in: ContentChoices.worldRange
                ) {
                    Text("Worlds: \(model.choices.worlds)")
                }
            }
            if let error = model.reloadError {
                Text(error).font(.caption).foregroundStyle(.red)
            }
        }
    }

    // MARK: Rendering

    private var rendering: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Rendering").font(.headline)
            Picker("Mode", selection: $model.quality.mode) {
                Text("Fast").tag(RenderQuality.Mode.fast)
                Text("HQ").tag(RenderQuality.Mode.hq)
            }
            .pickerStyle(.segmented)
            .disabled(!model.stage.supportsHQ)
            if !model.stage.supportsHQ {
                Text(
                    model.stage.deviceSupportsHQ
                        ? "HQ ray tracing is only supported for single-world scenes."
                        : "HQ ray tracing is not supported on this GPU."
                )
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            if model.content.collisionVisuals != nil {
                Toggle(
                    "Show collision shapes",
                    isOn: Binding(
                        get: { model.drawsCollision },
                        set: model.showCollisionShapes))
            }
            Picker("Resolution", selection: $model.quality.resolutionScale) {
                Text("50%").tag(0.5)
                Text("75%").tag(0.75)
                Text("100%").tag(1.0)
            }
            .pickerStyle(.segmented)
            Toggle("Ground plane", isOn: $model.quality.groundPlane)
            if model.quality.mode == .hq {
                Divider()
                Picker("Denoiser", selection: $model.quality.hqDenoiser) {
                    Text("Off").tag(RenderQuality.HQDenoiser.off)
                    Text("MetalFX").tag(RenderQuality.HQDenoiser.metalFX)
                    Text("OIDN").tag(RenderQuality.HQDenoiser.oidn)
                }
                .pickerStyle(.segmented)
                if model.quality.hqDenoiser == .oidn && !model.stage.supportsOIDN3 {
                    Text("OIDN 3 is unavailable on this GPU; using MetalFX.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Stepper(
                    value: $model.quality.hqDiffuseBounces,
                    in: RenderQuality.hqDiffuseBounceRange
                ) {
                    Text("Diffuse bounces: \(model.quality.hqDiffuseBounces)")
                }
                Stepper(
                    value: $model.quality.hqTransmissionBounces,
                    in: RenderQuality.hqTransmissionBounceRange,
                    step: 2
                ) {
                    Text("Transmission bounces: \(model.quality.hqTransmissionBounces == 0 ? "off" : "\(model.quality.hqTransmissionBounces)")")
                }
                Stepper(
                    value: $model.quality.hqDiffuseSamples,
                    in: RenderQuality.hqDiffuseSampleRange
                ) {
                    Text("Diffuse samples: \(model.quality.hqDiffuseSamples == 0 ? "auto" : "\(model.quality.hqDiffuseSamples)")")
                }
                Stepper(
                    value: $model.quality.hqShadowSamples,
                    in: RenderQuality.hqSampleRange
                ) {
                    Text("Shadow samples: \(model.quality.hqShadowSamples)")
                }
                Stepper(
                    value: $model.quality.hqReflectionSamples,
                    in: RenderQuality.hqSampleRange
                ) {
                    Text("Reflection samples: \(model.quality.hqReflectionSamples)")
                }
                Picker(
                    "Trace scale",
                    selection: Binding(
                        get: { model.quality.hqDenoiser == .off ? 1.0 : model.quality.hqReconstructionScale },
                        set: { model.quality.hqReconstructionScale = $0 }
                    )
                ) {
                    Text("50%").tag(0.5)
                    Text("67%").tag(0.67)
                    Text("100%").tag(1.0)
                }
                .pickerStyle(.segmented)
                .disabled(model.quality.hqDenoiser == .off)
                if model.quality.hqDenoiser == .off {
                    Text("Native resolution (100%) is required with denoising off.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            } else {
                Toggle("Edge antialiasing", isOn: $model.quality.edgeAntialiasing)
                Toggle("Ambient occlusion", isOn: $model.quality.ambientOcclusion)
                Toggle("Contact shadows", isOn: $model.quality.contactShadows)
            }
        }
    }

    private var notes: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Notes from loading (\(model.content.notes.count))").font(.headline)
            ForEach(Array(model.content.notes.enumerated()), id: \.offset) { _, note in
                Text(note).font(.caption).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    static func backendLabel(_ backend: SteelBackend) -> String {
        switch backend {
        case .cpu: return "CPU"
        case .metal: return "Metal"
        }
    }

    /// The allowed value closest to `value` (a stepper steps by the control period).
    static func nearest(_ value: Int, in choices: [Int]) -> Int {
        choices.min { abs($0 - value) < abs($1 - value) } ?? value
    }
}

extension ViewerStage {
    /// Installs the settings panel for a concurrently played session.
    func installSettingsPanel(player: ConcurrentSessionPlayer) {
        let model = SettingsModel(stage: self, player: player)
        objectClicked = { [weak model] ray, doubleClick in model?.click(at: ray, doubleClick: doubleClick) }
        settingsPanel = { AnyView(SettingsPanel(model: model)) }
    }
}

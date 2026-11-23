import SteelDemos
import SteelMetal
import SteelViewerRender
import SwiftUI

/// The window's collapsible settings panel: solver settings applied live, content choices that
/// reload (and reset) the scene, render quality, and the notes from loading. It edits values only;
/// `SettingsModel` hands them to the session.
struct SettingsPanel: View {
    @ObservedObject var model: SettingsModel

    var body: some View {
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
        .font(.system(.callout))
        .frame(width: 300)
        .background(.regularMaterial)
    }

    // MARK: Solver (applied between frames)

    private var solver: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Solver").font(.headline)
            let choices = SimulationSettings.substepChoices(controlSubsteps: model.content.controlSubsteps)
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
                ForEach(DemoBackend.all.filter { model.content.runs(on: $0) }, id: \.self) {
                    Text(Self.backendLabel($0)).tag($0)
                }
            }
            Picker(
                "Contact response",
                selection: Binding(
                    get: { model.settings.articulatedContactResponse },
                    set: { response in model.change { $0.articulatedContactResponse = response } })
            ) {
                ForEach(SteelArticulatedContactResponse.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            Picker(
                "Options",
                selection: Binding(
                    get: { model.settings.preset }, set: { preset in model.change { $0.preset = preset } })
            ) {
                Text("as loaded").tag(SimulationSettings.Preset.loaded)
                Text("Newton SolverSteel").tag(SimulationSettings.Preset.newtonSteel)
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
            let maxReg = max(Double(SimulationSettings.regularizationRange.upperBound),
                             Double(model.content.options.contactRegularization))
            HStack {
                Text("Regularization")
                Slider(
                    value: Binding(
                        get: {
                            let clamped = min(max(Double(model.settings.contactRegularization), 0), maxReg)
                            return (clamped / maxReg).squareRoot()
                        },
                        set: { t in
                            let raw = t * t * maxReg
                            let quantized = (raw * 1000).rounded() / 1000
                            model.change { $0.contactRegularization = Float(quantized) }
                        }),
                    in: 0...1)
                Text(String(format: "%.3f", model.settings.contactRegularization)).monospacedDigit().frame(
                    width: 44, alignment: .trailing)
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
                if let source = model.choices.contacts {
                    Picker(
                        "Contacts",
                        selection: Binding(
                            get: { source },
                            set: { value in
                                var choices = model.choices
                                choices.contacts = value
                                model.reload(choices: choices, drawsCollision: model.drawsCollision)
                            })
                    ) {
                        ForEach(DemoContactSource.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                    }
                }
            }
            if model.content.collisionVisuals != nil {
                Toggle(
                    "Draw collision shapes instead of visuals",
                    isOn: Binding(
                        get: { model.drawsCollision },
                        set: { model.reload(choices: model.choices, drawsCollision: $0) }))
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
            Picker("Resolution", selection: $model.quality.resolutionScale) {
                Text("50%").tag(0.5)
                Text("75%").tag(0.75)
                Text("100%").tag(1.0)
            }
            .pickerStyle(.segmented)
            Toggle("Edge antialiasing", isOn: $model.quality.edgeAntialiasing)
            Toggle("Ground plane", isOn: $model.quality.groundPlane)
            Toggle("Ambient occlusion", isOn: $model.quality.ambientOcclusion)
            Toggle("Contact shadows", isOn: $model.quality.contactShadows)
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

    static func backendLabel(_ backend: DemoBackend) -> String {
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
        settingsPanel = { AnyView(SettingsPanel(model: model)) }
    }
}

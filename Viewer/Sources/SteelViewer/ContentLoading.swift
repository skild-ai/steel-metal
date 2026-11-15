import Foundation
import SteelControl
import SteelDemos
import SteelAssets
import SteelScene
import SteelViewerRender

extension SimulationContent {
    /// A catalogued demo (`DemoCatalog`), compiled for `configuration`: backend tree budget,
    /// worlds, scale, timing, iterations, and the demo's default controller unless
    /// `usesDefaultController` is off. The controller runs once per frame, as in `steel-demo`.
    public static func demo(named name: String, configuration: DemoRunConfiguration) throws -> SimulationContent {
        guard let entry = DemoCatalog.entry(named: name) else {
            if let missing = DemoCatalog.unavailable.first(where: { $0.name == name }) {
                throw ViewerError.load("\(name) cannot run here: \(missing.reason)")
            }
            throw ViewerError.load("unknown demo \"\(name)\"; run `steel-viewer list`")
        }
        do {
            let setup = try DemoSetup(entry: entry, configuration: configuration)
            let compiled = try setup.compile()
            let controller =
                configuration.usesDefaultController
                ? try entry.makeDefaultController(scene: setup.scene, compiled: compiled) : nil
            var notes = compiled.support.warnings.map(\.message)
            if setup.usesContactProducer {
                notes.insert("contacts from SteelCollision's producer, fresh every substep", at: 0)
            } else if let detail = setup.contactSupport.detail {
                notes.insert("contacts approximated: \(detail)", at: 0)
            }
            var content = SimulationContent(
                name: name, model: compiled.model, initialState: compiled.initialState,
                options: configuration.options(), capacity: setup.initialCapacity(for: compiled),
                frameDt: setup.frameDt, substeps: configuration.substeps, controlSubsteps: configuration.substeps,
                controller: controller, visuals: VisualScene(scene: setup.scene, bodyMap: compiled.bodyMap),
                notes: notes, contacts: try setup.contacts(for: compiled))
            content.contactSource = configuration.contacts
            content.mode = configuration.mode
            content.reload = { choices in
                var changed = configuration
                changed.mode = choices.mode
                changed.worlds = choices.worlds
                if let contacts = choices.contacts { changed.contacts = contacts }
                return try demo(named: name, configuration: changed)
            }
            return content
        } catch {
            throw ViewerError.load("\(name): \(error)")
        }
    }

    /// A scene description, compiled leniently: what the solver cannot represent exactly is
    /// approximated and listed in `notes`, with any `extraNotes` (an importer's report) first.
    /// `worlds > 1` replicates a single-world description. `controller` builds the controller from
    /// the compiled scene (dof names resolve through `CompiledScene.dof(ofJoint:)`); it runs every
    /// `controlSubsteps` substeps (default: once per frame). Visuals named in `textures` carry
    /// those images.
    public static func description(
        _ d: SceneDescription, name: String? = nil, worlds: Int = 1,
        extraNotes: [String] = [], draggable: DragPolicy = .all,
        textures: [String: VisualTexture] = [:],
        controlSubsteps: Int? = nil,
        controller: ((CompiledScene) throws -> Controller?)? = nil
    ) throws -> SimulationContent {
        do {
            let replicated = worlds > 1 ? try d.replicated(worlds: worlds) : d
            let compiled = try SceneCompiler.compile(replicated, options: SceneCompileOptions(lenient: true))
            let control = try controller?(compiled)
            var notes = extraNotes + compiled.issues.map(\.description)
            if compiled.contactSource == .producer {
                notes.insert("contacts from SteelCollision's producer, fresh every substep", at: 0)
            }
            var content = SimulationContent(
                name: name ?? d.name, model: compiled.model, initialState: compiled.initialState,
                options: compiled.options, capacity: compiled.capacity,
                frameDt: Float(compiled.dt) * Float(compiled.substeps), substeps: compiled.substeps,
                controlSubsteps: control == nil ? compiled.substeps : (controlSubsteps ?? compiled.substeps),
                controller: control,
                visuals: VisualScene(description: replicated, compiled: compiled, textures: textures),
                draggable: draggable, notes: notes, contacts: compiled.contacts.map(DemoContacts.init(binding:)))
            content.collisionVisuals = VisualScene(description: replicated, compiled: compiled, collisionOnly: true)
            return content
        } catch let error as ViewerError {
            throw error
        } catch {
            throw ViewerError.load("\(name ?? d.name): \(error)")
        }
    }

    /// An imported asset (`SteelAssets`): its description, with the import report in the notes.
    public static func asset(
        _ asset: ImportedAsset, name: String, worlds: Int = 1,
        controller: ((CompiledScene) throws -> Controller?)? = nil
    ) throws -> SimulationContent {
        let report = asset.report.ignored.map { "ignored: \($0)" } + asset.report.conversions.map { "converted: \($0)" }
        return try description(asset.scene, name: name, worlds: worlds, extraNotes: report, controller: controller)
    }

}

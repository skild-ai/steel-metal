import Foundation
import SteelControl
import SteelDemos
import SteelScene
import SteelSceneIO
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
            let controller = configuration.usesDefaultController
                ? try entry.makeDefaultController(scene: setup.scene, compiled: compiled) : nil
            var notes = compiled.support.warnings.map(\.message)
            if setup.usesContactProducer {
                notes.insert("contacts from SteelCollision's producer, fresh every substep", at: 0)
            } else if let detail = setup.contactSupport.detail {
                notes.insert("contacts approximated: \(detail)", at: 0)
            }
            return SimulationContent(
                name: name, model: compiled.model, initialState: compiled.initialState,
                options: configuration.options(), capacity: setup.initialCapacity(for: compiled),
                frameDt: setup.frameDt, substeps: configuration.substeps, controlSubsteps: configuration.substeps,
                controller: controller, visuals: VisualScene(scene: setup.scene, bodyMap: compiled.bodyMap),
                notes: notes, contacts: try setup.contacts(for: compiled))
        } catch {
            throw ViewerError.load("\(name): \(error)")
        }
    }

    /// A scene folder (`scene.json` + `scene.bin`), compiled leniently: features FPGS cannot
    /// represent exactly are approximated and listed in `notes` (Documentation/SceneToModel.md).
    /// Timing and solver settings are the scene's. Baked targets play back once per substep, as in
    /// sim.js, unless `playsTargets` is off. The folder's own world count is used (`SceneCompiler`
    /// does not replicate a scene).
    public static func sceneFolder(at url: URL, playsTargets: Bool = true) throws -> SimulationContent {
        do {
            let scene = try SteelScene.load(from: url)
            let compiled = try SceneCompiler.compile(scene, options: SceneCompileOptions(lenient: true))
            let controller = scene.targets.isEmpty || !playsTargets
                ? nil : try BakedTargetPlayback(scene: scene, compiled: compiled)
            var notes = compiled.issues.map(\.description)
            if let control = scene.document.control, control != .null {
                notes.append("the scene's demo controller (`control`) is not supported and does not run")
            }
            return SimulationContent(
                name: url.standardizedFileURL.lastPathComponent, model: compiled.model,
                initialState: compiled.initialState, options: compiled.options, capacity: compiled.capacity,
                frameDt: Float(compiled.dt) * Float(compiled.substeps), substeps: compiled.substeps,
                controlSubsteps: controller == nil ? compiled.substeps : 1, controller: controller,
                visuals: try VisualScene(scene: scene, compiled: compiled),
                draggable: dragPolicy(scene.rendering.document.mouseDrag), notes: notes)
        } catch let error as ViewerError {
            throw error
        } catch {
            throw ViewerError.load("\(url.path): \(error)")
        }
    }

    /// `mouse_drag`: absent means free bodies and undriven articulations, as in sim.js.
    static func dragPolicy(_ mouseDrag: SceneMouseDrag?) -> DragPolicy {
        switch mouseDrag ?? .undriven {
        case .none: return .none
        case .undriven: return .undriven
        case .all: return .all
        }
    }
}

import Foundation
import SteelNewtonScene
import SteelScene
import SteelSceneIO
import SteelViewer

/// `steel-viewer scene <folder>`: a Newton scene folder (`scene.json` + `scene.bin`) through the
/// Newton adapter (`SteelNewtonScene`). This target is the viewer's only dependency on the Newton
/// interop; `steel-viewer` registers it at start-up.
public enum NewtonSceneFolderLoader {
    public static func register() {
        ContentLoaders.register("scene", summary: "a Newton scene folder (scene.json + scene.bin)",
                                coloredLoader: { try loadColored($0) }) { request in
            try load(request)
        }
    }

    /// The folder's description (timing and solver settings are the scene's), replicated into
    /// `request.worlds`, with the baked targets played back once per substep as in sim.js unless
    /// `request.runsController` is off.
    public static func load(_ request: ContentLoadRequest) throws -> SimulationContent {
        let name = request.url.standardizedFileURL.lastPathComponent
        do {
            let scene = try SteelScene.load(from: request.url)
            let (description, issues) = try NewtonSceneConversion.description(of: scene, lenient: true)
            var notes = issues.map(\.description)
            if let control = scene.document.control, control != .null {
                notes.append("the scene's demo controller (`control`) is not supported and does not run")
            }
            let plays = request.runsController && !scene.targets.isEmpty
            return try SimulationContent.description(
                description, name: name, worlds: request.worlds, extraNotes: notes,
                draggable: dragPolicy(scene.rendering.document.mouseDrag), controlSubsteps: 1,
                controller: plays ? { try BakedTargetPlayback(scene: scene, compiled: $0) } : nil)
        } catch let error as ViewerError {
            throw error
        } catch {
            throw ViewerError.load("\(request.url.path): \(error)")
        }
    }

    /// The folder for the colored backend: only what the viewer draws is read here (visuals and
    /// collision shapes, attached to the folder's bodies in their own frames); the backend packs
    /// the folder itself, so nothing is compiled for the serial solvers and their limits do not
    /// apply.
    public static func loadColored(_ request: ContentLoadRequest) throws -> ColoredSceneContent {
        let name = request.url.standardizedFileURL.lastPathComponent
        guard request.worlds == 1 else {
            throw ViewerError.invalidArgument("the colored backend runs one world; \(request.worlds) were asked for")
        }
        do {
            let scene = try SteelScene.load(from: request.url)
            let (description, _) = try NewtonSceneConversion.description(of: scene, lenient: true)
            var notes: [String] = []
            if let control = scene.document.control, control != .null, control["type"]?.stringValue != "fader" {
                notes.append("the scene's demo controller (`control`) is not one the colored backend knows and does not run")
            }
            return ColoredSceneContent(name: name, folder: request.url.standardizedFileURL,
                                       visuals: VisualScene(description: description),
                                       collisionVisuals: VisualScene(description: description, collisionOnly: true),
                                       notes: notes, playsBakedTargets: request.runsController)
        } catch let error as ViewerError {
            throw error
        } catch {
            throw ViewerError.load("\(request.url.path): \(error)")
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

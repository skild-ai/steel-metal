import Foundation
import SteelNewtonScene
import SteelScene
import SteelSceneIO
import SteelMetal
import SteelViewer

/// `steel-viewer scene <folder>`: a Newton scene folder (`scene.json` + `scene.bin`) through the
/// Newton adapter (`SteelNewtonScene`). This target is the viewer's only dependency on the Newton
/// interop; `steel-viewer` registers it at start-up.
public enum NewtonSceneFolderLoader {
    public static func register() {
        ContentLoaders.register(
            "scene", summary: "a Newton scene folder (scene.json + scene.bin)",
            coloredLoader: { try loadColored($0) }
        ) { request in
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
            let cycle = scene.document.control?["type"]?.stringValue == "drive_cycle"
            if let control = scene.document.control, control != .null, !cycle {
                notes.append("the scene's demo controller (`control`) is not supported and does not run")
            }
            let plays = request.runsController && (cycle || !scene.targets.isEmpty)
            let images = try textures(of: scene, folder: request.url.standardizedFileURL)
            var content = try SimulationContent.description(
                description, name: name, worlds: request.worlds, extraNotes: notes,
                draggable: dragPolicy(scene.rendering.document.mouseDrag), textures: images, controlSubsteps: 1,
                controller: plays ? { compiled in
                    if cycle {
                        return try DriveCycle.load(scene) { dof in
                            guard compiled.steelDofOfSceneDof.indices.contains(dof),
                                compiled.worldOfSceneDof[dof] == 0 else { return nil }
                            return compiled.steelDofOfSceneDof[dof]
                        }
                    }
                    return try BakedTargetPlayback(scene: scene, compiled: compiled)
                } : nil)
            try requireEvery(images, drawnIn: content.visuals)
            content.visuals.camera = camera(authored: content.visuals.camera)
            content.collisionVisuals?.camera = content.visuals.camera
            return content
        } catch let error as ViewerError {
            throw error
        } catch {
            throw ViewerError.load("\(request.url.path): \(error)")
        }
    }

    /// The folder for the colored step: its input (the folder's own model, so nothing is compiled
    /// for the serial solvers and their limits do not apply) and what the viewer draws, attached
    /// to the folder's bodies in their own frames.
    public static func loadColored(_ request: ContentLoadRequest) throws -> SimulationContent {
        let name = request.url.standardizedFileURL.lastPathComponent
        guard request.worlds == 1 else {
            throw ViewerError.invalidArgument("the colored step runs one world; \(request.worlds) were asked for")
        }
        do {
            let scene = try SteelScene.load(from: request.url)
            let (description, _) = try NewtonSceneConversion.description(of: scene, lenient: true)
            var notes: [String] = []
            if let control = scene.document.control, control != .null, !["fader", "drive_cycle"].contains(control["type"]?.stringValue ?? "") {
                notes.append(
                    "the scene's demo controller (`control`) is not one the colored step knows and does not run")
            }
            let images = try textures(of: scene, folder: request.url.standardizedFileURL)
            var visuals = VisualScene(description: description, textures: images)
            try requireEvery(images, drawnIn: visuals)
            var collisionVisuals = VisualScene(description: description, collisionOnly: true)
            visuals.camera = camera(authored: visuals.camera)
            collisionVisuals.camera = visuals.camera
            var input = try ColoredSceneInput(newtonScene: scene)
            // Without its controller the scene's drives hold the targets it starts with.
            if !request.runsController { input.bakedTargets = nil }
            // Rebuild contacts at every substep during playback of exported scenes.
            var content = SimulationContent(
                name: name, scene: input, visuals: visuals, collisionVisuals: collisionVisuals, notes: notes,
                detectsContactsEverySubstep: true)
            if request.runsController {
                content.controller = try DriveCycle.load(scene) { $0 }
            }
            return content
        } catch let error as ViewerError {
            throw error
        } catch {
            throw ViewerError.load("\(request.url.path): \(error)")
        }
    }

    /// The WebGPU viewer's view of a scene folder: the scene's camera, or else its `DEFAULT_CAMERA`
    /// (eye (1.25, -1.6, 1.25) looking at (0.1, 0.05, 0.15)), through its 40 degree lens.
    static func camera(authored: VisualCamera?) -> VisualCamera {
        var camera = authored ?? VisualCamera(eye: SIMD3(1.25, -1.6, 1.25), target: SIMD3(0.1, 0.05, 0.15))
        camera.fieldOfView = 40
        return camera
    }

    /// The images on the folder's visual meshes (`visuals[i].mesh.texture`, a path relative to the
    /// folder, with one UV pair per vertex), keyed by the name the Newton adapter gives visual
    /// `i` of the description, `visual<i>`.
    static func textures(of scene: SteelScene, folder: URL) throws -> [String: VisualTexture] {
        var textures: [String: VisualTexture] = [:]
        for index in scene.rendering.document.visuals.indices {
            guard let mesh = try scene.rendering.mesh(ofVisual: index), let path = mesh.texture else { continue }
            let vertices = mesh.positions.count / 3
            guard let uvs = mesh.uvs, uvs.count == 2 * vertices else {
                throw ViewerError.load(
                    "visuals[\(index)]: the texture \(path) needs one UV pair for each of the mesh's \(vertices) vertices"
                )
            }
            textures["visual\(index)"] = VisualTexture(
                image: folder.appendingPathComponent(path).standardizedFileURL,
                coordinates: (0..<vertices).map { SIMD2(uvs[2 * $0], uvs[2 * $0 + 1]) })
        }
        return textures
    }

    /// Fails when a textured visual did not reach the drawn shapes (the adapter named it otherwise).
    static func requireEvery(_ textures: [String: VisualTexture], drawnIn visuals: VisualScene) throws {
        let drawn = visuals.shapes.filter { $0.texture != nil }.count
        guard drawn == textures.count else {
            throw ViewerError.load("\(textures.count) visuals carry textures, but \(drawn) of the drawn shapes do")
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

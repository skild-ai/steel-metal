// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Assets
import Scene
import Solver

/// `steel-viewer scene <folder>`: a Newton scene folder (`scene.json` + `scene.bin`) through the
/// Newton adapter (`SteelNewtonScene`).
enum NewtonSceneFolderLoader {
    /// Decode the folder and its geometry before choosing the solver's state and body layout.
    static func load(_ request: ContentLoadRequest, mode: SteelSolveMode = .serial) throws -> SimulationContent {
        do {
            let scene = try SteelScene.load(from: request.url)
            var (description, issues) = try NewtonSceneConversion.description(of: scene, lenient: true)
            let hasCables = scene.joints.type.contains(SceneJointType.cable.rawValue)
            if mode == .serial && hasCables && description.solver.articulatedContactResponse != .propagation
                && scene.solver.string("articulated_contact_response") == nil
            {
                // Route exported cable scenes through serial propagation so SteelMetalRodTree engages.
                description.solver.articulatedContactResponse = .propagation
                if let interval = scene.solver.integer("propagation_interval"),
                   interval >= 1, interval <= Int(UInt32.max)
                {
                    description.solver.options.propagationInterval = interval
                }
                issues.removeAll { $0.location == "solver.propagation_interval" }
            }
            let images = try textures(of: scene, folder: scene.folder)
            var content: SimulationContent
            if mode == .colored
                && scene.coloredResponse(preferPropagation: request.preferColoredPropagation) == .propagation
            {
                guard request.worlds == 1 else {
                    throw ViewerError.invalidArgument("colored propagation requires one world")
                }
                content = try colored(scene, description, request, images)
            } else {
                content = try compiled(scene, description, request, images, notes: issues.map(\.description))
                content.mode = mode
                if mode == .colored { content.articulatedContactResponse = .immediate }
            }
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

    private static func compiled(
        _ scene: SteelScene, _ description: SceneDescription, _ request: ContentLoadRequest,
        _ images: [String: VisualTexture], notes: [String]
    ) throws -> SimulationContent {
        var notes = notes
        let controlType = scene.document.control?["type"]?.stringValue
        let knownControl = controlType == "drive_cycle" || controlType == "crank" || controlType == "plectoneme" || controlType == "jump_rope_policy" || controlType == "fader"
        if let control = scene.document.control, control != .null, !knownControl {
            notes.append("the scene's demo controller (`control`) is not supported and does not run")
        }
        let plays = request.runsController && (knownControl || !scene.targets.isEmpty)
        return try SimulationContent.description(
            description, name: scene.folder.lastPathComponent, worlds: request.worlds, extraNotes: notes,
            draggable: dragPolicy(scene.rendering.document.mouseDrag), textures: images,
            controlCadence: controlType == "jump_rope_policy" ? .oncePerFrame : .everySubsteps(1),
            controller: plays ? { compiled in
                if controlType == "drive_cycle" {
                    return try DriveCycle.load(scene) { dof in
                        guard compiled.steelDofOfSceneDof.indices.contains(dof),
                            compiled.worldOfSceneDof[dof] == 0 else { return nil }
                        return compiled.steelDofOfSceneDof[dof]
                    }
                }
                if controlType == "crank" {
                    return try CrankController.load(scene, compiled: compiled)
                }
                if controlType == "plectoneme" {
                    return try PlectonemeController.load(scene, compiled: compiled)
                }
                if controlType == "jump_rope_policy" {
                    return try JumpRopePolicyController.load(scene, compiled: compiled)
                }
                if controlType == "fader" {
                    return try FaderController.load(scene, compiled: compiled)
                }
                return try BakedTargetPlayback(scene: scene, compiled: compiled)
            } : nil)
    }

    private static func colored(
        _ scene: SteelScene, _ description: SceneDescription, _ request: ContentLoadRequest,
        _ images: [String: VisualTexture]
    ) throws -> SimulationContent {
        var notes: [String] = []
        if let control = scene.document.control, control != .null, !["fader", "drive_cycle"].contains(control["type"]?.stringValue ?? "") {
            notes.append(
                "the scene's demo controller (`control`) is not one the colored step knows and does not run")
        }
        let visuals = VisualScene(description: description, textures: images)
        let collisionVisuals = VisualScene(description: description, collisionOnly: true)
        var input = try ColoredSceneInput(newtonScene: scene)
        notes += input.issues.map(\.description)
        // Without its controller the scene's drives hold the targets it starts with.
        if !request.runsController {
            input.bakedTargets = nil
            input.control = nil
        }
        // Rebuild contacts at every substep during playback of exported scenes.
        var content = SimulationContent(
            name: scene.folder.lastPathComponent, scene: input, visuals: visuals, collisionVisuals: collisionVisuals, notes: notes,
            detectsContactsEverySubstep: true)
        if request.runsController {
            content.controller = try DriveCycle.load(scene) { $0 }
        }
        return content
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

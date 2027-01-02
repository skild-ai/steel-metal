// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Solver
import Assets
import Scene
import SteelViewerRender

extension SimulationContent {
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
        controlCadence: ControlCadence? = nil,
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
            let cadence: ControlCadence =
                control == nil
                ? .oncePerFrame
                : (controlCadence ?? controlSubsteps.map { .everySubsteps($0) } ?? .oncePerFrame)
            var content = SimulationContent(
                name: name ?? d.name, model: compiled.model, initialState: compiled.initialState,
                options: compiled.options, capacity: compiled.capacity,
                frameDt: Float(compiled.dt) * Float(compiled.substeps), substeps: compiled.substeps,
                controlSubsteps: cadence.interval(forSubsteps: compiled.substeps),
                controlCadence: cadence,
                controller: control,
                visuals: VisualScene(description: replicated, compiled: compiled, textures: textures),
                draggable: draggable, notes: notes, contacts: compiled.contacts, mode: compiled.solveMode)
            content.articulatedContactResponse = compiled.articulatedContactResponse
            content.solverBodyOfDescriptionBody = compiled.steelBodyOfSceneBody
            content.solverJointNames = compiled.sceneJointOfSteelJoint.map { idx in
                (idx >= 0 && idx < compiled.jointNames.count) ? compiled.jointNames[idx] : ""
            }
            var bodyNames = [String](repeating: "", count: compiled.model.bodyCount)
            for (sceneIdx, steelIdx) in compiled.steelBodyOfSceneBody.enumerated()
                where steelIdx >= 0 && steelIdx < bodyNames.count && sceneIdx < compiled.bodyNames.count
            {
                bodyNames[steelIdx] = compiled.bodyNames[sceneIdx]
            }
            content.solverBodyNames = bodyNames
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

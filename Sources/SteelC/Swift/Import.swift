// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// steel_model_load: a robot file through SteelAssets' importers into a SceneDescription, compiled by
// SceneCompiler when a sim is created (the one compile path every way in shares).
import CSteel
import Foundation
import Metal
import Assets
import Collision
import Scene
import Solver

/// A model read from a file: the description, the import report, and the one-world compilation
/// that fixes the link order and layout the C API reports.
final class SteelImportedModel {
    /// The description; links and shapes added through the C API are appended to it.
    private(set) var description: SceneDescription
    var prefersColored: Bool { description.solver.solveMode == .colored }
    let lenient: Bool
    private(set) var layout: CompiledScene
    /// Import report and compile approximations, one entry per line:
    /// `kind \t element \t attribute \t reason` (kind: ignored, converted, approximated).
    let report: UnsafeMutablePointer<CChar>
    /// Steel body (= model-wide link) of every collision shape, for the shape counts.
    private(set) var shapeLinks: [Int] = []
    /// Description body of each link added through the C API in the current articulation.
    var addedArticulation: [Int] = []

    init(description: SceneDescription, report entries: [(String, String, String, String)], lenient: Bool) throws {
        self.description = description
        self.lenient = lenient
        let layoutDescription = description.worldCount > 1 ? try description.localWorld(0) : description
        layout = try SteelImportedModel.compile(layoutDescription, worlds: 1, contacts: .automatic, lenient: lenient)
        let compileIssues: [SceneCompileIssue]
        if description.worldCount > 1 {
            do {
                let batched = try SceneCompiler.compileBatched(
                    description, options: SceneCompileOptions(lenient: lenient, contacts: .automatic))
                compileIssues = batched.issues
            } catch let error as SceneCompileError {
                throw SteelCError(
                    Int32(STEEL_ERROR_UNSUPPORTED_FEATURE),
                    "unsupported feature \(error.feature.rawValue) at \(error.issue.location): \(error.issue.detail)",
                    element: error.issue.location)
            } catch let error as SceneDescriptionError {
                throw SteelCError(Int32(STEEL_ERROR_INVALID_ARGUMENT), error.description, element: error.path)
            }
        } else {
            compileIssues = layout.issues
        }
        let lines = entries + compileIssues.map { ("approximated", $0.location, $0.feature.rawValue, $0.detail) }
        report = strdup(
            lines.map { [$0.0, $0.1, $0.2, $0.3].map(Self.clean).joined(separator: "\t") }.joined(separator: "\n"))
        updateShapeLinks()
    }

    /// Applies `change` to the description and recompiles the layout; on failure nothing changes.
    func edit(_ change: (inout SceneDescription) throws -> Void) throws {
        var d = description
        try change(&d)
        let layoutDescription = d.worldCount > 1 ? try d.localWorld(0) : d
        let compiled = try Self.compile(layoutDescription, worlds: 1, contacts: .automatic, lenient: lenient)
        description = d
        layout = compiled
        updateShapeLinks()
    }

    private func updateShapeLinks() {
        if layout.contacts != nil {
            shapeLinks = layout.model.contactBodyOfShape.filter { $0 >= 0 }.map(Int.init)
        } else {
            shapeLinks = layout.model.bodyShape.enumerated().compactMap { $0.element == .none ? nil : $0.offset }
        }
    }

    deinit { free(report) }

    private static func clean(_ text: String) -> String {
        text.replacingOccurrences(of: "\t", with: " ").replacingOccurrences(of: "\n", with: " ")
    }

    /// Compiles the description for `worlds` worlds; compile rejections become typed C errors.
    static func compile(
        _ description: SceneDescription, worlds: Int, contacts: SceneContactSource,
        lenient: Bool, options: SteelOptions? = nil, response: SteelArticulatedContactResponse? = nil, mode: SteelSolveMode? = nil
    ) throws -> CompiledScene {
        var d = try worlds > 1 ? description.replicated(worlds: worlds) : description
        if let options { d.solver.options = options }
        if let response { d.solver.articulatedContactResponse = response }
        if let mode { d.solver.solveMode = mode }
        do {
            return try SceneCompiler.compile(d, options: SceneCompileOptions(lenient: lenient, contacts: contacts))
        } catch let error as SceneCompileError {
            throw SteelCError(
                Int32(STEEL_ERROR_UNSUPPORTED_FEATURE),
                "unsupported feature \(error.feature.rawValue) at \(error.issue.location): \(error.issue.detail)",
                element: error.issue.location)
        }
    }

    /// Reads `path` with the importer for its extension: `.urdf`, `.xml`/`.mjcf` (MJCF), `.usda`.
    static func load(path: String, fixedBase: Bool, scale: Float, lenient: Bool, sourceWorld: Int? = nil) throws -> SteelImportedModel {
        let url = URL(fileURLWithPath: path)
        guard scale.isFinite, scale > 0 else {
            throw SteelCError.invalid("scale must be finite and positive (got \(scale))")
        }
        var notes: [(String, String, String, String)] = []
        if url.lastPathComponent == "scene.json" || FileManager.default.fileExists(atPath: url.appendingPathComponent("scene.json").path) {
            guard !fixedBase else { throw SteelCError.invalid("scene folders specify their own root joints") }
            do {
                let scene = try SteelScene.load(from: url)
                let converted = try NewtonSceneConversion.description(of: scene, lenient: lenient, acceptsColoredSolveMode: true)
                let local = try sourceWorld.map { try converted.description.localWorld($0) } ?? converted.description
                return try SteelImportedModel(
                    description: local.scaled(by: Double(scale)),
                    report: converted.issues.map { ("approximated", $0.location, $0.feature.rawValue, $0.detail) },
                    lenient: lenient)
            } catch let error as SceneCompileError {
                throw SteelCError(Int32(STEEL_ERROR_UNSUPPORTED_FEATURE), error.issue.detail, element: error.issue.location)
            } catch let error as SceneDescriptionError {
                throw SteelCError.invalid(error.description)
            } catch let error as SteelSceneError {
                throw SteelCError(Int32(STEEL_ERROR_ASSET), String(describing: error), element: path)
            }
        }
        if let sourceWorld, sourceWorld != 0 { throw SteelCError.invalid("robot asset has only world zero") }
        let asset: ImportedAsset
        do {
            switch url.pathExtension.lowercased() {
            case "urdf":
                var options = URDFImporter.Options()
                options.base = fixedBase ? .fixed : .floating
                asset = try URDFImporter(options: options).load(url)
            case "xml", "mjcf":
                var options = MJCFImporter.Options()
                options.base = fixedBase ? .fixed : .asAuthored
                asset = try MJCFImporter(options: options).load(url)
            case "usda":
                asset = try USDAImporter().load(url)
                if fixedBase {
                    notes.append(
                        ("ignored", "stage", "fixed_base", "USD joints say how bodies attach; fixed_base has no effect")
                    )
                }
            default:
                throw SteelCError(
                    Int32(STEEL_ERROR_NOT_AVAILABLE),
                    "cannot load \(path): no importer for \".\(url.pathExtension)\" (URDF .urdf, MJCF .xml/.mjcf, USD .usda)"
                )
            }
        } catch let error as AssetImportError {
            throw SteelCError(Int32(STEEL_ERROR_ASSET), error.description, element: Self.element(of: error))
        }
        notes += asset.report.ignored.map { ("ignored", $0.element, $0.attribute ?? "", $0.reason) }
        notes += asset.report.conversions.map { ("converted", $0.element, $0.attribute ?? "", $0.reason) }
        return try SteelImportedModel(
            description: asset.scene.scaled(by: Double(scale)), report: notes, lenient: lenient)
    }

    static func element(of error: AssetImportError) -> String {
        switch error {
        case let .unreadableFile(path, _): return path
        case let .malformed(file, line, _, _): return "\(file):\(line)"
        case let .missingAttribute(_, element, _), let .invalidValue(_, element, _, _, _),
            let .unknownJointType(_, element, _), let .missingMesh(_, element, _),
            let .unsupportedMesh(_, element, _, _), let .structure(_, element, _):
            return element
        }
    }

    /// Link records in Steel body order of the one-world compilation: names, joint types,
    /// parents, drives and limits of the joint's first dof, as `steel_link_info` reports them.
    func linkRecords(names: SteelNameTable) -> [SteelLinkRecord] {
        let m = layout.model
        return (0..<m.jointCount).map { j in
            var desc = steel_link_desc()
            steel_link_desc_init(&desc)
            desc.joint_type = m.jointType[j]
            let ds = Int(m.jointQdStart[j]), nd = Int(m.jointQdStart[j + 1]) - ds
            if desc.joint_type == STEEL_JOINT_D6 {
                desc.d6_linear = UInt32(m.jointD6LinearDofCount[j])
                desc.d6_angular = UInt32(nd) - desc.d6_linear
            }
            if nd > 0 {
                desc.target_ke = m.targetKe[ds]
                desc.target_kd = m.targetKd[ds]
                desc.limit_lower = m.limitLower[ds]
                desc.limit_upper = m.limitUpper[ds]
                desc.effort_limit = m.effortLimit[ds]
            }
            let body = Int(m.jointChild[j])
            let sceneBody = layout.sceneBodyOfSteelBody[body]
            let sceneJoint = layout.sceneJointOfSteelJoint[j]
            return SteelLinkRecord(
                desc: desc, name: names.intern(layout.bodyNames[sceneBody]),
                jointName: names.intern(layout.jointNames[sceneJoint]),
                articulation: Int(m.jointArticulation[j]), parent: Int(m.jointParent[j]))
        }
    }
}

extension SteelCollisionPipeline {
    /// The pipeline of a compiled description: its binding's Metal producer, with per-world link
    /// frictions (domain randomization) written into the colliders of the dynamic bodies.
    init(
        binding: RigidContactBinding, model: SteelModel, linkFriction: [Float]?, device: MTLDevice,
        contactPairBudget: Int? = nil
    ) throws {
        let scene = SteelCollisionSceneData.sceneWithLinkFriction(from: binding, linkFriction: linkFriction)
        let producer = try mapCollisionProducerError {
            let p = try RigidContactGPUProducer(
                scene: scene, device: device, maxPairsPerBody: 32,
                contactPairBudget: contactPairBudget, filter: binding.filter)
            if let identities = binding.identities {
                try p.configureRigidContactExport(shapes: identities, worldOrigins: binding.worldOrigins)
            }
            return p
        }
        self.init(
            producer: producer, bodyTargets: binding.bodyTargets, contactBodyOfShape: model.contactBodyOfShape,
            patchLeaves: model.contactPatchLeaves, origins: binding.worldOrigins, sources: model.contactShapeSources)
    }
}

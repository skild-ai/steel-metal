// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

/// A scene folder (`scene.json` + `scene.bin`) as Newton exports it for steel-webgpu, decoded and
/// validated. See Documentation/SceneFormat.md.
///
/// The simulation content is `document` plus the binary arrays it references (`hulls`, `targets`).
/// Rendering-only content (visual meshes, colors, camera) is kept apart in `rendering`.
public struct SteelScene: Sendable {
    /// The scene folder.
    public let folder: URL
    /// The decoded simulation keys of `scene.json`.
    public let document: SceneDocument
    /// `scene.bin`.
    public let binary: SceneBinary
    /// Every distinct collision hull, in order of first use by `document.shapes`. Shapes that share a
    /// hull in the file (the same hull reference) share an entry here.
    public let hulls: [SceneConvexHull]
    /// For each shape, its index into `hulls`; nil for planes or mesh-only shapes.
    public let shapeHull: [Int?]
    /// Every distinct collision triangle mesh, in order of first use by `document.shapes`.
    public let meshes: [SceneTriangleMesh]
    /// For each shape, its index into `meshes`; nil when the shape has no triangle collision mesh.
    public let shapeMesh: [Int?]
    /// The baked drive targets.
    public let targets: SceneTargets
    /// Rendering-only content.
    public let rendering: SceneRendering

    public var bodies: SceneBodies { document.bodies }
    public var joints: SceneJoints { document.joints }
    public var shapes: [SceneShape] { document.shapes }
    public var solver: SceneSolverOptions { document.solver ?? SceneSolverOptions(raw: [:]) }
    /// The substep length sim.js uses: `1 / fps / substeps` seconds.
    public var substepDuration: Double { 1 / document.fps / Double(document.substeps) }

    /// The collision hull of shape `index`, or nil for a plane.
    /// Old scene folders stored a sampled outline. Their circular end radius and axial
    /// length survive in the vertices. Current exports store all three dimensions explicitly.
    public func curvedScale(ofShape i: Int) -> SIMD3<Double>? {
        let shape = shapes[i]
        guard shape.geoType == .cylinder || shape.geoType == .cone || shape.geoType == .ellipsoid else { return nil }
        if let scale = shape.scale { return scale.simd }
        guard let hull = hull(ofShape: i), !hull.vertices.isEmpty else { return nil }
        var half = SIMD3<Float>.zero, radius: Float = 0
        for v in hull.vertices {
            half = simd_max(half, abs(v))
            radius = max(radius, simd_length(SIMD2(v.x, v.y)))
        }
        return shape.geoType == .ellipsoid ? SIMD3<Double>(half) : SIMD3(Double(radius), Double(half.z), 0)
    }

    public func hull(ofShape index: Int) -> SceneConvexHull? { shapeHull[index].map { hulls[$0] } }
    public func mesh(ofShape index: Int) -> SceneTriangleMesh? { shapeMesh[index].map { meshes[$0] } }

    /// Loads a scene folder. `url` may also point at the folder's `scene.json`.
    public static func load(from url: URL) throws -> SteelScene {
        let folder = url.lastPathComponent == "scene.json" ? url.deletingLastPathComponent() : url
        let json = try read(folder.appendingPathComponent("scene.json"), name: "scene.json")
        let bin = try read(folder.appendingPathComponent("scene.bin"), name: "scene.bin")
        return try load(json: json, bin: bin, folder: folder)
    }

    /// Decodes and validates a scene from its two files' contents. `folder` resolves shared visual
    /// and collision mesh paths.
    public static func load(json: Data, bin: Data, folder: URL) throws -> SteelScene {
        let decoder = JSONDecoder()
        let document: SceneDocument
        let render: SceneRenderDocument
        do {
            document = try decoder.decode(SceneDocument.self, from: json)
            render = try decoder.decode(SceneRenderDocument.self, from: json)
        } catch let error as DecodingError {
            throw SteelSceneError.from(error, file: "scene.json")
        }
        let binary = SceneBinary(name: "scene.bin", data: bin)
        try SceneValidator(document: document, binary: binary).validate()

        var hulls: [SceneConvexHull] = []
        var hullOfRef: [SceneHullRef: Int] = [:]
        var shapeHull: [Int?] = []
        for (i, shape) in document.shapes.enumerated() {
            guard let ref = shape.hull else {
                shapeHull.append(nil)
                continue
            }
            if let known = hullOfRef[ref] {
                shapeHull.append(known)
                continue
            }
            hulls.append(try SceneConvexHull(ref, in: binary, field: "shapes[\(i)].hull"))
            hullOfRef[ref] = hulls.count - 1
            shapeHull.append(hulls.count - 1)
        }
        var meshes: [SceneTriangleMesh] = []
        var meshOfKey: [SceneMeshRef.CollisionKey: Int] = [:]
        var shapeMesh: [Int?] = []
        for (i, shape) in document.shapes.enumerated() {
            guard let ref = shape.mesh else {
                shapeMesh.append(nil)
                continue
            }
            let key = ref.collisionKey
            if let known = meshOfKey[key] {
                shapeMesh.append(known)
                continue
            }
            meshes.append(try SceneTriangleMesh(ref, in: binary, folder: folder, field: "shapes[\(i)].mesh"))
            meshOfKey[key] = meshes.count - 1
            shapeMesh.append(meshes.count - 1)
        }
        let targets = SceneTargets(
            frames: document.targetFrames, driven: document.driven,
            held: document.targetsHeld ?? false, integralCount: document.integralCount,
            values: try binary.floats(document.targets, field: "targets"))
        try SceneValidator.validate(render: render, bodyCount: document.bodies.count, binary: binary)
        return SteelScene(
            folder: folder, document: document, binary: binary, hulls: hulls, shapeHull: shapeHull,
            meshes: meshes, shapeMesh: shapeMesh,
            targets: targets, rendering: SceneRendering(document: render, folder: folder, binary: binary))
    }

    private static func read(_ url: URL, name: String) throws -> Data {
        do {
            return try Data(contentsOf: url)
        } catch {
            throw SteelSceneError(
                .unreadableFile, file: name, field: "", "cannot read \(url.path) (\(error.localizedDescription))")
        }
    }
}

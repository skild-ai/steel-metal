// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

// Rendering-only content of a scene folder. steel-metal simulates and does not draw; this part of
// the API exists so tools can read everything the format carries. Nothing in `SteelScene`'s
// simulation accessors depends on it.

/// The rendering-only keys of `scene.json`.
public struct SceneRenderDocument: Decodable, Sendable {
    /// Visual-only geometry attached to bodies (meshes and flat-shaded primitive hulls).
    public var visuals: [SceneVisual]
    /// Color and visibility of each collision shape, parallel to `SceneDocument.shapes`.
    public var shapeStyles: [SceneShapeStyle]
    /// What the viewer's mouse spring may pull. Absent: free bodies and undriven articulations.
    public var mouseDrag: SceneMouseDrag?
    /// The viewer's initial camera (`info.camera`).
    public var camera: SceneCamera?

    enum CodingKeys: String, CodingKey {
        case visuals
        case shapes
        case mouseDrag = "mouse_drag"
        case info
    }

    private struct Info: Decodable { var camera: SceneCamera? }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        visuals = try c.decode([SceneVisual].self, forKey: .visuals)
        shapeStyles = try c.decode([SceneShapeStyle].self, forKey: .shapes)
        mouseDrag = try c.decodeIfPresent(SceneMouseDrag.self, forKey: .mouseDrag)
        camera = try c.decodeIfPresent(Info.self, forKey: .info)?.camera
    }
}

public struct SceneShapeStyle: Decodable, Sendable {
    public var object: String?
    /// RGB in [0, 1].
    public var color: SceneVec3?
    /// Newton's VISIBLE flag on a collision shape. Absent: visible.
    public var visible: Bool?
}

public struct SceneCamera: Codable, Equatable, Sendable {
    public var eye: SceneVec3
    public var target: SceneVec3
}

/// `mouse_drag`: false (nothing), true (free bodies and undriven articulations), or "all" (also the
/// links of driven articulations).
public enum SceneMouseDrag: Codable, Equatable, Sendable {
    case none, undriven, all

    public init(from decoder: Decoder) throws {
        let c = try decoder.singleValueContainer()
        if let flag = try? c.decode(Bool.self) {
            self = flag ? .undriven : .none
        } else if (try? c.decode(String.self)) == "all" {
            self = .all
        } else {
            throw DecodingError.dataCorruptedError(in: c, debugDescription: "expected true, false or \"all\"")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        switch self {
        case .none: try c.encode(false)
        case .undriven: try c.encode(true)
        case .all: try c.encode("all")
        }
    }
}

/// One visual: a mesh or a flat-shaded hull, in the frame `xf` of body `body` (-1: world).
public struct SceneVisual: Codable, Sendable {
    public var label: String?
    public var object: String?
    public var body: Int
    public var xf: SceneTransform
    public var color: SceneVec3
    public var mesh: SceneMeshRef?
    /// A visual-only primitive drawn as a hull (no `face_planes`).
    public var hull: SceneHullRef?
}

/// Where a mesh's vertex and triangle data lives (`visuals[].mesh` or `shapes[].mesh`).
public enum SceneMeshRef: Codable, Sendable, Equatable, Hashable {
    /// Positions (float32 xyz), triangle indices (uint32) and optional UVs (float32 uv) in `scene.bin`.
    case inline(positions: BinRange, indices: BinRange, uvs: BinRange?, texture: String?, crease: Bool)
    /// A shared, content-addressed file (path relative to the scene folder): `nv` float32 xyz
    /// positions, then `ni` indices (u16 or u32) starting at byte `12 * nv`, then, when `uv`, `nv`
    /// float32 uv pairs starting at the next 4-byte boundary.
    case file(
        path: String, vertexCount: Int, indexCount: Int, index16: Bool, hasUVs: Bool, texture: String?, crease: Bool)

    enum CodingKeys: String, CodingKey { case v, i, uv, texture, crease, file, nv, ni, index }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let texture = try c.decodeIfPresent(String.self, forKey: .texture)
        let crease = try c.decodeIfPresent(Bool.self, forKey: .crease) ?? false
        if let path = try c.decodeIfPresent(String.self, forKey: .file) {
            let index = try c.decode(String.self, forKey: .index)
            guard index == "u16" || index == "u32" else {
                throw DecodingError.dataCorruptedError(
                    forKey: .index, in: c, debugDescription: "expected \"u16\" or \"u32\", found \"\(index)\"")
            }
            self = .file(
                path: path, vertexCount: try c.decode(Int.self, forKey: .nv),
                indexCount: try c.decode(Int.self, forKey: .ni), index16: index == "u16",
                hasUVs: try c.decodeIfPresent(Bool.self, forKey: .uv) ?? false, texture: texture, crease: crease)
        } else {
            self = .inline(
                positions: try c.decode(BinRange.self, forKey: .v), indices: try c.decode(BinRange.self, forKey: .i),
                uvs: try c.decodeIfPresent(BinRange.self, forKey: .uv), texture: texture, crease: crease)
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        switch self {
        case let .inline(positions, indices, uvs, texture, crease):
            try c.encode(positions, forKey: .v)
            try c.encode(indices, forKey: .i)
            try c.encodeIfPresent(uvs, forKey: .uv)
            try c.encodeIfPresent(texture, forKey: .texture)
            if crease { try c.encode(true, forKey: .crease) }
        case let .file(path, vertexCount, indexCount, index16, hasUVs, texture, crease):
            try c.encode(path, forKey: .file)
            try c.encode(vertexCount, forKey: .nv)
            try c.encode(indexCount, forKey: .ni)
            try c.encode(index16 ? "u16" : "u32", forKey: .index)
            try c.encode(hasUVs, forKey: .uv)
            try c.encodeIfPresent(texture, forKey: .texture)
            if crease { try c.encode(true, forKey: .crease) }
        }
    }

    /// Geometry-only identity for collision mesh deduplication (ignores visual-only texture/UV/crease metadata).
    enum CollisionKey: Hashable {
        case inline(positions: BinRange, indices: BinRange)
        case file(path: String, vertexCount: Int, indexCount: Int, index16: Bool)
    }

    var collisionKey: CollisionKey {
        switch self {
        case let .inline(positions, indices, _, _, _):
            return .inline(positions: positions, indices: indices)
        case let .file(path, vertexCount, indexCount, index16, _, _, _):
            return .file(path: path, vertexCount: vertexCount, indexCount: indexCount, index16: index16)
        }
    }

    /// Computes byte offsets for a shared binary mesh file with overflow checks.
    static func sharedFileLayout(
        vertexCount nv: Int, indexCount ni: Int, index16: Bool, hasUVs: Bool
    ) -> (indexOffset: Int, uvOffset: Int, needed: Int)? {
        guard nv >= 0, ni >= 0 else { return nil }
        let (indexOffset, o1) = nv.multipliedReportingOverflow(by: 12)
        let (indexBytes, o2) = ni.multipliedReportingOverflow(by: index16 ? 2 : 4)
        let (paddedIndexBytes, o3) = indexBytes.addingReportingOverflow(3)
        guard !o1, !o2, !o3 else { return nil }
        let alignedIndexBytes = (paddedIndexBytes / 4) * 4
        let (uvOffset, o4) = indexOffset.addingReportingOverflow(alignedIndexBytes)
        let (uvBytes, o5) = nv.multipliedReportingOverflow(by: 8)
        let (needed, o6) = hasUVs
            ? uvOffset.addingReportingOverflow(uvBytes)
            : indexOffset.addingReportingOverflow(indexBytes)
        guard !o4, !o5, !o6 else { return nil }
        return (indexOffset, uvOffset, needed)
    }
}

/// A visual mesh's arrays.
public struct SceneVisualMesh: Sendable {
    /// x y z per vertex, in the visual's frame.
    public var positions: [Float]
    /// Triangle list.
    public var indices: [UInt32]
    /// u v per vertex, when textured.
    public var uvs: [Float]?
    /// Texture image path relative to the scene folder.
    public var texture: String?
    /// Normals should split at hard edges (vertices are shared across creases).
    public var crease: Bool
}

/// Rendering-only access to a loaded scene.
public struct SceneRendering: Sendable {
    public let document: SceneRenderDocument
    let folder: URL
    let binary: SceneBinary

    /// The arrays of a visual mesh, from `scene.bin` or its shared file (read now, bounds-checked).
    public func mesh(_ ref: SceneMeshRef, field: String = "visuals[].mesh") throws -> SceneVisualMesh {
        switch ref {
        case let .inline(v, i, uv, texture, crease):
            return SceneVisualMesh(
                positions: try binary.floats(v, field: field + ".v"),
                indices: try binary.uints(i, field: field + ".i"),
                uvs: try uv.map { try binary.floats($0, field: field + ".uv") },
                texture: texture, crease: crease)
        case let .file(path, nv, ni, index16, hasUVs, texture, crease):
            let url = folder.appendingPathComponent(path).standardizedFileURL
            let data: Data
            do { data = try Data(contentsOf: url) } catch {
                throw SteelSceneError(
                    .unreadableFile, file: path, field: field,
                    "cannot read shared mesh file (\(error.localizedDescription))")
            }
            let file = SceneBinary(name: path, data: data)
            guard let layout = SceneMeshRef.sharedFileLayout(
                vertexCount: nv, indexCount: ni, index16: index16, hasUVs: hasUVs),
                layout.needed <= data.count
            else {
                throw SteelSceneError(
                    .binaryOutOfBounds, file: path, field: field,
                    "\(nv) vertices and \(ni) \(index16 ? "u16" : "u32") indices\(hasUVs ? " with UVs" : "") do not fit the file's \(data.count) bytes"
                )
            }
            let indices =
                index16
                ? file.readU16(byteOffset: layout.indexOffset, count: ni).map(UInt32.init)
                : file.read(byteOffset: layout.indexOffset, count: ni) { $0 }
            return SceneVisualMesh(
                positions: file.read(byteOffset: 0, count: 3 * nv) { Float(bitPattern: $0) },
                indices: indices,
                uvs: hasUVs ? file.read(byteOffset: layout.uvOffset, count: 2 * nv) { Float(bitPattern: $0) } : nil,
                texture: texture, crease: crease)
        }
    }

    /// The mesh of visual `index`, or nil when that visual is a hull.
    public func mesh(ofVisual index: Int) throws -> SceneVisualMesh? {
        guard let ref = document.visuals[index].mesh else { return nil }
        return try mesh(ref, field: "visuals[\(index)].mesh")
    }

    /// The hull of visual `index`, or nil when that visual is a mesh.
    public func hull(ofVisual index: Int) throws -> SceneConvexHull? {
        guard let ref = document.visuals[index].hull else { return nil }
        return try SceneConvexHull(ref, in: binary, field: "visuals[\(index)].hull")
    }
}

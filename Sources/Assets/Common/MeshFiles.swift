// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import SteelScene

/// Reads triangle meshes from OBJ and STL (binary and ASCII) files, natively.
///
/// OBJ: `v` positions and `f` faces (any `v/vt/vn` form, negative indices relative to the end,
/// polygons fanned into triangles); everything else (normals, texture coordinates, groups,
/// materials) is skipped. STL: binary when the size is exactly `84 + 50 n` for the count `n` in its
/// header, ASCII otherwise; identical vertex positions are merged. Units are the file's (URDF and
/// MJCF scale them).
public enum MeshFiles {
    public enum Failure: Error, Equatable, CustomStringConvertible {
        case unreadable(String)
        case unsupportedFormat(String)
        case malformed(String)

        public var description: String {
            switch self {
            case .unreadable(let why): return "unreadable: \(why)"
            case .unsupportedFormat(let ext): return "unsupported mesh format \"\(ext)\" (OBJ and STL are read)"
            case .malformed(let why): return "malformed: \(why)"
            }
        }
    }

    /// The mesh in `url`, by extension (`.obj`, `.stl`).
    public static func load(_ url: URL) throws -> TriangleMesh {
        let data: Data
        do { data = try Data(contentsOf: url) } catch { throw Failure.unreadable(error.localizedDescription) }
        switch url.pathExtension.lowercased() {
        case "obj": return try obj(data)
        case "stl": return try stl(data)
        default: throw Failure.unsupportedFormat(url.pathExtension)
        }
    }

    public static func obj(_ data: Data) throws -> TriangleMesh {
        guard let text = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .isoLatin1) else {
            throw Failure.malformed("not text")
        }
        var positions: [SIMD3<Float>] = []
        var triangles: [SIMD3<UInt32>] = []
        for (n, raw) in text.split(whereSeparator: \.isNewline).enumerated() {
            let fields = raw.split(whereSeparator: { $0 == " " || $0 == "\t" })
            guard let tag = fields.first else { continue }
            switch tag {
            case "v":
                guard fields.count >= 4, let x = Float(fields[1]), let y = Float(fields[2]), let z = Float(fields[3]),
                    x.isFinite, y.isFinite, z.isFinite
                else {
                    throw Failure.malformed("line \(n + 1): a vertex needs three finite numbers")
                }
                positions.append(SIMD3(x, y, z))
            case "f":
                var corners: [UInt32] = []
                for field in fields.dropFirst() {
                    guard let first = field.split(separator: "/", omittingEmptySubsequences: false).first,
                        let index = Int(first), index != 0
                    else {
                        throw Failure.malformed("line \(n + 1): bad face corner \"\(field)\"")
                    }
                    let resolved = index > 0 ? index - 1 : positions.count + index
                    guard resolved >= 0, resolved < positions.count else {
                        throw Failure.malformed("line \(n + 1): vertex index \(index) is out of range")
                    }
                    corners.append(UInt32(resolved))
                }
                guard corners.count >= 3 else { throw Failure.malformed("line \(n + 1): a face needs three corners") }
                for i in 1..<(corners.count - 1) { triangles.append(SIMD3(corners[0], corners[i], corners[i + 1])) }
            default:
                continue
            }
        }
        guard !triangles.isEmpty else { throw Failure.malformed("no faces") }
        return TriangleMesh(positions: positions, triangles: triangles)
    }

    public static func stl(_ data: Data) throws -> TriangleMesh {
        if data.count >= 84 {
            let count = data.withUnsafeBytes {
                UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 80, as: UInt32.self))
            }
            if data.count == 84 + 50 * Int(count) { return try binarySTL(data, count: Int(count)) }
        }
        return try asciiSTL(data)
    }

    static func binarySTL(_ data: Data, count: Int) throws -> TriangleMesh {
        var welder = VertexWelder()
        var triangles: [SIMD3<UInt32>] = []
        triangles.reserveCapacity(count)
        try data.withUnsafeBytes { raw in
            for t in 0..<count {
                let base = 84 + 50 * t + 12
                var corner = [UInt32](repeating: 0, count: 3)
                for c in 0..<3 {
                    var v = SIMD3<Float>()
                    for k in 0..<3 {
                        v[k] = Float(
                            bitPattern: UInt32(
                                littleEndian: raw.loadUnaligned(fromByteOffset: base + 12 * c + 4 * k, as: UInt32.self))
                        )
                    }
                    guard v.x.isFinite, v.y.isFinite, v.z.isFinite else {
                        throw Failure.malformed("triangle \(t) has a non-finite vertex")
                    }
                    corner[c] = welder.index(v)
                }
                triangles.append(SIMD3(corner[0], corner[1], corner[2]))
            }
        }
        guard !triangles.isEmpty else { throw Failure.malformed("no triangles") }
        return TriangleMesh(positions: welder.positions, triangles: triangles)
    }

    static func asciiSTL(_ data: Data) throws -> TriangleMesh {
        guard let text = String(data: data, encoding: .utf8) ?? String(data: data, encoding: .isoLatin1),
            text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().hasPrefix("solid")
        else {
            throw Failure.malformed("neither a binary STL (size 84 + 50 n) nor an ASCII STL (starting with \"solid\")")
        }
        var welder = VertexWelder()
        var corners: [UInt32] = []
        var triangles: [SIMD3<UInt32>] = []
        for (n, raw) in text.split(whereSeparator: \.isNewline).enumerated() {
            let fields = raw.split(whereSeparator: { $0 == " " || $0 == "\t" })
            if fields.first?.lowercased() == "vertex" {
                guard fields.count >= 4, let x = Float(fields[1]), let y = Float(fields[2]), let z = Float(fields[3]),
                    x.isFinite, y.isFinite, z.isFinite
                else {
                    throw Failure.malformed("line \(n + 1): a vertex needs three finite numbers")
                }
                corners.append(welder.index(SIMD3(x, y, z)))
            } else if fields.first?.lowercased() == "endfacet" {
                guard corners.count == 3 else { throw Failure.malformed("line \(n + 1): a facet needs three vertices") }
                triangles.append(SIMD3(corners[0], corners[1], corners[2]))
                corners = []
            }
        }
        guard !triangles.isEmpty else { throw Failure.malformed("no facets") }
        return TriangleMesh(positions: welder.positions, triangles: triangles)
    }

    /// Merges bit-identical positions (STL repeats every corner).
    struct VertexWelder {
        var positions: [SIMD3<Float>] = []
        var index: [SIMD3<UInt32>: UInt32] = [:]

        mutating func index(_ v: SIMD3<Float>) -> UInt32 {
            let key = SIMD3(v.x.bitPattern, v.y.bitPattern, v.z.bitPattern)
            if let i = index[key] { return i }
            let i = UInt32(positions.count)
            index[key] = i
            positions.append(v)
            return i
        }
    }
}

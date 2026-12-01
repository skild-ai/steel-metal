// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// A convex hull read from a binary file, in its shape's local frame.
public struct SceneConvexHull: Sendable, Equatable {
    /// Vertex positions, m.
    public var vertices: [SIMD3<Float>]
    /// One plane per face: outward unit normal (xyz) and offset (w), `dot(n, x) == w` on the face.
    /// Empty for visual hulls, which do not store planes.
    public var facePlanes: [SIMD4<Float>]
    /// CSR starts into `faceVertices` (`faceCount + 1` entries).
    public var faceStart: [UInt32]
    /// Vertex indices of every face polygon, counter-clockwise seen from outside.
    public var faceVertices: [UInt32]

    public var faceCount: Int { faceStart.count - 1 }

    /// The vertex indices of face `f`.
    public func face(_ f: Int) -> ArraySlice<UInt32> { faceVertices[Int(faceStart[f])..<Int(faceStart[f + 1])] }

    /// Reads and checks a hull: element counts agree with `nv`/`nf`, the CSR is monotone and covers
    /// `face_verts`, and every face index names a vertex.
    public init(_ ref: SceneHullRef, in binary: SceneBinary, field: String) throws {
        let verts = try binary.floats(ref.verts, field: field + ".verts")
        guard verts.count % 3 == 0 else {
            throw SteelSceneError.invalid(field + ".verts", "holds \(verts.count) floats, not a multiple of 3")
        }
        let nv = verts.count / 3
        if let declared = ref.nv, declared != nv {
            throw SteelSceneError.invalid(field + ".nv", "is \(declared) but verts holds \(nv) vertices")
        }
        let nf = ref.nf
        guard nf >= 0 else { throw SteelSceneError.invalid(field + ".nf", "is negative") }
        let start = try binary.uints(ref.faceStart, field: field + ".face_start")
        guard start.count == nf + 1 else {
            throw SteelSceneError.invalid(
                field + ".face_start", "holds \(start.count) entries; nf + 1 = \(nf + 1) expected")
        }
        let faceVerts = try binary.uints(ref.faceVerts, field: field + ".face_verts")
        guard start.first == 0, start.last.map(Int.init) == faceVerts.count,
            zip(start, start.dropFirst()).allSatisfy({ $0 <= $1 })
        else {
            throw SteelSceneError.invalid(
                field + ".face_start",
                "is not a monotone CSR from 0 to face_verts.n = \(faceVerts.count)")
        }
        if let bad = faceVerts.first(where: { Int($0) >= nv }) {
            throw SteelSceneError.invalid(field + ".face_verts", "index \(bad) is out of range for \(nv) vertices")
        }
        var planes: [SIMD4<Float>] = []
        if let planeRange = ref.facePlanes {
            let p = try binary.floats(planeRange, field: field + ".face_planes")
            guard p.count == 4 * nf else {
                throw SteelSceneError.invalid(
                    field + ".face_planes", "holds \(p.count) floats; 4 * nf = \(4 * nf) expected")
            }
            planes = (0..<nf).map { SIMD4(p[4 * $0], p[4 * $0 + 1], p[4 * $0 + 2], p[4 * $0 + 3]) }
        }
        vertices = (0..<nv).map { SIMD3(verts[3 * $0], verts[3 * $0 + 1], verts[3 * $0 + 2]) }
        facePlanes = planes
        faceStart = start
        faceVertices = faceVerts
    }
}

/// Baked drive targets: `frames` samples at 60 Hz of `driven` values each.
///
/// They drive the first `driven` dofs of the first simulated articulation (see SceneFormat.md for
/// the exact dof numbering). sim.js samples them at 60 Hz whatever `fps` says.
public struct SceneTargets: Sendable, Equatable {
    public static let sampleRate = 60.0

    public var frames: Int
    public var driven: Int
    /// Hold each sample for its whole frame instead of interpolating.
    public var held: Bool
    /// The first `integralCount` driven dofs get sim.js's integral correction.
    public var integralCount: Int
    /// Row-major: `values[frame * driven + dof]`.
    public var values: [Float]

    public var isEmpty: Bool { frames == 0 || driven == 0 }

    public func value(frame: Int, dof: Int) -> Float { values[frame * driven + dof] }

    /// The `driven` targets at a fractional sample index, clamped to the recorded range: linear
    /// interpolation, or the sample's floor when `held`.
    public func sample(atFrame frame: Double) -> [Float] {
        guard !isEmpty else { return [] }
        let f = min(max(held ? frame.rounded(.down) : frame, 0), Double(frames - 1))
        let a = Int(f), b = min(a + 1, frames - 1)
        let t = Float(f - Double(a))
        return (0..<driven).map { d in value(frame: a, dof: d) * (1 - t) + value(frame: b, dof: d) * t }
    }
}

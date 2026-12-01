// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import Utils

public enum MeshUpAxis {
    case x, y, z
}

public struct SurfaceMesh {
    public var vertices: [F3]
    public var normals: [F3]
    public var triangles: [(Int, Int, Int)]

    public init(vertices: [F3], normals: [F3], triangles: [(Int, Int, Int)]) {
        self.vertices = vertices
        self.normals =
            normals.count == vertices.count
            ? normals : Self.computeNormals(vertices: vertices, triangles: triangles)
        self.triangles = triangles
    }

    public func translated(_ offset: F3) -> SurfaceMesh {
        SurfaceMesh(
            vertices: vertices.map { $0 + offset }, normals: normals,
            triangles: triangles)
    }

    public func bounds() -> (F3, F3) {
        var mn = F3(repeating: Float.greatestFiniteMagnitude)
        var mx = F3(repeating: -Float.greatestFiniteMagnitude)
        for p in vertices {
            mn = min(mn, p)
            mx = max(mx, p)
        }
        return (mn, mx)
    }

    public func withConsistentNormals() -> SurfaceMesh {
        let computed = Self.computeNormals(vertices: vertices, triangles: triangles)
        var out = normals
        if out.count != vertices.count || out.allSatisfy({ length_squared($0) < 1e-12 }) {
            out = computed
        } else {
            for i in 0..<out.count {
                if length_squared(out[i]) < 1e-12 {
                    out[i] = computed[i]
                } else if dot(out[i], computed[i]) < 0 {
                    out[i] = -out[i]
                }
                out[i] = safeNormalize(out[i])
            }
        }
        return SurfaceMesh(vertices: vertices, normals: out, triangles: triangles)
    }

    static func computeNormals(vertices: [F3], triangles: [(Int, Int, Int)]) -> [F3] {
        var out = [F3](repeating: .zero, count: vertices.count)
        for (a, b, c) in triangles {
            let n = cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
            out[a] += n
            out[b] += n
            out[c] += n
        }
        for i in 0..<out.count { out[i] = safeNormalize(out[i], fallback: F3(0, 0, 1)) }
        return out
    }

    private func contains(_ p: F3) -> Bool {
        let dir = safeNormalize(F3(1, 0.173, 0.097))
        var hits = 0
        for (ia, ib, ic) in triangles {
            if rayIntersectsTriangle(
                origin: p, dir: dir,
                a: vertices[ia], b: vertices[ib], c: vertices[ic])
            {
                hits += 1
            }
        }
        return (hits & 1) == 1
    }

    private func distanceSquared(to p: F3) -> Float {
        var best = Float.greatestFiniteMagnitude
        for (ia, ib, ic) in triangles {
            best = min(
                best,
                pointTriangleDistanceSquared(
                    p, vertices[ia],
                    vertices[ib], vertices[ic]))
        }
        return best
    }

}

func orientMeshPoint(_ p: F3, upAxis: MeshUpAxis) -> F3 {
    switch upAxis {
    case .z: return p
    case .y: return F3(p.x, -p.z, p.y)
    case .x: return F3(p.y, p.z, p.x)
    }
}

private func safeNormalize(_ v: F3, fallback: F3 = .zero) -> F3 {
    let l2 = length_squared(v)
    return l2 > 1e-20 ? v * rsqrt(l2) : fallback
}

private func rayIntersectsTriangle(
    origin o: F3, dir d: F3,
    a: F3, b: F3, c: F3
) -> Bool {
    let eps: Float = 1e-7
    let e1 = b - a
    let e2 = c - a
    let h = cross(d, e2)
    let det = dot(e1, h)
    if abs(det) < eps { return false }
    let invDet = 1 / det
    let s = o - a
    let u = invDet * dot(s, h)
    if u < 0 || u > 1 { return false }
    let q = cross(s, e1)
    let v = invDet * dot(d, q)
    if v < 0 || u + v > 1 { return false }
    let t = invDet * dot(e2, q)
    return t > eps
}

private func pointTriangleDistanceSquared(
    _ p: F3, _ a: F3, _ b: F3, _ c: F3
) -> Float {
    let ab = b - a, ac = c - a, ap = p - a
    let d1 = dot(ab, ap), d2 = dot(ac, ap)
    if d1 <= 0 && d2 <= 0 { return length_squared(ap) }
    let bp = p - b
    let d3 = dot(ab, bp), d4 = dot(ac, bp)
    if d3 >= 0 && d4 <= d3 { return length_squared(bp) }
    let vc = d1 * d4 - d3 * d2
    if vc <= 0 && d1 >= 0 && d3 <= 0 {
        let v = d1 / (d1 - d3)
        return length_squared(p - (a + ab * v))
    }
    let cp = p - c
    let d5 = dot(ab, cp), d6 = dot(ac, cp)
    if d6 >= 0 && d5 <= d6 { return length_squared(cp) }
    let vb = d5 * d2 - d1 * d6
    if vb <= 0 && d2 >= 0 && d6 <= 0 {
        let w = d2 / (d2 - d6)
        return length_squared(p - (a + ac * w))
    }
    let va = d3 * d6 - d5 * d4
    if va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return length_squared(p - (b + (c - b) * w))
    }
    let n = safeNormalize(cross(ab, ac))
    let dist = dot(p - a, n)
    return dist * dist
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd
import SteelScene

/// How an asset importer handles bodies or links that omit explicit inertial properties.
public enum MissingInertiaPolicy: Sendable, Equatable {
    /// Reject any body that omits explicit inertial properties.
    case error
    /// Compute mass, center of mass, and inertia tensor from the body's collision geometry
    /// at the given uniform density (kg/m^3). Throws if the body has no collision volume.
    case computeFromGeometry(density: Double = 1000)
    /// Compute from collision geometry when present; otherwise assign an explicit placeholder mass.
    case computeOrPlaceholder(density: Double = 1000, placeholderMass: Double = 1.0e-3)
}

/// Geometry helpers shared by the importers: mesh collision hulls, inertia frames, mesh paths.
enum AssetGeometry {
    /// Resolve mass, COM, and 3x3 inertia for a body that omitted explicit inertial properties
    /// according to `policy`.
    static func resolveMissingInertia(
        parts: [(geometry: SceneDescription.Geometry, pose: ScenePose, mass: Double?, density: Double?)],
        policy: MissingInertiaPolicy,
        file: String,
        path: String,
        report: inout AssetImportReport
    ) throws -> (mass: Double, com: SIMD3<Double>, inertia: [Double]) {
        switch policy {
        case .error:
            throw AssetImportError.structure(
                file: file, element: path,
                reason: "missing inertial properties (set missingInertia = .computeFromGeometry() to auto-compute from collision shapes)")
        case .computeFromGeometry(let density):
            let computed = computeInertia(parts: parts, defaultDensity: density)
            guard computed.mass > 0 else {
                throw AssetImportError.structure(
                    file: file, element: path,
                    reason: "missing inertial properties and no collision volume to auto-compute from")
            }
            report.convert(
                path, nil,
                "auto-computed mass (\(String(format: "%.3g", computed.mass)) kg), COM, and inertia from \(computed.count) collision shape(s) at \(Int(density)) kg/m^3")
            return (computed.mass, computed.com, computed.inertia)
        case .computeOrPlaceholder(let density, let placeholderMass):
            let computed = computeInertia(parts: parts, defaultDensity: density)
            if computed.mass > 0 {
                report.convert(
                    path, nil,
                    "auto-computed mass (\(String(format: "%.3g", computed.mass)) kg), COM, and inertia from \(computed.count) collision shape(s) at \(Int(density)) kg/m^3")
                return (computed.mass, computed.com, computed.inertia)
            }
            let inertia = [Double](repeating: 0, count: 9).enumerated().map { $0.offset % 4 == 0 ? 1e-3 * placeholderMass : 0 }
            report.convert(
                path, nil,
                "placeholder: no inertial properties and no collision volume; assigned \(placeholderMass) kg and diagonal inertia \(1e-3 * placeholderMass)")
            return (placeholderMass, .zero, inertia)
        }
    }

    private static func computeInertia(
        parts: [(geometry: SceneDescription.Geometry, pose: ScenePose, mass: Double?, density: Double?)],
        defaultDensity: Double
    ) -> (mass: Double, com: SIMD3<Double>, inertia: [Double], count: Int) {
        let weighted = parts.compactMap {
            part -> (mass: Double, com: SIMD3<Double>, inertia: [Double])? in
            guard let props = MassProperties.of(part.geometry), props.volume > 0 else { return nil }
            let m = part.mass ?? (part.density ?? defaultDensity) * props.volume
            let s = m / props.volume
            return (
                m, part.pose.act(props.centroid),
                rotate(inertia: props.inertia.map { $0 * s }, by: part.pose.rotation)
            )
        }
        let total = combine(weighted)
        return (total.mass, total.com, total.inertia, weighted.count)
    }
    /// The convex hull of a (scaled) mesh for collision, reduced to `maxVertices` from inside when it
    /// has more, with the reduction recorded in `report`.
    static func collisionHull(
        _ mesh: TriangleMesh, maxVertices: Int, element: String,
        report: inout AssetImportReport, file: String, path: String
    ) throws -> ConvexHull {
        let hull: ConvexHull
        do { hull = try ConvexHullBuilder.hull(of: mesh.positions) } catch {
            throw AssetImportError.unsupportedMesh(file: file, element: element, path: path, reason: "\(error)")
        }
        if mesh.triangles.count > hull.faceCount || hull.vertices.count < mesh.positions.count {
            report.convert(
                element, "mesh",
                "collides as the convex hull of its \(mesh.positions.count) vertices (\(hull.vertices.count) hull vertices)"
            )
        }
        guard hull.vertices.count > maxVertices else { return hull }
        let (reduced, deviation) = try ConvexHullBuilder.reduced(hull, maxVertices: maxVertices)
        report.convert(
            element, "mesh",
            "hull reduced from \(hull.vertices.count) to \(reduced.vertices.count) vertices from inside (max deviation \(String(format: "%.2g", deviation)) m)"
        )
        return reduced
    }

    /// A row-major tensor given in a frame rotated by `r` (about the COM), expressed in the body
    /// frame: `R I R^T`.
    static func rotate(inertia i: [Double], by r: simd_quatd) -> [Double] {
        let m = simd_double3x3(rows: [SIMD3(i[0], i[1], i[2]), SIMD3(i[3], i[4], i[5]), SIMD3(i[6], i[7], i[8])])
        let rm = simd_double3x3(r)
        let out = rm * m * rm.transpose
        return (0..<3).flatMap { row in (0..<3).map { out[$0][row] } }
    }

    /// Mass properties of several solids in one body frame: total mass, COM, and inertia about the
    /// COM (row-major). Each part: mass, its COM in the body frame, its inertia about its own COM in
    /// the body frame.
    static func combine(
        _ parts: [(mass: Double, com: SIMD3<Double>, inertia: [Double])]
    )
        -> (mass: Double, com: SIMD3<Double>, inertia: [Double])
    {
        let mass = parts.reduce(0) { $0 + $1.mass }
        guard mass > 0 else { return (0, .zero, [Double](repeating: 0, count: 9)) }
        let com = parts.reduce(SIMD3<Double>.zero) { $0 + $1.mass * $1.com } / mass
        var inertia = [Double](repeating: 0, count: 9)
        for p in parts {
            let r = p.com - com
            let shift = [
                r.y * r.y + r.z * r.z, -r.x * r.y, -r.x * r.z,
                -r.x * r.y, r.x * r.x + r.z * r.z, -r.y * r.z,
                -r.x * r.z, -r.y * r.z, r.x * r.x + r.y * r.y,
            ]
            for k in 0..<9 { inertia[k] += p.inertia[k] + p.mass * shift[k] }
        }
        return (mass, com, inertia)
    }

    /// Resolves a mesh reference: `package://name/path` against `packages` or a directory named
    /// `name` above `base`, `file://` paths as absolute, anything else relative to `base`.
    static func resolve(_ reference: String, base: URL, packages: [String: URL]) -> URL {
        if reference.hasPrefix("package://") {
            let rest = reference.dropFirst("package://".count)
            let parts = rest.split(separator: "/", maxSplits: 1)
            let package = String(parts.first ?? "")
            let relative = parts.count > 1 ? String(parts[1]) : ""
            if let root = packages[package] { return root.appendingPathComponent(relative) }
            var dir = base
            for _ in 0..<8 {
                if dir.lastPathComponent == package { return dir.appendingPathComponent(relative) }
                let candidate = dir.appendingPathComponent(package)
                if FileManager.default.fileExists(atPath: candidate.path) {
                    return candidate.appendingPathComponent(relative)
                }
                dir = dir.deletingLastPathComponent()
            }
            return base.appendingPathComponent(relative)
        }
        if reference.hasPrefix("file://") { return URL(fileURLWithPath: String(reference.dropFirst("file://".count))) }
        if reference.hasPrefix("/") { return URL(fileURLWithPath: reference) }
        return base.appendingPathComponent(reference)
    }

    /// Loads a mesh with typed errors naming the referencing element.
    static func loadMesh(_ url: URL, file: String, element: String) throws -> TriangleMesh {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw AssetImportError.missingMesh(file: file, element: element, path: url.path)
        }
        do { return try MeshFiles.load(url) } catch let failure as MeshFiles.Failure {
            throw AssetImportError.unsupportedMesh(
                file: file, element: element, path: url.path, reason: failure.description)
        }
    }
}

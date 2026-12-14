// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

/// An MJCF element's resolved attributes (class defaults applied) with typed reads, and the
/// angle and orientation conventions of the model's `<compiler>`.
struct MJCFAttributes {
    let values: [String: String]
    let path: String
    let file: String

    func string(_ key: String) -> String? { values[key] }

    func numbers(_ key: String) throws -> [Double]? {
        guard let text = values[key] else { return nil }
        var out: [Double] = []
        for p in text.split(whereSeparator: { $0 == " " || $0 == "\t" || $0 == "\n" }) {
            guard let v = Double(p), v.isFinite else {
                throw AssetImportError.invalidValue(
                    file: file, element: path, attribute: key, value: text, reason: "not a list of finite numbers")
            }
            out.append(v)
        }
        return out
    }

    func numbers(_ key: String, count: Int) throws -> [Double]? {
        guard let v = try numbers(key) else { return nil }
        guard v.count == count else {
            throw AssetImportError.invalidValue(
                file: file, element: path, attribute: key, value: values[key] ?? "",
                reason: "expected \(count) numbers, found \(v.count)")
        }
        return v
    }

    /// The first `count` numbers when at least that many are given (MJCF `size` lists vary by type).
    func leading(_ key: String, count: Int) throws -> [Double]? {
        guard let v = try numbers(key) else { return nil }
        guard v.count >= count else {
            throw AssetImportError.invalidValue(
                file: file, element: path, attribute: key, value: values[key] ?? "",
                reason: "expected at least \(count) numbers, found \(v.count)")
        }
        return Array(v.prefix(count))
    }

    func number(_ key: String) throws -> Double? { try numbers(key, count: 1)?[0] }

    func vector(_ key: String) throws -> SIMD3<Double>? {
        try numbers(key, count: 3).map { SIMD3($0[0], $0[1], $0[2]) }
    }

    func bool(_ key: String) throws -> Bool? {
        guard let text = values[key] else { return nil }
        switch text {
        case "true": return true
        case "false": return false
        case "auto": return nil
        default:
            throw AssetImportError.invalidValue(
                file: file, element: path, attribute: key, value: text, reason: "expected true, false or auto")
        }
    }

    func invalid(_ key: String, _ reason: String) -> AssetImportError {
        .invalidValue(file: file, element: path, attribute: key, value: values[key] ?? "", reason: reason)
    }

    /// Attributes present but not in `known`, for the import report.
    func unknown(_ known: Set<String>) -> [String] { values.keys.filter { !known.contains($0) }.sorted() }
}

/// `<compiler>` settings that change how numbers read.
struct MJCFCompiler {
    /// Angles in degrees (MuJoCo's default) or radians.
    var degrees = true
    var eulerSequence = "xyz"
    var meshDirectory: URL
    var autoLimits = true
    /// `inertiafromgeom`: true, false, or nil for auto (geoms only where `<inertial>` is absent).
    var inertiaFromGeoms: Bool?
    var boundMass: Double = 0
    var boundInertia: Double = 0

    func angle(_ value: Double) -> Double { degrees ? value * .pi / 180 : value }

    /// A frame's orientation from whichever of `quat` (w x y z), `axisangle`, `euler`, `xyaxes`,
    /// `zaxis` is given.
    func orientation(_ a: MJCFAttributes) throws -> simd_quatd {
        if let q = try a.numbers("quat", count: 4) {
            let quat = simd_quatd(ix: q[1], iy: q[2], iz: q[3], r: q[0])
            guard simd_length(quat.vector) > 0 else { throw a.invalid("quat", "a zero quaternion") }
            return quat.normalized
        }
        if let v = try a.numbers("axisangle", count: 4) {
            let axis = SIMD3(v[0], v[1], v[2])
            guard simd_length(axis) > 0 else { throw a.invalid("axisangle", "a zero axis") }
            return simd_quatd(angle: angle(v[3]), axis: simd_normalize(axis))
        }
        if let e = try a.vector("euler") {
            guard let q = Rotations.euler(SIMD3(angle(e.x), angle(e.y), angle(e.z)), sequence: eulerSequence) else {
                throw a.invalid("euler", "compiler eulerseq \"\(eulerSequence)\" is not three of x, y, z, X, Y, Z")
            }
            return q
        }
        if let v = try a.numbers("xyaxes", count: 6) {
            let x = simd_normalize(SIMD3(v[0], v[1], v[2]))
            var y = SIMD3(v[3], v[4], v[5])
            y = simd_normalize(y - simd_dot(y, x) * x)
            let z = simd_cross(x, y)
            return simd_quatd(simd_double3x3(columns: (x, y, z))).normalized
        }
        if let z = try a.vector("zaxis") {
            guard simd_length(z) > 0 else { throw a.invalid("zaxis", "a zero axis") }
            return Rotations.zAxis(onto: z)
        }
        return simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
    }
}

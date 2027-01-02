// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

/// Typed attribute reads with errors that name the file, the element and the attribute.
struct AttributeReader {
    let file: String

    func numbers(_ e: XMLElement, _ key: String, path: String) throws -> [Double]? {
        guard let text = e.attribute(key) else { return nil }
        let parts = text.split(whereSeparator: { $0 == " " || $0 == "\t" || $0 == "\n" || $0 == "," })
        var out: [Double] = []
        for p in parts {
            guard let v = Double(p), v.isFinite else {
                throw AssetImportError.invalidValue(
                    file: file, element: path, attribute: key, value: text, reason: "not a list of finite numbers")
            }
            out.append(v)
        }
        return out
    }

    func numbers(_ e: XMLElement, _ key: String, count: Int, path: String) throws -> [Double]? {
        guard let v = try numbers(e, key, path: path) else { return nil }
        guard v.count == count else {
            throw AssetImportError.invalidValue(
                file: file, element: path, attribute: key, value: e.attributes[key] ?? "",
                reason: "expected \(count) numbers, found \(v.count)")
        }
        return v
    }

    func number(_ e: XMLElement, _ key: String, path: String) throws -> Double? {
        try numbers(e, key, count: 1, path: path)?[0]
    }

    func vector(_ e: XMLElement, _ key: String, path: String) throws -> SIMD3<Double>? {
        try numbers(e, key, count: 3, path: path).map { SIMD3($0[0], $0[1], $0[2]) }
    }

    func required<T>(_ value: T?, _ e: XMLElement, _ key: String, path: String) throws -> T {
        guard let value else { throw AssetImportError.missingAttribute(file: file, element: path, attribute: key) }
        return value
    }

    func positive(_ value: Double, _ e: XMLElement, _ key: String, path: String) throws -> Double {
        guard value > 0 else {
            throw AssetImportError.invalidValue(
                file: file, element: path, attribute: key, value: "\(value)", reason: "must be positive")
        }
        return value
    }
}

/// Rotations from the conventions the formats use.
enum Rotations {
    /// URDF `rpy`: fixed-axis roll about X, then pitch about Y, then yaw about Z (R = Rz Ry Rx).
    static func rpy(_ r: SIMD3<Double>) -> simd_quatd {
        let qx = simd_quatd(angle: r.x, axis: SIMD3(1, 0, 0))
        let qy = simd_quatd(angle: r.y, axis: SIMD3(0, 1, 0))
        let qz = simd_quatd(angle: r.z, axis: SIMD3(0, 0, 1))
        return (qz * qy * qx).normalized
    }

    /// MJCF `euler` with `eulerseq` (default "xyz"): lower-case letters rotate about the moving
    /// (intrinsic) axes, upper-case about the fixed (extrinsic) ones, applied in the given order.
    static func euler(_ angles: SIMD3<Double>, sequence: String) -> simd_quatd? {
        let letters = Array(sequence)
        guard letters.count == 3 else { return nil }
        var q = simd_quatd(ix: 0, iy: 0, iz: 0, r: 1)
        for (i, letter) in letters.enumerated() {
            let axis: SIMD3<Double>
            switch letter.lowercased() {
            case "x": axis = SIMD3(1, 0, 0)
            case "y": axis = SIMD3(0, 1, 0)
            case "z": axis = SIMD3(0, 0, 1)
            default: return nil
            }
            let step = simd_quatd(angle: angles[i], axis: axis)
            q = letter.isUppercase ? step * q : q * step
        }
        return q.normalized
    }

    /// The rotation taking +Z onto `direction` (shortest arc). Only straight down leaves its axis
    /// open; that turns about X, as in MuJoCo.
    static func zAxis(onto direction: SIMD3<Double>) -> simd_quatd {
        let d = simd_normalize(direction)
        let axis = SIMD3(-d.y, d.x, 0)  // z × d
        let sine = simd_length(axis)
        guard sine > 0 else { return simd_quatd(angle: d.z < 0 ? .pi : 0, axis: SIMD3(1, 0, 0)) }
        return simd_quatd(angle: atan2(sine, d.z), axis: axis / sine)
    }
}

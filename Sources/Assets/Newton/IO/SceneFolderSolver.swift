// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene

/// Native differences relative to the settings a Newton reader obtains from the same folder.
enum SceneFolderSolver {
    private static let portable: Set<String> = [
        "iterations", "beta", "contactSpeculativeScale", "velocityLimitActivationFraction", "contactWarmStart",
    ]

    private static func fields(_ options: SteelOptions) throws -> [String: JSONValue] {
        let encoder = JSONEncoder()
        // Positive infinity represents an unbounded contact or joint-limit gap.
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "Infinity", negativeInfinity: "-Infinity", nan: "NaN")
        let values = try JSONDecoder().decode([String: JSONValue].self, from: encoder.encode(options))
        guard !values.values.contains(.string("NaN")) else {
            throw SteelSceneError.invalid("steel_metal_solver", "solver options cannot contain NaN")
        }
        return values
    }

    static func overrides(for authored: SteelOptions, relativeTo baseline: SteelOptions) throws -> [String: JSONValue] {
        let source = try fields(authored), reference = try fields(baseline)
        var result: [String: JSONValue] = [:]
        for key in Set(source.keys).union(reference.keys) where !portable.contains(key) && source[key] != reference[key]
        {
            result[key] = source[key] ?? .null
        }
        // Preserve the selected dynamics explicitly, even when an author chose Newton's current defaults.
        for key in ["frictionModel", "impactModel", "massMatrixRelativeLoad"] {
            result[key] = source[key]
        }
        return result
    }

    static func applying(_ overrides: [String: JSONValue], to baseline: SteelOptions) throws -> SteelOptions {
        guard portable.isDisjoint(with: overrides.keys), !overrides.values.contains(.string("NaN")) else {
            throw SteelSceneError.invalid("steel_metal_solver", "unexpected portable option or invalid NaN value")
        }
        var overrides = overrides
        // Folders written before kinetic flows were removed record the integrator. Semi-implicit
        // Euler is now the only one; any other choice cannot be reproduced.
        if let integrator = overrides.removeValue(forKey: "integrator"), integrator != .string("semiImplicitEuler") {
            throw SteelSceneError.invalid(
                "steel_metal_solver", "integrator \(integrator.stringValue ?? "\(integrator)") is no longer supported; only semiImplicitEuler remains")
        }
        // Every stored option, including optionals that encode as absent when nil.
        let known = Set(Mirror(reflecting: baseline).children.compactMap(\.label))
        if let unknown = overrides.keys.sorted().first(where: { !known.contains($0) }) {
            throw SteelSceneError.invalid("steel_metal_solver", "unknown solver option \(unknown)")
        }
        let values = try fields(baseline).merging(overrides) { _, native in native }
        let decoder = JSONDecoder()
        decoder.nonConformingFloatDecodingStrategy = .convertFromString(
            positiveInfinity: "Infinity", negativeInfinity: "-Infinity", nan: "NaN")
        return try decoder.decode(SteelOptions.self, from: JSONEncoder().encode(values))
    }
}

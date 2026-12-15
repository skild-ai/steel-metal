// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Assets
import Foundation
import Scene
import SteelViewer

/// The editor retains native solver settings alongside the portable Newton geometry. Only solver
/// options accept infinity (used for unbounded gaps). Geometry and transforms remain ordinary JSON.
struct EditorSolverSettings: Codable {
    let value: SceneDescription.Solver

    init(value: SceneDescription.Solver) { self.value = value }

    private static func fields(of solver: SceneDescription.Solver) throws -> [String: JSONValue] {
        let encoder = JSONEncoder()
        encoder.nonConformingFloatEncodingStrategy = .convertToString(
            positiveInfinity: "Infinity", negativeInfinity: "-Infinity", nan: "NaN")
        return try JSONDecoder().decode([String: JSONValue].self, from: encoder.encode(solver))
    }

    func encode(to encoder: Encoder) throws {
        let fields = try Self.fields(of: value)
        try Self.validate(options: fields["options"]?.objectValue)
        try fields.encode(to: encoder)
    }

    init(from decoder: Decoder) throws {
        var fields = try [String: JSONValue](from: decoder)
        // Missing fields in an older options snapshot take the native defaults. Unknown keys are
        // ignored by the typed decoder, while explicit optional values and enum choices survive.
        let defaults = try Self.fields(of: .init())
        guard let options = fields["options"]?.objectValue, let defaultOptions = defaults["options"]?.objectValue
        else { throw ViewerError.load("Expected solver options in editor.json.") }
        // Match the scene folder reader when opening manifests from before kinetic flows were removed.
        if let integrator = options["integrator"], integrator != .string("semiImplicitEuler") {
            throw ViewerError.load(
                "This editor scene requires an unsupported integrator. Only semiImplicitEuler remains.")
        }
        try Self.validate(options: options)
        fields["options"] = .object(defaultOptions.merging(options) { _, saved in saved })
        let typed = JSONDecoder()
        typed.nonConformingFloatDecodingStrategy = .convertFromString(
            positiveInfinity: "Infinity", negativeInfinity: "-Infinity", nan: "NaN")
        value = try typed.decode(SceneDescription.Solver.self, from: JSONEncoder().encode(fields))
    }

    private static func validate(options: [String: JSONValue]?) throws {
        if let field = options?.first(where: { $0.value == .string("NaN") })?.key {
            throw ViewerError.load("Invalid NaN in editor solver option \(field).")
        }
    }
}

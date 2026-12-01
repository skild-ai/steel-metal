// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Why a scene folder could not be loaded. Every error names the file, the field (a path such as
/// `joints.X_p[3]` or `shapes[2].hull.face_verts`) and what was expected.
public struct SteelSceneError: Error, Equatable, Sendable, CustomStringConvertible {
    public enum Kind: Equatable, Sendable {
        /// The file is missing or cannot be read.
        case unreadableFile
        /// The file is not JSON at all.
        case malformedJSON
        /// A required key is absent.
        case missingKey
        /// A value has the wrong JSON type, or an array has the wrong length.
        case typeMismatch
        /// A value is well formed but inconsistent (an index out of range, counts that disagree).
        case invalidValue
        /// A binary range reaches past the end of its file.
        case binaryOutOfBounds
        /// A binary range does not start on a 4-byte boundary.
        case binaryMisaligned
    }

    public let kind: Kind
    /// The file the problem is in, as a name relative to the scene folder (`scene.json`, `scene.bin`,
    /// `../shared/meshes/<hash>.bin`).
    public let file: String
    /// The field, as a JSON path; empty for whole-file problems.
    public let field: String
    public let message: String

    public init(_ kind: Kind, file: String, field: String, _ message: String) {
        self.kind = kind
        self.file = file
        self.field = field
        self.message = message
    }

    public var description: String {
        field.isEmpty ? "\(file): \(message)" : "\(file): \(field): \(message)"
    }
}

extension SteelSceneError {
    static func invalid(_ field: String, _ message: String, file: String = "scene.json") -> SteelSceneError {
        SteelSceneError(.invalidValue, file: file, field: field, message)
    }

    /// Translates a `DecodingError` into a scene error with a readable field path.
    static func from(_ error: DecodingError, file: String) -> SteelSceneError {
        switch error {
        case let .keyNotFound(key, context):
            return SteelSceneError(
                .missingKey, file: file, field: path(context.codingPath + [key]),
                "required key \"\(key.stringValue)\" is missing")
        case let .typeMismatch(type, context):
            return SteelSceneError(
                .typeMismatch, file: file, field: path(context.codingPath),
                "expected \(describe(type)); \(context.debugDescription)")
        case let .valueNotFound(type, context):
            return SteelSceneError(
                .typeMismatch, file: file, field: path(context.codingPath),
                "expected \(describe(type)), found null")
        case let .dataCorrupted(context):
            if context.codingPath.isEmpty {
                return SteelSceneError(
                    .malformedJSON, file: file, field: "",
                    "not valid JSON (\(context.underlyingError.map { "\($0)" } ?? context.debugDescription))")
            }
            return SteelSceneError(.typeMismatch, file: file, field: path(context.codingPath), context.debugDescription)
        @unknown default:
            return SteelSceneError(.malformedJSON, file: file, field: "", "\(error)")
        }
    }

    static func path(_ keys: [CodingKey]) -> String {
        var out = ""
        for key in keys {
            if let index = key.intValue {
                out += "[\(index)]"
            } else {
                out += out.isEmpty ? key.stringValue : ".\(key.stringValue)"
            }
        }
        return out
    }

    private static func describe(_ type: Any.Type) -> String {
        switch type {
        case is Double.Type, is Float.Type: return "a number"
        case is Int.Type: return "an integer"
        case is Bool.Type: return "a boolean"
        case is String.Type: return "a string"
        default:
            let name = "\(type)"
            if name.hasPrefix("Array") { return "an array" }
            if name.hasPrefix("Dictionary") { return "an object" }
            return name
        }
    }
}

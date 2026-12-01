// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// A free-form JSON value, for the parts of `scene.json` without a fixed schema (`info`, `control`,
/// solver options this reader does not know by name).
public enum JSONValue: Codable, Equatable, Sendable {
    case null
    case bool(Bool)
    case number(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Double.self) {
            self = .number(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode([JSONValue].self) {
            self = .array(value)
        } else if let value = try? container.decode([String: JSONValue].self) {
            self = .object(value)
        } else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "not a JSON value")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null: try container.encodeNil()
        case let .bool(value): try container.encode(value)
        case let .number(value): try container.encode(value)
        case let .string(value): try container.encode(value)
        case let .array(value): try container.encode(value)
        case let .object(value): try container.encode(value)
        }
    }

    public var boolValue: Bool? { if case let .bool(v) = self { return v } else { return nil } }
    public var doubleValue: Double? { if case let .number(v) = self { return v } else { return nil } }
    public var stringValue: String? { if case let .string(v) = self { return v } else { return nil } }
    public var arrayValue: [JSONValue]? { if case let .array(v) = self { return v } else { return nil } }
    public var objectValue: [String: JSONValue]? { if case let .object(v) = self { return v } else { return nil } }
    public var isNull: Bool { self == .null }

    /// An integer-valued number.
    public var intValue: Int? {
        guard let v = doubleValue, v.rounded() == v, abs(v) < 9.0e15 else { return nil }
        return Int(v)
    }

    public subscript(key: String) -> JSONValue? { objectValue?[key] }
}

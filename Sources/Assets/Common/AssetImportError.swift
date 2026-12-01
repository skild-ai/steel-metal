// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import SteelScene

/// Why an asset could not be imported. Every case names the file and, where there is one, the
/// element (an XML path such as `robot/joint[@name='elbow']`) or prim.
public enum AssetImportError: Error, Equatable, Sendable, CustomStringConvertible {
    /// The file is missing or unreadable.
    case unreadableFile(path: String, reason: String)
    /// The file is not well-formed (XML or USDA syntax), at a line and column.
    case malformed(file: String, line: Int, column: Int, reason: String)
    /// A required attribute is missing.
    case missingAttribute(file: String, element: String, attribute: String)
    /// An attribute's value cannot be read or is out of range.
    case invalidValue(file: String, element: String, attribute: String, value: String, reason: String)
    /// A joint type the format allows but this importer does not know.
    case unknownJointType(file: String, element: String, type: String)
    /// A mesh file referenced by an element does not exist or cannot be read.
    case missingMesh(file: String, element: String, path: String)
    /// A mesh file's format is not OBJ or STL, or its content is malformed.
    case unsupportedMesh(file: String, element: String, path: String, reason: String)
    /// The model's structure is inconsistent (unknown parent link, a cycle, two roots, ...).
    case structure(file: String, element: String, reason: String)

    public var description: String {
        switch self {
        case let .unreadableFile(path, reason): return "\(path): cannot read (\(reason))"
        case let .malformed(file, line, column, reason): return "\(file):\(line):\(column): malformed: \(reason)"
        case let .missingAttribute(file, element, attribute):
            return "\(file): \(element): missing attribute \"\(attribute)\""
        case let .invalidValue(file, element, attribute, value, reason):
            return "\(file): \(element): attribute \"\(attribute)\" = \"\(value)\": \(reason)"
        case let .unknownJointType(file, element, type): return "\(file): \(element): unknown joint type \"\(type)\""
        case let .missingMesh(file, element, path): return "\(file): \(element): mesh file \(path) does not exist"
        case let .unsupportedMesh(file, element, path, reason): return "\(file): \(element): mesh \(path): \(reason)"
        case let .structure(file, element, reason): return "\(file): \(element): \(reason)"
        }
    }
}

/// What an importer did not carry into the description, and what it converted with a loss.
/// Nothing is dropped silently: every element or attribute the importer does not map is listed.
public struct AssetImportReport: Sendable, Equatable, CustomStringConvertible {
    public struct Entry: Sendable, Equatable, CustomStringConvertible {
        /// The element or prim, for example `mujoco/worldbody/body[@name='torso']/site`.
        public var element: String
        /// The attribute, or nil for the whole element.
        public var attribute: String?
        public var reason: String

        public var description: String {
            "\(element)\(attribute.map { " @\($0)" } ?? ""): \(reason)"
        }
    }

    /// Elements and attributes that were read but have no place in the description or the solver.
    public var ignored: [Entry] = []
    /// Conversions that change the model: hull reductions, joints split into chains, defaults
    /// filled in.
    public var conversions: [Entry] = []

    public init() {}

    mutating func ignore(_ element: String, _ attribute: String? = nil, _ reason: String) {
        let entry = Entry(element: element, attribute: attribute, reason: reason)
        if !ignored.contains(entry) { ignored.append(entry) }
    }

    mutating func convert(_ element: String, _ attribute: String? = nil, _ reason: String) {
        let entry = Entry(element: element, attribute: attribute, reason: reason)
        if !conversions.contains(entry) { conversions.append(entry) }
    }

    public var description: String {
        (ignored.map { "ignored: \($0)" } + conversions.map { "converted: \($0)" }).joined(separator: "\n")
    }
}

/// An imported model: the description to compile, and the import report.
public struct ImportedAsset: Sendable {
    public var scene: SceneDescription
    public var report: AssetImportReport

    public init(scene: SceneDescription, report: AssetImportReport) {
        self.scene = scene
        self.report = report
    }
}

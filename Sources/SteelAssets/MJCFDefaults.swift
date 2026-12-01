// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// MJCF `<default>` classes: per element type, the attributes a class sets, inherited from the
/// parent class (`main` is the root). An element's attributes are its class's defaults overridden
/// by its own; the class is its `class` attribute, else the nearest enclosing body's `childclass`,
/// else `main`.
struct MJCFDefaults {
    /// class -> element name -> attributes.
    private var classes: [String: [String: [String: String]]] = ["main": [:]]

    init(root: XMLElement?, file: String, report: inout AssetImportReport) {
        guard let root else { return }
        // The top-level <default> is "main" (its class attribute, if any, names it).
        add(root, name: root.attributes["class"] ?? "main", parent: nil, report: &report)
    }

    private mutating func add(_ e: XMLElement, name: String, parent: String?, report: inout AssetImportReport) {
        var own = parent.flatMap { classes[$0] } ?? [:]
        for child in e.children where child.name != "default" {
            own[child.name, default: [:]].merge(child.attributes) { _, new in new }
        }
        classes[name] = own
        for child in e.children("default") {
            let childName = child.attributes["class"] ?? "\(name)/unnamed\(child.line)"
            add(child, name: childName, parent: name, report: &report)
        }
    }

    func has(_ name: String) -> Bool { classes[name] != nil }

    /// `element`'s attributes with its class defaults applied (actuator shortcuts look up their own
    /// tag, `general` as a fallback is not applied).
    func resolved(_ element: XMLElement, childclass: String?) -> [String: String] {
        let cls = element.attributes["class"] ?? childclass ?? "main"
        var out = classes[cls]?[element.name] ?? classes["main"]?[element.name] ?? [:]
        out.merge(element.attributes) { _, own in own }
        return out
    }
}

/// Inlines `<include file="..."/>` elements (relative to the including file) recursively.
enum MJCFIncludes {
    static func expand(_ root: XMLElement, base: URL, file: String, depth: Int = 0) throws {
        guard depth < 16 else {
            throw AssetImportError.structure(
                file: file, element: "include", reason: "includes nest more than 16 deep (a cycle?)")
        }
        var expanded: [XMLElement] = []
        for child in root.children {
            if child.name == "include" {
                guard let path = child.attributes["file"] else {
                    throw AssetImportError.missingAttribute(
                        file: file, element: "include(line \(child.line))", attribute: "file")
                }
                let url = base.appendingPathComponent(path)
                let included = try XMLTree.parse(contentsOf: url)
                try expand(
                    included, base: url.deletingLastPathComponent(), file: url.lastPathComponent, depth: depth + 1)
                // An included file has its own <mujoco> root whose children are spliced in.
                expanded += included.name == "mujoco" ? included.children : [included]
            } else {
                try expand(child, base: base, file: file, depth: depth + 1)
                expanded.append(child)
            }
        }
        root.children = expanded
    }

    /// Several sections of one kind (from includes) merged into the first.
    static func merged(_ root: XMLElement, _ name: String) -> XMLElement? {
        let sections = root.children(name)
        guard let first = sections.first else { return nil }
        for other in sections.dropFirst() { first.children += other.children }
        return first
    }
}

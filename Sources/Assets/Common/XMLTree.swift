// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// A parsed XML element: name, attributes, children, and its line for messages.
final class XMLElement {
    let name: String
    let attributes: [String: String]
    var children: [XMLElement] = []
    let line: Int
    /// Attribute names read by an importer; the rest are reported as ignored.
    var consumed = Set<String>()

    init(name: String, attributes: [String: String], line: Int) {
        self.name = name
        self.attributes = attributes
        self.line = line
    }

    func children(_ name: String) -> [XMLElement] { children.filter { $0.name == name } }
    func child(_ name: String) -> XMLElement? { children.first { $0.name == name } }

    /// An attribute's value, marking it read.
    func attribute(_ key: String) -> String? {
        consumed.insert(key)
        return attributes[key]
    }

    /// `name[@name='value']` for paths in messages.
    var label: String {
        if let n = attributes["name"] { return "\(name)[@name='\(n)']" }
        return "\(name)(line \(line))"
    }
}

/// Parses a whole document with Foundation's `XMLParser` (no external dependencies).
enum XMLTree {
    static func parse(_ data: Data, file: String) throws -> XMLElement {
        let delegate = Delegate()
        let parser = XMLParser(data: data)
        parser.delegate = delegate
        guard parser.parse(), let root = delegate.root else {
            let error = parser.parserError.map { ($0 as NSError).localizedDescription } ?? "no root element"
            throw AssetImportError.malformed(
                file: file, line: parser.lineNumber, column: parser.columnNumber, reason: error)
        }
        return root
    }

    static func parse(contentsOf url: URL) throws -> XMLElement {
        let data: Data
        do { data = try Data(contentsOf: url) } catch {
            throw AssetImportError.unreadableFile(path: url.path, reason: error.localizedDescription)
        }
        return try parse(data, file: url.lastPathComponent)
    }

    private final class Delegate: NSObject, XMLParserDelegate {
        var root: XMLElement?
        var stack: [XMLElement] = []

        func parser(
            _ parser: XMLParser, didStartElement name: String, namespaceURI: String?, qualifiedName: String?,
            attributes: [String: String]
        ) {
            let element = XMLElement(name: name, attributes: attributes, line: parser.lineNumber)
            if let parent = stack.last { parent.children.append(element) } else { root = element }
            stack.append(element)
        }

        func parser(_ parser: XMLParser, didEndElement name: String, namespaceURI: String?, qualifiedName: String?) {
            stack.removeLast()
        }
    }
}

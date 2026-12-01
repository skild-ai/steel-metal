// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// A value of a USDA attribute: numbers, tuples and arrays of them, strings and tokens.
indirect enum USDValue: Equatable {
    case number(Double)
    case string(String)
    case tuple([USDValue])
    case array([USDValue])
    case path(String)
    case none

    var number: Double? {
        switch self {
        case .number(let v): return v
        case .string(let s): return s == "true" ? 1 : s == "false" ? 0 : Double(s)
        default: return nil
        }
    }

    var numbers: [Double]? {
        switch self {
        case .tuple(let items), .array(let items):
            return items.compactMap(\.number).count == items.count ? items.compactMap(\.number) : nil
        case .number(let v): return [v]
        default: return nil
        }
    }

    var string: String? { if case .string(let s) = self { return s } else { return nil } }

    var items: [USDValue] {
        switch self {
        case .array(let items), .tuple(let items): return items
        default: return [self]
        }
    }
}

/// One prim of a USDA layer: `def Type "name" (metadata) { attributes, relationships, children }`.
final class USDPrim {
    let typeName: String
    let name: String
    let path: String
    var apiSchemas: [String] = []
    var attributes: [String: USDValue] = [:]
    var relationships: [String: [String]] = [:]
    var children: [USDPrim] = []
    /// Attribute names an importer read; the rest are reported.
    var consumed = Set<String>()
    let line: Int

    init(typeName: String, name: String, path: String, line: Int) {
        self.typeName = typeName
        self.name = name
        self.path = path
        self.line = line
    }

    func attribute(_ name: String) -> USDValue? {
        consumed.insert(name)
        return attributes[name]
    }

    func relationship(_ name: String) -> [String]? {
        consumed.insert(name)
        return relationships[name]
    }

    func has(_ schema: String) -> Bool { apiSchemas.contains { $0 == schema || $0.hasPrefix(schema + ":") } }
}

/// A USDA (text) layer: stage metadata and root prims. References, payloads, variants, sublayers
/// and class inheritance are not composed (the importer reports them).
struct USDALayer {
    var metadata: [String: USDValue] = [:]
    var roots: [USDPrim] = []
    /// Composition arcs and other metadata seen on prims, for the report: (prim path, key).
    var unsupportedMetadata: [(String, String)] = []
}

/// Tokenizes and parses USDA text into a prim tree.
struct USDAParser {
    enum Token: Equatable {
        case word(String)  // identifiers, numbers, type names, namespaced names
        case string(String)
        case asset(String)
        case path(String)
        case punct(Character)
    }

    let file: String
    var tokens: [(token: Token, line: Int)] = []
    var index = 0

    init(text: String, file: String) throws {
        self.file = file
        tokens = try Self.tokenize(text, file: file)
    }

    static func tokenize(_ text: String, file: String) throws -> [(token: Token, line: Int)] {
        var out: [(Token, Int)] = []
        let chars = Array(text)
        var i = 0, line = 1
        // The header line ("#usda 1.0") is not a comment for the format but carries no data here.
        guard text.hasPrefix("#usda") else {
            throw AssetImportError.malformed(
                file: file, line: 1, column: 1,
                reason: "a USDA layer starts with \"#usda 1.0\" (binary .usdc/.usdz files are not read)")
        }
        while i < chars.count {
            let c = chars[i]
            if c == "\n" {
                line += 1
                i += 1
                continue
            }
            if c.isWhitespace {
                i += 1
                continue
            }
            if c == "#" {
                while i < chars.count && chars[i] != "\n" { i += 1 }
                continue
            }
            if c == "\"" || c == "'" {
                // Triple-quoted strings span lines.
                let triple = i + 2 < chars.count && chars[i + 1] == c && chars[i + 2] == c
                let quote = triple ? String(repeating: c, count: 3) : String(c)
                i += quote.count
                var s = ""
                while i < chars.count {
                    if chars[i] == "\\" && i + 1 < chars.count {
                        s.append(chars[i + 1])
                        i += 2
                        continue
                    }
                    if String(chars[i..<min(i + quote.count, chars.count)]) == quote { break }
                    if chars[i] == "\n" { line += 1 }
                    s.append(chars[i])
                    i += 1
                }
                guard i < chars.count else {
                    throw AssetImportError.malformed(file: file, line: line, column: 1, reason: "unterminated string")
                }
                i += quote.count
                out.append((.string(s), line))
                continue
            }
            if c == "@" {
                var j = i + 1
                while j < chars.count && chars[j] != "@" { j += 1 }
                guard j < chars.count else {
                    throw AssetImportError.malformed(
                        file: file, line: line, column: 1, reason: "unterminated asset path")
                }
                out.append((.asset(String(chars[(i + 1)..<j])), line))
                i = j + 1
                continue
            }
            if c == "<" {
                var j = i + 1
                while j < chars.count && chars[j] != ">" { j += 1 }
                guard j < chars.count else {
                    throw AssetImportError.malformed(file: file, line: line, column: 1, reason: "unterminated path")
                }
                out.append((.path(String(chars[(i + 1)..<j])), line))
                i = j + 1
                continue
            }
            if "()[]{}=,;".contains(c) {
                out.append((.punct(c), line))
                i += 1
                continue
            }
            var j = i
            while j < chars.count, !chars[j].isWhitespace, !"()[]{}=,;\"'@<#".contains(chars[j]) { j += 1 }
            guard j > i else {
                throw AssetImportError.malformed(file: file, line: line, column: 1, reason: "unexpected character \(c)")
            }
            // Array types (`token[]`, `point3f[]`) are one word.
            if j + 1 < chars.count && chars[j] == "[" && chars[j + 1] == "]" { j += 2 }
            out.append((.word(String(chars[i..<j])), line))
            i = j
        }
        return out
    }

    var line: Int { index < tokens.count ? tokens[index].line : (tokens.last?.line ?? 1) }
    var peek: Token? { index < tokens.count ? tokens[index].token : nil }

    mutating func next() throws -> Token {
        guard index < tokens.count else { throw error("unexpected end of file") }
        defer { index += 1 }
        return tokens[index].token
    }

    func error(_ reason: String) -> AssetImportError { .malformed(file: file, line: line, column: 1, reason: reason) }

    mutating func expect(_ c: Character) throws {
        let t = try next()
        guard t == .punct(c) else { throw error("expected \"\(c)\", found \(t)") }
    }

    // MARK: grammar

    mutating func parse() throws -> USDALayer {
        var layer = USDALayer()
        if peek == .punct("(") { layer.metadata = try metadata(path: "/", layer: &layer) }
        while peek != nil { if let prim = try prim(parent: "", layer: &layer) { layer.roots.append(prim) } }
        return layer
    }

    /// `( key = value ... )`, with `prepend|append|add|delete` list ops.
    mutating func metadata(path: String, layer: inout USDALayer) throws -> [String: USDValue] {
        try expect("(")
        var out: [String: USDValue] = [:]
        while peek != .punct(")") {
            if peek == .punct(";") || peek == .punct(",") {
                index += 1
                continue
            }
            if case .string(let doc)? = peek {
                out["doc"] = .string(doc)
                index += 1
                continue
            }
            guard case .word(var key) = try next() else { throw error("expected a metadata key") }
            if ["prepend", "append", "add", "delete", "reorder"].contains(key), case .word(let real)? = peek {
                index += 1
                key = real
            }
            if peek == .punct("=") {
                index += 1
                out[key] = try value()
            } else if peek == .punct("(") {
                _ = try metadata(path: path, layer: &layer)  // nested dictionaries (customData)
            }
        }
        try expect(")")
        return out
    }

    mutating func prim(parent: String, layer: inout USDALayer) throws -> USDPrim? {
        let startLine = line
        guard case .word(let specifier) = try next() else { throw error("expected def, over or class") }
        guard ["def", "over", "class"].contains(specifier) else {
            throw error("expected def, over or class, found \(specifier)")
        }
        var typeName = ""
        if case .word(let t)? = peek {
            typeName = t
            index += 1
        }
        guard case .string(let name) = try next() else { throw error("expected the prim's name") }
        let path = parent + "/" + name
        let prim = USDPrim(typeName: typeName, name: name, path: path, line: startLine)
        if peek == .punct("(") {
            let meta = try metadata(path: path, layer: &layer)
            for (key, value) in meta {
                if key == "apiSchemas" {
                    prim.apiSchemas = value.items.compactMap(\.string)
                } else if ["references", "payload", "inherits", "specializes", "variants", "variantSets"].contains(key)
                {
                    layer.unsupportedMetadata.append((path, key))
                }
            }
        }
        try expect("{")
        while peek != .punct("}") {
            guard let t = peek else { throw error("unterminated prim \(path)") }
            if case .word(let w) = t, ["def", "over", "class"].contains(w) {
                if let child = try self.prim(parent: path, layer: &layer) { prim.children.append(child) }
                continue
            }
            if case .word("variantSet") = t { throw error("variant sets are not read (\(path))") }
            try property(of: prim)
        }
        try expect("}")
        // `class` prims are abstract and `over` prims only modify others: neither defines geometry.
        return specifier == "def" ? prim : nil
    }

    /// `[custom] [uniform] type name = value [(metadata)]` or `rel name = target(s)`.
    mutating func property(of prim: USDPrim) throws {
        var words: [String] = []
        while case .word(let w)? = peek {
            words.append(w)
            index += 1
        }
        guard let name = words.last else { throw error("expected a property in \(prim.path)") }
        let isRelationship = words.contains("rel")
        var value = USDValue.none
        if peek == .punct("=") {
            index += 1
            value = try self.value()
        }
        if peek == .punct("(") {
            var scratch = USDALayer()
            _ = try metadata(path: prim.path, layer: &scratch)
        }
        if isRelationship {
            prim.relationships[name] = value.items.compactMap {
                if case .path(let p) = $0 { return p } else { return nil }
            }
        } else {
            // `name.timeSamples`, `name.connect`: the default value only.
            if name.hasSuffix(".timeSamples") || name.hasSuffix(".connect") { return }
            prim.attributes[name] = value
        }
    }

    mutating func value() throws -> USDValue {
        let t = try next()
        switch t {
        case .punct("("):
            var items: [USDValue] = []
            while peek != .punct(")") {
                if peek == .punct(",") {
                    index += 1
                    continue
                }
                items.append(try value())
            }
            index += 1
            return .tuple(items)
        case .punct("["):
            var items: [USDValue] = []
            while peek != .punct("]") {
                if peek == .punct(",") {
                    index += 1
                    continue
                }
                items.append(try value())
            }
            index += 1
            return .array(items)
        case .punct("{"):
            // Dictionaries (customData values): skipped.
            var depth = 1
            while depth > 0 {
                let n = try next()
                if n == .punct("{") { depth += 1 } else if n == .punct("}") { depth -= 1 }
            }
            return .none
        case .string(let s), .asset(let s): return .string(s)
        case .path(let p): return .path(p)
        case .word(let w):
            if let v = Double(w) { return .number(v) }
            if w == "None" { return .none }
            return .string(w)
        default:
            throw error("unexpected \(t) in a value")
        }
    }
}

import Foundation

/// A JSON reader whose numbers are correctly rounded doubles.
///
/// Foundation's JSON parsing rounds some decimal numbers to a neighbouring double, which moves
/// values derived from them by a bit; scene packing has to be exact.
struct SceneJSONParser {
    private let bytes: [UInt8]
    private var position = 0

    static func parse(_ data: Data) throws -> Any {
        var parser = SceneJSONParser(bytes: [UInt8](data))
        let value = try parser.value()
        parser.skipSpace()
        guard parser.position == parser.bytes.count else { throw parser.failure("text after the document") }
        return value
    }

    private init(bytes: [UInt8]) { self.bytes = bytes }

    private func failure(_ what: String) -> ColoredSceneError { .malformed("JSON: \(what) at byte \(position)") }

    private mutating func skipSpace() {
        while position < bytes.count, [0x20, 0x09, 0x0a, 0x0d].contains(bytes[position]) { position += 1 }
    }

    private mutating func expect(_ byte: UInt8) throws {
        skipSpace()
        guard position < bytes.count, bytes[position] == byte else { throw failure("expected '\(Character(UnicodeScalar(byte)))'") }
        position += 1
    }

    private mutating func literal(_ text: String, _ result: Any) throws -> Any {
        guard bytes[position...].starts(with: Array(text.utf8)) else { throw failure("unknown literal") }
        position += text.utf8.count
        return result
    }

    private mutating func value() throws -> Any {
        skipSpace()
        guard position < bytes.count else { throw failure("unexpected end") }
        switch bytes[position] {
        case UInt8(ascii: "{"):
            position += 1
            var object: [String: Any] = [:]
            skipSpace()
            if position < bytes.count, bytes[position] == UInt8(ascii: "}") { position += 1; return object }
            while true {
                skipSpace()
                let key = try string()
                try expect(UInt8(ascii: ":"))
                object[key] = try value()
                skipSpace()
                guard position < bytes.count else { throw failure("unterminated object") }
                if bytes[position] == UInt8(ascii: ",") { position += 1; continue }
                try expect(UInt8(ascii: "}"))
                return object
            }
        case UInt8(ascii: "["):
            position += 1
            var array: [Any] = []
            skipSpace()
            if position < bytes.count, bytes[position] == UInt8(ascii: "]") { position += 1; return array }
            while true {
                array.append(try value())
                skipSpace()
                guard position < bytes.count else { throw failure("unterminated array") }
                if bytes[position] == UInt8(ascii: ",") { position += 1; continue }
                try expect(UInt8(ascii: "]"))
                return array
            }
        case UInt8(ascii: "\""): return try string()
        case UInt8(ascii: "t"): return try literal("true", NSNumber(value: true))
        case UInt8(ascii: "f"): return try literal("false", NSNumber(value: false))
        case UInt8(ascii: "n"): return try literal("null", NSNull())
        default: return try number()
        }
    }

    private mutating func number() throws -> Any {
        let start = position
        while position < bytes.count, "+-0123456789.eE".utf8.contains(bytes[position]) { position += 1 }
        guard let text = String(bytes: bytes[start..<position], encoding: .utf8), let number = Double(text) else { throw failure("not a number") }
        return NSNumber(value: number)
    }

    private mutating func string() throws -> String {
        guard position < bytes.count, bytes[position] == UInt8(ascii: "\"") else { throw failure("expected a string") }
        position += 1
        var scalars = String.UnicodeScalarView()
        var raw: [UInt8] = []
        func flush() { scalars.append(contentsOf: String(decoding: raw, as: UTF8.self).unicodeScalars); raw.removeAll(keepingCapacity: true) }
        while position < bytes.count {
            let byte = bytes[position]
            position += 1
            if byte == UInt8(ascii: "\"") { flush(); return String(scalars) }
            guard byte == UInt8(ascii: "\\") else { raw.append(byte); continue }
            guard position < bytes.count else { break }
            let escape = bytes[position]
            position += 1
            switch escape {
            case UInt8(ascii: "n"): raw.append(0x0a)
            case UInt8(ascii: "t"): raw.append(0x09)
            case UInt8(ascii: "r"): raw.append(0x0d)
            case UInt8(ascii: "b"): raw.append(0x08)
            case UInt8(ascii: "f"): raw.append(0x0c)
            case UInt8(ascii: "u"):
                guard position + 4 <= bytes.count, let hex = String(bytes: bytes[position..<position + 4], encoding: .utf8), let code = UInt32(hex, radix: 16),
                      let scalar = UnicodeScalar(code) else { throw failure("unsupported \\u escape") }
                position += 4
                flush()
                scalars.append(scalar)
            default: raw.append(escape)
            }
        }
        throw failure("unterminated string")
    }
}

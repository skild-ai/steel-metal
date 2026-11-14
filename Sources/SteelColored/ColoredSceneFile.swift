import Foundation

public enum ColoredSceneError: Error, CustomStringConvertible {
    case unreadable(URL, String)
    case malformed(String)
    case unsupported(String)

    public var description: String {
        switch self {
        case .unreadable(let url, let reason): return "cannot read \(url.path): \(reason)"
        case .malformed(let what): return "malformed scene: \(what)"
        case .unsupported(let what): return "the colored backend does not support \(what)"
        }
    }
}

/// A value of a scene description, read the way the scene format is written: a missing key or
/// index is an absent value, not an error, and the reader decides what absence means.
struct SceneValue {
    let raw: Any?

    subscript(key: String) -> SceneValue { SceneValue(raw: (raw as? [String: Any])?[key]) }
    subscript(index: Int) -> SceneValue {
        guard let array = raw as? [Any], array.indices.contains(index) else { return SceneValue(raw: nil) }
        return SceneValue(raw: array[index])
    }

    var isAbsent: Bool { raw == nil || raw is NSNull }
    var number: Double? { (raw as? NSNumber)?.doubleValue }
    var string: String? { raw as? String }
    var count: Int { (raw as? [Any])?.count ?? 0 }
    var elements: [SceneValue] { (raw as? [Any])?.map { SceneValue(raw: $0) } ?? [] }
    var numbers: [Double] { (raw as? [Any])?.map { ($0 as? NSNumber)?.doubleValue ?? .nan } ?? [] }

    /// Whether an option is switched on: present, and not false, zero or empty text.
    var isOn: Bool {
        if isAbsent { return false }
        if let text = raw as? String { return !text.isEmpty }
        if let number = raw as? NSNumber { return number.doubleValue != 0 }
        return true
    }

    func number(or fallback: Double) -> Double { isAbsent ? fallback : (number ?? .nan) }
}

/// A scene folder: `scene.json` describing the bodies, joints and shapes, and `scene.bin` holding
/// the arrays the description refers to by byte offset and element count.
struct ColoredSceneFile {
    let name: String
    let root: SceneValue
    let binary: Data

    init(folder: URL) throws {
        name = folder.lastPathComponent
        let description = folder.appendingPathComponent("scene.json"), arrays = folder.appendingPathComponent("scene.bin")
        do {
            root = SceneValue(raw: try SceneJSONParser.parse(Data(contentsOf: description)))
        } catch let error as ColoredSceneError {
            throw error
        } catch {
            throw ColoredSceneError.unreadable(description, "\(error.localizedDescription)")
        }
        do {
            binary = try Data(contentsOf: arrays)
        } catch {
            throw ColoredSceneError.unreadable(arrays, "\(error.localizedDescription)")
        }
    }

    private func range(_ reference: SceneValue, elementSize: Int) throws -> (offset: Int, count: Int) {
        guard let offset = reference["off"].number, let count = reference["n"].number else {
            throw ColoredSceneError.malformed("an array reference without off and n")
        }
        guard offset >= 0, count >= 0, Int(offset) + Int(count) * elementSize <= binary.count else {
            throw ColoredSceneError.malformed("an array reference past the end of scene.bin")
        }
        return (Int(offset), Int(count))
    }

    func floats(_ reference: SceneValue) throws -> [Float] {
        let (offset, count) = try range(reference, elementSize: 4)
        return binary.withUnsafeBytes { bytes in (0..<count).map { bytes.loadUnaligned(fromByteOffset: offset + $0 * 4, as: Float.self) } }
    }

    func words(_ reference: SceneValue) throws -> [UInt32] {
        let (offset, count) = try range(reference, elementSize: 4)
        return binary.withUnsafeBytes { bytes in (0..<count).map { bytes.loadUnaligned(fromByteOffset: offset + $0 * 4, as: UInt32.self) } }
    }
}

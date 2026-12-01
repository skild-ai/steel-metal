// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// A binary blob of little-endian 4-byte elements (`scene.bin`, or a shared visual mesh file), read
/// through `BinRange`s with bounds checks.
public struct SceneBinary: Sendable {
    /// The file name used in errors (relative to the scene folder).
    public let name: String
    public let data: Data

    public init(name: String, data: Data) {
        self.name = name
        self.data = data
    }

    public var byteCount: Int { data.count }

    /// Throws unless `range` is 4-byte aligned and lies inside the file.
    public func check(_ range: BinRange, field: String) throws {
        guard range.off >= 0, range.n >= 0 else {
            throw SteelSceneError(
                .invalidValue, file: "scene.json", field: field,
                "binary range has a negative offset or count (off \(range.off), n \(range.n))")
        }
        guard range.off % 4 == 0 else {
            throw SteelSceneError(
                .binaryMisaligned, file: name, field: field,
                "byte offset \(range.off) is not a multiple of 4")
        }
        let (bytes, overflow) = range.n.multipliedReportingOverflow(by: 4)
        guard !overflow, range.off <= data.count, bytes <= data.count - range.off else {
            throw SteelSceneError(
                .binaryOutOfBounds, file: name, field: field,
                "\(range.n) elements of 4 bytes at byte \(range.off) end past the file's \(data.count) bytes")
        }
    }

    /// The float32 elements of `range`.
    public func floats(_ range: BinRange, field: String) throws -> [Float] {
        try check(range, field: field)
        return read(byteOffset: range.off, count: range.n) { Float(bitPattern: $0) }
    }

    /// The uint32 elements of `range`.
    public func uints(_ range: BinRange, field: String) throws -> [UInt32] {
        try check(range, field: field)
        return read(byteOffset: range.off, count: range.n) { $0 }
    }

    /// `count` little-endian 32-bit words from a byte offset (bounds already checked).
    func read<T>(byteOffset: Int, count: Int, _ convert: (UInt32) -> T) -> [T] {
        data.withUnsafeBytes { raw in
            (0..<count).map { i in
                convert(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: byteOffset + 4 * i, as: UInt32.self)))
            }
        }
    }

    /// `count` little-endian 16-bit words from a byte offset (bounds already checked).
    func readU16(byteOffset: Int, count: Int) -> [UInt16] {
        data.withUnsafeBytes { raw in
            (0..<count).map { i in
                UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: byteOffset + 2 * i, as: UInt16.self))
            }
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// What the solvers and the contact producer allocate on the GPU, by name: the bytes of every
/// buffer made since the process started. A tool prints it to show where a batch's memory goes
/// (`steel-bench --memory`); nothing reads it to decide anything.
public enum BufferLedger {
    public struct Entry: Sendable, Equatable {
        public let name: String
        public let virtualBytes: Int
        public let residentBytes: Int

        public init(name: String, virtualBytes: Int, residentBytes: Int) {
            self.name = name
            self.virtualBytes = virtualBytes
            self.residentBytes = residentBytes
        }
    }

    private struct Totals {
        var virtualBytes: Int = 0
        var residentBytes: Int = 0
    }

    private static let lock = NSLock()
    private static var totalsByName: [String: Totals] = [:]

    /// Record a dense buffer allocation where virtual and resident bytes are equal.
    public static func record(_ name: String, bytes: Int) {
        record(name, virtualBytes: bytes, residentBytes: bytes)
    }

    /// Record a buffer allocation with distinct virtual reservation and physical resident bytes
    /// (for example, a placement sparse buffer).
    public static func record(_ name: String, virtualBytes: Int, residentBytes: Int) {
        lock.lock()
        var current = totalsByName[name, default: Totals()]
        current.virtualBytes += virtualBytes
        current.residentBytes += residentBytes
        totalsByName[name] = current
        lock.unlock()
    }

    /// Adjust the live physical resident byte count for an existing named allocation
    /// (called when a sparse buffer maps or unmaps heap pages).
    public static func adjustResident(_ name: String, delta: Int) {
        guard delta != 0 else { return }
        lock.lock()
        var current = totalsByName[name, default: Totals()]
        current.residentBytes = max(0, current.residentBytes + delta)
        totalsByName[name] = current
        lock.unlock()
    }

    /// The largest resident allocations first.
    public static var entries: [(name: String, bytes: Int)] {
        detailedEntries.map { ($0.name, $0.residentBytes) }
    }

    /// Detailed virtual and resident allocations, largest resident first.
    public static var detailedEntries: [Entry] {
        lock.lock()
        defer { lock.unlock() }
        return totalsByName.map {
            Entry(name: $0.key, virtualBytes: $0.value.virtualBytes, residentBytes: $0.value.residentBytes)
        }.sorted {
            if $0.residentBytes != $1.residentBytes { return $0.residentBytes > $1.residentBytes }
            if $0.virtualBytes != $1.virtualBytes { return $0.virtualBytes > $1.virtualBytes }
            return $0.name < $1.name
        }
    }
}

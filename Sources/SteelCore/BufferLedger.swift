// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// What the solvers and the contact producer allocate on the GPU, by name: the bytes of every
/// buffer made since the process started. A tool prints it to show where a batch's memory goes
/// (`steel-bench --memory`); nothing reads it to decide anything.
public enum BufferLedger {
    private static let lock = NSLock()
    private static var bytesByName: [String: Int] = [:]

    public static func record(_ name: String, bytes: Int) {
        lock.lock()
        bytesByName[name, default: 0] += bytes
        lock.unlock()
    }

    /// The largest allocations first.
    public static var entries: [(name: String, bytes: Int)] {
        lock.lock()
        defer { lock.unlock() }
        return bytesByName.map { ($0.key, $0.value) }.sorted { $0.bytes > $1.bytes }
    }
}

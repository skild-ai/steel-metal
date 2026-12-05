// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal

fileprivate struct ScratchKey: Hashable {
    let bytes: Int
    let storage: MTLStorageMode
}

/// The reverse cursor pipelines two commands. Retain scratch for both.
/// Concurrent commands acquire independent storage, even on different queues.
final class SteelBackwardWorkspacePool: @unchecked Sendable {
    private let lock = NSLock()
    private var available: [[ScratchKey: [MTLBuffer]]] = []

    func acquire(until command: MTLCommandBuffer) -> SteelBackwardWorkspace {
        lock.lock()
        let workspace = SteelBackwardWorkspace(available: available.popLast() ?? [:])
        lock.unlock()
        command.addCompletedHandler { [weak self] _ in
            guard let self else { return }
            self.lock.lock()
            if self.available.count < 2 { self.available.append(workspace.used) }
            self.lock.unlock()
        }
        return workspace
    }
}

/// Allocations are made by one encoder. Its completed command hands ownership
/// back to the pool. Only buffers used at the current batch size are retained.
final class SteelBackwardWorkspace: @unchecked Sendable {
    private var available: [ScratchKey: [MTLBuffer]]
    fileprivate private(set) var used: [ScratchKey: [MTLBuffer]] = [:]
    fileprivate init(available: [ScratchKey: [MTLBuffer]]) { self.available = available }

    func buffer(_ device: MTLDevice, bytes: Int, storage: MTLStorageMode = .shared) throws -> MTLBuffer {
        let key = ScratchKey(bytes: bytes, storage: storage)
        guard bytes <= device.maxBufferLength,
            let value = available[key]?.popLast()
                ?? device.makeBuffer(
                    length: bytes, options: storage == .private ? .storageModePrivate : .storageModeShared)
        else { throw SteelMetalRunError.scratchAllocationFailed(name: "step pullback", bytes: bytes) }
        used[key, default: []].append(value)
        return value
    }
}

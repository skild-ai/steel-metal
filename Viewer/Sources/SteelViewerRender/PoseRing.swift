// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Triple buffering of body poses between one writer (the simulation thread) and one reader (the
/// main thread, which draws them).
///
/// The writer fills a slot that is neither the latest published nor the one being read, then
/// publishes it; the reader takes the latest published slot and keeps it until it takes the next.
/// Neither side ever waits for the other, and a slot is never written while it is read. The
/// renderer copies the poses at encode time, so the reader may let go of a slot once it has drawn.
public final class PoseRing: @unchecked Sendable {
    public let slots: [PoseBuffers]
    private let lock = NSLock()
    private var latest: Int?
    private var reading: Int?
    private var writing: Int?
    /// Counts publications; the reader uses it to notice new poses.
    private var published: UInt64 = 0

    /// Three slots shaped like `scene`'s poses; nothing is published yet.
    @MainActor
    public init(scene: RenderScene) throws {
        slots = try (0..<3).map { _ in
            try PoseBuffers(
                device: scene.scene.renderDevice, worlds: scene.worlds,
                bodiesPerWorld: scene.visuals.bodiesPerWorld, posesPerWorld: scene.renderBodiesPerWorld)
        }
    }

    /// The writer's slot: never the latest published one nor the one being read.
    public func beginWrite() -> PoseBuffers {
        lock.withLock {
            precondition(writing == nil, "one write at a time")
            let index = slots.indices.first { $0 != latest && $0 != reading }!
            writing = index
            return slots[index]
        }
    }

    /// Publishes the slot from `beginWrite` as the latest poses.
    public func endWrite() {
        lock.withLock {
            guard let index = writing else { preconditionFailure("endWrite without beginWrite") }
            writing = nil
            latest = index
            published &+= 1
        }
    }

    /// Gives up the slot from `beginWrite` without publishing it.
    public func cancelWrite() {
        lock.withLock { writing = nil }
    }

    /// The latest published poses and their publication count, which the reader holds from now on
    /// (releasing the slot it held before); nil when nothing newer than `after` was published.
    public func takeLatest(after: UInt64) -> (poses: PoseBuffers, publication: UInt64)? {
        lock.withLock {
            guard let index = latest, published != after else { return nil }
            reading = index
            return (slots[index], published)
        }
    }

    /// The slot the reader holds, if any (for picking what is on screen).
    public var current: PoseBuffers? {
        lock.withLock { reading.map { slots[$0] } }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd

/// Backend-neutral state of one authored rigid body. Physics backends publish
/// this type; renderers and collision producers consume it without importing
/// a solver-specific state container.
public struct BodyPoseRecord: Sendable {
    public var body: Int
    public var position: F3
    public var rotation: Quat
    public var linearVelocity: F3
    public var angularVelocity: F3

    public init(
        body: Int, position: F3, rotation: Quat,
        linearVelocity: F3 = .zero,
        angularVelocity: F3 = .zero
    ) {
        self.body = body
        self.position = position
        self.rotation = rotation
        self.linearVelocity = linearVelocity
        self.angularVelocity = angularVelocity
    }
}

/// A complete or sparse pose publication. `body` is the authored scene-body
/// index, so backend-internal reordering never leaks into the renderer.
public struct BodyPoseStream: Sendable {
    public var records: [BodyPoseRecord]

    public init(records: [BodyPoseRecord] = []) {
        self.records = records
    }
}

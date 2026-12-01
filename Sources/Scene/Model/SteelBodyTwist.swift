// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Utils

/// Backend-neutral rigid state reconstructed from reduced coordinates.
/// Linear and angular velocity at the body's centre of mass, in world axes.
public struct SteelBodyTwist: Sendable, Equatable {
    public var linear, angular: F3
    public init(linear: F3, angular: F3) { self.linear = linear; self.angular = angular }
}

public struct SteelBodyState: Sendable {
    public let pose: Transform
    public let linearVelocity: F3
    public let angularVelocity: F3

    public init(
        pose: Transform, linearVelocity: F3,
        angularVelocity: F3
    ) {
        self.pose = pose
        self.linearVelocity = linearVelocity
        self.angularVelocity = angularVelocity
    }
}

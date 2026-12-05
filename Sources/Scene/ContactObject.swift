// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/// The rigid object whose colliders share a live material override. A named fixed object may
/// comprise several world-attached hulls. An unnamed fixed collider stands on its own.
public enum ContactObject: Hashable, Sendable {
    case body(Int)
    case fixedObject(String)
    case fixedShape(Int)

    public init?(body: Int?, object: String?, shapeIndex: Int?) {
        if let body, body >= 0 { self = .body(body) }
        else if let object { self = .fixedObject(object) }
        else if let shapeIndex { self = .fixedShape(shapeIndex) }
        else { return nil }
    }
}

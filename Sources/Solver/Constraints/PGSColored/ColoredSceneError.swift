// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene

/// A scene the colored step cannot run.
public enum ColoredSceneError: Error, CustomStringConvertible {
    case unsupported(String)
    case invalid(String)

    public var description: String {
        switch self {
        case .unsupported(let what): return "the colored step does not support \(what)"
        case .invalid(let what): return "invalid colored scene: \(what)"
        }
    }
}

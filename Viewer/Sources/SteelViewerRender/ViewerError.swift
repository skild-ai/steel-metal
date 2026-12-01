// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/// Why the viewer cannot load, simulate or draw something.
public enum ViewerError: Error, Equatable, CustomStringConvertible {
    /// The command line or a configuration is invalid.
    case invalidArgument(String)
    /// A demo or scene folder cannot be loaded or compiled.
    case load(String)
    /// The solver could not be created or a step failed; the session stops until it is reset.
    case simulation(String)
    /// Metal or the renderer failed.
    case rendering(String)

    public var description: String {
        switch self {
        case .invalidArgument(let message): return message
        case .load(let message): return "cannot load: \(message)"
        case .simulation(let message): return "simulation failed: \(message)"
        case .rendering(let message): return "rendering failed: \(message)"
        }
    }
}

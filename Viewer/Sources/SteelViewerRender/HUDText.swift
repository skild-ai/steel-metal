// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// The heads-up display's text, kept apart from the view so it can be tested.
public enum HUDText {
    /// Simulation clock and measured work per frame.
    public static func lines(_ status: PlayerStatus) -> [String] {
        var lines = ["Frame \(status.frame) · " + String(format: "%.2f s", status.time)]
        var work: [String] = []
        if let sim = status.millisecondsPerFrame {
            work.append(String(format: "Sim %.1f ms", sim))
        }
        if let render = status.renderMilliseconds { work.append(String(format: "Render %.1f ms", render)) }
        if !work.isEmpty { lines.append(work.joined(separator: " · ")) }
        return lines
    }

    /// Instructions for pulling bodies with the mouse spring.
    public static let pullHint = "Drag an object to pull it; scroll while dragging to change depth."

    /// `1x`, `0.25x`.
    public static func speedLabel(_ speed: Double) -> String {
        speed < 1 ? "\(speed.formatted())x" : "\(Int(speed.rounded()))x"
    }
}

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

    /// Instructions for interactive keyboard arm control.
    public static func armControlHint(_ arm: ArmControlStatus) -> String {
        var parts = ["WASD/QE move"]
        if arm.hasGripper { parts.append("F/R squeeze/open (G toggle)") }
        parts.append("IJKL/UO orient")
        parts.append("Shift slow")
        if arm.armCount > 1 { parts.append("Tab next arm") }
        return "Arm: " + parts.joined(separator: " · ")
    }

    /// Compact live target readout once the user starts driving an arm.
    public static func armControlLine(_ arm: ArmControlStatus) -> String {
        let label = arm.armCount > 1 ? "\(arm.armName) (\(arm.armIndex + 1)/\(arm.armCount))" : arm.armName
        let p = arm.targetPosition
        var text = String(format: "%@ · EE (%.2f, %.2f, %.2f)", label, p.x, p.y, p.z)
        if arm.hasGripper {
            text += String(format: " · Grip %.0f%%", arm.gripperClosure * 100)
        }
        return text
    }

    /// `1x`, `0.25x`.
    public static func speedLabel(_ speed: Double) -> String {
        speed < 1 ? "\(speed.formatted())x" : "\(Int(speed.rounded()))x"
    }
}

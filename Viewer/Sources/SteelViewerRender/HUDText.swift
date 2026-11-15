import Foundation

/// The heads-up display's text, kept apart from the view so it can be tested.
public enum HUDText {
    /// Lines for the HUD: what runs where, the clock, and the work per frame: solver time (with
    /// its substeps as detail), render time (CPU encoding plus GPU), their sum, and "behind real
    /// time" when the simulation does not keep up. No interval that includes waiting for the
    /// display is shown.
    public static func lines(_ status: PlayerStatus) -> [String] {
        var lines = [
            "\(status.title)  ·  \(status.backend)" + (status.worlds > 1 ? "  ·  \(status.worlds) worlds" : "")
        ]
        if let path = status.solverPath { lines.append("solver: " + path) }
        lines.append(
            String(format: "t %.2f s  ·  frame %d", status.time, status.frame)
                + (status.isPlaying ? "" : "  ·  paused"))
        var work: [String] = []
        if let sim = status.millisecondsPerFrame {
            var text = String(format: "sim %.1f ms", sim)
            if let substeps = status.substeps, substeps > 1 { text += " (\(substeps) substeps)" }
            work.append(text)
        }
        if let render = status.renderMilliseconds { work.append(String(format: "render %.1f ms", render)) }
        if let sim = status.millisecondsPerFrame, let render = status.renderMilliseconds {
            work.append(String(format: "total %.1f ms", sim + render))
        }
        if status.isBehindRealTime { work.append("behind real time") }
        if !work.isEmpty { lines.append(work.joined(separator: "  ·  ")) }
        if let path = status.renderPath { lines.append("render: " + path) }
        lines += status.notices
        if !status.notes.isEmpty {
            lines.append(
                status.notes.count == 1
                    ? "1 note from loading (see Settings)" : "\(status.notes.count) notes from loading (see Settings)")
        }
        return lines
    }

    /// Shown below the lines while the mouse spring can pull a body (the WebGPU viewer's words).
    public static let pullHint = "Drag an object to pull it; scroll while dragging to change depth."

    /// `1x`, `0.25x`.
    public static func speedLabel(_ speed: Double) -> String {
        speed < 1 ? "\(speed.formatted())x" : "\(Int(speed.rounded()))x"
    }
}

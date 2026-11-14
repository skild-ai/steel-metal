import Foundation

/// The heads-up display's text, kept apart from the view so it can be tested.
public enum HUDText {
    /// Lines for the HUD: what runs where, the clock, and the solver's speed.
    public static func lines(_ status: PlayerStatus) -> [String] {
        var lines = ["\(status.title)  ·  \(status.backend)" + (status.worlds > 1 ? "  ·  \(status.worlds) worlds" : "")]
        lines.append(String(format: "t %.2f s  ·  frame %d", status.time, status.frame)
                     + (status.isPlaying ? "" : "  ·  paused"))
        var timing: [String] = []
        if let ms = status.millisecondsPerStep { timing.append(String(format: "%.2f ms/step", ms)) }
        if let gpu = status.gpuMillisecondsPerStep { timing.append(String(format: "GPU %.2f ms/step", gpu)) }
        if let rtf = status.realTimeFactor { timing.append(String(format: "%.1fx real time", rtf)) }
        if !timing.isEmpty { lines.append(timing.joined(separator: "  ·  ")) }
        return lines
    }
}

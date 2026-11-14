import Foundation

/// The heads-up display's text, kept apart from the view so it can be tested.
public enum HUDText {
    /// Lines for the HUD: what runs where, the clock, the solver's cost per frame, and how the
    /// simulation and the display keep up with real time.
    public static func lines(_ status: PlayerStatus) -> [String] {
        var lines = ["\(status.title)  ·  \(status.backend)" + (status.worlds > 1 ? "  ·  \(status.worlds) worlds" : "")]
        lines.append(String(format: "t %.2f s  ·  frame %d", status.time, status.frame)
                     + (status.isPlaying ? "" : "  ·  paused"))
        var solver: [String] = []
        if let ms = status.millisecondsPerFrame {
            var text = String(format: "sim %.1f ms/frame", ms)
            if let substeps = status.substeps, substeps > 1 {
                text += String(format: " (%d × %.2f ms)", substeps, ms / Double(substeps))
            }
            solver.append(text)
        }
        if let gpu = status.gpuMillisecondsPerFrame { solver.append(String(format: "GPU %.1f ms", gpu)) }
        if let capacity = status.capacityFactor { solver.append(String(format: "could run at %.1fx", capacity)) }
        if !solver.isEmpty { lines.append(solver.joined(separator: "  ·  ")) }
        var pacing: [String] = []
        if status.isPlaying, let rtf = status.realTimeFactor {
            var text = String(format: "%.2fx real time", rtf)
            if status.isBehindRealTime { text += ", behind real time (\(speedLabel(status.speed)) requested)" }
            pacing.append(text)
        }
        if let fps = status.framesPerSecond { pacing.append(String(format: "%.0f fps", fps)) }
        if let render = status.renderMilliseconds { pacing.append(String(format: "render %.1f ms", render)) }
        if !pacing.isEmpty { lines.append(pacing.joined(separator: "  ·  ")) }
        if !status.notes.isEmpty {
            lines.append(status.notes.count == 1 ? "1 note from loading (see Settings)" : "\(status.notes.count) notes from loading (see Settings)")
        }
        return lines
    }

    /// `1x`, `0.25x`.
    public static func speedLabel(_ speed: Double) -> String {
        speed < 1 ? "\(speed.formatted())x" : "\(Int(speed.rounded()))x"
    }
}

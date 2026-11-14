import Metal

/// Labels for GPU captures (`MTLCaptureManager`): when enabled, every solver step pushes a debug
/// group per stage (dynamics, contacts, row assembly, response, warm start, position solve,
/// warm persistence, velocity solve, integration) and the resident loop labels its command
/// buffers and encoders. Off by default: the groups cost host encoding time.
public enum SteelGPUDebugLabels {
    nonisolated(unsafe) public static var enabled = false
}

/// Benchmark switches that restore earlier schedules for A/B comparison (steel-bench
/// `--legacy-schedule`). Production code never changes them.
public enum SteelScheduleOverrides {
    /// Run device-colored sweeps of small batches as one threadgroup per sweep (default) or as
    /// one indirect launch per color slot (the earlier schedule).
    nonisolated(unsafe) public static var fusedColoredSweeps = true
}

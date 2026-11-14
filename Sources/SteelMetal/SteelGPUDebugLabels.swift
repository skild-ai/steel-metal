import Metal

/// Labels for GPU captures (`MTLCaptureManager`): when enabled, every solver step pushes a debug
/// group per stage (dynamics, contacts, row assembly, response, warm start, position solve,
/// warm persistence, velocity solve, integration) and the resident loop labels its command
/// buffers and encoders. Off by default: the groups cost host encoding time.
public enum SteelGPUDebugLabels {
    nonisolated(unsafe) public static var enabled = false
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Diagnostics for a window run: close after a fixed time (for `xctrace record --launch`), and
/// capture a few steady-state frames into a `.gputrace` document for Xcode's GPU debugger.
public struct WindowOptions: Equatable, Sendable {
    /// Close the window after this many seconds.
    public var quitAfter: Double?
    /// Write a GPU trace of `captureFrames` frames here (the process must run with
    /// `METAL_CAPTURE_ENABLED=1`; steel-viewer sets it itself).
    public var gpuTrace: URL?
    public var captureFrames = 1
    /// Seconds to wait before capturing, so shaders are compiled and the simulation is running.
    public var captureDelay = 3.0

    public init(quitAfter: Double? = nil, gpuTrace: URL? = nil, captureFrames: Int = 1) {
        self.quitAfter = quitAfter
        self.gpuTrace = gpuTrace
        self.captureFrames = captureFrames
    }
}

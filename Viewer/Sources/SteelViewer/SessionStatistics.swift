// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation

/// Timing of a session's recent frames, smoothed exponentially. Stepping only: drawing, waiting
/// for the display and pacing are excluded (the player measures those).
public struct SessionStatistics: Sendable {
    public private(set) var frames = 0
    /// Solver substeps per frame of the last recorded frame.
    public private(set) var substeps = 1
    /// Wall-clock milliseconds to step one frame (all substeps, all worlds together).
    public private(set) var millisecondsPerFrame = Double.nan
    /// GPU milliseconds of one frame's solver work (Metal only).
    public private(set) var gpuMillisecondsPerFrame: Double?
    /// Simulated seconds per wall-clock second of stepping alone: how much faster than real time
    /// the solver could run if nothing else took time. Not the achieved rate.
    public private(set) var capacityFactor = Double.nan
    /// Times the row capacity had to grow.
    public internal(set) var rowCapacityRegrowths = 0

    static let smoothing = 0.1

    public init() {}

    /// Wall-clock milliseconds per solver substep.
    public var millisecondsPerStep: Double { millisecondsPerFrame / Double(substeps) }

    mutating func record(wallSeconds: Double, substeps: Int, simulatedSeconds: Double, gpuSeconds: Double?) {
        func blend(_ old: Double, _ new: Double) -> Double {
            old.isFinite ? old + (new - old) * Self.smoothing : new
        }
        frames += 1
        if substeps != self.substeps {
            // A new frame shape: start the averages over.
            self.substeps = max(substeps, 1)
            millisecondsPerFrame = .nan
            gpuMillisecondsPerFrame = nil
            capacityFactor = .nan
        }
        millisecondsPerFrame = blend(millisecondsPerFrame, wallSeconds * 1000)
        capacityFactor = blend(capacityFactor, simulatedSeconds / max(wallSeconds, 1e-9))
        if let gpuSeconds {
            gpuMillisecondsPerFrame = blend(gpuMillisecondsPerFrame ?? .nan, gpuSeconds * 1000)
        }
    }
}

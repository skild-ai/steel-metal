// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal

/// Captures consecutive drawn frames of a window into a `.gputrace` document through
/// `MTLCaptureManager`: every command buffer on the device in that span, the renderer's and the
/// simulation thread's alike, for Xcode's GPU debugger and its performance view.
@MainActor
final class GPUTraceCapture {
    enum State { case waiting, capturing(remaining: Int), finished }

    private let device: MTLDevice
    private let url: URL
    private let frames: Int
    private let start: ContinuousClock.Instant
    private let delay: Double
    private(set) var state = State.waiting
    /// Why capturing failed, if it did.
    private(set) var failure: String?

    init(device: MTLDevice, url: URL, frames: Int, delay: Double) {
        self.device = device
        self.url = url
        self.frames = max(frames, 1)
        self.delay = delay
        start = .now
    }

    /// Called before every drawn frame: starts after the delay, stops after `frames` frames.
    /// Returns true when the capture just finished (or failed).
    func frameWillDraw() -> Bool {
        switch state {
        case .waiting:
            guard (ContinuousClock.now - start) / .seconds(1) >= delay else { return false }
            let manager = MTLCaptureManager.shared()
            guard manager.supportsDestination(.gpuTraceDocument) else {
                failure = "this process cannot write GPU trace documents; run it with METAL_CAPTURE_ENABLED=1"
                state = .finished
                return true
            }
            try? FileManager.default.removeItem(at: url)
            let descriptor = MTLCaptureDescriptor()
            descriptor.captureObject = device
            descriptor.destination = .gpuTraceDocument
            descriptor.outputURL = url
            do {
                try manager.startCapture(with: descriptor)
                state = .capturing(remaining: frames - 1)
            } catch {
                failure = "cannot start the GPU capture: \(error.localizedDescription)"
                state = .finished
                return true
            }
            return false
        case .capturing(let remaining):
            guard remaining <= 0 else {
                state = .capturing(remaining: remaining - 1)
                return false
            }
            MTLCaptureManager.shared().stopCapture()
            state = .finished
            return true
        case .finished:
            return false
        }
    }
}

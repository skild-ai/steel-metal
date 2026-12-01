// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene

/// Brings the GPU to its working clock and keeps it there between the frames of a paced simulation.
///
/// Apple GPUs drop to a low-power state within a fraction of a millisecond of idling and need tens
/// of milliseconds of sustained work to come back, so a frame submitted once per display interval
/// runs three to four times slower than the same frame submitted back to back. Measured on an M5:
/// a trivial kernel resubmitted every 0.1 ms between frames holds every scene at its back-to-back
/// speed, and every 0.2 ms does not. So:
///
/// - Between frames, one thread resubmits a trivial kernel (one threadgroup, about 50 microseconds)
///   as soon as the last one finishes. It stays out of the way while a frame is running.
/// - When that starts after an idle period, and whenever the simulation reports a frame much
///   slower than its recent best, a burst of full-width work for a few tens of milliseconds brings
///   the clock up first.
///
/// The price while simulating is one busy CPU thread and one GPU threadgroup between frames. It
/// parks a quarter of a second after the last frame, so a paused simulation costs nothing.
final class GPUKeepWarm {
    private static let lingering: TimeInterval = 0.25
    /// How long a spin-up burst runs, and how much slower than the recent best a frame has to be
    /// to ask for one.
    private static let burst: TimeInterval = 0.04
    private static let slowFactor = 1.8

    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private let scratch: MTLBuffer
    private let state = NSCondition()
    private var lastTouch = Date.distantPast
    private var framesRunning = 0
    private var burstWanted = false
    /// The shortest frame of the recent past, in GPU seconds, decaying slowly so a scene that gets
    /// heavier is not mistaken for a slow clock.
    private var bestFrame = Double.infinity
    private var stopped = false
    private var worker: Thread?

    init(device: MTLDevice) throws {
        let source = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void keep_warm(device float* scratch [[buffer(0)]], uint3 id [[thread_position_in_grid]]) {
                float x = float(id.x);
                for (uint i = 0; i < 2000u; i++) { x = sin(x) * 1.0001f + 0.1f; }
                scratch[id.x & 255u] = x;
            }
            """
        guard let queue = device.makeCommandQueue(),
            let scratch = device.makeBuffer(length: 1024, options: .storageModePrivate)
        else {
            throw ColoredSolverError.device("no resources for the keep-warm kernel")
        }
        self.queue = queue
        self.scratch = scratch
        queue.label = "steel keep-warm"
        let library = try device.makeLibrary(source: source, options: nil)
        pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "keep_warm")!)
    }

    deinit { stop() }

    /// A frame was committed: the GPU is busy by itself until `frameFinished`.
    func frameStarted() {
        state.lock()
        framesRunning += 1
        state.unlock()
    }

    /// A frame completed in `gpuSeconds`: hold the clock from now until the next one, and bring it
    /// up first if that frame was much slower than the recent best.
    func frameFinished(gpuSeconds: Double) {
        state.lock()
        framesRunning -= 1
        lastTouch = Date()
        if gpuSeconds > 0 {
            if gpuSeconds > bestFrame * Self.slowFactor { burstWanted = true }
            bestFrame = min(gpuSeconds, bestFrame * 1.02)
        }
        if worker == nil && !stopped {
            burstWanted = true
            let thread = Thread { [weak self] in self?.run() }
            thread.name = "steel keep-warm"
            thread.qualityOfService = .userInteractive
            worker = thread
            thread.start()
        }
        state.unlock()
    }

    func stop() {
        state.lock()
        stopped = true
        state.unlock()
    }

    /// Full-width work, back to back, for `burst` seconds or until a frame starts.
    private func spinUp() {
        let until = Date().addingTimeInterval(Self.burst)
        while Date() < until {
            state.lock()
            let interrupted = framesRunning > 0 || stopped
            state.unlock()
            if interrupted { return }
            guard let commands = queue.makeCommandBuffer(), let encoder = commands.makeComputeCommandEncoder() else {
                return
            }
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(scratch, offset: 0, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: 512, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
        }
    }

    private func run() {
        while true {
            state.lock()
            let active = !stopped && Date().timeIntervalSince(lastTouch) < Self.lingering
            let idle = framesRunning == 0
            let burst = idle && burstWanted
            if burst { burstWanted = false }
            if !active { worker = nil }
            state.unlock()
            guard active else { return }
            if burst {
                spinUp()
                continue
            }
            if idle, let commands = queue.makeCommandBuffer(), let encoder = commands.makeComputeCommandEncoder() {
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(scratch, offset: 0, index: 0)
                encoder.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                encoder.endEncoding()
                commands.commit()
                commands.waitUntilCompleted()
            }
            // No pause: the next ping goes out at once. While a frame runs, yield instead of spinning.
            if !idle { Thread.sleep(forTimeInterval: 0.0002) }
        }
    }
}

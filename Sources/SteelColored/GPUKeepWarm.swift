import Foundation
import Metal

/// Keeps the GPU at its working clock between the frames of a paced simulation.
///
/// Apple GPUs drop to a low-power state within about a millisecond of idling, so a frame submitted
/// once per display interval runs about three times slower than the same frame submitted back to
/// back. Between frames this submits a trivial kernel (one threadgroup, about 50 microseconds)
/// every half millisecond, which holds the clock; measured on an M5, frames of up to about 5 ms
/// then run paced at their back-to-back speed. It stays out of the way while a frame is running and
/// parks a quarter of a second after the last frame, so a paused simulation costs nothing.
///
/// Known limit: frames longer than about 5 ms still slow down when paced (9 ms became 16 ms). That
/// slowdown goes away when the submitting thread busy-waits instead of sleeping, so it is on the
/// CPU side of frame submission, and this class does not address it.
final class GPUKeepWarm {
    private static let interval: TimeInterval = 0.0005
    private static let lingering: TimeInterval = 0.25

    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private let scratch: MTLBuffer
    private let state = NSCondition()
    private var lastTouch = Date.distantPast
    private var framesRunning = 0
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
        guard let queue = device.makeCommandQueue(), let scratch = device.makeBuffer(length: 1024, options: .storageModePrivate) else {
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

    /// A frame completed: hold the clock from now until the next one.
    func frameFinished() {
        state.lock()
        framesRunning -= 1
        lastTouch = Date()
        if worker == nil && !stopped {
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

    private func run() {
        while true {
            state.lock()
            let active = !stopped && Date().timeIntervalSince(lastTouch) < Self.lingering
            let idle = framesRunning == 0
            if !active { worker = nil }
            state.unlock()
            guard active else { return }
            if idle, let commands = queue.makeCommandBuffer(), let encoder = commands.makeComputeCommandEncoder() {
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(scratch, offset: 0, index: 0)
                encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                encoder.endEncoding()
                commands.commit()
                commands.waitUntilCompleted()
            }
            Thread.sleep(forTimeInterval: Self.interval)
        }
    }
}

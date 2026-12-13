// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import CSteel
import Metal
import simd
import Solver

/// The array-based ABI stages host arrays in reusable shared Metal buffers.
private final class BackwardTapeHandle {
    let sim: SteelSimulation
    let tape: SteelBackwardTape
    func prepare(step: UInt64) {
        tape.prepareEndpoint(history: sim.endpointHistory, step: step)
    }
    let seeds, result: MTLBuffer

    init(sim: SteelSimulation) throws {
        self.sim = sim
        tape = try SteelBackwardTape(resident: sim.resident)
        guard let s = sim.device.makeBuffer(length: tape.dofCount * 8, options: .storageModeShared),
            let r = sim.device.makeBuffer(length: tape.dofCount * 20, options: .storageModeShared)
        else {
            throw SteelMetalRunError.commandBufferUnavailable
        }
        seeds = s
        result = r
    }
}

@_cdecl("steel_backward_create")
public func steelBackwardCreate(
    _ sim: OpaquePointer?, _ out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("missing tape output") }
        out.pointee = nil
        let tape = try BackwardTapeHandle(sim: unbox(sim, SteelSimulation.self))
        out.pointee = OpaquePointer(Unmanaged.passRetained(tape).toOpaque())
    }
}

@_cdecl("steel_backward_step")
public func steelBackwardStep(
    _ handle: OpaquePointer?, _ substeps: UInt32, _ gpuSeconds: UnsafeMutablePointer<Double>?
) -> steel_status {
    steelCall {
        let p = try unbox(handle, BackwardTapeHandle.self)
        guard substeps == 1 else {
            throw SteelCError.invalid("a native tape records one physics substep; use a sequence for held controls")
        }
        p.prepare(step: p.sim.substepCount)
        try p.tape.record(substeps: Int(substeps), dt: p.sim.dt, blockingStep: true) {
            try p.sim.step(Int(substeps))
        }
        gpuSeconds?.pointee = p.tape.forwardGPUTime
    }
}

@_cdecl("steel_backward_record_steps")
public func steelBackwardStepSequence(
    _ handles: UnsafePointer<OpaquePointer?>?, _ count: UInt32, _ flags: Int32,
    _ gpuSeconds: UnsafeMutablePointer<Double>?
) -> steel_status {
    steelCall {
        let heldInterval = Int32(STEEL_BACKWARD_HELD_INTERVAL)
        guard count > 0, let handles, flags & ~heldInterval == 0 else {
            throw SteelCError.invalid("invalid tape sequence")
        }
        let sequence = try (0..<Int(count)).map { try unbox(handles[$0], BackwardTapeHandle.self) }
        let first = sequence[0]
        guard sequence.allSatisfy({ $0.sim === first.sim }),
            Set(sequence.map(ObjectIdentifier.init)).count == sequence.count
        else {
            throw SteelCError.invalid("expected distinct contact tapes from one simulator")
        }
        var elapsed = 0.0
        func record() throws {
            let refresh = flags & heldInterval == 0
            let start = first.sim.substepCount
            var tapes: [SteelBackwardTape] = []
            do {
                for (i, p) in sequence.enumerated() {
                    let step = start + UInt64(i)
                    p.prepare(step: step)
                    tapes.append(p.tape)
                }
                try SteelBackwardTape.recordSequence(tapes, dt: first.sim.dt, everySubstep: refresh, blockingStep: true) {
                    try first.sim.step(sequence.count)
                }
                elapsed = first.tape.forwardGPUTime
            } catch {
                if !tapes.isEmpty { first.sim.endpointHistory.invalidate() }
                for tape in tapes { tape.discardRecording() }
                throw error
            }
        }
        if flags & heldInterval != 0 {
            try first.sim.resident.withRecordedInterval(length: sequence.count, record)
        } else {
            try record()
        }
        gpuSeconds?.pointee = elapsed
    }
}

@_cdecl("steel_backward_apply_endpoint_sequence")
public func steelBackwardApplyEndpointSequence(
    _ handles: UnsafePointer<OpaquePointer?>?, _ count: UInt32, _ seeds: UnsafePointer<Float>?, _ dofs: UInt64,
    _ output: UnsafeMutablePointer<Float>?, _ seconds: UnsafeMutablePointer<Double>?
) -> steel_status {
    applyEndpointSequence(handles, count, seeds, dofs, output, seconds, residuals: nil)
}

@_cdecl("steel_backward_apply_endpoint_sequence_with_residuals")
public func steelBackwardApplyEndpointSequenceWithResiduals(
    _ handles: UnsafePointer<OpaquePointer?>?, _ count: UInt32, _ seeds: UnsafePointer<Float>?, _ dofs: UInt64,
    _ output: UnsafeMutablePointer<Float>?, _ seconds: UnsafeMutablePointer<Double>?,
    _ residuals: UnsafeMutablePointer<Float>?, _ floats: UInt64
) -> steel_status {
    guard let residuals, let length = Int(exactly: floats) else {
        return steelCall { throw SteelCError.invalid("missing solve residual buffer or invalid length") }
    }
    return applyEndpointSequence(handles, count, seeds, dofs, output, seconds,
                                residuals: UnsafeMutableBufferPointer(start: residuals, count: length))
}

private func applyEndpointSequence(
    _ handles: UnsafePointer<OpaquePointer?>?, _ count: UInt32, _ seeds: UnsafePointer<Float>?, _ dofs: UInt64,
    _ output: UnsafeMutablePointer<Float>?, _ seconds: UnsafeMutablePointer<Double>?,
    residuals: UnsafeMutableBufferPointer<Float>?
) -> steel_status {
    steelCall {
        guard count > 0, let handles, let seeds, let output else {
            throw SteelCError.invalid("missing endpoint sequence")
        }
        let steps = try (0..<Int(count)).map { try unbox(handles[$0], BackwardTapeHandle.self) }
        let first = steps[0]
        guard dofs == first.tape.dofCount else { throw SteelCError.invalid("incorrect endpoint seed shape") }
        memcpy(first.seeds.contents(), seeds, 8 * Int(dofs))
        let elapsed = try SteelBackwardTape.pullEndpoints(
            steps.map(\.tape), seeds: first.seeds, results: steps.map(\.result), residuals: residuals)
        for (i, s) in steps.enumerated() {
            memcpy(output.advanced(by: i * 5 * Int(dofs)), s.result.contents(), 20 * Int(dofs))
            seconds?[i] = elapsed[i]
        }
    }
}

/// Metal inputs and output are resident on the caller's device. The caller
/// retains the input through this synchronous call and owns the returned buffer.
@_cdecl("steel_backward_apply_endpoint_sequence_metal")
public func steelBackwardApplyEndpointSequenceMetal(
    _ handles: UnsafePointer<OpaquePointer?>?, _ count: UInt32, _ input: UnsafeMutableRawPointer?,
    _ offset: UInt64, _ dofs: UInt64, _ out: UnsafeMutablePointer<UnsafeMutableRawPointer?>?
) -> steel_status {
    steelCall {
        guard count > 0, let handles else { throw SteelCError.invalid("missing Metal endpoint sequence") }
        let steps = try (0..<Int(count)).map { try unbox(handles[$0], BackwardTapeHandle.self) }
        let cursor = try SteelBackwardTape.ReverseCursor(steps.map(\.tape))
        try applyEndpointChunk(steps[...], cursor, start: 0, input, offset, dofs, out)
    }
}

private final class EndpointCursorHandle {
    let lock = NSLock()
    let steps: [BackwardTapeHandle]
    let cursor: SteelBackwardTape.ReverseCursor
    var hostSeeds, hostResults: MTLBuffer?

    init(_ steps: [BackwardTapeHandle]) throws {
        self.steps = steps
        cursor = try SteelBackwardTape.ReverseCursor(steps.map(\.tape))
    }
}

@_cdecl("steel_backward_cursor_create")
public func steelBackwardCursorCreate(
    _ handles: UnsafePointer<OpaquePointer?>?, _ count: UInt32, _ out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    steelCall {
        guard let out, let handles, count > 0 else { throw SteelCError.invalid("missing endpoint sequence") }
        out.pointee = nil
        let steps = try (0..<Int(count)).map { try unbox(handles[$0], BackwardTapeHandle.self) }
        out.pointee = OpaquePointer(Unmanaged.passRetained(try EndpointCursorHandle(steps)).toOpaque())
    }
}

@_cdecl("steel_backward_cursor_destroy")
public func steelBackwardCursorDestroy(_ handle: OpaquePointer?) {
    if let handle { Unmanaged<EndpointCursorHandle>.fromOpaque(UnsafeRawPointer(handle)).release() }
}

@_cdecl("steel_backward_cursor_apply_host")
public func steelBackwardCursorApplyHost(
    _ handle: OpaquePointer?, _ start: UInt32, _ count: UInt32, _ input: UnsafePointer<Float>?,
    _ dofs: UInt64, _ output: UnsafeMutablePointer<Float>?
) -> steel_status {
    steelCall {
        let h = try unbox(handle, EndpointCursorHandle.self)
        h.lock.lock()
        defer { h.lock.unlock() }
        let lo = Int(start), n = Int(count)
        guard let input, let output, n > 0, lo + n <= h.steps.count else {
            throw SteelCError.invalid("invalid host endpoint interval or buffers")
        }
        let first = h.steps[lo], width = first.tape.dofCount, device = first.sim.device
        guard width > 0, UInt64(width) == dofs, n <= device.maxBufferLength / (20 * width) else {
            throw SteelCError.invalid("incorrect host endpoint seed span")
        }
        let stride = 20 * width, bytes = n * stride
        if h.hostSeeds == nil { h.hostSeeds = device.makeBuffer(length: 8 * width, options: .storageModeShared) }
        if (h.hostResults?.length ?? 0) < bytes {
            h.hostResults = device.makeBuffer(length: bytes, options: .storageModeShared)
        }
        guard let seeds = h.hostSeeds, let result = h.hostResults else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "host endpoint", bytes: max(bytes, 8 * width))
        }
        memcpy(seeds.contents(), input, 8 * width)
        _ = try h.cursor.pull(start: lo, seeds: seeds, results: Array(repeating: result, count: n), resultStride: stride)
        memcpy(output, result.contents(), bytes)
    }
}

@_cdecl("steel_backward_cursor_apply_metal")
public func steelBackwardCursorApplyMetal(
    _ handle: OpaquePointer?, _ start: UInt32, _ count: UInt32, _ input: UnsafeMutableRawPointer?,
    _ offset: UInt64, _ dofs: UInt64, _ out: UnsafeMutablePointer<UnsafeMutableRawPointer?>?
) -> steel_status {
    steelCall {
        let h = try unbox(handle, EndpointCursorHandle.self)
        h.lock.lock()
        defer { h.lock.unlock() }
        let lo = Int(start), hi = lo + Int(count)
        guard lo < hi, hi <= h.steps.count else { throw SteelCError.invalid("invalid reverse interval") }
        try applyEndpointChunk(h.steps[lo..<hi], h.cursor, start: lo, input, offset, dofs, out)
    }
}

private func applyEndpointChunk(
    _ steps: ArraySlice<BackwardTapeHandle>, _ cursor: SteelBackwardTape.ReverseCursor, start: Int,
    _ input: UnsafeMutableRawPointer?, _ offset: UInt64, _ dofs: UInt64,
    _ out: UnsafeMutablePointer<UnsafeMutableRawPointer?>?
) throws {
    guard let first = steps.first, let input, let out,
        let seeds = Unmanaged<AnyObject>.fromOpaque(input).takeUnretainedValue() as? MTLBuffer
    else { throw SteelCError.invalid("missing Metal endpoint seeds") }
    out.pointee = nil
    let count = steps.count, width = first.tape.dofCount
    guard UInt64(width) == dofs, seeds.device.registryID == first.sim.device.registryID,
        offset % 4 == 0, seeds.length >= width * 8, offset <= UInt64(seeds.length - width * 8),
        Int(count) <= first.sim.device.maxBufferLength / (20 * width)
    else { throw SteelCError.invalid("incorrect Metal endpoint seed span") }
    let bytes = 20 * width * Int(count)
    guard let result = first.sim.device.makeBuffer(length: bytes, options: .storageModeShared)
    else { throw SteelMetalRunError.scratchAllocationFailed(name: "sequence gradients", bytes: bytes) }
    // Each substep writes straight into its caller-owned slice. The preceding
    // substep consumes the same slice on the solver queue.
    _ = try cursor.pull(
        start: start, seeds: seeds, results: Array(repeating: result, count: count),
        seedOffset: Int(offset), resultStride: 20 * width)
    out.pointee = Unmanaged.passRetained(result as AnyObject).toOpaque()
}

@_cdecl("steel_backward_destroy")
public func steelBackwardDestroy(_ handle: OpaquePointer?) {
    guard let handle else { return }
    autoreleasepool { Unmanaged<BackwardTapeHandle>.fromOpaque(UnsafeRawPointer(handle)).release() }
}

@_cdecl("steel_sim_serial_gpu_time")
public func steelSimSerialGPUTime(_ sim: OpaquePointer?, _ seconds: UnsafeMutablePointer<Double>?) -> steel_status {
    steelCall {
        guard let seconds else { throw SteelCError.invalid("missing timing output") }
        let serial = try unbox(sim, SteelSimulation.self).resident
        try serial.synchronize()
        seconds.pointee = serial.lastGPUTime
    }
}

@_cdecl("steel_backward_set_implicit_regularization")
public func steelBackwardSetImplicitRegularization(
    _ handle: OpaquePointer?, _ regularization: Float
) -> steel_status {
    steelCall {
        guard regularization.isFinite, regularization >= 0 else {
            throw SteelCError.invalid("implicit regularization must be finite and nonnegative")
        }
        try unbox(handle, BackwardTapeHandle.self).tape.implicitRegularization = regularization
    }
}

@_cdecl("steel_backward_recorded_buffer")
public func steelBackwardRecordedBuffer(
    _ handle: OpaquePointer?, _ index: UInt32, _ output: UnsafeMutablePointer<UnsafeMutableRawPointer?>?
) -> steel_status {
    steelCall {
        guard let output, let kind = SteelBackwardBuffer(rawValue: index) else {
            throw SteelCError.invalid("missing Metal buffer output or invalid buffer kind")
        }
        let tape = try unbox(handle, BackwardTapeHandle.self)
        output.pointee = Unmanaged.passRetained(try tape.tape.recordedBuffer(kind) as AnyObject).toOpaque()
    }
}

@_cdecl("steel_backward_release_buffer")
public func steelBackwardReleaseBuffer(_ buffer: UnsafeMutableRawPointer?) {
    guard let buffer else { return }
    autoreleasepool { Unmanaged<AnyObject>.fromOpaque(buffer).release() }
}

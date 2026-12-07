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
    let band: Float
    func detector() throws -> SteelSimulation.BackwardContactDetector? {
        try tape.requiresContactBlocks ? sim.backwardContactDetector(gap: band) : nil
    }
    func prepare(_ detector: SteelSimulation.BackwardContactDetector?, step: UInt64, batch: Bool = false) throws {
        guard let detector else {
            tape.prepareEndpoint(history: sim.backwardAnchors, step: step)
            return
        }
        if let device = detector.deviceTape {
            try tape.prepareDeviceContactBlocks(
                points: device.points, history: sim.backwardAnchors, step: step, dt: sim.dt, batch: batch)
        } else {
            let candidates = try sim.contactCandidates(detector)
            try tape.prepareContactBlocks(
                candidates, shapeBodies: detector.pipeline.contactBodyOfShape, shapes: detector.pipeline.patchLeaves,
                history: sim.backwardAnchors, step: step, dt: sim.dt, batch: batch)
        }
    }
    let queue: MTLCommandQueue
    let seeds, impulseSeeds, result: MTLBuffer

    init(
        sim: SteelSimulation, probes: [SteelFootProbe], terrain: SteelProbeTerrain,
        band: Float, friction: Float, barrierEnergy: Float, finiteDifference: Bool
    ) throws {
        self.sim = sim
        self.band = band
        tape = try SteelBackwardTape(
            resident: sim.resident, probes: probes, terrain: terrain, band: band, friction: friction,
            barrierEnergy: barrierEnergy, finiteDifference: finiteDifference)
        guard let q = sim.device.makeCommandQueue(),
            let s = sim.device.makeBuffer(length: tape.dofCount * 8, options: .storageModeShared),
            let p = sim.device.makeBuffer(length: max(4, tape.siteCount * 4), options: .storageModeShared),
            let r = sim.device.makeBuffer(length: tape.dofCount * 20, options: .storageModeShared)
        else {
            throw SteelMetalRunError.commandBufferUnavailable
        }
        queue = q
        seeds = s
        impulseSeeds = p
        result = r
    }
}

@_cdecl("steel_backward_create_scene")
public func steelBackwardCreate(
    _ sim: OpaquePointer?, _ links: UnsafePointer<Int32>?, _ points: UnsafePointer<Float>?,
    _ count: UInt32, _ box: Int32, _ terrain: UnsafePointer<Float>?, _ band: Float, _ friction: Float,
    _ finiteDifference: Int32, _ out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    steelBackwardCreateWithBarrier(sim, links, points, count, box, terrain, band, friction, 0.00001, finiteDifference, out)
}

@_cdecl("steel_backward_create_scene_with_barrier")
public func steelBackwardCreateWithBarrier(
    _ sim: OpaquePointer?, _ links: UnsafePointer<Int32>?, _ points: UnsafePointer<Float>?,
    _ count: UInt32, _ box: Int32, _ terrain: UnsafePointer<Float>?, _ band: Float, _ friction: Float,
    _ barrierEnergy: Float, _ finiteDifference: Int32, _ out: UnsafeMutablePointer<OpaquePointer?>?
) -> steel_status {
    steelCall {
        guard let out, let terrain, box == 0 || box == 1 else { throw SteelCError.invalid("invalid tape descriptor") }
        out.pointee = nil
        let simulation = try unbox(sim, SteelSimulation.self)
        var sites: [SteelFootProbe] = []
        if count > 0 {
            guard let links, let points else { throw SteelCError.invalid("missing probe data") }
            for i in 0..<Int(count) {
                let p = points + 4 * i
                let link = Int(links[i])
                let principal = try simulation.linkPrincipalRotation(link)
                sites.append(
                    SteelFootProbe(link: link, point: principal.inverse.act(SIMD3(p[0], p[1], p[2])), radius: p[3]))
            }
        }
        let geometry: SteelProbeTerrain =
            box == 0
            ? .plane(height: terrain[2])
            : .box(
                center: SIMD3(terrain[0], terrain[1], terrain[2]),
                halfExtents: SIMD3(terrain[3], terrain[4], terrain[5]))
        let tape = try BackwardTapeHandle(
            sim: simulation, probes: sites, terrain: geometry, band: band, friction: friction,
            barrierEnergy: barrierEnergy, finiteDifference: finiteDifference != 0)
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
        let detector = try p.detector()
        try p.prepare(detector, step: p.sim.substepCount)
        try p.tape.record(substeps: Int(substeps), dt: p.sim.dt, blockingStep: true) {
            try p.sim.step(
                Int(substeps), recordContacts: detector.flatMap { $0.deviceTape == nil ? nil : [($0, p.tape)] } ?? [])
        }
        try p.tape.finishContactBlocks(step: p.sim.substepCount)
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
        let deferContactSolve = Int32(STEEL_BACKWARD_DEFER_CONTACT_SOLVE)
        guard count > 0, let handles, flags & ~(heldInterval | deferContactSolve) == 0 else {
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
            let batched = flags & deferContactSolve != 0
            let refresh = flags & heldInterval == 0
            // Cache at most the two detector variants that can be held by one command.
            if sequence.count > 1, Set(sequence.map(\.band)).count <= 2 {
                let detectors = try sequence.map { try $0.detector() }
                if detectors.allSatisfy({ $0 == nil }) || detectors.allSatisfy({ $0?.deviceTape != nil }) {
                    let start = first.sim.substepCount
                    var tapes: [SteelBackwardTape] = []
                    do {
                        for (i, (p, detector)) in zip(sequence, detectors).enumerated() {
                            let step = start + UInt64(i)
                            try p.prepare(detector, step: step, batch: batched)
                            tapes.append(p.tape)
                            p.sim.backwardAnchors.expectNext(step + 1)
                        }
                        try SteelBackwardTape.recordSequence(tapes, dt: first.sim.dt, everySubstep: refresh,
                                                              blockingStep: true) {
                            let contacts = zip(detectors, tapes).compactMap { detector, tape in
                                detector.map { ($0, tape) }
                            }
                            try first.sim.step(sequence.count, recordContacts: contacts)
                        }
                        for (i, tape) in tapes.enumerated() {
                            try tape.finishContactBlocks(step: start + UInt64(i + 1))
                        }
                        elapsed = first.tape.forwardGPUTime
                    } catch {
                        if !tapes.isEmpty { first.sim.backwardAnchors.invalidate() }
                        for tape in tapes { tape.discardRecording() }
                        throw error
                    }
                    return
                }
            }
            for (index, p) in sequence.enumerated() {
                let detector = try p.detector()
                try p.prepare(detector, step: p.sim.substepCount, batch: batched)
                let next = index + 1 < sequence.count
                    ? try sequence[index + 1].detector()
                    : batched ? detector : nil
                try SteelBackwardTape.recordSequence(
                    [p.tape], dt: p.sim.dt, everySubstep: refresh, blockingStep: true
                ) {
                    try p.sim.step(
                        1, recordContacts: detector.flatMap { $0.deviceTape == nil ? nil : [($0, p.tape)] } ?? [],
                        prefetchBackwardCandidates: next?.deviceTape == nil ? next : nil)
                }
                try p.tape.finishContactBlocks(step: p.sim.substepCount)
                elapsed += p.tape.forwardGPUTime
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

@_cdecl("steel_backward_finish_batch")
public func steelBackwardFinishBatch(_ handles: UnsafePointer<OpaquePointer?>?, _ count: UInt32) -> steel_status {
    steelCall {
        guard let handles, count > 0 else { throw SteelCError.invalid("empty backward batch") }
        try SteelBackwardTape.finishBatch((0..<Int(count)).map { try unbox(handles[$0], BackwardTapeHandle.self).tape })
    }
}

@_cdecl("steel_backward_discard_batch")
public func steelBackwardDiscardBatch(_ handles: UnsafePointer<OpaquePointer?>?, _ count: UInt32) -> steel_status {
    steelCall {
        guard let handles, count > 0 else { throw SteelCError.invalid("empty backward batch") }
        let tapes = try (0..<Int(count)).map { try unbox(handles[$0], BackwardTapeHandle.self).tape }
        for tape in tapes { tape.discardRecording() }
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

@_cdecl("steel_backward_apply")
public func steelBackwardApply(
    _ handle: OpaquePointer?, _ seeds: UnsafePointer<Float>?, _ dofs: UInt64,
    _ normal: UnsafePointer<Float>?, _ sites: UInt64, _ output: UnsafeMutablePointer<Float>?,
    _ seconds: UnsafeMutablePointer<Double>?
) -> steel_status {
    steelCall {
        let p = try unbox(handle, BackwardTapeHandle.self)
        guard dofs == p.tape.dofCount, sites == p.tape.siteCount, let seeds, let output else {
            throw SteelCError.invalid("incorrect tape seed or output shape")
        }
        memcpy(p.seeds.contents(), seeds, Int(dofs) * 8)
        if let normal {
            memcpy(p.impulseSeeds.contents(), normal, Int(sites) * 4)
        } else {
            memset(p.impulseSeeds.contents(), 0, p.impulseSeeds.length)
        }
        guard let cb = p.queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw SteelMetalRunError.commandEncoderUnavailable
        }
        do {
            try p.tape.encodeBackward(
                into: enc, stateSeeds: p.seeds, normalImpulseSeeds: p.impulseSeeds, gradients: p.result, command: cb)
        } catch {
            enc.endEncoding()
            throw error
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else {
            throw SteelMetalRunError.executionFailed(
                status: Int(cb.status.rawValue), message: cb.error?.localizedDescription ?? "tape backward failed")
        }
        try p.tape.validateExecutedPullback()
        memcpy(output, p.result.contents(), Int(dofs) * 20)
        seconds?.pointee = cb.gpuEndTime - cb.gpuStartTime
    }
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

@_cdecl("steel_backward_get_normal_impulses")
public func steelBackwardGetNormalImpulses(
    _ handle: OpaquePointer?, _ output: UnsafeMutablePointer<Float>?, _ sites: UInt64
) -> steel_status {
    steelCall {
        let p = try unbox(handle, BackwardTapeHandle.self)
        guard sites == p.tape.siteCount, sites == 0 || output != nil else {
            throw SteelCError.invalid("expected one impulse per world and probe")
        }
        try p.tape.copyNormalImpulses(to: UnsafeMutableBufferPointer(start: output, count: Int(sites)))
    }
}

@_cdecl("steel_backward_get_contact_residuals")
public func steelBackwardGetContactResiduals(
    _ handle: OpaquePointer?, _ output: UnsafeMutablePointer<Float>?, _ worlds: UInt32
) -> steel_status {
    steelCall {
        guard let output else { throw SteelCError.invalid("missing contact residual output") }
        try unbox(handle, BackwardTapeHandle.self).tape.copyContactResiduals(
            to: UnsafeMutableBufferPointer(start: output, count: Int(worlds)))
    }
}

@_cdecl("steel_backward_get_contact_row_capacity")
public func steelBackwardGetContactRowCapacity(_ handle: OpaquePointer?, _ out: UnsafeMutablePointer<UInt32>?) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("missing row capacity") }
        out.pointee = try unbox(handle, BackwardTapeHandle.self).tape.contactRowCapacity
    }
}

@_cdecl("steel_backward_impulse_history_slots")
public func steelBackwardImpulseHistorySlots(
    _ handle: OpaquePointer?, _ out: UnsafeMutablePointer<UInt32>?
) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("missing persisted impulse slot count") }
        out.pointee = try UInt32(unbox(handle, BackwardTapeHandle.self).tape.impulseHistorySlots)
    }
}

@_cdecl("steel_backward_copy_impulse_history")
public func steelBackwardCopyImpulseHistory(
    _ handle: OpaquePointer?, _ index: UInt32, _ out: UnsafeMutablePointer<Float>?,
    _ count: UInt64
) -> steel_status {
    steelCall {
        guard let out, let kind = SteelBackwardBuffer(rawValue: index),
            kind == .impulseHistoryTransport || kind == .impulseHistoryInputs
        else {
            throw SteelCError.invalid("invalid persisted impulse buffer")
        }
        let b = try unbox(handle, BackwardTapeHandle.self).tape.recordedBuffer(kind)
        guard count == UInt64(b.length / 4) else {
            throw SteelCError.invalid("incorrect persisted impulse buffer shape")
        }
        memcpy(out, b.contents(), b.length)
    }
}

@_cdecl("steel_backward_has_executed_response")
public func steelBackwardHasExecutedResponse(
    _ handle: OpaquePointer?, _ out: UnsafeMutablePointer<UInt32>?
) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("missing executed response flag") }
        out.pointee = try unbox(handle, BackwardTapeHandle.self).tape.hasExecutedResponse ? 1 : 0
    }
}

@_cdecl("steel_backward_has_constraint_response")
public func steelBackwardHasConstraintResponse(_ handle: OpaquePointer?, _ out: UnsafeMutablePointer<UInt32>?) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("missing constraint response flag") }
        out.pointee = try unbox(handle, BackwardTapeHandle.self).tape.hasConstraintResponse ? 1 : 0
    }
}

@_cdecl("steel_backward_rigid_rotation_count")
public func steelBackwardRigidRotationCount(_ handle: OpaquePointer?, _ out: UnsafeMutablePointer<UInt32>?) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("missing rotation count") }
        out.pointee = try unbox(handle, BackwardTapeHandle.self).tape.rigidRotationCount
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

@_cdecl("steel_fd_configure")
public func steelFDConfigure(_ sim: OpaquePointer?, _ base: UInt32, _ left: Int32, _ right: Int32,
                             _ gap: Float, _ speed: Float) -> steel_status {
    steelFDConfigureDirections(sim, base, left, right, gap, speed, nil)
}

@_cdecl("steel_fd_configure_directions")
public func steelFDConfigureDirections(
    _ sim: OpaquePointer?, _ base: UInt32, _ left: Int32, _ right: Int32,
    _ gap: Float, _ speed: Float, _ directions: UnsafePointer<Float>?
) -> steel_status {
    steelCall {
        let machine = try unbox(sim, SteelSimulation.self)
        guard left >= 0, right >= -1 else { throw SteelCError.invalid("invalid support link") }
        let feet = right == -1 ? [Int(left)] : [Int(left), Int(right)]
        let axes = directions.map { values in
            feet.indices.map { i in SIMD3(values[3 * i], values[3 * i + 1], values[3 * i + 2]) }
        }
        try machine.resident.enableContactProbeBatch(
            base: Int(base), feet: feet, gap: gap, speed: speed, directions: axes)
    }
}

@_cdecl("steel_fd_velocity")
public func steelFDVelocity(_ sim: OpaquePointer?, _ out: UnsafeMutablePointer<UnsafeMutableRawPointer?>?) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("missing contact probe buffer output") }
        let machine = try unbox(sim, SteelSimulation.self)
        out.pointee = Unmanaged.passRetained(try machine.resident.contactProbeVelocityBuffer() as AnyObject).toOpaque()
    }
}

@_cdecl("steel_backward_anchor_lineage")
public func steelBackwardAnchorLineage(
    _ handle: OpaquePointer?, _ count: UInt32, _ generation: UnsafeMutablePointer<UInt64>?,
    _ origins: UnsafeMutablePointer<UInt64>?, _ indices: UnsafeMutablePointer<Int32>?
) -> steel_status {
    steelCall {
        guard let generation, let origins, let indices else { throw SteelCError.invalid("missing anchor outputs") }
        try unbox(handle, BackwardTapeHandle.self).tape.copyAnchorLineage(
            &generation.pointee,
            UnsafeMutableBufferPointer(start: origins, count: Int(count)),
            UnsafeMutableBufferPointer(start: indices, count: Int(count)))
    }
}

@_cdecl("steel_backward_copy_anchor_derivatives")
public func steelBackwardCopyAnchorDerivatives(
    _ handle: OpaquePointer?, _ index: UInt32, _ out: UnsafeMutablePointer<Float>?, _ count: UInt64
) -> steel_status {
    steelCall {
        guard let out, let kind = SteelBackwardBuffer(rawValue: index), kind == .anchorBirth || kind == .anchorResponse else {
            throw SteelCError.invalid("invalid anchor buffer")
        }
        let b = try unbox(handle, BackwardTapeHandle.self).tape.recordedBuffer(kind)
        guard count == b.length / 4 else { throw SteelCError.invalid("invalid anchor derivative shape") }
        memcpy(out, b.contents(), b.length)
    }
}

@_cdecl("steel_backward_anchor_points")
public func steelBackwardAnchorPoints(_ handle: OpaquePointer?, _ out: UnsafeMutablePointer<UInt32>?) -> steel_status {
    steelCall {
        guard let out else { throw SteelCError.invalid("missing point count") }
        out.pointee = try unbox(handle, BackwardTapeHandle.self).tape.anchorPointCount
    }
}

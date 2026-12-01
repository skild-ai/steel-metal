// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene

/// GPU time of one compute dispatch in a profiled command (`SteelDispatchProfiler`).
public struct SteelDispatchTiming: Sendable {
    /// The pipeline's label (`makeLabeledPipeline`): the kernel name, with a variant in brackets.
    public var kernel: String
    /// The label of the encoder the caller opened (a stage such as "narrow phase"), if any.
    public var encoder: String
    /// Threadgroups x threads per threadgroup; nil for an indirect dispatch.
    public var threadgroups: Int?
    public var threadsPerThreadgroup: Int
    public var indirect: Bool
    public var seconds: Double
}

/// Profiling mode only: times every compute dispatch of one command buffer on the GPU.
///
/// `wrap(_:)` returns a stand-in for the command buffer. Every compute encoder made from it is a
/// stand-in too, which ends the real encoder after each dispatch and opens a new one with
/// timestamp samples at its boundaries (Apple GPUs sample at stage boundaries only), replaying the
/// bound pipeline, buffers, bytes and threadgroup memory. Encoder boundaries serialize the
/// dispatches, which they already are in a serial compute encoder, and add their own cost, so the
/// times rank the kernels; they are not the uninstrumented step time. Blit encoders pass through
/// untimed. Everything else forwards to the real objects through the Objective-C runtime.
public final class SteelDispatchProfiler {
    private let device: MTLDevice
    private let counterSet: MTLCounterSet
    private var sampleBuffers: [MTLCounterSampleBuffer] = []
    private var used = 0
    private var calibration = (cpu0: MTLTimestamp(0), gpu0: MTLTimestamp(0))
    private var calibrationEnd = (cpu1: MTLTimestamp(0), gpu1: MTLTimestamp(0))
    fileprivate var pending: [(kernel: String, encoder: String, groups: Int?, threads: Int, indirect: Bool)] = []
    /// Samples per counter buffer.
    private static let samplesPerBuffer = 2048

    public init(device: MTLDevice) throws {
        guard device.supportsCounterSampling(.atStageBoundary),
            let set = device.counterSets?.first(where: { $0.name.lowercased().contains("timestamp") })
        else {
            throw SteelMetalRunError.profilingUnavailable("stage-boundary timestamp sampling is unavailable")
        }
        self.device = device
        counterSet = set
    }

    /// The stand-in for `command`; encode into it exactly as into `command`.
    public func wrap(_ command: MTLCommandBuffer) -> MTLCommandBuffer {
        let sample = device.sampleTimestamps()
        calibration = (sample.cpu, sample.gpu)
        let proxy = ProfilingCommandBuffer(base: command, profiler: self)
        return unsafeBitCast(proxy, to: MTLCommandBuffer.self)
    }

    /// The next sampled compute encoder of `command`: the pair of samples `used`.
    fileprivate func makeSampledEncoder(_ command: MTLCommandBuffer) -> MTLComputeCommandEncoder? {
        let slot = used % (Self.samplesPerBuffer / 2)
        if slot == 0 {
            let descriptor = MTLCounterSampleBufferDescriptor()
            descriptor.counterSet = counterSet
            descriptor.storageMode = .shared
            descriptor.sampleCount = Self.samplesPerBuffer
            guard let buffer = try? device.makeCounterSampleBuffer(descriptor: descriptor) else { return nil }
            sampleBuffers.append(buffer)
        }
        let pass = MTLComputePassDescriptor()
        let attachment = pass.sampleBufferAttachments[0]!
        attachment.sampleBuffer = sampleBuffers.last!
        attachment.startOfEncoderSampleIndex = slot * 2
        attachment.endOfEncoderSampleIndex = slot * 2 + 1
        used += 1
        return command.makeComputeCommandEncoder(descriptor: pass)
    }

    /// Per-dispatch GPU times; call after the wrapped command completed. Encoders that ended
    /// without a dispatch are dropped.
    public func resolve() throws -> [SteelDispatchTiming] {
        let sample = device.sampleTimestamps()
        calibrationEnd = (sample.cpu, sample.gpu)
        var stamps: [UInt64] = []
        for (index, buffer) in sampleBuffers.enumerated() {
            let count = min(Self.samplesPerBuffer, (used - index * Self.samplesPerBuffer / 2) * 2)
            guard let data = try buffer.resolveCounterRange(0..<count) else {
                throw SteelMetalRunError.profilingUnavailable("timestamp resolve failed")
            }
            stamps += data.withUnsafeBytes { Array($0.bindMemory(to: UInt64.self).prefix(count)) }
        }
        let gpuTicks = Double(calibrationEnd.gpu1 &- calibration.gpu0)
        let secondsPerTick = gpuTicks > 0 ? Double(calibrationEnd.cpu1 &- calibration.cpu0) * 1e-9 / gpuTicks : 1e-9
        var result: [SteelDispatchTiming] = []
        for (index, entry) in pending.enumerated() where entry.kernel != "" {
            let start = stamps[index * 2], end = stamps[index * 2 + 1]
            let ticks = end >= start && start != UInt64.max && end != UInt64.max ? Double(end - start) : .nan
            result.append(
                SteelDispatchTiming(
                    kernel: entry.kernel, encoder: entry.encoder, threadgroups: entry.groups,
                    threadsPerThreadgroup: entry.threads, indirect: entry.indirect,
                    seconds: ticks * secondsPerTick))
        }
        return result
    }
}

/// Forwards everything to the real command buffer except compute encoder creation.
private final class ProfilingCommandBuffer: NSObject {
    let base: MTLCommandBuffer
    unowned let profiler: SteelDispatchProfiler

    init(base: MTLCommandBuffer, profiler: SteelDispatchProfiler) {
        self.base = base
        self.profiler = profiler
    }

    override func forwardingTarget(for aSelector: Selector!) -> Any? { base }
    override func responds(to aSelector: Selector!) -> Bool {
        super.responds(to: aSelector) || base.responds(to: aSelector)
    }
    override func conforms(to aProtocol: Protocol) -> Bool { base.conforms(to: aProtocol) }

    private func encoder() -> MTLComputeCommandEncoder? {
        guard let proxy = ProfilingComputeEncoder(command: base, profiler: profiler) else { return nil }
        return unsafeBitCast(proxy, to: MTLComputeCommandEncoder.self)
    }
    @objc func computeCommandEncoder() -> MTLComputeCommandEncoder? { encoder() }
    @objc(computeCommandEncoderWithDispatchType:)
    func computeCommandEncoder(dispatchType: MTLDispatchType) -> MTLComputeCommandEncoder? { encoder() }
    @objc(computeCommandEncoderWithDescriptor:)
    func computeCommandEncoder(descriptor: MTLComputePassDescriptor) -> MTLComputeCommandEncoder? { encoder() }
}

/// One logical compute encoder backed by a sequence of sampled real encoders, one per dispatch.
private final class ProfilingComputeEncoder: NSObject {
    let command: MTLCommandBuffer
    unowned let profiler: SteelDispatchProfiler
    var current: MTLComputeCommandEncoder
    var slot: Int
    var userLabel = ""
    var pipeline: MTLComputePipelineState?
    var buffers: [Int: (MTLBuffer?, Int)] = [:]
    var bytes: [Int: [UInt8]] = [:]
    var threadgroupMemory: [Int: Int] = [:]

    init?(command: MTLCommandBuffer, profiler: SteelDispatchProfiler) {
        self.command = command
        self.profiler = profiler
        slot = profiler.pending.count
        guard let first = profiler.makeSampledEncoder(command) else { return nil }
        profiler.pending.append(("", "", nil, 0, false))
        current = first
    }

    override func forwardingTarget(for aSelector: Selector!) -> Any? { current }
    override func responds(to aSelector: Selector!) -> Bool {
        super.responds(to: aSelector) || current.responds(to: aSelector)
    }
    override func conforms(to aProtocol: Protocol) -> Bool { current.conforms(to: aProtocol) }

    @objc var label: String? {
        get { userLabel }
        set {
            userLabel = newValue ?? ""
            current.label = newValue
        }
    }
    @objc(setComputePipelineState:) func setComputePipelineState(_ state: MTLComputePipelineState) {
        pipeline = state
        current.setComputePipelineState(state)
    }
    @objc(setBuffer:offset:atIndex:) func setBuffer(_ buffer: MTLBuffer?, offset: Int, index: Int) {
        buffers[index] = (buffer, offset)
        bytes[index] = nil
        current.setBuffer(buffer, offset: offset, index: index)
    }
    @objc(setBufferOffset:atIndex:) func setBufferOffset(_ offset: Int, index: Int) {
        if let bound = buffers[index] { buffers[index] = (bound.0, offset) }
        current.setBufferOffset(offset, index: index)
    }
    @objc(setBuffers:offsets:withRange:)
    func setBuffers(_ list: UnsafePointer<MTLBuffer?>, offsets: UnsafePointer<Int>, range: NSRange) {
        for i in 0..<range.length {
            setBuffer(list[i], offset: offsets[i], index: range.location + i)
        }
    }
    @objc(setBytes:length:atIndex:) func setBytes(_ pointer: UnsafeRawPointer, length: Int, index: Int) {
        bytes[index] = Array(UnsafeRawBufferPointer(start: pointer, count: length))
        buffers[index] = nil
        current.setBytes(pointer, length: length, index: index)
    }
    @objc(setThreadgroupMemoryLength:atIndex:) func setThreadgroupMemoryLength(_ length: Int, index: Int) {
        threadgroupMemory[index] = length
        current.setThreadgroupMemoryLength(length, index: index)
    }

    /// Record the dispatch in this encoder's slot, end it and open the next one with the state replayed.
    private func dispatched(groups: Int?, threads: Int, indirect: Bool) {
        profiler.pending[slot] = (pipeline?.label ?? "?", userLabel, groups, threads, indirect)
        current.endEncoding()
        slot = profiler.pending.count
        profiler.pending.append(("", "", nil, 0, false))
        guard let next = profiler.makeSampledEncoder(command) ?? command.makeComputeCommandEncoder() else {
            preconditionFailure("profiling: no compute encoder")
        }
        current = next
        if !userLabel.isEmpty { next.label = userLabel }
        if let pipeline { next.setComputePipelineState(pipeline) }
        for (index, bound) in buffers { next.setBuffer(bound.0, offset: bound.1, index: index) }
        for (index, data) in bytes {
            data.withUnsafeBytes { next.setBytes($0.baseAddress!, length: data.count, index: index) }
        }
        for (index, length) in threadgroupMemory { next.setThreadgroupMemoryLength(length, index: index) }
    }
    @objc(dispatchThreads:threadsPerThreadgroup:)
    func dispatchThreads(_ grid: MTLSize, threadsPerThreadgroup group: MTLSize) {
        current.dispatchThreads(grid, threadsPerThreadgroup: group)
        let perGroup = group.width * group.height * group.depth
        dispatched(
            groups: (grid.width * grid.height * grid.depth + perGroup - 1) / perGroup, threads: perGroup,
            indirect: false)
    }
    @objc(dispatchThreadgroups:threadsPerThreadgroup:)
    func dispatchThreadgroups(_ groups: MTLSize, threadsPerThreadgroup group: MTLSize) {
        current.dispatchThreadgroups(groups, threadsPerThreadgroup: group)
        dispatched(
            groups: groups.width * groups.height * groups.depth,
            threads: group.width * group.height * group.depth, indirect: false)
    }
    @objc(dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:)
    func dispatchThreadgroups(
        indirectBuffer: MTLBuffer, indirectBufferOffset: Int, threadsPerThreadgroup group: MTLSize
    ) {
        current.dispatchThreadgroups(
            indirectBuffer: indirectBuffer, indirectBufferOffset: indirectBufferOffset,
            threadsPerThreadgroup: group)
        dispatched(groups: nil, threads: group.width * group.height * group.depth, indirect: true)
    }
    @objc func endEncoding() { current.endEncoding() }
    // Debug groups would straddle the per-dispatch encoders; the profile names stages by label.
    @objc(pushDebugGroup:) func pushDebugGroup(_ name: String) {}
    @objc func popDebugGroup() {}
}

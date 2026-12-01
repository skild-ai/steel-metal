// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// GPU timestamp intervals for a sequence of labeled compute encoders in one
/// command. Apple GPU timestamp sample buffers expose seven encoder intervals
/// each, so labels beyond seven roll into further buffers. Resolve after the
/// command completes; durations are scaled so their sum matches the
/// command's GPU time, which absorbs the sampler's own clock domain.
final class SteelStageSampler {
    private let device: MTLDevice
    private let counterSet: MTLCounterSet
    private var buffers: [MTLCounterSampleBuffer] = []
    private(set) var labels: [String] = []

    init(device: MTLDevice) throws {
        guard
            let timestamps = device.counterSets?.first(where: {
                $0.name.lowercased().contains("timestamp")
            })
        else {
            throw SteelMetalRunError.profilingUnavailable("timestamp counter set is unavailable")
        }
        self.device = device
        counterSet = timestamps
    }

    /// Encoder whose start and end timestamps land in the next interval.
    func makeStageEncoder(
        _ command: MTLCommandBuffer, _ label: String
    ) throws
        -> MTLComputeCommandEncoder
    {
        let index = labels.count
        if index % 7 == 0 {
            let descriptor = MTLCounterSampleBufferDescriptor()
            descriptor.counterSet = counterSet
            descriptor.storageMode = .shared
            descriptor.sampleCount = 14
            descriptor.label = "Steel stage timestamps \(buffers.count)"
            do { buffers.append(try device.makeCounterSampleBuffer(descriptor: descriptor)) } catch {
                throw SteelMetalRunError.profilingUnavailable(error.localizedDescription)
            }
        }
        let pass = MTLComputePassDescriptor()
        let attachment = pass.sampleBufferAttachments[0]!
        attachment.sampleBuffer = buffers[index / 7]
        attachment.startOfEncoderSampleIndex = (index % 7) * 2
        attachment.endOfEncoderSampleIndex = (index % 7) * 2 + 1
        guard let encoder = command.makeComputeCommandEncoder(descriptor: pass) else {
            throw SteelMetalRunError.commandEncoderUnavailable
        }
        encoder.label = label
        labels.append(label)
        return encoder
    }

    /// GPU clock calibration: seconds per timestamp tick, from two host/GPU
    /// timestamp pairs taken around the command. Zero when unavailable.
    struct Calibration {
        var cpu0: MTLTimestamp = 0, gpu0: MTLTimestamp = 0
        var cpu1: MTLTimestamp = 0, gpu1: MTLTimestamp = 0
        var secondsPerTick: Double {
            gpu1 > gpu0 ? Double(cpu1 - cpu0) * 1e-9 / Double(gpu1 - gpu0) : 0
        }
    }
    func begin(_ calibration: inout Calibration) {
        let sample = device.sampleTimestamps()
        calibration.cpu0 = sample.cpu
        calibration.gpu0 = sample.gpu
    }
    func end(_ calibration: inout Calibration) {
        let sample = device.sampleTimestamps()
        calibration.cpu1 = sample.cpu
        calibration.gpu1 = sample.gpu
    }

    /// Seconds per label in encoder order. With a valid calibration the
    /// intervals are absolute; otherwise they are scaled to `total`.
    func resolve(total: Double, calibration: Calibration? = nil) throws -> [(label: String, seconds: Double)] {
        var timestamps: [UInt64] = []
        for (index, buffer) in buffers.enumerated() {
            let count = min(7, labels.count - index * 7) * 2
            guard let data = try buffer.resolveCounterRange(0..<count) else {
                throw SteelMetalRunError.profilingUnavailable("timestamp counter resolve failed")
            }
            timestamps += data.withUnsafeBytes { Array($0.bindMemory(to: UInt64.self).prefix(count)) }
        }
        guard timestamps.count == labels.count * 2,
            timestamps.allSatisfy({ $0 != UInt64.max }),
            labels.indices.allSatisfy({ timestamps[$0 * 2 + 1] >= timestamps[$0 * 2] })
        else {
            throw SteelMetalRunError.profilingUnavailable("timestamp samples are invalid")
        }
        let sampled = labels.indices.reduce(UInt64(0)) { $0 + timestamps[$1 * 2 + 1] - timestamps[$1 * 2] }
        let absolute = calibration?.secondsPerTick ?? 0
        let scale = absolute > 0 ? absolute : (sampled > 0 ? total / Double(sampled) : 0)
        return labels.indices.map { (labels[$0], Double(timestamps[$0 * 2 + 1] - timestamps[$0 * 2]) * scale) }
    }
}

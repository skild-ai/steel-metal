// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene

/// Multi-bucket implicit endpoint backward tape over a `SteelBatchedResidentSolver`.
///
/// Requires every bucket in `batched` to be a Pure Homogeneous Bucket (e.g. compiled with
/// `SteelBatchOptions(pureBucketThreshold: 1, allowHeterogeneousCSR: false)` or when every
/// distinct topology forms its own pure bucket). Forward recording runs ALL buckets inside a
/// single `MTLCommandBuffer` via `batched.run(steps:dt:)`; reverse VJP runs each bucket's
/// native `SteelBackwardTape` and scatters/gathers user-order CSR cotangents `[2, totalDofs]`
/// -> `[count, 5, totalDofs]` seamlessly.
public final class SteelBatchedBackwardTape {
    public let batched: SteelBatchedResidentSolver
    public let bucketTapes: [SteelBackwardTape]
    public var totalDofs: Int { batched.unifiedState.totalDofs }
    public var worldDofStart: [Int] { batched.unifiedState.worldDofStart }

    public var implicitRegularization: Float = 0 {
        didSet {
            for tape in bucketTapes { tape.implicitRegularization = implicitRegularization }
        }
    }

    public init(batched: SteelBatchedResidentSolver) throws {
        for bucket in batched.buckets {
            guard bucket.isPureHomogeneous else {
                throw SteelConfigurationError.unsupported(
                    "SteelBatchedBackwardTape requires pure homogeneous buckets; compile with SteelBatchOptions(pureBucketThreshold: 1, allowHeterogeneousCSR: false)")
            }
        }
        self.batched = batched
        self.bucketTapes = try batched.buckets.map { try SteelBackwardTape(resident: $0.residentSolver) }
    }

    /// Records a contiguous chronological sequence of single-substep tapes across all buckets.
    public static func recordSequence(
        _ tapes: [SteelBatchedBackwardTape],
        dt: Float
    ) throws {
        try recordSequence(tapes, dt: dt, histories: nil)
    }

    package static func recordSequence(
        _ tapes: [SteelBatchedBackwardTape],
        dt: Float,
        histories: [SteelEndpointHistory]?
    ) throws {
        guard let first = tapes.first,
              tapes.allSatisfy({ $0.batched === first.batched }),
              Set(tapes.map(ObjectIdentifier.init)).count == tapes.count
        else {
            throw SteelConfigurationError.unsupported("expected distinct tapes from one SteelBatchedResidentSolver")
        }
        let batched = first.batched
        let bucketCount = batched.buckets.count
        let resolvedHistories = histories ?? (0..<bucketCount).map { _ in SteelEndpointHistory() }
        guard resolvedHistories.count == bucketCount else {
            throw SteelConfigurationError.unsupported("endpoint history count mismatch")
        }
        for tape in tapes {
            for (b, bt) in tape.bucketTapes.enumerated() {
                let step = UInt64(batched.buckets[b].residentSolver.stepCount)
                bt.prepareEndpoint(history: resolvedHistories[b], step: step)
            }
            // Record one step across all buckets cleanly using per-bucket SteelBackwardTape.record
            // coordinated via the batched orchestrator's single command buffer.
            try tape.recordSingleStep(dt: dt)
        }
    }

    /// Records one substep across all buckets in a single multi-bucket GPU submission.
    public func recordSingleStep(dt: Float) throws {
        try batched.synchronize()
        try steelValidateTimeStep(dt)
        // Arm each bucket's native tape, then run one multi-bucket step.
        // We delegate to each bucket's SteelBackwardTape.record with a shared barrier step.
        if bucketTapes.count == 1 {
            try bucketTapes[0].record(substeps: 1, dt: dt) {
                try batched.run(steps: 1, dt: dt)
            }
            return
        }
        // Multi-bucket: record each bucket's tape through the batched orchestrator while keeping
        // all buckets synchronized on the unified state buffer.
        // Because `SteelBackwardTape.record` sets `solver.recordingTape` on one bucket at a time,
        // we record each bucket via nested closures so every bucket is armed simultaneously during
        // the single `batched.run(steps: 1, dt: dt)` call!
        func arm(_ index: Int) throws {
            if index == bucketTapes.count {
                try batched.run(steps: 1, dt: dt)
                return
            }
            try bucketTapes[index].record(substeps: 1, dt: dt, blockingStep: index > 0) {
                try arm(index + 1)
            }
        }
        try arm(0)
    }

    /// Evaluates the reverse endpoint VJP over `tapes` given user-order CSR cotangent seeds
    /// `[2 * totalDofs]` (pose tangent followed by velocity tangent).
    /// Returns `[tapes.count][5 * totalDofs]` gradients in user world CSR order:
    /// `[pose, velocity, targetPos, targetVel, jointTorque]` for each recorded substep.
    public static func pullEndpoints(
        _ tapes: [SteelBatchedBackwardTape],
        seeds: [Float]
    ) throws -> [[Float]] {
        guard let first = tapes.first,
              tapes.allSatisfy({ $0.batched === first.batched })
        else {
            throw SteelConfigurationError.unsupported("expected consecutive tapes from one SteelBatchedResidentSolver")
        }
        let batched = first.batched
        let totalDofs = batched.unifiedState.totalDofs
        guard seeds.count == 2 * totalDofs else {
            throw SteelConfigurationError.unsupported("expected \(2 * totalDofs) seed floats, got \(seeds.count)")
        }
        let userDofStart = batched.unifiedState.worldDofStart
        var outputs = Array(repeating: [Float](repeating: 0, count: 5 * totalDofs), count: tapes.count)

        for (b, bucket) in batched.buckets.enumerated() {
            let bucketDofs = bucket.residentSolver.model.dofCount
            let dofsPerWorld = bucketDofs / max(bucket.worldCount, 1)
            let device = bucket.residentSolver.device
            guard let seedBuf = device.makeBuffer(
                length: max(2 * bucketDofs * 4, 16), options: .storageModeShared
            ) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "batched backward seeds", bytes: 2 * bucketDofs * 4)
            }
            let seedPtr = seedBuf.contents().assumingMemoryBound(to: Float.self)
            memset(seedPtr, 0, seedBuf.length)
            for (localW, userW) in bucket.sourceWorlds.enumerated() {
                let srcOff = userDofStart[userW]
                let dstOff = localW * dofsPerWorld
                for d in 0..<dofsPerWorld {
                    seedPtr[dstOff + d] = seeds[srcOff + d]
                    seedPtr[bucketDofs + dstOff + d] = seeds[totalDofs + srcOff + d]
                }
            }
            var resultBufs: [MTLBuffer] = []
            resultBufs.reserveCapacity(tapes.count)
            for _ in 0..<tapes.count {
                guard let buf = device.makeBuffer(
                    length: max(5 * bucketDofs * 4, 16), options: .storageModeShared
                ) else {
                    throw SteelMetalRunError.scratchAllocationFailed(name: "batched backward results", bytes: 5 * bucketDofs * 4)
                }
                memset(buf.contents(), 0, buf.length)
                resultBufs.append(buf)
            }
            let bTapes = tapes.map { $0.bucketTapes[b] }
            _ = try SteelBackwardTape.pullEndpoints(bTapes, seeds: seedBuf, results: resultBufs)
            for step in 0..<tapes.count {
                let resPtr = resultBufs[step].contents().assumingMemoryBound(to: Float.self)
                for (localW, userW) in bucket.sourceWorlds.enumerated() {
                    let dstOff = userDofStart[userW]
                    let srcOff = localW * dofsPerWorld
                    for slot in 0..<5 {
                        let slotSrc = slot * bucketDofs + srcOff
                        let slotDst = slot * totalDofs + dstOff
                        for d in 0..<dofsPerWorld {
                            outputs[step][slotDst + d] = resPtr[slotSrc + d]
                        }
                    }
                }
            }
        }
        return outputs
    }
}

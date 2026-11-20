import Foundation
import Metal
import SteelCore

/// Per-world contact failure isolation for the resident loop with an
/// external producer (steel_resident.metal, `resident_contact_*`).
///
/// Encoded between the producer's query and the contact preparation of every
/// substep: a world whose contacts are incomplete this substep (the producer
/// flagged it, or it has more accepted pairs than
/// `SteelCapacity.maxContactPairsPerWorld`) has its pairs dropped and is
/// recorded; other worlds are untouched. Without it one world's overflow
/// fails the whole batch. The run's record is read by the failure policy.
final class SteelResidentContactGuard {
    private struct Parameters {
        var worlds, capacity, sourceCapacity, shapes, bodiesPerWorld, producerFailures, pad0, pad1: UInt32
    }
    private let count, flag, isolate: MTLComputePipelineState
    private let counts, stepFailed, bodyMap, responds, noProducerFailures: MTLBuffer
    /// `[worlds, 2]` UInt32: failure bits (1 producer, 2 pair capacity) and
    /// the peak accepted pair demand of the runs since the last clear.
    let diagnostics: MTLBuffer
    /// One UInt32 per world from the producer, or nil.
    let producerFailures: MTLBuffer?
    private var parameters: Parameters
    let worldCount: Int

    static let producerFailureBit: UInt32 = 1
    static let pairCapacityBit: UInt32 = 2

    init(solver: SteelMetalSolver, producerFailures: MTLBuffer?) throws {
        let device = solver.device, model = solver.model
        let library = try SteelShaderResources.library(
            device: device, source: SteelShaderResources.source("steel_resident"), options: nil)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: name) else {
                throw SteelMetalRunError.invalidContactBuffers("missing resident kernel \(name)")
            }
            return try device.makeLabeledPipeline(function)
        }
        count = try pipeline("resident_contact_count")
        flag = try pipeline("resident_contact_flag")
        isolate = try pipeline("resident_contact_isolate")
        func shared(_ bytes: Int, _ name: String) throws -> MTLBuffer {
            BufferLedger.record("resident \(name)", bytes: max(bytes, 16))
            guard let buffer = device.makeBuffer(length: max(bytes, 16), options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: name, bytes: bytes)
            }
            memset(buffer.contents(), 0, buffer.length)
            buffer.label = "Steel resident \(name)"
            return buffer
        }
        worldCount = model.worldCount
        counts = try shared(worldCount * 4, "contact pair counts")
        stepFailed = try shared(worldCount * 4, "contact step failures")
        diagnostics = try shared(worldCount * 8, "contact diagnostics")
        noProducerFailures = try shared(4, "no producer failures")
        func filled<T>(_ values: [T], _ name: String) throws -> MTLBuffer {
            let buffer = try shared(values.count * MemoryLayout<T>.stride, name)
            values.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress { buffer.contents().copyMemory(from: base, byteCount: bytes.count) }
            }
            return buffer
        }
        bodyMap = try filled(model.contactBodyOfShape, "contact body map")
        responds = try filled(model.bodyHasResponseDof.map { $0 ? UInt32(1) : 0 }, "contact responds")
        if let producerFailures {
            guard producerFailures.device.registryID == device.registryID, producerFailures.length >= worldCount * 4
            else {
                throw SteelMetalRunError.invalidContactBuffers("producer world-failure buffer device or size mismatch")
            }
        }
        self.producerFailures = producerFailures
        parameters = Parameters(
            worlds: UInt32(worldCount), capacity: UInt32(solver.capacity.maxContactPairsPerWorld),
            sourceCapacity: 0, shapes: UInt32(model.contactBodyOfShape.count),
            bodiesPerWorld: UInt32(model.bodyCount / max(worldCount, 1)),
            producerFailures: producerFailures == nil ? 0 : 1, pad0: 0, pad1: 0)
    }

    func updateResponse(_ values: [Bool]) {
        let records = responds.contents().assumingMemoryBound(to: UInt32.self)
        for (b, moves) in values.enumerated() { records[b] = moves ? 1 : 0 }
    }

    /// An abandoned command may have left the substep counters partially written.
    func encodeClearCounts(into blit: MTLBlitCommandEncoder) {
        blit.fill(buffer: counts, range: 0..<counts.length, value: 0)
    }

    func encode(_ batch: RigidContactMetalBatch, into encoder: MTLComputeCommandEncoder) throws {
        let storage = batch.storage
        guard let worlds = storage.pairWorlds else {
            throw SteelMetalRunError.invalidContactBuffers("resident contacts require explicit world metadata")
        }
        parameters.sourceCapacity = UInt32(storage.pairCapacity)
        let sources = max(storage.pairCapacity, 1)
        func dispatch(_ pipeline: MTLComputePipelineState, _ threads: Int) {
            encoder.setComputePipelineState(pipeline)
            encoder.setBytes(&parameters, length: MemoryLayout<Parameters>.stride, index: 0)
            encoder.dispatchThreads(
                MTLSize(width: threads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(
                    width: min(pipeline.maxTotalThreadsPerThreadgroup, 64), height: 1, depth: 1))
        }
        for (index, buffer) in [
            batch.header, storage.pairContactCounts, worlds, storage.pairShapes, bodyMap,
            responds, counts,
        ].enumerated() {
            encoder.setBuffer(buffer, offset: 0, index: index + 1)
        }
        dispatch(count, sources)
        for (index, buffer) in [counts, producerFailures ?? noProducerFailures, stepFailed, diagnostics].enumerated() {
            encoder.setBuffer(buffer, offset: 0, index: index + 1)
        }
        dispatch(flag, worldCount)
        for (index, buffer) in [batch.header, storage.pairContactCounts, worlds, stepFailed].enumerated() {
            encoder.setBuffer(buffer, offset: 0, index: index + 1)
        }
        dispatch(isolate, sources)
    }

    /// Failure bits and peak pair demand per world since the last clear.
    func read() -> [(bits: UInt32, demand: Int)] {
        let words = diagnostics.contents().assumingMemoryBound(to: UInt32.self)
        return (0..<worldCount).map { (words[$0 * 2], Int(words[$0 * 2 + 1])) }
    }
}

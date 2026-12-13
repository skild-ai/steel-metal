// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

/// Internal building block for the resident serial pipeline. Counts, stable
/// producer ordering, pair identities and feature history remain device-owned.
/// History uses bounded world-local slots; a GPU prefix compacts active pairs
/// for downstream dispatch without a host count read.
final class SteelDeviceContactPreparation {
    private struct Parameters {
        var worlds, capacity, sourceCapacity, shapes, bodiesPerWorld, hashCapacity: UInt32
    }
    private let clear, scatter, validate, prepare, prefix, compact: MTLComputePipelineState
    private let pairsRank, pairsBegin, pairsInsertOld, pairsIdentify, pairsAllocate, pairsSlots, pairsRelease,
        pairsCompact: MTLComputePipelineState
    private let pageMetadata: MTLComputePipelineState
    private struct ContactPages {
        let header, counts, shapes, worlds, keys: MTLBuffer
        init(device: MTLDevice, count: Int) throws {
            func allocate(_ size: Int) throws -> MTLBuffer {
                guard let buffer = device.makeBuffer(length: size, options: .storageModePrivate) else {
                    throw SteelMetalRunError.scratchAllocationFailed(name: "contact page metadata", bytes: size)
                }
                return buffer
            }
            header = try allocate(16)
            counts = try allocate(count * 4)
            shapes = try allocate(count * 8)
            worlds = try allocate(count * 4)
            keys = try allocate(count * 8)
        }
    }
    private var pages: ContactPages?
    private var physicalPairCapacity = 0
    private let lookup, lookupNew, freeList: MTLBuffer
    private let maxHashCapacity: Int
    /// Few worlds with many pairs prepare pair-parallel; many small worlds
    /// keep one serial owner per world, which is cheaper at that scale.
    let pairParallel: Bool
    let historyState: MTLBuffer
    private let counts, bodyMap, responds, dispatchArgs: MTLBuffer
    /// Identity history per world-local pair slot (the resident loop copies
    /// it when branching and snapshotting): keys, features, reservations.
    let keys, features, reserved: MTLBuffer
    /// Per world-local pair slot: nonzero while the slot holds a live identity.
    let occupied: MTLBuffer
    let errors, totalPairs, solveDispatch: MTLBuffer
    private let sourcePairs, bodyA, bodyB, identities, slots, worlds: MTLBuffer
    private var parameters: Parameters
    /// The header of the batch last prepared: [pairs kept, pairs demanded, failure bits, 0].
    private var producerHeader: MTLBuffer?

    func invalidateContactHistory(_ edit: SteelEditedContactHistory, worlds: Set<Int>) {
        let keys = keys.contents().assumingMemoryBound(to: SIMD2<Int32>.self)
        let live = occupied.contents().assumingMemoryBound(to: UInt32.self)
        let stride = Int(parameters.capacity), sources = solver.model.contactShapeSources
        for w in worlds {
            let base = w * stride
            forEachOccupiedContactSlot(live + base, count: stride) { slot, _ in
                let id = base + slot
                let key = keys[id]
                let shapeCount = max(1, Int(parameters.shapes))
                let a = key.x >= 0 ? Int(key.x) % shapeCount : Int(key.x)
                let b = key.y >= 0 ? Int(key.y) % shapeCount : Int(key.y)
                guard edit.affects(a, b, sources: sources) else { return }
                solver.invalidateContactHistory(pair: id)
            }
        }
    }

    /// What the producer's header says about a failed preparation (error bit 1: the header itself).
    var producerFailure: String {
        guard let header = producerHeader?.contents().assumingMemoryBound(to: UInt32.self) else { return "no batch" }
        var causes: [String] = []
        if Int(header[1]) > physicalPairCapacity || Int(header[0]) > physicalPairCapacity {
            causes.append("\(header[1]) body pairs demanded, the producer holds \(physicalPairCapacity)")
        }
        if header[2] & 1 != 0 { causes.append("a convex query found no certified witness") }
        if header[2] & 2 != 0 { causes.append("a pair joined two worlds") }
        if header[2] & 4 != 0 { causes.append("a world demanded more pairs than a world may have") }
        return causes.isEmpty
            ? "the header is in order now (kept \(header[0]) of \(header[1]) pairs)" : causes.joined(separator: "; ")
    }
    private let solver: SteelMetalSolver

    init(solver: SteelMetalSolver) throws {
        guard solver.model.worldCount > 0, solver.externalPairCapacity > 0 else {
            throw SteelMetalRunError.invalidContactBuffers("resident contacts require nonempty world/pair capacity")
        }
        self.solver = solver
        let device = solver.device
        let newtonPatchWords = solver.options.frictionModel != .steelMetal
            ? SteelMetalSolver.frictionPatchPairStride / 4 : 0
        let constants =
            "#define PREP_FATAL_MASK \(solver.capacity.constraintFamilies == nil || solver.articulatedTorsionK != nil ? "0xffffffffu" : "0xffffffefu")\n"
            + "#define WARM_ROWS \(SteelWarmLayout.rowsPerPair)\n"
            + "#define POINT_ROWS \(SteelWarmLayout.pointRowsPerPair)\n"
            + "#define CONTACT_ROWS \(SteelWarmLayout.rowsPerContact)\n"
            + "#define ANCHOR_WORDS \(solver.options.frictionModel == .steelMetal ? SteelMetalSolver.patchFrictionAnchorStride / 4 : 0)\n"
            + "#define NEWTON_PATCH_WORDS \(newtonPatchWords)\n"
            + "#define NEWTON_PATCH_SLOT_MAJOR \(solver.usesSparsePairSlots ? 1 : 0)\n"
            + "#define WARM_SLOT_MAJOR \(solver.usesSparseWarmStore ? 1 : 0)\n"
            + "#define NEWTON_WARM_NORMALS \(solver.bNewtonWarmNormals != nil ? 1 : 0)\n"
        let source = try [constants, SteelShaderResources.source("Shared/ContactHistory"),
                          SteelShaderResources.source("Serial/ContactPrepare")].joined(separator: "\n")
        let library = try SteelShaderResources.library(device: device, source: source, options: nil)
        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try device.makeLabeledPipeline(library.makeFunction(name: name)!)
        }
        pageMetadata = try pipeline("contact_page_metadata")
        prefix = try pipeline("contact_world_prefix")
        compact = try pipeline("contact_world_compact")
        clear = try pipeline("contact_world_clear")
        scatter = try pipeline("contact_world_scatter")
        validate = try pipeline("contact_world_validate")
        prepare = try pipeline("contact_world_prepare")
        pairsRank = try pipeline("contact_pairs_rank")
        pairsBegin = try pipeline("contact_pairs_begin")
        pairsInsertOld = try pipeline("contact_pairs_insert_old")
        pairsIdentify = try pipeline("contact_pairs_identify")
        pairsAllocate = try pipeline("contact_pairs_allocate")
        pairsSlots = try pipeline("contact_pairs_slots")
        pairsRelease = try pipeline("contact_pairs_release")
        pairsCompact = try pipeline("contact_pairs_compact")
        pairParallel =
            solver.model.worldCount <= 4
            && [pairsRank, pairsBegin, pairsAllocate].allSatisfy { $0.maxTotalThreadsPerThreadgroup >= 1024 }
        func zeros(_ bytes: Int, line: Int = #line) throws -> MTLBuffer {
            BufferLedger.record(
                "contact preparation, SteelDeviceContactPreparation.swift:\(line)", bytes: max(bytes, 4))
            guard let buffer = device.makeBuffer(length: max(bytes, 4), options: .storageModeShared) else {
                throw SteelMetalRunError.scratchAllocationFailed(name: "device contacts", bytes: bytes)
            }
            memset(buffer.contents(), 0, buffer.length)
            return buffer
        }
        let model = solver.model, capacity = solver.externalPairCapacity
        var hashCapacity = 1
        while hashCapacity < solver.capacity.maxContactPairsPerWorld * 2 { hashCapacity *= 2 }
        maxHashCapacity = hashCapacity
        if !pairParallel && solver.usesSparsePairSlots {
            lookup = try solver.makeAuxiliaryPairSlotBuffer(
                count: capacity, bytesPerSlot: 32, label: "contact preparation lookup")
        } else {
            lookup = try zeros(model.worldCount * hashCapacity * 8)
        }
        lookupNew = pairParallel ? try zeros(model.worldCount * hashCapacity * 8) : try zeros(8)
        freeList = pairParallel ? try zeros(capacity * 4) : try zeros(4)
        historyState = try zeros(model.worldCount * 8)
        counts = try zeros(model.worldCount * 4)
        keys = try zeros(capacity * 8)
        occupied = try zeros(capacity * 4)
        features = try solver.makeAuxiliaryPairSlotBuffer(count: capacity, bytesPerSlot: 32, label: "contact preparation features")
        reserved = try zeros(capacity * 4)
        totalPairs = try zeros(4)
        solveDispatch = try zeros(24)
        sourcePairs = try zeros(capacity * 4)
        bodyA = try zeros(capacity * 4)
        bodyB = try zeros(capacity * 4)
        identities = try zeros(capacity * 4)
        slots = try solver.makeAuxiliaryPairSlotBuffer(count: capacity, bytesPerSlot: 32, label: "contact preparation slots")
        worlds = try zeros(capacity * 4)
        errors = try zeros(4)
        dispatchArgs = try zeros(12)
        bodyMap = try zeros(model.contactBodyOfShape.count * 4)
        let bodyMapBuffer = bodyMap
        model.contactBodyOfShape.withUnsafeBytes { bytes in
            if let source = bytes.baseAddress {
                bodyMapBuffer.contents().copyMemory(from: source, byteCount: bytes.count)
            }
        }
        responds = try zeros(model.bodyCount * 4)
        let responseValues = model.bodyHasResponseDof.map { $0 ? UInt32(1) : 0 }
        let responseBuffer = responds
        responseValues.withUnsafeBytes { bytes in
            if let source = bytes.baseAddress {
                responseBuffer.contents().copyMemory(from: source, byteCount: bytes.count)
            }
        }
        parameters = Parameters(
            worlds: UInt32(model.worldCount),
            capacity: UInt32(solver.capacity.maxContactPairsPerWorld), sourceCapacity: 0,
            shapes: UInt32(model.contactBodyOfShape.count),
            bodiesPerWorld: UInt32(model.bodyCount / max(model.worldCount, 1)),
            hashCapacity: UInt32(hashCapacity))
    }

    func resetHistory() {
        memset(occupied.contents(), 0, occupied.length)
    }

    /// Owner must clear errors on the GPU at batch start, and inspect only after
    /// completion. Never mix this identity domain with the host stream adapter.
    @discardableResult
    func encode(_ batch: RigidContactMetalBatch, into encoder: MTLComputeCommandEncoder) throws -> SteelStepContacts {
        let storage = batch.storage
        let stride = storage.contactStride
        let extra = storage.overflow
        let maxContacts = extra?.maxContactsPerPair ?? stride
        let extraRows = extra?.rowCapacity ?? 0
        guard let sourceWorlds = storage.pairWorlds, storage.pairCapacity > 0,
            stride >= 8, stride.isMultiple(of: 8), stride <= Int(Int32.max),
            maxContacts >= stride, maxContacts.isMultiple(of: 8), maxContacts <= Int(Int32.max),
            extraRows >= 0, extraRows < Int(Int32.max), extraRows.isMultiple(of: 8),
            extra == nil || (stride == 8 && extraRows > 0),
            storage.pairCapacity <= (Int(Int32.max) - extraRows) / stride,
            Int(parameters.shapes) <= Int(Int32.max) / (maxContacts / 8)
        else {
            throw SteelMetalRunError.invalidContactBuffers(
                "resident contacts require explicit world metadata and positive capacity")
        }
        let rowCapacity = storage.pairCapacity * stride + extraRows
        var buffers: [(MTLBuffer, Int)] = [
            (batch.header, 16), (storage.records, rowCapacity * 64),
            (storage.materials, rowCapacity * 8), (storage.pairShapes, storage.pairCapacity * 8),
            (storage.pairContactCounts, storage.pairCapacity * 4), (storage.pairFeatures, rowCapacity * 4),
            (sourceWorlds, storage.pairCapacity * 4),
        ]
        if let extra { buffers.append((extra.pairOffsets, storage.pairCapacity * 4)) }
        guard buffers.allSatisfy({ $0.0.device.registryID == solver.device.registryID && $0.0.length >= $0.1 }) else {
            throw SteelMetalRunError.invalidContactBuffers("resident contact buffer device or capacity mismatch")
        }
        let blocks = maxContacts / 8
        physicalPairCapacity = storage.pairCapacity
        let pageCount = rowCapacity / 8
        parameters.sourceCapacity = UInt32(pageCount)
        producerHeader = batch.header
        func dispatch(_ pipeline: MTLComputePipelineState, _ count: Int) {
            encoder.setComputePipelineState(pipeline)
            encoder.dispatchThreads(
                MTLSize(width: count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(
                    width: min(pipeline.maxTotalThreadsPerThreadgroup, 64), height: 1, depth: 1))
        }
        let worldCount = solver.model.worldCount, capacity = Int(parameters.capacity)
        func bind(_ buffers: [MTLBuffer], from first: Int = 1) {
            for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: index + first) }
        }
        func dispatchWorldGroups(_ pipeline: MTLComputePipelineState) {
            encoder.setComputePipelineState(pipeline)
            encoder.dispatchThreadgroups(
                MTLSize(width: worldCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
        }
        var header = batch.header, contactCounts = storage.pairContactCounts
        var shapes = storage.pairShapes, worlds = sourceWorlds, historyKeys = shapes
        if blocks > 1 || extra != nil {
            let layoutPages: ContactPages
            if let pages, pages.counts.length / 4 >= pageCount {
                layoutPages = pages
            } else {
                layoutPages = try ContactPages(device: solver.device, count: pageCount)
                pages = layoutPages
            }
            var layout = SIMD4(UInt32(storage.pairCapacity), UInt32(blocks), parameters.shapes, UInt32(extraRows))
            encoder.setBytes(&layout, length: MemoryLayout.size(ofValue: layout), index: 0)
            bind([header, contactCounts, shapes, worlds, storage.pairFeatures,
                  layoutPages.header, layoutPages.counts, layoutPages.shapes, layoutPages.worlds, layoutPages.keys, errors,
                  extra?.pairOffsets ?? contactCounts])
            encoder.setComputePipelineState(pageMetadata)
            encoder.dispatchThreadgroups(MTLSize(width: storage.pairCapacity, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: pageMetadata.threadExecutionWidth, height: 1, depth: 1))
            (header, contactCounts, shapes, worlds, historyKeys) =
                (layoutPages.header, layoutPages.counts, layoutPages.shapes, layoutPages.worlds, layoutPages.keys)
        }
        if pairParallel {
            encoder.setBytes(&parameters, length: MemoryLayout<Parameters>.stride, index: 0)
            bind([
                header, contactCounts, worlds, counts, sourcePairs, errors,
                shapes, bodyMap, responds, storage.pairFeatures,
            ])
            dispatchWorldGroups(pairsRank)
            bind([lookup, lookupNew, historyState, reserved])
            dispatchWorldGroups(pairsBegin)
            bind([historyState, occupied, keys, lookup])
            dispatch(pairsInsertOld, worldCount * capacity)
            bind([
                counts, sourcePairs, shapes, bodyMap, bodyA, bodyB, self.worlds,
                identities, slots, keys, reserved, lookup, lookupNew, historyState, errors,
            ])
            encoder.setBuffer(historyKeys, offset: 0, index: 16)
            dispatch(pairsIdentify, worldCount * capacity)
            let warmNormals = solver.bNewtonWarmNormals ?? solver.bWarmStore
            bind([
                counts, sourcePairs, historyKeys, identities, reserved, occupied, keys,
                solver.bWarmStore, solver.bPatchFrictionAnchor, historyState, freeList, errors,
                solver.bFrictionPatches, warmNormals,
            ])
            dispatchWorldGroups(pairsAllocate)
            bind([
                counts, sourcePairs, contactCounts, storage.pairFeatures, identities,
                slots, occupied, features, solver.bWarmStore, solver.bPatchFrictionAnchor, errors,
                solver.bFrictionPatches, warmNormals,
            ])
            dispatch(pairsSlots, worldCount * capacity)
            bind([historyState, reserved, occupied, errors])
            dispatch(pairsRelease, worldCount * capacity)
        } else {
            if solver.usesSparsePairSlots {
                var activeHash = 2
                while activeHash < solver.mappedPairSlots * 2 { activeHash *= 2 }
                parameters.hashCapacity = UInt32(min(maxHashCapacity, activeHash))
            } else {
                parameters.hashCapacity = UInt32(maxHashCapacity)
            }
            encoder.setBuffer(counts, offset: 0, index: 0)
            encoder.setBuffer(header, offset: 0, index: 1)
            encoder.setBuffer(dispatchArgs, offset: 0, index: 2)
            var sourceCapacity = parameters.sourceCapacity
            encoder.setBytes(&sourceCapacity, length: 4, index: 3)
            dispatch(clear, solver.model.worldCount)
            encoder.setBytes(&parameters, length: MemoryLayout<Parameters>.stride, index: 0)
            for (index, buffer) in [
                header, contactCounts, worlds, counts,
                sourcePairs, errors, shapes, bodyMap, responds, storage.pairFeatures,
            ].enumerated() {
                encoder.setBuffer(buffer, offset: 0, index: index + 1)
            }
            encoder.setComputePipelineState(scatter)
            encoder.dispatchThreadgroups(
                indirectBuffer: dispatchArgs, indirectBufferOffset: 0,
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            for (index, buffer) in [
                counts, sourcePairs, shapes, contactCounts,
                storage.pairFeatures, bodyMap, responds, bodyA, bodyB,
                self.worlds, identities, slots,
                solver.bExternalWorldPairStart, keys, occupied, features, reserved, solver.bWarmStore,
                solver.bPatchFrictionAnchor, errors,
            ].enumerated() {
                encoder.setBuffer(buffer, offset: 0, index: index + 1)
            }
            encoder.setBuffer(lookup, offset: 0, index: 21)
            encoder.setBuffer(historyState, offset: 0, index: 22)
            encoder.setBuffer(solver.bFrictionPatches, offset: 0, index: 23)
            encoder.setBuffer(solver.bNewtonWarmNormals ?? solver.bWarmStore, offset: 0, index: 24)
            encoder.setBuffer(historyKeys, offset: 0, index: 25)
            encoder.setBuffer(solver.bRowCount, offset: solver.model.worldCount * 4 * 4, index: 26)
            dispatch(validate, solver.model.worldCount)
            encoder.setBuffer(historyKeys, offset: 0, index: 3)
            dispatch(prepare, solver.model.worldCount)
        }
        for (index, buffer) in [counts, errors, solver.bExternalWorldPairStart, totalPairs, solveDispatch].enumerated()
        {
            encoder.setBuffer(buffer, offset: 0, index: index + 1)
        }
        var closureRows = UInt32(solver.model.closureBodyA.count * 6)
        encoder.setBytes(&closureRows, length: 4, index: 6)
        dispatch(prefix, 32)
        for (index, buffer) in [
            solver.bExternalWorldPairStart, sourcePairs, bodyA, bodyB, identities, slots,
            solver.bExternalSourcePair, solver.bExternalPairBodyA, solver.bExternalPairBodyB,
            solver.bExternalPairIdentity, solver.bExternalContactSlot, solver.bExternalPairWorld,
        ].enumerated() {
            encoder.setBuffer(buffer, offset: 0, index: index + 1)
        }
        if pairParallel { dispatch(pairsCompact, worldCount * capacity) } else { dispatch(compact, worldCount) }
        return .stream(.init(
            records: storage.records, materials: storage.materials, pairContactCounts: contactCounts,
            capacity: solver.externalPairCapacity, deviceCount: totalPairs, indirectDispatch: solveDispatch))
    }
}

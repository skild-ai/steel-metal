// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#if canImport(Metal)
import Metal

/// Extra rows in the same record, material and feature buffers after all inline rows.
/// Each offset is relative to that extra region and starts on an eight-row boundary.
public struct RigidContactMetalOverflow {
    public let pairOffsets: MTLBuffer
    public let rowCapacity: Int
    public let maxContactsPerPair: Int

    package init(pairOffsets: MTLBuffer, rowCapacity: Int, maxContactsPerPair: Int) {
        self.pairOffsets = pairOffsets
        self.rowCapacity = rowCapacity
        self.maxContactsPerPair = maxContactsPerPair
    }
}

/// Shared Metal contact storage. Static
/// witnesses and world normals use replica-local world coordinates.
public struct RigidContactMetalStorage {
    public let records: MTLBuffer
    public let materials: MTLBuffer
    public let pairContactCounts: MTLBuffer
    public let pairShapes: MTLBuffer
    public let pairFeatures: MTLBuffer
    public let pairWorlds: MTLBuffer?
    public let pairCapacity: Int
    /// Number of inline slots per pair. A packed overflow stream uses eight.
    public let contactStride: Int
    public let overflow: RigidContactMetalOverflow?

    public init(
        records: MTLBuffer, materials: MTLBuffer,
        pairContactCounts: MTLBuffer, pairShapes: MTLBuffer,
        pairFeatures: MTLBuffer, pairWorlds: MTLBuffer? = nil,
        pairCapacity: Int, contactStride: Int = 8, overflow: RigidContactMetalOverflow? = nil
    ) {
        self.records = records
        self.materials = materials
        self.pairContactCounts = pairContactCounts
        self.pairShapes = pairShapes
        self.pairFeatures = pairFeatures
        self.pairWorlds = pairWorlds
        self.pairCapacity = pairCapacity
        self.contactStride = contactStride
        self.overflow = overflow
    }
}

/// A completed stream with host-known counts. Use RigidContactMetalBatch for
/// counts produced earlier in the same, unsubmitted command buffer.
public struct RigidContactMetalStream {
    public let storage: RigidContactMetalStorage
    /// Pairs with contacts in the stream, and how many there were to put in it (more when the
    /// stream's capacity was too small). A pair without contacts is not in the stream.
    public let pairCount: Int
    public let candidatePairCount: Int
    public var records: MTLBuffer { storage.records }
    public var materials: MTLBuffer { storage.materials }
    public var pairContactCounts: MTLBuffer { storage.pairContactCounts }
    public var pairShapes: MTLBuffer { storage.pairShapes }
    public var pairFeatures: MTLBuffer { storage.pairFeatures }
    public var pairWorlds: MTLBuffer? { storage.pairWorlds }
    public var pairCapacity: Int { storage.pairCapacity }
    public var contactStride: Int { storage.contactStride }
    public var overflow: RigidContactMetalOverflow? { storage.overflow }

    public init(
        records: MTLBuffer, materials: MTLBuffer,
        pairContactCounts: MTLBuffer, pairShapes: MTLBuffer,
        pairFeatures: MTLBuffer, pairWorlds: MTLBuffer? = nil,
        pairCount: Int, candidatePairCount: Int, pairCapacity: Int, contactStride: Int = 8, overflow: RigidContactMetalOverflow? = nil
    ) {
        storage = RigidContactMetalStorage(
            records: records, materials: materials,
            pairContactCounts: pairContactCounts, pairShapes: pairShapes,
            pairFeatures: pairFeatures, pairWorlds: pairWorlds, pairCapacity: pairCapacity, contactStride: contactStride,
            overflow: overflow)
        self.pairCount = pairCount
        self.candidatePairCount = candidatePairCount
    }
}

/// An ordered GPU-produced batch. Header is four UInt32 values: emitted pair
/// count, demanded pair count, failure bits (1: geometry, 2: cross-world),
/// and the number of reserved overflow rows (zero for fixed-stride batches).
/// The producer owns all buffers. Consume before its next encoded detection.
/// Counts and metadata may be private; no host read is part of this contract.
public struct RigidContactMetalBatch {
    public let storage: RigidContactMetalStorage
    public let header: MTLBuffer
    public init(storage: RigidContactMetalStorage, header: MTLBuffer) {
        self.storage = storage
        self.header = header
    }
}
#endif

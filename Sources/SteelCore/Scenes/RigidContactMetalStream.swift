#if canImport(Metal)
import Metal

/// Shared Metal contact storage. Body-local witnesses have a fixed stride per pair. Static
/// witnesses and world normals use replica-local world coordinates.
public struct RigidContactMetalStorage {
    public let records: MTLBuffer
    public let materials: MTLBuffer
    public let pairContactCounts: MTLBuffer
    public let pairShapes: MTLBuffer
    public let pairFeatures: MTLBuffer
    public let pairWorlds: MTLBuffer?
    public let pairCapacity: Int
    /// Number of record, material and feature slots reserved for each shape pair.
    /// GPU solvers consume this stride in blocks of eight slots.
    public let contactStride: Int

    public init(
        records: MTLBuffer, materials: MTLBuffer,
        pairContactCounts: MTLBuffer, pairShapes: MTLBuffer,
        pairFeatures: MTLBuffer, pairWorlds: MTLBuffer? = nil,
        pairCapacity: Int, contactStride: Int = 8
    ) {
        self.records = records
        self.materials = materials
        self.pairContactCounts = pairContactCounts
        self.pairShapes = pairShapes
        self.pairFeatures = pairFeatures
        self.pairWorlds = pairWorlds
        self.pairCapacity = pairCapacity
        self.contactStride = contactStride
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

    public init(
        records: MTLBuffer, materials: MTLBuffer,
        pairContactCounts: MTLBuffer, pairShapes: MTLBuffer,
        pairFeatures: MTLBuffer, pairWorlds: MTLBuffer? = nil,
        pairCount: Int, candidatePairCount: Int, pairCapacity: Int, contactStride: Int = 8
    ) {
        storage = RigidContactMetalStorage(
            records: records, materials: materials,
            pairContactCounts: pairContactCounts, pairShapes: pairShapes,
            pairFeatures: pairFeatures, pairWorlds: pairWorlds, pairCapacity: pairCapacity, contactStride: contactStride)
        self.pairCount = pairCount
        self.candidatePairCount = candidatePairCount
    }
}

/// An ordered GPU-produced batch. Header is four UInt32 values: emitted pair
/// count, demanded pair count, failure bits (1: geometry, 2: cross-world), zero.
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

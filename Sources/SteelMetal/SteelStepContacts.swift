import Metal
import SteelCore

/// Contact inputs to a serial Metal substep. The primitive kernel writes the
/// staged pairs directly. The stream adapter writes the same staging layout.
enum SteelStepContacts {
    case primitives
    case stream(Stream)

    struct PairRecords {
        let points, materials, contactCounts: MTLBuffer
    }

    struct Stream {
        let manifolds: SteelMetalManifolds<PairRecords>
        /// Resident preparation supplies indirect dispatches for the live pair count.
        let indirectDispatch: MTLBuffer?

        init(records: MTLBuffer, materials: MTLBuffer, pairContactCounts: MTLBuffer, count: Int) {
            manifolds = SteelMetalManifolds(
                records: PairRecords(points: records, materials: materials, contactCounts: pairContactCounts),
                capacity: count, count: .host(count))
            indirectDispatch = nil
        }

        init(
            records: MTLBuffer, materials: MTLBuffer, pairContactCounts: MTLBuffer,
            capacity: Int, deviceCount: MTLBuffer, indirectDispatch: MTLBuffer
        ) {
            manifolds = SteelMetalManifolds(
                records: PairRecords(points: records, materials: materials, contactCounts: pairContactCounts),
                capacity: capacity, count: .device(deviceCount, byteOffset: 0))
            self.indirectDispatch = indirectDispatch
        }
    }

    var stream: Stream? {
        if case .stream(let stream) = self { return stream }
        return nil
    }
}

extension SteelMetalSolver {
    func prepareReductionStorage() throws {
        guard bReductionKeys == nil else { return }
        let groups = model.contactReductionGroups.count == model.contactBodyOfShape.count
            ? model.contactReductionGroups : model.contactBodyOfShape.indices.map(UInt32.init)
        let keyBytes = max(externalPairCapacity, 1) * Self.slotsPerPair * 32
        let groupBytes = max(groups.count, 1) * MemoryLayout<UInt32>.stride
        guard let keys = device.makeBuffer(length: keyBytes, options: .storageModePrivate),
              let table = device.makeBuffer(length: groupBytes, options: .storageModeShared)
        else { throw SteelMetalRunError.scratchAllocationFailed(name: "contact reduction", bytes: keyBytes + groupBytes) }
        groups.withUnsafeBytes { bytes in
            if let base = bytes.baseAddress { table.contents().copyMemory(from: base, byteCount: bytes.count) }
        }
        BufferLedger.record("solver contact reduction", bytes: keyBytes + groupBytes)
        bReductionKeys = keys
        bReductionGroups = table
    }

    /// Both sources finish by writing the solver's staged pair layout. Row
    /// assembly consumes it directly, regardless of how contacts were generated.
    func encodeContactStage(
        into encoder: MTLComputeCommandEncoder,
        stream: SteelStepContacts.Stream?, bodyA: MTLBuffer, bodyB: MTLBuffer, pairWorld: MTLBuffer,
        parameters: Params, detectionInterval: Int, reusesContacts: Bool,
        dispatchPairs: (MTLComputePipelineState) -> Void
    ) {
        func bind(_ buffers: [MTLBuffer], from first: Int = 1) {
            for (offset, buffer) in buffers.enumerated() {
                encoder.setBuffer(buffer, offset: 0, index: first + offset)
            }
        }

        if reusesContacts, let local = bStagedLocal {
            bind([bodyA, bodyB, bBodyQ, bStaged, local])
            dispatchPairs(contactsRefresh)
            return
        }

        if let stream {
            let records = stream.manifolds.records
            bind([
                records.points, records.materials, records.contactCounts, bodyA, bodyB,
                bBodyQ, bStaged, bExternalSourcePair, bInvalidExternalContact, pairWorld,
            ])
            if let motion = bKinematicShapeMotion {
                bind([motion], from: 11)
                var count = UInt32(model.contactBodyOfShape.count)
                encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 12)
            }
            if let adhesion = bModel["shapeAdhesion"] {
                bind([adhesion], from: 13)
                var count = UInt32(model.contactBodyOfShape.count)
                encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 14)
            }
            if !observables.isEmpty { bind([bRowBlockMeta], from: 15) }
            dispatchPairs(externalContacts)
            if options.contactReductionPolicy == .supportPolygon {
                bind([bExternalWorldPairStart, bodyA, bodyB, bStaged, bExternalSourcePair, pairWorld])
                dispatchPairs(reduceSupportPolygon)
            } else if options.contactReductionPolicy == .spatialExtremes, let keys = bReductionKeys, let groups = bReductionGroups {
                bind([bExternalWorldPairStart, bodyA, bodyB, bStaged, bExternalSourcePair, pairWorld,
                      records.points, bBodyQ, groups, keys])
                var cell = options.contactReductionCellSize
                encoder.setBytes(&cell, length: MemoryLayout<Float>.stride, index: 11)
                var groupCount = UInt32(model.contactBodyOfShape.count)
                encoder.setBytes(&groupCount, length: MemoryLayout<UInt32>.stride, index: 12)
                dispatchPairs(reduceContacts)
            }
        } else {
            func modelBuffer(_ name: String) -> MTLBuffer { bModel[name]! }
            bind([
                bodyA, bodyB, bBodyQ, modelBuffer("bodyShapeType"), modelBuffer("bodyShapeSize"),
                modelBuffer("bodyFriction"), modelBuffer("bodyRestitution"), bStaged,
                modelBuffer("staticShapeType"), modelBuffer("staticShapeSize"), modelBuffer("staticPose"),
                modelBuffer("staticFriction"), bBodySpeed, modelBuffer("staticRestitution"), bWarmStore,
            ])
            // Anticipate the full interval over which the local contacts will be reused.
            var detection = parameters
            detection.dt *= Float(detectionInterval)
            encoder.setBytes(&detection, length: MemoryLayout<Params>.stride, index: 0)
            if let bodyAdhesion = bModel["bodyAdhesion"], let staticAdhesion = bModel["staticAdhesion"] {
                bind([bodyAdhesion, staticAdhesion], from: 16)
            }
            if !observables.isEmpty { bind([bRowBlockMeta], from: 18) }
            dispatchPairs(contacts)
            if options.contactReductionPolicy == .spatialExtremes {
                bind([bodyA, bodyB, bBodyQ, bStaged])
                var cell = options.contactReductionCellSize
                encoder.setBytes(&cell, length: MemoryLayout<Float>.stride, index: 5)
                dispatchPairs(reducePrimitiveManifold)
            }
        }
        if detectionInterval > 1, let local = bStagedLocal {
            bind([bodyA, bodyB, bBodyQ, bStaged, local])
            dispatchPairs(contactsCaptureLocal)
        }
    }
}

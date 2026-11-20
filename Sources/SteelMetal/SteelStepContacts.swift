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
    static func reductionPipeline(device: MTLDevice, library: MTLLibrary, perWorld: Bool) throws -> MTLComputePipelineState {
        let values = MTLFunctionConstantValues()
        var enabled = perWorld
        values.setConstantValue(&enabled, type: .bool, index: 10)
        let function = try library.makeFunction(name: "steel_reduce_contacts", constantValues: values)
        return try device.makeLabeledPipeline(function, variant: perWorld ? "per-world materials" : nil)
    }

    /// Keep shared group IDs until a material edit changes only some replicas. Allocate and
    /// specialize before modifying the producer so a failed edit leaves both tables consistent.
    func editReductionMaterials(body: Int, shapes: Set<Int>, worlds: Set<Int>, update: SteelShapeMaterialUpdate,
                                applyProducer: () throws -> Void) throws {
        let initial = model.contactReductionMaterials
        guard body >= 0, options.contactReductionPolicy == .spatialExtremes, !initial.isEmpty,
              model.contactBodyOfShape.filter({ $0 == body }).count > shapes.count else {
            return try applyProducer()
        }
        try prepareReductionStorage()
        let current = bReductionGroups!
        let split = liveReductionMaterials.count <= 1 && worlds.count < model.worldCount
        let table: MTLBuffer
        let pipeline: MTLComputePipelineState
        var materials = liveReductionMaterials.isEmpty ? [initial] : liveReductionMaterials
        if split {
            let bytes = current.length
            guard bytes <= device.maxBufferLength / model.worldCount,
                  let expanded = device.makeBuffer(length: bytes * model.worldCount, options: .storageModeShared)
            else { throw SteelMetalRunError.scratchAllocationFailed(name: "per-world material groups", bytes: bytes) }
            for w in 0..<model.worldCount {
                (expanded.contents() + w * bytes).copyMemory(from: current.contents(), byteCount: bytes)
            }
            pipeline = try Self.reductionPipeline(device: device, library: reductionLibrary, perWorld: true)
            materials = Array(repeating: materials[0], count: model.worldCount)
            table = expanded
        } else {
            table = current
            pipeline = reduceContacts
        }
        try applyProducer()
        for w in materials.count == 1 ? [0] : Array(worlds) {
            for shape in shapes {
                if let friction = update.friction {
                    materials[w][shape].friction = friction
                    materials[w][shape].dynamicFriction = friction
                }
                if let restitution = update.restitution { materials[w][shape].restitution = restitution }
                if let adhesion = update.adhesion { materials[w][shape].adhesion = adhesion }
                if let gap = update.liveGenerationGap { materials[w][shape].generationGap = Double(gap) }
                if let radius = update.minTorsionalPatchRadius { materials[w][shape].torsionRadius = radius }
                materials[w][shape].angular = materials[w][shape].angular.applying(update)
            }
            let ids = model.reductionGroups(for: materials[w])
            let rows = table.contents().assumingMemoryBound(to: UInt32.self) + w * ids.count
            for i in ids.indices { rows[i] = (rows[i] & 0x80000000) | ids[i] }
        }
        liveReductionMaterials = materials
        bReductionGroups = table
        reduceContacts = pipeline
    }

    func prepareReductionStorage() throws {
        guard bReductionKeys == nil else { return }
        var groups = model.contactReductionGroups.count == model.contactBodyOfShape.count
            ? model.contactReductionGroups : model.contactBodyOfShape.indices.map(UInt32.init)
        for i in groups.indices where model.contactTerrainGrids.indices.contains(i) && model.contactTerrainGrids[i] != nil {
            groups[i] |= 1 << 31
        }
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

    func captureContactWitnesses(
        into encoder: MTLComputeCommandEncoder, stream: SteelStepContacts.Stream?,
        bodyA: MTLBuffer, bodyB: MTLBuffer, local: MTLBuffer,
        dispatchPairs: (MTLComputePipelineState) -> Void
    ) {
        let records = stream?.manifolds.records.points
        let buffers = [bodyA, bodyB, bBodyQ, bStaged, local, bExternalSourcePair, records ?? bStaged]
        for (i, buffer) in buffers.enumerated() {
            encoder.setBuffer(buffer, offset: 0, index: i + 1)
        }
        var external: UInt32 = records != nil ? 1 : 0
        encoder.setBytes(&external, length: 4, index: 8)
        dispatchPairs(contactsCaptureLocal)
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

        func predict(_ records: MTLBuffer?) {
            guard let kernel = predictContactsKernel else { return }
            var detection = parameters
            detection.dt *= Float(detectionInterval)
            encoder.setBytes(&detection, length: MemoryLayout<Params>.stride, index: 0)
            bind([bodyA, bodyB, bStaged, bBodySpeed, bBodyComWorld, bModel["bodyShapeSize"]!, bModel["staticShapeSize"]!,
                  bExternalSourcePair, records ?? bStaged, bModel["predictShapeGaps"]!])
            var config = SIMD4<Int32>(records == nil ? 0 : 1, Int32(model.contactBodyOfShape.count), Int32(externalMaterialWorldStride), 0)
            encoder.setBytes(&config, length: MemoryLayout<SIMD4<Int32>>.stride, index: 11)
            dispatchPairs(kernel)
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
                var layout = SIMD2(UInt32(model.contactBodyOfShape.count), externalMaterialWorldStride)
                encoder.setBytes(&layout, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 14)
            }
            if !observables.isEmpty { bind([bRowBlockMeta], from: 15) }
            if let angular = bModel["shapeAngularFriction"] {
                bind([angular], from: 16)
                var layout = SIMD2(UInt32(model.contactBodyOfShape.count), externalMaterialWorldStride)
                encoder.setBytes(&layout, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 17)
            }
            dispatchPairs(externalContacts)
            predict(records.points)
            if options.reduceHeightfieldContacts, let reduceTerrain, let grids = bModel["terrainGrids"] {
                bind([bExternalWorldPairStart, bodyA, bodyB, bStaged, bExternalSourcePair, pairWorld, records.points, bBodyQ, grids])
                var layout = SIMD2(UInt32(model.contactTerrainGrids.count), terrainGridWorldStride)
                encoder.setBytes(&layout, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 10)
                dispatchPairs(reduceTerrain)
            }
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
            bind([modelBuffer("bodyResponds")], from: 19)
            dispatchPairs(contacts)
            predict(nil)
            if options.contactReductionPolicy == .spatialExtremes {
                bind([bodyA, bodyB, bBodyQ, bStaged])
                var cell = options.contactReductionCellSize
                encoder.setBytes(&cell, length: MemoryLayout<Float>.stride, index: 5)
                dispatchPairs(reducePrimitiveManifold)
            }
        }
        if detectionInterval > 1, options.contactMatching == .disabled, let local = bStagedLocal {
            captureContactWitnesses(into: encoder, stream: stream, bodyA: bodyA, bodyB: bodyB,
                                    local: local, dispatchPairs: dispatchPairs)
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import Scene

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
    static func reductionPipeline(device: MTLDevice, library: MTLLibrary) throws -> MTLComputePipelineState {
        let function = try library.makeFunction(name: "steel_reduce_contacts", constantValues: MTLFunctionConstantValues())
        return try device.makeLabeledPipeline(function, variant: nil)
    }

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

    func updateReductionMaterial(shapes: Set<Int>, worlds: Set<Int>, friction: Float?, restitution: Float?) {
        guard friction != nil || restitution != nil, !model.contactReductionMaterials.isEmpty else { return }
        var materials = model.contactReductionMaterials
        if worlds.count == model.worldCount {
            for s in shapes where materials.indices.contains(s) {
                if let friction {
                    materials[s].friction = friction
                    materials[s].dynamicFriction = friction
                }
                if let restitution {
                    materials[s].restitution = restitution
                }
            }
        } else {
            // A world-local edit can make a collider diverge from siblings in that world;
            // isolate its leaves into distinct reduction groups so distinct materials never merge.
            for s in shapes where materials.indices.contains(s) {
                materials[s] = SteelContactReductionMaterial(
                    friction: friction ?? materials[s].friction,
                    dynamicFriction: friction ?? materials[s].dynamicFriction,
                    restitution: restitution ?? materials[s].restitution,
                    angular: materials[s].angular,
                    adhesion: materials[s].adhesion,
                    torsionRadius: materials[s].torsionRadius,
                    generationGap: materials[s].generationGap,
                    other: materials[s].other + [Double(s)])
            }
        }
        model.setContactReductionMaterials(materials)
        if let table = bReductionGroups {
            let groups = model.contactReductionGroups
            groups.withUnsafeBytes { bytes in
                if let base = bytes.baseAddress, bytes.count <= table.length {
                    table.contents().copyMemory(from: base, byteCount: bytes.count)
                }
            }
        }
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
            bind([bodyA, bodyB, bStaged, bBodySpeed, bBodyComWorld, bModel["bodyShapeSize"]!, bModel["staticShapeSize"]!,
                  bExternalSourcePair, records ?? bStaged, bModel["predictShapeGaps"]!])
            // External resident streams carry the live GPU pair count in buffer(0); pass detectionInterval in config.w.
            // Built-in contacts already scaled buffer(0)'s dt by detectionInterval before dispatch.
            var config = SIMD4<Int32>(records == nil ? 0 : 1, Int32(model.contactBodyOfShape.count),
                                      0, Int32(records == nil ? 1 : detectionInterval))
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
                var layout = SIMD2(UInt32(model.contactBodyOfShape.count), 0)
                encoder.setBytes(&layout, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 14)
            }
            if hasObservedRows { bind([bRowBlockMeta], from: 15) }
            if let angular = bModel["shapeAngularFriction"] {
                bind([angular], from: 16)
                var layout = SIMD2(UInt32(model.contactBodyOfShape.count), 0)
                encoder.setBytes(&layout, length: MemoryLayout<SIMD2<UInt32>>.stride, index: 17)
            }
            if contactProbeLibrary {
                // A freshly constructed scratch solver may be stepped before probes are enabled.
                var base = UInt32(contactProbeBatch?.base ?? model.worldCount)
                bind([contactProbeBatch?.bodies ?? bodyA, contactProbeBatch?.perturbations ?? bBodyQ], from: 18)
                encoder.setBytes(&base, length: MemoryLayout<UInt32>.stride, index: 20)
                encoder.setBuffer(contactProbeBatch?.stationaryLinks ?? bodyB, offset: 0, index: 21)
            }
            // Reused contacts stage ungated; the gate follows capture and each refresh.
            var stagingGate = detectionInterval > 1 && bStagedLocal != nil ? Float.infinity : options.contactGapGate
            encoder.setBytes(&stagingGate, length: MemoryLayout<Float>.stride, index: 22)
            dispatchPairs(externalContacts)
            predict(records.points)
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
            if hasObservedRows { bind([bRowBlockMeta], from: 18) }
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
        if detectionInterval > 1, let local = bStagedLocal {
            captureContactWitnesses(into: encoder, stream: stream, bodyA: bodyA, bodyB: bodyB,
                                    local: local, dispatchPairs: dispatchPairs)
            if stream != nil, options.contactGapGate.isFinite {
                bind([bStaged])
                dispatchPairs(contactsGate)
            }
        }
    }
}

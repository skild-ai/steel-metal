import Metal

extension SteelModel {
    func rawBuiltinAngular(_ key: Int) -> SteelShapeAngularMaterial {
        if let authored = builtinAngularMaterial[key] { return authored }
        if key >= 0 { return .init(bodyAngularFriction[key]) }
        if key == -1 { return .init(groundAngularFriction) }
        let i = -2 - key
        return .init(staticAngularFriction.indices.contains(i) ? staticAngularFriction[i] : .zero)
    }
}

extension SteelMetalSolver {
    func checkMaterialRows(_ update: SteelShapeMaterialUpdate, terrain: Bool = false) throws {
        if (update.adhesion ?? 0) > 0, let reason = options.metalContactUnsupportedReason(model: model, adhesive: true,
                torsion: articulatedTorsionK != nil, response: articulatedContactResponse) {
            throw SteelConfigurationError.unsupported(reason)
        }
        try update.validateRows(adhesive: bModel["shapeAdhesion"] != nil, torsion: articulatedTorsionK != nil, terrain: terrain)
    }

    /// Both lookup planes split together on their first world-local edit. Allocate before
    /// publishing any mutable material or reduction group, including producer coefficients.
    func editExternalShapeMaterial(body: Int, shapes: Set<Int>, worlds: Set<Int>, update: SteelShapeMaterialUpdate,
                                  applyProducer: () throws -> Void) throws {
        guard update.hasExtendedFields else {
            return try editReductionMaterials(body: body, shapes: shapes, worlds: worlds, update: update, applyProducer: applyProducer)
        }
        try checkMaterialRows(update, terrain: (update.minTorsionalPatchRadius ?? 0) > 0 && shapes.contains {
            model.contactTerrainGrids.indices.contains($0) && model.contactTerrainGrids[$0] != nil
        })
        let editsAngular = update.contactDimension != nil || update.torsionalFriction != nil || update.rollingFriction != nil
        let count = model.contactBodyOfShape.count
        let split = externalMaterialWorldStride == 0 && worlds.count < model.worldCount
        let stride = split ? count : Int(externalMaterialWorldStride)
        var replacements: [String: MTLBuffer] = [:]
        if split {
            let vectorBytes = MemoryLayout<SIMD2<Float>>.stride
            for (name, width) in [("shapeAdhesion", vectorBytes), ("shapeAngularFriction", vectorBytes),
                                  ("externalTorsionRadii", MemoryLayout<Float>.stride), ("predictShapeGaps", MemoryLayout<Float>.stride)] {
                guard let old = bModel[name] else { continue }
                // makeBuf pads small allocations to 16 bytes; device world offsets use the actual shape count.
                let bytes = count * width
                guard bytes <= device.maxBufferLength / model.worldCount,
                      let copy = device.makeBuffer(length: max(16, bytes * model.worldCount), options: .storageModeShared) else {
                    throw SteelMetalRunError.scratchAllocationFailed(name: name, bytes: bytes)
                }
                for w in 0..<model.worldCount {
                    (copy.contents() + w * bytes).copyMemory(from: old.contents(), byteCount: bytes)
                }
                replacements[name] = copy
            }
        }
        let angular = (replacements["shapeAngularFriction"] ?? bModel["shapeAngularFriction"])?.contents()
            .assumingMemoryBound(to: SIMD2<Float>.self)
        let gaps = (replacements["predictShapeGaps"] ?? bModel["predictShapeGaps"])?.contents().assumingMemoryBound(to: Float.self)
        let forces = (replacements["shapeAdhesion"] ?? bModel["shapeAdhesion"])?.contents()
            .assumingMemoryBound(to: SIMD2<Float>.self)
        let radii = (replacements["externalTorsionRadii"] ?? bModel["externalTorsionRadii"])?.contents()
            .assumingMemoryBound(to: Float.self)
        var changes: [(world: Int, shape: Int, raw: SteelShapeAngularMaterial)] = []
        for w in worlds {
            for s in shapes {
                let key = SIMD2(w, s)
                let owner = Int(model.contactBodyOfShape[s])
                let inherited: SteelShapeAngularMaterial
                if model.contactShapeAngularFriction.indices.contains(s) {
                    inherited = .init(model.contactShapeAngularFriction[s])
                } else if owner >= 0 {
                    inherited = model.rawBuiltinAngular(w * (model.bodyCount / model.worldCount) + owner)
                } else {
                    inherited = model.rawBuiltinAngular(-1)
                }
                let old = externalRawAngularEdits[key] ?? model.externalAngularMaterial[s] ?? inherited
                let raw = old.applying(update)
                try raw.validateRows(available: supportsFreeAngularMaterials, fixedNormal: options.frictionModel.coupledMode == 0)
                changes.append((w, s, raw))
            }
        }
        try editReductionMaterials(body: body, shapes: shapes, worlds: worlds, update: update, applyProducer: applyProducer)
        for (name, buffer) in replacements { bModel[name] = buffer }
        externalMaterialWorldStride = UInt32(stride)
        for change in changes {
            if editsAngular { externalRawAngularEdits[SIMD2(change.world, change.shape)] = change.raw }
            guard stride != 0 || change.world == 0 else { continue }
            let i = stride * change.world + change.shape
            if editsAngular { angular?[i] = change.raw.effective }
            if let radius = update.minTorsionalPatchRadius { radii?[i] = radius }
            if let gap = update.liveGenerationGap {
                gaps?[i] = gap
                forces?[i].y = gap
            }
            if let force = update.adhesion, let forces {
                let copies = stride == 0 ? model.worldCount : 1
                externalAdhesiveCount += ((force > 0 ? 1 : 0) - (forces[i].x > 0 ? 1 : 0)) * copies
                forces[i].x = force
            }
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Scene

extension SteelContactPatchLeaf {
    package init(_ c: SceneCollider, in scene: PhysicsScene, owner: Int32) {
        if owner == Int32.min {
            self.init(center: .zero, radius: 0, dynamicFriction: 0)
            return
        }
        var frame = c.sourceLocalPose
        if owner == -1, scene.bodies.indices.contains(c.body) {
            let b = scene.bodies[c.body]
            frame = Transform(position: b.position, rotation: b.rotation) * frame
        }
        let s = c.size, radius: Float
        if c.isInfinitePlane {
            radius = 1e6
        } else if let id = c.convexAssetID, scene.convexAssets.indices.contains(id) {
            let hull = scene.convexAssets[id]
            radius = simd_length((hull.boundsMax - hull.boundsMin) * 0.5)
        } else if let first = c.convexHullVertices.first {
            var lo = first, hi = first
            for v in c.convexHullVertices.dropFirst() {
                lo = simd_min(lo, v)
                hi = simd_max(hi, v)
            }
            radius = simd_length((hi - lo) * 0.5)
        } else {
            switch c.shape {
            case .sphere: radius = s.x * 0.5
            case .box: radius = simd_length(s * 0.5)
            case .capsule: radius = s.x * 0.5 + s.y
            case .cylinder, .cone: radius = s.x + s.y
            case .ellipsoid: radius = max(s.x, s.y, s.z)
            }
        }
        self.init(center: frame.position, radius: radius, dynamicFriction: c.dynamicFriction)
        isInfinitePlane = c.isInfinitePlane
        surfaceMargin = c.surfaceMargin
        if !isInfinitePlane && c.meshSDF == nil && c.convexAssetID == nil && c.convexHullVertices.isEmpty {
            isSphere = c.shape == .sphere
            if c.shape == .box {
                boxHalfExtents = 0.5 * s
                boxRotation = frame.rotation.vector
            }
        }
    }
}

extension SteelShape {
    var patchRadius: Float {
        switch self {
        case .none: return 0
        case let .sphere(r): return r
        case let .box(half): return simd_length(half)
        case let .capsule(r, half): return r + half
        }
    }
}

extension SteelModel {
    func patchBodies(world: Int) -> [Int32: (radius: Float, count: Int)] {
        let n = contactBodyOfShape.count
        let base = (contactBodyOfShapeIsGlobal || contactPatchLeaves.count == n) ? 0 : world * n
        var bodies: [Int32: (radius: Float, count: Int)] = [:]
        for (i, owner) in contactBodyOfShape.enumerated() where owner >= 0 {
            if contactBodyOfShapeIsGlobal, Int(owner) < bodyWorld.count, Int(bodyWorld[Int(owner)]) != world {
                continue
            }
            let leaf = contactPatchLeaves[base + i]
            var summary = bodies[owner] ?? (0, 0)
            if leaf.radius > 0 { summary.radius = max(summary.radius, simd_length(leaf.center) + leaf.radius) }
            summary.count += 1
            bodies[owner] = summary
        }
        return bodies
    }

    func patchRadius(body: Int, active: Float) -> Float {
        nonCollidingPatchRadii.isEmpty ? active : max(active, nonCollidingPatchRadii[body])
    }

    package mutating func setContactPatchLeaves(from scene: PhysicsScene) {
        contactPatchLeaves = zip(scene.colliders, contactBodyOfShape).map {
            SteelContactPatchLeaf($0.0, in: scene, owner: $0.1)
        }
    }

    /// Match the producer's world-specific link coefficient overrides from the C API.
    package mutating func setContactPatchLinkFriction(_ friction: [Float]?) {
        guard let friction, !contactPatchLeaves.isEmpty else { return }
        let template = contactPatchLeaves
        contactPatchLeaves = (0..<worldCount).flatMap { w in
            template.enumerated().map { i, authored in
                let owner = Int(contactBodyOfShape[i])
                guard owner >= 0 else { return authored }
                var leaf = authored
                leaf.dynamicFriction = friction[w * (bodyCount / worldCount) + owner]
                return leaf
            }
        }
    }

    /// Low-level stream callers may supply only a body map. Use the known model
    /// primitive and coefficient. Zero radius marks a body without shape geometry.
    mutating func preparePatchLeafDefaults() {
        guard contactPatchLeaves.isEmpty else { return }
        if contactBodyOfShapeIsGlobal {
            contactPatchLeaves = contactBodyOfShape.enumerated().map { s, owner in
                var leaf = SteelContactPatchLeaf(center: .zero, radius: 0, dynamicFriction: 0)
                if owner >= 0, Int(owner) < bodyCount {
                    let b = Int(owner)
                    leaf.radius = bodyShape[b].patchRadius
                    if case .sphere = bodyShape[b] { leaf.isSphere = true }
                    if case .box(let half) = bodyShape[b] { leaf.boxHalfExtents = half }
                    leaf.dynamicFriction = bodyFriction[b]
                } else if owner == -1 {
                    leaf.radius = 1e6
                    leaf.dynamicFriction = groundFriction
                }
                if contactReductionMaterials.indices.contains(s) {
                    leaf.dynamicFriction = contactReductionMaterials[s].dynamicFriction
                }
                return leaf
            }
            return
        }
        let perWorld = bodyCount / worldCount
        contactPatchLeaves = (0..<worldCount).flatMap { w in
            contactBodyOfShape.enumerated().map { s, owner in
                var leaf = SteelContactPatchLeaf(center: .zero, radius: 0, dynamicFriction: 0)
                if owner >= 0, Int(owner) < perWorld {
                    let b = w * perWorld + Int(owner)
                    leaf.radius = bodyShape[b].patchRadius
                    if case .sphere = bodyShape[b] { leaf.isSphere = true }
                    if case .box(let half) = bodyShape[b] { leaf.boxHalfExtents = half }
                    leaf.dynamicFriction = bodyFriction[b]
                } else if owner == -1 {
                    leaf.radius = 1e6
                    leaf.dynamicFriction = groundFriction
                    if let i = contactShapeOfStatic.firstIndex(of: Int32(s)), staticShapes.indices.contains(i) {
                        leaf.radius = staticShapes[i].patchRadius
                        if staticPoses.indices.contains(i) { leaf.center = staticPoses[i].position }
                        if staticFriction.indices.contains(i) { leaf.dynamicFriction = staticFriction[i] }
                    }
                }
                if contactReductionMaterials.indices.contains(s) {
                    leaf.dynamicFriction = contactReductionMaterials[s].dynamicFriction
                }
                return leaf
            }
        }
    }

    func validateContactPatchLeaves() throws {
        guard nonCollidingPatchRadii.isEmpty || (nonCollidingPatchRadii.count == bodyCount
            && nonCollidingPatchRadii.allSatisfy({ $0.isFinite && $0 >= 0 })) else {
            throw SteelConfigurationError.unsupported("collision-disabled patch bounds require one finite nonnegative radius per body")
        }
        let n = contactBodyOfShape.count
        guard contactShapeSources.isEmpty || (contactShapeSources.count == n
            && contactShapeSources.allSatisfy { $0 >= 0 && Int32(exactly: $0) != nil }) else {
            throw SteelConfigurationError.unsupported("contact shape sources require a nonnegative int32 ID for every stream leaf")
        }
        guard !contactPatchLeaves.isEmpty else { return }
        let validCount = contactBodyOfShapeIsGlobal
            ? (contactPatchLeaves.count == n)
            : (contactPatchLeaves.count == n || (contactPatchLeaves.count % n == 0 && contactPatchLeaves.count / n == worldCount))
        guard n > 0, validCount,
              contactPatchLeaves.allSatisfy({ leaf in
                  leaf.radius >= 0 && (simd_length(leaf.center) + leaf.radius).isFinite
                      && leaf.dynamicFriction.isFinite && leaf.dynamicFriction >= 0
              }) else {
            throw SteelConfigurationError.unsupported("contact patch leaves require finite center, nonnegative radius and friction for every leaf or world/leaf")
        }
    }

    mutating func separateContactPatchWorlds() {
        if worldCount > 1, contactPatchLeaves.count == contactBodyOfShape.count {
            contactPatchLeaves = Array(repeating: contactPatchLeaves, count: worldCount).flatMap { $0 }
        }
    }
}

extension SteelMetalSolver {
    var externalPatchLeafSupport: MTLBuffer? { bModel["patchLeafSupport"] }
    var externalPatchBodyRadius: MTLBuffer? { bModel["externalPatchBodyRadius"] }
    /// Leaves per world. Each leaf occupies two float4s: (owner-local center, radius), then
    /// (dynamic friction, owner envelope radius, as_type<float>(int sourceID), compound owner).
    var externalPatchLeafStride: Int { model.contactBodyOfShape.count }

    func prepareExternalPatchLeafSupport() throws {
        let n = externalPatchLeafStride
        guard externalPatchLeafSupport == nil, n > 0,
              options.frictionModel.usesPersistentPatches else { return }
        let width = 2 * MemoryLayout<SIMD4<Float>>.stride
        let worldMultiplier = model.contactBodyOfShapeIsGlobal ? 1 : model.worldCount
        guard n <= device.maxBufferLength / width / worldMultiplier else {
            throw SteelConfigurationError.unsupported("external friction patch support exceeds Metal's maximum buffer size")
        }
        let bytes = n * width * worldMultiplier
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "external friction patch support", bytes: bytes)
        }
        let builtin = bModel["bodyRadius"]!
        guard let radii = device.makeBuffer(bytes: builtin.contents(), length: builtin.length, options: .storageModeShared) else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "external friction body radii", bytes: builtin.length)
        }
        // Materializing lazy patch-leaf defaults does not alter dynamics or mass parameters;
        // preserve `modelRevision` so pre-installed compiled hooks are not spuriously invalidated.
        let savedRevision = modelRevision
        model.preparePatchLeafDefaults()
        modelRevision = savedRevision
        bModel["patchLeafSupport"] = buffer
        bModel["externalPatchBodyRadius"] = radii
        if model.contactBodyOfShapeIsGlobal {
            refreshGlobalExternalPatchLeaves()
        } else if model.contactPatchLeaves.count == n, model.nonCollidingPatchRadii.isEmpty {
            refreshExternalPatchWorld(0, copies: model.worldCount)
        } else {
            for w in 0..<model.worldCount { refreshExternalPatchWorld(w) }
        }
    }

    private func refreshGlobalExternalPatchLeaves() {
        guard let buffer = externalPatchLeafSupport, let radii = externalPatchBodyRadius else { return }
        let packed = buffer.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let builtin = bModel["bodyRadius"]!.contents().assumingMemoryBound(to: Float.self)
        let envelope = radii.contents().assumingMemoryBound(to: Float.self)
        var bodies: [Int32: (radius: Float, count: Int)] = [:]
        for (i, owner) in model.contactBodyOfShape.enumerated() where owner >= 0 && Int(owner) < model.bodyCount {
            let leaf = model.contactPatchLeaves[i]
            var summary = bodies[owner] ?? (0, 0)
            if leaf.radius > 0 { summary.radius = max(summary.radius, simd_length(leaf.center) + leaf.radius) }
            summary.count += 1
            bodies[owner] = summary
        }
        for (owner, body) in bodies {
            let index = Int(owner)
            envelope[index] = model.patchRadius(body: index, active: body.radius > 0 ? body.radius : builtin[index])
        }
        for (i, owner) in model.contactBodyOfShape.enumerated() {
            let leaf = model.contactPatchLeaves[i]
            let source = model.contactShapeSources.isEmpty ? i : model.contactShapeSources[i]
            let radius = owner >= 0 && Int(owner) < model.bodyCount ? envelope[Int(owner)] : 0
            packed[2 * i] = SIMD4(leaf.center, leaf.radius)
            packed[2 * i + 1] = SIMD4(leaf.dynamicFriction, radius, Float(bitPattern: UInt32(source)),
                                       (bodies[owner]?.count ?? 0) > 1 ? 1 : 0)
        }
    }

    private func refreshExternalPatchWorld(_ w: Int, copies: Int = 1) {
        guard let buffer = externalPatchLeafSupport, let radii = externalPatchBodyRadius else { return }
        let n = externalPatchLeafStride
        let base = model.contactPatchLeaves.count == n ? 0 : w * n
        let packed = buffer.contents().assumingMemoryBound(to: SIMD4<Float>.self) + 2 * w * n
        let bodies = model.patchBodies(world: w)
        let perWorld = model.bodyCount / model.worldCount
        let builtin = bModel["bodyRadius"]!.contents().assumingMemoryBound(to: Float.self)
        let envelope = radii.contents().assumingMemoryBound(to: Float.self)
        for (owner, body) in bodies where Int(owner) < perWorld {
            for target in w..<(w + copies) {
                let index = target * perWorld + Int(owner)
                envelope[index] = model.patchRadius(body: index, active: body.radius > 0 ? body.radius : builtin[index])
            }
        }
        for (i, owner) in model.contactBodyOfShape.enumerated() {
            let leaf = model.contactPatchLeaves[base + i]
            let source = model.contactShapeSources.isEmpty ? i : model.contactShapeSources[i]
            let radius = owner >= 0 && Int(owner) < perWorld ? envelope[w * perWorld + Int(owner)] : 0
            packed[2 * i] = SIMD4(leaf.center, leaf.radius)
            packed[2 * i + 1] = SIMD4(leaf.dynamicFriction, radius, Float(bitPattern: UInt32(source)),
                                       (bodies[owner]?.count ?? 0) > 1 ? 1 : 0)
        }
        for target in (w + 1)..<(w + copies) {
            let out = packed + (target - w) * 2 * n
            out.update(from: packed, count: 2 * n)
            for (i, owner) in model.contactBodyOfShape.enumerated()
            where owner >= 0 && Int(owner) < perWorld && bodies[owner]?.radius == 0 {
                out[2 * i + 1].y = envelope[target * perWorld + Int(owner)]
            }
        }
    }

    func updatePatchLeafFriction(_ friction: Float, shapes: Set<Int>, worlds: Set<Int>) {
        model.preparePatchLeafDefaults()
        let packed = externalPatchLeafSupport?.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        if model.contactBodyOfShapeIsGlobal {
            for s in shapes {
                guard model.contactPatchLeaves.indices.contains(s) else { continue }
                let owner = Int(model.contactBodyOfShape[s])
                if owner >= 0 && owner < model.bodyWorld.count && !worlds.contains(Int(model.bodyWorld[owner])) {
                    continue
                }
                model.contactPatchLeaves[s].dynamicFriction = friction
                packed?[2 * s + 1].x = friction
            }
            return
        }
        if worlds.count < model.worldCount { model.separateContactPatchWorlds() }
        let n = externalPatchLeafStride
        for w in worlds {
            let base = model.contactPatchLeaves.count == n ? 0 : w * n
            for s in shapes {
                model.contactPatchLeaves[base + s].dynamicFriction = friction
                packed?[2 * (w * n + s) + 1].x = friction
            }
        }
    }

}

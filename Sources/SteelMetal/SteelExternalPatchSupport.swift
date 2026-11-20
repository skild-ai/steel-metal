import Metal
import simd
import SteelCore

/// External collider support used by Newton's persistent friction patches.
/// Dynamic centers use the body frame. Static centers use the world's frame.
public struct SteelContactPatchLeaf: Sendable, Equatable {
    public var center: F3
    public var radius: Float
    public var dynamicFriction: Float

    public init(center: F3, radius: Float, dynamicFriction: Float) {
        self.center = center
        self.radius = radius
        self.dynamicFriction = dynamicFriction
    }

    package init(_ c: SceneCollider, in scene: PhysicsScene, owner: Int32) {
        if owner == Int32.min {
            self.init(center: .zero, radius: 0, dynamicFriction: 0)
            return
        }
        var center = c.sourceLocalPose.position
        if owner == -1, scene.bodies.indices.contains(c.body) {
            let b = scene.bodies[c.body]
            center = Transform(position: b.position, rotation: b.rotation).point(center)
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
            case .cylinder, .cone, .torus: radius = s.x + s.y
            case .ellipsoid: radius = max(s.x, s.y, s.z)
            }
        }
        self.init(center: center, radius: radius, dynamicFriction: c.dynamicFriction)
    }
}

extension SteelModel {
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

    func validateContactPatchLeaves() throws {
        let n = contactBodyOfShape.count
        guard contactShapeSources.isEmpty || (contactShapeSources.count == n
            && contactShapeSources.allSatisfy { $0 >= 0 && Int32(exactly: $0) != nil }) else {
            throw SteelConfigurationError.unsupported("contact shape sources require a nonnegative int32 ID for every stream leaf")
        }
        guard !contactPatchLeaves.isEmpty else { return }
        guard n > 0, contactPatchLeaves.count == n || (contactPatchLeaves.count % n == 0 && contactPatchLeaves.count / n == worldCount),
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
        guard externalPatchLeafSupport == nil, n > 0, options.frictionEnabled,
              options.frictionModel == .newtonFixedNormal, options.frictionAnchorBeta > 0 else { return }
        let width = 2 * MemoryLayout<SIMD4<Float>>.stride
        guard n <= device.maxBufferLength / width / model.worldCount else {
            throw SteelConfigurationError.unsupported("external friction patch support exceeds Metal's maximum buffer size")
        }
        let bytes = n * width * model.worldCount
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "external friction patch support", bytes: bytes)
        }
        let builtin = bModel["bodyRadius"]!
        guard let radii = device.makeBuffer(bytes: builtin.contents(), length: builtin.length, options: .storageModeShared) else {
            throw SteelMetalRunError.scratchAllocationFailed(name: "external friction body radii", bytes: builtin.length)
        }
        preparePatchLeafDefaults()
        bModel["patchLeafSupport"] = buffer
        bModel["externalPatchBodyRadius"] = radii
        if model.contactPatchLeaves.count == n {
            refreshExternalPatchWorld(0, copies: model.worldCount)
        } else {
            for w in 0..<model.worldCount { refreshExternalPatchWorld(w) }
        }
    }

    /// Low-level stream callers may supply only a body map. Use the known model
    /// primitive and coefficient. Zero radius marks a body without shape geometry.
    private func preparePatchLeafDefaults() {
        guard model.contactPatchLeaves.isEmpty else { return }
        func radius(_ shape: SteelShape) -> Float {
            switch shape {
            case .none: return 0
            case let .sphere(r): return r
            case let .box(half): return simd_length(half)
            case let .capsule(r, half): return r + half
            }
        }
        let perWorld = model.bodyCount / model.worldCount
        model.contactPatchLeaves = (0..<model.worldCount).flatMap { w in
            model.contactBodyOfShape.enumerated().map { s, owner in
                var leaf = SteelContactPatchLeaf(center: .zero, radius: 0, dynamicFriction: 0)
                if owner >= 0, Int(owner) < perWorld {
                    let b = w * perWorld + Int(owner)
                    leaf.radius = radius(model.bodyShape[b])
                    leaf.dynamicFriction = model.bodyFriction[b]
                } else if owner == -1 {
                    leaf.radius = 1e6
                    leaf.dynamicFriction = model.groundFriction
                    if let i = model.contactShapeOfStatic.firstIndex(of: Int32(s)), model.staticShapes.indices.contains(i) {
                        leaf.radius = radius(model.staticShapes[i])
                        if model.staticPoses.indices.contains(i) { leaf.center = model.staticPoses[i].position }
                        if model.staticFriction.indices.contains(i) { leaf.dynamicFriction = model.staticFriction[i] }
                    }
                }
                if model.contactReductionMaterials.indices.contains(s) {
                    leaf.dynamicFriction = model.contactReductionMaterials[s].dynamicFriction
                }
                return leaf
            }
        }
    }

    private func refreshExternalPatchWorld(_ w: Int, copies: Int = 1) {
        guard let buffer = externalPatchLeafSupport, let radii = externalPatchBodyRadius else { return }
        let n = externalPatchLeafStride
        let base = model.contactPatchLeaves.count == n ? 0 : w * n
        let packed = buffer.contents().assumingMemoryBound(to: SIMD4<Float>.self) + 2 * w * n
        var bodies = [Int32: (radius: Float, count: Int)]()
        for (i, owner) in model.contactBodyOfShape.enumerated() where owner >= 0 {
            let leaf = model.contactPatchLeaves[base + i]
            var summary = bodies[owner] ?? (0, 0)
            if leaf.radius > 0 { summary.radius = max(summary.radius, simd_length(leaf.center) + leaf.radius) }
            summary.count += 1
            bodies[owner] = summary
        }
        var missing: [Int] = []
        for (i, owner) in model.contactBodyOfShape.enumerated() {
            let leaf = model.contactPatchLeaves[base + i]
            let body = bodies[owner]
            let source = model.contactShapeSources.isEmpty ? i : model.contactShapeSources[i]
            packed[2 * i] = SIMD4(leaf.center, leaf.radius)
            packed[2 * i + 1] = SIMD4(leaf.dynamicFriction, body?.radius ?? 0,
                                       Float(bitPattern: UInt32(source)), (body?.count ?? 0) > 1 ? 1 : 0)
            if owner >= 0, body?.radius == 0 { missing.append(i) }
        }
        let perWorld = model.bodyCount / model.worldCount
        let builtin = bModel["bodyRadius"]!.contents().assumingMemoryBound(to: Float.self)
        let envelope = radii.contents().assumingMemoryBound(to: Float.self)
        for target in w..<(w + copies) {
            let out = packed + (target - w) * 2 * n
            if target != w { out.update(from: packed, count: 2 * n) }
            for (owner, body) in bodies where Int(owner) < perWorld {
                let index = target * perWorld + Int(owner)
                envelope[index] = body.radius > 0 ? body.radius : builtin[index]
            }
            for i in missing {
                let owner = Int(model.contactBodyOfShape[i])
                if owner < perWorld { out[2 * i + 1].y = envelope[target * perWorld + owner] }
            }
        }
    }

    func updatePatchLeafFriction(_ friction: Float, shapes: Set<Int>, worlds: Set<Int>) {
        preparePatchLeafDefaults()
        if worlds.count < model.worldCount { model.separateContactPatchWorlds() }
        let n = externalPatchLeafStride
        for w in worlds {
            let base = model.contactPatchLeaves.count == n ? 0 : w * n
            let packed = externalPatchLeafSupport?.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            for s in shapes {
                model.contactPatchLeaves[base + s].dynamicFriction = friction
                packed?[2 * (w * n + s) + 1].x = friction
            }
        }
    }

    func updatePatchLeafGeometry(_ edits: [RigidContactGeometryEdit], worlds: Set<Int>) {
        guard !worlds.isEmpty, edits.contains(where: { $0.source != nil || $0.pose != nil }) else { return }
        preparePatchLeafDefaults()
        if worlds.count < model.worldCount || edits.contains(where: { $0.world != nil }) { model.separateContactPatchWorlds() }
        let old = model.contactPatchLeaves, n = externalPatchLeafStride
        for w in worlds {
            let base = old.count == n ? 0 : w * n
            for edit in edits where edit.world == nil || edit.world == w {
                let idx = base + edit.shape
                let donor = old[base + (edit.source ?? edit.shape)]
                var dst = old[idx]
                dst.radius = donor.radius
                if let pose = edit.pose {
                    dst.center = edit.donorFrame.map { (pose * $0.inverse).point(donor.center) } ?? pose.position
                }
                model.contactPatchLeaves[idx] = dst
            }
            refreshExternalPatchWorld(w)
        }
    }
}

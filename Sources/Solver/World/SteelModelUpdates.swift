// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Metal
import simd
import Scene

/// Optional changes to the two joint attachment frames.
public struct SteelLinkFrameUpdate: Sendable, Equatable {
    public var parent: Transform?, child: Transform?
    public init(parent: Transform? = nil, child: Transform? = nil) {
        self.parent = parent
        self.child = child
    }

    func validate() throws {
        func finite(_ v: F3) -> Bool { v.x.isFinite && v.y.isFinite && v.z.isFinite }
        guard parent != nil || child != nil else {
            throw SteelConfigurationError.unsupported("supply a joint attachment frame")
        }
        for frame in [parent, child].compactMap({ $0 }) {
            guard finite(frame.position), abs(simd_length_squared(frame.rotation.vector) - 1) < 0.0001 else {
                throw SteelConfigurationError.unsupported("a joint frame requires a finite position and unit quaternion")
            }
        }
    }
}

func steelValidateBodyInertia(mass: Float, inertia: F3) throws {
    guard mass.isFinite, mass > 0, inertia.x.isFinite, inertia.y.isFinite, inertia.z.isFinite,
          inertia.min() > 0 else {
        throw SteelConfigurationError.unsupported("body mass and principal moments must be positive and finite")
    }
}

/// Set only the supplied entries for one authored DOF: rotor inertia, drive gains, drive effort
/// bound and dry friction. Drive targets continue to come from per-step control.
public struct SteelJointDOFUpdate: Sendable {
    public var armature, stiffness, damping, effortLimit, friction: Float?
    public init(armature: Float? = nil, stiffness: Float? = nil, damping: Float? = nil,
                effortLimit: Float? = nil, friction: Float? = nil) {
        self.armature = armature
        self.stiffness = stiffness
        self.damping = damping
        self.effortLimit = effortLimit
        self.friction = friction
    }

    func validateCoordinate(scalar: Bool, ball: Bool) throws {
        if effortLimit != nil || stiffness != nil || damping != nil {
            guard scalar else { throw SteelConfigurationError.unsupported("drive gains and effort require a scalar-coordinate DOF") }
        }
        if friction != nil {
            guard scalar || ball else { throw SteelConfigurationError.unsupported("joint friction requires a hinge, slider, ball or D6 degree of freedom") }
        }
    }

    func massAndFriction(_ current: F3) -> F3 {
        F3(armature ?? current.x, friction ?? current.y, current.z)
    }

    func validate() throws {
        guard effortLimit.map({ !$0.isNaN }) ?? true else {
            throw SteelConfigurationError.unsupported("a drive effort limit cannot be NaN")
        }
        guard [armature, stiffness, damping, friction].compactMap({ $0 }).allSatisfy({ $0.isFinite && $0 >= 0 }) else {
            throw SteelConfigurationError.unsupported("DOF coefficients must be finite and nonnegative")
        }
    }
}

func steelValidateContactMaterial(friction: Float?, restitution: Float?) throws {
    guard friction.map({ $0.isFinite && $0 >= 0 }) ?? true,
          restitution.map({ $0.isFinite && (0...1).contains($0) }) ?? true else {
        throw SteelConfigurationError.unsupported("friction must be finite and nonnegative; restitution must be in [0, 1]")
    }
}

/// Resolve the target world indices for a live model edit (`nil` selects every world).
func steelResolveEditWorlds(
    _ world: Int?,
    worldCount: Int,
    errorFactory: (String) -> Error = { SteelConfigurationError.unsupported($0) },
    message: String = "invalid world index"
) throws -> [Int] {
    if let world {
        guard (0..<worldCount).contains(world) else { throw errorFactory(message) }
        return [world]
    }
    return Array(0..<worldCount)
}

/// Shared collision visibility query for waking bodies that can see a support collider
/// (including global shapes and cross-world domains in combined scenes).
enum SteelCollisionVisibility {
    static func visibleBodies(
        owner: Int,
        leaves: [Int],
        bodyCount: Int,
        shapeBodies: [Int],
        shapeWorlds: [Int],
        domainOfLeaf: ((Int) -> UInt32)?
    ) -> [Int] {
        let visible = Set(leaves.map { shapeWorlds[$0] })
        if visible.contains(-1) && domainOfLeaf == nil {
            return Array(0..<bodyCount)
        }
        let supportDomain = leaves.first.flatMap { domainOfLeaf?($0) } ?? 0
        var owners: Set<Int> = owner < 0 ? [] : [owner]
        for i in shapeBodies.indices where shapeBodies[i] >= 0 {
            let w = shapeWorlds[i]
            guard w < 0 || visible.contains(-1) || visible.contains(w) else { continue }
            let other = domainOfLeaf?(i) ?? 0
            if min(supportDomain, other) == 1 && max(supportDomain, other) > 2 { continue }
            owners.insert(shapeBodies[i])
        }
        return owners.sorted()
    }
}

extension SteelModel {
    /// A local body's collider slot (body -1 selects static colliders), expanded into the
    /// collision producer's leaf identities for compound colliders represented by several convex pieces.
    func editedCollider(body: Int, slot: Int) throws -> SteelEditedCollider {
        try SteelEditedCollider(body: body, slot: slot, owners: contactBodyOfShape, sources: contactShapeSources)
    }

    func builtinColliderID(body: Int, slot: Int) -> Int {
        builtInShapeID(body: body >= 0 ? body : (groundEnabled ? -1 : -2) - slot)
    }

    fileprivate mutating func setBuiltinMaterial(body: Int, slot: Int, worlds: Set<Int>, friction: Float?, restitution: Float?) throws {
        try steelValidateContactMaterial(friction: friction, restitution: restitution)
        let count = bodyCount / worldCount
        guard body >= -1, body < count, slot >= 0, worlds.allSatisfy({ (0..<worldCount).contains($0) }) else {
            throw SteelConfigurationError.unsupported("invalid body, slot or world for contact material")
        }
        if body < 0 {
            guard worlds.count == worldCount else { throw SteelConfigurationError.unsupported("shared static material requires every world") }
            if groundEnabled && slot == 0 {
                if let friction { groundFriction = friction }
                if let restitution { groundRestitution = restitution }
            } else {
                let index = slot - (groundEnabled ? 1 : 0)
                guard staticShapes.indices.contains(index) else { throw SteelConfigurationError.unsupported("unknown static collider") }
                if let friction { staticFriction[index] = friction }
                if let restitution { staticRestitution[index] = restitution }
            }
        } else {
            guard slot == 0 && bodyShape[body] != .none else { throw SteelConfigurationError.unsupported("unknown built-in collider") }
            for w in worlds {
                if let friction { bodyFriction[w * count + body] = friction }
                if let restitution { bodyRestitution[w * count + body] = restitution }
            }
        }
    }
    var sleepNodes: [SIMD2<UInt32>] {
        let model = self, prescribed = kinematicArticulations
        var constrained = Set((model.closureBodyA + model.closureBodyB).filter { $0 >= 0 }.map {
            model.jointArticulation[Int($0)]
        })
        if !model.mimicConstraints.isEmpty {
            let owners = model.dofJoint
            for mimic in model.mimicConstraints {
                constrained.insert(model.jointArticulation[Int(owners[mimic.followerDof])])
                constrained.insert(model.jointArticulation[Int(owners[mimic.leaderDof])])
            }
        }
        return (0..<model.articulationCount).map { art -> SIMD2<UInt32> in
            let dofs = Int(model.articulationDofStart[art])..<Int(model.articulationDofStart[art + 1])
            let driven = dofs.contains { model.targetKe[$0] > 0 || model.targetKd[$0] > 0 || model.passiveStiffness[$0] > 0 }
            let fixedBoundary = prescribed[art] || dofs.isEmpty
            let root = model.jointType[Int(model.articulationJointStart[art])]
            let eligible = !fixedBoundary && !driven && !constrained.contains(Int32(art))
            var support: UInt32 = root != SteelJointType.free.rawValue ? 1 : 0
            if fixedBoundary { support |= 2 }
            if root == SteelJointType.fixed.rawValue { support |= 4 }
            return SIMD2(eligible ? 1 : 0, support)
        }
    }

    var frictionLoadArticulations: [Int] {
        (0..<articulationCount).filter { a in
            let first = Int(articulationDofStart[a]), end = first + Int(articulationDofCount[a])
            return jointFrictionLoadCoefficient[first..<end].contains { $0 > 0 }
        }
    }

    var speedLimitedArticulations: [Int] {
        (0..<articulationCount).filter { art in
            let ds = Int(articulationDofStart[art]), de = ds + Int(articulationDofCount[art])
            return velocityLimit[ds..<de].contains { $0 > 0 && $0.isFinite }
        }
    }

    var hasScalarPositionLimits: Bool {
        let owners = dofJoint
        return limitLower.indices.contains { d in
            guard let type = SteelJointType(rawValue: jointType[Int(owners[d])]) else { return false }
            return type.hasScalarCoordinates && (limitLower[d].isFinite || limitUpper[d].isFinite)
        }
    }

    var hasLimitedDrive: Bool {
        velocityLimit.indices.contains { d in
            velocityLimit[d] > 0 && velocityLimit[d].isFinite && !clampsExplicitDriveEffort[d]
                && effortLimit[d] > 0 && effortLimit[d].isFinite && (targetKe[d] > 0 || targetKd[d] > 0)
        }
    }

    fileprivate func replacingDOFs(_ dofs: [Int], _ update: SteelJointDOFUpdate) throws -> Self {
        try update.validate()
        guard dofs.allSatisfy({ armature.indices.contains($0) }) else {
            throw SteelConfigurationError.unsupported("joint DOF out of range")
        }
        var edited = self
        let owner = dofJoint
        for d in dofs {
            let joint = Int(owner[d])
            guard let type = SteelJointType(rawValue: jointType[joint]) else {
                throw SteelConfigurationError.unsupported("unknown joint type for DOF update")
            }
            try update.validateCoordinate(scalar: type.hasScalarCoordinates, ball: type == .ball)
            if !jointIsPrescribed(joint) {
                let value = update.massAndFriction(F3(armature[d], jointFriction[d], jointFrictionLoadCoefficient[d]))
                edited.armature[d] = value.x
                edited.jointFriction[d] = value.y
            }
            if let cap = update.effortLimit {
                edited.effortLimit[d] = SteelModel.driveEffortBound(cap, augmented: clampsExplicitDriveEffort[d])
            }
            if let v = update.stiffness { edited.targetKe[d] = v }
            if let v = update.damping { edited.targetKd[d] = v }
        }
        return edited
    }

    fileprivate func replacingFrames(_ bodies: [Int], _ update: SteelLinkFrameUpdate) throws -> Self {
        try update.validate()
        var edited = self
        for b in bodies {
            guard bodyMass.indices.contains(b), let j = jointChild.firstIndex(of: Int32(b)) else {
                throw SteelConfigurationError.unsupported("body has no joint")
            }
            if let p = update.parent { edited.jointXp[j] = p }
            if let c = update.child { edited.jointXc[j] = c }
        }
        return edited
    }

    fileprivate func replacingBodyInertia(_ bodies: [Int], mass: Float, inertia: F3) throws -> Self {
        try steelValidateBodyInertia(mass: mass, inertia: inertia)
        guard bodies.allSatisfy({ bodyMass.indices.contains($0) && bodyMass[$0] > 0 }) else {
            throw SteelConfigurationError.unsupported("inertial update requires an existing massive body")
        }
        var edited = self
        for b in bodies {
            edited.bodyMass[b] = mass
            edited.bodyInertia[b] = inertia
        }
        return edited
    }
}

extension SteelCPUSolver {
    public func updateLinkFrames(_ bodies: [Int], _ update: SteelLinkFrameUpdate) throws {
        model = try model.replacingFrames(bodies, update)
        finishModelEdit(.frames, bodies: bodies)
    }

    public func updateShapeMaterial(body: Int, slot: Int = 0, world: Int? = nil, friction: Float? = nil, restitution: Float? = nil) throws {
        let worlds = world.map { Set([$0]) } ?? Set(0..<model.worldCount)
        try model.setBuiltinMaterial(body: body, slot: slot, worlds: worlds, friction: friction, restitution: restitution)
        let edit = SteelLiveModelEdit.material(model.builtinColliderID(body: body, slot: slot))
        edit.finish(refreshMass: invalidateMassMatrix, invalidate: { invalidateContactHistory($0, worlds: worlds) }, wake: {})
    }

    public func updateJointDOFs(_ dofs: [Int], _ update: SteelJointDOFUpdate) throws {
        model = try model.replacingDOFs(dofs, update)
        let owners = model.dofJoint
        finishModelEdit(.joint(update), bodies: dofs.map { Int(model.jointChild[Int(owners[$0])]) })
    }

    public func setBodyInertia(_ bodies: [Int], mass: Float, inertia: F3) throws {
        model = try model.replacingBodyInertia(bodies, mass: mass, inertia: inertia)
        finishModelEdit(.inertia, bodies: bodies)
    }

    private func finishModelEdit(_ edit: SteelLiveModelEdit, bodies: [Int]) {
        let worlds = Set(bodies.map { Int(model.bodyWorld[$0]) })
        edit.finish(refreshMass: { invalidateMassMatrix(worlds: worlds) }, invalidate: {
            invalidateContactHistory($0, worlds: worlds)
        }, wake: {})
    }

    private func invalidateContactHistory(_ edit: SteelEditedContactHistory, worlds: Set<Int>) {
        let rows = SteelWarmLayout.rowsPerPair
        func clearImpulse(_ identity: Int) {
            for i in identity * rows..<(identity + 1) * rows { warmLambda[i] = 0 }
        }
        for p in pairBodyA.indices where worlds.contains(model.pairWorld(pairBodyA[p], pairBodyB[p]))
            && edit.affects(model.builtInShapeID(body: Int(pairBodyA[p])), model.builtInShapeID(body: Int(pairBodyB[p]))) { clearImpulse(p) }
        for (key, id) in externalPairIdentity where worlds.contains(Int(key.world))
            && edit.affects(Int(key.shapeA), Int(key.shapeB), sources: model.contactShapeSources) { clearImpulse(id) }
        for pair in Array(frictionPatchHistory.keys) where worlds.contains(pair.world) {
            var history = frictionPatchHistory[pair]!
            for i in history.records.indices {
                let shapes = history.records[i].shapes
                let affects = shapes.map { edit.affects(Int($0.x), Int($0.y), sources: model.contactShapeSources) }
                    ?? edit.affects(model.builtInShapeID(body: pair.bodyA), model.builtInShapeID(body: pair.bodyB))
                if affects { history.records[i].tangentImpulse = .zero }
            }
            frictionPatchHistory[pair] = history
        }
    }
}

extension SteelMetalSolver {
    public func updateLinkFrames(_ bodies: [Int], _ update: SteelLinkFrameUpdate) throws {
        model = try model.replacingFrames(bodies, update)
        func write(_ transform: Transform, _ table: String, _ joint: Int) {
            let records = bModel[table]!.contents().assumingMemoryBound(to: XFormGPU.self)
            records[joint] = XFormGPU(p: SIMD4(transform.position, 0), q: transform.rotation.vector)
        }
        for b in bodies {
            let j = model.jointChild.firstIndex(of: Int32(b))!
            if let p = update.parent { write(p, "jointXp", j) }
            if let c = update.child { write(c, "jointXc", j) }
        }
        finishModelEdit(.frames, bodies: bodies)
    }

    public func updateShapeMaterial(body: Int, slot: Int = 0, world: Int? = nil, friction: Float? = nil, restitution: Float? = nil) throws {
        let worlds = world.map { Set([$0]) } ?? Set(0..<model.worldCount)
        try model.setBuiltinMaterial(body: body, slot: slot, worlds: worlds, friction: friction, restitution: restitution)
        if body >= 0 {
            let count = model.bodyCount / model.worldCount
            let mu = bModel["bodyFriction"]!.contents().assumingMemoryBound(to: Float.self)
            let bounce = bModel["bodyRestitution"]!.contents().assumingMemoryBound(to: Float.self)
            for w in worlds { mu[w * count + body] = model.bodyFriction[w * count + body]; bounce[w * count + body] = model.bodyRestitution[w * count + body] }
        } else if !model.groundEnabled || slot > 0 {
            let index = slot - (model.groundEnabled ? 1 : 0)
            bModel["staticFriction"]!.contents().assumingMemoryBound(to: Float.self)[index] = model.staticFriction[index]
            bModel["staticRestitution"]!.contents().assumingMemoryBound(to: Float.self)[index] = model.staticRestitution[index]
        }
        finishShapeEdit(.material(model.builtinColliderID(body: body, slot: slot)), worlds: worlds, body: body)
    }

    func finishShapeEdit(_ edit: SteelLiveModelEdit, worlds: Set<Int>, body: Int) {
        let perWorld = model.bodyCount / model.worldCount
        edit.finish(refreshMass: invalidateMassMatrix, invalidate: { invalidateContactHistory($0, worlds: worlds) }, wake: {
            guard options.sleepEnabled else { return }
            let targets = worlds.flatMap { w -> [Int] in
                let first = w * perWorld
                return body < 0 ? Array(first..<(first + perWorld)) : [first + body]
            }
            wake(bodies: targets, holdSteps: 1)
        })
    }

    public func updateJointDOFs(_ dofs: [Int], _ update: SteelJointDOFUpdate) throws {
        let edited = try model.replacingDOFs(dofs, update)
        guard hasCompiledLimitedDrive || !edited.hasLimitedDrive else {
            throw SteelConfigurationError.unsupported("activating a velocity-limited drive requires rebuilding this solver")
        }
        model = edited
        if update.stiffness != nil || update.damping != nil || update.effortLimit != nil {
            clampsDrivenVelocities = edited.hasLimitedDrive
        }
        let params = bModel["dofParams"]!.contents().assumingMemoryBound(to: Float.self)
        let owners = model.dofJoint, n = model.dofCount
        let bodies = dofs.map { Int(model.jointChild[Int(owners[$0])]) }
        for d in dofs {
            params[d] = model.armature[d]
            params[n + d] = model.targetKe[d]
            params[2 * n + d] = model.targetKd[d]
            params[3 * n + d] = model.clampsExplicitDriveEffort[d] ? -model.effortLimit[d] : model.effortLimit[d]
            params[9 * n + d] = model.jointFriction[d]
        }
        if options.sleepEnabled && (update.stiffness != nil || update.damping != nil) {
            let records = bModel["sleepNodes"]!.contents().assumingMemoryBound(to: SIMD2<UInt32>.self)
            for (i, value) in model.sleepNodes.enumerated() { records[i] = value }
        }
        finishModelEdit(.joint(update), bodies: bodies)
    }

    /// Updates the model tables in place. Call between completed GPU runs. Factor refresh is
    /// forced even when the simulation normally reuses its factor for several steps.
    public func setBodyInertia(_ bodies: [Int], mass: Float, inertia: F3) throws {
        model = try model.replacingBodyInertia(bodies, mass: mass, inertia: inertia)
        let masses = bModel["bodyMass"]!.contents().assumingMemoryBound(to: Float.self)
        let tensors = bModel["bodyInertia"]!.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for b in bodies {
            masses[b] = mass
            tensors[b] = SIMD4(inertia, tensors[b].w)
        }
        finishModelEdit(.inertia, bodies: bodies)
    }

    private func finishModelEdit(_ edit: SteelLiveModelEdit, bodies: [Int]) {
        let worlds = Set(bodies.map { Int(model.bodyWorld[$0]) })
        edit.finish(refreshMass: { invalidateMassMatrix(worlds: worlds) }, invalidate: {
            invalidateContactHistory($0, worlds: worlds)
        }, wake: { wake(bodies: bodies, holdSteps: 1) })
    }

    private func invalidateContactHistory(_ edit: SteelEditedContactHistory, worlds: Set<Int>) {
        invalidateCompoundPatchHistory(edit, worlds: worlds)
        if let residentContactPreparation {
            residentContactPreparation.invalidateContactHistory(edit, worlds: worlds)
            return
        }
        if lastRunUsedExternalContacts == true || contactStorage == .externalOnly {
            for (key, id) in externalPairIdentities where worlds.contains(Int(key.world))
                && edit.affects(Int(key.shapeA), Int(key.shapeB), sources: model.contactShapeSources) {
                invalidateContactHistory(pair: Int(id))
            }
        } else {
            let starts = bModel["worldPairStart"]!.contents().assumingMemoryBound(to: Int32.self)
            let a = bModel["pairBodyA"]!.contents().assumingMemoryBound(to: Int32.self)
            let b = bModel["pairBodyB"]!.contents().assumingMemoryBound(to: Int32.self)
            for w in worlds {
                for id in Int(starts[w])..<Int(starts[w + 1]) where
                    edit.affects(model.builtInShapeID(body: Int(a[id])), model.builtInShapeID(body: Int(b[id]))) {
                    invalidateContactHistory(pair: id)
                }
            }
        }
    }

    func invalidateContactHistory(pair id: Int) {
        let rows = SteelWarmLayout.rowsPerPair
        let warmBytes = rows * 4
        if bWarmStore.storageMode == .private {
            let warmSlot: Int
            if usesSparseWarmStore {
                let cap = max(capacity.maxContactPairsPerWorld, 1)
                let w = id / cap
                let slot = id - w * cap
                if slot < mappedPairSlots {
                    warmSlot = slot * model.worldCount + w
                } else {
                    warmSlot = -1
                }
            } else {
                warmSlot = id
            }
            if warmSlot >= 0, let cmd = queue.makeCommandBuffer() {
                syncSparseMappings(to: cmd)
                if let blit = cmd.makeBlitCommandEncoder() {
                    blit.fill(buffer: bWarmStore, range: (warmSlot * warmBytes)..<((warmSlot + 1) * warmBytes), value: 0)
                    blit.endEncoding()
                }
                cmd.commit()
                cmd.waitUntilCompleted()
            }
        } else {
            memset(bWarmStore.contents() + id * warmBytes, 0, warmBytes)
        }
        if options.frictionModel != .steelMetal {
            let stride = Self.frictionPatchPairStride
            let slotIndex: Int
            if usesSparsePairSlots {
                let cap = max(capacity.maxContactPairsPerWorld, 1)
                let w = id / cap
                let slot = id - w * cap
                guard slot < mappedPairSlots else { return }
                slotIndex = slot * model.worldCount + w
            } else {
                slotIndex = id
            }
            if bFrictionPatches.storageMode == .private {
                guard let staging = device.makeBuffer(length: stride, options: .storageModeShared),
                      let cmd1 = queue.makeCommandBuffer()
                else { return }
                syncSparseMappings(to: cmd1)
                if let blit = cmd1.makeBlitCommandEncoder() {
                    blit.copy(from: bFrictionPatches, sourceOffset: slotIndex * stride, to: staging, destinationOffset: 0, size: stride)
                    blit.endEncoding()
                }
                cmd1.commit()
                cmd1.waitUntilCompleted()
                invalidateNewtonAnchors(staging.contents())
                if let cmd2 = queue.makeCommandBuffer(), let blit = cmd2.makeBlitCommandEncoder() {
                    blit.copy(from: staging, sourceOffset: 0, to: bFrictionPatches, destinationOffset: slotIndex * stride, size: stride)
                    blit.endEncoding()
                    cmd2.commit()
                    cmd2.waitUntilCompleted()
                }
            } else {
                invalidateNewtonAnchors(bFrictionPatches.contents() + slotIndex * stride)
            }
        }
    }

    private func invalidateCompoundPatchHistory(_ edit: SteelEditedContactHistory, worlds: Set<Int>) {
        guard let saved = compoundPatches?.history else { return }
        let stride = CompoundPatches.savedStride, count = capacity.maxContactPairsPerWorld
        if saved.storageMode == .private {
            let activeSlots = mappedPairSlots
            let totalBytes = model.worldCount * activeSlots * stride
            guard totalBytes > 0,
                  let staging = device.makeBuffer(length: totalBytes, options: .storageModeShared),
                  let cmd1 = queue.makeCommandBuffer()
            else { return }
            syncSparseMappings(to: cmd1)
            if let blit = cmd1.makeBlitCommandEncoder() {
                blit.copy(from: saved, sourceOffset: 0, to: staging, destinationOffset: 0, size: totalBytes)
                blit.endEncoding()
            }
            cmd1.commit()
            cmd1.waitUntilCompleted()
            let step = usesSparsePairSlots ? model.worldCount * stride : stride
            var modified = false
            for w in worlds {
                let base = staging.contents() + (usesSparsePairSlots ? w * stride : w * activeSlots * stride)
                let header = base.assumingMemoryBound(to: SIMD4<UInt32>.self)
                for i in 0..<min(Int(header[2].z), activeSlots) {
                    let pair = base + i * step
                    let record = pair.assumingMemoryBound(to: SIMD4<Int32>.self)
                    guard edit.affects(Int(record[0].z), Int(record[0].w), sources: model.contactShapeSources) else { continue }
                    invalidateNewtonAnchors(pair + 48)
                    modified = true
                }
            }
            if modified, let cmd2 = queue.makeCommandBuffer(), let blit = cmd2.makeBlitCommandEncoder() {
                blit.copy(from: staging, sourceOffset: 0, to: saved, destinationOffset: 0, size: totalBytes)
                blit.endEncoding()
                cmd2.commit()
                cmd2.waitUntilCompleted()
            }
            return
        }
        for w in worlds {
            let base = saved.contents() + w * count * stride
            // SavedCompoundPair starts with the key, material, and state. Only entry zero holds the count.
            let header = base.assumingMemoryBound(to: SIMD4<UInt32>.self)
            for i in 0..<min(Int(header[2].z), count) {
                let pair = base + i * stride
                let record = pair.assumingMemoryBound(to: SIMD4<Int32>.self)
                guard edit.affects(Int(record[0].z), Int(record[0].w), sources: model.contactShapeSources) else { continue }
                invalidateNewtonAnchors(pair + 48)
            }
        }
    }

    private func invalidateNewtonAnchors(_ pair: UnsafeMutableRawPointer) {
        // Keep the two previous poses, build stamp, support records and witnesses.
        let records = (pair + 96).assumingMemoryBound(to: SIMD4<Float>.self)
        for slot in 0..<Self.slotsPerPair {
            for field in 1...3 { records[7 * slot + field].w = 0 } // local friction impulse
        }
    }
}

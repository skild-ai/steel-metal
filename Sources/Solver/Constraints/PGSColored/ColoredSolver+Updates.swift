// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import simd

extension ColoredSolver {
    func sceneFloatRecords(_ world: Int) -> UnsafeMutablePointer<SIMD4<Float>> {
        let buffer = buffers[.sceneFloats]!
        let plane = perWorldSceneFloats ? worldContents(buffer, world) : buffer.contents()
        return plane.assumingMemoryBound(to: SIMD4<Float>.self)
    }

    /// Keep identical replicas on a single immutable table until a caller edits an individual
    /// model. Existing dispatches then use the same plane addressing as mutable solver state.
    private func separateSceneFloatPlanes() throws {
        guard batchWorlds > 1 && !perWorldSceneFloats else { return }
        let old = buffers[.sceneFloats]!
        let (size, overflow) = old.length.multipliedReportingOverflow(by: batchWorlds)
        guard !overflow, size <= device.maxBufferLength,
              let new = device.makeBuffer(length: size, options: .storageModeShared) else {
            throw ColoredSolverError.device("cannot allocate per-world model properties")
        }
        new.label = old.label
        for world in 0..<batchWorlds {
            (new.contents() + world * old.length).copyMemory(from: old.contents(), byteCount: old.length)
        }
        func rebind(_ original: Dispatch) -> Dispatch {
            var dispatch = original
            for i in dispatch.bindings.indices where dispatch.bindings[i].buffer === old {
                dispatch.strides[dispatch.bindings[i].index] = UInt64(old.length)
                dispatch.bindings[i].buffer = new
            }
            return dispatch
        }
        dispatches = dispatches.map(rebind)
        loopDispatches = loopDispatches.mapValues(rebind)
        buffers[.sceneFloats] = new
        perWorldSceneFloats = true
    }

    private func applySceneFloatEdit(
        world: Int?,
        errorMessage: String,
        edit: SteelLiveModelEdit,
        body: Int,
        leaves: [Int] = [],
        write: (UnsafeMutablePointer<SIMD4<Float>>) -> Void
    ) throws {
        let affected = try steelResolveEditWorlds(
            world,
            worldCount: batchWorlds,
            errorFactory: { ColoredSolverError.scene($0) },
            message: errorMessage)
        waitUntilIdle()
        if world != nil { try separateSceneFloatPlanes() }
        for plane in perWorldSceneFloats ? affected : [0] {
            write(sceneFloatRecords(plane))
        }
        for batch in affected {
            finishModelEdit(edit, world: batch, body: body, leaves: leaves)
        }
    }

    /// Change a retained joint's parent or child attachment frame in one or every replica.
    public func updateLinkFrames(_ body: Int, _ update: SteelLinkFrameUpdate, world: Int? = nil) throws {
        try update.validate()
        guard (0..<scene.bodyCount).contains(body) else {
            throw ColoredSolverError.scene("invalid body or world for link frame update")
        }
        let link = Int(sceneFloatRecords(world ?? 0)[bodyTable + body * 8].w)
        guard link >= 0, !scene.jointLayout.freeRoots.contains(where: { $0.body == body }) else {
            throw ColoredSolverError.scene("body has no retained joint attachment frames")
        }
        let first = Int(scene.constants["SF_LINK"]!) + 6 * link
        try applySceneFloatEdit(
            world: world,
            errorMessage: "invalid body or world for link frame update",
            edit: .frames,
            body: body
        ) { records in
            for (offset, frame) in [(1, update.parent), (3, update.child)] {
                guard let frame else { continue }
                records[first + offset] = SIMD4(frame.position, records[first + offset].w)
                records[first + offset + 1] = frame.rotation.vector
            }
        }
    }

    /// Replace a body's mass and principal moments in its body axes, in every replica or one
    /// selected replica. The simulation clock, coordinates, velocities and controls persist.
    public func setBodyInertia(_ body: Int, mass: Float, inertia: SIMD3<Float>, world: Int? = nil) throws {
        try steelValidateBodyInertia(mass: mass, inertia: inertia)
        guard (0..<scene.bodyCount).contains(body) else {
            throw ColoredSolverError.scene("invalid body or world for inertial update")
        }
        let start = bodyTable + body * 8
        guard sceneFloatRecords(world ?? 0)[start + 1].w > 0 else {
            throw ColoredSolverError.scene("inertial update requires an existing massive body")
        }
        try applySceneFloatEdit(
            world: world,
            errorMessage: "invalid body or world for inertial update",
            edit: .inertia,
            body: body
        ) { table in
            let prescribed = UInt32(table[start + 7].w) & 1 != 0
            table[start].x = prescribed ? 0 : 1 / mass
            table[start + 1].w = mass
            for r in 0..<3 {
                var row = SIMD3<Float>.zero, inverse = SIMD3<Float>.zero
                row[r] = inertia[r]
                inverse[r] = prescribed ? 0 : 1 / inertia[r]
                table[start + 2 + r] = SIMD4(row, table[start + 2 + r].w)
                table[start + 5 + r] = SIMD4(inverse, table[start + 5 + r].w)
            }
        }
    }

    /// `SteelMetalSolver.setBodyMassProperties` as far as the body table holds it without a repack:
    /// a mass, and a tensor whose principal axes are the body's compiled axes (`principalRotation`
    /// orients them in the update's frame). The centre of mass stays where it is; a `com` equal to
    /// it to float rounding is accepted.
    public func setBodyMassProperties(
        _ body: Int, _ update: SteelMassPropertiesUpdate, principalRotation: Quat = Quat(real: 1, imag: .zero),
        world: Int? = nil
    ) throws {
        let axes = try update.principalAxes()
        guard (0..<scene.bodyCount).contains(body) else {
            throw ColoredSolverError.scene("invalid body or world for inertial update")
        }
        let worlds = try steelResolveEditWorlds(
            world, worldCount: batchWorlds, errorFactory: { ColoredSolverError.scene($0) },
            message: "invalid body or world for inertial update")
        let start = bodyTable + body * 8, records = sceneFloatRecords(0)
        guard UInt32(records[start + 7].w) & 1 == 0 else {
            throw SteelConfigurationError.unsupported("a prescribed body keeps its mass properties")
        }
        // A scene packed directly from a full tensor holds it in the body frame, not in principal axes.
        guard records[start + 2].y == 0, records[start + 2].z == 0, records[start + 3].z == 0 else {
            throw SteelConfigurationError.unsupported("a body packed with a full inertia tensor keeps it")
        }
        let principal = axes.map { BodyFrame(axes: $0) }
        let compiled = SteelCompiledBodyFrame(principalRotation)
        // Moments along the compiled axes: the compiler's when it finds those axes, otherwise the
        // diagonal of the tensor in the compiled frame when that is diagonal there (repeated
        // moments leave the compiler a choice of axes, e.g. an isotropic tensor on a tilted body).
        var moments = axes.map { SIMD3<Float>($0.moments) }
        if let principal, let inertia = update.inertia, principal.rotationFloat.vector != principalRotation.vector {
            guard let diagonal = compiled.diagonal(of: inertia) else {
                throw SteelConfigurationError.unsupported(
                    "turning a body's principal axes is unavailable with the colored solver")
            }
            moments = diagonal
        }
        if let com = update.com {
            let target = compiled.compiled(com)
            for w in worlds {
                let current = centreOfMass(body, world: w)
                guard simd_length(target - current) <= 1e-6 * max(1, simd_length(current)) else {
                    throw SteelConfigurationError.unsupported(
                        "moving a centre of mass is unavailable with the colored solver")
                }
            }
        }
        // Fill the values the update keeps from each edited table.
        for target in world == nil && !perWorldSceneFloats ? [nil] : worlds.map(Optional.some) {
            let table = sceneFloatRecords(target ?? 0)
            let current = F3(table[start + 2].x, table[start + 3].y, table[start + 4].z)
            try setBodyInertia(body, mass: update.mass ?? table[start + 1].w, inertia: moments ?? current, world: target)
        }
    }

    /// Change one collider's friction or restitution in one or every replica.
    public func updateShapeMaterial(body: Int, slot: Int = 0, world: Int? = nil, friction: Float? = nil, restitution: Float? = nil) throws {
        try steelValidateContactMaterial(friction: friction, restitution: restitution)
        guard body >= -1, body < scene.bodyCount else {
            throw ColoredSolverError.scene("invalid body or world for shape material")
        }
        let collider = try scene.editedCollider(body: body, slot: slot)
        let base = observationConstant("SF_SHAPE")
        try applySceneFloatEdit(
            world: world,
            errorMessage: "invalid body or world for shape material",
            edit: .material(collider.source),
            body: body,
            leaves: collider.leaves
        ) { table in
            for leaf in collider.leaves {
                if let friction { table[base + 7 * leaf].z = friction }
                if let restitution { table[base + 7 * leaf + 4].x = restitution }
            }
        }
    }

    /// Change a retained DOF's rotor inertia, drive gains, drive effort bound or dry friction.
    public func updateJointDOF(_ dof: Int, _ update: SteelJointDOFUpdate, world: Int? = nil) throws {
        try update.validate()
        guard scene.jointLayout.dof.indices.contains(dof) else {
            throw ColoredSolverError.scene("invalid joint DOF or world")
        }
        let packed = scene.jointLayout.dof[dof]
        guard packed >= 0 else { throw ColoredSolverError.scene("a free body has no live joint properties") }
        let slot = observationConstant("SF_DOF") + 5 * packed
        let records = sceneFloatRecords(world ?? 0)
        let linkRecord = records[observationConstant("SF_LINK") + 6 * Int(records[slot + 1].w)]
        let body = Int(linkRecord.w)
        try update.validateCoordinate(scalar: records[slot + 2].w != 0, ball: linkRecord.x == Float(scene.constants["JT_BALL"]!))
        try applySceneFloatEdit(
            world: world,
            errorMessage: "invalid joint DOF or world",
            edit: .joint(update),
            body: body
        ) { table in
            // A prescribed body's DOFs keep the response that prescription selected.
            if UInt32(table[bodyTable + 8 * body + 7].w) & 1 == 0 {
                let value = update.massAndFriction(F3(table[slot].x, table[slot + 2].y, table[slot + 3].w))
                table[slot].x = value.x
                table[slot + 2].y = value.y
            }
            if let cap = update.effortLimit {
                table[slot].w = SteelModel.driveEffortBound(cap, augmented: false)
                // The model bridge selects a finite-effort row for this drive. Direct
                // colored input with no per-axis override keeps its scene-wide policy.
                if table[slot + 4].z != 0 && table[slot + 4].w == 0 { table[slot + 4].z = 1 }
            }
            if let v = update.stiffness { table[slot].y = v }
            if let v = update.damping { table[slot].z = v }
        }
    }

    private func finishModelEdit(_ edit: SteelLiveModelEdit, world: Int, body: Int, leaves: [Int] = []) {
        edit.finish(refreshMass: {
            if let offset = scene.constants["A_MASS_DT"] {
                let art = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
                memset(art + Int(offset), 0, Int(scene.constants["NA"] ?? 0) * MemoryLayout<Float>.stride)
            }
        }, invalidate: { invalidateContactHistory($0, batch: world) }, wake: {
            guard scene.constants["SLEEP"] == 1 else { return }
            let records = sceneFloatRecords(world)
            let art = worldContents(buffers[.articulations]!, world).assumingMemoryBound(to: Float.self)
            let sleep = observationConstant("A_SLP")
            let targets: [Int]
            if body < 0 {
                let checkDomains = (scene.constants["GLOBAL_CONTACT_WORLDS"] ?? 0) > 0
                let words = buffers[.sceneWords]!.contents().assumingMemoryBound(to: UInt32.self)
                let domains = checkDomains ? observationConstant("SU_CONTACT_WORLD") : 0
                targets = SteelCollisionVisibility.visibleBodies(
                    owner: body,
                    leaves: leaves,
                    bodyCount: scene.bodyCount,
                    shapeBodies: scene.shapeBodies,
                    shapeWorlds: scene.shapeWorlds,
                    domainOfLeaf: checkDomains ? { words[domains + $0] >> 1 } : nil)
            } else {
                targets = [body]
            }
            for b in targets {
                let articulation = Int(records[bodyTable + b * 8].z)
                let node = articulation >= 0 ? scene.bodyCount + articulation : b
                art[sleep + node * 4] = 0
                art[sleep + node * 4 + 3] = 1
            }
        })
    }

    private func invalidateContactHistory(_ edit: SteelEditedContactHistory, batch: Int) {
        let pointSources = scene.contactShapeSources
        invalidateContactHistory(batch: batch, clearAllPoints: edit.source == nil) { shapeA, shapeB in
            edit.affects(shapeA, shapeB, sources: pointSources)
        }
    }

    private func invalidateContactHistory(bodies changedBodies: Set<Int>, batch: Int) {
        let shapeBodies = scene.shapeBodies
        invalidateContactHistory(batch: batch) { shapeA, shapeB in
            let bodyA = shapeBodies.indices.contains(shapeA) ? shapeBodies[shapeA] : -1
            let bodyB = shapeBodies.indices.contains(shapeB) ? shapeBodies[shapeB] : -1
            return (bodyA >= 0 && changedBodies.contains(bodyA))
                || (bodyB >= 0 && changedBodies.contains(bodyB))
        }
    }

    private func invalidateContactHistory(batch: Int, clearAllPoints: Bool = false, affects: (Int, Int) -> Bool) {
        let warm = worldContents(buffers[.warmStart]!, batch).assumingMemoryBound(to: UInt32.self)
        let points = scene.capacity.warmStartHash, anchors = scene.capacity.anchorHash
        let rows = scene.capacity.contacts + scene.capacity.articulationRows
        let anchorKeys = 10 * points, anchorValues = anchorKeys + 2 * anchors
        let words = observationConstant("AVN")
        let records = observationConstant("AVCOUNT")
        let identities = anchorValues + 2 * records * words
        if clearAllPoints {
            memset(warm + 2 * points, 0, 8 * points * 4)
        } else {
            for g in 0..<2 {
                let generation = g * points
                forEachOccupiedContactSlot(warm + generation, count: points) { slot, key in
                    let address = generation + slot, entry = Int(key)
                    guard entry <= rows else { return }
                    let id = identities + 3 * (g * rows + entry - 1)
                    if affects(Int(warm[id]), Int(warm[id + 1])) {
                        // Clearing a hash key would break the probe chain of unrelated points.
                        memset(warm + 2 * points + 4 * address, 0, 16)
                    }
                }
            }
        }
        guard scene.constants["PATCH"] == 1 else { return }
        // A generation stores one record per witness. Clearing its presence
        // forces a sleeping pair to rebuild without breaking the pair hash.
        for slot in 0..<(2 * records) {
            let record = anchorValues + slot * words
            guard (warm[record + 1] & 4) != 0,
                  affects(Int(warm[record + 20]), Int(warm[record + 21]))
            else { continue }
            memset(warm + record + 8, 0, 3 * 4)
        }
    }

    // MARK: - Runtime Activation (Newton PR #6127)

    private static let bodyInactiveFlagBit: UInt32 = 8

    /// Number of model/authored articulations (including standalone free-body articulations),
    /// matching `SteelModel.articulationCount`.
    public var articulationCount: Int { scene.articulationBodies.count }

    /// Per-body runtime active mask in `world`.
    public func bodyActive(world: Int = 0) -> [Bool] {
        precondition((0..<batchWorlds).contains(world), "world index out of range")
        let records = sceneFloatRecords(world)
        return (0..<scene.bodyCount).map { body in
            (UInt32(records[bodyTable + body * 8 + 7].w) & Self.bodyInactiveFlagBit) == 0
        }
    }

    /// Per-articulation runtime active mask in `world`, indexed identically to `SteelModel`.
    public func articulationActive(world: Int = 0) -> [Bool] {
        precondition((0..<batchWorlds).contains(world), "world index out of range")
        let records = sceneFloatRecords(world)
        return scene.articulationBodies.map { bodies in
            bodies.contains { body in
                (UInt32(records[bodyTable + body * 8 + 7].w) & Self.bodyInactiveFlagBit) == 0
            }
        }
    }

    /// Place a standalone free body at a new world frame pose (and optional COM twist) without
    /// rebuilding pipelines. Throws `SteelConfigurationError.unsupported` for articulated links,
    /// whose poses are determined by joint coordinates.
    public func setBodyPose(
        _ body: Int,
        position: SIMD3<Float>,
        rotation: Quat,
        twist: SteelBodyTwist? = nil,
        world: Int = 0
    ) throws {
        precondition((0..<scene.bodyCount).contains(body), "body index outside scene")
        precondition((0..<batchWorlds).contains(world), "world index out of range")
        let records = sceneFloatRecords(world)
        guard Int(records[bodyTable + body * 8].z) < 0 else {
            throw SteelConfigurationError.unsupported(
                "setBodyPose only supports standalone free bodies; articulated link poses are determined by joint coordinates")
        }
        waitUntilIdle()
        let q = rotation.normalized
        let com = position + q.act(centreOfMass(body, world: world))
        let pose = worldContents(poses, world).assumingMemoryBound(to: SIMD4<Float>.self)
        pose[body * 2] = SIMD4(com, 0)
        pose[body * 2 + 1] = q.vector
        if let twist {
            let vel = worldContents(buffers[.twists]!, world).assumingMemoryBound(to: SIMD4<Float>.self)
            vel[body * 2] = SIMD4(twist.linear, 0)
            vel[body * 2 + 1] = SIMD4(twist.angular, 0)
        }
        let counters = worldContents(buffers[.counters]!, world).assumingMemoryBound(to: UInt32.self)
        counters[3] = 1
    }

    private func validateRuntimeActivitySupported() throws {
        if (scene.constants["NLOOP"] ?? 0) > 0 || (scene.constants["NPIN"] ?? 0) > 0 {
            throw SteelConfigurationError.unsupported(
                "runtime articulation/body activation is not supported on models with loop closures")
        }
        if (scene.constants["NMIMIC"] ?? 0) > 0 {
            throw SteelConfigurationError.unsupported(
                "runtime articulation/body activation is not supported on models with mimic constraints")
        }
    }

    /// Activate or deactivate a single standalone free body at runtime without rebuilding Metal
    /// pipelines or resizing GPU buffers. Throws `SteelConfigurationError.unsupported` if `body`
    /// belongs to a multi-link or non-free articulation; use `setArticulationActive(_:active:world:)`.
    public func setBodyActive(_ body: Int, active: Bool, world: Int? = nil) throws {
        try validateRuntimeActivitySupported()
        guard (0..<scene.bodyCount).contains(body) else {
            throw ColoredSolverError.scene("invalid body index \(body) for setBodyActive")
        }
        let records = sceneFloatRecords(world ?? 0)
        guard Int(records[bodyTable + body * 8].z) < 0 else {
            throw SteelConfigurationError.unsupported(
                "setBodyActive only supports standalone free bodies; use setArticulationActive for articulated links")
        }
        try applyBodyActivityUpdates([(body, active)], world: world)
    }

    /// Activate or deactivate all bodies in a single articulation at runtime, using the exact same
    /// model articulation index as CPU and Serial Metal.
    public func setArticulationActive(_ index: Int, active: Bool, world: Int? = nil) throws {
        try validateRuntimeActivitySupported()
        guard scene.articulationBodies.indices.contains(index) else {
            throw ColoredSolverError.scene("invalid articulation index \(index) for setArticulationActive")
        }
        let updates = scene.articulationBodies[index].map { ($0, active) }
        try applyBodyActivityUpdates(updates, world: world)
    }

    /// Activate or deactivate articulations using a boolean mask indexed identically to `SteelModel`.
    public func setArticulationActivity(_ active: [Bool], world: Int? = nil) throws {
        try validateRuntimeActivitySupported()
        let count = scene.articulationBodies.count
        guard active.count == count else {
            throw ColoredSolverError.scene(
                "setArticulationActivity requires \(count) entries, got \(active.count)")
        }
        var updates: [(Int, Bool)] = []
        updates.reserveCapacity(scene.bodyCount)
        for (art, bodies) in scene.articulationBodies.enumerated() {
            let want = active[art]
            for body in bodies {
                updates.append((body, want))
            }
        }
        try applyBodyActivityUpdates(updates, world: world)
    }

    private func applyBodyActivityUpdates(_ updates: [(Int, Bool)], world: Int?) throws {
        let affected = try steelResolveEditWorlds(
            world,
            worldCount: batchWorlds,
            errorFactory: { ColoredSolverError.scene($0) },
            message: "invalid world for runtime activation update")
        waitUntilIdle()
        if world != nil { try separateSceneFloatPlanes() }
        var changedBodies = Set<Int>()
        var deactivatedBodies = Set<Int>()
        for plane in perWorldSceneFloats ? affected : [0] {
            let records = sceneFloatRecords(plane)
            for (body, active) in updates {
                let idx = bodyTable + body * 8 + 7
                let oldFlags = UInt32(records[idx].w)
                let newFlags = active ? (oldFlags & ~Self.bodyInactiveFlagBit) : (oldFlags | Self.bodyInactiveFlagBit)
                if newFlags != oldFlags {
                    records[idx].w = Float(newFlags)
                    changedBodies.insert(body)
                    if !active {
                        deactivatedBodies.insert(body)
                    }
                }
            }
        }
        guard !changedBodies.isEmpty else { return }
        for batch in affected {
            let records = sceneFloatRecords(batch)
            // Zero twists immediately for newly deactivated bodies.
            if !deactivatedBodies.isEmpty {
                let vel = worldContents(buffers[.twists]!, batch).assumingMemoryBound(to: SIMD4<Float>.self)
                for body in deactivatedBodies {
                    vel[body * 2] = .zero
                    vel[body * 2 + 1] = .zero
                }
            }
            // Force broadphase re-detection on the next step so contacts are cleanly rebuilt/removed.
            let counters = worldContents(buffers[.counters]!, batch).assumingMemoryBound(to: UInt32.self)
            counters[3] = 1
            // Invalidate mass refresh schedule for affected packed articulations.
            if let offset = scene.constants["A_MASS_DT"] {
                let art = worldContents(buffers[.articulations]!, batch).assumingMemoryBound(to: Float.self)
                let na = Int(scene.constants["NA"] ?? 0)
                for body in changedBodies {
                    let articulation = Int(records[bodyTable + body * 8].z)
                    if articulation >= 0 && articulation < na {
                        art[Int(offset) + articulation] = 0
                    }
                }
            }
            // Clear stale warm-start and friction patch history ONLY for pairs touching changed bodies.
            invalidateContactHistory(bodies: changedBodies, batch: batch)
            // Wake sleep nodes for any changed bodies.
            if scene.constants["SLEEP"] == 1 {
                let art = worldContents(buffers[.articulations]!, batch).assumingMemoryBound(to: Float.self)
                let sleep = observationConstant("A_SLP")
                for body in changedBodies {
                    let articulation = Int(records[bodyTable + body * 8].z)
                    let node = articulation >= 0 ? scene.bodyCount + articulation : body
                    art[sleep + node * 4] = 0
                    art[sleep + node * 4 + 1] = 0
                    art[sleep + node * 4 + 3] = 1
                }
            }
        }
    }
}

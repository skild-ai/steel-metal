// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import SteelCore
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
        let warm = worldContents(buffers[.warmStart]!, batch).assumingMemoryBound(to: UInt32.self)
        let points = scene.capacity.warmStartHash, anchors = scene.capacity.anchorHash
        let rows = scene.capacity.contacts + scene.capacity.articulationRows
        let anchorKeys = 10 * points, anchorValues = anchorKeys + 2 * anchors
        let words = observationConstant("AVN")
        let records = observationConstant("AVCOUNT")
        let identities = anchorValues + 2 * records * words
        // Point keys store collision leaves; compare them by authored shape.
        let pointSources = scene.contactShapeSources
        if edit.source == nil {
            memset(warm + 2 * points, 0, 8 * points * 4)
        } else {
            for g in 0..<2 {
                let generation = g * points
                forEachOccupiedContactSlot(warm + generation, count: points) { slot, key in
                    let address = generation + slot, entry = Int(key)
                    guard entry <= rows else { return }
                    let id = identities + 3 * (g * rows + entry - 1)
                    if edit.affects(Int(warm[id]), Int(warm[id + 1]), sources: pointSources) {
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
                  edit.affects(Int(warm[record + 20]), Int(warm[record + 21]), sources: scene.contactShapeSources)
            else { continue }
            memset(warm + record + 8, 0, 3 * 4)
        }
    }
}

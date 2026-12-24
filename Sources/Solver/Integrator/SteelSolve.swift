// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import simd
import Scene
import Dispatch

// Constraint rows + matrix-free projected Gauss-Seidel.
//
// Deliberate simplification over Newton feather_pgs: ONE row family. Newton
// splits articulated contacts (D-wide dense rows) from free-rigid contacts
// (6D matrix-free rows) as a CUDA occupancy optimization. Here every body —
// free rigids included — is an articulation inside its world's DOF window,
// so a single J/Y row representation covers contacts, friction, joint
// limits, and velocity limits with identical math and half the code paths.
// The cost is O(worldDofs) per row instead of O(12) for free-body rows,
// irrelevant at RL world sizes (≤ 40 DOFs); revisit only for pile scenes.

extension SteelCPUSolver {

    struct ContactPoint {
        var world: Int
        var bodyA: Int  // -1 = static world geometry
        var bodyB: Int
        var pointA: F3  // world
        var pointB: F3  // world
        var normal: F3  // world, A → B (Newton convention)
        // Classify patch geometry before world-position rounding amplifies
        // tiny separation differences. Row targets retain the GPU's Float
        // world-witness equations.
        var groupingGap: Float? = nil
        var friction: Float  // dynamic/sliding coefficient
        var staticFriction: Float = .nan
        var restitution: Float
        /// Stable warm-start identity: pairIndex * 8 + slot.
        var identity: Int = -1
        var externalShapes: SIMD2<Int32>? = nil
        var producerFeature: UInt32? = nil
        var motionA = SteelSurfaceRotation()
        var motionB = SteelSurfaceRotation()
    }

    // ════════════════════════════════════════════════════════════════════
    // Minimal narrow phase for the built-in shapes (test scenes; the
    // production path feeds an external RigidContactStream).
    // ════════════════════════════════════════════════════════════════════

    func collide(_ state: SteelState, dt: Float = 1.0 / 240) -> [ContactPoint] {
        precondition(
            model.kinematicRotations.isEmpty,
            "prescribed rotation requires an external contact producer")
        precondition(
            contactStorage == .compatible,
            "Steel external-only solver requires a contact stream")
        var contacts: [ContactPoint] = []
        // Per-body point-speed bound for the speculative margin: the fastest
        // any point on the body can move this step.
        for b in 0..<model.bodyCount {
            let art = Int(model.jointArticulation[jointOfBody(b)])
            let v = bodyV[b]
            let vCom = v.lin + simd_cross(v.ang, bodyComWorld[b] - articulationOrigin[art])
            bodySpeedBound[b] =
                simd_length(vCom)
                + simd_length(v.ang) * bodyRadius[b]
        }

        for pair in 0..<pairBodyA.count {
            let firstContact = contacts.count
            defer {
                if contacts.count == firstContact {
                    nativeFeatureSlots[pair] = SteelContactFeatureSlots()
                }
            }
            let a = Int(pairBodyA[pair])
            let bRaw = Int(pairBodyB[pair])
            guard bodyActive[a], (bRaw < 0 || bodyActive[bRaw]) else { continue }
            guard steelContactCanRespond(a, bRaw, bodyHasResponseDof) else { continue }
            let identityBase = pair * 8
            let world = Int(model.bodyWorld[a])
            // Tight resting band + this step's closing distance
            // (see SteelOptions.contactMargin).
            let gapA = model.shapeContactGap(a), gapB = model.shapeContactGap(bRaw)
            let margin: Float
            if let cap = options.speculativeContactGapMax {
                let base = (gapA ?? options.contactMargin / 2) + (gapB ?? options.contactMargin / 2)
                margin = max(base, min(cap, dt * (bodySpeedBound[a] + (bRaw >= 0 ? bodySpeedBound[bRaw] : 0)))).nextUp
            } else if gapA != nil || gapB != nil {
                margin = ((gapA ?? options.contactMargin / 2) + (gapB ?? options.contactMargin / 2)).nextUp
            } else {
                margin = options.contactMargin + options.contactSpeculativeScale
                    * dt * (bodySpeedBound[a] + (bRaw >= 0 ? bodySpeedBound[bRaw] : 0))
            }
            let poseA = bodyQ[a]
            let shapeA = model.bodyShape[a]
            let fA = model.bodyFriction[a]
            let rA = model.bodyRestitution[a]

            if bRaw == -1 {
                collideWithGroundPlane(
                    a, poseA, shapeA, margin: margin,
                    world: world,
                    friction: options.frictionCombine.combine(fA, model.groundFriction),
                    restitution: options.restitutionCombine.combine(rA, model.groundRestitution),
                    identityBase: identityBase,
                    into: &contacts)
                continue
            }
            if bRaw <= -2 {
                let k = -2 - bRaw
                collideShapePair(
                    world: world, margin: margin, identityBase: identityBase,
                    bodyA: a, poseA: poseA, shapeA: shapeA,
                    bodyB: -1, poseB: model.staticPoses[k],
                    shapeB: model.staticShapes[k],
                    friction: options.frictionCombine.combine(fA, model.staticFriction[k]),
                    restitution: options.restitutionCombine.combine(rA, model.staticRestitution[k]),
                    into: &contacts)
                continue
            }
            let b = bRaw
            collideShapePair(
                world: world, margin: margin, identityBase: identityBase,
                bodyA: a, poseA: poseA, shapeA: shapeA,
                bodyB: b, poseB: bodyQ[b], shapeB: model.bodyShape[b],
                friction: options.frictionCombine.combine(fA, model.bodyFriction[b]),
                restitution: options.restitutionCombine.combine(rA, model.bodyRestitution[b]),
                into: &contacts)
        }
        if let cap = options.speculativeContactGapMax {
            func velocity(_ body: Int, _ point: F3) -> F3 {
                guard body >= 0 else { return .zero }
                let art = Int(model.jointArticulation[jointOfBody(body)])
                let v = bodyV[body]
                return v.lin + simd_cross(v.ang, point-articulationOrigin[art])
            }
            contacts.removeAll { c in
                let pair = c.identity / SteelWarmLayout.contactsPerPair
                let base = (model.shapeContactGap(Int(pairBodyA[pair])) ?? options.contactMargin/2)
                    + (model.shapeContactGap(Int(pairBodyB[pair])) ?? options.contactMargin/2)
                let gap = simd_dot(c.pointB-c.pointA,c.normal)
                let closing = simd_dot(c.normal,velocity(c.bodyA,c.pointA)-velocity(c.bodyB,c.pointB))
                return gap > max(base,min(cap,max(0,closing)*dt))
            }
        }
        return contacts
    }

    /// Translate the shared scene-collider stream into Steel row-builder
    /// contacts. This is deliberately a thin adapter: geometry/material
    /// generation stays outside the impulse solver.
    struct ExternalContactRun {
        let key: ExternalPairKey
        let start: Int
        let end: Int
        let world: Int
        let bodyA: Int
        let bodyB: Int
    }

    /// Validate the complete stream without changing solver history. A bad
    /// producer frame must not consume a simulation step or partially recycle
    /// warm-start identities before reporting its contract error.
    func validatedExternalContactRuns(
        _ stream: RigidContactStream
    ) throws
        -> [ExternalContactRun]
    {
        guard stream.candidateCount <= stream.count else {
            throw SteelContactStreamError.capacityExceeded(
                demanded: stream.candidateCount, emitted: stream.count)
        }
        guard stream.count >= 0, stream.count <= stream.records.count,
            stream.count <= stream.materials.count
        else {
            throw SteelContactStreamError.invalidStorage(
                count: stream.count, records: stream.records.count,
                materials: stream.materials.count)
        }

        let bodiesPerWorld = model.contactBodyOfShapeIsGlobal ? 0 : model.bodyCount / max(model.worldCount, 1)
        func body(for shape: Int32, world: Int) throws -> Int {
            guard shape >= 0 else { return -1 }
            let index = Int(shape)
            guard model.contactBodyOfShape.indices.contains(index) else {
                throw SteelContactStreamError.invalidShape(index: index)
            }
            let local = model.contactBodyOfShape[index]
            guard local != Int32.min else {
                throw SteelContactStreamError.disabledShape(index: index)
            }
            return local < 0 ? -1 : Int(local) + world * bodiesPerWorld
        }

        var runs: [ExternalContactRun] = []
        runs.reserveCapacity(min(stream.count, externalPairIdentityLimit))
        var closedPairs = Set<ExternalPairKey>()
        var pairsPerWorld = [Int](repeating: 0, count: model.worldCount)
        var previousWorld = -1
        var index = 0
        while index < stream.count {
            let first = stream.records[index]
            let world = Int(first.worldIndex)
            guard (0..<model.worldCount).contains(world) else {
                throw SteelContactStreamError.invalidWorld(
                    index: world, worldCount: model.worldCount)
            }
            guard world >= previousWorld else {
                throw SteelContactStreamError.nonContiguousPair(index: index)
            }
            previousWorld = world
            let key = ExternalPairKey(
                world: first.worldIndex,
                shapeA: first.shapeA,
                shapeB: first.shapeB)
            guard !closedPairs.contains(key) else {
                throw SteelContactStreamError.nonContiguousPair(index: index)
            }
            closedPairs.insert(key)
            var end = index + 1
            while end < stream.count {
                let record = stream.records[end]
                guard record.worldIndex == first.worldIndex,
                    record.shapeA == first.shapeA,
                    record.shapeB == first.shapeB
                else { break }
                end += 1
            }
            let count = end - index
            let pairMaterial = stream.materials[index]
            for contact in (index + 1)..<end
            where stream.records[contact].friction != first.friction
                || stream.materials[contact] != pairMaterial
            {
                throw SteelContactStreamError.inconsistentMaterial(index: contact)
            }
            let pageSize = SteelWarmLayout.contactsPerPair
            var wideFeatures = Set<Int32>()
            for i in 0..<count {
                let feature = stream.records[index + i].feature
                let repeated = count > pageSize ? !wideFeatures.insert(feature).inserted
                    : (0..<i).contains { stream.records[index + $0].feature == feature }
                if repeated {
                    throw SteelContactStreamError.duplicateFeature(
                        world: world, shapeA: first.shapeA,
                        shapeB: first.shapeB, feature: feature)
                }
            }
            let bodyA = try body(for: first.shapeA, world: world)
            let bodyB = try body(for: first.shapeB, world: world)
            guard bodyA >= 0 || bodyB >= 0 else {
                throw SteelContactStreamError.staticPair(index: index)
            }
            for contactIndex in index..<end {
                let record = stream.records[contactIndex]
                let normalLength = simd_length(record.normal)
                guard normalLength.isFinite && normalLength > 1e-8 else {
                    throw SteelContactStreamError.invalidNormal(index: contactIndex)
                }
                guard
                    steelContactPayloadIsValid(
                        record, stream.materials[contactIndex])
                else {
                    throw SteelContactStreamError.invalidNumeric(index: contactIndex)
                }
            }
            guard
                (bodyA < 0 || bodyActive[bodyA]),
                (bodyB < 0 || bodyActive[bodyB]),
                steelContactCanRespond(
                    bodyA, bodyB, bodyHasResponseDof)
            else {
                index = end
                continue
            }
            let pages = (count + pageSize - 1) / pageSize
            pairsPerWorld[world] += pages
            guard pairsPerWorld[world] <= capacity.maxContactPairsPerWorld else {
                throw SteelContactStreamError.pairCapacityExceeded(
                    world: world, demanded: pairsPerWorld[world],
                    capacity: capacity.maxContactPairsPerWorld)
            }
            for page in 0..<pages {
                var block = key
                block.page = page
                let start = index + page * pageSize
                runs.append(ExternalContactRun(key: block, start: start, end: min(end, start + pageSize),
                                               world: world, bodyA: bodyA, bodyB: bodyB))
            }
            index = end
        }
        return runs
    }

    func contactPoints(from stream: RigidContactStream) throws -> [ContactPoint] {
        let runs = try validatedExternalContactRuns(stream)
        return contactPoints(from: stream, runs: runs)
    }

    /// Commit persistent identities only after validation has succeeded, then
    /// reconstruct the local witnesses against the current FK result.
    func contactPoints(
        from stream: RigidContactStream,
        runs: [ExternalContactRun]
    ) -> [ContactPoint] {
        func worldPoint(_ local: F3, body: Int) -> F3 {
            body < 0 ? local : bodyQ[body].point(local)
        }

        func accuratePoint(_ local: F3, body: Int) -> SIMD3<Double> {
            guard body >= 0 else { return SIMD3<Double>(local) }
            let pose = bodyQ[body]
            let rotation = simd_quatd(vector: SIMD4<Double>(pose.rotation.vector))
            return rotation.act(SIMD3<Double>(local)) + SIMD3<Double>(pose.position)
        }

        var result: [ContactPoint] = []
        result.reserveCapacity(stream.count)
        let activeKeys = Set(runs.map(\.key))
        var reservedIdentities = Set(
            activeKeys.compactMap {
                externalPairIdentity[$0]
            })
        var nextReusableIdentity = 0
        for run in runs {
            let count = run.end - run.start
            let pairIdentity: Int
            if let existing = externalPairIdentity[run.key] {
                pairIdentity = existing
            } else {
                while nextReusableIdentity < externalPairIdentityLimit,
                    reservedIdentities.contains(nextReusableIdentity)
                {
                    nextReusableIdentity += 1
                }
                precondition(
                    nextReusableIdentity < externalPairIdentityLimit,
                    "validated contact identities exceed capacity")
                let reusable = nextReusableIdentity
                nextReusableIdentity += 1
                reservedIdentities.insert(reusable)
                if let stale = externalPairKeyByIdentity[reusable] {
                    externalPairIdentity.removeValue(forKey: stale)
                }
                pairIdentity = reusable
                externalPairIdentity[run.key] = pairIdentity
                externalPairKeyByIdentity[pairIdentity] = run.key
                externalFeatureSlots[pairIdentity] = SteelContactFeatureSlots()
                let base = pairIdentity * SteelWarmLayout.rowsPerPair
                for row in 0..<SteelWarmLayout.rowsPerPair {
                    warmLambda[base + row] = 0
                }
            }

            var features = SIMD8<Int32>(repeating: 0)
            for i in 0..<count {
                features[i] = stream.records[run.start + i].feature
            }
            let assignment = externalFeatureSlots[pairIdentity].assign(
                features, count: count)
            for slot in 0..<SteelWarmLayout.contactsPerPair
            where assignment.reset & UInt8(1 << slot) != 0 {
                for row in 0..<SteelWarmLayout.rowsPerContact {
                    warmLambda[
                        SteelWarmLayout.point(
                            pair: pairIdentity, slot: slot, row: row)] = 0
                }
            }

            for contactIndex in run.start..<run.end {
                let record = stream.records[contactIndex]
                let normal = record.normal / simd_length(record.normal)
                let pointA =
                    worldPoint(record.pointA, body: run.bodyA)
                    + record.thicknessA * normal
                let pointB =
                    worldPoint(record.pointB, body: run.bodyB)
                    - record.thicknessB * normal
                let preciseNormal = SIMD3<Double>(normal)
                let separation =
                    accuratePoint(record.pointB, body: run.bodyB)
                    - accuratePoint(record.pointA, body: run.bodyA)
                    - (Double(record.thicknessA) + Double(record.thicknessB)) * preciseNormal
                let gap = Float(simd_dot(preciseNormal, separation))
                let featureSlot = Int(assignment.slots[contactIndex - run.start])
                result.append(
                    ContactPoint(
                        world: run.world, bodyA: run.bodyA, bodyB: run.bodyB,
                        pointA: pointA, pointB: pointB, normal: normal,
                        groupingGap: gap, friction: record.friction,
                        staticFriction: stream.materials[contactIndex]
                            .staticFriction >= 0
                            && stream.materials[contactIndex].staticFriction.isFinite
                            ? stream.materials[contactIndex].staticFriction
                            : record.friction,
                        restitution: stream.materials[contactIndex].restitution,
                        identity: pairIdentity
                            * SteelWarmLayout.contactsPerPair + featureSlot,
                        externalShapes: SIMD2(record.shapeA, record.shapeB), producerFeature: UInt32(bitPattern: record.feature),
                        motionA: model.surfaceRotation(shape: Int(record.shapeA)),
                        motionB: model.surfaceRotation(shape: Int(record.shapeB))))
            }
        }
        return result
    }

    /// Compatibility producer for the primitive shapes still implemented in
    /// Steel. It exists so hosts can migrate to the external stream boundary
    /// before their shared broad/narrow phase is available. New collision
    /// features belong in the shared producer, not here.
    public func rigidContacts(
        for state: SteelState, dt: Float
    )
        -> RigidContactStream
    {
        steelPreconditionTimeStep(dt)
        updateBodyMotion(state)
        let contacts = collide(state, dt: dt)
        var stream = RigidContactStream(
            capacity:
                capacity.maxContactPairsPerWorld * model.worldCount * 8)
        let bodiesPerWorld = model.contactBodyOfShapeIsGlobal ? 0 : model.bodyCount / max(model.worldCount, 1)
        func shape(of body: Int) -> Int32 {
            let local = body % max(bodiesPerWorld, 1)
            guard model.contactShapeOfBody.indices.contains(local) else {
                return Int32.min
            }
            return model.contactShapeOfBody[local]
        }
        for contact in contacts {
            let pair = contact.identity / 8
            guard pairBodyA.indices.contains(pair) else { continue }
            let rawB = Int(pairBodyB[pair])
            let shapeA = shape(of: Int(pairBodyA[pair]))
            let shapeB: Int32
            if rawB >= 0 {
                shapeB = shape(of: rawB)
            } else if rawB == -1 {
                shapeB = model.groundContactShape
            } else {
                let staticIndex = -2 - rawB
                shapeB =
                    model.contactShapeOfStatic.indices.contains(staticIndex)
                    ? model.contactShapeOfStatic[staticIndex] : Int32.min
            }
            guard shapeA != Int32.min, shapeB != Int32.min else { continue }
            let pointA =
                contact.bodyA >= 0
                ? bodyQ[contact.bodyA].inverse.point(contact.pointA)
                : contact.pointA
            let pointB =
                contact.bodyB >= 0
                ? bodyQ[contact.bodyB].inverse.point(contact.pointB)
                : contact.pointB
            stream.append(
                RigidContactRecord(
                    shapeA: shapeA, shapeB: shapeB,
                    worldIndex: Int32(contact.world),
                    feature: Int32(contact.identity % 8),
                    pointA: pointA, thicknessA: 0,
                    pointB: pointB, thicknessB: 0,
                    normal: contact.normal, friction: contact.friction),
                material: RigidContactMaterial(
                    restitution: contact.restitution))
        }
        return stream
    }

    private func collideWithGroundPlane(
        _ body: Int, _ pose: Transform,
        _ shape: SteelShape, margin: Float,
        world: Int, friction: Float,
        restitution: Float, identityBase: Int,
        into contacts: inout [ContactPoint]
    ) {
        switch shape {
        case .none:
            break
        case .sphere(let radius):
            let c = pose.position
            if c.z - radius < margin {
                contacts.append(
                    ContactPoint(
                        world: world, bodyA: body, bodyB: -1,
                        pointA: c - F3(0, 0, radius), pointB: F3(c.x, c.y, 0),
                        normal: F3(0, 0, -1), friction: friction,
                        restitution: restitution, identity: identityBase))
            }
        case .box(let half):
            // Only the lower surface can contact a plane. A vertex incident
            // to no downward-facing face is above a convex combination of
            // lower witnesses at the same planar projection; its normal
            // inequality is redundant, including angular point velocities.
            let down = pose.rotation.inverse.act(F3(0, 0, -1))
            // Newton's corner order (x fastest, then y, then z): the slot is
            // the corner's index in it, so rows follow Newton's contact order.
            for sz in [Float(-1), 1] {
                for sy in [Float(-1), 1] {
                    for sx in [Float(-1), 1] {
                        let k = (sz > 0 ? 4 : 0) + (sy > 0 ? 2 : 0) + (sx > 0 ? 1 : 0)
                        guard sx * down.x > 0 || sy * down.y > 0 || sz * down.z > 0 else { continue }
                        let corner = pose.point(
                            F3(
                                sx * half.x, sy * half.y,
                                sz * half.z))
                        guard corner.z < margin else { continue }
                        contacts.append(
                            ContactPoint(
                                world: world, bodyA: body, bodyB: -1,
                                pointA: corner,
                                pointB: F3(corner.x, corner.y, 0),
                                normal: F3(0, 0, -1), friction: friction,
                                restitution: restitution,
                                identity: identityBase + k))
                    }
                }
            }
        case .capsule(let radius, let halfLength):
            for (k, sz) in [Float(-1), 1].enumerated() {
                let end = pose.point(F3(0, 0, sz * halfLength))
                guard end.z - radius < margin else { continue }
                contacts.append(
                    ContactPoint(
                        world: world, bodyA: body, bodyB: -1,
                        pointA: end - F3(0, 0, radius),
                        pointB: F3(end.x, end.y, 0),
                        normal: F3(0, 0, -1), friction: friction,
                        restitution: restitution, identity: identityBase + k))
            }
        }
    }

    private func nativeBoxSlots(
        _ features: SIMD8<Int32>, count: Int,
        identityBase: Int
    ) -> SIMD8<Int32> {
        let pair = identityBase / SteelWarmLayout.contactsPerPair
        let assignment = nativeFeatureSlots[pair].assign(features, count: count)
        for slot in 0..<8 where assignment.reset & UInt8(1 << slot) != 0 {
            for row in 0..<3 {
                warmLambda[SteelWarmLayout.point(pair: pair, slot: slot, row: row)] = 0
            }
        }
        return assignment.slots
    }

    /// Shape-pair dispatch over poses (bodyB may be -1 = static geometry).
    private func collideShapePair(
        world: Int, margin: Float, identityBase: Int,
        bodyA: Int, poseA: Transform, shapeA: SteelShape,
        bodyB: Int, poseB: Transform, shapeB: SteelShape,
        friction: Float, restitution: Float,
        into contacts: inout [ContactPoint]
    ) {
        func emit(_ slot: Int, _ pA: F3, _ pB: F3, _ nAB: F3) {
            contacts.append(
                ContactPoint(
                    world: world, bodyA: bodyA, bodyB: bodyB,
                    pointA: pA, pointB: pB, normal: nAB,
                    friction: friction, restitution: restitution,
                    identity: identityBase + slot))
        }
        func sphereSphere(
            _ cA: F3, _ ra: Float, _ cB: F3, _ rb: Float,
            slot: Int
        ) {
            let d = cB - cA
            let dist = simd_length(d)
            guard dist > 1e-9, dist - ra - rb < margin else { return }
            let n = d / dist
            emit(slot, cA + n * ra, cB - n * rb, n)
        }
        func sphereBox(
            _ c: F3, _ radius: Float, _ boxPose: Transform,
            _ half: F3, slot: Int, flip: Bool
        ) {
            let local = boxPose.inverse.point(c)
            let clamped = simd_clamp(local, -half, half)
            var n: F3
            var surf: F3
            if simd_length(local - clamped) > 1e-9 {
                surf = clamped
                n = simd_normalize(local - clamped)  // box → sphere
            } else {
                // Center inside: exit through the nearest face.
                var axis = 0
                var best = Float.greatestFiniteMagnitude
                for k in 0..<3 where half[k] - abs(local[k]) < best {
                    best = half[k] - abs(local[k])
                    axis = k
                }
                n = .zero
                n[axis] = local[axis] >= 0 ? 1 : -1
                surf = local
                surf[axis] = n[axis] * half[axis]
            }
            let pBox = boxPose.point(surf)
            let nWorld = boxPose.vector(n)
            let gap = simd_dot(nWorld, c - pBox) - radius
            guard gap < margin else { return }
            let pSphere = c - nWorld * radius
            // nWorld points box → sphere.
            if flip { emit(slot, pBox, pSphere, nWorld) } else { emit(slot, pSphere, pBox, -nWorld) }
        }
        func capsuleSegment(_ pose: Transform, _ hl: Float) -> (F3, F3) {
            (pose.point(F3(0, 0, -hl)), pose.point(F3(0, 0, hl)))
        }
        func closestOnSegment(_ p: F3, _ a: F3, _ b: F3) -> F3 {
            let ab = b - a
            let t = simd_clamp(
                simd_dot(p - a, ab) / max(simd_dot(ab, ab), 1e-12),
                0, 1)
            return a + ab * t
        }

        switch (shapeA, shapeB) {
        case (.box, .box):
            guard case .box(let hA) = shapeA, case .box(let hB) = shapeB else { return }
            appendBoxBoxManifold(
                poseA: poseA, halfA: hA, poseB: poseB, halfB: hB,
                bodyA: bodyA, bodyB: bodyB, world: world,
                margin: margin, friction: friction,
                restitution: restitution,
                identityBase: identityBase, into: &contacts)
        case (.sphere(let ra), .sphere(let rb)):
            sphereSphere(poseA.position, ra, poseB.position, rb, slot: 0)
        case (.sphere(let ra), .box(let hB)):
            sphereBox(poseA.position, ra, poseB, hB, slot: 0, flip: false)
        case (.box(let hA), .sphere(let rb)):
            sphereBox(poseB.position, rb, poseA, hA, slot: 0, flip: true)
        case (.capsule(let ra, let la), .capsule(let rb, let lb)):
            let (a0, a1) = capsuleSegment(poseA, la)
            let (b0, b1) = capsuleSegment(poseB, lb)
            // Segment-segment closest points (clamped alternating projection).
            var pa = (a0 + a1) * 0.5
            var pb = (b0 + b1) * 0.5
            for _ in 0..<4 {
                pa = closestOnSegment(pb, a0, a1)
                pb = closestOnSegment(pa, b0, b1)
            }
            sphereSphere(pa, ra, pb, rb, slot: 0)
        case (.capsule(let ra, let la), .sphere(let rb)):
            let (a0, a1) = capsuleSegment(poseA, la)
            let pa = closestOnSegment(poseB.position, a0, a1)
            sphereSphere(pa, ra, poseB.position, rb, slot: 0)
        case (.sphere(let ra), .capsule(let rb, let lb)):
            let (b0, b1) = capsuleSegment(poseB, lb)
            let pb = closestOnSegment(poseA.position, b0, b1)
            sphereSphere(poseA.position, ra, pb, rb, slot: 0)
        case (.capsule(let ra, let la), .box(let hB)):
            let (a0, a1) = capsuleSegment(poseA, la)
            var pb = poseB.position
            for (slot, sample) in [a0, a1, closestOnSegment(pb, a0, a1)]
                .enumerated()
            {
                pb = sample
                sphereBox(sample, ra, poseB, hB, slot: slot, flip: false)
            }
        case (.box(let hA), .capsule(let rb, let lb)):
            let (b0, b1) = capsuleSegment(poseB, lb)
            var pa = poseA.position
            for (slot, sample) in [b0, b1, closestOnSegment(pa, b0, b1)]
                .enumerated()
            {
                pa = sample
                sphereBox(sample, rb, poseA, hA, slot: slot, flip: true)
            }
        default:
            break
        }
    }

    /// Full SAT box-box manifold: 6 face axes + 9 edge-cross axes, reference
    /// face clipping for face contacts (up to 8 points), closest-point pair
    /// for edge-edge contacts. Corner-only tests miss leaning/edge
    /// configurations entirely (card houses), letting penetration grow until
    /// Baumgarte recovery explodes — this is the standard cure.
    func appendBoxBoxManifold(
        poseA xa: Transform, halfA: F3,
        poseB xb: Transform, halfB: F3,
        bodyA a: Int, bodyB b: Int, world: Int,
        margin: Float, friction fr: Float,
        restitution re: Float, identityBase: Int,
        into contacts: inout [ContactPoint]
    ) {
        let ra = simd_float3x3(xa.rotation)
        let rb = simd_float3x3(xb.rotation)
        let axesA = [ra.columns.0, ra.columns.1, ra.columns.2]
        let axesB = [rb.columns.0, rb.columns.1, rb.columns.2]
        let d = xb.position - xa.position

        func overlap(_ axis: F3) -> Float {
            let pa =
                halfA.x * abs(simd_dot(axis, axesA[0]))
                + halfA.y * abs(simd_dot(axis, axesA[1]))
                + halfA.z * abs(simd_dot(axis, axesA[2]))
            let pb =
                halfB.x * abs(simd_dot(axis, axesB[0]))
                + halfB.y * abs(simd_dot(axis, axesB[1]))
                + halfB.z * abs(simd_dot(axis, axesB[2]))
            return pa + pb - abs(simd_dot(axis, d))
        }

        var bestFace = Float.greatestFiniteMagnitude
        var bestFaceAxis = F3.zero
        var bestFaceIsA = true
        for k in 0..<3 {
            let oA = overlap(axesA[k])
            if oA < -margin { return }
            if oA < bestFace {
                bestFace = oA
                bestFaceAxis = axesA[k]
                bestFaceIsA = true
            }
            let oB = overlap(axesB[k])
            if oB < -margin { return }
            // Hysteresis: switching the reference box flips manifold
            // identities, so B must win decisively.
            if oB < bestFace - 1e-5 {
                bestFace = oB
                bestFaceAxis = axesB[k]
                bestFaceIsA = false
            }
        }
        var bestEdge = Float.greatestFiniteMagnitude
        var bestEdgeAxis = F3.zero
        var bestEdgeIJ = (0, 0)
        for i in 0..<3 {
            for j in 0..<3 {
                var axis = simd_cross(axesA[i], axesB[j])
                let len = simd_length(axis)
                guard len > 1e-6 else { continue }
                axis /= len
                let o = overlap(axis)
                if o < -margin { return }
                if o < bestEdge {
                    bestEdge = o
                    bestEdgeAxis = axis
                    bestEdgeIJ = (i, j)
                }
            }
        }

        // Prefer faces unless an edge wins by a relative/absolute margin.
        // Overlap is negative across a speculative gap, so the relative
        // preference must use its magnitude rather than reverse on separation.
        if bestEdge < bestFace - 0.05 * abs(bestFace) - 1e-4 {
            var n = bestEdgeAxis
            if simd_dot(n, d) < 0 { n = -n }  // point a → b
            // Closest points between the two support edges.
            var pA = xa.position
            var dirA = axesA[bestEdgeIJ.0]
            for k in 0..<3 where k != bestEdgeIJ.0 {
                pA += axesA[k] * halfA[k] * (simd_dot(axesA[k], n) > 0 ? 1 : -1)
            }
            var pB = xb.position
            var dirB = axesB[bestEdgeIJ.1]
            for k in 0..<3 where k != bestEdgeIJ.1 {
                pB -= axesB[k] * halfB[k] * (simd_dot(axesB[k], n) > 0 ? 1 : -1)
            }
            dirA *= halfA[bestEdgeIJ.0]
            dirB *= halfB[bestEdgeIJ.1]
            // Segment-segment closest points (segments pA±dirA, pB±dirB).
            let r = pB - pA
            let a11 = simd_dot(dirA, dirA), a22 = simd_dot(dirB, dirB)
            let a12 = -simd_dot(dirA, dirB)
            let b1 = simd_dot(dirA, r), b2 = -simd_dot(dirB, r)
            let det = a11 * a22 - a12 * a12
            var t1: Float = 0, t2: Float = 0
            if abs(det) > 1e-9 {
                t1 = max(-1, min(1, (b1 * a22 - b2 * a12) / det))
                t2 = max(-1, min(1, (b2 * a11 - b1 * a12) / det))
            }
            let cA = pA + dirA * t1
            let cB = pB + dirB * t2
            var edgeFeature = Int32(1 << 20 | bestEdgeIJ.0 | (bestEdgeIJ.1 << 2))
            for k in 0..<3 {
                if k != bestEdgeIJ.0 && simd_dot(axesA[k], n) > 0 { edgeFeature |= 1 << (4 + k) }
                if k != bestEdgeIJ.1 && simd_dot(axesB[k], n) > 0 { edgeFeature |= 1 << (7 + k) }
            }
            var edgeFeatures = SIMD8<Int32>(repeating: 0)
            edgeFeatures[0] = edgeFeature
            let edgeSlot = nativeBoxSlots(edgeFeatures, count: 1, identityBase: identityBase)[0]
            contacts.append(
                ContactPoint(
                    world: world, bodyA: a, bodyB: b,
                    pointA: cA, pointB: cB, normal: n,
                    friction: fr, restitution: re,
                    identity: identityBase + Int(edgeSlot)))
            return
        }

        // Face contact: clip the incident face of the OTHER box against the
        // reference face's side planes.
        var n = bestFaceAxis
        if bestFaceIsA {
            if simd_dot(n, d) < 0 { n = -n }  // outward from A toward B
        } else {
            if simd_dot(n, d) > 0 { n = -n }  // outward from B toward A → flip later
        }
        let refIsA = bestFaceIsA
        let (xr, halfR, axesR) = refIsA ? (xa, halfA, axesA) : (xb, halfB, axesB)
        let (xi, halfI, axesI) = refIsA ? (xb, halfB, axesB) : (xa, halfA, axesA)
        // Reference outward normal. `n` is already oriented outward of the
        // reference box (toward the other box) in BOTH branches above.
        let refOut = n

        // Incident face: the face of I most anti-parallel to refOut.
        var incAxis = 0
        var incSign: Float = 1
        var minDot = Float.greatestFiniteMagnitude
        for k in 0..<3 {
            let dv = simd_dot(axesI[k], refOut)
            if dv < minDot {
                minDot = dv
                incAxis = k
                incSign = 1
            }
            if -dv < minDot {
                minDot = -dv
                incAxis = k
                incSign = -1
            }
        }
        let incCenter = xi.position + axesI[incAxis] * halfI[incAxis] * incSign
        let (u, v) = ((incAxis + 1) % 3, (incAxis + 2) % 3)
        var poly: [F3] = [
            incCenter + axesI[u] * halfI[u] + axesI[v] * halfI[v],
            incCenter - axesI[u] * halfI[u] + axesI[v] * halfI[v],
            incCenter - axesI[u] * halfI[u] - axesI[v] * halfI[v],
            incCenter + axesI[u] * halfI[u] - axesI[v] * halfI[v],
        ]
        // Each vertex carries its two incident boundary planes. Clipping
        // preserves the common edge and adds the new reference side plane.
        // Identify side planes by body and local axis so exchanging reference
        // and incident faces preserves the identity of an overlap vertex.
        let incidentOffset = refIsA ? 6 : 0
        let up = Int32(1) << (incidentOffset + 2 * u), vp = Int32(1) << (incidentOffset + 2 * v)
        let un = up << 1, vn = vp << 1
        var boundary = [up | vp, un | vp, un | vn, up | vn]
        // Reference face axes/planes.
        var refAxis = 0
        var maxDot = -Float.greatestFiniteMagnitude
        var refSign: Float = 1
        for k in 0..<3 {
            let dv = simd_dot(axesR[k], refOut)
            if dv > maxDot {
                maxDot = dv
                refAxis = k
                refSign = 1
            }
            if -dv > maxDot {
                maxDot = -dv
                refAxis = k
                refSign = -1
            }
        }
        let refCenter = xr.position + axesR[refAxis] * halfR[refAxis] * refSign
        let referenceOffset = refIsA ? 0 : 6
        for k in 0..<3 where k != refAxis {
            for sgn in [Float(1), -1] {
                let clipPlane = referenceOffset + 2 * k + (sgn < 0 ? 1 : 0)
                let planeN = axesR[k] * sgn
                let planeD = simd_dot(planeN, xr.position) + halfR[k]
                var out: [F3] = []
                var outBoundary: [Int32] = []
                for idx in 0..<poly.count {
                    let p0 = poly[idx]
                    let p1 = poly[(idx + 1) % poly.count]
                    let d0 = planeD - simd_dot(planeN, p0)
                    let d1 = planeD - simd_dot(planeN, p1)
                    if d0 >= 0 {
                        out.append(p0)
                        outBoundary.append(boundary[idx])
                    }
                    if d0 * d1 < 0 {
                        out.append(p0 + (p1 - p0) * (d0 / (d0 - d1)))
                        outBoundary.append((boundary[idx] & boundary[(idx + 1) % poly.count]) | (1 << clipPlane))
                    }
                }
                poly = out
                boundary = outBoundary
                if poly.isEmpty { return }
            }
        }
        // Keep points at or below the reference face (+margin); emit pairs.
        let planeN = axesR[refAxis] * refSign
        let planeD = simd_dot(planeN, refCenter)
        // The intersection of two quadrilaterals has at most eight vertices.
        // Retain every support extremum; a face quadrant is not a physical
        // reduction region when a small footprint lies entirely inside it.
        let refFace = 2 * refAxis + (refSign < 0 ? 1 : 0)
        let incFace = 2 * incAxis + (incSign < 0 ? 1 : 0)
        let face = Int32(refIsA ? 6 * refFace + incFace : 6 * incFace + refFace)
        var features = SIMD8<Int32>(repeating: 0)
        var kept: [(F3, Float)] = []
        for (i, point) in poly.enumerated() {
            let depth = simd_dot(planeN, point) - planeD
            if depth < margin {
                features[kept.count] = (face << 12) | boundary[i]
                kept.append((point, depth))
            }
        }
        let slots = nativeBoxSlots(features, count: kept.count, identityBase: identityBase)
        for i in kept.indices.sorted(by: { slots[$0] < slots[$1] }) {
            let (point, depth) = kept[i]
            let onRef = point - planeN * depth
            contacts.append(
                ContactPoint(
                    world: world, bodyA: a, bodyB: b,
                    pointA: refIsA ? onRef : point,
                    pointB: refIsA ? point : onRef,
                    normal: refIsA ? planeN : -planeN,
                    friction: fr, restitution: re,
                    identity: identityBase + Int(slots[i])))
        }
    }

    // ════════════════════════════════════════════════════════════════════
    // Row building
    // ════════════════════════════════════════════════════════════════════

    func tangentBasis(_ n: F3) -> (F3, F3) {
        let ref = abs(n.z) < 0.9 ? F3(0, 0, 1) : F3(1, 0, 0)
        let t0 = simd_normalize(simd_cross(ref, n))
        return (t0, simd_cross(n, t0))
    }

    /// Fill one block of a row by walking the body's kinematic chain
    /// (Newton `accumulate_jacobian_row_world`, restricted to the touched
    /// articulation's DOF slice). Returns the articulation index.
    @discardableResult
    func accumulateBlock(
        _ rows: inout Rows, row: Int, slot: Int,
        body: Int, sign: Float,
        point: F3, direction: F3,
        isRelative: Bool = false
    ) -> Int {
        guard body >= 0 else { return -1 }
        var joint = jointOfBody(body)
        let art = Int(model.jointArticulation[joint])
        let artBase = Int(model.articulationDofStart[art])
        let width = Int(model.articulationDofCount[art])
        let origin = articulationOrigin[art]
        let rel = isRelative ? point : (point - origin)
        let offset = slot * blockDofs
        rows.blockStart[row][slot] = Int32(artBase)
        rows.blockWidth[row][slot] = Int32(width)
        recordSlotBody(&rows, row: row, slot: slot, body: body)
        while joint >= 0 {
            let ds = Int(model.jointQdStart[joint])
            let de = Int(model.jointQdStart[joint + 1])
            for d in ds..<de {
                let s = jointS[d]
                let v = s.lin + simd_cross(s.ang, rel)
                rows.J[row * rowStride + offset + d - artBase] += sign * simd_dot(direction, v)
            }
            joint = Int(model.jointAncestor[joint])
        }
        return art
    }

    /// Stage 1 closure row robustness (Newton PRs #84, #98, #101):
    /// - When `closureEigenbasis || closureDirectSolve`: rotate point (3x3), weld (3x3),
    ///   and hinge (2x2) closure row groups into the eigenbasis of their Jacobian Gram matrix,
    ///   unit-normalize each live row, leave degenerate rows inert, and clamp finite normalized
    ///   `phi` to `[-0.5, 0.5]` while passing non-finite `phi` through unchanged.
    /// - Otherwise: apply the normalized singular-pose clamp `|phi| <= 0.5 * |J|` to finite `phi`
    ///   without changing legacy PGS row scaling.
    private func finalizeClosureRowGroup(
        world w: Int, closure c: Int, start: Int, count: Int, isHinge: Bool, isRotor: Bool
    ) {
        let phiMax: Float = 0.5
        let useEigenbasis = options.closureEigenbasis || options.closureDirectSolve
        let activeCount = isRotor ? min(count, 3) : count
        for axis in 0..<6 { closureRowScale[c * 6 + axis] = 1 }
        guard activeCount > 0 else { return }

        // Helper: 3x3 cyclic Jacobi eigenvectors as rows of E (descending eigenvalue, largest component >= 0).
        func sym3Eig(_ g: (Float, Float, Float, Float, Float, Float)) -> [[Float]] {
            var a: [[Float]] = [
                [g.0, g.3, g.4],
                [g.3, g.1, g.5],
                [g.4, g.5, g.2],
            ]
            var V: [[Float]] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            for _ in 0..<6 {
                for pr in 0..<3 {
                    let p = pr == 2 ? 1 : 0
                    let q = pr == 0 ? 1 : 2
                    let apq = a[p][q]
                    if apq == 0 || abs(apq) <= 1.0e-30 * (abs(a[p][p]) + abs(a[q][q])) { continue }
                    let th = (a[q][q] - a[p][p]) / (2 * apq)
                    let t = abs(th) > 1.0e15
                        ? 0.5 / th
                        : (th < 0 ? -1 : 1) / (abs(th) + (th * th + 1).squareRoot())
                    let c = 1 / (t * t + 1).squareRoot()
                    let s = t * c
                    for k in 0..<3 {
                        let x = a[k][p], y = a[k][q]
                        a[k][p] = c * x - s * y
                        a[k][q] = s * x + c * y
                    }
                    for k in 0..<3 {
                        let x = a[p][k], y = a[q][k]
                        a[p][k] = c * x - s * y
                        a[q][k] = s * x + c * y
                    }
                    for k in 0..<3 {
                        let x = V[k][p], y = V[k][q]
                        V[k][p] = c * x - s * y
                        V[k][q] = s * x + c * y
                    }
                }
            }
            var o = [0, 1, 2]
            if a[o[1]][o[1]] > a[o[0]][o[0]] { o.swapAt(0, 1) }
            if a[o[2]][o[2]] > a[o[1]][o[1]] { o.swapAt(1, 2) }
            if a[o[1]][o[1]] > a[o[0]][o[0]] { o.swapAt(0, 1) }
            var E: [[Float]] = Array(repeating: [0, 0, 0], count: 3)
            for r in 0..<3 {
                let x0 = V[0][o[r]], x1 = V[1][o[r]], x2 = V[2][o[r]]
                var best = x0
                if abs(x1) > abs(best) { best = x1 }
                if abs(x2) > abs(best) { best = x2 }
                let sg: Float = best < 0 ? -1 : 1
                E[r] = [sg * x0, sg * x1, sg * x2]
            }
            return E
        }

        @inline(__always) func live(_ weight: Float, _ val: Float) -> Float {
            weight != 0 ? val : 0
        }

        let r0 = rows[w]
        let w0 = Int(r0.blockWidth[start][0])
        let w1 = r0.blockStart[start][1] >= 0 ? Int(r0.blockWidth[start][1]) : 0

        if useEigenbasis {
            // Rotate 3x3 point group (and 3x3 weld group when activeCount == 6).
            let groupCount = activeCount == 6 ? 2 : 1
            for grp in 0..<groupCount {
                let b0 = start + grp * 3
                var g0: Float = 0, g1: Float = 0, g2: Float = 0
                var g3: Float = 0, g4: Float = 0, g5: Float = 0
                for (slot, width) in [(0, w0), (1, w1)] where width > 0 {
                    let off = slot * blockDofs
                    let j0 = b0 * rowStride + off
                    let j1 = (b0 + 1) * rowStride + off
                    let j2 = (b0 + 2) * rowStride + off
                    for d in 0..<width {
                        let x0 = rows[w].J[j0 + d]
                        let x1 = rows[w].J[j1 + d]
                        let x2 = rows[w].J[j2 + d]
                        g0 += x0 * x0; g1 += x1 * x1; g2 += x2 * x2
                        g3 += x0 * x1; g4 += x0 * x2; g5 += x1 * x2
                    }
                }
                var E = sym3Eig((g0, g1, g2, g3, g4, g5))
                // Second 2x2 Jacobi pass on rows 1 & 2 to separate weak live vs null rows.
                var m11: Float = 0, m22: Float = 0, m12: Float = 0
                for (slot, width) in [(0, w0), (1, w1)] where width > 0 {
                    let off = slot * blockDofs
                    let j0 = b0 * rowStride + off
                    let j1 = (b0 + 1) * rowStride + off
                    let j2 = (b0 + 2) * rowStride + off
                    for d in 0..<width {
                        let x0 = rows[w].J[j0 + d], x1 = rows[w].J[j1 + d], x2 = rows[w].J[j2 + d]
                        let y1 = E[1][0] * x0 + E[1][1] * x1 + E[1][2] * x2
                        let y2 = E[2][0] * x0 + E[2][1] * x1 + E[2][2] * x2
                        m11 += y1 * y1; m22 += y2 * y2; m12 += y1 * y2
                    }
                }
                let th2 = 0.5 * atan2(2 * m12, m11 - m22)
                let c2 = cos(th2), s2 = sin(th2)
                for q in 0..<3 {
                    let u = E[1][q], v = E[2][q]
                    E[1][q] = c2 * u + s2 * v
                    E[2][q] = -s2 * u + c2 * v
                }
                if options.closureWarmStart {
                    for r in 0..<3 {
                        closureBasis[c * 6 + grp * 3 + r] = F3(E[r][0], E[r][1], E[r][2])
                    }
                }
                for (slot, width) in [(0, w0), (1, w1)] where width > 0 {
                    let off = slot * blockDofs
                    let j0 = b0 * rowStride + off
                    let j1 = (b0 + 1) * rowStride + off
                    let j2 = (b0 + 2) * rowStride + off
                    for d in 0..<width {
                        let x0 = rows[w].J[j0 + d], x1 = rows[w].J[j1 + d], x2 = rows[w].J[j2 + d]
                        rows[w].J[j0 + d] = E[0][0] * x0 + E[0][1] * x1 + E[0][2] * x2
                        rows[w].J[j1 + d] = E[1][0] * x0 + E[1][1] * x1 + E[1][2] * x2
                        rows[w].J[j2 + d] = E[2][0] * x0 + E[2][1] * x1 + E[2][2] * x2
                    }
                }
                let p0 = rows[w].phi[b0], p1 = rows[w].phi[b0 + 1], p2 = rows[w].phi[b0 + 2]
                let t0 = rows[w].targetVelocity[b0], t1 = rows[w].targetVelocity[b0 + 1], t2 = rows[w].targetVelocity[b0 + 2]
                for i in 0..<3 {
                    let wi = E[i]
                    rows[w].phi[b0 + i] = wi[0] * live(wi[0], p0) + wi[1] * live(wi[1], p1) + wi[2] * live(wi[2], p2)
                    rows[w].targetVelocity[b0 + i] = wi[0] * live(wi[0], t0) + wi[1] * live(wi[1], t1) + wi[2] * live(wi[2], t2)
                }
            }
            // Rotate 2x2 hinge alignment group when isHinge && activeCount == 5.
            if isHinge && activeCount == 5 {
                let b3 = start + 3, b4 = start + 4
                var th: Float = 0
                for _ in 0..<2 {
                    let c1 = cos(th), s1 = sin(th)
                    var h00: Float = 0, h11: Float = 0, h01: Float = 0
                    for (slot, width) in [(0, w0), (1, w1)] where width > 0 {
                        let off = slot * blockDofs
                        let j3 = b3 * rowStride + off, j4 = b4 * rowStride + off
                        for d in 0..<width {
                            let r3 = rows[w].J[j3 + d], r4 = rows[w].J[j4 + d]
                            let x3 = c1 * r3 + s1 * r4, x4 = -s1 * r3 + c1 * r4
                            h00 += x3 * x3; h11 += x4 * x4; h01 += x3 * x4
                        }
                    }
                    th += 0.5 * atan2(2 * h01, h00 - h11)
                }
                if options.closureWarmStart {
                    closureBasis[c * 6 + 3] = F3(cos(th), sin(th), 0)
                    closureBasis[c * 6 + 4] = F3(-sin(th), cos(th), 0)
                }
                let c = cos(th), s = sin(th)
                for (slot, width) in [(0, w0), (1, w1)] where width > 0 {
                    let off = slot * blockDofs
                    let j3 = b3 * rowStride + off, j4 = b4 * rowStride + off
                    for d in 0..<width {
                        let r3 = rows[w].J[j3 + d], r4 = rows[w].J[j4 + d]
                        rows[w].J[j3 + d] = c * r3 + s * r4
                        rows[w].J[j4 + d] = -s * r3 + c * r4
                    }
                }
                let p3 = rows[w].phi[b3], p4 = rows[w].phi[b4]
                let t3 = rows[w].targetVelocity[b3], t4 = rows[w].targetVelocity[b4]
                rows[w].phi[b3] = c * live(c, p3) + s * live(s, p4)
                rows[w].phi[b4] = -s * live(s, p3) + c * live(c, p4)
                rows[w].targetVelocity[b3] = c * live(c, t3) + s * live(s, t4)
                rows[w].targetVelocity[b4] = -s * live(s, t3) + c * live(c, t4)
            }
            // Unit-normalize each active closure row and clamp finite normalized phi to [-0.5, 0.5].
            // Two-part floor (|J|^2 > 1e-8 and |J|^2 > (1e-4)^2 * groupMax; slightly tighter than
            // Newton's 1e-5 CONNECT_ROW_REL_TOL to reliably zero float32 roundoff in redundant/planar
            // directions under tilted rotations without discarding valid short lever arms).
            let absNormSqFloor: Float = 1.0e-8
            let relNormSqTol: Float = 1.0e-8
            var rowNormSq = [Float](repeating: 0, count: activeCount)
            for r in 0..<activeCount {
                let i = start + r
                var normSq: Float = 0
                for (slot, width) in [(0, w0), (1, w1)] where width > 0 {
                    let base = i * rowStride + slot * blockDofs
                    for d in 0..<width {
                        let v = rows[w].J[base + d]
                        normSq += v * v
                    }
                }
                rowNormSq[r] = normSq
            }
            for r in 0..<activeCount {
                let i = start + r
                let normSq = rowNormSq[r]
                var gmax = normSq
                if r < 3 {
                    for k in 0..<min(3, activeCount) { gmax = max(gmax, rowNormSq[k]) }
                } else if activeCount == 6 {
                    for k in 3..<6 { gmax = max(gmax, rowNormSq[k]) }
                } else if activeCount == 5 {
                    for k in 3..<5 { gmax = max(gmax, rowNormSq[k]) }
                }
                if normSq.isFinite && normSq > absNormSqFloor && normSq > relNormSqTol * gmax {
                    let inv = 1 / normSq.squareRoot()
                    for (slot, width) in [(0, w0), (1, w1)] where width > 0 {
                        let base = i * rowStride + slot * blockDofs
                        for d in 0..<width { rows[w].J[base + d] *= inv }
                    }
                    let scaledPhi = rows[w].phi[i] * inv
                    rows[w].phi[i] = scaledPhi.isFinite ? min(max(scaledPhi, -phiMax), phiMax) : scaledPhi
                    rows[w].targetVelocity[i] *= inv
                    closureRowScale[c * 6 + r] = inv
                } else {
                    for (slot, width) in [(0, w0), (1, w1)] where width > 0 {
                        let base = i * rowStride + slot * blockDofs
                        for d in 0..<width { rows[w].J[base + d] = 0 }
                    }
                    rows[w].phi[i] = 0
                    rows[w].targetVelocity[i] = 0
                    closureRowScale[c * 6 + r] = 0
                }
            }
        } else {
            // Legacy PGS scaling: still bound finite normalized phi (|phi| <= 0.5 * |J|).
            for i in start..<(start + activeCount) {
                var normSq: Float = 0
                for (slot, width) in [(0, w0), (1, w1)] where width > 0 {
                    let base = i * rowStride + slot * blockDofs
                    for d in 0..<width {
                        let v = rows[w].J[base + d]
                        normSq += v * v
                    }
                }
                let p = rows[w].phi[i]
                if normSq.isFinite && normSq > 1.0e-16 && p.isFinite {
                    let cap = phiMax * normSq.squareRoot()
                    rows[w].phi[i] = min(max(p, -cap), cap)
                }
            }
        }
    }

    /// Angular-only row block: projects joint angular motion onto `direction`.
    @discardableResult
    func accumulateAngularBlock(
        _ rows: inout Rows, row: Int, slot: Int,
        body: Int, sign: Float,
        direction: F3
    ) -> Int {
        guard body >= 0 else { return -1 }
        var joint = jointOfBody(body)
        let art = Int(model.jointArticulation[joint])
        let artBase = Int(model.articulationDofStart[art])
        let width = Int(model.articulationDofCount[art])
        let offset = slot * blockDofs
        rows.blockStart[row][slot] = Int32(artBase)
        rows.blockWidth[row][slot] = Int32(width)
        recordSlotBody(&rows, row: row, slot: slot, body: body)
        while joint >= 0 {
            let ds = Int(model.jointQdStart[joint])
            let de = Int(model.jointQdStart[joint + 1])
            for d in ds..<de {
                rows.J[row * rowStride + offset + d - artBase] += sign * simd_dot(direction, jointS[d].ang)
            }
            joint = Int(model.jointAncestor[joint])
        }
        return art
    }

    /// Remember which body a response block belongs to. Two bodies merged
    /// into one block (a same-articulation pair) are marked -3.
    func recordSlotBody(_ rows: inout Rows, row: Int, slot: Int, body: Int) {
        let current = rows.slotBody[row][slot]
        rows.slotBody[row][slot] = current == -1 || current == Int32(body) ? Int32(body) : -3
    }

    func jointOfBody(_ body: Int) -> Int {
        // Bodies are appended articulation-by-articulation in joint order, so
        // body index == joint index globally (every body is exactly one
        // joint's child, appended in lockstep).
        body
    }

    private func depenetrationSpeed(bodyA: Int, bodyB: Int) -> Float {
        func speed(_ body: Int) -> Float {
            if body < 0 { return .infinity }
            let authored = model.bodyMotionParameters[body].z
            return authored > 0 ? authored : options.maxDepenetrationVelocity
        }
        return min(speed(bodyA), speed(bodyB))
    }

    func buildRows(_ state: SteelState, contacts detected: [ContactPoint], dt: Float) {
        let contacts = options.contactGapGate.isFinite ? detected.filter {
            dot($0.pointB - $0.pointA, $0.normal) <= options.contactGapGate
        } : detected
        if !options.contactWarmStart {
            let end = options.closureWarmStart
                ? contactPairWarmCapacity * SteelWarmLayout.rowsPerPair : warmLambda.count
            for i in 0..<end { warmLambda[i] = 0 }
        } else if warmContactNormals.isEmpty {
            warmContactNormals = Array(repeating: .zero, count: contactPairWarmCapacity * SteelWarmLayout.contactsPerPair)
        }
        for w in 0..<model.worldCount {
            rows[w].clear()
            if !familyRequested.isEmpty {
                familyRequested[w] = .zero
                familyRetained[w] = .zero
            }
            rowCapacityUsage[w] = SteelRowCapacityUsage(
                capacity: capacity.maxRowsPerWorld, demanded: 0, emitted: 0)
        }

        for w in 0..<model.worldCount {
            for i in rowIdentity[w].indices { rowIdentity[w][i] = -1 }
        }
        for mimic in model.mimicConstraints {
            let follower = mimic.followerDof
            let leader = mimic.leaderDof
            let a = articulationOfDof[follower], b = articulationOfDof[leader]
            guard articulationActive[a] && articulationActive[b] else { continue }
            let world = Int(model.articulationWorld[a])
            let aStart = Int(model.articulationDofStart[a]), bStart = Int(model.articulationDofStart[b])
            let bSlot = a == b ? 0 : 1
            appendRow(world: world) { r, i in
                r.type[i] = .mimic
                guard mimic.enabled else { return }
                r.blockStart[i][0] = Int32(aStart)
                r.blockWidth[i][0] = model.articulationDofCount[a]
                r.blockStart[i][bSlot] = Int32(bStart)
                r.blockWidth[i][bSlot] = model.articulationDofCount[b]
                let base = i * rowStride
                r.J[base + follower - aStart] = 1
                r.J[base + bSlot * blockDofs + leader - bStart] = -mimic.scale
                r.phi[i] = state.q[mimic.followerCoordinate] - mimic.offset - mimic.scale * state.q[mimic.leaderCoordinate]
            }
        }
        // 1. Joint position limits (slot prefix).
        for j in 0..<model.jointCount {
            let type = SteelJointType(rawValue: model.jointType[j])!
            guard type.hasScalarCoordinates else { continue }
            let ds = Int(model.jointQdStart[j]), cs = Int(model.jointQStart[j])
            let art = Int(model.jointArticulation[j])
            guard articulationActive[art] else { continue }
            let w = Int(model.articulationWorld[art])
            let artBase = Int(model.articulationDofStart[art])
            let artWidth = model.articulationDofCount[art]
            let de = Int(model.jointQdStart[j + 1])
            for d in ds..<de {
                let qv = state.q[cs + d - ds]
                let lower = model.limitLower[d]
                let upper = model.limitUpper[d]
                let speed = vHat[d]
                let reach = options.jointLimitActivationGap
                    + (options.jointLimitActivationSpeedScale > 0
                        ? options.jointLimitActivationSpeedScale * dt * abs(speed) : 0)
                func limitRow(sign: Float, phi: Float) {
                    if reach.isFinite && phi > reach { return }
                    appendRow(world: w) { r, i in
                        r.blockStart[i] = SIMD2(Int32(artBase), -1)
                        r.blockWidth[i] = SIMD2(artWidth, 0)
                        r.J[i * rowStride + d - artBase] = sign
                        r.type[i] = .jointLimit
                        r.phi[i] = phi
                    }
                }
                if lower.isFinite { limitRow(sign: 1, phi: qv - lower) }
                if upper.isFinite { limitRow(sign: -1, phi: upper - qv) }
            }
        }
        // Finite-effort implicit PD drives share the generalized prefix.
        // lambda = dt * torque, K = ke*dt² + kd*dt:
        //     v + lambda/K = (ke*(target-q) + kd*targetVel)/(ke*dt+kd).
        // Projection bounds the ACTUAL drive impulse, including load response.
        for j in 0..<model.jointCount {
            let type = SteelJointType(rawValue: model.jointType[j])!
            guard type.hasScalarCoordinates else { continue }
            let art = Int(model.jointArticulation[j])
            guard articulationActive[art] else { continue }
            let ds = Int(model.jointQdStart[j]), cs = Int(model.jointQStart[j])
            for d in ds..<Int(model.jointQdStart[j + 1]) {
                let cap = model.effortLimit[d]
                let ke = model.targetKe[d], kd = model.targetKd[d]
                let gain = ke * dt + kd
                guard !model.clampsExplicitDriveEffort[d], cap.isFinite, cap > 0, gain > 0 else { continue }
                let error = state.targetPos[d] - state.q[cs + d - ds]
                let art = Int(model.jointArticulation[j])
                let world = Int(model.articulationWorld[art])
                let base = Int(model.articulationDofStart[art])
                appendRow(world: world) { r, i in
                    r.blockStart[i] = SIMD2(Int32(base), -1)
                    r.blockWidth[i] = SIMD2(model.articulationDofCount[art], 0)
                    r.J[i * rowStride + d - base] = 1
                    r.type[i] = .drive
                    // Only contact rows use the depenetration column. Drive rows keep
                    // the speed bound there for the stateless post-sweep projection.
                    r.depenetration[i] = model.velocityLimit[d]
                    r.mu[i] = 1 / (dt * gain)
                    r.restitution[i] = dt * cap
                    r.targetVelocity[i] = (ke * error + kd * state.targetVel[d]) / gain
                    // The compiled joint/drive prefix is stable across contact
                    // changes. Reuse its saved position impulse within today's cap.
                    r.lambda[i] = max(
                        -dt * cap,
                        min(
                            dt * cap,
                            positionLambdaSnapshot[world][i]))
                }
            }
        }
        // Dry joint friction (Newton enable_joint_friction): after the limit
        // and drive rows, as Newton builds them after its joint limits. One
        // row per DOF of a prismatic, revolute or ball joint, cold-started.
        for j in 0..<model.jointCount {
            let type = SteelJointType(rawValue: model.jointType[j])!
            guard type.hasScalarCoordinates || type == .ball else { continue }
            let art = Int(model.jointArticulation[j])
            guard articulationActive[art] else { continue }
            let world = Int(model.articulationWorld[art])
            let base = Int(model.articulationDofStart[art])
            for d in Int(model.jointQdStart[j])..<Int(model.jointQdStart[j + 1]) {
                var friction = model.jointFriction[d]
                guard friction >= 0, friction.isFinite else { continue }
                let coefficient = model.jointFrictionLoadCoefficient[d]
                if coefficient > 0, coefficient.isFinite, !jointFrictionLoad.isEmpty {
                    friction = min(friction + coefficient * jointFrictionLoad[j], .greatestFiniteMagnitude)
                }
                guard friction > 0 else { continue }
                appendRow(world: world) { r, i in
                    r.blockStart[i] = SIMD2(Int32(base), -1)
                    r.blockWidth[i] = SIMD2(model.articulationDofCount[art], 0)
                    r.J[i * rowStride + d - base] = 1
                    r.type[i] = .jointFriction
                    r.restitution[i] = min(friction * dt, .greatestFiniteMagnitude)
                }
            }
        }
        for w in 0..<model.worldCount { rows[w].limitEnd = rows[w].count }

        // 1b. Loop-closure bilateral rows: 3 point-coincidence axes, plus 3
        // rotation-lock axes for weld closures. phi drives the anchor gap
        // (or small-angle rotation error) to zero via Baumgarte.
        let closurePairBase =
            contactPairWarmCapacity
            * SteelWarmLayout.rowsPerPair
        if options.closureWarmStart && closureBasis.count != model.closureBodyA.count * 6 {
            closureBasis = Array(repeating: .zero, count: model.closureBodyA.count * 6)
        }
        for w in 0..<model.worldCount {
            let cs = Int(model.closureWorldStart[w])
            let ce = Int(model.closureWorldStart[w + 1])
            for c in cs..<ce {
                guard !closureBroken[c], model.closureIsInitiallyEnabled(c) else { continue }
                let bodyA = Int(model.closureBodyA[c])
                let bodyB = Int(model.closureBodyB[c])
                guard (bodyA < 0 || bodyActive[bodyA]) && (bodyB < 0 || bodyActive[bodyB]) else { continue }
                if options.closureWarmStart {
                    for a in 0..<6 {
                        var direction = F3.zero
                        direction[a % 3] = 1
                        closureBasis[c * 6 + a] = direction
                    }
                }
                let isCable = !model.closureIsCable.isEmpty && model.closureIsCable[c] != 0
                if isCable {
                    guard reserveRows(world: w, count: 6) else { continue }
                    let closureEnd = rows[w].count + 6
                    let pA = bodyA >= 0 ? bodyQ[bodyA].point(model.closureRA[c]) : model.closureRA[c]
                    let pB = bodyQ[bodyB].point(model.closureRB[c])
                    let qA = bodyA >= 0 ? bodyQ[bodyA].rotation : Quat(real: 1, imag: .zero)
                    let Rp = (qA * model.closureCableParentRot[c]).normalized
                    let Rc = (bodyQ[bodyB].rotation * model.closureCableChildRot[c]).normalized
                    let qRel = (Rp.conjugate * Rc).normalized
                    let eLin = Rp.inverse.act(pB - pA)
                    let (eAng, Jw) = SteelRodMaterial.strain(qRel, rest: model.closureCableRestQ[c])
                    let sameArt =
                        bodyA >= 0
                        && model.jointArticulation[jointOfBody(bodyA)]
                            == model.jointArticulation[jointOfBody(bodyB)]
                    let hasDahl = !dahlClosureInitialized.isEmpty
                        && model.closureCableDahlTau[c] > 0 && model.closureCableDahlEpsMax[c] > 0
                    if hasDahl && !dahlClosureInitialized[c] {
                        dahlClosureStrain[c] = eAng
                        dahlClosureStress[c] = .zero
                        dahlClosureInitialized[c] = true
                    }
                    let dahlDelta = hasDahl ? SteelRodMaterial.angleDelta(eAng, dahlClosureStrain[c]) : .zero
                    let omegaA = bodyA >= 0 ? bodyV[bodyA].ang : .zero
                    let omegaB = bodyV[bodyB].ang
                    let relOmega = omegaB - omegaA
                    let base6 = c * 6
                    for axis in 0..<3 {
                        let ke = model.closureCableKe[base6 + axis]
                        let kd = model.closureCableKd[base6 + axis]
                        let d = kd + dt * ke
                        if options.closureWarmStart { closureRowScale[base6 + axis] = d > 0 ? 1 : 0 }
                        var eVec = F3.zero
                        eVec[axis] = 1
                        let dir = Rp.act(eVec)
                        appendRow(world: w, reserved: true) { r, i in
                            if d > 0 {
                                if bodyA >= 0 {
                                    self.accumulateBlock(
                                        &r, row: i, slot: 0, body: bodyA, sign: -1, point: pB, direction: dir)
                                }
                                let slot = (bodyA >= 0 && !sameArt) ? 1 : 0
                                self.accumulateBlock(
                                    &r, row: i, slot: slot, body: bodyB, sign: 1, point: pB, direction: dir)
                                r.mu[i] = 1 / (dt * d)
                                r.targetVelocity[i] = -(ke * eLin[axis]) / d
                            } else {
                                r.mu[i] = 1
                                r.targetVelocity[i] = 0
                            }
                            r.type[i] = .rotor
                            r.parent[i] = closureEnd
                            r.phi[i] = 0
                            let id = closurePairBase + c * 6 + axis
                            self.rowIdentity[w][i] = id
                            r.lambda[i] = self.options.closureWarmStart ? 0 : self.warmLambda[id]
                        }
                    }
                    for axis in 0..<3 {
                        let ke = model.closureCableKe[base6 + 3 + axis]
                        let kd = model.closureCableKd[base6 + 3 + axis]
                        let jwRow = F3(Jw[0][axis], Jw[1][axis], Jw[2][axis])
                        let dir = Rp.act(jwRow)
                        let rate = simd_dot(dir, relOmega)
                        let (sigma, kDahl) = hasDahl
                            ? SteelRodMaterial.dahlTerms(
                                previousStress: dahlClosureStress[c][axis],
                                delta: dahlDelta[axis],
                                limit: model.closureCableDahlEpsMax[c],
                                decay: model.closureCableDahlTau[c],
                                k: ke, rate: rate)
                            : (Float(0), Float(0))
                        let d = kd + dt * (ke + kDahl)
                        if options.closureWarmStart { closureRowScale[base6 + 3 + axis] = d > 0 ? 1 : 0 }
                        appendRow(world: w, reserved: true) { r, i in
                            if d > 0 {
                                if bodyA >= 0 {
                                    self.accumulateAngularBlock(
                                        &r, row: i, slot: 0, body: bodyA, sign: -1, direction: dir)
                                }
                                let slot = (bodyA >= 0 && !sameArt) ? 1 : 0
                                self.accumulateAngularBlock(
                                    &r, row: i, slot: slot, body: bodyB, sign: 1, direction: dir)
                                r.mu[i] = 1 / (dt * d)
                                r.targetVelocity[i] = -(ke * eAng[axis] + sigma) / d
                            } else {
                                r.mu[i] = 1
                                r.targetVelocity[i] = 0
                            }
                            r.type[i] = .rotor
                            r.parent[i] = closureEnd
                            r.phi[i] = 0
                            let id = closurePairBase + c * 6 + 3 + axis
                            self.rowIdentity[w][i] = id
                            r.lambda[i] = self.options.closureWarmStart ? 0 : self.warmLambda[id]
                        }
                    }
                    continue
                }
                let locksRotation = model.closureLockRotation[c] != 0
                let localHingeAxis = model.closureHingeAxisA[c]
                let isHinge = localHingeAxis != .zero
                let armature = model.closureArmature[c]
                let impedance = armature + dt * model.closureDamping[c]
                let closureRows = isHinge ? 5 : (locksRotation || impedance > 0 ? 6 : 3)
                guard reserveRows(world: w, count: closureRows) else {
                    continue
                }
                let closureStart = rows[w].count
                let closureEnd = closureStart + closureRows
                // Same-articulation closures (cycles inside one tree) must
                // merge into one block, or GS double-applies the impulse.
                let artB = Int(model.jointArticulation[jointOfBody(bodyB)])
                let sameArt =
                    bodyA >= 0
                    && Int(model.jointArticulation[jointOfBody(bodyA)]) == artB
                // Root-relative anchor gap (Newton PR #41): subtract the articulation's
                // reference origin before adding local lever arms so float32 rounding of a
                // large world translation does not pollute the closure gap.
                let originB = articulationOrigin[artB]
                let pA: F3
                let pB: F3
                let gap: F3
                let useRel: Bool
                if bodyA < 0 {
                    let relA = model.closureRA[c] - originB
                    let relB = (bodyQ[bodyB].position - originB) + bodyQ[bodyB].rotation.act(model.closureRB[c])
                    pA = relA
                    pB = relB
                    gap = relA - relB
                    useRel = true
                } else if sameArt {
                    let relA = (bodyQ[bodyA].position - originB) + bodyQ[bodyA].rotation.act(model.closureRA[c])
                    let relB = (bodyQ[bodyB].position - originB) + bodyQ[bodyB].rotation.act(model.closureRB[c])
                    pA = relA
                    pB = relB
                    gap = relA - relB
                    useRel = true
                } else {
                    pA = bodyQ[bodyA].point(model.closureRA[c])
                    pB = bodyQ[bodyB].point(model.closureRB[c])
                    gap = pA - pB
                    useRel = false
                }
                for axis in 0..<3 {
                    var dir = F3.zero
                    dir[axis] = 1
                    appendRow(world: w, reserved: true) { r, i in
                        if bodyA >= 0 {
                            self.accumulateBlock(
                                &r, row: i, slot: 0,
                                body: bodyA, sign: 1,
                                point: pA, direction: dir,
                                isRelative: useRel)
                        }
                        let slot = (bodyA >= 0 && !sameArt) ? 1 : 0
                        self.accumulateBlock(
                            &r, row: i, slot: slot,
                            body: bodyB, sign: -1,
                            point: pB, direction: dir,
                            isRelative: useRel)
                        r.type[i] = .bilateral
                        r.parent[i] = closureEnd
                        r.phi[i] = gap[axis]
                        let id = closurePairBase + c * 6 + axis
                        self.rowIdentity[w][i] = id
                        r.lambda[i] = self.options.closureWarmStart ? 0 : self.warmLambda[id]
                    }
                }
                if closureRows > 3 {
                    // World-frame shortest-arc error from the authored
                    // relative orientation. Using world axes matches the
                    // angular Jacobian rows below and also supports welds
                    // from a dynamic body directly to the world.
                    let qA =
                        bodyA >= 0
                        ? bodyQ[bodyA].rotation
                        : Quat(real: 1, imag: .zero)
                    let desiredB = (qA * model.closureRestRotation[c]).normalized
                    let qError =
                        (bodyQ[bodyB].rotation
                        * desiredB.conjugate).normalized
                    let err =
                        2
                        * (qError.real < 0
                            ? -qError.imag : qError.imag)
                    // Eliminating these three unconstrained impulses adds
                    // a*JᵀJ to the inertia, where Jv = ωB−ωA. Its physical
                    // bias is a*(Jdot*v − ωA×ωB). A parallel damper adds
                    // dt*c to the impedance without adding physical inertia:
                    // (a+dt*c)*Jv + lambda = a*target.
                    let omegaA = bodyA >= 0 ? bodyV[bodyA].ang : .zero
                    let omegaB = bodyV[bodyB].ang
                    let biasA = bodyA >= 0 ? self.bodyA[bodyA].ang : .zero
                    let target = omegaB - omegaA + dt * (simd_cross(omegaA, omegaB) - self.bodyA[bodyB].ang + biasA)
                    var angularDirections = [F3(1, 0, 0), F3(0, 1, 0), F3(0, 0, 1)]
                    var angularError = err
                    if isHinge {
                        let helper = abs(localHingeAxis.z) > 0.9 ? F3(1, 0, 0) : F3(0, 0, 1)
                        let t1 = simd_normalize(simd_cross(localHingeAxis, helper))
                        angularDirections[0] = qA.act(t1)
                        angularDirections[1] = qA.act(simd_cross(localHingeAxis, t1))
                        let axisA = qA.act(localHingeAxis)
                        let axisB = bodyQ[bodyB].rotation.act(model.closureHingeAxisB[c])
                        let misalignment = simd_cross(axisA, axisB) * (simd_dot(axisA, axisB) < 0 ? -1 : 1)
                        angularError = F3(
                            simd_dot(angularDirections[0], misalignment),
                            simd_dot(angularDirections[1], misalignment), 0)
                    }
                    for axis in 0..<(closureRows - 3) {
                        let dir = angularDirections[axis]
                        appendRow(world: w, reserved: true) { r, i in
                            if bodyA >= 0 {
                                self.accumulateAngularBlock(
                                    &r, row: i, slot: 0,
                                    body: bodyA, sign: -1, direction: dir)
                            }
                            self.accumulateAngularBlock(
                                &r, row: i,
                                slot: bodyA < 0 || sameArt
                                    ? 0 : 1,
                                body: bodyB, sign: 1,
                                direction: dir)
                            r.type[i] = impedance > 0 ? .rotor : .bilateral
                            r.parent[i] = closureEnd
                            if impedance > 0 {
                                r.mu[i] = 1 / impedance
                                r.targetVelocity[i] = (armature / impedance) * target[axis]
                            } else {
                                r.phi[i] = angularError[axis]
                            }
                            let id = closurePairBase + c * 6 + 3 + axis
                            self.rowIdentity[w][i] = id
                            r.lambda[i] = self.options.closureWarmStart ? 0 : self.warmLambda[id]
                        }
                    }
                }
                finalizeClosureRowGroup(
                    world: w, closure: c, start: closureStart, count: closureRows,
                    isHinge: isHinge, isRotor: impedance > 0)
            }
        }

        for w in 0..<model.worldCount { rows[w].closureEnd = rows[w].count }

        // 2. Contacts. Per shape pair: a coplanar patch of >= 2 points
        // becomes ONE patch-wrench block (total normal F, whole-patch
        // friction pair, polygon-coupled tipping moments, torsion). Everything else gets
        // classic per-contact triples. Contacts arrive pair-major, so pair
        // groups are contiguous runs of identity/8.
        // One contact row along `direction`: the Jacobian at `pointA` on A
        // and `pointB` on B, the surface motion as target velocity.
        func contactRow(
            _ contact: ContactPoint, direction: F3, pointA: F3, pointB: F3,
            _ configure: (Rows, Int) -> Void
        ) {
            let sameArt =
                contact.bodyA >= 0 && contact.bodyB >= 0
                && model.jointArticulation[jointOfBody(contact.bodyA)]
                    == model.jointArticulation[jointOfBody(contact.bodyB)]
            appendRow(world: contact.world, reserved: true) { r, i in
                self.accumulateBlock(
                    &r, row: i, slot: 0,
                    body: contact.bodyA, sign: 1,
                    point: pointA, direction: direction)
                // Same-articulation pairs merge into block 0 so the
                // slice solve sees the combined test impulse once.
                let sideSlot = (sameArt || contact.bodyA < 0) ? 0 : 1
                self.accumulateBlock(
                    &r, row: i, slot: sideSlot,
                    body: contact.bodyB, sign: -1,
                    point: pointB, direction: direction)
                r.targetVelocity[i] = simd_dot(
                    direction,
                    contact.motionB.velocity(at: pointB) - contact.motionA.velocity(at: pointA))
                configure(r, i)
            }
        }
        // Warm start by contact identity: seed a contact's rows from last
        // frame's converged values.
        func seedContactRows(_ contact: ContactPoint, slot: Int, rowsInContact: [Int]) {
            guard contact.identity >= 0 else { return }
            let w = contact.world
            let warm = options.contactWarmStart
            let scale = warm ? options.contactWarmStartDecay * dt / (previousWarmDt ?? dt) : 1
            for (offset, row) in rowsInContact.enumerated() where slot + offset < rows[w].count {
                let id = SteelWarmLayout.point(
                    pair: contact.identity / SteelWarmLayout.contactsPerPair,
                    slot: contact.identity % SteelWarmLayout.contactsPerPair,
                    row: row)
                rowIdentity[w][slot + offset] = id
                rows[w].lambda[slot + offset] = scale * warmLambda[id]
            }
            if warm {
                let n = -contact.normal, old = warmContactNormals[contact.identity]
                warmContactNormals[contact.identity] = n
                let r = rows[w]
                if dot(n, old) <= 0 { r.lambda[slot] = 0 }
                r.lambda[slot] = max(0, r.lambda[slot])
                if rowsInContact.count == 3 {
                    if dot(n, old) <= 0 { r.lambda[slot + 1] = 0; r.lambda[slot + 2] = 0; return }
                    let (oldU, oldV) = tangentBasis(old), (u, v) = tangentBasis(n)
                    let world = oldU * r.lambda[slot + 1] + oldV * r.lambda[slot + 2]
                    var value = SIMD2(dot(u, world), dot(v, world))
                    let radius = max(0, r.mu[slot + 1] * r.lambda[slot]), length = simd_length(value)
                    if length > radius { value *= radius / length }
                    r.lambda[slot + 1] = value.x
                    r.lambda[slot + 2] = value.y
                }
            }
        }
        func contactFamily(_ contact: ContactPoint) -> Int {
            guard capacity.constraintFamilies != nil else { return 0 }
            let a = contact.bodyA, b = contact.bodyB
            let same = a >= 0 && b >= 0 && model.jointArticulation[jointOfBody(a)] == model.jointArticulation[jointOfBody(b)]
            if articulatedContactResponse == .propagation && !same { return 2 }
            return isFreeRigidOrStatic(a) && isFreeRigidOrStatic(b) ? 1 : 0
        }

        // Fixed-normal contact friction (.patch / .point).
        // Every contact keeps its normal row. With persistent friction patches
        // (.patch) a region's rows are contiguous and only its anchors carry
        // friction rows, with bias `patchAnchorBeta * displacement / dt`.
        // Point friction (.point) puts friction rows at every contact's witness points.
        func newtonContactRows(
            _ contacts: [ContactPoint], pair: SteelFrictionPair? = nil, previous: SteelFrictionPatchHistory? = nil
        ) {
            guard !contacts.isEmpty else { return }
            let patches = pair.map { buildFrictionPatches(contacts, pair: $0, previous: previous) }
            let regions =
                patches?.regions
                ?? contacts.indices.map {
                    SteelFrictionRegion(
                        members: [$0],
                        anchors: [(contact: $0, location: .zero)])
                }
            for region in regions {
                let w = contacts[region.members[0]].world
                let activeAnchors = region.carryOnly ? [] : region.anchors
                let firstAnchor = activeAnchors.map(\.contact).min()
                let angularRows =
                    firstAnchor.map { c -> Int in
                        let angular = freeRigidAngularFriction(contacts[c], pairId: contacts[c].identity / SteelWarmLayout.contactsPerPair)
                        return (angular.y > 0 ? 2 : 0) + (angular.x > 0 ? 1 : 0)
                    } ?? 0
                if capacity.constraintFamilies == nil &&
                    !reserveRows(world: w, count: region.members.count + 2 * activeAnchors.count + angularRows) { continue }
                let regionStart = rows[w].count
                for c in region.members {
                    let contact = contacts[c]
                    if capacity.constraintFamilies != nil {
                        let width = 1 + (activeAnchors.contains(where: { $0.contact == c }) ? 2 : 0) + (c == firstAnchor ? angularRows : 0)
                        guard reserveRows(world: w, count: width, contactFamily: contactFamily(contact)) else { continue }
                    }
                    let n = -contact.normal
                    let phi = simd_dot(n, contact.pointA - contact.pointB)
                    let slot = rows[w].count
                    contactRow(contact, direction: n, pointA: contact.pointA, pointB: contact.pointB) { r, i in
                        r.type[i] = .contact
                        r.phi[i] = phi
                        r.restitution[i] = contact.restitution
                        r.depenetration[i] = depenetrationSpeed(bodyA: contact.bodyA, bodyB: contact.bodyB)
                        r.mu[i] = contact.friction
                    }
                    guard activeAnchors.contains(where: { $0.contact == c }) else {
                        seedContactRows(contact, slot: slot, rowsInContact: [0])
                        continue
                    }
                    let anchor = patches?.anchors[c]
                    let (t0, t1) = tangentBasis(n)
                    for direction in [t0, t1] {
                        contactRow(
                            contact, direction: direction,
                            pointA: anchor?.location ?? contact.pointA,
                            pointB: anchor?.location ?? contact.pointB
                        ) { r, i in
                            r.type[i] = .friction
                            r.parent[i] = slot
                            let mu = contact.friction * (anchor?.share ?? 1)
                            r.mu[i] = mu
                            r.restitution[i] = mu
                            r.phi[i] =
                                SteelFrictionModel.patchAnchorBeta * simd_dot(anchor?.displacement ?? .zero, direction) / dt
                        }
                    }
                    if let pair, anchor != nil { frictionPatchHistory[pair]?.records[c].row = slot + 1 }
                    seedContactRows(contact, slot: slot, rowsInContact: [0, 1, 2])
                    // Free-rigid rolling pair and spin row on the region's first
                    // anchor in contact order (Newton _first_patch_anchor),
                    // with the region's whole coefficients.
                    if c == firstAnchor {
                        let angular = freeRigidAngularFriction(contact, pairId: contact.identity / SteelWarmLayout.contactsPerPair)
                        func angularRow(_ axis: F3, _ type: RowType, _ mu: Float) {
                            appendRow(world: w, reserved: true) { r, i in
                                self.accumulateAngularBlock(
                                    &r, row: i, slot: 0, body: contact.bodyA,
                                    sign: 1, direction: axis)
                                let sameArt =
                                    contact.bodyA >= 0 && contact.bodyB >= 0
                                    && self.model.jointArticulation[self.jointOfBody(contact.bodyA)]
                                        == self.model.jointArticulation[self.jointOfBody(contact.bodyB)]
                                self.accumulateAngularBlock(
                                    &r, row: i, slot: (sameArt || contact.bodyA < 0) ? 0 : 1,
                                    body: contact.bodyB, sign: -1, direction: axis)
                                r.type[i] = type
                                r.parent[i] = slot
                                r.mu[i] = mu
                                r.restitution[i] = mu
                            }
                        }
                        if angular.y > 0 {
                            angularRow(t0, .rolling, angular.y)
                            angularRow(t1, .rolling, angular.y)
                        }
                        if angular.x > 0 { angularRow(n, .spin, angular.x) }
                    }
                }
                if let pair {
                    // Compound regions can span more normal rows than a bit mask can represent.
                    let range = SIMD2(Int32(regionStart), Int32(rows[w].count))
                    if region.carryOnly {
                        for (c, _) in region.anchors {
                            frictionPatchHistory[pair]?.records[c].supportRows = range
                        }
                    }
                    for i in regionStart..<rows[w].count
                    where [.friction, .rolling, .spin].contains(rows[w].type[i]) {
                        rows[w].frictionLoad[i] = range
                    }
                }
            }
        }

        let usesNewtonPatches = options.frictionModel.usesPersistentPatches
        let previousPatches = frictionPatchHistory
        frictionPatchHistory = [:]
        if usesNewtonPatches {
            var groups: [SteelFrictionPair: [ContactPoint]] = [:]
            var order: [SteelFrictionPair] = []
            for contact in contacts {
                let pair = frictionPair(contact)
                if groups[pair] == nil { order.append(pair) }
                groups[pair, default: []].append(contact)
            }
            for pair in order { newtonContactRows(groups[pair]!, pair: pair, previous: previousPatches[pair]) }
        } else if !contacts.isEmpty {
            newtonContactRows(contacts)
        }
        for w in 0..<model.worldCount { rows[w].contactEnd = rows[w].count }

        // 3. Joint velocity limits (slot tail): signed row pairs,
        // rhs = qdot_max ± qdot via targetVelocity = −qdot_max.
        for j in 0..<model.jointCount {
            let type = SteelJointType(rawValue: model.jointType[j])!
            // AUTHORED limits only (robot velocity specs on 1-DOF joints).
            // No numerical spin cap — see the note in SteelOptions.
            guard type.hasScalarCoordinates || type == .free else { continue }
            let ds = Int(model.jointQdStart[j])
            let de = Int(model.jointQdStart[j + 1])
            let art = Int(model.jointArticulation[j])
            guard articulationActive[art] else { continue }
            let w = Int(model.articulationWorld[art])
            let artBase = Int(model.articulationDofStart[art])
            let artWidth = Int(model.articulationDofCount[art])
            for d in ds..<de {
                let limit = model.velocityLimit[d]
                guard limit > 0, limit.isFinite else { continue }
                let frac = options.velocityLimitActivationFraction
                // Bounded motors act in the row solve, after vHat. Their
                // first kick must already have an authored velocity bound.
                let boundedDrive =
                    !model.clampsExplicitDriveEffort[d] && model.effortLimit[d].isFinite
                    && model.effortLimit[d] > 0
                    && model.targetKe[d] * dt + model.targetKd[d] > 0
                if frac == .infinity || (boundedDrive && options.fuseJointVelocityLimits && closureDirectPlan == nil) { continue }
                if !boundedDrive, frac > 0, abs(vHat[d]) < frac * limit { continue }
                guard reserveRows(world: w, count: 2, jointFamily: isFreeRigidOrStatic(Int(model.jointChild[j])) ? 1 : 0) else { continue }
                for sign in [Float(1), -1] {
                    appendRow(world: w, reserved: true) { r, i in
                        r.blockStart[i] = SIMD2(Int32(artBase), -1)
                        r.blockWidth[i] = SIMD2(Int32(artWidth), 0)
                        r.J[i * rowStride + d - artBase] = sign
                        r.type[i] = .velocityLimit
                        r.targetVelocity[i] = -limit
                    }
                }
            }
        }
        if capacity.constraintFamilies != nil {
            for w in 0..<model.worldCount {
                for f in 0..<3 {
                    let raw = familyRequested[w][f], used = familyRetained[w][f]
                    if raw > used {
                        constraintOverflow[w] = true
                    }
                }
            }
        }
    }

    private func reserveRows(world: Int, count: Int, contactFamily: Int? = nil, jointFamily: Int = 0) -> Bool {
        if let limits = capacity.constraintFamilies {
            let f = contactFamily ?? jointFamily
            let limit = f == 0 ? limits.articulation : (f == 1 ? limits.freeBody : limits.effectivePropagation)
            familyRequested[world][f] += count
            if familyRetained[world][f] + count > limit {
                return false
            }
            familyRetained[world][f] += count
        }
        let old = rowCapacityUsage[world]
        let demanded = old.demanded + count
        guard rows[world].count + count <= capacity.maxRowsPerWorld else {
            rowCapacityUsage[world] = SteelRowCapacityUsage(
                capacity: old.capacity, demanded: demanded, emitted: old.emitted)
            return false
        }
        rowCapacityUsage[world] = SteelRowCapacityUsage(
            capacity: old.capacity, demanded: demanded, emitted: old.emitted + count)
        return true
    }

    private func appendRow(
        world: Int, reserved: Bool = false,
        _ fill: (inout Rows, Int) -> Void
    ) {
        if !reserved, !reserveRows(world: world, count: 1) { return }
        let i = rows[world].count
        rows[world].lambda[i] = 0
        rows[world].parent[i] = -1
        rows[world].mu[i] = 0
        rows[world].phi[i] = 0
        rows[world].restitution[i] = 0
        rows[world].targetVelocity[i] = 0
        rows[world].contactFlags[i] = 0
        rows[world].blockStart[i] = SIMD2(-1, -1)
        rows[world].blockWidth[i] = SIMD2(0, 0)
        rows[world].slotBody[i] = SIMD2(-1, -1)
        rows[world].isPropagation[i] = false
        rows[world].frictionLoad[i] = .zero
        let base = i * rowStride
        for k in base..<(base + rowStride) { rows[world].J[k] = 0 }
        fill(&rows[world], i)
        rows[world].count = i + 1
    }

    // ════════════════════════════════════════════════════════════════════
    // Response operators: Y = H̃⁻¹ Jᵀ per articulation block, diagonal.
    // ════════════════════════════════════════════════════════════════════

    func computeResponses(dt: Float) {
        for w in 0..<model.worldCount {
            let r = rows[w]
            for i in 0..<r.count {
                var d = options.cfm
                for slot in 0..<2 {
                    let width = Int(r.blockWidth[i][slot])
                    guard width > 0 else { continue }
                    let start = Int(r.blockStart[i][slot])
                    precondition(
                        start >= 0 && start + width <= model.dofCount
                            && width <= blockDofs,
                        "row block out of range: start=\(start) width=\(width)")
                    let art = articulationOfDof[start]
                    let offset = slot * blockDofs
                    let rb = i * rowStride + offset
                    for k in 0..<width { r.Y[rb + k] = r.J[rb + k] }
                    solveSlice(art: art, r.Y, base: rb, width: width)
                    for k in 0..<width {
                        d += r.J[rb + k] * r.Y[rb + k]
                    }
                }
                if r.type[i] == .bilateral {
                    // Relative compliance + singular floor
                    // (see SteelOptions.closureCompliance).
                    let raw = max(d - options.cfm, 0)
                    let frac =
                        options.closureSingularDiag
                        / (options.closureSingularDiag + raw)
                    let alpha =
                        options.closureCompliance * raw
                        + (options.closureComplianceSoft / (dt * dt)) * frac
                    d += alpha
                    r.mu[i] = alpha
                }
                if r.type[i] == .drive {
                    d += r.mu[i]
                    d -= options.cfm
                } else if r.type[i] == .rotor {
                    d += r.mu[i]
                }
                r.diag[i] = d
            }

        }
        preparePropagationResponses()
        prepareClosureFactors()
    }

    /// The closure Schur matrix depends on this step's J, response and
    /// compliance, never the live velocity or impulses. Factor it once and
    /// reuse it for every position/extra/relaxation sweep.
    private func prepareClosureFactors() {
        guard !model.closureBodyA.isEmpty else { return }
        closureFactors.withUnsafeMutableBufferPointer { factors in
            for w in 0..<model.worldCount {
                let r = rows[w]
                @inline(__always)
                func coupling(test: Int, response: Int) -> Float {
                    var value: Float = 0
                    for ts in 0..<2 {
                        let tw = Int(r.blockWidth[test][ts])
                        guard tw > 0 else { continue }
                        let tb = Int(r.blockStart[test][ts])
                        for ys in 0..<2 {
                            let yw = Int(r.blockWidth[response][ys])
                            guard yw > 0 else { continue }
                            let yb = Int(r.blockStart[response][ys])
                            let lo = max(tb, yb)
                            let hi = min(tb + tw, yb + yw)
                            guard lo < hi else { continue }
                            let jt = test * rowStride + ts * blockDofs + lo - tb
                            let yr =
                                response * rowStride
                                + ys * blockDofs + lo - yb
                            for k in 0..<(hi - lo) {
                                value += r.J[jt + k] * r.Y[yr + k]
                            }
                        }
                    }
                    return value
                }

                var first = r.limitEnd
                while first < r.closureEnd {
                    let end = min(max(r.parent[first], first + 1), r.closureEnd)
                    let n = end - first
                    precondition(n <= 6, "closure block exceeds 6 rows")
                    let identity = rowIdentity[w][first]
                    let c = (identity - contactPairWarmCapacity * SteelWarmLayout.rowsPerPair) / 6
                    if let plan = closureDirectPlan, plan.isFactoredClosure[c] {
                        first = end
                        continue
                    }
                    let matrix = factors.baseAddress! + c * 36
                    for a in 0..<n {
                        let rowA = first + a
                        for b in 0...a {
                            let rowB = first + b
                            let value: Float
                            if a == b {
                                value = r.diag[rowA]
                            } else {
                                // Symmetrize the two matrix-free dot products
                                // before factorization; roundoff otherwise
                                // depends on row order for long articulations.
                                value =
                                    0.5
                                    * (coupling(test: rowA, response: rowB)
                                        + coupling(test: rowB, response: rowA))
                            }
                            matrix[a * n + b] = value
                            matrix[b * n + a] = value
                        }
                    }

                    // Rank-aware in-place Cholesky. A non-positive pivot is
                    // a redundant/unactuated closure direction, so encode it
                    // with a negative diagonal and solve zero correction in
                    // that direction instead of dividing its residual by cfm.
                    for a in 0..<n {
                        for b in 0...a {
                            var sum = matrix[a * n + b]
                            for k in 0..<b {
                                sum -= matrix[a * n + k] * matrix[b * n + k]
                            }
                            if a == b {
                                // Float32 Delassus roundoff on a redundant closure direction
                                // is O(1e-6..1e-5) * A_aa; a 1e-4 relative pivot floor drops
                                // numerically rank-deficient rows cleanly instead of dividing
                                // residual noise by a near-zero Schur complement.
                                let floor = max(
                                    options.cfm,
                                    abs(matrix[a * n + a]) * 1e-4)
                                matrix[a * n + a] =
                                    sum > floor
                                    ? sum.squareRoot() : -1
                            } else if matrix[b * n + b] < 0 {
                                matrix[a * n + b] = 0
                            } else {
                                matrix[a * n + b] = sum / matrix[b * n + b]
                            }
                        }
                    }
                    first = end
                }
            }
        }
    }

    private func solveSlice(
        art: Int, _ x: UnsafeMutablePointer<Float>,
        base: Int, width: Int
    ) {
        let n = width
        if kinematicArticulations[art] {
            for d in 0..<width { x[base + d] = 0 }
            return
        }
        let Lm = L[art]
        for i in 0..<n {
            var s = x[base + i]
            for k in 0..<i { s -= Lm[i * n + k] * x[base + k] }
            x[base + i] = s / Lm[i * n + i]
        }
        for i in stride(from: n - 1, through: 0, by: -1) {
            var s = x[base + i]
            for k in (i + 1)..<n { s -= Lm[k * n + i] * x[base + k] }
            x[base + i] = s / Lm[i * n + i]
        }
    }

    // ════════════════════════════════════════════════════════════════════
    // RHS: position-pass bias with restitution replacement, and the
    // velocity-pass unbiased RHS with end-gap classification.
    // ════════════════════════════════════════════════════════════════════

    func rowDotVelocity(_ w: Int, _ i: Int, _ velocity: [Float]) -> Float {
        var s: Float = 0
        let r = rows[w]
        for slot in 0..<2 {
            let width = Int(r.blockWidth[i][slot])
            guard width > 0 else { continue }
            let start = Int(r.blockStart[i][slot])
            let offset = slot * blockDofs
            let rb = i * rowStride + offset
            for k in 0..<width { s += r.J[rb + k] * velocity[start + k] }
        }
        return s
    }

    func computeRhs(dt: Float) {
        let steelBias = options.impactModel == .steelBias
        let contactBeta = options.resolvedContactImpedance(
            dt: dt, iterations: options.iterations, velocityIterations: options.velocityIterations
        ).contactBeta
        for w in 0..<model.worldCount {
            let r = rows[w]
            for i in 0..<r.count {
                let phi = r.phi[i]
                var rhs = -r.targetVelocity[i]
                r.contactFlags[i] = 0
                switch r.type[i] {
                case .contact, .jointLimit:
                    let contact = r.type[i] == .contact
                    if contact && phi > 0 {
                        r.contactFlags[i] |= Self.contactHardTarget
                    }
                    if contact && phi > SteelOptions.contactEndGapSlop {
                        r.contactFlags[i] |= Self.contactInvalidHistory
                    }
                    if phi < 0 {
                        // Clamp the recovery bias: a late-detected deep
                        // penetration must not convert into a launch.
                        let rowBeta = contact ? contactBeta : options.beta
                        let recovery = rowBeta * phi / dt
                        rhs += contact ? max(recovery, -r.depenetration[i]) : recovery
                    } else {
                        let scale = steelBias && contact ? options.contactSpeculativeScale : 1
                        rhs += scale * phi / dt
                    }
                    let e: Float = contact ? r.restitution[i] : 0
                    if steelBias, contact,
                        let rebound = steelSteelRebound(
                            gap: phi,
                            start: rowDotVelocity(w, i, qdWork) - r.targetVelocity[i],
                            incident: rowDotVelocity(w, i, vHat) - r.targetVelocity[i],
                            restitution: e, dt: dt, threshold: options.restitutionVelocityThreshold)
                    {
                        // Solved rigidly (no regularization), as an impact is not a spring.
                        rhs = -r.targetVelocity[i] - rebound
                        r.contactFlags[i] |= Self.contactHardTarget | Self.contactRebound
                    }
                    if !steelBias,
                        let impact = steelImpactTargets(
                            gap: phi,
                            start: rowDotVelocity(w, i, qdWork) - r.targetVelocity[i],
                            predicted: rowDotVelocity(w, i, vHat) - r.targetVelocity[i],
                            restitution: e, dt: dt, threshold: options.restitutionVelocityThreshold),
                        impact.hasRebound
                            || max(abs(phi + dt * impact.velocity.x), abs(dt * (impact.velocity.x - impact.velocity.y)))
                                > SteelOptions.contactEndGapSlop
                    {
                        rhs = -r.targetVelocity[i] - impact.velocity.x
                        // An impact prescribes displacement and terminal
                        // velocity; a penalty would attenuate those targets.
                        // If both are ordinary zero-gap support within the
                        // geometric tolerance, retain its history and schedule.
                        r.contactFlags[i] |=
                            Self.contactHardTarget
                            | Self.contactInvalidHistory | Self.contactImpact
                    }
                case .mimic:
                    rhs += options.beta * phi / dt
                case .bilateral:
                    // Velocity-aware clamp — see SteelOptions.
                    let cap =
                        options.closureMaxRecoveryVelocity
                        + abs(rowDotVelocity(w, i, vHat))
                    rhs += max(min(options.beta * phi / dt, cap), -cap)
                case .friction:
                    rhs += phi
                    if i == r.parent[i] + 2, r.restitution[i] > r.mu[i] + 1e-6 {
                        let tangent = SIMD2(
                            rowDotVelocity(w, i - 1, qdWork) - r.targetVelocity[i - 1],
                            rowDotVelocity(w, i, qdWork) - r.targetVelocity[i])
                        if length(tangent) > 1e-6 { r.contactFlags[i] |= Self.contactStartedSliding }
                    }
                case .velocityLimit, .drive, .rotor, .jointFriction, .rolling, .spin:
                    break
                }
                r.rhs[i] = rhs
            }
        }
    }

    func computeVelocityPassRhs(dt: Float) {
        let steelBias = options.impactModel == .steelBias
        for w in 0..<model.worldCount {
            let r = rows[w]
            for i in 0..<r.count {
                let phi = r.phi[i]
                var rhs = -r.targetVelocity[i]
                if steelBias {
                    // Newton's velocity-only rhs (kernels.py
                    // compute_world_contact_velocity_bias): a fired rebound
                    // keeps its target; an open contact whose end gap stays
                    // open keeps its speculative allowance; a limit keeps phi/dt.
                    switch r.type[i] {
                    case .contact:
                        if r.contactFlags[i] & Self.contactRebound != 0,
                            let rebound = steelSteelRebound(
                                gap: phi,
                                start: rowDotVelocity(w, i, qdWork) - r.targetVelocity[i],
                                incident: rowDotVelocity(w, i, vHat) - r.targetVelocity[i],
                                restitution: r.restitution[i], dt: dt,
                                threshold: options.restitutionVelocityThreshold)
                        {
                            rhs -= rebound
                        } else if phi > 0,
                            phi + dt * (rowDotVelocity(w, i, vSnap) - r.targetVelocity[i])
                                > SteelOptions.contactEndGapSlop
                        {
                            rhs += phi / dt
                        }
                    case .jointLimit:
                        if phi >= 0 { rhs += phi / dt }
                    default:
                        break
                    }
                    r.rhsUnbiased[i] = rhs
                    continue
                }
                switch r.type[i] {
                case .contact, .jointLimit:
                    let e: Float = r.type[i] == .contact ? r.restitution[i] : 0
                    var impacted = false
                    if let impact = steelImpactTargets(
                        gap: phi,
                        start: rowDotVelocity(w, i, qdWork) - r.targetVelocity[i],
                        predicted: rowDotVelocity(w, i, vHat) - r.targetVelocity[i],
                        restitution: e, dt: dt, threshold: options.restitutionVelocityThreshold)
                    {
                        rhs -= impact.velocity.y
                        impacted = true
                    }
                    if !impacted, phi > 0 {
                        let jv = rowDotVelocity(w, i, vSnap)
                        let endGap = phi + dt * (jv - r.targetVelocity[i])
                        if endGap > SteelOptions.contactEndGapSlop {
                            rhs += phi / dt
                        } else if phi > SteelOptions.contactEndGapSlop {
                            // Bounded drives/other constraints may close a gap
                            // that the free predictor never crossed.
                            r.contactFlags[i] |= Self.contactImpact
                        }
                    }
                case .friction:
                    // Keep surface motion, omit only positional anchor recovery.
                    break
                case .velocityLimit, .bilateral, .mimic, .drive, .rotor, .jointFriction,
                    .rolling, .spin:
                    break
                }
                r.rhsUnbiased[i] = rhs
            }
        }
    }

    // Both impact targets use the same pre-solve velocity/acceleration;
    // restitution never sees position-solve impulses as incident velocity.

    // ════════════════════════════════════════════════════════════════════
    // Matrix-free projected Gauss-Seidel sweep.
    // ════════════════════════════════════════════════════════════════════

    /// `unbiased` selects the velocity-pass right-hand side. This was a
    /// KeyPath; resolving it per row per iteration is a runtime lookup in
    /// the hottest loop the solver has.
    func gsSolve(
        world w: Int, iterations: Int,
        closureIterationsPerIteration: Int, unbiased: Bool,
        resetLambda: Bool, dt: Float
    ) {
        let r = rows[w]  // hoisted: `rows[w]` per access is a
        let m = r.count  // bounds check plus a class-ref load
        guard m > 0 else { return }  // in the hottest loop in the solver
        let rhsArr = unbiased ? r.rhsUnbiased : r.rhs
        if resetLambda {
            for i in 0..<m { r.lambda[i] = 0 }
        }
        // vOut is a class property: every `vOut[i] +=` would re-check the
        // array's uniqueness. Bind it once for the whole sweep.
        let propagationWorld =
            articulatedContactResponse == .propagation
            && (0..<m).contains { r.isPropagation[$0] }
        // While true, propagation rows read and update their bodies' private
        // velocity copies through the split response; dense rows always use
        // the generalized velocity.
        var propagating = false
        propagationVelocity.withUnsafeMutableBufferPointer { privateBuffer in
            vOut.withUnsafeMutableBufferPointer { vBuf in
                let v = vBuf.baseAddress!
                let pv = privateBuffer.baseAddress

                @inline(__always)
                func usesPrivate(_ i: Int) -> Bool { propagating && r.isPropagation[i] }
                @inline(__always)
                func diagOf(_ i: Int) -> Float { usesPrivate(i) ? r.diagSplit[i] : r.diag[i] }

                var sweepMaxDv: Float = 0

                func applyRow(_ i: Int, delta: Float) {
                    guard delta != 0 else { return }
                    sweepMaxDv = max(sweepMaxDv, abs(delta) * diagOf(i))
                    if usesPrivate(i), let pv {
                        for slot in 0..<2 {
                            let width = Int(r.blockWidth[i][slot])
                            guard width > 0 else { continue }
                            let copy = pv + Int(r.slotBody[i][slot]) * blockDofs
                            let rb = i * rowStride + slot * blockDofs
                            for k in 0..<width { copy[k] += r.Ysplit[rb + k] * delta }
                        }
                        return
                    }
                    for slot in 0..<2 {
                        let width = Int(r.blockWidth[i][slot])
                        guard width > 0 else { continue }
                        let start = Int(r.blockStart[i][slot])
                        let rb = i * rowStride + slot * blockDofs
                        for k in 0..<width { v[start + k] += r.Y[rb + k] * delta }
                    }
                }
                func jv(_ i: Int) -> Float {
                    var s: Float = 0
                    if usesPrivate(i), let pv {
                        for slot in 0..<2 {
                            let width = Int(r.blockWidth[i][slot])
                            guard width > 0 else { continue }
                            let copy = pv + Int(r.slotBody[i][slot]) * blockDofs
                            let rb = i * rowStride + slot * blockDofs
                            for k in 0..<width { s += r.J[rb + k] * copy[k] }
                        }
                        return s
                    }
                    for slot in 0..<2 {
                        let width = Int(r.blockWidth[i][slot])
                        guard width > 0 else { continue }
                        let start = Int(r.blockStart[i][slot])
                        let rb = i * rowStride + slot * blockDofs
                        for k in 0..<width { s += r.J[rb + k] * v[start + k] }
                    }
                    return s
                }
                func coupling(test: Int, response: Int) -> Float {
                    let responseY = usesPrivate(response) ? r.Ysplit : r.Y
                    var value: Float = 0
                    for testSlot in 0..<2 {
                        let testWidth = Int(r.blockWidth[test][testSlot])
                        guard testWidth > 0 else { continue }
                        let testStart = Int(r.blockStart[test][testSlot])
                        let testBase = test * rowStride + testSlot * blockDofs
                        for responseSlot in 0..<2 {
                            let responseWidth = Int(
                                r.blockWidth[response][responseSlot])
                            guard responseWidth > 0,
                                Int(r.blockStart[response][responseSlot])
                                    == testStart,
                                !usesPrivate(response) || r.slotBody[test][testSlot] == r.slotBody[response][responseSlot]
                            else { continue }
                            let responseBase =
                                response * rowStride
                                + responseSlot * blockDofs
                            for k in 0..<min(testWidth, responseWidth) {
                                value +=
                                    r.J[testBase + k]
                                    * responseY[responseBase + k]
                            }
                        }
                    }
                    return value
                }

                let singularDiag = options.cfm * 4
                let contactImpedance = options.resolvedContactImpedance(
                    dt: dt, iterations: options.iterations,
                    velocityIterations: options.velocityIterations).contactImpedance

                // The normal row remains Gauss-Seidel ordered. Once it has updated
                // velocity, solve both tangents in the full response metric. This
                // applies to point and patch contacts on every articulation topology.
                // A blocked tangent still belongs to the disk; its response floor
                // must not route the other tangent through a different material law.
                var relaxSupportFriction = false
                var previousPair = -1, peakPair = -1
                var previousDelta = SIMD2<Float>.zero, peakDelta = SIMD2<Float>.zero
                var peakSquared: Float = 0
                var reversed = false
                @inline(never)
                func tangentBlock(_ first: Int) -> Bool {
                    // A sliding pair follows its normal; a rolling pair (Newton's
                    // free-rigid angular rows) is solved on its disk the same way.
                    guard first + 1 < m,
                        r.type[first] == .friction || r.type[first] == .rolling,
                        r.type[first + 1] == r.type[first]
                    else { return false }
                    let parent = r.parent[first]
                    let identity = rowIdentity[w][parent]
                    guard first == parent + 1 || (r.type[first] == .rolling && r.type[first - 1] != .rolling),
                        r.parent[first + 1] == parent,
                        identity >= 0,
                        diagOf(first) > 0,
                        diagOf(first + 1) > 0
                    else { return false }

                    let dynamicMu = max(r.mu[first], 0)
                    let staticMu = max(r.restitution[first], dynamicMu)
                    let hasStaticBand = staticMu > dynamicMu + 1e-6
                    let alreadySlipped =
                        r.contactFlags[first + 1] & Self.contactStartedSliding != 0
                    let k00 = diagOf(first)
                    let k11 = diagOf(first + 1)
                    // Symmetric response: use the same orientation as Metal's
                    // prepared sibling-J/current-Y cross term.
                    let k01 = coupling(test: first + 1, response: first)
                    let determinant = k00 * k11 - k01 * k01
                    let determinantFloor = max(
                        options.cfm * options.cfm,
                        abs(k00 * k11) * 1e-6)

                    @inline(__always)
                    func solve(_ residual: SIMD2<Float>) -> SIMD2<Float> {
                        if determinant.isFinite, determinant > determinantFloor {
                            return SIMD2(
                                (-k11 * residual.x + k01 * residual.y)
                                    / determinant,
                                (k01 * residual.x - k00 * residual.y)
                                    / determinant)
                        }
                        // A numerically rank-deficient tangent metric gets the old
                        // deterministic diagonal block update, never an amplified
                        // inverse or an adaptive retry.
                        return SIMD2(-residual.x / k00, -residual.y / k11)
                    }

                    let old = SIMD2(r.lambda[first], r.lambda[first + 1])
                    let velocity =
                        SIMD2(jv(first), jv(first + 1))
                        - SIMD2(r.targetVelocity[first], r.targetVelocity[first + 1])
                    let residual =
                        velocity
                        + SIMD2(
                            rhsArr[first] + r.targetVelocity[first],
                            rhsArr[first + 1] + r.targetVelocity[first + 1])
                    var loadCandidate = SIMD2<Float>.zero
                    if hasStaticBand {
                        loadCandidate = old + solve(velocity)
                    }

                    let normal = frictionNormalLoad(r, first)
                    var sliding = false
                    var friction = dynamicMu
                    if hasStaticBand {
                        let staticRadius = staticMu * normal
                        let tolerance = staticRadius * 1e-5
                        sliding =
                            simd_length(loadCandidate)
                            > staticRadius + tolerance || alreadySlipped
                        friction = sliding ? dynamicMu : staticMu
                    }
                    let radius = friction * normal
                    let residualToSolve = sliding ? velocity : residual
                    let b =
                        options.omega * residualToSolve
                        - SIMD2(
                            k00 * old.x + k01 * old.y, k01 * old.x + k11 * old.y)
                    var candidate = steelFrictionDisk(
                        k00: k00, k11: k11, k01: k01,
                        b: b, radius: radius)
                    if r.contactFlags[first + 1] & Self.contactStartedSliding != 0 {
                        let start = SIMD2(
                            rowDotVelocity(w, first, qdWork) - r.targetVelocity[first],
                            rowDotVelocity(w, first + 1, qdWork) - r.targetVelocity[first + 1])
                        let free = velocity - SIMD2(k00 * old.x + k01 * old.y, k01 * old.x + k11 * old.y)
                        if let event = steelFrictionDiskEvent(
                            k00: k00, k11: k11, k01: k01, free: free, start: start,
                            normal: normal, dynamic: dynamicMu, stat: staticMu)
                        {
                            candidate = event.impulse
                            sliding = !event.sticking
                        }
                    }

                    if !propagationWorld && !unbiased && r.type[first] == .friction {
                        if relaxSupportFriction {
                            let limit = max((sliding ? dynamicMu : staticMu) * normal, simd_length(candidate))
                            candidate = old + 0.5 * (candidate - old)
                            let magnitude = simd_length(candidate)
                            if magnitude > limit { candidate *= limit / magnitude }
                        } else {
                            let delta = candidate - old
                            let squared = simd_length_squared(delta)
                            if first == previousPair {
                                let shorterStep = min(squared, simd_length_squared(previousDelta))
                                reversed = simd_length_squared(delta + previousDelta) < 0.25 * shorterStep
                            }
                            if squared > peakSquared {
                                peakSquared = squared
                                peakPair = first
                                peakDelta = delta
                            }
                        }
                    }

                    for axis in 0..<2 {
                        let row = first + axis
                        r.lambda[row] = candidate[axis]
                        applyRow(row, delta: candidate[axis] - old[axis])
                    }
                    return true
                }

                // One authored closure is a coupled 3x3 point block, or a 6x6 weld
                // block. Solving its Schur complement jointly removes XYZ/rotation
                // ordering bias and replaces many scalar propagation sweeps. Blocks
                // still run in authored order, so the public closure-iteration knob
                // remains useful when several closures share an articulation.
                func closureBlockSweep() {
                    guard r.closureEnd > r.limitEnd else { return }
                    withUnsafeTemporaryAllocation(of: Float.self, capacity: 12) {
                        scratch in
                        let residual = scratch.baseAddress!
                        let delta = residual + 6

                        var first = r.limitEnd
                        while first < r.closureEnd {
                            let encodedEnd = r.parent[first]
                            let end = min(max(encodedEnd, first + 1), r.closureEnd)
                            let n = end - first
                            precondition(n <= 6, "closure block exceeds 6 rows")

                            let identity = rowIdentity[w][first]
                            let c = (identity - contactPairWarmCapacity * SteelWarmLayout.rowsPerPair) / 6
                            if let plan = closureDirectPlan, c >= 0, c < plan.isFactoredClosure.count,
                               plan.isFactoredClosure[c]
                            {
                                first = end
                                continue
                            }
                            let factorBase = c * 36
                            for a in 0..<n {
                                let rowA = first + a
                                residual[a] =
                                    jv(rowA) + rhsArr[rowA]
                                    + r.mu[rowA] * r.lambda[rowA]
                            }

                            for a in 0..<n {
                                guard closureFactors[factorBase + a * n + a] > 0 else {
                                    delta[a] = 0
                                    continue
                                }
                                var sum = -residual[a]
                                for k in 0..<a { sum -= closureFactors[factorBase + a * n + k] * delta[k] }
                                delta[a] = sum / closureFactors[factorBase + a * n + a]
                            }
                            for a in stride(from: n - 1, through: 0, by: -1) {
                                guard closureFactors[factorBase + a * n + a] > 0 else {
                                    delta[a] = 0
                                    continue
                                }
                                var sum = delta[a]
                                if a + 1 < n {
                                    for k in (a + 1)..<n {
                                        sum -= closureFactors[factorBase + k * n + a] * delta[k]
                                    }
                                }
                                delta[a] = sum / closureFactors[factorBase + a * n + a]
                            }
                            for a in 0..<n {
                                let applied = options.omega * delta[a]
                                r.lambda[first + a] += applied
                                applyRow(first + a, delta: applied)
                            }
                            first = end
                        }
                    }
                }

                // Outer sweeps retain the public budget. A tangent pair has a bounded
                // local disk solve; no additional global stabilization/polish follows
                // the full-row and explicitly budgeted closure sweeps.
                /// Solve the row (or coupled row block) starting at `i`; returns the
                /// next row to visit. One copy of the row law serves every schedule.
                func solveRow(_ i: Int) -> Int {
                    // Freeze position-pass actuator impulses during relaxation,
                    // preserving their explicit force budget.
                    if unbiased, r.type[i] == .drive { return i + 1 }
                    if tangentBlock(i) {
                        return i + 2
                    }
                    let diag = diagOf(i)
                    if diag <= singularDiag {
                        return i + 1
                    }
                    var residual = jv(i) + rhsArr[i]
                    var solveDiag = diag
                    switch r.type[i] {
                    case .bilateral, .drive, .rotor:
                        residual += r.mu[i] * r.lambda[i]
                    case .contact:
                        // Zero-centered diagonal regularization biases the load
                        // distribution and changes the converged normal law.
                        // It does not establish uniqueness for frictional networks.
                        // Metal matches this equation.
                        // Position pass only: the relax pass must stay hard or
                        // high velocity-iteration counts bleed normal impulses
                        // and stacks collapse.
                        let g = contactImpedance
                        if g > 0, !unbiased,
                            r.contactFlags[i] & Self.contactHardTarget == 0
                        {
                            let rawDiag = max(diag - options.cfm, 0)
                            let alpha = g * rawDiag
                            residual += alpha * r.lambda[i]
                            solveDiag = diag + alpha
                        }
                    default:
                        break
                    }
                    let delta = -residual / solveDiag
                    let old = r.lambda[i]
                    let relaxation: Float = r.type[i] == .drive ? 1 : options.omega
                    var new = old + relaxation * delta
                    var deltaImpulse: Float

                    switch r.type[i] {
                    case .drive, .jointFriction:
                        // Box [-cap, cap]: the drive's effort or the joint friction bound.
                        let cap = r.restitution[i]
                        new = min(max(new, -cap), cap)
                        deltaImpulse = new - old
                    case .bilateral, .rotor, .mimic:
                        deltaImpulse = new - old
                    case .rolling, .spin:
                        // The spin box (and a rolling row whose pair has no response).
                        let radius = max(r.mu[i] * frictionNormalLoad(r, i), 0)
                        new = min(max(new, -radius), radius)
                        deltaImpulse = new - old
                    case .contact, .jointLimit, .velocityLimit:
                        // Keep the accumulated impulse: another coupled row can
                        // make this bound inactive, requiring its impulse to release.
                        new = max(new, 0)
                        deltaImpulse = new - old
                    case .friction:
                        let parent = r.parent[i]
                        let alreadySlipped =
                            r.contactFlags[parent + 2] & Self.contactStartedSliding != 0
                        let normalImpulse = frictionNormalLoad(r, i)
                        let dynamicRadius = max(r.mu[i] * normalImpulse, 0)
                        let staticRadius = max(
                            r.restitution[i] * normalImpulse,
                            dynamicRadius)
                        if staticRadius <= 0 {
                            new = 0
                            deltaImpulse = new - old
                        } else {
                            let sib = i == parent + 1 ? parent + 2 : parent + 1
                            // Do not classify the anchor's positional recovery
                            // as physical slip. Remove its target-velocity term
                            // when testing whether actual motion/load needs more
                            // impulse than the static cone can provide.
                            let withoutAnchor =
                                old + options.omega
                                * (delta + (rhsArr[i] + r.targetVelocity[i]) / diag)
                            let loadMagnitude =
                                (withoutAnchor * withoutAnchor
                                + r.lambda[sib] * r.lambda[sib]).squareRoot()
                            let sliding =
                                alreadySlipped
                                || loadMagnitude > staticRadius
                            if sliding { new = withoutAnchor }
                            r.lambda[i] = new
                            let mag =
                                (new * new
                                + r.lambda[sib] * r.lambda[sib]).squareRoot()
                            let radius = sliding ? dynamicRadius : staticRadius
                            if mag > radius {
                                let scale = radius / mag
                                new *= scale
                                let sibOld = r.lambda[sib]
                                let sibNew = sibOld * scale
                                r.lambda[sib] = sibNew
                                applyRow(sib, delta: sibNew - sibOld)
                            }
                            deltaImpulse = new - old
                        }
                    }
                    r.lambda[i] = new
                    applyRow(i, delta: deltaImpulse)
                    return i + 1
                }

                func clampDrivenSpeeds() {
                    guard options.fuseJointVelocityLimits, closureDirectPlan == nil,
                          options.velocityLimitActivationFraction.isFinite,
                          !speedLimitedArticulations.isEmpty else { return }
                    for i in 0..<r.limitEnd where r.type[i] == .drive {
                        let limit = r.depenetration[i]
                        guard limit > 0, limit.isFinite else { continue }
                        let speed = jv(i)
                        if abs(speed) <= limit { continue }
                        let diagonal = coupling(test: i, response: i) + options.cfm
                        if diagonal > 0 { applyRow(i, delta: (min(max(speed, -limit), limit) - speed) / diagonal) }
                    }
                }
                if propagationWorld {
                    // Newton's propagation iteration: dense rows (limits, drives and
                    // same-articulation contacts), then the propagation rows against
                    // per-body velocity copies with the split response, then the
                    // exact response of this sweep's impulse change for every
                    // propagation row (the tree propagation), then velocity limits.
                    let bodies = propagationBodies[w]
                    // Newton defers propagation only on the articulations that hold a rod; other
                    // articulations and free bodies propagate after every sweep, on RodTree models too.
                    let deferPropagation = SteelMetalRodTree.isEligible(
                        model: model, options: options, response: articulatedContactResponse,
                        observables: options.observables)
                    let propInterval = deferPropagation ? max(options.propagationInterval, 1) : 1
                    let deferredBody = bodies.map { body in
                        propInterval > 1 && model.articulationHoldsCable(Int(model.jointArticulation[jointOfBody(body)]))
                    }
                    let deferred = Set(zip(bodies, deferredBody).filter(\.1).map { Int32($0.0) })
                    // Impulse each row's side (slot) had at its articulation's last propagation.
                    var startLambda = [SIMD2<Float>](repeating: .zero, count: m)
                    var needPropReset = true
                    for iter in 0..<iterations {
                        var i = 0
                        while i < m {
                            if r.isPropagation[i] || r.type[i] == .velocityLimit {
                                i += 1
                                continue
                            }
                            i = solveRow(i)
                        }
                        if let pv {
                            for (index, body) in bodies.enumerated() where needPropReset || !deferredBody[index] {
                                let art = Int(model.jointArticulation[jointOfBody(body)])
                                let base = Int(model.articulationDofStart[art])
                                let width = Int(model.articulationDofCount[art])
                                let copy = pv + body * blockDofs
                                for k in 0..<width { copy[k] = v[base + k] }
                            }
                        }
                        for row in 0..<m where r.isPropagation[row] {
                            for slot in 0..<2 where needPropReset || !deferred.contains(r.slotBody[row][slot]) {
                                startLambda[row][slot] = r.lambda[row]
                            }
                        }
                        propagating = true
                        i = 0
                        while i < m {
                            if !r.isPropagation[i] {
                                i += 1
                                continue
                            }
                            i = solveRow(i)
                        }
                        propagating = false
                        let doPropagate = ((iter + 1) % propInterval == 0) || (iter + 1 == iterations)
                        for row in 0..<m where r.isPropagation[row] {
                            for slot in 0..<2 where doPropagate || !deferred.contains(r.slotBody[row][slot]) {
                                let width = Int(r.blockWidth[row][slot])
                                let delta = r.lambda[row] - startLambda[row][slot]
                                guard width > 0, delta != 0 else { continue }
                                let start = Int(r.blockStart[row][slot])
                                let rb = row * rowStride + slot * blockDofs
                                for k in 0..<width { v[start + k] += r.Y[rb + k] * delta }
                            }
                        }
                        needPropReset = doPropagate
                        for row in 0..<m where r.type[row] == .velocityLimit { _ = solveRow(row) }
                        clampDrivenSpeeds()
                    }
                } else {
                    let accelerate = options.nesterovMomentum && articulatedContactResponse == .immediate
                    var previous = accelerate ? (0..<m).map { r.lambda[$0] } : []
                    var extrapolation = [Float](repeating: 0, count: previous.count)
                    var momentumStep = 0
                    let convergenceEps = max(options.convergenceEpsilon, 0)
                    for iteration in 0..<iterations {
                        sweepMaxDv = 0
                        previousPair = peakPair
                        previousDelta = peakDelta
                        peakPair = -1
                        peakSquared = 0
                        relaxSupportFriction = relaxSupportFriction || reversed
                        reversed = false
                        if accelerate && iteration > 0 {
                            var alignment: Float = 0
                            for i in 0..<m {
                                alignment += (r.lambda[i] - previous[i] - extrapolation[i]) * extrapolation[i]
                            }
                            momentumStep = alignment < 0 ? 0 : momentumStep + 1
                            let momentum = momentumStep > 1 ? Float(momentumStep - 1) / Float(momentumStep + 2) : 0
                            for i in 0..<m {
                                let impulse = r.lambda[i]
                                let next = r.type[i] == .velocityLimit
                                    ? impulse : impulse + momentum * (impulse - previous[i])
                                previous[i] = impulse
                                extrapolation[i] = next - impulse
                                r.lambda[i] = next
                                applyRow(i, delta: extrapolation[i])
                            }
                        }
                        var i = 0
                        while i < m {
                            if i == r.limitEnd, r.closureEnd > r.limitEnd {
                                // Contacts solved after a closure can immediately undo
                                // its endpoint velocity. Defer the one normal closure
                                // block solve to the end of this full iteration, so the
                                // final iterate honors hard topology without adding a
                                // hidden sweep.
                                i = r.closureEnd
                                continue
                            }
                            i = solveRow(i)
                        }
                        closureBlockSweep()
                        for _ in 0..<closureIterationsPerIteration { closureBlockSweep() }
                        clampDrivenSpeeds()
                        if convergenceEps > 0 && sweepMaxDv <= convergenceEps {
                            break
                        }
                    }
                }
            }  // vOut.withUnsafeMutableBufferPointer
        }  // propagationVelocity.withUnsafeMutableBufferPointer
    }

    // ════════════════════════════════════════════════════════════════════
    // Full constraint solve: rows → position GS → (optional velocity pass)
    // → integrate.
    // ════════════════════════════════════════════════════════════════════

    // A normalized closure block has J' = diag(scale) E J. Retain the
    // canonical load Eᵀ diag(scale) λ / dt, then project it into the next
    // block after its final (possibly direct-corrected) factorization.
    // Cable and hinge axes live in their authored material coordinates.
    private func transferClosureLoads(dt: Float, storing: Bool) {
        let base = contactPairWarmCapacity * SteelWarmLayout.rowsPerPair
        for w in rows.indices {
            var first = rows[w].limitEnd
            while first < rows[w].closureEnd {
                let n = rows[w].parent[first] - first
                let id = rowIdentity[w][first]
                let c = (id - base) / 6
                defer { first += n }
                if closureDirectPlan?.isFactoredClosure[c] == true || closureBroken[c] {
                    if storing {
                        for a in 0..<6 { warmLambda[id + a] = 0 }
                    }
                    continue
                }
                for offset in stride(from: 0, to: n, by: 3) {
                    let j = id + offset
                    var force = storing ? F3.zero : F3(warmLambda[j], warmLambda[j + 1], warmLambda[j + 2])
                    for a in offset..<min(offset + 3, n) {
                        let scale = closureRowScale[c * 6 + a]
                        guard scale > 0, closureFactors[c * 36 + a * n + a] > 0 else { continue }
                        let axis = closureBasis[c * 6 + a]
                        if storing {
                            force += axis * (rows[w].lambda[first + a] * scale / dt)
                        } else {
                            rows[w].lambda[first + a] = dot(axis, force) * dt / scale
                        }
                    }
                    if storing {
                        for k in 0..<3 { warmLambda[j + k] = force[k] }
                    }
                }
            }
        }
    }

    func solveConstraints(_ state: inout SteelState, dt: Float) {
        let start = DispatchTime.now().uptimeNanoseconds
        let contacts = collide(state, dt: dt)
        lastStageTimings.contactProduction +=
            Double(
                DispatchTime.now().uptimeNanoseconds - start) * 1e-9
        solveConstraints(&state, contacts: contacts, dt: dt)
    }

    func solveConstraints(
        _ state: inout SteelState,
        contacts: [ContactPoint], dt: Float,
        preparedRows: Bool = false
    ) {
        var start = DispatchTime.now().uptimeNanoseconds
        defer { previousWarmDt = dt }
        if !preparedRows { buildRows(state, contacts: contacts, dt: dt) }
        var now = DispatchTime.now().uptimeNanoseconds
        lastStageTimings.contactRowAssembly += Double(now - start) * 1e-9
        start = now
        computeResponses(dt: dt)
        computeRhs(dt: dt)
        now = DispatchTime.now().uptimeNanoseconds
        lastStageTimings.responseSolve = Double(now - start) * 1e-9

        vOut = vHat
        let budget = options.iterationBudget
        if options.contactWarmStart && options.frictionModel.usesPersistentPatches {
            seedFrictionPatchImpulses(dt: dt)
        }
        // Coupled direct loop-closure solve (Stage 2, Newton PRs #46, #135, #136, #138):
        // factors K = H + J_c^T W J_c, updates vOut, zeroes factored closure diagonals so
        // PGS skips them, and replaces the mechanism's Y block with K^-1 J^T before warm-start
        // realization and the regular MF-GS sweep.
        let directClosureStates = solveDirectClosuresCPU(unbiased: false)
        // Refactor unfactored closure blocks against the coupled Y and diag (matching Metal's
        // post-direct steel_prepare_closures pass).
        if !directClosureStates.isEmpty {
            prepareClosureFactors()
        }
        if options.closureWarmStart { transferClosureLoads(dt: dt, storing: false) }
        // Realize warm-started impulses in the velocity state so the first
        // GS residuals see them (PGS accumulates against the live v).
        start = DispatchTime.now().uptimeNanoseconds
        for w in 0..<model.worldCount {
            for i in 0..<rows[w].count where rows[w].lambda[i] != 0 {
                for slot in 0..<2 {
                    let width = Int(rows[w].blockWidth[i][slot])
                    guard width > 0 else { continue }
                    let start = Int(rows[w].blockStart[i][slot])
                    let offset = slot * blockDofs
                    let rb = i * rowStride + offset
                    for k in 0..<width {
                        vOut[start + k] += rows[w].Y[rb + k] * rows[w].lambda[i]
                    }
                }
            }
        }
        for w in 0..<model.worldCount {
            gsSolve(
                world: w, iterations: budget.positionIterations,
                closureIterationsPerIteration:
                    budget.closureIterationsPerIteration,
                unbiased: false, resetLambda: false, dt: dt)
        }
        applyDirectClosureReactionCPU(directClosureStates)
        for w in 0..<model.worldCount {
            for i in 0..<rows[w].count {
                positionLambdaSnapshot[w][i] = rows[w].lambda[i]
            }
        }
        now = DispatchTime.now().uptimeNanoseconds
        lastStageTimings.positionPGS = Double(now - start) * 1e-9
        // Persist converged contact impulses for next frame's warm start.
        for i in warmLambda.indices { warmLambda[i] = 0 }
        for w in 0..<model.worldCount {
            for i in 0..<rows[w].count {
                let id = rowIdentity[w][i]
                if id >= 0 { warmLambda[id] = rows[w].lambda[i] }
            }
        }

        // Scene fracture thresholds are forces/torques; closure lambdas are
        // impulses. Commit breakage at this explicit solve boundary so row
        // topology remains fixed within an iteration and CPU/Metal agree.
        if model.closureFracture.contains(where: \.isFinite) {
            let base =
                contactPairWarmCapacity
                * SteelWarmLayout.rowsPerPair
            let invDt = 1 / max(dt, Float.leastNonzeroMagnitude)
            for c in model.closureBodyA.indices where !closureBroken[c] {
                let threshold = model.closureFracture[c]
                guard threshold.isFinite else { continue }
                let id = base + c * 6
                var magnitudeSquared: Float = 0
                if model.closureFractureLinear[c] != 0 {
                    for axis in 0..<3 {
                        let force = warmLambda[id + axis] * closureRowScale[c * 6 + axis] * invDt
                        magnitudeSquared += force * force
                    }
                }
                if model.closureLockRotation[c] != 0 || model.closureHingeAxisA[c] != .zero
                    || (model.closureIsCable.indices.contains(c) && model.closureIsCable[c] != 0)
                    || model.closureArmature[c] > 0 || model.closureDamping[c] > 0
                {
                    for axis in 3..<6 {
                        let torque = warmLambda[id + axis] * closureRowScale[c * 6 + axis] * invDt
                        magnitudeSquared += torque * torque
                    }
                }
                if magnitudeSquared > threshold * threshold {
                    closureBroken[c] = true
                    for axis in 0..<6 { warmLambda[id + axis] = 0 }
                }
            }
        }

        // Fracture and position observables must see raw position impulses.
        if options.closureWarmStart { transferClosureLoads(dt: dt, storing: true) }

        let mayNeedImpactCompletion = rows.contains { r in
            (0..<r.count).contains {
                r.contactFlags[$0] & Self.contactImpact != 0
                    || ((r.type[$0] == .contact || r.type[$0] == .jointLimit)
                        && r.phi[$0] > SteelOptions.contactEndGapSlop)
            }
        }
        defer {
            if options.frictionModel.usesPersistentPatches {
                finishFrictionPatches(velocity: vOut, dt: dt)
            }
        }
        let needsVelocitySolve =
            budget.velocityIterations > 0
            || (mayNeedImpactCompletion && options.impactModel == .analyticTargets)
        if needsVelocitySolve {
            start = DispatchTime.now().uptimeNanoseconds
            vSnap = vOut
            computeVelocityPassRhs(dt: dt)
            let velocityActiveWorlds = (0..<model.worldCount).map { w in
                budget.velocityIterations > 0 || (0..<rows[w].count).contains(where: {
                    rows[w].contactFlags[$0] & Self.contactImpact != 0
                })
            }
            let velDirectStates = solveDirectClosuresCPU(
                unbiased: true, previousStates: directClosureStates, activeWorlds: velocityActiveWorlds)
            for w in 0..<model.worldCount {
                let worldImpact = (0..<rows[w].count).contains(where: {
                    rows[w].contactFlags[$0] & Self.contactImpact != 0
                })
                if budget.velocityIterations == 0 && !worldImpact { continue }
                let completion = min(
                    budget.positionIterations,
                    options.impactCompletionIterations ?? budget.positionIterations)
                gsSolve(
                    world: w,
                    iterations: max(
                        budget.velocityIterations,
                        worldImpact ? completion : 0),
                    closureIterationsPerIteration:
                        budget.closureIterationsPerIteration,
                    unbiased: true, resetLambda: false, dt: dt)
            }
            applyDirectClosureReactionCPU(velDirectStates)
            if options.contactWarmStart {
                for w in 0..<model.worldCount {
                    let r = rows[w]
                    for i in 0..<r.count where r.type[i] == .contact || r.type[i] == .friction {
                        let id = rowIdentity[w][i]
                        if id >= 0 { warmLambda[id] = r.lambda[i] }
                    }
                }
            }
            now = DispatchTime.now().uptimeNanoseconds
            lastStageTimings.velocityPGS = Double(now - start) * 1e-9
            // Integrate positions from the position-pass velocity; commit the
            // velocity-pass result as the final generalized velocity.
            start = now
            integrate(
                &state, positionVelocity: vSnap,
                finalVelocity: vOut, dt: dt)
            now = DispatchTime.now().uptimeNanoseconds
            lastStageTimings.integration = Double(now - start) * 1e-9
        } else {
            start = DispatchTime.now().uptimeNanoseconds
            integrate(&state, positionVelocity: vOut, finalVelocity: vOut, dt: dt)
            now = DispatchTime.now().uptimeNanoseconds
            lastStageTimings.integration = Double(now - start) * 1e-9
        }
        lastStageTimings.total = Double(now - timingStepStart) * 1e-9
    }
}

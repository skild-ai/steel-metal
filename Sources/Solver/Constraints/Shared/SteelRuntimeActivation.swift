// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Scene
import simd

/// Pre-allocated slot pool for zero-allocation runtime spawning and recycling of
/// articulation or body slots at 60+ FPS (Newton PR #6127 `TemplatePool`).
///
/// The pool tracks a fixed list of prebuilt slot indices (articulation or body indices)
/// using a LIFO free stack and an active flag array. Acquiring and releasing slots is O(1)
/// with zero heap allocations after initialization.
public struct SteelTemplatePool: Sendable {
    /// The underlying slot indices managed by this pool (e.g. articulation or body indices).
    public let slots: [Int]
    /// Maximum number of simultaneously active slots.
    public var capacity: Int { slots.count }
    /// Number of currently active slots.
    public private(set) var activeCount: Int = 0
    /// Number of currently available (free) slots.
    public var availableCount: Int { slots.count - activeCount }

    private var freeStack: [Int]
    private var slotActive: [Bool]
    private var slotLookup: [Int: Int]
    private var pendingPose: [Transform?]
    private var pendingTwist: [SteelBodyTwist?]

    /// Create a pool managing the given pre-allocated slot indices (all initially inactive).
    public init(slots: [Int]) {
        self.slots = slots
        // Push in reverse so first acquire pops slots[0].
        self.freeStack = Array((0..<slots.count).reversed())
        self.slotActive = Array(repeating: false, count: slots.count)
        var lookup: [Int: Int] = [:]
        lookup.reserveCapacity(slots.count)
        for (local, slot) in slots.enumerated() {
            precondition(lookup[slot] == nil, "SteelTemplatePool: duplicate slot index \(slot)")
            lookup[slot] = local
        }
        self.slotLookup = lookup
        self.pendingPose = Array(repeating: nil, count: slots.count)
        self.pendingTwist = Array(repeating: nil, count: slots.count)
    }

    /// Create a pool managing a contiguous range of slot indices (all initially inactive).
    public init(range: Range<Int>) {
        self.init(slots: Array(range))
    }

    /// Active mask aligned with `slots`.
    public var activeMask: [Bool] { slotActive }

    /// Whether the given pool slot (by external slot index) is currently active.
    public func isActive(slot: Int) -> Bool {
        guard let local = slotLookup[slot] else { return false }
        return slotActive[local]
    }

    /// Last pose passed to `acquire(pose:twist:)` for `slot`, if any.
    public func pose(for slot: Int) -> Transform? {
        guard let local = slotLookup[slot] else { return nil }
        return pendingPose[local]
    }

    /// Last twist passed to `acquire(pose:twist:)` for `slot`, if any.
    public func twist(for slot: Int) -> SteelBodyTwist? {
        guard let local = slotLookup[slot] else { return nil }
        return pendingTwist[local]
    }

    /// Acquire a free slot in O(1) without heap allocation.
    /// Returns the external slot index (e.g. articulation/body index), or `nil` if the pool is exhausted.
    @discardableResult
    public mutating func acquire(
        pose: Transform? = nil,
        twist: SteelBodyTwist? = nil
    ) -> Int? {
        guard let local = freeStack.popLast() else { return nil }
        slotActive[local] = true
        pendingPose[local] = pose
        pendingTwist[local] = twist
        activeCount += 1
        return slots[local]
    }

    /// Release a previously acquired slot back into the pool in O(1) without heap allocation.
    /// Releasing an already-inactive or unknown slot is a no-op.
    @discardableResult
    public mutating func release(slot: Int) -> Bool {
        guard let local = slotLookup[slot], slotActive[local] else { return false }
        slotActive[local] = false
        pendingPose[local] = nil
        pendingTwist[local] = nil
        activeCount -= 1
        freeStack.append(local)
        return true
    }

    /// Release all active slots back to the pool in O(capacity).
    public mutating func releaseAll() {
        freeStack.removeAll(keepingCapacity: true)
        for local in stride(from: slots.count - 1, through: 0, by: -1) {
            slotActive[local] = false
            pendingPose[local] = nil
            pendingTwist[local] = nil
            freeStack.append(local)
        }
        activeCount = 0
    }

    /// Write `pose` and `twist` into a free-root articulation's coordinates and velocities in `state`.
    public static func applyFreeRoot(
        articulation art: Int,
        pose: Transform,
        twist: SteelBodyTwist = SteelBodyTwist(linear: .zero, angular: .zero),
        to state: inout SteelState,
        model: SteelModel
    ) {
        precondition((0..<model.articulationCount).contains(art), "articulation index out of range")
        let j = Int(model.articulationJointStart[art])
        precondition(
            model.jointType[j] == SteelJointType.free.rawValue,
            "applyFreeRoot requires a free-root articulation")
        let cs = Int(model.jointQStart[j])
        let ds = Int(model.jointQdStart[j])
        let q = pose.rotation.normalized
        state.q[cs] = pose.position.x
        state.q[cs + 1] = pose.position.y
        state.q[cs + 2] = pose.position.z
        state.q[cs + 3] = q.imag.x
        state.q[cs + 4] = q.imag.y
        state.q[cs + 5] = q.imag.z
        state.q[cs + 6] = q.real
        state.qd[ds] = twist.linear.x
        state.qd[ds + 1] = twist.linear.y
        state.qd[ds + 2] = twist.linear.z
        state.qd[ds + 3] = twist.angular.x
        state.qd[ds + 4] = twist.angular.y
        state.qd[ds + 5] = twist.angular.z
    }
}

// MARK: - SteelCPUSolver Runtime Activation

extension SteelCPUSolver {
    private func validateRuntimeActivitySupported() throws {
        if !model.closureBodyA.isEmpty {
            throw SteelConfigurationError.unsupported(
                "runtime articulation/body activation is not supported on models with loop closures")
        }
        if !model.mimicConstraints.isEmpty {
            throw SteelConfigurationError.unsupported(
                "runtime articulation/body activation is not supported on models with mimic constraints")
        }
    }

    /// Activate or deactivate articulations at runtime without rebuilding topology.
    /// Inactive articulations skip broadphase/narrowphase, FK/ID/factorization/solve,
    /// and integration (pose frozen, velocity zeroed).
    public func setArticulationActivity(_ active: [Bool]) throws {
        try validateRuntimeActivitySupported()
        precondition(
            active.count == model.articulationCount,
            "setArticulationActivity requires one Bool per articulation (\(model.articulationCount)), got \(active.count)")
        var changedBodies = Set<Int>()
        var changedWorlds = Set<Int>()
        for art in 0..<model.articulationCount {
            let want = active[art]
            let prev = articulationActive[art]
            articulationActive[art] = want
            let jStart = Int(model.articulationJointStart[art])
            let jEnd = Int(model.articulationJointStart[art + 1])
            for j in jStart..<jEnd {
                let child = Int(model.jointChild[j])
                if bodyActive[child] != want {
                    bodyActive[child] = want
                    changedBodies.insert(child)
                }
            }
            if prev != want {
                changedWorlds.insert(Int(model.articulationWorld[art]))
                if !carriedValid.isEmpty {
                    carriedValid[art] = false
                }
            }
        }
        finishActivityChange(changedBodies: changedBodies, changedWorlds: changedWorlds)
    }

    /// Activate or deactivate a single articulation at runtime.
    public func setArticulationActive(_ index: Int, active: Bool) throws {
        try validateRuntimeActivitySupported()
        precondition(
            (0..<model.articulationCount).contains(index),
            "articulation index \(index) out of range 0..<\(model.articulationCount)")
        var changedBodies = Set<Int>()
        var changedWorlds = Set<Int>()
        let prev = articulationActive[index]
        articulationActive[index] = active
        let jStart = Int(model.articulationJointStart[index])
        let jEnd = Int(model.articulationJointStart[index + 1])
        for j in jStart..<jEnd {
            let child = Int(model.jointChild[j])
            if bodyActive[child] != active {
                bodyActive[child] = active
                changedBodies.insert(child)
            }
        }
        if prev != active {
            changedWorlds.insert(Int(model.articulationWorld[index]))
            if !carriedValid.isEmpty {
                carriedValid[index] = false
            }
        }
        finishActivityChange(changedBodies: changedBodies, changedWorlds: changedWorlds)
    }

    /// Activate or deactivate a single standalone free body at runtime.
    /// Throws `SteelConfigurationError.unsupported` if `body` belongs to a multi-link
    /// or non-free articulation; use `setArticulationActive(_:active:)` for articulated links.
    public func setBodyActive(_ body: Int, active: Bool) throws {
        try validateRuntimeActivitySupported()
        precondition(
            (0..<model.bodyCount).contains(body),
            "body index \(body) out of range 0..<\(model.bodyCount)")
        let joint = jointOfBody(body)
        let art = Int(model.jointArticulation[joint])
        let jStart = Int(model.articulationJointStart[art])
        let jEnd = Int(model.articulationJointStart[art + 1])
        guard jEnd - jStart == 1, model.jointType[jStart] == SteelJointType.free.rawValue else {
            throw SteelConfigurationError.unsupported(
                "setBodyActive only supports standalone free bodies; use setArticulationActive for articulated links")
        }
        let prevBody = bodyActive[body]
        bodyActive[body] = active
        let prevArt = articulationActive[art]
        articulationActive[art] = active
        var changedBodies = Set<Int>()
        var changedWorlds = Set<Int>()
        if prevBody != active { changedBodies.insert(body) }
        if prevArt != active {
            changedWorlds.insert(Int(model.articulationWorld[art]))
            if !carriedValid.isEmpty {
                carriedValid[art] = false
            }
        }
        finishActivityChange(changedBodies: changedBodies, changedWorlds: changedWorlds)
    }

    private func finishActivityChange(changedBodies: Set<Int>, changedWorlds: Set<Int>) {
        guard !changedBodies.isEmpty || !changedWorlds.isEmpty else { return }
        if !changedWorlds.isEmpty {
            invalidateMassMatrix(worlds: changedWorlds)
        }
        guard !changedBodies.isEmpty else { return }
        // Clear stale built-in pair warm starts and feature slots for affected bodies.
        for pair in 0..<pairBodyA.count {
            let a = Int(pairBodyA[pair])
            let b = Int(pairBodyB[pair])
            if changedBodies.contains(a) || (b >= 0 && changedBodies.contains(b)) {
                nativeFeatureSlots[pair] = SteelContactFeatureSlots()
                let base = pair * SteelWarmLayout.rowsPerPair
                for k in 0..<SteelWarmLayout.rowsPerPair where base + k < warmLambda.count {
                    warmLambda[base + k] = 0
                }
                if !warmContactNormals.isEmpty {
                    let nBase = pair * SteelWarmLayout.contactsPerPair
                    for k in 0..<SteelWarmLayout.contactsPerPair where nBase + k < warmContactNormals.count {
                        warmContactNormals[nBase + k] = .zero
                    }
                }
            }
        }
        // Clear stale external pair warm starts involving affected bodies.
        if !externalPairIdentity.isEmpty && !model.contactBodyOfShape.isEmpty {
            let bodiesPerWorld = model.contactBodyOfShapeIsGlobal ? 0 : model.bodyCount / max(model.worldCount, 1)
            let bodyOfShape = model.contactBodyOfShape
            func shapeTouches(_ shape: Int32, world: Int) -> Bool {
                let s = Int(shape)
                guard s >= 0, bodyOfShape.indices.contains(s) else { return false }
                let local = bodyOfShape[s]
                return local >= 0 && changedBodies.contains(Int(local) + world * bodiesPerWorld)
            }
            for (key, id) in externalPairIdentity {
                let w = Int(key.world)
                if shapeTouches(key.shapeA, world: w) || shapeTouches(key.shapeB, world: w) {
                    let base = id * SteelWarmLayout.rowsPerPair
                    for k in 0..<SteelWarmLayout.rowsPerPair where base + k < warmLambda.count {
                        warmLambda[base + k] = 0
                    }
                    if id < externalFeatureSlots.count {
                        externalFeatureSlots[id] = SteelContactFeatureSlots()
                    }
                }
            }
        }
        // Clear friction patch history involving affected bodies.
        if !frictionPatchHistory.isEmpty {
            frictionPatchHistory = frictionPatchHistory.filter { key, _ in
                !changedBodies.contains(Int(key.bodyA)) && !changedBodies.contains(Int(key.bodyB))
            }
        }
    }
}

// MARK: - SteelMetalSolver Runtime Activation

extension SteelMetalSolver {
    private func validateRuntimeActivitySupported() throws {
        if !model.closureBodyA.isEmpty {
            throw SteelConfigurationError.unsupported(
                "runtime articulation/body activation is not supported on models with loop closures")
        }
        if !model.mimicConstraints.isEmpty {
            throw SteelConfigurationError.unsupported(
                "runtime articulation/body activation is not supported on models with mimic constraints")
        }
    }

    /// Activate or deactivate articulations at runtime without rebuilding Metal pipelines
    /// or resizing GPU buffers. Inactive articulations skip broadphase/narrowphase,
    /// FK/factorization/solve, and integration (pose frozen, velocity zeroed).
    public func setArticulationActivity(_ active: [Bool]) throws {
        try validateRuntimeActivitySupported()
        precondition(
            active.count == model.articulationCount,
            "setArticulationActivity requires one Bool per articulation (\(model.articulationCount)), got \(active.count)")
        var changedArts: [Int] = []
        var changedBodies = Set<Int>()
        for art in 0..<model.articulationCount {
            let want = active[art]
            if articulationActive[art] != want {
                articulationActive[art] = want
                changedArts.append(art)
            }
            let jStart = Int(model.articulationJointStart[art])
            let jEnd = Int(model.articulationJointStart[art + 1])
            for j in jStart..<jEnd {
                let child = Int(model.jointChild[j])
                if bodyActive[child] != want {
                    bodyActive[child] = want
                    changedBodies.insert(child)
                }
            }
        }
        syncRuntimeActivityToGPU(changedArts: changedArts, changedBodies: changedBodies)
    }

    /// Activate or deactivate a single articulation at runtime.
    public func setArticulationActive(_ index: Int, active: Bool) throws {
        try validateRuntimeActivitySupported()
        precondition(
            (0..<model.articulationCount).contains(index),
            "articulation index \(index) out of range 0..<\(model.articulationCount)")
        var changedArts: [Int] = []
        var changedBodies = Set<Int>()
        if articulationActive[index] != active {
            articulationActive[index] = active
            changedArts.append(index)
        }
        let jStart = Int(model.articulationJointStart[index])
        let jEnd = Int(model.articulationJointStart[index + 1])
        for j in jStart..<jEnd {
            let child = Int(model.jointChild[j])
            if bodyActive[child] != active {
                bodyActive[child] = active
                changedBodies.insert(child)
            }
        }
        syncRuntimeActivityToGPU(changedArts: changedArts, changedBodies: changedBodies)
    }

    /// Activate or deactivate a single standalone free body at runtime.
    /// Throws `SteelConfigurationError.unsupported` if `body` belongs to a multi-link
    /// or non-free articulation; use `setArticulationActive(_:active:)` for articulated links.
    public func setBodyActive(_ body: Int, active: Bool) throws {
        try validateRuntimeActivitySupported()
        precondition(
            (0..<model.bodyCount).contains(body),
            "body index \(body) out of range 0..<\(model.bodyCount)")
        var art = -1
        for j in 0..<model.jointCount where Int(model.jointChild[j]) == body {
            art = Int(model.jointArticulation[j])
            break
        }
        guard art >= 0 else {
            throw SteelConfigurationError.unsupported(
                "setBodyActive only supports standalone free bodies; use setArticulationActive for articulated links")
        }
        let jStart = Int(model.articulationJointStart[art])
        let jEnd = Int(model.articulationJointStart[art + 1])
        guard jEnd - jStart == 1, model.jointType[jStart] == SteelJointType.free.rawValue else {
            throw SteelConfigurationError.unsupported(
                "setBodyActive only supports standalone free bodies; use setArticulationActive for articulated links")
        }
        var changedBodies = Set<Int>()
        if bodyActive[body] != active {
            bodyActive[body] = active
            changedBodies.insert(body)
        }
        var changedArts: [Int] = []
        if articulationActive[art] != active {
            articulationActive[art] = active
            changedArts.append(art)
        }
        syncRuntimeActivityToGPU(changedArts: changedArts, changedBodies: changedBodies)
    }

    private func syncRuntimeActivityToGPU(changedArts: [Int], changedBodies: Set<Int>) {
        guard !changedArts.isEmpty || !changedBodies.isEmpty else { return }
        // 1. Update per-body active mask buffer.
        let bodyPtr = bBodyActive.contents().assumingMemoryBound(to: UInt32.self)
        for body in changedBodies {
            bodyPtr[body] = bodyActive[body] ? 1 : 0
        }
        // 2. Update articulation sleep/inactive flags, zero deactivated velocities, wake sleeping
        //    neighbors on deactivation, and sync articulationOrder bit 31 / artOrigin.w.
        if !changedArts.isEmpty {
            let asleepPtr = bArtAsleep.contents().assumingMemoryBound(to: UInt32.self)
            let sleepStatePtr = bSleepState.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
            let quietPoses = bSleepQuietPose.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            let originPtr = bArtOrigin.contents().assumingMemoryBound(to: SIMD4<Float>.self)
            let qdPtr = bQd.storageMode != .private ? bQd.contents().assumingMemoryBound(to: Float.self) : nil
            let qdWorkPtr = bQdWork.storageMode != .private ? bQdWork.contents().assumingMemoryBound(to: Float.self) : nil
            let vHatPtr = bVHat.storageMode != .private ? bVHat.contents().assumingMemoryBound(to: Float.self) : nil
            let vOutPtr = bVOut.storageMode != .private ? bVOut.contents().assumingMemoryBound(to: Float.self) : nil
            var deactivatedWorlds = Set<Int>()
            for art in changedArts {
                let active = articulationActive[art]
                if active {
                    // Clean wake: clear sleep flag and reset quiet age/poses.
                    asleepPtr[art] = 0
                    sleepStatePtr[art].x = 0
                    sleepStatePtr[art].y = options.sleepEnabled ? max(sleepStatePtr[art].y, 8) : 0
                    originPtr[art].w = 0
                    for j in Int(model.articulationJointStart[art])..<Int(model.articulationJointStart[art + 1]) {
                        quietPoses[2 * Int(model.jointChild[j])] = .zero
                    }
                } else {
                    // Keep inactive state out of bArtAsleep so snapshots and sleep queries never
                    // misclassify inactive articulations as asleep.
                    asleepPtr[art] = 0
                    sleepStatePtr[art].x = 0
                    originPtr[art].w = -1
                    deactivatedWorlds.insert(Int(model.articulationWorld[art]))
                    // Immediately zero velocity of deactivated articulation DOFs.
                    let ds = Int(model.articulationDofStart[art])
                    let de = Int(model.articulationDofStart[art + 1])
                    for d in ds..<de {
                        qdPtr?[d] = 0
                        qdWorkPtr?[d] = 0
                        vHatPtr?[d] = 0
                        vOutPtr?[d] = 0
                    }
                }
            }
            // Wake sleeping active articulations in any world where a support may have been deactivated.
            if !deactivatedWorlds.isEmpty {
                for art in 0..<model.articulationCount {
                    guard articulationActive[art],
                          deactivatedWorlds.contains(Int(model.articulationWorld[art])) else { continue }
                    asleepPtr[art] = 0
                    sleepStatePtr[art].x = 0
                    sleepStatePtr[art].y = options.sleepEnabled ? max(sleepStatePtr[art].y, 8) : 0
                    for j in Int(model.articulationJointStart[art])..<Int(model.articulationJointStart[art + 1]) {
                        quietPoses[2 * Int(model.jointChild[j])] = .zero
                    }
                }
            }
            // Sync bit 31 on articulationOrder (and groupedMassFactorArticulations if present).
            if let orderBuf = bModel["articulationOrder"] {
                let orderPtr = orderBuf.contents().assumingMemoryBound(to: UInt32.self)
                for i in 0..<model.articulationCount {
                    let art = Int(orderPtr[i] & 0x7fff_ffff)
                    orderPtr[i] = articulationActive[art] ? UInt32(art) : (UInt32(art) | 0x8000_0000)
                }
            }
            if let groupedBuf = bModel["groupedMassFactorArticulations"] {
                let count = groupedBuf.length / MemoryLayout<UInt32>.stride
                let ptr = groupedBuf.contents().assumingMemoryBound(to: UInt32.self)
                for i in 0..<count {
                    let art = Int(ptr[i] & 0x7fff_ffff)
                    if art < articulationActive.count {
                        ptr[i] = articulationActive[art] ? UInt32(art) : (UInt32(art) | 0x8000_0000)
                    }
                }
            }
            invalidateMassMatrix()
            if let rodTree {
                let affectedWorlds = Set(changedArts.map { Int(model.articulationWorld[$0]) })
                for w in affectedWorlds {
                    rodTree.resetWarmStart(world: w)
                }
            }
        }
        // 3. Clear stale warm-start & friction patch history across all pair sources
        //    (built-in, external, resident, compound, private/sparse) for pairs touching changed bodies.
        if !changedBodies.isEmpty {
            invalidateContactHistory(bodies: changedBodies)
        }
    }
}

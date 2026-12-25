// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Metal
import Scene
import simd

/// Runtime grasp slots: world-anchored weld closures whose held body and
/// target frame are written between substeps.
///
/// A robot hand that is prescribed rather than simulated has no body in the
/// reduced-coordinate model, so a palm-relative hold is exactly a hold to a
/// moving world frame: the host evaluates the palm's commanded pose and sets
/// the target. Slots are reserved before the solver is built so the row
/// budget, closure schedule and warm-start layout stay immutable; an
/// unassigned slot is marked broken and reserves no rows.
extension SteelModel {
    /// Reserve `count` grasp closures. Slots are compiled released, so they
    /// constrain nothing until the host binds one. Every slot is bound to
    /// `placeholder` at compile time; binding retargets it.
    public mutating func reserveGraspSlots(
        _ count: Int, placeholder: Int
    )
        -> Range<Int>
    {
        precondition(count >= 0, "grasp slot count must be non-negative")
        precondition(
            worldCount == 1,
            "runtime grasp slots are single-world")
        precondition(
            placeholder >= 0 && placeholder < bodyCount,
            "placeholder body out of range")
        let first = closureBodyA.count
        for _ in 0..<count {
            closureBodyA.append(-1)
            closureBodyB.append(Int32(placeholder))
            closureRA.append(.zero)
            closureRB.append(.zero)
            closureRestRotation.append(Quat(real: 1, imag: .zero))
            closureLockRotation.append(1)
            closureEnabled.append(true)
            closureHingeAxisA.append(.zero)
            closureHingeAxisB.append(.zero)
            closureArmature.append(0)
            closureDamping.append(0)
            // A finite threshold makes the slot suppressible; the value is far
            // above any grasp wrench, so only the host ever disables it.
            closureFracture.append(.greatestFiniteMagnitude / 4)
            closureFractureLinear.append(0)
            closureStartsReleased.append(1)
        }
        closureWorldStart = [0, Int32(closureBodyA.count)]
        return first..<closureBodyA.count
    }
}

extension SteelMetalSolver {
    private func closureWord(_ slot: Int, _ word: Int) -> Int {
        precondition(
            slot >= 0
                && (slot + 1) * closureRecordWords
                    <= bModel["closures"]!.length / 16,
            "grasp slot out of range")
        return slot * closureRecordWords + word
    }

    /// Impulse history of one closure's six rows. Retargeting a slot must not
    /// warm-start the new hold with the previous body's impulses.
    func clearClosureHistory(_ slot: Int) {
        let base = warmPairCapacity * SteelWarmLayout.rowsPerPair + slot * 6
        let warm = bWarmStore.contents().assumingMemoryBound(to: Float.self)
        let capacity = bWarmStore.length / MemoryLayout<Float>.stride
        guard base + 6 <= capacity else { return }
        for row in 0..<6 { warm[base + row] = 0 }
    }

    /// Hold `body` so that its `localAnchor` coincides with `worldAnchor` and
    /// its orientation matches `restRotation`, both in world coordinates.
    /// Call between steps; the caller owns the commanded target each substep.
    public func setGrasp(
        slot: Int, body: Int, localAnchor: F3 = .zero,
        worldAnchor: F3, restRotation: Quat
    ) {
        setCoupling(
            slot: slot, parent: -1, body: body,
            parentAnchor: worldAnchor, localAnchor: localAnchor,
            restRotation: restRotation)
    }

    /// Velocity the hold's target frame is moving at, as the velocity of the
    /// held body relative to its parent in world axes. Without it the rows
    /// only chase the position error, which a Baumgarte recovery clamp limits
    /// to about a metre or radian per second however fast the hand moves.
    private func wakeClosureSlot(_ slot: Int) {
        let meta = bModel["closures"]!.contents()
            .assumingMemoryBound(to: SIMD4<Int32>.self)
        let header = meta[closureWord(slot, 0)]
        var bodies: [Int] = []
        if header.x >= 0 { bodies.append(Int(header.x)) }
        if header.y >= 0 { bodies.append(Int(header.y)) }
        if !bodies.isEmpty { wake(bodies: bodies) }
    }

    public func setGraspTargetVelocity(
        slot: Int, linear: F3 = .zero,
        angular: F3 = .zero
    ) {
        let words = bModel["closures"]!.contents()
            .assumingMemoryBound(to: SIMD4<Float>.self)
        words[closureWord(slot, 5)] = SIMD4(linear, words[closureWord(slot, 5)].w)
        words[closureWord(slot, 6)] = SIMD4(angular, 0)
        if linear != .zero || angular != .zero { wakeClosureSlot(slot) }
    }

    /// Weld `body` to `parent` (or to the world when `parent` is negative)
    /// with the given anchors and relative orientation. A parented coupling
    /// carries load both ways, so a screwed-on lid rests on its jar.
    public func setCoupling(
        slot: Int, parent: Int, body: Int,
        parentAnchor: F3, localAnchor: F3 = .zero,
        restRotation: Quat
    ) {
        precondition(body >= 0 && body < model.bodyCount, "coupled body out of range")
        precondition(parent < model.bodyCount, "coupling parent out of range")
        let words = bModel["closures"]!.contents()
            .assumingMemoryBound(to: SIMD4<Float>.self)
        let meta = bModel["closures"]!.contents()
            .assumingMemoryBound(to: SIMD4<Int32>.self)
        var header = meta[closureWord(slot, 0)]
        let prevParent = Int(header.x), prevBody = Int(header.y)
        let retarget = header.y != Int32(body) || header.x != Int32(parent)
        header.x = Int32(parent < 0 ? -1 : parent)
        header.y = Int32(body)
        header.z = 1  // weld: six rows
        meta[closureWord(slot, 0)] = header
        words[closureWord(slot, 1)] = SIMD4(parentAnchor, 0)
        words[closureWord(slot, 2)] = SIMD4(localAnchor, 0)
        words[closureWord(slot, 3)] = restRotation.normalized.vector
        var fracture = words[closureWord(slot, 4)]
        if retarget || fracture.z != 0 { clearClosureHistory(slot) }
        fracture.z = 0  // active
        words[closureWord(slot, 4)] = fracture
        words[closureWord(slot, 5)] = SIMD4(0, 0, 0, words[closureWord(slot, 5)].w)
        words[closureWord(slot, 6)] = .zero
        var toWake = [body]
        if parent >= 0 { toWake.append(parent) }
        if prevBody >= 0 { toWake.append(prevBody) }
        if prevParent >= 0 { toWake.append(prevParent) }
        wake(bodies: toWake)
    }

    /// Move an active hold's target without disturbing its impulse history.
    public func updateGrasp(slot: Int, worldAnchor: F3, restRotation: Quat) {
        let words = bModel["closures"]!.contents()
            .assumingMemoryBound(to: SIMD4<Float>.self)
        words[closureWord(slot, 1)] = SIMD4(worldAnchor, 0)
        words[closureWord(slot, 3)] = restRotation.normalized.vector
        wakeClosureSlot(slot)
    }

    /// Release the hold. The body keeps the pose and velocity it had.
    public func releaseGrasp(slot: Int) {
        let words = bModel["closures"]!.contents()
            .assumingMemoryBound(to: SIMD4<Float>.self)
        var fracture = words[closureWord(slot, 4)]
        guard fracture.z == 0 else { return }
        fracture.z = 1
        words[closureWord(slot, 4)] = fracture
        clearClosureHistory(slot)
        wakeClosureSlot(slot)
    }

    public func graspIsActive(slot: Int) -> Bool {
        let words = bModel["closures"]!.contents()
            .assumingMemoryBound(to: SIMD4<Float>.self)
        return words[closureWord(slot, 4)].z == 0
    }

    /// Whether any live closure record currently constrains `body` or can rearm onto it on history
    /// reset (authored closures restore `fracture.z` from `targetLinear.w == 0`). Iterates the
    /// model's closure count so the empty-model dummy record is never inspected.
    func liveClosurePreventsTurn(of body: Int32) -> Bool {
        guard !model.closureBodyA.isEmpty else { return false }
        let meta = bModel["closures"]!.contents()
            .assumingMemoryBound(to: SIMD4<Int32>.self)
        let words = bModel["closures"]!.contents()
            .assumingMemoryBound(to: SIMD4<Float>.self)
        for c in model.closureBodyA.indices {
            let base = closureWord(c, 0)
            let header = meta[base]
            guard header.x == body || header.y == body else { continue }
            guard words[base + 7].w == 0 else { continue }
            let fracture = words[base + 4]
            if fracture.x < 0 || fracture.z == 0 || words[base + 5].w == 0 {
                return true
            }
        }
        return false
    }
}

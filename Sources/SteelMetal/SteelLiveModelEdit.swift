// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

import Darwin
import SteelCore
import simd

/// One authored collider may expand into several ordered narrow-phase leaves.
package struct SteelEditedCollider {
    let source: Int
    package let leaves: [Int]

    package init<Owner: BinaryInteger>(body: Int, slot: Int, owners: [Owner], sources: [Int]) throws {
        var seen: Set<Int> = [], selected: Int?, result: [Int] = []
        for leaf in owners.indices where Int(owners[leaf]) == body {
            let id = sources.indices.contains(leaf) ? sources[leaf] : leaf
            if seen.insert(id).inserted && seen.count - 1 == slot { selected = id }
            if id == selected { result.append(leaf) }
        }
        guard let selected else { throw SteelConfigurationError.unsupported("collider slot outside the body") }
        source = selected
        leaves = result
    }
}

/// Match in authored shape identity space even when a cache stores collision leaves.
struct SteelEditedContactHistory {
    let source: Int?

    func affects(_ a: Int, _ b: Int, sources: [Int] = []) -> Bool {
        guard let source else { return true }
        func authored(_ shape: Int) -> Int { sources.indices.contains(shape) ? sources[shape] : shape }
        return authored(a) == source || authored(b) == source
    }
}

/// Most contact tables reserve far more slots than any one scene uses. Test
/// contiguous keys in blocks so a live edit only decodes blocks with history.
func forEachOccupiedContactSlot(_ keys: UnsafePointer<UInt32>, count: Int, visit: (Int, UInt32) -> Void) {
    let empty = SIMD64<UInt32>.zero
    withUnsafeBytes(of: empty) { zeros in
        var start = 0
        while start < count {
            let end = min(start + SIMD64<UInt32>.scalarCount, count)
            if memcmp(keys + start, zeros.baseAddress!, (end - start) * MemoryLayout<UInt32>.stride) != 0 {
                for slot in start..<end {
                    let key = keys[slot]
                    if key != 0 { visit(slot, key) }
                }
            }
            start = end
        }
    }
}

/// Dependencies of a live edit, independent of the contact solver or its storage layout.
enum SteelLiveModelEdit {
    case inertia, frames
    case joint(SteelJointDOFUpdate)
    case material(Int)

    var contactHistory: SteelEditedContactHistory? {
        switch self {
        case .frames: return nil
        case .joint(let update) where update.armature == nil: return nil
        case .material(let source): return .init(source: source)
        case .inertia, .joint: return .init(source: nil)
        }
    }

    func finish(refreshMass: () -> Void, invalidate: (SteelEditedContactHistory) -> Void, wake: () -> Void) {
        switch self {
        case .joint, .frames, .inertia: refreshMass()
        case .material: break
        }
        if let contactHistory { invalidate(contactHistory) }
        wake()
    }
}

extension ColoredPackedScene {
    func editedCollider(body: Int, slot: Int) throws -> SteelEditedCollider {
        try SteelEditedCollider(body: body, slot: slot, owners: shapeBodies, sources: contactShapeSources)
    }
}

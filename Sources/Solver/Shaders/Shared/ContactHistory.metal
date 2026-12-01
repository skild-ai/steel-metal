// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// A feature belongs to its ordered source shape pair. History is per world.
// Producers may use any 32-bit feature label, including zero and all ones.
struct ContactIdentity {
    int2 shapes;
    uint feature;
    static bool matches_pair(int2 a, int2 b) { return all(a == b); }
    static bool matches_feature(uint a, uint b) { return a == b; }
    bool matches(ContactIdentity other) const {
        return matches_pair(shapes, other.shapes) && matches_feature(feature, other.feature);
    }
};

// Existing features claim their old slots before newcomers take the first
// empty or evictable slot. Used by primitive and general pair manifolds.
struct FeatureSlotChanges { uint active, added, evicted; };
template <typename Inputs, typename Previous, typename Slots>
inline FeatureSlotChanges assign_feature_slots(Inputs features, Previous previous, Slots slots,
                                               uint count, uint occupied) {
    FeatureSlotChanges changes = {};
    for (uint i = 0; i < count; ++i) {
        slots[i] = -1;
        for (uint k = 0; k < 8; ++k) {
            if ((occupied & (1u << k)) && ContactIdentity::matches_feature(uint(previous[k]), uint(features[i]))) {
                slots[i] = int(k);
                changes.active |= 1u << k;
                break;
            }
        }
    }
    for (uint i = 0; i < count; ++i) {
        if (slots[i] >= 0) continue;
        const uint unused = ~(changes.active | occupied) & 255u;
        const uint k = ctz(unused ? unused : ~changes.active & 255u);
        slots[i] = int(k);
        changes.active |= 1u << k;
        changes.added |= 1u << k;
    }
    changes.evicted = changes.added & occupied;
    return changes;
}

// Hash slots contain one-based row numbers. A generation's full identities
// are immutable before its slots are claimed. An equal bucket or hash alone
// never transfers an impulse to a different pair or feature.
struct ContactHistoryTable {
    device atomic_uint* slots;
    device atomic_uint* identities;
    uint capacity, rows;

    ContactIdentity identity(uint generation, uint row) const {
        const uint at = 3u * (generation * rows + row);
        return ContactIdentity{int2(read(identities + at), read(identities + at + 1u)), read(identities + at + 2u)};
    }
    void identify(uint generation, uint row, ContactIdentity id) const {
        const uint at = 3u * (generation * rows + row);
        atomic_store_explicit(identities + at, uint(id.shapes.x), memory_order_relaxed);
        atomic_store_explicit(identities + at + 1u, uint(id.shapes.y), memory_order_relaxed);
        atomic_store_explicit(identities + at + 2u, id.feature, memory_order_relaxed);
    }
    uint find(uint generation, ContactIdentity id) const {
        uint h = id.feature % capacity;
        for (uint probe = 0; probe < capacity; ++probe) {
            const uint entry = read(slots + generation * capacity + h);
            if (!entry) break;
            if (identity(generation, entry - 1u).matches(id)) return h;
            h = (h + 1u) % capacity;
        }
        return capacity;
    }
    uint claim(uint generation, uint row) const {
        const ContactIdentity id = identity(generation, row);
        uint h = id.feature % capacity;
        for (uint probe = 0; probe < capacity; ++probe) {
            uint entry = 0u;
            if (atomic_compare_exchange_weak_explicit(slots + generation * capacity + h, &entry, row + 1u,
                                                      memory_order_relaxed, memory_order_relaxed)) return h;
            if (entry == 0u) { --probe; continue; }
            if (identity(generation, entry - 1u).matches(id)) return h;
            h = (h + 1u) % capacity;
        }
        return capacity;
    }
private:
    static uint read(device atomic_uint* p) { return atomic_load_explicit(p, memory_order_relaxed); }
};

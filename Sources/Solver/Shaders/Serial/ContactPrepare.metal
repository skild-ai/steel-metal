// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// All addresses are bounded by immutable world/pair capacity. The scatter is
// linear in producer pairs; sorting and persistence touch only one world's list.
// Whole-stream capacity loss has no world attribution. Explicit family budgets
// retain the valid prefix while latching this bit for every world and the global slot.
inline void validate_contact_header(const device uint* header, uint capacity, device atomic_uint* errors) {
    uint bits = 0;
    if ((header[2] & ~12u) != 0 || header[0] > capacity || header[1] < header[0]) bits |= 1u;
    if ((header[2] & 12u) != 0 || header[1] > capacity) bits |= 16u;
    if (bits) atomic_fetch_or_explicit(errors, bits, memory_order_relaxed);
}
struct PrepareParams {
    uint worlds, capacity, sourceCapacity, shapes, bodiesPerWorld, hashCapacity;
};
// The solver works on eight-contact blocks. The producer owns the witnesses;
// only the metadata is expanded. A block keeps its original shape IDs for
// body lookup and a separate key for its warm-start history.
kernel void contact_page_metadata(constant uint4& layout [[buffer(0)]],
                                  const device uint* header [[buffer(1)]],
                                  const device uint* counts [[buffer(2)]],
                                  const device int2* shapes [[buffer(3)]],
                                  const device int* worlds [[buffer(4)]],
                                  const device int* features [[buffer(5)]],
                                  device uint* pageHeader [[buffer(6)]],
                                  device uint* pageCounts [[buffer(7)]],
                                  device int2* pageShapes [[buffer(8)]],
                                  device int* pageWorlds [[buffer(9)]],
                                  device int2* historyKeys [[buffer(10)]],
                                  device atomic_uint* errors [[buffer(11)]],
                                  const device uint* extraStarts [[buffer(12)]],
                                  uint pair [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]],
                                  uint width [[threads_per_threadgroup]]) {
    const uint capacity = layout.x, pages = layout.y, shapeCount = layout.z;
    const bool packed = layout.w != 0u;
    const bool invalidArena = packed && ((header[2] & 16u) != 0u
        || header[3] > layout.w || header[3] % 8u != 0u);
    const uint extraRows = packed ? min(header[3], layout.w) : 0u;
    if (pair == 0 && lane == 0) {
        validate_contact_header(header, capacity, errors);
        if (invalidArena) atomic_fetch_or_explicit(errors, 2u, memory_order_relaxed);
        pageHeader[0] = invalidArena ? 0u : packed ? capacity + extraRows / 8u : min(header[0], capacity) * pages;
        pageHeader[1] = packed ? pageHeader[0] : min(header[1], capacity) * pages;
        pageHeader[2] = header[2];
        pageHeader[3] = 0;
    }
    if (invalidArena) return;
    if (pair >= min(header[0], capacity)) {
        if (packed && lane == 0) pageCounts[pair] = 0u;
        return;
    }
    const uint count = counts[pair], stride = pages * 8u;
    const uint extra = packed && count > 8u ? extraStarts[pair] : 0u;
    const uint required = count > 8u ? count - 8u : 0u;
    const bool invalid = count > stride
        || (packed && (extra % 8u != 0u || extra > extraRows || required > extraRows - extra));
    if (invalid && lane == 0) atomic_fetch_or_explicit(errors, 2u, memory_order_relaxed);
    const uint inlinePage = packed ? pair : pair * pages;
    const uint extraPage = packed ? capacity + extra / 8u : inlinePage + 1u;
    const int2 shape = shapes[pair];
    const uint pageLimit = packed ? (invalid ? 1u : max(1u, (count + 7u) / 8u)) : pages;
    for (uint page = lane; page < pageLimit; page += width) {
        const uint id = page == 0u ? inlinePage : extraPage + page - 1u;
        const uint start = page * 8u;
        pageCounts[id] = invalid || start >= count ? 0u : min(8u, count - start);
        if (!pageCounts[id]) continue;
        pageShapes[id] = shape;
        pageWorlds[id] = worlds[pair];
        // The ordinal belongs to this pair, independent of its address in the overflow arena.
        int2 key = shape;
        if (key.y >= 0) key.y = int(uint(key.y) + page * shapeCount);
        else if (key.x >= 0) key.x = int(uint(key.x) + page * shapeCount);
        historyKeys[id] = key;
    }
    // The ordinary eight-row validator handles a single page. For a wide
    // pair, sort its feature IDs in shared memory without moving its rows or
    // changing their warm-start order. A feature may use every bit of an int.
    if (count <= 8u || invalid) return;
    constexpr uint tileSize = 256u;
    threadgroup uint sorted[tileSize];
    const device int* ids = features + inlinePage * 8u;
    const device int* extraIDs = features + extraPage * 8u;
    bool duplicate = false;
    for (uint start = 0; start < count; start += tileSize) {
        const uint n = min(count - start, tileSize);
        const uint padded = n == 1u ? 1u : 1u << (32u - clz(n - 1u));
        for (uint i = lane; i < padded; i += width) {
            const uint row = start + i;
            sorted[i] = i >= n ? UINT_MAX : as_type<uint>(row < 8u ? ids[row] : extraIDs[row - 8u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint span = 2u; span <= padded; span <<= 1u) {
            for (uint step = span >> 1u; step; step >>= 1u) {
                for (uint k = lane; k < padded / 2u; k += width) {
                    const uint i = 2u * k - (k & (step - 1u));
                    const uint a = sorted[i], b = sorted[i + step];
                    const bool ascending = (i & span) == 0u;
                    sorted[i] = ascending ? min(a, b) : max(a, b);
                    sorted[i + step] = ascending ? max(a, b) : min(a, b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint i = lane + 1u; i < n; i += width)
            duplicate |= sorted[i - 1u] == sorted[i];
        // Custom producers may supply a stride larger than the built-in
        // manifold. Check later tiles against this one using binary search.
        for (uint i = start + n + lane; i < count; i += width) {
            const uint key = as_type<uint>(i < 8u ? ids[i] : extraIDs[i - 8u]);
            uint lo = 0u, hi = n;
            while (lo < hi) {
                const uint mid = (lo + hi) / 2u;
                if (sorted[mid] < key) lo = mid + 1u;
                else hi = mid;
            }
            duplicate |= lo < n && sorted[lo] == key;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (duplicate) atomic_fetch_or_explicit(errors, 8u, memory_order_relaxed);
}
inline void contact_clear_newton_history(uint id, device uint* frictionPatches, device float4* warmNormals) {
#if NEWTON_PATCH_WORDS > 0
    for (uint r = 0; r < NEWTON_PATCH_WORDS; ++r)
        frictionPatches[id * NEWTON_PATCH_WORDS + r] = 0;
#endif
#if NEWTON_WARM_NORMALS
    for (uint k = 0; k < 8; ++k)
        warmNormals[id * 8 + k] = float4(0);
#endif
}

inline void contact_assign_feature_slots(uint n, const device int* features, device int* slots,
                                         device uint& occupied, device int* oldFeatures,
                                         device float* warm, device uint* anchors,
                                         device uint* frictionPatches, device float4* warmNormals) {
    const auto changes = assign_feature_slots(features, oldFeatures, slots, n, occupied);
    for (uint k = 0; k < n; ++k)
        if (changes.added & (1u << slots[k])) oldFeatures[slots[k]] = features[k];
    occupied = changes.active;
    const uint reset = changes.evicted;
    if (reset) {
        for (uint k = 0; k < 8; ++k)
            if (reset & (1u << k)) {
                for (uint r = 0; r < CONTACT_ROWS; ++r)
                    warm[k * CONTACT_ROWS + r] = 0;
#if NEWTON_WARM_NORMALS
                warmNormals[k] = float4(0);
#endif
            }
        for (uint r = POINT_ROWS; r < WARM_ROWS; ++r)
            warm[r] = 0;
        for (uint r = 0; r < ANCHOR_WORDS; ++r)
            anchors[r] = 0;
#if NEWTON_PATCH_WORDS > 0
        for (uint r = 0; r < NEWTON_PATCH_WORDS; ++r)
            frictionPatches[r] = 0;
#endif
    }
}

// Per-body flags of the `responds` buffer: the body responds to contact impulses; contacts
// touching it are swept with the articulated rows (SteelModel.contactSweepsWithArticulation).
constant constexpr uint PREP_RESPONDS = 1u, PREP_ARTICULATED = 2u;
// Tag of a free-body pair's source while the serial owner sorts, placing it after every
// articulated pair; the host keeps source indices below it.
constant constexpr int PREP_FREE_TAG = 1 << 30;

// The serial sweep visits a world's articulated pairs before its free-body pairs, each group in
// producer order, as the reference solver sweeps its dense rows before its free-body rows.
inline bool prep_articulated(constant PrepareParams& p, uint w, int2 key, const device int* bodyMap,
                             const device uint* responds) {
    int a = key.x >= 0 ? bodyMap[key.x] : -1, b = key.y >= 0 ? bodyMap[key.y] : -1;
    return (a >= 0 && (responds[w * p.bodiesPerWorld + uint(a)] & PREP_ARTICULATED))
        || (b >= 0 && (responds[w * p.bodiesPerWorld + uint(b)] & PREP_ARTICULATED));
}

kernel void contact_world_clear(device atomic_uint* counts [[buffer(0)]],
                                const device uint* header [[buffer(1)]],
                                device uint* dispatchArgs [[buffer(2)]],
                                constant uint& sourceCapacity [[buffer(3)]],
                                uint w [[thread_position_in_grid]]) {
    atomic_store_explicit(counts + w, 0, memory_order_relaxed);
    if (w == 0) {
        // One group even for an empty stream: source zero validates its header.
        uint n = min(header[0], sourceCapacity);
        dispatchArgs[0] = max(n / 64 + uint(n % 64 != 0), 1u);
        dispatchArgs[1] = 1;
        dispatchArgs[2] = 1;
    }
}
kernel void contact_world_scatter(constant PrepareParams& p [[buffer(0)]],
                                  const device uint* header [[buffer(1)]],
                                  const device uint* contactCounts [[buffer(2)]],
                                  const device int* worlds [[buffer(3)]],
                                  device atomic_uint* counts [[buffer(4)]],
                                  device int* sources [[buffer(5)]],
                                  device atomic_uint* errors [[buffer(6)]],
                                  const device int2* shapes [[buffer(7)]],
                                  const device int* bodyMap [[buffer(8)]],
                                  const device uint* responds [[buffer(9)]],
                                  const device int* features [[buffer(10)]],
                                  uint source [[thread_position_in_grid]]) {
    if (source == 0) validate_contact_header(header, p.sourceCapacity, errors);
    if (source >= min(header[0], p.sourceCapacity) || contactCounts[source] == 0)
        return;
    int w = worlds[source];
    if (w < 0 || uint(w) >= p.worlds || contactCounts[source] > 8) {
        atomic_fetch_or_explicit(errors, 2u, memory_order_relaxed);
        return;
    }
    int2 key = shapes[source];
    int a = -1, b = -1;
    if (key.x >= 0) {
        if (uint(key.x) >= p.shapes) {
            atomic_fetch_or_explicit(errors, 8u, memory_order_relaxed);
            return;
        }
        a = bodyMap[key.x];
    }
    if (key.y >= 0) {
        if (uint(key.y) >= p.shapes) {
            atomic_fetch_or_explicit(errors, 8u, memory_order_relaxed);
            return;
        }
        b = bodyMap[key.y];
    }
    if (a == (-2147483647 - 1) || b == (-2147483647 - 1) || (a < 0 && b < 0)) {
        atomic_fetch_or_explicit(errors, 8u, memory_order_relaxed);
        return;
    }
    for (uint k = 0; k < contactCounts[source]; ++k)
        for (uint j = 0; j < k; ++j)
            if (features[source * 8 + k] == features[source * 8 + j]) {
                atomic_fetch_or_explicit(errors, 8u, memory_order_relaxed);
                return;
            }
    if (!((a >= 0 && (responds[uint(w) * p.bodiesPerWorld + uint(a)] & PREP_RESPONDS))
          || (b >= 0 && (responds[uint(w) * p.bodiesPerWorld + uint(b)] & PREP_RESPONDS))))
        return;
    uint slot = atomic_fetch_add_explicit(counts + w, 1u, memory_order_relaxed);
    if (slot >= p.capacity) {
        atomic_fetch_or_explicit(errors, 4u, memory_order_relaxed);
        return;
    }
    sources[uint(w) * p.capacity + slot] = int(source);
}

inline uint contact_hash(int2 key) {
    uint value = as_type<uint>(key.x) * 0x9e3779b9u ^ as_type<uint>(key.y) * 0x85ebca6bu;
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    return value;
}
inline void contact_sift(device int* values, uint root, uint end) {
    int value = values[root];
    while (root < end / 2) {
        uint child = root * 2 + 1;
        if (child + 1 < end && values[child] < values[child + 1])
            ++child;
        if (value >= values[child])
            break;
        values[root] = values[child];
        root = child;
    }
    values[root] = value;
}

// Epoch tags clear the scratch hash logically. Capacity remains a safety
// bound, not per-substep work. Wraparound performs the rare complete clear.
inline uint contact_lookup_epoch(device uint2* lookup, device uint2* state, uint world, uint capacity) {
    uint epoch = state[world].x + 1;
    if (epoch == 0) {
        for (uint i = 0; i < capacity; i++)
            lookup[world * capacity + i] = 0;
        epoch = 1;
    }
    state[world].x = epoch;
    return epoch;
}

kernel void contact_world_validate(constant PrepareParams& p [[buffer(0)]],
                                   const device uint* counts [[buffer(1)]],
                                   device int* sources [[buffer(2)]],
                                   const device int2* shapes [[buffer(3)]],
                                   const device uint* contactCounts [[buffer(4)]],
                                   const device int* features [[buffer(5)]],
                                   const device int* bodyMap [[buffer(6)]],
                                   const device uint* responds [[buffer(7)]],
                                   device int* bodyA [[buffer(8)]],
                                   device int* bodyB [[buffer(9)]],
                                   device int* pairWorld [[buffer(10)]],
                                   device int* identity [[buffer(11)]],
                                   device int* slots [[buffer(12)]],
                                   device int* worldStart [[buffer(13)]],
                                   device int2* oldKeys [[buffer(14)]],
                                   device uint* occupied [[buffer(15)]],
                                   device int* oldFeatures [[buffer(16)]],
                                   device uint* reserved [[buffer(17)]],
                                   device float* warm [[buffer(18)]],
                                   device uint* anchors [[buffer(19)]],
                                   device atomic_uint* errors [[buffer(20)]],
                                   device uint2* lookup [[buffer(21)]],
                                   device uint2* historyState [[buffer(22)]],
                                   const device int2* keys [[buffer(25)]],
                                   uint w [[thread_position_in_grid]]) {
    uint base = w * p.capacity, count = min(counts[w], p.capacity);
    worldStart[w] = int(base);
    if (w + 1 == p.worlds)
        worldStart[w + 1] = int(base + p.capacity);
    for (uint i = 0; i < historyState[w].y; ++i)
        reserved[base + i] = 0;
    uint epoch = contact_lookup_epoch(lookup, historyState, w, p.hashCapacity);
    for (uint i = 0; i < count; ++i) {
        bodyA[base + i] = -1;
        bodyB[base + i] = -1;
        pairWorld[base + i] = int(w);
        identity[base + i] = -1;
        for (uint k = 0; k < 8; ++k)
            slots[(base + i) * 8 + k] = int(k);
    }
    // Restore producer order independent of atomic scatter order, articulated pairs first.
    // Heapsort bounds large single-world preparation by O(n log n), without a size path.
    // Scattered sources passed contact_world_scatter, so their shapes are in range.
    for (uint i = 0; i < count; ++i)
        if (!prep_articulated(p, w, shapes[sources[base + i]], bodyMap, responds))
            sources[base + i] |= PREP_FREE_TAG;
    for (uint start = count / 2; start > 0; --start)
        contact_sift(sources + base, start - 1, count);
    for (uint end = count; end > 1; --end) {
        int v = sources[base];
        sources[base] = sources[base + end - 1];
        sources[base + end - 1] = v;
        contact_sift(sources + base, 0, end - 1);
    }
    for (uint i = 0; i < count; ++i)
        sources[base + i] &= ~PREP_FREE_TAG;
    bool valid = counts[w] <= p.capacity;
    for (uint i = 0; i < count; ++i) {
        uint src = uint(sources[base + i]);
        int2 key = shapes[src];
        int a = -1, b = -1;
        if (key.x >= 0) {
            if (uint(key.x) >= p.shapes)
                valid = false;
            else
                a = bodyMap[key.x];
        }
        if (key.y >= 0) {
            if (uint(key.y) >= p.shapes)
                valid = false;
            else
                b = bodyMap[key.y];
        }
        if (a == (-2147483647 - 1) || b == (-2147483647 - 1) || (a < 0 && b < 0))
            valid = false;
        key = keys[src];
        uint slot = contact_hash(key) & (p.hashCapacity - 1), hashBase = w * p.hashCapacity;
        while (lookup[hashBase + slot].y == epoch) {
            if (ContactIdentity::matches_pair(keys[lookup[hashBase + slot].x - 1], key)) {
                valid = false;
                break;
            }
            slot = (slot + 1) & (p.hashCapacity - 1);
        }
        lookup[hashBase + slot] = uint2(src + 1, epoch);
        for (uint k = 0; k < contactCounts[src]; ++k)
            for (uint j = 0; j < k; ++j)
                if (features[src * 8 + k] == features[src * 8 + j])
                    valid = false;
        if (a >= 0)
            a += int(w * p.bodiesPerWorld);
        if (b >= 0)
            b += int(w * p.bodiesPerWorld);
        bodyA[base + i] = a;
        bodyB[base + i] = b;
    }
    if (!valid)
        atomic_fetch_or_explicit(errors, 8u, memory_order_relaxed);
}

kernel void contact_world_prepare(constant PrepareParams& p [[buffer(0)]],
                                  const device uint* counts [[buffer(1)]],
                                  device int* sources [[buffer(2)]],
                                  const device int2* shapes [[buffer(3)]],
                                  const device uint* contactCounts [[buffer(4)]],
                                  const device int* features [[buffer(5)]],
                                  const device int* bodyMap [[buffer(6)]],
                                  const device uint* responds [[buffer(7)]],
                                  device int* bodyA [[buffer(8)]],
                                  device int* bodyB [[buffer(9)]],
                                  device int* pairWorld [[buffer(10)]],
                                  device int* identity [[buffer(11)]],
                                  device int* slots [[buffer(12)]],
                                  device int* worldStart [[buffer(13)]],
                                  device int2* oldKeys [[buffer(14)]],
                                  device uint* occupied [[buffer(15)]],
                                  device int* oldFeatures [[buffer(16)]],
                                  device uint* reserved [[buffer(17)]],
                                  device float* warm [[buffer(18)]],
                                  device uint* anchors [[buffer(19)]],
                                  device atomic_uint* errors [[buffer(20)]],
                                  device uint2* lookup [[buffer(21)]],
                                  device uint2* historyState [[buffer(22)]],
                                  device uint* frictionPatches [[buffer(23)]],
                                  device float4* warmNormals [[buffer(24)]],
                                  uint w [[thread_position_in_grid]]) {
    uint base = w * p.capacity, count = min(counts[w], p.capacity);
    // A previous error is sticky throughout an encoded batch. Do not mutate
    // history with rejected metadata; the owner must discard failed state.
    if ((atomic_load_explicit(errors, memory_order_relaxed) & PREP_FATAL_MASK) != 0)
        return;
    // Hash only immutable prior identities. One owner per world avoids
    // inter-workgroup publication/spin waits and retains deterministic slots.
    uint hashBase = w * p.hashCapacity;
    uint epoch = contact_lookup_epoch(lookup, historyState, w, p.hashCapacity);
    for (uint j = 0; j < historyState[w].y; ++j)
        if (occupied[base + j]) {
            uint slot = contact_hash(oldKeys[base + j]) & (p.hashCapacity - 1);
            while (lookup[hashBase + slot].y == epoch)
                slot = (slot + 1) & (p.hashCapacity - 1);
            lookup[hashBase + slot] = uint2(base + j + 1, epoch);
        }
    // Claim every surviving identity before assigning any new pair.
    for (uint i = 0; i < count; ++i) {
        int a = bodyA[base + i], b = bodyB[base + i];
        if (!((a >= 0 && (responds[a] & PREP_RESPONDS)) || (b >= 0 && (responds[b] & PREP_RESPONDS)))) {
            identity[base + i] = -1;
            continue;
        }
        int2 key = shapes[sources[base + i]];
        int found = -1;
        uint slot = contact_hash(key) & (p.hashCapacity - 1);
        while (lookup[hashBase + slot].y == epoch) {
            uint candidate = lookup[hashBase + slot].x - 1;
            if (ContactIdentity::matches_pair(oldKeys[candidate], key)) {
                found = int(candidate);
                break;
            }
            slot = (slot + 1) & (p.hashCapacity - 1);
        }
        identity[base + i] = found;
        if (found >= 0)
            reserved[found] = 1;
    }
    uint nextFree = 0;
    for (uint i = 0; i < count; ++i) {
        int a = bodyA[base + i], b = bodyB[base + i];
        if (!((a >= 0 && (responds[a] & PREP_RESPONDS)) || (b >= 0 && (responds[b] & PREP_RESPONDS)))) {
            sources[base + i] = -1;
            continue;
        }
        uint src = uint(sources[base + i]);
        int id = identity[base + i];
        bool fresh = id < 0;
        if (fresh) {
            while (nextFree < p.capacity && reserved[base + nextFree])
                ++nextFree;
            if (nextFree == p.capacity) {
                atomic_fetch_or_explicit(errors, 4u, memory_order_relaxed);
                return;
            }
            id = int(base + nextFree++);
            historyState[w].y = max(historyState[w].y, nextFree);
            identity[base + i] = id;
            reserved[id] = 1;
            occupied[id] = 0;
            oldKeys[id] = shapes[src];
            for (uint r = 0; r < WARM_ROWS; ++r)
                warm[id * WARM_ROWS + r] = 0;
            for (uint r = 0; r < ANCHOR_WORDS; ++r)
                anchors[id * ANCHOR_WORDS + r] = 0;
            contact_clear_newton_history(uint(id), frictionPatches, warmNormals);
        }
        contact_assign_feature_slots(contactCounts[src], features + src * 8, slots + (base + i) * 8,
                                     occupied[id], oldFeatures + id * 8, warm + id * WARM_ROWS,
                                     anchors + id * ANCHOR_WORDS,
                                     frictionPatches + id * NEWTON_PATCH_WORDS, warmNormals + id * 8);
    }
    for (uint j = 0; j < historyState[w].y; ++j)
        if (!reserved[base + j])
            occupied[base + j] = 0;
}

// World count is small relative to contact/row work. A bounded device scan
// keeps counts off the host and restores the existing compact solver ABI.
kernel void contact_world_prefix(constant PrepareParams& p [[buffer(0)]],
                                 const device uint* counts [[buffer(1)]],
                                 const device uint* errors [[buffer(2)]],
                                 device int* starts [[buffer(3)]],
                                 device uint* total [[buffer(4)]],
                                 device uint* args [[buffer(5)]],
                                 constant uint& closureRows [[buffer(6)]],
                                 uint tid [[thread_position_in_grid]]) {
    uint sum = 0;
    for (uint base = 0; base < p.worlds; base += 32) {
        uint world = base + tid;
        uint count = world < p.worlds && (errors[0] & PREP_FATAL_MASK) == 0 ? min(counts[world], p.capacity) : 0;
        uint offset = simd_prefix_exclusive_sum(count);
        if (world < p.worlds)
            starts[world] = int(sum + offset);
        sum += simd_sum(count);
    }
    if (tid != 0)
        return;
    starts[p.worlds] = int(sum);
    total[0] = sum;
    args[0] = max(sum / 64 + uint(sum % 64 != 0), 1u);
    args[1] = 1;
    args[2] = 1;
    uint rows = max(sum * WARM_ROWS, closureRows);
    args[3] = max(rows / 64 + uint(rows % 64 != 0), 1u);
    args[4] = 1;
    args[5] = 1;
}

kernel void contact_world_compact(constant PrepareParams& p [[buffer(0)]],
                                  const device int* starts [[buffer(1)]],
                                  const device int* source [[buffer(2)]],
                                  const device int* inA [[buffer(3)]],
                                  const device int* inB [[buffer(4)]],
                                  const device int* inIdentity [[buffer(5)]],
                                  const device int* inSlots [[buffer(6)]],
                                  device int* outSource [[buffer(7)]],
                                  device int* outA [[buffer(8)]],
                                  device int* outB [[buffer(9)]],
                                  device int* outIdentity [[buffer(10)]],
                                  device int* outSlots [[buffer(11)]],
                                  device int* outWorld [[buffer(12)]],
                                  uint world [[thread_position_in_grid]]) {
    uint count = uint(starts[world + 1] - starts[world]);
    for (uint i = 0; i < count; ++i) {
        uint from = world * p.capacity + i, to = uint(starts[world]) + i;
        outSource[to] = source[from];
        outA[to] = inA[from];
        outB[to] = inB[from];
        outIdentity[to] = inIdentity[from];
        outWorld[to] = int(world);
        for (uint k = 0; k < 8; ++k)
            outSlots[to * 8 + k] = inSlots[from * 8 + k];
    }
}

// ════════════════════════════════════════════════════════════════════════
// Pair-parallel preparation for few worlds with many pairs.
//
// One 1024-thread group per world. Threads own contiguous chunks so every
// prefix is a stable scan over producer order: compaction replaces the
// atomic scatter and heapsort, and fresh identities take free slots by
// rank, which is exactly the serial lowest-free allocation. Hash inserts
// use compare-and-swap on the epoch word; lookups verify keys, so table
// layout never affects results. Semantics match the serial kernels above.
// ════════════════════════════════════════════════════════════════════════
constant constexpr uint PREP_THREADS = 1024;

inline uint
prep_exclusive_scan(uint value, uint tid, threadgroup uint* partial, threadgroup uint* offsets, thread uint& total) {
    uint lane = tid & 31, simd = tid >> 5;
    uint prefix = simd_prefix_exclusive_sum(value);
    uint simdTotal = simd_sum(value);
    if (lane == 0)
        partial[simd] = simdTotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        uint v = partial[lane];
        uint off = simd_prefix_exclusive_sum(v);
        offsets[lane] = off;
        if (lane == 31)
            partial[32] = off + v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = partial[32];
    uint result = offsets[simd] + prefix;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

// Same acceptance and error flags as contact_world_scatter, evaluated by
// the owning world only.
inline bool prep_accepts(constant PrepareParams& p,
                         uint source,
                         uint w,
                         const device uint* contactCounts,
                         const device int* worlds,
                         const device int2* shapes,
                         const device int* bodyMap,
                         const device uint* responds,
                         const device int* features,
                         device atomic_uint* errors) {
    if (contactCounts[source] == 0)
        return false;
    int world = worlds[source];
    if (world < 0 || uint(world) >= p.worlds || contactCounts[source] > 8) {
        if (w == 0)
            atomic_fetch_or_explicit(errors, 2u, memory_order_relaxed);
        return false;
    }
    if (uint(world) != w)
        return false;
    int2 key = shapes[source];
    int a = -1, b = -1;
    if (key.x >= 0) {
        if (uint(key.x) >= p.shapes) {
            atomic_fetch_or_explicit(errors, 8u, memory_order_relaxed);
            return false;
        }
        a = bodyMap[key.x];
    }
    if (key.y >= 0) {
        if (uint(key.y) >= p.shapes) {
            atomic_fetch_or_explicit(errors, 8u, memory_order_relaxed);
            return false;
        }
        b = bodyMap[key.y];
    }
    if (a == (-2147483647 - 1) || b == (-2147483647 - 1) || (a < 0 && b < 0)) {
        atomic_fetch_or_explicit(errors, 8u, memory_order_relaxed);
        return false;
    }
    for (uint k = 0; k < contactCounts[source]; ++k)
        for (uint j = 0; j < k; ++j)
            if (features[source * 8 + k] == features[source * 8 + j]) {
                atomic_fetch_or_explicit(errors, 8u, memory_order_relaxed);
                return false;
            }
    return (a >= 0 && (responds[w * p.bodiesPerWorld + uint(a)] & PREP_RESPONDS))
        || (b >= 0 && (responds[w * p.bodiesPerWorld + uint(b)] & PREP_RESPONDS));
}

kernel void contact_pairs_rank(constant PrepareParams& p [[buffer(0)]],
                               const device uint* header [[buffer(1)]],
                               const device uint* contactCounts [[buffer(2)]],
                               const device int* worlds [[buffer(3)]],
                               device uint* counts [[buffer(4)]],
                               device int* sources [[buffer(5)]],
                               device atomic_uint* errors [[buffer(6)]],
                               const device int2* shapes [[buffer(7)]],
                               const device int* bodyMap [[buffer(8)]],
                               const device uint* responds [[buffer(9)]],
                               const device int* features [[buffer(10)]],
                               uint w [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint partial[33], offsets[32];
    if (tid == 0 && w == 0) validate_contact_header(header, p.sourceCapacity, errors);
    uint n = min(header[0], p.sourceCapacity);
    uint chunk = (n + PREP_THREADS - 1) / PREP_THREADS;
    uint begin = min(tid * chunk, n), end = min(begin + chunk, n);
    // Two stable scans: the articulated pairs take the first places, the free-body pairs follow.
    uint mineArticulated = 0, mineFree = 0;
    for (uint s = begin; s < end; ++s)
        if (prep_accepts(p, s, w, contactCounts, worlds, shapes, bodyMap, responds, features, errors)) {
            if (prep_articulated(p, w, shapes[s], bodyMap, responds))
                ++mineArticulated;
            else
                ++mineFree;
        }
    uint articulated, freeCount;
    uint offsetArticulated = prep_exclusive_scan(mineArticulated, tid, partial, offsets, articulated);
    uint offsetFree = prep_exclusive_scan(mineFree, tid, partial, offsets, freeCount) + articulated;
    uint total = articulated + freeCount;
    uint base = w * p.capacity;
    for (uint s = begin; s < end; ++s) {
        if (!prep_accepts(p, s, w, contactCounts, worlds, shapes, bodyMap, responds, features, errors))
            continue;
        uint offset = prep_articulated(p, w, shapes[s], bodyMap, responds) ? offsetArticulated++ : offsetFree++;
        if (offset < p.capacity)
            sources[base + offset] = int(s);
    }
    if (tid == 0) {
        counts[w] = total;
        if (total > p.capacity)
            atomic_fetch_or_explicit(errors, 4u, memory_order_relaxed);
    }
}

// Parallel tables are cleared every substep, so a claim is one compare-and-
// swap that publishes the identity with the slot. The serial owner's epoch
// scheme shares the storage; the epoch counter stays consistent for it.
kernel void contact_pairs_begin(constant PrepareParams& p [[buffer(0)]],
                                device uint2* lookup [[buffer(1)]],
                                device uint2* lookupNew [[buffer(2)]],
                                device uint2* historyState [[buffer(3)]],
                                device uint* reserved [[buffer(4)]],
                                uint w [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    for (uint i = tid; i < p.hashCapacity; i += PREP_THREADS) {
        lookup[w * p.hashCapacity + i] = 0;
        lookupNew[w * p.hashCapacity + i] = 0;
    }
    for (uint i = tid; i < historyState[w].y; i += PREP_THREADS)
        reserved[w * p.capacity + i] = 0;
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0)
        historyState[w].x = max(historyState[w].x + 1, 1u);
}

// Claim a probe slot for `key` by publishing `id + 1`; when an equal key is
// already present, `found` is set and its slot returned instead.
inline uint prep_insert(device atomic_uint* words,
                        uint hashBase,
                        uint hashCapacity,
                        uint id,
                        int2 key,
                        const device int2* keyOf,
                        thread bool& found) {
    uint slot = contact_hash(key) & (hashCapacity - 1);
    found = false;
    while (true) {
        uint index = (hashBase + slot) * 2;
        uint expected = 0;
        if (atomic_compare_exchange_weak_explicit(words + index, &expected, id + 1, memory_order_relaxed,
                                                  memory_order_relaxed))
            return slot;
        if (expected != 0 && ContactIdentity::matches_pair(keyOf[expected - 1], key)) {
            found = true;
            return slot;
        }
        if (expected != 0)
            slot = (slot + 1) & (hashCapacity - 1);
    }
}

kernel void contact_pairs_insert_old(constant PrepareParams& p [[buffer(0)]],
                                     const device uint2* historyState [[buffer(1)]],
                                     const device uint* occupied [[buffer(2)]],
                                     const device int2* oldKeys [[buffer(3)]],
                                     device atomic_uint* lookupWords [[buffer(4)]],
                                     uint tid [[thread_position_in_grid]]) {
    uint w = tid / p.capacity, j = tid % p.capacity;
    if (w >= p.worlds || j >= historyState[w].y || !occupied[w * p.capacity + j])
        return;
    bool found;
    prep_insert(lookupWords, w * p.hashCapacity, p.hashCapacity, w * p.capacity + j, oldKeys[w * p.capacity + j],
                oldKeys, found);
}

kernel void contact_pairs_identify(constant PrepareParams& p [[buffer(0)]],
                                   const device uint* counts [[buffer(1)]],
                                   const device int* sources [[buffer(2)]],
                                   const device int2* shapes [[buffer(3)]],
                                   const device int* bodyMap [[buffer(4)]],
                                   device int* bodyA [[buffer(5)]],
                                   device int* bodyB [[buffer(6)]],
                                   device int* pairWorld [[buffer(7)]],
                                   device int* identity [[buffer(8)]],
                                   device int* slots [[buffer(9)]],
                                   const device int2* oldKeys [[buffer(10)]],
                                   device uint* reserved [[buffer(11)]],
                                   device atomic_uint* lookupWords [[buffer(12)]],
                                   device atomic_uint* lookupNewWords [[buffer(13)]],
                                   const device uint2* historyState [[buffer(14)]],
                                   device atomic_uint* errors [[buffer(15)]],
                                   const device int2* keys [[buffer(16)]],
                                   uint tid [[thread_position_in_grid]]) {
    uint w = tid / p.capacity, i = tid % p.capacity;
    if (w >= p.worlds || i >= min(counts[w], p.capacity))
        return;
    if ((atomic_load_explicit(errors, memory_order_relaxed) & PREP_FATAL_MASK) != 0)
        return;
    uint base = w * p.capacity;
    uint src = uint(sources[base + i]);
    int2 key = shapes[src];
    int a = key.x >= 0 ? bodyMap[key.x] : -1, b = key.y >= 0 ? bodyMap[key.y] : -1;
    if (a >= 0)
        a += int(w * p.bodiesPerWorld);
    if (b >= 0)
        b += int(w * p.bodiesPerWorld);
    bodyA[base + i] = a;
    bodyB[base + i] = b;
    pairWorld[base + i] = int(w);
    for (uint k = 0; k < 8; ++k)
        slots[(base + i) * 8 + k] = int(k);
    // Producer keys must be unique within a world.
    key = keys[src];
    bool duplicate;
    prep_insert(lookupNewWords, w * p.hashCapacity, p.hashCapacity, src, key, keys, duplicate);
    if (duplicate) {
        atomic_fetch_or_explicit(errors, 8u, memory_order_relaxed);
        return;
    }
    // Surviving identity: probe immutable prior keys.
    uint hashBase = w * p.hashCapacity;
    uint slot = contact_hash(key) & (p.hashCapacity - 1);
    int found = -1;
    while (true) {
        uint id = atomic_load_explicit(lookupWords + (hashBase + slot) * 2, memory_order_relaxed);
        if (id == 0)
            break;
        if (ContactIdentity::matches_pair(oldKeys[id - 1], key)) {
            found = int(id - 1);
            break;
        }
        slot = (slot + 1) & (p.hashCapacity - 1);
    }
    identity[base + i] = found;
    if (found >= 0)
        reserved[found] = 1;
}

// Fresh pairs, in producer order, take free identity slots in index order.
kernel void contact_pairs_allocate(constant PrepareParams& p [[buffer(0)]],
                                   const device uint* counts [[buffer(1)]],
                                   const device int* sources [[buffer(2)]],
                                   const device int2* shapes [[buffer(3)]],
                                   device int* identity [[buffer(4)]],
                                   device uint* reserved [[buffer(5)]],
                                   device uint* occupied [[buffer(6)]],
                                   device int2* oldKeys [[buffer(7)]],
                                   device float* warm [[buffer(8)]],
                                   device uint* anchors [[buffer(9)]],
                                   device uint2* historyState [[buffer(10)]],
                                   device int* freeList [[buffer(11)]],
                                   device atomic_uint* errors [[buffer(12)]],
                                   device uint* frictionPatches [[buffer(13)]],
                                   device float4* warmNormals [[buffer(14)]],
                                   uint w [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint partial[33], offsets[32];
    threadgroup atomic_uint highest;
    if ((atomic_load_explicit(errors, memory_order_relaxed) & PREP_FATAL_MASK) != 0)
        return;
    uint base = w * p.capacity, count = min(counts[w], p.capacity);
    // A: rank fresh pairs in producer order.
    uint chunk = (count + PREP_THREADS - 1) / PREP_THREADS;
    uint begin = min(tid * chunk, count), end = min(begin + chunk, count);
    uint fresh = 0;
    for (uint i = begin; i < end; ++i)
        fresh += identity[base + i] < 0 ? 1u : 0u;
    uint freshTotal;
    uint rank = prep_exclusive_scan(fresh, tid, partial, offsets, freshTotal);
    // B: enumerate free slots in index order.
    uint slotChunk = (p.capacity + PREP_THREADS - 1) / PREP_THREADS;
    uint sBegin = min(tid * slotChunk, p.capacity), sEnd = min(sBegin + slotChunk, p.capacity);
    uint freeMine = 0;
    for (uint j = sBegin; j < sEnd; ++j)
        freeMine += reserved[base + j] ? 0u : 1u;
    uint freeTotal;
    uint freeRank = prep_exclusive_scan(freeMine, tid, partial, offsets, freeTotal);
    for (uint j = sBegin; j < sEnd; ++j) {
        if (reserved[base + j])
            continue;
        if (freeRank < freshTotal)
            freeList[base + freeRank] = int(j);
        ++freeRank;
    }
    if (tid == 0)
        atomic_store_explicit(&highest, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    // C: assign and initialize fresh identities.
    if (freshTotal > freeTotal) {
        if (tid == 0)
            atomic_fetch_or_explicit(errors, 4u, memory_order_relaxed);
        return;
    }
    for (uint i = begin; i < end; ++i) {
        if (identity[base + i] >= 0)
            continue;
        uint id = base + uint(freeList[base + rank]);
        ++rank;
        identity[base + i] = int(id);
        reserved[id] = 1;
        occupied[id] = 0;
        oldKeys[id] = shapes[sources[base + i]];
        for (uint r = 0; r < WARM_ROWS; ++r)
            warm[id * WARM_ROWS + r] = 0;
        for (uint r = 0; r < ANCHOR_WORDS; ++r)
            anchors[id * ANCHOR_WORDS + r] = 0;
        contact_clear_newton_history(id, frictionPatches, warmNormals);
        atomic_fetch_max_explicit(&highest, id - base + 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0)
        historyState[w].y = max(historyState[w].y, atomic_load_explicit(&highest, memory_order_relaxed));
}

kernel void contact_pairs_slots(constant PrepareParams& p [[buffer(0)]],
                                const device uint* counts [[buffer(1)]],
                                const device int* sources [[buffer(2)]],
                                const device uint* contactCounts [[buffer(3)]],
                                const device int* features [[buffer(4)]],
                                const device int* identity [[buffer(5)]],
                                device int* slots [[buffer(6)]],
                                device uint* occupied [[buffer(7)]],
                                device int* oldFeatures [[buffer(8)]],
                                device float* warm [[buffer(9)]],
                                device uint* anchors [[buffer(10)]],
                                const device atomic_uint* errors [[buffer(11)]],
                                device uint* frictionPatches [[buffer(12)]],
                                device float4* warmNormals [[buffer(13)]],
                                uint tid [[thread_position_in_grid]]) {
    uint w = tid / p.capacity, i = tid % p.capacity;
    if (w >= p.worlds || i >= min(counts[w], p.capacity))
        return;
    if ((atomic_load_explicit(errors, memory_order_relaxed) & PREP_FATAL_MASK) != 0)
        return;
    uint base = w * p.capacity, src = uint(sources[base + i]);
    int id = identity[base + i];
    if (id < 0)
        return;
    contact_assign_feature_slots(contactCounts[src], features + src * 8, slots + (base + i) * 8,
                                 occupied[id], oldFeatures + id * 8, warm + id * WARM_ROWS,
                                 anchors + id * ANCHOR_WORDS,
                                 frictionPatches + id * NEWTON_PATCH_WORDS, warmNormals + id * 8);
}

kernel void contact_pairs_release(constant PrepareParams& p [[buffer(0)]],
                                  const device uint2* historyState [[buffer(1)]],
                                  const device uint* reserved [[buffer(2)]],
                                  device uint* occupied [[buffer(3)]],
                                  const device atomic_uint* errors [[buffer(4)]],
                                  uint tid [[thread_position_in_grid]]) {
    uint w = tid / p.capacity, j = tid % p.capacity;
    if (w >= p.worlds || j >= historyState[w].y)
        return;
    if ((atomic_load_explicit(errors, memory_order_relaxed) & PREP_FATAL_MASK) != 0)
        return;
    if (!reserved[w * p.capacity + j])
        occupied[w * p.capacity + j] = 0;
}

kernel void contact_pairs_compact(constant PrepareParams& p [[buffer(0)]],
                                  const device int* starts [[buffer(1)]],
                                  const device int* source [[buffer(2)]],
                                  const device int* inA [[buffer(3)]],
                                  const device int* inB [[buffer(4)]],
                                  const device int* inIdentity [[buffer(5)]],
                                  const device int* inSlots [[buffer(6)]],
                                  device int* outSource [[buffer(7)]],
                                  device int* outA [[buffer(8)]],
                                  device int* outB [[buffer(9)]],
                                  device int* outIdentity [[buffer(10)]],
                                  device int* outSlots [[buffer(11)]],
                                  device int* outWorld [[buffer(12)]],
                                  uint tid [[thread_position_in_grid]]) {
    uint w = tid / p.capacity, i = tid % p.capacity;
    if (w >= p.worlds || i >= uint(starts[w + 1] - starts[w]))
        return;
    uint from = w * p.capacity + i, to = uint(starts[w]) + i;
    outSource[to] = source[from];
    outA[to] = inA[from];
    outB[to] = inB[from];
    outIdentity[to] = inIdentity[from];
    outWorld[to] = int(w);
    for (uint k = 0; k < 8; ++k)
        outSlots[to * 8 + k] = inSlots[from * 8 + k];
}

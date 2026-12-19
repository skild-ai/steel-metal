// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Stationary contact reuse for primitive and convex pairs:
// When both bodies of a candidate pair have identical poses and zero velocity
// across two consecutive detections (with no prior overflow or parameter
// change), replay the cached ContactManifold from the previous detection or
// mark the pair as proven-empty so the narrow phase skips it.
// Mesh SDF pairs always run fresh.
// ============================================================================

#define STATIONARY_STATE_VALID 0u
#define STATIONARY_STATE_PREV_COUNT 1u
#define STATIONARY_STATE_REUSED 2u
#define STATIONARY_STATE_SKIPPED_EMPTY 3u
#define STATIONARY_STATE_HASH_OVERFLOW 4u
#define STATIONARY_STATE_TOTAL 6u

#define STATIONARY_HASH_EMPTY 0xffffffffu
#define STATIONARY_MAX_PROBES 64u

inline uint stationary_pair_hash(uint a, uint b) {
    uint h = (a * 0x9e3779b1u) ^ (b * 0x85ebca77u);
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    h ^= h >> 16;
    return h;
}

// Track per-body stationary state across consecutive detections.
// State values:
//  -1: moving (nonzero velocity) or freshly invalidated
//   0: zero velocity this detection, pose just recorded (needs one clean frame)
//   1: zero velocity and bitwise-identical pose on both previous and current detection
kernel void np_mark_stationary(device const float4* posLin [[buffer(0)]],
                               device const float4* posAng [[buffer(1)]],
                               device const float4* velLin [[buffer(2)]],
                               device const float4* velAng [[buffer(3)]],
                               device float4* prevPosLin [[buffer(4)]],
                               device float4* prevPosAng [[buffer(5)]],
                               device int* bodyStationary [[buffer(6)]],
                               device atomic_uint* stationaryState [[buffer(7)]],
                               constant uint& bodyCount [[buffer(8)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid == 0u) {
        atomic_store_explicit(&stationaryState[STATIONARY_STATE_REUSED], 0u, memory_order_relaxed);
        atomic_store_explicit(&stationaryState[STATIONARY_STATE_SKIPPED_EMPTY], 0u, memory_order_relaxed);
        atomic_store_explicit(&stationaryState[STATIONARY_STATE_HASH_OVERFLOW], 0u, memory_order_relaxed);
    }
    if (gid >= bodyCount)
        return;
    const float4 pl = posLin[gid];
    const float4 pa = posAng[gid];
    const float4 vl = velLin[gid];
    const float4 va = velAng[gid];
    const float4 prevPl = prevPosLin[gid];
    const float4 prevPa = prevPosAng[gid];
    const bool zeroVel = all(vl.xyz == 0.0f) && all(va.xyz == 0.0f);
    // posLin.w carries the body's dynamic/sleep state (1 awake, -1 sleeping, 0 static);
    // requiring exact equality forces a fresh detection across sleep/wake transitions.
    const bool samePose = all(pl == prevPl) && all(pa == prevPa);
    const int prev = bodyStationary[gid];
    bodyStationary[gid] = zeroVel ? ((prev >= 0 && samePose) ? 1 : 0) : -1;
    prevPosLin[gid] = pl;
    prevPosAng[gid] = pa;
}

// Resolve stationary non-mesh candidate pairs from the previous detection's hash table.
// Every candidate pair receives either a copied manifold slot, MANIFOLD_STATIONARY_EMPTY,
// MANIFOLD_OVERFLOW, or MANIFOLD_NONE (for pairs that must run narrow phase).
kernel void np_reuse_stationary(device const uint2* pairs [[buffer(0)]],
                                device atomic_uint* counters [[buffer(1)]],
                                device const uint* colliderOwner [[buffer(2)]],
                                device const uint* shapeType [[buffer(3)]],
                                device const int* bodyStationary [[buffer(4)]],
                                device atomic_uint* stationaryState [[buffer(5)]],
                                device const uint* hashKeyX [[buffer(6)]],
                                device const uint* hashKeyY [[buffer(7)]],
                                device const uint* hashSlots [[buffer(8)]],
                                device const ContactManifold* prevManifolds [[buffer(9)]],
                                device ContactManifold* manifolds [[buffer(10)]],
                                device uint* manifoldOfPair [[buffer(11)]],
                                constant CollisionParams& P [[buffer(12)]],
                                constant uint& manifoldCapacity [[buffer(13)]],
                                constant uint& hashMask [[buffer(14)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint pairCount = min(atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed), P.maxPairs);
    if (gid >= pairCount)
        return;
    const bool valid = atomic_load_explicit(&stationaryState[STATIONARY_STATE_VALID], memory_order_relaxed) != 0u;
    if (!valid) {
        manifoldOfPair[gid] = MANIFOLD_NONE;
        return;
    }
    const uint2 pair = pairs[gid];
    const uint stA = shapeType[pair.x] & SHAPE_KIND_MASK;
    const uint stB = shapeType[pair.y] & SHAPE_KIND_MASK;
    if (stA == SHAPE_MESH_SDF || stB == SHAPE_MESH_SDF) {
        manifoldOfPair[gid] = MANIFOLD_NONE;
        return;
    }
    const uint ownerA = colliderOwner[pair.x];
    const uint ownerB = colliderOwner[pair.y];
    if (bodyStationary[ownerA] != 1 || bodyStationary[ownerB] != 1) {
        manifoldOfPair[gid] = MANIFOLD_NONE;
        return;
    }

    uint bucket = stationary_pair_hash(pair.x, pair.y) & hashMask;
    uint foundSlot = STATIONARY_HASH_EMPTY;
    for (uint probe = 0u; probe < STATIONARY_MAX_PROBES; ++probe) {
        const uint kx = hashKeyX[bucket];
        if (kx == STATIONARY_HASH_EMPTY)
            break;
        if (kx == pair.x && hashKeyY[bucket] == pair.y) {
            foundSlot = hashSlots[bucket];
            break;
        }
        bucket = (bucket + 1u) & hashMask;
    }
    if (foundSlot == STATIONARY_HASH_EMPTY) {
        manifoldOfPair[gid] = MANIFOLD_STATIONARY_EMPTY;
        atomic_fetch_add_explicit(&stationaryState[STATIONARY_STATE_SKIPPED_EMPTY], 1u, memory_order_relaxed);
        return;
    }

    const uint place = atomic_fetch_add_explicit(&counters[CTR_MANIFOLDS], 1u, memory_order_relaxed);
    if (place >= manifoldCapacity) {
        manifoldOfPair[gid] = MANIFOLD_OVERFLOW;
        return;
    }
    manifolds[place] = prevManifolds[foundSlot];
    manifoldOfPair[gid] = place;
    atomic_fetch_add_explicit(&stationaryState[STATIONARY_STATE_REUSED], 1u, memory_order_relaxed);
}

kernel void np_clear_stationary_hash(device uint* hashKeyX [[buffer(0)]],
                                     constant uint& hashSize [[buffer(1)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= hashSize)
        return;
    hashKeyX[gid] = STATIONARY_HASH_EMPTY;
}

kernel void np_build_stationary_hash(device const ContactManifold* manifolds [[buffer(0)]],
                                     device const atomic_uint* counters [[buffer(1)]],
                                     device const uint* shapeType [[buffer(2)]],
                                     device atomic_uint* hashKeyX [[buffer(3)]],
                                     device uint* hashKeyY [[buffer(4)]],
                                     device uint* hashSlots [[buffer(5)]],
                                     device atomic_uint* stationaryState [[buffer(6)]],
                                     constant uint& manifoldCapacity [[buffer(7)]],
                                     constant uint& hashMask [[buffer(8)]],
                                     uint gid [[thread_position_in_grid]]) {
    const uint count = min(atomic_load_explicit(&counters[CTR_MANIFOLDS], memory_order_relaxed), manifoldCapacity);
    if (gid >= count)
        return;
    const uint4 col = manifolds[gid].colliders;
    const uint stA = shapeType[col.x] & SHAPE_KIND_MASK;
    const uint stB = shapeType[col.y] & SHAPE_KIND_MASK;
    if (stA == SHAPE_MESH_SDF || stB == SHAPE_MESH_SDF)
        return;

    uint bucket = stationary_pair_hash(col.x, col.y) & hashMask;
    for (uint probe = 0u; probe < STATIONARY_MAX_PROBES; ++probe) {
        uint expected = STATIONARY_HASH_EMPTY;
        while (expected == STATIONARY_HASH_EMPTY) {
            if (atomic_compare_exchange_weak_explicit(&hashKeyX[bucket], &expected, col.x,
                                                      memory_order_relaxed, memory_order_relaxed)) {
                hashKeyY[bucket] = col.y;
                hashSlots[bucket] = gid;
                return;
            }
        }
        bucket = (bucket + 1u) & hashMask;
    }
    atomic_store_explicit(&stationaryState[STATIONARY_STATE_HASH_OVERFLOW], 1u, memory_order_relaxed);
}

kernel void np_commit_stationary_cache(device const atomic_uint* counters [[buffer(0)]],
                                       device const uint* batchHeader [[buffer(1)]],
                                       device atomic_uint* stationaryState [[buffer(2)]],
                                       constant uint& manifoldCapacity [[buffer(3)]],
                                       constant uint& extraCapacity [[buffer(4)]],
                                       uint gid [[thread_position_in_grid]]) {
    if (gid != 0u)
        return;
    const uint pairDemand = atomic_load_explicit(&counters[CTR_PAIR_CANDIDATES], memory_order_relaxed);
    const uint pairCount = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    const uint manifoldDemand = atomic_load_explicit(&counters[CTR_MANIFOLDS], memory_order_relaxed);
    const uint overflowUsed = atomic_load_explicit(&counters[CTR_OVERFLOW_ROWS], memory_order_relaxed);
    const uint hashOverflow = atomic_load_explicit(&stationaryState[STATIONARY_STATE_HASH_OVERFLOW], memory_order_relaxed);
    const bool ok = pairDemand <= pairCount
        && manifoldDemand <= manifoldCapacity
        && overflowUsed <= extraCapacity
        && hashOverflow == 0u
        && batchHeader[2] == 0u;
    atomic_store_explicit(&stationaryState[STATIONARY_STATE_VALID], ok ? 1u : 0u, memory_order_relaxed);
    atomic_store_explicit(&stationaryState[STATIONARY_STATE_PREV_COUNT],
                          ok ? min(manifoldDemand, manifoldCapacity) : 0u, memory_order_relaxed);
}

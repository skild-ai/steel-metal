// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Broad phase: counting-sort grouping of items into spatial hash cells, then
// deterministic pair generation against the 27 neighbour cells plus a global
// list of oversized or shared items. Grouping (not full sorting) suffices:
// count -> exclusive scan -> scatter -> per-cell rank sort.
//
// An item is a collider, or (BroadPhaseHierarchy.metal) a bounded
// subtree of one compound body's colliders. Pairs are emitted in producer
// order through a count / scan / emit sequence, so identical states give
// identical pair lists without any scheduling-dependent atomic append.
// ============================================================================

#define ITEM_PLANE 4u
#define ITEM_SUPPORT_MAPPED 1u  // contains a cooked hull: speculative padding
#define ITEM_SHARED_GEOMETRY 2u // SteelCore rule: may meet group-0 geometry

struct BroadphaseItem {
    float4 localCenterRadius; // owner-local centre xyz, bounding radius w
    uint owner;               // body
    uint cellKey;             // hash domain: items that may meet share it
    int group;                // collision group under the active rule
    int world;                // -1 = shared by every world
    uint flags;               // ITEM_*
    uint node;                // hierarchy root node (proxies only)
    uint2 reserved;
};

inline int3 cellCoord(float3 p, float cellSize) {
    return int3(floor(p / cellSize));
}

inline uint cellHash(int3 c, uint cellKey, uint hashSize) {
    // Large-prime XOR plus avalanche finishing. The bare XOR-of-products,
    // masked to a small table, aliases systematically on regular lattices:
    // whole families of distant cells share buckets. The mix breaks it.
    uint h = uint(c.x * 92837111) ^ uint(c.y * 689287499) ^ uint(c.z * 283923481);
    h ^= cellKey * 0x9e3779b9u;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return h & (hashSize - 1u);
}

// Collision-group and world rules (CollisionPairPolicy in Swift).
inline bool
bpGroupsCollide(thread const BroadphaseItem& a, thread const BroadphaseItem& b, constant CollisionParams& P) {
    if (P.newtonGroups != 0u) {
        // Newton's test_group_pair.
        if (a.group == 0 || b.group == 0)
            return false;
        return a.group > 0 ? (a.group == b.group || b.group < 0) : a.group != b.group;
    }
    if (a.group != 0 && b.group != 0 && a.group != b.group)
        return false;
    if (a.group == 0 && b.group != 0)
        return (b.flags & ITEM_SHARED_GEOMETRY) != 0u;
    if (b.group == 0 && a.group != 0)
        return (a.flags & ITEM_SHARED_GEOMETRY) != 0u;
    return true;
}

inline bool bpWorldsMeet(thread const BroadphaseItem& a, thread const BroadphaseItem& b) {
    return a.world < 0 || b.world < 0 || a.world == b.world;
}

inline float3
bpItemCenter(device const float4* posLin, device const float4* posAng, thread const BroadphaseItem& item) {
    return posLin[item.owner].xyz + q_rotate(posAng[item.owner], item.localCenterRadius.xyz);
}

// Extra candidate reach of support-mapped pairs: it only widens their bounds.
inline float bpSpeculativeCap(float radiusA, float radiusB, constant CollisionParams& P) {
    return min(0.25f, max(4.0f * P.collisionMargin, 3.0f * min(radiusA, radiusB)));
}

// Candidate bounds must contain the resting contact band. Generic support
// maps additionally keep their bounded speculative reach.
inline float bpPairRadius(thread const BroadphaseItem& a, thread const BroadphaseItem& b, constant CollisionParams& P) {
    float radiusA = a.localCenterRadius.w;
    float radiusB = b.localCenterRadius.w;
    float radius = radiusA + radiusB;
#if NPC_PREDICT
    return radius + max(P.collisionMargin, P.predictiveMax);
#endif
    if (((a.flags | b.flags) & ITEM_SUPPORT_MAPPED) != 0u) {
        radius += P.collisionMargin + bpSpeculativeCap(radiusA, radiusB, P);
    } else {
        radius += P.queryMargin;
    }
    return radius;
}

// Binary search in a sorted list of (min, max) pairs.
inline bool bpPairListed(device const uint2* list, uint count, uint a, uint b) {
    uint lo = 0, hi = count;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        uint2 e = list[mid];
        if (e.x < a || (e.x == a && e.y < b))
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo >= count)
        return false;
    uint2 e = list[lo];
    return e.x == a && e.y == b;
}

// Count items per cell; remember each item's slot within its cell.
kernel void bp_count(device const float4* posLin [[buffer(0)]],
                     device const float4* posAng [[buffer(1)]],
                     device const BroadphaseItem* items [[buffer(2)]],
                     device const uint* hashedIdx [[buffer(3)]],
                     device atomic_uint* cellCount [[buffer(4)]],
                     device uint2* itemCellSlot [[buffer(5)]], // (cell, slot) per hashed item
                     constant CollisionParams& P [[buffer(6)]],
                     device int4* itemCellCoordinate [[buffer(7)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid >= P.numHashed)
        return;
    uint index = hashedIdx[gid];
    BroadphaseItem item = items[index];
    float3 center = bpItemCenter(posLin, posAng, item);
    int3 coordinate = cellCoord(center, P.cellSize);
    uint h = cellHash(coordinate, item.cellKey, P.gridHashSize);
    uint slot = atomic_fetch_add_explicit(&cellCount[h], 1u, memory_order_relaxed);
    itemCellSlot[gid] = uint2(h, slot);
    itemCellCoordinate[index] = int4(coordinate, 0);
}

// Scatter hashed items into the grouped cell list using scanned offsets.
kernel void bp_scatter(device const uint* hashedIdx [[buffer(0)]],
                       device const uint2* itemCellSlot [[buffer(1)]],
                       device const uint* cellStart [[buffer(2)]], // exclusive scan of counts
                       device uint* cellItems [[buffer(3)]],
                       constant CollisionParams& P [[buffer(4)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= P.numHashed)
        return;
    uint2 cs = itemCellSlot[gid];
    cellItems[cellStart[cs.x] + cs.y] = hashedIdx[gid];
}

// Atomic scatter gives correct cell membership but not a stable order. Every
// item counts the smaller ids in its bucket and writes itself into the sorted
// copy, so pair enumeration (and with it manifold order) is a function of the
// state alone.
kernel void bp_rank_cells(device const uint* hashedIdx [[buffer(0)]],
                          device const uint2* itemCellSlot [[buffer(1)]],
                          device const uint* cellStart [[buffer(2)]],
                          device const uint* cellCount [[buffer(3)]],
                          device const uint* cellItems [[buffer(4)]], // scatter order
                          device uint* sortedItems [[buffer(5)]],
                          constant CollisionParams& P [[buffer(6)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= P.numHashed)
        return;
    uint value = hashedIdx[gid];
    uint h = itemCellSlot[gid].x;
    uint s = cellStart[h], n = cellCount[h];
    uint rank = 0;
    for (uint k = 0; k < n; k++)
        rank += cellItems[s + k] < value ? 1u : 0u;
    sortedItems[s + rank] = value;
}

// Every cheap rule except the distance test and exclusion-list binary searches.
inline bool bpPairAllowedCheap(thread const BroadphaseItem& a,
                               thread const BroadphaseItem& b,
                               device const float4* posLin,
                               constant CollisionParams& P) {
    if (a.owner == b.owner)
        return false;
    if (posLin[a.owner].w <= 0.0f && posLin[b.owner].w <= 0.0f)
        return false;
    if (!bpGroupsCollide(a, b, P) || !bpWorldsMeet(a, b))
        return false;
    return true;
}

// Exclusion-list binary searches; run after the cheap sphere/plane overlap test.
// `shapeExclusionCount` is zero when items are hierarchy proxies; their leaves are filtered on expansion.
inline bool bpPairExcluded(thread const BroadphaseItem& a,
                           thread const BroadphaseItem& b,
                           uint itemA,
                           uint itemB,
                           device const uint2* bodyExclusions,
                           device const uint2* shapeExclusions,
                           uint shapeExclusionCount,
                           constant CollisionParams& P) {
    if (bpPairListed(bodyExclusions, P.numExcludedBodyPairs, min(a.owner, b.owner), max(a.owner, b.owner)))
        return true;
    if (bpPairListed(shapeExclusions, shapeExclusionCount, min(itemA, itemB), max(itemA, itemB)))
        return true;
    return false;
}

// One global against a producer: 1 and the pair written at `slot` when they may meet and their
// bounds overlap.
inline bool bpWithinPlaneBound(thread const BroadphaseItem& shape, thread const BroadphaseItem& plane,
                               float3 shapeMinusPlane, device const float4* posAng, constant CollisionParams& P) {
    float3 n = q_rotate(posAng[plane.owner], float3(as_type<float2>(plane.reserved), plane.localCenterRadius.w));
    return !(dot(shapeMinusPlane, n) > shape.localCenterRadius.w + P.collisionMargin);
}

inline uint bpGlobalPair(thread const BroadphaseItem& itemA,
                         uint a,
                         float3 pa,
                         uint b,
                         device const BroadphaseItem* items,
                         device const float4* posLin,
                         device const float4* posAng,
                         device const uint2* bodyExclusions,
                         device const uint2* shapeExclusions,
                         uint shapeExclusionCount,
                         constant CollisionParams& P,
                         bool emit,
                         uint slot,
                         device uint2* pairs) {
    BroadphaseItem itemB = items[b];
    if (!bpPairAllowedCheap(itemA, itemB, posLin, P))
        return 0u;
    float3 dp = pa - bpItemCenter(posLin, posAng, itemB);
    float r = bpPairRadius(itemA, itemB, P);
    if ((itemA.flags | itemB.flags) & ITEM_PLANE) {
        if ((itemA.flags & itemB.flags) & ITEM_PLANE) return 0u;
        const bool first = (itemA.flags & ITEM_PLANE) != 0u;
        const BroadphaseItem plane = first ? itemA : itemB;
        const BroadphaseItem shape = first ? itemB : itemA;
        if (!bpWithinPlaneBound(shape, plane, first ? -dp : dp, posAng, P)) return 0u;
    } else if (dot(dp, dp) > r * r) return 0u;
    if (bpPairExcluded(itemA, itemB, a, b, bodyExclusions, shapeExclusions, shapeExclusionCount, P))
        return 0u;
    if (emit && slot < P.maxPairs)
        pairs[slot] = uint2(min(a, b), max(a, b));
    return 1u;
}

// The globals of one world are a small part of a batch's: `worldGlobals` lists the shared ones,
// then each world's, each list ascending, and `globalRanges` holds (start, count) of the shared
// list and then of every world's. A walk merges the shared list with one world's, which gives
// that world's globals in the order of the whole list.
struct BPGlobalWalk {
    uint shared, sharedEnd, own, ownEnd;
};
inline BPGlobalWalk bpGlobalWalk(device const uint* globalRanges, int world) {
    uint at = 2u * uint(world + 1);
    BPGlobalWalk walk;
    walk.shared = globalRanges[0];
    walk.sharedEnd = globalRanges[0] + globalRanges[1];
    walk.own = globalRanges[at];
    walk.ownEnd = globalRanges[at] + globalRanges[at + 1u];
    return walk;
}
inline bool bpNextGlobal(thread BPGlobalWalk& walk, device const uint* worldGlobals, thread uint& item) {
    if (walk.shared >= walk.sharedEnd && walk.own >= walk.ownEnd)
        return false;
    uint shared = walk.shared < walk.sharedEnd ? worldGlobals[walk.shared] : 0xffffffffu;
    uint own = walk.own < walk.ownEnd ? worldGlobals[walk.own] : 0xffffffffu;
    if (shared < own) {
        item = shared;
        walk.shared++;
    } else {
        item = own;
        walk.own++;
    }
    return true;
}

// Deterministic pair generation. Each producer (one hashed item, or one
// global item) first counts its accepted candidates; an exclusive scan
// assigns its output range; the emit pass repeats the same predicates and
// writes in cell order. Hashed producers pair with larger ids in the 27
// neighbour cells and with every global; global producers pair with larger
// global ids.
inline uint bpProcessProducer(device const float4* posLin,
                              device const float4* posAng,
                              device const BroadphaseItem* items,
                              device const uint* hashedIdx,
                              device const uint* cellStart,
                              device const uint* cellCount,
                              device const uint* cellItems,
                              device const uint* globalIdx,
                              device const uint2* bodyExclusions,
                              device const uint2* shapeExclusions,
                              uint shapeExclusionCount,
                              device const int4* itemCellCoordinate,
                              device const uint* worldGlobals,
                              device const uint* globalRanges,
                              constant CollisionParams& P,
                              uint producer,
                              bool emit,
                              uint outputBase,
                              device uint2* pairs) {
    uint count = 0;
    if (producer < P.numHashed) {
        uint a = hashedIdx[producer];
        BroadphaseItem itemA = items[a];
        float3 pa = bpItemCenter(posLin, posAng, itemA);
        int3 cc = cellCoord(pa, P.cellSize);
        for (int dz = -1; dz <= 1; dz++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    int3 neighborCell = cc + int3(dx, dy, dz);
                    uint h = cellHash(neighborCell, itemA.cellKey, P.gridHashSize);
                    uint s = cellStart[h], e = s + cellCount[h];
                    for (uint k = s; k < e; k++) {
                        uint b = cellItems[k];
                        // Hash buckets can alias spatial cells. Filtering by the
                        // exact cell also makes repeated bucket visits harmless.
                        if (any(itemCellCoordinate[b].xyz != neighborCell))
                            continue;
                        if (b <= a)
                            continue;
                        BroadphaseItem itemB = items[b];
                        if (!bpPairAllowedCheap(itemA, itemB, posLin, P))
                            continue;
                        float3 dp = pa - bpItemCenter(posLin, posAng, itemB);
                        float r = bpPairRadius(itemA, itemB, P);
                        if (dot(dp, dp) > r * r)
                            continue;
                        if (bpPairExcluded(itemA, itemB, a, b, bodyExclusions, shapeExclusions,
                                           shapeExclusionCount, P))
                            continue;
                        uint slot = outputBase + count;
                        if (emit && slot < P.maxPairs)
                            pairs[slot] = uint2(a, b);
                        count++;
                    }
                }
        // The globals this item can meet, in index order: every one for a shared item, else the
        // shared ones and its own world's.
        if (itemA.world < 0) {
            for (uint g = 0; g < P.numGlobals; g++)
                count += bpGlobalPair(itemA, a, pa, globalIdx[g], items, posLin, posAng, bodyExclusions,
                                      shapeExclusions, shapeExclusionCount, P, emit, outputBase + count, pairs);
        } else {
            BPGlobalWalk walk = bpGlobalWalk(globalRanges, itemA.world);
            uint b;
            while (bpNextGlobal(walk, worldGlobals, b))
                count += bpGlobalPair(itemA, a, pa, b, items, posLin, posAng, bodyExclusions, shapeExclusions,
                                      shapeExclusionCount, P, emit, outputBase + count, pairs);
        }
    } else {
        uint globalProducer = producer - P.numHashed;
        if (globalProducer >= P.numGlobals)
            return 0;
        uint a = globalIdx[globalProducer];
        BroadphaseItem itemA = items[a];
        float3 pa = bpItemCenter(posLin, posAng, itemA);
        // Later globals in index order (the list is ascending), of the worlds this one can meet.
        if (itemA.world < 0) {
            for (uint g = globalProducer + 1; g < P.numGlobals; g++)
                count += bpGlobalPair(itemA, a, pa, globalIdx[g], items, posLin, posAng, bodyExclusions,
                                      shapeExclusions, shapeExclusionCount, P, emit, outputBase + count, pairs);
        } else {
            BPGlobalWalk walk = bpGlobalWalk(globalRanges, itemA.world);
            uint b;
            while (bpNextGlobal(walk, worldGlobals, b)) {
                if (b > a)
                    count += bpGlobalPair(itemA, a, pa, b, items, posLin, posAng, bodyExclusions, shapeExclusions,
                                          shapeExclusionCount, P, emit, outputBase + count, pairs);
            }
        }
    }
    return count;
}

kernel void bp_count_pairs(device const float4* posLin [[buffer(0)]],
                           device const float4* posAng [[buffer(1)]],
                           device const BroadphaseItem* items [[buffer(2)]],
                           device const uint* hashedIdx [[buffer(3)]],
                           device const uint* cellStart [[buffer(4)]],
                           device const uint* cellCount [[buffer(5)]],
                           device const uint* cellItems [[buffer(6)]],
                           device const uint* globalIdx [[buffer(7)]],
                           device const uint2* bodyExclusions [[buffer(8)]],
                           device const uint2* shapeExclusions [[buffer(9)]],
                           constant uint& shapeExclusionCount [[buffer(10)]],
                           device uint* pairCounts [[buffer(11)]],
                           device uint2* pairs [[buffer(12)]],
                           constant CollisionParams& P [[buffer(13)]],
                           device const int4* itemCellCoordinate [[buffer(14)]],
                           device const uint* worldGlobals [[buffer(15)]],
                           device const uint* globalRanges [[buffer(16)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= P.numHashed + P.numGlobals)
        return;
    pairCounts[gid] = bpProcessProducer(posLin, posAng, items, hashedIdx, cellStart, cellCount, cellItems, globalIdx,
                                        bodyExclusions, shapeExclusions, shapeExclusionCount, itemCellCoordinate,
                                        worldGlobals, globalRanges, P, gid, false, 0, pairs);
}

kernel void bp_emit_pairs(device const float4* posLin [[buffer(0)]],
                          device const float4* posAng [[buffer(1)]],
                          device const BroadphaseItem* items [[buffer(2)]],
                          device const uint* hashedIdx [[buffer(3)]],
                          device const uint* cellStart [[buffer(4)]],
                          device const uint* cellCount [[buffer(5)]],
                          device const uint* cellItems [[buffer(6)]],
                          device const uint* globalIdx [[buffer(7)]],
                          device const uint2* bodyExclusions [[buffer(8)]],
                          device const uint2* shapeExclusions [[buffer(9)]],
                          constant uint& shapeExclusionCount [[buffer(10)]],
                          device const uint* pairStarts [[buffer(11)]],
                          device uint2* pairs [[buffer(12)]],
                          constant CollisionParams& P [[buffer(13)]],
                          device const int4* itemCellCoordinate [[buffer(14)]],
                          device const uint* worldGlobals [[buffer(15)]],
                          device const uint* globalRanges [[buffer(16)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= P.numHashed + P.numGlobals)
        return;
    (void)bpProcessProducer(posLin, posAng, items, hashedIdx, cellStart, cellCount, cellItems, globalIdx,
                            bodyExclusions, shapeExclusions, shapeExclusionCount, itemCellCoordinate, worldGlobals,
                            globalRanges, P, gid, true, pairStarts[gid], pairs);
}

// Record demand, clip the pair count to capacity and write the indirect
// dispatch arguments of the per-pair kernels (one thread per pair, 64 wide).
inline void bpWritePairCount(uint n, constant CollisionParams& P,
                             device atomic_uint* counters, device uint* dispatchArgs) {
    atomic_store_explicit(&counters[CTR_PAIR_CANDIDATES], n, memory_order_relaxed);
    n = min(n, P.maxPairs);
    atomic_store_explicit(&counters[CTR_PAIRS], n, memory_order_relaxed);
    dispatchArgs[0] = (n + 63) / 64;
    dispatchArgs[1] = 1;
    dispatchArgs[2] = 1;
    // The SDF query uses one 32-lane SIMD group per pair, two per dispatch group.
    dispatchArgs[3] = (n + 1u) / 2u;
    dispatchArgs[4] = 1;
    dispatchArgs[5] = 1;
    // The pair narrow phase uses one 32-thread threadgroup per pair.
    dispatchArgs[6] = n;
    dispatchArgs[7] = 1;
    dispatchArgs[8] = 1;
    // The solo primitive narrow phase uses 32 threads per threadgroup (16 KB TG SRAM).
    dispatchArgs[9] = (n + 31u) / 32u;
    dispatchArgs[10] = 1;
    dispatchArgs[11] = 1;
}

// Compact one bounded batch in the grid's original order. Keep the live
// half-space gate on the compound bound, before narrow-phase leaf tests.
kernel void bp_plane_schedule(device const uint4* schedule [[buffer(0)]],
                              device const BroadphaseItem* items [[buffer(1)]],
                              device const float4* posLin [[buffer(2)]],
                              device const float4* posAng [[buffer(3)]],
                              device uint2* pairs [[buffer(4)]],
                              device atomic_uint* counters [[buffer(5)]],
                              device uint* dispatchArgs [[buffer(6)]],
                              constant uint& count [[buffer(7)]], constant CollisionParams& P [[buffer(8)]],
                              uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                              uint group [[simdgroup_index_in_threadgroup]], uint width [[threads_per_threadgroup]],
                              uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup uint offsets[32], total;
    if (tid == 0) total = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint base = 0; base < count; base += width) {
        uint4 candidate = 0;
        uint keep = 0;
        if (base + tid < count) {
            candidate = schedule[base + tid];
            BroadphaseItem shape = items[candidate.x], plane = items[candidate.y];
            float3 d = bpItemCenter(posLin, posAng, shape) - bpItemCenter(posLin, posAng, plane);
            keep = uint((posLin[shape.owner].w > 0 || posLin[plane.owner].w > 0)
                        && bpWithinPlaneBound(shape, plane, d, posAng, P));
        }
        uint prefix = simd_prefix_exclusive_sum(keep), kept = simd_sum(keep);
        if (lane == 0) offsets[group] = kept;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint next = total;
            for (uint g = 0; g < groups; ++g) {
                uint size = offsets[g];
                offsets[g] = next;
                next += size;
            }
            total = next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint slot = offsets[group] + prefix;
        if (keep && slot < P.maxPairs) pairs[slot] = candidate.zw;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) bpWritePairCount(total, P, counters, dispatchArgs);
}

kernel void bp_finalize_pairs(device const uint* pairCounts [[buffer(0)]],
                              device const uint* pairStarts [[buffer(1)]],
                              device atomic_uint* counters [[buffer(2)]],
                              device uint* dispatchArgs [[buffer(3)]],
                              constant CollisionParams& P [[buffer(4)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid != 0u)
        return;
    uint producers = P.numHashed + P.numGlobals;
    uint n = producers == 0 ? 0 : pairStarts[producers - 1] + pairCounts[producers - 1];
    bpWritePairCount(n, P, counters, dispatchArgs);
}

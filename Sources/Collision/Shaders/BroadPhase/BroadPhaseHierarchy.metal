// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Broad-phase expansion for compound bodies. When any body owns several
// colliders of one collision domain, the grid (20_broadphase_grid.metal)
// pairs proxies instead of colliders: a proxy is a balanced body-local
// sphere-BVH subtree of at most HIERARCHY_MAX_LEAVES colliders. Each proxy
// pair is then expanded here into its overlapping leaf (collider) pairs.
// Count / scan / emit keeps the leaf-pair order deterministic.
// ============================================================================

// Leaves per proxy (RigidBroadphaseHierarchy.maxLeavesPerProxy in Swift).
// A leaf ordinal fits in four bits, so one byte encodes a leaf pair.
#define HIERARCHY_MAX_LEAVES 16u
// Leaf pairs one proxy pair can produce.
#define HIERARCHY_MAX_LEAF_PAIRS (HIERARCHY_MAX_LEAVES * HIERARCHY_MAX_LEAVES)
// Splitting one side per level gives a maximum paired depth of 8 and at most
// 9 pending entries for 16-leaf proxies; keep headroom.
#define BP_BVH_STACK_CAPACITY 16

struct ColliderBVHNodeGPU {
    float4 centerRadius; // body-local centre, bounding radius
    float4 halfExtent;   // body-local box half extent
    uint4 links;         // left, right, leaf collider, flags
};
// links.w: bit 0 leaf, bit 1 contains a hull, bits 2..5 leaf ordinal.
#define BVH_LEAF 1u
#define BVH_HULL 2u
#define BVH_ORDINAL_SHIFT 2u

inline float3 bpBVHWorldCenter(thread const ColliderBVHNodeGPU& node,
                               uint body,
                               device const float4* posLin,
                               device const float4* posAng) {
    return posLin[body].xyz + q_rotate(posAng[body], node.centerRadius.xyz);
}

inline float
bpBVHPairRadius(float radiusA, float radiusB, uint flagsA, uint flagsB, float speedBound, constant CollisionParams& P) {
    float result = radiusA + radiusB;
#if NPC_PREDICT
    return result + max(P.collisionMargin, min(P.predictiveMax, speedBound * P.dt));
#endif
    if (((flagsA | flagsB) & BVH_HULL) != 0u) {
        float cap = bpSpeculativeCap(radiusA, radiusB, P);
        result += P.collisionMargin + min(cap, speedBound * P.dt);
    } else {
        result += P.queryMargin;
    }
    return result;
}

// Expands a proxy pair by walking its two body-local sphere BVHs.
// When `emit` is true, writes accepted leaf pairs directly into `pairs[base..]`
// in deterministic traversal order (no per-thread 256-byte stack buffer).
// Returns the number of accepted leaf pairs, or > HIERARCHY_MAX_LEAF_PAIRS on
// stack overflow (which finalize reports as pair overflow).
template <bool Emit>
inline uint bpExpandHierarchyPair(uint2 proxyPair,
                                  device const BroadphaseItem* proxies,
                                  device const ColliderBVHNodeGPU* nodes,
                                  device const float4* posLin,
                                  device const float4* posAng,
                                  device const float4* velLin,
                                  device const float4* velAng,
                                  device const uint2* shapeExclusions,
                                  constant CollisionParams& P,
                                  device uint2* pairs,
                                  uint base,
                                  uint emitLimit) {
    const BroadphaseItem itemA = proxies[proxyPair.x];
    const BroadphaseItem itemB = proxies[proxyPair.y];
    const uint bodyA = itemA.owner;
    const uint bodyB = itemB.owner;
    const bool planePair = ((itemA.flags | itemB.flags) & ITEM_PLANE) != 0;

    // Hoist body poses, velocities, angular speeds, and rotation matrices once per proxy pair.
    const float3 pA = posLin[bodyA].xyz;
    const float3 pB = posLin[bodyB].xyz;
    const float4 qA = posAng[bodyA];
    const float4 qB = posAng[bodyB];
    const float3 rA0 = q_rotate(qA, float3(1, 0, 0));
    const float3 rA1 = q_rotate(qA, float3(0, 1, 0));
    const float3 rA2 = q_rotate(qA, float3(0, 0, 1));
    const float3 rB0 = q_rotate(qB, float3(1, 0, 0));
    const float3 rB1 = q_rotate(qB, float3(0, 1, 0));
    const float3 rB2 = q_rotate(qB, float3(0, 0, 1));
    const float3 absRA0 = abs(rA0), absRA1 = abs(rA1), absRA2 = abs(rA2);
    const float3 absRB0 = abs(rB0), absRB1 = abs(rB1), absRB2 = abs(rB2);
    const float3 vLinA = velLin[bodyA].xyz;
    const float3 vLinB = velLin[bodyB].xyz;
    const float3 wa = velAng[bodyA].xyz;
    const float3 wb = velAng[bodyB].xyz;
    const float wLenA = length(wa);
    const float wLenB = length(wb);

    uint2 stack[BP_BVH_STACK_CAPACITY];
    uint stackCount = 1u;
    stack[0] = uint2(itemA.node, itemB.node);
    uint count = 0u;
    while (stackCount > 0u) {
        uint2 nodePair = stack[--stackCount];
        ColliderBVHNodeGPU nodeA = nodes[nodePair.x];
        ColliderBVHNodeGPU nodeB = nodes[nodePair.y];
        const float3 locA = nodeA.centerRadius.xyz;
        const float3 locB = nodeB.centerRadius.xyz;
        const float3 offA = rA0 * locA.x + rA1 * locA.y + rA2 * locA.z;
        const float3 offB = rB0 * locB.x + rB1 * locB.y + rB2 * locB.z;
        const float3 centerA = pA + offA;
        const float3 centerB = pB + offB;
        const float radA = nodeA.centerRadius.w;
        const float radB = nodeB.centerRadius.w;
        const uint flagsA = nodeA.links.w;
        const uint flagsB = nodeB.links.w;

        if (!planePair) {
            // Cheap velocity-independent sphere envelope first.
            const float sphereRadius = bpBVHPairRadius(radA, radB, flagsA, flagsB, FLT_MAX, P);
            const float3 delta = centerA - centerB;
            if (dot(delta, delta) > sphereRadius * sphereRadius)
                continue;
            // Bound relative velocity at every descendant collider centre.
            // Angular inflation covers the subtree radius; the same velocities
            // feed the narrow phase's directional speculative contact gate.
            const float3 va = vLinA + cross(wa, offA);
            const float3 vb = vLinB + cross(wb, offB);
            const float speedBound = length(vb - va) + wLenA * radA + wLenB * radB;
            const float radius = bpBVHPairRadius(radA, radB, flagsA, flagsB, speedBound, P);
            // Tight compound bounds reject distant shelves/walls that overlap a
            // large enclosing sphere. Every pair keeps the narrow phase's
            // speculative reach along the box axes, so a fast face-on primitive
            // is not culled until it already overlaps.
            const float3 ha = nodeA.halfExtent.xyz;
            const float3 hb = nodeB.halfExtent.xyz;
            const float3 ea = absRA0 * ha.x + absRA1 * ha.y + absRA2 * ha.z;
            const float3 eb = absRB0 * hb.x + absRB1 * hb.y + absRB2 * hb.z;
            const float speculative = min(speedBound * P.dt, bpSpeculativeCap(radA, radB, P));
            const float padding = max(radius - radA - radB, speculative);
            if (any(abs(delta) > ea + eb + padding))
                continue;
        }

        const bool leafA = (flagsA & BVH_LEAF) != 0u;
        const bool leafB = (flagsB & BVH_LEAF) != 0u;
        if (leafA && leafB) {
            const uint colliderA = nodeA.links.z;
            const uint colliderB = nodeB.links.z;
            const uint lo = min(colliderA, colliderB);
            const uint hi = max(colliderA, colliderB);
            if (bpPairListed(shapeExclusions, P.numExcludedShapePairs, lo, hi))
                continue;
            if (Emit && count < emitLimit && base + count < P.maxPairs) {
                pairs[base + count] = uint2(lo, hi);
            }
            count++;
            continue;
        }

        const bool splitB = leafA || (!leafB && radB > radA);
        if (stackCount + 2u > BP_BVH_STACK_CAPACITY) {
            return HIERARCHY_MAX_LEAF_PAIRS + 1u;
        }
        if (splitB) {
            stack[stackCount++] = uint2(nodePair.x, nodeB.links.y);
            stack[stackCount++] = uint2(nodePair.x, nodeB.links.x);
        } else {
            stack[stackCount++] = uint2(nodeA.links.y, nodePair.y);
            stack[stackCount++] = uint2(nodeA.links.x, nodePair.y);
        }
    }
    return count;
}

kernel void bp_count_hierarchy_pairs(device const uint2* proxyPairs [[buffer(0)]],
                                     device const atomic_uint* counters [[buffer(1)]],
                                     device uint* pairCounts [[buffer(2)]],
                                     device const BroadphaseItem* proxies [[buffer(3)]],
                                     device const ColliderBVHNodeGPU* nodes [[buffer(4)]],
                                     device const float4* posLin [[buffer(5)]],
                                     device const float4* posAng [[buffer(6)]],
                                     constant CollisionParams& P [[buffer(8)]],
                                     constant uint& proxyPairCapacity [[buffer(9)]],
                                     device const float4* velLin [[buffer(10)]],
                                     device const float4* velAng [[buffer(11)]],
                                     device const uint2* shapeExclusions [[buffer(12)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= proxyPairCapacity)
        return;
    uint proxyCount = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    pairCounts[gid] = gid < proxyCount
        ? bpExpandHierarchyPair<false>(proxyPairs[gid], proxies, nodes, posLin, posAng, velLin, velAng,
                                       shapeExclusions, P, nullptr, 0u, 0u)
        : 0u;
}

kernel void bp_emit_hierarchy_pairs(device const uint2* proxyPairs [[buffer(0)]],
                                    device const atomic_uint* counters [[buffer(1)]],
                                    device const uint* pairStarts [[buffer(2)]],
                                    device const uint* pairCounts [[buffer(3)]],
                                    device const uint* proxyLeaves [[buffer(4)]],
                                    device uint2* pairs [[buffer(6)]],
                                    constant CollisionParams& P [[buffer(7)]],
                                    device const BroadphaseItem* proxies [[buffer(8)]],
                                    device const ColliderBVHNodeGPU* nodes [[buffer(9)]],
                                    device const float4* posLin [[buffer(10)]],
                                    device const float4* posAng [[buffer(11)]],
                                    device const float4* velLin [[buffer(12)]],
                                    device const float4* velAng [[buffer(13)]],
                                    device const uint2* shapeExclusions [[buffer(14)]],
                                    uint gid [[thread_position_in_grid]]) {
    (void)proxyLeaves;
    uint proxyCount = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    if (gid >= proxyCount)
        return;
    uint count = pairCounts[gid];
    // Skip empty proxy pairs and overflow (surfaced by finalize).
    if (count == 0u || count > HIERARCHY_MAX_LEAF_PAIRS)
        return;
    uint base = pairStarts[gid];
    uint2 proxy = proxyPairs[gid];
    // The same walk as the count's, at the same poses: the same leaf pairs in the same order.
    bpExpandHierarchyPair<true>(proxy, proxies, nodes, posLin, posAng, velLin, velAng, shapeExclusions, P, pairs, base,
                                count);
}

kernel void bp_finalize_hierarchy_pairs(device const uint* pairCounts [[buffer(0)]],
                                        device const uint* pairStarts [[buffer(1)]],
                                        device atomic_uint* counters [[buffer(2)]],
                                        device uint* dispatchArgs [[buffer(3)]],
                                        constant CollisionParams& P [[buffer(4)]],
                                        uint gid [[thread_position_in_grid]]) {
    // The rounded-up dispatch must not let a second thread read the leaf
    // count this thread writes as if it were the proxy count.
    if (gid != 0u)
        return;
    uint rawProxyCount = atomic_load_explicit(&counters[CTR_PAIR_CANDIDATES], memory_order_relaxed);
    uint proxyCount = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    uint n = proxyCount == 0u ? 0u : pairStarts[proxyCount - 1u] + pairCounts[proxyCount - 1u];
    if (rawProxyCount > P.maxPairs)
        n = max(n, P.maxPairs + 1u);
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

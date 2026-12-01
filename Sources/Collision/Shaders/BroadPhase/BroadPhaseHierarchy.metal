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

// Returns the number of accepted leaf pairs (written in traversal order as
// one byte each), or a value above HIERARCHY_MAX_LEAF_PAIRS on stack
// overflow, which finalize reports as pair overflow. The count and the
// emission each walk the pair: the walk is short, and keeping its bytes
// between the two took 256 bytes of every proxy pair.
inline uint bpExpandHierarchyPair(uint2 proxyPair,
                                  device const BroadphaseItem* proxies,
                                  device const ColliderBVHNodeGPU* nodes,
                                  device const float4* posLin,
                                  device const float4* posAng,
                                  device const float4* velLin,
                                  device const float4* velAng,
                                  device const uint2* shapeExclusions,
                                  constant CollisionParams& P,
                                  thread uchar* leafPairs) {
    uint bodyA = proxies[proxyPair.x].owner;
    uint bodyB = proxies[proxyPair.y].owner;
    uint2 stack[BP_BVH_STACK_CAPACITY];
    uint stackCount = 1u;
    stack[0] = uint2(proxies[proxyPair.x].node, proxies[proxyPair.y].node);
    const bool planePair = ((proxies[proxyPair.x].flags | proxies[proxyPair.y].flags) & ITEM_PLANE) != 0;
    uint count = 0u;
    while (stackCount > 0u) {
        uint2 nodePair = stack[--stackCount];
        ColliderBVHNodeGPU nodeA = nodes[nodePair.x];
        ColliderBVHNodeGPU nodeB = nodes[nodePair.y];
        float3 centerA = bpBVHWorldCenter(nodeA, bodyA, posLin, posAng);
        float3 centerB = bpBVHWorldCenter(nodeB, bodyB, posLin, posAng);
        // Bound relative velocity at every descendant collider centre.
        // Angular inflation covers the subtree radius; the same velocities
        // feed the narrow phase's directional speculative contact gate.
        float3 wa = velAng[bodyA].xyz, wb = velAng[bodyB].xyz;
        float3 va = velLin[bodyA].xyz + cross(wa, centerA - posLin[bodyA].xyz);
        float3 vb = velLin[bodyB].xyz + cross(wb, centerB - posLin[bodyB].xyz);
        float speedBound = length(vb - va) + length(wa) * nodeA.centerRadius.w + length(wb) * nodeB.centerRadius.w;
        float radius =
            bpBVHPairRadius(nodeA.centerRadius.w, nodeB.centerRadius.w, nodeA.links.w, nodeB.links.w, speedBound, P);
        // The sphere envelope ignores velocity; velocity refines the box
        // bound below.
        float sphereRadius =
            bpBVHPairRadius(nodeA.centerRadius.w, nodeB.centerRadius.w, nodeA.links.w, nodeB.links.w, FLT_MAX, P);
        if (!planePair && distance_squared(centerA, centerB) > sphereRadius * sphereRadius)
            continue;
        // Tight compound bounds reject distant shelves/walls that overlap a
        // large enclosing sphere. Every pair keeps the narrow phase's
        // speculative reach along the box axes, so a fast face-on primitive
        // is not culled until it already overlaps.
        float3 ha = nodeA.halfExtent.xyz, hb = nodeB.halfExtent.xyz;
        float3 ea = abs(q_rotate(posAng[bodyA], float3(ha.x, 0, 0))) + abs(q_rotate(posAng[bodyA], float3(0, ha.y, 0)))
                    + abs(q_rotate(posAng[bodyA], float3(0, 0, ha.z)));
        float3 eb = abs(q_rotate(posAng[bodyB], float3(hb.x, 0, 0))) + abs(q_rotate(posAng[bodyB], float3(0, hb.y, 0)))
                    + abs(q_rotate(posAng[bodyB], float3(0, 0, hb.z)));
        float speculative = min(speedBound * P.dt, bpSpeculativeCap(nodeA.centerRadius.w, nodeB.centerRadius.w, P));
        float padding = max(radius - nodeA.centerRadius.w - nodeB.centerRadius.w, speculative);
        if (!planePair && any(abs(centerA - centerB) > ea + eb + padding))
            continue;

        bool leafA = (nodeA.links.w & BVH_LEAF) != 0u;
        bool leafB = (nodeB.links.w & BVH_LEAF) != 0u;
        if (leafA && leafB) {
            uint colliderA = nodeA.links.z, colliderB = nodeB.links.z;
            if (bpPairListed(shapeExclusions, P.numExcludedShapePairs, min(colliderA, colliderB),
                             max(colliderA, colliderB)))
                continue;
            leafPairs[count] =
                uchar((nodeA.links.w >> BVH_ORDINAL_SHIFT) | ((nodeB.links.w >> BVH_ORDINAL_SHIFT) << 4));
            count++;
            continue;
        }

        bool splitB = leafA || (!leafB && nodeB.centerRadius.w > nodeA.centerRadius.w);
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
    uchar leafPairs[HIERARCHY_MAX_LEAF_PAIRS];
    pairCounts[gid] = gid < proxyCount ? bpExpandHierarchyPair(proxyPairs[gid], proxies, nodes, posLin, posAng, velLin,
                                                               velAng, shapeExclusions, P, leafPairs)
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
    uint proxyCount = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    if (gid >= proxyCount)
        return;
    uint count = pairCounts[gid];
    // Overflow is surfaced by finalize, never decoded as cached leaf data.
    if (count > HIERARCHY_MAX_LEAF_PAIRS)
        return;
    uint base = pairStarts[gid];
    uint2 proxy = proxyPairs[gid];
    // The same walk as the count's, at the same poses: the same leaf pairs in the same order.
    uchar leafPairs[HIERARCHY_MAX_LEAF_PAIRS];
    count = min(count, bpExpandHierarchyPair(proxy, proxies, nodes, posLin, posAng, velLin, velAng, shapeExclusions, P,
                                             leafPairs));
    for (uint i = 0; i < count && base + i < P.maxPairs; i++) {
        uint code = leafPairs[i];
        uint a = proxyLeaves[size_t(proxy.x) * HIERARCHY_MAX_LEAVES + (code & 15u)];
        uint b = proxyLeaves[size_t(proxy.y) * HIERARCHY_MAX_LEAVES + (code >> 4)];
        pairs[base + i] = uint2(min(a, b), max(a, b));
    }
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
}

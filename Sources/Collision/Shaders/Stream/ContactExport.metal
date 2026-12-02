// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Export of narrow-phase manifolds to the solver contact ABI of SteelCore
// (RigidContactRecord / RigidContactMaterial, RigidContactMetalBatch):
// MESH_MANIFOLD_CAPACITY record slots per pair, pair metadata, and a four-word header
// [pairs with contacts kept, pairs with contacts demanded, failure bits, 0].
// ============================================================================

// Header failure bits (header[2]); any nonzero value fails the batch closed.
#define EXPORT_FAILURE_GEOMETRY 1u       // reserved: no support-mapped query fails any more
#define EXPORT_FAILURE_CROSS_WORLD 2u    // a pair joined two different worlds
#define EXPORT_FAILURE_WORLD_CAPACITY 4u // a world demanded more than worldPairCapacity pairs
#define EXPORT_FAILURE_CONTACT_ROWS 16u
#define EXPORT_FAILURE_CANDIDATES 8u     // the broad phase found more candidate pairs than it holds

// Per-world failure words (worldFailures[world], P.worldFailureMode == 1).
#define WORLD_FAILURE_PAIR_CAPACITY 1u

struct RigidContactRecordGPU {
    int4 metadata;          // shapeA, shapeB, world, feature
    float4 pointAThickness; // body-local (replica-local world for static), thickness
    float4 pointBThickness;
    float4 normalFriction; // world A -> B, combined dynamic friction
};

inline float3
rigid_contact_witness(float3 stored, uint body, bool round, device const float4* posLin, device const float4* posAng) {
    float4 p = posLin[body];
    float4 q = posAng[body];
    if (p.w > 0.0f) {
        // Body-local already, except centred round primitives, which store
        // a world-space offset so they can roll.
        return round ? q_rotate(q_inv(q), stored) : stored;
    }
    // Static witnesses are world points in the public stream.
    return p.xyz + (round ? stored : q_rotate(q, stored));
}

// The stream holds the pairs that have contacts, in candidate order: a flag per
// candidate, an exclusive scan of the flags, then each such pair writes at its
// place. A candidate without contacts takes no room in it.
kernel void rigid_contact_flag_pairs(device const uint* manifoldOfPair [[buffer(0)]],
                                     device const atomic_uint* counters [[buffer(1)]],
                                     device uint* flags [[buffer(2)]],
                                     constant uint& candidateCapacity [[buffer(3)]],
                                     uint pair [[thread_position_in_grid]]) {
    if (pair >= candidateCapacity)
        return;
    uint pairCount = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    flags[pair] = pair < pairCount && manifoldOfPair[pair] != MANIFOLD_NONE ? 1u : 0u;
}

// Run-to-run order of the extra rows. The narrow phase takes a wide pair's extra rows from a
// shared arena in whichever order its threads arrive, and the solver pages follow arena order.
// Under run-to-run determinism each candidate's rows are counted here, rounded to whole pages
// as the narrow phase reserved them, and an exclusive scan in candidate order gives the export
// its place in the arena.
kernel void rigid_contact_flag_extra_rows(device const ContactManifold* manifolds [[buffer(0)]],
                                          device const uint* manifoldOfPair [[buffer(1)]],
                                          device const atomic_uint* counters [[buffer(2)]],
                                          device uint* extraRows [[buffer(3)]],
                                          constant uint& candidateCapacity [[buffer(4)]],
                                          uint pair [[thread_position_in_grid]]) {
    if (pair >= candidateCapacity)
        return;
    uint pairCount = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    uint rows = 0u;
    if (pair < pairCount && manifoldOfPair[pair] < MANIFOLD_OVERFLOW) {
        const uint count = manifolds[manifoldOfPair[pair]].header.z;
        if (count > MAX_CONTACTS)
            rows = (count - MAX_CONTACTS + MAX_CONTACTS - 1u) / MAX_CONTACTS * MAX_CONTACTS;
    }
    extraRows[pair] = rows;
}

kernel void rigid_contact_export(device const ContactManifold* manifolds [[buffer(0)]],
                                 device const atomic_uint* counters [[buffer(1)]],
                                 device const float4* posLin [[buffer(2)]],
                                 device const float4* posAng [[buffer(3)]],
                                 device const float* colliderRestitution [[buffer(4)]],
                                 constant CollisionParams& P [[buffer(5)]],
                                 device RigidContactRecordGPU* records [[buffer(6)]],
                                 device float2* materials [[buffer(7)]],
                                 device uint* pairContactCounts [[buffer(8)]],
                                 device int2* pairShapes [[buffer(9)]],
                                 device int* pairFeatures [[buffer(10)]],
                                 device const int2* shapeIdentities [[buffer(11)]],
                                 device const float4* worldOrigins [[buffer(12)]],
                                 device int* pairWorlds [[buffer(13)]],
                                 device atomic_uint* batchHeader [[buffer(14)]],
                                 device atomic_uint* worldPairDemand [[buffer(15)]],
                                 device atomic_uint* worldFailures [[buffer(16)]],
                                 device const uint* pairPlace [[buffer(17)]],
                                 constant uint& contactPairCapacity [[buffer(18)]],
                                 device const uint* manifoldOfPair [[buffer(19)]],
                                 device const ManifoldOverflowRow* overflow [[buffer(20)]],
                                 device uint* pairExtraStarts [[buffer(21)]],
                                 device const uint* orderedExtraStarts [[buffer(22)]],
                                 constant uint& orderedExtra [[buffer(23)]],
                                 uint candidate [[thread_position_in_grid]]) {
    uint pairCount = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    if (candidate >= pairCount || manifoldOfPair[candidate] >= MANIFOLD_OVERFLOW)
        return;

    device const ContactManifold& manifold = manifolds[manifoldOfPair[candidate]];
    uint count = min(manifold.header.z, uint(MESH_MANIFOLD_CAPACITY));
    if (count == 0u)
        return;
    // Its place among the pairs with contacts; past the capacity the header reports the demand.
    uint pair = pairPlace[candidate];
    if (pair >= contactPairCapacity)
        return;
    pairContactCounts[pair] = count;
    // The narrow phase's rows (source) and their place in the stream (extra): the same unless
    // run-to-run order moves them to the candidate-order scan.
    const uint source = manifold.colliders.z;
    const uint extra = orderedExtra != 0u ? orderedExtraStarts[candidate] : source;
    if (P.contactOverflowRows > 0u) pairExtraStarts[pair] = extra;

    uint bodyA = manifold.header.x;
    uint bodyB = manifold.header.y;
    uint shapeA = manifold.colliders.x;
    uint shapeB = manifold.colliders.y;
    int2 a = shapeIdentities[shapeA], b = shapeIdentities[shapeB];
    int world = a.y == -1 ? b.y : a.y;
    if (world < 0 || (b.y != -1 && b.y != world)) {
        atomic_fetch_or_explicit(&batchHeader[2], EXPORT_FAILURE_CROSS_WORLD, memory_order_relaxed);
        pairWorlds[pair] = -2; // The whole batch is rejected, never a partial world.
        return;
    }
    uint demand = atomic_fetch_add_explicit(&worldPairDemand[world], 1u, memory_order_relaxed);
    if (P.worldPairCapacity != 0u && demand >= P.worldPairCapacity) {
        // Isolated: only this world fails (its consumer drops its pairs);
        // otherwise the whole batch fails closed.
        if (P.worldFailureMode != 0u) {
            atomic_fetch_or_explicit(&worldFailures[world], WORLD_FAILURE_PAIR_CAPACITY, memory_order_relaxed);
        } else {
            atomic_fetch_or_explicit(&batchHeader[2], EXPORT_FAILURE_WORLD_CAPACITY, memory_order_relaxed);
        }
    }
    pairWorlds[pair] = world;
    pairShapes[pair] = int2(a.x, b.x);
    float3 origin = worldOrigins[world].xyz;
    bool roundA = (manifold.header.w & MANIFOLD_ROUND_A) != 0u;
    bool roundB = (manifold.header.w & MANIFOLD_ROUND_B) != 0u;
    float restitution =
        combine_restitution(colliderRestitution[shapeA], colliderRestitution[shapeB], P.restitutionCombineMode);

    for (uint contact = 0u; contact < count; ++contact) {
        const bool inlineRow = contact < MAX_CONTACTS;
        const uint extraRow = extra + contact - MAX_CONTACTS;
        const uint sourceRow = source + contact - MAX_CONTACTS;
        const uint index = inlineRow ? pair * MAX_CONTACTS + contact : contactPairCapacity * MAX_CONTACTS + extraRow;
        const float4 anchorA = inlineRow ? manifold.anchorA[contact] : overflow[sourceRow].anchorA;
        const float4 anchorB = inlineRow ? manifold.anchorB[contact] : overflow[sourceRow].anchorB;
        RigidContactRecordGPU record;
        record.metadata = int4(a.x, b.x, world, as_type<int>(anchorA.w));
        pairFeatures[index] = record.metadata.w;
        record.pointAThickness =
            float4(rigid_contact_witness(anchorA.xyz, bodyA, roundA, posLin, posAng), manifold.material.y);
        record.pointBThickness =
            float4(rigid_contact_witness(anchorB.xyz, bodyB, roundB, posLin, posAng), manifold.material.z);
        if (posLin[bodyA].w == 0.0f)
            record.pointAThickness.xyz -= origin;
        if (posLin[bodyB].w == 0.0f)
            record.pointBThickness.xyz -= origin;
        record.normalFriction = manifold.normalFriction;
        if ((manifold.header.w & MANIFOLD_POINT_NORMALS) != 0u)
            record.normalFriction.xyz = unpack_contact_normal(as_type<uint>(anchorB.w));
        records[index] = record;
        materials[index] = float2(restitution, manifold.material.x);
    }
}

// Dispatched once per detection, including an empty one; later pair exports
// OR their failures into header[2].
kernel void rigid_contact_export_header(device const atomic_uint* counters [[buffer(0)]],
                                        device uint* header [[buffer(1)]],
                                        device const uint* pairsWithContacts [[buffer(2)]],
                                        constant uint& contactPairCapacity [[buffer(3)]],
                                        constant uint& extraCapacity [[buffer(4)]],
                                        uint gid [[thread_position_in_grid]]) {
    if (gid != 0)
        return;
    header[0] = min(pairsWithContacts[0], contactPairCapacity);
    header[1] = pairsWithContacts[0];
    uint failure = 0u;
    if (atomic_load_explicit(&counters[CTR_PAIR_CANDIDATES], memory_order_relaxed)
        > atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed))
        failure |= EXPORT_FAILURE_CANDIDATES;
    const uint used = atomic_load_explicit(&counters[CTR_OVERFLOW_ROWS], memory_order_relaxed);
    if (used > extraCapacity) failure |= EXPORT_FAILURE_CONTACT_ROWS;
    header[2] = failure;
    header[3] = min(used, extraCapacity);
}

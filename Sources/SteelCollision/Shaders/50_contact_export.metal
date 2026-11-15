#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Export of narrow-phase manifolds to the solver contact ABI of SteelCore
// (RigidContactRecord / RigidContactMaterial, RigidContactMetalBatch):
// MAX_CONTACTS record slots per pair, pair metadata, and a four-word header
// [kept pairs, demanded pairs, failure bits, 0].
// ============================================================================

// Header failure bits (header[2]); any nonzero value fails the batch closed.
#define EXPORT_FAILURE_GEOMETRY 1u       // a support-mapped query had no certified witness
#define EXPORT_FAILURE_CROSS_WORLD 2u    // a pair joined two different worlds
#define EXPORT_FAILURE_WORLD_CAPACITY 4u // a world demanded more than worldPairCapacity pairs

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
                                 uint pair [[thread_position_in_grid]]) {
    uint pairCount = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    if (pair >= pairCount)
        return;

    device const ContactManifold& manifold = manifolds[pair];
    uint count = min(manifold.header.z, uint(MAX_CONTACTS));
    pairContactCounts[pair] = count;
    if (count == 0u)
        return;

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
        uint index = pair * uint(MAX_CONTACTS) + contact;
        RigidContactRecordGPU record;
        record.metadata = int4(a.x, b.x, world, as_type<int>(manifold.anchorA[contact].w));
        pairFeatures[index] = record.metadata.w;
        record.pointAThickness =
            float4(rigid_contact_witness(manifold.anchorA[contact].xyz, bodyA, roundA, posLin, posAng), 0.0f);
        record.pointBThickness =
            float4(rigid_contact_witness(manifold.anchorB[contact].xyz, bodyB, roundB, posLin, posAng), 0.0f);
        if (posLin[bodyA].w == 0.0f)
            record.pointAThickness.xyz -= origin;
        if (posLin[bodyB].w == 0.0f)
            record.pointBThickness.xyz -= origin;
        record.normalFriction = manifold.normalFriction;
        records[index] = record;
        materials[index] = float2(restitution, manifold.material.x);
    }
}

// Dispatched once per detection, including an empty one; later pair exports
// OR their failures into header[2].
kernel void rigid_contact_export_header(device const atomic_uint* counters [[buffer(0)]],
                                        device uint* header [[buffer(1)]],
                                        uint gid [[thread_position_in_grid]]) {
    if (gid != 0)
        return;
    header[0] = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    header[1] = atomic_load_explicit(&counters[CTR_PAIR_CANDIDATES], memory_order_relaxed);
    header[2] = atomic_load_explicit(&counters[CTR_CONVEX_QUERY_FAILURE], memory_order_relaxed) > 0
                    ? EXPORT_FAILURE_GEOMETRY
                    : 0u;
    header[3] = 0;
}

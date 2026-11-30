#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Narrow-phase kernels of the pairs the shared pair narrow phase does not take
// (PairNarrowPhase.metal takes every other pair): mesh SDF pairs, one SIMD
// group per pair, and tori, one thread per pair. Each writes the
// ContactManifold of its pairs and skips the rest of the pair stream.
// ============================================================================

#if !NP_ENABLE_MESH_SDF
struct MeshSDFCollider;
#endif

template <bool SDF_PASS>
inline void npCollidePass(device const float4* posLin,
                          device const float4* posAng,
                          device const float4* velLin,
                          device const float4* velAng,
                          device const uint2* pairs,
                          device atomic_uint* counters,
                          device ContactManifold* manifolds,
                          constant CollisionParams& P,
                          device const uint* colliderOwner,
                          device const uint* shapeType,
                          device const float4* shape, // xyz size, w bounding radius
                          device const float4* colliderLocalPosition,
                          device const float4* colliderLocalRotation,
                          device const float4* colliderFriction,
                          device const uint2* colliderHullRange,
                          device const float4* convexHullVertices,
                          device uint* manifoldOfPair,
                          uint manifoldCapacity,
                          uint gid,
                          device const MeshSDFCollider* fields = nullptr,
                          device const float* distances = nullptr,
                          device const float4* samples = nullptr,
                          uint lane = 0u, uint width = 1u, threadgroup atomic_uint* edgeBins = nullptr,
                          threadgroup MeshContactRow* meshRows = nullptr,
                          device ManifoldOverflowRow* overflow = nullptr) {
    uint numPairs = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    if (gid >= numPairs)
        return;

    const uint2 pair = pairs[gid];
    const uint stA = shapeType[pair.x] & SHAPE_KIND_MASK, stB = shapeType[pair.y] & SHAPE_KIND_MASK;
    const bool sdfPair = stA == SHAPE_MESH_SDF || stB == SHAPE_MESH_SDF;
    const bool torusPair = stA == SHAPE_TORUS || stB == SHAPE_TORUS;
    // Reject the other kernels' pairs before loading poses.
    if (SDF_PASS != sdfPair || (!SDF_PASS && !torusPair))
        return;

    const NPPair p = npLoadPair(pair, stA, stB, posLin, posAng, velLin, velAng, colliderOwner, shape,
                                colliderLocalPosition, colliderLocalRotation);
    const bool roundA = (shapeType[p.ia] & COLLIDER_WORLD_ROUND_ANCHOR) != 0u;
    const bool roundB = (shapeType[p.ib] & COLLIDER_WORLD_ROUND_ANCHOR) != 0u;
    const NPPairMargins margins = npPairMargins(p, P, colliderLocalPosition, colliderFriction, velAng);
    NPPairContacts primitive;
#if NP_ENABLE_MESH_SDF
    MeshContactOutput mesh{meshRows, 0u, float3(0)};
    if (SDF_PASS) {
        const MeshSDFPair query{
            NPCShape{p.ia, p.stA, p.centerA, p.qA, p.shapeA},
            NPCShape{p.ib, p.stB, p.centerB, p.qB, p.shapeB},
            p.stA == SHAPE_HULL ? colliderHullRange[p.ia] : uint2(0),
            p.stB == SHAPE_HULL ? colliderHullRange[p.ib] : uint2(0)};
        const MeshSDFMotion motion{{P.dt * p.vA, P.dt * p.vB}, {P.dt * p.omegaA, P.dt * p.omegaB}};
        meshPairContactsForStep(query, motion, margins.margins, margins.baseGap, margins.params.collisionMargin,
                                convexHullVertices, fields, distances, samples, lane, width, mesh, edgeBins);
        if (lane != 0u) return;
    } else
#endif
    if (p.stA == SHAPE_PLANE || p.stB == SHAPE_PLANE) {
        npTorusPlaneContacts(p, margins.params.collisionMargin, primitive);
    } else {
        npTorusPairContacts(p, margins.params, primitive);
    }
#if NP_ENABLE_MESH_SDF
    NPManifoldView found{SDF_PASS ? nullptr : primitive.contacts, meshRows,
                         SDF_PASS ? int(mesh.count) : primitive.count, SDF_PASS ? mesh.normalBA : primitive.normalBA};
#else
    NPManifoldView found{primitive.contacts, nullptr, primitive.count, primitive.normalBA};
#endif
    npKeepWithinGaps(found, p, margins, P, colliderFriction, velAng);
    npPublishManifold(found, p, roundA, roundB, gid, SDF_PASS, counters, manifolds, manifoldOfPair, manifoldCapacity,
                      colliderFriction, P, overflow);
}

// Torus pairs: one thread per pair.
kernel void np_collide_torus(
    device const float4* posLin [[buffer(0)]], device const float4* posAng [[buffer(1)]],
    device const float4* velLin [[buffer(2)]], device const float4* velAng [[buffer(3)]],
    device const uint2* pairs [[buffer(4)]], device atomic_uint* counters [[buffer(5)]],
    device ContactManifold* manifolds [[buffer(6)]], constant CollisionParams& P [[buffer(7)]],
    device const uint* colliderOwner [[buffer(8)]], device const uint* shapeType [[buffer(9)]],
    device const float4* shape [[buffer(10)]], device const float4* colliderLocalPosition [[buffer(11)]],
    device const float4* colliderLocalRotation [[buffer(12)]],
    device const float4* colliderFriction [[buffer(13)]], device const uint2* colliderHullRange [[buffer(14)]],
    device const float4* convexHullVertices [[buffer(15)]],
    device uint* manifoldOfPair [[buffer(22)]], constant uint& manifoldCapacity [[buffer(23)]],
    uint gid [[thread_position_in_grid]]) {
    npCollidePass<false>(posLin, posAng, velLin, velAng, pairs, counters, manifolds, P, colliderOwner, shapeType, shape,
                         colliderLocalPosition, colliderLocalRotation, colliderFriction, colliderHullRange,
                         convexHullVertices, manifoldOfPair, manifoldCapacity, gid);
}

#if NP_ENABLE_MESH_SDF
kernel void np_collide_mesh_sdf(
        device const float4* posLin [[buffer(0)]], device const float4* posAng [[buffer(1)]],
        device const float4* velLin [[buffer(2)]], device const float4* velAng [[buffer(3)]],
        device const uint2* pairs [[buffer(4)]], device atomic_uint* counters [[buffer(5)]],
        device ContactManifold* manifolds [[buffer(6)]], constant CollisionParams& P [[buffer(7)]],
        device const uint* colliderOwner [[buffer(8)]], device const uint* shapeType [[buffer(9)]],
        device const float4* shape [[buffer(10)]], device const float4* colliderLocalPosition [[buffer(11)]],
        device const float4* colliderLocalRotation [[buffer(12)]],
        device const float4* colliderFriction [[buffer(13)]], device const uint2* colliderHullRange [[buffer(14)]],
        device const float4* convexHullVertices [[buffer(15)]],
        device uint* manifoldOfPair [[buffer(22)]], constant uint& manifoldCapacity [[buffer(23)]],
        device const MeshSDFCollider* fields [[buffer(24)]],
        device const float* distances [[buffer(25)]],
        device const float4* samples [[buffer(26)]],
        device ManifoldOverflowRow* overflow [[buffer(27)]],
        uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint width [[threads_per_simdgroup]], uint simdGroup [[simdgroup_index_in_threadgroup]]) {
    // The 64-thread dispatch owns two independent 32-lane pair queries.
    threadgroup atomic_uint edgeBins[2][meshEdgeSlots];
    threadgroup MeshContactRow meshRows[2][MESH_MANIFOLD_CAPACITY];
    npCollidePass<true>(posLin, posAng, velLin, velAng, pairs, counters, manifolds, P, colliderOwner,
                        shapeType, shape, colliderLocalPosition, colliderLocalRotation, colliderFriction,
                        colliderHullRange, convexHullVertices, manifoldOfPair, manifoldCapacity,
                        gid / width, fields, distances, samples, lane, width, edgeBins[simdGroup], meshRows[simdGroup], overflow);
}
#endif

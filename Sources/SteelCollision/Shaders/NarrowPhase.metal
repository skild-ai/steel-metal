#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Mesh SDF pairs, one SIMD group per pair: the pairs the shared pair narrow
// phase (PairNarrowPhase.metal) does not take. Writes the ContactManifold of
// its pairs and skips the rest of the pair stream.
// ============================================================================

#if NP_ENABLE_MESH_SDF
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
                          thread const SerialHullTables& hulls,
                          device uint* manifoldOfPair,
                          uint manifoldCapacity,
                          uint gid,
                          device const MeshSDFCollider* fields = nullptr,
                          device const float* distances = nullptr,
                          device const float4* samples = nullptr,
                          uint lane = 0u, uint width = 1u, uint group = 0u, uint groups = 1u,
                          threadgroup atomic_uint* edgeBins = nullptr, threadgroup uint* winners = nullptr,
                          threadgroup MeshContactRow* meshRows = nullptr,
                          device ManifoldOverflowRow* overflow = nullptr) {
    uint numPairs = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    if (gid >= numPairs)
        return;

    const uint2 pair = pairs[gid];
    const uint stA = shapeType[pair.x] & SHAPE_KIND_MASK, stB = shapeType[pair.y] & SHAPE_KIND_MASK;
    const bool sdfPair = stA == SHAPE_MESH_SDF || stB == SHAPE_MESH_SDF;
    // Reject the other kernel's pairs before loading poses.
    if (!sdfPair)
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
        const MeshSDFPair query{NPCShape{p.ia, p.stA, p.centerA, p.qA, p.shapeA},
                                NPCShape{p.ib, p.stB, p.centerB, p.qB, p.shapeB},
                                hulls.query_collider(p.ia), hulls.query_collider(p.ib)};
        const MeshQueryData data{fields, distances, samples, hulls.query_ranges(), hulls.query_vertices()};
        meshPairContacts(query, margins.params.collisionMargin, margins.margins, data, hulls, lane, width, group, groups,
                         mesh, edgeBins, winners);
        if (lane != 0u || group != 0u) return;
    }
#endif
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

kernel void np_collide_mesh_sdf(
        device const float4* posLin [[buffer(0)]], device const float4* posAng [[buffer(1)]],
        device const float4* velLin [[buffer(2)]], device const float4* velAng [[buffer(3)]],
        device const uint2* pairs [[buffer(4)]], device atomic_uint* counters [[buffer(5)]],
        device ContactManifold* manifolds [[buffer(6)]], constant CollisionParams& P [[buffer(7)]],
        device const uint* colliderOwner [[buffer(8)]], device const uint* shapeType [[buffer(9)]],
        device const float4* shape [[buffer(10)]], device const float4* colliderLocalPosition [[buffer(11)]],
        device const float4* colliderLocalRotation [[buffer(12)]],
        device const float4* colliderFriction [[buffer(13)]],
        device const float4* records [[buffer(14)]], device const uint* colliderHulls [[buffer(15)]],
        device const uint4* hulls [[buffer(16)]], device const float4* hullBounds [[buffer(17)]],
        device const uint2* hullEdges [[buffer(18)]], device const float4* vertices [[buffer(19)]],
        device const float4* planes [[buffer(20)]], device const uint2* faces [[buffer(21)]],
        device uint* manifoldOfPair [[buffer(22)]], constant uint& manifoldCapacity [[buffer(23)]],
        device const uint* faceVertices [[buffer(28)]], device const uint4* edges [[buffer(29)]],
        device const MeshSDFCollider* fields [[buffer(24)]],
        device const float* distances [[buffer(25)]],
        device const float4* samples [[buffer(26)]],
        device ManifoldOverflowRow* overflow [[buffer(27)]],
        uint pairIndex [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint width [[threads_per_simdgroup]], uint simdGroup [[simdgroup_index_in_threadgroup]],
        uint simdGroups [[simdgroups_per_threadgroup]]) {
    // One threadgroup per pair; its SIMD groups split the pair's candidates (MeshContacts.metal).
    threadgroup atomic_uint edgeBins[meshMaxSimdGroups * meshReductionSlots];
    threadgroup uint winners[3u * meshReductionSlots];
    threadgroup MeshContactRow meshRows[MESH_MANIFOLD_CAPACITY];
    npCollidePass<true>(posLin, posAng, velLin, velAng, pairs, counters, manifolds, P, colliderOwner,
                        shapeType, shape, colliderLocalPosition, colliderLocalRotation, colliderFriction,
                        SerialHullTables{records, colliderHulls, hulls, hullBounds, hullEdges, vertices, planes, faces,
                                         faceVertices, edges},
                        manifoldOfPair, manifoldCapacity,
                        pairIndex, fields, distances, samples, lane, width, simdGroup, min(simdGroups, meshMaxSimdGroups),
                        edgeBins, winners, meshRows, overflow);
}
#endif

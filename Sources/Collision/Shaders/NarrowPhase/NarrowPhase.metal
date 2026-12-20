// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Mesh SDF pairs, one threadgroup of up to eight SIMD groups per pair: the pairs the shared pair narrow
// phase (PairNarrowPhase.metal) does not take. Writes the ContactManifold of
// its pairs and skips the rest of the pair stream.
// ============================================================================

#if NP_ENABLE_MESH_SDF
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
                          device ManifoldOverflowRow* overflow = nullptr,
                          uint chunk = 0u, uint chunkCount = 1u,
                          device uint2* chunkScratch = nullptr) {
    uint numPairs = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    if (gid >= numPairs)
        return;

    const uint2 pair = pairs[gid];
    const uint stA = shapeType[pair.x] & SHAPE_KIND_MASK, stB = shapeType[pair.y] & SHAPE_KIND_MASK;
    const bool bothMesh = stA == SHAPE_MESH_SDF && stB == SHAPE_MESH_SDF;
    if (chunkCount > 1u) {
        // Pass 1: split mesh-mesh feature-edge pairs across `chunkCount` threadgroups.
        if (!bothMesh)
            return;
        const NPPair p = npLoadPair(pair, stA, stB, posLin, posAng, velLin, velAng, colliderOwner, shape,
                                    colliderLocalPosition, colliderLocalRotation);
        const NPPairMargins margins = npPairMargins(p, P, colliderLocalPosition, colliderFriction, velAng);
        const MeshSDFPair query{NPCShape{p.ia, p.stA, p.centerA, p.qA, p.shapeA},
                                NPCShape{p.ib, p.stB, p.centerB, p.qB, p.shapeB},
                                hulls.query_collider(p.ia), hulls.query_collider(p.ib)};
        const MeshQueryData data{fields, distances, samples, hulls.query_ranges(), hulls.query_vertices()};
        meshPairEdgeChunk(query, margins.params.collisionMargin, margins.margins, data, hulls, lane, width, group,
                          groups, chunk, chunkCount, edgeBins, winners,
                          chunkScratch + 1u + (gid * chunkCount + chunk) * meshReductionSlots);
        return;
    }
    const bool sdfPair = stA == SHAPE_MESH_SDF || stB == SHAPE_MESH_SDF;
    // Reject the other kernel's pairs before loading poses.
    if (!sdfPair)
        return;

    const NPPair p = npLoadPair(pair, stA, stB, posLin, posAng, velLin, velAng, colliderOwner, shape,
                                colliderLocalPosition, colliderLocalRotation);
    const bool roundA = (shapeType[p.ia] & COLLIDER_WORLD_ROUND_ANCHOR) != 0u;
    const bool roundB = (shapeType[p.ib] & COLLIDER_WORLD_ROUND_ANCHOR) != 0u;
    const NPPairMargins margins = npPairMargins(p, P, colliderLocalPosition, colliderFriction, velAng);
    MeshContactOutput mesh{meshRows, 0u, float3(0)};
    const MeshSDFPair query{NPCShape{p.ia, p.stA, p.centerA, p.qA, p.shapeA},
                            NPCShape{p.ib, p.stB, p.centerB, p.qB, p.shapeB},
                            hulls.query_collider(p.ia), hulls.query_collider(p.ib)};
    const MeshQueryData data{fields, distances, samples, hulls.query_ranges(), hulls.query_vertices()};
    const uint2 split = chunkScratch != nullptr ? chunkScratch[0] : uint2(0u, 1u);
    if (bothMesh && gid < split.x && split.y > 1u) {
        meshPairContactsFromChunks(query, margins.params.collisionMargin, margins.margins, data, hulls, lane, width,
                                   group, groups, split.y,
                                   chunkScratch + 1u + gid * split.y * meshReductionSlots, mesh, winners);
    } else {
        meshPairContacts(query, margins.params.collisionMargin, margins.margins, data, hulls, lane, width, group,
                         groups, mesh, edgeBins, winners);
    }
    if (lane != 0u || group != 0u) return;
    NPManifoldView found{nullptr, meshRows, int(mesh.count), mesh.normalBA};
    npKeepWithinGaps(found, p, margins, P, colliderFriction, velAng);
    npPublishManifold(found, p, roundA, roundB, gid, true, counters, manifolds, manifoldOfPair, manifoldCapacity,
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
        device uint2* chunkScratch [[buffer(30)]],
        uint3 tgid [[threadgroup_position_in_grid]], uint3 gridSize [[threadgroups_per_grid]],
        uint lane [[thread_index_in_simdgroup]],
        uint width [[threads_per_simdgroup]], uint simdGroup [[simdgroup_index_in_threadgroup]],
        uint simdGroups [[simdgroups_per_threadgroup]]) {
    // Pass 1 (gridSize.y > 1): split mesh-mesh pairs across `gridSize.y` threadgroups of up to eight SIMD groups.
    // Pass 2 (gridSize.y == 1): one threadgroup per pair merges chunk winners or runs single-group mesh queries.
    threadgroup atomic_uint edgeBins[meshMaxSimdGroups * meshReductionSlots];
    threadgroup uint winners[3u * meshReductionSlots];
    threadgroup MeshContactRow meshRows[MESH_MANIFOLD_CAPACITY];
    npCollidePass(posLin, posAng, velLin, velAng, pairs, counters, manifolds, P, colliderOwner,
                        shapeType, shape, colliderLocalPosition, colliderLocalRotation, colliderFriction,
                        SerialHullTables{records, colliderHulls, hulls, hullBounds, hullEdges, vertices, planes, faces,
                                         faceVertices, edges},
                        manifoldOfPair, manifoldCapacity,
                        tgid.x, fields, distances, samples, lane, width, simdGroup, min(simdGroups, meshMaxSimdGroups),
                        edgeBins, winners, meshRows, overflow, tgid.y, gridSize.y, chunkScratch);
}
#endif

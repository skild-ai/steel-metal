// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// The serial producer's pair narrow phase: every pair but mesh SDF pairs
// (NarrowPhase.metal) runs the shared narrow phase of
// PackedNarrowPhase.metal, the one the colored step runs, on the producer's
// buffers. One threadgroup of 32 threads takes one pair at a time; lane 0
// collects the pair's contacts and writes its ContactManifold.
//
// Compiled as its own library (CollisionShaderLibrary): CollisionTypes,
// SupportMapping, ManifoldWriter, PackedNarrowPhaseSupport, PackedNarrowPhase
// and this file, with the colored step's support-mapping switches.
// ============================================================================

inline float npSpeculativeReach(thread const NPPair& p, thread const NPPairMargins& margins) {
#if NPC_PREDICT
    return 0.0f;
#else
    return min(0.25f, max(4.0f * margins.params.collisionMargin, 3.0f * min(abs(p.shapeA.w), abs(p.shapeB.w))));
#endif
}

// The producer's buffers as the shared narrow phase reads them (PairGeometryUpload.swift).
struct SerialPairScene {
    device const float4* records; // per collider: (Newton type, scale), (primitive kind, radius, half height, 0)
    device const uint* collider_hulls;
    device const uint4* hulls;       // first vertex, vertex count, first face, face count
    device const float4* bounds;     // per hull: centre, half extent
    device const uint2* hull_edges;  // first edge, edge count
    device const float4* vertices;
    device const float4* planes;
    device const uint2* faces;       // first loop entry, loop length
    device const uint* face_vertices;
    device const uint4* edges;       // v0, v1, face 0, face 1
    device const uint2* vert_adj_ranges;   // per vertex: (first neighbor, neighbor count)
    device const uint* vert_adj_neighbors; // hull-local neighbor vertex indices
    device const float4* colliderLocalPosition; // w: the collider's gap
    device const float4* posLin;     // w: 1 dynamic, 0 fixed
    device const uint* colliderOwner;
    constant CollisionParams& P;
    device const uint2* pairs;
    // The pair.
    uint2 pair;
    float3 center[2];
    float4 orientation[2];
    float3 velocity[2];  // at the colliders' centres
    float margin;        // the pair's contact margin (NPPairMargins)
    float speculative;   // the most an approach may add to it within the step
    // Its contacts: witnesses on the pair's first and second collider, normals from first to second.
    threadgroup NPContact* contacts;
    threadgroup float3* normals;
    int count;

    float3 hull_vertex(uint hull, uint i) const { return vertices[hulls[hull].x + i].xyz; }
    uint vertex_count(uint hull) const { return hulls[hull].y; }
    uint first_face(uint hull) const { return hulls[hull].z; }
    uint face_count(uint hull) const { return hulls[hull].w; }
    float4 face_plane(uint face) const { return planes[face]; }
    uint loop_start(uint face) const { return faces[face].x; }
    uint loop_count(uint face) const { return faces[face].y; }
    uint loop_vertex(uint k) const { return face_vertices[k]; }
    uint edge_count(uint hull) const { return hull_edges[hull].y; }
    uint4 edge(uint hull, uint k) const { return edges[hull_edges[hull].x + k]; }
    float3 hull_centre(uint hull) const { return bounds[hull * 2u].xyz; }
    float3 hull_half(uint hull) const { return bounds[hull * 2u + 1u].xyz; }
    uint hull_seed(uint hull) const { return as_type<uint>(bounds[hull * 2u].w); }
    uint2 vert_adj_range(uint hull, uint v) const { return vert_adj_ranges[hulls[hull].x + v]; }
    uint vert_adj_neighbor(uint k) const { return vert_adj_neighbors[k]; }

    uint2 pair_shapes(uint index) const { return pairs[index]; }
    float4 geometry_record(uint shape) const { return records[shape * 2u]; }
    float4 primitive(uint shape) const { return records[shape * 2u + 1u]; }
    uint hull_of(uint shape) const { return collider_hulls[shape]; }
    float gap(uint shape) const { return colliderLocalPosition[shape].w; }
    float3 position(uint shape) const { return center[shape == pair.x ? 0 : 1]; }
    float4 rotation(uint shape) const { return orientation[shape == pair.x ? 0 : 1]; }
    bool fixed(uint shape) const { return posLin[colliderOwner[shape]].w == 0.0f; }
    float3 gravity(uint) const { return float3(P.gravityX, P.gravityY, P.gravityZ); }
    // The contact margin, widened by how far the pair can close within the step (capped): the
    // query looks that far, and `emit` keeps what each contact's own approach reaches.
    float threshold(uint, uint) const {
        return margin + min(length(velocity[0] - velocity[1]) * P.dt, speculative);
    }

    // The seed of a pair's contact keys (the solver's feature ids): the shapes' places in the pair,
    // so a replica's contacts keep their features in every world.
    uint key_seed(uint sa, uint sb) const {
        return (sa == pair.x ? 0u : 1u) * 7919u + (sb == pair.x ? 0u : 1u) * 104729u;
    }
    // Support-mapped queries read the hull headers as (first vertex, count) ranges.
    uint query_collider(uint shape) const { return 2u * hull_of(shape); }
    NPCShape query_shape(uint shape, Geometry g, float3 position, float4 rotation) const {
        return ::query_shape(g, query_collider(shape), position, rotation);
    }
    device const uint2* query_ranges() const { return reinterpret_cast<device const uint2*>(hulls); }
    device const float4* query_vertices() const { return vertices; }
    // No certified witness: Newton takes portal refinement's answer as it is.
    bool query_failed(thread const NPCShape& a, thread const NPCShape& b, device const uint2* ranges,
                      device const float4* points, thread NPCResult& w) {
        w = npcMPR(a, b, ranges, points);
        return w.valid;
    }

    // A contact of shapes a and b: the point midway between the surfaces, the normal from a to b
    // and the signed distance. Kept as the witnesses on the pair's two colliders.
    void emit(uint sa, uint sb, float3 p, float3 n, float phi, uint key) {
        if (count >= MAX_CONTACTS) return;
        const bool flip = sa != pair.x;
        // A contact beyond the margin is kept while the pair approaches along its normal.
        const float approach = max(0.0f, dot(flip ? -n : n, velocity[0] - velocity[1]));
        if (phi > margin + min(approach * P.dt, speculative)) return;
        const float3 a = p - (0.5f * phi) * n, b = p + (0.5f * phi) * n;
        contacts[count] = NPContact{flip ? b : a, flip ? a : b, key};
        normals[count] = flip ? -n : n;
        count++;
    }
};

inline bool npPairOutsideBounds(thread const NPPair& p, thread const NPPairMargins& margins,
                                constant CollisionParams& P) {
    const float pairThreshold =
        margins.params.collisionMargin + min(length(p.vA - p.vB) * P.dt, npSpeculativeReach(p, margins));
    if (p.stA != SHAPE_PLANE && p.stB != SHAPE_PLANE) {
        const float bound = abs(p.shapeA.w) + abs(p.shapeB.w) + pairThreshold;
        return length_squared(p.centerA - p.centerB) > bound * bound;
    }
    if (p.stA == SHAPE_PLANE && p.stB == SHAPE_PLANE) {
        return true;
    }
    const bool planeA = (p.stA == SHAPE_PLANE);
    const float3 n = q_rotate(planeA ? p.qA : p.qB, float3(0.0f, 0.0f, 1.0f));
    const float3 diff = planeA ? (p.centerB - p.centerA) : (p.centerA - p.centerB);
    const float radius = abs(planeA ? p.shapeB.w : p.shapeA.w);
    return dot(diff, n) > radius + pairThreshold;
}

inline void npFinalizePairManifold(thread const SerialPairScene& found, thread const NPPair& p,
                                   thread const NPPairMargins& margins, uint gid, uint portalSlot,
                                   device const uint* shapeType, device const float4* colliderFriction,
                                   device const float4* velAng, device atomic_uint* counters,
                                   device ContactManifold* manifolds, device uint* manifoldOfPair,
                                   uint manifoldCapacity, constant CollisionParams& P) {
    bool distinct = false;
    for (int i = 1; i < found.count; i++) {
        distinct = distinct || any(found.normals[i] != found.normals[0]);
    }
    // One manifold normal, unless a pair's contacts carry different ones (a capsule line).
    NPManifoldView view{found.contacts, nullptr, found.count,
                        found.count > 0 ? -found.normals[0] : float3(0, 0, 1),
                        distinct ? found.normals : nullptr};
    npKeepWithinGaps(view, p, margins, P, colliderFriction, velAng);
    // A centred standalone sphere keeps a world-space anchor offset so it can roll.
    const bool roundA = (shapeType[p.ia] & COLLIDER_WORLD_ROUND_ANCHOR) != 0u;
    const bool roundB = (shapeType[p.ib] & COLLIDER_WORLD_ROUND_ANCHOR) != 0u;
    npPublishManifold(view, p, roundA, roundB, gid, false, counters, manifolds, manifoldOfPair, manifoldCapacity,
                      colliderFriction, P, nullptr, portalSlot);
}

// STEEL_CUSTOM_NARROWPHASE_INJECT

// One thread per pair (32 threads/threadgroup) for primitive-only pairs (no convex hulls, no mesh SDFs)
// and any pairs claimed by an injected `RigidContactCustomNarrowPhase`.
// Halves TG SRAM footprint to 16 KB (2+ threadgroups resident per GPU core) and avoids wasting 31/32 lanes.
kernel void np_collide_pairs_solo(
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
    device const uint* faceVertices [[buffer(24)]], device const uint4* edges [[buffer(25)]],
    device const uint2* vertAdjRanges [[buffer(26)]], device const uint* vertAdjNeighbors [[buffer(27)]],
    uint gid [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup NPContact solo_contacts[32 * MAX_CONTACTS];
    threadgroup float3 solo_normals[32 * MAX_CONTACTS];
    const uint pairCount = min(atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed), P.maxPairs);
    if (gid >= pairCount) return;
    const uint2 pair = pairs[gid];
    const uint stA = shapeType[pair.x] & SHAPE_KIND_MASK, stB = shapeType[pair.y] & SHAPE_KIND_MASK;
    if (stA == SHAPE_MESH_SDF || stB == SHAPE_MESH_SDF) {
        return;
    }
#if STEEL_HAS_CUSTOM_NARROWPHASE
    const bool customPair = steel_custom_is_pair(pair, stA, stB, records, colliderHulls, hulls);
#else
    constexpr bool customPair = false;
#endif
    const bool soloPair = customPair || (stA != SHAPE_HULL && stB != SHAPE_HULL) || stA == SHAPE_PLANE || stB == SHAPE_PLANE;
    if (!soloPair) {
        return;
    }
    if (P.stationaryReuse != 0u && manifoldOfPair[gid] != MANIFOLD_NONE) {
        return;
    }
    const NPPair p = npLoadPair(pair, stA, stB, posLin, posAng, velLin, velAng, colliderOwner, shape,
                                colliderLocalPosition, colliderLocalRotation);
    const NPPairMargins margins = npPairMargins(p, P, colliderLocalPosition, colliderFriction, velAng);
    if (npPairOutsideBounds(p, margins, P)) {
        manifoldOfPair[gid] = MANIFOLD_NONE;
        return;
    }
    threadgroup NPContact* my_contacts = solo_contacts + tid * MAX_CONTACTS;
    threadgroup float3* my_normals = solo_normals + tid * MAX_CONTACTS;
    PackedNarrowPhase<SerialPairScene, true> narrow{SerialPairScene{records,
                                                                    colliderHulls,
                                                                    hulls,
                                                                    hullBounds,
                                                                    hullEdges,
                                                                    vertices,
                                                                    planes,
                                                                    faces,
                                                                    faceVertices,
                                                                    edges,
                                                                    vertAdjRanges,
                                                                    vertAdjNeighbors,
                                                                    colliderLocalPosition,
                                                                    posLin,
                                                                    colliderOwner,
                                                                    P,
                                                                    pairs,
                                                                    pair,
                                                                    {p.centerA, p.centerB},
                                                                    {p.qA, p.qB},
                                                                    {p.vA, p.vB},
                                                                    margins.params.collisionMargin,
                                                                    npSpeculativeReach(p, margins),
                                                                    my_contacts,
                                                                    my_normals,
                                                                    0},
                                                    false,
                                                    nullptr,
                                                    nullptr,
                                                    nullptr,
                                                    nullptr,
                                                    nullptr,
                                                    nullptr,
                                                    ManifoldJob{}};
#if STEEL_HAS_CUSTOM_NARROWPHASE
    uint portalSlot = 0;
    if (customPair) {
        steel_custom_collide_pair(narrow.scene, pair, stA, stB, p, records, colliderHulls, hulls, vertices);
    } else {
        narrow.collide(gid, 0u);
        portalSlot = narrow.job.pending ? narrow.run_manifold() : 0;
    }
#else
    narrow.collide(gid, 0u);
    const uint portalSlot = narrow.job.pending ? narrow.run_manifold() : 0;
#endif
    npFinalizePairManifold(narrow.scene, p, margins, gid, portalSlot, shapeType, colliderFriction, velAng, counters,
                           manifolds, manifoldOfPair, manifoldCapacity, P);
}

kernel void np_collide_pairs(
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
    device const uint* faceVertices [[buffer(24)]], device const uint4* edges [[buffer(25)]],
    device const uint2* vertAdjRanges [[buffer(26)]], device const uint* vertAdjNeighbors [[buffer(27)]],
    uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
    uint lane [[thread_index_in_threadgroup]], uint simd_width [[threads_per_simdgroup]]) {
    threadgroup float lane_value[32];
    threadgroup uint lane_index[32];
    threadgroup float2 shared_best;
    threadgroup EdgeQuery shared_edge;
    threadgroup uint shared_flag;
    threadgroup SegmentQuery shared_segment;
    threadgroup NPContact shared_contacts[MAX_CONTACTS];
    threadgroup float3 shared_normals[MAX_CONTACTS];
    const uint pairCount = min(atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed), P.maxPairs);
    // Every lane of the threadgroup takes the same pairs, so every branch below is uniform.
    for (uint gid = group; gid < pairCount; gid += max(groups, 1u)) {
        const uint2 pair = pairs[gid];
        const uint stA = shapeType[pair.x] & SHAPE_KIND_MASK, stB = shapeType[pair.y] & SHAPE_KIND_MASK;
#if STEEL_HAS_CUSTOM_NARROWPHASE
        const bool customPair = steel_custom_is_pair(pair, stA, stB, records, colliderHulls, hulls);
#else
        constexpr bool customPair = false;
#endif
        const bool soloPair = customPair || (stA != SHAPE_HULL && stB != SHAPE_HULL) || stA == SHAPE_PLANE || stB == SHAPE_PLANE;
        if (stA == SHAPE_MESH_SDF || stB == SHAPE_MESH_SDF || soloPair) {
            continue;
        }
        if (P.stationaryReuse != 0u && manifoldOfPair[gid] != MANIFOLD_NONE) {
            continue;
        }
        const NPPair p = npLoadPair(pair, stA, stB, posLin, posAng, velLin, velAng, colliderOwner, shape,
                                    colliderLocalPosition, colliderLocalRotation);
        const NPPairMargins margins = npPairMargins(p, P, colliderLocalPosition, colliderFriction, velAng);
        if (npPairOutsideBounds(p, margins, P)) {
            if (lane == 0u) manifoldOfPair[gid] = MANIFOLD_NONE;
            continue;
        }
        PackedNarrowPhase<SerialPairScene> narrow{
            SerialPairScene{records, colliderHulls, hulls, hullBounds, hullEdges, vertices, planes, faces,
                            faceVertices, edges, vertAdjRanges, vertAdjNeighbors, colliderLocalPosition, posLin,
                            colliderOwner, P, pairs, pair, {p.centerA, p.centerB}, {p.qA, p.qB}, {p.vA, p.vB},
                            margins.params.collisionMargin, npSpeculativeReach(p, margins), shared_contacts,
                            shared_normals, 0},
            simd_width == lanes, lane_value, lane_index, &shared_best, &shared_edge, &shared_flag, &shared_segment,
            ManifoldJob{}};
        narrow.collide(gid, lane);
        const uint portalSlot = narrow.job.pending ? narrow.run_manifold() : 0;
        if (lane != 0u) {
            continue;
        }
        npFinalizePairManifold(narrow.scene, p, margins, gid, portalSlot, shapeType, colliderFriction, velAng, counters,
                               manifolds, manifoldOfPair, manifoldCapacity, P);
    }
}

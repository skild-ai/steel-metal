// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// The helpers PackedNarrowPhase.metal takes from its consumer, for consumers
// without them: the colored step's quaternion arithmetic and hash
// (SteelMetal/Shaders/Colored/Common.metal), expression for expression, so
// the shared narrow phase computes the same contacts for every solver.
// ============================================================================

static inline float3 rotate(float4 q, float3 v) {
    const float3 u = q.xyz;
    const float s = q.w;
    return 2.0f * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0f * s * cross(u, v);
}
static inline float4 conjugate(float4 q) {
    return float4(-q.xyz, q.w);
}
static inline float3 rotate_inverse(float4 q, float3 v) {
    return rotate(conjugate(q), v);
}
static inline float4 multiply(float4 a, float4 b) {
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}
static inline float3x3 rotation_matrix(float4 q) {
    return float3x3(rotate(q, float3(1, 0, 0)), rotate(q, float3(0, 1, 0)), rotate(q, float3(0, 0, 1)));
}
static inline uint hash(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// The serial producer's shapes and hulls (PairGeometryUpload.swift), as the shared narrow phase
// reads a solver's hull tables and shape records: for the mesh query's convex side.
struct SerialHullTables {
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
    float4 geometry_record(uint shape) const { return records[shape * 2u]; }
    float4 primitive(uint shape) const { return records[shape * 2u + 1u]; }
    uint hull_of(uint shape) const { return collider_hulls[shape]; }
    // Support-mapped queries read the hull headers as (first vertex, count) ranges.
    uint query_collider(uint shape) const { return 2u * hull_of(shape); }
    device const uint2* query_ranges() const { return reinterpret_cast<device const uint2*>(hulls); }
    device const float4* query_vertices() const { return vertices; }
};

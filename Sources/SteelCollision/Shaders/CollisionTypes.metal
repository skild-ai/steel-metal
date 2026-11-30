#include <metal_stdlib>
using namespace metal;

// ============================================================================
// SteelCollision: shared types, constants and math for every collision
// kernel. The .metal files of this folder are concatenated in filename order
// into one library (see README.md). Struct layouts are float4/uint4-granular
// and mirrored in Swift (Metal/CollisionGPUTypes.swift).
// ============================================================================

// Collider kind (low nibble of colliderShapeType).
#define SHAPE_KIND_MASK 0xFu
#define SHAPE_BOX 0u
#define SHAPE_SPHERE 1u
#define SHAPE_TORUS 2u
#define SHAPE_PLANE 5u
#define SHAPE_CAPSULE 3u
#define SHAPE_HULL 4u
#define SHAPE_CYLINDER 6u
#define SHAPE_CONE 7u
#define SHAPE_ELLIPSOID 8u
#define SHAPE_MESH_SDF 9u
// A centered standalone round primitive keeps its contact anchor as a
// world-space offset from the body origin so it can roll freely. Offset
// compound colliders use body-local anchors so they rotate with their owner.
#define COLLIDER_WORLD_ROUND_ANCHOR 0x20u

#define MAX_CONTACTS 8
#ifndef MESH_MANIFOLD_CAPACITY
#define MESH_MANIFOLD_CAPACITY MAX_CONTACTS
#endif

// Space reserved for the ordinary surface patch, including swept impacts.
#if defined(MESH_SURFACE_PATCH_CAPACITY) && MESH_MANIFOLD_CAPACITY >= MESH_SURFACE_PATCH_CAPACITY
#define MESH_PATCH_CAPACITY MESH_SURFACE_PATCH_CAPACITY
#else
#define MESH_PATCH_CAPACITY MESH_MANIFOLD_CAPACITY
#endif

// World-space witness pairs shared by the narrow phases.
struct NPContact {
    float3 xA;
    float3 xB;
    uint feature;
};

// One bounded contact list belongs to the entire SIMD group. Keep both
// material witnesses at float precision for the two contact exporters.
struct MeshContactRow {
    packed_float3 pointA, pointB, normal;
    uint feature;
};

template <int Capacity> struct NPContactPatch {
    int count;
    float3 normalBA;
    NPContact contacts[Capacity];
};
using NPPairContacts = NPContactPatch<MAX_CONTACTS>;
using MeshSurfacePatch = NPContactPatch<MESH_PATCH_CAPACITY>;


// Anchor flags in ContactManifold.header.w.
#define MANIFOLD_ROUND_A 2u
#define MANIFOLD_ROUND_B 4u
#define MANIFOLD_POINT_NORMALS 8u

// Octahedral encoding keeps a per-point normal in the unused anchor word.
inline float2 oct_sign(float2 p) { return select(float2(1), float2(-1), p < 0.0f); }
inline uint pack_contact_normal(float3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    float2 p = n.z < 0.0f ? (1.0f - abs(n.yx)) * oct_sign(n.xy) : n.xy;
    const short2 bits = short2(rint(p * 32767.0f));
    return as_type<uint>(bits);
}
inline float3 unpack_contact_normal(uint bits) {
    const float2 p = float2(as_type<short2>(bits)) / 32767.0f;
    float3 n = float3(p, 1.0f - abs(p.x) - abs(p.y));
    if (n.z < 0.0f) n.xy = (1.0f - abs(p.yx)) * oct_sign(p);
    return normalize(n);
}

// ----------------------------------------------------------------------------
// Quaternions on float4 (xyz imaginary, w real)
// ----------------------------------------------------------------------------
inline float4 q_mul(float4 a, float4 b) {
    return float4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                  a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}
inline float4 q_conj(float4 q) {
    return float4(-q.xyz, q.w);
}
inline float4 q_inv(float4 q) {
    return q_conj(q) / dot(q, q);
}
inline float3 q_rotate(float4 q, float3 v) {
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Fast-math-safe finiteness test (isfinite() folds to true under fast math).
inline bool finite_bits(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}
inline bool finite3(float3 v) {
    return finite_bits(v.x) && finite_bits(v.y) && finite_bits(v.z);
}

// Orthonormal basis (n, t1, t2); matches SteelCore's orthonormalBasis.
inline void orthonormal(float3 n, thread float3& t1, thread float3& t2) {
    t1 = fabs(n.x) > fabs(n.z) ? float3(-n.y, n.x, 0) : float3(0, -n.z, n.y);
    t1 = normalize(t1);
    t2 = cross(n, t1);
}

// Coefficient combination, numbered like SteelCore's FrictionCombineMode.
inline float combine_friction(float a, float b, uint mode) {
    if (mode == 1u)
        return a * b;
    if (mode == 2u)
        return min(a, b);
    if (mode == 3u)
        return max(a, b);
    if (mode == 4u)
        return 0.5f * (a + b);
    return sqrt(max(a * b, 0.0f));
}

// Numbered like SteelCore's RestitutionCombineMode.
inline float combine_restitution(float a, float b, uint mode) {
    switch (mode) {
    case 1u:
        return a * b;
    case 2u:
        return min(a, b);
    case 3u:
        return max(a, b);
    case 4u:
        return sqrt(max(a * b, 0.0f));
    default:
        return 0.5f * (a + b);
    }
}

// ----------------------------------------------------------------------------
// Parameters (mirrored by CollisionParamsGPU in Swift)
// ----------------------------------------------------------------------------
struct CollisionParams {
    float dt;              // speculative look-ahead of the query, seconds
    float predictiveMax;
    float defaultShapeGap;
    float collisionMargin; // scene contact margin, metres
    float queryMargin;     // extra resting band kept for the solver, metres
    float cellSize;        // spatial-hash cell edge
    uint gridHashSize;     // pow2
    uint numHashed;        // broad-phase items in the spatial hash
    uint numGlobals;       // oversized/shared items tested against all
    uint maxPairs;         // pair and manifold capacity
    uint frictionCombineMode;
    uint restitutionCombineMode;
    uint newtonGroups; // 1: Newton's group rule, 0: SteelCore's
    uint numExcludedBodyPairs;
    uint numExcludedShapePairs;
    uint worldCount;
    uint worldPairCapacity; // per-world pair budget; 0 = unlimited
    uint worldFailureMode;  // 1: over-budget worlds are flagged per world, not in the header
    uint contactOverflowRows; // extra eight-row pages in the serial contact arena
};

// ----------------------------------------------------------------------------
// Narrow-phase output: one manifold per broad-phase pair, in pair order.
// Support anchors are relative to each owner body: body-local, or a world-space
// offset from the body origin when the MANIFOLD_ROUND_* flag is set.
// ----------------------------------------------------------------------------
struct ContactManifold {
    uint4 header;                 // bodyA, bodyB, contact count, anchor flags
    uint4 colliders;              // colliderA, colliderB, first extra row, reserved
    float4 normalFriction;        // world normal A -> B, dynamic friction
    float4 material;              // static friction, thickness A, thickness B, 0
    float4 anchorA[MAX_CONTACTS]; // xyz anchor, w = feature id bits
    float4 anchorB[MAX_CONTACTS]; // w = octahedral normal bits when MANIFOLD_POINT_NORMALS
};

struct ManifoldOverflowRow {
    float4 anchorA, anchorB;
};

// ----------------------------------------------------------------------------
// Cooked convex hulls (one record per unique asset)
// ----------------------------------------------------------------------------
struct ConvexHullGPU {
    uint4 verticesFaces;    // vertexStart, vertexCount, faceStart, faceCount
    uint4 edgesLoops;       // edgeStart, edgeCount, loopStart, loopCount
    float4 boundsMinRadius; // centered local min.xyz, support radius
    float4 boundsMaxVolume; // centered local max.xyz, positive volume
};

struct ConvexFaceGPU {
    float4 plane; // outward n.xyz, d: dot(n,p) <= d
    uint4 loop;   // loopStart, loopCount, stable face id, reserved
};

struct ConvexEdgeGPU {
    uint4 endpointsFaces; // vertex0, vertex1, adjacent face0, face1
};

// ----------------------------------------------------------------------------
// Support-mapped query ABI (31_support_mapping.metal)
// ----------------------------------------------------------------------------
struct NPCShape {
    uint collider;
    uint kind;
    float3 center;
    float4 rotation;
    float4 dimensions; // xyz authored size, w support radius
};

struct NPCShapePoint {
    float3 point;
    uint feature;
};

struct NPCVertex {
    float3 pointA;
    float3 pointB;
    float3 w; // A - B Minkowski point
    uint featureA;
    uint featureB;
};

struct NPCResult {
    bool overlap;
    bool valid;
    float3 pointA;
    float3 pointB;
    float3 normalAB;      // A -> B
    float signedDistance; // negative inside, positive outside
    uint featureA;
    uint featureB;
};

#define NPC_FEATURE_SMOOTH 0xF0000000u
#define NPC_MPR_ITERATIONS 30
#define NPC_GJK_ITERATIONS 30
// A convex pair with a hull above this many vertices runs as one SIMD group.
#define NPC_COOPERATIVE_VERTICES 32u
// Rare recovery paths: compiled once and called, so the convex kernels stay small to build.
// Packed consumers that must reproduce the historical colored arithmetic define it as inline.
#ifndef NPC_COLD
#define NPC_COLD __attribute__((noinline))
#endif
// Per-thread polygon clipping workspace; the host raises it for hulls with
// faces of more than 16 vertices (ConvexHullGPU.clipWorkspaceVertices).
#ifndef NPC_MAX_FACE_VERTICES
#define NPC_MAX_FACE_VERTICES 32
#endif

// ----------------------------------------------------------------------------
// Counters (one uint buffer, cleared at the start of every detection)
// ----------------------------------------------------------------------------
#define CTR_PAIRS 0                // pairs kept (clipped to maxPairs)
#define CTR_PAIR_CANDIDATES 1      // pair demand before clipping
#define CTR_CONVEX_QUERY_FAILURE 2 // uncertifiable support-map queries
#define CTR_CONVEX_EDGE_PAIRS 3    // supporting edge pairs tested
#define CTR_CONVEX_MPR_ACCEPTED 4  // how support-mapped pairs resolved
#define CTR_CONVEX_GJK_SEPARATED 5
#define CTR_CONVEX_RECOVERED_SWAPPED 6
#define CTR_CONVEX_RECOVERED_ENLARGED 7
#define CTR_CONVEX_RECOVERED_FACE 8
#define CTR_CONVEX_RECOVERED_SAT 9
#define CTR_CONVEX_SAT_QUERIES 10
#define CTR_CONVEX_SAT_EDGE_AXES 11   // edge/edge axes tested
#define CTR_CONVEX_SAT_EDGE_PRUNED 12 // edge pairs skipped by the Gauss map
#define CTR_CONVEX_BOUNDS_SEPARATED 13
#define CTR_MANIFOLDS 14 // manifolds taken from the pool (pairs with contacts)
#define CTR_OVERFLOW_ROWS 15 // reserved rows beyond inline anchors
#define CTR_LARGE_PAIRS 16 // large convex pairs queued for the SIMD-group pass
#define CTR_TOTAL 17

// A candidate pair's manifold is a place in the pool, or one of these: the pair has no contacts,
// or it has some and the pool was full (the export header then reports more pairs than it holds).
#define MANIFOLD_NONE 0xffffffffu
#define MANIFOLD_OVERFLOW 0xfffffffeu

// The poison buffer keeps word 0 as a sticky failure flag and records the
// first failing pair's shapes in words 2..27 (npcCaptureFailure).
inline void latchConvexQueryFailure(device atomic_uint* counters, device atomic_uint* poison) {
    atomic_fetch_add_explicit(&counters[CTR_CONVEX_QUERY_FAILURE], 1u, memory_order_relaxed);
    atomic_store_explicit(poison, 1u, memory_order_relaxed);
}

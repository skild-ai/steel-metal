#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Narrow-phase kernels: one thread per broad-phase pair, writing the
// ContactManifold slot of that pair. Pairs with a cooked hull and analytic
// pairs run as two kernels over the same pair stream (each skips the other
// kind), so the analytic kernel does not carry the register cost of the
// MPR/GJK and polygon-clipping workspaces. Scenes without a hull pair never
// dispatch the convex kernel.
// ============================================================================

// Sphere and capsule support points lie on their center or segment. Their swept
// radius is reapplied along the current world normal when the solver refreshes a contact.
inline float contact_core_radius(uint type, float4 size) {
    return type == SHAPE_SPHERE ? 0.5f * size.x : (type == SHAPE_CAPSULE ? size.y : 0.0f);
}

// A primitive patch lives in its querying thread. A mesh patch is shared by
// the SIMD group that produced it. Both pass through the same admission and
// body-local anchor conversion below.
struct NPManifoldView {
    thread NPContact* primitive;
    threadgroup MeshContactRow* mesh;
    int count;
    float3 normalBA;

    NPContact contact(int i) const {
        if (!mesh) return primitive[i];
        return NPContact{float3(mesh[i].pointA), float3(mesh[i].pointB), mesh[i].feature};
    }
    float3 normal(int i) const { return mesh ? float3(mesh[i].normal) : -normalBA; }
    void keep(int dst, int src) {
        if (dst != src) {
            if (mesh) mesh[dst] = mesh[src];
            else primitive[dst] = primitive[src];
        }
    }
};

inline void npWriteManifold(device ContactManifold& m,
                            thread const NPPair& p,
                            thread const NPManifoldView& found,
                            bool roundA,
                            bool roundB,
                            device const float4* colliderFriction, // static, dynamic
                            constant CollisionParams& P) {
    m.colliders = uint4(p.ia, p.ib, 0u, 0u);
    if (found.count == 0) {
        m.header = uint4(p.ba, p.bb, 0u, 0u);
        return;
    }
    float staticFriction = combine_friction(colliderFriction[p.ia].x, colliderFriction[p.ib].x, P.frictionCombineMode);
    float dynamicFriction = combine_friction(colliderFriction[p.ia].y, colliderFriction[p.ib].y, P.frictionCombineMode);
    m.header =
        uint4(p.ba, p.bb, uint(found.count), (roundA ? MANIFOLD_ROUND_A : 0u) | (roundB ? MANIFOLD_ROUND_B : 0u));
    if (found.mesh) m.header.w |= MANIFOLD_POINT_NORMALS;
    m.normalFriction = float4(-found.normalBA, dynamicFriction);
    const float radiusA = contact_core_radius(p.stA, p.shapeA);
    const float radiusB = contact_core_radius(p.stB, p.shapeB);
    m.material = float4(staticFriction, radiusA + colliderFriction[p.ia].z, radiusB + colliderFriction[p.ib].z, 0);
    float4 qAc = q_conj(p.qBodyA);
    float4 qBc = q_conj(p.qBodyB);
    for (int i = 0; i < found.count; i++) {
        const NPContact row = found.contact(i);
        const float3 normal = found.normal(i);
        const float3 offsetA = (row.xA - p.bodyPA) - radiusA * normal;
        const float3 offsetB = (row.xB - p.bodyPB) + radiusB * normal;
        float3 rA = roundA ? offsetA : q_rotate(qAc, offsetA);
        float3 rB = roundB ? offsetB : q_rotate(qBc, offsetB);
        m.anchorA[i] = float4(rA, as_type<float>(row.feature));
        m.anchorB[i] = float4(rB, found.mesh ? as_type<float>(pack_contact_normal(normal)) : 0.0f);
    }
}

template <bool CONVEX_PASS, bool SDF_PASS = false>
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
                          device const uint* colliderConvexAssetID,
                          device const ConvexHullGPU* convexHulls,
                          device const ConvexFaceGPU* convexFaces,
                          device const uint* convexFaceVertexIndices,
                          device const ConvexEdgeGPU* convexEdges,
                          device atomic_uint* convexQueryPoison,
                          device uint* manifoldOfPair,
                          uint manifoldCapacity,
                          uint gid,
                          device const MeshSDFCollider* fields = nullptr,
                          device const float* distances = nullptr,
                          device const float4* samples = nullptr,
                          uint lane = 0u, uint width = 1u, threadgroup atomic_uint* edgeBins = nullptr,
                          threadgroup MeshContactRow* meshRows = nullptr) {
    uint numPairs = atomic_load_explicit(&counters[CTR_PAIRS], memory_order_relaxed);
    if (gid >= numPairs)
        return;

    uint2 pair = pairs[gid];
    NPPair p;
    p.ia = pair.x;
    p.ib = pair.y;
    p.stA = shapeType[p.ia] & SHAPE_KIND_MASK;
    p.stB = shapeType[p.ib] & SHAPE_KIND_MASK;
    const bool sdfPair = p.stA == SHAPE_MESH_SDF || p.stB == SHAPE_MESH_SDF;
    bool hullPair = p.stA == SHAPE_HULL || p.stB == SHAPE_HULL || p.stA >= SHAPE_CYLINDER || p.stB >= SHAPE_CYLINDER;
    // Reject the other pass's pairs before loading poses.
    if (SDF_PASS != sdfPair || (!SDF_PASS && CONVEX_PASS != hullPair))
        return;

    p.ba = colliderOwner[p.ia];
    p.bb = colliderOwner[p.ib];
    p.bodyPA = posLin[p.ba].xyz;
    p.bodyPB = posLin[p.bb].xyz;
    p.qBodyA = posAng[p.ba];
    p.qBodyB = posAng[p.bb];
    p.centerA = p.bodyPA + q_rotate(p.qBodyA, colliderLocalPosition[p.ia].xyz);
    p.centerB = p.bodyPB + q_rotate(p.qBodyB, colliderLocalPosition[p.ib].xyz);
    p.qA = q_mul(p.qBodyA, colliderLocalRotation[p.ia]);
    p.qB = q_mul(p.qBodyB, colliderLocalRotation[p.ib]);
    p.vA = velLin[p.ba].xyz + cross(velAng[p.ba].xyz, p.centerA - p.bodyPA);
    p.vB = velLin[p.bb].xyz + cross(velAng[p.bb].xyz, p.centerB - p.bodyPB);
    p.relVel = p.vB - p.vA;
    p.shapeA = shape[p.ia];
    p.shapeB = shape[p.ib];
    p.A.center = p.centerA;
    p.A.half3_ = p.shapeA.xyz * 0.5f;
    p.A.ax0 = q_rotate(p.qA, float3(1, 0, 0));
    p.A.ax1 = q_rotate(p.qA, float3(0, 1, 0));
    p.A.ax2 = q_rotate(p.qA, float3(0, 0, 1));
    p.B.center = p.centerB;
    p.B.half3_ = p.shapeB.xyz * 0.5f;
    p.B.ax0 = q_rotate(p.qB, float3(1, 0, 0));
    p.B.ax1 = q_rotate(p.qB, float3(0, 1, 0));
    p.B.ax2 = q_rotate(p.qB, float3(0, 0, 1));

    bool roundA = (shapeType[p.ia] & COLLIDER_WORLD_ROUND_ANCHOR) != 0u;
    bool roundB = (shapeType[p.ib] & COLLIDER_WORLD_ROUND_ANCHOR) != 0u;
    bool torusPair = p.stA == SHAPE_TORUS || p.stB == SHAPE_TORUS;
    bool capsulePair = p.stA == SHAPE_CAPSULE || p.stB == SHAPE_CAPSULE;
    bool spherePair = p.stA == SHAPE_SPHERE || p.stB == SHAPE_SPHERE;

    const float aGap = colliderLocalPosition[p.ia].w, bGap = colliderLocalPosition[p.ib].w;
    CollisionParams pairParams = P;
    pairParams.collisionMargin = aGap + bGap;
    const float baseGap = pairParams.collisionMargin;
    const float aMargin = colliderFriction[p.ia].z, bMargin = colliderFriction[p.ib].z;
    const float margins = aMargin + bMargin;
#if NPC_PREDICT
    const float speedBound = length(p.relVel) + length(velAng[p.ba].xyz)*p.shapeA.w + length(velAng[p.bb].xyz)*p.shapeB.w;
    pairParams.collisionMargin = nextafter(max(baseGap, min(P.predictiveMax, speedBound*P.dt)), INFINITY);
#endif
    pairParams.collisionMargin = max(0.0f, pairParams.collisionMargin + margins);
    pairParams.queryMargin = pairParams.collisionMargin;
    NPPairContacts primitive;
    MeshContactOutput mesh{meshRows, 0u, float3(0)};
    if (SDF_PASS) {
        const MeshSDFPair query{
            NPCShape{p.ia, p.stA, p.centerA, p.qA, p.shapeA},
            NPCShape{p.ib, p.stB, p.centerB, p.qB, p.shapeB},
            p.stA == SHAPE_HULL ? colliderHullRange[p.ia] : uint2(0),
            p.stB == SHAPE_HULL ? colliderHullRange[p.ib] : uint2(0)};
        const MeshSDFMotion motion{{P.dt * p.vA, P.dt * p.vB},
                                   {P.dt * velAng[p.ba].xyz, P.dt * velAng[p.bb].xyz}};
        meshPairContactsForStep(query, motion, margins, baseGap, pairParams.collisionMargin, convexHullVertices,
                                fields, distances, samples, lane, width, mesh, edgeBins);
        if (lane != 0u) return;
    } else if (p.stA == SHAPE_PLANE || p.stB == SHAPE_PLANE) {
        npPlanePairContacts(p, pairParams.collisionMargin, colliderHullRange, convexHullVertices, primitive);
    } else if (CONVEX_PASS) {
        npHullPairContacts(p, pairParams, counters, colliderHullRange, convexHullVertices, colliderConvexAssetID, convexHulls,
                           convexFaces, convexFaceVertexIndices, convexEdges, convexQueryPoison, primitive);
    } else if (capsulePair && !torusPair) {
        npCapsulePairContacts(p, pairParams, primitive);
    } else if (torusPair) {
        npTorusPairContacts(p, pairParams, primitive);
    } else if (spherePair) {
        npSpherePairContacts(p, pairParams, primitive);
    } else {
        // Box anchors are always body-local.
        npBoxPairContacts(p, pairParams, velAng, primitive);
        roundA = false;
        roundB = false;
    }
    NPManifoldView found{SDF_PASS ? nullptr : primitive.contacts, meshRows,
                         SDF_PASS ? int(mesh.count) : primitive.count, SDF_PASS ? mesh.normalBA : primitive.normalBA};
    // The broad phase and speculative queries cover the largest pair. Enforce
    // authored distances at physical witnesses, without inflating the shapes.
#if NPC_PREDICT
    {
        int kept = 0;
        for (int i = 0; i < found.count; ++i) {
            const NPContact row = found.contact(i);
            const float3 a = row.xA, b = row.xB;
            const float3 normalBA = -found.normal(i);
            const float gap = dot(a-b,normalBA) - margins;
            const float3 vA = p.vA + cross(velAng[p.ba].xyz,a-p.centerA);
            const float3 vB = p.vB + cross(velAng[p.bb].xyz,b-p.centerB);
            const float closing = max(0.0f,dot(vB-vA,normalBA));
            if (gap <= max(baseGap,min(P.predictiveMax,P.dt*closing))) {
                found.keep(kept++, i);
            }
        }
        found.count = kept;
    }
#else
    if (colliderFriction[p.ia].w > 0 || colliderFriction[p.ib].w > 0 || aMargin != 0 || bMargin != 0) {
        int kept = 0;
        for (int i = 0; i < found.count; ++i) {
            const float3 normalBA = -found.normal(i);
            const NPContact row = found.contact(i);
            if (dot(row.xA - row.xB, normalBA) <= baseGap + margins) {
                found.keep(kept++, i);
            }
        }
        found.count = kept;
    }
#endif
    // Only a pair with contacts takes a manifold from the pool. The pool's order is whichever
    // thread came first; the export walks the candidates in their own order.
    if (found.count == 0) {
        manifoldOfPair[gid] = MANIFOLD_NONE;
        return;
    }
    uint place = atomic_fetch_add_explicit(&counters[CTR_MANIFOLDS], 1u, memory_order_relaxed);
    if (place >= manifoldCapacity) {
        manifoldOfPair[gid] = MANIFOLD_OVERFLOW;
        return;
    }
    manifoldOfPair[gid] = place;
    npWriteManifold(manifolds[place], p, found, roundA, roundB, colliderFriction, P);
}

#define NARROWPHASE_KERNEL(NAME, CONVEX)                                                                               \
    kernel void NAME(                                                                                                  \
        device const float4* posLin [[buffer(0)]], device const float4* posAng [[buffer(1)]],                          \
        device const float4* velLin [[buffer(2)]], device const float4* velAng [[buffer(3)]],                          \
        device const uint2* pairs [[buffer(4)]], device atomic_uint* counters [[buffer(5)]],                           \
        device ContactManifold* manifolds [[buffer(6)]], constant CollisionParams& P [[buffer(7)]],                    \
        device const uint* colliderOwner [[buffer(8)]], device const uint* shapeType [[buffer(9)]],                    \
        device const float4* shape [[buffer(10)]], device const float4* colliderLocalPosition [[buffer(11)]],          \
        device const float4* colliderLocalRotation [[buffer(12)]],                                                     \
        device const float4* colliderFriction [[buffer(13)]], device const uint2* colliderHullRange [[buffer(14)]],    \
        device const float4* convexHullVertices [[buffer(15)]],                                                        \
        device const uint* colliderConvexAssetID [[buffer(16)]],                                                       \
        device const ConvexHullGPU* convexHulls [[buffer(17)]],                                                        \
        device const ConvexFaceGPU* convexFaces [[buffer(18)]],                                                        \
        device const uint* convexFaceVertexIndices [[buffer(19)]],                                                     \
        device const ConvexEdgeGPU* convexEdges [[buffer(20)]], device atomic_uint* convexQueryPoison [[buffer(21)]],  \
        device uint* manifoldOfPair [[buffer(22)]], constant uint& manifoldCapacity [[buffer(23)]],                    \
        uint gid [[thread_position_in_grid]]) {                                                                        \
        npCollidePass<CONVEX>(posLin, posAng, velLin, velAng, pairs, counters, manifolds, P, colliderOwner, shapeType, \
                              shape, colliderLocalPosition, colliderLocalRotation, colliderFriction,                   \
                              colliderHullRange, convexHullVertices, colliderConvexAssetID, convexHulls, convexFaces,  \
                              convexFaceVertexIndices, convexEdges, convexQueryPoison, manifoldOfPair,                 \
                              manifoldCapacity, gid);                                                                  \
    }

NARROWPHASE_KERNEL(np_collide_analytic, false)
NARROWPHASE_KERNEL(np_collide_convex, true)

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
        device const uint* colliderConvexAssetID [[buffer(16)]],
        device const ConvexHullGPU* convexHulls [[buffer(17)]],
        device const ConvexFaceGPU* convexFaces [[buffer(18)]],
        device const uint* convexFaceVertexIndices [[buffer(19)]],
        device const ConvexEdgeGPU* convexEdges [[buffer(20)]], device atomic_uint* convexQueryPoison [[buffer(21)]],
        device uint* manifoldOfPair [[buffer(22)]], constant uint& manifoldCapacity [[buffer(23)]],
        device const MeshSDFCollider* fields [[buffer(24)]],
        device const float* distances [[buffer(25)]],
        device const float4* samples [[buffer(26)]],
        uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
        uint width [[threads_per_simdgroup]], uint simdGroup [[simdgroup_index_in_threadgroup]]) {
    // The 64-thread dispatch owns two independent 32-lane pair queries.
    threadgroup atomic_uint edgeBins[2][meshEdgeSlots];
    threadgroup MeshContactRow meshRows[2][MESH_MANIFOLD_CAPACITY];
    npCollidePass<false, true>(posLin, posAng, velLin, velAng, pairs, counters, manifolds, P, colliderOwner,
                                shapeType, shape, colliderLocalPosition, colliderLocalRotation, colliderFriction,
                                colliderHullRange, convexHullVertices, colliderConvexAssetID, convexHulls, convexFaces,
                                convexFaceVertexIndices, convexEdges, convexQueryPoison, manifoldOfPair, manifoldCapacity,
                                gid / width, fields, distances, samples, lane, width, edgeBins[simdGroup], meshRows[simdGroup]);
}

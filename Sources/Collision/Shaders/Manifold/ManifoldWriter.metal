// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// A pair's context and its ContactManifold: shared by every narrow-phase
// kernel (NarrowPhase.metal, PairNarrowPhase.metal). A kernel finds world
// witness pairs (xA on collider A, xB on collider B); this writes them as
// body-relative anchors with the pair's materials.
// ============================================================================

struct NPPair {
    uint ia, ib;             // colliders
    uint ba, bb;             // owner bodies
    float3 bodyPA, bodyPB;   // owner origins
    float4 qBodyA, qBodyB;   // owner rotations
    float3 centerA, centerB; // collider centres (world)
    float4 qA, qB;           // collider rotations (world)
    float3 vA, vB;           // velocities at the collider centres
    float3 relVel;           // vB - vA
    float3 omegaA, omegaB;   // angular velocities in world axes
    uint stA, stB;           // collider kinds
    float4 shapeA, shapeB;   // xyz authored size, w bounding radius
};

// Sphere and capsule support points lie on their center or segment. Their swept
// radius is reapplied along the current world normal when the solver refreshes a contact.
inline float contact_core_radius(uint type, float4 size) {
    return type == SHAPE_SPHERE ? 0.5f * size.x : (type == SHAPE_CAPSULE ? size.y : 0.0f);
}

// A primitive patch lives in its querying thread. A mesh patch is shared by
// the SIMD group that produced it. Both pass through the same admission and
// body-local anchor conversion below.
struct NPManifoldView {
    threadgroup NPContact* primitive;
    threadgroup MeshContactRow* mesh;
    int count;
    float3 normalBA;
    // A primitive patch whose contacts carry their own normals (A to B), or null.
    threadgroup float3* pointNormals = nullptr;

    NPContact contact(int i) const {
        if (!mesh) return primitive[i];
        return NPContact{float3(mesh[i].pointA), float3(mesh[i].pointB), mesh[i].feature};
    }
    float3 normal(int i) const { return mesh ? float3(mesh[i].normal) : (pointNormals ? pointNormals[i] : -normalBA); }
    bool pointNormal() const { return mesh || pointNormals; }
    void keep(int dst, int src) {
        if (dst != src) {
            if (mesh) mesh[dst] = mesh[src];
            else primitive[dst] = primitive[src];
            if (pointNormals) pointNormals[dst] = pointNormals[src];
        }
    }
};

inline void npWriteManifold(device ContactManifold& m,
                            thread const NPPair& p,
                            thread const NPManifoldView& found,
                            bool roundA,
                            bool roundB,
                            device const float4* colliderFriction, // static, dynamic
                            constant CollisionParams& P,
                            device ManifoldOverflowRow* overflow,
                            uint firstExtra,
                            uint portalSlot) {
    m.colliders = uint4(p.ia, p.ib, firstExtra, portalSlot);
    if (found.count == 0) {
        m.header = uint4(p.ba, p.bb, 0u, 0u);
        return;
    }
    float staticFriction = combine_friction(colliderFriction[p.ia].x, colliderFriction[p.ib].x, P.frictionCombineMode);
    float dynamicFriction = combine_friction(colliderFriction[p.ia].y, colliderFriction[p.ib].y, P.frictionCombineMode);
    m.header =
        uint4(p.ba, p.bb, uint(found.count), (roundA ? MANIFOLD_ROUND_A : 0u) | (roundB ? MANIFOLD_ROUND_B : 0u));
    if (found.pointNormal()) m.header.w |= MANIFOLD_POINT_NORMALS;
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
        const float4 anchorA(rA, as_type<float>(row.feature));
        const float4 anchorB(rB, found.pointNormal() ? as_type<float>(pack_contact_normal(normal)) : 0.0f);
        if (i < MAX_CONTACTS) {
            m.anchorA[i] = anchorA;
            m.anchorB[i] = anchorB;
        } else {
            overflow[firstExtra + uint(i - MAX_CONTACTS)] = {anchorA, anchorB};
        }
    }
}

// The pair's colliders, owners, poses and velocities.
inline NPPair npLoadPair(uint2 pair, uint stA, uint stB, device const float4* posLin, device const float4* posAng,
                         device const float4* velLin, device const float4* velAng, device const uint* colliderOwner,
                         device const float4* shape, device const float4* colliderLocalPosition,
                         device const float4* colliderLocalRotation) {
    NPPair p;
    p.ia = pair.x;
    p.ib = pair.y;
    p.stA = stA;
    p.stB = stB;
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
    p.omegaA = velAng[p.ba].xyz;
    p.omegaB = velAng[p.bb].xyz;
    p.shapeA = shape[p.ia];
    p.shapeB = shape[p.ib];
    return p;
}

// The pair's contact margin: both shapes' gaps (or, predicting, how far the pair can close within
// the step, capped) plus their surface margins.
struct NPPairMargins {
    CollisionParams params; // collisionMargin and queryMargin: the margin the query uses
    float baseGap;          // the shapes' gaps
    float margins;          // the shapes' surface margins
};

inline NPPairMargins npPairMargins(thread const NPPair& p, constant CollisionParams& P,
                                   device const float4* colliderLocalPosition, device const float4* colliderFriction,
                                   device const float4* velAng) {
    const float aGap = colliderLocalPosition[p.ia].w, bGap = colliderLocalPosition[p.ib].w;
    NPPairMargins m{P, 0.0f, 0.0f};
    m.params.collisionMargin = aGap + bGap;
    m.baseGap = m.params.collisionMargin;
    const float aMargin = colliderFriction[p.ia].z, bMargin = colliderFriction[p.ib].z;
    m.margins = aMargin + bMargin;
#if NPC_PREDICT
    const float speedBound = length(p.relVel) + length(velAng[p.ba].xyz)*p.shapeA.w + length(velAng[p.bb].xyz)*p.shapeB.w;
    m.params.collisionMargin = nextafter(max(m.baseGap, min(P.predictiveMax, speedBound*P.dt)), INFINITY);
#endif
    m.params.collisionMargin = max(0.0f, m.params.collisionMargin + m.margins);
    m.params.queryMargin = m.params.collisionMargin;
    return m;
}

// The broad phase and speculative queries cover the largest pair. Enforce authored distances at
// physical witnesses, without inflating the shapes.
inline void npKeepWithinGaps(thread NPManifoldView& found, thread const NPPair& p, thread const NPPairMargins& m,
                             constant CollisionParams& P, device const float4* colliderFriction,
                             device const float4* velAng) {
#if NPC_PREDICT
    {
        int kept = 0;
        for (int i = 0; i < found.count; ++i) {
            const NPContact row = found.contact(i);
            const float3 a = row.xA, b = row.xB;
            const float3 normalBA = -found.normal(i);
            const float gap = dot(a-b,normalBA) - m.margins;
            const float3 vA = p.vA + cross(velAng[p.ba].xyz,a-p.centerA);
            const float3 vB = p.vB + cross(velAng[p.bb].xyz,b-p.centerB);
            const float closing = max(0.0f,dot(vB-vA,normalBA));
            if (gap <= max(m.baseGap,min(P.predictiveMax,P.dt*closing))) {
                found.keep(kept++, i);
            }
        }
        found.count = kept;
    }
#else
    const float aMargin = colliderFriction[p.ia].z, bMargin = colliderFriction[p.ib].z;
    if (colliderFriction[p.ia].w > 0 || colliderFriction[p.ib].w > 0 || aMargin != 0 || bMargin != 0) {
        int kept = 0;
        for (int i = 0; i < found.count; ++i) {
            const float3 normalBA = -found.normal(i);
            const NPContact row = found.contact(i);
            if (dot(row.xA - row.xB, normalBA) <= m.baseGap + m.margins) {
                found.keep(kept++, i);
            }
        }
        found.count = kept;
    }
#endif
}

// Only a pair with contacts takes a manifold from the pool. The pool's order is whichever thread
// came first; the export walks the candidates in their own order.
inline void npPublishManifold(thread const NPManifoldView& found,
                              thread const NPPair& p,
                              bool roundA,
                              bool roundB,
                              uint gid,
                              bool overflowRows,
                              device atomic_uint* counters,
                              device ContactManifold* manifolds,
                              device uint* manifoldOfPair,
                              uint manifoldCapacity,
                              device const float4* colliderFriction,
                              constant CollisionParams& P,
                              device ManifoldOverflowRow* overflow,
                              uint portalSlot = 0) {
    if (found.count == 0) {
        manifoldOfPair[gid] = MANIFOLD_NONE;
        return;
    }
    uint place = atomic_fetch_add_explicit(&counters[CTR_MANIFOLDS], 1u, memory_order_relaxed);
    if (place >= manifoldCapacity) {
        manifoldOfPair[gid] = MANIFOLD_OVERFLOW;
        return;
    }
    uint firstExtra = 0u;
    if (overflowRows && found.count > MAX_CONTACTS) {
        const uint needed = (uint(found.count - MAX_CONTACTS) + MAX_CONTACTS - 1u) / MAX_CONTACTS * MAX_CONTACTS;
        firstExtra = atomic_fetch_add_explicit(&counters[CTR_OVERFLOW_ROWS], needed, memory_order_relaxed);
        if (firstExtra > P.contactOverflowRows || needed > P.contactOverflowRows - firstExtra) {
            manifoldOfPair[gid] = MANIFOLD_OVERFLOW;
            return;
        }
    }
    manifoldOfPair[gid] = place;
    npWriteManifold(manifolds[place], p, found, roundA, roundB, colliderFriction, P, overflow, firstExtra, portalSlot);
}

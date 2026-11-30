// Geometry entry points shared by Metal contact producers. Buffer adapters
// supply poses, velocities and a reach, then export the world-space witnesses.
struct NPCollisionHullTables {
    device const uint2* ranges;
    device const float4* vertices;
    device const uint* assets;
    device const ConvexHullGPU* hulls;
    device const ConvexFaceGPU* faces;
    device const uint* corners;
    device const ConvexEdgeGPU* edges;
};

inline bool npUsesConvexQuery(uint a, uint b) {
    return a == SHAPE_HULL || b == SHAPE_HULL || a >= SHAPE_CYLINDER || b >= SHAPE_CYLINDER;
}

inline NPBox npOrientedBox(float3 center, float4 rotation, float3 size) {
    return {center, .5f * size,
            q_rotate(rotation, float3(1, 0, 0)),
            q_rotate(rotation, float3(0, 1, 0)),
            q_rotate(rotation, float3(0, 0, 1))};
}

// HULL_ONLY: the caller passes only plane or support-mapped pairs (the serial convex kernels),
// so the analytic branches are not compiled into it.
template <bool CONVEX, bool HULL_ONLY = false>
inline bool npQueryOrdinaryPair(thread const NPPair& p, thread const CollisionParams& params,
                                thread const NPCollisionHullTables& hulls, device atomic_uint* stats,
                                device atomic_uint* poison, thread NPPairContacts& out) {
    if (p.stA == SHAPE_PLANE || p.stB == SHAPE_PLANE) {
        npPlanePairContacts(p, params.collisionMargin, hulls.ranges, hulls.vertices, out);
    } else if (HULL_ONLY || (CONVEX && npUsesConvexQuery(p.stA, p.stB))) {
        return npHullPairContacts(p, params, stats, hulls.ranges, hulls.vertices, hulls.assets,
                                 hulls.hulls, hulls.faces, hulls.corners, hulls.edges, poison, out);
    } else if (p.stA == SHAPE_TORUS || p.stB == SHAPE_TORUS) {
        npTorusPairContacts(p, params, out);
    } else if (p.stA == SHAPE_CAPSULE || p.stB == SHAPE_CAPSULE) {
        npCapsulePairContacts(p, params, out);
    } else if (p.stA == SHAPE_SPHERE || p.stB == SHAPE_SPHERE) {
        npSpherePairContacts(p, params, out);
    } else {
        npBoxPairContacts(p, params, out);
    }
    return true;
}

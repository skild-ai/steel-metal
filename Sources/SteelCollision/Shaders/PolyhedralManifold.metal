// SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
//
// Polyhedral contact manifolds (reference/incident clipping, feature ids): an altered Metal implementation inspired by Newton commits
// 37b75a212112cebc35bdbfb521357b8a2900d6be and
// 8e2f385a3d17f27152479e77c5472d14f95ae09f (Jitter Physics 2 derived).
// See THIRD_PARTY_NOTICES.md.

#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Deterministic polyhedral manifold expansion
// ---------------------------------------------------------------------------

// MPR/GJK intentionally return one witness and the collision normal. For
// polyhedra, expand that witness into the clipped reference/incident polygon
// used by Newton/Jitter-style contact generation. The cooked face loops are
// maximal coplanar polygons (the host upload removes triangulation diagonals),
// so a broad quad stays a broad four-point manifold.

// Supporting edges collected per shape for edge enrichment: every edge of a
// 64-vertex hull (E <= 3V - 6). A shape with more supporting edges keeps its
// face/MPR manifold without edge enrichment.
#define NPC_MAX_POLY_EDGES 186
// Budget of supporting edge pairs per manifold; beyond it the already valid
// face/MPR manifold is kept instead of optional edge enrichment.
#define NPC_MAX_EDGE_PAIR_TESTS 1024

#define NPC_FEATURE_BOX_VERTEX 0x10000000u
#define NPC_FEATURE_BOX_FACE 0x20000000u
#define NPC_FEATURE_BOX_EDGE 0x30000000u
#define NPC_FEATURE_HULL_VERTEX 0x40000000u
#define NPC_FEATURE_HULL_FACE 0x50000000u
#define NPC_FEATURE_HULL_EDGE 0x60000000u
#define NPC_FEATURE_CLIPPED 0x70000000u

struct NPCPolyFace {
    bool valid;
    bool hull;
    uint localIndex;
    uint loopStart;
    uint count;
    float3 normal;  // world-space outward normal
    float distance; // dot(normal, world face plane)
};

struct NPCPolyEdge {
    bool valid;
    bool degenerate; // finite endpoints that coincide (a cooking artefact)
    uint localIndex;
    float3 a;
    float3 b;
};

struct NPCClipVertex {
    float3 point;
    uint incidentFeature;
    uint referenceFeature;
};

struct NPCManifoldContact {
    float3 pointA;
    float3 pointB;
    uint2 features;
};

inline uint npcMixFeature(uint a, uint b) {
    uint lo = min(a, b);
    uint hi = max(a, b);
    uint h = lo * 0x9E3779B9u ^ hi * 0x85EBCA6Bu;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    return h;
}

inline uint npcFeaturePairHash(uint2 pair) {
    uint h = pair.x * 0x9E3779B9u ^ pair.y * 0x85EBCA6Bu;
    h ^= h >> 16;
    return h;
}

inline float3 npcBoxLocalVertex(thread const NPCShape& shape, uint index) {
    float3 halfExtent = shape.dimensions.xyz * 0.5f;
    return float3((index & 1u) != 0u ? halfExtent.x : -halfExtent.x, (index & 2u) != 0u ? halfExtent.y : -halfExtent.y,
                  (index & 4u) != 0u ? halfExtent.z : -halfExtent.z);
}

inline uint npcBoxFaceVertexIndex(uint face, uint index) {
    // Every loop is counter-clockwise when viewed along its outward normal.
    if (face == 0u) { // -X
        uint ids[4] = {0u, 4u, 6u, 2u};
        return ids[index & 3u];
    }
    if (face == 1u) { // +X
        uint ids[4] = {1u, 3u, 7u, 5u};
        return ids[index & 3u];
    }
    if (face == 2u) { // -Y
        uint ids[4] = {0u, 1u, 5u, 4u};
        return ids[index & 3u];
    }
    if (face == 3u) { // +Y
        uint ids[4] = {2u, 6u, 7u, 3u};
        return ids[index & 3u];
    }
    if (face == 4u) { // -Z
        uint ids[4] = {0u, 2u, 3u, 1u};
        return ids[index & 3u];
    }
    uint ids[4] = {4u, 5u, 7u, 6u}; // +Z
    return ids[index & 3u];
}

inline float3 npcBoxFaceLocalNormal(uint face) {
    if (face == 0u)
        return float3(-1, 0, 0);
    if (face == 1u)
        return float3(1, 0, 0);
    if (face == 2u)
        return float3(0, -1, 0);
    if (face == 3u)
        return float3(0, 1, 0);
    if (face == 4u)
        return float3(0, 0, -1);
    return float3(0, 0, 1);
}

inline uint npcPolyFaceCount(thread const NPCShape& shape,
                             device const uint* colliderConvexAssetID,
                             device const ConvexHullGPU* convexHulls) {
    if (shape.kind == 0u)
        return 6u;
    if (shape.kind != 4u)
        return 0u;
    uint asset = colliderConvexAssetID[shape.collider];
    return asset == 0xFFFFFFFFu ? 0u : convexHulls[asset].verticesFaces.w;
}

inline NPCPolyFace npcPolyFace(thread const NPCShape& shape,
                               uint localFace,
                               device const uint* colliderConvexAssetID,
                               device const ConvexHullGPU* convexHulls,
                               device const ConvexFaceGPU* convexFaces) {
    NPCPolyFace result;
    result.valid = false;
    result.hull = shape.kind == 4u;
    result.localIndex = localFace;
    result.loopStart = 0u;
    result.count = 0u;
    result.normal = float3(1, 0, 0);
    result.distance = 0.0f;
    if (shape.kind == 0u) {
        if (localFace >= 6u)
            return result;
        float3 localNormal = npcBoxFaceLocalNormal(localFace);
        uint vertexIndex = npcBoxFaceVertexIndex(localFace, 0u);
        float3 point = shape.center + q_rotate(shape.rotation, npcBoxLocalVertex(shape, vertexIndex));
        result.valid = true;
        result.count = 4u;
        result.normal = q_rotate(shape.rotation, localNormal);
        result.distance = dot(result.normal, point);
        return result;
    }
    if (shape.kind != 4u)
        return result;
    uint asset = colliderConvexAssetID[shape.collider];
    if (asset == 0xFFFFFFFFu)
        return result;
    ConvexHullGPU hull = convexHulls[asset];
    if (localFace >= hull.verticesFaces.w)
        return result;
    ConvexFaceGPU face = convexFaces[hull.verticesFaces.z + localFace];
    result.valid = face.loop.y >= 3u && face.loop.y <= NPC_MAX_FACE_VERTICES;
    result.loopStart = face.loop.x;
    result.count = face.loop.y;
    result.localIndex = face.loop.z;
    result.normal = q_rotate(shape.rotation, face.plane.xyz);
    result.distance = face.plane.w + dot(result.normal, shape.center);
    return result;
}

inline float3 npcPolyFaceVertex(thread const NPCShape& shape,
                                thread const NPCPolyFace& face,
                                uint index,
                                device const uint* colliderConvexAssetID,
                                device const ConvexHullGPU* convexHulls,
                                device const uint* convexFaceVertexIndices,
                                device const float4* convexHullVertices,
                                thread uint& feature) {
    if (!face.hull) {
        uint vertexIndex = npcBoxFaceVertexIndex(face.localIndex, index);
        feature = NPC_FEATURE_BOX_VERTEX | vertexIndex;
        return shape.center + q_rotate(shape.rotation, npcBoxLocalVertex(shape, vertexIndex));
    }
    uint asset = colliderConvexAssetID[shape.collider];
    ConvexHullGPU hull = convexHulls[asset];
    uint localVertex = convexFaceVertexIndices[face.loopStart + index];
    feature = NPC_FEATURE_HULL_VERTEX | (localVertex & 0x0FFFFFFFu);
    return shape.center + q_rotate(shape.rotation, convexHullVertices[hull.verticesFaces.x + localVertex].xyz);
}

inline uint npcFaceFeature(thread const NPCShape& shape, uint face) {
    return (shape.kind == 4u ? NPC_FEATURE_HULL_FACE : NPC_FEATURE_BOX_FACE) | (face & 0x0FFFFFFFu);
}

inline uint npcFaceEdgeFeature(thread const NPCShape& shape, uint face, uint side) {
    uint base = shape.kind == 4u ? NPC_FEATURE_HULL_EDGE : NPC_FEATURE_BOX_EDGE;
    return base | ((face & 0x3FFFu) << 14) | (side & 0x3FFFu);
}

inline NPCPolyFace npcBestPolyFace(thread const NPCShape& shape,
                                   float3 direction,
                                   device const uint* colliderConvexAssetID,
                                   device const ConvexHullGPU* convexHulls,
                                   device const ConvexFaceGPU* convexFaces,
                                   thread float& alignment) {
    NPCPolyFace best;
    best.valid = false;
    alignment = -FLT_MAX;
    uint bestIndex = UINT_MAX;
    uint count = npcPolyFaceCount(shape, colliderConvexAssetID, convexHulls);
    for (uint index = npcLane(); index < count; index += npcLanes()) {
        NPCPolyFace face = npcPolyFace(shape, index, colliderConvexAssetID, convexHulls, convexFaces);
        if (!face.valid)
            continue;
        float value = dot(face.normal, direction);
        if (!best.valid || value > alignment + 1.0e-7f
            || (fabs(value - alignment) <= 1.0e-7f && face.localIndex < best.localIndex)) {
            best = face;
            alignment = value;
            bestIndex = index;
        }
    }
#if NPC_SIMD
    // The best alignment wins; within its tolerance the lowest local index.
    const float top = npcMax(best.valid ? alignment : -FLT_MAX);
    const uint key = best.valid && alignment >= top - 1.0e-7f ? best.localIndex : UINT_MAX;
    const uint localWinner = npcMinU(key);
    if (localWinner == UINT_MAX) {
        best.valid = false;
        alignment = -FLT_MAX;
        return best;
    }
    bestIndex = npcMinU(key == localWinner ? bestIndex : UINT_MAX);
    best = npcPolyFace(shape, bestIndex, colliderConvexAssetID, convexHulls, convexFaces);
    alignment = dot(best.normal, direction);
#endif
    return best;
}

inline int npcClipPolygon(thread const NPCClipVertex* input,
                          int inputCount,
                          float3 planeNormal,
                          float planeDistance,
                          uint referenceFeature,
                          thread NPCClipVertex* output) {
    if (inputCount <= 0)
        return 0;
    int outputCount = 0;
    NPCClipVertex a = input[inputCount - 1];
    float da = dot(planeNormal, a.point) - planeDistance;
    for (int index = 0; index < inputCount; index++) {
        NPCClipVertex b = input[index];
        float db = dot(planeNormal, b.point) - planeDistance;
        bool aInside = da <= PLANE_EPS;
        bool bInside = db <= PLANE_EPS;
        if (aInside != bInside && outputCount < NPC_MAX_FACE_VERTICES) {
            float denominator = da - db;
            float t = fabs(denominator) > SAT_EPS ? clamp(da / denominator, 0.0f, 1.0f) : 0.0f;
            NPCClipVertex clipped;
            clipped.point = mix(a.point, b.point, t);
            clipped.incidentFeature =
                NPC_FEATURE_CLIPPED | (npcMixFeature(a.incidentFeature, b.incidentFeature) & 0x0FFFFFFFu);
            clipped.referenceFeature = referenceFeature;
            output[outputCount++] = clipped;
        }
        if (bInside && outputCount < NPC_MAX_FACE_VERTICES) {
            output[outputCount++] = b;
        }
        a = b;
        da = db;
    }
    return outputCount;
}

inline bool npcAddManifoldContact(thread NPCManifoldContact* contacts,
                                  thread int& count,
                                  float3 pointA,
                                  float3 pointB,
                                  uint2 features,
                                  float mergeDistanceSquared) {
    float3 midpoint = (pointA + pointB) * 0.5f;
    for (int index = 0; index < count; index++) {
        float3 other = (contacts[index].pointA + contacts[index].pointB) * 0.5f;
        if (distance_squared(midpoint, other) <= mergeDistanceSquared) {
            // At a geometric duplicate retain the lexicographically smallest
            // exact feature identity, independent of clipping traversal noise.
            uint2 old = contacts[index].features;
            if (features.x < old.x || (features.x == old.x && features.y < old.y)) {
                contacts[index].pointA = pointA;
                contacts[index].pointB = pointB;
                contacts[index].features = features;
            }
            return false;
        }
    }
    if (count >= NPC_MAX_FACE_VERTICES)
        return false;
    contacts[count].pointA = pointA;
    contacts[count].pointB = pointB;
    contacts[count].features = features;
    count++;
    return true;
}

// Keeps four witnesses spanning the patch: the deepest, the farthest from it in the contact
// plane, the largest triangle with those two, and the largest on the far side of their edge.
// Ties go to the smaller feature pair, so the choice does not depend on clipping order. One pass
// per witness; the caller's contact patch holds four.
inline bool npcFeatureBefore(uint2 key, uint2 old) { return key.x < old.x || (key.x == old.x && key.y < old.y); }

inline int npcReduceManifold(thread const NPCManifoldContact* candidates,
                             int candidateCount,
                             float3 normalBToA,
                             thread NPCManifoldContact* reduced) {
    if (candidateCount <= 4) {
        for (int index = 0; index < candidateCount; index++)
            reduced[index] = candidates[index];
        return candidateCount;
    }
    int keep[4] = {0, -1, -1, -1};
    float deepest = FLT_MAX;
    for (int index = 0; index < candidateCount; index++) {
        const float separation = dot(normalBToA, candidates[index].pointA - candidates[index].pointB);
        if (separation < deepest - 1.0e-7f
            || (fabs(separation - deepest) <= 1.0e-7f
                && npcFeatureBefore(candidates[index].features, candidates[keep[0]].features))) {
            keep[0] = index;
            deepest = min(deepest, separation);
        }
    }
    const float3 origin = 0.5f * (candidates[keep[0]].pointA + candidates[keep[0]].pointB);
    float far = 0.0f;
    for (int index = 0; index < candidateCount; index++) {
        float3 delta = 0.5f * (candidates[index].pointA + candidates[index].pointB) - origin;
        delta -= normalBToA * dot(normalBToA, delta);
        const float spread = dot(delta, delta);
        if (spread > far + 1.0e-10f
            || (keep[1] >= 0 && fabs(spread - far) <= 1.0e-10f
                && npcFeatureBefore(candidates[index].features, candidates[keep[1]].features))) {
            keep[1] = index;
            far = max(far, spread);
        }
    }
    if (keep[1] >= 0) {
        const float3 edge = 0.5f * (candidates[keep[1]].pointA + candidates[keep[1]].pointB) - origin;
        float best = 0.0f;
        for (int index = 0; index < candidateCount; index++) {
            const float area =
                dot(cross(edge, 0.5f * (candidates[index].pointA + candidates[index].pointB) - origin), normalBToA);
            if (fabs(area) > fabs(best) + 1.0e-12f
                || (keep[2] >= 0 && fabs(fabs(area) - fabs(best)) <= 1.0e-12f
                    && npcFeatureBefore(candidates[index].features, candidates[keep[2]].features))) {
                keep[2] = index;
                best = area;
            }
        }
        if (keep[2] >= 0) {
            float opposite = 0.0f;
            for (int index = 0; index < candidateCount; index++) {
                const float area =
                    dot(cross(edge, 0.5f * (candidates[index].pointA + candidates[index].pointB) - origin), normalBToA);
                if (area * best >= 0.0f)
                    continue;
                if (fabs(area) > fabs(opposite) + 1.0e-12f
                    || (keep[3] >= 0 && fabs(fabs(area) - fabs(opposite)) <= 1.0e-12f
                        && npcFeatureBefore(candidates[index].features, candidates[keep[3]].features))) {
                    keep[3] = index;
                    opposite = area;
                }
            }
        }
    }
    int outputCount = 0;
    for (int k = 0; k < 4; k++)
        if (keep[k] >= 0)
            reduced[outputCount++] = candidates[keep[k]];
    return outputCount;
}

inline uint npcPolyEdgeCount(thread const NPCShape& shape,
                             device const uint* colliderConvexAssetID,
                             device const ConvexHullGPU* convexHulls) {
    if (shape.kind == 0u)
        return 12u;
    if (shape.kind != 4u)
        return 0u;
    uint asset = colliderConvexAssetID[shape.collider];
    return asset == 0xFFFFFFFFu ? 0u : convexHulls[asset].edgesLoops.y;
}

inline uint2 npcBoxEdgeVertices(uint edge) {
    uint pairs[24] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 0u, 2u, 1u, 3u, 4u, 6u, 5u, 7u, 0u, 4u, 1u, 5u, 2u, 6u, 3u, 7u};
    uint offset = min(edge, 11u) * 2u;
    return uint2(pairs[offset], pairs[offset + 1u]);
}

inline NPCPolyEdge npcPolyEdge(thread const NPCShape& shape,
                               uint localEdge,
                               device const uint* colliderConvexAssetID,
                               device const ConvexHullGPU* convexHulls,
                               device const ConvexEdgeGPU* convexEdges,
                               device const float4* convexHullVertices) {
    NPCPolyEdge result;
    result.valid = false;
    result.degenerate = false;
    result.localIndex = localEdge;
    result.a = shape.center;
    result.b = shape.center;
    uint2 vertices;
    uint vertexStart = 0u;
    if (shape.kind == 0u) {
        if (localEdge >= 12u)
            return result;
        vertices = npcBoxEdgeVertices(localEdge);
        result.a = shape.center + q_rotate(shape.rotation, npcBoxLocalVertex(shape, vertices.x));
        result.b = shape.center + q_rotate(shape.rotation, npcBoxLocalVertex(shape, vertices.y));
        bool finite = finite3(result.a) && finite3(result.b);
        result.degenerate = finite && distance_squared(result.a, result.b) <= 1.0e-16f;
        result.valid = finite && !result.degenerate;
        return result;
    }
    if (shape.kind != 4u)
        return result;
    uint asset = colliderConvexAssetID[shape.collider];
    if (asset == 0xFFFFFFFFu)
        return result;
    ConvexHullGPU hull = convexHulls[asset];
    if (localEdge >= hull.edgesLoops.y)
        return result;
    ConvexEdgeGPU edge = convexEdges[hull.edgesLoops.x + localEdge];
    vertices = edge.endpointsFaces.xy;
    vertexStart = hull.verticesFaces.x;
    result.a = shape.center + q_rotate(shape.rotation, convexHullVertices[vertexStart + vertices.x].xyz);
    result.b = shape.center + q_rotate(shape.rotation, convexHullVertices[vertexStart + vertices.y].xyz);
    // Half-space cooking can round two routes to the same vertex 1-5 ULPs
    // apart. Such an edge is below the engine's supported geometric
    // resolution (every consumer already refuses it); the complete search
    // skips it rather than aborting, unlike an out-of-range index or a
    // missing asset, which stay invalid.
    bool finite = finite3(result.a) && finite3(result.b);
    result.degenerate = finite && distance_squared(result.a, result.b) <= 1.0e-16f;
    result.valid = finite && !result.degenerate;
    return result;
}

inline bool npcBestEdgeContact(thread const NPCShape& a,
                               thread const NPCShape& b,
                               float3 normalAtoB,
                               device const uint2* colliderHullRange,
                               device const float4* convexHullVertices,
                               device const uint* colliderConvexAssetID,
                               device const ConvexHullGPU* convexHulls,
                               device const ConvexEdgeGPU* convexEdges,
                               thread NPCManifoldContact& contact,
                               thread float& alignment,
                               thread uint& edgePairTests) {
    uint countA = npcPolyEdgeCount(a, colliderConvexAssetID, convexHulls);
    uint countB = npcPolyEdgeCount(b, colliderConvexAssetID, convexHulls);
    if (countA == 0u || countB == 0u)
        return false;
    float supportA = dot(npcShapeSupport(a, normalAtoB, colliderHullRange, convexHullVertices).point, normalAtoB);
    float supportB = dot(npcShapeSupport(b, -normalAtoB, colliderHullRange, convexHullVertices).point, normalAtoB);
    float scale = max(1.0e-3f, max(fabs(a.dimensions.w), fabs(b.dimensions.w)));
    float supportTolerance = max(1.0e-5f, 0.005f * scale);
    bool found = false;
    float bestScore = -FLT_MAX;
    uint bestA = 0u;
    uint bestB = 0u;
    NPCPolyEdge chosenA;
    NPCPolyEdge chosenB;
    alignment = -FLT_MAX;

    // Compact supporting edges once. The previous nested search revisited all
    // E_b edges for every supporting E_a edge (up to 186² in one thread),
    // although almost all failed the same support-plane predicate. If a very
    // coarse shape still creates an excessive Cartesian product, retain the
    // already-valid face/MPR manifold rather than spending unbounded time on
    // optional edge enrichment.
#if NPC_WIDE_EDGE_INDICES
    typedef uint EdgeIndex;
#else
    typedef ushort EdgeIndex;
#endif
    EdgeIndex supportingA[NPC_MAX_POLY_EDGES];
    EdgeIndex supportingB[NPC_MAX_POLY_EDGES];
    uint supportingCountA = 0u;
    uint supportingCountB = 0u;
    // Lanes test the edges; every lane then appends the supporting ones in
    // index order, so all lanes hold the same compacted lists.
    const uint lanes = npcLanes(), lane = npcLane();
    for (uint base = 0u; base < countA; base += lanes) {
        const uint indexA = base + lane;
        bool supporting = false;
        if (indexA < countA) {
            NPCPolyEdge edgeA = npcPolyEdge(a, indexA, colliderConvexAssetID, convexHulls, convexEdges, convexHullVertices);
            supporting = edgeA.valid && max(fabs(supportA - dot(edgeA.a, normalAtoB)),
                                            fabs(supportA - dot(edgeA.b, normalAtoB))) <= supportTolerance;
        }
        for (ulong mask = npcBallot(supporting); mask != 0ul; mask &= mask - 1ul) {
            if (supportingCountA == NPC_MAX_POLY_EDGES)
                return false;
            supportingA[supportingCountA++] = EdgeIndex(base + uint(ctz(mask)));
        }
    }
    for (uint base = 0u; base < countB; base += lanes) {
        const uint indexB = base + lane;
        bool supporting = false;
        if (indexB < countB) {
            NPCPolyEdge edgeB = npcPolyEdge(b, indexB, colliderConvexAssetID, convexHulls, convexEdges, convexHullVertices);
            supporting = edgeB.valid && max(fabs(dot(edgeB.a, normalAtoB) - supportB),
                                            fabs(dot(edgeB.b, normalAtoB) - supportB)) <= supportTolerance;
        }
        for (ulong mask = npcBallot(supporting); mask != 0ul; mask &= mask - 1ul) {
            if (supportingCountB == NPC_MAX_POLY_EDGES)
                return false;
            supportingB[supportingCountB++] = EdgeIndex(base + uint(ctz(mask)));
        }
    }
    uint supportingPairCount = supportingCountA * supportingCountB;
    if (supportingPairCount == 0u || supportingPairCount > NPC_MAX_EDGE_PAIR_TESTS)
        return false;
    edgePairTests += supportingPairCount;

    for (uint pair = lane; pair < supportingPairCount; pair += lanes) {
        const uint candidateA = pair / supportingCountB, candidateB = pair % supportingCountB;
        uint indexA = uint(supportingA[candidateA]);
        NPCPolyEdge edgeA = npcPolyEdge(a, indexA, colliderConvexAssetID, convexHulls, convexEdges, convexHullVertices);
        float deficitA = max(fabs(supportA - dot(edgeA.a, normalAtoB)), fabs(supportA - dot(edgeA.b, normalAtoB)));
        float3 directionA = normalize(edgeA.b - edgeA.a);
        {
            uint indexB = uint(supportingB[candidateB]);
            NPCPolyEdge edgeB =
                npcPolyEdge(b, indexB, colliderConvexAssetID, convexHulls, convexEdges, convexHullVertices);
            float deficitB = max(fabs(dot(edgeB.a, normalAtoB) - supportB), fabs(dot(edgeB.b, normalAtoB) - supportB));
            float3 directionB = normalize(edgeB.b - edgeB.a);
            float3 crossDirection = cross(directionA, directionB);
            float crossLengthSquared = dot(crossDirection, crossDirection);
            if (crossLengthSquared <= 1.0e-10f)
                continue;
            float crossAlignment = fabs(dot(crossDirection * rsqrt(crossLengthSquared), normalAtoB));
            float score = crossAlignment - (deficitA + deficitB) / max(scale, 1.0e-6f);
            if (!found || score > bestScore + 1.0e-7f
                || (fabs(score - bestScore) <= 1.0e-7f && (indexA < bestA || (indexA == bestA && indexB < bestB)))) {
                found = true;
                bestScore = score;
                bestA = indexA;
                bestB = indexB;
                chosenA = edgeA;
                chosenB = edgeB;
                alignment = crossAlignment;
            }
        }
    }
#if NPC_SIMD
    // The best score wins; within its tolerance the lowest (edge A, edge B).
    const float top = npcMax(found ? bestScore : -FLT_MAX);
    const uint key = found && bestScore >= top - 1.0e-7f ? (bestA << 16) | (bestB & 0xFFFFu) : UINT_MAX;
    const uint winner = npcMinU(key);
    found = winner != UINT_MAX;
    if (found) {
        bestA = winner >> 16;
        bestB = winner & 0xFFFFu;
        chosenA = npcPolyEdge(a, bestA, colliderConvexAssetID, convexHulls, convexEdges, convexHullVertices);
        chosenB = npcPolyEdge(b, bestB, colliderConvexAssetID, convexHulls, convexEdges, convexHullVertices);
        const float3 axis = cross(normalize(chosenA.b - chosenA.a), normalize(chosenB.b - chosenB.a));
        alignment = fabs(dot(axis * rsqrt(max(dot(axis, axis), 1.0e-30f)), normalAtoB));
    }
#endif
    if (!found)
        return false;
    npClosestSegSeg(chosenA.a, chosenA.b, chosenB.a, chosenB.b, contact.pointA, contact.pointB);
    contact.features = uint2((a.kind == 4u ? NPC_FEATURE_HULL_EDGE : NPC_FEATURE_BOX_EDGE) | (bestA & 0x0FFFFFFFu),
                             (b.kind == 4u ? NPC_FEATURE_HULL_EDGE : NPC_FEATURE_BOX_EDGE) | (bestB & 0x0FFFFFFFu));
    return finite3(contact.pointA) && finite3(contact.pointB);
}

// A face's area divided by its largest in-plane extent bounds the size at
// which clipping can collapse a thin patch without merging a small full face.
inline float npcPolyFaceWidth(thread const NPCShape& shape, NPCPolyFace face,
                             device const uint* assets, device const ConvexHullGPU* hulls,
                             device const uint* corners, device const float4* vertices) {
    uint ignored;
    const float3 origin = npcPolyFaceVertex(shape, face, 0u, assets, hulls, corners, vertices, ignored);
    float3 prev = npcPolyFaceVertex(shape, face, 1u, assets, hulls, corners, vertices, ignored) - origin;
    const float3 u = prev / max(length(prev), 1e-8f), v = cross(face.normal, u);
    float2 lo = min(float2(0), float2(dot(prev, u), dot(prev, v)));
    float2 hi = max(float2(0), float2(dot(prev, u), dot(prev, v)));
    float area = 0.f;
    for (uint i = 2u; i < face.count; ++i) {
        const float3 p = npcPolyFaceVertex(shape, face, i, assets, hulls, corners, vertices, ignored) - origin;
        const float2 local = float2(dot(p, u), dot(p, v));
        lo = min(lo, local);
        hi = max(hi, local);
        area += dot(cross(prev, p), face.normal);
        prev = p;
    }
    const float2 span = hi - lo;
    return 0.5f * fabs(area) / max(max(span.x, span.y), 1e-8f);
}

NPC_COLD int npcBuildPolyhedralManifold(thread const NPCShape& a,
                                      thread const NPCShape& b,
                                      float3 normalAtoB,
                                      float detectDistance,
                                      device const uint2* colliderHullRange,
                                      device const float4* convexHullVertices,
                                      device const uint* colliderConvexAssetID,
                                      device const ConvexHullGPU* convexHulls,
                                      device const ConvexFaceGPU* convexFaces,
                                      device const uint* convexFaceVertexIndices,
                                      device const ConvexEdgeGPU* convexEdges,
                                      thread NPCManifoldContact* output,
                                      thread uint& edgePairTests) {
    float alignmentA, alignmentB;
    NPCPolyFace faceA = npcBestPolyFace(a, normalAtoB, colliderConvexAssetID, convexHulls, convexFaces, alignmentA);
    NPCPolyFace faceB = npcBestPolyFace(b, -normalAtoB, colliderConvexAssetID, convexHulls, convexFaces, alignmentB);
    if (!faceA.valid || !faceB.valid)
        return 0;

    float faceAlignment = max(alignmentA, alignmentB);
    NPCManifoldContact edgeContact;
    float edgeAlignment = -FLT_MAX;
    // A near-parallel face normal cannot lose to an edge cross-axis. Avoid the
    // potentially O(Ea*Eb) supporting-edge search for the overwhelmingly
    // common broad-face/resting case.
    bool haveEdge = false;
    if (faceAlignment < 0.985f) {
        haveEdge = npcBestEdgeContact(a, b, normalAtoB, colliderHullRange, convexHullVertices, colliderConvexAssetID,
                                      convexHulls, convexEdges, edgeContact, edgeAlignment, edgePairTests);
    }
    // A face wins ties by design. Edge contact is selected only when the MPR
    // normal is materially better explained by a supporting edge cross-axis.
    if (haveEdge && edgeAlignment > faceAlignment + 0.025f && faceAlignment < 0.985f) {
        output[0] = edgeContact;
        return 1;
    }

    bool referenceIsA = fabs(alignmentA - alignmentB) <= 1.0e-7f
        ? faceA.count >= faceB.count : alignmentA > alignmentB;
    NPCShape referenceShape = referenceIsA ? a : b;
    NPCShape incidentShape = referenceIsA ? b : a;
    NPCPolyFace referenceFace = referenceIsA ? faceA : faceB;
    float incidentAlignment;
    NPCPolyFace incidentFace = npcBestPolyFace(incidentShape, -referenceFace.normal, colliderConvexAssetID, convexHulls,
                                               convexFaces, incidentAlignment);
    if (!incidentFace.valid) {
        if (haveEdge) {
            output[0] = edgeContact;
            return 1;
        }
        return 0;
    }

    NPCClipVertex polygonA[NPC_MAX_FACE_VERTICES];
    NPCClipVertex polygonB[NPC_MAX_FACE_VERTICES];
    uint referenceFaceFeature = npcFaceFeature(referenceShape, referenceFace.localIndex);
    NPCManifoldContact candidates[NPC_MAX_FACE_VERTICES];
    int candidateCount = 0;
    const float scale = max(1.0e-3f, max(fabs(a.dimensions.w), fabs(b.dimensions.w)));
    const float faceSlop = detectDistance + max(PLANE_EPS, scale * 1.0e-5f);
    float mergeDistance = max(1.0e-6f, scale * 2.0e-5f);
    constexpr float coplanarNormal = 0.99999f;
    if (incidentAlignment >= coplanarNormal && referenceFace.count >= 4u && incidentFace.count >= 4u) {
        const float widthA = npcPolyFaceWidth(referenceShape, referenceFace, colliderConvexAssetID, convexHulls,
                                             convexFaceVertexIndices, convexHullVertices);
        const float widthB = npcPolyFaceWidth(incidentShape, incidentFace, colliderConvexAssetID, convexHulls,
                                             convexFaceVertexIndices, convexHullVertices);
        mergeDistance = max(mergeDistance, min(0.0031622777f, 0.5f * min(widthA, widthB)));
    }

    // Clip each co-facing facet against the reference face. Near-planar hulls
    // can have several supporting triangles with distinct material depths.
    const uint peerCount = incidentAlignment >= coplanarNormal && incidentShape.kind == SHAPE_HULL
        ? npcPolyFaceCount(incidentShape, colliderConvexAssetID, convexHulls) : 0u;
    // Lanes filter the co-facing facets; each one found is clipped in face order.
    const uint facetLanes = npcLanes();
    ulong peers = 0ul;
    uint peerBase = 0u;
    for (uint pass = 0u; pass <= peerCount;) {
        NPCPolyFace facet = incidentFace;
        if (pass > 0u) {
            if (peers == 0ul) {
                if (peerBase >= peerCount) break;
                const uint index = peerBase + npcLane();
                bool coplanar = false;
                if (index < peerCount) {
                    const NPCPolyFace peer = npcPolyFace(incidentShape, index, colliderConvexAssetID, convexHulls, convexFaces);
                    coplanar = peer.valid && peer.localIndex != incidentFace.localIndex
                        && dot(peer.normal, incidentFace.normal) >= coplanarNormal;
                }
                peers = npcBallot(coplanar);
                const uint chunk = peerBase;
                peerBase += facetLanes;
                if (peers == 0ul) continue;
                pass = chunk + 1u;
            }
            const uint index = pass - 1u - ((pass - 1u) % facetLanes) + uint(ctz(peers));
            peers &= peers - 1ul;
            facet = npcPolyFace(incidentShape, index, colliderConvexAssetID, convexHulls, convexFaces);
        } else {
            pass = 1u;
        }
        int polygonCount = int(facet.count);
        for (int index = 0; index < polygonCount; index++) {
            uint vertexFeature;
            polygonA[index].point =
                npcPolyFaceVertex(incidentShape, facet, uint(index), colliderConvexAssetID, convexHulls,
                                  convexFaceVertexIndices, convexHullVertices, vertexFeature);
            polygonA[index].incidentFeature = vertexFeature;
            polygonA[index].referenceFeature = referenceFaceFeature;
        }

        uint clipSteps = 0u;
        for (uint side = 0u; side < referenceFace.count; side++) {
            uint ignoredFeature;
            float3 p0 = npcPolyFaceVertex(referenceShape, referenceFace, side, colliderConvexAssetID, convexHulls,
                                          convexFaceVertexIndices, convexHullVertices, ignoredFeature);
            float3 p1 =
                npcPolyFaceVertex(referenceShape, referenceFace, (side + 1u) % referenceFace.count, colliderConvexAssetID,
                                  convexHulls, convexFaceVertexIndices, convexHullVertices, ignoredFeature);
            float3 rawNormal = cross(p1 - p0, referenceFace.normal);
            float rawLenSq = dot(rawNormal, rawNormal);
            if (!finite_bits(rawLenSq) || rawLenSq <= 1.0e-16f)
                continue;
            float3 sideNormal = rawNormal * rsqrt(rawLenSq);
            uint edgeFeature = npcFaceEdgeFeature(referenceShape, referenceFace.localIndex, side);
            if ((clipSteps & 1u) == 0u) {
                polygonCount =
                    npcClipPolygon(polygonA, polygonCount, sideNormal, dot(sideNormal, p0), edgeFeature, polygonB);
            } else {
                polygonCount =
                    npcClipPolygon(polygonB, polygonCount, sideNormal, dot(sideNormal, p0), edgeFeature, polygonA);
            }
            clipSteps++;
            if (polygonCount == 0)
                break;
        }

        thread NPCClipVertex* clipped = (clipSteps & 1u) == 0u ? polygonA : polygonB;
        for (int index = 0; index < polygonCount; index++) {
            float3 incidentPoint = clipped[index].point;
            float separation = dot(referenceFace.normal, incidentPoint) - referenceFace.distance;
            if (separation > faceSlop)
                continue;
            float3 referencePoint = incidentPoint - referenceFace.normal * separation;
            float3 pointA = referenceIsA ? referencePoint : incidentPoint;
            float3 pointB = referenceIsA ? incidentPoint : referencePoint;
            uint2 features = referenceIsA ? uint2(clipped[index].referenceFeature, clipped[index].incidentFeature)
                                          : uint2(clipped[index].incidentFeature, clipped[index].referenceFeature);
            if (candidateCount == NPC_MAX_FACE_VERTICES) {
                // Co-facing polygons can produce more candidates than a
                // single clip workspace. Keep support before visiting the next facet.
                candidateCount = npcReduceManifold(candidates, candidateCount, -normalAtoB, output);
                for (int kept = 0; kept < candidateCount; ++kept) candidates[kept] = output[kept];
            }
            npcAddManifoldContact(candidates, candidateCount, pointA, pointB, features, mergeDistance * mergeDistance);
        }
    }
    if (candidateCount == 0) {
        if (haveEdge) {
            output[0] = edgeContact;
            return 1;
        }
        return 0;
    }
    return npcReduceManifold(candidates, candidateCount, -normalAtoB, output);
}

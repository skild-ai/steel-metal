// SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
//
// Complete polyhedral separating-axis search and query statistics, the certified fallback when MPR and GJK are inconclusive: an altered Metal implementation inspired by Newton commits
// 37b75a212112cebc35bdbfb521357b8a2900d6be and
// 8e2f385a3d17f27152479e77c5472d14f95ae09f (Jitter Physics 2 derived).
// See THIRD_PARTY_NOTICES.md.

#include <metal_stdlib>
using namespace metal;

// Adjacent outward face normals of a polyhedron edge in the query frame.
inline bool npcPolyEdgeFaceNormals(thread const NPCShape& shape,
                                   uint localEdge,
                                   device const uint* assetIDs,
                                   device const ConvexHullGPU* hulls,
                                   device const ConvexFaceGPU* faces,
                                   device const ConvexEdgeGPU* edges,
                                   thread float3& n0,
                                   thread float3& n1) {
    if (shape.kind == 0u) {
        if (localEdge >= 12u)
            return false;
        uint2 v = npcBoxEdgeVertices(localEdge);
        uint along = v.x ^ v.y; // the single differing vertex bit is the edge axis
        uint count = 0u;
        for (uint axis = 0u; axis < 3u; ++axis) {
            if ((along & (1u << axis)) != 0u)
                continue;
            uint face = 2u * axis + (((v.x >> axis) & 1u) != 0u ? 1u : 0u);
            float3 n = q_rotate(shape.rotation, npcBoxFaceLocalNormal(face));
            if (count == 0u)
                n0 = n;
            else
                n1 = n;
            ++count;
        }
        return count == 2u;
    }
    if (shape.kind != 4u)
        return false;
    uint asset = assetIDs[shape.collider];
    if (asset == 0xFFFFFFFFu)
        return false;
    ConvexHullGPU hull = hulls[asset];
    if (localEdge >= hull.edgesLoops.y)
        return false;
    ConvexEdgeGPU edge = edges[hull.edgesLoops.x + localEdge];
    if (edge.endpointsFaces.z == edge.endpointsFaces.w)
        return false;
    NPCPolyFace f0 = npcPolyFace(shape, edge.endpointsFaces.z, assetIDs, hulls, faces);
    NPCPolyFace f1 = npcPolyFace(shape, edge.endpointsFaces.w, assetIDs, hulls, faces);
    if (!f0.valid || !f1.valid)
        return false;
    n0 = f0.normal;
    n1 = f1.normal;
    return true;
}

// Gauss-map arc test (Gregorius, GDC 2015). An edge pair realises a face of
// the Minkowski difference, and so can be a separating axis or the minimum
// translation, only when the arc between A's adjacent normals crosses the arc
// between B's negated adjacent normals. Pairs that clearly cannot are pruned;
// near-boundary and degenerate pairs are kept, so pruning never drops an axis
// the complete search would have needed.
inline bool npcEdgePairCannotBeMinkowskiFace(float3 a, float3 b, float3 nb0, float3 nb1) {
    float3 c = -nb0, d = -nb1;
    float3 bxa = cross(b, a);
    float3 dxc = cross(d, c);
    float cba = dot(c, bxa), dba = dot(d, bxa);
    float adc = dot(a, dxc), bdc = dot(b, dxc);
    if (!finite_bits(cba) || !finite_bits(dba) || !finite_bits(adc) || !finite_bits(bdc))
        return false;
    const float eps = 1.0e-8f;
    return (cba * dba > eps) || (adc * bdc > eps) || (cba * bdc < -eps);
}

inline void npcFlushConvexQueryStats(device atomic_uint* counters,
                                     uint mpr,
                                     uint gjk,
                                     uint swapped,
                                     uint enlarged,
                                     uint face,
                                     uint sat,
                                     uint satQueries,
                                     uint satEdgeAxes,
                                     uint satEdgePruned) {
    if (!counters) return;
    if (mpr)
        atomic_fetch_add_explicit(&counters[CTR_CONVEX_MPR_ACCEPTED], mpr, memory_order_relaxed);
    if (gjk)
        atomic_fetch_add_explicit(&counters[CTR_CONVEX_GJK_SEPARATED], gjk, memory_order_relaxed);
    if (swapped)
        atomic_fetch_add_explicit(&counters[CTR_CONVEX_RECOVERED_SWAPPED], swapped, memory_order_relaxed);
    if (enlarged)
        atomic_fetch_add_explicit(&counters[CTR_CONVEX_RECOVERED_ENLARGED], enlarged, memory_order_relaxed);
    if (face)
        atomic_fetch_add_explicit(&counters[CTR_CONVEX_RECOVERED_FACE], face, memory_order_relaxed);
    if (sat)
        atomic_fetch_add_explicit(&counters[CTR_CONVEX_RECOVERED_SAT], sat, memory_order_relaxed);
    if (satQueries)
        atomic_fetch_add_explicit(&counters[CTR_CONVEX_SAT_QUERIES], satQueries, memory_order_relaxed);
    if (satEdgeAxes)
        atomic_fetch_add_explicit(&counters[CTR_CONVEX_SAT_EDGE_AXES], satEdgeAxes, memory_order_relaxed);
    if (satEdgePruned)
        atomic_fetch_add_explicit(&counters[CTR_CONVEX_SAT_EDGE_PRUNED], satEdgePruned, memory_order_relaxed);
}

// Complete polyhedral SAT for the rare polytope query that MPR/GJK cannot

// certify. Unlike a box-face-only guess this includes hull faces and every
// edge/edge cross axis, so floor-edge contacts are classified too.
inline bool npcSATAxis(thread const NPCShape& a,
                       thread const NPCShape& b,
                       float3 axis,
                       device const uint2* ranges,
                       device const float4* vertices,
                       thread float& bestGap,
                       thread float3& bestNormal) {
    float lengthSquared = dot(axis, axis);
    if (!finite_bits(lengthSquared))
        return false;
    if (lengthSquared == 0.0f)
        return true; // exactly parallel edges
    float3 n = axis * rsqrt(lengthSquared);
    if (!finite3(n))
        return false;
    float aMax = dot(npcShapeSupport(a, n, ranges, vertices).point, n);
    float aMin = dot(npcShapeSupport(a, -n, ranges, vertices).point, n);
    float bMax = dot(npcShapeSupport(b, n, ranges, vertices).point, n);
    float bMin = dot(npcShapeSupport(b, -n, ranges, vertices).point, n);
    float forward = bMin - aMax, reverse = aMin - bMax;
    if (!finite_bits(forward) || !finite_bits(reverse))
        return false;
    if (forward > bestGap) {
        bestGap = forward;
        bestNormal = n;
    }
    if (reverse > bestGap) {
        bestGap = reverse;
        bestNormal = -n;
    }
    return true;
}

// One axis inside a lane-strided loop: the four support scans run on this lane.
inline bool npcSATAxisSerial(thread const NPCShape& a, thread const NPCShape& b, float3 axis,
                             device const uint2* ranges, device const float4* vertices,
                             thread float& bestGap, thread float3& bestNormal) {
    float lengthSquared = dot(axis, axis);
    if (!finite_bits(lengthSquared))
        return false;
    if (lengthSquared == 0.0f)
        return true;
    float3 n = axis * rsqrt(lengthSquared);
    if (!finite3(n))
        return false;
    float aMax = dot(npcShapeSupportSerial(a, n, ranges, vertices).point, n);
    float aMin = dot(npcShapeSupportSerial(a, -n, ranges, vertices).point, n);
    float bMax = dot(npcShapeSupportSerial(b, n, ranges, vertices).point, n);
    float bMin = dot(npcShapeSupportSerial(b, -n, ranges, vertices).point, n);
    float forward = bMin - aMax, reverse = aMin - bMax;
    if (!finite_bits(forward) || !finite_bits(reverse))
        return false;
    if (forward > bestGap) {
        bestGap = forward;
        bestNormal = n;
    }
    if (reverse > bestGap) {
        bestGap = reverse;
        bestNormal = -n;
    }
    return true;
}

// A portal on the enlarged CSO converges to a supporting plane of the
// dilated shapes, not to their closest direction. Its corrected distance is
// only the undilated shapes' support gap along that portal normal: a lower
// bound on the signed distance that can sit far below it, and below the
// oriented-bounds gap that rejects the pair up front (it can even report
// overlap for separated shapes). Use the best support gap over the portal
// normal and both shapes' frame axes as an additional rejection bound.
// Keep the MPR witnesses intact: projecting support vertices to a common
// tangent midpoint does not generally put either point on its hull surface.
NPC_COLD float npcEnlargedSupportGap(thread const NPCShape& a,
                                   thread const NPCShape& b,
                                   device const uint2* ranges,
                                   device const float4* vertices,
                                   thread const NPCResult& result) {
    if (!result.valid || !finite_bits(result.signedDistance))
        return -FLT_MAX;
    NPCShape localA, localB;
    float3 origin;
    float4 rotation;
    npcMakeAFrame(a, b, localA, localB, origin, rotation);
    float bestGap = -FLT_MAX;
    float3 bestNormal = float3(1, 0, 0);
    if (!npcSATAxis(localA, localB, q_rotate(q_conj(rotation), result.normalAB), ranges, vertices, bestGap, bestNormal))
        return -FLT_MAX;
    for (uint axis = 0u; axis < 3u; ++axis) {
        float3 unit = float3(0);
        unit[axis] = 1.0f;
        if (!npcSATAxis(localA, localB, q_rotate(localA.rotation, unit), ranges, vertices, bestGap, bestNormal))
            return -FLT_MAX;
        if (!npcSATAxis(localA, localB, q_rotate(localB.rotation, unit), ranges, vertices, bestGap, bestNormal))
            return -FLT_MAX;
    }
    return bestGap;
}

NPC_COLD NPCResult npcPolySATWitness(thread const NPCShape& a,
                                   thread const NPCShape& b,
                                   float maxDistance,
                                   device const uint2* ranges,
                                   device const float4* vertices,
                                   device const uint* assetIDs,
                                   device const ConvexHullGPU* hulls,
                                   device const ConvexFaceGPU* faces,
                                   device const uint* loops,
                                   device const ConvexEdgeGPU* edges,
                                   thread uint& edgeAxesTested,
                                   thread uint& edgePairsPruned) {
    NPCResult out;
    out.valid = false;
    out.overlap = false;
    if (!((a.kind == 0u || a.kind == 4u) && (b.kind == 0u || b.kind == 4u)))
        return out;
    NPCShape localA, localB;
    float3 origin;
    float4 rotation;
    npcMakeAFrame(a, b, localA, localB, origin, rotation);
    uint facesA = npcPolyFaceCount(localA, assetIDs, hulls);
    uint facesB = npcPolyFaceCount(localB, assetIDs, hulls);
    uint edgesA = npcPolyEdgeCount(localA, assetIDs, hulls);
    uint edgesB = npcPolyEdgeCount(localB, assetIDs, hulls);
    // Fail closed outside the complete-query budget; never truncate axes.
    // Detailed rounded floors against small hardware exceed 16K edge axes.
    // Two supported 120-vertex rounded hulls can each have 300 edges.
    // 128K covers their complete 90K-axis query without truncation.
    if (facesA == 0u || facesB == 0u || edgesA == 0u || edgesB == 0u || facesA > 2048u || facesB > 2048u
        || edgesA > 2048u || edgesB > 2048u || edgesA * edgesB > 131072u)
        return out;
    // Every face axis and edge cross axis, split over the lanes; each lane
    // keeps its best gap, then the group keeps the largest at the lowest lane.
    float bestGap = -FLT_MAX;
    float3 bestNormal = float3(1, 0, 0);
    const uint lane = npcLane(), lanes = npcLanes();
    bool failed = false;
    for (uint f = lane; f < facesA + facesB && !failed; f += lanes) {
        const bool onA = f < facesA;
        NPCPolyFace face = npcPolyFace(onA ? localA : localB, onA ? f : f - facesA, assetIDs, hulls, faces);
        failed = !face.valid || !npcSATAxisSerial(localA, localB, face.normal, ranges, vertices, bestGap, bestNormal);
    }
    uint tested = 0u, pruned = 0u;
    for (uint k = lane; k < edgesA * edgesB && !failed; k += lanes) {
        const uint i = k / edgesB, j = k % edgesB;
        NPCPolyEdge ea = npcPolyEdge(localA, i, assetIDs, hulls, edges, vertices);
        if (!ea.valid) {
            failed = !ea.degenerate;
            continue;
        }
        float3 na0 = float3(0), na1 = float3(0), nb0 = float3(0), nb1 = float3(0);
        if (npcPolyEdgeFaceNormals(localA, i, assetIDs, hulls, faces, edges, na0, na1)
            && npcPolyEdgeFaceNormals(localB, j, assetIDs, hulls, faces, edges, nb0, nb1)
            && npcEdgePairCannotBeMinkowskiFace(na0, na1, nb0, nb1)) {
            ++pruned;
            continue;
        }
        NPCPolyEdge eb = npcPolyEdge(localB, j, assetIDs, hulls, edges, vertices);
        if (!eb.valid) {
            failed = !eb.degenerate;
            continue;
        }
        ++tested;
        failed = !npcSATAxisSerial(localA, localB, cross(ea.b - ea.a, eb.b - eb.a), ranges, vertices, bestGap,
                                   bestNormal);
    }
    edgeAxesTested += npcSumU(tested);
    edgePairsPruned += npcSumU(pruned);
    if (npcAny(failed))
        return out;
    {
        const float top = npcMax(bestGap);
        const uint winner = npcMinU(bestGap == top ? lane : UINT_MAX);
        bestNormal = npcFrom(bestNormal, winner);
        bestGap = top;
    }
    // A separation certified beyond the detection band is an answer, not a
    // failure: the caller discards any pair whose distance exceeds its band,
    // and maxDistance bounds that band. The slack scales with the projected
    // magnitudes so a room-sized slab and a small prop share one rule.
    float bandSlack =
        8.0f * FLT_EPSILON
        * (fabs(maxDistance) + fabs(dot(npcShapeSupport(localA, bestNormal, ranges, vertices).point, bestNormal))
           + fabs(dot(npcShapeSupport(localB, -bestNormal, ranges, vertices).point, bestNormal)));
    if (bestGap > maxDistance + bandSlack) {
        // Support points along the certified axis, not a closest-point pair:
        // the caller discards a pair beyond its band before reading them.
        out.pointA = npcShapeSupport(localA, bestNormal, ranges, vertices).point;
        out.pointB = npcShapeSupport(localB, -bestNormal, ranges, vertices).point;
        out.normalAB = bestNormal;
        out.signedDistance = bestGap;
        out.featureA = NPC_FEATURE_SMOOTH;
        out.featureB = NPC_FEATURE_SMOOTH;
        out.valid = true;
        out.overlap = false;
        return npcResultFromAFrame(out, origin, rotation);
    }
    if (bestGap > 0.0f) {
        // Edge-edge separation at a box rim: enumerate candidates rather than
        // accepting the heuristic edge score used for manifold enrichment.
        // Any pair of surface points attaining the SAT lower bound certifies
        // the closest distance (within the existing local witness tolerance).
        uint countA = npcPolyEdgeCount(localA, assetIDs, hulls);
        uint countB = npcPolyEdgeCount(localB, assetIDs, hulls);
        float supportA = dot(npcShapeSupport(localA, bestNormal, ranges, vertices).point, bestNormal);
        float supportB = dot(npcShapeSupport(localB, -bestNormal, ranges, vertices).point, bestNormal);
        for (uint i = 0u; i < countA; ++i) {
            NPCPolyEdge ea = npcPolyEdge(localA, i, assetIDs, hulls, edges, vertices);
            if (!ea.valid) {
                if (ea.degenerate)
                    continue;
                return out;
            }
            if (min(fabs(dot(ea.a, bestNormal) - supportA), fabs(dot(ea.b, bestNormal) - supportA)) > 5.0e-5f)
                continue;
            for (uint j = 0u; j < countB; ++j) {
                NPCPolyEdge eb = npcPolyEdge(localB, j, assetIDs, hulls, edges, vertices);
                if (!eb.valid) {
                    if (eb.degenerate)
                        continue;
                    return out;
                }
                if (min(fabs(dot(eb.a, bestNormal) - supportB), fabs(dot(eb.b, bestNormal) - supportB)) > 5.0e-5f)
                    continue;
                float3 pa, pb;
                npClosestSegSeg(ea.a, ea.b, eb.a, eb.b, pa, pb);
                float distance = length(pb - pa);
                if (!finite3(pa) || !finite3(pb) || !finite_bits(distance) || distance <= 0.0f
                    || fabs(distance - bestGap) > 5.0e-5f)
                    continue;
                out.pointA = pa;
                out.pointB = pb;
                out.signedDistance = distance;
                out.normalAB = (pb - pa) / distance;
                out.featureA = (localA.kind == 4u ? NPC_FEATURE_HULL_EDGE : NPC_FEATURE_BOX_EDGE) | i;
                out.featureB = (localB.kind == 4u ? NPC_FEATURE_HULL_EDGE : NPC_FEATURE_BOX_EDGE) | j;
                out.valid = true;
                out.overlap = false;
                return npcResultFromAFrame(out, origin, rotation);
            }
        }
    }
    NPCManifoldContact contacts[MAX_CONTACTS];
    uint attempts = 0u;
    int count = npcBuildPolyhedralManifold(localA, localB, bestNormal, maxDistance, ranges, vertices, assetIDs, hulls,
                                           faces, loops, edges, contacts, attempts);
    if (count == 0 && bestGap > maxDistance) {
        // Just beyond the band edge the clipper may keep no contact. The
        // caller discards this certified separation before reading points.
        out.pointA = npcShapeSupport(localA, bestNormal, ranges, vertices).point;
        out.pointB = npcShapeSupport(localB, -bestNormal, ranges, vertices).point;
        out.normalAB = bestNormal;
        out.signedDistance = bestGap;
        out.featureA = NPC_FEATURE_SMOOTH;
        out.featureB = NPC_FEATURE_SMOOTH;
        out.valid = true;
        out.overlap = false;
        return npcResultFromAFrame(out, origin, rotation);
    }
    // Reconstruct actual surface witnesses, not unrelated support vertices.
    for (int i = 0; i < count; ++i) {
        out.pointA = contacts[i].pointA;
        out.pointB = contacts[i].pointB;
        out.normalAB = bestNormal;
        out.signedDistance = dot(out.pointB - out.pointA, bestNormal);
        out.featureA = contacts[i].features.x;
        out.featureB = contacts[i].features.y;
        // For separation, SAT is only a lower bound. A surface witness must
        // attain that bound before it can serve as a closest-point result.
        out.overlap = true;
        out.valid = bestGap <= 0.0f ? out.signedDistance <= 0.0f
                                    : out.signedDistance > 0.0f && fabs(out.signedDistance - bestGap) <= 5.0e-5f;
        if (npcCorrectedMPRInAFrameIsConsistent(out)) {
            out.overlap = bestGap <= 0.0f;
            return npcResultFromAFrame(out, origin, rotation);
        }
    }
    out.valid = false;
    return out;
}

// Certified hull-versus-sphere/capsule witness (avbd-metal main, #70).
// A support-plane gap alone cannot repair an underreported MPR witness.
// Enumerate real polyhedron surface / sphere-or-capsule core witnesses, then
// certify the chosen distance against the shapes' opposing support planes.
// Work in the polyhedron frame to keep the certificate translation stable.
// When the core reaches into the polyhedron there is no closest surface point
// to certify; npcCoreInsideWitness answers those.

// A sphere or capsule whose core (centre or axis segment, `start`..`end`) is
// behind every face plane of the polyhedron at some point: the core is pushed
// out through the face it is least far behind. The depth along that face's
// normal moves the whole core past the plane, so the contact separates the
// pair; it is the least such depth over the faces, not over edge directions,
// so near an edge it can exceed the true penetration by the core's reach past
// that edge. Invalid when a face plane has the whole core in front of it (the
// core is outside, and the closest-point witness is the one to use).
// All in the polyhedron's frame.
inline NPCResult npcCoreInsideWitness(thread const NPCShape& p,
                                      float3 start,
                                      float3 end,
                                      float radius,
                                      uint smoothKind,
                                      device const uint* assets,
                                      device const ConvexHullGPU* hulls,
                                      device const ConvexFaceGPU* faces) {
    NPCResult out;
    out.valid = false;
    out.overlap = false;
    float least = FLT_MAX;
    float3 normal = 0, deepest = 0;
    uint feature = 0;
    uint count = npcPolyFaceCount(p, assets, hulls);
    for (uint f = 0; f < count; f++) {
        NPCPolyFace face = npcPolyFace(p, f, assets, hulls, faces);
        if (!face.valid)
            return out;
        float gapStart = dot(face.normal, start) - face.distance, gapEnd = dot(face.normal, end) - face.distance;
        float depth = -min(gapStart, gapEnd);
        if (depth < 0.0f)
            return out;
        if (depth < least) {
            least = depth;
            normal = face.normal;
            deepest = gapStart < gapEnd ? start : end;
            feature = npcFaceFeature(p, f);
        }
    }
    if (count == 0u || !finite_bits(least) || least == FLT_MAX)
        return out;
    out.valid = true;
    out.overlap = true;
    out.signedDistance = -least - radius;
    out.normalAB = normal;
    out.pointA = deepest + least * normal;
    out.pointB = deepest - radius * normal;
    out.featureA = feature;
    out.featureB = NPC_FEATURE_SMOOTH | (smoothKind == 1u ? 1u : 2u);
    return out;
}

NPC_COLD NPCResult npcSmoothPolyWitness(thread const NPCShape& a,
                                      thread const NPCShape& b,
                                      device const uint2* ranges,
                                      device const float4* vertices,
                                      device const uint* assets,
                                      device const ConvexHullGPU* hulls,
                                      device const ConvexFaceGPU* faces,
                                      device const uint* indices) {
    NPCResult out;
    out.valid = false;
    out.overlap = false;
    bool swap = a.kind == 1u || a.kind == 3u;
    NPCShape poly = swap ? b : a, smooth = swap ? a : b;
    if ((poly.kind != 0u && poly.kind != 4u) || (smooth.kind != 1u && smooth.kind != 3u))
        return out;
    NPCShape p, s;
    float3 origin;
    float4 rotation;
    npcMakeAFrame(poly, smooth, p, s, origin, rotation);
    float radius = s.kind == 1u ? s.dimensions.x * 0.5f : s.dimensions.y;
    float3 halfAxis = s.kind == 1u ? float3(0) : q_rotate(s.rotation, float3(0, 0, s.dimensions.x * 0.5f));
    float3 start = s.center - halfAxis, end = s.center + halfAxis;
    float best = FLT_MAX;
    float3 core = 0, surface = 0;
    uint feature = 0;
    uint count = npcPolyFaceCount(p, assets, hulls);
    for (uint f = 0; f < count; f++) {
        NPCPolyFace face = npcPolyFace(p, f, assets, hulls, faces);
        if (!face.valid)
            return out;
        for (uint endpoint = 0; endpoint < 2; endpoint++) {
            float3 point = endpoint == 0 ? start : end;
            float gap = dot(face.normal, point) - face.distance;
            float3 projected = point - gap * face.normal;
            bool inside = true;
            for (uint k = 0; k < face.count; k++) {
                uint unused;
                float3 v0 = npcPolyFaceVertex(p, face, k, assets, hulls, indices, vertices, unused);
                float3 v1 = npcPolyFaceVertex(p, face, (k + 1) % face.count, assets, hulls, indices, vertices, unused);
                if (dot(cross(v1 - v0, projected - v0), face.normal) < 0)
                    inside = false;
            }
            if (inside && gap * gap < best) {
                best = gap * gap;
                core = point;
                surface = projected;
                feature = npcFaceFeature(p, f);
            }
        }
        for (uint k = 0; k < face.count; k++) {
            uint unused;
            float3 v0 = npcPolyFaceVertex(p, face, k, assets, hulls, indices, vertices, unused);
            float3 v1 = npcPolyFaceVertex(p, face, (k + 1) % face.count, assets, hulls, indices, vertices, unused);
            float3 x, y;
            npClosestSegSeg(start, end, v0, v1, x, y);
            float d2 = dot(x - y, x - y);
            if (d2 < best) {
                best = d2;
                core = x;
                surface = y;
                feature = npcFaceEdgeFeature(p, f, k);
            }
        }
    }
    if (!finite_bits(best) || best == FLT_MAX)
        return out;
    bool certified = false;
    if (best > 0) {
        float distance = sqrt(best);
        float3 normal = (core - surface) / distance;
        NPCShapePoint hp = npcShapeSupport(p, normal, ranges, vertices);
        NPCShapePoint sp = npcShapeSupport(s, -normal, ranges, vertices);
        float lower = dot(sp.point - hp.point, normal), upper = distance - radius;
        float error = 32.0f * FLT_EPSILON * (length(s.center) + length(p.dimensions.xyz) + length(s.dimensions.xyz));
        // Where a capsule's axis crosses an edge at right angles to the normal, the support plane is
        // taken at an end of the axis and the distance at the crossing: a normal off by 2e-5 rad, which
        // is what single precision gives the crossing of centimetre shapes, moves one against the other
        // by a few tenths of a micrometre. Four micrometres are far below any contact gap, and far
        // above that; a witness on the wrong feature is off by much more.
        if (finite_bits(lower) && fabs(upper - lower) <= max(error, 4.0e-6f)) {
            certified = true;
            out.valid = true;
            out.overlap = upper <= 0;
            out.signedDistance = upper;
            out.normalAB = normal;
            out.pointA = surface;
            out.pointB = core - radius * normal;
            out.featureA = feature;
            out.featureB = NPC_FEATURE_SMOOTH | (s.kind == 1u ? 1u : 2u);
        }
    }
    if (!certified) {
        // The core touches or is inside the polyhedron, where the nearest surface point is no witness.
        out = npcCoreInsideWitness(p, start, end, radius, s.kind, assets, hulls, faces);
        if (!out.valid)
            return out;
    }
    out = npcResultFromAFrame(out, origin, rotation);
    if (swap) {
        float3 point = out.pointA;
        out.pointA = out.pointB;
        out.pointB = point;
        uint feat = out.featureA;
        out.featureA = out.featureB;
        out.featureB = feat;
        out.normalAB = -out.normalAB;
    }
    return out;
}

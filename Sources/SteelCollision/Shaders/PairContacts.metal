#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Per-pair contact generation. One routine per pair family, all with the same
// contract: given the pair context, fill `out` with up to MAX_CONTACTS world
// witness pairs (xA on collider A, xB on collider B), a stable feature id per
// contact, and one normal pointing from B toward A. `out.count == 0` means no
// contact. The routines carry only geometry; 41_narrowphase.metal turns the
// result into a ContactManifold.
//
//   hull pair        any pair with a cooked hull: oriented-bounds rejection,
//                    MPR, GJK and the certified recovery chain, polyhedral
//                    manifold (31-33_*.metal)
//   capsule pair     capsule with sphere, capsule or box
//   torus pair       torus with sphere, box, capsule or torus
//   sphere pair      sphere with sphere or box
//   box pair         box with box (SAT, face clipping, edge-edge)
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
    NPBox A, B;              // oriented boxes of both colliders
};

inline bool npHasBearingCap(uint kind, float3 size, float3 direction) {
    if (kind == SHAPE_CYLINDER && size.z == 0.f)
        return fabs(direction.z) >= 0.92387953f; // within 22.5 degrees of the cap axis
    if (kind == SHAPE_CYLINDER || kind == SHAPE_CONE) {
        if (fabs(direction.z) < 0.99999f || (kind == SHAPE_CONE && direction.z >= 0.f)) return false;
        return fabs(npcCurvedSupport(kind, size, direction).z) == size.y;
    }
    return false;
}

inline float2 npQuarterTurn(float2 radial, uint index) {
    if (index == 1u) return float2(-radial.y, radial.x);
    if (index == 2u) return -radial;
    if (index == 3u) return float2(radial.y, -radial.x);
    return radial;
}

inline NPContact npPlaneWitness(float3 point, float gap, float3 normal, bool planeA, uint feature) {
    const float3 projected = point - gap * normal;
    return {planeA ? projected : point, planeA ? point : projected, feature};
}

// Start with the deepest hull vertex, then cover the plane footprint with
// material vertices. Weight depth so stacked or nearly aligned vertices
// cannot displace the bearing surface in a deep or tilted contact.
inline void npHullPlanePatch(uint2 hull, device const float4* vertices, float3 localNormal, float3 normal,
                            float3 center, float4 rotation, float centerGap, float reach, bool planeA,
                            thread NPPairContacts& out) {
    const float depthScale = max(1e-6f, 0.1f * reach);
    float deepest = FLT_MAX;
    float3 projections[4];
    for (int slot = 0; slot < 4; ++slot) {
        uint best = UINT_MAX;
        float bestScore = -FLT_MAX;
        float bestGap = 0.f;
        float3 bestProjection = float3(0);
        // Lane-strided under NPC_SIMD; the best score wins, then the lowest vertex.
        for (uint i = npcLane(); i < hull.y; i += npcLanes()) {
            const float3 localPoint = vertices[hull.x + i].xyz;
            const float height = dot(localNormal, localPoint);
            const float gap = centerGap + height;
            if (gap > reach) continue;
            const float3 projected = localPoint - height * localNormal;
            float score = -gap;
            if (slot > 0) {
                float spread = FLT_MAX;
                for (int j = 0; j < slot; ++j) {
                    const float3 delta = projected - projections[j];
                    spread = min(spread, dot(delta, delta));
                }
                const float weight = 1.f + max(0.f, gap - deepest) / depthScale;
                score = spread / (weight * weight);
            }
            if (score > bestScore) {
                best = i;
                bestScore = score;
                bestGap = gap;
                bestProjection = projected;
            }
        }
        const float top = npcMax(best == UINT_MAX ? -FLT_MAX : bestScore);
        best = npcMinU(best != UINT_MAX && bestScore == top ? best : UINT_MAX);
        if (best == UINT_MAX || (slot > 0 && top <= 1e-12f)) break;
        {
            const float3 localPoint = vertices[hull.x + best].xyz;
            const float height = dot(localNormal, localPoint);
            bestGap = centerGap + height;
            bestProjection = localPoint - height * localNormal;
        }
        if (slot == 0) deepest = bestGap;
        projections[slot] = bestProjection;
        const float3 point = center + q_rotate(rotation, vertices[hull.x + best].xyz);
        out.contacts[out.count++] = npPlaneWitness(point, bestGap, normal, planeA, best);
    }
}

// One-sided, unbounded plane.
inline void npPlanePairContacts(thread const NPPair& p, float reach, device const uint2* hullRanges,
                                device const float4* vertices, thread NPPairContacts& out) {
    const bool planeA = p.stA == SHAPE_PLANE;
    const uint kind = planeA ? p.stB : p.stA, id = planeA ? p.ib : p.ia;
    out.count = 0;
    if (kind == SHAPE_PLANE) return;
    const float3 origin = planeA ? p.centerA : p.centerB, center = planeA ? p.centerB : p.centerA;
    const float4 rotation = planeA ? p.qB : p.qA;
    const float3 n = q_rotate(planeA ? p.qA : p.qB, float3(0, 0, 1));
    const float4 shape = planeA ? p.shapeB : p.shapeA;
    // Precomputed pairs bypass broad-phase distance culling. The enclosing
    // sphere rejects out-of-reach geometry before any hull vertices are read.
    const float centerGap = dot(center - origin, n);
    if (centerGap > shape.w + reach + 4 * FLT_EPSILON * max(abs(centerGap), shape.w)) return;
    const float3 localN = q_rotate(q_conj(rotation), n), size = shape.xyz;
    out.normalBA = planeA ? -n : n;
    if (kind == SHAPE_HULL) {
        npHullPlanePatch(hullRanges[id], vertices, localN, n, center, rotation, centerGap, reach, planeA, out);
        return;
    }
    const float radial = length(localN.xy);
    const bool cap = npHasBearingCap(kind, size, -localN);
    const bool side = !cap && kind == SHAPE_CYLINDER && size.z == 0.f;
    const float2 downhill = radial > 1e-6f ? -localN.xy / radial : float2(1, 0);
    const uint count = cap ? 4u : side ? 2u : kind == SHAPE_BOX ? 8u : kind == SHAPE_CAPSULE ? 2u
                       : kind == SHAPE_TORUS && radial <= 1e-6f ? 4u : 1u;
    for (uint k = 0; k < count; ++k) {
        float3 local;
        if (kind == SHAPE_BOX) local = size * 0.5f * float3(k & 1u ? 1 : -1, k & 2u ? 1 : -1, k & 4u ? 1 : -1);
        else if (kind == SHAPE_SPHERE) local = -localN * (size.x * 0.5f);
        else if (kind == SHAPE_CAPSULE) local = float3(0, 0, (float(k) - 0.5f) * size.x) - localN * size.y;
        else if (kind >= SHAPE_CYLINDER) {
            local = npcCurvedSupport(kind, size, -localN);
            if (cap)
                local.xy = size.x * npQuarterTurn(downhill, k);
            else if (side) local.z = k == 0 ? -size.y : size.y;
        }
        else if (kind == SHAPE_TORUS) {
            const float2 ray = radial > 1e-6f ? -localN.xy / radial
                : (k == 0 ? float2(1, 0) : k == 1 ? float2(0, 1) : k == 2 ? float2(-1, 0) : float2(0, -1));
            local = float3(ray * size.x, 0) - localN * size.y;
        } else continue;
        const float3 point = center + q_rotate(rotation, local);
        const float gap = dot(point - origin, n);
        if (gap > reach) continue;
        out.contacts[out.count++] = npPlaneWitness(point, gap, n, planeA, k);
    }
}

// A capsule flank or straight cylinder side supplies a material segment.
inline bool npSideSegment(thread const NPCShape& shape, float3 direction, thread float3& a, thread float3& b) {
    const float3 axis = q_rotate(shape.rotation, float3(0, 0, 1));
    const float axial = dot(direction, axis);
    if (fabs(axial) >= 0.0348995f) return false; // only a co-facing side can support a line
    float halfHeight, radius;
    if (shape.kind == SHAPE_CAPSULE) {
        halfHeight = 0.5f * shape.dimensions.x;
        radius = shape.dimensions.y;
    } else if (shape.kind == SHAPE_CYLINDER && shape.dimensions.z == 0.f) {
        halfHeight = shape.dimensions.y;
        radius = shape.dimensions.x;
        direction = normalize(direction - axial * axis);
    } else return false;
    const float3 center = shape.center + radius * direction;
    a = center - halfHeight * axis;
    b = center + halfHeight * axis;
    return halfHeight > 0.f;
}

inline int npConvexSideOrCapAgainstFace(thread const NPCShape& incident, thread const NPCShape& reference,
                                       float3 towardIncident, float detect, bool incidentIsA,
                                       device const uint* assets, device const ConvexHullGPU* hulls,
                                       device const ConvexFaceGPU* faces, device const uint* corners,
                                       device const float4* vertices, thread NPCManifoldContact* out,
                                       thread float3& faceNormal) {
    float alignment;
    const NPCPolyFace face = npcBestPolyFace(reference, towardIncident, assets, hulls, faces, alignment);
    if (!face.valid || alignment < 0.99939f) return 0;
    const float3 n = face.normal;
    faceNormal = n;
    float3 a, b;
    const bool segment = npSideSegment(incident, -n, a, b);
    const float3 localN = q_rotate(q_conj(incident.rotation), -n);
    if (!segment && !npHasBearingCap(incident.kind, incident.dimensions.xyz, localN)) return 0;
    float3 points[4];
    uint count = 4u;
    if (segment) {
        float lo = 0.f, hi = 1.f;
        for (uint i = 0; i < face.count; ++i) {
            uint feature;
            const float3 x = npcPolyFaceVertex(reference, face, i, assets, hulls, corners, vertices, feature);
            const float3 y = npcPolyFaceVertex(reference, face, (i + 1u) % face.count, assets, hulls, corners, vertices, feature);
            const float3 side = cross(y - x, n);
            const float gapA = dot(side, a - x), gapB = dot(side, b - x);
            if (gapA > 0.f && gapB > 0.f) return 0;
            if (gapA > 0.f) lo = max(lo, gapA / (gapA - gapB));
            if (gapB > 0.f) hi = min(hi, gapA / (gapA - gapB));
        }
        if (hi <= lo) return 0;
        points[0] = mix(a, b, lo);
        points[1] = mix(a, b, hi);
        count = 2u;
    } else {
        const float r = length(localN.xy);
        const float2 radial = r > 1e-6f ? localN.xy / r : float2(1, 0);
        const float4 size = incident.dimensions;
        for (uint i = 0; i < count; ++i)
            points[i] = incident.center + q_rotate(incident.rotation,
                float3(size.x * npQuarterTurn(radial, i), copysign(size.y, localN.z)));
    }

    int kept = 0;
    for (uint i = 0; i < count; ++i) {
        const float3 point = points[i];
        const float gap = dot(n, point) - face.distance;
        if (gap > detect) continue;
        const float3 onFace = point - gap * n;
        bool inside = true;
        for (uint edge = 0; !segment && edge < face.count; ++edge) {
            uint feature;
            const float3 x = npcPolyFaceVertex(reference, face, edge, assets, hulls, corners, vertices, feature);
            const float3 y = npcPolyFaceVertex(reference, face, (edge + 1u) % face.count, assets, hulls, corners, vertices, feature);
            inside &= dot(cross(y - x, n), onFace - x) <= 0.f;
        }
        if (!inside) continue;
        const uint curved = NPC_FEATURE_SMOOTH | (i + 1u);
        const uint planar = npcFaceFeature(reference, face.localIndex);
        out[kept++] = incidentIsA ? NPCManifoldContact{point, onFace, uint2(curved, planar)}
                                  : NPCManifoldContact{onFace, point, uint2(planar, curved)};
    }
    return kept > 1 ? kept : 0;
}

// The cap candidates are material points on the disk. Reproject each
// candidate only if it falls within the facing disk on the other shape.
inline int npCylinderPairPatch(thread const NPCShape& a, thread const NPCShape& b,
                               float3 normalAB, float detect, thread NPCManifoldContact* out) {
    if (a.kind != SHAPE_CYLINDER || b.kind != SHAPE_CYLINDER) return 0;
    const float3 da = q_rotate(q_conj(a.rotation), normalAB);
    const float3 db = q_rotate(q_conj(b.rotation), -normalAB);
    int count = 0;
    if (npHasBearingCap(a.kind, a.dimensions.xyz, da) && npHasBearingCap(b.kind, b.dimensions.xyz, db)) {
        for (uint side = 0u; side < 2u; ++side) {
            const NPCShape incident = side == 0u ? a : b, reference = side == 0u ? b : a;
            const float3 d = side == 0u ? da : db;
            const float z = copysign(incident.dimensions.y, d.z);
            const float referenceZ = copysign(reference.dimensions.y, side == 0u ? db.z : da.z);
            const float3 n = q_rotate(reference.rotation, float3(0, 0, sign(referenceZ)));
            const float3 center = reference.center + q_rotate(reference.rotation, float3(0, 0, referenceZ));
            const float r = length(d.xy);
            const float2 radial = r > 1e-6f ? d.xy / r : float2(1, 0);
            for (uint i = 0u; i < 4u && count < MAX_CONTACTS; ++i) {
                const float3 point = incident.center + q_rotate(incident.rotation,
                    float3(incident.dimensions.x * npQuarterTurn(radial, i), z));
                const float gap = dot(point - center, n);
                if (gap > detect) continue;
                const float3 projected = point - gap * n;
                const float radiusSquared = reference.dimensions.x * reference.dimensions.x;
                if (distance_squared(projected, center) > radiusSquared * (1.f + 8.f * FLT_EPSILON)) continue;
                const uint2 key(NPC_FEATURE_SMOOTH | (side * 4u + i + 1u), NPC_FEATURE_SMOOTH);
                const float merge = 1e-5f * min(a.dimensions.x, b.dimensions.x);
                npcAddManifoldContact(out, count, side == 0u ? point : projected, side == 0u ? projected : point,
                                      side == 0u ? key : key.yx, merge * merge);
            }
        }
    } else {
        float3 a0, a1, b0, b1;
        if (!npSideSegment(a, normalAB, a0, a1) || !npSideSegment(b, -normalAB, b0, b1)) return 0;
        const float3 axisA = normalize(a1 - a0), axisB = normalize(b1 - b0);
        if (fabs(dot(axisA, axisB)) < 0.99939f) return 0;
        const float bLow = dot(b0 - a0, axisA), bHigh = dot(b1 - a0, axisA);
        const float lo = max(0.f, min(bLow, bHigh)), hi = min(length(a1 - a0), max(bLow, bHigh));
        if (hi - lo <= 1e-5f) return 0;
        for (uint i = 0u; i < 2u; ++i) {
            const float t = i == 0u ? lo : hi;
            const float3 pointA = a0 + t * axisA, pointB = mix(b0, b1, (t - bLow) / (bHigh - bLow));
            if (dot(pointB - pointA, normalAB) > detect) continue;
            out[count++] = {pointA, pointB, uint2(NPC_FEATURE_SMOOTH | (i + 1u), NPC_FEATURE_SMOOTH)};
        }
    }
    return count > 1 ? count : 0;
}

// ----------------------------------------------------------------------------
// Hull pairs
// ----------------------------------------------------------------------------
// A clipped face polygon (box or hull) can hold up to eight witnesses. Four span
// its support patch: the deepest, the farthest from it, the largest triangle with those two,
// and the largest area on the far side of their edge. Feature ids are unchanged.
inline int npReduceFaceManifold(thread NPContact* contacts, thread float3* midpoints, int count, float3 n) {
    int keep[4] = {0, -1, -1, -1};
    float deepest = FLT_MAX;
    for (int i = 0; i < count; i++) {
        float gap = dot(n, contacts[i].xB - contacts[i].xA);
        if (gap < deepest) { deepest = gap; keep[0] = i; }
    }
    float3 p0 = midpoints[keep[0]];
    float far = -1.0f;
    for (int i = 0; i < count; i++) {
        float3 d = midpoints[i] - p0;
        float planar = dot(d, d) - dot(d, n) * dot(d, n);
        if (planar > far) { far = planar; keep[1] = i; }
    }
    float3 edge = midpoints[keep[1]] - p0;
    float bestArea = 0.0f;
    for (int i = 0; i < count; i++) {
        float area = dot(cross(edge, midpoints[i] - p0), n);
        if (fabs(area) > fabs(bestArea)) { bestArea = area; keep[2] = i; }
    }
    if (keep[2] >= 0) {
        float opposite = 0.0f;
        for (int i = 0; i < count; i++) {
            float area = dot(cross(edge, midpoints[i] - p0), n);
            if (area * bestArea < 0.0f && fabs(area) > fabs(opposite)) { opposite = area; keep[3] = i; }
        }
    }
    NPContact chosen[4];
    float3 points[4];
    int kept = 0;
    for (int k = 0; k < 4; k++) {
        if (keep[k] < 0) continue;
        bool repeated = false;
        for (int j = 0; j < kept; j++) repeated |= chosen[j].feature == contacts[keep[k]].feature;
        if (repeated) continue;
        chosen[kept] = contacts[keep[k]];
        points[kept++] = midpoints[keep[k]];
    }
    for (int k = 0; k < kept; k++) {
        contacts[k] = chosen[k];
        midpoints[k] = points[k];
    }
    return kept;
}

// A hull or box resting on a straight cylinder's cap: the cap plane is the
// reference face. Polyhedron vertices within the band that project inside the
// disk bear the load, reduced to four spanning witnesses. The cap also applies
// when the polyhedron's centre lies over the disk, where a deep minimum-
// penetration normal would turn toward the side and push the body off.
inline int npPolyhedronOnCap(thread const NPCShape& cylinder, thread const NPCShape& poly, float3 towardPoly,
                             float detect, bool polyIsA, device const uint2* ranges, device const float4* vertices,
                             thread NPCManifoldContact* out, thread float3& capNormal) {
    if (cylinder.kind != SHAPE_CYLINDER || cylinder.dimensions.z != 0.f) return 0;
    const float4 inverse = q_conj(cylinder.rotation);
    const float3 local = q_rotate(inverse, towardPoly);
    const float3 offset = q_rotate(inverse, poly.center - cylinder.center);
    const float radius = cylinder.dimensions.x, halfHeight = cylinder.dimensions.y;
    const bool overDisk = length_squared(offset.xy) <= radius * radius && fabs(offset.z) > 0.f;
    if (!npHasBearingCap(cylinder.kind, cylinder.dimensions.xyz, local) && !overDisk) return 0;
    const float side = npHasBearingCap(cylinder.kind, cylinder.dimensions.xyz, local) ? sign(local.z) : sign(offset.z);
    const float3 n = q_rotate(cylinder.rotation, float3(0, 0, side));
    const float3 center = cylinder.center + side * halfHeight * n;
    const uint2 hull = poly.kind == SHAPE_HULL ? ranges[poly.collider] : uint2(0, 8);
    NPContact found[MAX_CONTACTS];
    float3 midpoints[MAX_CONTACTS];
    int count = 0;
    float depth[MAX_CONTACTS];
    for (uint k = 0; k < hull.y; ++k) {
        const float3 v = poly.kind == SHAPE_HULL ? vertices[hull.x + k].xyz
            : 0.5f * poly.dimensions.xyz * float3(k & 1u ? 1 : -1, k & 2u ? 1 : -1, k & 4u ? 1 : -1);
        const float3 point = poly.center + q_rotate(poly.rotation, v);
        const float gap = dot(point - center, n);
        if (gap > detect) continue;
        const float3 onCap = point - gap * n;
        if (distance_squared(onCap, center) > radius * radius * (1.f + 8.f * FLT_EPSILON)) continue;
        int slot = count;
        if (count == MAX_CONTACTS) {
            slot = 0;
            for (int i = 1; i < MAX_CONTACTS; ++i) if (depth[i] > depth[slot]) slot = i;
            if (gap >= depth[slot]) continue;
        } else count++;
        found[slot] = polyIsA ? NPContact{point, onCap, k + 1u} : NPContact{onCap, point, k + 1u};
        midpoints[slot] = 0.5f * (point + onCap);
        depth[slot] = gap;
    }
    if (count == 0) return 0;
    const float3 normalAB = polyIsA ? -n : n;
    if (count > 4) count = npReduceFaceManifold(found, midpoints, count, normalAB);
    for (int i = 0; i < count; ++i) {
        const uint corner = found[i].feature, disk = NPC_FEATURE_SMOOTH;
        out[i] = {found[i].xA, found[i].xB, polyIsA ? uint2(corner, disk) : uint2(disk, corner)};
    }
    capNormal = polyIsA ? n : -n; // B -> A
    return count;
}

// Main's face query: the largest, over the faces of `faces`, of the least distance of the other
// shape's vertices outside it. A lower bound on the separation of two polyhedra (box or hull),
// lane-strided over the faces when a SIMD group shares the pair.
inline float npPolyFaceSeparation(thread const NPCShape& faces, thread const NPCShape& other,
                                  device const uint* assets, device const ConvexHullGPU* hulls,
                                  device const ConvexFaceGPU* convexFaces, device const float4* vertices,
                                  thread float3& normal) {
    normal = float3(0);
    uint otherCount = 8u, otherStart = 0u;
    if (other.kind == SHAPE_HULL) {
        const uint asset = assets[other.collider];
        if (asset == 0xFFFFFFFFu) return -FLT_MAX;
        otherStart = hulls[asset].verticesFaces.x;
        otherCount = hulls[asset].verticesFaces.y;
    }
    const float4 inverse = q_conj(other.rotation);
    const uint faceCount = npcPolyFaceCount(faces, assets, hulls);
    float best = -FLT_MAX;
    uint bestFace = UINT_MAX;
    for (uint f = npcLane(); f < faceCount; f += npcLanes()) {
        const NPCPolyFace face = npcPolyFace(faces, f, assets, hulls, convexFaces);
        if (!face.valid) continue;
        const float3 local = q_rotate(inverse, face.normal);
        float least = FLT_MAX;
        for (uint v = 0u; v < otherCount; v++) {
            const float3 corner = other.kind == SHAPE_HULL ? vertices[otherStart + v].xyz
                : 0.5f * other.dimensions.xyz * float3((v & 1u) ? 1.f : -1.f, (v & 2u) ? 1.f : -1.f, (v & 4u) ? 1.f : -1.f);
            least = min(least, dot(local, corner));
        }
        const float separation = least + dot(face.normal, other.center) - face.distance;
        if (separation > best) {
            best = separation;
            bestFace = f;
        }
    }
    // The largest separation, then the lowest face, across the SIMD group.
    const float top = npcMax(best);
    const uint winner = npcMinU(bestFace != UINT_MAX && best == top ? bestFace : UINT_MAX);
    if (winner != UINT_MAX) normal = npcPolyFace(faces, winner, assets, hulls, convexFaces).normal;
    return top;
}

inline bool npHullPairContacts(thread const NPPair& p,
                               thread const CollisionParams& P,
                               device atomic_uint* counters,
                               device const uint2* colliderHullRange,
                               device const float4* convexHullVertices,
                               device const uint* colliderConvexAssetID,
                               device const ConvexHullGPU* convexHulls,
                               device const ConvexFaceGPU* convexFaces,
                               device const uint* convexFaceVertexIndices,
                               device const ConvexEdgeGPU* convexEdges,
                               device atomic_uint* convexQueryPoison,
                               thread NPPairContacts& out) {
    out.count = 0;
    NPCShape convexA;
    convexA.collider = p.ia;
    convexA.kind = p.stA;
    convexA.center = p.centerA;
    convexA.rotation = p.qA;
    convexA.dimensions = p.shapeA;
    NPCShape convexB;
    convexB.collider = p.ib;
    convexB.kind = p.stB;
    convexB.center = p.centerB;
    convexB.rotation = p.qB;
    convexB.dimensions = p.shapeB;

    // A separating axis of enclosing OBBs is also a separating axis of the
    // enclosed convex hulls. Use the maximum directional speculative reach
    // so this rejects only pairs the exact query must reject too.
    if ((p.stA == SHAPE_BOX || p.stA == SHAPE_HULL) && (p.stB == SHAPE_BOX || p.stB == SHAPE_HULL)) {
        float3 axesA[3] = {q_rotate(p.qA, float3(1, 0, 0)), q_rotate(p.qA, float3(0, 1, 0)),
                           q_rotate(p.qA, float3(0, 0, 1))};
        float3 axesB[3] = {q_rotate(p.qB, float3(1, 0, 0)), q_rotate(p.qB, float3(0, 1, 0)),
                           q_rotate(p.qB, float3(0, 0, 1))};
        float3 halfA = p.shapeA.xyz * 0.5f, halfB = p.shapeB.xyz * 0.5f;
        float3 boundsCenterA = p.centerA, boundsCenterB = p.centerB;
        // Hull support origins are interior vertex means, not necessarily
        // AABB midpoints. Use the actual recentred hull bounds.
        if (p.stA == SHAPE_HULL) {
            ConvexHullGPU hull = convexHulls[colliderConvexAssetID[p.ia]];
            float3 lo = hull.boundsMinRadius.xyz, hi = hull.boundsMaxVolume.xyz;
            halfA = (hi - lo) * 0.5f;
            boundsCenterA += q_rotate(p.qA, (lo + hi) * 0.5f);
        }
        if (p.stB == SHAPE_HULL) {
            ConvexHullGPU hull = convexHulls[colliderConvexAssetID[p.ib]];
            float3 lo = hull.boundsMinRadius.xyz, hi = hull.boundsMaxVolume.xyz;
            halfB = (hi - lo) * 0.5f;
            boundsCenterB += q_rotate(p.qB, (lo + hi) * 0.5f);
        }
        float padding = P.collisionMargin
                        + min(length(p.vA - p.vB) * P.dt, npSpeculativeCap(p.shapeA.w, p.shapeB.w, P.collisionMargin));
        float3 delta = boundsCenterB - boundsCenterA;
        for (uint axis = 0; axis < 6; axis++) {
            float3 n = axis < 3 ? axesA[axis] : axesB[axis - 3];
            float ra =
                halfA.x * fabs(dot(n, axesA[0])) + halfA.y * fabs(dot(n, axesA[1])) + halfA.z * fabs(dot(n, axesA[2]));
            float rb =
                halfB.x * fabs(dot(n, axesB[0])) + halfB.y * fabs(dot(n, axesB[1])) + halfB.z * fabs(dot(n, axesB[2]));
            // Rounding allowance of the bound, relative to the coordinates.
            float error = 2.0e-6f * (1.0f + length(p.centerA) + length(p.centerB) + ra + rb);
            if (fabs(dot(delta, n)) > ra + rb + padding + error) {
                if (counters) atomic_fetch_add_explicit(&counters[CTR_CONVEX_BOUNDS_SEPARATED], 1u, memory_order_relaxed);
                return true;
            }
        }
    }

    // Polyhedra: main's face separating axes, both ways, before any support-map query.
    float faceSepA = -FLT_MAX, faceSepB = -FLT_MAX;
    float3 faceNormalA = float3(0), faceNormalB = float3(0);
    if ((p.stA == SHAPE_BOX || p.stA == SHAPE_HULL) && (p.stB == SHAPE_BOX || p.stB == SHAPE_HULL)
        && (p.stA == SHAPE_HULL || p.stB == SHAPE_HULL)) {
        const float padding = P.collisionMargin
            + min(length(p.vA - p.vB) * P.dt, npSpeculativeCap(p.shapeA.w, p.shapeB.w, P.collisionMargin));
        const float error = 2.0e-6f * (1.0f + length(p.centerA) + length(p.centerB) + p.shapeA.w + p.shapeB.w);
        faceSepA = npPolyFaceSeparation(convexA, convexB, colliderConvexAssetID, convexHulls, convexFaces,
                                        convexHullVertices, faceNormalA);
        faceSepB = npPolyFaceSeparation(convexB, convexA, colliderConvexAssetID, convexHulls, convexFaces,
                                        convexHullVertices, faceNormalB);
        const float separation = max(faceSepA, faceSepB);
        if (separation > padding + error) {
            if (counters) atomic_fetch_add_explicit(&counters[CTR_CONVEX_BOUNDS_SEPARATED], 1u, memory_order_relaxed);
            return true;
        }
    }

    // A sphere or capsule against a hull: each face plane bounds the separation from below. This
    // rejects the many nearby, separated pairs before the support-map query, lane-strided when a
    // SIMD group shares the pair.
    if ((p.stA == SHAPE_HULL && (p.stB == SHAPE_SPHERE || p.stB == SHAPE_CAPSULE))
        || (p.stB == SHAPE_HULL && (p.stA == SHAPE_SPHERE || p.stA == SHAPE_CAPSULE))) {
        const bool hullIsA = p.stA == SHAPE_HULL;
        const NPCShape hullShape = hullIsA ? convexA : convexB, round = hullIsA ? convexB : convexA;
        const uint asset = colliderConvexAssetID[hullShape.collider];
        if (asset != 0xFFFFFFFFu) {
            const ConvexHullGPU hull = convexHulls[asset];
            const float4 inverse = q_conj(hullShape.rotation);
            const float halfLength = round.kind == SHAPE_CAPSULE ? 0.5f * round.dimensions.x : 0.0f;
            const float radius = round.kind == SHAPE_CAPSULE ? round.dimensions.y : 0.5f * round.dimensions.x;
            const float3 middle = q_rotate(inverse, round.center - hullShape.center);
            const float3 axis = q_rotate(inverse, q_rotate(round.rotation, float3(0, 0, halfLength)));
            float separation = -FLT_MAX;
            for (uint f = npcLane(); f < hull.verticesFaces.w; f += npcLanes()) {
                const float4 plane = convexFaces[hull.verticesFaces.z + f].plane;
                separation = max(separation, dot(plane.xyz, middle) - fabs(dot(plane.xyz, axis)) - plane.w);
            }
            separation = npcMax(separation) - radius;
            const float padding = P.collisionMargin
                + min(length(p.vA - p.vB) * P.dt, npSpeculativeCap(p.shapeA.w, p.shapeB.w, P.collisionMargin));
            const float error = 2.0e-6f * (1.0f + length(p.centerA) + length(p.centerB) + p.shapeA.w + p.shapeB.w);
            if (separation > padding + error) {
                if (counters) atomic_fetch_add_explicit(&counters[CTR_CONVEX_BOUNDS_SEPARATED], 1u, memory_order_relaxed);
                return true;
            }
        }
    }

    NPCResult result;
    const bool analytic = npcRoundCylinderWitness(convexA, convexB, colliderHullRange, convexHullVertices, result);
    if (!analytic) result = npcMPR(convexA, convexB, colliderHullRange, convexHullVertices);
    if (!analytic && result.valid && result.overlap && !npcCorrectedMPRIsConsistent(result)) {
        // The bounded portal walk may return its last simplex at the
        // iteration limit. Only admit that standard witness when the
        // corrected undilated points, normal, and signed distance agree;
        // otherwise continue through the certified GJK/retry boundary.
        result.valid = false;
    }
    // Recovery statistics for this pair, flushed once below.
    uint cqMPR = (!analytic && result.valid && result.overlap) ? 1u : 0u;
    uint cqGJK = 0u, cqSwapped = 0u, cqEnlarged = 0u, cqFace = 0u, cqSAT = 0u;
    uint cqSATQueries = 0u, cqSATEdgeAxes = 0u, cqSATEdgePruned = 0u;
    float enlargedSupportGap = -FLT_MAX;
    if (!analytic && (!result.valid || !result.overlap)) {
        float maxDetect = P.collisionMargin + npSpeculativeCap(p.shapeA.w, p.shapeB.w, P.collisionMargin);
        result = npcGJK(convexA, convexB, maxDetect, colliderHullRange, convexHullVertices);
        cqGJK = (result.valid && !result.overlap) ? 1u : 0u;
        // GJK is only the separated-distance fallback. It does not
        // manufacture a penetration witness; if it finds an overlap after
        // MPR was inconclusive, dropping the pair would let bodies pass
        // through one another, so the recovery chain below must certify one
        // or the detection is reported as failed.
        if (!result.valid || result.overlap) {
            NPCResult failedGJK = result;
            // MPR is geometrically symmetric but its finite portal walk is
            // operand ordered. Retry with the operands reversed before
            // changing its inflation, then map the witness back to A/B.
            NPCResult swapped = npcMPR(convexB, convexA, colliderHullRange, convexHullVertices);
            bool recovered = false;
            if (swapped.valid && swapped.overlap) {
                NPCResult mapped = swapped;
                mapped.pointA = swapped.pointB;
                mapped.pointB = swapped.pointA;
                mapped.normalAB = -swapped.normalAB;
                mapped.featureA = swapped.featureB;
                mapped.featureB = swapped.featureA;
                if (npcCorrectedMPRIsConsistent(mapped)) {
                    result = mapped;
                    recovered = true;
                    cqSwapped = 1u;
                }
            }
            if (!recovered)
                recovered = npcRoundCylinderWitness(convexA, convexB, colliderHullRange, convexHullVertices, result);
            if (!recovered) {
                // The failed simplex distance is a conservative upper bound
                // on true separation. Twice that bound moves the origin well
                // inside the dilated CSO instead of starting another portal
                // walk at the same numerical boundary. The speculative band
                // caps this one-shot retry; witnesses are corrected to the
                // undilated surfaces and certified before the distance gate.
                float adaptiveEnlarge =
                    min(2.0f * maxDetect + 1.0e-4f, max(1.0e-3f, 2.0f * failedGJK.signedDistance + 1.0e-4f));
                NPCResult retry =
                    npcMPRWithEnlarge(convexA, convexB, colliderHullRange, convexHullVertices, adaptiveEnlarge);
                if (finite_bits(failedGJK.signedDistance) && failedGJK.signedDistance >= 0.0f
                    && adaptiveEnlarge > failedGJK.signedDistance + 5.0e-5f && npcCorrectedMPRIsConsistent(retry)) {
                    enlargedSupportGap = npcEnlargedSupportGap(
                        convexA, convexB, colliderHullRange, convexHullVertices, retry);
                    const bool boxIsA = p.stA == SHAPE_BOX;
                    const bool boxHull = (boxIsA && p.stB == SHAPE_HULL)
                                         || (p.stA == SHAPE_HULL && p.stB == SHAPE_BOX);
                    bool certified = true;
                    if (boxHull) {
                        const NPCShape box = boxIsA ? convexA : convexB;
                        const float3 halfSize = 0.5f * box.dimensions.xyz;
                        const float error = 8 * FLT_EPSILON *
                            (1.0f + length(box.center) + length(halfSize) + max(p.shapeA.w, p.shapeB.w));
                        // An attainable support gap bounds separation from below,
                        // including signed penetration through a nearer box face.
                        certified = enlargedSupportGap <= retry.signedDistance + error;
                        if (certified && retry.signedDistance > 0) {
                            // Outside the box, its closest point is the Euclidean
                            // projection of the opposite witness onto the solid.
                            const float4 inv = q_conj(box.rotation);
                            const float3 onBox = q_rotate(inv, (boxIsA ? retry.pointA : retry.pointB) - box.center);
                            const float3 onHull = q_rotate(inv, (boxIsA ? retry.pointB : retry.pointA) - box.center);
                            certified = distance(onBox, clamp(onHull, -halfSize, halfSize)) <= error;
                        }
                    }
                    if (certified) {
                        result = retry;
                        recovered = true;
                        cqEnlarged = 1u;
                    }
                }
            }
            if (!recovered) {
                NPCResult face = npcEitherFlatFaceWitness(convexA, convexB, colliderHullRange, convexHullVertices);
                if (face.valid) {
                    result = face;
                    recovered = true;
                    cqFace = 1u;
                }
            }
            if (!recovered) {
                cqSATQueries = 1u;
                NPCResult sat = npcPolySATWitness(convexA, convexB, maxDetect, colliderHullRange, convexHullVertices,
                                                  colliderConvexAssetID, convexHulls, convexFaces,
                                                  convexFaceVertexIndices, convexEdges, cqSATEdgeAxes, cqSATEdgePruned);
                if (sat.valid) {
                    result = sat;
                    recovered = true;
                    cqSAT = 1u;
                }
            }
            if (!cqEnlarged) enlargedSupportGap = -FLT_MAX;
            if (!recovered) {
                // Spheres and capsules never reach the polyhedral SAT; certify
                // their contact against the hull's faces and edges instead.
                NPCResult smooth =
                    npcSmoothPolyWitness(convexA, convexB, colliderHullRange, convexHullVertices, colliderConvexAssetID,
                                         convexHulls, convexFaces, convexFaceVertexIndices);
                if (smooth.valid) {
                    result = smooth;
                    recovered = true;
                }
            }
            if (!recovered) {
                npcFlushConvexQueryStats(counters, cqMPR, cqGJK, cqSwapped, cqEnlarged, cqFace, cqSAT, cqSATQueries,
                                         cqSATEdgeAxes, cqSATEdgePruned);
                if (convexQueryPoison) {
                    npcCaptureFailure(convexQueryPoison, convexA, convexB);
                    npcCaptureFailureStage(convexQueryPoison, 1u, failedGJK.signedDistance,
                                           float((failedGJK.valid ? 1u : 0u) | (failedGJK.overlap ? 2u : 0u)), 0.0f);
                    latchConvexQueryFailure(counters, convexQueryPoison);
                }
                return false;
            }
        }
    }

    npcFlushConvexQueryStats(counters, cqMPR, cqGJK, cqSwapped, cqEnlarged, cqFace, cqSAT, cqSATQueries, cqSATEdgeAxes,
                             cqSATEdgePruned);

    float3 normalAtoB = npcSafeNormalize(result.normalAB, npcSafeNormalize(p.centerB - p.centerA, float3(0, 0, 1)));
    float3 normal = -normalAtoB; // B -> A
    normal = npcSafeNormalize(normal, npcSafeNormalize(p.centerA - p.centerB, float3(0, 0, 1)));
    float detect = npDetectMargin(normal, p.vA - p.vB, P, p.shapeA.w, p.shapeB.w);
    float rejectionDistance = max(result.signedDistance, enlargedSupportGap);
    if (rejectionDistance > detect)
        return true;

    NPCManifoldContact convexContacts[MAX_CONTACTS];
    int contactCount = 0;
    uint convexEdgePairTests = 0u;
    bool polyA = p.stA == SHAPE_BOX || p.stA == SHAPE_HULL;
    bool polyB = p.stB == SHAPE_BOX || p.stB == SHAPE_HULL;
    if (polyA && polyB) {
        contactCount = npcBuildPolyhedralManifold(
            convexA, convexB, normalAtoB, detect, colliderHullRange, convexHullVertices, colliderConvexAssetID,
            convexHulls, convexFaces, convexFaceVertexIndices, convexEdges, convexContacts, convexEdgePairTests);
    } else if (polyA != polyB) {
        const bool incidentIsA = polyB;
        const NPCShape incident = incidentIsA ? convexA : convexB, reference = incidentIsA ? convexB : convexA;
        float3 faceNormal = float3(0);
        contactCount = npConvexSideOrCapAgainstFace(incident, reference, incidentIsA ? normal : -normal,
            detect, incidentIsA, colliderConvexAssetID, convexHulls, convexFaces, convexFaceVertexIndices,
            convexHullVertices, convexContacts, faceNormal);
        // The contacts lie on the reference face; so does their normal, as main's segment-on-face
        // contacts do. A support-map normal off the face by a degree pushes along it.
        if (contactCount > 0) normal = incidentIsA ? faceNormal : -faceNormal;
        if (contactCount == 0) {
            float3 capNormal;
            contactCount = npPolyhedronOnCap(incident, reference, incidentIsA ? -normal : normal, detect,
                !incidentIsA, colliderHullRange, convexHullVertices, convexContacts, capNormal);
            if (contactCount > 0) normal = capNormal;
        }
    } else {
        contactCount = npCylinderPairPatch(convexA, convexB, normalAtoB, detect, convexContacts);
    }
    if (counters && convexEdgePairTests > 0u) {
        atomic_fetch_add_explicit(&counters[CTR_CONVEX_EDGE_PAIRS], convexEdgePairTests, memory_order_relaxed);
    }
    if (contactCount == 0) {
        // The support gap bounds the separation from below; a witness closer than that is not one.
        // The two are the same distance found two ways, and agree to rounding when the witness is
        // sound (seen one unit in the last place apart, 3.5e-10 m at 0.2 mm): only a gap above the
        // witness by more than a micrometre says otherwise.
        if (enlargedSupportGap > result.signedDistance + 1.0e-6f) {
            // The gap is a rejection bound, not a contact witness. When
            // clipping yields no contacts, require a geometric witness
            // instead of emitting points on an invented tangent plane.
            uint satEdgeAxes = 0u, satEdgePruned = 0u;
            NPCResult sat = npcPolySATWitness(convexA, convexB, detect, colliderHullRange, convexHullVertices,
                                              colliderConvexAssetID, convexHulls, convexFaces, convexFaceVertexIndices,
                                              convexEdges, satEdgeAxes, satEdgePruned);
            // The polyhedral SAT cannot certify a sphere or capsule pair.
            if (!polyA || !polyB)
                sat = npcSmoothPolyWitness(convexA, convexB, colliderHullRange, convexHullVertices,
                                           colliderConvexAssetID, convexHulls, convexFaces, convexFaceVertexIndices);
            if (!sat.valid && (p.stA == SHAPE_CYLINDER || p.stB == SHAPE_CYLINDER)) {
                sat = npcEitherFlatFaceWitness(convexA, convexB, colliderHullRange, convexHullVertices);
                if (!sat.valid)
                    sat = npcCylinderPenetrationWitness(convexA, convexB, colliderHullRange, convexHullVertices);
            }
            if (counters) {
                atomic_fetch_add_explicit(&counters[CTR_CONVEX_SAT_QUERIES], 1u, memory_order_relaxed);
                if (satEdgeAxes > 0u)
                    atomic_fetch_add_explicit(&counters[CTR_CONVEX_SAT_EDGE_AXES], satEdgeAxes, memory_order_relaxed);
                if (satEdgePruned > 0u)
                    atomic_fetch_add_explicit(&counters[CTR_CONVEX_SAT_EDGE_PRUNED], satEdgePruned, memory_order_relaxed);
            }
            if (!sat.valid) {
                if (convexQueryPoison) {
                    npcCaptureFailure(convexQueryPoison, convexA, convexB);
                    npcCaptureFailureStage(convexQueryPoison, 2u, result.signedDistance, enlargedSupportGap,
                                           sat.signedDistance);
                    latchConvexQueryFailure(counters, convexQueryPoison);
                }
                return false;
            }
            float3 satNormal = -npcSafeNormalize(sat.normalAB, normalAtoB);
            float satDetect = npDetectMargin(satNormal, p.vA - p.vB, P, p.shapeA.w, p.shapeB.w);
            if (sat.signedDistance > satDetect)
                return true;
            result = sat;
            normal = satNormal;
        }
        convexContacts[0].pointA = result.pointA;
        convexContacts[0].pointB = result.pointB;
        convexContacts[0].features = uint2(result.featureA, result.featureB);
        contactCount = 1;
    }

    out.normalBA = normal;
    out.count = contactCount;
    for (int i = 0; i < contactCount; i++) {
        out.contacts[i].xA = convexContacts[i].pointA;
        out.contacts[i].xB = convexContacts[i].pointB;
        // 24 bits of the feature-pair hash (the width avbd-metal exported).
        out.contacts[i].feature = npcFeaturePairHash(convexContacts[i].features) & 0x00FFFFFFu;
    }
    if (out.count > 4) {
        float3 midpoints[MAX_CONTACTS];
        for (int i = 0; i < out.count; i++) midpoints[i] = 0.5f * (out.contacts[i].xA + out.contacts[i].xB);
        out.count = npReduceFaceManifold(out.contacts, midpoints, out.count, -normal);
    }
    return true;
}

// ----------------------------------------------------------------------------
// Capsule with sphere, capsule or box (no torus): closest points
// ----------------------------------------------------------------------------
inline void npCapsulePairContacts(thread const NPPair& p, thread const CollisionParams& P, thread NPPairContacts& out) {
    out.count = 0;
    bool cIsA = p.stA == SHAPE_CAPSULE;
    float4 shapeC = cIsA ? p.shapeA : p.shapeB;
    float4 shapeO = cIsA ? p.shapeB : p.shapeA;
    float4 qC = cIsA ? p.qA : p.qB;
    float4 qO = cIsA ? p.qB : p.qA;
    float3 pC = cIsA ? p.centerA : p.centerB;
    float3 pO = cIsA ? p.centerB : p.centerA;
    float half_ = shapeC.x * 0.5f;
    float rc = shapeC.y;
    float3 axC = q_rotate(qC, float3(0, 0, 1));
    float3 c0 = pC - axC * half_;
    float3 c1 = pC + axC * half_;
    uint otherType = cIsA ? p.stB : p.stA;
    float3 relCO = cIsA ? (p.vB - p.vA) : (p.vA - p.vB);

    NPContact hits2[3];
    int nh = 0;
    float3 nCO = float3(0, 0, 1); // capsule -> other

    if (otherType == SHAPE_SPHERE) {
        float rs = shapeO.x * 0.5f;
        float3 q = npClosestOnSegment(pO, c0, c1);
        float3 d = pO - q;
        float dist = length(d);
        float3 nTmp = dist > 1e-6f ? d / dist : float3(0, 0, 1);
        float detectM = npDetectMargin(nTmp, relCO, P, shapeC.w, shapeO.w);
        if (dist <= rc + rs + detectM) {
            nCO = nTmp;
            hits2[0].xA = q + nCO * rc;  // on capsule
            hits2[0].xB = pO - nCO * rs; // on sphere
            hits2[0].feature = 0;
            nh = 1;
        }
    } else if (otherType == SHAPE_CAPSULE) {
        float halfO = shapeO.x * 0.5f;
        float ro = shapeO.y;
        float3 axO = q_rotate(qO, float3(0, 0, 1));
        float3 o0 = pO - axO * halfO, o1 = pO + axO * halfO;
        // Nearly parallel spines can support a line of contact. Keep its
        // two ends only when both witness gaps admit contact on one normal.
        const float projection = dot(axC, axO);
        const float offset = dot(pO - pC, axC), extent = fabs(projection) * halfO;
        const float lo = max(-half_, offset - extent), hi = min(half_, offset + extent);
        if (projection * projection > 0.96f && hi - lo > 1e-5f) {
            const float3 a0 = pC + lo * axC, a1 = pC + hi * axC;
            const float3 b0 = pO + clamp((lo - offset) / projection, -halfO, halfO) * axO;
            const float3 b1 = pO + clamp((hi - offset) / projection, -halfO, halfO) * axO;
            const float3 d0 = b0 - a0, d1 = b1 - a1;
            const float l0 = length(d0), l1 = length(d1);
            if (min(l0, l1) > 1e-6f && dot(d0, d1) >= 0.995f * l0 * l1) {
                const float3 normal = normalize(d0 / l0 + d1 / l1);
                const float reach = rc + ro + npDetectMargin(normal, relCO, P, shapeC.w, shapeO.w);
                if (max(l0, l1) <= reach) {
                    nCO = normal;
                    hits2[0] = NPContact{a0 + rc * nCO, b0 - ro * nCO, 1u};
                    hits2[1] = NPContact{a1 + rc * nCO, b1 - ro * nCO, 2u};
                    nh = 2;
                }
            }
        }
        if (nh == 0) {
            float3 qa, qb;
            npClosestSegSeg(c0, c1, o0, o1, qa, qb);
            const float3 d = qb - qa;
            const float dist = length(d);
            const float3 normal = dist > 1e-6f ? d / dist : float3(0, 0, 1);
            const float reach = rc + ro + npDetectMargin(normal, relCO, P, shapeC.w, shapeO.w);
            if (dist <= reach) {
                nCO = normal;
                hits2[0] = NPContact{qa + nCO * rc, qb - nCO * ro, 0u};
                nh = 1;
            }
        }
    } else {
        // capsule - box: alternating clamp <-> segment, 3 seeds
        float4 qOc = q_conj(qO);
        float3 halfO = shapeO.xyz * 0.5f;
        float3 normals[3];
        float deepestSeparation = INFINITY;
        for (int seedI = 0; seedI < 3 && nh < 3; seedI++) {
            float t = float(seedI) * 0.5f;
            float3 q = c0 + (c1 - c0) * t;
            float3 bw = q;
            for (int it2 = 0; it2 < 5; it2++) {
                float3 lb = clamp(q_rotate(qOc, q - pO), -halfO, halfO);
                bw = q_rotate(qO, lb) + pO;
                q = npClosestOnSegment(bw, c0, c1);
            }
            float3 d = bw - q;
            float dist = length(d);
            float3 n;
            float separation;
            if (dist < 1e-6f) {
                float3 lb = q_rotate(qOc, q - pO);
                float3 pen = halfO - fabs(lb);
                int axisI = 0;
                if (pen.y < pen[axisI])
                    axisI = 1;
                if (pen.z < pen[axisI])
                    axisI = 2;
                float3 nl = float3(0);
                nl[axisI] = lb[axisI] >= 0.0f ? 1.0f : -1.0f;
                n = -q_rotate(qO, nl); // capsule -> box
                bw = q - n * pen[axisI];
                separation = -pen[axisI] - rc;
            } else {
                n = d / dist;
                float detectM = npDetectMargin(n, relCO, P, shapeC.w, shapeO.w);
                if (dist - rc > detectM)
                    continue;
                separation = dist - rc;
            }
            bool dup = false;
            for (int h = 0; h < nh; h++) {
                // Scale-aware: a flat 5 cm dedup radius is longer than a
                // short capsule, so every seed collapsed onto one point and
                // a small capsule rested on a single-point axle.
                if (distance(hits2[h].xA, q + n * rc) < 0.4f * rc + min(0.05f, 0.25f * half_)) {
                    dup = true;
                    break;
                }
            }
            if (dup)
                continue;
            hits2[nh].xA = q + n * rc;
            hits2[nh].xB = bw;
            hits2[nh].feature = uint(seedI);
            normals[nh] = n;
            if (separation < deepestSeparation) {
                deepestSeparation = separation;
                nCO = n;
            }
            nh++;
        }
        if (nh > 0) {
            // Match the CPU oracle: samples across opposite box faces do not
            // define one averaged normal (their sum can be zero). Keep the
            // deepest sample's coherent face fan and rebuild the capsule
            // witnesses with that common separating direction.
            int kept = 0;
            for (int i = 0; i < nh; i++) {
                if (dot(normals[i], nCO) <= 0.5f)
                    continue;
                hits2[kept] = hits2[i];
                hits2[kept].xA += (nCO - normals[i]) * rc;
                kept++;
            }
            nh = kept;
        }
    }

    out.count = nh;
    out.normalBA = cIsA ? -nCO : nCO;
    for (int i = 0; i < nh; i++) {
        out.contacts[i].xA = cIsA ? hits2[i].xA : hits2[i].xB;
        out.contacts[i].xB = cIsA ? hits2[i].xB : hits2[i].xA;
        out.contacts[i].feature = hits2[i].feature;
    }
}

// ----------------------------------------------------------------------------
// Torus with sphere, box, capsule or torus
// ----------------------------------------------------------------------------
// Spine samples of the torus-vs-shape search.
#define TORUS_SPINE_SAMPLES 32
// Contacts kept per torus pair; each masks +-3 neighbouring samples (45 deg).
#define TORUS_MAX_HITS 4

inline void npTorusPairContacts(thread const NPPair& p, thread const CollisionParams& P, thread NPPairContacts& out) {
    out.count = 0;
    TorusHit hits[TORUS_MAX_HITS];
    int nHits = 0;
    bool tIsA = p.stA == SHAPE_TORUS;
    float4 shapeT = tIsA ? p.shapeA : p.shapeB;
    float4 shapeO = tIsA ? p.shapeB : p.shapeA;
    float4 qT = tIsA ? p.qA : p.qB;
    float4 qO = tIsA ? p.qB : p.qA;
    float3 pT = tIsA ? p.centerA : p.centerB;
    float3 pO = tIsA ? p.centerB : p.centerA;
    TorusFrame T = torusFrame(pT, qT, shapeT.x, shapeT.y);

    uint otherType = tIsA ? p.stB : p.stA;
    // Detection margin: catch fast approaches before deep penetration.
    float detectM = max(P.collisionMargin, 0.8f * T.r);

    if (otherType == SHAPE_SPHERE) {
        // torus - sphere (exact closed form)
        float rs = shapeO.x * 0.5f;
        float3 spine = torusProjSpine(T, pO);
        float3 d = pO - spine;
        float dist = length(d);
        if (dist <= T.r + rs + detectM) {
            float3 n = dist > 1e-6f ? d / dist : float3(0, 0, 1); // torus -> sphere
            hits[0].xT = spine + n * T.r;
            hits[0].xO = pO - n * rs;
            hits[0].n = -n; // other -> torus
            hits[0].separation = dist - T.r - rs;
            hits[0].feature = 0;
            nHits = 1;
        }
    } else {
        // torus vs torus/box/capsule: sample the spine densely; each sample
        // has an exact closest point on the other shape. Pick the deepest
        // angularly spread candidates, then refine with two alternating
        // projection steps. Deterministic and stable.
        float dists[TORUS_SPINE_SAMPLES];
        float3 closest[TORUS_SPINE_SAMPLES];
        bool isBox = otherType == SHAPE_BOX;
        bool isCap = otherType == SHAPE_CAPSULE;
        TorusFrame T2;
        float4 qOc = q_conj(qO);
        float3 halfO = shapeO.xyz * 0.5f;
        float otherR = 0.0f;
        float3 cs0 = float3(0), cs1 = float3(0);
        if (isCap) {
            float chalf = shapeO.x * 0.5f;
            float3 axO = q_rotate(qO, float3(0, 0, 1));
            cs0 = pO - axO * chalf;
            cs1 = pO + axO * chalf;
            otherR = shapeO.y;
        } else if (!isBox) {
            T2 = torusFrame(pO, qO, shapeO.x, shapeO.y);
            otherR = T2.r;
        }

        for (int i = 0; i < TORUS_SPINE_SAMPLES; i++) {
            float ang = float(i) / float(TORUS_SPINE_SAMPLES) * 2.0f * M_PI_F;
            float3 q = T.center + (T.u * cos(ang) + T.v * sin(ang)) * T.R;
            float3 b;
            if (isBox) {
                b = q_rotate(qO, clamp(q_rotate(qOc, q - pO), -halfO, halfO)) + pO;
            } else if (isCap) {
                b = npClosestOnSegment(q, cs0, cs1);
            } else {
                b = torusProjSpine(T2, q);
            }
            closest[i] = b;
            dists[i] = distance(q, b);
        }

        // Greedy: deepest first, then deepest with >= 45 deg separation.
        bool used[TORUS_SPINE_SAMPLES];
        for (int i = 0; i < TORUS_SPINE_SAMPLES; i++)
            used[i] = false;
        for (int pick = 0; pick < TORUS_MAX_HITS; pick++) {
            int best = -1;
            float bd = FLT_MAX;
            for (int i = 0; i < TORUS_SPINE_SAMPLES; i++) {
                if (used[i])
                    continue;
                if (dists[i] < bd) {
                    bd = dists[i];
                    best = i;
                }
            }
            if (best < 0)
                break;
            if (bd - T.r - otherR > detectM)
                break;
            // Mask neighbours within 45 degrees.
            for (int k = -3; k <= 3; k++) {
                used[(best + k + TORUS_SPINE_SAMPLES) % TORUS_SPINE_SAMPLES] = true;
            }

            // Refine: two alternating projection steps from this sample.
            float ang = float(best) / float(TORUS_SPINE_SAMPLES) * 2.0f * M_PI_F;
            float3 q = T.center + (T.u * cos(ang) + T.v * sin(ang)) * T.R;
            float3 b = closest[best];
            for (int it2 = 0; it2 < 2; it2++) {
                q = torusProjSpine(T, b);
                if (isBox) {
                    b = q_rotate(qO, clamp(q_rotate(qOc, q - pO), -halfO, halfO)) + pO;
                } else if (isCap) {
                    b = npClosestOnSegment(q, cs0, cs1);
                } else {
                    b = torusProjSpine(T2, q);
                }
            }
            float3 d = q - b;
            float dist = length(d);
            float3 n;
            float3 xO_ = b;
            if (dist < 1e-6f) {
                if (isBox) {
                    // Spine inside the box: face ejection with true depth.
                    float3 lb = q_rotate(qOc, q - pO);
                    float3 pen = halfO - fabs(lb);
                    int axisI = 0;
                    if (pen.y < pen[axisI])
                        axisI = 1;
                    if (pen.z < pen[axisI])
                        axisI = 2;
                    float3 nl = float3(0);
                    nl[axisI] = lb[axisI] >= 0.0f ? 1.0f : -1.0f;
                    n = q_rotate(qO, nl);
                    xO_ = q + n * pen[axisI];
                } else if (isCap) {
                    n = normalize(cross(T.axis, normalize(cs1 - cs0)) + float3(1e-4f, 0, 0));
                } else {
                    n = normalize(cross(T.axis, T2.axis) + float3(1e-4f, 0, 0));
                }
            } else {
                if (dist - T.r - otherR > detectM)
                    continue;
                n = d / dist; // other -> torus
            }
            hits[nHits].xT = q - n * T.r;
            hits[nHits].xO = xO_ + (isBox ? float3(0) : n * otherR);
            hits[nHits].n = n;
            hits[nHits].separation = dist - T.r - otherR;
            hits[nHits].feature = uint(best);
            nHits++;
        }
    }

    if (nHits == 0)
        return;

    // The deepest contact's normal defines the manifold normal.
    int deep = 0;
    float minSeparation = FLT_MAX;
    for (int h = 0; h < nHits; h++) {
        if (hits[h].separation < minSeparation) {
            minSeparation = hits[h].separation;
            deep = h;
        }
    }
    float3 nTorus = hits[deep].n; // other -> torus
    // A box threaded through a torus can yield opposing face samples. One
    // manifold carries one separating normal, so compact to the deepest
    // coherent patch instead of applying unrelated witnesses through it.
    int coherentHits = 0;
    for (int h = 0; h < nHits; h++) {
        if (dot(hits[h].n, nTorus) > 0.5f) {
            hits[coherentHits++] = hits[h];
        }
    }
    nHits = coherentHits;

    out.count = nHits;
    out.normalBA = tIsA ? nTorus : -nTorus;
    for (int i = 0; i < nHits; i++) {
        out.contacts[i].xA = tIsA ? hits[i].xT : hits[i].xO;
        out.contacts[i].xB = tIsA ? hits[i].xO : hits[i].xT;
        out.contacts[i].feature = hits[i].feature;
    }
}

// ----------------------------------------------------------------------------
// Sphere with sphere or box
// ----------------------------------------------------------------------------
inline void npSpherePairContacts(thread const NPPair& p, thread const CollisionParams& P, thread NPPairContacts& out) {
    out.count = 0;
    bool sphA = p.stA == SHAPE_SPHERE;
    bool sphB = p.stB == SHAPE_SPHERE;
    float rA = p.shapeA.x * 0.5f;
    float rB = p.shapeB.x * 0.5f;
    if (sphA && sphB) {
        float3 d = p.A.center - p.B.center;
        float dist = length(d);
        float3 nTmp = dist > 1e-9f ? d / dist : float3(0, 0, 1);
        float detectM = npDetectMargin(nTmp, p.vA - p.vB, P, rA, rB);
        if (dist > rA + rB + detectM)
            return;
        out.normalBA = nTmp;
        out.contacts[0].xA = p.A.center - nTmp * rA;
        out.contacts[0].xB = p.B.center + nTmp * rB;
        out.contacts[0].feature = 0;
        out.count = 1;
        return;
    }
    // One sphere, one box.
    bool sIsA = sphA;
    float r = sIsA ? rA : rB;
    NPBox box = sIsA ? p.B : p.A;
    float4 qBox = sIsA ? p.qB : p.qA;
    float3 sphereC = sIsA ? p.A.center : p.B.center;

    float4 qc = q_conj(qBox);
    float3 local = q_rotate(qc, sphereC - box.center);
    float3 half3_ = box.half3_;
    float3 clamped = clamp(local, -half3_, half3_);

    float3 nLocal;
    float3 qLocal;
    if (all(clamped == local)) {
        float3 pen = half3_ - fabs(local);
        int axis = 0;
        if (pen.y < pen[axis])
            axis = 1;
        if (pen.z < pen[axis])
            axis = 2;
        float3 n = float3(0);
        n[axis] = local[axis] >= 0.0f ? 1.0f : -1.0f;
        nLocal = n;
        qLocal = local;
        qLocal[axis] = n[axis] * half3_[axis];
    } else {
        float3 d = local - clamped;
        float dist = length(d);
        float3 nLocalTmp = d / max(dist, 1e-9f);
        float3 nWTmp = q_rotate(qBox, nLocalTmp); // box -> sphere
        float3 vSphere = sIsA ? p.vA : p.vB;
        float3 vBox = sIsA ? p.vB : p.vA;
        float detectM = npDetectMargin(nWTmp, vSphere - vBox, P, r, sIsA ? p.shapeB.w : p.shapeA.w);
        if (dist > r + detectM)
            return;
        nLocal = nLocalTmp;
        qLocal = clamped;
    }

    float3 nW = q_rotate(qBox, nLocal); // box -> sphere
    float3 qW = q_rotate(qBox, qLocal) + box.center;
    float3 xSphere = sphereC - nW * r;

    out.normalBA = sIsA ? nW : -nW;
    out.contacts[0].xA = sIsA ? xSphere : qW;
    out.contacts[0].xB = sIsA ? qW : xSphere;
    out.contacts[0].feature = 0;
    out.count = 1;
}

// ----------------------------------------------------------------------------
// Box with box: SAT, reference-face clipping or edge-edge closest points
// ----------------------------------------------------------------------------
// Absolute separation by which B's face must exceed A's to become the reference.
constant float NP_FACE_TIE = 1e-5f;

inline void npBoxPairContacts(thread const NPPair& p,
                              thread const CollisionParams& P,
                              thread NPPairContacts& out) {
    out.count = 0;
    thread const NPBox& A = p.A;
    thread const NPBox& B = p.B;
    float3 delta = B.center - A.center;
    float speculativeCap = npSpeculativeCap(p.shapeA.w, p.shapeB.w, P.collisionMargin);

    NPAxisBest faceA, faceB;
    faceA.valid = faceB.valid = false;
    faceA.separation = faceB.separation = -FLT_MAX;
    NPAxisBest bestEdge;
    bestEdge.valid = false;
    bestEdge.separation = -FLT_MAX;

    bool separated = false;
    for (int i = 0; i < 3 && !separated; i++) {
        if (!npTestAxis(A, B, delta, npAxis(A, i), 0, i, -1, p.relVel, speculativeCap, P, faceA))
            separated = true;
    }
    for (int i = 0; i < 3 && !separated; i++) {
        if (!npTestAxis(A, B, delta, npAxis(B, i), 1, -1, i, p.relVel, speculativeCap, P, faceB))
            separated = true;
    }
    // Nearly parallel faces separate by almost the same distance. Keep A's
    // face as the reference unless B's separates clearly further, so the
    // contact frame does not follow a small rotation of B.
    NPAxisBest bestFace = faceB.valid && (!faceA.valid || faceB.separation > faceA.separation + NP_FACE_TIE)
        ? faceB : faceA;
    for (int i = 0; i < 3 && !separated; i++) {
        for (int j = 0; j < 3 && !separated; j++) {
            float3 axis = cross(npAxis(A, i), npAxis(B, j));
            if (!npTestAxis(A, B, delta, axis, 2, i, j, p.relVel, speculativeCap, P, bestEdge))
                separated = true;
        }
    }
    if (separated || !bestFace.valid)
        return;

    // Prefer a face axis unless an edge axis separates clearly further
    // (relative 0.95 and absolute 0.01 m hysteresis). Fast pairs (relative
    // speed above 1 m/s) keep the speculative-impact choice; slow, deep
    // overlaps favour the face (avbd-metal main, aa9dc4f).
    NPAxisBest best = bestFace;
    if (bestEdge.valid) {
        if (length(p.relVel) > 1.0f ? 0.95f * bestEdge.separation > bestFace.separation + 0.01f
                                    : bestEdge.separation > 0.95f * bestFace.separation + 0.01f)
            best = bestEdge;
    }

    NPContact contacts[MAX_CONTACTS];
    float3 midpoints[MAX_CONTACTS];
    int count = 0;

    if (best.type == 2) {
        // Edge-edge
        float3 a0, a1, b0, b1;
        npSupportEdge(A, best.indexA, best.normalAB, a0, a1);
        npSupportEdge(B, best.indexB, -best.normalAB, b0, b1);
        float3 xA, xB;
        npClosestSegSeg(a0, a1, b0, b1, xA, xB);
        uint feature = (2u << 24) | (uint(best.indexA & 0xFF) << 8) | uint(best.indexB & 0xFF);
        npAddContact(contacts, count, midpoints, xA, xB, feature);
        if (count == 0) {
            xA = npSupport(A, best.normalAB);
            xB = npSupport(B, -best.normalAB);
            npAddContact(contacts, count, midpoints, xA, xB, feature);
        }
    } else {
        // Face manifold with clipping
        bool refIsA = best.type == 0;
        int refAxis = refIsA ? best.indexA : best.indexB;
        thread const NPBox& refBox = refIsA ? A : B;
        thread const NPBox& incBox = refIsA ? B : A;
        float3 refOutward = refIsA ? best.normalAB : -best.normalAB;

        float signR = dot(refOutward, npAxis(refBox, refAxis)) >= 0.0f ? 1.0f : -1.0f;
        float3 refNormal = npAxis(refBox, refAxis) * signR;
        float3 refCenter = refBox.center + refNormal * npHalf(refBox, refAxis);
        float3 refU, refV;
        float refEU, refEV;
        npFaceAxes(refBox, refAxis, refU, refV, refEU, refEV);

        int incAxis = 0;
        float bestD = -FLT_MAX;
        for (int i = 0; i < 3; i++) {
            float d = fabs(dot(npAxis(incBox, i), refNormal));
            if (d > bestD) {
                bestD = d;
                incAxis = i;
            }
        }

        float signI = dot(npAxis(incBox, incAxis), refNormal) > 0.0f ? -1.0f : 1.0f;
        float3 incNormal = npAxis(incBox, incAxis) * signI;
        float3 incCenter = incBox.center + incNormal * npHalf(incBox, incAxis);
        float3 incU, incV;
        float incEU, incEV;
        npFaceAxes(incBox, incAxis, incU, incV, incEU, incEV);

        float3 poly0[NP_MAX_POLY];
        float3 poly1[NP_MAX_POLY];
        poly0[0] = incCenter + incU * incEU + incV * incEV;
        poly0[1] = incCenter - incU * incEU + incV * incEV;
        poly0[2] = incCenter - incU * incEU - incV * incEV;
        poly0[3] = incCenter + incU * incEU - incV * incEV;
        int n = 4;

        n = npClip(poly0, n, refU, dot(refU, refCenter) + refEU, poly1);
        n = npClip(poly1, n, -refU, dot(-refU, refCenter) + refEU, poly0);
        n = npClip(poly0, n, refV, dot(refV, refCenter) + refEV, poly1);
        n = npClip(poly1, n, -refV, dot(-refV, refCenter) + refEV, poly0);

        uint prefix = (refIsA ? 0u : 1u) << 24;
        prefix |= uint(refAxis & 0xFF) << 16;
        prefix |= uint(incAxis & 0xFF) << 8;

        float faceClipSlop = PLANE_EPS + max(0.0f, best.separation);
        for (int i = 0; i < n && count < MAX_CONTACTS; i++) {
            float3 pInc = poly0[i];
            float d = dot(pInc - refCenter, refNormal);
            float3 pRef = pInc - refNormal * d;
            float3 xA = refIsA ? pRef : pInc;
            float3 xB = refIsA ? pInc : pRef;
            float witnessSlop = faceClipSlop;
            if (P.queryMargin > 0.0f) {
                // Retain each nearby or closing corner, not just the deepest
                // point: rotation can close a face while its centre recedes.
                // The consumer activates each witness itself.
                float3 pointRelVel =
                    p.relVel + cross(p.omegaB, xB - p.centerB) - cross(p.omegaA, xA - p.centerA);
                float approach = max(0.0f, -dot(pointRelVel, best.normalAB));
                float band = P.queryMargin + min(approach * P.dt, speculativeCap);
                witnessSlop = max(witnessSlop, PLANE_EPS + band);
            }
            if (d > witnessSlop)
                continue;
            npAddContact(contacts, count, midpoints, xA, xB, prefix | uint(i & 0xFF));
        }

        if (count == 0) {
            float3 xA = npSupport(A, best.normalAB);
            float3 xB = npSupport(B, -best.normalAB);
            npAddContact(contacts, count, midpoints, xA, xB, prefix);
        }
        if (count > 4)
            count = npReduceFaceManifold(contacts, midpoints, count, best.normalAB);
    }

    out.normalBA = -best.normalAB;
    out.count = count;
    for (int i = 0; i < count; i++)
        out.contacts[i] = contacts[i];
}

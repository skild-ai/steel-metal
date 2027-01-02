// SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
//
// Generic convex support mapping, MPR and GJK: an altered Metal
// implementation inspired by Newton commits
// 37b75a212112cebc35bdbfb521357b8a2900d6be and
// 8e2f385a3d17f27152479e77c5472d14f95ae09f. Newton's implementations derive
// from Jitter Physics 2 (MIT), with MPR based on XenoCollide (zlib).
// See Documentation/THIRD_PARTY_NOTICES.md.

#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Generic convex support mapping + Newton-style MPR/GJK
// ---------------------------------------------------------------------------

// The shared pair narrow phase (PackedNarrowPhase.metal) queries curved
// shapes through these maps.
#ifndef NPC_SIMD
#define NPC_SIMD 0
#endif
// GJK accepts a separation its best support plane proves, even when the iteration stalls or
// leaves the query band (the serial producer's contract). Packed consumers that must match the
// historical colored narrow phase exactly compile with it off.
#ifndef NPC_GJK_PROVEN_SEPARATION
#define NPC_GJK_PROVEN_SEPARATION 1
#endif

// Cooperative convex queries. With NPC_SIMD a whole SIMD group evaluates one
// pair: scalar state is identical on every lane, and per-vertex, per-face and
// per-edge loops stride over the lanes before a deterministic reduction.
// Without it these helpers are the identity and the loops run on one thread.
#if NPC_SIMD
inline uint npcLane() { return simd_prefix_exclusive_sum(1u); }
inline uint npcLanes() { return simd_sum(1u); }
inline bool npcAny(bool value) { return simd_any(value); }
inline float npcMax(float value) { return simd_max(value); }
inline uint npcMinU(uint value) { return simd_min(value); }
inline uint npcSumU(uint value) { return simd_sum(value); }
inline ulong npcBallot(bool value) { return ulong(simd_vote::vote_t(simd_ballot(value))); }
// One lane's value on every lane: the other lanes contribute the reduction's identity.
inline float3 npcFrom(float3 value, uint lane) {
    const bool mine = npcLane() == lane;
    return float3(simd_max(mine ? value.x : -FLT_MAX), simd_max(mine ? value.y : -FLT_MAX),
                  simd_max(mine ? value.z : -FLT_MAX));
}
#else
inline uint npcLane() { return 0u; }
inline uint npcLanes() { return 1u; }
inline bool npcAny(bool value) { return value; }
inline float npcMax(float value) { return value; }
inline uint npcMinU(uint value) { return value; }
inline uint npcSumU(uint value) { return value; }
inline ulong npcBallot(bool value) { return value ? 1ul : 0ul; }
inline float3 npcFrom(float3 value, uint) { return value; }
#endif

#ifdef NPC_TRIANGLE_SUPPORT
// A mesh triangle, only in the mesh queries' compiles.
#define SHAPE_TRIANGLE 10u
#endif

inline float3 npcSafeNormalize(float3 v, float3 fallback) {
    float l2 = dot(v, v);
    if (!finite_bits(l2) || l2 <= 1.0e-20f)
        return fallback;
    float3 n = v * rsqrt(l2);
    return finite3(n) ? n : fallback;
}

// Exact support in the shape frame. Cylinder dimensions are end radius, half-height and barrel radius.
inline float3 npcCurvedSupport(uint kind, float3 s, float3 d) {
    if (kind == SHAPE_ELLIPSOID)
        return s * npcSafeNormalize(s * d, float3(1, 0, 0));
    float lateral = length(d.xy);
    float2 radial = lateral > 0 ? d.xy / lateral : float2(1, 0);
    if (kind == SHAPE_CONE)
        return 2 * s.y * d.z >= s.x * lateral ? float3(0, 0, s.y) : float3(s.x * radial, -s.y);
    if (s.z == 0)
        return float3(s.x * radial, sign(d.z) * s.y);
    float len = length(d);
    float z = len > 0 ? clamp(s.z * d.z / len, -s.y, s.y) : 0;
    float den = sqrt(max(0.0f, (s.z - z) * (s.z + z))) + sqrt(max(0.0f, (s.z - s.y) * (s.z + s.y)));
    float radius = den > 0 ? s.x + (s.y - z) * (s.y + z) / den : s.x;
    return float3(radius * radial, z);
}

inline NPCShapePoint npcShapeSupportImpl(thread const NPCShape& s,
                                         float3 worldDirection,
                                         device const uint2* colliderHullRange,
                                         device const float4* convexHullVertices,
                                         bool centeredBoxTies,
                                         bool lanes) {
    NPCShapePoint result;
    float3 direction = finite3(worldDirection) ? worldDirection : float3(1, 0, 0);
    result.feature = 0u;

    float3 localDirection = q_rotate(q_conj(s.rotation), direction);

#ifdef NPC_TRIANGLE_SUPPORT
    // A mesh triangle (MeshContacts.metal) in its own frame, in z = 0: vertices (x, 0),
    // (y, z) and (w, collider bits).
    if (s.kind == SHAPE_TRIANGLE) {
        const float2 v0 = float2(s.dimensions.x, 0.0f), v1 = s.dimensions.yz;
        const float2 v2 = float2(s.dimensions.w, as_type<float>(s.collider));
        const float d0 = dot(v0, localDirection.xy), d1 = dot(v1, localDirection.xy), d2 = dot(v2, localDirection.xy);
        const uint best = d0 >= d1 && d0 >= d2 ? 0u : (d1 >= d2 ? 1u : 2u);
        const float2 corner = best == 0u ? v0 : (best == 1u ? v1 : v2);
        result.point = s.center + q_rotate(s.rotation, float3(corner, 0.0f));
        result.feature = best;
        return result;
    }
#endif

    if (s.kind == 4u) {
        uint2 range = colliderHullRange[s.collider];
        if (range.y == 0u) {
            result.point = s.center;
            result.feature = 0xFFFFFFFFu;
            return result;
        }
        float bestDot = -FLT_MAX;
        uint best = 0u;
        // Full scan is Newton's deterministic correctness path. Canonical
        // vertex order plus the strict comparison gives stable tie-breaking.
        // In a cooperative query the scan splits across the lanes and keeps
        // the largest product at the lowest index, as the serial scan does.
        const uint lane = lanes ? npcLane() : 0u, width = lanes ? npcLanes() : 1u;
        for (uint i = lane; i < range.y; i += width) {
            float3 v = convexHullVertices[range.x + i].xyz;
            float d = dot(v, localDirection);
            if (d > bestDot) {
                bestDot = d;
                best = i;
            }
        }
#if NPC_SIMD
        if (lanes) {
            const float top = npcMax(bestDot);
            best = npcMinU(bestDot == top ? best : UINT_MAX);
        }
#endif
        result.point = s.center + q_rotate(s.rotation, convexHullVertices[range.x + best].xyz);
        result.feature = (4u << 28) | (best & 0x0FFFFFFFu);
        return result;
    }

    if (s.kind == 0u) {
        float directionScale = max(fabs(localDirection.x), max(fabs(localDirection.y), fabs(localDirection.z)));
        float deadband = 1.0e-10f * directionScale;
        uint sx = localDirection.x >= -deadband ? 1u : 0u;
        uint sy = localDirection.y >= -deadband ? 1u : 0u;
        uint sz = localDirection.z >= -deadband ? 1u : 0u;
        float3 sign = float3(sx != 0u ? 1.0f : -1.0f, sy != 0u ? 1.0f : -1.0f, sz != 0u ? 1.0f : -1.0f);
        float3 local = sign * (s.dimensions.xyz * 0.5f);
        if (centeredBoxTies) {
            float3 contribution = fabs(localDirection) * (s.dimensions.xyz * 0.5f);
            float tie = 1.0e-6f * (contribution.x + contribution.y + contribution.z);
            if (contribution.x <= tie)
                local.x = 0.0f;
            if (contribution.y <= tie)
                local.y = 0.0f;
            if (contribution.z <= tie)
                local.z = 0.0f;
        }
        result.point = s.center + q_rotate(s.rotation, local);
        result.feature = (1u << 28) | sx | (sy << 1) | (sz << 2);
        return result;
    }

    float3 normal = npcSafeNormalize(direction, float3(1, 0, 0));
    if (s.kind == 1u) {
        result.point = s.center + normal * (s.dimensions.x * 0.5f);
        result.feature = NPC_FEATURE_SMOOTH | 1u;
        return result;
    }

    if (s.kind >= SHAPE_CYLINDER) {
        result.point = s.center + q_rotate(s.rotation, npcCurvedSupport(s.kind, s.dimensions.xyz, localDirection));
        result.feature = NPC_FEATURE_SMOOTH | s.kind;
        return result;
    }

    // Capsule: authored length is the center-line segment and the local axis
    // is +Z, matching the existing specialized path.
    float3 axis = q_rotate(s.rotation, float3(0, 0, 1));
    bool upper = dot(direction, axis) >= 0.0f;
    result.point = s.center + axis * ((upper ? 1.0f : -1.0f) * s.dimensions.x * 0.5f) + normal * s.dimensions.y;
    result.feature = NPC_FEATURE_SMOOTH | 2u | (upper ? 0x100u : 0u);
    return result;
}

// Uniform callers: cooperative under NPC_SIMD.
inline NPCShapePoint npcShapeSupport(thread const NPCShape& s, float3 worldDirection,
                                     device const uint2* colliderHullRange, device const float4* convexHullVertices,
                                     bool centeredBoxTies) {
    return npcShapeSupportImpl(s, worldDirection, colliderHullRange, convexHullVertices, centeredBoxTies, true);
}
inline NPCShapePoint npcShapeSupport(thread const NPCShape& s,
                                     float3 worldDirection,
                                     device const uint2* colliderHullRange,
                                     device const float4* convexHullVertices) {
    return npcShapeSupportImpl(s, worldDirection, colliderHullRange, convexHullVertices, false, true);
}
// Callers inside a lane-strided loop: always one thread's scan.
inline NPCShapePoint npcShapeSupportSerial(thread const NPCShape& s, float3 worldDirection,
                                           device const uint2* colliderHullRange,
                                           device const float4* convexHullVertices) {
    return npcShapeSupportImpl(s, worldDirection, colliderHullRange, convexHullVertices, false, false);
}

// Every generic convex query is solved in shape A's local frame, so all
// portal/simplex arithmetic stays close to zero and independent of the
// absolute world origin.
inline NPCShape npcShapeInFrame(thread const NPCShape& shape, float3 origin, float4 inverseFrameRotation) {
    NPCShape local = shape;
    local.center = q_rotate(inverseFrameRotation, shape.center - origin);
    local.rotation = q_mul(inverseFrameRotation, shape.rotation);
    return local;
}

inline void npcMakeAFrame(thread const NPCShape& a,
                          thread const NPCShape& b,
                          thread NPCShape& localA,
                          thread NPCShape& localB,
                          thread float3& origin,
                          thread float4& frameRotation) {
    origin = a.center;
    frameRotation = a.rotation;
    float4 inverseFrameRotation = q_conj(frameRotation);
    localA = npcShapeInFrame(a, origin, inverseFrameRotation);
    localB = npcShapeInFrame(b, origin, inverseFrameRotation);
    // Avoid carrying quaternion round-off in the defining A frame.
    localA.center = float3(0);
    localA.rotation = float4(0, 0, 0, 1);
}

inline NPCResult npcResultFromAFrame(thread const NPCResult& local, float3 origin, float4 frameRotation) {
    NPCResult world = local;
    world.pointA = origin + q_rotate(frameRotation, local.pointA);
    world.pointB = origin + q_rotate(frameRotation, local.pointB);
    world.normalAB = q_rotate(frameRotation, local.normalAB);
    return world;
}

inline NPCVertex npcMinkowskiSupport(thread const NPCShape& a,
                                     thread const NPCShape& b,
                                     float3 direction,
                                     device const uint2* colliderHullRange,
                                     device const float4* convexHullVertices,
                                     float extend,
                                     bool centeredBoxTies) {
    NPCShapePoint pa = npcShapeSupport(a, direction, colliderHullRange, convexHullVertices, centeredBoxTies);
    NPCShapePoint pb = npcShapeSupport(b, -direction, colliderHullRange, convexHullVertices, centeredBoxTies);
    if (extend != 0.0f) {
        float3 offset = npcSafeNormalize(direction, float3(1, 0, 0)) * (0.5f * extend);
        pa.point += offset;
        pb.point -= offset;
    }
    NPCVertex v;
    v.pointA = pa.point;
    v.pointB = pb.point;
    v.w = pa.point - pb.point;
    v.featureA = pa.feature;
    v.featureB = pb.feature;
    return v;
}

inline NPCVertex npcMinkowskiSupport(thread const NPCShape& a,
                                     thread const NPCShape& b,
                                     float3 direction,
                                     device const uint2* colliderHullRange,
                                     device const float4* convexHullVertices) {
    return npcMinkowskiSupport(a, b, direction, colliderHullRange, convexHullVertices, 0.0f, false);
}

// Closest point in the closed flat-ended cylinder, in its local frame.
inline float3 npcCylinderProjection(float3 p, float radius, float halfHeight) {
    float radial = length(p.xy);
    return float3(radial > radius ? p.xy * (radius / radial) : p.xy, clamp(p.z, -halfHeight, halfHeight));
}

// For an exterior capsule axis, its nearest point to the solid cylinder is also
// the center of its spherical witness. The derivative of half the squared distance
// is dot(axis, p - projection(p)); monotonicity brackets the minimizing segment point.
inline bool npcRoundCylinderWitness(thread const NPCShape& a, thread const NPCShape& b,
                                    device const uint2* ranges, device const float4* vertices, thread NPCResult& result) {
    const bool cylinderFirst = a.kind == SHAPE_CYLINDER;
    const NPCShape cylinder = cylinderFirst ? a : b, round = cylinderFirst ? b : a;
    if (cylinder.kind != SHAPE_CYLINDER || cylinder.dimensions.z != 0.0f ||
        (round.kind != SHAPE_SPHERE && round.kind != SHAPE_CAPSULE)) return false;
    const float4 inverse = q_conj(cylinder.rotation);
    const float3 middle = q_rotate(inverse, round.center - cylinder.center);
    const float3 axis = q_rotate(inverse, q_rotate(round.rotation, float3(0, 0, 1)));
    const float halfLength = round.kind == SHAPE_CAPSULE ? round.dimensions.x * 0.5f : 0.0f;
    const float radius = round.kind == SHAPE_CAPSULE ? round.dimensions.y : round.dimensions.x * 0.5f;
    const float cr = cylinder.dimensions.x, ch = cylinder.dimensions.y;
    float lo = -halfLength, hi = halfLength;
    float3 p = middle + lo * axis;
    float3 nearest = npcCylinderProjection(p, cr, ch);
    if (halfLength > 0 && dot(axis, p - nearest) < 0) {
        p = middle + hi * axis;
        nearest = npcCylinderProjection(p, cr, ch);
        if (dot(axis, p - nearest) > 0) {
            for (uint i = 0; i < 24u; ++i) {
                float t = (lo + hi) * 0.5f;
                p = middle + t * axis;
                nearest = npcCylinderProjection(p, cr, ch);
                float derivative = dot(axis, p - nearest);
                if (derivative == 0) break;
                if (derivative < 0) lo = t;
                else hi = t;
            }
        }
    }
    const float distance = length(p - nearest);
    if (!finite_bits(distance) || distance <= 1e-7f) return false;
    const float3 n = (p - nearest) / distance;
    const float3 cylinderPoint = cylinder.center + q_rotate(cylinder.rotation, nearest);
    const float3 roundPoint = cylinder.center + q_rotate(cylinder.rotation, p - radius * n);
    result.pointA = cylinderFirst ? cylinderPoint : roundPoint;
    result.pointB = cylinderFirst ? roundPoint : cylinderPoint;
    result.normalAB = q_rotate(cylinder.rotation, cylinderFirst ? n : -n);
    result.signedDistance = distance - radius;
    result.overlap = result.signedDistance <= 0;
    const NPCVertex features = npcMinkowskiSupport(a, b, result.normalAB, ranges, vertices);
    result.featureA = features.featureA;
    result.featureB = features.featureB;
    result.valid = true;
    return true;
}

inline void npcSwap(thread NPCVertex& a, thread NPCVertex& b) {
    NPCVertex t = a;
    a = b;
    b = t;
}

// First failed pair, captured before failed-frame pose restoration. The
// poison allocation has 32 words; word 0 retains its original safety ABI.
inline void npcCaptureFailure(device atomic_uint* poison, thread const NPCShape& a, thread const NPCShape& b) {
    uint expected = 0u;
    while (
        !atomic_compare_exchange_weak_explicit(&poison[1], &expected, 1u, memory_order_relaxed, memory_order_relaxed)) {
        if (expected != 0u)
            return;
    }
    device uint* words = reinterpret_cast<device uint*>(poison);
    words[2] = a.collider;
    words[3] = b.collider;
    device float4* data = reinterpret_cast<device float4*>(words + 4);
    data[0] = float4(a.center, float(a.kind));
    data[1] = a.rotation;
    data[2] = a.dimensions;
    data[3] = float4(b.center, float(b.kind));
    data[4] = b.rotation;
    data[5] = b.dimensions;
}

// Where a query gave up and the distances it had there, in the poison words the
// shapes leave free (28..31). Written after npcCaptureFailure; with several
// failures in one detection they may belong to a later pair than the shapes.
inline void npcCaptureFailureStage(device atomic_uint* poison, uint stage, float d0, float d1, float d2) {
    device uint* words = reinterpret_cast<device uint*>(poison);
    words[28] = stage;
    device float* distances = reinterpret_cast<device float*>(words + 29);
    distances[0] = d0;
    distances[1] = d1;
    distances[2] = d2;
}

// A support point whose perpendicular projection lies strictly inside a
// box face or flat cylinder cap supplies an exact separated closest-point pair: the face normal
// is a separating axis and the witness reaches that lower distance bound.
// This bounded feature query also works inside the speculative contact band.
inline NPCResult npcFlatFaceWitness(thread const NPCShape& shape,
                                   thread const NPCShape& flat,
                                   device const uint2* colliderHullRange,
                                   device const float4* convexHullVertices) {
    NPCResult out;
    out.valid = false;
    out.overlap = false;
    const bool cylinder = flat.kind == SHAPE_CYLINDER && flat.dimensions.z == 0;
    if (flat.kind != SHAPE_BOX && !cylinder)
        return out;
    NPCShape localFlat, localShape;
    float3 origin;
    float4 rotation;
    npcMakeAFrame(flat, shape, localFlat, localShape, origin, rotation);
    float3 halfExtent = cylinder ? float3(flat.dimensions.x, flat.dimensions.x, flat.dimensions.y)
                                 : localFlat.dimensions.xyz * 0.5f;
    for (uint axis = cylinder ? 2u : 0u; axis < 3u; ++axis) {
        for (uint side = 0u; side < 2u; ++side) {
            float3 normal = float3(0);
            normal[axis] = side == 0u ? -1.0f : 1.0f;
            NPCShapePoint point = npcShapeSupport(localShape, -normal, colliderHullRange, convexHullVertices);
            float gap = dot(point.point, normal) - halfExtent[axis];
            float error = 1.0e-5f
                          + 32.0f * FLT_EPSILON
                                * (length(point.point) + length(localShape.center) + length(shape.dimensions.xyz)
                                   + length(flat.dimensions.xyz));
            if (!finite3(point.point) || !finite_bits(gap) || !finite_bits(error) || gap <= error)
                continue;
            float3 projected = point.point - normal * gap;
            uint u = (axis + 1u) % 3u, v = (axis + 2u) % 3u;
            bool inside = cylinder ? length(projected.xy) < halfExtent.x - error
                                   : fabs(projected[u]) < halfExtent[u] - error && fabs(projected[v]) < halfExtent[v] - error;
            if (!inside)
                continue;
            out.valid = true;
            out.pointA = point.point;
            out.pointB = projected;
            out.normalAB = -normal;
            out.signedDistance = gap;
            out.featureA = point.feature;
            out.featureB = cylinder ? NPC_FEATURE_SMOOTH | SHAPE_CYLINDER : 0x20000000u | (2u * axis + side);
            NPCResult world = npcResultFromAFrame(out, origin, rotation);
            world.valid = finite3(world.pointA) && finite3(world.pointB) && finite3(world.normalAB)
                          && fabs(dot(world.normalAB, world.normalAB) - 1.0f) <= 5.0e-5f;
            return world;
        }
    }
    return out;
}

// A convex segment joining the hull's axial extrema spans the cap plane
// until the hull has moved the nearer axial escape distance. If both ends
// are at least that far inside the rim, no shorter translation can remove
// the segment from the cylinder, including a translation across the side.
NPC_COLD NPCResult npcCylinderPenetrationWitness(thread const NPCShape& a,
                                               thread const NPCShape& b,
                                               device const uint2* ranges,
                                               device const float4* vertices) {
    NPCResult out;
    out.valid = false;
    const bool capA = a.kind == SHAPE_CYLINDER && a.dimensions.z == 0 && b.kind != SHAPE_PLANE && b.kind != SHAPE_CYLINDER;
    const bool capB = b.kind == SHAPE_CYLINDER && b.dimensions.z == 0 && a.kind != SHAPE_PLANE && a.kind != SHAPE_CYLINDER;
    if (!capA && !capB) return out;
    NPCShape cap = capA ? a : b, hull = capA ? b : a, localCap, localHull;
    float3 origin;
    float4 rotation;
    npcMakeAFrame(cap, hull, localCap, localHull, origin, rotation);
    const float3 z = float3(0, 0, 1);
    const NPCShapePoint lo = npcShapeSupport(localHull, -z, ranges, vertices);
    const NPCShapePoint hi = npcShapeSupport(localHull, z, ranges, vertices);
    const float top = cap.dimensions.y - lo.point.z, bottom = hi.point.z + cap.dimensions.y;
    const float depth = min(top, bottom);
    const float rimClearance = cap.dimensions.x - max(length(lo.point.xy), length(hi.point.xy));
    const float error = 16 * FLT_EPSILON * (1 + cap.dimensions.x + length(localHull.center) + hull.dimensions.w);
    if (!finite3(lo.point) || !finite3(hi.point) || depth <= error || rimClearance <= depth + error) return out;
    const NPCShapePoint point = top <= bottom ? lo : hi;
    const float3 normal = top <= bottom ? z : -z;
    const float3 onCap = point.point + depth * normal;
    out.overlap = true;
    out.valid = true;
    out.pointA = capA ? onCap : point.point;
    out.pointB = capA ? point.point : onCap;
    out.normalAB = capA ? normal : -normal;
    out.signedDistance = -depth;
    const uint capFeature = NPC_FEATURE_SMOOTH | SHAPE_CYLINDER;
    out.featureA = capA ? capFeature : point.feature;
    out.featureB = capA ? point.feature : capFeature;
    return npcResultFromAFrame(out, origin, rotation);
}

// Certify separation in either feature order and return points in the caller's A/B order.
NPC_COLD NPCResult npcEitherFlatFaceWitness(thread const NPCShape& a, thread const NPCShape& b,
                                            device const uint2* ranges, device const float4* vertices) {
    NPCResult face = npcFlatFaceWitness(a, b, ranges, vertices);
    if (face.valid) return face;
    NPCResult reverse = npcFlatFaceWitness(b, a, ranges, vertices);
    if (!reverse.valid) return reverse;
    face = reverse;
    face.pointA = reverse.pointB;
    face.pointB = reverse.pointA;
    face.normalAB = -reverse.normalAB;
    face.featureA = reverse.featureB;
    face.featureB = reverse.featureA;
    return face;
}

// Port of Newton/Jitter's XenoCollide portal refinement. It supplies stable
// penetration witnesses directly, avoiding EPA's unbounded face expansion.
inline NPCResult npcMPRWithEnlargeLocal(thread const NPCShape& a,
                                        thread const NPCShape& b,
                                        device const uint2* colliderHullRange,
                                        device const float4* convexHullVertices,
                                        float enlarge) {
    float3 centerA = a.center;
    float3 centerB = b.center;
    NPCResult out;
    out.overlap = false;
    out.valid = false;
    out.pointA = centerA;
    out.pointB = centerB;
    out.normalAB = npcSafeNormalize(centerB - centerA, float3(1, 0, 0));
    out.signedDistance = 0.0f;
    out.featureA = 0xFFFFFFFFu;
    out.featureB = 0xFFFFFFFFu;

    // These are Newton's absolute portal thresholds. Scaling them by the
    // collider radius makes a 1000-unit hull accept centimeter-scale portal
    // error and materially changes both witnesses and corrected distance.
    const float numericEps = 1.0e-16f;
    const float collideEps = 1.0e-5f;
    // Newton deliberately moves the MPR/GJK switchover away from a resting
    // zero-distance contact. MPR sees a tiny symmetric Minkowski inflation;
    // witnesses and signed distance are corrected back to the true surfaces
    // before returning. GJK remains completely uninflated.
    NPCVertex v0;
    v0.pointA = centerA;
    v0.pointB = centerB;
    v0.w = centerA - centerB;
    v0.featureA = 0xFFFFFFFFu;
    v0.featureB = 0xFFFFFFFFu;
    if (dot(v0.w, v0.w) < numericEps) {
        float bestDot = -FLT_MAX;
        float3 bestDirection = float3(1, 0, 0);
        for (int axis = 0; axis < 3; axis++) {
            float3 direction = float3(0);
            direction[axis] = 1.0f;
            NPCVertex probe =
                npcMinkowskiSupport(a, b, direction, colliderHullRange, convexHullVertices, enlarge, true);
            float candidate = dot(probe.w, direction);
            if (candidate > bestDot) {
                bestDot = candidate;
                bestDirection = direction;
            }
        }
        v0.w = bestDirection * 1.0e-5f;
    }

    float3 normal = -v0.w;
    NPCVertex v1 = npcMinkowskiSupport(a, b, normal, colliderHullRange, convexHullVertices, enlarge, true);
    if (!finite3(v1.w) || dot(v1.w, normal) <= 0.0f)
        return out;

    normal = cross(v1.w, v0.w);
    if (dot(normal, normal) < numericEps * numericEps) {
        normal = npcSafeNormalize(v1.w - v0.w, out.normalAB);
        float penetration = dot(v1.w, normal);
        if (!finite_bits(penetration))
            return out;
        out.overlap = true;
        out.valid = true;
        out.pointA = v1.pointA;
        out.pointB = v1.pointB;
        out.normalAB = normal;
        out.signedDistance = -penetration + enlarge;
        out.pointA -= normal * (0.5f * enlarge);
        out.pointB += normal * (0.5f * enlarge);
        out.featureA = v1.featureA;
        out.featureB = v1.featureB;
        return out;
    }

    NPCVertex v2 = npcMinkowskiSupport(a, b, normal, colliderHullRange, convexHullVertices, enlarge, true);
    if (!finite3(v2.w) || dot(v2.w, normal) <= 0.0f)
        return out;

    normal = cross(v1.w - v0.w, v2.w - v0.w);
    if (dot(normal, v0.w) > 0.0f) {
        npcSwap(v1, v2);
        normal = -normal;
    }

    NPCVertex v3;
    bool havePortal = false;
    for (int phase1 = 0; phase1 <= NPC_MPR_ITERATIONS; phase1++) {
        if (!finite3(normal) || dot(normal, normal) < numericEps * numericEps)
            return out;
        v3 = npcMinkowskiSupport(a, b, normal, colliderHullRange, convexHullVertices, enlarge, true);
        if (!finite3(v3.w) || dot(v3.w, normal) <= 0.0f)
            return out;

        float3 side = cross(v1.w, v3.w);
        if (dot(side, v0.w) < 0.0f) {
            v2 = v3;
            normal = cross(v1.w - v0.w, v3.w - v0.w);
            continue;
        }
        side = cross(v3.w, v2.w);
        if (dot(side, v0.w) < 0.0f) {
            v1 = v3;
            normal = cross(v3.w - v0.w, v2.w - v0.w);
            continue;
        }
        havePortal = true;
        break;
    }
    if (!havePortal)
        return out;

    bool hit = false;
    for (int phase2 = 0; phase2 <= NPC_MPR_ITERATIONS; phase2++) {
        float3 e12 = v2.w - v1.w;
        float3 e13 = v3.w - v1.w;
        normal = cross(e12, e13);
        float normalSq = dot(normal, normal);
        if (!finite_bits(normalSq) || normalSq < numericEps * numericEps)
            return out;
        if (!hit)
            hit = dot(normal, v1.w) >= 0.0f;

        NPCVertex v4 = npcMinkowskiSupport(a, b, normal, colliderHullRange, convexHullVertices, enlarge, true);
        if (!finite3(v4.w))
            return out;
        float delta = dot(v4.w - v3.w, normal);
        float penetrationRaw = dot(v4.w, normal);
        bool converged = delta * delta <= collideEps * collideEps * normalSq || penetrationRaw <= 0.0f
                         || phase2 == NPC_MPR_ITERATIONS;
        if (converged) {
            if (!hit)
                return out;
            float invNormal = rsqrt(normalSq);
            float3 unitNormal = normal * invNormal;
            float penetration = penetrationRaw * invNormal;
            if (!finite3(unitNormal) || !finite_bits(penetration))
                return out;

            float3 temp = cross(v1.w, e12);
            float gamma = dot(temp, unitNormal) * invNormal;
            temp = cross(e13, v1.w);
            float beta = dot(temp, unitNormal) * invNormal;
            float alpha = 1.0f - gamma - beta;
            if (!finite_bits(alpha) || !finite_bits(beta) || !finite_bits(gamma))
                return out;

            out.overlap = true;
            out.valid = true;
            out.pointA = alpha * v1.pointA + beta * v2.pointA + gamma * v3.pointA;
            out.pointB = alpha * v1.pointB + beta * v2.pointB + gamma * v3.pointB;
            out.normalAB = unitNormal;
            out.signedDistance = -penetration + enlarge;
            out.pointA -= unitNormal * (0.5f * enlarge);
            out.pointB += unitNormal * (0.5f * enlarge);
            NPCVertex feature =
                npcMinkowskiSupport(a, b, unitNormal, colliderHullRange, convexHullVertices, enlarge, true);
            out.featureA = feature.featureA;
            out.featureB = feature.featureB;
            out.valid =
                finite3(out.pointA) && finite3(out.pointB) && finite3(out.normalAB) && finite_bits(out.signedDistance);
            return out;
        }

        float3 side = cross(v4.w, v0.w);
        if (dot(side, v1.w) >= 0.0f) {
            if (dot(side, v2.w) >= 0.0f)
                v1 = v4;
            else
                v3 = v4;
        } else {
            if (dot(side, v3.w) >= 0.0f)
                v2 = v4;
            else
                v1 = v4;
        }
    }
    return out;
}

inline bool npcCorrectedMPRInAFrameIsConsistent(thread const NPCResult& result) {
    if (!result.valid || !result.overlap || !finite3(result.pointA) || !finite3(result.pointB)
        || !finite3(result.normalAB) || !finite_bits(result.signedDistance))
        return false;
    // Five portal convergence epsilons covers the accumulated float error in
    // the barycentric witness reconstruction without admitting a guessed
    // normal/distance pair. This absolute tolerance is valid only here, where
    // both corrected witnesses are still in the query's A-local frame.
    const float tolerance = 5.0e-5f;
    float normalSquared = dot(result.normalAB, result.normalAB);
    if (!finite_bits(normalSquared) || fabs(normalSquared - 1.0f) > tolerance)
        return false;
    float3 delta = result.pointB - result.pointA;
    float projectedResidual = fabs(dot(delta, result.normalAB) - result.signedDistance);
    float3 tangentResidual = delta - result.normalAB * result.signedDistance;
    return finite_bits(projectedResidual) && finite3(tangentResidual) && projectedResidual <= tolerance
           && length(tangentResidual) <= tolerance;
}

NPC_COLD NPCResult npcMPRWithEnlarge(thread const NPCShape& a,
                                   thread const NPCShape& b,
                                   device const uint2* colliderHullRange,
                                   device const float4* convexHullVertices,
                                   float enlarge) {
    NPCShape localA;
    NPCShape localB;
    float3 origin;
    float4 frameRotation;
    npcMakeAFrame(a, b, localA, localB, origin, frameRotation);
    NPCResult local = npcMPRWithEnlargeLocal(localA, localB, colliderHullRange, convexHullVertices, enlarge);
    if (local.valid && local.overlap && !npcCorrectedMPRInAFrameIsConsistent(local)) {
        // Never map an uncertified corrected witness to world space. At large
        // origins the two accepted world witnesses may quantize to the same
        // Float value, but signed distance remains the certified local value.
        local.valid = false;
    }
    return npcResultFromAFrame(local, origin, frameRotation);
}

inline NPCResult npcMPR(thread const NPCShape& a,
                        thread const NPCShape& b,
                        device const uint2* colliderHullRange,
                        device const float4* convexHullVertices) {
    return npcMPRWithEnlarge(a, b, colliderHullRange, convexHullVertices, 1.0e-4f);
}

inline bool npcCorrectedMPRIsConsistent(thread const NPCResult& result) {
    if (!result.valid || !result.overlap || !finite3(result.pointA) || !finite3(result.pointB)
        || !finite3(result.normalAB) || !finite_bits(result.signedDistance))
        return false;
    // The corrected-witness residual was already certified before mapping out
    // of the A-local query frame. Repeating that subtraction in world space
    // would make validity depend on the world's Float ULP (for example 0.0625
    // at x = 1e6), so mapped callers recheck only finite/unit invariants.
    const float tolerance = 5.0e-5f;
    float normalSquared = dot(result.normalAB, result.normalAB);
    return finite_bits(normalSquared) && fabs(normalSquared - 1.0f) <= tolerance;
}

struct NPCSimplex {
    NPCVertex vertices[4];
    float4 barycentric;
    uint mask;
};

inline float npcDeterminant(float3 a, float3 b, float3 c, float3 d) {
    return dot(b - a, cross(c - a, d - a));
}

inline void npcClosestSegment(thread const NPCSimplex& simplex,
                              int i0,
                              int i1,
                              thread float3& closest,
                              thread float4& barycentric,
                              thread uint& mask) {
    float3 a = simplex.vertices[i0].w;
    float3 b = simplex.vertices[i1].w;
    float3 edge = b - a;
    float denom = dot(edge, edge);
    bool degenerate = denom < 1.0e-8f;
    float t = -dot(a, edge) / (degenerate ? 1.0e-8f : denom);
    float lambda0 = 1.0f - t;
    float lambda1 = t;
    mask = (1u << uint(i0)) | (1u << uint(i1));
    if (lambda0 < 0.0f || degenerate) {
        lambda0 = 0.0f;
        lambda1 = 1.0f;
        mask = 1u << uint(i1);
    } else if (lambda1 < 0.0f) {
        lambda0 = 1.0f;
        lambda1 = 0.0f;
        mask = 1u << uint(i0);
    }
    barycentric = float4(0);
    barycentric[i0] = lambda0;
    barycentric[i1] = lambda1;
    closest = a * barycentric[i0] + b * barycentric[i1];
}

inline void npcClosestTriangle(thread const NPCSimplex& simplex,
                               int i0,
                               int i1,
                               int i2,
                               thread float3& closest,
                               thread float4& barycentric,
                               thread uint& mask) {
    float3 a = simplex.vertices[i0].w;
    float3 b = simplex.vertices[i1].w;
    float3 c = simplex.vertices[i2].w;
    float3 u = a - b;
    float3 w = a - c;
    float3 normal = cross(u, w);
    float denom = dot(normal, normal);
    bool degenerate = denom < 1.0e-8f;
    float inv = degenerate ? 0.0f : 1.0f / denom;
    float lambda2 = dot(cross(u, a), normal) * inv;
    float lambda1 = dot(cross(a, w), normal) * inv;
    float lambda0 = 1.0f - lambda1 - lambda2;

    float bestDistance = FLT_MAX;
    mask = 0u;
    barycentric = float4(0);
    closest = float3(0);
    if (lambda0 < 0.0f || degenerate) {
        float3 p;
        float4 bc;
        uint m;
        npcClosestSegment(simplex, i1, i2, p, bc, m);
        float d = dot(p, p);
        if (d < bestDistance) {
            bestDistance = d;
            closest = p;
            barycentric = bc;
            mask = m;
        }
    }
    if (lambda1 < 0.0f || degenerate) {
        float3 p;
        float4 bc;
        uint m;
        npcClosestSegment(simplex, i0, i2, p, bc, m);
        float d = dot(p, p);
        if (d < bestDistance) {
            bestDistance = d;
            closest = p;
            barycentric = bc;
            mask = m;
        }
    }
    if (lambda2 < 0.0f || degenerate) {
        float3 p;
        float4 bc;
        uint m;
        npcClosestSegment(simplex, i0, i1, p, bc, m);
        float d = dot(p, p);
        if (d < bestDistance) {
            closest = p;
            barycentric = bc;
            mask = m;
        }
    }
    if (mask != 0u)
        return;
    barycentric[i0] = lambda0;
    barycentric[i1] = lambda1;
    barycentric[i2] = lambda2;
    mask = (1u << uint(i0)) | (1u << uint(i1)) | (1u << uint(i2));
    closest = lambda0 * a + lambda1 * b + lambda2 * c;
}

inline void npcClosestTetrahedron(thread const NPCSimplex& simplex,
                                  thread float3& closest,
                                  thread float4& barycentric,
                                  thread uint& mask) {
    float3 v0 = simplex.vertices[0].w;
    float3 v1 = simplex.vertices[1].w;
    float3 v2 = simplex.vertices[2].w;
    float3 v3 = simplex.vertices[3].w;
    float det = npcDeterminant(v0, v1, v2, v3);
    bool degenerate = fabs(det) < 1.0e-8f;
    float inv = degenerate ? 0.0f : 1.0f / det;
    float3 zero = float3(0);
    float l0 = npcDeterminant(zero, v1, v2, v3) * inv;
    float l1 = npcDeterminant(v0, zero, v2, v3) * inv;
    float l2 = npcDeterminant(v0, v1, zero, v3) * inv;
    float l3 = 1.0f - l0 - l1 - l2;

    float bestDistance = FLT_MAX;
    mask = 0u;
    barycentric = float4(0);
    closest = zero;
    if (l0 < 0.0f || degenerate) {
        float3 p;
        float4 bc;
        uint m;
        npcClosestTriangle(simplex, 1, 2, 3, p, bc, m);
        float d = dot(p, p);
        if (d < bestDistance) {
            bestDistance = d;
            closest = p;
            barycentric = bc;
            mask = m;
        }
    }
    if (l1 < 0.0f || degenerate) {
        float3 p;
        float4 bc;
        uint m;
        npcClosestTriangle(simplex, 0, 2, 3, p, bc, m);
        float d = dot(p, p);
        if (d < bestDistance) {
            bestDistance = d;
            closest = p;
            barycentric = bc;
            mask = m;
        }
    }
    if (l2 < 0.0f || degenerate) {
        float3 p;
        float4 bc;
        uint m;
        npcClosestTriangle(simplex, 0, 1, 3, p, bc, m);
        float d = dot(p, p);
        if (d < bestDistance) {
            bestDistance = d;
            closest = p;
            barycentric = bc;
            mask = m;
        }
    }
    if (l3 < 0.0f || degenerate) {
        float3 p;
        float4 bc;
        uint m;
        npcClosestTriangle(simplex, 0, 1, 2, p, bc, m);
        float d = dot(p, p);
        if (d < bestDistance) {
            closest = p;
            barycentric = bc;
            mask = m;
        }
    }
    if (mask != 0u)
        return;
    barycentric = float4(l0, l1, l2, l3);
    mask = 15u;
    closest = zero;
}

inline void npcSimplexWitness(thread const NPCSimplex& simplex, thread float3& pointA, thread float3& pointB) {
    pointA = float3(0);
    pointB = float3(0);
    for (int i = 0; i < 4; i++) {
        if ((simplex.mask & (1u << uint(i))) == 0u)
            continue;
        pointA += simplex.vertices[i].pointA * simplex.barycentric[i];
        pointB += simplex.vertices[i].pointB * simplex.barycentric[i];
    }
}

// Newton's distance fallback after MPR rejects overlap. The duality-gap
// convergence test and simplex reduction produce accurate speculative
// witnesses without paying an EPA pass for separated pairs.
inline NPCResult npcGJKWithIterationLimitLocal(thread const NPCShape& a,
                                               thread const NPCShape& b,
                                               float maxDistance,
                                               device const uint2* colliderHullRange,
                                               device const float4* convexHullVertices,
                                               int iterationLimit) {
    float3 centerA = a.center;
    float3 centerB = b.center;
    NPCResult out;
    out.overlap = false;
    out.valid = false;
    out.pointA = centerA;
    out.pointB = centerB;
    out.normalAB = npcSafeNormalize(centerB - centerA, float3(1, 0, 0));
    out.signedDistance = FLT_MAX;
    out.featureA = 0xFFFFFFFFu;
    out.featureB = 0xFFFFFFFFu;

    NPCSimplex simplex;
    simplex.barycentric = float4(0);
    simplex.mask = 0u;
    float3 v = centerA - centerB;
    // Keep the distance solver's convergence and simplex-degeneracy
    // thresholds aligned with Newton/Jitter and the Swift reference. The
    // previous 1e-5 relative threshold was ten times stricter around
    // unit-scale geometry and could cycle between nearly degenerate simplices
    // until the bounded iteration budget expired.
    float epsilon = 1.0e-4f;
    float distSq = dot(v, v);
    float3 lastDirection = out.normalAB;
    bool converged = false;
    // Each support plane bounds the separation from below; keep the best.
    float lowerBound = -FLT_MAX;

    for (int iteration = 0; iteration < iterationLimit; iteration++) {
        if (!finite_bits(distSq))
            return out;
        if (distSq < epsilon * epsilon) {
            out.overlap = true;
            converged = true;
            break;
        }
        float3 search = -v;
        lastDirection = search;
        NPCVertex support = npcMinkowskiSupport(a, b, search, colliderHullRange, convexHullVertices);
        if (!finite3(support.w))
            return out;
        if (maxDistance > 0.0f && dot(v, support.w) > maxDistance * sqrt(distSq)) {
            converged = true;
            break;
        }
        lowerBound = max(lowerBound, dot(v, support.w) * rsqrt(max(distSq, 1.0e-30f)));
        float gap = dot(v, v - support.w);
        if (gap <= 0.0f || gap * gap < epsilon * epsilon * distSq) {
            converged = true;
            break;
        }

        bool duplicate = false;
        for (int i = 0; i < 4; i++) {
            if ((simplex.mask & (1u << uint(i))) == 0u)
                continue;
            float3 d = simplex.vertices[i].w - support.w;
            if (dot(d, d) < epsilon * epsilon) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) {
            // Like the stationary reducer case below, a retained support
            // duplicate proves numerical stalling but not separation. The
            // witness upper bound and support-plane lower bound must classify
            // the bounded contact query on the same (positive) side before a
            // finite separated result is trustworthy.
            float duplicateUpper = sqrt(max(distSq, 0.0f));
            float duplicateProjection = dot(v, support.w);
            bool duplicateSeparated = duplicateProjection > epsilon * duplicateUpper;
            // A positive support-plane bound proves separation. Report it at
            // the conservative upper distance: beyond the query band the
            // caller rejects the pair, inside it the witness stays separated.
            if (maxDistance > 0.0f && (NPC_GJK_PROVEN_SEPARATION || duplicateUpper <= maxDistance) && duplicateSeparated) {
                converged = true;
                break;
            }
            // Invalid results carry only this conservative simplex-distance
            // upper bound so the caller can size one certified MPR retry.
            out.signedDistance = duplicateUpper;
            return out;
        }

        uint previousMask = simplex.mask;
        float3 previousClosest = v;
        int indices[4];
        int useCount = 0;
        int freeSlot = 0;
        for (int i = 0; i < 4; i++) {
            if ((simplex.mask & (1u << uint(i))) != 0u)
                indices[useCount++] = i;
            else
                freeSlot = i;
        }
        indices[useCount++] = freeSlot;
        simplex.vertices[freeSlot] = support;

        float3 closest = float3(0);
        float4 barycentric = float4(0);
        uint mask = 0u;
        if (useCount == 1) {
            closest = support.w;
            barycentric[freeSlot] = 1.0f;
            mask = 1u << uint(freeSlot);
        } else if (useCount == 2) {
            npcClosestSegment(simplex, indices[0], indices[1], closest, barycentric, mask);
        } else if (useCount == 3) {
            npcClosestTriangle(simplex, indices[0], indices[1], indices[2], closest, barycentric, mask);
        } else {
            npcClosestTetrahedron(simplex, closest, barycentric, mask);
        }
        simplex.barycentric = barycentric;
        simplex.mask = mask;
        if (mask == 15u) {
            out.overlap = true;
            converged = true;
            break;
        }
        // A support point can be outside the retained simplex and therefore
        // evade the retained-vertex duplicate check. If adding that point is
        // rejected by the simplex reducer and leaves both the simplex and its
        // closest point unchanged, the deterministic query is at a fixed
        // point. This establishes numerical stalling, not separation by
        // itself. Admit only when the current witness is inside the caller's
        // positive contact threshold and the Frank-Wolfe support plane gives
        // a robustly positive lower bound. Threshold-straddling or exact
        // distance queries remain fail-closed.
        float3 closestDelta = closest - previousClosest;
        bool stationary = mask == previousMask && dot(closestDelta, closestDelta) <= 1.0e-16f;
        float upperSquared = dot(closest, closest);
        float upper = sqrt(max(upperSquared, 0.0f));
        float supportProjection = dot(previousClosest, support.w);
        bool robustlySeparated = supportProjection > epsilon * upper;
        // As for a duplicate support, a robust support-plane bound proves
        // separation; beyond the band the caller rejects the pair.
        if (stationary && maxDistance > 0.0f && (NPC_GJK_PROVEN_SEPARATION || upper <= maxDistance) && robustlySeparated) {
            v = closest;
            distSq = upperSquared;
            converged = true;
            break;
        }
        v = closest;
        distSq = dot(v, v);
    }

    // A finite last simplex is not evidence of separation. If the bounded
    // loop used its entire budget without one of the explicit convergence
    // conditions above, return invalid so callers fail the frame closed.
    // A cycling query whose best support plane still bounds the separation
    // robustly above zero is separated; report it at the upper distance.
    if (NPC_GJK_PROVEN_SEPARATION && !converged && maxDistance > 0.0f && lowerBound > epsilon * sqrt(max(distSq, 0.0f)))
        converged = true;
    if (!converged) {
        // Preserve the conservative simplex-distance upper bound for the
        // caller's bounded retry; all witness fields remain invalid.
        out.signedDistance = sqrt(max(distSq, 0.0f));
        return out;
    }

    if (simplex.mask != 0u) {
        npcSimplexWitness(simplex, out.pointA, out.pointB);
    } else {
        NPCVertex seed = npcMinkowskiSupport(a, b, out.normalAB, colliderHullRange, convexHullVertices);
        out.pointA = seed.pointA;
        out.pointB = seed.pointB;
    }
    float3 delta = out.pointB - out.pointA;
    float distanceSq = dot(delta, delta);
    if (distanceSq > epsilon * epsilon) {
        out.signedDistance = sqrt(distanceSq);
        out.normalAB = delta / out.signedDistance;
    } else {
        float fallbackSq = dot(lastDirection, lastDirection);
        out.signedDistance = sqrt(max(distSq, 0.0f));
        float3 localNormal = fallbackSq > 1.0e-20f ? lastDirection * rsqrt(fallbackSq) : float3(1, 0, 0);
        out.normalAB = localNormal;
    }
    NPCVertex feature = npcMinkowskiSupport(a, b, out.normalAB, colliderHullRange, convexHullVertices);
    out.featureA = feature.featureA;
    out.featureB = feature.featureB;
    out.valid = finite3(out.pointA) && finite3(out.pointB) && finite3(out.normalAB) && finite_bits(out.signedDistance);
    return out;
}

inline NPCResult npcGJKWithIterationLimit(thread const NPCShape& a,
                                          thread const NPCShape& b,
                                          float maxDistance,
                                          device const uint2* colliderHullRange,
                                          device const float4* convexHullVertices,
                                          int iterationLimit) {
    NPCShape localA;
    NPCShape localB;
    float3 origin;
    float4 frameRotation;
    npcMakeAFrame(a, b, localA, localB, origin, frameRotation);
    NPCResult local = npcGJKWithIterationLimitLocal(localA, localB, maxDistance, colliderHullRange, convexHullVertices,
                                                    iterationLimit);
    return npcResultFromAFrame(local, origin, frameRotation);
}

inline NPCResult npcGJK(thread const NPCShape& a,
                        thread const NPCShape& b,
                        float maxDistance,
                        device const uint2* colliderHullRange,
                        device const float4* convexHullVertices) {
    return npcGJKWithIterationLimit(a, b, maxDistance, colliderHullRange, convexHullVertices, NPC_GJK_ITERATIONS);
}

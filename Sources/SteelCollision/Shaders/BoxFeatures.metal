// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-FileCopyrightText: Copyright (c) 2025 Chris Giles
// SPDX-License-Identifier: Apache-2.0 AND MIT

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Oriented-box features for the analytic narrow phase: separating-axis tests
// with a speculative band, reference-face clipping, supporting edges and
// segment closest points. The box-box algorithm is an altered port of
// avbd-demo3d's collide.cpp (MIT; see THIRD_PARTY_NOTICES.md).
// ============================================================================

// A box face starts with four vertices; clipping by the four reference-face
// side planes adds at most one vertex per plane.
#define NP_MAX_POLY 8
#define SAT_EPS 1.0e-6f
#define PLANE_EPS 1.0e-5f
#define MERGE_DIST_SQ 1.0e-6f

struct NPBox {
    float3 center;
    float3 half3_;
    float3 ax0, ax1, ax2;
};

inline float3 npAxis(thread const NPBox& b, int i) {
    return i == 0 ? b.ax0 : (i == 1 ? b.ax1 : b.ax2);
}
inline float npHalf(thread const NPBox& b, int i) {
    return i == 0 ? b.half3_.x : (i == 1 ? b.half3_.y : b.half3_.z);
}

inline float3 npSupport(thread const NPBox& box, float3 dir) {
    float sx = dot(dir, box.ax0) >= 0.0f ? 1.0f : -1.0f;
    float sy = dot(dir, box.ax1) >= 0.0f ? 1.0f : -1.0f;
    float sz = dot(dir, box.ax2) >= 0.0f ? 1.0f : -1.0f;
    return box.center + box.ax0 * (box.half3_.x * sx) + box.ax1 * (box.half3_.y * sy) + box.ax2 * (box.half3_.z * sz);
}

struct NPAxisBest {
    int type; // 0 faceA, 1 faceB, 2 edge
    int indexA;
    int indexB;
    float separation;
    float3 normalAB;
    bool valid;
};

inline bool npTestAxis(thread const NPBox& A,
                       thread const NPBox& B,
                       float3 delta,
                       float3 axis,
                       int type,
                       int ia,
                       int ib,
                       float3 relVel,
                       float speculativeCap,
                       thread const CollisionParams& P,
                       thread NPAxisBest& best) {
    float lenSq = dot(axis, axis);
    if (lenSq < SAT_EPS)
        return true;

    float3 n = axis * rsqrt(lenSq);
    if (dot(n, delta) < 0.0f)
        n = -n;

    float distance = fabs(dot(delta, n));
    float rA = A.half3_.x * fabs(dot(n, A.ax0)) + A.half3_.y * fabs(dot(n, A.ax1)) + A.half3_.z * fabs(dot(n, A.ax2));
    float rB = B.half3_.x * fabs(dot(n, B.ax0)) + B.half3_.y * fabs(dot(n, B.ax1)) + B.half3_.z * fabs(dot(n, B.ax2));

    float separation = distance - (rA + rB);
    float approach = max(0.0f, -dot(relVel, n));
    // The resting detection band applies to box SAT too. Without it, a
    // rounding-sized positive gap drops a load-bearing manifold for a frame.
    float allowed = P.queryMargin + min(approach * P.dt, speculativeCap);
    if (separation > allowed)
        return false;

    // At a corner, several SAT gaps can tie to floating-point precision.
    // The gap is their maximum, so its directional derivative is the largest
    // separating speed among the tied axes. Choosing an arbitrary closing
    // side face instead creates an invisible wall at a coplanar floor seam.
    float tie = 8.0f * FLT_EPSILON * max(distance + rA + rB, 1e-3f);
    bool wider = separation > best.separation + tie;
    bool leaving =
        best.valid && fabs(separation - best.separation) <= tie && dot(relVel, n) > dot(relVel, best.normalAB);
    if (!best.valid || wider || leaving) {
        best.valid = true;
        best.type = type;
        best.indexA = ia;
        best.indexB = ib;
        best.separation = separation;
        best.normalAB = n;
    }
    return true;
}

inline float npSpeculativeCap(float radiusA, float radiusB, float contactMargin) {
    float r = min(fabs(radiusA), fabs(radiusB));
    return min(0.25f, max(4.0f * contactMargin, 3.0f * r));
}

inline float npDetectMargin(float3 n, float3 relVel, thread const CollisionParams& P, float radiusA, float radiusB) {
    float approach = max(0.0f, -dot(relVel, n));
    float allowed = min(approach * P.dt, npSpeculativeCap(radiusA, radiusB, P.collisionMargin));
    return P.collisionMargin + allowed;
}

inline void npFaceAxes(
    thread const NPBox& box, int axisIndex, thread float3& u, thread float3& v, thread float& eu, thread float& ev) {
    if (axisIndex == 0) {
        u = box.ax1;
        v = box.ax2;
        eu = box.half3_.y;
        ev = box.half3_.z;
    } else if (axisIndex == 1) {
        u = box.ax0;
        v = box.ax2;
        eu = box.half3_.x;
        ev = box.half3_.z;
    } else {
        u = box.ax0;
        v = box.ax1;
        eu = box.half3_.x;
        ev = box.half3_.y;
    }
}

inline int npClip(thread float3* inV, int inCount, float3 n, float offset, thread float3* outV) {
    if (inCount <= 0)
        return 0;
    int outCount = 0;
    float3 a = inV[inCount - 1];
    float da = dot(n, a) - offset;
    for (int i = 0; i < inCount; i++) {
        float3 b = inV[i];
        float db = dot(n, b) - offset;
        bool aIn = da <= PLANE_EPS;
        bool bIn = db <= PLANE_EPS;
        if (aIn != bIn) {
            float t = 0.0f;
            float denom = da - db;
            if (fabs(denom) > SAT_EPS)
                t = clamp(da / denom, 0.0f, 1.0f);
            if (outCount < NP_MAX_POLY)
                outV[outCount++] = a + (b - a) * t;
        }
        if (bIn && outCount < NP_MAX_POLY)
            outV[outCount++] = b;
        a = b;
        da = db;
    }
    return outCount;
}

inline void npSupportEdge(thread const NPBox& box, int axisIndex, float3 dir, thread float3& eA, thread float3& eB) {
    int a1 = (axisIndex + 1) % 3;
    int a2 = (axisIndex + 2) % 3;
    float s1 = dot(dir, npAxis(box, a1)) >= 0.0f ? 1.0f : -1.0f;
    float s2 = dot(dir, npAxis(box, a2)) >= 0.0f ? 1.0f : -1.0f;
    float3 c = box.center + npAxis(box, a1) * (npHalf(box, a1) * s1) + npAxis(box, a2) * (npHalf(box, a2) * s2);
    eA = c - npAxis(box, axisIndex) * npHalf(box, axisIndex);
    eB = c + npAxis(box, axisIndex) * npHalf(box, axisIndex);
}

inline void npClosestSegSeg(float3 p0, float3 p1, float3 q0, float3 q1, thread float3& c0, thread float3& c1) {
    float3 d1 = p1 - p0;
    float3 d2 = q1 - q0;
    float3 r = p0 - q0;
    float a = dot(d1, d1);
    float e = dot(d2, d2);
    float f = dot(d2, r);
    float s = 0.0f, t = 0.0f;

    if (a <= 1e-20f && e <= 1e-20f) {
        c0 = p0;
        c1 = q0;
        return;
    }
    if (a <= 1e-20f) {
        t = clamp(f / e, 0.0f, 1.0f);
    } else {
        float c = dot(d1, r);
        if (e <= 1e-20f) {
            s = clamp(-c / a, 0.0f, 1.0f);
        } else {
            float b = dot(d1, d2);
            // Scale-free parallel test: the determinant has units length^4.
            // Cross products also avoid cancellation for nearly parallel rods.
            float3 normal = cross(d1, d2);
            float denom = dot(normal, normal);
            if (denom > 1e-12f * a * e)
                s = clamp(dot(cross(d2, r), normal) / denom, 0.0f, 1.0f);
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }
    c0 = p0 + d1 * s;
    c1 = q0 + d2 * t;
}

// Local contact scratch (feature key + world points)
struct NPContact {
    float3 xA;
    float3 xB;
    uint feature;
};

inline bool npAddContact(
    thread NPContact* contacts, thread int& count, thread float3* midpoints, float3 xA, float3 xB, uint feature) {
    float3 mid = (xA + xB) * 0.5f;
    for (int i = 0; i < count; i++) {
        if (distance_squared(mid, midpoints[i]) < MERGE_DIST_SQ)
            return false;
    }
    if (count >= MAX_CONTACTS)
        return false;
    contacts[count].xA = xA;
    contacts[count].xB = xB;
    contacts[count].feature = feature;
    midpoints[count] = mid;
    count++;
    return true;
}

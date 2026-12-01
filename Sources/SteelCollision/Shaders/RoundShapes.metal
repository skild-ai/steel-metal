// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Round-shape helpers: segment closest points (capsules) and the torus frame,
// spine projection and hit record (implicit surface, alternating projection).
// ============================================================================

inline float3 npClosestOnSegment(float3 p, float3 a, float3 b) {
    float3 ab = b - a;
    float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-12f), 0.0f, 1.0f);
    return a + ab * t;
}

struct TorusFrame {
    float3 center; // world
    float3 axis;   // world (unit)
    float3 u, v;   // spine plane basis
    float R, r;
};

inline TorusFrame torusFrame(float3 pos, float4 q, float R, float r) {
    TorusFrame t;
    t.center = pos;
    t.axis = q_rotate(q, float3(0, 0, 1));
    t.u = abs(t.axis.x) > abs(t.axis.z) ? float3(-t.axis.y, t.axis.x, 0) : float3(0, -t.axis.z, t.axis.y);
    t.u = normalize(t.u);
    t.v = cross(t.axis, t.u);
    t.R = R;
    t.r = r;
    return t;
}

inline float3 torusProjSpine(TorusFrame t, float3 p) {
    float3 d = p - t.center;
    d -= t.axis * dot(t.axis, d);
    float l = length(d);
    return l < 1e-6f ? t.center + t.u * t.R : t.center + d / l * t.R;
}

// One torus contact sample.
struct TorusHit {
    float3 xT;        // point on torus surface
    float3 xO;        // point on other shape
    float3 n;         // other -> torus
    float separation; // signed surface gap (negative = penetration)
    uint feature;
};

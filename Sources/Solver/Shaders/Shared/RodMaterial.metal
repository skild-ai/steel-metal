// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Exact discrete elastic rod material math (Newton `newton/_src/solvers/steel/rod.py`),
// mirrored verbatim from `SteelRodMaterial.swift`.
// Included inside `Solver.metal` after `qrot`/`qmul`/`qconj` are defined.

#ifndef STEEL_ROD_MATERIAL_METAL
#define STEEL_ROD_MATERIAL_METAL

#include <metal_stdlib>
using namespace metal;

inline float3 rod_qrot(float4 q, float3 v) {
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

struct RodAngularMeasure {
    float3 alpha;      // (bend_x, bend_y, twist)
    float3 JwRow0;     // d(bend_x) / d(phi)
    float3 JwRow1;     // d(bend_y) / d(phi)
    float3 JwRow2;     // d(twist)  / d(phi)
};

inline RodAngularMeasure rod_angular_measure(float4 q) {
    float3 t = rod_qrot(q, float3(0.0f, 0.0f, 1.0f));
    // 1 + t.z = 2 (w^2 + z^2): retains precision near a 180 deg fold.
    float denom = 2.0f * (q.w * q.w + q.z * q.z);
    float3 cr = float3(-t.y, t.x, 0.0f);
    float c = length(cr);
    float3 dCross0 = float3(t.z, 0.0f, -t.x);
    float3 dCross1 = float3(0.0f, t.z, -t.y);

    float3 bend;
    float3 dBend0, dBend1;
    if (denom > 1.0e-12f && 2.0f * c <= 20.0f * denom) {
        float invDenom = 1.0f / denom;
        bend = (2.0f * invDenom) * cr;
        dBend0 = (2.0f * invDenom) * dCross0 + (bend.x * invDenom) * cr;
        dBend1 = (2.0f * invDenom) * dCross1 + (bend.y * invDenom) * cr;
    } else {
        float3 unit = (c > 1.0e-12f) ? (cr / c) : float3(1.0f, 0.0f, 0.0f);
        bend = 20.0f * unit;
        float gain = 20.0f / max(c, 1.0e-3f);
        float p00 = 1.0f - unit.x * unit.x;
        float p01 = -unit.x * unit.y;
        float p11 = 1.0f - unit.y * unit.y;
        dBend0 = gain * (p00 * dCross0 + p01 * dCross1);
        dBend1 = gain * (p01 * dCross0 + p11 * dCross1);
    }

    float twist;
    float3 twistRow;
    if (denom > 1.0e-12f) {
        twist = atan2(2.0f * q.z * q.w, q.w * q.w - q.z * q.z);
        twistRow = float3(t.x / denom, t.y / denom, 1.0f);
    } else {
        float3 normal = rod_qrot(q, float3(1.0f, 0.0f, 0.0f));
        twist = atan2(-normal.y, normal.x);
        twistRow = t;
    }

    RodAngularMeasure out;
    out.alpha = float3(bend.x, bend.y, twist);
    out.JwRow0 = dBend0;
    out.JwRow1 = dBend1;
    out.JwRow2 = twistRow;
    return out;
}

inline float3 rod_angle_delta(float3 a, float3 b) {
    float3 d = a - b;
    d.z = atan2(sin(d.z), cos(d.z));
    return d;
}

inline float rod_advance_dahl_stress(float previous, float increment, float envelope, float decay) {
    float dir = increment > 0.0f ? 1.0f : (increment < 0.0f ? -1.0f : 0.0f);
    float x = fabs(increment) / decay;
    float frac = (x < 1.0e-3f) ? (x * (1.0f - 0.5f * x)) : (1.0f - exp(-x));
    return previous + (dir * envelope - previous) * frac;
}

inline float2 rod_dahl_terms(float prevStress, float delta, float limit, float decay, float k, float rate) {
    float bound = limit * k;
    if (bound <= 0.0f || decay <= 0.0f)
        return float2(0.0f);
    float stress = rod_advance_dahl_stress(prevStress, delta, bound, decay);
    float loaded = (rate != 0.0f) ? ((rate > 0.0f ? 1.0f : -1.0f) * stress) : fabs(stress);
    return float2(stress, max(0.0f, (bound - loaded) / decay));
}

inline float4 rod_rotation_increment(float3 w, float dt) {
    float halfDt = 0.5f * dt;
    float mag = length(w);
    if (mag * dt < 1.0e-4f)
        return normalize(float4(w * halfDt, 1.0f));
    float angle = mag * dt;
    float3 axis = w / mag;
    return float4(axis * sin(0.5f * angle), cos(0.5f * angle));
}

inline float3 rod_rotation_displacement(float4 q, float3 arm) {
    float3 u = q.xyz;
    return 2.0f * cross(u, q.w * arm + cross(u, arm));
}

#endif // STEEL_ROD_MATERIAL_METAL

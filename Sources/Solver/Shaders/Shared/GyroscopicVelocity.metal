// SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
// SPDX-License-Identifier: Apache-2.0
// Port of SolverSteel's _gyroscopic_velocity in newton/_src/solvers/steel/kernels.py.
#include <metal_stdlib>
using namespace metal;

static inline float3x3 steel_gyro_skew(float3 r) {
    return float3x3(float3(0, r.z, -r.y), float3(-r.z, 0, r.x), float3(r.y, -r.x, 0));
}

static inline float3x3 steel_gyro_inverse(float3x3 m) {
    const float3 a = m[0], b = m[1], c = m[2];
    const float3 r0 = cross(b, c), r1 = cross(c, a), r2 = cross(a, b);
    return transpose(float3x3(r0, r1, r2)) * (1.0f / dot(a, r0));
}

static inline uint steel_gyro_steps(float3x3 a, float3x3 inv, float3 u0, float dt) {
    const float speed = sqrt(max(dot(u0, a * u0) * (inv[0][0] + inv[1][1] + inv[2][2]), 0.0f));
    return uint(clamp(ceil(2.0f * abs(dt) * speed), 1.0f, 32.0f));
}

static inline float3 steel_gyro_step(float3x3 a, float3x3 moment, float3 u, float h) {
    float3 w = u;
    const float energy = dot(u, a * u);
    for (uint it = 0; it < 8u; it++) {
        const float3x3 S = (0.5f * h) * steel_gyro_skew(moment * (0.5f * (u + w)));
        const float3 c = steel_gyro_inverse(a - S) * ((a + S) * u);
        const float3 d = c - w;
        w = c;
        if (dot(d, a * d) <= 1e-12f * energy) {
            break;
        }
    }
    return w;
}

// Steel's gyroscopic update of a free body: energy-preserving Cayley microsteps
// (A - S) w = (A + S) u in the body frame, where u carries the external torque.
static inline float3 steel_gyroscopic_velocity(float3x3 physical, float3x3 effective, float3 u0, float dt) {
    const float scale = 1.0f / max(effective[0][0], max(effective[1][1], effective[2][2]));
    const float3x3 a = effective * scale, moment = physical * scale;
    const float3x3 inv = steel_gyro_inverse(a);
    const uint steps = steel_gyro_steps(a, inv, u0, dt);
    const float h = dt / float(steps);
    float3 w = u0;
    for (uint m = 0; m < steps; m++)
        w = steel_gyro_step(a, moment, w, h);
    return w;
}

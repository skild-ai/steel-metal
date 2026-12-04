// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// One record per independent rigid drift. All angular quantities are expressed
// in the input free joint's left tangent frame, including when Xp and Xc rotate.
inline float3 drift_inertia(float4 frame, float3 diagonal, float3 x) {
    return rigid_drift::qrot(frame, diagonal * rigid_drift::qrot(rigid_drift::qconj(frame), x));
}

kernel void capture_rigid_drift(constant Config& c [[buffer(0)]],
                                device const uint4* ids [[buffer(1)]],
                                device const Pose* poses [[buffer(2)]],
                                device const Pose* xp [[buffer(3)]],
                                device const Pose* xc [[buffer(4)]],
                                device const float4* com [[buffer(5)]],
                                device const float4* principal [[buffer(6)]],
                                device const float* dofParams [[buffer(7)]],
                                device const float* positionVelocity [[buffer(8)]],
                                device const float* terminalVelocity [[buffer(9)]],
                                device float4* output [[buffer(10)]],
                                device float4* active [[buffer(11)]],
                                uint id [[thread_position_in_grid]]) {
    if (id >= c.worlds * c.rigidRotations)
        return;
    uint4 entry = ids[id];
    if (!entry.w) {
        output[id * 16] = float4(-1, 0, 0, 0);
        return;
    }
    uint joint = entry.x, body = entry.y, d = entry.z;
    float4 initial = normalize(rigid_drift::qmul(rigid_drift::qconj(xp[joint].q), poses[body].q));
    float3 inertia = principal[body].xyz + dofParams[d];
    float3 u(positionVelocity[d], positionVelocity[d + 1], positionVelocity[d + 2]);
    float3 v(terminalVelocity[d], terminalVelocity[d + 1], terminalVelocity[d + 2]);
    float damp = c.hasBodyDamping ? max(0.f, 1 - c.dt * max(0.f, com[c.worlds * c.bodies + body].x)) : 1.f;
    v *= damp;
    float3x3 bodyDerivative;
    float4 delta =
        rigid_drift::drift<true>(inertia, rigid_drift::qrot(rigid_drift::qconj(initial), u), c.dt, bodyDerivative);
    float4 final = normalize(rigid_drift::qmul(initial, delta));
    float3 momentum = drift_inertia(initial, inertia, v);
    float3 omega = drift_inertia(final, 1 / inertia, momentum);
    float3 lever = com[body].xyz - xc[joint].p.xyz;
    float3 oldArm = rigid_drift::qrot(initial, lever), newArm = rigid_drift::qrot(final, lever);
    float3x3 A;
    for (uint k = 0; k < 3; k++) {
        float3 axis = 0;
        axis[k] = 1;
        A[k] = rigid_drift::qrot(initial, bodyDerivative * rigid_drift::qrot(rigid_drift::qconj(initial), axis));
    }
    device float4* record = output + id * 16;
    record[0] = float4(float(d % N), 0, 0, 0);
    for (uint k = 0; k < 3; k++) {
        float3 axis = 0;
        axis[k] = 1;
        float3 qFromQ = axis + A * cross(u, axis);
        float3 pFromQ = cross(axis, momentum) - drift_inertia(initial, inertia, cross(axis, v));
        float3 vFromQ = cross(qFromQ, omega) + drift_inertia(final, 1 / inertia, pFromQ - cross(qFromQ, momentum));
        float3 vFromU = cross(A[k], omega) - drift_inertia(final, 1 / inertia, cross(A[k], momentum));
        float3 vFromV = drift_inertia(final, 1 / inertia, drift_inertia(initial, inertia, damp * axis));
        // These axes use the recorded drift columns instead of the exponential map.
        active[d + k].w = copysign(float(8 + k), active[d + k].w);
        record[1 + 5 * k] = float4(qFromQ, oldArm[k]);
        record[2 + 5 * k] = float4(vFromQ, newArm[k]);
        record[3 + 5 * k] = float4(A[k], 0);
        record[4 + 5 * k] = float4(vFromU, 0);
        record[5 + 5 * k] = float4(vFromV, 0);
    }
}

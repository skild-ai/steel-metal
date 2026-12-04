// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Used by the production isolated-body integrator and its derivative.
// Include Shared/GyroscopicVelocity first for the 3x3 skew and inverse.
namespace rigid_drift {
inline float3 qrot(float4 q, float3 v) {
    float3 u = q.xyz;
    return 2.0f * dot(u, v) * u + (q.w * q.w - dot(u, u)) * v + 2.0f * q.w * cross(u, v);
}
inline float4 qmul(float4 a, float4 b) {
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}
inline float4 qconj(float4 q) {
    return float4(-q.xyz, q.w);
}
template <bool Differentiate>
inline float4 drift(float3 physical, float3 velocity, float dt, thread float3x3& rotationDerivative) {
    if (Differentiate)
        rotationDerivative = float3x3(dt);
    if (all(velocity == float3(0)))
        return float4(0, 0, 0, 1);
    float3 inertia = physical / max(max(physical.x, physical.y), physical.z), inverse = 1 / inertia;
    float3 initialMomentum = inertia * velocity;
    float speedBound = sqrt(max(dot(initialMomentum, velocity) * (inverse.x + inverse.y + inverse.z), 0.0f));
    float intervals = ceil(dt * speedBound * 2);
    if (!isfinite(intervals) || intervals > 128)
        return float4(NAN);
    uint count = max(uint(intervals), 1u);
    float h = dt / float(count);
    float4 rotation = float4(0, 0, 0, 1);
    if (Differentiate)
        rotationDerivative = float3x3(0);
    for (uint interval = 0; interval < count; ++interval) {
        float3 m0 = qrot(qconj(rotation), initialMomentum), m = m0, midpoint = m0;
        bool converged = false;
        float tolerance = 2e-7f * max(length(m0), 1e-6f);
        for (uint iteration = 0; iteration < 12; ++iteration) {
            midpoint = (m0 + m) * 0.5f;
            float3 omega = inverse * midpoint;
            float3 residual = m - m0 - h * cross(midpoint, omega);
            if (length(residual) <= tolerance) {
                converged = true;
                break;
            }
            float3x3 crossM = steel_gyro_skew(midpoint);
            float3x3 derivative = (-1.0f) * steel_gyro_skew(omega)
                                  + float3x3(crossM[0] * inverse.x, crossM[1] * inverse.y, crossM[2] * inverse.z);
            float3x3 jacobian = float3x3(1) - (h * 0.5f) * derivative;
            float3 a = jacobian[0], b = jacobian[1], c = jacobian[2];
            float determinant = dot(a, cross(b, c));
            float3 correction =
                float3(dot(residual, cross(b, c)), dot(a, cross(residual, c)), dot(a, cross(b, residual)))
                / determinant;
            if (!all(isfinite(correction)))
                return float4(NAN);
            m -= correction;
        }
        if (!converged)
            return float4(NAN);
        float4 delta = normalize(float4((h * 0.5f) * (inverse * midpoint), 1));
        if (Differentiate) {
            // m_mid = m0 + h/2 (m_mid x I^-1 m_mid). The same 3x3
            // midpoint Jacobian maps a perturbation of m0 to one of m_mid.
            float3 omega = inverse * midpoint;
            float3x3 crossM = steel_gyro_skew(midpoint);
            float3x3 dSpin = -1.f * steel_gyro_skew(omega)
                             + float3x3(crossM[0] * inverse.x, crossM[1] * inverse.y, crossM[2] * inverse.z);
            float3x3 solveMidpoint = steel_gyro_inverse(float3x3(1) - h * 0.5f * dSpin);
            float3 u = h * 0.5f * omega;
            for (int k = 0; k < 3; ++k) {
                float3 dMomentum = 0;
                dMomentum[k] = inertia[k];
                float3 dm0 = qrot(qconj(rotation), dMomentum - cross(rotationDerivative[k], initialMomentum));
                float3 du = h * 0.5f * inverse * (solveMidpoint * dm0);
                float3 dAngle = 2 * (du + cross(u, du)) / (1 + dot(u, u));
                rotationDerivative[k] += qrot(rotation, dAngle);
            }
        }
        rotation = normalize(qmul(rotation, delta));
    }
    return rotation;
}
} // namespace rigid_drift

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

#include <metal_stdlib>
using namespace metal;
constant int N = BACKWARD_DOFS;
struct Config {
    uint worlds, bodies;
};
struct Pose {
    float4 p, q;
};

// Cache the differential of inverse dynamics at the contact-free acceleration.
// A direction is either a generalized pose tangent or an incoming velocity.
struct FreeParameters {
    float4 gravity; // w selects per-articulation gravity
    uint totalDofs, wrenches;
};
struct FreeLink {
    int parent, child, type, dof;
};

struct MotionDual {
    float3 x, d;
};
inline MotionDual operator+(MotionDual a, MotionDual b) {
    return {a.x + b.x, a.d + b.d};
}
inline MotionDual operator-(MotionDual a, MotionDual b) {
    return {a.x - b.x, a.d - b.d};
}
inline MotionDual operator*(float k, MotionDual a) {
    return {k * a.x, k * a.d};
}
inline MotionDual mcross(MotionDual a, MotionDual b) {
    return {cross(a.x, b.x), cross(a.d, b.x) + cross(a.x, b.d)};
}
inline float mdot(MotionDual a, MotionDual b) {
    return dot(a.d, b.x) + dot(a.x, b.d);
}
inline float3 frotate(float4 q, float3 x) {
    return x + 2 * cross(q.xyz, cross(q.xyz, x) + q.w * x);
}
inline MotionDual moving_vector(float3 x, float3 theta) {
    return {x, cross(theta, x)};
}
inline float3 apply_inertia(float4 r, float3 principal, float3 x) {
    return frotate(r, principal * frotate(float4(-r.xyz, r.w), x));
}
inline MotionDual inertia_dual(float4 r, float3 principal, float3 theta, MotionDual x) {
    float3 y = apply_inertia(r, principal, x.x);
    return {y, cross(theta, y) + apply_inertia(r, principal, x.d - cross(theta, x.x))};
}
// Ball rates use the parent joint frame. For a D6 the linear axes precede
// an ordered product of rotations: each angular axis sees all prior angles.
inline int general_count(FreeLink t) {
    return t.type == 4 ? 3 : t.type / 128;
}
inline int general_linear(FreeLink t) {
    return t.type == 4 ? 0 : (t.type / 16) % 8;
}
inline void general_motion(FreeLink t,
                           int w,
                           int dq,
                           int dv,
                           float3 parentTheta,
                           device const packed_float3* S,
                           device const float* vel,
                           device const float* acceleration,
                           thread float3& theta,
                           thread float3& shift,
                           thread MotionDual& ja,
                           thread MotionDual& slide,
                           thread MotionDual& angularAcc,
                           thread MotionDual& slideAcc) {
    for (int k = 0; k < general_count(t); k++) {
        int d = t.dof + k, i = w * N + d;
        bool angular = k >= general_linear(t);
        MotionDual axis = moving_vector(S[2 * i + int(angular)], t.type == 4 ? parentTheta : theta);
        MotionDual rate = vel[i] * axis;
        if (dv == d)
            rate.d += axis.x;
        if (angular) {
            if (t.type != 4)
                angularAcc = angularAcc + mcross(ja, rate);
            ja = ja + rate;
            if (acceleration)
                angularAcc = angularAcc + acceleration[i] * axis;
            if (dq == d)
                theta += axis.x;
        } else {
            slide = slide + rate;
            if (acceleration)
                slideAcc = slideAcc + acceleration[i] * axis;
            if (dq == d)
                shift += axis.x;
        }
    }
}

struct LinkMotion {
    float3 theta;
    MotionDual w, angular, linear, force, moment, arm, separation, axis;
};

kernel void free_inverse_differential(constant Config& c [[buffer(0)]],
                                      device const FreeLink* tree [[buffer(1)]],
                                      device const Pose* poses [[buffer(2)]],
                                      device const float4* comWorld [[buffer(3)]],
                                      device const Pose* xc [[buffer(4)]],
                                      device const float4* com [[buffer(5)]],
                                      device const float* mass [[buffer(6)]],
                                      device const float4* principal [[buffer(7)]],
                                      device const packed_float3* S [[buffer(8)]],
                                      device const float* vel [[buffer(9)]],
                                      device const float* acceleration [[buffer(10)]],
                                      device const float* controls [[buffer(11)]],
                                      constant FreeParameters& p [[buffer(12)]],
                                      device const float4* gravity [[buffer(13)]],
                                      device const int* jointArt [[buffer(14)]],
                                      device float* columns [[buffer(15)]],
                                      device const float* dofParams [[buffer(16)]],
                                      uint id [[thread_position_in_grid]]) {
    const uint w = id / (2 * N), col = id % (2 * N);
    if (w >= c.worlds)
        return;
    const int dq = col < N ? int(col) : -1, dv = int(col) - N;
    const int first = w * BACKWARD_JOINTS;
    device float* result = columns + id * N;
    LinkMotion b[BACKWARD_JOINTS];
    const MotionDual zero = {float3(0), float3(0)};
    for (int j = 0; j < BACKWARD_JOINTS; ++j) {
        FreeLink t = tree[j];
        int body = w * c.bodies + t.child, d = t.dof, base = w * N + d;
        int parent = t.parent;
        float3 thetaP = parent < 0 ? float3(0) : b[parent].theta;
        MotionDual wp = parent < 0 ? zero : b[parent].w;
        MotionDual alphaP = parent < 0 ? zero : b[parent].angular;
        MotionDual aP = parent < 0 ? zero : b[parent].linear;
        MotionDual ja = zero, angularAcc = zero, slide = zero, slideAcc = zero;
        float3 theta = thetaP, shift = 0;
        MotionDual axis = zero;
        if (t.type == 3) {
            for (int k = 0; k < 3; ++k) {
                float3 lin = S[2 * (base + k)], ang = S[2 * (base + 3 + k) + 1];
                if (dq == d + 3 + k)
                    theta += ang;
                ja.x += ang * vel[base + 3 + k];
                if (dv == d + 3 + k)
                    ja.d += ang;
                angularAcc.x += ang * acceleration[base + 3 + k];
                aP.x += lin * acceleration[base + k];
            }
        } else if (t.type >= 4) {
            general_motion(t, w, dq, dv, thetaP, S, vel, acceleration, theta, shift, ja, slide, angularAcc, slideAcc);
        } else if (t.type == 1 || t.type == 0) {
            axis = moving_vector(S[2 * base + (t.type == 1)], thetaP);
            MotionDual rate = vel[base] * axis;
            if (dv == d)
                rate.d += axis.x;
            if (t.type == 1) {
                if (dq == d)
                    theta += axis.x;
                ja = rate;
                angularAcc = acceleration[base] * axis;
            } else {
                slide = rate;
                slideAcc = acceleration[base] * axis;
            }
        }
        float4 rot = poses[body].q;
        MotionDual arm = moving_vector(frotate(rot, com[body].xyz - xc[first + j].p.xyz), theta);
        MotionDual sep = zero;
        if (t.type != 3) {
            float3 r = comWorld[body].xyz - (parent < 0 ? float3(0) : comWorld[w * c.bodies + tree[parent].child].xyz);
            sep = {r, cross(thetaP, r - arm.x) + arm.d + shift};
            if (t.type == 0 && dq == d)
                sep.d += axis.x;
        }
        MotionDual wBody = wp + ja, alpha = alphaP + angularAcc + mcross(wp, ja);
        MotionDual rel = slide + mcross(ja, arm);
        MotionDual ac = aP + mcross(alphaP, sep) + mcross(wp, mcross(wp, sep)) + 2 * mcross(wp, rel)
                        + mcross(angularAcc, arm) + mcross(ja, mcross(ja, arm)) + slideAcc;
        if (t.type == 3)
            ac = aP; // free coordinates use the root COM velocity
        // An isolated asymmetric root cancels the explicit gyro torque and
        // applies a Cayley correction. steel_gyro_kick_pull differentiates its
        // angular mass and transport together, including the torque kick.
        bool singleFree = t.type == 3 && (j + 1 == BACKWARD_JOINTS || jointArt[first + j + 1] != jointArt[first + j]);
        MotionDual moment = zero;
        if (!singleFree || com[body].w != 0 || all(principal[body].xyz == principal[body].xxx)) {
            MotionDual momentum = inertia_dual(rot, principal[body].xyz, theta, wBody);
            moment = inertia_dual(rot, principal[body].xyz, theta, alpha) + mcross(wBody, momentum);
        }
        MotionDual force = mass[body] * ac;
        float3 g = p.gravity.w != 0 ? gravity[jointArt[first + j]].xyz : p.gravity.xyz;
        force.x -= mass[body] * principal[body].w * g;
        if (p.wrenches) {
            device const packed_float3* wrench = (device const packed_float3*)(controls + 3 * p.totalDofs);
            force.x -= float3(wrench[2 * body]);
            moment.x -= float3(wrench[2 * body + 1]);
        }
        b[j] = {theta, wBody, alpha, ac, force, moment, arm, sep, axis};
    }
    for (int j = BACKWARD_JOINTS - 1; j >= 0; --j) {
        FreeLink t = tree[j];
        LinkMotion s = b[j];
        int d = t.dof;
        if (t.type == 3) {
            for (int k = 0; k < 3; ++k) {
                result[d + k] = dot(float3(S[2 * (w * N + d + k)]), s.force.d);
                result[d + 3 + k] = dot(float3(S[2 * (w * N + d + 3 + k) + 1]), s.moment.d);
            }
        } else if (t.type >= 4) {
            float3 parentTheta = t.parent < 0 ? float3(0) : b[t.parent].theta, theta = parentTheta;
            for (int k = 0; k < general_count(t); k++) {
                bool angular = k >= general_linear(t);
                MotionDual axis = moving_vector(S[2 * (w * N + d + k) + int(angular)], theta);
                result[d + k] = mdot(axis, angular ? s.moment + mcross(s.arm, s.force) : s.force);
                if (t.type != 4 && angular && dq == d + k)
                    theta += axis.x;
            }
        } else if (t.type == 1) {
            result[d] = mdot(s.axis, s.moment + mcross(s.arm, s.force));
        } else if (t.type == 0)
            result[d] = mdot(s.axis, s.force);
        // Scalar spring displacement is q - springReference. Newton's
        // ball-joint update has no displacement spring.
        if ((t.type == 0 || t.type == 1) && dq == d)
            result[d] += dofParams[7 * p.totalDofs + w * N + d];
        if (t.type >= 128 && dq >= d && dq < d + general_count(t))
            result[dq] += dofParams[7 * p.totalDofs + w * N + dq];
        if (t.parent >= 0) {
            b[t.parent].force = b[t.parent].force + s.force;
            b[t.parent].moment = b[t.parent].moment + s.moment + mcross(s.separation, s.force);
        }
    }
    // Forward already included the implicit material diagonal in the mass
    // factor. Differentiate the material force on the right-hand side here.
    if (dv >= 0) {
        uint index = w * N + dv;
        result[dv] += max(dofParams[8 * p.totalDofs + index], 0.f);
    }
}

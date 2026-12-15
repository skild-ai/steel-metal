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
    uint totalDofs, wrenches, hasCables;
    float dt;
};
struct CableJointBW {
    float4 restQ;
    float4 dahlParams;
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
// Ball and cable rates use the parent joint frame. For a D6 the linear axes precede
// an ordered product of rotations: each angular axis sees all prior angles.
inline bool is_cable(FreeLink t) {
    return (t.type & 15) == 6;
}
inline bool is_ball_or_cable(FreeLink t) {
    return t.type == 4 || is_cable(t);
}
inline int general_count(FreeLink t) {
    return t.type == 4 ? 3 : t.type / 128;
}
inline int general_linear(FreeLink t) {
    return t.type == 4 ? 0 : (t.type / 16) % 8;
}
inline float4 fqmul(float4 a, float4 b) {
    return float4(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                  a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                  a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                  a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}
inline float3 fxinv_point(Pose xf, float3 p) {
    float4 qc = float4(-xf.q.xyz, xf.q.w);
    return frotate(qc, p - xf.p.xyz);
}
inline void rod_cable_residual_dtheta(int dc,
                                      float3 pLin,
                                      float4 qAng,
                                      float4 qRest,
                                      float3 rAc,
                                      float3 vLin,
                                      float3 vAng,
                                      float3 aLin,
                                      float3 aAng,
                                      float3 keLin,
                                      float3 kdLin,
                                      float3 keAng,
                                      float3 kdAng,
                                      float dt,
                                      float3 dtheta,
                                      thread float out[6]) {
    for (int i = 0; i < 6; ++i) out[i] = 0.0f;
    // Exact analytical forward-mode derivative of rod_angular_measure(qAng) along dtheta.
    float3 t = rod_qrot(qAng, float3(0.0f, 0.0f, 1.0f));
    float3 dtv = cross(dtheta, t);
    float denom = 2.0f * (qAng.w * qAng.w + qAng.z * qAng.z);
    float ddenom = dtv.z;
    float3 cr = float3(-t.y, t.x, 0.0f);
    float3 dcr = float3(-dtv.y, dtv.x, 0.0f);
    float c = length(cr);
    float3 dCross0 = float3(t.z, 0.0f, -t.x);
    float3 ddCross0 = float3(dtv.z, 0.0f, -dtv.x);
    float3 dCross1 = float3(0.0f, t.z, -t.y);
    float3 ddCross1 = float3(0.0f, dtv.z, -dtv.y);

    float3 bend, dbend, Jw0, dJw0, Jw1, dJw1;
    if (denom > 1.0e-12f && 2.0f * c <= 20.0f * denom) {
        float invD = 1.0f / denom;
        float dInvD = -ddenom * invD * invD;
        bend = (2.0f * invD) * cr;
        dbend = (2.0f * dInvD) * cr + (2.0f * invD) * dcr;
        Jw0 = (2.0f * invD) * dCross0 + (bend.x * invD) * cr;
        dJw0 = (2.0f * dInvD) * dCross0 + (2.0f * invD) * ddCross0
             + (dbend.x * invD + bend.x * dInvD) * cr + (bend.x * invD) * dcr;
        Jw1 = (2.0f * invD) * dCross1 + (bend.y * invD) * cr;
        dJw1 = (2.0f * dInvD) * dCross1 + (2.0f * invD) * ddCross1
             + (dbend.y * invD + bend.y * dInvD) * cr + (bend.y * invD) * dcr;
    } else {
        float invC = (c > 1.0e-12f) ? (1.0f / c) : 0.0f;
        float3 unit = (c > 1.0e-12f) ? (cr * invC) : float3(1.0f, 0.0f, 0.0f);
        float dcVal = (c > 1.0e-12f) ? dot(unit, dcr) : 0.0f;
        float3 dunit = (c > 1.0e-12f) ? ((dcr - unit * dcVal) * invC) : float3(0.0f);
        bend = 20.0f * unit;
        float gain = 20.0f / max(c, 1.0e-3f);
        float dgain = (c > 1.0e-3f) ? (-gain * dcVal / c) : 0.0f;
        float p00 = 1.0f - unit.x * unit.x;
        float p01 = -unit.x * unit.y;
        float p11 = 1.0f - unit.y * unit.y;
        float dp00 = -2.0f * unit.x * dunit.x;
        float dp01 = -(dunit.x * unit.y + unit.x * dunit.y);
        float dp11 = -2.0f * unit.y * dunit.y;
        float3 v0 = p00 * dCross0 + p01 * dCross1;
        float3 dv0 = dp00 * dCross0 + p00 * ddCross0 + dp01 * dCross1 + p01 * ddCross1;
        float3 v1 = p01 * dCross0 + p11 * dCross1;
        float3 dv1 = dp01 * dCross0 + p01 * ddCross0 + dp11 * dCross1 + p11 * ddCross1;
        Jw0 = gain * v0;
        dJw0 = dgain * v0 + gain * dv0;
        Jw1 = gain * v1;
        dJw1 = dgain * v1 + gain * dv1;
    }

    float twist;
    float3 Jw2, dJw2;
    if (denom > 1.0e-12f) {
        float invD = 1.0f / denom;
        float dInvD = -ddenom * invD * invD;
        twist = atan2(2.0f * qAng.z * qAng.w, qAng.w * qAng.w - qAng.z * qAng.z);
        Jw2 = float3(t.x * invD, t.y * invD, 1.0f);
        dJw2 = float3(dtv.x * invD + t.x * dInvD, dtv.y * invD + t.y * dInvD, 0.0f);
    } else {
        float3 normal = rod_qrot(qAng, float3(1.0f, 0.0f, 0.0f));
        twist = atan2(-normal.y, normal.x);
        Jw2 = t;
        dJw2 = dtv;
    }

    RodAngularMeasure ref = rod_angular_measure(qRest);
    float3 a0 = rod_angle_delta(float3(bend.x, bend.y, twist), ref.alpha);
    float3 dAlpha = float3(dot(Jw0, dtheta), dot(Jw1, dtheta), dot(Jw2, dtheta));
    float3 wTot = vAng + dt * aAng;
    float3 rateAng = float3(dot(Jw0, wTot), dot(Jw1, wTot), dot(Jw2, wTot));
    float3 dRateAng = float3(dot(dJw0, wTot), dot(dJw1, wTot), dot(dJw2, wTot));
    float3 fAng, dFAng;
    for (int i = 0; i < 3; ++i) {
        float dEff = kdAng[i] + dt * keAng[i];
        fAng[i] = keAng[i] * a0[i] + dEff * rateAng[i];
        dFAng[i] = keAng[i] * dAlpha[i] + dEff * dRateAng[i];
    }
    float3 dTauAng = (dJw0 * fAng.x + Jw0 * dFAng.x)
                   + (dJw1 * fAng.y + Jw1 * dFAng.y)
                   + (dJw2 * fAng.z + Jw2 * dFAng.z);
    if (dc == 3) {
        out[0] = dTauAng.x; out[1] = dTauAng.y; out[2] = dTauAng.z;
    } else {
        float3 lever = frotate(qAng, rAc);
        float3 dlever = cross(dtheta, lever);
        float3 vTot = vLin + dt * aLin;
        float3 rateLin = vTot + cross(lever, wTot);
        float3 dRateLin = cross(dlever, wTot);
        float3 fLin, dFLin;
        for (int i = 0; i < 3; ++i) {
            float dEff = kdLin[i] + dt * keLin[i];
            fLin[i] = keLin[i] * pLin[i] + dEff * rateLin[i];
            dFLin[i] = dEff * dRateLin[i];
        }
        float3 dTauLin = cross(dFLin, lever) + cross(fLin, dlever);
        out[0] = dFLin.x; out[1] = dFLin.y; out[2] = dFLin.z;
        out[3] = dTauLin.x + dTauAng.x;
        out[4] = dTauLin.y + dTauAng.y;
        out[5] = dTauLin.z + dTauAng.z;
    }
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
    bool parentFrame = is_ball_or_cable(t);
    for (int k = 0; k < general_count(t); k++) {
        int d = t.dof + k, i = w * N + d;
        bool angular = k >= general_linear(t);
        MotionDual axis = moving_vector(S[2 * i + int(angular)], parentFrame ? parentTheta : theta);
        MotionDual rate = vel[i] * axis;
        if (dv == d)
            rate.d += axis.x;
        if (angular) {
            if (!parentFrame)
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
                                      device const float* q [[buffer(17)]],
                                      device const int* jointQStart [[buffer(18)]],
                                      device const CableJointBW* cableJoints [[buffer(19)]],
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
        MotionDual comArm = moving_vector(frotate(rot, com[body].xyz - xc[first + j].p.xyz), theta);
        bool isExtCable = is_cable(t) && general_count(t) == 6;
        MotionDual arm = isExtCable ? zero : comArm;
        MotionDual sep = zero;
        if (t.type != 3) {
            float3 r = comWorld[body].xyz - (parent < 0 ? float3(0) : comWorld[w * c.bodies + tree[parent].child].xyz);
            sep = {r, cross(thetaP, r - comArm.x) + comArm.d + shift};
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
            bool parentFrame = is_ball_or_cable(t);
            float3 parentTheta = t.parent < 0 ? float3(0) : b[t.parent].theta, theta = parentTheta;
            for (int k = 0; k < general_count(t); k++) {
                bool angular = k >= general_linear(t);
                MotionDual axis = moving_vector(S[2 * (w * N + d + k) + int(angular)], parentFrame ? parentTheta : theta);
                result[d + k] = mdot(axis, angular ? s.moment + mcross(s.arm, s.force) : s.force);
                if (!parentFrame && angular && dq == d + k)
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
        if (!is_cable(t) && t.type >= 128 && dq >= d && dq < d + general_count(t))
            result[dq] += dofParams[7 * p.totalDofs + w * N + dq];
        if (p.hasCables != 0 && is_cable(t)) {
            int dc = general_count(t);
            bool hitQ = (dq >= d && dq < d + dc);
            bool hitV = (dv >= d && dv < d + dc);
            if (hitQ || hitV) {
                int gj = first + j;
                int cs = jointQStart[gj];
                int gBase = w * N + d;
                float4 qRest = cableJoints[gj].restQ;
                int body = w * c.bodies + t.child;
                float3 rAc = fxinv_point(xc[gj], com[body].xyz);
                float3 pLin = (dc == 6) ? float3(q[cs], q[cs + 1], q[cs + 2]) : float3(0.0f);
                float4 qAng = (dc == 6) ? float4(q[cs + 3], q[cs + 4], q[cs + 5], q[cs + 6])
                                        : float4(q[cs], q[cs + 1], q[cs + 2], q[cs + 3]);
                float3 vLin = (dc == 6) ? float3(vel[gBase], vel[gBase + 1], vel[gBase + 2]) : float3(0.0f);
                float3 vAng = (dc == 6) ? float3(vel[gBase + 3], vel[gBase + 4], vel[gBase + 5])
                                        : float3(vel[gBase], vel[gBase + 1], vel[gBase + 2]);
                float3 aLin = (dc == 6) ? float3(acceleration[gBase], acceleration[gBase + 1], acceleration[gBase + 2]) : float3(0.0f);
                float3 aAng = (dc == 6) ? float3(acceleration[gBase + 3], acceleration[gBase + 4], acceleration[gBase + 5])
                                        : float3(acceleration[gBase], acceleration[gBase + 1], acceleration[gBase + 2]);
                float3 keLin = (dc == 6) ? float3(dofParams[7 * p.totalDofs + gBase], dofParams[7 * p.totalDofs + gBase + 1], dofParams[7 * p.totalDofs + gBase + 2]) : float3(0.0f);
                float3 kdLin = (dc == 6) ? float3(dofParams[8 * p.totalDofs + gBase], dofParams[8 * p.totalDofs + gBase + 1], dofParams[8 * p.totalDofs + gBase + 2]) : float3(0.0f);
                int angOff = (dc == 6) ? 3 : 0;
                float3 keAng = float3(dofParams[7 * p.totalDofs + gBase + angOff], dofParams[7 * p.totalDofs + gBase + angOff + 1], dofParams[7 * p.totalDofs + gBase + angOff + 2]);
                float3 kdAng = float3(dofParams[8 * p.totalDofs + gBase + angOff], dofParams[8 * p.totalDofs + gBase + angOff + 1], dofParams[8 * p.totalDofs + gBase + angOff + 2]);
                if (hitV) {
                    int kLocal = dv - d;
                    float3 dvLin = (dc == 6 && kLocal < 3) ? float3(kLocal == 0, kLocal == 1, kLocal == 2) : float3(0.0f);
                    float3 dvAng = (kLocal >= angOff) ? float3(kLocal == angOff, kLocal == angOff + 1, kLocal == angOff + 2) : float3(0.0f);
                    RodAngularMeasure ang = rod_angular_measure(qAng);
                    float3 rA = float3(dot(ang.JwRow0, dvAng), dot(ang.JwRow1, dvAng), dot(ang.JwRow2, dvAng));
                    float3 fA;
                    for (int i = 0; i < 3; ++i) fA[i] = (kdAng[i] + p.dt * keAng[i]) * rA[i];
                    float3 tA = ang.JwRow0 * fA.x + ang.JwRow1 * fA.y + ang.JwRow2 * fA.z;
                    if (dc == 3) {
                        result[d + 0] += tA.x; result[d + 1] += tA.y; result[d + 2] += tA.z;
                    } else {
                        float3 lever = frotate(qAng, rAc);
                        float3 rL = dvLin + cross(lever, dvAng);
                        float3 fL;
                        for (int i = 0; i < 3; ++i) fL[i] = (kdLin[i] + p.dt * keLin[i]) * rL[i];
                        float3 tL = cross(fL, lever);
                        result[d + 0] += fL.x; result[d + 1] += fL.y; result[d + 2] += fL.z;
                        result[d + 3] += tL.x + tA.x; result[d + 4] += tL.y + tA.y; result[d + 5] += tL.z + tA.z;
                    }
                } else if (hitQ) {
                    int kLocal = dq - d;
                    if (dc == 6 && kLocal < 3) {
                        float3 lever = frotate(qAng, rAc);
                        float3 fL = float3(kLocal == 0 ? keLin.x : 0.0f, kLocal == 1 ? keLin.y : 0.0f, kLocal == 2 ? keLin.z : 0.0f);
                        float3 tL = cross(fL, lever);
                        result[d + 0] += fL.x; result[d + 1] += fL.y; result[d + 2] += fL.z;
                        result[d + 3] += tL.x; result[d + 4] += tL.y; result[d + 5] += tL.z;
                    } else {
                        int aIdx = kLocal - angOff;
                        float3 eAxis = float3(aIdx == 0, aIdx == 1, aIdx == 2);
                        float dR[6];
                        rod_cable_residual_dtheta(dc, pLin, qAng, qRest, rAc, vLin, vAng, aLin, aAng, keLin, kdLin, keAng, kdAng, p.dt, eAxis, dR);
                        for (int r = 0; r < dc; ++r)
                            result[d + r] += dR[r];
                    }
                }
            }
        }
        if (t.parent >= 0) {
            b[t.parent].force = b[t.parent].force + s.force;
            b[t.parent].moment = b[t.parent].moment + s.moment + mcross(s.separation, s.force);
        }
    }
    // Forward already included the implicit material diagonal in the mass
    // factor. Differentiate the material force on the right-hand side here
    // (cables already added their exact coupled rod-material velocity derivative above).
    if (dv >= 0) {
        bool dvIsCable = false;
        if (p.hasCables != 0) {
            for (int j = 0; j < BACKWARD_JOINTS; ++j) {
                FreeLink t = tree[j];
                if (is_cable(t) && dv >= t.dof && dv < t.dof + general_count(t)) {
                    dvIsCable = true;
                    break;
                }
            }
        }
        if (!dvIsCable) {
            uint index = w * N + dv;
            result[dv] += max(dofParams[8 * p.totalDofs + index], 0.f);
        }
    }
}

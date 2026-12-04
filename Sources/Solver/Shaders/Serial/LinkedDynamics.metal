// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Forward and tangent pipelines compile the same articulated-body recurrence,
// stage estimates, adaptive step controller and terminal transport.
#if STEEL_FLOW_DIFFERENTIAL
using FlowScalar = kinetic_differential::Scalar;
using FlowVector = kinetic_differential::Vector;
using FlowVector4 = kinetic_differential::Vector4;
using FlowMatrix = kinetic_differential::Matrix;
using FlowFrame = kinetic_differential::Frame;
#else
using FlowScalar = float;
using FlowVector = float3;
using FlowVector4 = float4;
using FlowMatrix = float3x3;
using FlowFrame = XForm;
#endif

// Body-COM articulated-body response for unconstrained kinetic flow.
// Physical joint armatures are retained; numerical factor loading is not inertia.
struct ABAV {
    FlowVector lin, ang;
};
struct ABAI {
    FlowMatrix a, b, c;
};
inline ABAV aba_add(ABAV a, ABAV b) {
    return {a.lin + b.lin, a.ang + b.ang};
}
inline ABAV aba_scale(FlowScalar s, ABAV a) {
    return {s * a.lin, s * a.ang};
}
inline FlowScalar aba_dot(ABAV a, ABAV b) {
    return dot(a.lin, b.lin) + dot(a.ang, b.ang);
}
inline ABAV aba_apply(ABAI m, ABAV v) {
    return {m.a * v.lin + m.b * v.ang, transpose(m.b) * v.lin + m.c * v.ang};
}
inline ABAI aba_add(ABAI a, ABAI b) {
    return {a.a + b.a, a.b + b.b, a.c + b.c};
}
inline FlowMatrix aba_skew(FlowVector x) {
    return FlowMatrix(FlowVector(0, x.z, -x.y), FlowVector(-x.z, 0, x.x), FlowVector(x.y, -x.x, 0));
}
inline FlowMatrix aba_rotation(FlowVector4 q) {
    return FlowMatrix(qrot(q, FlowVector(1, 0, 0)), qrot(q, FlowVector(0, 1, 0)), qrot(q, FlowVector(0, 0, 1)));
}
inline ABAI aba_transform(ABAI m, FlowFrame t) {
    FlowFrame ti = xinv(t);
    FlowMatrix R = aba_rotation(ti.q), S = aba_skew(ti.p.xyz) * R;
    FlowMatrix AR = m.a * R, ASBR = m.a * S + m.b * R;
    FlowMatrix BtSCR = transpose(m.b) * S + m.c * R;
    FlowMatrix a = transpose(R) * AR, b = transpose(R) * ASBR, c = transpose(S) * ASBR + transpose(R) * BtSCR;
    return {(a + transpose(a)) * 0.5f, b, (c + transpose(c)) * 0.5f};
}
inline ABAV aba_child(ABAV v, FlowFrame t) {
    return {qrot(qconj(t.q), v.lin + cross(v.ang, t.p.xyz)), qrot(qconj(t.q), v.ang)};
}
inline ABAV aba_parent(ABAV f, FlowFrame t) {
    FlowVector linear = qrot(t.q, f.lin);
    return {linear, qrot(t.q, f.ang) + cross(t.p.xyz, linear)};
}
#ifndef STEEL_ABA_MAX_JOINTS
#define STEEL_ABA_MAX_JOINTS MAX_DOFS
#endif
constant int ABA_JOINT_WIDTH = STEEL_ABA_MAX_JOINT_DOF;
struct FlowABAScratch {
    ABAI inertia[STEEL_ABA_MAX_JOINTS];
    FlowFrame transform[STEEL_ABA_MAX_JOINTS];
    ABAV velocity[STEEL_ABA_MAX_JOINTS], bias[STEEL_ABA_MAX_JOINTS], force[STEEL_ABA_MAX_JOINTS];
    ABAV motion[MAX_DOFS], columns[MAX_DOFS];
    FlowScalar u[MAX_DOFS], inverse[MAX_DOFS * ABA_JOINT_WIDTH];
    int parent[STEEL_ABA_MAX_JOINTS];
};
struct FlowTransportScratch {
    ABAV velocity[STEEL_ABA_MAX_JOINTS], bias[STEEL_ABA_MAX_JOINTS], force[STEEL_ABA_MAX_JOINTS];
    FlowScalar u[MAX_DOFS];
};
inline void steel_general_aba_evaluate(constant Params& P,
                                       const device int* topo,
                                       const device float* dofParams,
                                       const device XForm* xp,
                                       const device XForm* xc,
                                       const device float4* axes,
                                       const device float* mass,
                                       const device float4* principal,
                                       const device float4* com,
                                       const device FlowScalar* q,
                                       const device FlowScalar* qd,
                                       device FlowScalar* output,
                                       uint art,
                                       thread FlowABAScratch& scratch,
                                       bool transport,
                                       const thread FlowScalar* transportVelocity,
                                       thread FlowScalar* transportOutput,
                                       thread FlowTransportScratch& mixed) {
    int js = T_AJS(art), je = T_AJS(art + 1), n = je - js, base = T_ADS(art), nd = T_ADC(art);
    bool valid = n <= STEEL_ABA_MAX_JOINTS && nd <= MAX_DOFS;
    for (int g = js; g < je; g++)
        valid = valid && !(T_JT(g) == JOINT_FREE && T_JP(g) >= 0);
    if (!valid) {
        for (int d = 0; d < nd; d++) {
            output[base + d] = NAN;
            if (transport)
                transportOutput[d] = NAN;
        }
        return;
    }
    for (int j = 0; j < n; j++) {
        {
            int g = js + j, b = T_JC(g), p = T_JP(g), type = T_JT(g);
            int ds = T_JQD(g) - base, width = T_JQD(g + 1) - T_JQD(g);
            scratch.parent[j] = T_JA(g) < 0 ? -1 : T_JA(g) - js;
            int c = T_JQS(g);
            FlowFrame joint = {FlowVector4(0), FlowVector4(0, 0, 0, 1)};
            if (type == JOINT_PRISMATIC)
                joint.p = FlowVector4(axes[g].xyz * q[c], 0);
            else if (type == JOINT_REVOLUTE)
                joint.q = FlowVector4(axes[g].xyz * sin(q[c] / 2), cos(q[c] / 2));
            else if (type == JOINT_BALL)
                joint.q = FlowVector4(q[c], q[c + 1], q[c + 2], q[c + 3]);
            else if (type == JOINT_FREE)
                joint = {FlowVector4(q[c], q[c + 1], q[c + 2], 0), FlowVector4(q[c + 3], q[c + 4], q[c + 5], q[c + 6])};
            FlowFrame local = xmul(xmul(xp[g], joint), xinv(xc[g]));
            scratch.transform[j] = {
                FlowVector4(local.p.xyz + qrot(local.q, com[b].xyz) - (p >= 0 ? com[p].xyz : FlowVector(0)), 0), local.q};
            FlowVector4 basis = qmul(xc[g].q, qconj(joint.q));
            FlowVector childArm = com[b].xyz - xc[g].p.xyz;
            ABAV relative = {FlowVector(0), FlowVector(0)}, relativeMixed = {FlowVector(0), FlowVector(0)};
            for (int k = 0; k < width; ++k) {
                ABAV s = {FlowVector(0), FlowVector(0)};
                FlowVector unit(0);
                unit[k % 3] = 1;
                if (type == JOINT_PRISMATIC)
                    s.lin = qrot(basis, axes[g].xyz);
                else if (type == JOINT_FREE) {
                    if (k < 3)
                        s.lin = qrot(basis, unit);
                    else
                        s.ang = qrot(basis, unit);
                } else {
                    s.ang = qrot(basis, type == JOINT_REVOLUTE ? axes[g].xyz : unit);
                    s.lin = cross(s.ang, childArm);
                }
                scratch.motion[ds + k] = s;
                relative = aba_add(relative, aba_scale(qd[base + ds + k], s));
                if (transport)
                    relativeMixed = aba_add(relativeMixed, aba_scale(transportVelocity[ds + k], s));
            }
            scratch.velocity[j] = relative;
            if (transport)
                mixed.velocity[j] = relativeMixed;
        }
        {
            int g = js + j, b = T_JC(g), p = T_JP(g), type = T_JT(g);
            FlowVector4 localRotation = scratch.transform[j].q;
            FlowVector childArm = com[b].xyz - xc[g].p.xyz;
            FlowVector shift = type == JOINT_PRISMATIC ? axes[g].xyz * q[T_JQS(g)] : FlowVector(0);
            ABAV relative = scratch.velocity[j];
            ABAV inherited = scratch.parent[j] < 0
                                 ? ABAV{FlowVector(0), FlowVector(0)}
                                 : aba_child(scratch.velocity[scratch.parent[j]], scratch.transform[j]);
            scratch.velocity[j] = aba_add(inherited, relative);
            FlowVector wp = inherited.ang, wr = relative.ang, omega = scratch.velocity[j].ang;
            FlowVector parentArm =
                p >= 0 ? qrot(qconj(localRotation), xp[g].p.xyz - com[p].xyz + qrot(xp[g].q, shift)) : FlowVector(0);
            FlowVector alpha = cross(wp, wr);
            FlowVector slide = type == JOINT_PRISMATIC ? relative.lin : FlowVector(0);
            scratch.bias[j] = type == JOINT_FREE
                                  ? ABAV{FlowVector(0), FlowVector(0)}
                                  : ABAV{cross(wp, cross(wp, parentArm)) + 2 * cross(wp, slide) + cross(alpha, childArm)
                                             + cross(omega, cross(omega, childArm)),
                                         alpha};
            float3 diag = principal[b].xyz;
            scratch.inertia[j] = {FlowMatrix(mass[b]), FlowMatrix(0),
                                  FlowMatrix(FlowVector(diag.x, 0, 0), FlowVector(0, diag.y, 0), FlowVector(0, 0, diag.z))};
            scratch.force[j] = {FlowVector(0), cross(scratch.velocity[j].ang, diag * scratch.velocity[j].ang)};
            if (transport) {
                ABAV vr = mixed.velocity[j];
                ABAV vi = scratch.parent[j] < 0 ? ABAV{FlowVector(0), FlowVector(0)}
                                                : aba_child(mixed.velocity[scratch.parent[j]], scratch.transform[j]);
                mixed.velocity[j] = aba_add(vi, vr);
                FlowVector wv = mixed.velocity[j].ang;
                FlowVector alphaMixed = 0.5f * (cross(wp, vr.ang) + cross(vi.ang, wr));
                FlowVector slideMixed = type == JOINT_PRISMATIC ? vr.lin : FlowVector(0);
                mixed.bias[j] =
                    type == JOINT_FREE
                        ? ABAV{FlowVector(0), FlowVector(0)}
                        : ABAV{0.5f * (cross(wp, cross(vi.ang, parentArm)) + cross(vi.ang, cross(wp, parentArm)))
                                   + cross(wp, slideMixed) + cross(vi.ang, slide) + cross(alphaMixed, childArm)
                                   + 0.5f * (cross(omega, cross(wv, childArm)) + cross(wv, cross(omega, childArm))),
                               alphaMixed};
                mixed.force[j] = {FlowVector(0), 0.5f * (cross(omega, diag * wv) + cross(wv, diag * omega))};
            }
        }
    }
    for (int j = n - 1; j >= 0; j--) {
        int g = js + j, ds = T_JQD(g) - base, width = T_JQD(g + 1) - T_JQD(g);
        FlowScalar D[ABA_JOINT_WIDTH * ABA_JOINT_WIDTH] = {0}, L[ABA_JOINT_WIDTH * ABA_JOINT_WIDTH] = {0};
        for (int c = 0; c < width; ++c) {
            scratch.columns[ds + c] = aba_apply(scratch.inertia[j], scratch.motion[ds + c]);
            for (int r = 0; r < width; ++r)
                D[r * ABA_JOINT_WIDTH + c] = aba_dot(scratch.motion[ds + r], scratch.columns[ds + c]);
        }
        for (int k = 0; k < width; ++k) {
            FlowScalar armature = D_ARM(base + ds + k);
            D[k * ABA_JOINT_WIDTH + k] += armature;
            scratch.u[ds + k] = 0.0f - aba_dot(scratch.motion[ds + k], scratch.force[j]);
            if (transport)
                mixed.u[ds + k] = 0.0f - aba_dot(scratch.motion[ds + k], mixed.force[j]);
        }
        if (width == 1 && scratch.parent[j] >= 0) {
            scratch.inverse[ds * ABA_JOINT_WIDTH] = D[0] > 0 ? 1 / D[0] : NAN;
        } else {
            for (int r = 0; r < width; ++r)
                for (int c = 0; c <= r; ++c) {
                    FlowScalar x = (D[r * ABA_JOINT_WIDTH + c] + D[c * ABA_JOINT_WIDTH + r]) * 0.5f;
                    for (int k = 0; k < c; ++k)
                        x -= L[r * ABA_JOINT_WIDTH + k] * L[c * ABA_JOINT_WIDTH + k];
                    L[r * ABA_JOINT_WIDTH + c] = r == c ? sqrt(x) : x / L[c * ABA_JOINT_WIDTH + c];
                }
            if (scratch.parent[j] < 0) {
                // A root has no parent reduction. Store its Cholesky factor and
                // solve the acceleration RHS instead of constructing an inverse.
                for (int row = 0; row < width; row++)
                    for (int col = 0; col <= row; col++)
                        scratch.inverse[(ds + row) * ABA_JOINT_WIDTH + col] = L[row * ABA_JOINT_WIDTH + col];
            } else
                for (int col = 0; col < width; ++col) {
                    FlowScalar v[ABA_JOINT_WIDTH] = {0};
                    v[col] = 1;
                    for (int r = 0; r < width; ++r) {
                        for (int c = 0; c < r; ++c)
                            v[r] -= L[r * ABA_JOINT_WIDTH + c] * v[c];
                        v[r] /= L[r * ABA_JOINT_WIDTH + r];
                    }
                    for (int r = width - 1; r >= 0; --r) {
                        for (int c = r + 1; c < width; ++c)
                            v[r] -= L[c * ABA_JOINT_WIDTH + r] * v[c];
                        v[r] /= L[r * ABA_JOINT_WIDTH + r];
                        scratch.inverse[(ds + r) * ABA_JOINT_WIDTH + col] = v[r];
                    }
                }
        }
        if (scratch.parent[j] >= 0) {
            ABAI reduced = scratch.inertia[j];
            ABAV impulse = {FlowVector(0), FlowVector(0)}, impulseMixed = {FlowVector(0), FlowVector(0)};
            for (int k = 0; k < width; ++k) {
                ABAV weighted = {FlowVector(0), FlowVector(0)};
                FlowScalar solved = 0, solvedMixed = 0;
                for (int c = 0; c < width; ++c) {
                    weighted = aba_add(
                        weighted, aba_scale(scratch.inverse[(ds + c) * ABA_JOINT_WIDTH + k], scratch.columns[ds + c]));
                    solved += scratch.inverse[(ds + k) * ABA_JOINT_WIDTH + c] * scratch.u[ds + c];
                    if (transport)
                        solvedMixed += scratch.inverse[(ds + k) * ABA_JOINT_WIDTH + c] * mixed.u[ds + c];
                }
                ABAV column = scratch.columns[ds + k];
                for (int c = 0; c < 3; ++c) {
                    reduced.a[c] -= weighted.lin * column.lin[c];
                    reduced.b[c] -= weighted.lin * column.ang[c];
                    reduced.c[c] -= weighted.ang * column.ang[c];
                }
                impulse = aba_add(impulse, aba_scale(solved, column));
                if (transport)
                    impulseMixed = aba_add(impulseMixed, aba_scale(solvedMixed, column));
            }
            reduced.a = (reduced.a + transpose(reduced.a)) * 0.5f;
            reduced.c = (reduced.c + transpose(reduced.c)) * 0.5f;
            ABAV local = aba_add(aba_add(scratch.force[j], aba_apply(reduced, scratch.bias[j])), impulse);
            if (transport) {
                ABAV localMixed = aba_add(aba_add(mixed.force[j], aba_apply(reduced, mixed.bias[j])), impulseMixed);
                mixed.force[scratch.parent[j]] =
                    aba_add(mixed.force[scratch.parent[j]], aba_parent(localMixed, scratch.transform[j]));
            }
            scratch.inertia[scratch.parent[j]] =
                aba_add(scratch.inertia[scratch.parent[j]], aba_transform(reduced, scratch.transform[j]));
            scratch.force[scratch.parent[j]] =
                aba_add(scratch.force[scratch.parent[j]], aba_parent(local, scratch.transform[j]));
        }
    }
    for (int j = 0; j < n; j++) {
        int g = js + j, ds = T_JQD(g) - base, width = T_JQD(g + 1) - T_JQD(g);
        ABAV a = aba_add(scratch.parent[j] < 0 ? ABAV{FlowVector(0), FlowVector(0)}
                                               : aba_child(scratch.velocity[scratch.parent[j]], scratch.transform[j]),
                         scratch.bias[j]);
        ABAV aMixed = {FlowVector(0), FlowVector(0)};
        if (transport)
            aMixed = aba_add(scratch.parent[j] < 0 ? ABAV{FlowVector(0), FlowVector(0)}
                                                   : aba_child(mixed.velocity[scratch.parent[j]], scratch.transform[j]),
                             mixed.bias[j]);
        FlowScalar rhs[ABA_JOINT_WIDTH] = {0}, rhsMixed[ABA_JOINT_WIDTH] = {0};
        for (int k = 0; k < width; ++k) {
            rhs[k] = scratch.u[ds + k] - aba_dot(scratch.columns[ds + k], a);
            if (transport)
                rhsMixed[k] = mixed.u[ds + k] - aba_dot(scratch.columns[ds + k], aMixed);
        }
        if (scratch.parent[j] < 0) {
            for (int row = 0; row < width; row++) {
                for (int col = 0; col < row; col++) {
                    rhs[row] -= scratch.inverse[(ds + row) * ABA_JOINT_WIDTH + col] * rhs[col];
                    if (transport)
                        rhsMixed[row] -= scratch.inverse[(ds + row) * ABA_JOINT_WIDTH + col] * rhsMixed[col];
                }
                rhs[row] /= scratch.inverse[(ds + row) * ABA_JOINT_WIDTH + row];
                if (transport)
                    rhsMixed[row] /= scratch.inverse[(ds + row) * ABA_JOINT_WIDTH + row];
            }
            for (int row = width - 1; row >= 0; row--) {
                for (int col = row + 1; col < width; col++) {
                    rhs[row] -= scratch.inverse[(ds + col) * ABA_JOINT_WIDTH + row] * rhs[col];
                    if (transport)
                        rhsMixed[row] -= scratch.inverse[(ds + col) * ABA_JOINT_WIDTH + row] * rhsMixed[col];
                }
                rhs[row] /= scratch.inverse[(ds + row) * ABA_JOINT_WIDTH + row];
                if (transport)
                    rhsMixed[row] /= scratch.inverse[(ds + row) * ABA_JOINT_WIDTH + row];
            }
            for (int k = 0; k < width; k++) {
                output[base + ds + k] = rhs[k];
                a = aba_add(a, aba_scale(rhs[k], scratch.motion[ds + k]));
                if (transport) {
                    transportOutput[ds + k] = rhsMixed[k];
                    aMixed = aba_add(aMixed, aba_scale(rhsMixed[k], scratch.motion[ds + k]));
                }
            }
        } else
            for (int k = 0; k < width; ++k) {
                FlowScalar solved = 0, solvedMixed = 0;
                for (int c = 0; c < width; ++c) {
                    solved += scratch.inverse[(ds + k) * ABA_JOINT_WIDTH + c] * rhs[c];
                    if (transport)
                        solvedMixed += scratch.inverse[(ds + k) * ABA_JOINT_WIDTH + c] * rhsMixed[c];
                }
                output[base + ds + k] = solved;
                a = aba_add(a, aba_scale(solved, scratch.motion[ds + k]));
                if (transport) {
                    transportOutput[ds + k] = solvedMixed;
                    aMixed = aba_add(aMixed, aba_scale(solvedMixed, scratch.motion[ds + k]));
                }
            }
        scratch.velocity[j] = a;
        if (transport)
            mixed.velocity[j] = aMixed;
    }
}

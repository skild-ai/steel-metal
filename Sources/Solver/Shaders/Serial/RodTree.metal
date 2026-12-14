// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// O(N) Featherstone ABA dynamics, body-twist response, and propagation solve
// for pure cable/rod trees (and free rigid bodies) on Metal.
//
// Ported from Newton's `rod_tree.py` math:
// - 6 lanes per articulation (5 articulations packed per 32-lane SIMD group)
//   using register-level `simd_shuffle` for 6x6 matrix ops and Gauss-Jordan.
// - Cancellation-free reduced articulated inertia:
//     * 6-DOF (extensible cable / free): I_red = 0.5 * (U D^-1 K S^T + transpose)
//       (in child-COM frame, S = blockdiag(R_p, R_p) is orthogonal so S^-1 = S^T).
//     * 3-DOF (inextensible cable): Joseph form P I_a P^T + W_u K W_u^T.
// - Compact 148-float per-joint chain records (B, W, S, Q, e) instead of dense
//   N x N Cholesky factors L.
// - Compact 6-DOF body-twist contact units instead of N-wide dense J/Y rows.

#if STEEL_HAS_ROD_TREE

#ifndef T_AJS
#define T_AJS(i) topo[(i)]
#define T_ADS(i) topo[(P.articulationCount + 1) + (i)]
#define T_ADC(i) topo[2 * (P.articulationCount + 1) + (i)]
#define T_ARF(i) topo[2 * (P.articulationCount + 1) + P.articulationCount + (i)]
#define T_JT(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + (i)]
#define T_JP(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + P.jointCount + (i)]
#define T_JC(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + 2 * P.jointCount + (i)]
#define T_JA(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + 3 * P.jointCount + (i)]
#define T_JQS(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + 4 * P.jointCount + (i)]
#define T_JQD(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + 5 * P.jointCount + 1 + (i)]
#define T_ALS(i) topo[2 * (P.articulationCount + 1) + 2 * P.articulationCount + 6 * P.jointCount + 2 + (i)]
#define ROD_UNDEF_T_MACROS 1
#endif
#define D_ARM(i) dofParams[(i)]
#define D_KE(i) dofParams[P.dofCount + (i)]
#define D_KD(i) dofParams[2 * P.dofCount + (i)]
#define D_PK(i) dofParams[7 * P.dofCount + (i)]
#define D_PC(i) dofParams[8 * P.dofCount + (i)]
#define D_EFF(i) dofParams[3 * P.dofCount + (i)]
#define D_LOW(i) dofParams[5 * P.dofCount + (i)]
#define D_HIGH(i) dofParams[6 * P.dofCount + (i)]
#define D_SREF(i) dofParams[10 * P.dofCount + (i)]
#define S_Q(i) q[(i)]
#define S_QD(i) qd[(i)]
#define S_TP(i) ctrlIn[(i)]
#define S_TV(i) ctrlIn[P.dofCount + (i)]
#define S_TAU(i) ctrlIn[2 * P.dofCount + (i)]

constant constexpr uint ROD_CHAIN_REC_FLOATS = 148u; // B(36), W(36), S(36), Q(36), e(4)
constant constexpr uint ROD_ABA_ACCUM_FLOATS = 48u;  // I(36), p(6), a(6)

struct RodContactUnit {
    int4 bodies;      // x = bodyA, y = bodyB, z = artA, w = artB
    float4 rA;        // xyz = pA - comA, w = phi
    float4 rB;        // xyz = pB - comB, w = mu
    float4 normal;    // xyz = unit normal A->B, w = rhsN
    float4 tangent1;  // xyz = unit tangent 1, w = diagN
    float4 tangent2;  // xyz = unit tangent 2, w = diagT1
    float4 solve;     // x = diagT2, y = lambdaN, z = lambdaT1, w = lambdaT2
};

// ── 6-lane SIMD subgroup primitives (lane r in 0..5, baseLane = (tid/6)*6) ──

inline float rod_shfl(float v, uint col, uint baseLane) {
    return simd_shuffle(v, ushort(baseLane + col));
}

inline float rod_matvec6(thread const float rowA[6], float x_r, uint baseLane) {
    float s = 0.0f;
    for (uint c = 0; c < 6; ++c)
        s = fma(rowA[c], rod_shfl(x_r, c, baseLane), s);
    return s;
}

inline void rod_matmul6(thread const float rowA[6], thread const float rowB[6],
                        uint baseLane, thread float out[6]) {
    for (uint c = 0; c < 6; ++c)
        out[c] = 0.0f;
    for (uint k = 0; k < 6; ++k) {
        float aik = rowA[k];
        for (uint c = 0; c < 6; ++c)
            out[c] = fma(aik, rod_shfl(rowB[c], k, baseLane), out[c]);
    }
}

// A * B^T where each lane r holds row r of A and row r of B.
inline void rod_matmul6_T(thread const float rowA[6], thread const float rowB[6],
                          uint baseLane, thread float out[6]) {
    for (uint c = 0; c < 6; ++c) {
        float s = 0.0f;
        for (uint k = 0; k < 6; ++k)
            s = fma(rowA[k], rod_shfl(rowB[k], c, baseLane), s);
        out[c] = s;
    }
}

// Transpose 6x6 matrix held row-per-lane: out[k] on lane r = A[k, r].
inline void rod_transpose6(thread const float rowA[6], uint r, uint baseLane, thread float out[6]) {
    for (uint c = 0; c < 6; ++c) {
        for (uint k = 0; k < 6; ++k) {
            float v = rod_shfl(rowA[c], k, baseLane);
            if (r == c) out[k] = v;
        }
    }
}

// A^T * B where each lane r holds row r of A and row r of B.
inline void rod_matmul6_AT(thread const float rowA[6], thread const float rowB[6],
                           uint r, uint baseLane, thread float out[6]) {
    float rowAT[6];
    rod_transpose6(rowA, r, baseLane, rowAT);
    rod_matmul6(rowAT, rowB, baseLane, out);
}

// Symmetrize 6x6 matrix held row-per-lane: 0.5 * (M + M^T).
inline void rod_symmetrize6(thread float rowM[6], uint r, uint baseLane) {
    float rowMT[6];
    rod_transpose6(rowM, r, baseLane, rowMT);
    for (uint c = 0; c < 6; ++c)
        rowM[c] = 0.5f * (rowM[c] + rowMT[c]);
}

// 6-lane Gauss-Jordan inversion (matches Newton rod_tree.py:gj, pivot floor 1e-20).
inline void rod_gj6(thread float rowA[6], uint r, uint baseLane, thread float rowInv[6]) {
    for (uint c = 0; c < 6; ++c)
        rowInv[c] = (c == r) ? 1.0f : 0.0f;
    for (uint p = 0; p < 6; ++p) {
        float piv = rod_shfl(rowA[p], p, baseLane);
        float invPiv = (fabs(piv) > 1.0e-20f) ? (1.0f / piv) : 0.0f;
        if (r == p) {
            for (uint c = 0; c < 6; ++c) {
                rowA[c] *= invPiv;
                rowInv[c] *= invPiv;
            }
        }
        float factor = rowA[p];
        for (uint c = 0; c < 6; ++c) {
            float pivA = rod_shfl(rowA[c], p, baseLane);
            float pivI = rod_shfl(rowInv[c], p, baseLane);
            if (r != p) {
                rowA[c] -= factor * pivA;
                rowInv[c] -= factor * pivI;
            }
        }
    }
}

// Left-multiply by T_f(e) = [[I, 0], [[e]_x, I]] (shift wrench from child COM to parent COM).
// All 6 lanes execute simd_shuffle unconditionally (no divergent shuffles).
inline void rod_shift_wrench_left(thread const float rowM[6], float3 e, uint r, uint baseLane, thread float out[6]) {
    for (uint c = 0; c < 6; ++c) {
        float3 top = float3(rod_shfl(rowM[c], 0, baseLane),
                            rod_shfl(rowM[c], 1, baseLane),
                            rod_shfl(rowM[c], 2, baseLane));
        float3 cr = cross(e, top);
        out[c] = (r < 3) ? rowM[c] : (rowM[c] + cr[r - 3]);
    }
}

// Right-multiply by T_f(e)^T = [[I, -[e]_x], [0, I]] (i.e. T_v(e)).
inline void rod_shift_wrench_right(thread const float rowM[6], float3 e, thread float out[6]) {
    float3 m = float3(rowM[0], rowM[1], rowM[2]);
    float3 cr = cross(e, m); // m^T * (-[e]_x) = (e x m)^T
    out[0] = rowM[0];
    out[1] = rowM[1];
    out[2] = rowM[2];
    out[3] = rowM[3] + cr.x;
    out[4] = rowM[4] + cr.y;
    out[5] = rowM[5] + cr.z;
}

inline float rod_shift_wrench_vec(float v_r, float3 e, uint r, uint baseLane) {
    float3 top = float3(rod_shfl(v_r, 0, baseLane),
                        rod_shfl(v_r, 1, baseLane),
                        rod_shfl(v_r, 2, baseLane));
    float3 cr = cross(e, top);
    return (r < 3) ? v_r : (v_r + cr[r - 3]);
}

inline float rod_shift_twist_vec(float v_r, float3 e, uint r, uint baseLane) {
    float3 ang = float3(rod_shfl(v_r, 3, baseLane),
                        rod_shfl(v_r, 4, baseLane),
                        rod_shfl(v_r, 5, baseLane));
    float3 cr = cross(ang, e);
    return (r < 3) ? (v_r + cr[r]) : v_r;
}

inline float rod_load_mat(const device float* mat, uint r, uint c) {
    return mat[r * 6 + c];
}
inline void rod_store_mat(device float* mat, uint r, thread const float row[6]) {
    for (uint c = 0; c < 6; ++c) mat[r * 6 + c] = row[c];
}

// ════════════════════════════════════════════════════════════════════════
// Kernel 1: O(N) ABA Dynamics + Factorization + vHat (5 trees / SIMD group)
// ════════════════════════════════════════════════════════════════════════
kernel void steel_rod_aba_dynamics(constant Params& P [[buffer(0)]],
                                   const device int* topo [[buffer(1)]],
                                   const device float* dofParams [[buffer(2)]],
                                   const device XForm* jointXp [[buffer(3)]],
                                   const device XForm* jointXc [[buffer(4)]],
                                   const device float4* jointAxis [[buffer(5)]],
                                   const device float* bodyMass [[buffer(6)]],
                                   const device float4* bodyInertia [[buffer(7)]],
                                   const device float4* bodyCom [[buffer(8)]],
                                   const device float* ctrlIn [[buffer(9)]],
                                   const device float* q [[buffer(10)]],
                                   const device float* qd [[buffer(11)]],
                                   device XForm* bodyQ [[buffer(12)]],
                                   device float4* bodyComWorld [[buffer(13)]],
                                   device float4* artOrigin [[buffer(14)]],
                                   device float* jointS [[buffer(15)]],
                                   device float* qdWork [[buffer(16)]],
                                   device float* vHat [[buffer(17)]],
                                   device float* vOut [[buffer(18)]],
                                   const device float* bodyRadius [[buffer(19)]],
                                   device float* bodySpeed [[buffer(20)]],
                                   const device int* articulationWorld [[buffer(21)]],
                                   const device float4* worldGravity [[buffer(22)]],
                                   const device CableJointGPU* cableJoints [[buffer(23)]],
                                   device float4* cableState [[buffer(24)]],
                                   device float* rodRecords [[buffer(25)]],  // jointCount * 148
                                   device float* abaAccum [[buffer(26)]],    // bodyCount * 48
                                   device float* bodyTwists [[buffer(27)]],  // bodyCount * 6 (lin3, ang3 at COM)
                                   device float* jointTauScratch [[buffer(28)]], // dofCount
                                   device float* jointMmatScratch [[buffer(29)]], // jointCount * 36
                                   uint tid [[thread_position_in_grid]],
                                   uint simdLane [[thread_index_in_simdgroup]],
                                   uint simdGroup [[simdgroup_index_in_threadgroup]],
                                   uint tgPos [[threadgroup_position_in_grid]],
                                   uint simdsPerTG [[simdgroups_per_threadgroup]]) {
    const uint slot = simdLane / 6u;
    const uint r = simdLane - slot * 6u;
    const uint baseLane = slot * 6u;
    const uint globalSimd = tgPos * simdsPerTG + simdGroup;
    const uint art = globalSimd * 5u + slot;
    const bool active = (slot < 5u) && (art < P.articulationCount);

    const int jStart = active ? T_AJS(art) : 0;
    const int jEnd = active ? T_AJS(art + 1) : 0;
    const int dofBase = active ? T_ADS(art) : 0;
    const int n = active ? T_ADC(art) : 0;
    const float dt = P.dt;
    const float3 gravity = (active && P.hasWorldGravity) ? worldGravity[art].xyz : float3(P.gravityX, P.gravityY, P.gravityZ);
    const bool isSpatialCable = active && ((T_ARF(art) & 64) != 0);
    const bool isInextCableArt = active && ((T_ARF(art) & 128) != 0);
    const bool prescribed = active && ((T_ARF(art) & 16) != 0);

    // Step 1: Lane 0 performs FK, motion sweep, body bias, and cable material linearization.
    if (active && r == 0) {
        for (int d = 0; d < n; ++d) {
            int g = dofBase + d;
            qdWork[g] = S_QD(g);
            jointTauScratch[g] = S_TAU(g);
        }
        if (!P.posesPublished)
            steel_forward_poses(P, topo, jointXp, jointXc, jointAxis, bodyCom, q, bodyQ, bodyComWorld, art);
        const float3 origin = bodyComWorld[T_JC(jStart)].xyz;
        artOrigin[art] = float4(origin, 0.0f);

        // Validate carried body momenta once for inextensible cable articulations.
        bool carriedOk = false;
        const uint carriedBase = 2u * P.jointCount;
        const uint validBase = carriedBase + 4u * P.bodyCount;
        if (isInextCableArt && dt > 0.0f) {
            carriedOk = cableState[validBase + art].x != 0.0f;
            if (carriedOk) {
                const device float* expected = (const device float*)(cableState + validBase + P.articulationCount);
                const int totalCoords = T_JQS(P.jointCount);
                for (int jj = jStart; jj < jEnd && carriedOk; ++jj) {
                    for (int cc = T_JQS(jj); cc < T_JQS(jj + 1); ++cc) {
                        if (q[cc] != expected[cc]) { carriedOk = false; break; }
                    }
                    for (int dd = T_JQD(jj); dd < T_JQD(jj + 1) && carriedOk; ++dd) {
                        if (qd[dd] != expected[totalCoords + dd]) { carriedOk = false; break; }
                    }
                }
                if (!carriedOk)
                    cableState[validBase + art].x = 0.0f;
            }
        }

        // Forward kinematics twist + bias + cable material linearization.
        for (int j = jStart; j < jEnd; ++j) {
            int parent = T_JP(j);
            int child = T_JC(j);
            int t = T_JT(j);
            int ds = T_JQD(j), de = T_JQD(j + 1), cs = T_JQS(j);
            int dc = de - ds;

            // Zero ABA accumulator for child body.
            device float* acc = abaAccum + uint(child) * ROD_ABA_ACCUM_FLOATS;
            for (uint k = 0; k < ROD_ABA_ACCUM_FLOATS; ++k) acc[k] = 0.0f;

            XForm xwpj = jointXp[j];
            if (parent >= 0) xwpj = xmul(bodyQ[parent], xwpj);
            float3 anchorLocal = xwpj.p.xyz - origin;
            float4 rot = xwpj.q;

            float3 vParLin = (parent >= 0) ? float3(bodyTwists[parent * 6 + 0], bodyTwists[parent * 6 + 1], bodyTwists[parent * 6 + 2]) : float3(0.0f);
            float3 vParAng = (parent >= 0) ? float3(bodyTwists[parent * 6 + 3], bodyTwists[parent * 6 + 4], bodyTwists[parent * 6 + 5]) : float3(0.0f);
            float3 eOff = (parent >= 0) ? (bodyComWorld[child].xyz - bodyComWorld[parent].xyz) : float3(0.0f);

            // Compute root-COM jointS (for steel_integrate) and child-COM velocity.
            float3 vjComLin = float3(0.0f), vjComAng = float3(0.0f);
            if (t == JOINT_FREE || (t == JOINT_CABLE && dc == 6)) {
                float3 pivot = (t == JOINT_FREE && parent < 0) ? float3(0.0f) : (bodyComWorld[child].xyz - origin);
                for (int a = 0; a < 3; ++a) {
                    float3 axis = qrot(rot, float3(a == 0, a == 1, a == 2));
                    device float* SL = jointS + (ds + a) * 6;
                    SL[0] = axis.x; SL[1] = axis.y; SL[2] = axis.z;
                    SL[3] = 0.0f; SL[4] = 0.0f; SL[5] = 0.0f;
                    float3 lin = cross(axis, -pivot);
                    device float* SA = jointS + (ds + 3 + a) * 6;
                    SA[0] = lin.x; SA[1] = lin.y; SA[2] = lin.z;
                    SA[3] = axis.x; SA[4] = axis.y; SA[5] = axis.z;
                }
                vjComLin = qrot(rot, float3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2]));
                vjComAng = qrot(rot, float3(qdWork[ds + 3], qdWork[ds + 4], qdWork[ds + 5]));
            } else if (t == JOINT_BALL || (t == JOINT_CABLE && dc == 3)) {
                float3 childArm = qrot(bodyQ[child].q, bodyCom[child].xyz - jointXc[j].p.xyz);
                for (int a = 0; a < 3; ++a) {
                    float3 axis = qrot(rot, float3(a == 0, a == 1, a == 2));
                    float3 lin = cross(axis, -anchorLocal);
                    device float* S = jointS + (ds + a) * 6;
                    S[0] = lin.x; S[1] = lin.y; S[2] = lin.z;
                    S[3] = axis.x; S[4] = axis.y; S[5] = axis.z;
                }
                vjComAng = qrot(rot, float3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2]));
                vjComLin = cross(vjComAng, childArm);
            } else if (t == JOINT_REVOLUTE) {
                float3 childArm = qrot(bodyQ[child].q, bodyCom[child].xyz - jointXc[j].p.xyz);
                float3 axis = qrot(rot, jointAxis[j].xyz);
                float3 lin = cross(axis, -anchorLocal);
                device float* S = jointS + ds * 6;
                S[0] = lin.x; S[1] = lin.y; S[2] = lin.z;
                S[3] = axis.x; S[4] = axis.y; S[5] = axis.z;
                vjComAng = axis * qdWork[ds];
                vjComLin = cross(vjComAng, childArm);
            } else if (t == JOINT_PRISMATIC) {
                float3 axis = qrot(rot, jointAxis[j].xyz);
                device float* S = jointS + ds * 6;
                S[0] = axis.x; S[1] = axis.y; S[2] = axis.z;
                S[3] = 0.0f; S[4] = 0.0f; S[5] = 0.0f;
                vjComLin = axis * qdWork[ds];
            }

            float3 vCom = vParLin + cross(vParAng, eOff) + vjComLin;
            float3 va = vParAng + vjComAng;
            bodyTwists[child * 6 + 0] = vCom.x;
            bodyTwists[child * 6 + 1] = vCom.y;
            bodyTwists[child * 6 + 2] = vCom.z;
            bodyTwists[child * 6 + 3] = va.x;
            bodyTwists[child * 6 + 4] = va.y;
            bodyTwists[child * 6 + 5] = va.z;
            bodySpeed[child] = length(vCom) + length(va) * bodyRadius[child];

            // Compute bias acceleration at child COM (zero for spatial cables & free root).
            float3 aCom = float3(0.0f), aAng = float3(0.0f);
            if (!isSpatialCable && !(t == JOINT_FREE && parent < 0)) {
                float3 aParLin = (parent >= 0) ? float3(abaAccum[uint(parent) * ROD_ABA_ACCUM_FLOATS + 42],
                                                        abaAccum[uint(parent) * ROD_ABA_ACCUM_FLOATS + 43],
                                                        abaAccum[uint(parent) * ROD_ABA_ACCUM_FLOATS + 44]) : float3(0.0f);
                float3 aParAng = (parent >= 0) ? float3(abaAccum[uint(parent) * ROD_ABA_ACCUM_FLOATS + 45],
                                                        abaAccum[uint(parent) * ROD_ABA_ACCUM_FLOATS + 46],
                                                        abaAccum[uint(parent) * ROD_ABA_ACCUM_FLOATS + 47]) : float3(0.0f);
                if (t == JOINT_CABLE && dc == 6) {
                    aAng = aParAng + cross(va, vjComAng);
                    aCom = aParLin + cross(aParAng, eOff) + cross(vParAng, cross(vParAng, eOff))
                         + 2.0f * cross(vParAng, vjComLin) + cross(vjComLin, vjComAng);
                } else if (t == JOINT_PRISMATIC) {
                    aAng = aParAng;
                    aCom = aParLin + cross(aParAng, eOff) + cross(vParAng, cross(vParAng, eOff))
                         + 2.0f * cross(vParAng, vjComLin);
                } else {
                    float3 childArm = qrot(bodyQ[child].q, bodyCom[child].xyz - jointXc[j].p.xyz);
                    aAng = aParAng + cross(vParAng, vjComAng);
                    aCom = aParLin + cross(aParAng, eOff) + cross(vParAng, cross(vParAng, eOff))
                         + 2.0f * cross(vParAng, vjComLin) + cross(vjComAng, cross(vjComAng, childArm));
                }
            }
            // Temporarily stash bias acceleration in acc[42..47] for children.
            acc[42] = aCom.x; acc[43] = aCom.y; acc[44] = aCom.z;
            acc[45] = aAng.x; acc[46] = aAng.y; acc[47] = aAng.z;

            // Body bias wrench at child COM.
            float4 rotation = bodyQ[child].q;
            float3 principal = bodyInertia[child].xyz;
            float m = bodyMass[child];
            float3 momentum = qrot(rotation, principal * qrot(qconj(rotation), va));
            float angularRate = max(P.jointAngularDamping, 0.0f);
            float3 torque = qrot(rotation, principal * qrot(qconj(rotation), aAng)) + cross(va, momentum) + angularRate * momentum;
            float drag = m * max(P.linearDamping, 0.0f);
#if STEEL_HAS_SCALED_GRAVITY
            float3 force = m * (aCom - gravity * bodyInertia[child].w) + drag * vCom;
#else
            float3 force = m * (aCom - gravity) + drag * vCom;
#endif
            if (carriedOk) {
                float3 cLin = cableState[carriedBase + 2u * uint(child)].xyz;
                float3 cAng = cableState[carriedBase + 2u * uint(child) + 1u].xyz;
                float invDt = 1.0f / dt;
                force -= (m * invDt) * (cLin - vCom);
                torque -= invDt * qrot(rotation, principal * qrot(qconj(rotation), cAng - va));
            }
            if (P.hasBodyWrenches) {
                const device packed_float3* wrench = (const device packed_float3*)(ctrlIn + 3 * P.dofCount + 6 * child);
                force -= float3(wrench[0]);
                torque -= float3(wrench[1]);
            }
            // Store initial bias wrench in acc[36..41].
            acc[36] = force.x; acc[37] = force.y; acc[38] = force.z;
            acc[39] = torque.x; acc[40] = torque.y; acc[41] = torque.z;

            // Cable material linearization: tau and 6x6 M_mat.
            device float* M = jointMmatScratch + uint(j) * 36u;
            for (uint k = 0; k < 36u; ++k) M[k] = 0.0f;
            if (t == JOINT_CABLE) {
                float4 qRest = cableJoints[j].restQ;
                float dahlLimit = cableJoints[j].dahlParams.x;
                float dahlDecay = cableJoints[j].dahlParams.y;
                bool hasDahl = (dahlLimit > 0.0f && dahlDecay > 0.0f);
                if (dc == 3) {
                    float4 qj = float4(S_Q(cs), S_Q(cs + 1), S_Q(cs + 2), S_Q(cs + 3));
                    RodAngularMeasure ang = rod_angular_measure(qj);
                    RodAngularMeasure ref = rod_angular_measure(qRest);
                    float3 a0 = rod_angle_delta(ang.alpha, ref.alpha);
                    if (hasDahl && cableState[2 * j].w == 0.0f) {
                        cableState[2 * j] = float4(a0, 1.0f);
                        cableState[2 * j + 1] = float4(0.0f);
                    }
                    float3 delta0 = hasDahl ? rod_angle_delta(a0, cableState[2 * j].xyz) : float3(0.0f);
                    float3 prevStress = hasDahl ? cableState[2 * j + 1].xyz : float3(0.0f);
                    float3 w = float3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2]);
                    float3 rate0 = float3(dot(ang.JwRow0, w), dot(ang.JwRow1, w), dot(ang.JwRow2, w));
                    float3 force0 = float3(0.0f);
                    float3 jwRows[3] = {ang.JwRow0, ang.JwRow1, ang.JwRow2};
                    for (int i = 0; i < 3; ++i) {
                        float k = D_PK(ds + i);
                        float2 dahl = hasDahl ? rod_dahl_terms(prevStress[i], delta0[i], dahlLimit, dahlDecay, k, rate0[i]) : float2(0.0f);
                        float dEff = D_PC(ds + i) + dt * (k + dahl.y);
                        force0[i] = -(k * a0[i] + dahl.x + dEff * rate0[i]);
                        float hd = dt * dEff;
                        float3 jr = jwRows[i];
                        for (int rr = 0; rr < 3; ++rr)
                            for (int cc = 0; cc < 3; ++cc)
                                M[rr * 6 + cc] += hd * jr[rr] * jr[cc];
                    }
                    float3 load0 = ang.JwRow0 * force0.x + ang.JwRow1 * force0.y + ang.JwRow2 * force0.z;
                    jointTauScratch[ds + 0] += load0.x;
                    jointTauScratch[ds + 1] += load0.y;
                    jointTauScratch[ds + 2] += load0.z;
                } else {
                    float3 p = float3(S_Q(cs), S_Q(cs + 1), S_Q(cs + 2));
                    float4 qj = float4(S_Q(cs + 3), S_Q(cs + 4), S_Q(cs + 5), S_Q(cs + 6));
                    RodAngularMeasure ang = rod_angular_measure(qj);
                    RodAngularMeasure ref = rod_angular_measure(qRest);
                    float3 a0 = rod_angle_delta(ang.alpha, ref.alpha);
                    if (hasDahl && cableState[2 * j].w == 0.0f) {
                        cableState[2 * j] = float4(a0, 1.0f);
                        cableState[2 * j + 1] = float4(0.0f);
                    }
                    float3 delta0 = hasDahl ? rod_angle_delta(a0, cableState[2 * j].xyz) : float3(0.0f);
                    float3 prevStress = hasDahl ? cableState[2 * j + 1].xyz : float3(0.0f);
                    float3 lever = qrot(qj, xpoint(xinv(jointXc[j]), bodyCom[child].xyz));
                    float3 vRel = float3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2]);
                    float3 w = float3(qdWork[ds + 3], qdWork[ds + 4], qdWork[ds + 5]);
                    float3 rateLin = vRel + cross(lever, w);
                    float3 rateAng = float3(dot(ang.JwRow0, w), dot(ang.JwRow1, w), dot(ang.JwRow2, w));
                    float3 forceLin = float3(0.0f), forceAng = float3(0.0f);
                    float3 skewRows[3] = {float3(0.0f, -lever.z, lever.y), float3(lever.z, 0.0f, -lever.x), float3(-lever.y, lever.x, 0.0f)};
                    for (int i = 0; i < 3; ++i) {
                        float k = D_PK(ds + i);
                        float dEff = D_PC(ds + i) + dt * k;
                        forceLin[i] = -(k * p[i] + dEff * rateLin[i]);
                        float hd = dt * dEff;
                        float3 sr = skewRows[i];
                        M[i * 6 + i] += hd;
                        for (int rr = 0; rr < 3; ++rr) {
                            M[i * 6 + (3 + rr)] += hd * sr[rr];
                            M[(3 + rr) * 6 + i] += hd * sr[rr];
                            for (int cc = 0; cc < 3; ++cc)
                                M[(3 + rr) * 6 + (3 + cc)] += hd * sr[rr] * sr[cc];
                        }
                    }
                    float3 jwRows[3] = {ang.JwRow0, ang.JwRow1, ang.JwRow2};
                    for (int i = 0; i < 3; ++i) {
                        float k = D_PK(ds + 3 + i);
                        float2 dahl = hasDahl ? rod_dahl_terms(prevStress[i], delta0[i], dahlLimit, dahlDecay, k, rateAng[i]) : float2(0.0f);
                        float dEff = D_PC(ds + 3 + i) + dt * (k + dahl.y);
                        forceAng[i] = -(k * a0[i] + dahl.x + dEff * rateAng[i]);
                        float hd = dt * dEff;
                        float3 jr = jwRows[i];
                        for (int rr = 0; rr < 3; ++rr)
                            for (int cc = 0; cc < 3; ++cc)
                                M[(3 + rr) * 6 + (3 + cc)] += hd * jr[rr] * jr[cc];
                    }
                    float3 loadAng = cross(forceLin, lever) + ang.JwRow0 * forceAng.x + ang.JwRow1 * forceAng.y + ang.JwRow2 * forceAng.z;
                    jointTauScratch[ds + 0] += forceLin.x;
                    jointTauScratch[ds + 1] += forceLin.y;
                    jointTauScratch[ds + 2] += forceLin.z;
                    jointTauScratch[ds + 3] += loadAng.x;
                    jointTauScratch[ds + 4] += loadAng.y;
                    jointTauScratch[ds + 5] += loadAng.z;
                }
            } else if (t == JOINT_REVOLUTE || t == JOINT_PRISMATIC) {
                float qj = S_Q(cs);
                float qdj = qdWork[ds];
                // Implicit PD drive with effort bound
                float ke = D_KE(ds), kd = D_KD(ds);
                if (ke > 0.0f || kd > 0.0f) {
                    float tp = S_TP(ds), tv = S_TV(ds);
                    float raw = ke * (tp - qj) + kd * (tv - qdj);
                    float eff = fabs(D_EFF(ds));
                    bool bounded = (eff > 0.0f && isfinite(eff));
                    if (bounded && fabs(raw) > eff) {
                        jointTauScratch[ds] += copysign(eff, raw);
                    } else {
                        jointTauScratch[ds] += raw;
                        M[0] += dt * (dt * ke + kd);
                    }
                }
                // Passive joint spring + damping
                float pk = D_PK(ds), pc = D_PC(ds);
                if (pk > 0.0f || pc > 0.0f) {
                    float sref = D_SREF(ds);
                    jointTauScratch[ds] += pk * (sref - qj) - pc * qdj;
                    M[0] += dt * (dt * pk + pc);
                }
                // Implicit unilateral joint limits
                float lo = D_LOW(ds), hi = D_HIGH(ds);
                float qPred = qj + dt * qdj;
                if (isfinite(lo) && qPred < lo) {
                    float kLim = max(2000.0f, 10.0f * max(ke, pk));
                    float cLim = max(20.0f, 2.0f * dt * kLim);
                    jointTauScratch[ds] += kLim * (lo - qj) - cLim * qdj;
                    M[0] += dt * (dt * kLim + cLim);
                } else if (isfinite(hi) && qPred > hi) {
                    float kLim = max(2000.0f, 10.0f * max(ke, pk));
                    float cLim = max(20.0f, 2.0f * dt * kLim);
                    jointTauScratch[ds] += kLim * (hi - qj) - cLim * qdj;
                    M[0] += dt * (dt * kLim + cLim);
                }
            }
        }
    }
    // Synchronize all 6 lanes of this articulation after lane 0's prelude.
    simdgroup_barrier(mem_flags::mem_device);

    if (!active)
        return;
    if (prescribed) {
        if (r == 0) {
            for (int d = 0; d < n; ++d) {
                vHat[dofBase + d] = qdWork[dofBase + d];
                vOut[dofBase + d] = qdWork[dofBase + d];
            }
        }
        return;
    }

    // Step 2: Leaf-to-root O(N) ABA factorization (6 lanes per tree).
    for (int j = jEnd - 1; j >= jStart; --j) {
        int parent = T_JP(j);
        int child = T_JC(j);
        int t = T_JT(j);
        int ds = T_JQD(j), de = T_JQD(j + 1);
        int dc = de - ds;
        float3 eOff = (parent >= 0) ? (bodyComWorld[child].xyz - bodyComWorld[parent].xyz) : float3(0.0f);

        // Load child body world inertia at child COM + accumulated child I_red.
        float dampingTime = steel_drag_time(max(P.linearDamping, P.jointAngularDamping), dt);
        float linearScale = 1.0f + dampingTime * max(P.linearDamping, 0.0f);
        float angularScale = 1.0f + dampingTime * max(P.jointAngularDamping, 0.0f);
        float4 rotB = bodyQ[child].q;
        float3 principal = bodyInertia[child].xyz * angularScale;
        float m = bodyMass[child] * linearScale;
        float3x3 R = float3x3(qrot(rotB, float3(1, 0, 0)),
                              qrot(rotB, float3(0, 1, 0)),
                              qrot(rotB, float3(0, 0, 1)));
        float3x3 Iw = float3x3(R[0] * principal.x, R[1] * principal.y, R[2] * principal.z) * transpose(R);

        device float* acc = abaAccum + uint(child) * ROD_ABA_ACCUM_FLOATS;
        float rowIa[6];
        for (uint c = 0; c < 6; ++c) {
            float self = 0.0f;
            if (r < 3 && c == r) self = m;
            else if (r >= 3 && c >= 3) self = Iw[c - 3][r - 3];
            rowIa[c] = self + acc[r * 6 + c];
        }
        float pa = acc[36 + r];

        device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
        if (r == 0) {
            rec[144] = eOff.x; rec[145] = eOff.y; rec[146] = eOff.z; rec[147] = 0.0f;
        }

        if (dc == 0) {
            // FIXED joint: pass full (I_a, p_a) to parent; B = T_f(e), W = S = Q = 0.
            float rowZ[6] = {0, 0, 0, 0, 0, 0};
            float rowId[6];
            for (uint c = 0; c < 6; ++c) rowId[c] = (c == r) ? 1.0f : 0.0f;
            float rowB[6];
            rod_shift_wrench_left(rowId, eOff, r, baseLane, rowB);
            rod_store_mat(rec + 0, r, rowB);
            rod_store_mat(rec + 36, r, rowZ);
            rod_store_mat(rec + 72, r, rowZ);
            rod_store_mat(rec + 108, r, rowZ);
            if (parent >= 0) {
                float rowTmp[6], rowShifted[6];
                rod_shift_wrench_left(rowIa, eOff, r, baseLane, rowTmp);
                rod_shift_wrench_right(rowTmp, eOff, rowShifted);
                float pShifted = rod_shift_wrench_vec(pa, eOff, r, baseLane);
                device float* pAcc = abaAccum + uint(parent) * ROD_ABA_ACCUM_FLOATS;
                for (uint c = 0; c < 6; ++c) pAcc[r * 6 + c] += rowShifted[c];
                pAcc[36 + r] += pShifted;
            }
            continue;
        }

        // Build child-COM motion subspace S (6 x dc, zero-padded to 6x6).
        XForm xwpj = jointXp[j];
        if (parent >= 0) xwpj = xmul(bodyQ[parent], xwpj);
        float4 rotP = xwpj.q;
        float rowS[6] = {0, 0, 0, 0, 0, 0};
        if (dc == 6) {
            // In child-COM frame: S = blockdiag(R_p, R_p) (orthogonal!).
            float3 col = qrot(rotP, float3((r % 3) == 0, (r % 3) == 1, (r % 3) == 2));
            // Wait: row r of R_p is column r of R_p^T = qrot(qconj(rotP), e_{r%3})!
            float3 rowRp = qrot(qconj(rotP), float3((r % 3) == 0, (r % 3) == 1, (r % 3) == 2));
            if (r < 3) {
                rowS[0] = rowRp.x; rowS[1] = rowRp.y; rowS[2] = rowRp.z;
            } else {
                rowS[3] = rowRp.x; rowS[4] = rowRp.y; rowS[5] = rowRp.z;
            }
            (void)col;
        } else if (dc == 1) {
            float3 axis = qrot(rotP, jointAxis[j].xyz);
            if (t == JOINT_PRISMATIC) {
                if (r < 3) rowS[0] = axis[r];
            } else {
                float3 childArm = qrot(rotB, bodyCom[child].xyz - jointXc[j].p.xyz);
                if (r < 3) rowS[0] = cross(axis, childArm)[r];
                else rowS[0] = axis[r - 3];
            }
        } else {
            // dc == 3 (inextensible cable / ball): S = [[ [childArm]_x^T R_p ], [ R_p ]]
            // Column a of S is (axis_a x childArm, axis_a).
            float3 childArm = qrot(rotB, bodyCom[child].xyz - jointXc[j].p.xyz);
            for (uint a = 0; a < 3; ++a) {
                float3 axis = qrot(rotP, float3(a == 0, a == 1, a == 2));
                if (r < 3) rowS[a] = cross(axis, childArm)[r];
                else rowS[a] = axis[r - 3];
            }
        }

        // U = I_a * S (6 x 6, cols >= dc are 0)
        float rowU[6];
        rod_matmul6(rowIa, rowS, baseLane, rowU);

        // K = M_mat + diag(armature)
        const device float* M = jointMmatScratch + uint(j) * 36u;
        float rowK[6];
        for (uint c = 0; c < 6; ++c) {
            float arm = (r == c && int(r) < dc) ? D_ARM(ds + int(r)) : 0.0f;
            rowK[c] = (int(r) < dc && int(c) < dc) ? (M[r * 6 + c] + arm) : 0.0f;
        }

        // D = S^T * U + K (padded with identity past dc)
        float rowD[6];
        rod_matmul6_AT(rowS, rowU, r, baseLane, rowD);
        for (uint c = 0; c < 6; ++c) {
            if (int(r) < dc && int(c) < dc) {
                rowD[c] += rowK[c];
                if (r == c) rowD[c] *= (1.0f + P.massLoad);
            } else {
                rowD[c] = (r == c) ? 1.0f : 0.0f;
            }
        }

        // Dinv = D^-1 via 6-lane Gauss-Jordan
        float rowDinv[6];
        rod_gj6(rowD, r, baseLane, rowDinv);
        // Zero out rows/cols >= dc in Dinv so padded identity never leaks.
        if (int(r) >= dc) {
            for (uint c = 0; c < 6; ++c) rowDinv[c] = 0.0f;
        } else {
            for (uint c = uint(dc); c < 6; ++c) rowDinv[c] = 0.0f;
        }

        // W_u = U * Dinv (6 x 6), W = -Dinv * S^T (6 x 6)
        float rowWu[6];
        rod_matmul6(rowU, rowDinv, baseLane, rowWu);
        float rowW[6];
        rod_matmul6_T(rowDinv, rowS, baseLane, rowW);
        for (uint c = 0; c < 6; ++c) rowW[c] = -rowW[c];

        // P = I - W_u * S^T = I + U * W
        float rowP[6];
        rod_matmul6_T(rowWu, rowS, baseLane, rowP);
        for (uint c = 0; c < 6; ++c) rowP[c] = ((c == r) ? 1.0f : 0.0f) - rowP[c];

        // B = T_f(e) * P
        float rowB[6];
        rod_shift_wrench_left(rowP, eOff, r, baseLane, rowB);

        // Q = -Dinv * U^T * T_v(e) = -W_u^T * T_v(e)
        float rowWuT[6];
        rod_transpose6(rowWu, r, baseLane, rowWuT);
        for (uint c = 0; c < 6; ++c) rowWuT[c] = -rowWuT[c];
        float rowQ[6];
        rod_shift_wrench_right(rowWuT, eOff, rowQ);

        // Store chain record CR[j] = (B, W, S, Q, e)
        rod_store_mat(rec + 0, r, rowB);
        rod_store_mat(rec + 36, r, rowW);
        rod_store_mat(rec + 72, r, rowS);
        rod_store_mat(rec + 108, r, rowQ);

        // Unconstrained joint RHS u = tau - S^T * p_a, and dInvU = Dinv * u
        float rowST[6];
        rod_transpose6(rowS, r, baseLane, rowST);
        float stPa = rod_matvec6(rowST, pa, baseLane);
        float tau_r = (int(r) < dc) ? jointTauScratch[ds + int(r)] : 0.0f;
        float u_r = (int(r) < dc) ? (tau_r - stPa) : 0.0f;
        float dInvU_r = rod_matvec6(rowDinv, u_r, baseLane);
        // Stash dInvU_r in acc[42 + r] for the root-to-leaf pass!
        acc[42 + r] = dInvU_r;

        if (parent >= 0) {
            // Cancellation-free reduced articulated inertia I_red:
            float rowIred[6];
            if (dc == 6) {
                // I_red = 0.5 * (W_u * K * S^T + transpose)
                float rowWuK[6];
                rod_matmul6(rowWu, rowK, baseLane, rowWuK);
                rod_matmul6_T(rowWuK, rowS, baseLane, rowIred);
                rod_symmetrize6(rowIred, r, baseLane);
            } else {
                // Joseph form: I_red = P * I_a * P^T + W_u * K * W_u^T
                float rowPIa[6], rowTerm1[6], rowWuK[6], rowTerm2[6];
                rod_matmul6(rowP, rowIa, baseLane, rowPIa);
                rod_matmul6_T(rowPIa, rowP, baseLane, rowTerm1);
                rod_matmul6(rowWu, rowK, baseLane, rowWuK);
                rod_matmul6_T(rowWuK, rowWu, baseLane, rowTerm2);
                for (uint c = 0; c < 6; ++c) rowIred[c] = rowTerm1[c] + rowTerm2[c];
                rod_symmetrize6(rowIred, r, baseLane);
            }
            float rowTmp[6], rowShifted[6];
            rod_shift_wrench_left(rowIred, eOff, r, baseLane, rowTmp);
            rod_shift_wrench_right(rowTmp, eOff, rowShifted);

            float pPassed = pa + rod_matvec6(rowU, dInvU_r, baseLane);
            float pShifted = rod_shift_wrench_vec(pPassed, eOff, r, baseLane);

            device float* pAcc = abaAccum + uint(parent) * ROD_ABA_ACCUM_FLOATS;
            for (uint c = 0; c < 6; ++c) pAcc[r * 6 + c] += rowShifted[c];
            pAcc[36 + r] += pShifted;
        }
    }

    // Step 3: Root-to-leaf O(N) unconstrained velocity vHat & initial body COM twists.
    // Reuse acc[36..41] to store each body's COM acceleration a_c.
    for (int j = jStart; j < jEnd; ++j) {
        int parent = T_JP(j);
        int child = T_JC(j);
        int ds = T_JQD(j), de = T_JQD(j + 1);
        int dc = de - ds;
        const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
        float3 eOff = float3(rec[144], rec[145], rec[146]);

        float aPar = (parent >= 0) ? abaAccum[uint(parent) * ROD_ABA_ACCUM_FLOATS + 36 + r] : 0.0f;
        float aParShifted = rod_shift_twist_vec(aPar, eOff, r, baseLane);

        float rowS[6], rowQ[6];
        for (uint c = 0; c < 6; ++c) {
            rowS[c] = rec[72 + r * 6 + c];
            rowQ[c] = rec[108 + r * 6 + c];
        }
        float dInvU_r = abaAccum[uint(child) * ROD_ABA_ACCUM_FLOATS + 42 + r];
        // Q = -Dinv * U^T * T_v(e), so Q * aPar = -Dinv * U^T * aParShifted!
        float qdd_r = (int(r) < dc) ? (dInvU_r + rod_matvec6(rowQ, aPar, baseLane)) : 0.0f;
        float aChild = aParShifted + rod_matvec6(rowS, qdd_r, baseLane);
        abaAccum[uint(child) * ROD_ABA_ACCUM_FLOATS + 36 + r] = aChild;

        float vH = 0.0f;
        if (int(r) < dc) {
            vH = qdWork[ds + int(r)] + dt * qdd_r;
            vHat[ds + int(r)] = vH;
            vOut[ds + int(r)] = vH;
        }
        // Compute predicted body COM twist from vHat: twist_c = T_v(e) * twist_p + S * vHat
        float vPar = (parent >= 0) ? bodyTwists[uint(parent) * 6u + r] : 0.0f;
        float vChild = rod_shift_twist_vec(vPar, eOff, r, baseLane) + rod_matvec6(rowS, vH, baseLane);
        bodyTwists[uint(child) * 6u + r] = vChild;
    }
}

// ════════════════════════════════════════════════════════════════════════
// Kernel 2: Build compact RodContactUnits & count jointShare (1 TG / world)
// ════════════════════════════════════════════════════════════════════════
kernel void steel_rod_aba_collect_contacts(constant Params& P [[buffer(0)]],
                                           const device StagedPair* staged [[buffer(1)]],
                                           const device int* worldPairStart [[buffer(2)]],
                                           const device int* pairBodyA [[buffer(3)]],
                                           const device int* pairBodyB [[buffer(4)]],
                                           const device float4* bodyComWorld [[buffer(5)]],
                                           const device int* bodyJoint [[buffer(6)]],
                                           const device int* jointArticulation [[buffer(7)]],
                                           const device int* jointAncestor [[buffer(8)]],
                                           const device float* bodyTwists [[buffer(9)]],
                                           device RodContactUnit* units [[buffer(10)]],
                                           device int* worldUnitCount [[buffer(11)]],
                                           device int* jointShare [[buffer(12)]],
                                           device int* bodyContactMark [[buffer(13)]],
                                           device int* artTouched [[buffer(14)]],
                                           const device int* artWorldStart [[buffer(15)]],
                                           const device int* artJointStart [[buffer(16)]],
                                           const device int* jointChild [[buffer(17)]],
                                           constant uint& maxUnitsPerWorld [[buffer(18)]],
                                           device int* bodyUnitHead [[buffer(19)]],
                                           device int* unitNext [[buffer(20)]],
                                           device int* twoBodyUnits [[buffer(21)]],
                                           device int* worldTwoBodyCount [[buffer(22)]],
                                           uint w [[thread_position_in_grid]]) {
    if (w >= P.worldCount)
        return;

    // Clear per-world marks for this world's articulations/joints/bodies.
    int a0 = artWorldStart[w], a1 = artWorldStart[w + 1];
    for (int a = a0; a < a1; ++a) {
        artTouched[a] = 0;
        for (int j = artJointStart[a]; j < artJointStart[a + 1]; ++j) {
            jointShare[j] = 0;
            int child = jointChild[j];
            bodyContactMark[child] = 0;
            bodyUnitHead[child] = -1;
        }
    }

    int count = 0;
    int twoCount = 0;
    int p0 = worldPairStart[w], p1 = worldPairStart[w + 1];
    device RodContactUnit* out = units + w * maxUnitsPerWorld;
    device int* wNext = unitNext + w * maxUnitsPerWorld;
    device int* wTwo = twoBodyUnits + w * maxUnitsPerWorld;
    for (int pair = p0; pair < p1; ++pair) {
        int bA = pairBodyA[pair];
        int bB = pairBodyB[pair];
        int artA = (bA >= 0) ? jointArticulation[bodyJoint[bA]] : -1;
        int artB = (bB >= 0) ? jointArticulation[bodyJoint[bB]] : -1;
        for (int s = 0; s < SLOTS_PER_PAIR; ++s) {
            StagedContact c = staged[pair].contacts[s];
            if (c.normal.w == 0.0f)
                continue;
            float3 n = c.normal.xyz;
            float phi = dot(c.pointB.xyz - c.pointA.xyz, n);
            if (uint(count) >= maxUnitsPerWorld)
                break;

            float3 rA = (bA >= 0) ? (c.pointA.xyz - bodyComWorld[bA].xyz) : float3(0.0f);
            float3 rB = (bB >= 0) ? (c.pointB.xyz - bodyComWorld[bB].xyz) : float3(0.0f);

            // Orthonormal tangent basis (t1, t2) orthogonal to normal n.
            float3 ref = (fabs(n.x) < 0.9f) ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
            float3 t1 = normalize(cross(ref, n));
            float3 t2 = cross(n, t1);

            // Position-pass normal target velocity (exact Baumgarte + speculative gap).
            float rhsN = 0.0f;
            if (phi < 0.0f) {
                float recovery = (-P.beta * phi) / P.dt;
                rhsN = min(recovery, P.maxDepenetrationVelocity);
            } else if (phi > 0.0f) {
                float scale = (P.impactTargets == 0) ? P.contactSpecScale : 1.0f;
                rhsN = -scale * phi / P.dt;
            }

            RodContactUnit u;
            u.bodies = int4(bA, bB, artA, artB);
            u.rA = float4(rA, phi);
            u.rB = float4(rB, c.material.x); // mu
            u.normal = float4(n, rhsN);
            u.tangent1 = float4(t1, 0.0f);
            u.tangent2 = float4(t2, 0.0f);
            u.solve = float4(0.0f);
            int idx = count++;
            out[idx] = u;
            if (bA >= 0 && bB < 0) {
                wNext[idx] = bodyUnitHead[bA];
                bodyUnitHead[bA] = idx;
            } else if (bB >= 0 && bA < 0) {
                wNext[idx] = bodyUnitHead[bB];
                bodyUnitHead[bB] = idx;
            } else if (bA >= 0 && bB >= 0) {
                wTwo[twoCount++] = idx;
            }

            if (bA >= 0 && bodyContactMark[bA] == 0) {
                bodyContactMark[bA] = 1;
                artTouched[artA] = 1;
                for (int jj = bodyJoint[bA]; jj >= 0; jj = jointAncestor[jj])
                    jointShare[jj] += 1;
            }
            if (bB >= 0 && bodyContactMark[bB] == 0) {
                bodyContactMark[bB] = 1;
                artTouched[artB] = 1;
                for (int jj = bodyJoint[bB]; jj >= 0; jj = jointAncestor[jj])
                    jointShare[jj] += 1;
            }
        }
    }
    worldUnitCount[w] = count;
    worldTwoBodyCount[w] = twoCount;
}

// ════════════════════════════════════════════════════════════════════════
// Kernel 3: O(N) Body Response R_split (5 trees / SIMD group, 6 lanes/tree)
// ════════════════════════════════════════════════════════════════════════
kernel void steel_rod_aba_response(constant Params& P [[buffer(0)]],
                                   const device int* topo [[buffer(1)]],
                                   const device float* rodRecords [[buffer(2)]],
                                   const device int* jointShare [[buffer(3)]],
                                   const device int* artTouched [[buffer(4)]],
                                   device float* bodyRespSplit [[buffer(5)]], // bodyCount * 36
                                   uint simdLane [[thread_index_in_simdgroup]],
                                   uint simdGroup [[simdgroup_index_in_threadgroup]],
                                   uint tgPos [[threadgroup_position_in_grid]],
                                   uint simdsPerTG [[simdgroups_per_threadgroup]]) {
    const uint slot = simdLane / 6u;
    const uint r = simdLane - slot * 6u;
    const uint baseLane = slot * 6u;
    const uint globalSimd = tgPos * simdsPerTG + simdGroup;
    const uint art = globalSimd * 5u + slot;
    if (slot >= 5u || art >= P.articulationCount)
        return;
    if (artTouched[art] == 0)
        return;

    const int jStart = T_AJS(art);
    const int jEnd = T_AJS(art + 1);
    for (int j = jStart; j < jEnd; ++j) {
        int parent = T_JP(j);
        int child = T_JC(j);
        const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
        float rowB[6], rowW[6], rowS[6];
        for (uint c = 0; c < 6; ++c) {
            rowB[c] = rec[0 + r * 6 + c];
            rowW[c] = rec[36 + r * 6 + c];
            rowS[c] = rec[72 + r * 6 + c];
        }
        // local = -S * W = S * D^-1 * S^T
        float rowSW[6];
        rod_matmul6(rowS, rowW, baseLane, rowSW);
        float wgt = float(max(jointShare[j], 1));
        float rowRs[6];
        if (parent >= 0) {
            const device float* pResp = bodyRespSplit + uint(parent) * 36u;
            float rowRp[6];
            for (uint c = 0; c < 6; ++c) rowRp[c] = pResp[r * 6 + c];
            // R_c = B^T * R_p * B + wgt * (-S * W)
            float rowBtRp[6];
            rod_matmul6_AT(rowB, rowRp, r, baseLane, rowBtRp);
            rod_matmul6(rowBtRp, rowB, baseLane, rowRs);
            for (uint c = 0; c < 6; ++c) rowRs[c] -= wgt * rowSW[c];
        } else {
            for (uint c = 0; c < 6; ++c) rowRs[c] = -wgt * rowSW[c];
        }
        rod_store_mat(bodyRespSplit + uint(child) * 36u, r, rowRs);
    }
}

// Helper: evaluate J^T * R * J for a 6-DOF contact wrench (dir, r x dir)
inline float rod_contact_diag(const device float* R, float3 dir, float3 arm) {
    float3 trq = cross(arm, dir);
    float f[6] = {dir.x, dir.y, dir.z, trq.x, trq.y, trq.z};
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) {
        float ri = 0.0f;
        for (int j = 0; j < 6; ++j) ri = fma(R[i * 6 + j], f[j], ri);
        s = fma(f[i], ri, s);
    }
    return s;
}

// Helper: apply deltaTwist = R * (sign * dl * [dir, arm x dir]) to bodyTwist
inline void rod_apply_local_twist(device float* bodyTwists, const device float* R,
                                  int body, float sdl, float3 dir, float3 arm,
                                  device float* bodyImpulses) {
    float3 f = sdl * dir;
    float3 t = cross(arm, f);
    float w[6] = {f.x, f.y, f.z, t.x, t.y, t.z};
    device float* bt = bodyTwists + uint(body) * 6u;
    device float* bi = bodyImpulses + uint(body) * 6u;
    for (int i = 0; i < 6; ++i) {
        float acc = 0.0f;
        for (int j = 0; j < 6; ++j) acc = fma(R[i * 6 + j], w[j], acc);
        bt[i] += acc;
        bi[i] += w[i];
    }
}

// ════════════════════════════════════════════════════════════════════════
// Kernel 4: Fused Body-Twist PGS + O(N) ABA Tree Propagation
// ════════════════════════════════════════════════════════════════════════
kernel void steel_rod_aba_solve(constant Params& P [[buffer(0)]],
                                const device int* topo [[buffer(1)]],
                                const device float* rodRecords [[buffer(2)]],
                                const device float* bodyRespSplit [[buffer(3)]],
                                const device int* artWorldStart [[buffer(4)]],
                                const device int* artTouched [[buffer(5)]],
                                device RodContactUnit* units [[buffer(6)]],
                                const device int* worldUnitCount [[buffer(7)]],
                                device float* bodyTwists [[buffer(8)]],   // bodyCount * 6
                                device float* bodyImpulses [[buffer(9)]], // bodyCount * 6
                                device float* bodyExtra [[buffer(10)]],    // bodyCount * 12 (p_extra[6], d_twist[6])
                                device float* vOut [[buffer(11)]],
                                constant uint2& solveConfig [[buffer(12)]], // x = maxUnitsPerWorld, y = simdsPerWorld
                                const device int* bodyUnitHead [[buffer(13)]],
                                const device int* unitNext [[buffer(14)]],
                                const device int* twoBodyUnits [[buffer(15)]],
                                const device int* worldTwoBodyCount [[buffer(16)]],
                                const device int* worldBodyStart [[buffer(17)]],
                                uint tidInTG [[thread_index_in_threadgroup]],
                                uint simdLane [[thread_index_in_simdgroup]],
                                uint simdGroup [[simdgroup_index_in_threadgroup]],
                                uint tgPos [[threadgroup_position_in_grid]],
                                uint simdsPerTG [[simdgroups_per_threadgroup]]) {
    const uint maxUnitsPerWorld = solveConfig.x;
    const uint simdsPerWorld = solveConfig.y;
    const bool multiSimd = (simdsPerWorld > 1u);
    const uint w = multiSimd ? tgPos : (tgPos * simdsPerTG + simdGroup);
    if (w >= P.worldCount)
        return;
    const int unitCount = worldUnitCount[w];
    if (unitCount <= 0)
        return;

    const uint tidInWorld = multiSimd ? tidInTG : simdLane;
    const uint nThreadsInWorld = multiSimd ? (simdsPerWorld * 32u) : 32u;
    const uint simdInWorld = multiSimd ? simdGroup : 0u;

    device RodContactUnit* wUnits = units + w * maxUnitsPerWorld;
    const device int* wNext = unitNext + w * maxUnitsPerWorld;
    const device int* wTwo = twoBodyUnits + w * maxUnitsPerWorld;
    const int twoCount = worldTwoBodyCount[w];
    const int a0 = artWorldStart[w], a1 = artWorldStart[w + 1];
    const int b0 = worldBodyStart[w], b1 = worldBodyStart[w + 1];

    // Precompute contact diagonals in parallel across all threads in this world!
    for (int i = int(tidInWorld); i < unitCount; i += int(nThreadsInWorld)) {
        RodContactUnit u = wUnits[i];
        int bA = u.bodies.x, bB = u.bodies.y;
        float dN = P.cfm, dT1 = P.cfm, dT2 = P.cfm;
        if (bA >= 0) {
            const device float* RA = bodyRespSplit + uint(bA) * 36u;
            dN += rod_contact_diag(RA, u.normal.xyz, u.rA.xyz);
            dT1 += rod_contact_diag(RA, u.tangent1.xyz, u.rA.xyz);
            dT2 += rod_contact_diag(RA, u.tangent2.xyz, u.rA.xyz);
        }
        if (bB >= 0) {
            const device float* RB = bodyRespSplit + uint(bB) * 36u;
            dN += rod_contact_diag(RB, u.normal.xyz, u.rB.xyz);
            dT1 += rod_contact_diag(RB, u.tangent1.xyz, u.rB.xyz);
            dT2 += rod_contact_diag(RB, u.tangent2.xyz, u.rB.xyz);
        }
        wUnits[i].tangent1.w = dN;
        wUnits[i].tangent2.w = dT1;
        wUnits[i].solve.x = dT2;
    }

    // Zero bodyImpulses for all bodies in this world in parallel.
    for (int b = b0 + int(tidInWorld); b < b1; b += int(nThreadsInWorld)) {
        for (uint k = 0; k < 6u; ++k) bodyImpulses[uint(b) * 6u + k] = 0.0f;
    }
    if (multiSimd) threadgroup_barrier(mem_flags::mem_device);
    else simdgroup_barrier(mem_flags::mem_device);

    const uint slot = simdLane / 6u;
    const uint r = simdLane - slot * 6u;
    const uint baseLane = slot * 6u;
    const uint iters = max(P.iterations, 1u);
    const int artStride = int(simdsPerWorld) * 5;

    for (uint iter = 0; iter < iters; ++iter) {
        // 1a. Parallel single-body (ground/static) contact sweep across all threads in world!
        // Different bodies are 100% independent until Step 2 ABA propagation.
        for (int b = b0 + int(tidInWorld); b < b1; b += int(nThreadsInWorld)) {
            int head = bodyUnitHead[b];
            if (head < 0) continue;
            const device float* R = bodyRespSplit + uint(b) * 36u;
            float bt[6];
            for (int k = 0; k < 6; ++k) bt[k] = bodyTwists[uint(b) * 6u + k];
            float imp[6] = {0, 0, 0, 0, 0, 0};

            for (int idx = head; idx >= 0; idx = wNext[idx]) {
                RodContactUnit u = wUnits[idx];
                bool isA = (u.bodies.x == b);
                float sgn = isA ? -1.0f : 1.0f;
                float3 arm = isA ? u.rA.xyz : u.rB.xyz;

                float3 vP = float3(bt[0], bt[1], bt[2]) + cross(float3(bt[3], bt[4], bt[5]), arm);
                float3 vRel = isA ? (-vP) : vP;

                float dN = u.tangent1.w;
                float lamN = u.solve.y;
                if (dN > 1.0e-12f) {
                    float vn = dot(u.normal.xyz, vRel);
                    float newN = max(lamN + P.omega * (u.normal.w - vn) / dN, 0.0f);
                    float dlN = newN - lamN;
                    if (dlN != 0.0f) {
                        lamN = newN;
                        float3 f = (sgn * dlN) * u.normal.xyz;
                        float3 t = cross(arm, f);
                        float w6[6] = {f.x, f.y, f.z, t.x, t.y, t.z};
                        for (int rr = 0; rr < 6; ++rr) {
                            float acc = 0.0f;
                            for (int cc = 0; cc < 6; ++cc) acc = fma(R[rr * 6 + cc], w6[cc], acc);
                            bt[rr] += acc;
                            imp[rr] += w6[rr];
                        }
                    }
                }

                float mu = u.rB.w;
                float lamT1 = u.solve.z, lamT2 = u.solve.w;
                if (P.frictionEnabled != 0 && mu > 0.0f && lamN > 0.0f) {
                    float3 vP2 = float3(bt[0], bt[1], bt[2]) + cross(float3(bt[3], bt[4], bt[5]), arm);
                    float3 vRel2 = isA ? (-vP2) : vP2;
                    float dT1 = u.tangent2.w, dT2 = u.solve.x;
                    float cand1 = (dT1 > 1.0e-12f) ? (lamT1 - P.omega * dot(u.tangent1.xyz, vRel2) / dT1) : lamT1;
                    float cand2 = (dT2 > 1.0e-12f) ? (lamT2 - P.omega * dot(u.tangent2.xyz, vRel2) / dT2) : lamT2;
                    float limit = mu * lamN;
                    float mag = sqrt(cand1 * cand1 + cand2 * cand2);
                    if (mag > limit && mag > 1.0e-12f) {
                        float scale = limit / mag;
                        cand1 *= scale;
                        cand2 *= scale;
                    }
                    float dl1 = cand1 - lamT1;
                    float dl2 = cand2 - lamT2;
                    if (dl1 != 0.0f || dl2 != 0.0f) {
                        lamT1 = cand1;
                        lamT2 = cand2;
                        float3 f = sgn * (dl1 * u.tangent1.xyz + dl2 * u.tangent2.xyz);
                        float3 t = cross(arm, f);
                        float w6[6] = {f.x, f.y, f.z, t.x, t.y, t.z};
                        for (int rr = 0; rr < 6; ++rr) {
                            float acc = 0.0f;
                            for (int cc = 0; cc < 6; ++cc) acc = fma(R[rr * 6 + cc], w6[cc], acc);
                            bt[rr] += acc;
                            imp[rr] += w6[rr];
                        }
                    }
                }
                wUnits[idx].solve.y = lamN;
                wUnits[idx].solve.z = lamT1;
                wUnits[idx].solve.w = lamT2;
            }
            for (int k = 0; k < 6; ++k) {
                bodyTwists[uint(b) * 6u + k] = bt[k];
                bodyImpulses[uint(b) * 6u + k] += imp[k];
            }
        }
        if (twoCount > 0) {
            if (multiSimd) threadgroup_barrier(mem_flags::mem_device);
            else simdgroup_barrier(mem_flags::mem_device);
            // 1b. Two-body (dynamic-dynamic) contact sweep (sub-iterated when small for pinch convergence).
            if (tidInWorld == 0) {
                int subIters = (twoCount <= 32) ? 4 : 1;
                for (int sub = 0; sub < subIters; ++sub) {
                for (int ti = 0; ti < twoCount; ++ti) {
                    int i = wTwo[ti];
                    RodContactUnit u = wUnits[i];
                    int bA = u.bodies.x, bB = u.bodies.y;
                    float3 vA = float3(bodyTwists[bA * 6 + 0], bodyTwists[bA * 6 + 1], bodyTwists[bA * 6 + 2]) + cross(float3(bodyTwists[bA * 6 + 3], bodyTwists[bA * 6 + 4], bodyTwists[bA * 6 + 5]), u.rA.xyz);
                    float3 vB = float3(bodyTwists[bB * 6 + 0], bodyTwists[bB * 6 + 1], bodyTwists[bB * 6 + 2]) + cross(float3(bodyTwists[bB * 6 + 3], bodyTwists[bB * 6 + 4], bodyTwists[bB * 6 + 5]), u.rB.xyz);
                    float3 vRel = vB - vA;

                    float dN = u.tangent1.w;
                    float lamN = u.solve.y;
                    if (dN > 1.0e-12f) {
                        float vn = dot(u.normal.xyz, vRel);
                        float newN = max(lamN + P.omega * (u.normal.w - vn) / dN, 0.0f);
                        float dlN = newN - lamN;
                        if (dlN != 0.0f) {
                            lamN = newN;
                            rod_apply_local_twist(bodyTwists, bodyRespSplit + uint(bA) * 36u, bA, -dlN, u.normal.xyz, u.rA.xyz, bodyImpulses);
                            rod_apply_local_twist(bodyTwists, bodyRespSplit + uint(bB) * 36u, bB, +dlN, u.normal.xyz, u.rB.xyz, bodyImpulses);
                        }
                    }

                    float mu = u.rB.w;
                    float lamT1 = u.solve.z, lamT2 = u.solve.w;
                    if (P.frictionEnabled != 0 && mu > 0.0f && lamN > 0.0f) {
                        float3 vA2 = float3(bodyTwists[bA * 6 + 0], bodyTwists[bA * 6 + 1], bodyTwists[bA * 6 + 2]) + cross(float3(bodyTwists[bA * 6 + 3], bodyTwists[bA * 6 + 4], bodyTwists[bA * 6 + 5]), u.rA.xyz);
                        float3 vB2 = float3(bodyTwists[bB * 6 + 0], bodyTwists[bB * 6 + 1], bodyTwists[bB * 6 + 2]) + cross(float3(bodyTwists[bB * 6 + 3], bodyTwists[bB * 6 + 4], bodyTwists[bB * 6 + 5]), u.rB.xyz);
                        float3 vRel2 = vB2 - vA2;
                        float dT1 = u.tangent2.w, dT2 = u.solve.x;
                        float cand1 = (dT1 > 1.0e-12f) ? (lamT1 - P.omega * dot(u.tangent1.xyz, vRel2) / dT1) : lamT1;
                        float cand2 = (dT2 > 1.0e-12f) ? (lamT2 - P.omega * dot(u.tangent2.xyz, vRel2) / dT2) : lamT2;
                        float limit = mu * lamN;
                        float mag = sqrt(cand1 * cand1 + cand2 * cand2);
                        if (mag > limit && mag > 1.0e-12f) {
                            float scale = limit / mag;
                            cand1 *= scale;
                            cand2 *= scale;
                        }
                        float dl1 = cand1 - lamT1;
                        float dl2 = cand2 - lamT2;
                        if (dl1 != 0.0f || dl2 != 0.0f) {
                            lamT1 = cand1;
                            lamT2 = cand2;
                            float3 fDir = dl1 * u.tangent1.xyz + dl2 * u.tangent2.xyz;
                            rod_apply_local_twist(bodyTwists, bodyRespSplit + uint(bA) * 36u, bA, -1.0f, fDir, u.rA.xyz, bodyImpulses);
                            rod_apply_local_twist(bodyTwists, bodyRespSplit + uint(bB) * 36u, bB, +1.0f, fDir, u.rB.xyz, bodyImpulses);
                        }
                    }
                    wUnits[i].solve.y = lamN;
                    wUnits[i].solve.z = lamT1;
                    wUnits[i].solve.w = lamT2;
                }
                }
            }
        }
        if (multiSimd) threadgroup_barrier(mem_flags::mem_device);
        else simdgroup_barrier(mem_flags::mem_device);

        // 2. O(N) ABA propagation across all touched articulations in this world
        // (5 trees per SIMD group, up to 20 trees in parallel per world!).
        for (int aBase = a0; aBase < a1; aBase += artStride) {
            int a = aBase + int(simdInWorld) * 5 + int(slot);
            bool activeArt = (slot < 5u) && (a < a1) && (artTouched[a] != 0);
            if (activeArt) {
                int jStart = T_AJS(a), jEnd = T_AJS(a + 1);
                // Zero extra wrench accumulator.
                for (int j = jStart; j < jEnd; ++j) {
                    int child = T_JC(j);
                    bodyExtra[uint(child) * 12u + r] = 0.0f;
                    bodyExtra[uint(child) * 12u + 6u + r] = 0.0f;
                }
                // Backward pass: accumulate impulses -> parent extra wrench & joint w_k = W_k * p_k.
                for (int j = jEnd - 1; j >= jStart; --j) {
                    int parent = T_JP(j);
                    int child = T_JC(j);
                    const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
                    float imp_r = bodyImpulses[uint(child) * 6u + r];
                    // Clear impulse as we consume it.
                    bodyImpulses[uint(child) * 6u + r] = 0.0f;
                    // p_k = -imp_k + extra_k (ABA sign: external impulse +imp gives -imp in bias wrench)
                    float p_r = -imp_r + bodyExtra[uint(child) * 12u + r];
                    float rowW[6];
                    for (uint c = 0; c < 6; ++c) rowW[c] = rec[36 + r * 6 + c];
                    // w_k = W_k * p_k = -D^-1 S^T (-imp + extra) = +D^-1 S^T imp - D^-1 S^T extra
                    float w_r = rod_matvec6(rowW, p_r, baseLane);
                    // Stash w_r in bodyExtra[child*12 + 6 + r] for forward pass!
                    bodyExtra[uint(child) * 12u + 6u + r] = w_r;
                    if (parent >= 0) {
                        float rowB[6];
                        for (uint c = 0; c < 6; ++c) rowB[c] = rec[0 + r * 6 + c];
                        float pPar = rod_matvec6(rowB, p_r, baseLane);
                        bodyExtra[uint(parent) * 12u + r] += pPar;
                    }
                }
                // Forward pass: d_k = B_k^T * d_parent + S_k * w_k, vOut += Q_k * d_parent + w_k,
                // and exact twist refresh from vOut (zero rounding drift!).
                for (int j = jStart; j < jEnd; ++j) {
                    int parent = T_JP(j);
                    int child = T_JC(j);
                    int ds = T_JQD(j), de = T_JQD(j + 1);
                    int dc = de - ds;
                    const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
                    float3 eOff = float3(rec[144], rec[145], rec[146]);
                    float dPar = (parent >= 0) ? bodyExtra[uint(parent) * 12u + r] : 0.0f;
                    float w_r = bodyExtra[uint(child) * 12u + 6u + r];

                    float rowS[6], rowQ[6];
                    for (uint c = 0; c < 6; ++c) {
                        rowS[c] = rec[72 + r * 6 + c];
                        rowQ[c] = rec[108 + r * 6 + c];
                    }
                    // B_k^T * dPar: column r of B is row r of B^T
                    float btD = 0.0f;
                    if (parent >= 0) {
                        for (uint k = 0; k < 6; ++k)
                            btD = fma(rec[0 + k * 6 + r], rod_shfl(dPar, k, baseLane), btD);
                    }
                    float dChild = btD + rod_matvec6(rowS, w_r, baseLane);
                    bodyExtra[uint(child) * 12u + r] = dChild;

                    float dq = rod_matvec6(rowQ, dPar, baseLane) + w_r;
                    float vNew = 0.0f;
                    if (int(r) < dc) {
                        vNew = vOut[ds + int(r)] + dq;
                        vOut[ds + int(r)] = vNew;
                    }
                    // Exact twist refresh: twist_c = T_v(e) * twist_p + S * vOut
                    float vPar = (parent >= 0) ? bodyTwists[uint(parent) * 6u + r] : 0.0f;
                    float vChild = rod_shift_twist_vec(vPar, eOff, r, baseLane) + rod_matvec6(rowS, vNew, baseLane);
                    bodyTwists[uint(child) * 6u + r] = vChild;
                }
            }
            if (multiSimd) threadgroup_barrier(mem_flags::mem_device);
            else simdgroup_barrier(mem_flags::mem_device);
        }
    }
}

#ifdef ROD_UNDEF_T_MACROS
#undef T_AJS
#undef T_ADS
#undef T_ADC
#undef T_ARF
#undef T_JT
#undef T_JP
#undef T_JC
#undef T_JA
#undef T_JQS
#undef T_JQD
#undef T_ALS
#undef ROD_UNDEF_T_MACROS
#endif
#undef D_ARM
#undef D_KE
#undef D_KD
#undef D_PK
#undef D_PC
#undef D_EFF
#undef D_LOW
#undef D_HIGH
#undef D_SREF
#undef S_Q
#undef S_QD
#undef S_TP
#undef S_TV
#undef S_TAU

#endif // STEEL_HAS_ROD_TREE

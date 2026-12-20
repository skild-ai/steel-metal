// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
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
constant constexpr uint ROD_WARM_HASH_BUCKETS = 2048u;
constant constexpr uint ROD_WARM_HASH_MASK = ROD_WARM_HASH_BUCKETS - 1u;

struct RodContactUnit {
    int4 bodies;      // x = bodyA, y = bodyB, z = pairSlot (for warmstart), w = reserved
    float4 rA;        // xyz = pA - comA, w = phi
    float4 rB;        // xyz = pB - comB, w = mu
    float4 normal;    // xyz = unit normal A->B, w = rhsN
    float4 tangent1;  // xyz = unit tangent 1, w = diagN
    float4 tangent2;  // xyz = unit tangent 2, w = diagT1
    float4 solve;     // x = diagT2, y = lambdaN, z = lambdaT1, w = lambdaT2
};

struct RodClosureRow {
    int4 bodies;      // x = bodyA (-1 if world), y = bodyB, z = isAngular (0=lin, 1=ang), w = closureIdx
    float4 dir;       // xyz = Jacobian direction, w = rhs (target relative velocity)
    float4 armA;      // xyz = pA - comA (0 if angular), w = compliance alpha
    float4 armB;      // xyz = pB - comB (0 if angular), w = diag (J R J^T)
    float4 solve;     // x = lambda, yzw = 0
};

struct RodWarmEntry {
    int4 key;         // x = bodyA, y = bodyB, z = stamp (0 = empty/consumed), w = next hash chain idx (-1 = end)
    float4 posAndLamN;// xyz = world contact point, w = lambdaN
    float4 worldFric; // xyz = world-space friction impulse (lamT1*t1 + lamT2*t2), w = 0
};

struct RodMimicSpec {
    int4 jointsAndCoords; // x = jF, y = jL, z = coordF, w = coordL
    float4 params;        // x = offset, y = scale, z = 0, w = 0
};

struct RodMimicRow {
    int4 bodies;      // up to 4 distinct body indices (-1 if unused)
    float4 wLin[4];   // xyz = linear wrench; wLin[0].w = rhs, wLin[1].w = diag
    float4 wAng[4];   // xyz = angular wrench
};

inline uint rod_warm_hash(int localA, int localB) {
    return ((uint(localA + 1) * 73856093u) ^ (uint(localB + 1) * 19349663u)) & ROD_WARM_HASH_MASK;
}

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
#if STEEL_HAS_GENERAL_JOINTS
            float3 d6AngBias = float3(0.0f);
#endif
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
#if STEEL_HAS_GENERAL_JOINTS
            } else if (t == JOINT_D6) {
                float3 vlOrigin = float3(0.0f), wl = float3(0.0f), slideVel = float3(0.0f);
                steel_general_motion(P, topo, jointAxis, q, qdWork, j, xwpj, origin, jointS,
                                     vlOrigin, wl, slideVel, d6AngBias);
                float3 childArm = qrot(bodyQ[child].q, bodyCom[child].xyz - jointXc[j].p.xyz);
                vjComAng = wl;
                vjComLin = slideVel + cross(wl, childArm);
#endif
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
#if STEEL_HAS_GENERAL_JOINTS
                } else if (t == JOINT_D6) {
                    float3 childArm = qrot(bodyQ[child].q, bodyCom[child].xyz - jointXc[j].p.xyz);
                    aAng = aParAng + cross(vParAng, vjComAng) + d6AngBias;
                    aCom = aParLin + cross(aParAng, eOff) + cross(vParAng, cross(vParAng, eOff))
                         + 2.0f * cross(vParAng, vjComLin)
                         + cross(vjComAng, cross(vjComAng, childArm))
                         + cross(d6AngBias, childArm);
#endif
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
            } else if (t == JOINT_REVOLUTE || t == JOINT_PRISMATIC || t == JOINT_D6) {
                // Passive springs/damping and unilateral limits (implicit PD drives run in Step 2
                // once S^T I_a S and S^T p_a are available for exact KKT effort-limit clamping).
                for (int k = 0; k < dc; ++k) {
                    int d = ds + k;
                    int c = cs + k;
                    float qj = S_Q(c);
                    float qdj = qdWork[d];
                    float ke = D_KE(d);
                    // Passive joint spring (explicit, matching Solver.metal) + passive damping (implicit)
                    float pk = D_PK(d), pc = max(D_PC(d), 0.0f);
                    if (pk != 0.0f || pc > 0.0f) {
                        float sref = D_SREF(d);
                        jointTauScratch[d] += pk * (sref - qj) - pc * qdj;
                        M[k * 6 + k] += dt * pc;
                    }
                    // Implicit unilateral joint limits
                    float lo = D_LOW(d), hi = D_HIGH(d);
                    float qPred = qj + dt * qdj;
                    if (isfinite(lo) && qPred < lo) {
                        float kLim = max(2000.0f, 10.0f * max(ke, pk));
                        float cLim = max(20.0f, 2.0f * dt * kLim);
                        jointTauScratch[d] += kLim * (lo - qj - dt * qdj) - cLim * qdj;
                        M[k * 6 + k] += dt * (dt * kLim + cLim);
                    } else if (isfinite(hi) && qPred > hi) {
                        float kLim = max(2000.0f, 10.0f * max(ke, pk));
                        float cLim = max(20.0f, 2.0f * dt * kLim);
                        jointTauScratch[d] += kLim * (hi - qj - dt * qdj) - cLim * qdj;
                        M[k * 6 + k] += dt * (dt * kLim + cLim);
                    }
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
#if STEEL_HAS_GENERAL_JOINTS
        if (t == JOINT_D6) {
            int cs = T_JQS(j);
            int nLin = int(jointAxis[j].w);
            float3 childArm = qrot(rotB, bodyCom[child].xyz - jointXc[j].p.xyz);
            float4 chainRot = rotP;
            for (uint k = 0; k < 6; ++k) {
                if (int(k) >= dc) break;
                float3 basis = jointAxis[P.jointCount + ds + int(k)].xyz;
                if (int(k) < nLin) {
                    float3 axis = qrot(rotP, basis);
                    if (r < 3) rowS[k] = axis[r];
                } else {
                    float3 axis = qrot(chainRot, basis);
                    if (r < 3) rowS[k] = cross(axis, childArm)[r];
                    else rowS[k] = axis[r - 3];
                    chainRot = qmul(chainRot, steel_axis_rotation(basis, S_Q(cs + int(k))));
                }
            }
        } else
#endif
        if (dc == 6) {
            // In child-COM frame: S = blockdiag(R_p, R_p) (orthogonal!).
            float3 rowRp = qrot(qconj(rotP), float3((r % 3) == 0, (r % 3) == 1, (r % 3) == 2));
            if (r < 3) {
                rowS[0] = rowRp.x; rowS[1] = rowRp.y; rowS[2] = rowRp.z;
            } else {
                rowS[3] = rowRp.x; rowS[4] = rowRp.y; rowS[5] = rowRp.z;
            }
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

#if STEEL_HAS_KINEMATIC_BODIES
        if (P.hasPrescribedMotion != 0 && bodyCom[child].w != 0.0f) {
            // Kinematic body inside a dynamic articulation (e.g. moving cable anchor root):
            // keep exact S for prescribed twist propagation, lock response (W = Q = 0, qdd = 0).
            float rowZ[6] = {0, 0, 0, 0, 0, 0};
            float rowId[6];
            for (uint c = 0; c < 6; ++c) rowId[c] = (c == r) ? 1.0f : 0.0f;
            float rowB[6];
            rod_shift_wrench_left(rowId, eOff, r, baseLane, rowB);
            rod_store_mat(rec + 0, r, rowB);
            rod_store_mat(rec + 36, r, rowZ);
            rod_store_mat(rec + 72, r, rowS);
            rod_store_mat(rec + 108, r, rowZ);
            acc[42 + r] = 0.0f;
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
#endif

        // U = I_a * S (6 x 6, cols >= dc are 0)
        float rowU[6];
        rod_matmul6(rowIa, rowS, baseLane, rowU);

        // Compute S^T once — reused for both D = S^T * U + K and stPa = S^T * p_a.
        float rowST[6];
        rod_transpose6(rowS, r, baseLane, rowST);
        float stPa = rod_matvec6(rowST, pa, baseLane);

        // K = M_mat + diag(armature)
        const device float* M = jointMmatScratch + uint(j) * 36u;
        float rowK[6];
        for (uint c = 0; c < 6; ++c) {
            float arm = (r == c && int(r) < dc) ? D_ARM(ds + int(r)) : 0.0f;
            rowK[c] = (int(r) < dc && int(c) < dc) ? (M[r * 6 + c] + arm) : 0.0f;
        }

        // D = S^T * U + K (padded with identity past dc)
        float rowD[6];
        rod_matmul6(rowST, rowU, baseLane, rowD);

        float stuDiag = 0.0f;
        float kDiag = 0.0f;
        for (uint c = 0; c < 6; ++c) {
            if (c == r) {
                stuDiag = rowD[c];
                kDiag = rowK[c];
            }
        }
        float tau_r = (int(r) < dc) ? jointTauScratch[ds + int(r)] : 0.0f;
        float kPdAdd = 0.0f;
        if ((t == JOINT_REVOLUTE || t == JOINT_PRISMATIC || t == JOINT_D6) && int(r) < dc) {
            int d = ds + int(r);
            float ke = D_KE(d), kd = D_KD(d);
            float K_pd = dt * (dt * ke + kd);
            if (K_pd > 0.0f) {
                float cap = D_EFF(d);
                float eff = fabs(cap);
                float qj = S_Q(T_JQS(j) + int(r));
                float qdj = qdWork[d];
                float error = qj - S_TP(d);
                if (t == JOINT_REVOLUTE && !isfinite(cap))
                    error -= 6.28318530718f * floor((error + 3.14159265359f) / 6.28318530718f);
                float raw = -(ke * (error + dt * qdj) + kd * (qdj - S_TV(d)));
                if (!isfinite(cap)) {
                    tau_r += raw;
                    kPdAdd = K_pd;
                } else if (cap < 0.0f) {
                    tau_r += clamp(raw, cap, -cap);
                    kPdAdd = K_pd;
                } else if (cap > 0.0f) {
                    // Exact 1-DOF KKT check for box-bounded implicit PD drive.
                    float iEff = max(stuDiag + kDiag, 0.0f);
                    float tauExt = tau_r - stPa;
                    float num = raw * iEff - K_pd * tauExt;
                    if (fabs(num) <= eff * (iEff + K_pd)) {
                        tau_r += raw;
                        kPdAdd = K_pd;
                    } else {
                        tau_r += copysign(eff, num);
                    }
                }
            }
        }
        for (uint c = 0; c < 6; ++c) {
            if (int(r) < dc && int(c) < dc) {
                const float stu = rowD[c];
                if (r == c) rowK[c] += kPdAdd;
                rowD[c] = stu + rowK[c];
                if (r == c) {
                    rowD[c] *= (1.0f + P.massLoad);
                    // Fold effective diagonal load into K so the cancellation-free I_red forms
                    // remain exact (I_red = I_a - U D^-1 U^T) when massLoad > 0.
                    rowK[c] = rowD[c] - stu;
                }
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
        float u_r = (int(r) < dc) ? (tau_r - stPa) : 0.0f;
        float dInvU_r = rod_matvec6(rowDinv, u_r, baseLane);
        // Stash dInvU_r in acc[42 + r] for the root-to-leaf pass!
        acc[42 + r] = dInvU_r;

        if (parent >= 0) {
            // Cancellation-free reduced articulated inertia I_red:
            float rowIred[6];
            if (dc == 6 && t != JOINT_D6) {
                // Orthogonal S = blockdiag(R_p, R_p): I_red = 0.5 * (W_u * K * S^T + transpose)
                float rowWuK[6];
                rod_matmul6(rowWu, rowK, baseLane, rowWuK);
                rod_matmul6_T(rowWuK, rowS, baseLane, rowIred);
                rod_symmetrize6(rowIred, r, baseLane);
            } else {
                // Joseph form (exact for any S, including 1..6 DOF D6): I_red = P * I_a * P^T + W_u * K * W_u^T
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
// Kernel 2: Build compact RodContactUnits, RodClosureRows & count jointShare
// ════════════════════════════════════════════════════════════════════════
kernel void steel_rod_aba_collect_contacts(constant Params& P [[buffer(0)]],
                                           const device StagedPair* staged [[buffer(1)]],
                                           const device int* worldPairStart [[buffer(2)]],
                                           const device int* pairBodyA [[buffer(3)]],
                                           const device int* pairBodyB [[buffer(4)]],
                                           const device float4* bodyComWorld [[buffer(5)]],
                                           const device int* bodyJoint [[buffer(6)]],
                                           const device int* topo [[buffer(7)]],
                                           const device int* worldBodyStart [[buffer(8)]],
                                           const device float* bodyTwists [[buffer(9)]],
                                           device RodContactUnit* units [[buffer(10)]],
                                           device int* rowCount [[buffer(11)]],
                                           device int* jointShare [[buffer(12)]],
                                           device int* bodyContactMark [[buffer(13)]],
                                           device int* artTouched [[buffer(14)]],
                                           const device int* artWorldStart [[buffer(15)]],
                                           const device uint* artAsleep [[buffer(16)]],
                                           const device int* jointArticulation [[buffer(17)]],
                                           constant uint4& collectConfig [[buffer(18)]], // x=maxUnits, y=maxClosRows, z=warmStep, w=hasClosures
                                           device int* bodyUnitHead [[buffer(19)]],
                                           device int* unitNext [[buffer(20)]],
                                           device int* twoBodyUnits [[buffer(21)]],
                                           device int* worldTwoBodyCount [[buffer(22)]],
                                           device ClosureGPU* closures [[buffer(23)]],
                                           const device int* closureWorldStart [[buffer(24)]],
                                           const device XForm* bodyQ [[buffer(25)]],
                                           device RodClosureRow* closureRows [[buffer(26)]],
                                           device int* worldClosureRowCount [[buffer(27)]],
                                           device RodWarmEntry* warmEntries [[buffer(28)]],
                                           device int* warmCounts [[buffer(29)]],
                                           device int* artMaxActiveJ [[buffer(30)]],
                                           uint w [[thread_position_in_grid]]) {
    if (w >= P.worldCount)
        return;

    const uint maxUnitsPerWorld = collectConfig.x;
    const uint activeUnitsCap = min(maxUnitsPerWorld, max(P.mappedMaxRows, 1u));
    const uint maxClosRowsPerWorld = collectConfig.y;
    const uint warmEnabled = collectConfig.z;
    const bool hasClosures = (collectConfig.w != 0u);
    const bool useWarm = (warmEnabled != 0u && P.warmDecay > 0.0f);
    const int prevWarmCount = useWarm ? min(max(warmCounts[w], 0), int(activeUnitsCap)) : 0;

    // Build O(1) per-body-pair chained hash table in warmCounts[warmHeadBase + w * 2048..]
    // with chain links stored in warmEntries[wSlot].key.w (zero extra Metal buffer slots).
    const uint warmHeadBase = (P.worldCount + 3u) & ~3u;
    device int* warmHead = warmCounts + warmHeadBase + w * ROD_WARM_HASH_BUCKETS;
    if (useWarm && prevWarmCount > 0) {
        device int4* warmHead4 = (device int4*)warmHead;
        for (uint h4 = 0u; h4 < (ROD_WARM_HASH_BUCKETS / 4u); ++h4) {
            warmHead4[h4] = int4(-1);
        }
        // Insert in descending k order so each bucket chain is traversed in ascending k order,
        // preserving 100% bit-exact tie-breaking with the original 0..<prevWarmCount scan.
        for (int k = prevWarmCount - 1; k >= 0; --k) {
            uint wSlot = uint(k) * P.worldCount + w;
            int4 key = warmEntries[wSlot].key;
            if (key.z != 1) continue;
            uint h = rod_warm_hash(key.x, key.y);
            warmEntries[wSlot].key.w = warmHead[h];
            warmHead[h] = k;
        }
    }

    // Clear per-world marks for this world's articulations/joints/bodies.
    int a0 = artWorldStart[w], a1 = artWorldStart[w + 1];
    const int b0 = worldBodyStart[w];
    for (int a = a0; a < a1; ++a) {
        artTouched[a] = 0;
        artMaxActiveJ[a] = T_AJS(a) - 1;
        for (int j = T_AJS(a); j < T_AJS(a + 1); ++j) {
            jointShare[j] = 0;
            int child = T_JC(j);
            bodyContactMark[child] = 0;
            bodyUnitHead[child] = -1;
        }
    }

    int count = 0;
    int totalDemanded = 0;
    int twoCount = 0;
    int p0 = worldPairStart[w], p1 = worldPairStart[w + 1];
    for (int pair = p0; pair < p1; ++pair) {
        int bA = pairBodyA[pair];
        int bB = pairBodyB[pair];
        int artA = (bA >= 0) ? jointArticulation[bodyJoint[bA]] : -1;
        int artB = (bB >= 0) ? jointArticulation[bodyJoint[bB]] : -1;
        if (P.sleepSkipConstraints != 0u &&
            (artA < 0 || artAsleep[artA] != 0u) &&
            (artB < 0 || artAsleep[artB] != 0u)) {
            continue;
        }
        int localA = (bA >= 0) ? (bA - b0) : -1;
        int localB = (bB >= 0) ? (bB - b0) : -1;
        for (int s = 0; s < SLOTS_PER_PAIR; ++s) {
            StagedContact c = staged[pair].contacts[s];
            if (c.normal.w == 0.0f)
                continue;
            totalDemanded += 1;
            if (uint(count) >= activeUnitsCap)
                continue;
            float3 n = c.normal.xyz;
            float phi = dot(c.pointB.xyz - c.pointA.xyz, n);

            float3 rA = (bA >= 0) ? (c.pointA.xyz - bodyComWorld[bA].xyz) : float3(0.0f);
            float3 rB = (bB >= 0) ? (c.pointB.xyz - bodyComWorld[bB].xyz) : float3(0.0f);
            float3 pA_w = (bA >= 0) ? c.pointA.xyz : c.pointB.xyz;
            float3 pB_w = (bB >= 0) ? c.pointB.xyz : pA_w;
            float3 worldPos = 0.5f * (pA_w + pB_w);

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

            float mu = c.material.x;
            float4 seed = float4(0.0f);
            if (useWarm && prevWarmCount > 0) {
                int best = -1;
                float bestD2 = 0.0004f; // (2 cm)^2 spatial matching threshold
                uint h = rod_warm_hash(localA, localB);
                for (int k = warmHead[h]; k >= 0; ) {
                    uint wSlot = uint(k) * P.worldCount + w;
                    int4 key = warmEntries[wSlot].key;
                    int nextK = key.w;
                    if (key.z == 1 && key.x == localA && key.y == localB) {
                        float3 dp = worldPos - warmEntries[wSlot].posAndLamN.xyz;
                        float d2 = dot(dp, dp);
                        if (d2 <= bestD2) {
                            bestD2 = d2;
                            best = k;
                        }
                    }
                    k = nextK;
                }
                if (best >= 0) {
                    uint bSlot = uint(best) * P.worldCount + w;
                    warmEntries[bSlot].key.z = 0; // consume so no other contact reuses it
                    float lamN0 = max(warmEntries[bSlot].posAndLamN.w * P.warmDecay, 0.0f);
                    float3 fOld = warmEntries[bSlot].worldFric.xyz * P.warmDecay;
                    float lamT1_0 = dot(fOld, t1);
                    float lamT2_0 = dot(fOld, t2);
                    float limit = mu * lamN0;
                    if (limit <= 0.0f) {
                        lamT1_0 = 0.0f;
                        lamT2_0 = 0.0f;
                    } else {
                        float mag = sqrt(lamT1_0 * lamT1_0 + lamT2_0 * lamT2_0);
                        if (mag > limit && mag > 1.0e-12f) {
                            float sc = limit / mag;
                            lamT1_0 *= sc;
                            lamT2_0 *= sc;
                        }
                    }
                    seed = float4(0.0f, lamN0, lamT1_0, lamT2_0);
                }
            }

            RodContactUnit u;
            u.bodies = int4(bA, bB, pair * SLOTS_PER_PAIR + s, 0);
            u.rA = float4(rA, phi);
            u.rB = float4(rB, mu);
            u.normal = float4(n, rhsN);
            u.tangent1 = float4(t1, 0.0f);
            u.tangent2 = float4(t2, 0.0f);
            u.solve = seed;
            int idx = count++;
            uint uSlot = uint(idx) * P.worldCount + w;
            units[uSlot] = u;
            if (bA >= 0 && bB < 0) {
                unitNext[uSlot] = bodyUnitHead[bA];
                bodyUnitHead[bA] = idx;
            } else if (bB >= 0 && bA < 0) {
                unitNext[uSlot] = bodyUnitHead[bB];
                bodyUnitHead[bB] = idx;
            } else if (bA >= 0 && bB >= 0) {
                twoBodyUnits[uint(twoCount++) * P.worldCount + w] = idx;
            }

            if (bA >= 0) {
                int jA = bodyJoint[bA];
                artMaxActiveJ[artA] = max(artMaxActiveJ[artA], jA);
                if (bodyContactMark[bA] == 0) {
                    bodyContactMark[bA] = 1;
                    artTouched[artA] = 1;
                    for (int jj = jA; jj >= 0; jj = T_JA(jj))
                        jointShare[jj] += 1;
                }
            }
            if (bB >= 0) {
                int jB = bodyJoint[bB];
                artMaxActiveJ[artB] = max(artMaxActiveJ[artB], jB);
                if (bodyContactMark[bB] == 0) {
                    bodyContactMark[bB] = 1;
                    artTouched[artB] = 1;
                    for (int jj = jB; jj >= 0; jj = T_JA(jj))
                        jointShare[jj] += 1;
                }
            }
        }
    }
    rowCount[w] = count;
    rowCount[P.worldCount + w] = totalDemanded;
    if (totalDemanded > int(activeUnitsCap)) {
        if (activeUnitsCap < maxUnitsPerWorld) {
            device atomic_uint* growDemand = (device atomic_uint*)(rowCount + P.worldCount * 4u);
            atomic_fetch_max_explicit(growDemand, uint(totalDemanded), memory_order_relaxed);
        }
        device atomic_uint* overStep = (device atomic_uint*)(rowCount + P.worldCount * 4u + 1u);
        uint expected = 0u;
        atomic_compare_exchange_weak_explicit(overStep, &expected, P.stepIndex + 1u, memory_order_relaxed, memory_order_relaxed);
    }
    if (warmEnabled == 0u || count == 0) {
        warmCounts[w] = 0;
    }
    worldTwoBodyCount[w] = twoCount;

    // Collect loop closure rows (cable rings + rigid pin/weld closures).
    int closCount = 0;
    if (hasClosures && maxClosRowsPerWorld > 0u) {
        int c0 = closureWorldStart[w], c1 = closureWorldStart[w + 1];
        device RodClosureRow* cOut = closureRows + w * maxClosRowsPerWorld;
        for (int c = c0; c < c1; ++c) {
            if (closures[c].fracture.z != 0.0f || closures[c].hingeAxisA.w != 0.0f)
                continue;
            int bA = closures[c].meta.x;
            int bB = closures[c].meta.y;
            int rotKind = closures[c].meta.z;
            if (bA >= 0) {
                int jA = bodyJoint[bA];
                int artA = jointArticulation[jA];
                artMaxActiveJ[artA] = max(artMaxActiveJ[artA], jA);
                if (bodyContactMark[bA] == 0) {
                    bodyContactMark[bA] = 1;
                    artTouched[artA] = 1;
                    for (int jj = jA; jj >= 0; jj = T_JA(jj))
                        jointShare[jj] += 1;
                }
            }
            if (bB >= 0) {
                int jB = bodyJoint[bB];
                int artB = jointArticulation[jB];
                artMaxActiveJ[artB] = max(artMaxActiveJ[artB], jB);
                if (bodyContactMark[bB] == 0) {
                    bodyContactMark[bB] = 1;
                    artTouched[artB] = 1;
                    for (int jj = jB; jj >= 0; jj = T_JA(jj))
                        jointShare[jj] += 1;
                }
            }
            float3 pA = (bA >= 0) ? xpoint(bodyQ[bA], closures[c].rA.xyz) : closures[c].rA.xyz;
            float3 pB = xpoint(bodyQ[bB], closures[c].rB.xyz);
            float3 comA = (bA >= 0) ? bodyComWorld[bA].xyz : float3(0.0f);
            float3 comB = bodyComWorld[bB].xyz;
#if STEEL_HAS_CABLE_CLOSURES
            if (rotKind == 3) {
                float4 qA = (bA >= 0) ? bodyQ[bA].q : float4(0, 0, 0, 1);
                float4 Rp = normalize(qmul(qA, closures[c].cableParentRot));
                float4 Rc = normalize(qmul(bodyQ[bB].q, closures[c].cableChildRot));
                float4 qRel = normalize(qmul(qconj(Rp), Rc));
                float3 eLin = qrot(qconj(Rp), pB - pA);
                RodAngularMeasure ang = rod_angular_measure(qRel);
                RodAngularMeasure ref = rod_angular_measure(closures[c].restRotation);
                float3 eAng = rod_angle_delta(ang.alpha, ref.alpha);
                float dahlLimit = closures[c].cableKeLin.w;
                float dahlDecay = closures[c].cableKdLin.w;
                bool hasDahl = (dahlLimit > 0.0f && dahlDecay > 0.0f);
                if (hasDahl) {
                    if (closures[c].cableKeAng.w == 0.0f) {
                        closures[c].cableDahlStrain = float4(eAng, 0.0f);
                        closures[c].cableDahlStress = float4(0.0f);
                        closures[c].cableKeAng.w = 1.0f;
                    } else {
                        float3 prevStrain = closures[c].cableDahlStrain.xyz;
                        float3 prevStress = closures[c].cableDahlStress.xyz;
                        float3 dCommit = rod_angle_delta(eAng, prevStrain);
                        float3 newStress = float3(0.0f);
                        for (int i = 0; i < 3; ++i) {
                            float bound = dahlLimit * closures[c].cableKeAng[i];
                            if (bound > 0.0f) {
                                float sVal = rod_advance_dahl_stress(prevStress[i], dCommit[i], bound, dahlDecay);
                                newStress[i] = clamp(sVal, -bound, bound);
                            }
                        }
                        closures[c].cableDahlStrain = float4(eAng, 0.0f);
                        closures[c].cableDahlStress = float4(newStress, 0.0f);
                    }
                }
                float3 omegaA = (bA >= 0) ? float3(bodyTwists[bA * 6 + 3], bodyTwists[bA * 6 + 4], bodyTwists[bA * 6 + 5]) : float3(0.0f);
                float3 omegaB = float3(bodyTwists[bB * 6 + 3], bodyTwists[bB * 6 + 4], bodyTwists[bB * 6 + 5]);
                float3 relOmega = omegaB - omegaA;
                for (int axis = 0; axis < 3; ++axis) {
                    float ke = closures[c].cableKeLin[axis];
                    float kd = closures[c].cableKdLin[axis];
                    float dEff = kd + P.dt * ke;
                    if (dEff > 0.0f && uint(closCount) < maxClosRowsPerWorld) {
                        float3 dir = qrot(Rp, float3(axis == 0, axis == 1, axis == 2));
                        RodClosureRow cr;
                        cr.bodies = int4(bA, bB, 0, c);
                        cr.dir = float4(dir, -(ke * eLin[axis]) / dEff);
                        cr.armA = float4((bA >= 0) ? (pB - comA) : float3(0.0f), 1.0f / (P.dt * dEff));
                        cr.armB = float4(pB - comB, 0.0f);
                        cr.solve = float4(0.0f);
                        cOut[closCount++] = cr;
                    }
                }
                float3 jwRows[3] = {ang.JwRow0, ang.JwRow1, ang.JwRow2};
                for (int axis = 0; axis < 3; ++axis) {
                    float ke = closures[c].cableKeAng[axis];
                    float kd = closures[c].cableKdAng[axis];
                    float3 dir = qrot(Rp, jwRows[axis]);
                    float rate = dot(dir, relOmega);
                    float2 dahl = hasDahl ? rod_dahl_terms(closures[c].cableDahlStress[axis], 0.0f, dahlLimit, dahlDecay, ke, rate) : float2(0.0f);
                    float dEff = kd + P.dt * (ke + dahl.y);
                    if (dEff > 0.0f && uint(closCount) < maxClosRowsPerWorld) {
                        RodClosureRow cr;
                        cr.bodies = int4(bA, bB, 1, c);
                        cr.dir = float4(dir, -(ke * eAng[axis] + dahl.x) / dEff);
                        cr.armA = float4(0.0f, 0.0f, 0.0f, 1.0f / (P.dt * dEff));
                        cr.armB = float4(0.0f);
                        cr.solve = float4(0.0f);
                        cOut[closCount++] = cr;
                    }
                }
                continue;
            }
#endif
            // Rigid pin (rotKind == 0) or weld (rotKind == 1) closure.
            float3 gapv = pA - pB; // want vB - vA = beta * (pA - pB) / dt + targetLinear
            float maxRec = P.closureMaxRecovery;
            for (int axis = 0; axis < 3; ++axis) {
                if (uint(closCount) >= maxClosRowsPerWorld) break;
                float3 dir = float3(axis == 0, axis == 1, axis == 2);
                float rhs = clamp((P.beta * gapv[axis]) / P.dt, -maxRec, maxRec) + closures[c].targetLinear[axis];
                RodClosureRow cr;
                cr.bodies = int4(bA, bB, 0, c);
                cr.dir = float4(dir, rhs);
                cr.armA = float4((bA >= 0) ? (pA - comA) : float3(0.0f), P.closureCompliance);
                cr.armB = float4(pB - comB, 0.0f);
                cr.solve = float4(0.0f);
                cOut[closCount++] = cr;
            }
            if (rotKind == 1) {
                float4 qA = (bA >= 0) ? bodyQ[bA].q : float4(0, 0, 0, 1);
                float4 qTarget = normalize(qmul(qA, closures[c].restRotation));
                float4 qErr = qmul(qTarget, qconj(bodyQ[bB].q));
                if (qErr.w < 0.0f) qErr = -qErr;
                float3 rotErr = 2.0f * qErr.xyz; // small-angle world rotation bringing B to qTarget
                for (int axis = 0; axis < 3; ++axis) {
                    if (uint(closCount) >= maxClosRowsPerWorld) break;
                    float3 dir = float3(axis == 0, axis == 1, axis == 2);
                    float rhs = clamp((P.beta * rotErr[axis]) / P.dt, -maxRec, maxRec) + closures[c].targetAngular[axis];
                    RodClosureRow cr;
                    cr.bodies = int4(bA, bB, 1, c);
                    cr.dir = float4(dir, rhs);
                    cr.armA = float4(0.0f, 0.0f, 0.0f, P.closureCompliance);
                    cr.armB = float4(0.0f);
                    cr.solve = float4(0.0f);
                    cOut[closCount++] = cr;
                }
            }
        }
    }
    worldClosureRowCount[w] = closCount;
}

// ════════════════════════════════════════════════════════════════════════
// Kernel 2b: Collect bilateral joint mimic rows (dispatched only when hasMimics)
// ════════════════════════════════════════════════════════════════════════
inline void rod_mimic_add_term(thread int4& bodies, thread float3 wLin[4], thread float3 wAng[4],
                               thread int& nTerms, int body, float3 lin, float3 ang) {
    if (body < 0) return;
    for (int k = 0; k < nTerms; ++k) {
        if (bodies[k] == body) {
            wLin[k] += lin;
            wAng[k] += ang;
            return;
        }
    }
    if (nTerms < 4) {
        bodies[nTerms] = body;
        wLin[nTerms] = lin;
        wAng[nTerms] = ang;
        nTerms += 1;
    }
}

inline void rod_mark_touched_body(int b, const device int* bodyJoint, const device int* jointArticulation,
                                  const device int* topo, constant Params& P,
                                  device int* bodyContactMark, device int* artTouched,
                                  device int* artMaxActiveJ, device int* jointShare) {
    if (b < 0) return;
    int j = bodyJoint[b];
    int art = jointArticulation[j];
    artMaxActiveJ[art] = max(artMaxActiveJ[art], j);
    if (bodyContactMark[b] == 0) {
        bodyContactMark[b] = 1;
        artTouched[art] = 1;
        for (int jj = j; jj >= 0; jj = T_JA(jj))
            jointShare[jj] += 1;
    }
}

kernel void steel_rod_aba_collect_mimics(constant Params& P [[buffer(0)]],
                                         const device int* topo [[buffer(1)]],
                                         const device XForm* jointXp [[buffer(2)]],
                                         const device float4* jointAxis [[buffer(3)]],
                                         const device int* jointArticulation [[buffer(4)]],
                                         const device float* q [[buffer(5)]],
                                         const device XForm* bodyQ [[buffer(6)]],
                                         const device float4* bodyComWorld [[buffer(7)]],
                                         const device uint* artAsleep [[buffer(8)]],
                                         const device RodMimicSpec* mimicSpecs [[buffer(9)]],
                                         const device int* mimicWorldStart [[buffer(10)]],
                                         device RodMimicRow* mimicRows [[buffer(11)]],
                                         device int* worldMimicRowCount [[buffer(12)]],
                                         device int* jointShare [[buffer(13)]],
                                         device int* bodyContactMark [[buffer(14)]],
                                         device int* artTouched [[buffer(15)]],
                                         device int* artMaxActiveJ [[buffer(16)]],
                                         const device int* bodyJoint [[buffer(17)]],
                                         constant uint& maxMimicsPerWorld [[buffer(18)]],
                                         uint w [[thread_position_in_grid]]) {
    if (w >= P.worldCount)
        return;
    int m0 = mimicWorldStart[w], m1 = mimicWorldStart[w + 1];
    device RodMimicRow* mOut = mimicRows + w * maxMimicsPerWorld;
    int count = 0;
    for (int mi = m0; mi < m1; ++mi) {
        if (uint(count) >= maxMimicsPerWorld) break;
        RodMimicSpec sp = mimicSpecs[mi];
        int jF = sp.jointsAndCoords.x;
        int jL = sp.jointsAndCoords.y;
        int coordF = sp.jointsAndCoords.z;
        int coordL = sp.jointsAndCoords.w;
        int artF = jointArticulation[jF];
        int artL = jointArticulation[jL];
        if (P.sleepSkipConstraints != 0u && artAsleep[artF] != 0u && artAsleep[artL] != 0u)
            continue;

        float offset = sp.params.x;
        float scale = sp.params.y;
        int pF = T_JP(jF), cF = T_JC(jF), tF = T_JT(jF);
        int pL = T_JP(jL), cL = T_JC(jL), tL = T_JT(jL);

        XForm xF = jointXp[jF];
        if (pF >= 0) xF = xmul(bodyQ[pF], xF);
        float3 uF = qrot(xF.q, jointAxis[jF].xyz);
        float3 eF = (pF >= 0) ? (bodyComWorld[cF].xyz - bodyComWorld[pF].xyz) : float3(0.0f);

        XForm xL = jointXp[jL];
        if (pL >= 0) xL = xmul(bodyQ[pL], xL);
        float3 uL = qrot(xL.q, jointAxis[jL].xyz);
        float3 eL = (pL >= 0) ? (bodyComWorld[cL].xyz - bodyComWorld[pL].xyz) : float3(0.0f);

        int4 bodies = int4(-1);
        float3 wLin[4] = {float3(0.0f), float3(0.0f), float3(0.0f), float3(0.0f)};
        float3 wAng[4] = {float3(0.0f), float3(0.0f), float3(0.0f), float3(0.0f)};
        int nTerms = 0;

        // Follower joint (+1): exact internal joint torque pair (w_child, -T_f(e) * w_child).
        if (tF == JOINT_PRISMATIC) {
            rod_mimic_add_term(bodies, wLin, wAng, nTerms, cF, uF, float3(0.0f));
            rod_mimic_add_term(bodies, wLin, wAng, nTerms, pF, -uF, cross(eF, -uF));
        } else {
            rod_mimic_add_term(bodies, wLin, wAng, nTerms, cF, float3(0.0f), uF);
            rod_mimic_add_term(bodies, wLin, wAng, nTerms, pF, float3(0.0f), -uF);
        }

        // Leader joint (-scale): exact internal joint torque pair scaled by -scale.
        float3 suL = scale * uL;
        if (tL == JOINT_PRISMATIC) {
            rod_mimic_add_term(bodies, wLin, wAng, nTerms, cL, -suL, float3(0.0f));
            rod_mimic_add_term(bodies, wLin, wAng, nTerms, pL, suL, cross(eL, suL));
        } else {
            rod_mimic_add_term(bodies, wLin, wAng, nTerms, cL, float3(0.0f), -suL);
            rod_mimic_add_term(bodies, wLin, wAng, nTerms, pL, float3(0.0f), suL);
        }

        for (int k = 0; k < nTerms; ++k) {
            rod_mark_touched_body(bodies[k], bodyJoint, jointArticulation, topo, P,
                                  bodyContactMark, artTouched, artMaxActiveJ, jointShare);
        }

        float phi = q[coordF] - offset - scale * q[coordL];
        float rhs = -P.beta * phi / P.dt;
        RodMimicRow mr;
        mr.bodies = bodies;
        for (int k = 0; k < 4; ++k) {
            mr.wLin[k] = float4(wLin[k], 0.0f);
            mr.wAng[k] = float4(wAng[k], 0.0f);
        }
        mr.wLin[0].w = rhs;
        mOut[count++] = mr;
    }
    worldMimicRowCount[w] = count;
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
    if ((T_ARF(art) & 16) != 0) {
        float rowZ[6] = {0, 0, 0, 0, 0, 0};
        for (int j = jStart; j < jEnd; ++j)
            rod_store_mat(bodyRespSplit + uint(T_JC(j)) * 36u, r, rowZ);
        return;
    }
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

// Helper: evaluate J^T * R * J for a pure angular torque wrench (0, dir)
inline float rod_angular_diag(const device float* R, float3 dir) {
    float f[3] = {dir.x, dir.y, dir.z};
    float s = 0.0f;
    for (int i = 0; i < 3; ++i) {
        float ri = 0.0f;
        for (int j = 0; j < 3; ++j) ri = fma(R[(i + 3) * 6 + (j + 3)], f[j], ri);
        s = fma(f[i], ri, s);
    }
    return s;
}

// Helper: apply deltaTwist = R * (sign * dl * [0, dir]) to bodyTwist
inline void rod_apply_local_angular(device float* bodyTwists, const device float* R,
                                    int body, float sdl, float3 dir,
                                    device float* bodyImpulses) {
    float3 t = sdl * dir;
    float w[3] = {t.x, t.y, t.z};
    device float* bt = bodyTwists + uint(body) * 6u;
    device float* bi = bodyImpulses + uint(body) * 6u;
    for (int i = 0; i < 6; ++i) {
        float acc = 0.0f;
        for (int j = 0; j < 3; ++j) acc = fma(R[i * 6 + (j + 3)], w[j], acc);
        bt[i] += acc;
    }
    bi[3] += t.x;
    bi[4] += t.y;
    bi[5] += t.z;
}

inline void rod_solve_mimic_rows(device RodMimicRow* wMimics, int mimicCount, float omegaMimic,
                                 const device float* bodyRespSplit,
                                 device float* bodyTwists, device float* bodyImpulses) {
    for (int mi = 0; mi < mimicCount; ++mi) {
        RodMimicRow mr = wMimics[mi];
        float dM = mr.wLin[1].w;
        if (dM <= 1.0e-12f) continue;
        float vn = 0.0f;
        for (int s = 0; s < 4; ++s) {
            int b = mr.bodies[s];
            if (b < 0) break;
            const device float* bt = bodyTwists + uint(b) * 6u;
            vn += mr.wLin[s].x * bt[0] + mr.wLin[s].y * bt[1] + mr.wLin[s].z * bt[2]
                + mr.wAng[s].x * bt[3] + mr.wAng[s].y * bt[4] + mr.wAng[s].z * bt[5];
        }
        float dl = omegaMimic * (mr.wLin[0].w - vn) / dM;
        if (dl != 0.0f) {
            for (int s = 0; s < 4; ++s) {
                int b = mr.bodies[s];
                if (b < 0) break;
                const device float* R = bodyRespSplit + uint(b) * 36u;
                float w6[6] = {dl * mr.wLin[s].x, dl * mr.wLin[s].y, dl * mr.wLin[s].z,
                               dl * mr.wAng[s].x, dl * mr.wAng[s].y, dl * mr.wAng[s].z};
                device float* bt = bodyTwists + uint(b) * 6u;
                device float* bi = bodyImpulses + uint(b) * 6u;
                for (int ii = 0; ii < 6; ++ii) {
                    float acc = 0.0f;
                    for (int jj = 0; jj < 6; ++jj) acc = fma(R[ii * 6 + jj], w6[jj], acc);
                    bt[ii] += acc;
                    bi[ii] += w6[ii];
                }
            }
        }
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
                                device float* bodyExtra [[buffer(10)]],    // bodyCount * 18 (p_extra[6], w[6], d_total[6])
                                device float* vOut [[buffer(11)]],
                                constant uint4& solveConfig [[buffer(12)]], // x=maxUnits, y=simdsPerWorld|(pinch<<16), z=maxClosRows, w=warmFlag|(maxMimics<<1)
                                const device int* bodyUnitHead [[buffer(13)]],
                                const device int* unitNext [[buffer(14)]],
                                const device int* twoBodyUnits [[buffer(15)]],
                                const device int* worldTwoBodyCount [[buffer(16)]],
                                const device int* worldBodyStart [[buffer(17)]],
                                device RodClosureRow* closureRows [[buffer(18)]],
                                const device int* worldClosureRowCount [[buffer(19)]],
                                device RodWarmEntry* warmEntries [[buffer(20)]],
                                device int* warmCounts [[buffer(21)]],
                                const device int* artMaxActiveJ [[buffer(22)]],
                                const device float4* bodyComWorld [[buffer(23)]],
                                device RodMimicRow* mimicRows [[buffer(24)]],
                                const device int* worldMimicRowCount [[buffer(25)]],
                                uint tidInTG [[thread_index_in_threadgroup]],
                                uint simdLane [[thread_index_in_simdgroup]],
                                uint simdGroup [[simdgroup_index_in_threadgroup]],
                                uint tgPos [[threadgroup_position_in_grid]],
                                uint simdsPerTG [[simdgroups_per_threadgroup]]) {
    const uint maxUnitsPerWorld = solveConfig.x;
    const uint simdsPerWorld = solveConfig.y & 0xFFFFu;
    const bool pinchBlocksEnabled = ((solveConfig.y >> 16u) != 0u);
    const uint maxClosRowsPerWorld = solveConfig.z;
    const uint curWarmStep = solveConfig.w & 1u;
    const uint maxMimicsPerWorld = solveConfig.w >> 1u;
    const bool multiSimd = (simdsPerWorld > 1u);
    const uint w = multiSimd ? tgPos : (tgPos * simdsPerTG + simdGroup);
    if (w >= P.worldCount)
        return;
    const int unitCount = worldUnitCount[w];
    const int closCount = (maxClosRowsPerWorld > 0u) ? worldClosureRowCount[w] : 0;
    const int mimicCount = (maxMimicsPerWorld > 0u) ? worldMimicRowCount[w] : 0;
    if (unitCount <= 0 && closCount <= 0 && mimicCount <= 0)
        return;

    const uint tidInWorld = multiSimd ? tidInTG : simdLane;
    const uint nThreadsInWorld = multiSimd ? (simdsPerWorld * 32u) : 32u;
    const uint simdInWorld = multiSimd ? simdGroup : 0u;

    const uint wCount = P.worldCount;
    device RodClosureRow* wClos = closureRows + w * maxClosRowsPerWorld;
    device RodMimicRow* wMimics = mimicRows + w * maxMimicsPerWorld;
    const int twoCount = worldTwoBodyCount[w];
    const int a0 = artWorldStart[w], a1 = artWorldStart[w + 1];
    const int b0 = worldBodyStart[w], b1 = worldBodyStart[w + 1];

    // Precompute contact diagonals in parallel across all threads in this world!
    for (int i = int(tidInWorld); i < unitCount; i += int(nThreadsInWorld)) {
        uint uSlot = uint(i) * wCount + w;
        RodContactUnit u = units[uSlot];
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
        units[uSlot].tangent1.w = dN;
        units[uSlot].tangent2.w = dT1;
        units[uSlot].solve.x = dT2;
    }

    // Precompute closure row diagonals in parallel.
    for (int i = int(tidInWorld); i < closCount; i += int(nThreadsInWorld)) {
        RodClosureRow cr = wClos[i];
        int bA = cr.bodies.x, bB = cr.bodies.y;
        bool isAng = (cr.bodies.z != 0);
        float dC = P.cfm;
        if (bA >= 0) {
            const device float* RA = bodyRespSplit + uint(bA) * 36u;
            dC += isAng ? rod_angular_diag(RA, cr.dir.xyz) : rod_contact_diag(RA, cr.dir.xyz, cr.armA.xyz);
        }
        if (bB >= 0) {
            const device float* RB = bodyRespSplit + uint(bB) * 36u;
            dC += isAng ? rod_angular_diag(RB, cr.dir.xyz) : rod_contact_diag(RB, cr.dir.xyz, cr.armB.xyz);
        }
        wClos[i].armB.w = dC;
    }

    // Precompute mimic row diagonals in parallel.
    for (int i = int(tidInWorld); i < mimicCount; i += int(nThreadsInWorld)) {
        RodMimicRow mr = wMimics[i];
        float dM = P.cfm;
        for (int s = 0; s < 4; ++s) {
            int b = mr.bodies[s];
            if (b < 0) break;
            const device float* R = bodyRespSplit + uint(b) * 36u;
            float f6[6] = {mr.wLin[s].x, mr.wLin[s].y, mr.wLin[s].z,
                           mr.wAng[s].x, mr.wAng[s].y, mr.wAng[s].z};
            for (int ii = 0; ii < 6; ++ii) {
                float ri = 0.0f;
                for (int jj = 0; jj < 6; ++jj) ri = fma(R[ii * 6 + jj], f6[jj], ri);
                dM = fma(f6[ii], ri, dM);
            }
        }
        wMimics[i].wLin[1].w = dM;
    }

    // Zero bodyImpulses and accumulated d_total for all bodies in this world in parallel.
    for (int b = b0 + int(tidInWorld); b < b1; b += int(nThreadsInWorld)) {
        for (uint k = 0; k < 6u; ++k) {
            bodyImpulses[uint(b) * 6u + k] = 0.0f;
            bodyExtra[uint(b) * 18u + 12u + k] = 0.0f;
        }
    }
    if (multiSimd) threadgroup_barrier(mem_flags::mem_device);
    else simdgroup_barrier(mem_flags::mem_device);

    const uint slot = simdLane / 6u;
    const uint r = simdLane - slot * 6u;
    const uint baseLane = slot * 6u;
    const uint iters = max(P.iterations, 1u);
    const int artStride = int(simdsPerWorld) * 5;

    // Realize warm-started contact impulses (if enabled) with one exact ABA propagation pass.
    if (curWarmStep != 0u && P.warmDecay > 0.0f && unitCount > 0) {
        if (tidInWorld == 0) {
            for (int i = 0; i < unitCount; ++i) {
                RodContactUnit u = units[uint(i) * wCount + w];
                float lamN = u.solve.y, lamT1 = u.solve.z, lamT2 = u.solve.w;
                if (lamN == 0.0f && lamT1 == 0.0f && lamT2 == 0.0f) continue;
                float3 f = lamN * u.normal.xyz + lamT1 * u.tangent1.xyz + lamT2 * u.tangent2.xyz;
                int bA = u.bodies.x, bB = u.bodies.y;
                if (bA >= 0) {
                    float3 fA = -f;
                    float3 tA = cross(u.rA.xyz, fA);
                    device float* bi = bodyImpulses + uint(bA) * 6u;
                    bi[0] += fA.x; bi[1] += fA.y; bi[2] += fA.z;
                    bi[3] += tA.x; bi[4] += tA.y; bi[5] += tA.z;
                }
                if (bB >= 0) {
                    float3 tB = cross(u.rB.xyz, f);
                    device float* bi = bodyImpulses + uint(bB) * 6u;
                    bi[0] += f.x; bi[1] += f.y; bi[2] += f.z;
                    bi[3] += tB.x; bi[4] += tB.y; bi[5] += tB.z;
                }
            }
        }
        if (multiSimd) threadgroup_barrier(mem_flags::mem_device);
        else simdgroup_barrier(mem_flags::mem_device);
        for (int aBase = a0; aBase < a1; aBase += artStride) {
            int a = aBase + int(simdInWorld) * 5 + int(slot);
            bool activeArt = (slot < 5u) && (a < a1) && (artTouched[a] != 0) && ((T_ARF(a) & 16) == 0);
            if (activeArt) {
                int jStart = T_AJS(a), maxJ = artMaxActiveJ[a];
                for (int j = jStart; j <= maxJ; ++j) {
                    int child = T_JC(j);
                    bodyExtra[uint(child) * 18u + r] = 0.0f;
                    bodyExtra[uint(child) * 18u + 6u + r] = 0.0f;
                }
                for (int j = maxJ; j >= jStart; --j) {
                    int parent = T_JP(j), child = T_JC(j);
                    const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
                    float imp_r = bodyImpulses[uint(child) * 6u + r];
                    bodyImpulses[uint(child) * 6u + r] = 0.0f;
                    float p_r = -imp_r + bodyExtra[uint(child) * 18u + r];
                    float rowW[6];
                    for (uint c = 0; c < 6; ++c) rowW[c] = rec[36 + r * 6 + c];
                    bodyExtra[uint(child) * 18u + 6u + r] = rod_matvec6(rowW, p_r, baseLane);
                    if (parent >= 0) {
                        float rowB[6];
                        for (uint c = 0; c < 6; ++c) rowB[c] = rec[0 + r * 6 + c];
                        bodyExtra[uint(parent) * 18u + r] += rod_matvec6(rowB, p_r, baseLane);
                    }
                }
                for (int j = jStart; j <= maxJ; ++j) {
                    int parent = T_JP(j), child = T_JC(j);
                    int ds = T_JQD(j), dc = T_JQD(j + 1) - ds;
                    const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
                    float3 eOff = float3(rec[144], rec[145], rec[146]);
                    float dPar = (parent >= 0) ? bodyExtra[uint(parent) * 18u + r] : 0.0f;
                    float w_r = bodyExtra[uint(child) * 18u + 6u + r];
                    float rowS[6], rowQ[6];
                    for (uint c = 0; c < 6; ++c) {
                        rowS[c] = rec[72 + r * 6 + c];
                        rowQ[c] = rec[108 + r * 6 + c];
                    }
                    float btD = 0.0f;
                    if (parent >= 0) {
                        for (uint k = 0; k < 6; ++k)
                            btD = fma(rec[0 + k * 6 + r], rod_shfl(dPar, k, baseLane), btD);
                    }
                    float dChild = btD + rod_matvec6(rowS, w_r, baseLane);
                    bodyExtra[uint(child) * 18u + r] = dChild;
                    bodyExtra[uint(child) * 18u + 12u + r] += dChild;
                    float dq = rod_matvec6(rowQ, dPar, baseLane) + w_r;
                    float vNew = 0.0f;
                    if (int(r) < dc) {
                        vNew = vOut[ds + int(r)] + dq;
                        vOut[ds + int(r)] = vNew;
                    }
                    float vPar = (parent >= 0) ? bodyTwists[uint(parent) * 6u + r] : 0.0f;
                    bodyTwists[uint(child) * 6u + r] = rod_shift_twist_vec(vPar, eOff, r, baseLane) + rod_matvec6(rowS, vNew, baseLane);
                }
            }
            if (multiSimd) threadgroup_barrier(mem_flags::mem_device);
            else simdgroup_barrier(mem_flags::mem_device);
        }
    }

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

            for (int idx = head; idx >= 0; idx = unitNext[uint(idx) * wCount + w]) {
                uint uSlot = uint(idx) * wCount + w;
                RodContactUnit u = units[uSlot];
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
                if ((mu > 0.0f && lamN > 0.0f) || lamT1 != 0.0f || lamT2 != 0.0f) {
                    float cand1 = 0.0f, cand2 = 0.0f;
                    if (mu > 0.0f && lamN > 0.0f) {
                        float3 vP2 = float3(bt[0], bt[1], bt[2]) + cross(float3(bt[3], bt[4], bt[5]), arm);
                        float3 vRel2 = isA ? (-vP2) : vP2;
                        float dT1 = u.tangent2.w, dT2 = u.solve.x;
                        cand1 = (dT1 > 1.0e-12f) ? (lamT1 - P.omega * dot(u.tangent1.xyz, vRel2) / dT1) : lamT1;
                        cand2 = (dT2 > 1.0e-12f) ? (lamT2 - P.omega * dot(u.tangent2.xyz, vRel2) / dT2) : lamT2;
                        float limit = mu * lamN;
                        float mag = sqrt(cand1 * cand1 + cand2 * cand2);
                        if (mag > limit && mag > 1.0e-12f) {
                            float scale = limit / mag;
                            cand1 *= scale;
                            cand2 *= scale;
                        }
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
                units[uSlot].solve.y = lamN;
                units[uSlot].solve.z = lamT1;
                units[uSlot].solve.w = lamT2;
            }
            for (int k = 0; k < 6; ++k) {
                bodyTwists[uint(b) * 6u + k] = bt[k];
                bodyImpulses[uint(b) * 6u + k] += imp[k];
            }
        }
        if (twoCount > 0 || closCount > 0 || mimicCount > 0) {
            if (multiSimd) threadgroup_barrier(mem_flags::mem_device);
            else simdgroup_barrier(mem_flags::mem_device);
            if (tidInWorld == 0) {
                float omegaClos = min(P.omega, 1.0f);
                bool coupledPinchMimic = (pinchBlocksEnabled && twoCount > 0 && twoCount <= 32 && mimicCount > 0);
                if (twoCount > 0) {
                    // 1b. Two-body (dynamic-dynamic) contact sweep (4x sub-iterated when pinchBlocks is enabled).
                    int subIters = (pinchBlocksEnabled && twoCount <= 32) ? 4 : 1;
                    for (int sub = 0; sub < subIters; ++sub) {
                        for (int ti = 0; ti < twoCount; ++ti) {
                            int i = twoBodyUnits[uint(ti) * wCount + w];
                            uint uSlot = uint(i) * wCount + w;
                            RodContactUnit u = units[uSlot];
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
                            if ((mu > 0.0f && lamN > 0.0f) || lamT1 != 0.0f || lamT2 != 0.0f) {
                                float cand1 = 0.0f, cand2 = 0.0f;
                                if (mu > 0.0f && lamN > 0.0f) {
                                    float3 vA2 = float3(bodyTwists[bA * 6 + 0], bodyTwists[bA * 6 + 1], bodyTwists[bA * 6 + 2]) + cross(float3(bodyTwists[bA * 6 + 3], bodyTwists[bA * 6 + 4], bodyTwists[bA * 6 + 5]), u.rA.xyz);
                                    float3 vB2 = float3(bodyTwists[bB * 6 + 0], bodyTwists[bB * 6 + 1], bodyTwists[bB * 6 + 2]) + cross(float3(bodyTwists[bB * 6 + 3], bodyTwists[bB * 6 + 4], bodyTwists[bB * 6 + 5]), u.rB.xyz);
                                    float3 vRel2 = vB2 - vA2;
                                    float dT1 = u.tangent2.w, dT2 = u.solve.x;
                                    cand1 = (dT1 > 1.0e-12f) ? (lamT1 - P.omega * dot(u.tangent1.xyz, vRel2) / dT1) : lamT1;
                                    cand2 = (dT2 > 1.0e-12f) ? (lamT2 - P.omega * dot(u.tangent2.xyz, vRel2) / dT2) : lamT2;
                                    float limit = mu * lamN;
                                    float mag = sqrt(cand1 * cand1 + cand2 * cand2);
                                    if (mag > limit && mag > 1.0e-12f) {
                                        float scale = limit / mag;
                                        cand1 *= scale;
                                        cand2 *= scale;
                                    }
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
                            units[uSlot].solve.y = lamN;
                            units[uSlot].solve.z = lamT1;
                            units[uSlot].solve.w = lamT2;
                        }
                        if (coupledPinchMimic) {
                            rod_solve_mimic_rows(wMimics, mimicCount, omegaClos,
                                                 bodyRespSplit, bodyTwists, bodyImpulses);
                        }
                    }
                }
                if (closCount > 0) {
                    // 1c. Bilateral loop closure rows (cable rings + rigid pin/weld closures).
                    int subC = (closCount <= 36) ? 4 : 1;
                    for (int sub = 0; sub < subC; ++sub) {
                        for (int ci = 0; ci < closCount; ++ci) {
                            RodClosureRow cr = wClos[ci];
                            int bA = cr.bodies.x, bB = cr.bodies.y;
                            bool isAng = (cr.bodies.z != 0);
                            float vn = 0.0f;
                            if (isAng) {
                                float3 wA = (bA >= 0) ? float3(bodyTwists[bA * 6 + 3], bodyTwists[bA * 6 + 4], bodyTwists[bA * 6 + 5]) : float3(0.0f);
                                float3 wB = float3(bodyTwists[bB * 6 + 3], bodyTwists[bB * 6 + 4], bodyTwists[bB * 6 + 5]);
                                vn = dot(cr.dir.xyz, wB - wA);
                            } else {
                                float3 vA = (bA >= 0)
                                    ? (float3(bodyTwists[bA * 6 + 0], bodyTwists[bA * 6 + 1], bodyTwists[bA * 6 + 2]) +
                                       cross(float3(bodyTwists[bA * 6 + 3], bodyTwists[bA * 6 + 4], bodyTwists[bA * 6 + 5]), cr.armA.xyz))
                                    : float3(0.0f);
                                float3 vB = float3(bodyTwists[bB * 6 + 0], bodyTwists[bB * 6 + 1], bodyTwists[bB * 6 + 2]) +
                                    cross(float3(bodyTwists[bB * 6 + 3], bodyTwists[bB * 6 + 4], bodyTwists[bB * 6 + 5]), cr.armB.xyz);
                                vn = dot(cr.dir.xyz, vB - vA);
                            }
                            float alpha = cr.armA.w;
                            float denom = cr.armB.w + alpha;
                            if (denom > 1.0e-12f) {
                                float lam = cr.solve.x;
                                float dl = omegaClos * (cr.dir.w - vn - alpha * lam) / denom;
                                if (dl != 0.0f) {
                                    wClos[ci].solve.x = lam + dl;
                                    if (isAng) {
                                        if (bA >= 0) rod_apply_local_angular(bodyTwists, bodyRespSplit + uint(bA) * 36u, bA, -dl, cr.dir.xyz, bodyImpulses);
                                        rod_apply_local_angular(bodyTwists, bodyRespSplit + uint(bB) * 36u, bB, +dl, cr.dir.xyz, bodyImpulses);
                                    } else {
                                        if (bA >= 0) rod_apply_local_twist(bodyTwists, bodyRespSplit + uint(bA) * 36u, bA, -dl, cr.dir.xyz, cr.armA.xyz, bodyImpulses);
                                        rod_apply_local_twist(bodyTwists, bodyRespSplit + uint(bB) * 36u, bB, +dl, cr.dir.xyz, cr.armB.xyz, bodyImpulses);
                                    }
                                }
                            }
                        }
                    }
                }
                if (mimicCount > 0 && !coupledPinchMimic) {
                    // 1d. Bilateral joint mimic rows.
                    int subM = (mimicCount <= 16) ? 4 : 1;
                    for (int sub = 0; sub < subM; ++sub) {
                        rod_solve_mimic_rows(wMimics, mimicCount, omegaClos,
                                             bodyRespSplit, bodyTwists, bodyImpulses);
                    }
                }
            }
        }
        if (multiSimd) threadgroup_barrier(mem_flags::mem_device);
        else simdgroup_barrier(mem_flags::mem_device);

        // 2. O(N) ABA propagation across all touched articulations (active-subtree pruned: jStart..maxJ).
        for (int aBase = a0; aBase < a1; aBase += artStride) {
            int a = aBase + int(simdInWorld) * 5 + int(slot);
            bool activeArt = (slot < 5u) && (a < a1) && (artTouched[a] != 0) && ((T_ARF(a) & 16) == 0);
            if (activeArt) {
                int jStart = T_AJS(a), maxJ = artMaxActiveJ[a];
                // Zero extra wrench accumulator on active prefix.
                for (int j = jStart; j <= maxJ; ++j) {
                    int child = T_JC(j);
                    bodyExtra[uint(child) * 18u + r] = 0.0f;
                    bodyExtra[uint(child) * 18u + 6u + r] = 0.0f;
                }
                // Backward pass: maxJ down to jStart (untouched tail j > maxJ has zero impulse).
                for (int j = maxJ; j >= jStart; --j) {
                    int parent = T_JP(j);
                    int child = T_JC(j);
                    const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
                    float imp_r = bodyImpulses[uint(child) * 6u + r];
                    bodyImpulses[uint(child) * 6u + r] = 0.0f;
                    float p_r = -imp_r + bodyExtra[uint(child) * 18u + r];
                    float rowW[6];
                    for (uint c = 0; c < 6; ++c) rowW[c] = rec[36 + r * 6 + c];
                    float w_r = rod_matvec6(rowW, p_r, baseLane);
                    bodyExtra[uint(child) * 18u + 6u + r] = w_r;
                    if (parent >= 0) {
                        float rowB[6];
                        for (uint c = 0; c < 6; ++c) rowB[c] = rec[0 + r * 6 + c];
                        float pPar = rod_matvec6(rowB, p_r, baseLane);
                        bodyExtra[uint(parent) * 18u + r] += pPar;
                    }
                }
                // Forward pass: jStart up to maxJ, accumulating d_total for exact post-loop tail propagation.
                for (int j = jStart; j <= maxJ; ++j) {
                    int parent = T_JP(j);
                    int child = T_JC(j);
                    int ds = T_JQD(j), de = T_JQD(j + 1);
                    int dc = de - ds;
                    const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
                    float3 eOff = float3(rec[144], rec[145], rec[146]);
                    float dPar = (parent >= 0) ? bodyExtra[uint(parent) * 18u + r] : 0.0f;
                    float w_r = bodyExtra[uint(child) * 18u + 6u + r];

                    float rowS[6], rowQ[6];
                    for (uint c = 0; c < 6; ++c) {
                        rowS[c] = rec[72 + r * 6 + c];
                        rowQ[c] = rec[108 + r * 6 + c];
                    }
                    float btD = 0.0f;
                    if (parent >= 0) {
                        for (uint k = 0; k < 6; ++k)
                            btD = fma(rec[0 + k * 6 + r], rod_shfl(dPar, k, baseLane), btD);
                    }
                    float dChild = btD + rod_matvec6(rowS, w_r, baseLane);
                    bodyExtra[uint(child) * 18u + r] = dChild;
                    bodyExtra[uint(child) * 18u + 12u + r] += dChild;

                    float dq = rod_matvec6(rowQ, dPar, baseLane) + w_r;
                    float vNew = 0.0f;
                    if (int(r) < dc) {
                        vNew = vOut[ds + int(r)] + dq;
                        vOut[ds + int(r)] = vNew;
                    }
                    float vPar = (parent >= 0) ? bodyTwists[uint(parent) * 6u + r] : 0.0f;
                    float vChild = rod_shift_twist_vec(vPar, eOff, r, baseLane) + rod_matvec6(rowS, vNew, baseLane);
                    bodyTwists[uint(child) * 6u + r] = vChild;
                }
            }
            if (multiSimd) threadgroup_barrier(mem_flags::mem_device);
            else simdgroup_barrier(mem_flags::mem_device);
        }
    }

    // Exact single-pass tail propagation for untouched joints j > maxJ (w_k == 0, strictly linear in d_total).
    for (int aBase = a0; aBase < a1; aBase += artStride) {
        int a = aBase + int(simdInWorld) * 5 + int(slot);
        bool activeArt = (slot < 5u) && (a < a1) && (artTouched[a] != 0) && ((T_ARF(a) & 16) == 0);
        if (activeArt) {
            int maxJ = artMaxActiveJ[a], jEnd = T_AJS(a + 1);
            for (int j = maxJ + 1; j < jEnd; ++j) {
                int parent = T_JP(j);
                int child = T_JC(j);
                int ds = T_JQD(j), de = T_JQD(j + 1);
                int dc = de - ds;
                const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
                float dPar = (parent >= 0) ? bodyExtra[uint(parent) * 18u + 12u + r] : 0.0f;
                float rowQ[6];
                for (uint c = 0; c < 6; ++c) rowQ[c] = rec[108 + r * 6 + c];
                float btD = 0.0f;
                if (parent >= 0) {
                    for (uint k = 0; k < 6; ++k)
                        btD = fma(rec[0 + k * 6 + r], rod_shfl(dPar, k, baseLane), btD);
                }
                bodyExtra[uint(child) * 18u + 12u + r] = btD;
                float dq = rod_matvec6(rowQ, dPar, baseLane);
                if (int(r) < dc) vOut[ds + int(r)] += dq;
            }
        }
    }

    // Store contact-matched world-space warmstart impulses for next substep.
    if (curWarmStep != 0u) {
        for (int i = int(tidInWorld); i < unitCount; i += int(nThreadsInWorld)) {
            uint uSlot = uint(i) * wCount + w;
            RodContactUnit u = units[uSlot];
            int bA = u.bodies.x, bB = u.bodies.y;
            float3 pA = (bA >= 0) ? (bodyComWorld[bA].xyz + u.rA.xyz) : (bodyComWorld[bB].xyz + u.rB.xyz);
            float3 pB = (bB >= 0) ? (bodyComWorld[bB].xyz + u.rB.xyz) : pA;
            float3 worldPos = 0.5f * (pA + pB);
            float3 fWorld = (u.solve.y > 0.0f) ? (u.solve.z * u.tangent1.xyz + u.solve.w * u.tangent2.xyz) : float3(0.0f);
            int localA = (bA >= 0) ? (bA - b0) : -1;
            int localB = (bB >= 0) ? (bB - b0) : -1;
            warmEntries[uSlot].key = int4(localA, localB, 1, -1);
            warmEntries[uSlot].posAndLamN = float4(worldPos, u.solve.y);
            warmEntries[uSlot].worldFric = float4(fWorld, 0.0f);
        }
        if (tidInWorld == 0) {
            warmCounts[w] = unitCount;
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

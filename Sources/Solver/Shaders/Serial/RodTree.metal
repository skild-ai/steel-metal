// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// O(N) Featherstone ABA dynamics, body-twist response, and propagation solve
// for cable/rod trees (and coupled rigid/robot articulations) on Metal.
//
// Architecture:
// - Function-constant specialized pipelines keep machine code compact (< 20 KB, L1 I-cache resident).
// - Split dynamics pipeline:
//     1a. `steel_rod_aba_fk`: 1 thread/articulation FK, twists, bias accel, sleep gate.
//     1b. `steel_rod_aba_prep`: 1 thread/joint parallel jointS, self-inertia, bias wrench,
//         SO(3) rod material linearization, Dahl hysteresis, and world-frame Kw/tauW.
//     1c. `steel_rod_aba_dynamics`: 1 thread/articulation zero-shuffle block-3x3 `RodM6`
//         ABA factorization + forward vHat with register-forwarded chains and specialized
//         fast paths for dc=6 (orthogonal S + 3x3 Schur), dc=3 (analytic 3x3), dc=1 (scalar).
// - Compact 148-float per-joint chain records laid out for L1 cache locality during PGS:
//     [0..35]    B = T_f(e) * P         (HOT in PGS loop)
//     [36..71]   L = S * D^-1 * S^T     (HOT in PGS loop & response)
//     [72..107]  W = -D^-1 * S^T        (COLD: read once after PGS loop)
//     [108..143] Q = -D^-1 * U^T * T_v  (COLD: read once after PGS loop)
//     [144..147] e = com_child - com_parent
// - Coalesced 128-pair-tiled parallel `steel_rod_aba_collect_contacts` with 4-byte `normal.w`
//   early reject, TG warm-start hash table, deterministic compaction, and O(N) parallel subtree sum.
// - Zero-shuffle `RodM6` active-subtree-pruned `steel_rod_aba_response`.
// - Zero-shuffle `RodV6` threadgroup-cached `steel_rod_aba_solve` with precomputed contact/closure/
//   mimic response vectors `y = R * J`, exact `contactImpedance`, TG-cached `vExact` & `pTotal`,
//   and deferred single-pass `vOut` reconstruction (`W * p_total + Q * d_total`).

#if STEEL_HAS_ROD_TREE

// Compile-time pipeline specialization constants (set once per model in SteelMetalRodTree.init).
constant bool FC_ROD_HAS_DC3 [[function_constant(0)]];
constant bool FC_ROD_HAS_DC1 [[function_constant(1)]];
constant bool FC_ROD_HAS_D6 [[function_constant(2)]];
constant bool FC_ROD_HAS_FIXED_OR_KIN [[function_constant(3)]];
constant bool FC_ROD_SOLVE_USE_TG [[function_constant(4)]];
constant bool FC_ROD_SOLVE_MULTI_SIMD [[function_constant(5)]];
constant bool FC_ROD_HAS_CLOSURES [[function_constant(6)]];
constant bool FC_ROD_HAS_MIMICS [[function_constant(7)]];
constant bool FC_ROD_SOLVE_TG_PTOTAL [[function_constant(8)]];
constant bool FC_ROD_HAS_BRANCHES [[function_constant(9)]];
constant bool FC_ROD_USE_CHUNKS [[function_constant(10)]];
constant bool FC_ROD_HAS_DFS_ORDER [[function_constant(11)]];
constant bool FC_ROD_HAS_NON_ROD_ARTS [[function_constant(12)]]; // articulations without a cable joint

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

constant constexpr uint ROD_CHAIN_REC_FLOATS = 148u; // B(36), L(36), W(36), Q(36), e(4)
constant constexpr uint ROD_ABA_ACCUM_FLOATS = 48u;  // I(36), p/a(6), a_bias/s_dInvU(6)
constant constexpr uint ROD_BODY_EXTRA_FLOATS = 24u; // p_extra/d_iter(6), p_total(6), d_total/vExact(6), v0_fallback(6)
constant constexpr uint ROD_WARM_HASH_BUCKETS = 2048u;
constant constexpr uint ROD_WARM_HASH_MASK = ROD_WARM_HASH_BUCKETS - 1u;
constant constexpr uint ROD_COLLECT_TG_SIZE = 128u;

struct RodContactUnit {
    int4 bodies;      // x = bodyA, y = bodyB, z = pairSlot (for warmstart), w = reserved
    float4 rA;        // xyz = pA - comA, w = phi
    float4 rB;        // xyz = pB - comB, w = mu
    float4 normal;    // xyz = unit normal A->B, w = rhsN
    float4 tangent1;  // xyz = unit tangent 1, w = diagN
    float4 tangent2;  // xyz = unit tangent 2, w = diagT1
    float4 solve;     // x = diagT2, y = lambdaN, z = lambdaT1, w = lambdaT2
};

struct RodUnitResp {
    float yA[18];     // [0..5]=yAN, [6..11]=yAT1, [12..17]=yAT2
    float yB[18];     // [0..5]=yBN, [6..11]=yBT1, [12..17]=yBT2
};

struct RodClosureRow {
    int4 bodies;      // x = bodyA (-1 if world), y = bodyB, z = isAngular (0=lin, 1=ang), w = closureIdx
    float4 dir;       // xyz = Jacobian direction, w = rhs (target relative velocity)
    float4 armA;      // xyz = pA - comA (0 if angular), w = compliance alpha
    float4 armB;      // xyz = pB - comB (0 if angular), w = diag (J R J^T)
    float4 solve;     // x = lambda, yzw = 0
    float4 yALin;     // xyz = yA linear, w = yA ang.x
    float4 yBAng;     // xy = yA ang.yz, zw = yB lin.xy
    float4 yBRest;    // x = yB lin.z, yzw = yB ang.xyz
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
    float4 yLin[4];   // xyz = R * [wLin, wAng] linear part
    float4 yAng[4];   // xyz = R * [wLin, wAng] angular part
};

inline uint rod_warm_hash(int localA, int localB) {
    return ((uint(localA + 1) * 73856093u) ^ (uint(localB + 1) * 19349663u)) & ROD_WARM_HASH_MASK;
}

// ── Zero-shuffle 6x6 block-3x3 algebra (RodM6 / RodV6) ──

struct RodV6 {
    float3 l;
    float3 a;
};

struct RodM6 {
    float3x3 a;
    float3x3 b;
    float3x3 c;
    float3x3 d;
};

inline RodV6 rv6_zero() { return RodV6{float3(0.0f), float3(0.0f)}; }
inline RodV6 rv6_add(RodV6 x, RodV6 y) { return RodV6{x.l + y.l, x.a + y.a}; }
inline RodV6 rv6_sub(RodV6 x, RodV6 y) { return RodV6{x.l - y.l, x.a - y.a}; }
inline RodV6 rv6_neg(RodV6 x) { return RodV6{-x.l, -x.a}; }
inline RodV6 rv6_shift_wrench(RodV6 v, float3 e) { return RodV6{v.l, v.a + cross(e, v.l)}; }

template <typename Ptr>
inline RodV6 rv6_load(Ptr p) {
    return RodV6{float3(p[0], p[1], p[2]), float3(p[3], p[4], p[5])};
}
template <typename Ptr>
inline void rv6_store(Ptr p, RodV6 v) {
    p[0] = v.l.x; p[1] = v.l.y; p[2] = v.l.z;
    p[3] = v.a.x; p[4] = v.a.y; p[5] = v.a.z;
}

inline float3x3 rod_mat3_zero() {
    return float3x3(float3(0.0f), float3(0.0f), float3(0.0f));
}
inline float3x3 rod_mat3_id() {
    return float3x3(float3(1.0f, 0.0f, 0.0f), float3(0.0f, 1.0f, 0.0f), float3(0.0f, 0.0f, 1.0f));
}
inline float3x3 rod_qmat(float4 q) {
    return float3x3(qrot(q, float3(1.0f, 0.0f, 0.0f)),
                    qrot(q, float3(0.0f, 1.0f, 0.0f)),
                    qrot(q, float3(0.0f, 0.0f, 1.0f)));
}
inline float3x3 rod_skew(float3 e) {
    return float3x3(float3(0.0f, e.z, -e.y),
                    float3(-e.z, 0.0f, e.x),
                    float3(e.y, -e.x, 0.0f));
}
inline float3x3 rod_neg3(float3x3 m) {
    return float3x3(-m[0], -m[1], -m[2]);
}
inline float3x3 rod_outer3(float3 u, float3 v) {
    return float3x3(u * v.x, u * v.y, u * v.z);
}

inline RodM6 rm6_zero() {
    float3x3 z = rod_mat3_zero();
    return RodM6{z, z, z, z};
}
inline RodM6 rm6_id() {
    float3x3 I = rod_mat3_id(), z = rod_mat3_zero();
    return RodM6{I, z, z, I};
}
inline RodM6 rm6_load(const device float* p) {
    float3 a0 = float3(p[0], p[1], p[2]);
    float3 b0 = float3(p[3], p[4], p[5]);
    float3 a1 = float3(p[6], p[7], p[8]);
    float3 b1 = float3(p[9], p[10], p[11]);
    float3 a2 = float3(p[12], p[13], p[14]);
    float3 b2 = float3(p[15], p[16], p[17]);
    float3 c0 = float3(p[18], p[19], p[20]);
    float3 d0 = float3(p[21], p[22], p[23]);
    float3 c1 = float3(p[24], p[25], p[26]);
    float3 d1 = float3(p[27], p[28], p[29]);
    float3 c2 = float3(p[30], p[31], p[32]);
    float3 d2 = float3(p[33], p[34], p[35]);
    return RodM6{transpose(float3x3(a0, a1, a2)), transpose(float3x3(b0, b1, b2)),
                 transpose(float3x3(c0, c1, c2)), transpose(float3x3(d0, d1, d2))};
}
inline void rm6_store(device float* p, RodM6 m) {
    float3x3 at = transpose(m.a), bt = transpose(m.b);
    float3x3 ct = transpose(m.c), dt = transpose(m.d);
    p[0] = at[0].x; p[1] = at[0].y; p[2] = at[0].z;   p[3] = bt[0].x; p[4] = bt[0].y; p[5] = bt[0].z;
    p[6] = at[1].x; p[7] = at[1].y; p[8] = at[1].z;   p[9] = bt[1].x; p[10] = bt[1].y; p[11] = bt[1].z;
    p[12] = at[2].x; p[13] = at[2].y; p[14] = at[2].z; p[15] = bt[2].x; p[16] = bt[2].y; p[17] = bt[2].z;
    p[18] = ct[0].x; p[19] = ct[0].y; p[20] = ct[0].z; p[21] = dt[0].x; p[22] = dt[0].y; p[23] = dt[0].z;
    p[24] = ct[1].x; p[25] = ct[1].y; p[26] = ct[1].z; p[27] = dt[1].x; p[28] = dt[1].y; p[29] = dt[1].z;
    p[30] = ct[2].x; p[31] = ct[2].y; p[32] = ct[2].z; p[33] = dt[2].x; p[34] = dt[2].y; p[35] = dt[2].z;
}
inline RodM6 rm6_add(RodM6 x, RodM6 y) {
    return RodM6{x.a + y.a, x.b + y.b, x.c + y.c, x.d + y.d};
}
inline RodM6 rm6_scale(RodM6 x, float s) {
    return RodM6{x.a * s, x.b * s, x.c * s, x.d * s};
}
inline RodM6 rm6_mul(RodM6 x, RodM6 y) {
    return RodM6{x.a * y.a + x.b * y.c, x.a * y.b + x.b * y.d,
                 x.c * y.a + x.d * y.c, x.c * y.b + x.d * y.d};
}
inline RodM6 rm6_transpose(RodM6 m) {
    return RodM6{transpose(m.a), transpose(m.c), transpose(m.b), transpose(m.d)};
}
inline RodM6 rm6_sym(RodM6 m) {
    return RodM6{0.5f * (m.a + transpose(m.a)), 0.5f * (m.b + transpose(m.c)),
                 0.5f * (m.c + transpose(m.b)), 0.5f * (m.d + transpose(m.d))};
}
inline RodM6 rm6_shift_left(RodM6 m, float3 e) {
    float3x3 E = rod_skew(e);
    return RodM6{m.a, m.b, m.c + E * m.a, m.d + E * m.b};
}
inline RodM6 rm6_shift_right(RodM6 m, float3 e) {
    float3x3 E = rod_skew(e);
    return RodM6{m.a, m.b - m.a * E, m.c, m.d - m.c * E};
}
inline RodV6 rm6_mul_v6(RodM6 m, RodV6 v) {
    return RodV6{m.a * v.l + m.b * v.a, m.c * v.l + m.d * v.a};
}
inline float3x3 rm6_inv3(float3x3 m) {
    float s = max(max(fabs(m[0][0]), fabs(m[1][1])), max(fabs(m[2][2]), 1.0e-30f));
    float invS = 1.0f / s;
    float3x3 ms = m * invS;
    float3 c0 = ms[0], c1 = ms[1], c2 = ms[2];
    float3 r0 = cross(c1, c2);
    float3 r1 = cross(c2, c0);
    float3 r2 = cross(c0, c1);
    float det = dot(c0, r0);
    float invD = (fabs(det) > 1.0e-20f) ? (invS / det) : 0.0f;
    return transpose(float3x3(r0, r1, r2)) * invD;
}
inline RodM6 rm6_inv_sym(RodM6 m) {
    float3x3 ai = rm6_inv3(m.a);
    float3x3 t = ai * m.b;
    float3x3 s = m.d - transpose(m.b) * t;
    float3x3 si = rm6_inv3(s);
    float3x3 bd = rod_neg3(t * si);
    float3x3 aa = ai - bd * transpose(t);
    return RodM6{aa, bd, transpose(bd), si};
}
inline RodV6 rm6_load_mul_v6(const device float* p, RodV6 v) {
    float lx = v.l.x, ly = v.l.y, lz = v.l.z;
    float ax = v.a.x, ay = v.a.y, az = v.a.z;
    float r0 = fma(p[0], lx, fma(p[1], ly, fma(p[2], lz, fma(p[3], ax, fma(p[4], ay, p[5] * az)))));
    float r1 = fma(p[6], lx, fma(p[7], ly, fma(p[8], lz, fma(p[9], ax, fma(p[10], ay, p[11] * az)))));
    float r2 = fma(p[12], lx, fma(p[13], ly, fma(p[14], lz, fma(p[15], ax, fma(p[16], ay, p[17] * az)))));
    float r3 = fma(p[18], lx, fma(p[19], ly, fma(p[20], lz, fma(p[21], ax, fma(p[22], ay, p[23] * az)))));
    float r4 = fma(p[24], lx, fma(p[25], ly, fma(p[26], lz, fma(p[27], ax, fma(p[28], ay, p[29] * az)))));
    float r5 = fma(p[30], lx, fma(p[31], ly, fma(p[32], lz, fma(p[33], ax, fma(p[34], ay, p[35] * az)))));
    return RodV6{float3(r0, r1, r2), float3(r3, r4, r5)};
}
inline RodV6 rm6_load_mulT_v6(const device float* p, RodV6 v) {
    float3 l = float3(0.0f), a = float3(0.0f);
    float s = v.l.x;
    l = fma(float3(p[0], p[1], p[2]), s, l); a = fma(float3(p[3], p[4], p[5]), s, a);
    s = v.l.y;
    l = fma(float3(p[6], p[7], p[8]), s, l); a = fma(float3(p[9], p[10], p[11]), s, a);
    s = v.l.z;
    l = fma(float3(p[12], p[13], p[14]), s, l); a = fma(float3(p[15], p[16], p[17]), s, a);
    s = v.a.x;
    l = fma(float3(p[18], p[19], p[20]), s, l); a = fma(float3(p[21], p[22], p[23]), s, a);
    s = v.a.y;
    l = fma(float3(p[24], p[25], p[26]), s, l); a = fma(float3(p[27], p[28], p[29]), s, a);
    s = v.a.z;
    l = fma(float3(p[30], p[31], p[32]), s, l); a = fma(float3(p[33], p[34], p[35]), s, a);
    return RodV6{l, a};
}
inline float rod_load_row_dot_v6(const device float* row, RodV6 v) {
    return fma(row[0], v.l.x, fma(row[1], v.l.y, fma(row[2], v.l.z,
           fma(row[3], v.a.x, fma(row[4], v.a.y, row[5] * v.a.z)))));
}
inline RodM6 rod_load_self_inertia(const device float4* bodySelfInertia, int child) {
    float4 s0 = bodySelfInertia[uint(child) * 2u];
    float4 s1 = bodySelfInertia[uint(child) * 2u + 1u];
    float m = s0.x;
    float3x3 ma = float3x3(float3(m, 0.0f, 0.0f), float3(0.0f, m, 0.0f), float3(0.0f, 0.0f, m));
    float3x3 md = float3x3(float3(s0.y, s0.z, s0.w),
                           float3(s0.z, s1.x, s1.y),
                           float3(s0.w, s1.y, s1.z));
    float3x3 z = rod_mat3_zero();
    return RodM6{ma, z, z, md};
}

// Compact non-unrolled general dc x dc Gauss-Jordan inverse (used ONLY for D6 / massLoad > 0).
__attribute__((noinline))
static void rod_gj_general(thread float A[36], thread float Inv[36], int dc) {
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 36; ++i) Inv[i] = 0.0f;
    #pragma clang loop unroll(disable)
    for (int i = 0; i < dc; ++i) Inv[i * 6 + i] = 1.0f;
    #pragma clang loop unroll(disable)
    for (int p = 0; p < dc; ++p) {
        float piv = A[p * 6 + p];
        float invPiv = (fabs(piv) > 1.0e-20f) ? (1.0f / piv) : 0.0f;
        #pragma clang loop unroll(disable)
        for (int c = 0; c < dc; ++c) {
            A[p * 6 + c] *= invPiv;
            Inv[p * 6 + c] *= invPiv;
        }
        #pragma clang loop unroll(disable)
        for (int r = 0; r < dc; ++r) {
            if (r == p) continue;
            float f = A[r * 6 + p];
            #pragma clang loop unroll(disable)
            for (int c = 0; c < dc; ++c) {
                A[r * 6 + c] -= f * A[p * 6 + c];
                Inv[r * 6 + c] -= f * Inv[p * 6 + c];
            }
        }
    }
}

inline RodM6 rod_array_to_m6(thread const float M[36]) {
    float3 a0 = float3(M[0], M[1], M[2]), b0 = float3(M[3], M[4], M[5]);
    float3 a1 = float3(M[6], M[7], M[8]), b1 = float3(M[9], M[10], M[11]);
    float3 a2 = float3(M[12], M[13], M[14]), b2 = float3(M[15], M[16], M[17]);
    float3 c0 = float3(M[18], M[19], M[20]), d0 = float3(M[21], M[22], M[23]);
    float3 c1 = float3(M[24], M[25], M[26]), d1 = float3(M[27], M[28], M[29]);
    float3 c2 = float3(M[30], M[31], M[32]), d2 = float3(M[33], M[34], M[35]);
    return RodM6{transpose(float3x3(a0, a1, a2)), transpose(float3x3(b0, b1, b2)),
                 transpose(float3x3(c0, c1, c2)), transpose(float3x3(d0, d1, d2))};
}

inline void rod_m6_to_array(RodM6 m, thread float M[36]) {
    float3x3 at = transpose(m.a), bt = transpose(m.b);
    float3x3 ct = transpose(m.c), dt = transpose(m.d);
    M[0] = at[0].x; M[1] = at[0].y; M[2] = at[0].z;   M[3] = bt[0].x; M[4] = bt[0].y; M[5] = bt[0].z;
    M[6] = at[1].x; M[7] = at[1].y; M[8] = at[1].z;   M[9] = bt[1].x; M[10] = bt[1].y; M[11] = bt[1].z;
    M[12] = at[2].x; M[13] = at[2].y; M[14] = at[2].z; M[15] = bt[2].x; M[16] = bt[2].y; M[17] = bt[2].z;
    M[18] = ct[0].x; M[19] = ct[0].y; M[20] = ct[0].z; M[21] = dt[0].x; M[22] = dt[0].y; M[23] = dt[0].z;
    M[24] = ct[1].x; M[25] = ct[1].y; M[26] = ct[1].z; M[27] = dt[1].x; M[28] = dt[1].y; M[29] = dt[1].z;
    M[30] = ct[2].x; M[31] = ct[2].y; M[32] = ct[2].z; M[33] = dt[2].x; M[34] = dt[2].y; M[35] = dt[2].z;
}

// ════════════════════════════════════════════════════════════════════════
// Kernel 1a: Per-articulation FK, motion sweep, bias accel & sleep gating
// (jointS emission moved to parallel per-joint steel_rod_aba_prep!)
// ════════════════════════════════════════════════════════════════════════
kernel void steel_rod_aba_fk(constant Params& P [[buffer(0)]],
                             const device int* topo [[buffer(1)]],
                             const device float* dofParams [[buffer(2)]],
                             const device XForm* jointXp [[buffer(3)]],
                             const device XForm* jointXc [[buffer(4)]],
                             const device float4* jointAxis [[buffer(5)]],
                             const device float4* bodyCom [[buffer(6)]],
                             const device float* ctrlIn [[buffer(7)]],
                             const device float* q [[buffer(8)]],
                             const device float* qd [[buffer(9)]],
                             device XForm* bodyQ [[buffer(10)]],
                             device float4* bodyComWorld [[buffer(11)]],
                             device float4* artOrigin [[buffer(12)]],
                             device float* jointS [[buffer(13)]],
                             device float* qdWork [[buffer(14)]],
                             device float* vHat [[buffer(15)]],
                             device float* vOut [[buffer(16)]],
                             const device float* bodyRadius [[buffer(17)]],
                             device float* bodySpeed [[buffer(18)]],
                             device float4* cableState [[buffer(19)]],
                             device float* rodRecords [[buffer(20)]],
                             device float* abaAccum [[buffer(21)]],
                             device float* bodyTwists [[buffer(22)]],
                             device float* jointTauScratch [[buffer(23)]],
                             const device uint* artAsleep [[buffer(24)]],
                             device uint4* artDynState [[buffer(25)]], // x=skipped, y=lastDtBits, z=qHash, w=carriedOk
                             device float4* jointRotP [[buffer(26)]],
                             const device int* bodyTopoFlags [[buffer(27)]],
                             constant uint& mode [[buffer(28)]],       // 0=normal, 1=wake-replay
                             const device int* chunkMeta [[buffer(29)]],
                             const device uint* bodyActive [[buffer(30)]],
                             uint art [[thread_position_in_grid]]) {
    if (art >= P.articulationCount)
        return;

    const int jStart = T_AJS(art);
    const int jEnd = T_AJS(art + 1);
    const int dofBase = T_ADS(art);
    const int n = T_ADC(art);
    const float dt = P.dt;
    const uint dtBits = as_type<uint>(dt);
    const bool isSpatialCable = ((T_ARF(art) & 64) != 0);
    const bool isInextCableArt = ((T_ARF(art) & 128) != 0);
    const bool prescribed = ((T_ARF(art) & 16) != 0);

    if (jStart < jEnd && bodyActive[T_JC(jStart)] == 0u) {
        artOrigin[art].w = -1.0f;
        artDynState[art] = uint4(2u, 0u, 0u, 0u);
        if (mode == 0u) {
            for (int d = 0; d < n; ++d) {
                int g = dofBase + d;
                qdWork[g] = 0.0f;
                vHat[g] = 0.0f;
                vOut[g] = 0.0f;
            }
            for (int j = jStart; j < jEnd; ++j) {
                int child = T_JC(j);
                device float* cTw = bodyTwists + uint(child) * 6u;
                cTw[0] = 0.0f; cTw[1] = 0.0f; cTw[2] = 0.0f;
                cTw[3] = 0.0f; cTw[4] = 0.0f; cTw[5] = 0.0f;
                bodySpeed[child] = 0.0f;
            }
            if (FC_ROD_HAS_DC3 && isInextCableArt) {
                const uint validBase = 2u * P.jointCount + 4u * P.bodyCount;
                cableState[validBase + art].x = 0.0f;
            }
        }
        return;
    }

    if (mode != 0u) {
        uint4 st = artDynState[art];
        if (st.x != 1u || artAsleep[art] != 0u)
            return;
    }

    uint qHash = 2166136261u;
    if (P.sleepSkipConstraints != 0u && !prescribed) {
        int q0 = T_JQS(jStart), q1 = T_JQS(jEnd);
        for (int c = q0; c < q1; ++c) {
            qHash = (qHash ^ as_type<uint>(q[c])) * 16777619u;
        }
        if (mode == 0u && artAsleep[art] != 0u) {
            uint4 prev = artDynState[art];
            if (prev.y == dtBits && prev.z == qHash) {
                bool quiescent = true;
                for (int d = 0; d < n && quiescent; ++d) {
                    int g = dofBase + d;
                    if (S_QD(g) != 0.0f || S_TAU(g) != 0.0f || D_KE(g) != 0.0f || D_KD(g) != 0.0f)
                        quiescent = false;
                }
                if (quiescent && P.hasBodyWrenches != 0u) {
                    for (int j = jStart; j < jEnd && quiescent; ++j) {
                        int child = T_JC(j);
                        const device packed_float3* wrench =
                            (const device packed_float3*)(ctrlIn + 3 * P.dofCount + 6 * child);
                        if (any(float3(wrench[0]) != 0.0f) || any(float3(wrench[1]) != 0.0f))
                            quiescent = false;
                    }
                }
                if (quiescent) {
                    artDynState[art].x = 1u;
                    return;
                }
            }
        }
    }

    for (int d = 0; d < n; ++d) {
        int g = dofBase + d;
        float qdv = S_QD(g);
        qdWork[g] = qdv;
        jointTauScratch[g] = S_TAU(g);
        if (prescribed) {
            vHat[g] = qdv;
            vOut[g] = qdv;
        }
    }

    bool carriedOk = false;
    if (FC_ROD_HAS_DC3 && isInextCableArt && dt > 0.0f) {
        const uint carriedBase = 2u * P.jointCount;
        const uint validBase = carriedBase + 4u * P.bodyCount;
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

    artDynState[art] = uint4(mode != 0u ? 1u : 0u, dtBits, qHash, carriedOk ? 1u : 0u);

    float3 origin = float3(0.0f);
    int prevChild = -1;
    XForm prevPose = XForm{float4(0.0f), float4(0.0f, 0.0f, 0.0f, 1.0f)};
    float3 prevCom = float3(0.0f);
    float3 prevVLin = float3(0.0f), prevVAng = float3(0.0f);
    float3 prevALin = float3(0.0f), prevAAng = float3(0.0f);

    const device int* dfsOrder = FC_ROD_HAS_DFS_ORDER ? (chunkMeta + chunkMeta[4]) : nullptr;
    for (int idx = jStart; idx < jEnd; ++idx) {
        int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
        int parent = T_JP(j);
        int child = T_JC(j);
        int t = T_JT(j);
        int ds = T_JQD(j), de = T_JQD(j + 1);
        int dc = de - ds;

        XForm xwpj = jointXp[j];
        float3 comParent = float3(0.0f);
        float3 vParLin = float3(0.0f), vParAng = float3(0.0f);
        if (parent >= 0) {
            if (!FC_ROD_HAS_BRANCHES || parent == prevChild) {
                xwpj = xmul(prevPose, xwpj);
                comParent = prevCom;
                vParLin = prevVLin;
                vParAng = prevVAng;
            } else {
                xwpj = xmul(bodyQ[parent], xwpj);
                comParent = bodyComWorld[parent].xyz;
                const device float* pTw = bodyTwists + uint(parent) * 6u;
                vParLin = float3(pTw[0], pTw[1], pTw[2]);
                vParAng = float3(pTw[3], pTw[4], pTw[5]);
            }
        }
        XForm xChild;
        float3 comChild;
        if (!P.posesPublished) {
            xChild = steel_joint_pose(P, topo, xwpj, jointXc, jointAxis, q, j);
            comChild = xpoint(xChild, bodyCom[child].xyz);
            bodyQ[child] = xChild;
            bodyComWorld[child] = float4(comChild, 0.0f);
        } else {
            xChild = bodyQ[child];
            comChild = bodyComWorld[child].xyz;
        }
        if (idx == jStart) {
            origin = comChild;
            artOrigin[art] = float4(origin, 0.0f);
        }
        float4 rot = xwpj.q;
        jointRotP[j] = rot;

        float3 eOff = (parent >= 0) ? (comChild - comParent) : float3(0.0f);
        device float* recE = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS + 144u;
        recE[0] = eOff.x; recE[1] = eOff.y; recE[2] = eOff.z; recE[3] = 0.0f;

        float3 vjComLin = float3(0.0f), vjComAng = float3(0.0f);
#if STEEL_HAS_GENERAL_JOINTS
        float3 d6AngBias = float3(0.0f);
#endif
        if (t == JOINT_FREE || (t == JOINT_CABLE && dc == 6)) {
            vjComLin = qrot(rot, float3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2]));
            vjComAng = qrot(rot, float3(qdWork[ds + 3], qdWork[ds + 4], qdWork[ds + 5]));
        } else if (FC_ROD_HAS_DC3 && (t == JOINT_BALL || (t == JOINT_CABLE && dc == 3))) {
            float3 childArm = qrot(xChild.q, bodyCom[child].xyz - jointXc[j].p.xyz);
            vjComAng = qrot(rot, float3(qdWork[ds], qdWork[ds + 1], qdWork[ds + 2]));
            vjComLin = cross(vjComAng, childArm);
        } else if (FC_ROD_HAS_DC1 && t == JOINT_REVOLUTE) {
            float3 childArm = qrot(xChild.q, bodyCom[child].xyz - jointXc[j].p.xyz);
            float3 axis = qrot(rot, jointAxis[j].xyz);
            vjComAng = axis * qdWork[ds];
            vjComLin = cross(vjComAng, childArm);
        } else if (FC_ROD_HAS_DC1 && t == JOINT_PRISMATIC) {
            float3 axis = qrot(rot, jointAxis[j].xyz);
            vjComLin = axis * qdWork[ds];
#if STEEL_HAS_GENERAL_JOINTS
        } else if (FC_ROD_HAS_D6 && t == JOINT_D6) {
            float3 vlOrigin = float3(0.0f), wl = float3(0.0f), slideVel = float3(0.0f);
            steel_general_motion(P, topo, jointAxis, q, qdWork, j, xwpj, origin, jointS,
                                 vlOrigin, wl, slideVel, d6AngBias);
            float3 childArm = qrot(xChild.q, bodyCom[child].xyz - jointXc[j].p.xyz);
            vjComAng = wl;
            vjComLin = slideVel + cross(wl, childArm);
#endif
        }

        float3 vCom = vParLin + cross(vParAng, eOff) + vjComLin;
        float3 va = vParAng + vjComAng;
        device float* cTw = bodyTwists + uint(child) * 6u;
        cTw[0] = vCom.x; cTw[1] = vCom.y; cTw[2] = vCom.z;
        cTw[3] = va.x;   cTw[4] = va.y;   cTw[5] = va.z;
        bodySpeed[child] = length(vCom) + length(va) * bodyRadius[child];

        float3 aCom = float3(0.0f), aAng = float3(0.0f);
        if (!isSpatialCable && !(t == JOINT_FREE && parent < 0)) {
            float3 aParLin = float3(0.0f), aParAng = float3(0.0f);
            if (parent >= 0) {
                if (!FC_ROD_HAS_BRANCHES || parent == prevChild) {
                    aParLin = prevALin;
                    aParAng = prevAAng;
                } else {
                    const device float* pAcc = abaAccum + uint(parent) * ROD_ABA_ACCUM_FLOATS + 42u;
                    aParLin = float3(pAcc[0], pAcc[1], pAcc[2]);
                    aParAng = float3(pAcc[3], pAcc[4], pAcc[5]);
                }
            }
            float3 centrip = cross(vParAng, cross(vParAng, eOff));
            float3 coriolis = 2.0f * cross(vParAng, vjComLin);
            if (t == JOINT_CABLE && dc == 6) {
                aAng = aParAng + cross(va, vjComAng);
                aCom = aParLin + cross(aParAng, eOff) + centrip + coriolis + cross(vjComLin, vjComAng);
            } else if (FC_ROD_HAS_DC1 && t == JOINT_PRISMATIC) {
                aAng = aParAng;
                aCom = aParLin + cross(aParAng, eOff) + centrip + coriolis;
#if STEEL_HAS_GENERAL_JOINTS
            } else if (FC_ROD_HAS_D6 && t == JOINT_D6) {
                float3 childArm = qrot(xChild.q, bodyCom[child].xyz - jointXc[j].p.xyz);
                aAng = aParAng + cross(vParAng, vjComAng) + d6AngBias;
                aCom = aParLin + cross(aParAng, eOff) + centrip + coriolis
                     + cross(vjComAng, cross(vjComAng, childArm)) + cross(d6AngBias, childArm);
#endif
            } else {
                float3 childArm = qrot(xChild.q, bodyCom[child].xyz - jointXc[j].p.xyz);
                aAng = aParAng + cross(vParAng, vjComAng);
                aCom = aParLin + cross(aParAng, eOff) + centrip + coriolis
                     + cross(vjComAng, cross(vjComAng, childArm));
            }
        }
        device float* cAccBias = abaAccum + uint(child) * ROD_ABA_ACCUM_FLOATS + 42u;
        cAccBias[0] = aCom.x; cAccBias[1] = aCom.y; cAccBias[2] = aCom.z;
        cAccBias[3] = aAng.x; cAccBias[4] = aAng.y; cAccBias[5] = aAng.z;

        prevChild = child;
        prevPose = xChild;
        prevCom = comChild;
        prevVLin = vCom;
        prevVAng = va;
        prevALin = aCom;
        prevAAng = aAng;
    }
}

// ════════════════════════════════════════════════════════════════════════
// Kernel 1b: Parallel per-joint jointS, self-inertia, bias wrench & material prep
// ════════════════════════════════════════════════════════════════════════
kernel void steel_rod_aba_prep(constant Params& P [[buffer(0)]],
                               const device int* topo [[buffer(1)]],
                               const device float* dofParams [[buffer(2)]],
                               const device XForm* jointXc [[buffer(3)]],
                               const device float* bodyMass [[buffer(4)]],
                               const device float4* bodyInertia [[buffer(5)]],
                               const device float4* bodyCom [[buffer(6)]],
                               const device float* ctrlIn [[buffer(7)]],
                               const device float* q [[buffer(8)]],
                               const device float* qdWork [[buffer(9)]],
                               const device XForm* bodyQ [[buffer(10)]],
                               const device float4* worldGravity [[buffer(11)]],
                               const device CableJointGPU* cableJoints [[buffer(12)]],
                               device float4* cableState [[buffer(13)]],
                               device float* abaAccum [[buffer(14)]],
                               const device float* bodyTwists [[buffer(15)]],
                               device float* jointTauScratch [[buffer(16)]],
                               device float* jointMmatScratch [[buffer(17)]],
                               const device int* jointArticulation [[buffer(18)]],
                               const device uint4* artDynState [[buffer(19)]],
                               const device float4* jointRotP [[buffer(20)]],
                               device float4* bodySelfInertia [[buffer(21)]],
                               const device int* bodyTopoFlags [[buffer(22)]],
                               const device uint* artAsleep [[buffer(23)]],
                               constant uint& mode [[buffer(24)]],
                               const device XForm* jointXp [[buffer(25)]],
                               const device float4* jointAxis [[buffer(26)]],
                               const device float4* bodyComWorld [[buffer(27)]],
                               const device float4* artOrigin [[buffer(28)]],
                               device float* jointS [[buffer(29)]],
                               uint j [[thread_position_in_grid]]) {
    if (j >= P.jointCount)
        return;

    const uint art = uint(jointArticulation[j]);
    const bool prescribed = ((T_ARF(art) & 16) != 0);
    const uint4 dynSt = artDynState[art];
    if (mode == 0u) {
        if (dynSt.x != 0u) return;
    } else {
        if (dynSt.x != 1u || artAsleep[art] != 0u) return;
    }

    const int parent = T_JP(j);
    const int child = T_JC(j);
    const int t = T_JT(j);
    const int ds = T_JQD(j), de = T_JQD(j + 1), cs = T_JQS(j);
    const int dc = de - ds;
    const float4 rotP = jointRotP[j];

    // Emit root-COM jointS in parallel across all joints (used by steel_integrate & steel_update_sleep)!
    // (JOINT_D6 already emitted jointS inside steel_general_motion in fk.)
    if (dc > 0 && !(FC_ROD_HAS_D6 && t == JOINT_D6)) {
        const float3 origin = artOrigin[art].xyz;
        if (t == JOINT_FREE || (t == JOINT_CABLE && dc == 6)) {
            float3 pivot = (t == JOINT_FREE && parent < 0) ? float3(0.0f) : (bodyComWorld[child].xyz - origin);
            float3x3 Rp = rod_qmat(rotP);
            for (int a = 0; a < 3; ++a) {
                float3 axis = Rp[a];
                device float* SL = jointS + (ds + a) * 6;
                SL[0] = axis.x; SL[1] = axis.y; SL[2] = axis.z;
                SL[3] = 0.0f; SL[4] = 0.0f; SL[5] = 0.0f;
                float3 lin = cross(axis, -pivot);
                device float* SA = jointS + (ds + 3 + a) * 6;
                SA[0] = lin.x; SA[1] = lin.y; SA[2] = lin.z;
                SA[3] = axis.x; SA[4] = axis.y; SA[5] = axis.z;
            }
        } else if (FC_ROD_HAS_DC3 && (t == JOINT_BALL || (t == JOINT_CABLE && dc == 3))) {
            XForm xwpj = jointXp[j];
            if (parent >= 0) xwpj = xmul(bodyQ[parent], xwpj);
            float3 anchorLocal = xwpj.p.xyz - origin;
            float3x3 Rp = rod_qmat(rotP);
            for (int a = 0; a < 3; ++a) {
                float3 axis = Rp[a];
                float3 lin = cross(axis, -anchorLocal);
                device float* S = jointS + (ds + a) * 6;
                S[0] = lin.x; S[1] = lin.y; S[2] = lin.z;
                S[3] = axis.x; S[4] = axis.y; S[5] = axis.z;
            }
        } else if (FC_ROD_HAS_DC1 && t == JOINT_REVOLUTE) {
            XForm xwpj = jointXp[j];
            if (parent >= 0) xwpj = xmul(bodyQ[parent], xwpj);
            float3 anchorLocal = xwpj.p.xyz - origin;
            float3 axis = qrot(rotP, jointAxis[j].xyz);
            float3 lin = cross(axis, -anchorLocal);
            device float* S = jointS + ds * 6;
            S[0] = lin.x; S[1] = lin.y; S[2] = lin.z;
            S[3] = axis.x; S[4] = axis.y; S[5] = axis.z;
        } else if (FC_ROD_HAS_DC1 && t == JOINT_PRISMATIC) {
            float3 axis = qrot(rotP, jointAxis[j].xyz);
            device float* S = jointS + ds * 6;
            S[0] = axis.x; S[1] = axis.y; S[2] = axis.z;
            S[3] = 0.0f; S[4] = 0.0f; S[5] = 0.0f;
        }
    }

    if (prescribed)
        return;

    const float dt = P.dt;
    const float3 gravity = P.hasWorldGravity ? worldGravity[art].xyz : float3(P.gravityX, P.gravityY, P.gravityZ);
    const bool carriedOk = (dynSt.w != 0u);

    device float* acc = abaAccum + uint(child) * ROD_ABA_ACCUM_FLOATS;
    if (FC_ROD_HAS_BRANCHES && (bodyTopoFlags[child] & 1) != 0) {
        for (uint k = 0; k < 36u; ++k) acc[k] = 0.0f;
    }

    // World self-inertia (scaled for drag) stored compactly as 7 floats (m, symmetric Iw).
    const float dampingTime = steel_drag_time(max(P.linearDamping, P.jointAngularDamping), dt);
    const float linearScale = 1.0f + dampingTime * max(P.linearDamping, 0.0f);
    const float angularScale = 1.0f + dampingTime * max(P.jointAngularDamping, 0.0f);
    const float4 rotation = bodyQ[child].q;
    const float3 principal = bodyInertia[child].xyz;
    const float m = bodyMass[child];
    const float3x3 R = rod_qmat(rotation);
    const float3 prinS = principal * angularScale;
    const float3x3 Iw = float3x3(R[0] * prinS.x, R[1] * prinS.y, R[2] * prinS.z) * transpose(R);
    bodySelfInertia[uint(child) * 2u] = float4(m * linearScale, Iw[0][0], Iw[1][0], Iw[2][0]);
    bodySelfInertia[uint(child) * 2u + 1u] = float4(Iw[1][1], Iw[2][1], Iw[2][2], 0.0f);

    // Body bias wrench at child COM -> acc[36..41].
    const device float* cTw = bodyTwists + uint(child) * 6u;
    const float3 vCom = float3(cTw[0], cTw[1], cTw[2]);
    const float3 va = float3(cTw[3], cTw[4], cTw[5]);
    const float3 aCom = float3(acc[42], acc[43], acc[44]);
    const float3 aAng = float3(acc[45], acc[46], acc[47]);
    const float4 qInv = qconj(rotation);
    const float3 momentum = qrot(rotation, principal * qrot(qInv, va));
    const float angularRate = max(P.jointAngularDamping, 0.0f);
    float3 torque = qrot(rotation, principal * qrot(qInv, aAng)) + cross(va, momentum) + angularRate * momentum;
    const float drag = m * max(P.linearDamping, 0.0f);
#if STEEL_HAS_SCALED_GRAVITY
    float3 force = m * (aCom - gravity * bodyInertia[child].w) + drag * vCom;
#else
    float3 force = m * (aCom - gravity) + drag * vCom;
#endif
    if (FC_ROD_HAS_DC3 && carriedOk) {
        const uint carriedBase = 2u * P.jointCount;
        float3 cLin = cableState[carriedBase + 2u * uint(child)].xyz;
        float3 cAng = cableState[carriedBase + 2u * uint(child) + 1u].xyz;
        float invDt = 1.0f / dt;
        force -= (m * invDt) * (cLin - vCom);
        torque -= invDt * qrot(rotation, principal * qrot(qInv, cAng - va));
    }
    if (P.hasBodyWrenches) {
        const device packed_float3* wrench = (const device packed_float3*)(ctrlIn + 3 * P.dofCount + 6 * child);
        force -= float3(wrench[0]);
        torque -= float3(wrench[1]);
    }
    acc[36] = force.x; acc[37] = force.y; acc[38] = force.z;
    acc[39] = torque.x; acc[40] = torque.y; acc[41] = torque.z;

    if (dc == 0)
        return;

    device float* M = jointMmatScratch + j * 36u;
    const bool preRotateSpatial = (dc == 6 && t != JOINT_D6 && P.massLoad == 0.0f);

    if (t == JOINT_CABLE) {
        float4 qRest = cableJoints[j].restQ;
        float dahlLimit = cableJoints[j].dahlParams.x;
        float dahlDecay = cableJoints[j].dahlParams.y;
        bool hasDahl = (dahlLimit > 0.0f && dahlDecay > 0.0f);
        float3 refAlpha = (qRest.x == 0.0f && qRest.y == 0.0f && qRest.z == 0.0f)
            ? float3(0.0f) : rod_angular_measure(qRest).alpha;

        if (FC_ROD_HAS_DC3 && dc == 3) {
            float4 qj = float4(S_Q(cs), S_Q(cs + 1), S_Q(cs + 2), S_Q(cs + 3));
            RodAngularMeasure ang = rod_angular_measure(qj);
            float3 a0 = rod_angle_delta(ang.alpha, refAlpha);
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
            float m00 = 0.0f, m01 = 0.0f, m02 = 0.0f, m11 = 0.0f, m12 = 0.0f, m22 = 0.0f;
            for (int i = 0; i < 3; ++i) {
                float k = D_PK(ds + i);
                float2 dahl = hasDahl ? rod_dahl_terms(prevStress[i], delta0[i], dahlLimit, dahlDecay, k, rate0[i]) : float2(0.0f);
                float dEff = D_PC(ds + i) + dt * (k + dahl.y);
                force0[i] = -(k * a0[i] + dahl.x + dEff * rate0[i]);
                float hd = dt * dEff;
                float3 jr = jwRows[i];
                m00 = fma(hd * jr.x, jr.x, m00);
                m01 = fma(hd * jr.x, jr.y, m01);
                m02 = fma(hd * jr.x, jr.z, m02);
                m11 = fma(hd * jr.y, jr.y, m11);
                m12 = fma(hd * jr.y, jr.z, m12);
                m22 = fma(hd * jr.z, jr.z, m22);
            }
            M[0] = m00; M[1] = m01; M[2] = m02;
            M[6] = m01; M[7] = m11; M[8] = m12;
            M[12] = m02; M[13] = m12; M[14] = m22;
            float3 load0 = ang.JwRow0 * force0.x + ang.JwRow1 * force0.y + ang.JwRow2 * force0.z;
            jointTauScratch[ds + 0] += load0.x;
            jointTauScratch[ds + 1] += load0.y;
            jointTauScratch[ds + 2] += load0.z;
        } else {
            float3 p = float3(S_Q(cs), S_Q(cs + 1), S_Q(cs + 2));
            float4 qj = float4(S_Q(cs + 3), S_Q(cs + 4), S_Q(cs + 5), S_Q(cs + 6));
            RodAngularMeasure ang = rod_angular_measure(qj);
            float3 a0 = rod_angle_delta(ang.alpha, refAlpha);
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

            float3 hdLin;
            float3 forceLin;
            for (int i = 0; i < 3; ++i) {
                float k = D_PK(ds + i);
                float dEff = D_PC(ds + i) + dt * k;
                forceLin[i] = -(k * p[i] + dEff * rateLin[i]);
                hdLin[i] = dt * dEff;
            }
            float3x3 M00 = float3x3(float3(hdLin.x, 0.0f, 0.0f),
                                    float3(0.0f, hdLin.y, 0.0f),
                                    float3(0.0f, 0.0f, hdLin.z));
            float3x3 E = rod_skew(lever);
            float3x3 M01 = float3x3(E[0] * hdLin, E[1] * hdLin, E[2] * hdLin);
            float3x3 M11 = transpose(E) * M01;

            float3 forceAng = float3(0.0f);
            float3 jwRows[3] = {ang.JwRow0, ang.JwRow1, ang.JwRow2};
            for (int i = 0; i < 3; ++i) {
                float k = D_PK(ds + 3 + i);
                float2 dahl = hasDahl ? rod_dahl_terms(prevStress[i], delta0[i], dahlLimit, dahlDecay, k, rateAng[i]) : float2(0.0f);
                float dEff = D_PC(ds + 3 + i) + dt * (k + dahl.y);
                forceAng[i] = -(k * a0[i] + dahl.x + dEff * rateAng[i]);
                float hd = dt * dEff;
                float3 jr = jwRows[i];
                M11 = M11 + rod_outer3(hd * jr, jr);
            }
            float3 loadAng = cross(forceLin, lever)
                + ang.JwRow0 * forceAng.x + ang.JwRow1 * forceAng.y + ang.JwRow2 * forceAng.z;
            float3 tauL = float3(jointTauScratch[ds], jointTauScratch[ds + 1], jointTauScratch[ds + 2]) + forceLin;
            float3 tauA = float3(jointTauScratch[ds + 3], jointTauScratch[ds + 4], jointTauScratch[ds + 5]) + loadAng;

            if (preRotateSpatial) {
                M00[0][0] += D_ARM(ds + 0); M00[1][1] += D_ARM(ds + 1); M00[2][2] += D_ARM(ds + 2);
                M11[0][0] += D_ARM(ds + 3); M11[1][1] += D_ARM(ds + 4); M11[2][2] += D_ARM(ds + 5);
                float3x3 Rp = rod_qmat(rotP);
                float3x3 RpT = transpose(Rp);
                float3x3 W00 = Rp * M00 * RpT;
                float3x3 W01 = Rp * M01 * RpT;
                float3x3 W11 = Rp * M11 * RpT;
                rm6_store(M, RodM6{W00, W01, transpose(W01), W11});
                float3 tLw = Rp * tauL;
                float3 tAw = Rp * tauA;
                jointTauScratch[ds + 0] = tLw.x; jointTauScratch[ds + 1] = tLw.y; jointTauScratch[ds + 2] = tLw.z;
                jointTauScratch[ds + 3] = tAw.x; jointTauScratch[ds + 4] = tAw.y; jointTauScratch[ds + 5] = tAw.z;
            } else {
                rm6_store(M, RodM6{M00, M01, transpose(M01), M11});
                jointTauScratch[ds + 0] = tauL.x; jointTauScratch[ds + 1] = tauL.y; jointTauScratch[ds + 2] = tauL.z;
                jointTauScratch[ds + 3] = tauA.x; jointTauScratch[ds + 4] = tauA.y; jointTauScratch[ds + 5] = tauA.z;
            }
        }
    } else if (t == JOINT_FREE) {
        if (preRotateSpatial) {
            float3 aL = float3(D_ARM(ds + 0), D_ARM(ds + 1), D_ARM(ds + 2));
            float3 aA = float3(D_ARM(ds + 3), D_ARM(ds + 4), D_ARM(ds + 5));
            float3x3 Rp = rod_qmat(rotP);
            float3x3 RpT = transpose(Rp);
            float3x3 W00 = float3x3(Rp[0] * aL.x, Rp[1] * aL.y, Rp[2] * aL.z) * RpT;
            float3x3 W11 = float3x3(Rp[0] * aA.x, Rp[1] * aA.y, Rp[2] * aA.z) * RpT;
            float3x3 z = rod_mat3_zero();
            rm6_store(M, RodM6{W00, z, z, W11});
            float3 tauL = float3(jointTauScratch[ds], jointTauScratch[ds + 1], jointTauScratch[ds + 2]);
            float3 tauA = float3(jointTauScratch[ds + 3], jointTauScratch[ds + 4], jointTauScratch[ds + 5]);
            float3 tLw = Rp * tauL, tAw = Rp * tauA;
            jointTauScratch[ds + 0] = tLw.x; jointTauScratch[ds + 1] = tLw.y; jointTauScratch[ds + 2] = tLw.z;
            jointTauScratch[ds + 3] = tAw.x; jointTauScratch[ds + 4] = tAw.y; jointTauScratch[ds + 5] = tAw.z;
        } else {
            for (uint k = 0; k < 36u; ++k) M[k] = 0.0f;
        }
    } else if (FC_ROD_HAS_DC3 && t == JOINT_BALL) {
        M[0] = 0.0f; M[1] = 0.0f; M[2] = 0.0f;
        M[6] = 0.0f; M[7] = 0.0f; M[8] = 0.0f;
        M[12] = 0.0f; M[13] = 0.0f; M[14] = 0.0f;
    } else if (FC_ROD_HAS_DC1 || FC_ROD_HAS_D6) {
        for (int k = 0; k < dc; ++k) {
            int d = ds + k;
            int c = cs + k;
            float qj = S_Q(c);
            float qdj = qdWork[d];
            float ke = D_KE(d);
            float mDiag = 0.0f;
            float pk = D_PK(d), pc = max(D_PC(d), 0.0f);
            if (pk != 0.0f || pc > 0.0f) {
                float sref = D_SREF(d);
                jointTauScratch[d] += pk * (sref - qj) - pc * qdj;
                mDiag += dt * pc;
            }
            float lo = D_LOW(d), hi = D_HIGH(d);
            float qPred = qj + dt * qdj;
            if (isfinite(lo) && qPred < lo) {
                float kLim = max(2000.0f, 10.0f * max(ke, pk));
                float cLim = max(20.0f, 2.0f * dt * kLim);
                jointTauScratch[d] += kLim * (lo - qj - dt * qdj) - cLim * qdj;
                mDiag += dt * (dt * kLim + cLim);
            } else if (isfinite(hi) && qPred > hi) {
                float kLim = max(2000.0f, 10.0f * max(ke, pk));
                float cLim = max(20.0f, 2.0f * dt * kLim);
                jointTauScratch[d] += kLim * (hi - qj - dt * qdj) - cLim * qdj;
                mDiag += dt * (dt * kLim + cLim);
            }
            M[k * 6 + k] = mDiag;
        }
    }
}

// Helper: exact 1-DOF KKT check for box-bounded implicit PD drive.
inline void rod_apply_pd_drive_1dof(constant Params& P,
                                    const device float* dofParams,
                                    const device float* ctrlIn,
                                    const device float* q,
                                    const device float* qdWork,
                                    int t, int d, int coordIdx,
                                    float stuDiag, float kDiag, float stPa,
                                    thread float& tauVal, thread float& kPdAdd) {
    float dt = P.dt;
    float ke = D_KE(d), kd = D_KD(d);
    float K_pd = dt * (dt * ke + kd);
    if (K_pd <= 0.0f) return;
    float cap = D_EFF(d);
    float eff = fabs(cap);
    float qj = S_Q(coordIdx);
    float qdj = qdWork[d];
    float error = qj - S_TP(d);
    if (t == JOINT_REVOLUTE && !isfinite(cap))
        error -= 6.28318530718f * floor((error + 3.14159265359f) / 6.28318530718f);
    float raw = -(ke * (error + dt * qdj) + kd * (qdj - S_TV(d)));
    if (!isfinite(cap)) {
        tauVal += raw;
        kPdAdd = K_pd;
    } else if (cap < 0.0f) {
        tauVal += clamp(raw, cap, -cap);
        kPdAdd = K_pd;
    } else if (cap > 0.0f) {
        float iEff = max(stuDiag + kDiag, 0.0f);
        float tauExt = tauVal - stPa;
        float num = raw * iEff - K_pd * tauExt;
        if (fabs(num) <= eff * (iEff + K_pd)) {
            tauVal += raw;
            kPdAdd = K_pd;
        } else {
            tauVal += copysign(eff, num);
        }
    }
}

// Out-of-line cold helpers keep steel_rod_aba_dynamics hot loop < 20 KB in L1 I-cache!
__attribute__((noinline))
static void rod_factor_dc3(constant Params& P, const device float* dofParams,
                           const device XForm* jointXc, const device float4* bodyCom,
                           const device XForm* bodyQ, const device float4* jointRotP,
                           const device float* M, device float* jointTauScratch,
                           device float* rec, device float* acc,
                           int j, int parent, int child, int ds, float3 eOff,
                           RodM6 Ia, RodV6 pa,
                           thread RodM6& outIred, thread RodV6& outPPass) {
    const float3x3 Rp = rod_qmat(jointRotP[j]);
    const float3 childArm = qrot(bodyQ[child].q, bodyCom[child].xyz - jointXc[j].p.xyz);
    const float3x3 S0 = rod_neg3(rod_skew(childArm) * Rp);
    const float3x3 S1 = Rp;
    const float3x3 U0 = Ia.a * S0 + Ia.b * S1;
    const float3x3 U1 = Ia.c * S0 + Ia.d * S1;
    const float3x3 STU = transpose(S0) * U0 + transpose(S1) * U1;
    float3x3 K3 = transpose(float3x3(float3(M[0], M[1], M[2]),
                                     float3(M[6], M[7], M[8]),
                                     float3(M[12], M[13], M[14])));
    K3[0][0] += D_ARM(ds + 0); K3[1][1] += D_ARM(ds + 1); K3[2][2] += D_ARM(ds + 2);
    float3x3 D3 = STU + K3;
    if (P.massLoad > 0.0f) {
        D3[0][0] *= (1.0f + P.massLoad); D3[1][1] *= (1.0f + P.massLoad); D3[2][2] *= (1.0f + P.massLoad);
        K3[0][0] = D3[0][0] - STU[0][0]; K3[1][1] = D3[1][1] - STU[1][1]; K3[2][2] = D3[2][2] - STU[2][2];
    }
    const float3x3 Dinv = rm6_inv3(D3);
    const float3x3 Wu0 = U0 * Dinv, Wu1 = U1 * Dinv;
    const float3x3 SD0 = S0 * Dinv, SD1 = S1 * Dinv;
    rm6_store(rec + 36u, RodM6{SD0 * transpose(S0), SD0 * transpose(S1), SD1 * transpose(S0), SD1 * transpose(S1)});
    const float3x3 Z3 = rod_mat3_zero();
    rm6_store(rec + 72u, RodM6{rod_neg3(Dinv * transpose(S0)), rod_neg3(Dinv * transpose(S1)), Z3, Z3});
    const float3x3 I3 = rod_mat3_id();
    const RodM6 Pmat = RodM6{I3 - Wu0 * transpose(S0), rod_neg3(Wu0 * transpose(S1)),
                             rod_neg3(Wu1 * transpose(S0)), I3 - Wu1 * transpose(S1)};
    rm6_store(rec + 0u, rm6_shift_left(Pmat, eOff));
    if (parent >= 0) {
        rm6_store(rec + 108u, rm6_shift_right(RodM6{rod_neg3(transpose(Wu0)), rod_neg3(transpose(Wu1)), Z3, Z3}, eOff));
    } else {
        rm6_store(rec + 108u, rm6_zero());
    }
    const float3 stPa = transpose(S0) * pa.l + transpose(S1) * pa.a;
    const float3 tau3 = float3(jointTauScratch[ds], jointTauScratch[ds + 1], jointTauScratch[ds + 2]);
    const float3 dInvU3 = Dinv * (tau3 - stPa);
    jointTauScratch[ds + 0] = dInvU3.x; jointTauScratch[ds + 1] = dInvU3.y; jointTauScratch[ds + 2] = dInvU3.z;
    rv6_store(acc + 42u, RodV6{S0 * dInvU3, S1 * dInvU3});
    if (parent >= 0) {
        const RodM6 t1 = rm6_mul(rm6_mul(Pmat, Ia), rm6_transpose(Pmat));
        const float3x3 WK0 = Wu0 * K3, WK1 = Wu1 * K3;
        const RodM6 t2 = RodM6{WK0 * transpose(Wu0), WK0 * transpose(Wu1), WK1 * transpose(Wu0), WK1 * transpose(Wu1)};
        outIred = rm6_sym(rm6_add(t1, t2));
        outPPass = rv6_add(pa, RodV6{U0 * dInvU3, U1 * dInvU3});
    }
}

__attribute__((noinline))
static void rod_factor_dc1(constant Params& P, const device int* topo, const device float* dofParams,
                           const device XForm* jointXc, const device float4* jointAxis,
                           const device float4* bodyCom, const device float* ctrlIn,
                           const device float* q, const device float* qdWork,
                           const device XForm* bodyQ, const device float4* jointRotP,
                           const device float* M, device float* jointTauScratch,
                           device float* rec, device float* acc,
                           int j, int t, int parent, int child, int ds, float3 eOff,
                           RodM6 Ia, RodV6 pa,
                           thread RodM6& outIred, thread RodV6& outPPass) {
    const float3 axis = qrot(jointRotP[j], jointAxis[j].xyz);
    float3 sL, sA;
    if (t == JOINT_PRISMATIC) {
        sL = axis; sA = float3(0.0f);
    } else {
        float3 childArm = qrot(bodyQ[child].q, bodyCom[child].xyz - jointXc[j].p.xyz);
        sL = cross(axis, childArm); sA = axis;
    }
    const RodV6 u = rm6_mul_v6(Ia, RodV6{sL, sA});
    const float stu = dot(sL, u.l) + dot(sA, u.a);
    const float stPa = dot(sL, pa.l) + dot(sA, pa.a);
    float k0 = M[0] + D_ARM(ds);
    float tau0 = jointTauScratch[ds];
    float kPdAdd = 0.0f;
    rod_apply_pd_drive_1dof(P, dofParams, ctrlIn, q, qdWork, t, ds, T_JQS(j),
                            stu, k0, stPa, tau0, kPdAdd);
    k0 += kPdAdd;
    float d0 = (stu + k0) * (1.0f + P.massLoad);
    k0 = d0 - stu;
    const float dInv = (fabs(d0) > 1.0e-20f) ? (1.0f / d0) : 0.0f;
    const float3 wuL = u.l * dInv, wuA = u.a * dInv;
    const float3 dsL = sL * dInv, dsA = sA * dInv;
    rm6_store(rec + 36u, RodM6{rod_outer3(dsL, sL), rod_outer3(dsL, sA),
                               rod_outer3(dsA, sL), rod_outer3(dsA, sA)});
    for (uint k = 6u; k < 36u; ++k) rec[72u + k] = 0.0f;
    rec[72u + 0u] = -dsL.x; rec[72u + 1u] = -dsL.y; rec[72u + 2u] = -dsL.z;
    rec[72u + 3u] = -dsA.x; rec[72u + 4u] = -dsA.y; rec[72u + 5u] = -dsA.z;
    const float3x3 I3 = rod_mat3_id();
    const RodM6 Pmat = RodM6{I3 - rod_outer3(wuL, sL), rod_neg3(rod_outer3(wuL, sA)),
                             rod_neg3(rod_outer3(wuA, sL)), I3 - rod_outer3(wuA, sA)};
    rm6_store(rec + 0u, rm6_shift_left(Pmat, eOff));
    for (uint k = 6u; k < 36u; ++k) rec[108u + k] = 0.0f;
    if (parent >= 0) {
        float3 nwL = -wuL;
        float3 nwA = -wuA + cross(eOff, nwL);
        rec[108u + 0u] = nwL.x; rec[108u + 1u] = nwL.y; rec[108u + 2u] = nwL.z;
        rec[108u + 3u] = nwA.x; rec[108u + 4u] = nwA.y; rec[108u + 5u] = nwA.z;
    } else {
        for (uint k = 0u; k < 6u; ++k) rec[108u + k] = 0.0f;
    }
    const float dInvU0 = dInv * (tau0 - stPa);
    jointTauScratch[ds] = dInvU0;
    rv6_store(acc + 42u, RodV6{sL * dInvU0, sA * dInvU0});
    if (parent >= 0) {
        const RodM6 t1 = rm6_mul(rm6_mul(Pmat, Ia), rm6_transpose(Pmat));
        const float3 kwL = k0 * wuL, kwA = k0 * wuA;
        const RodM6 t2 = RodM6{rod_outer3(kwL, wuL), rod_outer3(kwL, wuA),
                               rod_outer3(kwA, wuL), rod_outer3(kwA, wuA)};
        outIred = rm6_sym(rm6_add(t1, t2));
        outPPass = rv6_add(pa, RodV6{u.l * dInvU0, u.a * dInvU0});
    }
}

__attribute__((noinline))
static void rod_factor_general(constant Params& P, const device int* topo, const device float* dofParams,
                               const device XForm* jointXc, const device float4* jointAxis,
                               const device float4* bodyCom, const device float* ctrlIn,
                               const device float* q, const device float* qdWork,
                               const device XForm* bodyQ, const device float4* jointRotP,
                               const device float* M, device float* jointTauScratch,
                               device float* rec, device float* acc,
                               int j, int t, int parent, int child, int ds, int dc, float3 eOff,
                               RodM6 Ia, RodV6 pa,
                               thread RodM6& outIred, thread RodV6& outPPass) {
    float Sarr[36];
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 36; ++k) Sarr[k] = 0.0f;
    const float4 rotP = jointRotP[j];
#if STEEL_HAS_GENERAL_JOINTS
    if (t == JOINT_D6) {
        int cs = T_JQS(j);
        int nLin = int(jointAxis[j].w);
        float3 childArm = qrot(bodyQ[child].q, bodyCom[child].xyz - jointXc[j].p.xyz);
        float4 chainRot = rotP;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < dc; ++k) {
            float3 basis = jointAxis[P.jointCount + ds + k].xyz;
            if (k < nLin) {
                float3 ax = qrot(rotP, basis);
                Sarr[0 * 6 + k] = ax.x; Sarr[1 * 6 + k] = ax.y; Sarr[2 * 6 + k] = ax.z;
            } else {
                float3 ax = qrot(chainRot, basis);
                float3 lin = cross(ax, childArm);
                Sarr[0 * 6 + k] = lin.x; Sarr[1 * 6 + k] = lin.y; Sarr[2 * 6 + k] = lin.z;
                Sarr[3 * 6 + k] = ax.x;  Sarr[4 * 6 + k] = ax.y;  Sarr[5 * 6 + k] = ax.z;
                chainRot = qmul(chainRot, steel_axis_rotation(basis, S_Q(cs + k)));
            }
        }
    } else
#endif
    {
        float3x3 Rp = rod_qmat(rotP);
        for (int c = 0; c < 3; ++c) {
            Sarr[0 * 6 + c] = Rp[c].x; Sarr[1 * 6 + c] = Rp[c].y; Sarr[2 * 6 + c] = Rp[c].z;
            Sarr[3 * 6 + (3 + c)] = Rp[c].x; Sarr[4 * 6 + (3 + c)] = Rp[c].y; Sarr[5 * 6 + (3 + c)] = Rp[c].z;
        }
    }
    const RodM6 Smat = rod_array_to_m6(Sarr);
    const RodM6 Umat = rm6_mul(Ia, Smat);
    const RodM6 ST = rm6_transpose(Smat);
    const RodM6 STUmat = rm6_mul(ST, Umat);
    const RodV6 stPaV = rm6_mul_v6(ST, pa);
    float stPaArr[6] = {stPaV.l.x, stPaV.l.y, stPaV.l.z, stPaV.a.x, stPaV.a.y, stPaV.a.z};
    float STUarr[36], Karr[36], Darr[36];
    rod_m6_to_array(STUmat, STUarr);
    #pragma clang loop unroll(disable)
    for (int rr = 0; rr < 6; ++rr) {
        for (int cc = 0; cc < 6; ++cc) {
            float arm = (rr == cc && rr < dc) ? D_ARM(ds + rr) : 0.0f;
            Karr[rr * 6 + cc] = (rr < dc && cc < dc) ? (M[rr * 6 + cc] + arm) : 0.0f;
        }
    }
    float tauArr[6] = {0, 0, 0, 0, 0, 0};
    #pragma clang loop unroll(disable)
    for (int r = 0; r < dc; ++r) {
        tauArr[r] = jointTauScratch[ds + r];
        if (t == JOINT_D6) {
            float kPdAdd = 0.0f;
            rod_apply_pd_drive_1dof(P, dofParams, ctrlIn, q, qdWork, t, ds + r, T_JQS(j) + r,
                                    STUarr[r * 6 + r], Karr[r * 6 + r], stPaArr[r], tauArr[r], kPdAdd);
            Karr[r * 6 + r] += kPdAdd;
        }
    }
    #pragma clang loop unroll(disable)
    for (int rr = 0; rr < 6; ++rr) {
        for (int cc = 0; cc < 6; ++cc) {
            if (rr < dc && cc < dc) {
                float v = STUarr[rr * 6 + cc] + Karr[rr * 6 + cc];
                if (rr == cc) {
                    v *= (1.0f + P.massLoad);
                    Karr[rr * 6 + cc] = v - STUarr[rr * 6 + cc];
                }
                Darr[rr * 6 + cc] = v;
            } else {
                Darr[rr * 6 + cc] = (rr == cc) ? 1.0f : 0.0f;
            }
        }
    }
    float DinvArr[36];
    rod_gj_general(Darr, DinvArr, dc);
    const RodM6 DinvMat = rod_array_to_m6(DinvArr);
    const RodM6 Kmat = rod_array_to_m6(Karr);
    const RodM6 WuMat = rm6_mul(Umat, DinvMat);
    const RodM6 Wmat = rm6_scale(rm6_mul(DinvMat, ST), -1.0f);
    const RodM6 Lmat = rm6_mul(rm6_mul(Smat, DinvMat), ST);
    const RodM6 WuST = rm6_mul(WuMat, ST);
    const RodM6 I6 = rm6_id();
    const RodM6 Pmat = RodM6{I6.a - WuST.a, rod_neg3(WuST.b), rod_neg3(WuST.c), I6.d - WuST.d};
    rm6_store(rec + 0u, rm6_shift_left(Pmat, eOff));
    rm6_store(rec + 36u, Lmat);
    rm6_store(rec + 72u, Wmat);
    if (parent >= 0) {
        rm6_store(rec + 108u, rm6_shift_right(rm6_scale(rm6_transpose(WuMat), -1.0f), eOff));
    } else {
        rm6_store(rec + 108u, rm6_zero());
    }
    float uArr[6] = {0, 0, 0, 0, 0, 0};
    for (int k = 0; k < dc; ++k) uArr[k] = tauArr[k] - stPaArr[k];
    const RodV6 uVec = RodV6{float3(uArr[0], uArr[1], uArr[2]), float3(uArr[3], uArr[4], uArr[5])};
    const RodV6 dInvUV = rm6_mul_v6(DinvMat, uVec);
    float dInvUArr[6] = {dInvUV.l.x, dInvUV.l.y, dInvUV.l.z, dInvUV.a.x, dInvUV.a.y, dInvUV.a.z};
    for (int k = 0; k < dc; ++k) jointTauScratch[ds + k] = dInvUArr[k];
    rv6_store(acc + 42u, rm6_mul_v6(Smat, dInvUV));
    if (parent >= 0) {
        if (dc == 6 && t != JOINT_D6) {
            outIred = rm6_sym(rm6_mul(rm6_mul(WuMat, Kmat), ST));
        } else {
            const RodM6 t1 = rm6_mul(rm6_mul(Pmat, Ia), rm6_transpose(Pmat));
            const RodM6 t2 = rm6_mul(rm6_mul(WuMat, Kmat), rm6_transpose(WuMat));
            outIred = rm6_sym(rm6_add(t1, t2));
        }
        outPPass = rv6_add(pa, rm6_mul_v6(Umat, dInvUV));
    }
}

// ════════════════════════════════════════════════════════════════════════
// Kernel 1c: Zero-shuffle RodM6 O(N) ABA Factorization + Forward vHat
// ════════════════════════════════════════════════════════════════════════
kernel void steel_rod_aba_dynamics(constant Params& P [[buffer(0)]],
                                   const device int* topo [[buffer(1)]],
                                   const device float* dofParams [[buffer(2)]],
                                   const device XForm* jointXc [[buffer(3)]],
                                   const device float4* jointAxis [[buffer(4)]],
                                   const device float4* bodyCom [[buffer(5)]],
                                   const device float* ctrlIn [[buffer(6)]],
                                   const device float* q [[buffer(7)]],
                                   const device float* qdWork [[buffer(8)]],
                                   const device XForm* bodyQ [[buffer(9)]],
                                   device float* vHat [[buffer(10)]],
                                   device float* vOut [[buffer(11)]],
                                   device float* rodRecords [[buffer(12)]],
                                   device float* abaAccum [[buffer(13)]],
                                   device float* bodyTwists [[buffer(14)]],
                                   device float* jointTauScratch [[buffer(15)]],
                                   const device float* jointMmatScratch [[buffer(16)]],
                                   device uint4* artDynState [[buffer(17)]],
                                   const device float4* jointRotP [[buffer(18)]],
                                   const device float4* bodySelfInertia [[buffer(19)]],
                                   const device int* bodyTopoFlags [[buffer(20)]],
                                   const device uint* artAsleep [[buffer(21)]],
                                   constant uint& mode [[buffer(22)]],
                                   const device int* chunkMeta [[buffer(23)]],
                                   uint art [[thread_position_in_grid]]) {
    if (art >= P.articulationCount)
        return;
    if ((T_ARF(art) & 16) != 0)
        return;

    const bool isChunked = FC_ROD_USE_CHUNKS && (chunkMeta[chunkMeta[1] + int(art) * 2 + 1] >= 2);
    const uint4 dynSt = artDynState[art];
    if (mode == 0u) {
        if (dynSt.x != 0u) return;
    } else {
        if (dynSt.x != 1u || artAsleep[art] != 0u) return;
        if (!isChunked) artDynState[art].x = 0u;
    }

    const int jStart = T_AJS(art);
    const int jEnd = T_AJS(art + 1);
    const float dt = P.dt;

    // Step 2: Leaf-to-root O(N) ABA factorization (in DFS pre-order so branch chains carry in registers).
    const device int* dfsOrder = FC_ROD_HAS_DFS_ORDER ? (chunkMeta + chunkMeta[4]) : nullptr;
    int carryBody = -1;
    RodM6 carryI = rm6_zero();
    RodV6 carryP = rv6_zero();

    for (int idx = jEnd - 1; idx >= jStart; --idx) {
        const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
        const int parent = T_JP(j);
        const int child = T_JC(j);
        const int t = T_JT(j);
        const int ds = T_JQD(j), de = T_JQD(j + 1);
        const int dc = de - ds;
        device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
        const float3 eOff = float3(rec[144], rec[145], rec[146]);
        device float* acc = abaAccum + uint(child) * ROD_ABA_ACCUM_FLOATS;

        RodM6 Ia = rod_load_self_inertia(bodySelfInertia, child);
        RodV6 pa = rv6_load(acc + 36u);
        if (FC_ROD_HAS_BRANCHES && (bodyTopoFlags[child] & 1) != 0) {
            Ia = rm6_add(Ia, rm6_load(acc));
        }
        if (carryBody == child) {
            Ia = rm6_add(Ia, carryI);
            pa = rv6_add(pa, carryP);
            carryBody = -1;
        }

        bool isKinBody = false;
#if STEEL_HAS_KINEMATIC_BODIES
        if (FC_ROD_HAS_FIXED_OR_KIN) {
            isKinBody = (P.hasPrescribedMotion != 0u && bodyCom[child].w != 0.0f);
        }
#endif

        RodM6 Ired = Ia;
        RodV6 pPass = pa;

        if (FC_ROD_HAS_FIXED_OR_KIN && (dc == 0 || isKinBody)) {
            rm6_store(rec + 0u, rm6_shift_left(rm6_id(), eOff));
            RodM6 Z = rm6_zero();
            rm6_store(rec + 36u, Z);
            rm6_store(rec + 72u, Z);
            rm6_store(rec + 108u, Z);
            rv6_store(acc + 42u, rv6_zero());
            for (int k = 0; k < dc; ++k) jointTauScratch[ds + k] = 0.0f;
        } else {
            const device float* M = jointMmatScratch + uint(j) * 36u;
            if (dc == 6 && !(FC_ROD_HAS_D6 && t == JOINT_D6) && P.massLoad == 0.0f) {
                const RodM6 Kw = rm6_load(M);
                const RodM6 Dw = rm6_add(Ia, Kw);
                const RodM6 Minv = rm6_inv_sym(Dw);
                rm6_store(rec + 36u, Minv);

                const RodV6 tauW = rv6_load(jointTauScratch + ds);
                const RodV6 s_dInvU = rm6_mul_v6(Minv, rv6_sub(tauW, pa));
                rv6_store(acc + 42u, s_dInvU);

                if (parent >= 0) {
                    const RodM6 Pmat = rm6_mul(Kw, Minv);
                    rm6_store(rec + 0u, rm6_shift_left(Pmat, eOff));
                    Ired = rm6_sym(rm6_mul(Pmat, Ia));
                    pPass = rv6_add(pa, rm6_mul_v6(Ia, s_dInvU));
                } else {
                    rm6_store(rec + 0u, rm6_zero());
                }
            } else if (FC_ROD_HAS_DC3 && dc == 3 && !(FC_ROD_HAS_D6 && t == JOINT_D6)) {
                rod_factor_dc3(P, dofParams, jointXc, bodyCom, bodyQ, jointRotP, M,
                               jointTauScratch, rec, acc, j, parent, child, ds, eOff, Ia, pa, Ired, pPass);
            } else if (FC_ROD_HAS_DC1 && dc == 1 && !(FC_ROD_HAS_D6 && t == JOINT_D6)) {
                rod_factor_dc1(P, topo, dofParams, jointXc, jointAxis, bodyCom, ctrlIn, q, qdWork,
                               bodyQ, jointRotP, M, jointTauScratch, rec, acc, j, t, parent, child, ds, eOff, Ia, pa, Ired, pPass);
            } else {
                rod_factor_general(P, topo, dofParams, jointXc, jointAxis, bodyCom, ctrlIn, q, qdWork,
                                   bodyQ, jointRotP, M, jointTauScratch, rec, acc, j, t, parent, child, ds, dc, eOff, Ia, pa, Ired, pPass);
            }
        }

        if (parent >= 0) {
            RodM6 Ish = rm6_shift_right(rm6_shift_left(Ired, eOff), eOff);
            RodV6 psh = rv6_shift_wrench(pPass, eOff);
            const int prevJ = (idx > jStart) ? (FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx - 1] : (idx - 1)) : -1;
            if (!FC_ROD_HAS_BRANCHES || (prevJ >= 0 && parent == T_JC(prevJ))) {
                carryBody = parent; carryI = Ish; carryP = psh;
            } else {
                device float* pAcc = abaAccum + uint(parent) * ROD_ABA_ACCUM_FLOATS;
                rm6_store(pAcc, rm6_add(rm6_load(pAcc), Ish));
                rv6_store(pAcc + 36u, rv6_add(rv6_load(pAcc + 36u), psh));
            }
        }
    }

    // Chunked articulations run Step 3 in parallel inside steel_rod_aba_chunks_fwd.
    if (isChunked) return;

    // Step 3: Root-to-leaf O(N) unconstrained velocity vHat & initial body COM twists.
    int prevChild = -1;
    RodV6 prevA = rv6_zero();

    for (int idx = jStart; idx < jEnd; ++idx) {
        const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
        const int parent = T_JP(j);
        const int child = T_JC(j);
        const int t = T_JT(j);
        const int ds = T_JQD(j), de = T_JQD(j + 1);
        const int dc = de - ds;
        const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
        device float* acc = abaAccum + uint(child) * ROD_ABA_ACCUM_FLOATS;

        RodV6 aPar = rv6_zero();
        if (parent >= 0) {
            aPar = (!FC_ROD_HAS_BRANCHES || parent == prevChild)
                ? prevA : rv6_load(abaAccum + uint(parent) * ROD_ABA_ACCUM_FLOATS + 36u);
        }

        const RodV6 s_dInvU = rv6_load(acc + 42u);
        const RodV6 aChild = (parent >= 0) ? rv6_add(s_dInvU, rm6_load_mulT_v6(rec + 0u, aPar)) : s_dInvU;
        if (FC_ROD_HAS_BRANCHES && (bodyTopoFlags[child] & 2) != 0) {
            rv6_store(acc + 36u, aChild);
        }
        prevChild = child;
        prevA = aChild;

        if (dc > 0 && !(dc == 6 && !(FC_ROD_HAS_D6 && t == JOINT_D6) && P.massLoad == 0.0f)) {
            const device float* Qbase = rec + 108u;
            for (int k = 0; k < dc; ++k) {
                float qdd = jointTauScratch[ds + k];
                if (parent >= 0) qdd += rod_load_row_dot_v6(Qbase + uint(k) * 6u, aPar);
                float vH = qdWork[ds + k] + dt * qdd;
                vHat[ds + k] = vH;
                vOut[ds + k] = vH;
            }
        }

        device float* cTw = bodyTwists + uint(child) * 6u;
        RodV6 vPre = rv6_load(cTw);
        rv6_store(cTw, RodV6{fma(dt, aChild.l, vPre.l), fma(dt, aChild.a, vPre.a)});
    }
}

// ════════════════════════════════════════════════════════════════════════
// Kernel 1d: Parallel chunk transition products (chunkB) + chunk-scan forward vHat/bodyTwists
// ════════════════════════════════════════════════════════════════════════
inline void rod_chunks_fwd_barrier() {
    if (FC_ROD_SOLVE_MULTI_SIMD) threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    else simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
}

inline void rod_chunks_fwd_write_vhat(int j, int parent, float dt, RodV6 aPar,
                                      constant Params& P, const device int* topo,
                                      const device float* rec, const device float* qdWork,
                                      const device float* jointTauScratch,
                                      device float* vHat, device float* vOut) {
    const int ds = T_JQD(j), de = T_JQD(j + 1);
    const int dc = de - ds;
    const int t = T_JT(j);
    if (dc > 0 && !(dc == 6 && !(FC_ROD_HAS_D6 && t == JOINT_D6) && P.massLoad == 0.0f)) {
        const device float* Qbase = rec + 108u;
        for (int k = 0; k < dc; ++k) {
            float qdd = jointTauScratch[ds + k];
            if (parent >= 0) qdd += rod_load_row_dot_v6(Qbase + uint(k) * 6u, aPar);
            float vH = qdWork[ds + k] + dt * qdd;
            vHat[ds + k] = vH;
            vOut[ds + k] = vH;
        }
    }
}

kernel void steel_rod_aba_chunks_fwd(constant Params& P [[buffer(0)]],
                                     const device int* topo [[buffer(1)]],
                                     const device float* qdWork [[buffer(2)]],
                                     device float* vHat [[buffer(3)]],
                                     device float* vOut [[buffer(4)]],
                                     device float* rodRecords [[buffer(5)]],
                                     const device float* abaAccum [[buffer(6)]],
                                     device float* bodyTwists [[buffer(7)]],
                                     const device float* jointTauScratch [[buffer(8)]],
                                     device uint4* artDynState [[buffer(9)]],
                                     const device uint* artAsleep [[buffer(10)]],
                                     const device int* artWorldStart [[buffer(11)]],
                                     const device int* chunkMeta [[buffer(12)]],
                                     constant uint& mode [[buffer(13)]],
                                     threadgroup float* tgScratch [[threadgroup(0)]],
                                     uint tgPos [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint tgSize [[threads_per_threadgroup]]) {
    if (!FC_ROD_USE_CHUNKS) return;
    const uint w = tgPos;
    if (w >= P.worldCount) return;

    const device int* worldChunkStart = chunkMeta + chunkMeta[0];
    const device int* artChunkRange = chunkMeta + chunkMeta[1];
    const device int* chunkDescs = chunkMeta + chunkMeta[2];
    const device int* dfsOrder = FC_ROD_HAS_DFS_ORDER ? (chunkMeta + chunkMeta[4]) : nullptr;
    const int wC0 = worldChunkStart[w], wC1 = worldChunkStart[w + 1];
    const int wChunkCount = wC1 - wC0;
    if (wChunkCount <= 0) return;

    device float* chunkB = rodRecords + uint(P.jointCount) * ROD_CHAIN_REC_FLOATS;
    threadgroup float* tgA = tgScratch;
    threadgroup float* tgB = tgScratch + uint(wChunkCount) * 6u;
    const float dt = P.dt;

    // Phase 1: Parallel per-chunk B product + local forward sweep.
    for (int lc = int(tid); lc < wChunkCount; lc += int(tgSize)) {
        const int c = wC0 + lc;
        const int a = chunkDescs[c * 4 + 0];
        if ((T_ARF(a) & 16) != 0) continue;
        const uint4 dynSt = artDynState[a];
        if (mode == 0u ? (dynSt.x != 0u) : (dynSt.x != 1u || artAsleep[a] != 0u)) continue;

        const int jLo = chunkDescs[c * 4 + 1];
        const int jHi = chunkDescs[c * 4 + 2];
        const int pf = chunkDescs[c * 4 + 3];
        const int parentLocal = (pf << 16) >> 16;

        if (parentLocal >= 0) {
            const int j0 = FC_ROD_HAS_DFS_ORDER ? dfsOrder[jLo] : jLo;
            RodM6 Pmat = rm6_load(rodRecords + uint(j0) * ROD_CHAIN_REC_FLOATS);
            for (int idx = jLo + 1; idx <= jHi; ++idx) {
                const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
                Pmat = rm6_mul(Pmat, rm6_load(rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS));
            }
            rm6_store(chunkB + uint(c) * 36u, Pmat);
        }

        RodV6 aLoc = rv6_zero();
        for (int idx = jLo; idx <= jHi; ++idx) {
            const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
            const int parent = T_JP(j);
            const int child = T_JC(j);
            const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
            const RodV6 s_dInvU = rv6_load(abaAccum + uint(child) * ROD_ABA_ACCUM_FLOATS + 42u);
            const RodV6 aPar = (idx > jLo) ? aLoc : rv6_zero();
            aLoc = (idx > jLo) ? rv6_add(s_dInvU, rm6_load_mulT_v6(rec + 0u, aPar)) : s_dInvU;
            if (parentLocal < 0) {
                rod_chunks_fwd_write_vhat(j, parent, dt, aPar, P, topo, rec, qdWork, jointTauScratch, vHat, vOut);
                device float* cTw = bodyTwists + uint(child) * 6u;
                RodV6 vPre = rv6_load(cTw);
                rv6_store(cTw, RodV6{fma(dt, aLoc.l, vPre.l), fma(dt, aLoc.a, vPre.a)});
            }
        }
        rv6_store(tgA + uint(lc) * 6u, aLoc);
    }
    rod_chunks_fwd_barrier();

    // Phase 2: 1 lane per active chunked articulation scans chunk boundary accelerations.
    const int a0 = artWorldStart[w], a1 = artWorldStart[w + 1];
    for (int a = a0 + int(tid); a < a1; a += int(tgSize)) {
        const int cm = artChunkRange[a * 2 + 1];
        if (cm < 2 || (T_ARF(a) & 16) != 0) continue;
        const uint4 dynSt = artDynState[a];
        if (mode == 0u ? (dynSt.x != 0u) : (dynSt.x != 1u || artAsleep[a] != 0u)) continue;

        const int c0 = artChunkRange[a * 2 + 0];
        for (int k = 0; k < cm; ++k) {
            const int c = c0 + k;
            const int lc = c - wC0;
            const int pf = chunkDescs[c * 4 + 3];
            const int parentLocal = (pf << 16) >> 16;
            const bool hasChild = ((pf >> 16) & 1) != 0;
            const RodV6 aIn = rv6_load(tgA + uint(lc) * 6u);
            if (parentLocal < 0) {
                rv6_store(tgB + uint(lc) * 6u, aIn);
            } else {
                const int plc = (c0 - wC0) + parentLocal;
                const RodV6 aPar = rv6_load(tgB + uint(plc) * 6u);
                rv6_store(tgA + uint(lc) * 6u, aPar);
                if (hasChild) {
                    const RodV6 aEnd = rv6_add(rm6_load_mulT_v6(chunkB + uint(c) * 36u, aPar), aIn);
                    rv6_store(tgB + uint(lc) * 6u, aEnd);
                }
            }
        }
    }
    rod_chunks_fwd_barrier();

    // Phase 3: Parallel per-chunk forward finish for non-root chunks.
    for (int lc = int(tid); lc < wChunkCount; lc += int(tgSize)) {
        const int c = wC0 + lc;
        const int a = chunkDescs[c * 4 + 0];
        if ((T_ARF(a) & 16) != 0) continue;
        const uint4 dynSt = artDynState[a];
        if (mode == 0u ? (dynSt.x != 0u) : (dynSt.x != 1u || artAsleep[a] != 0u)) continue;

        const int pf = chunkDescs[c * 4 + 3];
        const int parentLocal = (pf << 16) >> 16;
        if (parentLocal < 0) continue;

        const int jLo = chunkDescs[c * 4 + 1];
        const int jHi = chunkDescs[c * 4 + 2];
        RodV6 aCur = rv6_load(tgA + uint(lc) * 6u);
        for (int idx = jLo; idx <= jHi; ++idx) {
            const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
            const int parent = T_JP(j);
            const int child = T_JC(j);
            const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
            const RodV6 s_dInvU = rv6_load(abaAccum + uint(child) * ROD_ABA_ACCUM_FLOATS + 42u);
            const RodV6 aPar = aCur;
            aCur = rv6_add(s_dInvU, rm6_load_mulT_v6(rec + 0u, aPar));
            rod_chunks_fwd_write_vhat(j, parent, dt, aPar, P, topo, rec, qdWork, jointTauScratch, vHat, vOut);
            device float* cTw = bodyTwists + uint(child) * 6u;
            RodV6 vPre = rv6_load(cTw);
            rv6_store(cTw, RodV6{fma(dt, aCur.l, vPre.l), fma(dt, aCur.a, vPre.a)});
        }
    }

    if (mode != 0u) {
        rod_chunks_fwd_barrier();
        for (int a = a0 + int(tid); a < a1; a += int(tgSize)) {
            if (artChunkRange[a * 2 + 1] >= 2 && (T_ARF(a) & 16) == 0) {
                if (artDynState[a].x == 1u && artAsleep[a] == 0u) {
                    artDynState[a].x = 0u;
                }
            }
        }
    }
}

static inline float4 rod_claim_warm_seed(int headK, int localA, int localB, float3 worldPos,
                                         float3 t1, float3 t2, float mu, uint w,
                                         constant Params& P, device RodWarmEntry* warmEntries) {
    int best = -1;
    float bestD2 = 0.0004f;
    for (int k = headK; k >= 0; ) {
        uint wSlot = uint(k) * P.worldCount + w;
        int4 key = warmEntries[wSlot].key;
        int nextK = key.w;
        if (key.z == 1 && key.x == localA && key.y == localB) {
            float3 dp = worldPos - warmEntries[wSlot].posAndLamN.xyz;
            float d2 = dot(dp, dp);
            if (d2 < bestD2 || (d2 == bestD2 && k > best)) {
                bestD2 = d2;
                best = k;
            }
        }
        k = nextK;
    }
    if (best < 0) return float4(0.0f);
    uint bSlot = uint(best) * P.worldCount + w;
    warmEntries[bSlot].key.z = 0;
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
    return float4(0.0f, lamN0, lamT1_0, lamT2_0);
}

// ════════════════════════════════════════════════════════════════════════
// Kernel 2: Coalesced 128-pair-tiled parallel contact collection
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
                                           device float* jointShare [[buffer(12)]],
                                           device atomic_uint* bodyContactMark [[buffer(13)]],
                                           device int* artTouched [[buffer(14)]],
                                           const device int* artWorldStart [[buffer(15)]],
                                           const device uint* artAsleep [[buffer(16)]],
                                           const device int* jointArticulation [[buffer(17)]],
                                           constant uint4& collectConfig [[buffer(18)]], // x=maxUnits, y=maxClosRows, z=warmStep, w=hasClosures
                                           device int* bodyUnitHead [[buffer(19)]],
                                           device int* unitNext [[buffer(20)]],
                                           device int* twoBodyUnits [[buffer(21)]],
                                           device int4* worldCounts [[buffer(22)]],
                                           device ClosureGPU* closures [[buffer(23)]],
                                           const device int* closureWorldStart [[buffer(24)]],
                                           const device XForm* bodyQ [[buffer(25)]],
                                           device RodClosureRow* closureRows [[buffer(26)]],
                                           device RodWarmEntry* warmEntries [[buffer(27)]],
                                           device int* artMaxActiveJ [[buffer(28)]],
                                           device float2* bodySplit [[buffer(29)]],
                                           const device int* chunkMeta [[buffer(30)]],
                                           uint tgPos [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint simdLane [[thread_index_in_simdgroup]],
                                           uint simdGroup [[simdgroup_index_in_threadgroup]]) {
    const uint w = tgPos;
    if (w >= P.worldCount)
        return;

    threadgroup atomic_int tgWarmHead[ROD_WARM_HASH_BUCKETS]; // 8 KB
    threadgroup atomic_uint tgWarmBucketCount[ROD_WARM_HASH_BUCKETS]; // 8 KB
    threadgroup atomic_uint tgAnyContended;
    threadgroup uint tgSimdCounts[4];

    const uint maxUnitsPerWorld = collectConfig.x;
    const uint activeUnitsCap = min(maxUnitsPerWorld, max(P.mappedMaxRows, 1u));
    const uint maxClosRowsPerWorld = collectConfig.y;
    const uint warmEnabled = collectConfig.z;
    const bool hasClosures = (collectConfig.w != 0u);
    const bool useWarm = (warmEnabled != 0u && P.warmDecay > 0.0f);
    const int prevWarmCount = useWarm ? min(max(worldCounts[w].z, 0), int(activeUnitsCap)) : 0;

    // 1. Parallel clear of per-world marks and TG warm-start hash table.
    const int a0 = artWorldStart[w], a1 = artWorldStart[w + 1];
    const int b0 = worldBodyStart[w];
    for (int a = a0 + int(tid); a < a1; a += int(ROD_COLLECT_TG_SIZE)) {
        artTouched[a] = 0;
        artMaxActiveJ[a] = T_AJS(a) - 1;
    }
    if (a0 < a1) {
        const int j0 = T_AJS(a0), j1 = T_AJS(a1);
        for (int j = j0 + int(tid); j < j1; j += int(ROD_COLLECT_TG_SIZE)) {
            jointShare[j] = 0.0f;
            int child = T_JC(j);
            atomic_store_explicit(bodyContactMark + child, 0u, memory_order_relaxed);
            bodyUnitHead[child] = -1;
        }
    }
    if (useWarm && prevWarmCount > 0) {
        if (tid == 0u) {
            atomic_store_explicit(&tgAnyContended, 0u, memory_order_relaxed);
        }
        for (uint h = tid; h < ROD_WARM_HASH_BUCKETS; h += ROD_COLLECT_TG_SIZE) {
            atomic_store_explicit(&tgWarmHead[h], -1, memory_order_relaxed);
            atomic_store_explicit(&tgWarmBucketCount[h], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = int(tid); k < prevWarmCount; k += int(ROD_COLLECT_TG_SIZE)) {
            uint wSlot = uint(k) * P.worldCount + w;
            int4 key = warmEntries[wSlot].key;
            if (key.z != 1) continue;
            uint h = rod_warm_hash(key.x, key.y);
            int prevHead = atomic_exchange_explicit(&tgWarmHead[h], k, memory_order_relaxed);
            warmEntries[wSlot].key.w = prevHead;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    // 2. Coalesced 128-pair tiled scan: 100% coalesced pairBodyA/B + 4-byte normal.w early reject,
    //    100% load-balanced across compacted front pairs, zero spill arrays, exact ascending (pair, s) order!
    const int p0 = worldPairStart[w], p1 = worldPairStart[w + 1];
    uint totalDemanded = 0u;

    for (int pBase = p0; pBase < p1; pBase += int(ROD_COLLECT_TG_SIZE)) {
        const int pair = pBase + int(tid);
        uint slotMask = 0u;
        int bA = -1, bB = -1;
        if (pair < p1) {
            bA = pairBodyA[pair];
            bB = pairBodyB[pair];
            bool skipSleep = false;
            if (P.sleepSkipConstraints != 0u) {
                int artA = (bA >= 0) ? jointArticulation[bodyJoint[bA]] : -1;
                int artB = (bB >= 0) ? jointArticulation[bodyJoint[bB]] : -1;
                skipSleep = (artA < 0 || artAsleep[artA] != 0u) && (artB < 0 || artAsleep[artB] != 0u);
            }
            if (!skipSleep) {
                for (int s = 0; s < SLOTS_PER_PAIR; ++s) {
                    // 4-byte early check BEFORE touching the rest of the 64-byte StagedContact!
                    if (staged[pair].contacts[s].normal.w != 0.0f) {
                        slotMask |= (1u << uint(s));
                    }
                }
            }
        }

        const uint myTileCount = popcount(slotMask);
        const uint lanePrefix = simd_prefix_exclusive_sum(myTileCount);
        const uint simdTotal = simd_sum(myTileCount);
        if (simdLane == 0u) tgSimdCounts[simdGroup] = simdTotal;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tileTotal = tgSimdCounts[0] + tgSimdCounts[1] + tgSimdCounts[2] + tgSimdCounts[3];
        uint simdBase = 0u;
        for (uint g = 0u; g < simdGroup; ++g) simdBase += tgSimdCounts[g];
        // Synchronize all SIMD groups before any group continues or advances to the next tile
        // and overwrites tgSimdCounts[simdGroup].
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tileTotal == 0u) {
            continue;
        }

        const uint myOutBase = totalDemanded + simdBase + lanePrefix;
        totalDemanded += tileTotal;

        if (slotMask != 0u && myOutBase < activeUnitsCap) {
            const int localA = (bA >= 0) ? (bA - b0) : -1;
            const int localB = (bB >= 0) ? (bB - b0) : -1;
            const float3 comA = (bA >= 0) ? bodyComWorld[bA].xyz : float3(0.0f);
            const float3 comB = (bB >= 0) ? bodyComWorld[bB].xyz : float3(0.0f);
            const uint warmBucket = rod_warm_hash(localA, localB);
            const int warmHeadBucket = (useWarm && prevWarmCount > 0)
                ? atomic_load_explicit(&tgWarmHead[warmBucket], memory_order_relaxed) : -1;
            // Count claiming pairs, not contacts: one thread claims all of a pair's slots in order, so
            // only distinct pairs sharing a bucket contend.
            if (warmHeadBucket >= 0) {
                atomic_fetch_add_explicit(&tgWarmBucketCount[warmBucket], 1u, memory_order_relaxed);
            }

            uint outIdx = myOutBase;
            while (slotMask != 0u && outIdx < activeUnitsCap) {
                const uint s = ctz(slotMask);
                slotMask &= (slotMask - 1u);

                const StagedContact c = staged[pair].contacts[s];
                const float3 n = c.normal.xyz;
                const float phi = dot(c.pointB.xyz - c.pointA.xyz, n);
                const float3 rA = (bA >= 0) ? (c.pointA.xyz - comA) : float3(0.0f);
                const float3 rB = (bB >= 0) ? (c.pointB.xyz - comB) : float3(0.0f);
                const float3 pA_w = (bA >= 0) ? c.pointA.xyz : c.pointB.xyz;
                const float3 pB_w = (bB >= 0) ? c.pointB.xyz : pA_w;
                const float3 worldPos = 0.5f * (pA_w + pB_w);

                const float3 ref = (fabs(n.x) < 0.9f) ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
                const float3 t1 = normalize(cross(ref, n));
                const float3 t2 = cross(n, t1);

                float rhsN = 0.0f;
                if (phi < 0.0f) {
                    float recovery = (-P.contactBeta * phi) / P.dt;
                    rhsN = min(recovery, P.maxDepenetrationVelocity);
                } else if (phi > 0.0f) {
                    float scale = (P.impactTargets == 0) ? P.contactSpecScale : 1.0f;
                    rhsN = -scale * phi / P.dt;
                }

                const float mu = c.material.x;
                float4 seed = float4(0.0f);
                if (warmHeadBucket >= 0) {
                    // Defer warm-start claim to the deterministic post-scan phase; stash worldPos
                    // in u.solve.xyz and mark u.solve.w = 1.0f so bucket-contended pairs claim in
                    // exact ascending (pair, slot) order.
                    seed = float4(worldPos, 1.0f);
                }

                RodContactUnit u;
                u.bodies = int4(bA, bB, pair * SLOTS_PER_PAIR + int(s), 0);
                u.rA = float4(rA, phi);
                u.rB = float4(rB, mu);
                u.normal = float4(n, rhsN);
                u.tangent1 = float4(t1, 0.0f);
                u.tangent2 = float4(t2, 0.0f);
                u.solve = seed;
                units[outIdx * P.worldCount + w] = u;
                outIdx += 1u;
                const uint penQ = (phi < 0.0f) ? uint(min(-phi, 10.0f) * 1.0e6f) : 0u;
                const uint hitBits = 1u | (penQ << 2u);
                if (bA >= 0) {
                    atomic_fetch_max_explicit(bodyContactMark + bA, hitBits, memory_order_relaxed);
                }
                if (bB >= 0) {
                    atomic_fetch_max_explicit(bodyContactMark + bB, hitBits, memory_order_relaxed);
                }
            }

            if (bA >= 0) {
                artTouched[jointArticulation[bodyJoint[bA]]] = 1;
            }
            if (bB >= 0) {
                artTouched[jointArticulation[bodyJoint[bB]]] = 1;
            }
        }
    }

    // Zero-contact fast exit when no closures exist!
    if (totalDemanded == 0u && !hasClosures) {
        if (tid == 0u) {
            rowCount[w] = 0;
            rowCount[P.worldCount + w] = 0;
            worldCounts[w] = int4(0);
        }
        return;
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    const uint count = min(totalDemanded, activeUnitsCap);

    // 2b. Deterministic warm-start seed assignment:
    //     - Hash buckets with one claiming pair (tgWarmBucketCount[h] == 1) claim in parallel with zero
    //       races: the thread holding the pair's first unit claims for every slot of the pair in order.
    //     - Contended hash buckets (tgWarmBucketCount[h] > 1, e.g. shared (-1, b) static pairs or
    //       multi-shape bodies) claim in exact ascending unit order (pair, slot), matching serial scan.
    if (useWarm && prevWarmCount > 0 && count > 0u) {
        for (uint ui = tid; ui < count; ui += ROD_COLLECT_TG_SIZE) {
            // Only a pair's first unit goes on. The others read `bodies` alone: the pair's thread writes
            // their `solve`.
            const int4 bodies = units[ui * P.worldCount + w].bodies;
            const int pair = bodies.z / SLOTS_PER_PAIR;
            if (ui > 0u && units[(ui - 1u) * P.worldCount + w].bodies.z / SLOTS_PER_PAIR == pair) continue;
            if (units[ui * P.worldCount + w].solve.w == 0.0f) continue;
            const int localA = (bodies.x >= 0) ? (bodies.x - b0) : -1;
            const int localB = (bodies.y >= 0) ? (bodies.y - b0) : -1;
            const uint h = rod_warm_hash(localA, localB);
            if (atomic_load_explicit(&tgWarmBucketCount[h], memory_order_relaxed) == 1u) {
                const int headK = atomic_load_explicit(&tgWarmHead[h], memory_order_relaxed);
                for (uint k = ui; k < count; ++k) {
                    if (units[k * P.worldCount + w].bodies.z / SLOTS_PER_PAIR != pair) break;
                    const RodContactUnit u = units[k * P.worldCount + w];
                    units[k * P.worldCount + w].solve = rod_claim_warm_seed(
                        headK, localA, localB, u.solve.xyz, u.tangent1.xyz, u.tangent2.xyz, u.rB.w, w, P, warmEntries);
                }
            } else {
                atomic_store_explicit(&tgAnyContended, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (tid == 0u && atomic_load_explicit(&tgAnyContended, memory_order_relaxed) != 0u) {
            for (uint ui = 0u; ui < count; ++ui) {
                RodContactUnit u = units[ui * P.worldCount + w];
                const int localA = (u.bodies.x >= 0) ? (u.bodies.x - b0) : -1;
                const int localB = (u.bodies.y >= 0) ? (u.bodies.y - b0) : -1;
                const uint h = rod_warm_hash(localA, localB);
                if (atomic_load_explicit(&tgWarmBucketCount[h], memory_order_relaxed) <= 1u) continue;
                if (u.solve.w == 0.0f) continue;
                const int headK = atomic_load_explicit(&tgWarmHead[h], memory_order_relaxed);
                units[ui * P.worldCount + w].solve = rod_claim_warm_seed(
                    headK, localA, localB, u.solve.xyz, u.tangent1.xyz, u.tangent2.xyz, u.rB.w, w, P, warmEntries);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    // 3. Deterministic ascending-idx linking of bodyUnitHead / unitNext / twoBodyUnits + closures on tid 0.
    if (tid == 0u) {
        rowCount[w] = int(count);
        rowCount[P.worldCount + w] = int(totalDemanded);
        if (totalDemanded > activeUnitsCap) {
            if (activeUnitsCap < maxUnitsPerWorld) {
                device atomic_uint* growDemand = (device atomic_uint*)(rowCount + P.worldCount * 4u);
                atomic_fetch_max_explicit(growDemand, totalDemanded, memory_order_relaxed);
            }
            device atomic_uint* overStep = (device atomic_uint*)(rowCount + P.worldCount * 4u + 1u);
            uint expected = 0u;
            atomic_compare_exchange_weak_explicit(overStep, &expected, P.stepIndex + 1u, memory_order_relaxed, memory_order_relaxed);
        }
        if (warmEnabled == 0u || count == 0u) {
            worldCounts[w].z = 0;
        }

        int twoCount = 0;
        for (int idx = 0; idx < int(count); ++idx) {
            uint uSlot = uint(idx) * P.worldCount + w;
            int4 bd = units[uSlot].bodies;
            int bA = bd.x, bB = bd.y;
            if (bA >= 0 && bB < 0) {
                unitNext[uSlot] = bodyUnitHead[bA];
                bodyUnitHead[bA] = idx;
            } else if (bB >= 0 && bA < 0) {
                unitNext[uSlot] = bodyUnitHead[bB];
                bodyUnitHead[bB] = idx;
            } else if (bA >= 0 && bB >= 0) {
                twoBodyUnits[uint(twoCount++) * P.worldCount + w] = idx;
            }
        }
        worldCounts[w].x = twoCount;
        worldCounts[w].w = 0;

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
                int artA = (bA >= 0) ? jointArticulation[bodyJoint[bA]] : -1;
                int artB = (bB >= 0) ? jointArticulation[bodyJoint[bB]] : -1;
                if (P.sleepSkipConstraints != 0u &&
                    (artA < 0 || artAsleep[artA] != 0u) &&
                    (artB < 0 || artAsleep[artB] != 0u)) {
                    continue;
                }
                if (bA >= 0) { atomic_fetch_or_explicit(bodyContactMark + bA, 2u, memory_order_relaxed); artTouched[artA] = 1; }
                if (bB >= 0) { atomic_fetch_or_explicit(bodyContactMark + bB, 2u, memory_order_relaxed); artTouched[artB] = 1; }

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
                            cr.yALin = float4(0.0f); cr.yBAng = float4(0.0f); cr.yBRest = float4(0.0f);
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
                            cr.yALin = float4(0.0f); cr.yBAng = float4(0.0f); cr.yBRest = float4(0.0f);
                            cOut[closCount++] = cr;
                        }
                    }
                    continue;
                }
#endif
                float3 gapv = pA - pB;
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
                    cr.yALin = float4(0.0f); cr.yBAng = float4(0.0f); cr.yBRest = float4(0.0f);
                    cOut[closCount++] = cr;
                }
                if (rotKind == 1) {
                    float4 qA = (bA >= 0) ? bodyQ[bA].q : float4(0, 0, 0, 1);
                    float4 qTarget = normalize(qmul(qA, closures[c].restRotation));
                    float4 qErr = qmul(qTarget, qconj(bodyQ[bB].q));
                    if (qErr.w < 0.0f) qErr = -qErr;
                    float3 rotErr = 2.0f * qErr.xyz;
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
                        cr.yALin = float4(0.0f); cr.yBAng = float4(0.0f); cr.yBRest = float4(0.0f);
                        cOut[closCount++] = cr;
                    }
                }
            }
        }
        worldCounts[w].y = closCount;
    }
    threadgroup_barrier(mem_flags::mem_device);

    // 4. Parallel O(N) leaf-to-root activity/penetration-weighted subtree sum for jointShare & bodyWeight!
    const device int* dfsOrder = FC_ROD_HAS_DFS_ORDER ? (chunkMeta + chunkMeta[4]) : nullptr;
    for (int a = a0 + int(tid); a < a1; a += int(ROD_COLLECT_TG_SIZE)) {
        if (artTouched[a] == 0) continue;
        int js = T_AJS(a), je = T_AJS(a + 1);
        float topAct = 0.0f, topPen = 0.0f;
        for (int j = js; j < je; ++j) {
            int child = T_JC(j);
            uint hit = atomic_load_explicit(bodyContactMark + child, memory_order_relaxed);
            if (hit != 0u) {
                topAct = max(topAct, bodySplit[child].x);
                topPen = max(topPen, float(hit >> 2u) * 1.0e-6f);
            }
        }
        int maxJ = js - 1;
        for (int idx = je - 1; idx >= js; --idx) {
            int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
            int child = T_JC(j);
            uint hit = atomic_load_explicit(bodyContactMark + child, memory_order_relaxed);
            float wB = 1.0f;
            if (hit != 0u) {
                if (maxJ < idx) maxJ = idx;
                float actF = (topAct > 0.0f)
                    ? (((hit & 2u) != 0u ? topAct : bodySplit[child].x) / topAct) : 0.0f;
                float penM = float(hit >> 2u) * 1.0e-6f;
                float penF = (penM > 0.0f) ? (penM / max(topPen, 0.002f)) : 0.0f;
                float urgency = ((hit & 2u) != 0u) ? 1.0f : max(actF, penF);
                wB = 1.0f + round(15.0f * clamp(urgency, 0.0f, 1.0f));
            }
            bodySplit[child].y = wB;
            float s = jointShare[j] + ((hit != 0u) ? wB : 0.0f);
            jointShare[j] = s;
            int pj = T_JA(j);
            if (pj >= 0 && s > 0.0f) jointShare[pj] += s;
        }
        artMaxActiveJ[a] = maxJ;
    }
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
                                  device atomic_uint* bodyContactMark, device int* artTouched,
                                  device int* artMaxActiveJ, device float* jointShare,
                                  device float2* bodySplit, const device int* dfsPos) {
    if (b < 0) return;
    int j = bodyJoint[b];
    int art = jointArticulation[j];
    int jPos = FC_ROD_HAS_DFS_ORDER ? dfsPos[j] : j;
    artMaxActiveJ[art] = max(artMaxActiveJ[art], jPos);
    uint prev = atomic_fetch_or_explicit(bodyContactMark + b, 2u, memory_order_relaxed);
    if (prev == 0u) {
        artTouched[art] = 1;
        bodySplit[b].y = 16.0f;
        for (int jj = j; jj >= 0; jj = T_JA(jj))
            jointShare[jj] += 16.0f;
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
                                         device int4* worldCounts [[buffer(12)]],
                                         device float* jointShare [[buffer(13)]],
                                         device atomic_uint* bodyContactMark [[buffer(14)]],
                                         device int* artTouched [[buffer(15)]],
                                         device int* artMaxActiveJ [[buffer(16)]],
                                         const device int* bodyJoint [[buffer(17)]],
                                         constant uint& maxMimicsPerWorld [[buffer(18)]],
                                         device float2* bodySplit [[buffer(19)]],
                                         const device int* chunkMeta [[buffer(20)]],
                                         uint w [[thread_position_in_grid]]) {
    if (w >= P.worldCount)
        return;
    const device int* dfsPos = FC_ROD_HAS_DFS_ORDER ? (chunkMeta + chunkMeta[5]) : nullptr;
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

        if (tF == JOINT_PRISMATIC) {
            rod_mimic_add_term(bodies, wLin, wAng, nTerms, cF, uF, float3(0.0f));
            rod_mimic_add_term(bodies, wLin, wAng, nTerms, pF, -uF, cross(eF, -uF));
        } else {
            rod_mimic_add_term(bodies, wLin, wAng, nTerms, cF, float3(0.0f), uF);
            rod_mimic_add_term(bodies, wLin, wAng, nTerms, pF, float3(0.0f), -uF);
        }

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
                                  bodyContactMark, artTouched, artMaxActiveJ, jointShare, bodySplit, dfsPos);
        }

        float phi = q[coordF] - offset - scale * q[coordL];
        float rhs = -P.beta * phi / P.dt;
        RodMimicRow mr;
        mr.bodies = bodies;
        for (int k = 0; k < 4; ++k) {
            mr.wLin[k] = float4(wLin[k], 0.0f);
            mr.wAng[k] = float4(wAng[k], 0.0f);
            mr.yLin[k] = float4(0.0f);
            mr.yAng[k] = float4(0.0f);
        }
        mr.wLin[0].w = rhs;
        mOut[count++] = mr;
    }
    worldCounts[w].w = count;
}

// ════════════════════════════════════════════════════════════════════════
// Kernel 3: Zero-shuffle RodM6 O(N) Body Response R_split (parallel tree chunk-scan)
// ════════════════════════════════════════════════════════════════════════
inline void rod_response_art_serial(int art, constant Params& P, const device int* topo,
                                    const device float* rodRecords, const device float* jointShare,
                                    const device int* artTouched, device float* bodyRespSplit,
                                    const device int* artMaxActiveJ, const device uint* artAsleep,
                                    const device float2* bodySplit, const device int* dfsOrder,
                                    bool divideByWeight) {
    if (artTouched[art] == 0) return;
    if (P.sleepSkipConstraints != 0u && artAsleep[art] != 0u) return;

    const int jStart = T_AJS(art);
    const int maxJ = min(artMaxActiveJ[art], T_AJS(art + 1) - 1);
    if (maxJ < jStart) return;

    if ((T_ARF(art) & 16) != 0) {
        RodM6 Z = rm6_zero();
        for (int idx = jStart; idx <= maxJ; ++idx) {
            const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
            rm6_store(bodyRespSplit + uint(T_JC(j)) * 36u, Z);
        }
        return;
    }

    int prevChild = -1;
    RodM6 prevR = rm6_zero();
    for (int idx = jStart; idx <= maxJ; ++idx) {
        const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
        const int parent = T_JP(j);
        const int child = T_JC(j);
        const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
        const float wgt = max(jointShare[j], 1.0f);
        const RodM6 Lscaled = rm6_scale(rm6_load(rec + 36u), wgt);
        RodM6 Rs;
        if (parent >= 0) {
            const RodM6 B = rm6_load(rec + 0u);
            const RodM6 Rp = (!FC_ROD_HAS_BRANCHES || parent == prevChild)
                ? prevR : rm6_load(bodyRespSplit + uint(parent) * 36u);
            Rs = rm6_add(rm6_mul(rm6_mul(rm6_transpose(B), Rp), B), Lscaled);
        } else {
            Rs = Lscaled;
        }
        prevChild = child;
        prevR = Rs;
        if (divideByWeight && !FC_ROD_HAS_BRANCHES) {
            const float wb = max(bodySplit[child].y, 1.0f);
            rm6_store(bodyRespSplit + uint(child) * 36u, (wb > 1.0f) ? rm6_scale(Rs, 1.0f / wb) : Rs);
        } else {
            rm6_store(bodyRespSplit + uint(child) * 36u, Rs);
        }
    }
    if (divideByWeight && FC_ROD_HAS_BRANCHES) {
        for (int idx = jStart; idx <= maxJ; ++idx) {
            const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
            const int child = T_JC(j);
            const float wb = max(bodySplit[child].y, 1.0f);
            if (wb > 1.0f) {
                device float* dst = bodyRespSplit + uint(child) * 36u;
                rm6_store(dst, rm6_scale(rm6_load(dst), 1.0f / wb));
            }
        }
    }
}

kernel void steel_rod_aba_response(constant Params& P [[buffer(0)]],
                                   const device int* topo [[buffer(1)]],
                                   const device float* rodRecords [[buffer(2)]],
                                   const device float* jointShare [[buffer(3)]],
                                   const device int* artTouched [[buffer(4)]],
                                   device float* bodyRespSplit [[buffer(5)]], // bodyCount * 36
                                   const device int* artMaxActiveJ [[buffer(6)]],
                                   const device uint* artAsleep [[buffer(7)]],
                                   const device float2* bodySplit [[buffer(8)]],
                                   const device int* artWorldStart [[buffer(9)]],
                                   const device int* worldBodyStart [[buffer(10)]],
                                   const device int* chunkMeta [[buffer(11)]],
                                   uint gid [[thread_position_in_grid]],
                                   uint tgPos [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint tgSize [[threads_per_threadgroup]]) {
    const device int* dfsOrder = FC_ROD_HAS_DFS_ORDER ? (chunkMeta + chunkMeta[4]) : nullptr;
    if (!FC_ROD_USE_CHUNKS) {
        if (gid >= P.articulationCount) return;
        rod_response_art_serial(int(gid), P, topo, rodRecords, jointShare, artTouched,
                                bodyRespSplit, artMaxActiveJ, artAsleep, bodySplit, dfsOrder, true);
        return;
    }

    const uint w = tgPos;
    if (w >= P.worldCount) return;

    const device int* worldChunkStart = chunkMeta + chunkMeta[0];
    const device int* artChunkRange = chunkMeta + chunkMeta[1];
    const device int* chunkDescs = chunkMeta + chunkMeta[2];
    const device float* chunkB = rodRecords + uint(P.jointCount) * ROD_CHAIN_REC_FLOATS;
    const int wC0 = worldChunkStart[w], wC1 = worldChunkStart[w + 1];
    const int wChunkCount = wC1 - wC0;

    // Phase 1: Parallel per-chunk local R_split (root chunks finalize all joints; interior chunks store tail).
    for (int lc = int(tid); lc < wChunkCount; lc += int(tgSize)) {
        const int c = wC0 + lc;
        const int a = chunkDescs[c * 4 + 0];
        if (artTouched[a] == 0) continue;
        if (P.sleepSkipConstraints != 0u && artAsleep[a] != 0u) continue;
        const int jLo = chunkDescs[c * 4 + 1];
        const int jHi = chunkDescs[c * 4 + 2];
        const int maxJ = min(artMaxActiveJ[a], T_AJS(a + 1) - 1);
        if (jLo > maxJ) continue;
        const int jStop = min(jHi, maxJ);

        if ((T_ARF(a) & 16) != 0) {
            RodM6 Z = rm6_zero();
            for (int idx = jLo; idx <= jStop; ++idx) {
                const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
                rm6_store(bodyRespSplit + uint(T_JC(j)) * 36u, Z);
            }
            continue;
        }

        const int pf = chunkDescs[c * 4 + 3];
        const int parentLocal = (pf << 16) >> 16;
        const bool hasChild = ((pf >> 16) & 1) != 0;
        const bool isRoot = (parentLocal < 0);
        if (!isRoot && !(hasChild && jHi <= maxJ)) continue;

        RodM6 Rs = rm6_zero();
        for (int idx = jLo; idx <= jStop; ++idx) {
            const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
            const int child = T_JC(j);
            const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
            const float wgt = max(jointShare[j], 1.0f);
            const RodM6 Lscaled = rm6_scale(rm6_load(rec + 36u), wgt);
            if (idx > jLo) {
                const RodM6 B = rm6_load(rec + 0u);
                Rs = rm6_add(rm6_mul(rm6_mul(rm6_transpose(B), Rs), B), Lscaled);
            } else {
                Rs = Lscaled;
            }
            if (isRoot || idx == jHi) {
                rm6_store(bodyRespSplit + uint(child) * 36u, Rs);
            }
        }
    }
    rod_chunks_fwd_barrier();

    // Phase 2: 1 lane per touched chunked articulation scans boundary R_split across chunks.
    const int a0 = artWorldStart[w], a1 = artWorldStart[w + 1];
    for (int a = a0 + int(tid); a < a1; a += int(tgSize)) {
        const int cm = artChunkRange[a * 2 + 1];
        if (cm < 2 || artTouched[a] == 0 || (T_ARF(a) & 16) != 0) continue;
        if (P.sleepSkipConstraints != 0u && artAsleep[a] != 0u) continue;
        const int maxJ = min(artMaxActiveJ[a], T_AJS(a + 1) - 1);
        const int c0 = artChunkRange[a * 2 + 0];
        for (int k = 0; k < cm; ++k) {
            const int c = c0 + k;
            const int jHi = chunkDescs[c * 4 + 2];
            const int pf = chunkDescs[c * 4 + 3];
            const int parentLocal = (pf << 16) >> 16;
            const bool hasChild = ((pf >> 16) & 1) != 0;
            if (parentLocal < 0 || !hasChild || jHi > maxJ) continue;
            const int pChunk = c0 + parentLocal;
            const int pHi = chunkDescs[pChunk * 4 + 2];
            const int pBody = T_JC(FC_ROD_HAS_DFS_ORDER ? dfsOrder[pHi] : pHi);
            const int cBody = T_JC(FC_ROD_HAS_DFS_ORDER ? dfsOrder[jHi] : jHi);
            const RodM6 Rp = rm6_load(bodyRespSplit + uint(pBody) * 36u);
            const RodM6 P0 = rm6_load(chunkB + uint(c) * 36u);
            const RodM6 Rloc = rm6_load(bodyRespSplit + uint(cBody) * 36u);
            rm6_store(bodyRespSplit + uint(cBody) * 36u,
                      rm6_add(rm6_mul(rm6_mul(rm6_transpose(P0), Rp), P0), Rloc));
        }
    }
    rod_chunks_fwd_barrier();

    // Phase 3: Parallel per-chunk finish for non-root chunks + unchunked articulations.
    for (int lc = int(tid); lc < wChunkCount; lc += int(tgSize)) {
        const int c = wC0 + lc;
        const int a = chunkDescs[c * 4 + 0];
        if (artTouched[a] == 0 || (T_ARF(a) & 16) != 0) continue;
        if (P.sleepSkipConstraints != 0u && artAsleep[a] != 0u) continue;
        const int pf = chunkDescs[c * 4 + 3];
        const int parentLocal = (pf << 16) >> 16;
        if (parentLocal < 0) continue;
        const int jLo = chunkDescs[c * 4 + 1];
        const int jHi = chunkDescs[c * 4 + 2];
        const int maxJ = min(artMaxActiveJ[a], T_AJS(a + 1) - 1);
        if (jLo > maxJ) continue;
        const bool hasChild = ((pf >> 16) & 1) != 0;
        const int jEndP3 = (hasChild && jHi <= maxJ) ? jHi : (min(jHi, maxJ) + 1);
        if (jLo >= jEndP3) continue;

        const int jLoJ = FC_ROD_HAS_DFS_ORDER ? dfsOrder[jLo] : jLo;
        RodM6 prevR = rm6_load(bodyRespSplit + uint(T_JP(jLoJ)) * 36u);
        for (int idx = jLo; idx < jEndP3; ++idx) {
            const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
            const int child = T_JC(j);
            const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
            const RodM6 B = rm6_load(rec + 0u);
            const float wgt = max(jointShare[j], 1.0f);
            const RodM6 Lscaled = rm6_scale(rm6_load(rec + 36u), wgt);
            prevR = rm6_add(rm6_mul(rm6_mul(rm6_transpose(B), prevR), B), Lscaled);
            rm6_store(bodyRespSplit + uint(child) * 36u, prevR);
        }
    }
    for (int a = a0 + int(tid); a < a1; a += int(tgSize)) {
        if (artChunkRange[a * 2 + 1] >= 2) continue;
        rod_response_art_serial(a, P, topo, rodRecords, jointShare, artTouched,
                                bodyRespSplit, artMaxActiveJ, artAsleep, bodySplit, dfsOrder, false);
    }
    rod_chunks_fwd_barrier();

    // Phase 4: Parallel per-body urgency weight division R_split[b] /= w_b.
    const int b0 = worldBodyStart[w], b1 = worldBodyStart[w + 1];
    for (int b = b0 + int(tid); b < b1; b += int(tgSize)) {
        const float wb = bodySplit[b].y;
        if (wb > 1.0f) {
            device float* dst = bodyRespSplit + uint(b) * 36u;
            rm6_store(dst, rm6_scale(rm6_load(dst), 1.0f / wb));
        }
    }
}

// Fused 3-direction coupled two-body same-chain response with O(N/chunk) chunk skipping!
inline float3 rod_refine_chain_pair_3dir(
    int bA, int bB, int jA, int jB,
    float3 dir0, float3 dir1, float3 dir2, float3 rA, float3 rB,
    const device float* rodRecords, const device float* chunkB,
    const device int* chunkDescs, const device int* jointChunk,
    const device float* bodyRespSplit, const device float2* bodySplit,
    device float* outYA, device float* outYB
) {
    const bool swapped = (jA > jB);
    const int sBody = swapped ? bB : bA;
    const int dBody = swapped ? bA : bB;
    const int sJ = swapped ? jB : jA;
    const int dJ = swapped ? jA : jB;

    const RodV6 fA0 = RodV6{-dir0, -cross(rA, dir0)}, fB0 = RodV6{dir0, cross(rB, dir0)};
    const RodV6 fA1 = RodV6{-dir1, -cross(rA, dir1)}, fB1 = RodV6{dir1, cross(rB, dir1)};
    const RodV6 fA2 = RodV6{-dir2, -cross(rA, dir2)}, fB2 = RodV6{dir2, cross(rB, dir2)};

    const RodV6 fs0 = swapped ? fB0 : fA0, fd0 = swapped ? fA0 : fB0;
    const RodV6 fs1 = swapped ? fB1 : fA1, fd1 = swapped ? fA1 : fB1;
    const RodV6 fs2 = swapped ? fB2 : fA2, fd2 = swapped ? fA2 : fB2;

    RodV6 g0 = fd0, g1 = fd1, g2 = fd2;
    for (int k = dJ; k > sJ; --k) {
        if (FC_ROD_USE_CHUNKS) {
            int c = jointChunk[k];
            if (c >= 0) {
                int cLo = chunkDescs[c * 4 + 1];
                int cHi = chunkDescs[c * 4 + 2];
                if (k == cHi && cLo > sJ) {
                    const device float* cb = chunkB + uint(c) * 36u;
                    g0 = rm6_load_mul_v6(cb, g0);
                    g1 = rm6_load_mul_v6(cb, g1);
                    g2 = rm6_load_mul_v6(cb, g2);
                    k = cLo;
                    continue;
                }
            }
        }
        const device float* recB = rodRecords + uint(k) * ROD_CHAIN_REC_FLOATS;
        g0 = rm6_load_mul_v6(recB, g0);
        g1 = rm6_load_mul_v6(recB, g1);
        g2 = rm6_load_mul_v6(recB, g2);
    }

    const float wS = max(bodySplit[sBody].y, 1.0f);
    const float wD = max(bodySplit[dBody].y, 1.0f);
    const float wRow = min(wS, wD);
    const float scaleS = wS / wRow;
    const float scaleD = wD / wRow;

    const RodM6 Rs = rm6_load(bodyRespSplit + uint(sBody) * 36u);
    const RodV6 rSum0 = rm6_mul_v6(Rs, rv6_add(fs0, g0));
    const RodV6 rSum1 = rm6_mul_v6(Rs, rv6_add(fs1, g1));
    const RodV6 rSum2 = rm6_mul_v6(Rs, rv6_add(fs2, g2));
    const RodV6 ds0 = RodV6{rSum0.l * scaleS, rSum0.a * scaleS};
    const RodV6 ds1 = RodV6{rSum1.l * scaleS, rSum1.a * scaleS};
    const RodV6 ds2 = RodV6{rSum2.l * scaleS, rSum2.a * scaleS};

    const RodV6 rFs0 = rm6_mul_v6(Rs, fs0);
    const RodV6 rFs1 = rm6_mul_v6(Rs, fs1);
    const RodV6 rFs2 = rm6_mul_v6(Rs, fs2);
    RodV6 h0 = RodV6{rFs0.l * scaleS, rFs0.a * scaleS};
    RodV6 h1 = RodV6{rFs1.l * scaleS, rFs1.a * scaleS};
    RodV6 h2 = RodV6{rFs2.l * scaleS, rFs2.a * scaleS};

    for (int k = sJ + 1; k <= dJ; ++k) {
        if (FC_ROD_USE_CHUNKS) {
            int c = jointChunk[k];
            if (c >= 0) {
                int cLo = chunkDescs[c * 4 + 1];
                int cHi = chunkDescs[c * 4 + 2];
                if (k == cLo && cHi <= dJ) {
                    const device float* cb = chunkB + uint(c) * 36u;
                    h0 = rm6_load_mulT_v6(cb, h0);
                    h1 = rm6_load_mulT_v6(cb, h1);
                    h2 = rm6_load_mulT_v6(cb, h2);
                    k = cHi;
                    continue;
                }
            }
        }
        const device float* recB = rodRecords + uint(k) * ROD_CHAIN_REC_FLOATS;
        h0 = rm6_load_mulT_v6(recB, h0);
        h1 = rm6_load_mulT_v6(recB, h1);
        h2 = rm6_load_mulT_v6(recB, h2);
    }

    const RodM6 Rd = rm6_load(bodyRespSplit + uint(dBody) * 36u);
    const RodV6 rFd0 = rm6_mul_v6(Rd, fd0);
    const RodV6 rFd1 = rm6_mul_v6(Rd, fd1);
    const RodV6 rFd2 = rm6_mul_v6(Rd, fd2);
    const RodV6 dd0 = RodV6{h0.l + rFd0.l * scaleD, h0.a + rFd0.a * scaleD};
    const RodV6 dd1 = RodV6{h1.l + rFd1.l * scaleD, h1.a + rFd1.a * scaleD};
    const RodV6 dd2 = RodV6{h2.l + rFd2.l * scaleD, h2.a + rFd2.a * scaleD};

    const RodV6 Ma0 = swapped ? dd0 : ds0, Mb0 = swapped ? ds0 : dd0;
    const RodV6 Ma1 = swapped ? dd1 : ds1, Mb1 = swapped ? ds1 : dd1;
    const RodV6 Ma2 = swapped ? dd2 : ds2, Mb2 = swapped ? ds2 : dd2;
    rv6_store(outYA + 0, rv6_neg(Ma0)); rv6_store(outYB + 0, Mb0);
    rv6_store(outYA + 6, rv6_neg(Ma1)); rv6_store(outYB + 6, Mb1);
    rv6_store(outYA + 12, rv6_neg(Ma2)); rv6_store(outYB + 12, Mb2);

    return float3(
        dot(fA0.l, Ma0.l) + dot(fA0.a, Ma0.a) + dot(fB0.l, Mb0.l) + dot(fB0.a, Mb0.a),
        dot(fA1.l, Ma1.l) + dot(fA1.a, Ma1.a) + dot(fB1.l, Mb1.l) + dot(fB1.a, Mb1.a),
        dot(fA2.l, Ma2.l) + dot(fA2.a, Ma2.a) + dot(fB2.l, Mb2.l) + dot(fB2.a, Mb2.a));
}

// ── Solve helpers: precompute y = R * f & diag = f^T * y once before PGS loop ──

inline float rod_contact_resp_diag(const device float* R, float3 dir, float3 arm, device float* outY) {
    float3 trq = cross(arm, dir);
    float f[6] = {dir.x, dir.y, dir.z, trq.x, trq.y, trq.z};
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) {
        float ri = 0.0f;
        for (int j = 0; j < 6; ++j) ri = fma(R[i * 6 + j], f[j], ri);
        outY[i] = ri;
        s = fma(f[i], ri, s);
    }
    return s;
}

inline float rod_contact_resp_diag_reg(const device float* R, float3 dir, float3 arm, thread float outY[6]) {
    float3 trq = cross(arm, dir);
    float f[6] = {dir.x, dir.y, dir.z, trq.x, trq.y, trq.z};
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) {
        float ri = 0.0f;
        for (int j = 0; j < 6; ++j) ri = fma(R[i * 6 + j], f[j], ri);
        outY[i] = ri;
        s = fma(f[i], ri, s);
    }
    return s;
}

inline float rod_angular_resp_diag_reg(const device float* R, float3 dir, thread float outY[6]) {
    float f[3] = {dir.x, dir.y, dir.z};
    for (int i = 0; i < 6; ++i) {
        float ri = 0.0f;
        for (int j = 0; j < 3; ++j) ri = fma(R[i * 6 + (j + 3)], f[j], ri);
        outY[i] = ri;
    }
    return fma(dir.x, outY[3], fma(dir.y, outY[4], dir.z * outY[5]));
}

inline void rod_solve_barrier() {
    if (FC_ROD_SOLVE_USE_TG) {
        if (FC_ROD_SOLVE_MULTI_SIMD) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (FC_ROD_SOLVE_MULTI_SIMD) threadgroup_barrier(mem_flags::mem_device);
        else simdgroup_barrier(mem_flags::mem_device);
    }
}

template <typename TwistPtr, typename ImpPtr>
inline void rod_solve_mimic_rows_t(device RodMimicRow* wMimics, int mimicCount, float omegaMimic,
                                   int b0, TwistPtr twists, ImpPtr impulses) {
    for (int mi = 0; mi < mimicCount; ++mi) {
        RodMimicRow mr = wMimics[mi];
        float dM = mr.wLin[1].w;
        if (dM <= 1.0e-12f) continue;
        float vn = 0.0f;
        for (int s = 0; s < 4; ++s) {
            int b = mr.bodies[s];
            if (b < 0) break;
            uint idx = uint(FC_ROD_SOLVE_USE_TG ? (b - b0) : b) * 6u;
            vn += mr.wLin[s].x * twists[idx + 0] + mr.wLin[s].y * twists[idx + 1] + mr.wLin[s].z * twists[idx + 2]
                + mr.wAng[s].x * twists[idx + 3] + mr.wAng[s].y * twists[idx + 4] + mr.wAng[s].z * twists[idx + 5];
        }
        float dl = omegaMimic * (mr.wLin[0].w - vn) / dM;
        if (dl != 0.0f) {
            for (int s = 0; s < 4; ++s) {
                int b = mr.bodies[s];
                if (b < 0) break;
                uint idx = uint(FC_ROD_SOLVE_USE_TG ? (b - b0) : b) * 6u;
                twists[idx + 0] = fma(dl, mr.yLin[s].x, twists[idx + 0]);
                twists[idx + 1] = fma(dl, mr.yLin[s].y, twists[idx + 1]);
                twists[idx + 2] = fma(dl, mr.yLin[s].z, twists[idx + 2]);
                twists[idx + 3] = fma(dl, mr.yAng[s].x, twists[idx + 3]);
                twists[idx + 4] = fma(dl, mr.yAng[s].y, twists[idx + 4]);
                twists[idx + 5] = fma(dl, mr.yAng[s].z, twists[idx + 5]);
                impulses[idx + 0] = fma(dl, mr.wLin[s].x, impulses[idx + 0]);
                impulses[idx + 1] = fma(dl, mr.wLin[s].y, impulses[idx + 1]);
                impulses[idx + 2] = fma(dl, mr.wLin[s].z, impulses[idx + 2]);
                impulses[idx + 3] = fma(dl, mr.wAng[s].x, impulses[idx + 3]);
                impulses[idx + 4] = fma(dl, mr.wAng[s].y, impulses[idx + 4]);
                impulses[idx + 5] = fma(dl, mr.wAng[s].z, impulses[idx + 5]);
            }
        }
    }
}

template <typename TwistPtr, typename ImpPtr>
inline void rod_solve_step1_single_t(int b0, int b1, uint tidInWorld, uint nThreadsInWorld,
                                     uint w, uint wCount, constant Params& P,
                                     const device int* bodyUnitHead, const device int* unitNext,
                                     device RodContactUnit* units, const device RodUnitResp* unitResp,
                                     TwistPtr twists, ImpPtr impulses) {
    const float reg = P.contactImpedance;
    const float cfm = P.cfm;
    const float omega = P.omega;
    for (int b = b0 + int(tidInWorld); b < b1; b += int(nThreadsInWorld)) {
        int head = bodyUnitHead[b];
        if (head < 0) continue;
        uint bIdx = uint(FC_ROD_SOLVE_USE_TG ? (b - b0) : b) * 6u;
        float bt[6];
        for (int k = 0; k < 6; ++k) bt[k] = twists[bIdx + k];
        float imp[6] = {0, 0, 0, 0, 0, 0};

        for (int idx = head; idx >= 0; idx = unitNext[uint(idx) * wCount + w]) {
            uint uSlot = uint(idx) * wCount + w;
            RodContactUnit u = units[uSlot];
            const bool isA = (u.bodies.x == b);
            const float sgn = isA ? -1.0f : 1.0f;
            const float3 arm = isA ? u.rA.xyz : u.rB.xyz;
            const device float* yBase = isA ? unitResp[uSlot].yA : unitResp[uSlot].yB;

            float3 vP = float3(bt[0], bt[1], bt[2]) + cross(float3(bt[3], bt[4], bt[5]), arm);
            float3 vRel = isA ? (-vP) : vP;

            float dN = u.tangent1.w;
            float lamN = u.solve.y;
            bool changed = false;
            if (dN > 1.0e-12f) {
                float vn = dot(u.normal.xyz, vRel);
                float res = u.normal.w - vn;
                float solveDiag = dN;
                if (reg > 0.0f && u.rA.w <= 0.0f) {
                    float alpha = reg * max(dN - cfm, 0.0f);
                    res -= alpha * lamN;
                    solveDiag = dN + alpha;
                }
                float newN = max(lamN + omega * res / solveDiag, 0.0f);
                float dlN = newN - lamN;
                if (dlN != 0.0f) {
                    lamN = newN;
                    changed = true;
                    float s = sgn * dlN;
                    for (int rr = 0; rr < 6; ++rr) bt[rr] = fma(s, yBase[rr], bt[rr]);
                    float3 f = s * u.normal.xyz;
                    float3 t = cross(arm, f);
                    imp[0] += f.x; imp[1] += f.y; imp[2] += f.z;
                    imp[3] += t.x; imp[4] += t.y; imp[5] += t.z;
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
                    cand1 = (dT1 > 1.0e-12f) ? (lamT1 - omega * dot(u.tangent1.xyz, vRel2) / dT1) : lamT1;
                    cand2 = (dT2 > 1.0e-12f) ? (lamT2 - omega * dot(u.tangent2.xyz, vRel2) / dT2) : lamT2;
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
                    changed = true;
                    float s1 = sgn * dl1, s2 = sgn * dl2;
                    for (int rr = 0; rr < 6; ++rr)
                        bt[rr] = fma(s1, yBase[6 + rr], fma(s2, yBase[12 + rr], bt[rr]));
                    float3 f = s1 * u.tangent1.xyz + s2 * u.tangent2.xyz;
                    float3 t = cross(arm, f);
                    imp[0] += f.x; imp[1] += f.y; imp[2] += f.z;
                    imp[3] += t.x; imp[4] += t.y; imp[5] += t.z;
                }
            }
            if (changed) {
                units[uSlot].solve.y = lamN;
                units[uSlot].solve.z = lamT1;
                units[uSlot].solve.w = lamT2;
            }
        }
        for (int k = 0; k < 6; ++k) {
            twists[bIdx + k] = bt[k];
            impulses[bIdx + k] += imp[k];
        }
    }
}

template <typename TwistPtr, typename ImpPtr>
inline void rod_solve_two_unit_t(int i, int b0, uint w, uint wCount, constant Params& P,
                                 device RodContactUnit* units, const device RodUnitResp* unitResp,
                                 TwistPtr twists, ImpPtr impulses) {
    const float reg = P.contactImpedance;
    const float cfm = P.cfm;
    const float omega = P.omega;
    uint uSlot = uint(i) * wCount + w;
    RodContactUnit u = units[uSlot];
    int bA = u.bodies.x, bB = u.bodies.y;
    uint idxA = uint(FC_ROD_SOLVE_USE_TG ? (bA - b0) : bA) * 6u;
    uint idxB = uint(FC_ROD_SOLVE_USE_TG ? (bB - b0) : bB) * 6u;

    float btA[6], btB[6];
    for (int k = 0; k < 6; ++k) {
        btA[k] = twists[idxA + k];
        btB[k] = twists[idxB + k];
    }
    float impA[6] = {0, 0, 0, 0, 0, 0};
    float impB[6] = {0, 0, 0, 0, 0, 0};
    bool changed = false;

    float3 vA = float3(btA[0], btA[1], btA[2]) + cross(float3(btA[3], btA[4], btA[5]), u.rA.xyz);
    float3 vB = float3(btB[0], btB[1], btB[2]) + cross(float3(btB[3], btB[4], btB[5]), u.rB.xyz);
    float3 vRel = vB - vA;

    float dN = u.tangent1.w;
    float lamN = u.solve.y;
    if (dN > 1.0e-12f) {
        float vn = dot(u.normal.xyz, vRel);
        float res = u.normal.w - vn;
        float solveDiag = dN;
        if (reg > 0.0f && u.rA.w <= 0.0f) {
            float alpha = reg * max(dN - cfm, 0.0f);
            res -= alpha * lamN;
            solveDiag = dN + alpha;
        }
        float newN = max(lamN + omega * res / solveDiag, 0.0f);
        float dlN = newN - lamN;
        if (dlN != 0.0f) {
            lamN = newN;
            changed = true;
            const device float* yA = unitResp[uSlot].yA;
            const device float* yB = unitResp[uSlot].yB;
            for (int rr = 0; rr < 6; ++rr) {
                btA[rr] = fma(-dlN, yA[rr], btA[rr]);
                btB[rr] = fma(+dlN, yB[rr], btB[rr]);
            }
            float3 fB = dlN * u.normal.xyz;
            float3 fA = -fB;
            float3 tA = cross(u.rA.xyz, fA);
            float3 tB = cross(u.rB.xyz, fB);
            impA[0] += fA.x; impA[1] += fA.y; impA[2] += fA.z;
            impA[3] += tA.x; impA[4] += tA.y; impA[5] += tA.z;
            impB[0] += fB.x; impB[1] += fB.y; impB[2] += fB.z;
            impB[3] += tB.x; impB[4] += tB.y; impB[5] += tB.z;
        }
    }

    float mu = u.rB.w;
    float lamT1 = u.solve.z, lamT2 = u.solve.w;
    if ((mu > 0.0f && lamN > 0.0f) || lamT1 != 0.0f || lamT2 != 0.0f) {
        float cand1 = 0.0f, cand2 = 0.0f;
        if (mu > 0.0f && lamN > 0.0f) {
            float3 vA2 = float3(btA[0], btA[1], btA[2]) + cross(float3(btA[3], btA[4], btA[5]), u.rA.xyz);
            float3 vB2 = float3(btB[0], btB[1], btB[2]) + cross(float3(btB[3], btB[4], btB[5]), u.rB.xyz);
            float3 vRel2 = vB2 - vA2;
            float dT1 = u.tangent2.w, dT2 = u.solve.x;
            cand1 = (dT1 > 1.0e-12f) ? (lamT1 - omega * dot(u.tangent1.xyz, vRel2) / dT1) : lamT1;
            cand2 = (dT2 > 1.0e-12f) ? (lamT2 - omega * dot(u.tangent2.xyz, vRel2) / dT2) : lamT2;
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
            changed = true;
            const device float* yA = unitResp[uSlot].yA;
            const device float* yB = unitResp[uSlot].yB;
            for (int rr = 0; rr < 6; ++rr) {
                btA[rr] = fma(-dl1, yA[6 + rr], fma(-dl2, yA[12 + rr], btA[rr]));
                btB[rr] = fma(+dl1, yB[6 + rr], fma(+dl2, yB[12 + rr], btB[rr]));
            }
            float3 fB = dl1 * u.tangent1.xyz + dl2 * u.tangent2.xyz;
            float3 fA = -fB;
            float3 tA = cross(u.rA.xyz, fA);
            float3 tB = cross(u.rB.xyz, fB);
            impA[0] += fA.x; impA[1] += fA.y; impA[2] += fA.z;
            impA[3] += tA.x; impA[4] += tA.y; impA[5] += tA.z;
            impB[0] += fB.x; impB[1] += fB.y; impB[2] += fB.z;
            impB[3] += tB.x; impB[4] += tB.y; impB[5] += tB.z;
        }
    }
    if (changed) {
        for (int k = 0; k < 6; ++k) {
            twists[idxA + k] = btA[k];
            twists[idxB + k] = btB[k];
            impulses[idxA + k] += impA[k];
            impulses[idxB + k] += impB[k];
        }
        units[uSlot].solve.y = lamN;
        units[uSlot].solve.z = lamT1;
        units[uSlot].solve.w = lamT2;
    }
}

template <typename TwistPtr, typename ImpPtr>
inline void rod_solve_closures_mimics_t(int b0, constant Params& P, int closCount, int mimicCount,
                                        bool skipMimics, device RodClosureRow* wClos,
                                        device RodMimicRow* wMimics, TwistPtr twists, ImpPtr impulses) {
    const float omegaClos = min(P.omega, 1.0f);
    if (FC_ROD_HAS_CLOSURES && closCount > 0) {
        const int subC = (closCount <= 36) ? 4 : 1;
        for (int sub = 0; sub < subC; ++sub) {
            for (int ci = 0; ci < closCount; ++ci) {
                RodClosureRow cr = wClos[ci];
                int bA = cr.bodies.x, bB = cr.bodies.y;
                bool isAng = (cr.bodies.z != 0);
                uint idxA = (bA >= 0) ? (uint(FC_ROD_SOLVE_USE_TG ? (bA - b0) : bA) * 6u) : 0u;
                uint idxB = uint(FC_ROD_SOLVE_USE_TG ? (bB - b0) : bB) * 6u;
                float vn = 0.0f;
                if (isAng) {
                    float3 wA = (bA >= 0) ? float3(twists[idxA + 3], twists[idxA + 4], twists[idxA + 5]) : float3(0.0f);
                    float3 wB = float3(twists[idxB + 3], twists[idxB + 4], twists[idxB + 5]);
                    vn = dot(cr.dir.xyz, wB - wA);
                } else {
                    float3 vA = (bA >= 0)
                        ? (float3(twists[idxA + 0], twists[idxA + 1], twists[idxA + 2]) +
                           cross(float3(twists[idxA + 3], twists[idxA + 4], twists[idxA + 5]), cr.armA.xyz))
                        : float3(0.0f);
                    float3 vB = float3(twists[idxB + 0], twists[idxB + 1], twists[idxB + 2]) +
                        cross(float3(twists[idxB + 3], twists[idxB + 4], twists[idxB + 5]), cr.armB.xyz);
                    vn = dot(cr.dir.xyz, vB - vA);
                }
                float alpha = cr.armA.w;
                float denom = cr.armB.w + alpha;
                if (denom > 1.0e-12f) {
                    float lam = cr.solve.x;
                    float dl = omegaClos * (cr.dir.w - vn - alpha * lam) / denom;
                    if (dl != 0.0f) {
                        wClos[ci].solve.x = lam + dl;
                        float yA[6] = {cr.yALin.x, cr.yALin.y, cr.yALin.z, cr.yALin.w, cr.yBAng.x, cr.yBAng.y};
                        float yB[6] = {cr.yBAng.z, cr.yBAng.w, cr.yBRest.x, cr.yBRest.y, cr.yBRest.z, cr.yBRest.w};
                        if (isAng) {
                            float3 tB = dl * cr.dir.xyz;
                            if (bA >= 0) {
                                for (int k = 0; k < 6; ++k) twists[idxA + k] = fma(-dl, yA[k], twists[idxA + k]);
                                impulses[idxA + 3] -= tB.x; impulses[idxA + 4] -= tB.y; impulses[idxA + 5] -= tB.z;
                            }
                            for (int k = 0; k < 6; ++k) twists[idxB + k] = fma(+dl, yB[k], twists[idxB + k]);
                            impulses[idxB + 3] += tB.x; impulses[idxB + 4] += tB.y; impulses[idxB + 5] += tB.z;
                        } else {
                            float3 fB = dl * cr.dir.xyz;
                            if (bA >= 0) {
                                float3 fA = -fB;
                                float3 tA = cross(cr.armA.xyz, fA);
                                for (int k = 0; k < 6; ++k) twists[idxA + k] = fma(-dl, yA[k], twists[idxA + k]);
                                impulses[idxA + 0] += fA.x; impulses[idxA + 1] += fA.y; impulses[idxA + 2] += fA.z;
                                impulses[idxA + 3] += tA.x; impulses[idxA + 4] += tA.y; impulses[idxA + 5] += tA.z;
                            }
                            float3 tB = cross(cr.armB.xyz, fB);
                            for (int k = 0; k < 6; ++k) twists[idxB + k] = fma(+dl, yB[k], twists[idxB + k]);
                            impulses[idxB + 0] += fB.x; impulses[idxB + 1] += fB.y; impulses[idxB + 2] += fB.z;
                            impulses[idxB + 3] += tB.x; impulses[idxB + 4] += tB.y; impulses[idxB + 5] += tB.z;
                        }
                    }
                }
            }
        }
    }
    if (FC_ROD_HAS_MIMICS && mimicCount > 0 && !skipMimics) {
        const int subM = (mimicCount <= 16) ? 4 : 1;
        for (int sub = 0; sub < subM; ++sub) {
            rod_solve_mimic_rows_t(wMimics, mimicCount, omegaClos, b0, twists, impulses);
        }
    }
}

template <typename TwistPtr, typename ImpPtr>
inline void rod_solve_step1_coupled_t(int b0, uint w, uint wCount, constant Params& P,
                                      bool pinchBlocksEnabled, int twoCount, int closCount, int mimicCount,
                                      const device int* twoBodyUnits, device RodContactUnit* units,
                                      const device RodUnitResp* unitResp,
                                      device RodClosureRow* wClos, device RodMimicRow* wMimics,
                                      TwistPtr twists, ImpPtr impulses) {
    const float omegaClos = min(P.omega, 1.0f);
    const bool coupledPinchMimic = FC_ROD_HAS_MIMICS && (pinchBlocksEnabled && twoCount > 0 && twoCount <= 32 && mimicCount > 0);
    if (twoCount > 0) {
        const int subIters = (pinchBlocksEnabled && twoCount <= 32) ? 4 : 1;
        for (int sub = 0; sub < subIters; ++sub) {
            for (int ti = 0; ti < twoCount; ++ti) {
                int i = twoBodyUnits[uint(ti) * wCount + w];
                rod_solve_two_unit_t(i, b0, w, wCount, P, units, unitResp, twists, impulses);
            }
            if (coupledPinchMimic) {
                rod_solve_mimic_rows_t(wMimics, mimicCount, omegaClos, b0, twists, impulses);
            }
        }
    }
    rod_solve_closures_mimics_t(b0, P, closCount, mimicCount, coupledPinchMimic, wClos, wMimics, twists, impulses);
}

template <typename TwistPtr, typename ImpPtr>
inline void rod_solve_step1_two_colored_t(int b0, uint tidInWorld, uint nThreadsInWorld,
                                          uint w, uint wCount, constant Params& P,
                                          int closCount, int mimicCount,
                                          const threadgroup int* tgTwoColorStart,
                                          const device int* twoBodyUnits, device RodContactUnit* units,
                                          const device RodUnitResp* unitResp,
                                          device RodClosureRow* wClos, device RodMimicRow* wMimics,
                                          TwistPtr twists, ImpPtr impulses) {
    const int parEnd = tgTwoColorStart[31];
    for (int c = 0; c < 31; ++c) {
        const int cStart = tgTwoColorStart[c];
        if (cStart >= parEnd) break;
        const int cEnd = tgTwoColorStart[c + 1];
        if (cStart >= cEnd) continue;
        for (int ti = cStart + int(tidInWorld); ti < cEnd; ti += int(nThreadsInWorld)) {
            int i = twoBodyUnits[uint(ti) * wCount + w];
            rod_solve_two_unit_t(i, b0, w, wCount, P, units, unitResp, twists, impulses);
        }
        rod_solve_barrier();
    }
    const int ovfStart = tgTwoColorStart[31];
    const int ovfEnd = tgTwoColorStart[32];
    if (ovfStart < ovfEnd || closCount > 0 || mimicCount > 0) {
        if (tidInWorld == 0u) {
            for (int ti = ovfStart; ti < ovfEnd; ++ti) {
                int i = twoBodyUnits[uint(ti) * wCount + w];
                rod_solve_two_unit_t(i, b0, w, wCount, P, units, unitResp, twists, impulses);
            }
            rod_solve_closures_mimics_t(b0, P, closCount, mimicCount, false, wClos, wMimics, twists, impulses);
        }
    }
}

// Zero-shuffle 1-thread-per-articulation RodV6 ABA propagation!
// - Zero simd_shuffle instructions!
// - 100% sequential L1 reads of hot (B, L)!
// - 1 SIMD group (32 threads) runs up to 32 articulations simultaneously!
// - Zero device reads/writes inside the loop when FC_ROD_SOLVE_TG_PTOTAL is true!
template <typename TwistPtr, typename ImpPtr, typename VExactPtr, typename PTotalPtr, typename ExtraPtr>
inline void rod_solve_aba_prop_v6(int a0, int a1, int b0, uint tidInWorld, uint nThreadsInWorld,
                                  constant Params& P, const device int* topo, const device float* rodRecords,
                                  const device int* artTouched, const device int* artMaxActiveJ,
                                  const device uint* artAsleep, const device int* bodyTopoFlags,
                                  const device int* artChunkRange, const device int* dfsOrder,
                                  bool skipChunked, bool skipRods, bool doBarrier,
                                  TwistPtr twists, ImpPtr impulses, VExactPtr vExact,
                                  PTotalPtr pTotal, ExtraPtr extra) {
    for (int a = a0 + int(tidInWorld); a < a1; a += int(nThreadsInWorld)) {
        if (skipChunked && artChunkRange[a * 2 + 1] >= 2) continue;
        if (skipRods && (T_ARF(a) & 256) != 0) continue;
        if (artTouched[a] == 0 || (T_ARF(a) & 16) != 0) continue;
        if (P.sleepSkipConstraints != 0u && artAsleep[a] != 0u) continue;

        const int jStart = T_AJS(a), maxJ = artMaxActiveJ[a];
        if (maxJ < jStart) continue;
        if (FC_ROD_HAS_BRANCHES) {
            for (int idx = jStart; idx <= maxJ; ++idx) {
                int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
                int child = T_JC(j);
                if ((bodyTopoFlags[child] & 1) != 0) {
                    uint eIdx = FC_ROD_SOLVE_USE_TG ? (uint(child - b0) * 6u) : (uint(child) * ROD_BODY_EXTRA_FLOATS);
                    rv6_store(extra + eIdx, rv6_zero());
                }
            }
        }

        // Backward pass: maxJ down to jStart (in DFS pre-order)
        int carryBody = -1;
        RodV6 carryP = rv6_zero();
        for (int idx = maxJ; idx >= jStart; --idx) {
            const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
            const int parent = T_JP(j);
            const int child = T_JC(j);
            const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
            const uint cIdx = uint(FC_ROD_SOLVE_USE_TG ? (child - b0) : child) * 6u;

            RodV6 pExtra = rv6_zero();
            if (FC_ROD_HAS_BRANCHES && (bodyTopoFlags[child] & 1) != 0) {
                uint eIdx = FC_ROD_SOLVE_USE_TG ? cIdx : (uint(child) * ROD_BODY_EXTRA_FLOATS);
                pExtra = rv6_load(extra + eIdx);
            }
            if (carryBody == child) {
                pExtra = rv6_add(pExtra, carryP);
                carryBody = -1;
            }
            const RodV6 imp = rv6_load(impulses + cIdx);
            const RodV6 p = rv6_sub(pExtra, imp);

            // Accumulate p_total for single post-loop W * p_total reconstruction!
            const uint ptIdx = FC_ROD_SOLVE_TG_PTOTAL ? cIdx : (uint(child) * ROD_BODY_EXTRA_FLOATS + 6u);
            rv6_store(pTotal + ptIdx, rv6_add(rv6_load(pTotal + ptIdx), p));

            // sw = -L * p (reuses impulses[cIdx] to pass to forward pass!)
            const RodV6 sw = rv6_neg(rm6_load_mul_v6(rec + 36u, p));
            rv6_store(impulses + cIdx, sw);

            if (parent >= 0) {
                const RodV6 pPar = rm6_load_mul_v6(rec + 0u, p);
                const int prevJ = (idx > jStart) ? (FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx - 1] : (idx - 1)) : -1;
                if (!FC_ROD_HAS_BRANCHES || (prevJ >= 0 && parent == T_JC(prevJ))) {
                    carryBody = parent;
                    carryP = pPar;
                } else {
                    uint peIdx = FC_ROD_SOLVE_USE_TG ? (uint(parent - b0) * 6u) : (uint(parent) * ROD_BODY_EXTRA_FLOATS);
                    rv6_store(extra + peIdx, rv6_add(rv6_load(extra + peIdx), pPar));
                }
            }
        }

        // Forward pass: jStart up to maxJ (reads ONLY sequential B^T + sw from impulses!)
        int prevChild = -1;
        RodV6 prevD = rv6_zero();
        for (int idx = jStart; idx <= maxJ; ++idx) {
            const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
            const int parent = T_JP(j);
            const int child = T_JC(j);
            const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
            const uint cIdx = uint(FC_ROD_SOLVE_USE_TG ? (child - b0) : child) * 6u;

            RodV6 dPar = rv6_zero();
            if (parent >= 0) {
                if (!FC_ROD_HAS_BRANCHES || parent == prevChild) {
                    dPar = prevD;
                } else {
                    uint peIdx = FC_ROD_SOLVE_USE_TG ? (uint(parent - b0) * 6u) : (uint(parent) * ROD_BODY_EXTRA_FLOATS);
                    dPar = rv6_load(extra + peIdx);
                }
            }
            const RodV6 sw = rv6_load(impulses + cIdx);
            rv6_store(impulses + cIdx, rv6_zero()); // Cleanly zeroed for next iter Step 1!

            const RodV6 dChild = (parent >= 0) ? rv6_add(rm6_load_mulT_v6(rec + 0u, dPar), sw) : sw;
            prevChild = child;
            prevD = dChild;
            if (FC_ROD_HAS_BRANCHES && (bodyTopoFlags[child] & 2) != 0) {
                uint eIdx = FC_ROD_SOLVE_USE_TG ? cIdx : (uint(child) * ROD_BODY_EXTRA_FLOATS);
                rv6_store(extra + eIdx, dChild);
            }

            const uint veIdx = FC_ROD_SOLVE_USE_TG ? cIdx : (uint(child) * ROD_BODY_EXTRA_FLOATS + 12u);
            const RodV6 vNew = rv6_add(rv6_load(vExact + veIdx), dChild);
            rv6_store(vExact + veIdx, vNew);
            rv6_store(twists + cIdx, vNew);
        }
    }
    if (doBarrier) {
        rod_solve_barrier();
    }
}

// 5-phase parallel Tree Chunk-Scan ABA propagation for long chains & branched rod trees!
template <typename TwistPtr, typename ImpPtr, typename VExactPtr, typename PTotalPtr, typename ExtraPtr>
inline void rod_solve_aba_prop_chunked(uint w, int a0, int a1, int b0, uint tidInWorld, uint nThreadsInWorld,
                                       constant Params& P, const device int* topo, const device float* rodRecords,
                                       const device int* chunkMeta,
                                       const device int* artTouched, const device int* artMaxActiveJ,
                                       const device uint* artAsleep, const device int* bodyTopoFlags,
                                       threadgroup float* tgChunkA, threadgroup float* tgChunkB,
                                       TwistPtr twists, ImpPtr impulses, VExactPtr vExact,
                                       PTotalPtr pTotal, ExtraPtr extra) {
    const device int* worldChunkStart = chunkMeta + chunkMeta[0];
    const device int* artChunkRange = chunkMeta + chunkMeta[1];
    const device int* chunkDescs = chunkMeta + chunkMeta[2];
    const device int* dfsOrder = FC_ROD_HAS_DFS_ORDER ? (chunkMeta + chunkMeta[4]) : nullptr;
    const int wC0 = worldChunkStart[w], wC1 = worldChunkStart[w + 1];
    const int wChunkCount = wC1 - wC0;
    if (wChunkCount <= 0) {
        rod_solve_aba_prop_v6(a0, a1, b0, tidInWorld, nThreadsInWorld, P, topo, rodRecords,
                              artTouched, artMaxActiveJ, artAsleep, bodyTopoFlags,
                              artChunkRange, dfsOrder, false, false, true, twists, impulses, vExact, pTotal, extra);
        return;
    }
    const device float* chunkB = rodRecords + uint(P.jointCount) * ROD_CHAIN_REC_FLOATS;

    // Phase 1: Parallel per-chunk local backward sweep (leaf/partial chunks finalize pTotal + sw immediately).
    for (int lc = int(tidInWorld); lc < wChunkCount; lc += int(nThreadsInWorld)) {
        const int c = wC0 + lc;
        const int a = chunkDescs[c * 4 + 0];
        rv6_store(tgChunkB + uint(lc) * 6u, rv6_zero());
        if (artTouched[a] == 0 || (T_ARF(a) & 16) != 0) continue;
        if (P.sleepSkipConstraints != 0u && artAsleep[a] != 0u) continue;
        const int jLo = chunkDescs[c * 4 + 1];
        const int jHi = chunkDescs[c * 4 + 2];
        const int maxJ = min(artMaxActiveJ[a], T_AJS(a + 1) - 1);
        if (jLo > maxJ) continue;

        const int pf = chunkDescs[c * 4 + 3];
        const int parentLocal = (pf << 16) >> 16;
        const bool hasActChild = (((pf >> 16) & 1) != 0) && (jHi <= maxJ);
        const int jTop = min(jHi, maxJ);

        RodV6 carry = rv6_zero();
        for (int idx = jTop; idx >= jLo; --idx) {
            const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
            const int child = T_JC(j);
            const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
            const uint cIdx = uint(FC_ROD_SOLVE_USE_TG ? (child - b0) : child) * 6u;
            const RodV6 p = rv6_sub(carry, rv6_load(impulses + cIdx));
            if (!hasActChild) {
                const uint ptIdx = FC_ROD_SOLVE_TG_PTOTAL ? cIdx : (uint(child) * ROD_BODY_EXTRA_FLOATS + 6u);
                rv6_store(pTotal + ptIdx, rv6_add(rv6_load(pTotal + ptIdx), p));
                rv6_store(impulses + cIdx, rv6_neg(rm6_load_mul_v6(rec + 36u, p)));
            }
            if (idx > jLo || parentLocal >= 0) {
                carry = rm6_load_mul_v6(rec + 0u, p);
            }
        }
        rv6_store(tgChunkA + uint(lc) * 6u, carry);
    }
    rod_solve_barrier();

    // Phase 2: 1 lane per touched chunked articulation propagates chunk boundary wrenches leaf-to-root.
    for (int a = a0 + int(tidInWorld); a < a1; a += int(nThreadsInWorld)) {
        const int cm = artChunkRange[a * 2 + 1];
        if (cm < 2 || artTouched[a] == 0 || (T_ARF(a) & 16) != 0) continue;
        if (P.sleepSkipConstraints != 0u && artAsleep[a] != 0u) continue;
        const int maxJ = min(artMaxActiveJ[a], T_AJS(a + 1) - 1);
        const int c0 = artChunkRange[a * 2 + 0];
        for (int k = cm - 1; k >= 0; --k) {
            const int c = c0 + k;
            if (chunkDescs[c * 4 + 1] > maxJ) continue;
            const int pf = chunkDescs[c * 4 + 3];
            const int parentLocal = (pf << 16) >> 16;
            if (parentLocal < 0) continue;
            const int lc = c - wC0;
            const int plc = (c0 - wC0) + parentLocal;
            const bool hasActChild = (((pf >> 16) & 1) != 0) && (chunkDescs[c * 4 + 2] <= maxJ);
            const RodV6 pLocOut = rv6_load(tgChunkA + uint(lc) * 6u);
            const RodV6 pOut = hasActChild
                ? rv6_add(pLocOut, rm6_load_mul_v6(chunkB + uint(c) * 36u, rv6_load(tgChunkB + uint(lc) * 6u)))
                : pLocOut;
            rv6_store(tgChunkB + uint(plc) * 6u, rv6_add(rv6_load(tgChunkB + uint(plc) * 6u), pOut));
        }
    }
    rod_solve_barrier();

    // Phase 3: Parallel per-chunk exact backward (internal chunks) + local/final forward (root & internal chunks).
    for (int lc = int(tidInWorld); lc < wChunkCount; lc += int(nThreadsInWorld)) {
        const int c = wC0 + lc;
        const int a = chunkDescs[c * 4 + 0];
        if (artTouched[a] == 0 || (T_ARF(a) & 16) != 0) continue;
        if (P.sleepSkipConstraints != 0u && artAsleep[a] != 0u) continue;
        const int jLo = chunkDescs[c * 4 + 1];
        const int jHi = chunkDescs[c * 4 + 2];
        const int maxJ = min(artMaxActiveJ[a], T_AJS(a + 1) - 1);
        if (jLo > maxJ) continue;

        const int pf = chunkDescs[c * 4 + 3];
        const int parentLocal = (pf << 16) >> 16;
        const bool hasActChild = (((pf >> 16) & 1) != 0) && (jHi <= maxJ);
        const int jTop = min(jHi, maxJ);

        if (hasActChild) {
            RodV6 carry = rv6_load(tgChunkB + uint(lc) * 6u);
            for (int idx = jHi; idx >= jLo; --idx) {
                const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
                const int child = T_JC(j);
                const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
                const uint cIdx = uint(FC_ROD_SOLVE_USE_TG ? (child - b0) : child) * 6u;
                const RodV6 p = rv6_sub(carry, rv6_load(impulses + cIdx));
                const uint ptIdx = FC_ROD_SOLVE_TG_PTOTAL ? cIdx : (uint(child) * ROD_BODY_EXTRA_FLOATS + 6u);
                rv6_store(pTotal + ptIdx, rv6_add(rv6_load(pTotal + ptIdx), p));
                rv6_store(impulses + cIdx, rv6_neg(rm6_load_mul_v6(rec + 36u, p)));
                if (idx > jLo) {
                    carry = rm6_load_mul_v6(rec + 0u, p);
                }
            }
        }

        if (parentLocal < 0) {
            // Root chunk has dIn = 0: finalize vExact, twists, impulses immediately!
            RodV6 dCur = rv6_zero();
            for (int idx = jLo; idx <= jTop; ++idx) {
                const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
                const int child = T_JC(j);
                const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
                const uint cIdx = uint(FC_ROD_SOLVE_USE_TG ? (child - b0) : child) * 6u;
                const RodV6 sw = rv6_load(impulses + cIdx);
                rv6_store(impulses + cIdx, rv6_zero());
                dCur = (idx > jLo) ? rv6_add(rm6_load_mulT_v6(rec + 0u, dCur), sw) : sw;
                const uint veIdx = FC_ROD_SOLVE_USE_TG ? cIdx : (uint(child) * ROD_BODY_EXTRA_FLOATS + 12u);
                const RodV6 vNew = rv6_add(rv6_load(vExact + veIdx), dCur);
                rv6_store(vExact + veIdx, vNew);
                rv6_store(twists + cIdx, vNew);
            }
            if (hasActChild) {
                rv6_store(tgChunkA + uint(lc) * 6u, dCur);
            }
        } else if (hasActChild) {
            // Internal non-root chunk: compute local forward dLoc (leaving sw in impulses for Phase 5).
            RodV6 dLoc = rv6_zero();
            for (int idx = jLo; idx <= jHi; ++idx) {
                const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
                const int child = T_JC(j);
                const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
                const uint cIdx = uint(FC_ROD_SOLVE_USE_TG ? (child - b0) : child) * 6u;
                const RodV6 sw = rv6_load(impulses + cIdx);
                dLoc = (idx > jLo) ? rv6_add(rm6_load_mulT_v6(rec + 0u, dLoc), sw) : sw;
            }
            rv6_store(tgChunkA + uint(lc) * 6u, dLoc);
        }
    }
    rod_solve_barrier();

    // Phase 4: 1 lane per touched chunked articulation propagates chunk boundary velocity deltas root-to-leaf.
    for (int a = a0 + int(tidInWorld); a < a1; a += int(nThreadsInWorld)) {
        const int cm = artChunkRange[a * 2 + 1];
        if (cm < 2 || artTouched[a] == 0 || (T_ARF(a) & 16) != 0) continue;
        if (P.sleepSkipConstraints != 0u && artAsleep[a] != 0u) continue;
        const int maxJ = min(artMaxActiveJ[a], T_AJS(a + 1) - 1);
        const int c0 = artChunkRange[a * 2 + 0];
        for (int k = 0; k < cm; ++k) {
            const int c = c0 + k;
            if (chunkDescs[c * 4 + 1] > maxJ) continue;
            const int lc = c - wC0;
            const int pf = chunkDescs[c * 4 + 3];
            const int parentLocal = (pf << 16) >> 16;
            const bool hasActChild = (((pf >> 16) & 1) != 0) && (chunkDescs[c * 4 + 2] <= maxJ);
            if (parentLocal < 0) {
                if (hasActChild) {
                    rv6_store(tgChunkB + uint(lc) * 6u, rv6_load(tgChunkA + uint(lc) * 6u));
                }
            } else {
                const int plc = (c0 - wC0) + parentLocal;
                const RodV6 dIn = rv6_load(tgChunkB + uint(plc) * 6u);
                const RodV6 dLoc = rv6_load(tgChunkA + uint(lc) * 6u);
                rv6_store(tgChunkA + uint(lc) * 6u, dIn);
                if (hasActChild) {
                    const RodV6 dEnd = rv6_add(rm6_load_mulT_v6(chunkB + uint(c) * 36u, dIn), dLoc);
                    rv6_store(tgChunkB + uint(lc) * 6u, dEnd);
                }
            }
        }
    }
    rod_solve_barrier();

    // Phase 5: Parallel per-chunk final forward sweep for non-root chunks + unchunked articulations.
    for (int lc = int(tidInWorld); lc < wChunkCount; lc += int(nThreadsInWorld)) {
        const int c = wC0 + lc;
        const int a = chunkDescs[c * 4 + 0];
        if (artTouched[a] == 0 || (T_ARF(a) & 16) != 0) continue;
        if (P.sleepSkipConstraints != 0u && artAsleep[a] != 0u) continue;
        const int pf = chunkDescs[c * 4 + 3];
        const int parentLocal = (pf << 16) >> 16;
        if (parentLocal < 0) continue;
        const int jLo = chunkDescs[c * 4 + 1];
        const int jHi = chunkDescs[c * 4 + 2];
        const int maxJ = min(artMaxActiveJ[a], T_AJS(a + 1) - 1);
        if (jLo > maxJ) continue;

        const int jTop = min(jHi, maxJ);
        RodV6 dCur = rv6_load(tgChunkA + uint(lc) * 6u);
        for (int idx = jLo; idx <= jTop; ++idx) {
            const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
            const int child = T_JC(j);
            const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;
            const uint cIdx = uint(FC_ROD_SOLVE_USE_TG ? (child - b0) : child) * 6u;
            const RodV6 sw = rv6_load(impulses + cIdx);
            rv6_store(impulses + cIdx, rv6_zero());
            dCur = rv6_add(rm6_load_mulT_v6(rec + 0u, dCur), sw);
            const uint veIdx = FC_ROD_SOLVE_USE_TG ? cIdx : (uint(child) * ROD_BODY_EXTRA_FLOATS + 12u);
            const RodV6 vNew = rv6_add(rv6_load(vExact + veIdx), dCur);
            rv6_store(vExact + veIdx, vNew);
            rv6_store(twists + cIdx, vNew);
        }
    }
    rod_solve_aba_prop_v6(a0, a1, b0, tidInWorld, nThreadsInWorld, P, topo, rodRecords,
                          artTouched, artMaxActiveJ, artAsleep, bodyTopoFlags,
                          artChunkRange, dfsOrder, true, false, false, twists, impulses, vExact, pTotal, extra);
    rod_solve_barrier();
}

// ════════════════════════════════════════════════════════════════════════
// Kernel 4: Fused Body-Twist PGS + Parallel Tree Chunk-Scan ABA Propagation
// ════════════════════════════════════════════════════════════════════════
kernel void steel_rod_aba_solve(constant Params& P [[buffer(0)]],
                                const device int* topo [[buffer(1)]],
                                const device float* rodRecords [[buffer(2)]],
                                const device float* bodyRespSplit [[buffer(3)]],
                                const device int* artWorldStart [[buffer(4)]],
                                const device int* artTouched [[buffer(5)]],
                                device RodContactUnit* units [[buffer(6)]],
                                const device int* worldUnitCount [[buffer(7)]],
                                device float* bodyTwists [[buffer(8)]],
                                device float* bodyImpulses [[buffer(9)]],
                                device float* bodyExtra [[buffer(10)]],    // bodyCount * 24
                                device float* vOut [[buffer(11)]],
                                constant uint4& solveConfig [[buffer(12)]], // x=maxUnits, y=simds|(pinch<<16), z=maxClosRows, w=warmFlag|(maxMimics<<1)
                                const device int* bodyUnitHead [[buffer(13)]],
                                device int* unitNext [[buffer(14)]],
                                device int* twoBodyUnits [[buffer(15)]],
                                device int4* worldCounts [[buffer(16)]],
                                const device int* worldBodyStart [[buffer(17)]],
                                device RodClosureRow* closureRows [[buffer(18)]],
                                device RodWarmEntry* warmEntries [[buffer(19)]],
                                const device int* artMaxActiveJ [[buffer(20)]],
                                const device float4* bodyComWorld [[buffer(21)]],
                                device RodMimicRow* mimicRows [[buffer(22)]],
                                device RodUnitResp* unitResp [[buffer(23)]],
                                const device uint* artAsleep [[buffer(24)]],
                                const device int* bodyTopoFlags [[buffer(25)]],
                                device float2* bodySplit [[buffer(26)]],
                                const device int* bodyJoint [[buffer(27)]],
                                const device int* jointArticulation [[buffer(28)]],
                                device float4* unitMomentum [[buffer(29)]],
                                const device int* chunkMeta [[buffer(30)]],
                                threadgroup float* tgScratch [[threadgroup(0)]],
                                uint tidInTG [[thread_index_in_threadgroup]],
                                uint simdLane [[thread_index_in_simdgroup]],
                                uint simdGroup [[simdgroup_index_in_threadgroup]],
                                uint tgPos [[threadgroup_position_in_grid]]) {
    threadgroup float tgMomGrad[4];
    threadgroup float tgMomTurn[4];
    threadgroup float tgMomBeta;
    threadgroup int tgTwoColorStart[33];
    threadgroup int tgColorHead[32];

    const uint simdsPerWorld = solveConfig.y & 0xFFFFu;
    const bool pinchBlocksEnabled = (((solveConfig.y >> 16u) & 1u) != 0u);
    const uint maxClosRowsPerWorld = solveConfig.z;
    const uint curWarmStep = solveConfig.w & 1u;
    const uint maxMimicsPerWorld = solveConfig.w >> 1u;

    const uint w = tgPos;
    if (w >= P.worldCount)
        return;
    const int4 wc = worldCounts[w];
    const int unitCount = worldUnitCount[w];
    const int closCount = (FC_ROD_HAS_CLOSURES && maxClosRowsPerWorld > 0u) ? wc.y : 0;
    const int mimicCount = (FC_ROD_HAS_MIMICS && maxMimicsPerWorld > 0u) ? wc.w : 0;
    if (unitCount <= 0 && closCount <= 0 && mimicCount <= 0)
        return;

    const uint tidInWorld = tidInTG;
    const uint nThreadsInWorld = simdsPerWorld * 32u;
    const uint wCount = P.worldCount;
    device RodClosureRow* wClos = closureRows + w * maxClosRowsPerWorld;
    device RodMimicRow* wMimics = mimicRows + w * maxMimicsPerWorld;
    const int twoCount = wc.x;
    const int a0 = artWorldStart[w], a1 = artWorldStart[w + 1];
    const int b0 = worldBodyStart[w], b1 = worldBodyStart[w + 1];
    const uint worldBodies = uint(max(b1 - b0, 1));

    // Dynamic TG layout:
    //   [0 .. 6B)    tgTwists
    //   [6B .. 12B)  tgImpulses (doubles as sw in ABA pass & temporary bodyMask during 2-body coloring)
    //   [12B .. 18B) tgVExact   (v0 + d_total)
    //   Optional (when FC_ROD_SOLVE_TG_PTOTAL): [18B .. 24B) tgPTotal
    //   Optional (when FC_ROD_HAS_BRANCHES):    [tail .. +6B) tgExtra
    //   Optional (when FC_ROD_USE_CHUNKS):      aligned tail holds tgChunkA(6C) + tgChunkB(6C)
    threadgroup float* tgTwists = tgScratch;
    threadgroup float* tgImpulses = tgScratch + worldBodies * 6u;
    threadgroup float* tgVExact = tgScratch + worldBodies * 12u;
    threadgroup float* tgPTotal = tgScratch + worldBodies * 18u;
    threadgroup float* tgExtra = tgScratch + worldBodies * (FC_ROD_SOLVE_TG_PTOTAL ? 24u : 18u);
    const uint bodyTGFloatStride = FC_ROD_SOLVE_USE_TG
        ? ((FC_ROD_SOLVE_TG_PTOTAL ? 24u : 18u) + (FC_ROD_HAS_BRANCHES ? 6u : 0u)) : 0u;
    const uint chunkTGFloatBase = (worldBodies * bodyTGFloatStride + 3u) & ~3u;
    const int wChunkCount = FC_ROD_USE_CHUNKS
        ? (chunkMeta[chunkMeta[0] + int(w) + 1] - chunkMeta[chunkMeta[0] + int(w)]) : 0;
    threadgroup float* tgChunkA = tgScratch + chunkTGFloatBase;
    threadgroup float* tgChunkB = tgChunkA + uint(max(wChunkCount, 0)) * 6u;

    const device float* chunkB = rodRecords + uint(P.jointCount) * ROD_CHAIN_REC_FLOATS;
    const device int* chunkDescs = FC_ROD_USE_CHUNKS ? (chunkMeta + chunkMeta[2]) : nullptr;
    const device int* jointChunk = FC_ROD_USE_CHUNKS ? (chunkMeta + chunkMeta[3]) : nullptr;
    const device int* artChunkRange = FC_ROD_USE_CHUNKS ? (chunkMeta + chunkMeta[1]) : nullptr;
    const device int* dfsOrder = FC_ROD_HAS_DFS_ORDER ? (chunkMeta + chunkMeta[4]) : nullptr;
    const device int* dfsPos = FC_ROD_HAS_DFS_ORDER ? (chunkMeta + chunkMeta[5]) : nullptr;

    // 0a. Precompute contact diagonals AND response vectors y = R * J in parallel!
    //     For same-chain self-contacts, compute fused 3-direction coupled response with chunk skipping.
    for (int i = int(tidInWorld); i < unitCount; i += int(nThreadsInWorld)) {
        uint uSlot = uint(i) * wCount + w;
        RodContactUnit u = units[uSlot];
        int bA = u.bodies.x, bB = u.bodies.y;
        float dN = P.cfm, dT1 = P.cfm, dT2 = P.cfm;
        bool sameChain = false;
        int jA = -1, jB = -1;
        if (!FC_ROD_HAS_BRANCHES && bA >= 0 && bB >= 0 && bA != bB) {
            jA = bodyJoint[bA];
            jB = bodyJoint[bB];
            sameChain = (jointArticulation[jA] == jointArticulation[jB]);
        }
        if (sameChain) {
            device float* yA = unitResp[uSlot].yA;
            device float* yB = unitResp[uSlot].yB;
            float3 diags = rod_refine_chain_pair_3dir(
                bA, bB, jA, jB, u.normal.xyz, u.tangent1.xyz, u.tangent2.xyz, u.rA.xyz, u.rB.xyz,
                rodRecords, chunkB, chunkDescs, jointChunk, bodyRespSplit, bodySplit, yA, yB);
            dN += diags.x;
            dT1 += diags.y;
            dT2 += diags.z;
        } else {
            if (bA >= 0) {
                const device float* RA = bodyRespSplit + uint(bA) * 36u;
                device float* yA = unitResp[uSlot].yA;
                dN += rod_contact_resp_diag(RA, u.normal.xyz, u.rA.xyz, yA + 0);
                dT1 += rod_contact_resp_diag(RA, u.tangent1.xyz, u.rA.xyz, yA + 6);
                dT2 += rod_contact_resp_diag(RA, u.tangent2.xyz, u.rA.xyz, yA + 12);
            }
            if (bB >= 0) {
                const device float* RB = bodyRespSplit + uint(bB) * 36u;
                device float* yB = unitResp[uSlot].yB;
                dN += rod_contact_resp_diag(RB, u.normal.xyz, u.rB.xyz, yB + 0);
                dT1 += rod_contact_resp_diag(RB, u.tangent1.xyz, u.rB.xyz, yB + 6);
                dT2 += rod_contact_resp_diag(RB, u.tangent2.xyz, u.rB.xyz, yB + 12);
            }
        }
        units[uSlot].tangent1.w = dN;
        units[uSlot].tangent2.w = dT1;
        units[uSlot].solve.x = dT2;
        if (P.nesterovMomentum != 0u) {
            float4 lam0 = float4(u.solve.y, u.solve.z, u.solve.w, 0.0f);
            unitMomentum[uSlot * 2u + 0u] = lam0;
            unitMomentum[uSlot * 2u + 1u] = lam0;
        }
    }

    // 0b. Precompute closure diagonals + response vectors yA/yB (compiled out when !FC_ROD_HAS_CLOSURES).
    if (FC_ROD_HAS_CLOSURES) {
        for (int i = int(tidInWorld); i < closCount; i += int(nThreadsInWorld)) {
            RodClosureRow cr = wClos[i];
            int bA = cr.bodies.x, bB = cr.bodies.y;
            bool isAng = (cr.bodies.z != 0);
            float dC = P.cfm;
            float yA[6] = {0, 0, 0, 0, 0, 0};
            float yB[6] = {0, 0, 0, 0, 0, 0};
            if (bA >= 0) {
                const device float* RA = bodyRespSplit + uint(bA) * 36u;
                dC += isAng ? rod_angular_resp_diag_reg(RA, cr.dir.xyz, yA)
                            : rod_contact_resp_diag_reg(RA, cr.dir.xyz, cr.armA.xyz, yA);
            }
            if (bB >= 0) {
                const device float* RB = bodyRespSplit + uint(bB) * 36u;
                dC += isAng ? rod_angular_resp_diag_reg(RB, cr.dir.xyz, yB)
                            : rod_contact_resp_diag_reg(RB, cr.dir.xyz, cr.armB.xyz, yB);
            }
            wClos[i].armB.w = dC;
            wClos[i].yALin = float4(yA[0], yA[1], yA[2], yA[3]);
            wClos[i].yBAng = float4(yA[4], yA[5], yB[0], yB[1]);
            wClos[i].yBRest = float4(yB[2], yB[3], yB[4], yB[5]);
        }
    }

    // 0c. Precompute mimic diagonals + response vectors y[4] (compiled out when !FC_ROD_HAS_MIMICS).
    if (FC_ROD_HAS_MIMICS) {
        for (int i = int(tidInWorld); i < mimicCount; i += int(nThreadsInWorld)) {
            RodMimicRow mr = wMimics[i];
            float dM = P.cfm;
            for (int s = 0; s < 4; ++s) {
                int b = mr.bodies[s];
                if (b < 0) break;
                const device float* R = bodyRespSplit + uint(b) * 36u;
                float f6[6] = {mr.wLin[s].x, mr.wLin[s].y, mr.wLin[s].z,
                               mr.wAng[s].x, mr.wAng[s].y, mr.wAng[s].z};
                float y6[6];
                for (int ii = 0; ii < 6; ++ii) {
                    float ri = 0.0f;
                    for (int jj = 0; jj < 6; ++jj) ri = fma(R[ii * 6 + jj], f6[jj], ri);
                    y6[ii] = ri;
                    dM = fma(f6[ii], ri, dM);
                }
                wMimics[i].yLin[s] = float4(y6[0], y6[1], y6[2], 0.0f);
                wMimics[i].yAng[s] = float4(y6[3], y6[4], y6[5], 0.0f);
            }
            wMimics[i].wLin[1].w = dM;
        }
    }

    // 0d. Initialize twists / vExact / impulses / p_total in parallel.
    for (int b = b0 + int(tidInWorld); b < b1; b += int(nThreadsInWorld)) {
        const uint eb = uint(b) * ROD_BODY_EXTRA_FLOATS;
        const uint btIdx = uint(b) * 6u;
        if (FC_ROD_SOLVE_USE_TG) {
            const uint lb = uint(b - b0) * 6u;
            for (uint k = 0; k < 6u; ++k) {
                float v0 = bodyTwists[btIdx + k];
                tgTwists[lb + k] = v0;
                tgVExact[lb + k] = v0;
                tgImpulses[lb + k] = 0.0f;
                if (FC_ROD_SOLVE_TG_PTOTAL) {
                    tgPTotal[lb + k] = 0.0f;
                } else {
                    bodyExtra[eb + 6u + k] = 0.0f;
                }
            }
        } else {
            for (uint k = 0; k < 6u; ++k) {
                float v0 = bodyTwists[btIdx + k];
                bodyImpulses[btIdx + k] = 0.0f;
                bodyExtra[eb + 6u + k] = 0.0f;  // p_total
                bodyExtra[eb + 12u + k] = v0;   // vExact
                bodyExtra[eb + 18u + k] = v0;   // v0 copy
            }
        }
    }
    if (FC_ROD_SOLVE_MULTI_SIMD) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    else simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    // 0e. Greedy bitmask graph coloring of two-body contact units for lock-free parallel Step 1.
    //     Reuses already-zeroed tgImpulses[0..worldBodies-1] as uint bodyMask and unused unitNext[twoBodySlot].
    const bool useColoredTwoBody = FC_ROD_SOLVE_USE_TG && (twoCount > 4) && !(pinchBlocksEnabled && twoCount <= 32);
    if (useColoredTwoBody) {
        threadgroup uint* bodyMask = reinterpret_cast<threadgroup uint*>(tgImpulses);
        if (tidInWorld == 0u) {
            for (int c = 0; c < 32; ++c) tgColorHead[c] = -1;
            for (int ti = twoCount - 1; ti >= 0; --ti) {
                int uIdx = twoBodyUnits[uint(ti) * wCount + w];
                uint uSlot = uint(uIdx) * wCount + w;
                int lbA = units[uSlot].bodies.x - b0;
                int lbB = units[uSlot].bodies.y - b0;
                uint used = bodyMask[lbA] | bodyMask[lbB];
                uint avail = ~used & 0x7FFFFFFFu;
                int c = (avail != 0u) ? int(ctz(avail)) : 31;
                if (c < 31) {
                    uint bit = 1u << uint(c);
                    bodyMask[lbA] |= bit;
                    bodyMask[lbB] |= bit;
                }
                unitNext[uSlot] = tgColorHead[c];
                tgColorHead[c] = uIdx;
            }
            int outPos = 0;
            for (int c = 0; c < 32; ++c) {
                tgTwoColorStart[c] = outPos;
                for (int uIdx = tgColorHead[c]; uIdx >= 0; uIdx = unitNext[uint(uIdx) * wCount + w]) {
                    twoBodyUnits[uint(outPos++) * wCount + w] = uIdx;
                }
            }
            tgTwoColorStart[32] = outPos;
        }
        if (FC_ROD_SOLVE_MULTI_SIMD) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (uint i = tidInWorld; i < worldBodies; i += nThreadsInWorld) {
            bodyMask[i] = 0u;
        }
        rod_solve_barrier();
    }

    // 1. Unified loop: iter == -1 realizes warm-start impulses, iter == 0..iters-1 runs PGS + ABA!
    const bool hasWarm = (curWarmStep != 0u && P.warmDecay > 0.0f && unitCount > 0);
    const int iters = int(max(P.iterations, 1u));
    const uint propInterval = max(P.propagationInterval, 1u);
    float momTk = 1.0f;

    for (int iter = hasWarm ? -1 : 0; iter < iters; ++iter) {
        if (iter < 0) {
            if (tidInWorld == 0u) {
                for (int i = 0; i < unitCount; ++i) {
                    RodContactUnit u = units[uint(i) * wCount + w];
                    float lamN = u.solve.y, lamT1 = u.solve.z, lamT2 = u.solve.w;
                    if (lamN == 0.0f && lamT1 == 0.0f && lamT2 == 0.0f) continue;
                    float3 f = lamN * u.normal.xyz + lamT1 * u.tangent1.xyz + lamT2 * u.tangent2.xyz;
                    int bA = u.bodies.x, bB = u.bodies.y;
                    if (bA >= 0) {
                        float3 fA = -f, tA = cross(u.rA.xyz, fA);
                        if (FC_ROD_SOLVE_USE_TG) {
                            uint idx = uint(bA - b0) * 6u;
                            tgImpulses[idx + 0] += fA.x; tgImpulses[idx + 1] += fA.y; tgImpulses[idx + 2] += fA.z;
                            tgImpulses[idx + 3] += tA.x; tgImpulses[idx + 4] += tA.y; tgImpulses[idx + 5] += tA.z;
                        } else {
                            device float* bi = bodyImpulses + uint(bA) * 6u;
                            bi[0] += fA.x; bi[1] += fA.y; bi[2] += fA.z;
                            bi[3] += tA.x; bi[4] += tA.y; bi[5] += tA.z;
                        }
                    }
                    if (bB >= 0) {
                        float3 tB = cross(u.rB.xyz, f);
                        if (FC_ROD_SOLVE_USE_TG) {
                            uint idx = uint(bB - b0) * 6u;
                            tgImpulses[idx + 0] += f.x; tgImpulses[idx + 1] += f.y; tgImpulses[idx + 2] += f.z;
                            tgImpulses[idx + 3] += tB.x; tgImpulses[idx + 4] += tB.y; tgImpulses[idx + 5] += tB.z;
                        } else {
                            device float* bi = bodyImpulses + uint(bB) * 6u;
                            bi[0] += f.x; bi[1] += f.y; bi[2] += f.z;
                            bi[3] += tB.x; bi[4] += tB.y; bi[5] += tB.z;
                        }
                    }
                }
            }
            rod_solve_barrier();
        } else {
            if (FC_ROD_SOLVE_USE_TG) {
                rod_solve_step1_single_t(b0, b1, tidInWorld, nThreadsInWorld, w, wCount, P,
                                         bodyUnitHead, unitNext, units, unitResp, tgTwists, tgImpulses);
                if (twoCount > 0 || closCount > 0 || mimicCount > 0) {
                    rod_solve_barrier();
                    if (useColoredTwoBody) {
                        rod_solve_step1_two_colored_t(b0, tidInWorld, nThreadsInWorld, w, wCount, P,
                                                      closCount, mimicCount, tgTwoColorStart, twoBodyUnits,
                                                      units, unitResp, wClos, wMimics, tgTwists, tgImpulses);
                    } else if (tidInWorld == 0u) {
                        rod_solve_step1_coupled_t(b0, w, wCount, P, pinchBlocksEnabled,
                                                  twoCount, closCount, mimicCount, twoBodyUnits, units,
                                                  unitResp, wClos, wMimics, tgTwists, tgImpulses);
                    }
                }
            } else {
                rod_solve_step1_single_t(b0, b1, tidInWorld, nThreadsInWorld, w, wCount, P,
                                         bodyUnitHead, unitNext, units, unitResp, bodyTwists, bodyImpulses);
                if (twoCount > 0 || closCount > 0 || mimicCount > 0) {
                    rod_solve_barrier();
                    if (tidInWorld == 0u) {
                        rod_solve_step1_coupled_t(b0, w, wCount, P, pinchBlocksEnabled,
                                                  twoCount, closCount, mimicCount, twoBodyUnits, units,
                                                  unitResp, wClos, wMimics, bodyTwists, bodyImpulses);
                    }
                }
            }
            rod_solve_barrier();
        }

        // Step 1b: Post-sweep adaptive-restart Nesterov momentum on cable contact impulses.
        // Extrapolation delta joins pending `impulses` so the single ABA pass below installs both!
        const bool doPropagate = (iter < 0) || ((uint(iter + 1) % propInterval) == 0u) || (iter + 1 == iters);
        if (P.nesterovMomentum != 0u && iter >= 0 && doPropagate && (iter + 1 < iters) && unitCount > 0) {
            float gradD = 0.0f, turnD = 0.0f;
            for (int i = int(tidInWorld); i < unitCount; i += int(nThreadsInWorld)) {
                uint uSlot = uint(i) * wCount + w;
                float3 x = units[uSlot].solve.yzw;
                float3 xp = unitMomentum[uSlot * 2u + 0u].xyz;
                float3 yp = unitMomentum[uSlot * 2u + 1u].xyz;
                float3 dx = x - xp;
                gradD += dot(x - yp, dx);
                turnD += dot(dx, yp - xp);
            }
            float sgG = simd_sum(gradD);
            float sgT = simd_sum(turnD);
            if (FC_ROD_SOLVE_MULTI_SIMD) {
                if (simdLane == 0u) {
                    tgMomGrad[simdGroup] = sgG;
                    tgMomTurn[simdGroup] = sgT;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tidInWorld == 0u) {
                    float gSum = 0.0f, tSum = 0.0f;
                    for (uint s = 0u; s < simdsPerWorld; ++s) { gSum += tgMomGrad[s]; tSum += tgMomTurn[s]; }
                    if (gSum < 0.0f || tSum < 0.0f) {
                        momTk = 1.0f;
                        tgMomBeta = 0.0f;
                    } else {
                        float tn = 0.5f * (1.0f + sqrt(1.0f + 4.0f * momTk * momTk));
                        tgMomBeta = (momTk - 1.0f) / tn;
                        momTk = tn;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                if (tidInWorld == 0u) {
                    if (sgG < 0.0f || sgT < 0.0f) {
                        momTk = 1.0f;
                        tgMomBeta = 0.0f;
                    } else {
                        float tn = 0.5f * (1.0f + sqrt(1.0f + 4.0f * momTk * momTk));
                        tgMomBeta = (momTk - 1.0f) / tn;
                        momTk = tn;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float beta = tgMomBeta;
            if (beta == 0.0f) {
                for (int i = int(tidInWorld); i < unitCount; i += int(nThreadsInWorld)) {
                    uint uSlot = uint(i) * wCount + w;
                    float4 lam = float4(units[uSlot].solve.yzw, 0.0f);
                    unitMomentum[uSlot * 2u + 0u] = lam;
                    unitMomentum[uSlot * 2u + 1u] = lam;
                }
            } else if (tidInWorld == 0u) {
                for (int i = 0; i < unitCount; ++i) {
                    uint uSlot = uint(i) * wCount + w;
                    RodContactUnit u = units[uSlot];
                    float3 x = u.solve.yzw;
                    float3 xp = unitMomentum[uSlot * 2u + 0u].xyz;
                    float3 y = x + beta * (x - xp);
                    if (y.x <= 0.0f) y = float3(0.0f);
                    float3 e = y - x;
                    unitMomentum[uSlot * 2u + 0u] = float4(x, 0.0f);
                    unitMomentum[uSlot * 2u + 1u] = float4(y, 0.0f);
                    if (e.x == 0.0f && e.y == 0.0f && e.z == 0.0f) continue;
                    units[uSlot].solve.y = y.x;
                    units[uSlot].solve.z = y.y;
                    units[uSlot].solve.w = y.z;
                    float3 f = e.x * u.normal.xyz + e.y * u.tangent1.xyz + e.z * u.tangent2.xyz;
                    int bA = u.bodies.x, bB = u.bodies.y;
                    if (bA >= 0) {
                        float3 fA = -f, tA = cross(u.rA.xyz, fA);
                        if (FC_ROD_SOLVE_USE_TG) {
                            uint idx = uint(bA - b0) * 6u;
                            tgImpulses[idx + 0] += fA.x; tgImpulses[idx + 1] += fA.y; tgImpulses[idx + 2] += fA.z;
                            tgImpulses[idx + 3] += tA.x; tgImpulses[idx + 4] += tA.y; tgImpulses[idx + 5] += tA.z;
                        } else {
                            device float* bi = bodyImpulses + uint(bA) * 6u;
                            bi[0] += fA.x; bi[1] += fA.y; bi[2] += fA.z;
                            bi[3] += tA.x; bi[4] += tA.y; bi[5] += tA.z;
                        }
                    }
                    if (bB >= 0) {
                        float3 tB = cross(u.rB.xyz, f);
                        if (FC_ROD_SOLVE_USE_TG) {
                            uint idx = uint(bB - b0) * 6u;
                            tgImpulses[idx + 0] += f.x; tgImpulses[idx + 1] += f.y; tgImpulses[idx + 2] += f.z;
                            tgImpulses[idx + 3] += tB.x; tgImpulses[idx + 4] += tB.y; tgImpulses[idx + 5] += tB.z;
                        } else {
                            device float* bi = bodyImpulses + uint(bB) * 6u;
                            bi[0] += f.x; bi[1] += f.y; bi[2] += f.z;
                            bi[3] += tB.x; bi[4] += tB.y; bi[5] += tB.z;
                        }
                    }
                }
            }
            rod_solve_barrier();
        }

        // Step 2: Parallel Tree Chunk-Scan (or 1-thread/art) RodV6 ABA propagation!
        if (doPropagate) {
            if (FC_ROD_USE_CHUNKS) {
                if (FC_ROD_SOLVE_USE_TG) {
                    if (FC_ROD_SOLVE_TG_PTOTAL) {
                        rod_solve_aba_prop_chunked(w, a0, a1, b0, tidInWorld, nThreadsInWorld, P, topo, rodRecords,
                                                   chunkMeta, artTouched, artMaxActiveJ, artAsleep, bodyTopoFlags,
                                                   tgChunkA, tgChunkB, tgTwists, tgImpulses, tgVExact, tgPTotal, tgExtra);
                    } else {
                        rod_solve_aba_prop_chunked(w, a0, a1, b0, tidInWorld, nThreadsInWorld, P, topo, rodRecords,
                                                   chunkMeta, artTouched, artMaxActiveJ, artAsleep, bodyTopoFlags,
                                                   tgChunkA, tgChunkB, tgTwists, tgImpulses, tgVExact, bodyExtra, tgExtra);
                    }
                } else {
                    rod_solve_aba_prop_chunked(w, a0, a1, b0, tidInWorld, nThreadsInWorld, P, topo, rodRecords,
                                               chunkMeta, artTouched, artMaxActiveJ, artAsleep, bodyTopoFlags,
                                               tgChunkA, tgChunkB, bodyTwists, bodyImpulses, bodyExtra, bodyExtra, bodyExtra);
                }
            } else if (FC_ROD_SOLVE_USE_TG) {
                if (FC_ROD_SOLVE_TG_PTOTAL) {
                    rod_solve_aba_prop_v6(a0, a1, b0, tidInWorld, nThreadsInWorld, P, topo, rodRecords,
                                          artTouched, artMaxActiveJ, artAsleep, bodyTopoFlags,
                                          artChunkRange, dfsOrder, false, false, true,
                                          tgTwists, tgImpulses, tgVExact, tgPTotal, tgExtra);
                } else {
                    rod_solve_aba_prop_v6(a0, a1, b0, tidInWorld, nThreadsInWorld, P, topo, rodRecords,
                                          artTouched, artMaxActiveJ, artAsleep, bodyTopoFlags,
                                          artChunkRange, dfsOrder, false, false, true,
                                          tgTwists, tgImpulses, tgVExact, bodyExtra, tgExtra);
                }
            } else {
                rod_solve_aba_prop_v6(a0, a1, b0, tidInWorld, nThreadsInWorld, P, topo, rodRecords,
                                      artTouched, artMaxActiveJ, artAsleep, bodyTopoFlags,
                                      artChunkRange, dfsOrder, false, false, true,
                                      bodyTwists, bodyImpulses, bodyExtra, bodyExtra, bodyExtra);
            }
        } else if (FC_ROD_HAS_NON_ROD_ARTS) {
            // propagation_interval defers only the articulations that hold a rod (as Newton does): arms,
            // grippers and free bodies propagate after every sweep.
            if (FC_ROD_SOLVE_USE_TG) {
                if (FC_ROD_SOLVE_TG_PTOTAL) {
                    rod_solve_aba_prop_v6(a0, a1, b0, tidInWorld, nThreadsInWorld, P, topo, rodRecords,
                                          artTouched, artMaxActiveJ, artAsleep, bodyTopoFlags,
                                          artChunkRange, dfsOrder, false, true, true,
                                          tgTwists, tgImpulses, tgVExact, tgPTotal, tgExtra);
                } else {
                    rod_solve_aba_prop_v6(a0, a1, b0, tidInWorld, nThreadsInWorld, P, topo, rodRecords,
                                          artTouched, artMaxActiveJ, artAsleep, bodyTopoFlags,
                                          artChunkRange, dfsOrder, false, true, true,
                                          tgTwists, tgImpulses, tgVExact, bodyExtra, tgExtra);
                }
            } else {
                rod_solve_aba_prop_v6(a0, a1, b0, tidInWorld, nThreadsInWorld, P, topo, rodRecords,
                                      artTouched, artMaxActiveJ, artAsleep, bodyTopoFlags,
                                      artChunkRange, dfsOrder, false, true, true,
                                      bodyTwists, bodyImpulses, bodyExtra, bodyExtra, bodyExtra);
            }
        }
    }

    // 2. Post-loop reconstruction:
    //    - Non-fast-6DOF joints reconstruct vOut[j] += Q * d_total[parent] + W * p_total[child].
    //    - Pruned tails (idx > maxJ) propagate d_total and add it to bodyTwists[child].
    //    - Fast-6DOF active bodies (idx <= maxJ) write tgVExact -> bodyTwists in parallel!
    const bool hasSlowVOutJoints = FC_ROD_HAS_DC1 || FC_ROD_HAS_DC3 || FC_ROD_HAS_D6 || (P.massLoad != 0.0f);
    for (int a = a0 + int(tidInWorld); a < a1; a += int(nThreadsInWorld)) {
        if (artTouched[a] == 0 || (T_ARF(a) & 16) != 0) continue;
        if (P.sleepSkipConstraints != 0u && artAsleep[a] != 0u) continue;

        const int jStart = T_AJS(a), jEnd = T_AJS(a + 1), maxJ = artMaxActiveJ[a];
        if (maxJ < jStart) continue;
        if (!hasSlowVOutJoints && maxJ >= jEnd - 1) continue;

        const int jBegin = hasSlowVOutJoints ? jStart : (maxJ + 1);
        int prevChild = -1;
        RodV6 prevDTot = rv6_zero();
        for (int idx = jBegin; idx < jEnd; ++idx) {
            const int j = FC_ROD_HAS_DFS_ORDER ? dfsOrder[idx] : idx;
            const int parent = T_JP(j);
            const int child = T_JC(j);
            const int t = T_JT(j);
            const int ds = T_JQD(j), de = T_JQD(j + 1);
            const int dc = de - ds;
            const device float* rec = rodRecords + uint(j) * ROD_CHAIN_REC_FLOATS;

            RodV6 dParTot = rv6_zero();
            if (parent >= 0) {
                const int pJ = bodyJoint[parent];
                const int pPos = FC_ROD_HAS_DFS_ORDER ? dfsPos[pJ] : pJ;
                if (hasSlowVOutJoints) {
                    dParTot = (!FC_ROD_HAS_BRANCHES || parent == prevChild)
                        ? prevDTot : rv6_load(bodyExtra + uint(parent) * ROD_BODY_EXTRA_FLOATS + 12u);
                } else if (pPos <= maxJ) {
                    if (FC_ROD_SOLVE_USE_TG) {
                        dParTot = rv6_sub(rv6_load(tgVExact + uint(parent - b0) * 6u),
                                          rv6_load(bodyTwists + uint(parent) * 6u));
                    } else {
                        const uint eb = uint(parent) * ROD_BODY_EXTRA_FLOATS;
                        dParTot = rv6_sub(rv6_load(bodyExtra + eb + 12u), rv6_load(bodyExtra + eb + 18u));
                    }
                } else {
                    dParTot = (!FC_ROD_HAS_BRANCHES || parent == prevChild)
                        ? prevDTot : rv6_load(bodyExtra + uint(parent) * ROD_BODY_EXTRA_FLOATS + 12u);
                }
            }

            RodV6 dChildTot;
            if (idx <= maxJ) {
                if (FC_ROD_SOLVE_USE_TG) {
                    const uint lb = uint(child - b0) * 6u;
                    dChildTot = rv6_sub(rv6_load(tgVExact + lb), rv6_load(bodyTwists + uint(child) * 6u));
                } else {
                    const uint eb = uint(child) * ROD_BODY_EXTRA_FLOATS;
                    dChildTot = rv6_sub(rv6_load(bodyExtra + eb + 12u), rv6_load(bodyExtra + eb + 18u));
                }
            } else {
                dChildTot = (parent >= 0) ? rm6_load_mulT_v6(rec + 0u, dParTot) : rv6_zero();
                device float* cTw = bodyTwists + uint(child) * 6u;
                rv6_store(cTw, rv6_add(rv6_load(cTw), dChildTot));
            }
            if (FC_ROD_HAS_BRANCHES && (bodyTopoFlags[child] & 2) != 0) {
                rv6_store(bodyExtra + uint(child) * ROD_BODY_EXTRA_FLOATS + 12u, dChildTot);
            }
            prevChild = child;
            prevDTot = dChildTot;

            if (dc > 0 && !(dc == 6 && !(FC_ROD_HAS_D6 && t == JOINT_D6) && P.massLoad == 0.0f)) {
                RodV6 pTot = rv6_zero();
                if (idx <= maxJ) {
                    if (FC_ROD_SOLVE_USE_TG && FC_ROD_SOLVE_TG_PTOTAL) {
                        pTot = rv6_load(tgPTotal + uint(child - b0) * 6u);
                    } else {
                        pTot = rv6_load(bodyExtra + uint(child) * ROD_BODY_EXTRA_FLOATS + 6u);
                    }
                }
                const device float* Wbase = rec + 72u;
                const device float* Qbase = rec + 108u;
                for (int k = 0; k < dc; ++k) {
                    float dq = 0.0f;
                    if (parent >= 0) dq += rod_load_row_dot_v6(Qbase + uint(k) * 6u, dParTot);
                    if (idx <= maxJ) dq += rod_load_row_dot_v6(Wbase + uint(k) * 6u, pTot);
                    vOut[ds + k] += dq;
                }
            }
        }
    }

    // 2b. Publish final solved COM twists from tgVExact -> bodyTwists in parallel (used directly by steel_rod_aba_integrate).
    if (FC_ROD_SOLVE_USE_TG) {
        if (FC_ROD_SOLVE_MULTI_SIMD) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (int b = b0 + int(tidInWorld); b < b1; b += int(nThreadsInWorld)) {
            int j = bodyJoint[b];
            int a = jointArticulation[j];
            int jPos = FC_ROD_HAS_DFS_ORDER ? dfsPos[j] : j;
            if (artTouched[a] != 0 && (T_ARF(a) & 16) == 0 &&
                !(P.sleepSkipConstraints != 0u && artAsleep[a] != 0u) &&
                jPos <= artMaxActiveJ[a]) {
                rv6_store(bodyTwists + uint(b) * 6u, rv6_load(tgVExact + uint(b - b0) * 6u));
            }
        }
    }

    // 3. Store contact-matched world-space warmstart impulses & per-body contact activity for next substep.
    for (int b = b0 + int(tidInWorld); b < b1; b += int(nThreadsInWorld)) {
        bodySplit[b].x = 0.0f;
    }
    if (FC_ROD_SOLVE_MULTI_SIMD) threadgroup_barrier(mem_flags::mem_device);
    else simdgroup_barrier(mem_flags::mem_device);
    if (tidInWorld == 0u) {
        for (int i = 0; i < unitCount; ++i) {
            uint uSlot = uint(i) * wCount + w;
            RodContactUnit u = units[uSlot];
            float lamN = max(u.solve.y, 0.0f);
            if (lamN > 0.0f) {
                if (u.bodies.x >= 0) bodySplit[u.bodies.x].x += lamN;
                if (u.bodies.y >= 0) bodySplit[u.bodies.y].x += lamN;
            }
        }
    }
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
        if (tidInWorld == 0u) {
            worldCounts[w].z = unitCount;
        }
    }
}

// ════════════════════════════════════════════════════════════════════════
// Kernel 5: Parallel Per-Joint RodTree Position/Velocity Integration
// ════════════════════════════════════════════════════════════════════════
kernel void steel_rod_aba_integrate(constant Params& P [[buffer(0)]],
                                    const device int* topo [[buffer(1)]],
                                    const device XForm* jointXp [[buffer(2)]],
                                    const device XForm* jointXc [[buffer(3)]],
                                    const device float4* bodyCom [[buffer(4)]],
                                    const device float* dofParams [[buffer(5)]],
                                    const device int* artWorld [[buffer(6)]],
                                    const device int* jointArticulation [[buffer(7)]],
                                    const device XForm* bodyQ [[buffer(8)]],
                                    const device float4* bodyComWorld [[buffer(9)]],
                                    const device float* vOut [[buffer(10)]],
                                    const device float* bodyTwists [[buffer(11)]],
                                    const device float4* jointRotP [[buffer(12)]],
                                    device float* q [[buffer(13)]],
                                    device float* qd [[buffer(14)]],
                                    const device int* rowCount [[buffer(15)]],
                                    device atomic_uint* runDiagnostics [[buffer(16)]],
                                    const device uint* artAsleep [[buffer(17)]],
                                    const device CableJointGPU* cableJoints [[buffer(18)]],
                                    device float4* cableState [[buffer(19)]],
                                    const device uint* bodyActive [[buffer(20)]],
                                    uint j [[thread_position_in_grid]]) {
    if (j >= P.jointCount)
        return;
    if (steel_sparse_aborted(P))
        return;

    const uint art = uint(jointArticulation[j]);
    const uint world = uint(artWorld[art]);
    const int jStart = T_AJS(art);
    if (int(j) == jStart && (art == 0u || artWorld[art - 1u] != int(world))) {
        uint emitted = uint(rowCount[world]);
        uint demanded = uint(rowCount[P.worldCount + world]);
        if (demanded > emitted && atomic_load_explicit(runDiagnostics + world * 4u, memory_order_relaxed) == 0u) {
            atomic_store_explicit(runDiagnostics + world * 4u, demanded, memory_order_relaxed);
            atomic_store_explicit(runDiagnostics + world * 4u + 1u, emitted, memory_order_relaxed);
            atomic_store_explicit(runDiagnostics + world * 4u + 3u, P.stepIndex, memory_order_relaxed);
        }
    }

    const int ds = T_JQD(j), de = T_JQD(j + 1);
    const int dc = de - ds;
    if (bodyActive[T_JC(jStart)] == 0u) {
        for (int d = ds; d < de; ++d)
            qd[d] = 0.0f;
        return;
    }

#if STEEL_HAS_KINEMATIC_BODIES
    const bool prescribed = (T_ARF(art) & 16) != 0;
    if (prescribed)
        return;
#else
    constexpr bool prescribed = false;
#endif

    if (artAsleep[art] != 0u) {
        for (int d = ds; d < de; ++d)
            qd[d] = 0.0f;
        return;
    }

    const int t = T_JT(j);
    const int parent = T_JP(j);
    const int child = T_JC(j);
    const int cs = T_JQS(j), ce = T_JQS(j + 1);
    const float dt = P.dt;

#if STEEL_HAS_CABLES
    const bool isSpatialCable = (T_ARF(art) & 64) != 0;
    const bool isInextCableArt = (T_ARF(art) & 128) != 0;
    const uint carriedBase = 2u * P.jointCount;
    const uint validBase = carriedBase + 4u * P.bodyCount;
    if (isInextCableArt) {
        const device float* cTw = bodyTwists + uint(child) * 6u;
        cableState[carriedBase + 2u * uint(child)] = float4(cTw[0], cTw[1], cTw[2], 0.0f);
        cableState[carriedBase + 2u * uint(child) + 1u] = float4(cTw[3], cTw[4], cTw[5], 0.0f);
    }
#endif

    bool isKinChild = false;
#if STEEL_HAS_KINEMATIC_BODIES
    if (FC_ROD_HAS_FIXED_OR_KIN) {
        isKinChild = (bodyCom[child].w != 0.0f);
    }
#endif

    if (!isKinChild && t != JOINT_FIXED) {
        if (FC_ROD_HAS_DC1 && (t == JOINT_PRISMATIC || t == JOINT_REVOLUTE)) {
            float vel = vOut[ds];
            q[cs] += vel * dt;
            qd[ds] = vel;
#if STEEL_HAS_GENERAL_JOINTS
        } else if (FC_ROD_HAS_D6 && t == JOINT_D6) {
            for (int d = ds; d < de; ++d) {
                float vel = vOut[d];
                q[cs + d - ds] += vel * dt;
                qd[d] = vel;
            }
#endif
        } else if (FC_ROD_HAS_DC3 && t == JOINT_BALL) {
            float3 w = float3(vOut[ds], vOut[ds + 1], vOut[ds + 2]);
            float4 r = steel_rotation_step(float4(q[cs], q[cs + 1], q[cs + 2], q[cs + 3]), w, dt);
            q[cs] = r.x; q[cs + 1] = r.y; q[cs + 2] = r.z; q[cs + 3] = r.w;
            qd[ds] = w.x; qd[ds + 1] = w.y; qd[ds + 2] = w.z;
        } else if (t == JOINT_FREE) {
            const bool isRoot = (parent < 0);
            float3 v, w;
            if (P.massLoad == 0.0f) {
                const device float* cTw = bodyTwists + uint(child) * 6u;
                float3 relLin = float3(cTw[0], cTw[1], cTw[2]);
                float3 relAng = float3(cTw[3], cTw[4], cTw[5]);
                if (parent >= 0) {
                    const device float* pTw = bodyTwists + uint(parent) * 6u;
                    float3 pLin = float3(pTw[0], pTw[1], pTw[2]);
                    float3 pAng = float3(pTw[3], pTw[4], pTw[5]);
                    float3 eOff = bodyComWorld[child].xyz - bodyComWorld[parent].xyz;
                    relLin -= pLin + cross(pAng, eOff);
                    relAng -= pAng;
                }
                float4 invRot = qconj(jointRotP[j]);
                v = qrot(invRot, relLin);
                w = qrot(invRot, relAng);
            } else {
                v = float3(vOut[ds], vOut[ds + 1], vOut[ds + 2]);
                w = float3(vOut[ds + 3], vOut[ds + 4], vOut[ds + 5]);
            }
            float3 p = float3(q[cs], q[cs + 1], q[cs + 2]);
            float4 r = float4(q[cs + 3], q[cs + 4], q[cs + 5], q[cs + 6]);
            float3 rAc = xpoint(xinv(jointXc[j]), bodyCom[child].xyz);
            float4 rNew = steel_rotation_step(r, w, dt);
            if (isRoot) {
                float3 xComNew = p + qrot(r, rAc) + v * dt;
                p = xComNew - qrot(rNew, rAc);
            } else {
                p += (v - cross(w, qrot(r, rAc))) * dt;
            }
            q[cs] = p.x; q[cs + 1] = p.y; q[cs + 2] = p.z;
            q[cs + 3] = rNew.x; q[cs + 4] = rNew.y; q[cs + 5] = rNew.z; q[cs + 6] = rNew.w;
            float3 vStore = v, wStore = w;
            if (isRoot && !prescribed) {
                float4 material = bodyCom[P.bodyCount + child];
                vStore *= max(1.0f - material.y * dt, 0.0f);
                float angular = material.x >= 0.0f ? material.x : P.angularDamping;
                wStore *= max(1.0f - angular * dt, 0.0f);
            }
            qd[ds] = vStore.x; qd[ds + 1] = vStore.y; qd[ds + 2] = vStore.z;
            qd[ds + 3] = wStore.x; qd[ds + 4] = wStore.y; qd[ds + 5] = wStore.z;
#if STEEL_HAS_CABLES
        } else if (t == JOINT_CABLE) {
            if (FC_ROD_HAS_DC3 && dc == 3) {
                float3 w = float3(vOut[ds], vOut[ds + 1], vOut[ds + 2]);
                float4 r = steel_rotation_step(float4(q[cs], q[cs + 1], q[cs + 2], q[cs + 3]), w, dt);
                q[cs] = r.x; q[cs + 1] = r.y; q[cs + 2] = r.z; q[cs + 3] = r.w;
                qd[ds] = w.x; qd[ds + 1] = w.y; qd[ds + 2] = w.z;
            } else if (isSpatialCable) {
                float4 frame = jointXp[j].q;
                float3 vp = float3(0.0f), wp = float3(0.0f), parentArm = float3(0.0f);
                float4 dp = float4(0.0f, 0.0f, 0.0f, 1.0f);
                float3 parentShift = float3(0.0f);
                if (parent >= 0) {
                    frame = normalize(qmul(bodyQ[parent].q, frame));
                    const device float* pTw = bodyTwists + uint(parent) * 6u;
                    float4 invF = qconj(frame);
                    vp = qrot(invF, float3(pTw[0], pTw[1], pTw[2]));
                    wp = qrot(invF, float3(pTw[3], pTw[4], pTw[5]));
                    parentArm = xpoint(xinv(jointXp[j]), bodyCom[parent].xyz);
                    if (bodyCom[parent].w == 0.0f) {
                        dp = rod_rotation_increment(wp, dt);
                        parentShift = dt * vp - rod_rotation_displacement(dp, parentArm);
                    }
                }
                const device float* cTw = bodyTwists + uint(child) * 6u;
                float4 invFrame = qconj(frame);
                float3 vc = qrot(invFrame, float3(cTw[0], cTw[1], cTw[2]));
                float3 wc = qrot(invFrame, float3(cTw[3], cTw[4], cTw[5]));
                float4 dcRot = rod_rotation_increment(wc, dt);
                float3 x = float3(q[cs], q[cs + 1], q[cs + 2]);
                float4 r = float4(q[cs + 3], q[cs + 4], q[cs + 5], q[cs + 6]);
                float3 childArm = xpoint(xinv(jointXc[j]), bodyCom[child].xyz);
                float3 childShift = dt * vc - rod_rotation_displacement(dcRot, qrot(r, childArm));
                float4 invDp = qconj(dp);
                float3 x1 = qrot(invDp, x + (childShift - parentShift));
                float4 r1 = normalize(qmul(qmul(invDp, dcRot), r));
                float3 separation = x1 + qrot(r1, childArm) - parentArm;
                float3 linear = qrot(invDp, vc - vp) - cross(qrot(invDp, wp), separation);
                float3 angular = qrot(invDp, wc - wp);
                q[cs] = x1.x; q[cs + 1] = x1.y; q[cs + 2] = x1.z;
                q[cs + 3] = r1.x; q[cs + 4] = r1.y; q[cs + 5] = r1.z; q[cs + 6] = r1.w;
                qd[ds] = linear.x; qd[ds + 1] = linear.y; qd[ds + 2] = linear.z;
                qd[ds + 3] = angular.x; qd[ds + 4] = angular.y; qd[ds + 5] = angular.z;
            } else {
                float3 v, w;
                if (P.massLoad == 0.0f) {
                    const device float* cTw = bodyTwists + uint(child) * 6u;
                    float3 relLin = float3(cTw[0], cTw[1], cTw[2]);
                    float3 relAng = float3(cTw[3], cTw[4], cTw[5]);
                    if (parent >= 0) {
                        const device float* pTw = bodyTwists + uint(parent) * 6u;
                        float3 pLin = float3(pTw[0], pTw[1], pTw[2]);
                        float3 pAng = float3(pTw[3], pTw[4], pTw[5]);
                        float3 eOff = bodyComWorld[child].xyz - bodyComWorld[parent].xyz;
                        relLin -= pLin + cross(pAng, eOff);
                        relAng -= pAng;
                    }
                    float4 invRot = qconj(jointRotP[j]);
                    v = qrot(invRot, relLin);
                    w = qrot(invRot, relAng);
                } else {
                    v = float3(vOut[ds], vOut[ds + 1], vOut[ds + 2]);
                    w = float3(vOut[ds + 3], vOut[ds + 4], vOut[ds + 5]);
                }
                float3 p = float3(q[cs], q[cs + 1], q[cs + 2]);
                float4 r = float4(q[cs + 3], q[cs + 4], q[cs + 5], q[cs + 6]);
                float3 rAc = xpoint(xinv(jointXc[j]), bodyCom[child].xyz);
                float4 rNew = steel_rotation_step(r, w, dt);
                p += (v - cross(w, qrot(r, rAc))) * dt;
                q[cs] = p.x; q[cs + 1] = p.y; q[cs + 2] = p.z;
                q[cs + 3] = rNew.x; q[cs + 4] = rNew.y; q[cs + 5] = rNew.z; q[cs + 6] = rNew.w;
                qd[ds] = v.x; qd[ds + 1] = v.y; qd[ds + 2] = v.z;
                qd[ds + 3] = w.x; qd[ds + 4] = w.y; qd[ds + 5] = w.z;
            }
#endif
        }
    }

#if STEEL_HAS_CABLES
    if (t == JOINT_CABLE) {
        float limit = cableJoints[j].dahlParams.x;
        float decay = cableJoints[j].dahlParams.y;
        if (limit > 0.0f && decay > 0.0f) {
            int qi = (dc == 3) ? cs : (cs + 3);
            float4 qj = float4(q[qi], q[qi + 1], q[qi + 2], q[qi + 3]);
            RodAngularMeasure ang = rod_angular_measure(qj);
            RodAngularMeasure ref = rod_angular_measure(cableJoints[j].restQ);
            float3 strain = rod_angle_delta(ang.alpha, ref.alpha);
            float3 delta = rod_angle_delta(strain, cableState[2u * j].xyz);
            float3 stress = float3(0.0f);
            if (cableState[2u * j].w != 0.0f) {
                int angBase = (dc == 3) ? ds : (ds + 3);
                for (int i = 0; i < 3; ++i) {
                    float k = dofParams[7u * P.dofCount + uint(angBase + i)];
                    float bound = limit * k;
                    if (bound > 0.0f) {
                        float s = rod_advance_dahl_stress(cableState[2u * j + 1u][i], delta[i], bound, decay);
                        stress[i] = clamp(s, -bound, bound);
                    }
                }
            }
            cableState[2u * j] = float4(strain, 1.0f);
            cableState[2u * j + 1u] = float4(stress, 0.0f);
        }
    }
    if (isInextCableArt) {
        device float* expected = (device float*)(cableState + validBase + P.articulationCount);
        const int totalCoords = T_JQS(P.jointCount);
        for (int cc = cs; cc < ce; ++cc) expected[cc] = q[cc];
        for (int dd = ds; dd < de; ++dd) expected[totalCoords + dd] = qd[dd];
        if (int(j) == jStart) {
            cableState[validBase + art] = float4(1.0f, 0.0f, 0.0f, 0.0f);
        }
    }
#endif

    bool invalid = false;
    for (int c = cs; c < ce; ++c)
        invalid |= (as_type<uint>(q[c]) & 0x7f800000u) == 0x7f800000u;
    for (int d = ds; d < de; ++d)
        invalid |= (as_type<uint>(qd[d]) & 0x7f800000u) == 0x7f800000u;
    if (invalid)
        atomic_store_explicit(runDiagnostics + world * 4u + 2u, 1u, memory_order_relaxed);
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

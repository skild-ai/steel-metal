// Contactless evaluator ported from CMG runtime/lab/lab_eval.metal at 6add693f.
// Evaluate the skeletal tree and local displacement charts, differentiate the
// resulting material point maps, and project the Stable Neo-Hookean and
// Kelvin–Voigt tangents into reduced coordinates. The split-K product computes
// the reduced Hessian and gradient together. A float4 carries each scalar
// value and its three rest-space derivatives.
#include <metal_stdlib>
// no floating-point contraction anywhere: an expression rounds the same wherever it is inlined (a sample's position on either list,
// every world alike)
#pragma METAL fp contract(off)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#ifndef SKIP
#define SKIP 0   // profiling only: 1 pair map, 2 material, 4 columns, 8 chart sums
#endif
#ifndef AXSPLIT
#define AXSPLIT 1   // 1: the frame's three angle partials on three lanes; 0: on one
#endif
#define AXT (AXSPLIT ? 3 : 1)
#define MAXPAIR 16
#define MAXNODE 48
#define TPB 128
#define NSG (TPB / 32)

// model header (int words in MI)
enum { MH_P, MH_L, MH_N, MH_NB, MH_M, MH_MODE0, MH_FRAMED, MH_NQT, MH_ORDER, MH_FR, MH_X, MH_CW, MH_MAT, MH_RHO, MH_PAIR0, MH_PNODE,
       MH_PW, MH_PFR, MH_PEY, MH_NPAR, MH_NCL, MH_NSK, MH_NA, MH_NAFR, MH_NACOL, MH_NEA, MH_LANC, MH_NANC, MH_PMASK, MH_COLNODE, MH_PROW, MH_SCAP, MH_PFRV, MH_WORDS = 48 };
// instance table (uint words in IT)
enum { IT_MODEL, IT_Q, IT_Q0, IT_FRAME, IT_TERMS, IT_TAUH, IT_K, IT_A, IT_F, IT_BLK, IT_PTS, IT_OUT, IT_J, IT_B, IT_PART, IT_PL,
       IT_EP, IT_LDA, IT_LDB, IT_KPAD, IT_S, IT_KS, IT_TILESN, IT_TILESM, IT_XC, IT_REC, IT_IM, IT_GATE, IT_GROW, IT_GP, IT_SLOT, IT_NSAMP, IT_ACT, IT_ACTCAP, IT_EN, IT_REFRESH, IT_PADDED, IT_KSCALE, IT_PLH, IT_YIELD, IT_HARD, IT_FPPC, IT_PLIM, IT_FSPC, IT_PLANE, IT_WORDS = 48 };
// the done gate: a world whose solver word ST[14] (stream D's ST buffer, bound as G) is 1 skips every evaluation kernel
#define GATED(it) ((it)[IT_GATE] != 0xffffffffu && G[(it)[IT_GATE] + 14] == 1.0f)
// EV_AUTO: the world's Hessian refresh request ST[36] (1 full, 0 gradient alone; no ST bound: full)
#define REFRESH(it) ((it)[IT_REFRESH] == 0xffffffffu || G[(it)[IT_REFRESH]] != 0.0f)
enum { T_EL = 1, T_IN = 2, T_DAMP = 4, T_PSD = 8, T_GROW = 16, T_HALFJ = 32, T_SAMPX = 64, T_PLASTIC = 128 };   // T_HALFJ: J stored half (H's left operand only)
// T_SAMPX (EV_SAMPLES_AT_X): no value-only sample groups in a pass. Without it the host lists them (bit 30) over every contact sample, and
// they alone write a sample's x: an active sample's own group or lanes write its Jacobian rows only - one writer a word, never two groups
// relying on writing the same bits
#define VALUES_OWN_X(it) ((it)[IT_ACTCAP] != 0 && ((it)[IT_TERMS] & T_SAMPX) == 0)

typedef float4 D;
static inline D dc(float c) { return D(c, 0, 0, 0); }
static inline float q_sk(device const float *q, device const int *nsk, int idx) { int qi = nsk[idx]; return qi >= 0 ? q[qi] : 0.0f; }
static inline int sk_slot(device const int *nsk, int node, int j) {
    const int base = 12*node;
    for (int s = 0; s < 12; ++s) if (nsk[base + s] == j) return s;
    return -1;
}
static inline D dm(D a, D b) { return D(a.x*b.x, a.yzw*b.x + a.x*b.yzw); }
static inline D dchain(D a, float f, float f1) { return D(f, f1*a.yzw); }
static inline D dexp(D a) { float e = exp(a.x); return dchain(a, e, e); }

struct Ser { float A0, A1, A2, B0, B1, B2; };
static Ser swing_ab(float s)
{
    if (s < 0.04f) {
        // Exact float32 Horner expansion (< 1e-11 error for |angle| <= 11.5 deg, ZERO loops/divisions!)
        float A0 = 1.0f + s * (-1.0f/6.0f + s * (1.0f/120.0f - s * (1.0f/5040.0f)));
        float A1 = -1.0f/6.0f + s * (1.0f/60.0f + s * (-1.0f/1680.0f + s * (1.0f/90720.0f)));
        float A2 = 1.0f/60.0f + s * (-1.0f/840.0f + s * (1.0f/30240.0f));
        float B0 = 0.5f + s * (-1.0f/24.0f + s * (1.0f/720.0f - s * (1.0f/40320.0f)));
        float B1 = -1.0f/24.0f + s * (1.0f/360.0f + s * (-1.0f/13440.0f + s * (1.0f/907200.0f)));
        float B2 = 1.0f/360.0f + s * (-1.0f/6720.0f + s * (1.0f/302400.0f));
        return { A0, A1, A2, B0, B1, B2 };
    }
    Ser r = {0, 0, 0, 0, 0, 0};
    float ca = 1.0f, cb = 0.5f, p0 = 1.0f, p1 = 0.0f, p2 = 0.0f;
    for (int k = 0; k < 14; ++k) {
        float fk = float(k);
        const float a0 = ca*p0, a1 = ca*fk*p1, a2 = ca*fk*(fk - 1.0f)*p2, b0 = cb*p0, b1 = cb*fk*p1, b2 = cb*fk*(fk - 1.0f)*p2;
        // (map.c swing_ab's stop: past k = 1, once the terms shrink and none can move its sum - every later term is smaller still)
        if (k >= 2 && 3.0f*s < (2.0f*fk + 2.0f)*(2.0f*fk + 3.0f) && fabs(a0) <= 0x1p-25f*fabs(r.A0) && fabs(a1) <= 0x1p-25f*fabs(r.A1) && fabs(a2) <= 0x1p-25f*fabs(r.A2)
            && fabs(b0) <= 0x1p-25f*fabs(r.B0) && fabs(b1) <= 0x1p-25f*fabs(r.B1) && fabs(b2) <= 0x1p-25f*fabs(r.B2)) break;
        r.A0 += a0; r.A1 += a1; r.A2 += a2;
        r.B0 += b0; r.B1 += b1; r.B2 += b2;
        p2 = p1; p1 = p0; p0 *= s;
        ca = -ca/((2.0f*fk + 2.0f)*(2.0f*fk + 3.0f)); cb = -cb/((2.0f*fk + 3.0f)*(2.0f*fk + 4.0f));
    }
    return r;
}
// the swing's rows S at (wy, wz) and their derivatives along wz (dA: the authored a) and along -wy (dB: the authored b)
static void dswing2(D wy, D wz, thread D *S, thread D *dA, thread D *dB)
{
    D s = dm(wy, wy) + dm(wz, wz); Ser q = swing_ab(s.x);
    D a = dchain(s, q.A0, q.A1), b = dchain(s, q.B0, q.B1), a1 = dchain(s, q.A1, q.A2), b1 = dchain(s, q.B1, q.B2);
    D yy = dm(wy, wy), zz = dm(wz, wz), yz = dm(wy, wz), c = dc(1) - dm(b, s), byz = dm(b, yz), awz = dm(a, wz), awy = dm(a, wy);
    S[0] = c; S[1] = awz; S[2] = -awy; S[3] = -awz; S[4] = c + dm(b, yy); S[5] = byz; S[6] = awy; S[7] = byz; S[8] = c + dm(b, zz);
    { D ds = 2.0f*wz, da = dm(a1, ds), db = dm(b1, ds), dcc = -(dm(db, s) + dm(b, ds)), daz = dm(da, wz) + a, day = dm(da, wy), dbyz = dm(db, yz) + dm(b, wy);
      dA[0] = dcc; dA[1] = daz; dA[2] = -day; dA[3] = -daz; dA[4] = dcc + dm(db, yy); dA[5] = dbyz; dA[6] = day; dA[7] = dbyz; dA[8] = dcc + dm(db, zz) + 2.0f*dm(b, wz); }
    { D ds = -2.0f*wy, da = dm(a1, ds), db = dm(b1, ds), dcc = -(dm(db, s) + dm(b, ds)), daz = dm(da, wz), day = dm(da, wy) - a, dbyz = dm(db, yz) - dm(b, wz);
      dB[0] = dcc; dB[1] = daz; dB[2] = -day; dB[3] = -daz; dB[4] = dcc + dm(db, yy) - 2.0f*dm(b, wy); dB[5] = dbyz; dB[6] = day; dB[7] = dbyz; dB[8] = dcc + dm(db, zz); }
}

// One node's displacement at a point (branch_skel + branch_disp with the chart sum given as Y) and its partials along the node's twelve
// skeleton coordinates. fr: the frame record; c: the skeleton coordinates; Y[k]: the chart sum (a dual). Out: fm (frame, 9), ft (its
// partials along the three angles before the s / s^2 seed, 27), seeds (s, s^2 values), disp (3), dt (3 d + i: d disp_i / d c_d)
struct PairOut { D fm[9]; D disp[3]; D dt[36]; };
static void pair_map(device const float *fr, int order, bool cl, thread const float *c, thread const D *Y, thread PairOut &o, thread D *ft, thread float *seeds)
{
#define RD(q) D(fr[(q)], fr[(q) + 1], fr[(q) + 2], fr[(q) + 3])
    const D s = RD(0), s2 = dm(s, s);
    D off[3], col[9];
    for (int k = 0; k < 3; ++k) off[k] = RD(4 + 4*k);
    for (int e = 0; e < 9; ++e) col[e] = RD(16 + 4*e);
    const D a = s*c[0] + s2*c[3], b = -(s*c[1] + s2*c[4]), t = s*c[2] + s2*c[5];
    const D ct = dchain(t, cos(t.x), -sin(t.x)), sn = dchain(t, sin(t.x), cos(t.x));
    D S[9], dSa[9], dSb[9];
    dswing2(b, a, S, dSa, dSb);
    D Rr[9], Dx[27];
    for (int i = 0; i < 3; ++i) {
        Rr[3*i] = S[i]; Rr[3*i + 1] = dm(S[3 + i], ct) + dm(S[6 + i], sn); Rr[3*i + 2] = dm(S[6 + i], ct) - dm(S[3 + i], sn);
        Dx[3*i] = dSa[i]; Dx[3*i + 1] = dm(dSa[3 + i], ct) + dm(dSa[6 + i], sn); Dx[3*i + 2] = dm(dSa[6 + i], ct) - dm(dSa[3 + i], sn);
        Dx[9 + 3*i] = dSb[i]; Dx[9 + 3*i + 1] = dm(dSb[3 + i], ct) + dm(dSb[6 + i], sn); Dx[9 + 3*i + 2] = dm(dSb[6 + i], ct) - dm(dSb[3 + i], sn);
        Dx[18 + 3*i] = dc(0); Dx[18 + 3*i + 1] = dm(S[6 + i], ct) - dm(S[3 + i], sn); Dx[18 + 3*i + 2] = -(dm(S[6 + i], sn) + dm(S[3 + i], ct));
    }
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        D acc = dc(0), t0 = dc(0), t1 = dc(0), t2 = dc(0);
        for (int k = 0; k < 3; ++k) { const D ck = col[3*k + i]; acc += dm(ck, Rr[3*k + j]); t0 += dm(ck, Dx[3*k + j]); t1 += dm(ck, Dx[9 + 3*k + j]); t2 += dm(ck, Dx[18 + 3*k + j]); }
        o.fm[3*i + j] = acc; ft[3*i + j] = t0; ft[9 + 3*i + j] = t1; ft[18 + 3*i + j] = t2;
    }
    seeds[0] = s.x; seeds[1] = s2.x;
    const D sb0 = cl ? s : dc(1), sb1 = cl ? s2 : s;
    D str[3], strt[6];
    for (int k = 0; k < 3; ++k) { str[k] = dexp(sb0*c[6 + k] + sb1*c[9 + k]); strt[k] = dm(str[k], sb0); strt[3 + k] = dm(str[k], sb1); }
    D del[3] = {dc(0), dc(0), dc(0)}, delt[18];
    for (int e = 0; e < 18; ++e) delt[e] = dc(0);
    for (int g = 0; g < order; ++g) {
        const int q = 52 + 48*g;
        const D sg = RD(q), qw = RD(q + 4), speed = RD(q + 44), sg2 = dm(sg, sg);
        D rg[9]; for (int e = 0; e < 9; ++e) rg[e] = RD(q + 8 + 4*e);
        const D ag = sg*c[0] + sg2*c[3], bg = -(sg*c[1] + sg2*c[4]);
        D Sg[9], dA[9], dB[9];
        dswing2(bg, ag, Sg, dA, dB);
        const D g0 = cl ? sg : dc(1), g1 = cl ? sg2 : sg, axial = dexp(g0*c[6] + g1*c[9]), wq = dm(qw, speed), aw = dm(axial, wq);
        for (int i = 0; i < 3; ++i) {
            D turned = dc(0), ta = dc(0), tb = dc(0);
            for (int k = 0; k < 3; ++k) { turned += dm(rg[3*i + k], Sg[k]); ta += dm(rg[3*i + k], dA[k]); tb += dm(rg[3*i + k], dB[k]); }
            del[i] += dm(dm(turned, axial) - rg[3*i], wq);
            delt[i] += dm(dm(ta, sg), aw); delt[3 + i] += dm(dm(tb, sg), aw); delt[6 + i] += dm(dm(ta, sg2), aw); delt[9 + i] += dm(dm(tb, sg2), aw);
            delt[12 + i] += dm(dm(turned, g0), aw); delt[15 + i] += dm(dm(turned, g1), aw);
        }
    }
    D def[3];
    for (int k = 0; k < 3; ++k) def[k] = dm(off[k], str[k]) + Y[k];
    for (int i = 0; i < 3; ++i) {
        D acc = del[i];
        for (int k = 0; k < 3; ++k) acc += dm(o.fm[3*i + k], def[k]) - dm(col[3*k + i], off[k]);
        o.disp[i] = acc;
        for (int d = 0; d < 6; ++d) {
            const int axis = d%3; const D seed = d < 3 ? s : s2;
            D tg = axis < 2 ? delt[3*(axis + (d >= 3 ? 2 : 0)) + i] : dc(0);
            for (int k = 0; k < 3; ++k) tg += dm(dm(ft[9*axis + 3*i + k], seed), def[k]);
            o.dt[3*d + i] = tg;
        }
        for (int d = 6; d < 12; ++d) {
            const int k = (d - 6)%3;
            D tg = k == 0 ? delt[3*(4 + (d >= 9 ? 1 : 0)) + i] : dc(0);
            tg += dm(o.fm[3*i + k], dm(off[k], strt[d - 6]));
            o.dt[3*d + i] = tg;
        }
    }
#undef RD
}

static inline float3x3 ld33(device const float *a) { return float3x3(float3(a[0], a[3], a[6]), float3(a[1], a[4], a[7]), float3(a[2], a[5], a[8])); }  // columns
static float3x3 left_jacobian(float3 ph)
{
    float th = length(ph);
    float3x3 P = float3x3(float3(0, ph.z, -ph.y), float3(-ph.z, 0, ph.x), float3(ph.y, -ph.x, 0));   // [ph]x (column constructor)
    float a, b;
    if (th < 0.1f) { float t2 = th*th; a = 0.5f - t2/24 + t2*t2/720; b = 1.0f/6 - t2/120 + t2*t2/5040; }
    else { float sh = sin(0.5f*th); a = 2*sh*sh/(th*th); b = (th - sin(th))/(th*th*th); }
    return float3x3(1.0f) + a*P + b*(P*P);
}
static float3x3 rot_exp(float3 ph)
{
    float th = length(ph);
    float3x3 P = float3x3(float3(0, ph.z, -ph.y), float3(-ph.z, 0, ph.x), float3(ph.y, -ph.x, 0));
    float a, b;
    if (th < 1e-3f) { a = 1 - th*th/6; b = 0.5f - th*th/24; } else { float sh = sin(0.5f*th); a = sin(th)/th; b = 2*sh*sh/(th*th); }
    return float3x3(1.0f) + a*P + b*(P*P);
}
// the runtime's frame_rot: R x + (exp(ph) - I) R x, continuous at ph = 0
static float3 frame_rot(float3x3 R, float3 ph, float3 x)
{
    float3 Rx = R*x; float th = length(ph); if (th < 1e-20f) return Rx;
    float3 k = ph/th, kx = cross(k, Rx); float sh = sin(0.5f*th);
    return Rx + (sin(th)*kx + (2*sh*sh)*cross(k, kx));
}
// -[v]x J  (columns)
static float3x3 crossJ(float3 v, float3x3 J) { float3x3 C = float3x3(float3(0, -v.z, v.y), float3(v.z, 0, -v.x), float3(-v.y, v.x, 0)); return C*J; }

// placement scratch (floats from IT_PL): Rf (9, row-major), Jl (9, row-major), per node R (9 row-major) t (3), then PT (N x 12 x nqt)
#define PL_RF 0
#define PL_JL 9
#define PL_NODE 18

// a pair's intermediates (device scratch IT_IM, 84 + 21 order duals a pair): fm 9 | ft 27 | str 3 | strt 6 | dt 36 | disp 3 | gauss order x 21
#define IM_FM 0
#define IM_FT 9
#define IM_STR 36
#define IM_STRT 39
#define IM_G 84
#define IM_DT 45
#define IM_DISP 81
static void pm_axis(device const float *fr, bool cl, thread const float *c, int axis, device D *o);
static void pm_gauss(device const float *fr, bool cl, thread const float *c, int g, device D *o);
static void pm_combine(device const float *fr, int order, int i, thread const D *Y, device D *o);
// ---------------------------------------------------------------------------------------------------------------- ev_place
struct AttachTG { float loc[9], dloc[6*9], ad[3], dad[36], fm[9]; };
// tangents == false (EV_X's placements): the node placements alone - the value-only map reads nothing else - not their tangents PT
static void place_body(device const int *MI, device const float *MF, device const uint *it, device const float *ST, device float *SC, uint lt, uint tpt, bool tangents)
{
    device const int *mh = MI + it[IT_MODEL];
    const int N = mh[MH_N], nb = mh[MH_NB], m = mh[MH_M], mode0 = mh[MH_MODE0], nqt = mh[MH_NQT], order = mh[MH_ORDER], FR = mh[MH_FR];
    device const float *q = ST + it[IT_Q];
    device const float *fr0 = ST + it[IT_FRAME];
    device float *pl = SC + it[IT_PL];
    device const int *par = MI + mh[MH_NPAR], *ncl = MI + mh[MH_NCL], *nsk = MI + mh[MH_NSK];
    device AttachTG *at = (device AttachTG *)(pl + PL_NODE + 12*N + long(N)*12*nqt);   // staging after PT
    device float *Ya = (device float *)(at + N);
    device float *RT = pl + PL_NODE;
    if (lt == 0) {
        float3 ph = float3(fr0[15], fr0[16], fr0[17]);
        if (mh[MH_FRAMED]) ph += float3(q[nb], q[nb + 1], q[nb + 2]);
        float3x3 R0 = float3x3(float3(fr0[0], fr0[3], fr0[6]), float3(fr0[1], fr0[4], fr0[7]), float3(fr0[2], fr0[5], fr0[8]));
        float3x3 Rf = rot_exp(ph)*R0, Jl = left_jacobian(ph);
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) { pl[PL_RF + 3*a + b] = Rf[b][a]; pl[PL_JL + 3*a + b] = Jl[b][a]; }
    }
    {   // the substep's start: q == q0 in the body coordinates (the host copies q0 = q there) - the damping's start strain is stored then
        device const float *q0 = ST + it[IT_Q0]; bool same = true;
        for (int j = int(lt); j < nb; j += int(tpt)) same = same && (q[j] == q0[j]);
        same = simd_all(same);
        if (lt == 0) SC[it[IT_EN] + 9*mh[MH_P]] = same ? 1.0f : 0.0f;
    }
    if (N == 1) { if (lt < 12) pl[PL_NODE + lt] = (lt%4 == 0 && lt < 9) ? 1.0f : 0.0f; return; }
    // the transported chart sums at the attach points: one simdgroup a (node, component)
    const uint sgi = lt/32, lane = lt%32, nsg = tpt/32;
    for (int r = int(sgi); r < 3*N; r += int(nsg)) {
        const int i = r/3; float acc = 0;
        if (par[i] >= 0) { device const float *ea = MF + mh[MH_NEA] + long(r)*m; for (int j = int(lane); j < m; j += 32) acc += ea[j]*q[mode0 + j]; }
        acc = simd_sum(acc); if (lane == 0) Ya[r] = acc;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (it[IT_PLIM] != 0) {
        // each child's map at its attach point split over the lanes as the front's pair maps are (one lane a frame partial, then one a
        // Gauss node, then one a component; scratch IT_PLIM, IMW duals a node), then a lane a child gathers it. (IT_PLIM 0, an older
        // host's table: one lane a child runs the whole map, pair_map.)
        device D *aim = (device D *)(SC + it[IT_PLIM]); const int IMW = 84 + 21*order;
        for (int t = int(lt); t < N*AXT; t += int(tpt)) { const int i = t/AXT, ax = t%AXT, pa = par[i]; if (pa < 0) continue;
            float c[12]; for (int s = 0; s < 12; ++s) c[s] = q_sk(q, nsk, 12*pa + s);
            for (int a2 = AXSPLIT ? ax : 0; a2 < (AXSPLIT ? ax + 1 : 3); ++a2) pm_axis(MF + mh[MH_NAFR] + long(i)*FR, ncl[pa] != 0, c, a2, aim + long(IMW)*i); }
        for (int t = int(lt); t < N*order; t += int(tpt)) { const int i = t/order, g = t%order, pa = par[i]; if (pa < 0) continue;
            float c[12]; for (int s = 0; s < 12; ++s) c[s] = q_sk(q, nsk, 12*pa + s);
            pm_gauss(MF + mh[MH_NAFR] + long(i)*FR, ncl[pa] != 0, c, g, aim + long(IMW)*i + IM_G + 21*g); }
        threadgroup_barrier(mem_flags::mem_device);
        for (int t = int(lt); t < 3*N; t += int(tpt)) { const int i = t/3, k = t%3; if (par[i] < 0) continue;
            D Y[3] = {dc(Ya[3*i]), dc(Ya[3*i + 1]), dc(Ya[3*i + 2])};
            pm_combine(MF + mh[MH_NAFR] + long(i)*FR, order, k, Y, aim + long(IMW)*i); }
        threadgroup_barrier(mem_flags::mem_device);
    }
    for (int i = int(lt); i < N; i += int(tpt)) {
        const int pa = par[i]; if (pa < 0) continue;
        PairOut o; D ft[27]; float seeds[2];
        if (it[IT_PLIM] != 0) {
            device const D *a = (device const D *)(SC + it[IT_PLIM]) + long(84 + 21*order)*i; const float s0 = MF[mh[MH_NAFR] + long(i)*FR];
            for (int e = 0; e < 9; ++e) o.fm[e] = a[IM_FM + e]; for (int e = 0; e < 27; ++e) ft[e] = a[IM_FT + e];
            for (int e = 0; e < 3; ++e) o.disp[e] = a[IM_DISP + e]; for (int e = 0; e < 36; ++e) o.dt[e] = a[IM_DT + e];
            seeds[0] = s0; seeds[1] = s0*s0;
        } else {
            float c[12]; for (int s = 0; s < 12; ++s) c[s] = q_sk(q, nsk, 12*pa + s);
            D Y[3] = {dc(Ya[3*i]), dc(Ya[3*i + 1]), dc(Ya[3*i + 2])};
            pair_map(MF + mh[MH_NAFR] + long(i)*FR, order, ncl[pa] != 0, c, Y, o, ft, seeds);
        }
        device const float *acol = MF + mh[MH_NACOL] + 9*i;
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) { float v = 0; for (int k = 0; k < 3; ++k) v += o.fm[3*a + k].x*acol[3*k + b]; at[i].loc[3*a + b] = v; }
        for (int d = 0; d < 6; ++d) { const int axis = d%3; const float sd = seeds[d < 3 ? 0 : 1];
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) { float v = 0; for (int k = 0; k < 3; ++k) v += ft[9*axis + 3*a + k].x*sd*acol[3*k + b]; at[i].dloc[9*d + 3*a + b] = v; } }
        for (int a = 0; a < 3; ++a) { at[i].ad[a] = o.disp[a].x; for (int d = 0; d < 12; ++d) at[i].dad[3*d + a] = o.dt[3*d + a].x; }
        for (int e = 0; e < 9; ++e) at[i].fm[e] = o.fm[e].x;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (lt == 0) {
        for (int i = 0; i < N; ++i) {
            device float *o = RT + 12*i; const int pa = par[i];
            if (pa < 0) { for (int e = 0; e < 12; ++e) o[e] = (e < 9 && e%4 == 0) ? 1.0f : 0.0f; continue; }
            device float *pp = RT + 12*pa; device const float *A = MF + mh[MH_NA] + 3*i;
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) { float v = 0; for (int k = 0; k < 3; ++k) v += pp[3*a + k]*at[i].loc[3*k + b]; o[3*a + b] = v; }
            for (int a = 0; a < 3; ++a) { float v = pp[9 + a]; for (int k = 0; k < 3; ++k) v += pp[3*a + k]*(A[k] + at[i].ad[k]) - o[3*a + k]*A[k]; o[9 + a] = v; }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    // tangents: one thread a column, down the tree (a node's parent is earlier)
    device float *PT = pl + PL_NODE + 12*N;
    for (int j = int(lt); j < (tangents ? nqt : 0); j += int(tpt)) {
        for (int i = 0; i < N; ++i) {
            const int pa = par[i]; if (pa < 0) continue;
            device const float *A = MF + mh[MH_NA] + 3*i; device float *pp = RT + 12*pa;
            float dRp[9], dtp[3];
            for (int e = 0; e < 9; ++e) dRp[e] = PT[(long(pa)*12 + e)*nqt + j];
            for (int e = 0; e < 3; ++e) dtp[e] = PT[(long(pa)*12 + 9 + e)*nqt + j];
            const int s = sk_slot(nsk, pa, j), mm = j - mode0;
            const bool sk = s >= 0;
            float dloc[9], dad[3];
            for (int e = 0; e < 9; ++e) dloc[e] = (sk && s < 6) ? at[i].dloc[9*s + e] : 0.0f;
            for (int a = 0; a < 3; ++a) dad[a] = sk ? at[i].dad[3*s + a] : 0.0f;
            if (mm >= 0 && mm < m) { device const float *ea = MF + mh[MH_NEA] + long(3*i)*m + mm;
                const float e0 = ea[0], e1 = ea[m], e2 = ea[2*m];
                for (int a = 0; a < 3; ++a) dad[a] += at[i].fm[3*a]*e0 + at[i].fm[3*a + 1]*e1 + at[i].fm[3*a + 2]*e2; }
            float dR[9];
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) { float v = 0; for (int k = 0; k < 3; ++k) v += dRp[3*a + k]*at[i].loc[3*k + b] + pp[3*a + k]*dloc[3*k + b]; dR[3*a + b] = v; }
            for (int a = 0; a < 3; ++a) { float v = dtp[a]; for (int k = 0; k < 3; ++k) v += dRp[3*a + k]*(A[k] + at[i].ad[k]) + pp[3*a + k]*dad[k] - dR[3*a + k]*A[k];
                PT[(long(i)*12 + 9 + a)*nqt + j] = v; }
            for (int e = 0; e < 9; ++e) PT[(long(i)*12 + e)*nqt + j] = dR[e];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------- ev_point
// One simdgroup a point (cubature or listed); work: (instance, point). The pair map is split over lanes: per pair one lane the frame and
// stretch (pm_main), one lane each Gauss node of the centreline (pm_gauss), one lane each displacement component (pm_combine), then one
// lane each skeleton column of the pair's record. Listed points (p >= P) write PTS: per listed point x (3) then Jx (3 x nqt); anchors
// (lanc[l] >= 0) also, after the body's L entries, F (9, world) then dF/dq (9 x nqt) at entry lanc[l]. Cubature points also write their
// world x to OUT + IT_XC. xonly != 0: x alone (no Jacobian rows, no material): the placement of contact samples before detection.
#define GMAX 6        // Gauss order at most
#define RDF(q) D(fr[(q)], fr[(q) + 1], fr[(q) + 2], fr[(q) + 3])


// the swing's first row S e0 and its derivatives along wz (dA) and -wy (dB): all a Gauss node reads (map.c hswing_row0 / dswing_row0_ab)
static void swing_row0(D wy, D wz, thread D *S0, thread D *dA0, thread D *dB0)
{
    D s = dm(wy, wy) + dm(wz, wz); Ser q = swing_ab(s.x);
    D a = dchain(s, q.A0, q.A1), b = dchain(s, q.B0, q.B1), a1 = dchain(s, q.A1, q.A2), b1 = dchain(s, q.B1, q.B2);
    S0[0] = dc(1) - dm(b, s); S0[1] = dm(a, wz); S0[2] = -dm(a, wy);
    { D ds = 2.0f*wz, da = dm(a1, ds), db = dm(b1, ds); dA0[0] = -(dm(db, s) + dm(b, ds)); dA0[1] = dm(da, wz) + a; dA0[2] = -dm(da, wy); }
    { D ds = -2.0f*wy, da = dm(a1, ds), db = dm(b1, ds); dB0[0] = -(dm(db, s) + dm(b, ds)); dB0[1] = dm(da, wz); dB0[2] = -(dm(da, wy) - a); }
}
// the full swing S and its derivative along one direction: dir 0 along wz (authored a), 1 along -wy (authored b)
static void swing_dir(D wy, D wz, int dir, thread const Ser &q, thread D *S, thread D *dS)
{
    D s = dm(wy, wy) + dm(wz, wz);
    D a = dchain(s, q.A0, q.A1), b = dchain(s, q.B0, q.B1), a1 = dchain(s, q.A1, q.A2), b1 = dchain(s, q.B1, q.B2);
    D yy = dm(wy, wy), zz = dm(wz, wz), yz = dm(wy, wz), c = dc(1) - dm(b, s), byz = dm(b, yz), awz = dm(a, wz), awy = dm(a, wy);
    S[0] = c; S[1] = awz; S[2] = -awy; S[3] = -awz; S[4] = c + dm(b, yy); S[5] = byz; S[6] = awy; S[7] = byz; S[8] = c + dm(b, zz);
    if (dir == 0) { D ds = 2.0f*wz, da = dm(a1, ds), db = dm(b1, ds), dcc = -(dm(db, s) + dm(b, ds)), daz = dm(da, wz) + a, day = dm(da, wy), dbyz = dm(db, yz) + dm(b, wy);
      dS[0] = dcc; dS[1] = daz; dS[2] = -day; dS[3] = -daz; dS[4] = dcc + dm(db, yy); dS[5] = dbyz; dS[6] = day; dS[7] = dbyz; dS[8] = dcc + dm(db, zz) + 2.0f*dm(b, wz); }
    else { D ds = -2.0f*wy, da = dm(a1, ds), db = dm(b1, ds), dcc = -(dm(db, s) + dm(b, ds)), daz = dm(da, wz), day = dm(da, wy) - a, dbyz = dm(db, yz) - dm(b, wz);
      dS[0] = dcc; dS[1] = daz; dS[2] = -day; dS[3] = -daz; dS[4] = dcc + dm(db, yy) - 2.0f*dm(b, wy); dS[5] = dbyz; dS[6] = day; dS[7] = dbyz; dS[8] = dcc + dm(db, zz); }
}
// the frame's partial along one angle (axis 0: a, also the frame itself; 1: b; 2: the twist, also the stretch): one lane a task, no
// rotation arrays beyond the swing's rows (register pressure sets how many simdgroups are resident)
static void pm_axis(device const float *fr, bool cl, thread const float *c, int axis, device D *o)
{
    const D s = RDF(0), s2 = dm(s, s);
    const D a = s*c[0] + s2*c[3], b = -(s*c[1] + s2*c[4]), t = s*c[2] + s2*c[5];
    const D ct = dchain(t, cos(t.x), -sin(t.x)), sn = dchain(t, sin(t.x), cos(t.x));
    const Ser ser = swing_ab(b.x*b.x + a.x*a.x);
    D S[9], dS[9];
    swing_dir(b, a, axis == 1 ? 1 : 0, ser, S, dS);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        D acc = dc(0), t0 = dc(0);
        for (int k = 0; k < 3; ++k) {
            const D ck = RDF(16 + 4*(3*k + i));
            D r, d;
            if (j == 0) { r = S[k]; d = axis < 2 ? dS[k] : dc(0); }
            else if (j == 1) { r = dm(S[3 + k], ct) + dm(S[6 + k], sn); d = axis < 2 ? dm(dS[3 + k], ct) + dm(dS[6 + k], sn) : dm(S[6 + k], ct) - dm(S[3 + k], sn); }
            else { r = dm(S[6 + k], ct) - dm(S[3 + k], sn); d = axis < 2 ? dm(dS[6 + k], ct) - dm(dS[3 + k], sn) : -(dm(S[6 + k], sn) + dm(S[3 + k], ct)); }
            acc += dm(ck, r); t0 += dm(ck, d);
        }
        if (axis == 0) o[IM_FM + 3*i + j] = acc;
        o[IM_FT + 9*axis + 3*i + j] = t0;
    }
    if (axis == 2) {
        const D sb0 = cl ? s : dc(1), sb1 = cl ? s2 : s;
        for (int k = 0; k < 3; ++k) { const D st = dexp(sb0*c[6 + k] + sb1*c[9 + k]); o[IM_STR + k] = st; o[IM_STRT + k] = dm(st, sb0); o[IM_STRT + 3 + k] = dm(st, sb1); }
    }
}
static void pm_gauss(device const float *fr, bool cl, thread const float *c, int g, device D *o)
{
    const int q = 52 + 48*g;
    const D sg = RDF(q), qw = RDF(q + 4), speed = RDF(q + 44), sg2 = dm(sg, sg);
#define rg(e) RDF(q + 8 + 4*(e))
    const D ag = sg*c[0] + sg2*c[3], bg = -(sg*c[1] + sg2*c[4]);
    D Sg[3], dA[3], dB[3];
    swing_row0(bg, ag, Sg, dA, dB);
    const D g0 = cl ? sg : dc(1), g1 = cl ? sg2 : sg, axial = dexp(g0*c[6] + g1*c[9]), wq = dm(qw, speed), aw = dm(axial, wq);
    for (int i = 0; i < 3; ++i) {
        D turned = dc(0), ta = dc(0), tb = dc(0);
        for (int k = 0; k < 3; ++k) { const D r = rg(3*i + k); turned += dm(r, Sg[k]); ta += dm(r, dA[k]); tb += dm(r, dB[k]); }
        o[i] = dm(dm(turned, axial) - rg(3*i), wq);
        o[3 + i] = dm(dm(ta, sg), aw); o[6 + i] = dm(dm(tb, sg), aw); o[9 + i] = dm(dm(ta, sg2), aw); o[12 + i] = dm(dm(tb, sg2), aw);
        o[15 + i] = dm(dm(turned, g0), aw); o[18 + i] = dm(dm(turned, g1), aw);
    }
}
#undef rg
// component i of the displacement and its twelve skeleton partials
static void pm_combine(device const float *fr, int order, int i, thread const D *Y, device D *o)
{
    const D s = RDF(0), s2 = dm(s, s);
    D off[3]; for (int k = 0; k < 3; ++k) off[k] = RDF(4 + 4*k);
    D del = dc(0), delt[6] = {dc(0), dc(0), dc(0), dc(0), dc(0), dc(0)};
    for (int g = 0; g < order; ++g) { device const D *gp = o + IM_G + 21*g; del += gp[i]; for (int r = 0; r < 6; ++r) delt[r] += gp[3 + 3*r + i]; }
    D def[3]; for (int k = 0; k < 3; ++k) def[k] = dm(off[k], o[IM_STR + k]) + Y[k];
    D acc = del;
    for (int k = 0; k < 3; ++k) acc += dm(o[IM_FM + 3*i + k], def[k]) - dm(RDF(16 + 4*(3*k + i)), off[k]);
    o[IM_DISP + i] = acc;
    for (int d = 0; d < 6; ++d) {
        const int axis = d%3; const D seed = d < 3 ? s : s2;
        D tg = axis < 2 ? delt[axis + (d >= 3 ? 2 : 0)] : dc(0);
        for (int k = 0; k < 3; ++k) tg += dm(dm(o[IM_FT + 9*axis + 3*i + k], seed), def[k]);
        o[IM_DT + 3*d + i] = tg;
    }
    for (int d = 6; d < 12; ++d) {
        const int k = (d - 6)%3;
        D tg = k == 0 ? delt[4 + (d >= 9 ? 1 : 0)] : dc(0);
        tg += dm(o[IM_FM + 3*i + k], dm(off[k], o[IM_STRT + d - 6]));
        o[IM_DT + 3*d + i] = tg;
    }
}


// ---------------------------------------------------------------------------------------------------------------- pair sources
// Static map contributions, shared by cubature samples and material probes.
struct PairSrc {
    device const int *nodes;
    device const float *weights, *frames, *frameValues, *modes;
    int frameWords, modeCount;
};

static inline PairSrc pair_src(device const int *MI, device const float *MF, device const int *mh) {
    return {MI + mh[MH_PNODE], MF + mh[MH_PW], MF + mh[MH_PFR], MF + mh[MH_PFRV],
            MF + mh[MH_PEY], mh[MH_FR], mh[MH_M]};
}
static inline int pair_node(thread const PairSrc &s, int e) { return s.nodes[e]; }
static inline device const float *pair_w(thread const PairSrc &s, int e) { return s.weights + 4*e; }
static inline device const float *pair_fr(thread const PairSrc &s, int e) { return s.frames + long(e)*s.frameWords; }
static inline device const float *pair_ey(thread const PairSrc &s, int e) { return s.modes + long(e)*12*s.modeCount; }

// ---------------------------------------------------------------------------------------------------------------- value-only map
// A material point's body position alone (no derivatives): the old host's positions list. Per pair: the frame and stretch at the
// point's skeleton parameter, the centreline's Gauss sum, the chart sum's value (3 dots of the operator's first rows), then the blend.
// (in three parts, so a simdgroup can share one point's map with the same arithmetic: the chart sum's value row k, a Gauss node's term of
// the centreline, then the frame, stretch and blend of a pair given those)
#define FV(k) frc[(k)/4]
#define XV_REC(e) device const float *frc = ps.frameValues + long(e)*(ps.frameWords/4)
static inline float xv_chart(thread const PairSrc &ps, int e, int k, device const float *q, int mode0, int m)
{
    device const float *r = pair_ey(ps, e) + long(k)*m; float acc = 0; for (int j = 0; j < m; ++j) acc += r[j]*q[mode0 + j]; return acc;
}
static inline float3 xv_gauss(thread const PairSrc &ps, int e, int g, device const float *q, device const int *nsk, device const int *ncl)
{
    XV_REC(e); const int i = pair_node(ps, e); const bool cl = ncl[i] != 0;
    const float c0 = q_sk(q, nsk, 12*i), c1 = q_sk(q, nsk, 12*i + 1), c3 = q_sk(q, nsk, 12*i + 3), c4 = q_sk(q, nsk, 12*i + 4), c6 = q_sk(q, nsk, 12*i + 6), c9 = q_sk(q, nsk, 12*i + 9);
    const int o = 52 + 48*g; const float sg = FV(o), qw = FV(o + 4), speed = FV(o + 44), sg2 = sg*sg;
    const float ag = sg*c0 + sg2*c3, bg = -(sg*c1 + sg2*c4), ss = bg*bg + ag*ag; const Ser qs = swing_ab(ss);
    const float S0[3] = {1 - qs.B0*ss, qs.A0*ag, -qs.A0*bg};
    const float axial = exp((cl ? sg : 1.0f)*c6 + (cl ? sg2 : sg)*c9), wq = qw*speed;
    float3 t; for (int ii = 0; ii < 3; ++ii) { float turned = 0; for (int k = 0; k < 3; ++k) turned += FV(o + 8 + 4*(3*ii + k))*S0[k]; t[ii] = (turned*axial - FV(o + 8 + 4*(3*ii)))*wq; }
    return t;
}
// a pair's weighted contribution w (R (disp + X) + t - X), given its chart sum Y and its centreline sum del
static inline float3 xv_pair(thread const PairSrc &ps, int e, float3 X, thread const float *Y, float3 del, device const float *q, device const int *nsk,
                             device const int *ncl, device const float *pl)
{
    XV_REC(e); const int i = pair_node(ps, e); device const float *pw = pair_w(ps, e); const bool cl = ncl[i] != 0;
    float c[12]; for (int k = 0; k < 12; ++k) c[k] = q_sk(q, nsk, 12*i + k);
    const float s = FV(0), s2 = s*s;
    const float wa = s*c[0] + s2*c[3], wb = -(s*c[1] + s2*c[4]), tw = s*c[2] + s2*c[5], ct = cos(tw), st = sin(tw);
    // swing at (wy, wz) = (wb, wa)
    float S[9];
    { const float ss = wb*wb + wa*wa; const Ser qs = swing_ab(ss); const float A = qs.A0, B = qs.B0, cc = 1 - B*ss;
      S[0] = cc; S[1] = A*wa; S[2] = -A*wb; S[3] = -A*wa; S[4] = cc + B*wb*wb; S[5] = B*wb*wa; S[6] = A*wb; S[7] = B*wb*wa; S[8] = cc + B*wa*wa; }
    float Rr[9];
    for (int ii = 0; ii < 3; ++ii) { Rr[3*ii] = S[ii]; Rr[3*ii + 1] = S[3 + ii]*ct + S[6 + ii]*st; Rr[3*ii + 2] = S[6 + ii]*ct - S[3 + ii]*st; }
    const float sb0 = cl ? s : 1.0f, sb1 = cl ? s2 : s;
    float def[3], off[3];
    for (int k = 0; k < 3; ++k) { off[k] = FV(4 + 4*k); def[k] = off[k]*exp(sb0*c[6 + k] + sb1*c[9 + k]) + Y[k]; }
    float3 disp;
    for (int ii = 0; ii < 3; ++ii) {
        float v = del[ii];
        for (int k = 0; k < 3; ++k) { float fmk = 0; for (int kk = 0; kk < 3; ++kk) fmk += FV(16 + 4*(3*kk + ii))*Rr[3*kk + k]; v += fmk*def[k] - FV(16 + 4*(3*k + ii))*off[k]; }
        disp[ii] = v;
    }
    device const float *Rt = pl + PL_NODE + 12*i;
    float3 full; for (int aa = 0; aa < 3; ++aa) { float v = Rt[9 + aa] - X[aa]; for (int k = 0; k < 3; ++k) v += Rt[3*aa + k]*(disp[k] + X[k]); full[aa] = v; }
    return pw[0]*full;
}
#undef XV_REC
#undef FV
// A material point's body position alone (no derivatives): the old host's positions list. Per pair: the chart sum's value (3 dots of the
// operator's first rows), the centreline's Gauss sum (its terms added in node order), then the frame, stretch and blend.
static float3 x_value(thread const PairSrc &ps, int pf, int np, float3 X, device const float *q, device const int *nsk, device const int *ncl,
                      device const float *pl, int mode0, int m, int order)
{
    float3 tot = float3(0);
    for (int a = 0; a < np; ++a) {
        const int e = pf + a;
        float Y[3]; for (int k = 0; k < 3; ++k) Y[k] = xv_chart(ps, e, k, q, mode0, m);
        float3 del = float3(0); for (int g = 0; g < order; ++g) del += xv_gauss(ps, e, g, q, nsk, ncl);
        tot += xv_pair(ps, e, X, Y, del, q, nsk, ncl, pl);
    }
    return X + tot;
}


// a listed point's (or a contact sample's) world x by the value-only map - one function, contraction off, for both of its callers
static inline float3 x_world_of(float3 xb, device const float *fr0, float3 ph, float3 tau, float3x3 R0)
{
    float3 Rx = R0*xb; const float th = length(ph);
    if (th >= 1e-20f) { const float3 k = ph/th, kx = cross(k, Rx); const float sh = sin(0.5f*th); Rx = Rx + (sin(th)*kx + (2*sh*sh)*cross(k, kx)); }
    return float3(fr0[9], fr0[10], fr0[11]) + float3(fr0[12], fr0[13], fr0[14]) + tau + Rx;
}
static float3 x_world_value(thread const PairSrc &ps, int pf, int np, float3 X, device const float *q, device const int *nsk, device const int *ncl,
                            device const float *pl, int mode0, int m, int order, device const float *fr0, float3 ph, float3 tau, float3x3 R0)
{
    const float3 xb = x_value(ps, pf, np, X, q, nsk, ncl, pl, mode0, m, order);
    return x_world_of(xb, fr0, ph, tau, R0);
}

// The front of a pass, one dispatch: work (instance, point) entries are a pair map of a point (one simdgroup); (instance, ~0) the
// instance's placements (place_body). A pair map's output in IM (device): fm 9 | ft 27 | str 3 | strt 6 | dt 36 | disp 3 | Gauss parts
static inline void front_body(device const int *MI, device const float *MF, device const uint *IT, device const float *ST, device float *SC, device const uint2 *work, device const float *G, device const uint *ACT, uint tg, uint lt, uint tpt, threadgroup float *Yv)
{
    const uint2 wk = work[tg];
    device const uint *it = IT + wk.x*IT_WORDS;
    if (GATED(it)) return;
#if !(SKIP & 16)
    if (wk.y >= 0xfffffffeu) { place_body(MI, MF, it, ST, SC, lt, tpt, wk.y == 0xffffffffu); return; }   // (~1: EV_X's, no tangents)
#else
    if (wk.y >= 0xfffffffeu) return;
#endif
    // Each group handles a consecutive run of map contributions.
    device const int *mh = MI + it[IT_MODEL];
    const int m = mh[MH_M], mode0 = mh[MH_MODE0], order = mh[MH_ORDER];
    device const float *q = ST + it[IT_Q];
    device const int *pair0 = MI + mh[MH_PAIR0], *ncl = MI + mh[MH_NCL], *nsk = MI + mh[MH_NSK];
    const PairSrc ps = pair_src(MI, MF, mh);
    // The CPU prepares the group size when loading the asset.
    const int ppc = int(it[IT_FPPC]);
    const int end = pair0[mh[MH_P] + mh[MH_L]], pf = int(wk.y);
    const int np = min(ppc, end - pf);
    if (np <= 0) return;
    const int IMW = 84 + 21*order;
    device D *im = (device D *)(SC + it[IT_IM]) + long(pf)*IMW;
    const uint lane = lt;
    // 1. the chart sums Y(a, k): one lane a row
    for (int r = int(lane); r < ((SKIP & 8) ? 0 : 12*np); r += 32) {
        device const float *ey = pair_ey(ps, pf + r/12) + (r%12)*m; device const float *qm = q + mode0;
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0; int j = 0;
        for (; j + 3 < m; j += 4) { a0 += ey[j]*qm[j]; a1 += ey[j + 1]*qm[j + 1]; a2 += ey[j + 2]*qm[j + 2]; a3 += ey[j + 3]*qm[j + 3]; }
        for (; j < m; ++j) a0 += ey[j]*qm[j];
        Yv[r] = (a0 + a1) + (a2 + a3);
    }
    // 2. the pairs' maps: the frame's angle partials (and the stretch), then each Gauss node - one task kind a pass over the lanes, so
    // a simdgroup runs one branch at a time with its lanes full (the stage is issue-bound: a branch costs its length whatever lanes it uses)
    for (int t = int(lane); t < ((SKIP & (1 | 32)) ? 0 : np*AXT); t += 32) {
        const int sl = t/AXT, task = t%AXT, e = pf + sl, i = pair_node(ps, e);
        float c[12]; for (int s = 0; s < 12; ++s) c[s] = q_sk(q, nsk, 12*i + s);
        for (int ax = AXSPLIT ? task : 0; ax < (AXSPLIT ? task + 1 : 3); ++ax) pm_axis(pair_fr(ps, e), ncl[i] != 0, c, ax, im + IMW*sl);
    }
    for (int t = int(lane); t < ((SKIP & (1 | 64)) ? 0 : np*order); t += 32) {
        const int sl = t/order, g = t%order, e = pf + sl, i = pair_node(ps, e);
        float c[12]; for (int s = 0; s < 12; ++s) c[s] = q_sk(q, nsk, 12*i + s);
        pm_gauss(pair_fr(ps, e), ncl[i] != 0, c, g, im + IMW*sl + IM_G + 21*g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (int t = int(lane); t < 3*np; t += 32) {
        const int sl = t/3, i = t%3, e = pf + sl; threadgroup const float *y = Yv + 12*sl;
        D Y[3]; for (int k = 0; k < 3; ++k) Y[k] = D(y[k], y[3 + k], y[6 + k], y[9 + k]);
        pm_combine(pair_fr(ps, e), order, i, Y, im + IMW*sl);
    }
}


static inline float visc_entry(threadgroup const float *sh, int e)
{
    const int r = e/9, cc = e%9, a = r/3, b = r%3, c2 = cc/3, e2 = cc%3; const float vm = sh[174], vl = sh[175], wt = sh[176]; float acc2 = 0;
    for (int kk = 0; kk < 3; ++kk) { const float de = ((b == e2 ? sh[3 + 3*c2 + kk] : 0.0f) + (kk == e2 ? sh[3 + 3*c2 + b] : 0.0f))*0.5f;
        acc2 += sh[3 + 3*a + kk]*(2*vm*de + (kk == b ? vl*sh[3 + 3*c2 + e2] : 0.0f)); }
    return wt*acc2;
}
// value-only positions, a lane a point: bit 30 - the contact samples (listed 0 .. nsamp), bit 29 - every point (x alone: the cubature
// points' xc, the listed points' and the slots' PTS x); the chunk's first point in the low bits. Its callers: ev_point (bit 30 within a
// pass) and ev_xval (EV_X, bit 29), a kernel of this path alone - in ev_point these lanes ran with the point's registers and threadgroup
// memory, so few groups were resident
static inline void xval_body(device const int *MI, device const float *MF, device const uint *it, device const int *mh, device const float *ST, device const float *SC,
                             uint wy, device float *PTS, device float *OUT, uint lt)
{
    const int P = mh[MH_P], nqt = mh[MH_NQT], m = mh[MH_M], order = mh[MH_ORDER];
    const PairSrc ps = pair_src(MI, MF, mh);
    const int p = int(wy) + int(lt);
    if (p >= P + mh[MH_L]) return;
    const int pf = MI[mh[MH_PAIR0] + p], np = MI[mh[MH_PAIR0] + p + 1] - pf;
    const float3 X = float3(MF[mh[MH_X] + 3*p], MF[mh[MH_X] + 3*p + 1], MF[mh[MH_X] + 3*p + 2]);
    device const float *q = ST + it[IT_Q], *fr0 = ST + it[IT_FRAME], *pl = SC + it[IT_PL];
    const int nb2 = mh[MH_NB];
    float3 ph = float3(fr0[15], fr0[16], fr0[17]), tau = float3(0);
    if (mh[MH_FRAMED]) { ph += float3(q[nb2], q[nb2 + 1], q[nb2 + 2]); tau = float3(q[nb2 + 3], q[nb2 + 4], q[nb2 + 5]); }
    const float3x3 R0 = float3x3(float3(fr0[0], fr0[3], fr0[6]), float3(fr0[1], fr0[4], fr0[7]), float3(fr0[2], fr0[5], fr0[8]));
    const float3 xw = x_world_value(ps, pf, np, X, q, MI + mh[MH_NSK], MI + mh[MH_NCL], pl, mh[MH_MODE0], m, order, fr0, ph, tau, R0);
    device float *o = p < P ? OUT + it[IT_XC] + 3*p : PTS + long(p - P)*(3 + 3*nqt);
    o[0] = xw.x; o[1] = xw.y; o[2] = xw.z;
}
static inline void point_body(device const int *MI, device const float *MF, device const uint *IT, device const float *ST, device float *SC, device const uint2 *work, device const float *IN, device float *PTS, constant uint &mode, device float *OUT, constant uint &maxp, threadgroup float *tgm, device const float *G, device const uint *ACT, device float *STW, uint tg, uint lt)
{
    const uint2 wk = work[tg];
    device const uint *it = IT + wk.x*IT_WORDS;
    if (GATED(it)) return;
    device const int *mh = MI + it[IT_MODEL];
    const int P = mh[MH_P], N = mh[MH_N], nb = mh[MH_NB], m = mh[MH_M], mode0 = mh[MH_MODE0], nqt = mh[MH_NQT], order = mh[MH_ORDER];
    const int p = int(wk.y);
    const bool listed = p >= P;
    const PairSrc ps = pair_src(MI, MF, mh);
    const uint terms = it[IT_TERMS]; const float tau_h = as_type<float>(it[IT_TAUH]);
    device const float *q = ST + it[IT_Q];
    device const float *fr0 = ST + it[IT_FRAME];
    device const float *pl = SC + it[IT_PL];
    device const int *pair0 = MI + mh[MH_PAIR0], *nsk = MI + mh[MH_NSK], *par = MI + mh[MH_NPAR];
    const int pf = pair0[p], np = pair0[p + 1] - pf;
    device const float *Xp = MF + mh[MH_X] + 3*p;
    // threadgroup memory, sized by the host for the largest pair count maxp: sh 192 | rem 96 | Yv 12 maxp | cf 52 maxp | yv 36 maxp
    threadgroup float *sh = tgm;          // x 3 | F 9 | P 9 | C 81 (21..101) | rx 3 (102) | W 105 | Ein 106 | JF dq 9 (107) | G9 9 (120) | mu kk sA w (130) | nrem (134)
    threadgroup float *rem = tgm + 192;   // the PSD projection's removed parts: 9 x (e 9, w lam)
    threadgroup float *Yv = tgm + 288;    // the chart sums, 12 a pair
    threadgroup float *cf = Yv + 12*maxp; // a pair's column coefficients: wG 36 | u 12 | wh 4
    threadgroup float *yv = cf + 52*maxp; // scratch for the probe's value-only map
    const int IMW = 84 + 21*order;
    device const D *im = (device const D *)(SC + it[IT_IM]) + long(pf)*IMW;
    const uint lane = lt;
    // 1. each pair's column coefficients (placement applied): wG = w R fm (9 duals), u = wh (disp + X) (3 duals), wh
    // (13 tasks a pair over the lanes: the nine wG, the three u, wh)
    for (int t = int(lane); t < ((SKIP & 512) ? 0 : 13*np); t += 32) {
        const int a = t/13, task = t%13, e = pf + a, i = pair_node(ps, e); device const D *o = im + IMW*a; threadgroup float *Cf = cf + 52*a;
        device const float *pw = pair_w(ps, e); const D wh = D(pw[0], pw[1], pw[2], pw[3]);
        device const float *Rt = pl + PL_NODE + 12*i;
        if (task < 9) { const int aa = task/3, k = task%3; D g = dc(0); for (int b = 0; b < 3; ++b) g += Rt[3*aa + b]*o[IM_FM + 3*b + k]; g = dm(wh, g);
            for (int t2 = 0; t2 < 4; ++t2) Cf[4*(3*aa + k) + t2] = g[t2]; }
        else if (task < 12) { const int k = task - 9; D u = dm(wh, o[IM_DISP + k] + D(Xp[k], float(k == 0), float(k == 1), float(k == 2))); for (int t2 = 0; t2 < 4; ++t2) Cf[36 + 4*k + t2] = u[t2]; }
        else for (int t2 = 0; t2 < 4; ++t2) Cf[48 + t2] = wh[t2];
    }
    // x and F: x = X + sum w (R (disp + X) + t - X), F its X-derivative
    if (lane < 12) {
        float v = lane < 3 ? Xp[lane] : ((lane - 3)%4 == 0 ? 1.0f : 0.0f); const int a = lane < 3 ? int(lane) : int(lane - 3)/3, qq = lane < 3 ? -1 : int(lane - 3)%3;
        for (int pa = 0; pa < ((SKIP & 1024) ? 0 : np); ++pa) {
            const int e = pf + pa, i = pair_node(ps, e); device const D *o = im + IMW*pa; device const float *pw = pair_w(ps, e); const D wh = D(pw[0], pw[1], pw[2], pw[3]);
            device const float *Rt = pl + PL_NODE + 12*i;
            D full = D(Rt[9 + a] - Xp[a], -float(a == 0), -float(a == 1), -float(a == 2));
            for (int k = 0; k < 3; ++k) full += Rt[3*a + k]*(o[IM_DISP + k] + D(Xp[k], float(k == 0), float(k == 1), float(k == 2)));
            const D w2 = dm(wh, full); v += qq < 0 ? w2.x : w2[1 + qq];
        }
        sh[lane] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 3. the frame
    float3x3 Rf = ld33(pl + PL_RF), Jl = ld33(pl + PL_JL);
    float3 ph = float3(fr0[15], fr0[16], fr0[17]), tau = float3(0);
    if (mh[MH_FRAMED]) { ph += float3(q[nb], q[nb + 1], q[nb + 2]); tau = float3(q[nb + 3], q[nb + 4], q[nb + 5]); }
    float3x3 R0 = float3x3(float3(fr0[0], fr0[3], fr0[6]), float3(fr0[1], fr0[4], fr0[7]), float3(fr0[2], fr0[5], fr0[8]));
    const float3 xb = float3(sh[0], sh[1], sh[2]), rb = frame_rot(R0, ph, xb), tlo = float3(fr0[12], fr0[13], fr0[14]);
    device float *Pt = listed ? PTS + long(p - P)*(3 + 3*nqt) : nullptr;
    if (listed) {
        // the value-only map shared over the lanes - each pair's chart sum rows and Gauss terms, then on lane 0 the pairs in order: the same
        // arithmetic as x_value's (one function each part), so the same bits as an inactive sample's
        threadgroup float *xv = yv;   // Y 3 np | Gauss terms 3 np order
        const int ntk = 3 + order;
        for (int t = int(lane); t < ((SKIP & 128) ? 0 : np*ntk); t += 32) {
            const int a = t/ntk, task = t%ntk, e = pf + a;
            if (task < 3) xv[3*a + task] = xv_chart(ps, e, task, q, mode0, m);
            else { const float3 v = xv_gauss(ps, e, task - 3, q, nsk, MI + mh[MH_NCL]); threadgroup float *o = xv + 3*np + 3*(a*order + task - 3); o[0] = v.x; o[1] = v.y; o[2] = v.z; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && !(SKIP & 128)) {
            const float3 X = float3(Xp[0], Xp[1], Xp[2]); float3 tot = float3(0);
            for (int a = 0; a < np; ++a) {
                float Y[3] = {xv[3*a], xv[3*a + 1], xv[3*a + 2]}; float3 del = float3(0);
                for (int g = 0; g < order; ++g) { threadgroup const float *o = xv + 3*np + 3*(a*order + g); del += float3(o[0], o[1], o[2]); }
                tot += xv_pair(ps, pf + a, X, Y, del, q, nsk, MI + mh[MH_NCL], pl);
            }
            const float3 xwv = x_world_of(X + tot, fr0, ph, tau, R0);
            sh[178] = xwv.x; sh[179] = xwv.y; sh[180] = xwv.z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 3) Pt[lane] = sh[178 + lane];
    } else if (!listed && lane < 3) OUT[it[IT_XC] + 3*p + lane] = fr0[9 + lane] + tlo[lane] + tau[lane] + rb[lane];
    const bool start = (mode & 16) != 0;
    const bool el = !listed, in = !listed, dmp = !listed && (terms & T_DAMP) != 0;
    // 4. the material: scalars and the PSD projection's removed rank-one parts on lane 0, the tangent's 81 entries over the lanes
    if (lane == 0) sh[177] = 0.0f;
    if (lane == 0 && !listed && !(SKIP & 2)) {
        float W = 0; int nrem = 0;
        if (el) {
            for (int e = 0; e < 9; ++e) sh[152 + e] = sh[3 + e];
            float d9[9]; for (int e = 0; e < 9; ++e) d9[e] = sh[152 + e] - ((e%4 == 0) ? 1.0f : 0.0f);
            // (the instance's live stiffness scale on mu and lam: ev_host_set_stiffness; 0 - an older host's table - is 1)
            const float ksc = as_type<float>(it[IT_KSCALE]) > 0.0f ? as_type<float>(it[IT_KSCALE]) : 1.0f;
            const float mu = ksc*MF[mh[MH_MAT] + 2*p], kk = ksc*MF[mh[MH_MAT] + 2*p + 1] + mu, w = MF[mh[MH_CW] + p];
            const float tr = d9[0] + d9[4] + d9[8]; float dd = 0; for (int e = 0; e < 9; ++e) dd += d9[e]*d9[e];
            const float second = 0.5f*(tr*tr - (d9[0]*d9[0] + d9[4]*d9[4] + d9[8]*d9[8] + 2.0f*(d9[1]*d9[3] + d9[2]*d9[6] + d9[5]*d9[7])));
            const float third = d9[0]*(d9[4]*d9[8] - d9[5]*d9[7]) - d9[1]*(d9[3]*d9[8] - d9[5]*d9[6]) + d9[2]*(d9[3]*d9[7] - d9[4]*d9[6]);
            const float jm1 = tr + second + third;
            W = w*(mu*(0.5f*dd - second - third) + 0.5f*kk*jm1*jm1);
            float cd[9], G9[9], Ff[9];
            cd[0] = d9[4]*d9[8] - d9[5]*d9[7]; cd[1] = d9[5]*d9[6] - d9[3]*d9[8]; cd[2] = d9[3]*d9[7] - d9[4]*d9[6];
            cd[3] = d9[2]*d9[7] - d9[1]*d9[8]; cd[4] = d9[0]*d9[8] - d9[2]*d9[6]; cd[5] = d9[1]*d9[6] - d9[0]*d9[7];
            cd[6] = d9[1]*d9[5] - d9[2]*d9[4]; cd[7] = d9[2]*d9[3] - d9[0]*d9[5]; cd[8] = d9[0]*d9[4] - d9[1]*d9[3];
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { G9[3*i + j] = (i == j ? tr : 0.0f) - d9[3*j + i] + cd[3*i + j]; Ff[3*i + j] = sh[152 + 3*i + j]; }
            for (int e = 0; e < 9; ++e) { sh[12 + e] = w*(mu*(d9[e] - G9[e]) + kk*jm1*((e%4 == 0 ? 1.0f : 0.0f) + G9[e])); sh[120 + e] = G9[e]; }
            const float sA = kk*jm1 - mu; sh[130] = mu; sh[131] = kk; sh[132] = sA; sh[133] = w;
            if (terms & T_PSD) {   // (the projection changes the tangent alone: a gradient/energy-only evaluation has no use for it)
                float B[9], V[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
                for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) B[3*i + j] = Ff[i]*Ff[j] + Ff[3 + i]*Ff[3 + j] + Ff[6 + i]*Ff[6 + j];
                for (int sweep = 0; sweep < 8; ++sweep) {
                    float off = B[1]*B[1] + B[2]*B[2] + B[5]*B[5], fro = B[0]*B[0] + B[4]*B[4] + B[8]*B[8] + 2*off; if (off <= 1e-13f*fro) break;
                    for (int pq = 0; pq < 3; ++pq) { int pp = pq/2, qq = pq == 0 ? 1 : 2; float apq = B[pp*3 + qq]; if (fabs(apq) <= 1e-30f) continue;
                        float th = 0.5f*(B[qq*4] - B[pp*4])/apq, t = (th >= 0 ? 1.0f : -1.0f)/(fabs(th) + sqrt(th*th + 1.0f)), cc = rsqrt(t*t + 1.0f), sn = t*cc;
                        for (int r = 0; r < 3; ++r) { float arp = B[r*3 + pp], arq = B[r*3 + qq]; B[r*3 + pp] = cc*arp - sn*arq; B[r*3 + qq] = sn*arp + cc*arq; }
                        for (int r = 0; r < 3; ++r) { float apr = B[pp*3 + r], aqr = B[qq*3 + r]; B[pp*3 + r] = cc*apr - sn*aqr; B[qq*3 + r] = sn*apr + cc*aqr; }
                        for (int r = 0; r < 3; ++r) { float vrp = V[r*3 + pp], vrq = V[r*3 + qq]; V[r*3 + pp] = cc*vrp - sn*vrq; V[r*3 + qq] = sn*vrp + cc*vrq; } } }
                float ev[3] = {B[0], B[4], B[8]}; float3 vv[3] = {float3(V[0], V[3], V[6]), float3(V[1], V[4], V[7]), float3(V[2], V[5], V[8])};
                for (int i = 0; i < 2; ++i) for (int j = 0; j < 2 - i; ++j) if (ev[j] < ev[j + 1]) { float te = ev[j]; ev[j] = ev[j + 1]; ev[j + 1] = te; float3 tv = vv[j]; vv[j] = vv[j + 1]; vv[j + 1] = tv; }
                if (dot(cross(vv[0], vv[1]), vv[2]) < 0) vv[2] = -vv[2];
                float3x3 Fm = float3x3(float3(Ff[0], Ff[3], Ff[6]), float3(Ff[1], Ff[4], Ff[7]), float3(Ff[2], Ff[5], Ff[8]));
                float3 w0 = Fm*vv[0]; float n0 = length(w0); float3 u0 = n0 > 1e-30f ? w0/n0 : vv[0];
                float3 w1 = Fm*vv[1]; w1 -= dot(u0, w1)*u0; float n1 = length(w1); float3 u1;
                if (n1 > 1e-6f*n0 && n1 > 1e-30f) u1 = w1/n1;
                else { float3 ax = fabs(u0.x) < fabs(u0.y) ? (fabs(u0.x) < fabs(u0.z) ? float3(1, 0, 0) : float3(0, 0, 1)) : (fabs(u0.y) < fabs(u0.z) ? float3(0, 1, 0) : float3(0, 0, 1)); u1 = normalize(cross(u0, ax)); }
                float3 uu[3] = {u0, u1, cross(u0, u1)};
                float sg[3] = {dot(uu[0], Fm*vv[0]), dot(uu[1], Fm*vv[1]), dot(uu[2], Fm*vv[2])};
                const float hh = 0.70710678118654752f; const int PA[3] = {0, 1, 0}, PB[3] = {1, 2, 2}, PC[3] = {2, 0, 1};
                for (int mm = 0; mm < 3; ++mm) { int pa = PA[mm], pb = PB[mm], pc = PC[mm]; float ls = mu - sA*sg[pc], la = mu + sA*sg[pc];
                    for (int sgn = 0; sgn < 2; ++sgn) { float lam = sgn == 0 ? ls : la; if (!(lam < 0)) continue; float sd = sgn == 0 ? hh : -hh;
                        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) rem[10*nrem + 3*i + j] = hh*uu[pa][i]*vv[pb][j] + sd*uu[pb][i]*vv[pa][j];
                        rem[10*nrem + 9] = w*lam; nrem++; } }
                float g0 = sg[1]*sg[2], g1 = sg[0]*sg[2], g2 = sg[0]*sg[1];
                float Am[9] = {mu + kk*g0*g0, kk*g0*g1 + sA*sg[2], kk*g0*g2 + sA*sg[1], kk*g0*g1 + sA*sg[2], mu + kk*g1*g1, kk*g1*g2 + sA*sg[0], kk*g0*g2 + sA*sg[1], kk*g1*g2 + sA*sg[0], mu + kk*g2*g2};
                float Q[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
                for (int sweep = 0; sweep < 8; ++sweep) {
                    float off = Am[1]*Am[1] + Am[2]*Am[2] + Am[5]*Am[5], fro = Am[0]*Am[0] + Am[4]*Am[4] + Am[8]*Am[8] + 2*off; if (off <= 1e-13f*fro) break;
                    for (int pq = 0; pq < 3; ++pq) { int pp = pq/2, qq = pq == 0 ? 1 : 2; float apq = Am[pp*3 + qq]; if (fabs(apq) <= 1e-30f) continue;
                        float th = 0.5f*(Am[qq*4] - Am[pp*4])/apq, t = (th >= 0 ? 1.0f : -1.0f)/(fabs(th) + sqrt(th*th + 1.0f)), cc = rsqrt(t*t + 1.0f), sn = t*cc;
                        for (int r = 0; r < 3; ++r) { float arp = Am[r*3 + pp], arq = Am[r*3 + qq]; Am[r*3 + pp] = cc*arp - sn*arq; Am[r*3 + qq] = sn*arp + cc*arq; }
                        for (int r = 0; r < 3; ++r) { float apr = Am[pp*3 + r], aqr = Am[qq*3 + r]; Am[pp*3 + r] = cc*apr - sn*aqr; Am[qq*3 + r] = sn*apr + cc*aqr; }
                        for (int r = 0; r < 3; ++r) { float vrp = Q[r*3 + pp], vrq = Q[r*3 + qq]; Q[r*3 + pp] = cc*vrp - sn*vrq; Q[r*3 + qq] = sn*vrp + cc*vrq; } } }
                for (int t = 0; t < 3; ++t) { float lam = Am[4*t]; if (!(lam < 0)) continue;
                    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) rem[10*nrem + 3*i + j] = Q[t]*uu[0][i]*vv[0][j] + Q[3 + t]*uu[1][i]*vv[1][j] + Q[6 + t]*uu[2][i]*vv[2][j];
                    rem[10*nrem + 9] = w*lam; nrem++; }
            }
        } else {
            for (int e = 12; e < 21; ++e) sh[e] = 0.0f;   // (prevent uninitialized sh[12..20] in NaN guard when !plast && !el)
        }
        // Kelvin-Voigt damping (the old host's viscous material, include/viscous_material.h): (tau/h)(mu |E - En|^2 + lam/2 tr^2) per
        // reference volume, E the Green strain of the physical F, En the substep's start strain (stored by the EV_START evaluation)
        float Ed = 0;
        if (dmp) {
            const float ksc = as_type<float>(it[IT_KSCALE]) > 0.0f ? as_type<float>(it[IT_KSCALE]) : 1.0f;
            const float mu = ksc*MF[mh[MH_MAT] + 2*p], lam = ksc*MF[mh[MH_MAT] + 2*p + 1], w = MF[mh[MH_CW] + p];
            float E9[9]; for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) { float v = 0; for (int k = 0; k < 3; ++k) v += sh[3 + 3*k + a]*sh[3 + 3*k + b]; E9[3*a + b] = 0.5f*(v - (a == b ? 1.0f : 0.0f)); }
            device float *En = SC + it[IT_EN] + 9*p;
            if (start || SC[it[IT_EN] + 9*P] > 0.5f) for (int e = 0; e < 9; ++e) En[e] = E9[e];   // (EV_START, or q == q0: the substep's start)
            float d[9], dd = 0, tr = 0; for (int e = 0; e < 9; ++e) { d[e] = E9[e] - En[e]; dd += d[e]*d[e]; } tr = d[0] + d[4] + d[8];
            Ed = w*tau_h*(mu*dd + 0.5f*lam*tr*tr);
            float S9[9]; for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) S9[3*a + b] = tau_h*(2*mu*d[3*a + b] + (a == b ? lam*tr : 0.0f));
            for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) { float v = 0; for (int k = 0; k < 3; ++k) v += sh[3 + 3*a + k]*S9[3*k + b]; sh[164 + 3*a + b] = w*v; }
            sh[174] = mu; sh[175] = lam; sh[176] = w*tau_h;
        }
        sh[173] = Ed;
        float Ein = 0;
        if (in) {
            const float kp = IN[it[IT_K] + p]; device const float *A = IN + it[IT_A] + 3*p, *f = IN + it[IT_F] + 3*p;
            for (int a = 0; a < 3; ++a) { const float xr = rb[a] + tlo[a] + tau[a], d = xr - A[a]; Ein += 0.5f*kp*d*d - f[a]*xr; sh[102 + a] = kp*d - f[a]; }
        }
        sh[105] = (terms & T_EL) ? W : 0.0f; sh[106] = Ein; sh[134] = float(nrem);
        // stability: a point whose x, F or material values are not finite contributes nothing (H, g, E stay finite) and is counted (OUT[3])
        { float chk = W + Ein + sh[173]; for (int e = 0; e < 12; ++e) chk += sh[e]; for (int e = 12; e < 21; ++e) chk += sh[e]; if (dmp) for (int e = 164; e < 173; ++e) chk += sh[e];
          for (int e = 102; e < 105; ++e) chk += in ? sh[e] : 0.0f;
          const bool bad = !isfinite(chk); sh[177] = bad ? 1.0f : 0.0f;
          if (bad) { for (int e = 12; e < 21; ++e) sh[e] = 0; for (int e = 102; e < 107; ++e) sh[e] = 0; for (int e = 164; e < 174; ++e) sh[e] = 0; sh[134] = 0; } }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    threadgroup float *C = sh + 21;
    if (el) {
        const float mu = sh[130], kk = sh[131], sA = sh[132], w = sh[133]; const int nrem = int(sh[134]);
        for (int e = int(lane); e < 81; e += 32) {
            const int r = e/9, cc = e%9, i = r/3, j = r%3, k = cc/3, l = cc%3;
            float ep = 0;
            if (k != i && l != j) { const int n = 3 - i - k, qq = 3 - j - l; ep = float((i - k)*(k - n)*(n - i))*0.5f*float((j - l)*(l - qq)*(qq - j))*0.5f*sh[152 + 3*n + qq]; }
            float v = w*((i == k && j == l ? mu : 0.0f) + kk*((i == j ? 1.0f : 0.0f) + sh[120 + 3*i + j])*((k == l ? 1.0f : 0.0f) + sh[120 + 3*k + l]) + sA*ep);
            for (int t = 0; t < nrem; ++t) v -= rem[10*t + 9]*rem[10*t + r]*rem[10*t + cc];
            if (dmp) v += visc_entry(sh, e);
            C[e] = sh[177] > 0.5f ? 0.0f : v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    // 5. the Jacobian rows, one lane a column
    const float3x3 RC = crossJ(rb, Jl);
    const int ldA = int(it[IT_LDA]), ldB = int(it[IT_LDB]);
    const int prow = listed ? 0 : MI[mh[MH_PROW] + p];   // the point's rows in J and B (sorted by structure)
    device float *Jr = SC + it[IT_J] + long(12*prow)*ldA, *Br = SC + it[IT_B] + long(12*prow)*ldB;
    const float kp = in ? IN[it[IT_K] + p] : 0.0f;   // (C holds the elastic and the viscous tangent)
    const ulong pmask = listed ? 0ul : (ulong(uint(MI[mh[MH_PMASK] + 2*p])) | (ulong(uint(MI[mh[MH_PMASK] + 2*p + 1])) << 32));
    device const int *colnode = MI + mh[MH_COLNODE];
    for (int j = int(lane); j < ((SKIP & 4) ? 0 : nqt); j += 32) {
        // structure: a skeleton column of a node that is neither the point's nor an ancestor of it is zero (J there stays as initialized)
        if (!listed && j < nb) {
            const int cn = colnode[j];
            if (cn >= 0 && !((pmask >> cn) & 1)) continue;
        }
        float col[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (j < nb) {
            for (int a = 0; a < np; ++a) {
                const int e = pf + a, i = pair_node(ps, e); threadgroup const float *Cf = cf + 52*a;
                const int s = sk_slot(nsk, i, j);
                if (s >= 0) {
                    // the own skeleton column: w R dt_s (x rows) and its X-derivative (F rows)
                    device const D *o = im + IMW*a; device const float *Rt = pl + PL_NODE + 12*i; const D wh = D(Cf[48], Cf[49], Cf[50], Cf[51]);
                    for (int aa = 0; aa < 3; ++aa) { D v = dc(0); for (int k = 0; k < 3; ++k) v += Rt[3*aa + k]*o[IM_DT + 3*s + k];
                        col[aa] += wh.x*v.x; for (int qq = 0; qq < 3; ++qq) col[3 + 3*aa + qq] += wh[1 + qq]*v.x + wh.x*v[1 + qq]; }
                }
                const int mm = j - mode0;
                if (mm >= 0 && mm < m) {
                    device const float *ey = pair_ey(ps, e) + mm; float ev[12]; for (int r = 0; r < 12; ++r) ev[r] = ey[long(r)*m];
                    for (int aa = 0; aa < 3; ++aa) for (int k = 0; k < 3; ++k) { threadgroup const float *g = Cf + 4*(3*aa + k);
                        col[aa] += g[0]*ev[k];
                        for (int qq = 0; qq < 3; ++qq) col[3 + 3*aa + qq] += g[1 + qq]*ev[k] + g[0]*ev[3*(1 + qq) + k]; }
                }
                if (par[i] >= 0) {
                    device const float *pt = pl + PL_NODE + 12*N + long(i)*12*nqt + j; float t[12]; for (int r = 0; r < 12; ++r) t[r] = pt[long(r)*nqt];
                    for (int aa = 0; aa < 3; ++aa) { float v = Cf[48]*t[9 + aa]; for (int k = 0; k < 3; ++k) v += Cf[36 + 4*k]*t[3*aa + k]; col[aa] += v;
                        for (int qq = 0; qq < 3; ++qq) { float vf = Cf[49 + qq]*t[9 + aa]; for (int k = 0; k < 3; ++k) vf += Cf[36 + 4*k + 1 + qq]*t[3*aa + k]; col[3 + 3*aa + qq] += vf; } }
                }
            }
            const float3 xw = Rf*float3(col[0], col[1], col[2]); col[0] = xw.x; col[1] = xw.y; col[2] = xw.z;
        } else {
            const int k = j - nb;
            if (k < 3) { col[0] = RC[k][0]; col[1] = RC[k][1]; col[2] = RC[k][2]; } else col[k - 3] = 1.0f;
        }
        if (!listed) { float cs = 0; for (int r = 0; r < 12; ++r) cs += col[r]; if (sh[177] > 0.5f || !isfinite(cs)) for (int r = 0; r < 12; ++r) col[r] = 0.0f; }
        if (!listed) {
            for (int r = 0; r < 12; ++r) Jr[long(r)*ldA + j] = col[r];
            for (int r = 0; r < 3; ++r) Br[long(r)*ldB + j] = kp*col[r];
            for (int r = 0; r < 9; ++r) {
                float v = 0;
                for (int c = 0; c < 9; ++c) v += C[9*r + c]*col[3 + c];
                Br[long(3 + r)*ldB + j] = v;
            }
        } else {
            for (int r = 0; r < 3; ++r) Pt[3 + long(r)*nqt + j] = col[r];
        }
    }
    if (listed) return;
    if (lane < 12) {
        float r = 0;
        if (lane < 3) r = in ? sh[102 + lane] : 0.0f;
        else {
            const int e = lane - 3; if (terms & T_EL) r = sh[12 + e];
            if (dmp) r += sh[164 + e];
        }
        Br[long(lane)*ldB + nqt] = r;
    }
    if (lane == 0) {
        float Ed = 0;
        Ed = sh[173];
        device float *ep = SC + it[IT_EP] + 4*p; ep[0] = sh[105]; ep[1] = sh[106]; ep[2] = Ed; ep[3] = sh[177];
    }
}

kernel void ev_front(device const int *MI [[buffer(0)]], device const float *MF [[buffer(1)]], device const uint *IT [[buffer(2)]],
                     device const float *ST [[buffer(3)]], device float *SC [[buffer(4)]], device const uint2 *work [[buffer(5)]],
                     device const float *G [[buffer(11)]], device const uint *ACT [[buffer(13)]],
                     uint tg [[threadgroup_position_in_grid]], uint lt [[thread_index_in_threadgroup]], uint tpt [[threads_per_threadgroup]])
{
    threadgroup float Yv[32*12];
    front_body(MI, MF, IT, ST, SC, work, G, ACT, tg, lt, tpt, Yv);
}
kernel void ev_point(device const int *MI [[buffer(0)]], device const float *MF [[buffer(1)]], device const uint *IT [[buffer(2)]],
                     device const float *ST [[buffer(3)]], device float *SC [[buffer(4)]], device const uint2 *work [[buffer(5)]],
                     device const float *IN [[buffer(6)]], device float *PTS [[buffer(7)]], constant uint &mode [[buffer(8)]],
                     device float *OUT [[buffer(9)]], constant uint &maxp [[buffer(10)]], threadgroup float *tgm [[threadgroup(0)]],
                     device const float *G [[buffer(11)]], device const uint *ACT [[buffer(13)]],
                     device float *STW [[buffer(14)]],
                     uint tg [[threadgroup_position_in_grid]], uint lt [[thread_index_in_threadgroup]])
{
    point_body(MI, MF, IT, ST, SC, work, IN, PTS, mode, OUT, maxp, tgm, G, ACT, STW, tg, lt);
}
// (EV_X's values: xval_body alone - no threadgroup memory, a value lane's registers)
kernel void ev_xval(device const int *MI [[buffer(0)]], device const float *MF [[buffer(1)]], device const uint *IT [[buffer(2)]],
                    device const float *ST [[buffer(3)]], device float *SC [[buffer(4)]], device const uint2 *work [[buffer(5)]],
                    device float *PTS [[buffer(7)]], device float *OUT [[buffer(9)]], device const float *G [[buffer(11)]],
                    uint tg [[threadgroup_position_in_grid]], uint lt [[thread_index_in_threadgroup]])
{
    const uint2 wk = work[tg];
    device const uint *it = IT + wk.x*IT_WORDS;
    if (GATED(it)) return;
    xval_body(MI, MF, it, MI + it[IT_MODEL], ST, SC, wk.y, PTS, OUT, lt);
}
// ---------------------------------------------------------------------------------------------------------------- ev_gemm
// C_s (nqt x (nqt + 1), row-major) = J^T B over the split's rows; work: (instance, tile, split). Tile SM x SN a simdgroup, 2 x 2 a group
#define SM 32
#define SN 32
#ifndef BK
#define BK 32
#endif
template <bool FULL, typename TA, typename TB, typename TC>
inline void tile_op(thread TA &tA, thread TB &tB, thread TC &tC, int m0, int n0, int ks)
{
    constexpr auto desc = matmul2d_descriptor(SM, SN, BK, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    if constexpr (FULL) {
        auto a0 = tA.template slice<SM, BK>(m0, 0); auto b0 = tB.template slice<SN, BK>(n0, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int k = 0; k < ks; k += BK) { auto a = tA.template slice<SM, BK>(m0, k); auto b = tB.template slice<SN, BK>(n0, k); op.run(a, b, acc); }
        auto c = tC.template slice<SN, SM>(n0, m0); acc.store(c);
    } else {
        auto a0 = tA.slice(m0, 0); auto b0 = tB.slice(n0, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int k = 0; k < ks; k += BK) { auto a = tA.slice(m0, k); auto b = tB.slice(n0, k); op.run(a, b, acc); }
        auto c = tC.slice(n0, m0); acc.store(c);
    }
}
template <bool FULL, typename TA, typename TB, typename TC>
inline void tile_op_list(thread TA &tA, thread TB &tB, thread TC &tC, int m0, int n0, device const uint *kl, int cnt)
{
    constexpr auto desc = matmul2d_descriptor(SM, SN, BK, true, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    if constexpr (FULL) {
        auto a0 = tA.template slice<SM, BK>(m0, 0); auto b0 = tB.template slice<SN, BK>(n0, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int t = 0; t < cnt; ++t) { const int k = int(kl[t])*BK; auto a = tA.template slice<SM, BK>(m0, k); auto b = tB.template slice<SN, BK>(n0, k); op.run(a, b, acc); }
        auto c = tC.template slice<SN, SM>(n0, m0); acc.store(c);
    } else {
        auto a0 = tA.slice(m0, 0); auto b0 = tB.slice(n0, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (int t = 0; t < cnt; ++t) { const int k = int(kl[t])*BK; auto a = tA.slice(m0, k); auto b = tB.slice(n0, k); op.run(a, b, acc); }
        auto c = tC.slice(n0, m0); acc.store(c);
    }
}
// work: (instance, tile (tm | tn << 16), first entry of its K-block list, count | split << 16): the tile's partial for that split over the
// listed K-blocks (the blocks whose points touch both column ranges; every other block of J^T B is zero there)
kernel void ev_gemm(device const int *MI [[buffer(0)]], device const uint *IT [[buffer(2)]], device float *SC [[buffer(4)]],
                    device const uint4 *work [[buffer(5)]], device const uint *KL [[buffer(6)]], device const float *G [[buffer(11)]], constant uint &gmode [[buffer(12)]],
                    uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]])
{
    const uint4 wk = work[tg];
    device const uint *it = IT + wk.x*IT_WORDS;
    if (GATED(it)) return;
    if (gmode == 3 && !REFRESH(it)) return;   // EV_AUTO, no refresh: H untouched
    device const int *mh = MI + it[IT_MODEL];
    const int M = mh[MH_NQT], N = M + 1, K = int(it[IT_KPAD]), ldA = int(it[IT_LDA]), ldB = int(it[IT_LDB]);
    const int tm = int(wk.y) & 0xffff, tn = int(wk.y) >> 16, cnt = int(wk.w & 0xffff), s = int(wk.w >> 16);
    // operands and partials padded to whole tiles (IT_PADDED, host: ldA, ldB multiples of 64; Kpad of BK): every slice a full one, inside its
    // operand. (An older host - IT_PADDED 0 - has the unpadded layout: extents M, N and partials M x N, edge slices dynamic.)
    const bool padded = it[IT_PADDED] != 0;
    const int eA = padded ? ldA : M, eB = padded ? ldB : N, pM = padded ? ldA : M, pN = padded ? ldB : N;
    auto tB = tensor(SC + it[IT_B], dextents<int, 2>(eB, K), array<int, 2>{1, ldB});
    auto tC = tensor(SC + it[IT_PART] + long(s)*pM*pN, dextents<int, 2>(pN, pM), array<int, 2>{1, pN});
    const int m0 = tm*(2*SM) + int(sg/2)*SM, n0 = tn*(2*SN) + int(sg%2)*SN;
    if (m0 >= M || n0 >= N) return;   // (a slice wholly past the result: nothing to add)
    // a diagonal tile's lower-left 32 x 32 slice is the mirror of its upper-right one (H symmetric): the finish reads that instead
    if (tm == tn && m0 > n0) return;
    auto tA = tensor(SC + it[IT_J], dextents<int, 2>(eA, K), array<int, 2>{1, ldA});
    tile_op_list<true>(tA, tB, tC, m0, n0, KL + wk.z, cnt);
}

// ---------------------------------------------------------------------------------------------------------------- ev_finish
// work: (instance, chunk). Chunks 0 .. nb16^2 - 1: a 16 x 16 block of H, summed over the splits; the GEMM computed only the upper 64-tiles
// (J^T C~ J is symmetric): a block below the diagonal reads its mirror, a block in a diagonal tile averages both (both reads coalesced,
// through a 16 x 16 transpose). Later chunks: 256 entries of g; the first of them also sums the energies into OUT (E, elastic, inertia,
// damping)
// the split partials of one entry summed in split order; loaded SUMB at a time ahead of the adds, so the loads are in flight together rather
// than one latency each (the order of the adds, and so the bits, as a plain loop's: adding a zero past the last split changes nothing)
#define SUMB 8
static inline float sum_splits(device const float *e, long stride, int S)
{
    float a = 0;
    for (int s = 0; s < S; s += SUMB) {
        float v[SUMB];
        for (int u = 0; u < SUMB; ++u) v[u] = s + u < S ? e[long(s + u)*stride] : 0.0f;
        for (int u = 0; u < SUMB; ++u) a += v[u];
    }
    return a;
}
kernel void ev_finish(device const int *MI [[buffer(0)]], device const uint *IT [[buffer(2)]], device float *SC [[buffer(4)]],
                      device const uint2 *work [[buffer(5)]], device float *BLK [[buffer(6)]], device float *OUT [[buffer(7)]],
                      constant uint &fmode [[buffer(12)]], device const float *G [[buffer(11)]], uint tg [[threadgroup_position_in_grid]], uint lt [[thread_index_in_threadgroup]])
{
    const uint2 wk = work[tg];
    device const uint *it = IT + wk.x*IT_WORDS;
    if (GATED(it)) return;
    device const int *mh = MI + it[IT_MODEL];
    const int n = mh[MH_NQT], S = int(it[IT_S]), P = mh[MH_P], nb16 = (n + 15)/16;
    const long ldA = it[IT_PADDED] ? long(it[IT_LDA]) : long(mh[MH_NQT]), ldB = it[IT_PADDED] ? long(it[IT_LDB]) : long(mh[MH_NQT] + 1);   // (the partials' layout)
    device const float *part = SC + it[IT_PART];
    device float *blk = BLK + it[IT_BLK];
    threadgroup float T[256 + 16];
    threadgroup float red[8*4];
    const int chunk = int(wk.y);
    if (chunk < nb16*nb16) {
        // (32-blocks: the product computes the blocks on or above the diagonal - SM = SN = 32 -; a block below reads its mirror, a diagonal
        // block averages both)
        const int r0 = 16*(chunk/nb16), c0 = 16*(chunk%nb16), ty = int(lt)/16, tx = int(lt)%16, tr = r0/SM, tc = c0/SM;
        float a = 0, b = 0;
        if (tr <= tc && r0 + ty < n && c0 + tx < n) a = sum_splits(part + long(r0 + ty)*ldB + c0 + tx, ldA*ldB, S);
        if (tc <= tr && c0 + ty < n && r0 + tx < n) b = sum_splits(part + long(c0 + ty)*ldB + r0 + tx, ldA*ldB, S);
        T[17*tx + ty] = b;     // H[r0 + tx][c0 + ty] from the mirror
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (r0 + ty < n && c0 + tx < n) { const float m = T[17*ty + tx]; blk[long(r0 + ty)*n + c0 + tx] = tr < tc ? a : (tr > tc ? m : 0.5f*(a + m)); }
        return;
    }
    // The residual occupies the last column of the same product.
    const int gc = chunk - nb16*nb16, j = 32*gc + int(lt%32);
    if (lt < 32 && j < n) blk[long(n)*n + j] = sum_splits(part + long(j)*ldB + n, ldA*ldB, S);
    if (gc == 0) {
        device const float *ep = SC + it[IT_EP];
        float a0 = 0, a1 = 0, a2 = 0;
        float a3 = 0; for (int p = int(lt); p < P; p += 256) { a0 += ep[4*p]; a1 += ep[4*p + 1]; a2 += ep[4*p + 2]; a3 += ep[4*p + 3]; }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lt%32 == 0) { red[4*(lt/32)] = a0; red[4*(lt/32) + 1] = a1; red[4*(lt/32) + 2] = a2; red[4*(lt/32) + 3] = a3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lt == 0) { float s0 = 0, s1 = 0, s2 = 0, s3 = 0; for (int kk = 0; kk < 8; ++kk) { s0 += red[4*kk]; s1 += red[4*kk + 1]; s2 += red[4*kk + 2]; s3 += red[4*kk + 3]; }
            // OUT: E total (elastic + inertia + damping), elastic, inertia, points left out as non-finite
            device float *o = OUT + it[IT_OUT]; o[0] = s0 + s1 + s2; o[1] = s0; o[2] = s1; o[3] = s3;
            // (diagnostic: evaluations with and without the Hessian, after the damping record's start flag - ev_host_debug_counts)
            device float *cnt = SC + it[IT_EN] + 9*P + 1; cnt[0] += 1.0f; }
    }
}

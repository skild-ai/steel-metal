// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0
//
// Shared GPU-resident Pinch Block core (ported from skild-ai/newton#58).
//
// Included by both the Serial solver (Immediate + Propagation responses) and the
// Colored solver so candidate opposition testing, Union-Find, Lipschitz estimation,
// and the exact Nesterov Accelerated Projected Gradient block solver have a single
// implementation across every backend.

constant constexpr int PINCH_KMAX = 64;          // max candidate contacts per world
constant constexpr int PINCH_KG = 16;            // max contacts per block (48 rows: always fits SRAM)
constant constexpr int PINCH_NB = 3 * PINCH_KG;  // max rows per block (48)
constant constexpr int PINCH_GCAP = (PINCH_KMAX / PINCH_KG) * PINCH_NB * PINCH_NB;
constant constexpr float PINCH_TAU = 0.75f;      // diagonal share threshold (mass ratio > 3)
constant constexpr float PINCH_OPPOSE = 0.5f;    // convex hull distance-to-origin threshold (>120 deg)
constant constexpr int PINCH_FW_STEPS = 8;       // Frank-Wolfe iterations for convex-hull test
constant constexpr float PINCH_COUPLING = 0.05f; // Delassus coupling threshold
constant constexpr int PINCH_INNER_MAX = 64;     // APG inner iteration cap per block solve
constant constexpr float PINCH_TOL = 1.0e-5f;    // velocity-residual convergence tolerance [m/s]
constant constexpr int PINCH_SHG = PINCH_NB * PINCH_NB; // every block (<= 48 rows) keeps G in SRAM

inline int steel_pinch_uf_find(threadgroup int* uf, int x) {
    while (uf[x] != x) {
        uf[x] = uf[uf[x]];
        x = uf[x];
    }
    return x;
}

// 8-step Frank-Wolfe convex-hull opposition test on each flagged body (exact newton#58 _hull_distance).
// Must be invoked on lane 0 with k <= PINCH_KMAX. Returns 1 if any pinched body was found.
inline int steel_pinch_fw_mark_core(int k,
                                    const threadgroup int* candFlag,
                                    const threadgroup int* candBodyA,
                                    const threadgroup int* candBodyB,
                                    const threadgroup float3* candNorm,
                                    threadgroup int* testedBodies,
                                    threadgroup int* testedPinched,
                                    threadgroup int* candCore,
                                    int maxTested = PINCH_KMAX) {
    int anyCore = 0;
    int nTested = 0;
    for (int p = 0; p < k; ++p) {
        const int f = candFlag[p];
        for (int side = 0; side < 2; ++side) {
            if ((f & (1 << side)) == 0) continue;
            const int body = (side == 0) ? candBodyA[p] : candBodyB[p];
            int tIdx = -1;
            for (int t = 0; t < nTested; ++t) {
                if (testedBodies[t] == body) { tIdx = t; break; }
            }
            int isPinched = 0;
            if (tIdx >= 0) {
                isPinched = testedPinched[tIdx];
            } else {
                float3 v = float3(0.0f);
                bool started = false;
                for (int step = 0; step <= PINCH_FW_STEPS; ++step) {
                    float best = 1.0e30f;
                    float3 nbest = v;
                    for (int q = 0; q < k; ++q) {
                        const int fq = candFlag[q];
                        for (int ys = 0; ys < 2; ++ys) {
                            if ((fq & (1 << ys)) == 0) continue;
                            const int by = (ys == 0) ? candBodyA[q] : candBodyB[q];
                            if (by != body) continue;
                            const float3 n = (ys == 0) ? candNorm[q] : -candNorm[q];
                            if (!started) { v = n; started = true; }
                            const float d = dot(v, n);
                            if (d < best) { best = d; nbest = n; }
                        }
                    }
                    if (!started) break;
                    if (step == PINCH_FW_STEPS || dot(v, v) - best <= 1.0e-7f) break;
                    const float3 dv = nbest - v;
                    const float dd = dot(dv, dv);
                    if (dd <= 0.0f) break;
                    const float t = clamp(-dot(v, dv) / dd, 0.0f, 1.0f);
                    v += t * dv;
                }
                isPinched = (started && length(v) < PINCH_OPPOSE) ? 1 : 0;
                if (nTested < maxTested) {
                    testedBodies[nTested] = body;
                    testedPinched[nTested] = isPinched;
                    nTested++;
                }
            }
            if (isPinched != 0) {
                candCore[p] = 1;
                anyCore = 1;
            }
        }
    }
    return anyCore;
}

// 20-step non-symmetric power-iteration Lipschitz constant L capped by Gershgorin bound.
// Works on either device or threadgroup matrix G (row-major stride = matStride, or transposed stride when
// G is symmetric — both give identical row sums and matvec!). Must be called by all 32 lanes of a simdgroup.
template <typename MatPtr, typename CregPtr>
inline float steel_pinch_lipschitz(int n,
                                   MatPtr G,
                                   int matStride,
                                   CregPtr creg,
                                   threadgroup float* sG,
                                   threadgroup float* sY,
                                   uint lane) {
    for (int a = int(lane); a < n; a += 32) {
        sG[a] = 1.0f + 0.37f * float((a * 7) % 5);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float lg = 0.0f;
    for (int a = int(lane); a < n; a += 32) {
        float rowSum = creg[a];
        // G is symmetric: G[b * matStride + a] == G[a * matStride + b] gives coalesced 32-lane reads.
        for (int b = 0; b < n; ++b) rowSum += fabs(G[b * matStride + a]);
        lg = max(lg, rowSum);
    }
    lg = simd_max(lg);

    float lmax = 0.0f;
    for (int it = 0; it < 20; ++it) {
        float nrm = 0.0f;
        for (int a = int(lane); a < n; a += 32) {
            float acc = creg[a] * sG[a];
            for (int b = 0; b < n; ++b) acc += G[b * matStride + a] * sG[b];
            sY[a] = acc;
            nrm += acc * acc;
        }
        nrm = sqrt(simd_sum(nrm));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (!(nrm > 1.0e-20f)) {
            lmax = 0.0f;
            break;
        }
        lmax = nrm;
        const float invNrm = 1.0f / nrm;
        for (int a = int(lane); a < n; a += 32) sG[a] = sY[a] * invNrm;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    lmax = min(1.25f * lmax, lg);
    if (!(lmax > 0.0f)) lmax = lg;
    return max(lmax, 1.0e-20f);
}

// Exact Nesterov Accelerated Projected Gradient with gradient restart (newton#58 solve_snippet).
// - When n <= 32: sMat must be stored transposed with stride 33 (sMat[b * 33 + a] = G[a, b]) for the
//   zero-barrier register-resident simd_shuffle fast path.
// - When n in (33..PINCH_NB]: sMat is row-major with stride n (sMat[a * n + b] = G[a, b]).
// Writes final impulses to sX[0..<n] (restoring sL0 on any non-finite value).
inline void steel_pinch_apg_solve(int n,
                                  float pinchL,
                                  bool friction,
                                  const threadgroup float* sMat,
                                  const threadgroup float* sU,
                                  const threadgroup float* sL0,
                                  const threadgroup float* sMu,
                                  const threadgroup float* sCregEff,
                                  const threadgroup ulong* sPatchMask,
                                  threadgroup float* sX,
                                  threadgroup float* sY,
                                  threadgroup float* sGrad,
                                  uint lane) {
    const float step = 1.0f / pinchL;
    float theta = 1.0f;

    if (n <= 32) {
        // Zero-barrier register-resident fast path: each lane owns row a = lane.
        const int a = int(lane);
        const bool active = (a < n);
        const float u_a = active ? sU[a] : 0.0f;
        const float l0_a = active ? sL0[a] : 0.0f;
        const float mu_a = active ? sMu[a] : 0.0f;
        const float creg_a = active ? sCregEff[a] : 0.0f;
        const bool isNormal = active && (mu_a >= 0.0f);
        const int nSlot = (active && mu_a < 0.0f) ? (int(-mu_a + 0.5f) - 1) : -1;
        const float parentMu = (nSlot >= 0) ? sMu[nSlot] : 0.0f;
        const uint parentMask = (nSlot >= 0) ? uint(sPatchMask[nSlot]) : 0u;
        const bool pooledPatch = simd_any((nSlot >= 0) && parentMask != 0u && parentMask != (1u << uint(nSlot)));
        const bool isT1 = (nSlot >= 0) && (a == nSlot + 1);
        const bool isT2 = (nSlot >= 0) && (a == nSlot + 2);
        float x_a = l0_a;
        float y_a = l0_a;

        for (int it = 0; it < PINCH_INNER_MAX; ++it) {
            const float dy_a = active ? (y_a - l0_a) : 0.0f;
            float grad_a = u_a + creg_a * y_a;
            if (active) {
                for (int b = 0; b < n; ++b) {
                    grad_a += sMat[b * 33 + a] * simd_shuffle(dy_a, ushort(b));
                }
            } else {
                for (int b = 0; b < n; ++b) {
                    (void)simd_shuffle(dy_a, ushort(b));
                }
            }

            const float cand_a = y_a - step * grad_a;
            float xn_a = isNormal ? max(cand_a, 0.0f) : 0.0f;
            float parentLoad = simd_shuffle(xn_a, ushort(max(nSlot, 0)));
            if (pooledPatch) {
                float sumLoad = 0.0f;
                for (int b = 0; b < n; ++b) {
                    const float xb = simd_shuffle(xn_a, ushort(b));
                    if ((parentMask & (1u << uint(b))) != 0u) sumLoad += xb;
                }
                if (parentMask != 0u) parentLoad = sumLoad;
            }
            const float partnerCand = simd_shuffle(cand_a, ushort(isT1 ? (a + 1) : max(a - 1, 0)));
            if (isT1 || isT2) {
                if (friction && parentMu > 0.0f) {
                    const float radius = max(parentMu * parentLoad, 0.0f);
                    const float t1 = isT1 ? cand_a : partnerCand;
                    const float t2 = isT1 ? partnerCand : cand_a;
                    const float mag = sqrt(t1 * t1 + t2 * t2);
                    if (mag > radius) {
                        const float sc = (mag > 0.0f) ? (radius / mag) : 0.0f;
                        xn_a = cand_a * sc;
                    } else {
                        xn_a = cand_a;
                    }
                } else {
                    xn_a = 0.0f;
                }
            }

            const float rdot = simd_sum(active ? (grad_a * (xn_a - x_a)) : 0.0f);
            float thetaNext = 0.5f * (-theta * theta + theta * sqrt(theta * theta + 4.0f));
            float beta = theta * (1.0f - theta) / (theta * theta + thetaNext);
            if (rdot > 0.0f) {
                beta = 0.0f;
                thetaNext = 1.0f;
            }
            const float moved = simd_max(active ? fabs(xn_a - x_a) : 0.0f);
            if (active) {
                y_a = xn_a + beta * (xn_a - x_a);
                x_a = xn_a;
            }
            theta = thetaNext;
            if (moved * pinchL < PINCH_TOL)
                break;
        }
        if (active) sX[a] = x_a;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        // n in (33..PINCH_NB]: always fits 100% in SRAM (sMat), merged normal+tangent projection.
        // n in (33..PINCH_NB]: symmetric G in SRAM (sMat[b * n + a] = G[a, b], 0 bank conflicts!)
        // + register-resident d0/d1 broadcast via simd_shuffle.
        const bool active1 = (int(lane) + 32 < n);
        const float u0 = sU[lane];
        const float l00 = sL0[lane];
        const float creg0 = sCregEff[lane];
        float x0 = sX[lane];
        float y0 = sY[lane];
        const float u1 = active1 ? sU[lane + 32] : 0.0f;
        const float l01 = active1 ? sL0[lane + 32] : 0.0f;
        const float creg1 = active1 ? sCregEff[lane + 32] : 0.0f;
        float x1 = active1 ? sX[lane + 32] : 0.0f;
        float y1 = active1 ? sY[lane + 32] : 0.0f;

        for (int it = 0; it < PINCH_INNER_MAX; ++it) {
            const float d0 = y0 - l00;
            const float d1 = active1 ? (y1 - l01) : 0.0f;
            float acc0 = u0 + creg0 * y0;
            float acc1 = active1 ? (u1 + creg1 * y1) : 0.0f;
            for (int b = 0; b < 32; ++b) {
                const float dy = simd_shuffle(d0, ushort(b));
                const int colOff = b * n;
                acc0 += sMat[colOff + int(lane)] * dy;
                if (active1) acc1 += sMat[colOff + int(lane) + 32] * dy;
            }
            for (int b = 32; b < n; ++b) {
                const float dy = simd_shuffle(d1, ushort(b - 32));
                const int colOff = b * n;
                acc0 += sMat[colOff + int(lane)] * dy;
                if (active1) acc1 += sMat[colOff + int(lane) + 32] * dy;
            }
            sGrad[lane] = acc0;
            if (active1) sGrad[lane + 32] = acc1;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // Normals first so pooled patch anchors can sum all normal loads in their region.
            float rdot = 0.0f;
            float moved = 0.0f;
            for (int a = int(lane); a < n; a += 32) {
                if (sMu[a] >= 0.0f) {
                    const float ya = (a < 32) ? y0 : y1;
                    const float xa = (a < 32) ? x0 : x1;
                    const float ga = sGrad[a];
                    const float xn = max(ya - step * ga, 0.0f);
                    rdot += ga * (xn - xa);
                    moved = max(moved, fabs(xn - xa));
                    sGrad[a] = xn;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int a = int(lane); a < n; a += 32) {
                const float mu = sMu[a];
                if (mu >= 0.0f && a + 2 < n && sMu[a + 1] < 0.0f) {
                    float t1 = 0.0f, t2 = 0.0f;
                    if (friction && mu > 0.0f) {
                        ulong pm = sPatchMask[a];
                        float load = sGrad[a];
                        if (pm != 0ull && pm != (1ull << uint(a))) {
                            load = 0.0f;
                            for (int b = 0; b < n; ++b) {
                                if ((pm & (1ull << uint(b))) != 0ull) load += sGrad[b];
                            }
                        }
                        const float radius = max(mu * load, 0.0f);
                        t1 = sY[a + 1] - step * sGrad[a + 1];
                        t2 = sY[a + 2] - step * sGrad[a + 2];
                        const float mag = sqrt(t1 * t1 + t2 * t2);
                        if (mag > radius) {
                            const float sc = (mag > 0.0f) ? (radius / mag) : 0.0f;
                            t1 *= sc;
                            t2 *= sc;
                        }
                    }
                    rdot += sGrad[a + 1] * (t1 - sX[a + 1]) + sGrad[a + 2] * (t2 - sX[a + 2]);
                    moved = max(moved, max(fabs(t1 - sX[a + 1]), fabs(t2 - sX[a + 2])));
                    sGrad[a + 1] = t1;
                    sGrad[a + 2] = t2;
                }
            }
            rdot = simd_sum(rdot);
            moved = simd_max(moved);
            float thetaNext = 0.5f * (-theta * theta + theta * sqrt(theta * theta + 4.0f));
            float beta = theta * (1.0f - theta) / (theta * theta + thetaNext);
            if (rdot > 0.0f) {
                beta = 0.0f;
                thetaNext = 1.0f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float xn0 = sGrad[lane];
            y0 = xn0 + beta * (xn0 - x0);
            x0 = xn0;
            sY[lane] = y0;
            sX[lane] = x0;
            if (active1) {
                const float xn1 = sGrad[lane + 32];
                y1 = xn1 + beta * (xn1 - x1);
                x1 = xn1;
                sY[lane + 32] = y1;
                sX[lane + 32] = x1;
            }
            theta = thetaNext;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (moved * pinchL < PINCH_TOL)
                break;
        }
    }

    // Non-finite safeguard: restore starting impulses if anything went non-finite.
    bool anyBad = false;
    for (int a = int(lane); a < n; a += 32) {
        if (!isfinite(sX[a])) anyBad = true;
    }
    if (simd_any(anyBad)) {
        for (int a = int(lane); a < n; a += 32) sX[a] = sL0[a];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

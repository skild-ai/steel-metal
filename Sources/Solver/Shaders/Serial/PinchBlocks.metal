// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0
//
// GPU-resident Pinch Block detection and exact Delassus block solve (ported from newton#58).
//
// A contact sweep fixes one contact at a time, so a light body (link or free body) squeezed
// between heavy jaws converges at their mass ratio. Pinch blocks detect opposed grasps on
// light bodies automatically on the GPU, assemble their exact Delassus matrix G = J H^-1 J^T,
// and solve each block with Nesterov Accelerated Projected Gradient + gradient restart.
// Worlds without a pinched body early-exit in < 1 us with zero CPU/GPU synchronization.

constant constexpr int PINCH_KMAX = 64;        // max candidate contacts per world
constant constexpr int PINCH_KG = 16;          // max contacts per block (48 rows: always fits SRAM)
constant constexpr int PINCH_NB = 3 * PINCH_KG; // max rows per block (48)
constant constexpr int PINCH_GCAP = (PINCH_KMAX / PINCH_KG) * PINCH_NB * PINCH_NB;
constant constexpr float PINCH_TAU = 0.75f;    // diagonal share threshold (mass ratio > 3)
constant constexpr float PINCH_OPPOSE = 0.5f;  // convex hull distance-to-origin threshold (>120 deg)
constant constexpr int PINCH_FW_STEPS = 8;     // Frank-Wolfe iterations for convex-hull test
constant constexpr float PINCH_COUPLING = 0.05f;
constant constexpr int PINCH_INNER_MAX = 64;
constant constexpr float PINCH_TOL = 1.0e-5f;
constant constexpr int PINCH_SHG = PINCH_NB * PINCH_NB; // every block (<= 48 rows) keeps G in SRAM

// Octahedral unit-vector decoder (pairs with steel_pinch_encode_normal in Solver.metal).
inline float3 steel_pinch_decode_normal(uint bits) {
    float2 p = float2(float(bits & 0xFFFFu) / 65535.0f, float((bits >> 16u) & 0xFFFFu) / 65535.0f) * 2.0f - 1.0f;
    float3 n = float3(p.x, p.y, 1.0f - fabs(p.x) - fabs(p.y));
    if (n.z < 0.0f) {
        float2 s = float2(n.x >= 0.0f ? 1.0f : -1.0f, n.y >= 0.0f ? 1.0f : -1.0f);
        n.xy = (1.0f - fabs(n.yx)) * s;
    }
    float len = length(n);
    return len > 1e-12f ? (n / len) : float3(0.0f, 0.0f, 1.0f);
}

// Dot product G_ab = J_a * Y_b over overlapping articulation blocks of rows ga, gb.
inline float steel_pinch_row_dot(uint ga,
                                 uint gb,
                                 const device int* rowBlockMeta,
                                 const device float* rowJ,
                                 const device float* rowY) {
#if STEEL_FACTOR_ROWS
    // Factor-coordinate rows store sparse (z_value, world_local_dof) pairs in rowY.
    const device float2* Ea = (const device float2*)(rowY + ga * ROW_STRIDE);
    const device float2* Eb = (const device float2*)(rowY + gb * ROW_STRIDE);
    const int na = rowBlockMeta[ga * 8 + 7];
    const int nb = rowBlockMeta[gb * 8 + 7];
    float sum = 0.0f;
    for (int ea = 0; ea < na; ++ea) {
        const uint da = as_type<uint>(Ea[ea].y);
        const float va = Ea[ea].x;
        for (int eb = 0; eb < nb; ++eb) {
            if (as_type<uint>(Eb[eb].y) == da) {
                sum += va * Eb[eb].x;
            }
        }
    }
    return sum;
#else
    const int a0 = rowBlockMeta[ga * 8 + 0], aw0 = rowBlockMeta[ga * 8 + 1];
    const int a1 = rowBlockMeta[ga * 8 + 2], aw1 = rowBlockMeta[ga * 8 + 3];
    const int b0 = rowBlockMeta[gb * 8 + 0], bw0 = rowBlockMeta[gb * 8 + 1];
    const int b1 = rowBlockMeta[gb * 8 + 2], bw1 = rowBlockMeta[gb * 8 + 3];
    const device float* Ja = rowJ + ga * ROW_STRIDE;
    const device float* Yb = rowY + gb * ROW_STRIDE;
    float sum = 0.0f;
    if (aw0 > 0 && bw0 > 0 && a0 == b0) {
        for (int d = 0; d < aw0; ++d) sum += Ja[d] * Yb[d];
    }
    if (aw0 > 0 && bw1 > 0 && a0 == b1) {
        for (int d = 0; d < aw0; ++d) sum += Ja[d] * Yb[BLOCK_DOFS + d];
    }
    if (aw1 > 0 && bw0 > 0 && a1 == b0) {
        for (int d = 0; d < aw1; ++d) sum += Ja[BLOCK_DOFS + d] * Yb[d];
    }
    if (aw1 > 0 && bw1 > 0 && a1 == b1) {
        for (int d = 0; d < aw1; ++d) sum += Ja[BLOCK_DOFS + d] * Yb[BLOCK_DOFS + d];
    }
    return sum;
#endif
}

inline int steel_pinch_uf_find(threadgroup int* uf, int x) {
    while (uf[x] != x) {
        uf[x] = uf[uf[x]];
        x = uf[x];
    }
    return x;
}

// Kernel 1: Per-world pinch candidate detection, Frank-Wolfe opposition test, coupling-graph
// connected components, static-contact attachment for pinched free bodies, exact Delassus block
// G = J H^-1 J^T assembly, and 20-step power-iteration Lipschitz constant L.
// Launch: grid = (worldCount, 1, 1), threadsPerThreadgroup = (32, 1, 1) (1 simdgroup per world).
kernel void steel_pinch_detect_and_build(constant Params& P [[buffer(0)]],
                                         const device int* rowBlockMeta [[buffer(1)]],
                                         const device int* rowCount [[buffer(2)]],
                                         const device float* rowJacobian [[buffer(3)]],
                                         const device float* rowY [[buffer(4)]],
                                         const device float* rowDiag [[buffer(5)]],
                                         const device int* rowType [[buffer(6)]],
                                         const device int* rowParent [[buffer(7)]],
                                         const device float* rowMu [[buffer(8)]],
                                         const device int2* rowBodies [[buffer(9)]],
                                         const device int* bodyJoint [[buffer(10)]],
                                         const device int* jointArticulation [[buffer(11)]],
                                         const device int* artRootIsFree [[buffer(12)]],
                                         device int* blkNg [[buffer(13)]],
                                         device int* blkGs [[buffer(14)]],
                                         device int* blkGoff [[buffer(15)]],
                                         device int* blkRowId [[buffer(16)]],
                                         device float* blkMu [[buffer(17)]],
                                         device float* blkCreg [[buffer(18)]],
                                         device float* blkL [[buffer(19)]],
                                         device float* blkG [[buffer(20)]],
                                         device int* blkStatus [[buffer(21)]],
                                         threadgroup float* sDense [[threadgroup(0)]],
                                         uint w [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    if (w >= P.worldCount)
        return;

    const int m = min(rowCount[w], int(MAX_ROWS));
    if (lane == 0) {
        blkNg[w] = 0;
        blkStatus[w] = 0;
    }
    if (m < 6)
        return;

#if STEEL_FACTOR_ROWS
    const device float* rowJ = rowY;
#else
    const device float* rowJ = rowJacobian;
#endif
    const uint rowBase = w * MAX_ROWS;
    const uint normBase = P.worldCount * MAX_ROWS + rowBase;
    const int nD = int(P.dofCount / P.worldCount);
    const int dofBase = int(w) * nD;

    threadgroup int candRow[PINCH_KMAX];
    threadgroup int candFlag[PINCH_KMAX]; // bit 0: side 0 (>tau), bit 1: side 1 (>tau)
    threadgroup int candBodyA[PINCH_KMAX];
    threadgroup int candBodyB[PINCH_KMAX];
    threadgroup float3 candNorm[PINCH_KMAX];
    threadgroup int candCore[PINCH_KMAX];
    threadgroup int uf[PINCH_KMAX];
    threadgroup int testedBodies[PINCH_KMAX];
    threadgroup int testedPinched[PINCH_KMAX];
    threadgroup float gnnDiag[PINCH_KMAX];
    threadgroup float sG[PINCH_NB];
    threadgroup float sY[PINCH_NB];
    threadgroup int tgK;
    threadgroup int tgAnyCore;

    if (lane == 0) {
        tgK = 0;
        tgAnyCore = 0;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Scan contact rows for candidate moving-moving contacts where either side holds > PINCH_TAU of diagonal.
    // Supports both single-point contacts (N, T1, T2) and multi-point flat-pad patches (N0..Nk, T1, T2).
    for (int tile = 0; tile < m; tile += 32) {
        const int r = tile + int(lane);
        int flag = 0;
        int ba = -1, bb = -1;
        float3 nrm = float3(0.0f);
        if (r < m) {
            const uint gr = rowBase + uint(r);
            if (rowType[gr] == ROW_CONTACT) {
                const int2 bs = rowBodies[gr];
                ba = bs.x;
                bb = bs.y;
                const int w0 = rowBlockMeta[gr * 8 + 1];
                const int w1 = rowBlockMeta[gr * 8 + 3];
                if (ba >= 0 && bb >= 0 && w0 > 0 && w1 > 0) {
                    float g0 = 0.0f, g1 = 0.0f;
#if STEEL_FACTOR_ROWS
                    const int a0 = rowBlockMeta[gr * 8 + 0] - dofBase;
                    const int a1 = rowBlockMeta[gr * 8 + 2] - dofBase;
                    const device float2* E = (const device float2*)(rowY + gr * ROW_STRIDE);
                    const int ne = rowBlockMeta[gr * 8 + 7];
                    for (int e = 0; e < ne; ++e) {
                        const int dof = int(as_type<uint>(E[e].y));
                        const float v2 = E[e].x * E[e].x;
                        if (dof >= a0 && dof < a0 + w0) g0 += v2;
                        else if (dof >= a1 && dof < a1 + w1) g1 += v2;
                    }
#else
                    const device float* Jr = rowJ + gr * ROW_STRIDE;
                    const device float* Yr = rowY + gr * ROW_STRIDE;
                    for (int d = 0; d < w0; ++d) g0 += Jr[d] * Yr[d];
                    for (int d = 0; d < w1; ++d) g1 += Jr[BLOCK_DOFS + d] * Yr[BLOCK_DOFS + d];
#endif
                    const float tot = g0 + g1;
                    if (tot > 0.0f && g0 > 0.0f && g1 > 0.0f) {
                        if (g0 > PINCH_TAU * tot) flag |= 1;
                        if (g1 > PINCH_TAU * tot) flag |= 2;
                        if (flag != 0) {
                            nrm = steel_pinch_decode_normal(as_type<uint>(rowBodies[normBase + uint(r)].x));
                        }
                    }
                }
            }
        }
        // Prefix-sum append in exact row order across the 32 lanes.
        const uint has = (flag != 0) ? 1u : 0u;
        const uint off = simd_prefix_exclusive_sum(has);
        const uint tileTotal = simd_sum(has);
        const int baseK = tgK;
        if (has != 0u) {
            const int slot = baseK + int(off);
            if (slot < PINCH_KMAX) {
                candRow[slot] = r;
                candFlag[slot] = flag;
                candBodyA[slot] = ba;
                candBodyB[slot] = bb;
                candNorm[slot] = nrm;
                candCore[slot] = 0;
            } else if (lane == 0 || slot == PINCH_KMAX) {
                blkStatus[w] |= 4; // STATUS_CANDIDATES_FULL
            }
        }
        if (lane == 0) tgK = min(baseK + int(tileTotal), PINCH_KMAX);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int k = tgK;
    if (k < 2)
        return;

    // 2. Frank-Wolfe convex-hull opposition test on each flagged body (exact newton#58 _hull_distance).
    if (lane == 0) {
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
                    // Run PINCH_FW_STEPS of Frank-Wolfe with exact line search on body's candidate push normals.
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
                    if (nTested < PINCH_KMAX) {
                        testedBodies[nTested] = body;
                        testedPinched[nTested] = isPinched;
                        nTested++;
                    }
                }
                if (isPinched != 0) {
                    candCore[p] = 1;
                    tgAnyCore = 1;
                }
            }
        }
        for (int p = 0; p < k; ++p) {
            uf[p] = p;
            gnnDiag[p] = max(rowDiag[rowBase + uint(candRow[p])], 0.0f);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (tgAnyCore == 0)
        return;

    // 3. Build coupling graph (c = |G_pq| / sqrt(G_pp G_qq) >= PINCH_COUPLING) & Union-Find components.
#if STEEL_FACTOR_ROWS
    for (int d = int(lane); d < nD; d += 32) sDense[d] = 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
    for (int p = 0; p < k; ++p) {
        const uint gp = rowBase + uint(candRow[p]);
        const float dp = gnnDiag[p];
        if (dp <= 0.0f) continue;
#if STEEL_FACTOR_ROWS
        const device float2* Ep = (const device float2*)(rowY + gp * ROW_STRIDE);
        const int np = rowBlockMeta[gp * 8 + 7];
        for (int e = int(lane); e < np; e += 32) sDense[as_type<uint>(Ep[e].y)] = Ep[e].x;
        simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
        // Test q in (p+1 ..< k) across the 32 lanes in parallel, then merge on lane 0.
        for (int qTile = p + 1; qTile < k; qTile += 32) {
            const int q = qTile + int(lane);
            bool coupled = false;
            if (q < k && gnnDiag[q] > 0.0f) {
                const uint gq = rowBase + uint(candRow[q]);
#if STEEL_FACTOR_ROWS
                const device float2* Eq = (const device float2*)(rowY + gq * ROW_STRIDE);
                const int nq = rowBlockMeta[gq * 8 + 7];
                float gpq = 0.0f;
                for (int e = 0; e < nq; ++e) gpq += Eq[e].x * sDense[as_type<uint>(Eq[e].y)];
#else
                const float gpq = steel_pinch_row_dot(gp, gq, rowBlockMeta, rowJ, rowY);
#endif
                const float denom = sqrt(dp * gnnDiag[q]);
                if (denom > 1.0e-20f && fabs(gpq) >= PINCH_COUPLING * denom)
                    coupled = true;
            }
            uint mask = simd_or(coupled ? (1u << lane) : 0u);
            if (lane == 0) {
                while (mask != 0u) {
                    const uint bit = ctz(mask);
                    mask &= (mask - 1u);
                    const int qHit = qTile + int(bit);
                    const int rp = steel_pinch_uf_find(uf, p);
                    const int rq = steel_pinch_uf_find(uf, qHit);
                    if (rp != rq) {
                        if (rp < rq) uf[rq] = rp; else uf[rp] = rq;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
#if STEEL_FACTOR_ROWS
        for (int e = int(lane); e < np; e += 32) sDense[as_type<uint>(Ep[e].y)] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }

    // 4. Collect connected components holding >= 2 contacts and >= 1 core contact, attach static contacts
    // of any pinched free body (exact newton#58 _attach rule), and split > PINCH_KG into blocks.
    device int* wGs = blkGs + w * (PINCH_KMAX + 1);
    device int* wGoff = blkGoff + w * (PINCH_KMAX + 1);
    device int* wRowId = blkRowId + w * (3 * PINCH_KMAX);
    device float* wMu = blkMu + w * (3 * PINCH_KMAX);
    device float* wCreg = blkCreg + w * (3 * PINCH_KMAX);
    device float* wL = blkL + w * PINCH_KMAX;
    device float* wG = blkG + w * PINCH_GCAP;

    threadgroup int blkContactRows[PINCH_KMAX];
    threadgroup int tgNg;
    if (lane == 0) {
        wGs[0] = 0;
        wGoff[0] = 0;
        int g = 0;
        int nOut = 0;
        int flags = blkStatus[w];
        for (int root = 0; root < k; ++root) {
            if (steel_pinch_uf_find(uf, root) != root) continue;
            int size = 0, hasCore = 0;
            for (int p = 0; p < k; ++p) {
                if (steel_pinch_uf_find(uf, p) == root) {
                    size++;
                    if (candCore[p] != 0) hasCore = 1;
                }
            }
            if (size < 2 || hasCore == 0) continue;
            if (size > PINCH_KG) flags |= 1; // STATUS_OVERFLOW

            const int start = nOut;
            for (int p = 0; p < k; ++p) {
                if (steel_pinch_uf_find(uf, p) == root && nOut < PINCH_KMAX) {
                    blkContactRows[nOut++] = candRow[p];
                }
            }

            // Attach static-geometry contacts of any pinched free body in this component.
            bool hasFree = false;
            for (int i = start; i < nOut; ++i) {
                const uint gr = rowBase + uint(blkContactRows[i]);
                const int2 bs = rowBodies[gr];
                if (bs.x >= 0) {
                    const int jx = bodyJoint[bs.x];
                    if (jx >= 0 && artRootIsFree[jointArticulation[jx]] != 0) hasFree = true;
                }
                if (bs.y >= 0) {
                    const int jy = bodyJoint[bs.y];
                    if (jy >= 0 && artRootIsFree[jointArticulation[jy]] != 0) hasFree = true;
                }
            }
            if (hasFree) {
                for (int r = 0; r < m && nOut < PINCH_KMAX; ++r) {
                    const uint gr = rowBase + uint(r);
                    if (rowType[gr] != ROW_CONTACT || rowDiag[gr] <= 0.0f) continue;
                    const int2 bs = rowBodies[gr];
                    if ((bs.x >= 0) == (bs.y >= 0)) continue; // want moving-vs-static only
                    const int body = (bs.x >= 0) ? bs.x : bs.y;
                    const int jb = bodyJoint[body];
                    if (jb < 0 || artRootIsFree[jointArticulation[jb]] == 0) continue;
                    bool inComp = false;
                    for (int i = start; i < nOut; ++i) {
                        const int2 b2 = rowBodies[rowBase + uint(blkContactRows[i])];
                        if (b2.x == body || b2.y == body) { inComp = true; break; }
                    }
                    if (!inComp) continue;
                    bool already = false;
                    for (int i = 0; i < nOut; ++i) {
                        if (blkContactRows[i] == r) { already = true; break; }
                    }
                    if (!already) {
                        if (nOut - start < PINCH_KG) {
                            blkContactRows[nOut++] = r;
                        } else {
                            flags |= 1;
                        }
                    }
                }
            }

            // Pack row table for this component, splitting into consecutive blocks of <= PINCH_NB rows.
            // Each contact normal row r emits its normal row + any attached friction pair (rowParent == r).
            int first = start;
            while (first < nOut) {
                const int last = min(first + PINCH_KG, nOut);
                const int rowStart = (g == 0) ? 0 : wGs[g];
                int rowCursor = rowStart;
                for (int c = first; c < last && rowCursor < 3 * PINCH_KMAX; ++c) {
                    const int r = blkContactRows[c];
                    const uint gr = rowBase + uint(r);
                    // Find attached friction pair (t1, t2) with rowParent == r (single-point or primary patch normal).
                    int t1 = -1, t2 = -1;
                    for (int tr = r + 1; tr < min(m, r + 16); ++tr) {
                        const uint gtr = rowBase + uint(tr);
                        if (rowType[gtr] == ROW_FRICTION && rowParent[gtr] == r) {
                            if (t1 < 0) t1 = tr;
                            else if (t2 < 0) { t2 = tr; break; }
                        }
                    }
                    const int need = (t1 >= 0 && t2 >= 0) ? 3 : 1;
                    if (rowCursor - rowStart + need > PINCH_NB) break;
                    // Encode row kind in blkRowId high bits? No, store normal row id directly;
                    // wCreg >= 0 marks normal row, wMu > 0 marks primary normal followed by 2 tangent rows,
                    // wMu < 0 marks tangent row (encoded as -(normalLocalSlot + 1)).
                    const int nLocal = rowCursor - rowStart;
                    wRowId[rowCursor] = r;
                    wCreg[rowCursor] = P.contactRegularization;
                    wMu[rowCursor] = (t1 >= 0 && t2 >= 0) ? max(rowMu[rowBase + uint(t1)], 0.0f) : 0.0f;
                    rowCursor++;
                    if (t1 >= 0 && t2 >= 0) {
                        wRowId[rowCursor] = t1;
                        wCreg[rowCursor] = 0.0f;
                        wMu[rowCursor] = -float(nLocal + 1); // tangent 1 of normal nLocal
                        rowCursor++;
                        wRowId[rowCursor] = t2;
                        wCreg[rowCursor] = 0.0f;
                        wMu[rowCursor] = -float(nLocal + 1); // tangent 2 of normal nLocal
                        rowCursor++;
                    }
                }
                const int n = rowCursor - rowStart;
                if (n <= 0 || wGoff[g] + n * n > PINCH_GCAP) {
                    flags |= 1;
                    break;
                }
                wGoff[g + 1] = wGoff[g] + n * n;
                g++;
                wGs[g] = rowCursor; // wGs stores cumulative row offsets!
                first = last;
            }
        }
        tgNg = g;
        blkNg[w] = g;
        blkStatus[w] = flags;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int ng = tgNg;
    if (ng == 0)
        return;

    // 5. Assemble exact Delassus matrix G = J Y and 20-step power-iteration Lipschitz constant L per block.
    for (int g = 0; g < ng; ++g) {
        const int base = wGs[g];
        const int n = wGs[g + 1] - base;
        device float* Gg = wG + wGoff[g];

        // Assemble exact n x n symmetric Delassus matrix G_ab = J_a * Y_b (O(na + nb) via sDense scatter).
        for (int a = 0; a < n; ++a) {
            const uint ga = rowBase + uint(wRowId[base + a]);
#if STEEL_FACTOR_ROWS
            const device float2* Ea = (const device float2*)(rowY + ga * ROW_STRIDE);
            const int na = rowBlockMeta[ga * 8 + 7];
            for (int e = int(lane); e < na; e += 32) sDense[as_type<uint>(Ea[e].y)] = Ea[e].x;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int b = a + int(lane); b < n; b += 32) {
                const uint gb = rowBase + uint(wRowId[base + b]);
                const device float2* Eb = (const device float2*)(rowY + gb * ROW_STRIDE);
                const int nb = rowBlockMeta[gb * 8 + 7];
                float val = 0.0f;
                for (int e = 0; e < nb; ++e) val += Eb[e].x * sDense[as_type<uint>(Eb[e].y)];
                Gg[a * n + b] = val;
                if (b != a) Gg[b * n + a] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = int(lane); e < na; e += 32) sDense[as_type<uint>(Ea[e].y)] = 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
#else
            for (int b = a + int(lane); b < n; b += 32) {
                const uint gb = rowBase + uint(wRowId[base + b]);
                const float val = steel_pinch_row_dot(ga, gb, rowBlockMeta, rowJ, rowY);
                Gg[a * n + b] = val;
                if (b != a) Gg[b * n + a] = val;
            }
#endif
        }
        simdgroup_barrier(mem_flags::mem_device);

        // Exact newton#58 lipschitz_snippet: non-symmetric starting vector + 20 power iterations capped by Gershgorin.
        for (int a = int(lane); a < n; a += 32) {
            sG[a] = 1.0f + 0.37f * float((a * 7) % 5);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float lg = 0.0f;
        for (int a = int(lane); a < n; a += 32) {
            float rowSum = wCreg[base + a];
            for (int b = 0; b < n; ++b) rowSum += fabs(Gg[a * n + b]);
            lg = max(lg, rowSum);
        }
        lg = simd_max(lg);

        float lmax = 0.0f;
        for (int it = 0; it < 20; ++it) {
            float nrm = 0.0f;
            for (int a = int(lane); a < n; a += 32) {
                float acc = wCreg[base + a] * sG[a];
                for (int b = 0; b < n; ++b) acc += Gg[a * n + b] * sG[b];
                sY[a] = acc;
                nrm += acc * acc;
            }
            nrm = sqrt(max(simd_sum(nrm), 1.0e-30f));
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float dp = 0.0f, gg = 0.0f;
            for (int a = int(lane); a < n; a += 32) {
                dp += sG[a] * sY[a];
                gg += sG[a] * sG[a];
            }
            lmax = simd_sum(dp) / max(simd_sum(gg), 1.0e-30f);
            for (int a = int(lane); a < n; a += 32) {
                sG[a] = sY[a] / nrm;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        lmax = min(1.25f * lmax, lg);
        if (!(lmax > 0.0f)) lmax = lg;
        if (lane == 0) {
            wL[g] = max(lmax, 1.0e-20f);
        }
    }
}

// Kernel 2: Solve all pinch blocks of each world with Nesterov Accelerated Projected Gradient
// + gradient restart (exact newton#58 solve_snippet), updating rowLambda and vOut.
// Launch: grid = (worldCount, 1, 1), threadsPerThreadgroup = (32, 1, 1) (1 simdgroup per world).
kernel void steel_pinch_solve(constant Params& P [[buffer(0)]],
                              const device int* rowBlockMeta [[buffer(1)]],
                              const device float* rowJacobian [[buffer(2)]],
                              const device float* rowY [[buffer(3)]],
                              const device float* rowRhs [[buffer(4)]],
                              device float* rowLambda [[buffer(5)]],
                              device float* vOut [[buffer(6)]],
                              const device int* dofArticulation [[buffer(7)]],
                              const device int* artDofStart [[buffer(8)]],
                              const device int* artDofCount [[buffer(9)]],
                              const device int* artLStart [[buffer(10)]],
                              const device float* Lbuf [[buffer(11)]],
                              const device int* blkNg [[buffer(12)]],
                              const device int* blkGs [[buffer(13)]],
                              const device int* blkGoff [[buffer(14)]],
                              const device int* blkRowId [[buffer(15)]],
                              const device float* blkMu [[buffer(16)]],
                              const device float* blkCreg [[buffer(17)]],
                              const device float* blkL [[buffer(18)]],
                              const device float* blkG [[buffer(19)]],
                              threadgroup float* sV [[threadgroup(0)]],
                              uint w [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (w >= P.worldCount)
        return;
    const int ng = blkNg[w];
    if (ng <= 0)
        return;

    const int nD = int(P.dofCount / P.worldCount);
    const int dofBase = int(w) * nD;
    const uint rowBase = w * MAX_ROWS;

    for (int d = int(lane); d < nD; d += 32)
        sV[d] = vOut[dofBase + d];
    simdgroup_barrier(mem_flags::mem_threadgroup);

#if STEEL_FACTOR_ROWS
    steel_factor_velocity<32>(true, sV, dofBase, nD, lane, dofArticulation, artDofStart, artDofCount, artLStart, Lbuf);
    const device float* rowJ = rowY;
#else
    const device float* rowJ = rowJacobian;
#endif

    const device int* wGs = blkGs + w * (PINCH_KMAX + 1);
    const device int* wGoff = blkGoff + w * (PINCH_KMAX + 1);
    const device int* wRowId = blkRowId + w * (3 * PINCH_KMAX);
    const device float* wMu = blkMu + w * (3 * PINCH_KMAX);
    const device float* wCreg = blkCreg + w * (3 * PINCH_KMAX);
    const device float* wL = blkL + w * PINCH_KMAX;
    const device float* wG = blkG + w * PINCH_GCAP;

    const float cregScale = (P.velocityPass == 0) ? 1.0f : 0.0f;
    const bool friction = (P.frictionEnabled != 0);

    threadgroup float sU[PINCH_NB];
    threadgroup float sL0[PINCH_NB];
    threadgroup float sX[PINCH_NB];
    threadgroup float sY[PINCH_NB];
    threadgroup float sGrad[PINCH_NB];
    threadgroup float sMat[PINCH_SHG];

    for (int g = 0; g < ng; ++g) {
        const int base = wGs[g];
        const int n = wGs[g + 1] - base;
        const device float* Gdev = wG + wGoff[g];
        const bool fast32 = (n <= 32);
        const bool useSramG = (n * n <= PINCH_SHG);
        if (fast32) {
            // Store transposed with stride 33 so lane `a` reads sMat[b * 33 + a] with zero bank conflicts.
            for (int e = int(lane); e < n * n; e += 32) {
                const int r = e / n;
                const int c = e - r * n;
                sMat[c * 33 + r] = Gdev[e];
            }
        } else if (useSramG) {
            for (int e = int(lane); e < n * n; e += 32) sMat[e] = Gdev[e];
        }

        // Compute current velocity error u_a = J_a * v + rhs_a and capture starting impulses sL0.
        for (int a = int(lane); a < n; a += 32) {
            const uint ga = rowBase + uint(wRowId[base + a]);
            float u = rowRhs[ga];
#if STEEL_FACTOR_ROWS
            const device float2* E = (const device float2*)(rowY + ga * ROW_STRIDE);
            const int ne = rowBlockMeta[ga * 8 + 7];
            for (int e = 0; e < ne; ++e) {
                u += E[e].x * sV[as_type<uint>(E[e].y)];
            }
#else
            const int b0 = rowBlockMeta[ga * 8 + 0] - dofBase, w0 = rowBlockMeta[ga * 8 + 1];
            const int b1 = rowBlockMeta[ga * 8 + 2] - dofBase, w1 = rowBlockMeta[ga * 8 + 3];
            const device float* Ja = rowJ + ga * ROW_STRIDE;
            for (int d = 0; d < w0; ++d) u += Ja[d] * sV[b0 + d];
            if (w1 > 0) {
                for (int d = 0; d < w1; ++d) u += Ja[BLOCK_DOFS + d] * sV[b1 + d];
            }
#endif
            sU[a] = u;
            const float l0 = rowLambda[ga];
            sL0[a] = l0;
            sX[a] = l0;
            sY[a] = l0;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const float pinchL = wL[g];
        const float step = 1.0f / pinchL;
        float theta = 1.0f;

        if (fast32) {
            // Zero-barrier register-resident fast path: each lane owns row a = lane.
            const int a = int(lane);
            const bool active = (a < n);
            const float u_a = active ? sU[a] : 0.0f;
            const float l0_a = active ? sL0[a] : 0.0f;
            const float mu_a = active ? wMu[base + a] : 0.0f;
            const float creg_a = active ? (cregScale * wCreg[base + a]) : 0.0f;
            const bool isNormal = active && (mu_a >= 0.0f);
            const int nSlot = (active && mu_a < 0.0f) ? (int(-mu_a + 0.5f) - 1) : -1;
            const float parentMu = (nSlot >= 0) ? wMu[base + nSlot] : 0.0f;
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
                const float parentXn = simd_shuffle(xn_a, ushort(max(nSlot, 0)));
                const float partnerCand = simd_shuffle(cand_a, ushort(isT1 ? (a + 1) : max(a - 1, 0)));
                if (isT1 || isT2) {
                    if (friction && parentMu > 0.0f) {
                        const float radius = max(parentMu * parentXn, 0.0f);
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
            // n in (33..48): always fits 100% in SRAM (sMat), 2 barriers/iter via merged normal+tangent projection.
            for (int it = 0; it < PINCH_INNER_MAX; ++it) {
                for (int a = int(lane); a < n; a += 32) {
                    float acc = sU[a] + (cregScale * wCreg[base + a]) * sY[a];
                    const int rowOff = a * n;
                    for (int b = 0; b < n; ++b) acc += sMat[rowOff + b] * (sY[b] - sL0[b]);
                    sGrad[a] = acc;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                float rdot = 0.0f;
                float moved = 0.0f;
                for (int a = int(lane); a < n; a += 32) {
                    const float mu = wMu[base + a];
                    if (mu >= 0.0f) {
                        const float xn = max(sY[a] - step * sGrad[a], 0.0f);
                        rdot += sGrad[a] * (xn - sX[a]);
                        moved = max(moved, fabs(xn - sX[a]));
                        sGrad[a] = xn;
                        if (a + 2 < n && wMu[base + a + 1] < 0.0f) {
                            float t1 = 0.0f, t2 = 0.0f;
                            if (friction && mu > 0.0f) {
                                const float radius = max(mu * xn, 0.0f);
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
                for (int a = int(lane); a < n; a += 32) {
                    const float xn = sGrad[a];
                    sY[a] = xn + beta * (xn - sX[a]);
                    sX[a] = xn;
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

        // Write updated impulses and apply delta-v = sum_a Y_a * (x_a - l0_a) into sV.
        for (int a = int(lane); a < n; a += 32) {
            const uint ga = rowBase + uint(wRowId[base + a]);
            rowLambda[ga] = sX[a];
        }
        for (int a = 0; a < n; ++a) {
            const float dl = sX[a] - sL0[a];
            if (dl == 0.0f) continue;
            const uint ga = rowBase + uint(wRowId[base + a]);
#if STEEL_FACTOR_ROWS
            const device float2* E = (const device float2*)(rowY + ga * ROW_STRIDE);
            const int ne = rowBlockMeta[ga * 8 + 7];
            for (int e = int(lane); e < ne; e += 32) {
                sV[as_type<uint>(E[e].y)] += E[e].x * dl;
            }
#else
            const int b0 = rowBlockMeta[ga * 8 + 0] - dofBase, w0 = rowBlockMeta[ga * 8 + 1];
            const int b1 = rowBlockMeta[ga * 8 + 2] - dofBase, w1 = rowBlockMeta[ga * 8 + 3];
            const device float* Ya = rowY + ga * ROW_STRIDE;
            for (int d = int(lane); d < w0; d += 32) sV[b0 + d] += Ya[d] * dl;
            if (w1 > 0) {
                for (int d = int(lane); d < w1; d += 32) sV[b1 + d] += Ya[BLOCK_DOFS + d] * dl;
            }
#endif
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

#if STEEL_FACTOR_ROWS
    steel_factor_velocity<32>(false, sV, dofBase, nD, lane, dofArticulation, artDofStart, artDofCount, artLStart, Lbuf);
#endif
    for (int d = int(lane); d < nD; d += 32)
        vOut[dofBase + d] = sV[d];
}

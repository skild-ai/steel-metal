// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0
//
// Serial-solver (Immediate & Propagation) GPU adapter for Shared/PinchBlockCore.metal.
//
// Detects opposed grasps on light bodies automatically on the GPU, assembles their exact
// Delassus matrix G = J H^-1 J^T (for both sparse factor-coordinate and dense J/Y rows),
// and solves each block with the shared Nesterov APG solver. Worlds without a pinched body
// early-exit on the GPU with zero CPU/GPU synchronization.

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

// Dot product G_ab = J_a * Y_b over overlapping articulation blocks of rows ga, gb (dense J/Y path).
inline float steel_pinch_row_dot(uint ga,
                                 uint gb,
                                 const device int* rowBlockMeta,
                                 const device float* rowJ,
                                 const device float* rowY) {
#if STEEL_FACTOR_ROWS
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
                                         const device uint* rowSolveAux [[buffer(22)]],
                                         device ulong* blkPatchMask [[buffer(23)]],
                                         threadgroup float* sDense [[threadgroup(0)]],
                                         uint w [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint nSg [[simdgroups_per_threadgroup]]) {
    if (w >= P.worldCount)
        return;

    const int m = min(rowCount[w], int(MAX_ROWS));
    if (sg == 0 && lane == 0) {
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
    threadgroup int candFlag[PINCH_KMAX];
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
    threadgroup int tgNg;

    if (sg == 0 && lane == 0) {
        tgK = 0;
        tgAnyCore = 0;
        tgNg = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
    // 1. Scan contact rows for candidate moving-moving contacts where either side holds > PINCH_TAU of diagonal.
    for (int tile = 0; tile < m; tile += 32) {
        const int r = tile + int(lane);
        int flag = 0;
        int ba = -1, bb = -1;
        float3 nrm = float3(0.0f);
#if STEEL_FACTOR_ROWS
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
#else
        // Coalesced 32-lane dot products per moving-moving contact row (fast for high-DOF deformables).
        bool eligible = false;
        if (r < m) {
            const uint gr = rowBase + uint(r);
            if (rowType[gr] == ROW_CONTACT) {
                const int2 bs = rowBodies[gr];
                const int w0 = rowBlockMeta[gr * 8 + 1];
                const int w1 = rowBlockMeta[gr * 8 + 3];
                if (bs.x >= 0 && bs.y >= 0 && w0 > 0 && w1 > 0) {
                    eligible = true;
                }
            }
        }
        uint eligMask = simd_or(eligible ? (1u << lane) : 0u);
        while (eligMask != 0u) {
            const uint bit = ctz(eligMask);
            eligMask &= (eligMask - 1u);
            const int rr = tile + int(bit);
            const uint gr = rowBase + uint(rr);
            const int w0 = rowBlockMeta[gr * 8 + 1];
            const int w1 = rowBlockMeta[gr * 8 + 3];
            const device float* Jr = rowJ + gr * ROW_STRIDE;
            const device float* Yr = rowY + gr * ROW_STRIDE;
            float s0 = 0.0f, s1 = 0.0f;
            for (int d = int(lane); d < w0; d += 32) s0 += Jr[d] * Yr[d];
            for (int d = int(lane); d < w1; d += 32) s1 += Jr[BLOCK_DOFS + d] * Yr[BLOCK_DOFS + d];
            const float g0 = simd_sum(s0);
            const float g1 = simd_sum(s1);
            if (lane == bit) {
                const float tot = g0 + g1;
                if (tot > 0.0f && g0 > 0.0f && g1 > 0.0f) {
                    if (g0 > PINCH_TAU * tot) flag |= 1;
                    if (g1 > PINCH_TAU * tot) flag |= 2;
                    if (flag != 0) {
                        const int2 bs = rowBodies[gr];
                        ba = bs.x;
                        bb = bs.y;
                        nrm = steel_pinch_decode_normal(as_type<uint>(rowBodies[normBase + uint(rr)].x));
                    }
                }
            }
        }
#endif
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
                blkStatus[w] |= 4;
            }
        }
        if (lane == 0) tgK = min(baseK + int(tileTotal), PINCH_KMAX);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int k = tgK;
    if (k >= 2) {

    // 2. Shared Frank-Wolfe convex-hull opposition test on each flagged body.
    if (lane == 0) {
        tgAnyCore = steel_pinch_fw_mark_core(k, candFlag, candBodyA, candBodyB, candNorm,
                                             testedBodies, testedPinched, candCore);
        for (int p = 0; p < k; ++p) {
            uf[p] = p;
            gnnDiag[p] = max(rowDiag[rowBase + uint(candRow[p])], 0.0f);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (tgAnyCore != 0) {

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
        for (int qTile = p + 1; qTile < k; qTile += 32) {
            const int q = qTile + int(lane);
            bool coupled = false;
            if (q < k && gnnDiag[q] > 0.0f) {
                const uint gq = rowBase + uint(candRow[q]);
                const device float2* Eq = (const device float2*)(rowY + gq * ROW_STRIDE);
                const int nq = rowBlockMeta[gq * 8 + 7];
                float gpq = 0.0f;
                for (int e = 0; e < nq; ++e) gpq += Eq[e].x * sDense[as_type<uint>(Eq[e].y)];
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
        for (int e = int(lane); e < np; e += 32) sDense[as_type<uint>(Ep[e].y)] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
#else
        const int p0 = rowBlockMeta[gp * 8 + 0], pw0 = rowBlockMeta[gp * 8 + 1];
        const int p1 = rowBlockMeta[gp * 8 + 2], pw1 = rowBlockMeta[gp * 8 + 3];
        const device float* Jp = rowJ + gp * ROW_STRIDE;
        for (int d = int(lane); d < pw0; d += 32) sDense[d] = Jp[d];
        for (int d = int(lane); d < pw1; d += 32) sDense[BLOCK_DOFS + d] = Jp[BLOCK_DOFS + d];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int qTile = p + 1; qTile < k; qTile += 32) {
            const int q = qTile + int(lane);
            bool coupled = false;
            if (q < k && gnnDiag[q] > 0.0f) {
                const uint gq = rowBase + uint(candRow[q]);
                const int q0 = rowBlockMeta[gq * 8 + 0], qw0 = rowBlockMeta[gq * 8 + 1];
                const int q1 = rowBlockMeta[gq * 8 + 2], qw1 = rowBlockMeta[gq * 8 + 3];
                const device float* Yq = rowY + gq * ROW_STRIDE;
                float gpq = 0.0f;
                if (pw0 > 0 && qw0 > 0 && p0 == q0) {
                    for (int d = 0; d < pw0; ++d) gpq += sDense[d] * Yq[d];
                }
                if (pw0 > 0 && qw1 > 0 && p0 == q1) {
                    for (int d = 0; d < pw0; ++d) gpq += sDense[d] * Yq[BLOCK_DOFS + d];
                }
                if (pw1 > 0 && qw0 > 0 && p1 == q0) {
                    for (int d = 0; d < pw1; ++d) gpq += sDense[BLOCK_DOFS + d] * Yq[d];
                }
                if (pw1 > 0 && qw1 > 0 && p1 == q1) {
                    for (int d = 0; d < pw1; ++d) gpq += sDense[BLOCK_DOFS + d] * Yq[BLOCK_DOFS + d];
                }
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
#endif
    }

    // 4. Collect connected components, attach static contacts of pinched free bodies, split <= PINCH_KG.
    device int* wGs = blkGs + w * (PINCH_KMAX + 1);
    device int* wGoff = blkGoff + w * (PINCH_KMAX + 1);
    device int* wRowId = blkRowId + w * (3 * PINCH_KMAX);
    device float* wMu = blkMu + w * (3 * PINCH_KMAX);
    device float* wCreg = blkCreg + w * (3 * PINCH_KMAX);
    device float* wL = blkL + w * PINCH_KMAX;
    device float* wG = blkG + w * PINCH_GCAP;
    device ulong* wPatchMask = blkPatchMask + w * (3 * PINCH_KMAX);

    threadgroup int blkContactRows[PINCH_KMAX];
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
            if (size > PINCH_KG) flags |= 1;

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
                    if ((bs.x >= 0) == (bs.y >= 0)) continue;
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
                        if (nOut - start < PINCH_KG) blkContactRows[nOut++] = r;
                        else flags |= 1;
                    }
                }
            }

            int first = start;
            while (first < nOut) {
                const int last = min(first + PINCH_KG, nOut);
                const int rowStart = (g == 0) ? 0 : wGs[g];
                int rowCursor = rowStart;
                for (int c = first; c < last && rowCursor < 3 * PINCH_KMAX; ++c) {
                    const int r = blkContactRows[c];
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
                    const int nLocal = rowCursor - rowStart;
                    const uint gr = rowBase + uint(r);
                    const bool hardTarget = (rowSolveAux[gr] & CONTACT_HARD_TARGET) != 0u;
                    wRowId[rowCursor] = r;
                    // Match steel_solve_row & Newton's ImmediateBlock: g * max(diag - cfm, 0), 0 on hard targets.
                    wCreg[rowCursor] = hardTarget ? 0.0f : (P.contactRegularization * max(rowDiag[gr] - P.cfm, 0.0f));
                    wMu[rowCursor] = (t1 >= 0 && t2 >= 0) ? max(rowMu[rowBase + uint(t1)], 0.0f) : 0.0f;
                    wPatchMask[rowCursor] = 1ull << uint(nLocal);
                    rowCursor++;
                    if (t1 >= 0 && t2 >= 0) {
                        wRowId[rowCursor] = t1;
                        wCreg[rowCursor] = 0.0f;
                        wMu[rowCursor] = -float(nLocal + 1);
                        wPatchMask[rowCursor] = 0ull;
                        rowCursor++;
                        wRowId[rowCursor] = t2;
                        wCreg[rowCursor] = 0.0f;
                        wMu[rowCursor] = -float(nLocal + 1);
                        wPatchMask[rowCursor] = 0ull;
                        rowCursor++;
                    }
                }
                const int n = rowCursor - rowStart;
                // Populate pooled patch-load bitmasks when newtonFriction == 2 (matching steel_friction_load).
                if (P.newtonFriction == 2) {
                    for (int a = 0; a < n; ++a) {
                        if (wMu[rowStart + a] >= 0.0f && a + 2 < n && wMu[rowStart + a + 1] < 0.0f) {
                            const uint gt1 = rowBase + uint(wRowId[rowStart + a + 1]);
                            const int packedLoad = rowBlockMeta[gt1 * 8 + 5];
                            if (packedLoad > 0) {
                                const int firstR = packedLoad >> FP_LOAD_SHIFT;
                                const uint maskR = uint(packedLoad) & ((1u << FP_LOAD_SHIFT) - 1u);
                                ulong pm = 0ull;
                                for (int b = 0; b < n; ++b) {
                                    if (wMu[rowStart + b] >= 0.0f) {
                                        const int rb = wRowId[rowStart + b];
                                        const int dk = rb - firstR;
                                        if (dk >= 0 && dk < FP_LOAD_SHIFT && ((maskR & (1u << uint(dk))) != 0u)) {
                                            pm |= (1ull << uint(b));
                                        }
                                    }
                                }
                                if (pm != 0ull) wPatchMask[rowStart + a] = pm;
                            }
                        }
                    }
                }
                if (n <= 0 || wGoff[g] + n * n > PINCH_GCAP) {
                    flags |= 1;
                    break;
                }
                wGoff[g + 1] = wGoff[g] + n * n;
                g++;
                wGs[g] = rowCursor;
                first = last;
            }
        }
        tgNg = g;
        blkNg[w] = g;
        blkStatus[w] = flags;
    }
    } // end if (tgAnyCore != 0)
    } // end if (k >= 2)
    } // end if (sg == 0)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int ng = tgNg;
    if (ng == 0)
        return;

    // 5. Assemble exact Delassus matrix G = J Y in parallel across all simdgroups, then compute Lipschitz L.
    const int denseStride = max(nD, 2 * int(BLOCK_DOFS));
    threadgroup float* myDense = sDense + int(sg) * denseStride;
#if STEEL_FACTOR_ROWS
    if (sg > 0) {
        for (int d = int(lane); d < nD; d += 32) myDense[d] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
    device int* wGs5 = blkGs + w * (PINCH_KMAX + 1);
    device int* wGoff5 = blkGoff + w * (PINCH_KMAX + 1);
    device int* wRowId5 = blkRowId + w * (3 * PINCH_KMAX);
    device float* wCreg5 = blkCreg + w * (3 * PINCH_KMAX);
    device float* wL5 = blkL + w * PINCH_KMAX;
    device float* wG5 = blkG + w * PINCH_GCAP;

    for (int g = 0; g < ng; ++g) {
        const int base = wGs5[g];
        const int n = wGs5[g + 1] - base;
        device float* Gg = wG5 + wGoff5[g];

        for (int a = int(sg); a < n; a += int(nSg)) {
            const uint ga = rowBase + uint(wRowId5[base + a]);
#if STEEL_FACTOR_ROWS
            const device float2* Ea = (const device float2*)(rowY + ga * ROW_STRIDE);
            const int na = rowBlockMeta[ga * 8 + 7];
            for (int e = int(lane); e < na; e += 32) myDense[as_type<uint>(Ea[e].y)] = Ea[e].x;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int b = a + int(lane); b < n; b += 32) {
                const uint gb = rowBase + uint(wRowId5[base + b]);
                const device float2* Eb = (const device float2*)(rowY + gb * ROW_STRIDE);
                const int nb = rowBlockMeta[gb * 8 + 7];
                float val = 0.0f;
                for (int e = 0; e < nb; ++e) val += Eb[e].x * myDense[as_type<uint>(Eb[e].y)];
                Gg[a * n + b] = val;
                if (b != a) Gg[b * n + a] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = int(lane); e < na; e += 32) myDense[as_type<uint>(Ea[e].y)] = 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
#else
            const int a0 = rowBlockMeta[ga * 8 + 0], aw0 = rowBlockMeta[ga * 8 + 1];
            const int a1 = rowBlockMeta[ga * 8 + 2], aw1 = rowBlockMeta[ga * 8 + 3];
            const device float* Ja = rowJ + ga * ROW_STRIDE;
            for (int d = int(lane); d < aw0; d += 32) myDense[d] = Ja[d];
            for (int d = int(lane); d < aw1; d += 32) myDense[BLOCK_DOFS + d] = Ja[BLOCK_DOFS + d];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int b = a + int(lane); b < n; b += 32) {
                const uint gb = rowBase + uint(wRowId5[base + b]);
                const int b0 = rowBlockMeta[gb * 8 + 0], bw0 = rowBlockMeta[gb * 8 + 1];
                const int b1 = rowBlockMeta[gb * 8 + 2], bw1 = rowBlockMeta[gb * 8 + 3];
                const device float* Yb = rowY + gb * ROW_STRIDE;
                float val = 0.0f;
                if (aw0 > 0 && bw0 > 0 && a0 == b0) {
                    for (int d = 0; d < aw0; ++d) val += myDense[d] * Yb[d];
                }
                if (aw0 > 0 && bw1 > 0 && a0 == b1) {
                    for (int d = 0; d < aw0; ++d) val += myDense[d] * Yb[BLOCK_DOFS + d];
                }
                if (aw1 > 0 && bw0 > 0 && a1 == b0) {
                    for (int d = 0; d < aw1; ++d) val += myDense[BLOCK_DOFS + d] * Yb[d];
                }
                if (aw1 > 0 && bw1 > 0 && a1 == b1) {
                    for (int d = 0; d < aw1; ++d) val += myDense[BLOCK_DOFS + d] * Yb[BLOCK_DOFS + d];
                }
                Gg[a * n + b] = val;
                if (b != a) Gg[b * n + a] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
        }
        threadgroup_barrier(mem_flags::mem_device);

        if (sg == 0) {
            const float L = steel_pinch_lipschitz(n, Gg, n, wCreg5 + base, sG, sY, lane);
            if (lane == 0) wL5[g] = L;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Kernel 2: Solve all pinch blocks of each world via Shared/PinchBlockCore.metal, updating rowLambda and vOut.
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
                              const device ulong* blkPatchMask [[buffer(20)]],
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
    const device ulong* wPatchMask = blkPatchMask + w * (3 * PINCH_KMAX);

    const bool friction = (P.frictionEnabled != 0);

    threadgroup float sU[PINCH_NB];
    threadgroup float sL0[PINCH_NB];
    threadgroup float sMu[PINCH_NB];
    threadgroup float sCregEff[PINCH_NB];
    threadgroup ulong sPatchMask[PINCH_NB];
    threadgroup float sX[PINCH_NB];
    threadgroup float sY[PINCH_NB];
    threadgroup float sGrad[PINCH_NB];
    threadgroup float sMat[PINCH_SHG];

    for (int g = 0; g < ng; ++g) {
        const int base = wGs[g];
        const int n = wGs[g + 1] - base;
        const device float* Gdev = wG + wGoff[g];
        if (n <= 32) {
            for (int e = int(lane); e < n * n; e += 32) {
                const int r = e / n;
                const int c = e - r * n;
                sMat[c * 33 + r] = Gdev[e];
            }
        } else {
            for (int e = int(lane); e < n * n; e += 32) sMat[e] = Gdev[e];
        }

        for (int a = int(lane); a < n; a += 32) {
            const uint ga = rowBase + uint(wRowId[base + a]);
            float u = rowRhs[ga];
#if STEEL_FACTOR_ROWS
            const device float2* E = (const device float2*)(rowY + ga * ROW_STRIDE);
            const int ne = rowBlockMeta[ga * 8 + 7];
            for (int e = 0; e < ne; ++e) u += E[e].x * sV[as_type<uint>(E[e].y)];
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
            sMu[a] = wMu[base + a];
            sCregEff[a] = wCreg[base + a];
            sPatchMask[a] = wPatchMask[base + a];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        steel_pinch_apg_solve(n, wL[g], friction, sMat, sU, sL0, sMu, sCregEff, sPatchMask, sX, sY, sGrad, lane);

        for (int a = int(lane); a < n; a += 32) {
            rowLambda[rowBase + uint(wRowId[base + a])] = sX[a];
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

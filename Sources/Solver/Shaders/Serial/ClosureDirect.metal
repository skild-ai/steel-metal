// SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Coupled sparse direct loop-closure solver (`K = H + J_c^T W J_c`) with
// `closure_direct_contacts="sweep"` contact coupling, ported from Newton's
// `closure_direct_sparse.py` and `closure_direct_sweep.py` (commit `a43b52fb`).

struct ClosureDirectParams {
    float eps;
    float pivotFloor;
    float pivotShift;
    uint nsolve;
    uint responseRefinements;
    uint instanceCount;
    uint pad0;
    uint pad1;
};

struct ClosureDirectPlanGPU {
    int n;
    int naMax;
    int nnz;
    int supernodeCount;
    int levelCount;
    int closureCount;
    int maxSupport;
    int pad;

    int ancestorsOff;
    int naOff;
    int permOff;
    int ipermOff;

    int snC0Off;
    int snWOff;
    int snQOff;
    int lvlSnOff;
    int lvlStartOff;

    int colOffOff;
    int rowIdxOff;
    int updStartOff;
    int pairsOff;
    int relOff;

    int rowPtrOff;
    int rowColOff;
    int rowEntOff;

    int hIdxOff;
    int asmPtrOff;
    int asmRecOff;

    int gPtrOff;
    int gListOff;
    int hPtrOff;
    int hListOff;

    int supStartOff;
    int supDofOff;
};

struct ClosureDirectInstanceGPU {
    int articulation;
    int world;
    int dofStart;
    int dofCount;

    int planIndex;
    int closureListOff;
    int closureCount;
    int rowTrackOff;

    int haOff;
    int lOff;
    int scaledJOff;
    int sqrtWOff;

    int qOff;
    int initLambdaOff;
    int vClosureOff;
    int vecOff;

    int zOff;
    int pad0;
    int pad1;
    int pad2;
};

inline void steel_cd_trisolve(
    int n,
    uint lane,
    const device int* colOff,
    const device int* rowIdx,
    const device int* rowPtr,
    const device int* rowCol,
    const device int* rowEnt,
    const device float* L,
    device float* x
) {
    // Forward L y = b
    for (int i = 0; i < n; i++) {
        int e0 = rowPtr[i], e1 = rowPtr[i + 1];
        float acc = 0.0f;
        for (int e = e0 + int(lane); e < e1; e += 32) {
            acc += L[rowEnt[e]] * x[rowCol[e]];
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            x[i] = (x[i] - acc) / L[colOff[i]];
        }
        simdgroup_barrier(mem_flags::mem_device);
    }
    // Backward L^T x = y
    for (int j = n - 1; j >= 0; j--) {
        int o = colOff[j], o1 = colOff[j + 1];
        float acc = 0.0f;
        for (int e = o + 1 + int(lane); e < o1; e += 32) {
            acc += L[e] * x[rowIdx[e]];
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            x[j] = (x[j] - acc) / L[o];
        }
        simdgroup_barrier(mem_flags::mem_device);
    }
}

inline void steel_cd_mulH(
    int n,
    uint lane,
    const device int* hPtr,
    const device int2* hList,
    const device float* Ha,
    const device float* x,
    const device float* dK,
    bool shifted,
    float pivotShift,
    device float* out
) {
    for (int i = int(lane); i < n; i += 32) {
        float s = shifted ? pivotShift * dK[i] * x[i] : 0.0f;
        int c0 = hPtr[i], c1 = hPtr[i + 1];
        for (int c = c0; c < c1; c++) {
            int2 rec = hList[c];
            s += Ha[rec.x] * x[rec.y];
        }
        out[i] = s;
    }
    simdgroup_barrier(mem_flags::mem_device);
}

kernel void steel_closure_direct_solve(
    constant Params& P [[buffer(0)]],
    constant ClosureDirectParams& CP [[buffer(1)]],
    const device ClosureDirectPlanGPU* plans [[buffer(2)]],
    const device ClosureDirectInstanceGPU* instances [[buffer(3)]],
    const device int* planInts [[buffer(4)]],
    const device int4* planPairs [[buffer(5)]],
    const device int4* planAsmRec [[buffer(6)]],
    const device int2* planVec2 [[buffer(7)]],
    const device int* instanceClosures [[buffer(8)]],
    const device int* artLStart [[buffer(9)]],
    const device float* Lbuf [[buffer(10)]],
    const device int* rowCount [[buffer(11)]],
    const device int* rowType [[buffer(12)]],
    const device int* rowBlockMeta [[buffer(13)]],
    const device float* rowJ [[buffer(14)]],
    device float* rowY [[buffer(15)]],
    device float* rowDiag [[buffer(16)]],
    const device float* rowRhs [[buffer(17)]],
    device float* rowLambda [[buffer(18)]],
    device float* vOut [[buffer(19)]],
    device float* closureFactors [[buffer(20)]],
    device float* work [[buffer(21)]],
    device int* rowTrack [[buffer(22)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    if (tgid >= CP.instanceCount) return;
    if (steel_sparse_aborted(P)) return;

    const ClosureDirectInstanceGPU inst = instances[tgid];
    const ClosureDirectPlanGPU pl = plans[inst.planIndex];
    const int n = inst.dofCount;
    const int naMax = pl.naMax;
    const int nnz = pl.nnz;
    const int w = inst.world;
    const int dofStart = inst.dofStart;
    const int klCount = inst.closureCount;
    const int m = rowCount[w];

    const device int* ancestors = planInts + pl.ancestorsOff;
    const device int* na = planInts + pl.naOff;
    const device int* perm = planInts + pl.permOff;
    const device int* iperm = planInts + pl.ipermOff;
    const device int* snC0 = planInts + pl.snC0Off;
    const device int* snW = planInts + pl.snWOff;
    const device int* snQ = planInts + pl.snQOff;
    const device int* lvlSn = planInts + pl.lvlSnOff;
    const device int* lvlStart = planInts + pl.lvlStartOff;
    const device int* colOff = planInts + pl.colOffOff;
    const device int* rowIdx = planInts + pl.rowIdxOff;
    const device int* updStart = planInts + pl.updStartOff;
    const device int* rel = planInts + pl.relOff;
    const device int* rowPtr = planInts + pl.rowPtrOff;
    const device int* rowCol = planInts + pl.rowColOff;
    const device int* rowEnt = planInts + pl.rowEntOff;
    const device int* hIdx = planInts + pl.hIdxOff;
    const device int* asmPtr = planInts + pl.asmPtrOff;
    const device int* gPtr = planInts + pl.gPtrOff;
    const device int* hPtr = planInts + pl.hPtrOff;
    const device int* supStart = planInts + pl.supStartOff;
    const device int* supDof = planInts + pl.supDofOff;

    const device int4* pairs = planPairs + pl.pairsOff;
    const device int4* asmRec = planAsmRec + pl.asmRecOff;
    const device int2* gList = planVec2 + pl.gListOff;
    const device int2* hList = planVec2 + pl.hListOff;

    device float* Ha = work + inst.haOff;
    device float* L = work + inst.lOff;
    device float* scaledJ = work + inst.scaledJOff;
    device float* sqrtW = work + inst.sqrtWOff;
    device float* Q = work + inst.qOff;
    device float* initLambda = work + inst.initLambdaOff;
    device float* vClosure = work + inst.vClosureOff;
    device float* x = work + inst.vecOff;
    device float* sm = x + n;
    device float* g0 = sm + n;
    device float* dK = g0 + n;
    device float* tv = dK + n;
    device int* track = rowTrack + inst.rowTrackOff;

    // 0. Locate each factored closure's contiguous rows and zero its PGS block factors.
    for (int kl = 0; kl < klCount; kl++) {
        int c = instanceClosures[inst.closureListOff + kl];
        for (int k = int(lane); k < 36; k += 32) {
            closureFactors[c * 36 + k] = -1.0f;
        }
        int first = m, cnt = 0;
        for (int r = int(lane); r < m; r += 32) {
            int gi = w * MAX_ROWS + r;
            if (steel_closure_row(rowType[gi]) && rowBlockMeta[gi * 8 + 5] == c) {
                first = min(first, r);
                cnt += 1;
            }
        }
        int minFirst = simd_min(first);
        int totalCnt = simd_sum(cnt);
        if (lane == 0) {
            track[kl * 2 + 0] = totalCnt > 0 ? minFirst : -1;
            track[kl * 2 + 1] = totalCnt;
        }
    }
    simdgroup_barrier(mem_flags::mem_device);

    // 1. Reconstruct sparse ancestor-layout H = L^T L from bL (reverse Cholesky factor).
    const device float* artL = Lbuf + artLStart[inst.articulation];
    for (int idx = int(lane); idx < n * naMax; idx += 32) {
        int d = idx / naMax;
        int s = idx - d * naMax;
        if (s < na[d]) {
            int a = ancestors[idx];
            int kStart = max(d, a);
            float sum = 0.0f;
            for (int k = kStart; k < n; k++) {
                sum += artL[k * n + d] * artL[k * n + a];
            }
            Ha[idx] = sum;
        } else {
            Ha[idx] = 0.0f;
        }
    }
    simdgroup_barrier(mem_flags::mem_device);

    // 2. Closure row weights W, sqrt(W), q = sqrt(W) * (J v_hat + b), and scaled J.
    const int maxSup = pl.maxSupport;
    for (int kl = 0; kl < klCount; kl++) {
        int rStart = track[kl * 2 + 0];
        int rc = track[kl * 2 + 1];
        int s0 = supStart[kl], ns = supStart[kl + 1] - s0;
        device float* Jk = scaledJ + kl * 6 * maxSup;
        for (int r = 0; r < 6; r++) {
            float sw = 0.0f, q = 0.0f;
            if (rStart >= 0 && r < rc) {
                int rowIdxW = rStart + r;
                int gi = w * MAX_ROWS + rowIdxW;
                if (lane == 0) {
                    // Zero lambda before steel_gs_solve so warm-realize does not double-apply closures;
                    // zero diag so PGS skips factored rows.
                    rowLambda[gi] = 0.0f;
                    rowDiag[gi] = 0.0f;
                }
                int slot = rowBlockMeta[gi * 8 + 0] == dofStart ? 0 : 1;
                const device float* Jr = rowJ + steel_row_slot(uint(w), uint(rowIdxW), P.worldCount) * ROW_STRIDE
                                         + slot * BLOCK_DOFS;
                float jv = 0.0f, js = 0.0f;
                for (int a = int(lane); a < ns; a += 32) {
                    int d = supDof[s0 + a];
                    float val = Jr[d];
                    jv += val * vOut[dofStart + d];
                    float hd = Ha[d * naMax];
                    if (hd > 0.0f) js += val * val / hd;
                }
                jv = simd_sum(jv);
                js = simd_sum(js);
                float wVal = js > 0.0f ? 1.0f / (CP.eps * js) : 0.0f;
                sw = sqrt(wVal);
                q = sw * (jv + rowRhs[gi]);
                for (int a = int(lane); a < ns; a += 32) {
                    int d = supDof[s0 + a];
                    Jk[r * maxSup + a] = Jr[d] * sw;
                }
            } else {
                for (int a = int(lane); a < ns; a += 32) {
                    Jk[r * maxSup + a] = 0.0f;
                }
            }
            if (lane == 0) {
                sqrtW[kl * 6 + r] = sw;
                Q[kl * 6 + r] = q;
                initLambda[kl * 6 + r] = 0.0f;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_device);

    // 3. Assemble g0 = -J^T W r0.
    for (int i = int(lane); i < n; i += 32) {
        float s = 0.0f;
        int c0 = gPtr[i], c1 = gPtr[i + 1];
        for (int c = c0; c < c1; c++) {
            int2 rec = gList[c];
            int kl = rec.x, a = rec.y;
            int rc = track[kl * 2 + 1];
            const device float* Jk = scaledJ + kl * 6 * maxSup;
            for (int r = 0; r < rc; r++) {
                s += Jk[r * maxSup + a] * Q[kl * 6 + r];
            }
        }
        g0[i] = -s;
    }
    simdgroup_barrier(mem_flags::mem_device);

    // 4. Assemble P K P^T and factor via level-by-level left-looking supernodal Cholesky
    //    with automatic diagonal-shift refactor on near-singular poses (Newton PRs #46, #139).
    bool shifted = false;
    for (int pass = 0; pass < 2; pass++) {
        for (int e = int(lane); e < nnz; e += 32) {
            float v = hIdx[e] >= 0 ? Ha[hIdx[e]] : 0.0f;
            int a0 = asmPtr[e], a1 = asmPtr[e + 1];
            for (int ai = a0; ai < a1; ai++) {
                int4 rec = asmRec[ai];
                int kl = rec.x, a = rec.y, b = rec.z;
                int rc = track[kl * 2 + 1];
                const device float* Jk = scaledJ + kl * 6 * maxSup;
                for (int r = 0; r < rc; r++) {
                    v += Jk[r * maxSup + a] * Jk[r * maxSup + b];
                }
            }
            L[e] = v;
        }
        simdgroup_barrier(mem_flags::mem_device);

        if (pass == 0) {
            for (int i = int(lane); i < n; i += 32) dK[i] = L[colOff[i]];
        } else {
            for (int i = int(lane); i < n; i += 32) L[colOff[i]] += CP.pivotShift * dK[i];
        }
        simdgroup_barrier(mem_flags::mem_device);

        bool fail = false;
        for (int lev = 0; lev < pl.levelCount; lev++) {
            int l0 = lvlStart[lev], l1 = lvlStart[lev + 1];
            for (int li = l0; li < l1; li++) {
                int s = lvlSn[li];
                int c0 = snC0[s], sw = snW[s], sq = snQ[s];
                // Left-looking updates from descendant supernodes.
                for (int ui = updStart[s]; ui < updStart[s + 1]; ui++) {
                    int4 pr = pairs[ui];
                    int d = pr.x, p0 = pr.y, p1 = pr.z, relBase = pr.w;
                    int c0d = snC0[d], wd = snW[d], qd = snQ[d];
                    for (int pj = p0; pj < p1; pj++) {
                        int t = rowIdx[colOff[c0d] + pj] - c0;
                        int colT = colOff[c0 + t] - t;
                        for (int pi = pj + int(lane); pi < qd; pi += 32) {
                            float acc = 0.0f;
                            for (int c = 0; c < wd; c++) {
                                int oc = colOff[c0d + c] - c;
                                acc += L[oc + pi] * L[oc + pj];
                            }
                            L[colT + rel[relBase + pi - p0]] -= acc;
                        }
                        simdgroup_barrier(mem_flags::mem_device);
                    }
                }
                // Factor supernode s columns.
                for (int t = 0; t < sw; t++) {
                    int o = colOff[c0 + t];
                    float raw = L[o];
                    float floorVal = max(CP.pivotFloor * dK[c0 + t], 1.0e-30f);
                    if (pass == 0 && (!isfinite(raw) || raw <= floorVal)) fail = true;
                    float piv = sqrt(max(raw, floorVal));
                    float invPiv = 1.0f / piv;
                    if (lane == 0) L[o] = piv;
                    for (int u = 1 + int(lane); u < sq - t; u += 32) {
                        L[o + u] *= invPiv;
                    }
                    simdgroup_barrier(mem_flags::mem_device);
                    for (int t2 = t + 1; t2 < sw; t2++) {
                        int o2 = colOff[c0 + t2];
                        float scale = L[o + t2 - t];
                        for (int u = int(lane); u < sq - t2; u += 32) {
                            L[o2 + u] -= L[o + t2 - t + u] * scale;
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_device);
                }
            }
        }
        bool anyFail = simd_any(fail);
        if (pass == 1) {
            shifted = true;
            break;
        }
        if (!anyFail) break;
    }

    // 5. Primal solve + refinements.
    for (int i = int(lane); i < n; i += 32) {
        x[i] = g0[i];
        sm[i] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_device);
    for (uint it = 0; it < CP.nsolve; it++) {
        if (it > 0) {
            steel_cd_mulH(n, lane, hPtr, hList, Ha, x, dK, shifted, CP.pivotShift, tv);
            for (int i = int(lane); i < n; i += 32) x[i] = g0[i] + tv[i];
            simdgroup_barrier(mem_flags::mem_device);
        }
        steel_cd_trisolve(n, lane, colOff, rowIdx, rowPtr, rowCol, rowEnt, L, x);
        for (int i = int(lane); i < n; i += 32) sm[i] += x[i];
        simdgroup_barrier(mem_flags::mem_device);
    }

    // 6. Update articulation velocity, save vClosure, and compute initial closure impulses.
    for (int i = int(lane); i < n; i += 32) {
        int d = perm[i];
        float vn = vOut[dofStart + d] + x[i];
        vOut[dofStart + d] = vn;
        vClosure[d] = vn;
    }
    simdgroup_barrier(mem_flags::mem_device);
    for (int kl = 0; kl < klCount; kl++) {
        int rc = track[kl * 2 + 1];
        if (rc <= 0) continue;
        int s0 = supStart[kl], ns = supStart[kl + 1] - s0;
        const device float* Jk = scaledJ + kl * 6 * maxSup;
        for (int r = 0; r < rc; r++) {
            float dot = 0.0f;
            for (int a = int(lane); a < ns; a += 32) {
                int d = supDof[s0 + a];
                dot += Jk[r * maxSup + a] * sm[iperm[d]];
            }
            dot = simd_sum(dot);
            if (lane == 0) {
                initLambda[kl * 6 + r] = -sqrtW[kl * 6 + r] * (float(CP.nsolve) * Q[kl * 6 + r] + dot);
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_device);

    // 7. Sweep contact coupling (Newton PRs #135, #136, #138):
    //    Replace this articulation's block of rowY with K^-1 J^T (plus optional refinement)
    //    and update rowDiag for every active non-closure row touching this articulation.
    device float* refinedZ = work + inst.zOff;
    for (int rowIdxW = 0; rowIdxW < m; rowIdxW++) {
        int gi = w * MAX_ROWS + rowIdxW;
        if (steel_closure_row(rowType[gi])) continue;
        for (int slot = 0; slot < 2; slot++) {
            if (rowBlockMeta[gi * 8 + slot * 2 + 0] != dofStart || rowBlockMeta[gi * 8 + slot * 2 + 1] != n) {
                continue;
            }
            uint slotIdx = steel_row_slot(uint(w), uint(rowIdxW), P.worldCount);
            const device float* Jr = rowJ + slotIdx * ROW_STRIDE + slot * BLOCK_DOFS;
            device float* Yr = rowY + slotIdx * ROW_STRIDE + slot * BLOCK_DOFS;

            float oldDot = 0.0f;
            bool anyNz = false;
            for (int d = int(lane); d < n; d += 32) {
                float jv = Jr[d];
                x[iperm[d]] = jv;
                if (jv != 0.0f) {
                    anyNz = true;
                    oldDot += jv * Yr[d];
                }
            }
            anyNz = simd_any(anyNz);
            if (!anyNz) {
                if (CP.responseRefinements > 0u) {
                    device float* Zr = refinedZ + rowIdxW * n;
                    for (int d = int(lane); d < n; d += 32) Zr[d] = 0.0f;
                }
                continue;
            }
            oldDot = simd_sum(oldDot);
            simdgroup_barrier(mem_flags::mem_device);

            steel_cd_trisolve(n, lane, colOff, rowIdx, rowPtr, rowCol, rowEnt, L, x);
            if (CP.responseRefinements > 0u) {
                for (int i = int(lane); i < n; i += 32) sm[i] = x[i];
                simdgroup_barrier(mem_flags::mem_device);
                for (uint rit = 0; rit < CP.responseRefinements; rit++) {
                    steel_cd_mulH(n, lane, hPtr, hList, Ha, x, dK, shifted, CP.pivotShift, tv);
                    for (int i = int(lane); i < n; i += 32) x[i] = tv[i];
                    simdgroup_barrier(mem_flags::mem_device);
                    steel_cd_trisolve(n, lane, colOff, rowIdx, rowPtr, rowCol, rowEnt, L, x);
                    for (int i = int(lane); i < n; i += 32) sm[i] += x[i];
                    simdgroup_barrier(mem_flags::mem_device);
                }
                device float* Zr = refinedZ + rowIdxW * n;
                for (int i = int(lane); i < n; i += 32) Zr[perm[i]] = sm[i];
            }

            float newDot = 0.0f;
            for (int d = int(lane); d < n; d += 32) {
                float yNew = x[iperm[d]];
                Yr[d] = yNew;
                newDot += Jr[d] * yNew;
            }
            newDot = simd_sum(newDot);
            if (lane == 0) {
                rowDiag[gi] = max(0.0f, rowDiag[gi] + (newDot - oldDot));
            }
            simdgroup_barrier(mem_flags::mem_device);
        }
    }
}

kernel void steel_closure_direct_reaction(
    constant Params& P [[buffer(0)]],
    constant ClosureDirectParams& CP [[buffer(1)]],
    const device ClosureDirectPlanGPU* plans [[buffer(2)]],
    const device ClosureDirectInstanceGPU* instances [[buffer(3)]],
    const device int* planInts [[buffer(4)]],
    const device int* rowCount [[buffer(5)]],
    const device int* rowType [[buffer(6)]],
    const device int* rowBlockMeta [[buffer(7)]],
    device float* rowLambda [[buffer(8)]],
    const device float* vOut [[buffer(9)]],
    device float* work [[buffer(10)]],
    const device int* rowTrack [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    if (tgid >= CP.instanceCount) return;
    if (steel_sparse_aborted(P)) return;

    const ClosureDirectInstanceGPU inst = instances[tgid];
    const ClosureDirectPlanGPU pl = plans[inst.planIndex];
    const int n = inst.dofCount;
    const int w = inst.world;
    const int dofStart = inst.dofStart;
    const int klCount = inst.closureCount;
    const int maxSup = pl.maxSupport;
    const int m = rowCount[w];

    const device int* supStart = planInts + pl.supStartOff;
    const device int* supDof = planInts + pl.supDofOff;
    const device float* scaledJ = work + inst.scaledJOff;
    const device float* sqrtW = work + inst.sqrtWOff;
    const device float* initLambda = work + inst.initLambdaOff;
    const device float* vClosure = work + inst.vClosureOff;
    device float* dv = work + inst.vecOff;
    const device int* track = rowTrack + inst.rowTrackOff;

    if (CP.responseRefinements > 0u) {
        const device float* refinedZ = work + inst.zOff;
        for (int d = int(lane); d < n; d += 32) dv[d] = 0.0f;
        simdgroup_barrier(mem_flags::mem_device);
        for (int rowIdxW = 0; rowIdxW < m; rowIdxW++) {
            int gi = w * MAX_ROWS + rowIdxW;
            if (steel_closure_row(rowType[gi])) continue;
            float lam = rowLambda[gi];
            if (lam == 0.0f) continue;
            bool touches = (rowBlockMeta[gi * 8 + 0] == dofStart && rowBlockMeta[gi * 8 + 1] == n)
                           || (rowBlockMeta[gi * 8 + 2] == dofStart && rowBlockMeta[gi * 8 + 3] == n);
            if (!touches) continue;
            const device float* Zr = refinedZ + rowIdxW * n;
            for (int d = int(lane); d < n; d += 32) {
                dv[d] += Zr[d] * lam;
            }
        }
    } else {
        for (int d = int(lane); d < n; d += 32) {
            dv[d] = vOut[dofStart + d] - vClosure[d];
        }
    }
    simdgroup_barrier(mem_flags::mem_device);

    for (int kl = 0; kl < klCount; kl++) {
        int rStart = track[kl * 2 + 0];
        int rc = track[kl * 2 + 1];
        if (rStart < 0 || rc <= 0) continue;
        int s0 = supStart[kl], ns = supStart[kl + 1] - s0;
        const device float* Jk = scaledJ + kl * 6 * maxSup;
        for (int r = 0; r < rc; r++) {
            float dot = 0.0f;
            for (int a = int(lane); a < ns; a += 32) {
                int d = supDof[s0 + a];
                dot += Jk[r * maxSup + a] * dv[d];
            }
            dot = simd_sum(dot);
            if (lane == 0) {
                rowLambda[w * MAX_ROWS + rStart + r] = initLambda[kl * 6 + r] - sqrtW[kl * 6 + r] * dot;
            }
        }
    }
}

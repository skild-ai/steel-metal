// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0
//
// Supernodal sparse direct loop-closure solver for Metal (ported from Newton
// commit a43b52fbfac1bfc9d7ab3af41cf7425d0f03540e, closure_direct_sparse.py).
//
// Dispatches 1..4 SIMD-groups (32 lanes each) per threadgroup; each SIMD-group
// owns one looped articulation instance. Hot working arrays (artL/L, Ha, x, sm,
// g0, dK, tv) live in on-chip threadgroup SRAM whenever they fit, eliminating
// global memory traffic and device-scope barriers across factorization,
// triangular solves, and contact-response coupling.

struct ClosureDirectParams {
    float eps;
    float pivotFloor;
    float pivotShift;
    uint nsolve;
    uint responseRefinements;
    uint instanceCount;
    uint simdGroupsPerTG;
    uint tgStride;
    uint useTG;
    uint parallelSweep;
};

struct ClosureDirectPlanGPU {
    int n;
    int naMax;
    int nnz;
    int supernodeCount;
    int levelCount;
    int closureCount;
    int maxSupport;
    int _pad;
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
    int shiftedOff;
    int _pad1;
    int _pad2;
};

inline void steel_cd_update_row_diag(device float* rowDiag, int gi, float delta) {
    device atomic_uint* addr = reinterpret_cast<device atomic_uint*>(rowDiag + gi);
    uint oldBits = atomic_load_explicit(addr, memory_order_relaxed);
    while (true) {
        float newVal = max(0.0f, as_type<float>(oldBits) + delta);
        uint newBits = as_type<uint>(newVal);
        if (atomic_compare_exchange_weak_explicit(
                addr, &oldBits, newBits, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

inline bool steel_cd_is_factored_row(int rowIdxW, int klCount, const device int* track) {
    for (int kl = 0; kl < klCount; kl++) {
        int r0 = track[kl * 2 + 0];
        int rc = track[kl * 2 + 1];
        if (r0 >= 0 && rowIdxW >= r0 && rowIdxW < r0 + rc) return true;
    }
    return false;
}

template <mem_flags BarrierFlag, typename MatPtr, typename VecPtr>
inline void steel_cd_trisolve(
    int n,
    uint lane,
    const device int* colOff,
    const device int* rowIdx,
    const device int* rowPtr,
    const device int* rowCol,
    const device int* rowEnt,
    MatPtr L,
    VecPtr x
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
        simdgroup_barrier(BarrierFlag);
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
        simdgroup_barrier(BarrierFlag);
    }
}

template <mem_flags BarrierFlag, typename MatPtr, typename VecPtr>
inline void steel_cd_mulH(
    int n,
    uint lane,
    const device int* hPtr,
    const device int2* hList,
    MatPtr Ha,
    VecPtr x,
    MatPtr dK,
    bool shifted,
    float pivotShift,
    VecPtr out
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
    simdgroup_barrier(BarrierFlag);
}

template <mem_flags BarrierFlag, typename FloatPtr>
inline void steel_cd_solve_body(
    constant Params& P,
    constant ClosureDirectParams& CP,
    const ClosureDirectInstanceGPU inst,
    const ClosureDirectPlanGPU pl,
    const device int* planInts,
    const device int4* planPairs,
    const device int4* planAsmRec,
    const device int2* planVec2,
    const device int* rowType,
    const device int* rowBlockMeta,
    const device float* rowJ,
    device float* rowY,
    device float* rowDiag,
    const device float* rowRhs,
    device float* rowLambda,
    device float* vOut,
    device float* work,
    const device int* track,
    device atomic_uint* sweepArgs,
    int m,
    int totalClosureRows,
    uint lane,
    FloatPtr Ha,
    FloatPtr L,
    FloatPtr x,
    FloatPtr sm,
    FloatPtr g0,
    FloatPtr dK,
    FloatPtr tv
) {
    const int n = inst.dofCount;
    const int naMax = pl.naMax;
    const int nnz = pl.nnz;
    const int w = inst.world;
    const int dofStart = inst.dofStart;
    const int klCount = inst.closureCount;
    const int maxSup = pl.maxSupport;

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

    device float* scaledJ = work + inst.scaledJOff;
    device float* sqrtW = work + inst.sqrtWOff;
    device float* Q = work + inst.qOff;
    device float* initLambda = work + inst.initLambdaOff;
    device float* vClosure = work + inst.vClosureOff;

    // 2. Closure row weights W, sqrt(W), q = sqrt(W) * (J v_hat + b), and scaled J.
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
    simdgroup_barrier(BarrierFlag);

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
        simdgroup_barrier(BarrierFlag);

        if (pass == 0) {
            for (int i = int(lane); i < n; i += 32) dK[i] = L[colOff[i]];
        } else {
            for (int i = int(lane); i < n; i += 32) L[colOff[i]] += CP.pivotShift * dK[i];
        }
        simdgroup_barrier(BarrierFlag);

        bool fail = false;
        for (int lev = 0; lev < pl.levelCount; lev++) {
            int l0 = lvlStart[lev], l1 = lvlStart[lev + 1];
            for (int li = l0; li < l1; li++) {
                int s = lvlSn[li];
                int c0 = snC0[s], sw = snW[s], sq = snQ[s];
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
                        simdgroup_barrier(BarrierFlag);
                    }
                }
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
                    simdgroup_barrier(BarrierFlag);
                    // Update remaining columns t2 in supernode s in parallel across lanes.
                    for (int t2 = t + 1 + int(lane); t2 < sw; t2 += 32) {
                        int o2 = colOff[c0 + t2];
                        int dt = t2 - t;
                        float scale = L[o + dt];
                        int len = sq - t2;
                        for (int u = 0; u < len; u++) {
                            L[o2 + u] -= L[o + dt + u] * scale;
                        }
                    }
                    simdgroup_barrier(BarrierFlag);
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
    simdgroup_barrier(BarrierFlag);
    for (uint it = 0; it < CP.nsolve; it++) {
        if (it > 0) {
            steel_cd_mulH<BarrierFlag>(n, lane, hPtr, hList, Ha, x, dK, shifted, CP.pivotShift, tv);
            for (int i = int(lane); i < n; i += 32) x[i] = g0[i] + tv[i];
            simdgroup_barrier(BarrierFlag);
        }
        steel_cd_trisolve<BarrierFlag>(n, lane, colOff, rowIdx, rowPtr, rowCol, rowEnt, L, x);
        for (int i = int(lane); i < n; i += 32) sm[i] += x[i];
        simdgroup_barrier(BarrierFlag);
    }

    // 6. Update articulation velocity, save vClosure, and compute initial closure impulses.
    for (int i = int(lane); i < n; i += 32) {
        int d = perm[i];
        float vn = vOut[dofStart + d] + x[i];
        vOut[dofStart + d] = vn;
        vClosure[d] = vn;
    }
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

    // Fast exit if this world has no non-factored rows to couple via sweep, or if this is the
    // unbiased velocity pass (parallelSweep == 2) where rowY/rowDiag/refinedZ are already coupled.
    if (totalClosureRows >= m || CP.parallelSweep == 2u) return;

    // Latency path (small instanceCount): publish factored data to L2-cached workspace and
    // defer Step 7 to steel_closure_direct_sweep_rows (1 SIMD-group per non-factored row).
    if (CP.parallelSweep == 1u) {
        if (CP.useTG != 0u) {
            device float* HaOut = work + inst.haOff;
            device float* LOut = work + inst.lOff;
            device float* dKOut = work + inst.vecOff + 3 * n;
            for (int idx = int(lane); idx < n * naMax; idx += 32) HaOut[idx] = Ha[idx];
            for (int e = int(lane); e < nnz; e += 32) LOut[e] = L[e];
            for (int i = int(lane); i < n; i += 32) dKOut[i] = dK[i];
        }
        if (lane == 0) {
            work[inst.shiftedOff] = shifted ? 1.0f : 0.0f;
            atomic_fetch_max_explicit(sweepArgs, uint(m), memory_order_relaxed);
        }
        return;
    }

    // 7. Throughput path: inline sweep contact coupling (Newton PRs #135, #136, #138):
    //    Replace this articulation's block of rowY with K^-1 J^T (plus optional refinement)
    //    and update rowDiag for every active non-factored row touching this articulation.
    device float* refinedZ = work + inst.zOff;
    for (int rowIdxW = 0; rowIdxW < m; rowIdxW++) {
        int gi = w * MAX_ROWS + rowIdxW;
        if (steel_closure_row(rowType[gi]) && steel_cd_is_factored_row(rowIdxW, klCount, track)) continue;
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
            simdgroup_barrier(BarrierFlag);

            steel_cd_trisolve<BarrierFlag>(n, lane, colOff, rowIdx, rowPtr, rowCol, rowEnt, L, x);
            if (CP.responseRefinements > 0u) {
                for (int i = int(lane); i < n; i += 32) sm[i] = x[i];
                simdgroup_barrier(BarrierFlag);
                for (uint rit = 0; rit < CP.responseRefinements; rit++) {
                    steel_cd_mulH<BarrierFlag>(n, lane, hPtr, hList, Ha, x, dK, shifted, CP.pivotShift, tv);
                    for (int i = int(lane); i < n; i += 32) x[i] = tv[i];
                    simdgroup_barrier(BarrierFlag);
                    steel_cd_trisolve<BarrierFlag>(n, lane, colOff, rowIdx, rowPtr, rowCol, rowEnt, L, x);
                    for (int i = int(lane); i < n; i += 32) sm[i] += x[i];
                    simdgroup_barrier(BarrierFlag);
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
                steel_cd_update_row_diag(rowDiag, gi, newDot - oldDot);
            }
            simdgroup_barrier(BarrierFlag);
        }
    }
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
    device atomic_uint* sweepArgs [[buffer(23)]],
    threadgroup float* tgMem [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint sgid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint instIdx = tgid * CP.simdGroupsPerTG + sgid;
    if (instIdx >= CP.instanceCount) return;
    if (steel_sparse_aborted(P)) return;

    const ClosureDirectInstanceGPU inst = instances[instIdx];
    const ClosureDirectPlanGPU pl = plans[inst.planIndex];
    const int n = inst.dofCount;
    const int naMax = pl.naMax;
    const int w = inst.world;
    if (P.velocityPass == 2 && rowCount[2 * P.worldCount + w] == 0) return;
    const int klCount = inst.closureCount;
    const int m = rowCount[w];

    const device int* ancestors = planInts + pl.ancestorsOff;
    const device int* na = planInts + pl.naOff;
    device int* track = rowTrack + inst.rowTrackOff;

    // 0. Locate each factored closure's contiguous rows and mark PGS closure blocks skipped.
    int totalClosureRows = 0;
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
        totalClosureRows += totalCnt;
        if (lane == 0) {
            track[kl * 2 + 0] = totalCnt > 0 ? minFirst : -1;
            track[kl * 2 + 1] = totalCnt;
        }
    }
    simdgroup_barrier(mem_flags::mem_device);
    if (totalClosureRows == 0) return;

    const device float* artL = Lbuf + artLStart[inst.articulation];
    if (CP.useTG != 0u) {
        threadgroup float* tg = tgMem + sgid * CP.tgStride;
        threadgroup float* Ha = tg;
        threadgroup float* L = Ha + n * naMax;  // also stages artL during Step 1
        threadgroup float* x = L + max(pl.nnz, n * n);
        threadgroup float* sm = x + n;
        threadgroup float* g0 = sm + n;
        threadgroup float* dK = g0 + n;
        threadgroup float* tv = dK + n;

        // 1. Coalesced load of artL into TG SRAM, then reconstruct sparse Ha = L^T L.
        for (int k = int(lane); k < n * n; k += 32) {
            L[k] = artL[k];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = int(lane); idx < n * naMax; idx += 32) {
            int d = idx / naMax;
            int s = idx - d * naMax;
            if (s < na[d]) {
                int a = ancestors[idx];
                int kStart = max(d, a);
                float sum = 0.0f;
                for (int k = kStart; k < n; k++) {
                    sum += L[k * n + d] * L[k * n + a];
                }
                Ha[idx] = sum;
            } else {
                Ha[idx] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        steel_cd_solve_body<mem_flags::mem_threadgroup>(
            P, CP, inst, pl, planInts, planPairs, planAsmRec, planVec2,
            rowType, rowBlockMeta, rowJ, rowY, rowDiag, rowRhs, rowLambda, vOut, work,
            track, sweepArgs, m, totalClosureRows, lane, Ha, L, x, sm, g0, dK, tv);
    } else {
        device float* Ha = work + inst.haOff;
        device float* L = work + inst.lOff;
        device float* x = work + inst.vecOff;
        device float* sm = x + n;
        device float* g0 = sm + n;
        device float* dK = g0 + n;
        device float* tv = dK + n;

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

        steel_cd_solve_body<mem_flags::mem_device>(
            P, CP, inst, pl, planInts, planPairs, planAsmRec, planVec2,
            rowType, rowBlockMeta, rowJ, rowY, rowDiag, rowRhs, rowLambda, vOut, work,
            track, sweepArgs, m, totalClosureRows, lane, Ha, L, x, sm, g0, dK, tv);
    }
}

// Latency-oriented Step 7 kernel: dispatches 1 SIMD-group (32 lanes) per (rowIdxW, instIdx)
// via indirect dispatch (maxM, instanceCount, 1), keeping x/sm/tv in TG SRAM and reading
// L/Ha/dK from L2-cached workspace so all non-closure rows run concurrently across GPU cores.
kernel void steel_closure_direct_sweep_rows(
    constant Params& P [[buffer(0)]],
    constant ClosureDirectParams& CP [[buffer(1)]],
    const device ClosureDirectPlanGPU* plans [[buffer(2)]],
    const device ClosureDirectInstanceGPU* instances [[buffer(3)]],
    const device int* planInts [[buffer(4)]],
    const device int2* planVec2 [[buffer(5)]],
    const device int* rowCount [[buffer(6)]],
    const device int* rowType [[buffer(7)]],
    const device int* rowBlockMeta [[buffer(8)]],
    const device float* rowJ [[buffer(9)]],
    device float* rowY [[buffer(10)]],
    device float* rowDiag [[buffer(11)]],
    device float* work [[buffer(12)]],
    const device int* rowTrack [[buffer(13)]],
    threadgroup float* tgMem [[threadgroup(0)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint instIdx = tgid.y;
    if (instIdx >= CP.instanceCount) return;
    if (steel_sparse_aborted(P)) return;

    const ClosureDirectInstanceGPU inst = instances[instIdx];
    const int w = inst.world;
    const int rowIdxW = int(tgid.x);
    const int m = rowCount[w];
    if (rowIdxW >= m) return;

    const int gi = w * MAX_ROWS + rowIdxW;
    const device int* track = rowTrack + inst.rowTrackOff;
    int totalClosureRows = 0;
    for (int kl = 0; kl < inst.closureCount; kl++) totalClosureRows += track[kl * 2 + 1];
    if (totalClosureRows == 0) return;
    if (steel_closure_row(rowType[gi]) && steel_cd_is_factored_row(rowIdxW, inst.closureCount, track)) return;

    const int n = inst.dofCount;
    const int dofStart = inst.dofStart;
    const bool match0 = rowBlockMeta[gi * 8 + 0] == dofStart && rowBlockMeta[gi * 8 + 1] == n;
    const bool match1 = rowBlockMeta[gi * 8 + 2] == dofStart && rowBlockMeta[gi * 8 + 3] == n;
    if (!match0 && !match1) return;

    const ClosureDirectPlanGPU pl = plans[inst.planIndex];
    const device int* perm = planInts + pl.permOff;
    const device int* iperm = planInts + pl.ipermOff;
    const device int* colOff = planInts + pl.colOffOff;
    const device int* rowIdx = planInts + pl.rowIdxOff;
    const device int* rowPtr = planInts + pl.rowPtrOff;
    const device int* rowCol = planInts + pl.rowColOff;
    const device int* rowEnt = planInts + pl.rowEntOff;
    const device int* hPtr = planInts + pl.hPtrOff;
    const device int2* hList = planVec2 + pl.hListOff;

    const device float* Ha = work + inst.haOff;
    const device float* L = work + inst.lOff;
    const device float* dK = work + inst.vecOff + 3 * n;
    const bool shifted = work[inst.shiftedOff] != 0.0f;
    device float* refinedZ = work + inst.zOff;

    threadgroup float* x = tgMem;
    threadgroup float* sm = x + n;
    threadgroup float* tv = sm + n;

    const uint slotIdx = steel_row_slot(uint(w), uint(rowIdxW), P.worldCount);
    for (int slot = 0; slot < 2; slot++) {
        if (slot == 0 ? !match0 : !match1) continue;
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
        simdgroup_barrier(mem_flags::mem_threadgroup);

        steel_cd_trisolve<mem_flags::mem_threadgroup>(n, lane, colOff, rowIdx, rowPtr, rowCol, rowEnt, L, x);
        if (CP.responseRefinements > 0u) {
            for (int i = int(lane); i < n; i += 32) sm[i] = x[i];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint rit = 0; rit < CP.responseRefinements; rit++) {
                steel_cd_mulH<mem_flags::mem_threadgroup>(n, lane, hPtr, hList, Ha, x, dK, shifted, CP.pivotShift, tv);
                for (int i = int(lane); i < n; i += 32) x[i] = tv[i];
                simdgroup_barrier(mem_flags::mem_threadgroup);
                steel_cd_trisolve<mem_flags::mem_threadgroup>(n, lane, colOff, rowIdx, rowPtr, rowCol, rowEnt, L, x);
                for (int i = int(lane); i < n; i += 32) sm[i] += x[i];
                simdgroup_barrier(mem_flags::mem_threadgroup);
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
            steel_cd_update_row_diag(rowDiag, gi, newDot - oldDot);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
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
    device uint* sweepArgs [[buffer(12)]],
    threadgroup float* tgMem [[threadgroup(0)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (CP.parallelSweep == 1u && tgid == 0u && tid == 0u) {
        sweepArgs[0] = 0u;
    }
    const uint sgid = tid >> 5u;
    const uint lane = tid & 31u;
    const uint instIdx = tgid * CP.simdGroupsPerTG + sgid;
    if (instIdx >= CP.instanceCount) return;
    if (steel_sparse_aborted(P)) return;

    const ClosureDirectInstanceGPU inst = instances[instIdx];
    const ClosureDirectPlanGPU pl = plans[inst.planIndex];
    const int n = inst.dofCount;
    const int w = inst.world;
    if (P.velocityPass == 2 && rowCount[2 * P.worldCount + w] == 0) return;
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
    const device int* track = rowTrack + inst.rowTrackOff;

    int totalClosureRows = 0;
    for (int kl = 0; kl < klCount; kl++) {
        totalClosureRows += track[kl * 2 + 1];
    }
    if (totalClosureRows == 0) return;

    // Fast path: no non-closure rows in this world => dv == 0, publish initLambda directly.
    if (totalClosureRows >= m) {
        if (lane == 0) {
            for (int kl = 0; kl < klCount; kl++) {
                int rStart = track[kl * 2 + 0];
                int rc = track[kl * 2 + 1];
                if (rStart < 0 || rc <= 0) continue;
                for (int r = 0; r < rc; r++) {
                    rowLambda[w * MAX_ROWS + rStart + r] = initLambda[kl * 6 + r];
                }
            }
        }
        return;
    }

    if (CP.useTG != 0u) {
        threadgroup float* dv = tgMem + sgid * CP.tgStride;
        if (CP.responseRefinements > 0u) {
            const device float* refinedZ = work + inst.zOff;
            for (int d = int(lane); d < n; d += 32) dv[d] = 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (int rowIdxW = 0; rowIdxW < m; rowIdxW++) {
                int gi = w * MAX_ROWS + rowIdxW;
                if (steel_closure_row(rowType[gi]) && steel_cd_is_factored_row(rowIdxW, klCount, track)) continue;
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
        simdgroup_barrier(mem_flags::mem_threadgroup);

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
    } else {
        device float* dv = work + inst.vecOff;
        if (CP.responseRefinements > 0u) {
            const device float* refinedZ = work + inst.zOff;
            for (int d = int(lane); d < n; d += 32) dv[d] = 0.0f;
            simdgroup_barrier(mem_flags::mem_device);
            for (int rowIdxW = 0; rowIdxW < m; rowIdxW++) {
                int gi = w * MAX_ROWS + rowIdxW;
                if (steel_closure_row(rowType[gi]) && steel_cd_is_factored_row(rowIdxW, klCount, track)) continue;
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
}

// ─────────────────────────────────────────────────────────────────────────────
// 1-thread-per-articulation fast path for n <= 32:
// 32 replicated worlds execute in lockstep per SIMD-group with zero barriers,
// zero simd_sum reductions, 100% scalar-cached uniform plan reads, and
// register-resident vectors (plus register-resident Ha/L for n <= 8, nnz <= 36).
// ─────────────────────────────────────────────────────────────────────────────

template <typename PtrL, typename PtrV>
inline void steel_cd_trisolve_thread(
    int n,
    const device int* colOff,
    const device int* rowIdx,
    const device int* rowPtr,
    const device int* rowCol,
    const device int* rowEnt,
    PtrL L,
    PtrV x
) {
    for (int i = 0; i < n; i++) {
        int e0 = rowPtr[i], e1 = rowPtr[i + 1];
        float acc = 0.0f;
        for (int e = e0; e < e1; e++) {
            acc += L[rowEnt[e]] * x[rowCol[e]];
        }
        x[i] = (x[i] - acc) / L[colOff[i]];
    }
    for (int j = n - 1; j >= 0; j--) {
        int o = colOff[j], o1 = colOff[j + 1];
        float acc = 0.0f;
        for (int e = o + 1; e < o1; e++) {
            acc += L[e] * x[rowIdx[e]];
        }
        x[j] = (x[j] - acc) / L[o];
    }
}

template <typename PtrHa, typename PtrV>
inline void steel_cd_mulH_thread(
    int n,
    const device int* hPtr,
    const device int2* hList,
    PtrHa Ha,
    PtrV x,
    PtrV dK,
    bool shifted,
    float pivotShift,
    PtrV out
) {
    for (int i = 0; i < n; i++) {
        float s = shifted ? pivotShift * dK[i] * x[i] : 0.0f;
        int c0 = hPtr[i], c1 = hPtr[i + 1];
        for (int c = c0; c < c1; c++) {
            int2 rec = hList[c];
            s += Ha[rec.x] * x[rec.y];
        }
        out[i] = s;
    }
}

template <typename PtrHa, typename PtrL, typename PtrV>
inline void steel_cd_solve_thread_body(
    constant Params& P,
    constant ClosureDirectParams& CP,
    const ClosureDirectInstanceGPU inst,
    const ClosureDirectPlanGPU pl,
    const device int* planInts,
    const device int4* planPairs,
    const device int4* planAsmRec,
    const device int2* planVec2,
    const device int* instanceClosures,
    const device int* artLStart,
    const device float* Lbuf,
    const device int* rowType,
    const device int* rowBlockMeta,
    const device float* rowJ,
    device float* rowY,
    device float* rowDiag,
    const device float* rowRhs,
    device float* rowLambda,
    device float* vOut,
    device float* closureFactors,
    device float* work,
    device int* track,
    device atomic_uint* sweepArgs,
    int m,
    PtrHa Ha,
    PtrL L,
    PtrV x,
    PtrV sm,
    PtrV g0,
    PtrV dK,
    PtrV tv
) {
    const int n = inst.dofCount;
    const int naMax = pl.naMax;
    const int nnz = pl.nnz;
    const int w = inst.world;
    const int dofStart = inst.dofStart;
    const int klCount = inst.closureCount;
    const int maxSup = pl.maxSupport;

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

    device float* scaledJ = work + inst.scaledJOff;
    device float* sqrtW = work + inst.sqrtWOff;
    device float* Q = work + inst.qOff;
    device float* initLambda = work + inst.initLambdaOff;
    device float* vClosure = work + inst.vClosureOff;

    // 0. Locate factored closure rows and mark PGS closure blocks skipped.
    int totalClosureRows = 0;
    for (int kl = 0; kl < klCount; kl++) {
        int c = instanceClosures[inst.closureListOff + kl];
        // steel_solve_closure_block checks diagonal A[a * n + a] < 0 with stride n = closureRows (3, 5, or 6);
        // fill the full 6x6 block with -1 so every diagonal is skipped regardless of closure row count.
        for (int k = 0; k < 36; k++) {
            closureFactors[c * 36 + k] = -1.0f;
        }
        int first = m, cnt = 0;
        for (int r = 0; r < m; r++) {
            int gi = w * MAX_ROWS + r;
            if (steel_closure_row(rowType[gi]) && rowBlockMeta[gi * 8 + 5] == c) {
                if (r < first) first = r;
                cnt += 1;
            }
        }
        totalClosureRows += cnt;
        track[kl * 2 + 0] = cnt > 0 ? first : -1;
        track[kl * 2 + 1] = cnt;
    }
    if (totalClosureRows == 0) return;

    // 1. Reconstruct sparse ancestor-layout Ha = L^T L from reverse-Cholesky bL.
    const device float* artL = Lbuf + artLStart[inst.articulation];
    for (int d = 0; d < n; d++) {
        int nad = na[d];
        for (int s = 0; s < nad; s++) {
            int idx = d * naMax + s;
            int a = ancestors[idx];
            int kStart = max(d, a);
            float sum = 0.0f;
            for (int k = kStart; k < n; k++) {
                sum += artL[k * n + d] * artL[k * n + a];
            }
            Ha[idx] = sum;
        }
    }

    // 2. Closure weights, scaled J, and Q.
    for (int kl = 0; kl < klCount; kl++) {
        int rStart = track[kl * 2 + 0];
        int rc = track[kl * 2 + 1];
        int s0 = supStart[kl], ns = supStart[kl + 1] - s0;
        device float* Jk = scaledJ + kl * 6 * maxSup;
        for (int r = 0; r < rc; r++) {
            int rowIdxW = rStart + r;
            int gi = w * MAX_ROWS + rowIdxW;
            rowLambda[gi] = 0.0f;
            rowDiag[gi] = 0.0f;
            int slot = rowBlockMeta[gi * 8 + 0] == dofStart ? 0 : 1;
            const device float* Jr = rowJ + steel_row_slot(uint(w), uint(rowIdxW), P.worldCount) * ROW_STRIDE
                                     + slot * BLOCK_DOFS;
            float jv = 0.0f, js = 0.0f;
            for (int a = 0; a < ns; a++) {
                int d = supDof[s0 + a];
                float val = Jr[d];
                jv += val * vOut[dofStart + d];
                float hd = Ha[d * naMax];
                if (hd > 0.0f) js += val * val / hd;
            }
            float wVal = js > 0.0f ? 1.0f / (CP.eps * js) : 0.0f;
            float sw = sqrt(wVal);
            float q = sw * (jv + rowRhs[gi]);
            for (int a = 0; a < ns; a++) {
                int d = supDof[s0 + a];
                Jk[r * maxSup + a] = Jr[d] * sw;
            }
            sqrtW[kl * 6 + r] = sw;
            Q[kl * 6 + r] = q;
            initLambda[kl * 6 + r] = 0.0f;
        }
    }

    // 3. Assemble g0 = -J^T W r0.
    for (int i = 0; i < n; i++) {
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

    // 4. Assemble P K P^T and factor via level-by-level supernodal Cholesky.
    bool shifted = false;
    for (int pass = 0; pass < 2; pass++) {
        for (int e = 0; e < nnz; e++) {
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
        if (pass == 0) {
            for (int i = 0; i < n; i++) dK[i] = L[colOff[i]];
        } else {
            for (int i = 0; i < n; i++) L[colOff[i]] += CP.pivotShift * dK[i];
        }

        bool fail = false;
        for (int lev = 0; lev < pl.levelCount; lev++) {
            int l0 = lvlStart[lev], l1 = lvlStart[lev + 1];
            for (int li = l0; li < l1; li++) {
                int s = lvlSn[li];
                int c0 = snC0[s], sw = snW[s], sq = snQ[s];
                for (int ui = updStart[s]; ui < updStart[s + 1]; ui++) {
                    int4 pr = pairs[ui];
                    int d = pr.x, p0 = pr.y, p1 = pr.z, relBase = pr.w;
                    int c0d = snC0[d], wd = snW[d], qd = snQ[d];
                    for (int pj = p0; pj < p1; pj++) {
                        int t = rowIdx[colOff[c0d] + pj] - c0;
                        int colT = colOff[c0 + t] - t;
                        for (int pi = pj; pi < qd; pi++) {
                            float acc = 0.0f;
                            for (int c = 0; c < wd; c++) {
                                int oc = colOff[c0d + c] - c;
                                acc += L[oc + pi] * L[oc + pj];
                            }
                            L[colT + rel[relBase + pi - p0]] -= acc;
                        }
                    }
                }
                for (int t = 0; t < sw; t++) {
                    int o = colOff[c0 + t];
                    float raw = L[o];
                    float floorVal = max(CP.pivotFloor * dK[c0 + t], 1.0e-30f);
                    if (pass == 0 && (!isfinite(raw) || raw <= floorVal)) fail = true;
                    float piv = sqrt(max(raw, floorVal));
                    float invPiv = 1.0f / piv;
                    L[o] = piv;
                    for (int u = 1; u < sq - t; u++) {
                        L[o + u] *= invPiv;
                    }
                    for (int t2 = t + 1; t2 < sw; t2++) {
                        int o2 = colOff[c0 + t2];
                        float scale = L[o + t2 - t];
                        for (int u = 0; u < sq - t2; u++) {
                            L[o2 + u] -= L[o + t2 - t + u] * scale;
                        }
                    }
                }
            }
        }
        if (pass == 1) {
            shifted = true;
            break;
        }
        if (!fail) break;
    }

    // 5. Primal solve + refinements.
    for (int i = 0; i < n; i++) {
        x[i] = g0[i];
        sm[i] = 0.0f;
    }
    for (uint it = 0; it < CP.nsolve; it++) {
        if (it > 0) {
            steel_cd_mulH_thread(n, hPtr, hList, Ha, x, dK, shifted, CP.pivotShift, tv);
            for (int i = 0; i < n; i++) x[i] = g0[i] + tv[i];
        }
        steel_cd_trisolve_thread(n, colOff, rowIdx, rowPtr, rowCol, rowEnt, L, x);
        for (int i = 0; i < n; i++) sm[i] += x[i];
    }

    // 6. Update articulation velocity, save vClosure, and compute initial closure impulses.
    for (int i = 0; i < n; i++) {
        int d = perm[i];
        float vn = vOut[dofStart + d] + x[i];
        vOut[dofStart + d] = vn;
        vClosure[d] = vn;
    }
    for (int kl = 0; kl < klCount; kl++) {
        int rc = track[kl * 2 + 1];
        if (rc <= 0) continue;
        int s0 = supStart[kl], ns = supStart[kl + 1] - s0;
        const device float* Jk = scaledJ + kl * 6 * maxSup;
        for (int r = 0; r < rc; r++) {
            float dot = 0.0f;
            for (int a = 0; a < ns; a++) {
                int d = supDof[s0 + a];
                dot += Jk[r * maxSup + a] * sm[iperm[d]];
            }
            initLambda[kl * 6 + r] = -sqrtW[kl * 6 + r] * (float(CP.nsolve) * Q[kl * 6 + r] + dot);
        }
    }

    if (totalClosureRows >= m || CP.parallelSweep == 2u) return;

    if (CP.parallelSweep == 1u) {
        device float* HaOut = work + inst.haOff;
        device float* LOut = work + inst.lOff;
        device float* dKOut = work + inst.vecOff + 3 * n;
        for (int idx = 0; idx < n * naMax; idx++) HaOut[idx] = Ha[idx];
        for (int e = 0; e < nnz; e++) LOut[e] = L[e];
        for (int i = 0; i < n; i++) dKOut[i] = dK[i];
        work[inst.shiftedOff] = shifted ? 1.0f : 0.0f;
        atomic_fetch_max_explicit(sweepArgs, uint(m), memory_order_relaxed);
        return;
    }

    // 7. Throughput path: inline sweep contact coupling.
    device float* refinedZ = work + inst.zOff;
    for (int rowIdxW = 0; rowIdxW < m; rowIdxW++) {
        int gi = w * MAX_ROWS + rowIdxW;
        if (steel_closure_row(rowType[gi]) && steel_cd_is_factored_row(rowIdxW, klCount, track)) continue;
        for (int slot = 0; slot < 2; slot++) {
            if (rowBlockMeta[gi * 8 + slot * 2 + 0] != dofStart || rowBlockMeta[gi * 8 + slot * 2 + 1] != n) {
                continue;
            }
            uint slotIdx = steel_row_slot(uint(w), uint(rowIdxW), P.worldCount);
            const device float* Jr = rowJ + slotIdx * ROW_STRIDE + slot * BLOCK_DOFS;
            device float* Yr = rowY + slotIdx * ROW_STRIDE + slot * BLOCK_DOFS;

            float oldDot = 0.0f;
            bool anyNz = false;
            for (int d = 0; d < n; d++) {
                float jv = Jr[d];
                x[iperm[d]] = jv;
                if (jv != 0.0f) {
                    anyNz = true;
                    oldDot += jv * Yr[d];
                }
            }
            if (!anyNz) {
                if (CP.responseRefinements > 0u) {
                    device float* Zr = refinedZ + rowIdxW * n;
                    for (int d = 0; d < n; d++) Zr[d] = 0.0f;
                }
                continue;
            }

            steel_cd_trisolve_thread(n, colOff, rowIdx, rowPtr, rowCol, rowEnt, L, x);
            if (CP.responseRefinements > 0u) {
                for (int i = 0; i < n; i++) sm[i] = x[i];
                for (uint rit = 0; rit < CP.responseRefinements; rit++) {
                    steel_cd_mulH_thread(n, hPtr, hList, Ha, x, dK, shifted, CP.pivotShift, tv);
                    for (int i = 0; i < n; i++) x[i] = tv[i];
                    steel_cd_trisolve_thread(n, colOff, rowIdx, rowPtr, rowCol, rowEnt, L, x);
                    for (int i = 0; i < n; i++) sm[i] += x[i];
                }
                device float* Zr = refinedZ + rowIdxW * n;
                for (int i = 0; i < n; i++) Zr[perm[i]] = sm[i];
            }

            float newDot = 0.0f;
            for (int d = 0; d < n; d++) {
                float yNew = x[iperm[d]];
                Yr[d] = yNew;
                newDot += Jr[d] * yNew;
            }
            steel_cd_update_row_diag(rowDiag, gi, newDot - oldDot);
        }
    }
}

kernel void steel_closure_direct_solve_thread(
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
    device atomic_uint* sweepArgs [[buffer(23)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= CP.instanceCount) return;
    if (steel_sparse_aborted(P)) return;

    const ClosureDirectInstanceGPU inst = instances[gid];
    if (P.velocityPass == 2 && rowCount[2 * P.worldCount + inst.world] == 0) return;
    const ClosureDirectPlanGPU pl = plans[inst.planIndex];
    const int n = inst.dofCount;
    const int m = rowCount[inst.world];
    device int* track = rowTrack + inst.rowTrackOff;

    if (n <= 8 && pl.nnz <= 36 && n * pl.naMax <= 64) {
        float Ha[64];
        float L[36];
        float x[8], sm[8], g0[8], dK[8], tv[8];
        steel_cd_solve_thread_body(
            P, CP, inst, pl, planInts, planPairs, planAsmRec, planVec2, instanceClosures,
            artLStart, Lbuf, rowType, rowBlockMeta, rowJ, rowY, rowDiag, rowRhs, rowLambda,
            vOut, closureFactors, work, track, sweepArgs, m, Ha, L, x, sm, g0, dK, tv);
    } else {
        device float* Ha = work + inst.haOff;
        device float* L = work + inst.lOff;
        float x[32], sm[32], g0[32], dK[32], tv[32];
        steel_cd_solve_thread_body(
            P, CP, inst, pl, planInts, planPairs, planAsmRec, planVec2, instanceClosures,
            artLStart, Lbuf, rowType, rowBlockMeta, rowJ, rowY, rowDiag, rowRhs, rowLambda,
            vOut, closureFactors, work, track, sweepArgs, m, Ha, L, x, sm, g0, dK, tv);
    }
}

kernel void steel_closure_direct_reaction_thread(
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
    device uint* sweepArgs [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    if (CP.parallelSweep == 1u && gid == 0u) {
        sweepArgs[0] = 0u;
    }
    if (gid >= CP.instanceCount) return;
    if (steel_sparse_aborted(P)) return;

    const ClosureDirectInstanceGPU inst = instances[gid];
    const ClosureDirectPlanGPU pl = plans[inst.planIndex];
    const int n = inst.dofCount;
    const int w = inst.world;
    if (P.velocityPass == 2 && rowCount[2 * P.worldCount + w] == 0) return;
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
    const device int* track = rowTrack + inst.rowTrackOff;

    int totalClosureRows = 0;
    for (int kl = 0; kl < klCount; kl++) {
        totalClosureRows += track[kl * 2 + 1];
    }
    if (totalClosureRows == 0) return;
    if (totalClosureRows >= m) {
        for (int kl = 0; kl < klCount; kl++) {
            int rStart = track[kl * 2 + 0];
            int rc = track[kl * 2 + 1];
            if (rStart < 0 || rc <= 0) continue;
            for (int r = 0; r < rc; r++) {
                rowLambda[w * MAX_ROWS + rStart + r] = initLambda[kl * 6 + r];
            }
        }
        return;
    }

    float dv[32];
    if (CP.responseRefinements > 0u) {
        const device float* refinedZ = work + inst.zOff;
        for (int d = 0; d < n; d++) dv[d] = 0.0f;
        for (int rowIdxW = 0; rowIdxW < m; rowIdxW++) {
            int gi = w * MAX_ROWS + rowIdxW;
            if (steel_closure_row(rowType[gi]) && steel_cd_is_factored_row(rowIdxW, klCount, track)) continue;
            float lam = rowLambda[gi];
            if (lam == 0.0f) continue;
            bool touches = (rowBlockMeta[gi * 8 + 0] == dofStart && rowBlockMeta[gi * 8 + 1] == n)
                           || (rowBlockMeta[gi * 8 + 2] == dofStart && rowBlockMeta[gi * 8 + 3] == n);
            if (!touches) continue;
            const device float* Zr = refinedZ + rowIdxW * n;
            for (int d = 0; d < n; d++) dv[d] += Zr[d] * lam;
        }
    } else {
        for (int d = 0; d < n; d++) {
            dv[d] = vOut[dofStart + d] - vClosure[d];
        }
    }

    for (int kl = 0; kl < klCount; kl++) {
        int rStart = track[kl * 2 + 0];
        int rc = track[kl * 2 + 1];
        if (rStart < 0 || rc <= 0) continue;
        int s0 = supStart[kl], ns = supStart[kl + 1] - s0;
        const device float* Jk = scaledJ + kl * 6 * maxSup;
        for (int r = 0; r < rc; r++) {
            float dot = 0.0f;
            for (int a = 0; a < ns; a++) {
                int d = supDof[s0 + a];
                dot += Jk[r * maxSup + a] * dv[d];
            }
            rowLambda[w * MAX_ROWS + rStart + r] = initLambda[kl * 6 + r] - sqrtW[kl * 6 + r] * dot;
        }
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Newton's articulated_contact_response="propagation" (appended to steel.metal
// when a solver is constructed with it; shares the prelude and row solver).
//
// See SteelPropagation.swift for the formulation: per-body private velocity
// copies during the propagation sweep, the split (mass-splitting) response
// Ysplit = Y + L^-1 diag((n_j-1)/D_j) L^-T J^T from the leaf-first tree
// factorization H = L^T D L, then the sweep's impulse change applied with the
// exact response Y (the tree propagation). Each row is solved by the same
// steel_solve_row law as the immediate response.
//
// Preparation splits into three kernels: per-world classification/indexing,
// per-row parallel split-response triangular solves, and per-world tangent
// coupling + scratch reset. Solve launches one threadgroup (up to 4 SIMD
// groups) per world so all threads cooperate on velocity copies, impulse
// deltas, and tree propagation while SIMD group 0 executes steel_solve_row<32>
// in exact row order.

constant constexpr int PROP_DENSE = -2;
constant constexpr uint PROP_SOLVE_MAX_SIMDS = 4u;
// Static threadgroup caches for steel_prop_solve (16 KB total, fits 2+ TGs/core):
//   sV:       512 floats (2 KB)  world velocity cache when nD <= 512
//   sBodyVel: 2048 floats (8 KB) per-body velocity cache (256 bodies at BLOCK_DOFS=8)
//   sLambda:  1536 floats (6 KB) row impulse cache when m <= 1536
constant constexpr int PROP_TG_V_FLOATS = 512;
constant constexpr int PROP_TG_BODY_FLOATS = 2048;
constant constexpr int PROP_TG_LAMBDA_FLOATS = 1536;

// Row velocity view for a propagation unit: coordinates of the first block
// live in the first body's private copy, those of the second block in the
// second body's.
struct SteelPropVelocity {
    device float* a;
    int startA;
    int endA;
    device float* b;
    int startB;
    device float& operator[](int k) const { return (k >= startA && k < endA) ? a[k - startA] : b[k - startB]; }
};

struct SteelPropVelocityTG {
    threadgroup float* a;
    int startA;
    int endA;
    threadgroup float* b;
    int startB;
    threadgroup float& operator[](int k) const { return (k >= startA && k < endA) ? a[k - startA] : b[k - startB]; }
};

struct SteelPropLambdasTG {
    threadgroup float* data;
    uint base;
    threadgroup float& operator[](uint gi) const { return data[gi - base]; }
    threadgroup float& operator[](int gi) const { return data[uint(gi) - base]; }
};

inline SteelPropVelocity steel_prop_view(
    uint gi, int dofBase, const device int* rowBlockMeta, const device int2* slotBody, device float* bodyVelocity) {
    int2 bodies = slotBody[gi];
    SteelPropVelocity view;
    view.startA = rowBlockMeta[gi * 8 + 0] - dofBase;
    view.endA = view.startA + rowBlockMeta[gi * 8 + 1];
    view.a = bodyVelocity + max(bodies.x, 0) * BLOCK_DOFS;
    view.startB = rowBlockMeta[gi * 8 + 2] - dofBase;
    view.b = bodyVelocity + max(bodies.y, 0) * BLOCK_DOFS;
    return view;
}

inline SteelPropVelocityTG steel_prop_view_tg(uint gi,
                                              int dofBase,
                                              int bodyBase,
                                              const device int* rowBlockMeta,
                                              const device int2* slotBody,
                                              threadgroup float* sBodyVel) {
    int2 bodies = slotBody[gi];
    SteelPropVelocityTG view;
    view.startA = rowBlockMeta[gi * 8 + 0] - dofBase;
    view.endA = view.startA + rowBlockMeta[gi * 8 + 1];
    view.a = sBodyVel + max(bodies.x - bodyBase, 0) * BLOCK_DOFS;
    view.startB = rowBlockMeta[gi * 8 + 2] - dofBase;
    view.b = sBodyVel + max(bodies.y - bodyBase, 0) * BLOCK_DOFS;
    return view;
}

// World-scoped row-major view over rowJ / rowY / rowYSplit: avoids per-row
// integer division when `world` and `worldBase = world * MAX_ROWS` are known.
struct SteelPropRowMajor {
    const device float* data;
    uint worlds;
    uint world;
    uint worldBase;
    const device float* row(uint gi) const {
        return data + steel_row_slot(world, gi - worldBase, worlds) * ROW_STRIDE;
    }
};
inline float2 steel_entry(SteelPropRowMajor rows, int gi, int k) {
    return ((const device float2*)rows.row(uint(gi)))[k];
}

inline bool steel_prop_first_tangent(int i, int m, uint w, const device int* rowType, const device int* rowParent) {
    uint gi = w * MAX_ROWS + i;
    int t = rowType[gi];
    return (t == ROW_FRICTION || t == ROW_ROLLING) && i + 1 < m && rowType[gi + 1] == t
           && rowParent[gi] == rowParent[gi + 1]
           && (t == ROW_FRICTION ? i == rowParent[gi] + 1 : rowType[gi - 1] != ROW_ROLLING);
}

// A start per articulation (including zero-DOF trees), then two entries per row.
inline int steel_prop_rows_by_art_stride(int artCount) {
    return artCount + 1 + 2 * MAX_ROWS;
}

// Phase 1 (one thread per world): classify rows, collect the distinct
// contact-bearing bodies, accumulate jointShare along ancestors, and build
// rowsByArticulation. Leaves jointShare and bodyMark populated for Phase 2;
// Phase 3 clears them cleanly for the next step.
kernel void steel_prop_prepare_classify(constant Params& P [[buffer(0)]],
                                        const device int* rowCount [[buffer(1)]],
                                        const device int* rowType [[buffer(2)]],
                                        const device int* rowBlockMeta [[buffer(4)]],
                                        const device int2* rowBodies [[buffer(5)]],
                                        const device int* bodyJoint [[buffer(6)]],
                                        const device int* jointArticulation [[buffer(7)]],
                                        const device int* jointAncestor [[buffer(8)]],
                                        const device int* dofJoint [[buffer(11)]],
                                        device int2* slotBody [[buffer(16)]],
                                        device int4* bodyList [[buffer(20)]],
                                        device int* worldBodyCount [[buffer(21)]],
                                        device int* jointShare [[buffer(22)]],
                                        device int* bodyMark [[buffer(23)]],
                                        const device int* artDofStart [[buffer(26)]],
                                        const device int* artDofCount [[buffer(27)]],
                                        device int* rowsByArticulation [[buffer(28)]],
#if STEEL_HETEROGENEOUS_WORLDS
                                        const device int* worldArtStart [[buffer(30)]],
#endif
                                        uint w [[thread_position_in_grid]]) {
    if (w >= P.worldCount || steel_sparse_aborted(P))
        return;
    const int m = min(rowCount[w], int(P.mappedMaxRows));
    int bodies = 0;
    device int4* list = bodyList + w * 2 * MAX_ROWS;
#if STEEL_HETEROGENEOUS_WORLDS
    const int firstArt = worldArtStart[w];
    const int artCount = worldArtStart[w + 1] - firstArt;
    const int artStride = STEEL_MAX_WORLD_ARTS;
#else
    const int artCount = int(P.articulationCount / P.worldCount);
    const int firstArt = int(w) * artCount;
    const int artStride = artCount;
#endif
    device int* starts = rowsByArticulation + w * steel_prop_rows_by_art_stride(artStride);
    device int* entries = starts + artStride + 1;

    // Fast single-pass path for single-body free-rigid worlds (e.g. nut_bolt_sdf):
    // every row belongs to articulation `firstArt` and at most one body, avoiding all
    // bodyJoint/jointArticulation/dofJoint/jointAncestor pointer chases and 3x row scans.
    if (P.bodyCount == P.articulationCount && artCount == 1) {
        int entryCount = 0;
        int seenBody = -1;
        for (int i = 0; i < m; i++) {
            uint gi = w * MAX_ROWS + i;
            int w0 = rowBlockMeta[gi * 8 + 1];
            int w1 = rowBlockMeta[gi * 8 + 3];
            if (w0 > 0)
                entries[entryCount++] = (i << 1) | 0;
            if (w1 > 0)
                entries[entryCount++] = (i << 1) | 1;
            int t = rowType[gi];
            int2 sb = int2(PROP_DENSE);
            if (t == ROW_CONTACT || t == ROW_FRICTION || t == ROW_ROLLING || t == ROW_SPIN || t == ROW_TORSION) {
                int2 rb = rowBodies[gi];
                int b0 = rb.x, b1 = rb.y;
                if (!(b0 >= 0 && b0 == b1)) {
                    int2 s = int2(b0 >= 0 ? b0 : b1, (b0 >= 0 && b1 >= 0) ? b1 : -1);
                    if (w0 <= 0)
                        s.x = -1;
                    if (w1 <= 0)
                        s.y = -1;
                    if (s.x >= 0 || s.y >= 0) {
                        sb = int2(s.x < 0 ? -1 : s.x, s.y);
                        if (seenBody < 0)
                            seenBody = s.x >= 0 ? s.x : s.y;
                    }
                }
            }
            slotBody[gi] = sb;
        }
        if (seenBody >= 0) {
            list[0] = int4(seenBody, artDofStart[firstArt], artDofCount[firstArt], firstArt);
            bodies = 1;
        }
        worldBodyCount[w] = bodies;
        starts[0] = 0;
        starts[1] = entryCount;
        return;
    }

    // Classify rows and collect the distinct contact-bearing bodies.
    for (int i = 0; i < m; i++) {
        uint gi = w * MAX_ROWS + i;
        slotBody[gi] = int2(PROP_DENSE);
        int t = rowType[gi];
        if (t != ROW_CONTACT && t != ROW_FRICTION && t != ROW_ROLLING && t != ROW_SPIN && t != ROW_TORSION)
            continue;
        int b0 = rowBodies[gi].x, b1 = rowBodies[gi].y;
        int a0 = b0 >= 0 ? jointArticulation[bodyJoint[b0]] : -1;
        int a1 = b1 >= 0 ? jointArticulation[bodyJoint[b1]] : -1;
        // Two links of one articulation share one block: keep it dense
        // (Newton's propagation_same_articulation_rows=False).
        if (a0 >= 0 && a0 == a1)
            continue;
        int2 s = int2(b0 >= 0 ? b0 : b1, (b0 >= 0 && b1 >= 0) ? b1 : -1);
        int w0 = rowBlockMeta[gi * 8 + 1], w1 = rowBlockMeta[gi * 8 + 3];
        if (w0 <= 0)
            s.x = -1;
        if (w1 <= 0)
            s.y = -1;
        if (s.x < 0 && s.y < 0)
            continue;
        slotBody[gi] = int2(s.x < 0 ? -1 : s.x, s.y);
        for (int side = 0; side < 2; side++) {
            int body = side == 0 ? s.x : s.y;
            if (body < 0 || bodyMark[body] != 0)
                continue;
            bodyMark[body] = 1;
            int art = jointArticulation[bodyJoint[body]];
            list[bodies++] = int4(body, artDofStart[art], artDofCount[art], art);
            for (int joint = bodyJoint[body]; joint >= 0; joint = jointAncestor[joint])
                jointShare[joint] += 1;
        }
    }

    worldBodyCount[w] = bodies;

    // The rows touching each articulation's block, in row order (slot 0
    // before slot 1): the ordered applies walk only these instead of every
    // row of the world for every coordinate.
    {
        for (int k = 0; k <= artCount; k++)
            starts[k] = 0;
        for (int i = 0; i < m; i++) {
            uint gi = w * MAX_ROWS + i;
            for (int slot = 0; slot < 2; slot++) {
                if (rowBlockMeta[gi * 8 + slot * 2 + 1] <= 0)
                    continue;
                starts[jointArticulation[dofJoint[rowBlockMeta[gi * 8 + slot * 2]]] - firstArt + 1] += 1;
            }
        }
        for (int k = 0; k < artCount; k++)
            starts[k + 1] += starts[k];
        for (int i = 0; i < m; i++) {
            uint gi = w * MAX_ROWS + i;
            for (int slot = 0; slot < 2; slot++) {
                if (rowBlockMeta[gi * 8 + slot * 2 + 1] <= 0)
                    continue;
                int art = jointArticulation[dofJoint[rowBlockMeta[gi * 8 + slot * 2]]] - firstArt;
                entries[starts[art]++] = (i << 1) | slot;
            }
        }
        for (int k = artCount; k > 0; k--)
            starts[k] = starts[k - 1];
        starts[0] = 0;
    }
}

// Phase 2 (one thread per active row, 2D world-coherent dispatch x=row, y=world):
// copy rowY into rowYSplit and solve the mass-splitting triangular systems in
// parallel across all propagation rows.
kernel void steel_prop_prepare_split(constant Params& P [[buffer(0)]],
                                     const device int* rowCount [[buffer(1)]],
                                     const device int* rowBlockMeta [[buffer(4)]],
                                     const device int* bodyJoint [[buffer(6)]],
                                     const device int* jointArticulation [[buffer(7)]],
                                     const device int* jointAncestor [[buffer(8)]],
                                     const device int* artLStart [[buffer(9)]],
                                     const device float* Lbuf [[buffer(10)]],
                                     const device int* dofJoint [[buffer(11)]],
                                     const device int* dofParent [[buffer(12)]],
                                     const device float* rowJ [[buffer(13)]],
                                     const device float* rowY [[buffer(14)]],
                                     const device float* rowDiag [[buffer(15)]],
                                     const device int2* slotBody [[buffer(16)]],
                                     device float* rowYSplit [[buffer(17)]],
                                     device float* rowDiagSplit [[buffer(18)]],
                                     const device int* jointShare [[buffer(22)]],
#if STEEL_DEVICE_DYNAMICS_SCRATCH
                                     device float* responseScratch [[buffer(29)]],
#endif
                                     uint2 tid [[thread_position_in_grid]]) {
    if (steel_sparse_aborted(P))
        return;
    // Free-rigid-only models (1 body per articulation) have jointShare <= 1 everywhere, so
    // Ysplit == Y, diagSplit == diag, and steel_prop_solve uses rowY/rowDiag directly.
    if (P.bodyCount == P.articulationCount)
        return;
    const uint i = tid.x;
    const uint w = tid.y;
    if (w >= P.worldCount || i >= P.mappedMaxRows || int(i) >= rowCount[w])
        return;
    const uint gi = w * MAX_ROWS + i;
    const int2 s = slotBody[gi];
    if (s.x == PROP_DENSE)
        return;
    const uint slotIdx = steel_row_slot(w, i, P.worldCount);
    float diag = rowDiag[gi];
    for (int slot = 0; slot < 2; slot++) {
        int width = rowBlockMeta[gi * 8 + slot * 2 + 1];
        const device float* J = rowJ + slotIdx * ROW_STRIDE + slot * BLOCK_DOFS;
        const device float* Y = rowY + slotIdx * ROW_STRIDE + slot * BLOCK_DOFS;
        device float* Ys = rowYSplit + slotIdx * ROW_STRIDE + slot * BLOCK_DOFS;
        for (int k = 0; k < width; k++)
            Ys[k] = Y[k];
        int body = slot == 0 ? s.x : s.y;
        if (width <= 0 || body < 0)
            continue;
        bool shared = false;
        for (int joint = bodyJoint[body]; joint >= 0; joint = jointAncestor[joint]) {
            if (jointShare[joint] > 1) {
                shared = true;
                break;
            }
        }
        if (!shared)
            continue;
        int base = rowBlockMeta[gi * 8 + slot * 2];
        int art = jointArticulation[bodyJoint[body]];
        const device float* Lc = Lbuf + artLStart[art];
        int n = width;
#if STEEL_DEVICE_DYNAMICS_SCRATCH
        device float* y = responseScratch + slotIdx * BLOCK_DOFS;
#else
        float y[BLOCK_DOFS];
#endif
        // H = Lc^T Lc = L_u^T D L_u with Lc = diag(sqrt(D)) L_u, so
        // L_u^-1 diag((n_j - 1) / D) L_u^-T = Lc^-1 diag(n_j - 1) Lc^-T directly.
        for (int k = 0; k < n; k++)
            y[k] = J[k];
        for (int k = n - 1; k >= 0; k--) {
            float yk = y[k];
            if (yk == 0.0f)
                continue;
            float uk = yk / Lc[k * n + k];
            y[k] = uk;
            for (int a = dofParent[base + k]; a >= 0; a = dofParent[base + a])
                y[a] -= Lc[k * n + a] * uk;
        }
        int firstNz = n;
        for (int k = 0; k < n; k++) {
            float extra = float(jointShare[dofJoint[base + k]] - 1);
            float val = extra > 0.0f ? extra * y[k] : 0.0f;
            y[k] = val;
            if (val != 0.0f && firstNz == n)
                firstNz = k;
        }
        for (int k = firstNz; k < n; k++) {
            float sum = y[k];
            for (int a = dofParent[base + k]; a >= firstNz; a = dofParent[base + a])
                sum -= Lc[k * n + a] * y[a];
            y[k] = sum / Lc[k * n + k];
        }
        for (int k = firstNz; k < n; k++) {
            float yk = y[k];
            Ys[k] += yk;
            diag += J[k] * yk;
        }
    }
    rowDiagSplit[gi] = diag;
}

// Phase 3 (one threadgroup per world): compute split tangent-pair coupling
// across rows in parallel, then reset the per-step body/joint scratch.
kernel void steel_prop_prepare_finalize(constant Params& P [[buffer(0)]],
                                        const device int* rowCount [[buffer(1)]],
                                        const device int* rowType [[buffer(2)]],
                                        const device int* rowParent [[buffer(3)]],
                                        const device int* rowBlockMeta [[buffer(4)]],
                                        const device int* bodyJoint [[buffer(6)]],
                                        const device int* jointAncestor [[buffer(8)]],
                                        const device float* rowJ [[buffer(13)]],
                                        const device int2* slotBody [[buffer(16)]],
                                        const device float* rowYSplit [[buffer(17)]],
                                        device float* rowK01Split [[buffer(19)]],
                                        const device int4* bodyList [[buffer(20)]],
                                        const device int* worldBodyCount [[buffer(21)]],
                                        device int* jointShare [[buffer(22)]],
                                        device int* bodyMark [[buffer(23)]],
                                        device int* artMark [[buffer(24)]],
                                        uint w [[threadgroup_position_in_grid]],
                                        uint tid [[thread_position_in_threadgroup]],
                                        uint threads [[threads_per_threadgroup]]) {
    if (w >= P.worldCount || steel_sparse_aborted(P))
        return;
    const int m = min(rowCount[w], int(P.mappedMaxRows));

    // Tangent-pair coupling through the split response (not needed when every articulation is a single body).
    if (P.bodyCount != P.articulationCount) {
        for (int i = int(tid); i < m; i += int(threads)) {
            uint gi = w * MAX_ROWS + i;
            if (slotBody[gi].x == PROP_DENSE || !steel_prop_first_tangent(i, m, w, rowType, rowParent))
                continue;
            const uint slot0 = steel_row_slot(w, uint(i), P.worldCount);
            const uint slot1 = steel_row_slot(w, uint(i + 1), P.worldCount);
            float k01 = 0.0f;
            for (int slot = 0; slot < 2; slot++) {
                int width = rowBlockMeta[gi * 8 + slot * 2 + 1];
                const device float* J1 = rowJ + slot1 * ROW_STRIDE + slot * BLOCK_DOFS;
                const device float* Ys0 = rowYSplit + slot0 * ROW_STRIDE + slot * BLOCK_DOFS;
                for (int k = 0; k < width; k++)
                    k01 += J1[k] * Ys0[k];
            }
            rowK01Split[gi] = k01;
        }
    }

    // Leave the shared scratch clean for the next world/step.
    if (tid == 0) {
        const int bodies = worldBodyCount[w];
        const device int4* list = bodyList + w * 2 * MAX_ROWS;
        for (int b = 0; b < bodies; b++) {
            int body = list[b].x;
            bodyMark[body] = 0;
            artMark[list[b].w] = 0;
            for (int joint = bodyJoint[body]; joint >= 0; joint = jointAncestor[joint])
                jointShare[joint] = 0;
        }
    }
}

// Apply `scales[base + i] * Y_i` of the rows touching each articulation to the
// world velocity, one thread per coordinate, rows in order (the CPU oracle's
// summation order). Every entry in `rowsByArticulation` for `art` spans the
// articulation's full block `[artDofStart[globalArt], +artDofCount[globalArt])`.
template <typename VelPtr, typename ScalePtr>
inline void steel_prop_apply_rows(uint w,
                                  uint worlds,
                                  int dofBase,
                                  int nD,
                                  int firstArt,
                                  int artStride,
                                  uint tid,
                                  uint threads,
                                  const device float* rowY,
                                  VelPtr v,
                                  const device int* rowsByArticulation,
                                  const device int* dofArticulation,
                                  const device int* artDofStart,
                                  ScalePtr scales) {
    const device int* starts = rowsByArticulation + w * steel_prop_rows_by_art_stride(artStride);
    const device int* entries = starts + artStride + 1;
    const uint base = w * MAX_ROWS;
    for (int d = int(tid); d < nD; d += int(threads)) {
        const int globalArt = dofArticulation[dofBase + d];
        const int art = globalArt - firstArt;
        const int begin = starts[art];
        const int end = starts[art + 1];
        if (begin == end)
            continue;
        const int localDof = dofBase + d - artDofStart[globalArt];
        float value = v[d];
        for (int e = begin; e < end; e++) {
            const int entry = entries[e];
            const int i = entry >> 1, slot = entry & 1;
            const float scale = scales[base + i];
            if (scale == 0.0f)
                continue;
            value += rowY[steel_row_slot(w, uint(i), worlds) * ROW_STRIDE + slot * BLOCK_DOFS + localDof] * scale;
        }
        v[d] = value;
    }
}

// Pre-classify a range [i, unitEnd) into compact solve units matching steel_solve_row's exact
// dispatch order so repeated PGS iterations skip steel_unit_end, slotBody, and metadata re-checks.
constant constexpr int PROP_UNIT_SCALAR = 0;
constant constexpr int PROP_UNIT_TANGENTS = 1;
constant constexpr int PROP_UNIT_CONE = 2;
constant constexpr int PROP_TG_UNIT_CAP = PROP_TG_BODY_FLOATS / 2;

inline int steel_prop_plan_unit_span(int i,
                                     int unitEnd,
                                     uint base,
                                     constant Params& P,
                                     const device int* rowBlockMeta,
                                     const device float* rowDiag,
                                     const device int* rowType,
                                     const device int* rowParent,
                                     threadgroup int2* sUnits,
                                     thread int& unitCount,
                                     thread bool& overflow) {
    uint gi = base + i;
    int t = rowType[gi];
    if (t == ROW_DRIVE && P.velocityPass != 0)
        return i + 1;
#if STEEL_COUPLED_MODE
    if (steel_coupled_point(i, unitEnd, gi, rowType, rowBlockMeta) && rowDiag[gi] > P.cfm * 4) {
        if (unitCount < PROP_TG_UNIT_CAP)
            sUnits[unitCount++] = int2((i << 2) | PROP_UNIT_CONE, 0);
        else
            overflow = true;
        return i + 3;
    }
#endif
    if ((t == ROW_FRICTION || t == ROW_ROLLING) && i + 1 < unitEnd) {
        int parent = rowParent[gi];
        int offset = i - parent;
        uint sibling = gi + 1;
        bool pairStart = t == ROW_FRICTION ? offset == 1 : rowType[gi - 1] != ROW_ROLLING;
        if (pairStart && rowType[sibling] == t && rowParent[sibling] == parent && rowDiag[gi] > 0
            && rowDiag[sibling] > 0 && rowBlockMeta[gi * 8 + 0] == rowBlockMeta[sibling * 8 + 0]
            && rowBlockMeta[gi * 8 + 1] == rowBlockMeta[sibling * 8 + 1]
            && rowBlockMeta[gi * 8 + 2] == rowBlockMeta[sibling * 8 + 2]
            && rowBlockMeta[gi * 8 + 3] == rowBlockMeta[sibling * 8 + 3]) {
            uint parentGlobal = base + parent;
            if (rowBlockMeta[parentGlobal * 8 + 4] >= 0) {
                if (unitCount < PROP_TG_UNIT_CAP)
                    sUnits[unitCount++] = int2((i << 2) | PROP_UNIT_TANGENTS, parent);
                else
                    overflow = true;
                return i + 2;
            }
        }
    }
    if (rowDiag[gi] > P.cfm * 4) {
        if (unitCount < PROP_TG_UNIT_CAP)
            sUnits[unitCount++] = int2((i << 2) | PROP_UNIT_SCALAR, t);
        else
            overflow = true;
    }
    return i + 1;
}

// Execute pre-planned unshared units in threadgroup memory (zero steel_unit_end / slotBody /
// rowType / rowParent re-checks across PGS iterations).
template <int Lanes, typename Velocity, typename Lambdas>
inline void steel_prop_run_planned_units(int unitCount,
                                         const threadgroup int2* sUnits,
                                         int m,
                                         uint w,
                                         int dofBase,
                                         uint lane,
                                         constant Params& P,
                                         const device int* rowBlockMeta,
                                         SteelPropRowMajor solveJ,
                                         SteelPropRowMajor solveY,
                                         const device float* rowDiag,
                                         const device float* rowRhs,
                                         const device float* rowContactFlags,
                                         const device int* rowType,
                                         const device int* rowParent,
                                         const device float* rowMu,
                                         Lambdas lambdas,
                                         const device float* rowStaticMu,
                                         Velocity v,
                                         uint hasDrive,
                                         thread float& sweepMaxDv) {
    for (int u = 0; u < unitCount; u++) {
        int2 unit = sUnits[u];
        int kind = unit.x & 3;
        int i = unit.x >> 2;
        if (kind == PROP_UNIT_TANGENTS) {
            steel_solve_tangents<Lanes>(i, unit.y, w, dofBase, lane, P, rowBlockMeta, solveJ, solveY, rowDiag, rowRhs,
                                        rowMu, rowStaticMu, rowContactFlags, lambdas, v, sweepMaxDv);
        } else if (kind == PROP_UNIT_SCALAR) {
            steel_solve_scalar_row<Lanes>(i, w, dofBase, lane, P, rowBlockMeta, solveJ, solveY, rowDiag, rowRhs,
                                          rowContactFlags, rowType, rowParent, rowMu, lambdas, rowStaticMu, v,
                                          sweepMaxDv, unit.y);
#if STEEL_COUPLED_MODE
        } else {
            steel_solve_contact_cone<Lanes>(i, w, dofBase, lane, P, rowBlockMeta, solveJ, solveY, rowDiag, rowRhs,
                                            rowContactFlags, rowMu, lambdas, v, sweepMaxDv);
#endif
        }
    }
#if STEEL_DRIVE_VELOCITY_LIMITS
    if (hasDrive != 0u) {
        steel_clamp_driven_speeds<Lanes>(m, w, dofBase, lane, P, rowBlockMeta, solveJ, solveY, rowType, v, sweepMaxDv);
    }
#endif
}

// Fallback unshared pass when rows or DOFs exceed threadgroup cache limits.
template <int Lanes, typename Velocity, typename Lambdas>
inline void steel_prop_solve_unshared_iter(int m,
                                           uint w,
                                           int dofBase,
                                           uint lane,
                                           constant Params& P,
                                           const device int* rowBlockMeta,
                                           SteelPropRowMajor solveJ,
                                           SteelPropRowMajor solveY,
                                           const device float* rowDiag,
                                           const device float* rowRhs,
                                           const device float* rowContactFlags,
                                           const device int* rowType,
                                           const device int* rowParent,
                                           const device float* rowMu,
                                           Lambdas lambdas,
                                           const device float* rowStaticMu,
                                           const device int2* slotBody,
                                           Velocity v,
                                           int denseStart,
                                           int denseEnd,
                                           int propStart,
                                           int propEnd,
                                           int velLimitStart,
                                           int velLimitEnd,
                                           uint hasDrive,
                                           thread float& sweepMaxDv,
                                           bool record) {
    const uint base = w * MAX_ROWS;
    if (denseStart < denseEnd) {
        for (int i = denseStart; i < denseEnd;) {
            uint gi = base + i;
            if (slotBody[gi].x != PROP_DENSE || rowType[gi] == ROW_VELOCITY_LIMIT) {
                i++;
                continue;
            }
            i = steel_solve_row<Lanes>(i, m, w, dofBase, lane, P, rowBlockMeta, solveJ, solveY, rowDiag, rowRhs,
                                       rowContactFlags, rowType, rowParent, rowMu, lambdas, rowStaticMu, v,
                                       sweepMaxDv, record);
        }
    }
    if (propStart < propEnd) {
        for (int i = propStart; i < propEnd;) {
            uint gi = base + i;
            if (slotBody[gi].x == PROP_DENSE) {
                i++;
                continue;
            }
            int end = steel_unit_end(i, m, w, rowType, rowParent);
            while (i < end) {
                i = steel_solve_row<Lanes>(i, end, w, dofBase, lane, P, rowBlockMeta, solveJ, solveY, rowDiag,
                                           rowRhs, rowContactFlags, rowType, rowParent, rowMu, lambdas,
                                           rowStaticMu, v, sweepMaxDv, record);
            }
        }
    }
    if (velLimitStart < velLimitEnd) {
        for (int i = velLimitStart; i < velLimitEnd; i++) {
            if (rowType[base + i] != ROW_VELOCITY_LIMIT)
                continue;
            steel_solve_row<Lanes>(i, m, w, dofBase, lane, P, rowBlockMeta, solveJ, solveY, rowDiag, rowRhs,
                                   rowContactFlags, rowType, rowParent, rowMu, lambdas, rowStaticMu, v,
                                   sweepMaxDv, record);
        }
    }
#if STEEL_DRIVE_VELOCITY_LIMITS
    if (hasDrive != 0u) {
        steel_clamp_driven_speeds<Lanes>(m, w, dofBase, lane, P, rowBlockMeta, solveJ, solveY, rowType, v,
                                         sweepMaxDv);
    }
#endif
}

// One threadgroup (up to 4 SIMD groups) per world: all threads cooperate on
// flagsSplit, velocity/lambda caching, impulse deltas, and tree propagation, while
// SIMD group 0 (or lane 0 for compact BLOCK_DOFS <= 16) executes steel_solve_row
// in exact row order.
kernel void steel_prop_solve(constant Params& P [[buffer(0)]],
                             const device int* rowBlockMeta [[buffer(1)]],
                             const device int* rowCount [[buffer(2)]],
                             const device float* rowJ [[buffer(3)]],
                             const device float* rowY [[buffer(4)]],
                             const device float* rowDiag [[buffer(5)]],
                             const device float* rowRhs [[buffer(6)]],
                             const device int* rowType [[buffer(7)]],
                             const device int* rowParent [[buffer(8)]],
                             const device float* rowMu [[buffer(9)]],
                             device float* rowLambda [[buffer(10)]],
                             device float* vOut [[buffer(11)]],
                             const device float* rowContactFlags [[buffer(12)]],
                             const device float* rowStaticMu [[buffer(13)]],
                             const device int2* slotBody [[buffer(14)]],
                             const device float* rowYSplit [[buffer(15)]],
                             const device float* rowDiagSplit [[buffer(16)]],
                             device float* flagsSplit [[buffer(17)]],
                             const device float* rowK01Split [[buffer(18)]],
                             device float* lambdaStart [[buffer(19)]],
                             device float* bodyVelocity [[buffer(20)]],
                             const device int4* bodyList [[buffer(21)]],
                             const device int* worldBodyCount [[buffer(22)]],
                             const device int* rowsByArticulation [[buffer(23)]],
                             const device int* dofArticulation [[buffer(24)]],
                             const device int* artDofStart [[buffer(25)]],
#if STEEL_HETEROGENEOUS_WORLDS
                             const device int* worldDofStart [[buffer(26)]],
                             const device int* worldArtStart [[buffer(27)]],
#endif
                             uint w [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint threads [[threads_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simdInTg [[simdgroup_index_in_threadgroup]],
                             uint simdCount [[simdgroups_per_threadgroup]]) {
    if (w >= P.worldCount || steel_sparse_aborted(P))
        return;
    if (P.velocityPass == 2 && rowCount[2 * P.worldCount + w] == 0)
        return;
    if (P.positionPhase == 2 && rowCount[3 * P.worldCount + w] == 0)
        return;
    const int m = min(rowCount[w], int(P.mappedMaxRows));
    if (m == 0)
        return;
#if STEEL_HETEROGENEOUS_WORLDS
    const int dofBase = worldDofStart[w];
    const int nD = worldDofStart[w + 1] - dofBase;
    const int firstArt = worldArtStart[w];
    const int artStride = STEEL_MAX_WORLD_ARTS;
#else
    const int nD = int(P.dofCount / P.worldCount);
    const int dofBase = int(w) * nD;
    const int artStride = int(P.articulationCount / P.worldCount);
    const int firstArt = int(w) * artStride;
#endif
    device float* vDev = vOut + dofBase;
    const uint base = w * MAX_ROWS;
    const uint plane = P.worldCount * MAX_ROWS;

    threadgroup float sV[PROP_TG_V_FLOATS];
    threadgroup float sBodyVel[PROP_TG_BODY_FLOATS];
    threadgroup float sLambda[PROP_TG_LAMBDA_FLOATS];
    threadgroup int tgDenseStart[PROP_SOLVE_MAX_SIMDS], tgDenseEnd[PROP_SOLVE_MAX_SIMDS];
    threadgroup int tgPropStart[PROP_SOLVE_MAX_SIMDS], tgPropEnd[PROP_SOLVE_MAX_SIMDS];
    threadgroup int tgVelStart[PROP_SOLVE_MAX_SIMDS], tgVelEnd[PROP_SOLVE_MAX_SIMDS];
    threadgroup int tgMinBody[PROP_SOLVE_MAX_SIMDS], tgMaxBody[PROP_SOLVE_MAX_SIMDS];
    threadgroup uint tgHasDrive[PROP_SOLVE_MAX_SIMDS];
    threadgroup uint tgAnyDelta[PROP_SOLVE_MAX_SIMDS];
    threadgroup float tgSweepMaxDv;

    const int bodyCount = worldBodyCount[w];
    const device int4* bodies = bodyList + w * 2 * MAX_ROWS;
    // Free-rigid-only models (1 body per articulation) or single-body worlds have jointShare <= 1
    // everywhere: Ysplit == Y, diagSplit == diag, and direct solve on v is mathematically identical
    // to private-copy + tree propagation. (propagation_interval only defers RodTree propagation,
    // matching Newton.)
    const bool unshared = (P.bodyCount == P.articulationCount) || (bodyCount <= 1);
    const bool useTGV = (nD <= PROP_TG_V_FLOATS);
    const bool useTGLambda = (m <= PROP_TG_LAMBDA_FLOATS);

    // Load v and rowLambda into threadgroup caches when they fit.
    if (useTGV) {
        for (int d = int(tid); d < nD; d += int(threads))
            sV[d] = vDev[d];
    }
    if (useTGLambda) {
        for (int i = int(tid); i < m; i += int(threads))
            sLambda[i] = rowLambda[base + i];
    }

    // Compute active row ranges per class, body span for sBodyVel, and (for shared trees)
    // refresh flagsSplit and zero dense lambdaStart slots.
    int localDenseStart = m, localDenseEnd = 0;
    int localPropStart = m, localPropEnd = 0;
    int localVelStart = m, localVelEnd = 0;
    bool localHasDrive = false;
    for (int i = int(tid); i < m; i += int(threads)) {
        uint gi = base + i;
        int sb = slotBody[gi].x;
        int rt = rowType[gi];
        bool isProp = sb != PROP_DENSE;
        if (isProp) {
            localPropStart = min(localPropStart, i);
            localPropEnd = max(localPropEnd, i + 1);
        } else {
            if (!unshared)
                lambdaStart[gi] = 0.0f;
            if (rt == ROW_VELOCITY_LIMIT) {
                localVelStart = min(localVelStart, i);
                localVelEnd = max(localVelEnd, i + 1);
            } else {
                localDenseStart = min(localDenseStart, i);
                localDenseEnd = max(localDenseEnd, i + 1);
                if (rt == ROW_DRIVE)
                    localHasDrive = true;
            }
        }
        if (!unshared) {
            bool split = isProp && steel_prop_first_tangent(i, m, w, rowType, rowParent);
            flagsSplit[gi] = split ? rowK01Split[gi] : rowContactFlags[gi];
            flagsSplit[plane + gi] = rowContactFlags[plane + gi];
        }
    }
    int localMinBody = int(P.bodyCount), localMaxBody = -1;
    if (!unshared) {
        for (int b = int(tid); b < bodyCount; b += int(threads)) {
            int bi = bodies[b].x;
            localMinBody = min(localMinBody, bi);
            localMaxBody = max(localMaxBody, bi);
        }
    }
    int simdDenseStart = simd_min(localDenseStart), simdDenseEnd = simd_max(localDenseEnd);
    int simdPropStart = simd_min(localPropStart), simdPropEnd = simd_max(localPropEnd);
    int simdVelStart = simd_min(localVelStart), simdVelEnd = simd_max(localVelEnd);
    int simdMinBody = simd_min(localMinBody), simdMaxBody = simd_max(localMaxBody);
    uint simdHasDrive = uint(simd_any(localHasDrive));
    if (lane == 0) {
        tgDenseStart[simdInTg] = simdDenseStart;
        tgDenseEnd[simdInTg] = simdDenseEnd;
        tgPropStart[simdInTg] = simdPropStart;
        tgPropEnd[simdInTg] = simdPropEnd;
        tgVelStart[simdInTg] = simdVelStart;
        tgVelEnd[simdInTg] = simdVelEnd;
        tgMinBody[simdInTg] = simdMinBody;
        tgMaxBody[simdInTg] = simdMaxBody;
        tgHasDrive[simdInTg] = simdHasDrive;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (P.velocityPass == 0 && P.positionPhase == 0) {
        // Realize seeded impulses with the exact response.
        if (useTGV) {
            if (useTGLambda) {
                SteelPropLambdasTG lamTG = {sLambda, base};
                steel_prop_apply_rows(w, P.worldCount, dofBase, nD, firstArt, artStride, tid, threads, rowY, sV,
                                      rowsByArticulation, dofArticulation, artDofStart, lamTG);
            } else {
                steel_prop_apply_rows(w, P.worldCount, dofBase, nD, firstArt, artStride, tid, threads, rowY, sV,
                                      rowsByArticulation, dofArticulation, artDofStart, rowLambda);
            }
        } else {
            steel_prop_apply_rows(w, P.worldCount, dofBase, nD, firstArt, artStride, tid, threads, rowY, vDev,
                                  rowsByArticulation, dofArticulation, artDofStart, rowLambda);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    int denseStart = m, denseEnd = 0;
    int propStart = m, propEnd = 0;
    int velLimitStart = m, velLimitEnd = 0;
    int minBody = int(P.bodyCount), maxBody = -1;
    uint hasDrive = 0u;
    for (uint s = 0; s < simdCount; s++) {
        denseStart = min(denseStart, tgDenseStart[s]);
        denseEnd = max(denseEnd, tgDenseEnd[s]);
        propStart = min(propStart, tgPropStart[s]);
        propEnd = max(propEnd, tgPropEnd[s]);
        velLimitStart = min(velLimitStart, tgVelStart[s]);
        velLimitEnd = max(velLimitEnd, tgVelEnd[s]);
        minBody = min(minBody, tgMinBody[s]);
        maxBody = max(maxBody, tgMaxBody[s]);
        hasDrive |= tgHasDrive[s];
    }

    const SteelPropRowMajor solveJ = {rowJ, P.worldCount, w, base};
    const SteelPropRowMajor solveY = {rowY, P.worldCount, w, base};
    const SteelPropRowMajor solveYSplit = {rowYSplit, P.worldCount, w, base};
    const SteelPropLambdasTG lamTG = {sLambda, base};

    const uint iterations = P.velocityPass
                                ? max(P.velocityIterations, rowCount[2 * P.worldCount + w] != 0 ? P.iterations : 0u)
                                : P.iterations;

#if STEEL_BLOCK_DOFS <= 16
    constexpr int propSolveLanes = 1;
#else
    constexpr int propSolveLanes = 32;
#endif

    if (unshared) {
        // Unshared fast path (e.g. free-rigid-only worlds like nut_bolt_sdf):
        // Reuse sBodyVel (8 KB, unused when unshared) as a pre-planned unit table sUnits[1024]
        // so PGS iterations avoid repeated steel_unit_end / slotBody / rowType / rowParent /
        // metadata checks, and keep compact <= 8-DOF velocities in private registers.
        const bool activeWorker = (propSolveLanes == 1) ? (tid == 0u) : (simdInTg == 0u);
        const uint workerLane = (propSolveLanes == 1) ? 0u : lane;
        threadgroup int2* sUnits = (threadgroup int2*)sBodyVel;
        threadgroup int tgUnitCount;
        if (tid == 0u) {
            int count = 0;
            bool overflow = false;
            if (useTGV && useTGLambda) {
                if (denseStart < denseEnd) {
                    for (int i = denseStart; i < denseEnd && !overflow;) {
                        uint gi = base + i;
                        if (slotBody[gi].x != PROP_DENSE || rowType[gi] == ROW_VELOCITY_LIMIT) {
                            i++;
                            continue;
                        }
                        i = steel_prop_plan_unit_span(i, m, base, P, rowBlockMeta, rowDiag, rowType, rowParent,
                                                      sUnits, count, overflow);
                    }
                }
                if (propStart < propEnd) {
                    for (int i = propStart; i < propEnd && !overflow;) {
                        uint gi = base + i;
                        if (slotBody[gi].x == PROP_DENSE) {
                            i++;
                            continue;
                        }
                        int end = steel_unit_end(i, m, w, rowType, rowParent);
                        while (i < end && !overflow) {
                            i = steel_prop_plan_unit_span(i, end, base, P, rowBlockMeta, rowDiag, rowType, rowParent,
                                                          sUnits, count, overflow);
                        }
                    }
                }
                if (velLimitStart < velLimitEnd) {
                    for (int i = velLimitStart; i < velLimitEnd && !overflow; i++) {
                        if (rowType[base + i] != ROW_VELOCITY_LIMIT)
                            continue;
                        if (rowDiag[base + i] > P.cfm * 4) {
                            if (count < PROP_TG_UNIT_CAP)
                                sUnits[count++] = int2((i << 2) | PROP_UNIT_SCALAR, ROW_VELOCITY_LIMIT);
                            else
                                overflow = true;
                        }
                    }
                }
            } else {
                overflow = true;
            }
            tgUnitCount = overflow ? -1 : count;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int unitCount = tgUnitCount;
        if (activeWorker) {
            if (unitCount >= 0) {
                if (propSolveLanes == 1 && nD <= 8) {
                    float vReg[8];
                    for (int d = 0; d < nD; d++)
                        vReg[d] = sV[d];
                    for (uint iter = 0; iter < iterations; iter++) {
                        float sweepMaxDv = 0.0f;
                        steel_prop_run_planned_units<1>(unitCount, sUnits, m, w, dofBase, 0u, P, rowBlockMeta,
                                                        solveJ, solveY, rowDiag, rowRhs, rowContactFlags, rowType,
                                                        rowParent, rowMu, lamTG, rowStaticMu, vReg, hasDrive,
                                                        sweepMaxDv);
                        if (P.convergenceEpsilon > 0.0f && sweepMaxDv <= P.convergenceEpsilon)
                            break;
                    }
                    for (int d = 0; d < nD; d++)
                        sV[d] = vReg[d];
                } else {
                    for (uint iter = 0; iter < iterations; iter++) {
                        float sweepMaxDv = 0.0f;
                        steel_prop_run_planned_units<propSolveLanes>(
                            unitCount, sUnits, m, w, dofBase, workerLane, P, rowBlockMeta, solveJ, solveY, rowDiag,
                            rowRhs, rowContactFlags, rowType, rowParent, rowMu, lamTG, rowStaticMu, sV, hasDrive,
                            sweepMaxDv);
                        if (P.convergenceEpsilon > 0.0f) {
                            float maxDv = (propSolveLanes == 1) ? sweepMaxDv : simd_max(sweepMaxDv);
                            if (maxDv <= P.convergenceEpsilon)
                                break;
                        }
                    }
                }
            } else {
                // Overflow fallback (very large unshared worlds): flush TG caches to device if needed.
                if (useTGV) {
                    for (int d = int(workerLane); d < nD; d += propSolveLanes)
                        vDev[d] = sV[d];
                }
                if (useTGLambda) {
                    for (int i = int(workerLane); i < m; i += propSolveLanes)
                        rowLambda[base + i] = sLambda[i];
                }
                if (propSolveLanes > 1)
                    simdgroup_barrier(mem_flags::mem_device);
                for (uint iter = 0; iter < iterations; iter++) {
                    float sweepMaxDv = 0.0f;
                    const bool record = iter + 1 == iterations || P.convergenceEpsilon > 0.0f;
                    steel_prop_solve_unshared_iter<propSolveLanes>(
                        m, w, dofBase, workerLane, P, rowBlockMeta, solveJ, solveY, rowDiag, rowRhs,
                        rowContactFlags, rowType, rowParent, rowMu, rowLambda, rowStaticMu, slotBody, vDev,
                        denseStart, denseEnd, propStart, propEnd, velLimitStart, velLimitEnd, hasDrive,
                        sweepMaxDv, record);
                    if (P.convergenceEpsilon > 0.0f) {
                        float maxDv = (propSolveLanes == 1) ? sweepMaxDv : simd_max(sweepMaxDv);
                        if (maxDv <= P.convergenceEpsilon)
                            break;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (unitCount >= 0) {
            if (useTGV) {
                for (int d = int(tid); d < nD; d += int(threads))
                    vDev[d] = sV[d];
            }
            if (useTGLambda) {
                for (int i = int(tid); i < m; i += int(threads))
                    rowLambda[base + i] = sLambda[i];
            }
        }
        return;
    }

    // Articulated propagation path: use threadgroup caches (sV, sBodyVel, sLambda) when everything
    // fits, otherwise fall back cleanly to device memory (keeping template instantiations minimal).
    const int bodyBase = max(minBody, 0);
    const int bodySpan = (maxBody >= minBody) ? (maxBody - minBody + 1) : 0;
    const bool useTGBodyVel = (bodySpan > 0) && (bodySpan * BLOCK_DOFS <= PROP_TG_BODY_FLOATS);
    const bool useTGAll = useTGV && useTGLambda;
    if (!useTGAll) {
        // Ensure warm-applied sV is visible in vDev if useTGV was true while useTGLambda was false.
        if (useTGV) {
            for (int d = int(tid); d < nD; d += int(threads))
                vDev[d] = sV[d];
            threadgroup_barrier(mem_flags::mem_device);
        }
    }
    const bool activeWorker = (propSolveLanes == 1) ? (tid == 0u) : (simdInTg == 0u);
    const uint workerLane = (propSolveLanes == 1) ? 0u : lane;

    for (uint iter = 0; iter < iterations; iter++) {
        float sweepMaxDv = 0.0f;
        const bool record = iter + 1 == iterations || P.convergenceEpsilon > 0.0f;

        // Dense rows: limits, drives and same-articulation contacts.
        if (denseStart < denseEnd) {
            if (activeWorker) {
                for (int i = denseStart; i < denseEnd;) {
                    uint gi = base + i;
                    if (slotBody[gi].x != PROP_DENSE || rowType[gi] == ROW_VELOCITY_LIMIT) {
                        i++;
                        continue;
                    }
                    if (useTGAll) {
                        i = steel_solve_row<propSolveLanes>(i, m, w, dofBase, workerLane, P, rowBlockMeta, solveJ, solveY,
                                                            rowDiag, rowRhs, (const device float*)flagsSplit, rowType,
                                                            rowParent, rowMu, lamTG, rowStaticMu, sV, sweepMaxDv, record);
                    } else {
                        i = steel_solve_row<propSolveLanes>(i, m, w, dofBase, workerLane, P, rowBlockMeta, solveJ, solveY,
                                                            rowDiag, rowRhs, (const device float*)flagsSplit, rowType,
                                                            rowParent, rowMu, rowLambda, rowStaticMu, vDev, sweepMaxDv, record);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }

        // Propagation rows: private body copies, split-response solve, and per-sweep tree propagation.
        if (propStart < propEnd) {
            const bool tgProp = useTGAll && useTGBodyVel;
            if (tgProp) {
                if (bodyCount < int(simdCount)) {
                    for (int b = 0; b < bodyCount; b++) {
                        int4 entry = bodies[b];
                        int srcBase = entry.y - dofBase;
                        int dstBase = (entry.x - bodyBase) * BLOCK_DOFS;
                        int width = entry.z;
                        for (int d = int(tid); d < width; d += int(threads))
                            sBodyVel[dstBase + d] = sV[srcBase + d];
                    }
                } else {
                    for (int b = int(simdInTg); b < bodyCount; b += int(simdCount)) {
                        int4 entry = bodies[b];
                        int srcBase = entry.y - dofBase;
                        int dstBase = (entry.x - bodyBase) * BLOCK_DOFS;
                        int width = entry.z;
                        for (int d = int(lane); d < width; d += 32)
                            sBodyVel[dstBase + d] = sV[srcBase + d];
                    }
                }
            } else {
                if (bodyCount < int(simdCount)) {
                    for (int b = 0; b < bodyCount; b++) {
                        int4 entry = bodies[b];
                        int srcBase = entry.y - dofBase;
                        int dstBase = entry.x * BLOCK_DOFS;
                        int width = entry.z;
                        for (int d = int(tid); d < width; d += int(threads))
                            bodyVelocity[dstBase + d] = useTGAll ? sV[srcBase + d] : vDev[srcBase + d];
                    }
                } else {
                    for (int b = int(simdInTg); b < bodyCount; b += int(simdCount)) {
                        int4 entry = bodies[b];
                        int srcBase = entry.y - dofBase;
                        int dstBase = entry.x * BLOCK_DOFS;
                        int width = entry.z;
                        for (int d = int(lane); d < width; d += 32)
                            bodyVelocity[dstBase + d] = useTGAll ? sV[srcBase + d] : vDev[srcBase + d];
                    }
                }
            }
            for (int i = propStart + int(tid); i < propEnd; i += int(threads)) {
                uint gi = base + i;
                if (slotBody[gi].x != PROP_DENSE)
                    lambdaStart[gi] = useTGAll ? sLambda[i] : rowLambda[gi];
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            if (activeWorker) {
                for (int i = propStart; i < propEnd;) {
                    uint gi = base + i;
                    if (slotBody[gi].x == PROP_DENSE) {
                        i++;
                        continue;
                    }
                    int end = steel_unit_end(i, m, w, rowType, rowParent);
                    if (tgProp) {
                        SteelPropVelocityTG view = steel_prop_view_tg(gi, dofBase, bodyBase, rowBlockMeta, slotBody, sBodyVel);
                        while (i < end) {
                            i = steel_solve_row<propSolveLanes>(i, end, w, dofBase, workerLane, P, rowBlockMeta, solveJ,
                                                                solveYSplit, rowDiagSplit, rowRhs,
                                                                (const device float*)flagsSplit, rowType, rowParent,
                                                                rowMu, lamTG, rowStaticMu, view, sweepMaxDv, record);
                        }
                    } else if (useTGAll) {
                        SteelPropVelocity view = steel_prop_view(gi, dofBase, rowBlockMeta, slotBody, bodyVelocity);
                        while (i < end) {
                            i = steel_solve_row<propSolveLanes>(i, end, w, dofBase, workerLane, P, rowBlockMeta, solveJ,
                                                                solveYSplit, rowDiagSplit, rowRhs,
                                                                (const device float*)flagsSplit, rowType, rowParent,
                                                                rowMu, lamTG, rowStaticMu, view, sweepMaxDv, record);
                        }
                    } else {
                        SteelPropVelocity view = steel_prop_view(gi, dofBase, rowBlockMeta, slotBody, bodyVelocity);
                        while (i < end) {
                            i = steel_solve_row<propSolveLanes>(i, end, w, dofBase, workerLane, P, rowBlockMeta, solveJ,
                                                                solveYSplit, rowDiagSplit, rowRhs,
                                                                (const device float*)flagsSplit, rowType, rowParent,
                                                                rowMu, rowLambda, rowStaticMu, view, sweepMaxDv, record);
                        }
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            // Precompute impulse deltas into lambdaStart (dense slots stay 0.0f).
            bool localAnyDelta = false;
            for (int i = propStart + int(tid); i < propEnd; i += int(threads)) {
                uint gi = base + i;
                if (slotBody[gi].x != PROP_DENSE) {
                    float cur = useTGAll ? sLambda[i] : rowLambda[gi];
                    float dl = cur - lambdaStart[gi];
                    lambdaStart[gi] = dl;
                    if (dl != 0.0f)
                        localAnyDelta = true;
                }
            }
            uint simdAny = uint(simd_any(localAnyDelta));
            if (lane == 0)
                tgAnyDelta[simdInTg] = simdAny;
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            uint anyDelta = 0u;
            for (uint s = 0; s < simdCount; s++)
                anyDelta |= tgAnyDelta[s];
            if (anyDelta != 0u) {
                // Tree propagation: this sweep's impulse change with the exact response.
                if (useTGAll) {
                    steel_prop_apply_rows(w, P.worldCount, dofBase, nD, firstArt, artStride, tid, threads, rowY, sV,
                                          rowsByArticulation, dofArticulation, artDofStart, lambdaStart);
                } else {
                    steel_prop_apply_rows(w, P.worldCount, dofBase, nD, firstArt, artStride, tid, threads, rowY, vDev,
                                          rowsByArticulation, dofArticulation, artDofStart, lambdaStart);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
        }

        // Velocity limits and driven speed clamping.
        if (activeWorker) {
            if (velLimitStart < velLimitEnd) {
                for (int i = velLimitStart; i < velLimitEnd; i++) {
                    if (rowType[base + i] != ROW_VELOCITY_LIMIT)
                        continue;
                    if (useTGAll) {
                        steel_solve_row<propSolveLanes>(i, m, w, dofBase, workerLane, P, rowBlockMeta, solveJ, solveY,
                                                        rowDiag, rowRhs, (const device float*)flagsSplit, rowType,
                                                        rowParent, rowMu, lamTG, rowStaticMu, sV, sweepMaxDv, record);
                    } else {
                        steel_solve_row<propSolveLanes>(i, m, w, dofBase, workerLane, P, rowBlockMeta, solveJ, solveY,
                                                        rowDiag, rowRhs, (const device float*)flagsSplit, rowType,
                                                        rowParent, rowMu, rowLambda, rowStaticMu, vDev, sweepMaxDv, record);
                    }
                }
            }
#if STEEL_DRIVE_VELOCITY_LIMITS
            if (hasDrive != 0u) {
                if (useTGAll) {
                    steel_clamp_driven_speeds<propSolveLanes>(m, w, dofBase, workerLane, P, rowBlockMeta, solveJ, solveY,
                                                              rowType, sV, sweepMaxDv);
                } else {
                    steel_clamp_driven_speeds<propSolveLanes>(m, w, dofBase, workerLane, P, rowBlockMeta, solveJ, solveY,
                                                              rowType, vDev, sweepMaxDv);
                }
            }
#endif
            if (P.convergenceEpsilon > 0.0f) {
                float maxDv = (propSolveLanes == 1) ? sweepMaxDv : simd_max(sweepMaxDv);
                if (workerLane == 0u)
                    tgSweepMaxDv = maxDv;
            }
        }
        if (P.convergenceEpsilon > 0.0f || iter + 1 < iterations)
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (P.convergenceEpsilon > 0.0f && tgSweepMaxDv <= P.convergenceEpsilon)
            break;
    }

    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (useTGAll) {
        for (int d = int(tid); d < nD; d += int(threads))
            vDev[d] = sV[d];
        for (int i = int(tid); i < m; i += int(threads))
            rowLambda[base + i] = sLambda[i];
    }
}

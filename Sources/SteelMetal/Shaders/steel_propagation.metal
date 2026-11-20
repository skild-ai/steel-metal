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
// One SIMD group per world walks the propagation units in row order.

constant constexpr int PROP_DENSE = -2;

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

inline SteelPropVelocity steel_prop_view(
    uint gi, int dofBase, int width, const device int* rowBlockMeta, const device int2* slotBody, device float* bodyVelocity) {
    int2 bodies = slotBody[gi];
    SteelPropVelocity view;
    view.startA = rowBlockMeta[gi * 8 + 0] - dofBase;
    view.endA = view.startA + rowBlockMeta[gi * 8 + 1];
    view.a = bodyVelocity + max(bodies.x, 0) * BLOCK_DOFS;
    view.startB = rowBlockMeta[gi * 8 + 2] - dofBase + width;
    view.b = bodyVelocity + max(bodies.y, 0) * BLOCK_DOFS;
    return view;
}

// Within a private row view, reserve a separate index range for the second
// endpoint. This distinguishes the two copies even if they share an articulation.
struct SteelPropMeta {
    const device int* data;
    int normalLink(uint i) const { return data[i]; }
    int width;
    int operator[](uint i) const { return data[i] + ((i & 7u) == 2u ? width : 0); }
};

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

// One thread per world: classify rows, count the contact-bearing bodies that
// share each joint, factor the touched trees and form the split responses.
kernel void steel_prop_prepare(constant Params& P [[buffer(0)]],
                               const device int* rowCount [[buffer(1)]],
                               const device int* rowType [[buffer(2)]],
                               const device int* rowParent [[buffer(3)]],
                               const device int* rowBlockMeta [[buffer(4)]],
                               const device int2* rowBodies [[buffer(5)]],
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
                               device int2* slotBody [[buffer(16)]],
                               device float* rowYSplit [[buffer(17)]],
                               device float* rowDiagSplit [[buffer(18)]],
                               device float* rowK01Split [[buffer(19)]],
                               device int4* bodyList [[buffer(20)]],
                               device int* worldBodyCount [[buffer(21)]],
                               device int* jointShare [[buffer(22)]],
                               device int* bodyMark [[buffer(23)]],
                               device int* artMark [[buffer(24)]],
                               device float* tree [[buffer(25)]],
                               const device int* artDofStart [[buffer(26)]],
                               const device int* artDofCount [[buffer(27)]],
                               device int* rowsByArticulation [[buffer(28)]],
#if STEEL_DEVICE_DYNAMICS_SCRATCH
                               device float* responseScratch [[buffer(29)]],
#endif
                               uint w [[thread_position_in_grid]]) {
    if (w >= P.worldCount)
        return;
    const int m = rowCount[w];
    int bodies = 0;
    device int4* list = bodyList + w * 2 * MAX_ROWS;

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
        if (a0 >= 0 && a0 == a1 && P.propagationSameArticulationRows == 0)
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

    // Split responses of the propagation rows.
    for (int i = 0; i < m; i++) {
        uint gi = w * MAX_ROWS + i;
        int2 s = slotBody[gi];
        if (s.x == PROP_DENSE)
            continue;
        if (s.x >= 0 && s.y >= 0 && rowBlockMeta[gi * 8] == rowBlockMeta[gi * 8 + 2]) {
            const device float* y = rowY + gi * ROW_STRIDE;
            device float* split = rowYSplit + gi * ROW_STRIDE;
            int width = rowBlockMeta[gi * 8 + 1];
            for (int k = 0; k < width; k++) {
                float response = y[k] + y[BLOCK_DOFS + k];
                split[k] = response;
                split[BLOCK_DOFS + k] = response;
            }
            rowDiagSplit[gi] = rowDiag[gi];
            continue;
        }
        float diag = rowDiag[gi];
        for (int slot = 0; slot < 2; slot++) {
            int width = rowBlockMeta[gi * 8 + slot * 2 + 1];
            const device float* J = rowJ + gi * ROW_STRIDE + slot * BLOCK_DOFS;
            const device float* Y = rowY + gi * ROW_STRIDE + slot * BLOCK_DOFS;
            device float* Ys = rowYSplit + gi * ROW_STRIDE + slot * BLOCK_DOFS;
            for (int k = 0; k < width; k++)
                Ys[k] = Y[k];
            int body = slot == 0 ? s.x : s.y;
            if (width <= 0 || body < 0)
                continue;
            bool shared = false;
            for (int joint = bodyJoint[body]; joint >= 0; joint = jointAncestor[joint])
                shared = shared || jointShare[joint] > 1;
            if (!shared)
                continue;
            int base = rowBlockMeta[gi * 8 + slot * 2];
            int art = jointArticulation[bodyJoint[body]];
            device float* F = tree + artLStart[art];
            int n = width;
            if (artMark[art] == 0) {
                // H = L^T L (steel_dynamics), then H = L^T D L, unit L.
                artMark[art] = 1;
                const device float* Lc = Lbuf + artLStart[art];
                for (int r = 0; r < n; r++) {
                    for (int c = 0; c <= r; c++) {
                        float sum = 0;
                        for (int k = r; k < n; k++)
                            sum += Lc[k * n + r] * Lc[k * n + c];
                        F[r * n + c] = sum;
                        F[c * n + r] = sum;
                    }
                }
                for (int k = n - 1; k >= 0; k--) {
                    for (int a = dofParent[base + k]; a >= 0; a = dofParent[base + a]) {
                        float scale = F[k * n + a] / F[k * n + k];
                        for (int j = a; j >= 0; j = dofParent[base + j])
                            F[a * n + j] -= scale * F[k * n + j];
                        F[k * n + a] = scale;
                    }
                }
            }
#if STEEL_DEVICE_DYNAMICS_SCRATCH
            device float* y = responseScratch + gi * BLOCK_DOFS;
#else
            float y[BLOCK_DOFS];
#endif
            for (int k = 0; k < n; k++)
                y[k] = J[k];
            for (int k = n - 1; k >= 0; k--)
                for (int a = dofParent[base + k]; a >= 0; a = dofParent[base + a])
                    y[a] -= F[k * n + a] * y[k];
            for (int k = 0; k < n; k++) {
                float extra = float(jointShare[dofJoint[base + k]] - 1);
                y[k] = extra > 0 ? extra * y[k] / F[k * n + k] : 0.0f;
            }
            for (int k = 0; k < n; k++)
                for (int a = dofParent[base + k]; a >= 0; a = dofParent[base + a])
                    y[k] -= F[k * n + a] * y[a];
            for (int k = 0; k < n; k++) {
                Ys[k] += y[k];
                diag += J[k] * y[k];
            }
        }
        rowDiagSplit[gi] = diag;
    }

    // Tangent-pair coupling through the split response.
    for (int i = 0; i < m; i++) {
        uint gi = w * MAX_ROWS + i;
        if (slotBody[gi].x == PROP_DENSE || !steel_prop_first_tangent(i, m, w, rowType, rowParent))
            continue;
        float k01 = 0;
        for (int slot = 0; slot < 2; slot++) {
            int width = rowBlockMeta[gi * 8 + slot * 2 + 1];
            for (int k = 0; k < width; k++)
                k01 += rowJ[(gi + 1) * ROW_STRIDE + slot * BLOCK_DOFS + k]
                       * rowYSplit[gi * ROW_STRIDE + slot * BLOCK_DOFS + k];
        }
        rowK01Split[gi] = k01;
    }

    worldBodyCount[w] = bodies;

    // The rows touching each articulation's block, in row order (slot 0
    // before slot 1): the ordered applies walk only these instead of every
    // row of the world for every coordinate.
    {
        const int artCount = int(P.articulationCount / P.worldCount);
        device int* starts = rowsByArticulation + w * steel_prop_rows_by_art_stride(artCount);
        device int* entries = starts + artCount + 1;
        const int firstArt = int(w) * artCount;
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

    // Leave the shared scratch clean for the next world/step.
    for (int b = 0; b < bodies; b++) {
        int body = list[b].x;
        bodyMark[body] = 0;
        artMark[list[b].w] = 0;
        for (int joint = bodyJoint[body]; joint >= 0; joint = jointAncestor[joint])
            jointShare[joint] = 0;
    }
}

// Apply `scale(i) * Y_i` of the selected rows to the world velocity, one
// thread per coordinate, rows in order (the CPU oracle's summation order).
// A coordinate visits only the rows touching its articulation
// (rowsByArticulation, built in row order by the prepare kernel), so a world
// of free bodies costs O(rows) instead of O(rows x coordinates).
template <typename Select>
inline void steel_prop_apply_rows(uint w,
                                  int dofBase,
                                  int nD,
                                  int artCount,
                                  uint tid,
                                  uint threads,
                                  const device int* rowBlockMeta,
                                  const device float* rowY,
                                  device float* v,
                                  const device int* rowsByArticulation,
                                  const device int* dofArticulation,
                                  Select select) {
    const device int* starts = rowsByArticulation + w * steel_prop_rows_by_art_stride(artCount);
    const device int* entries = starts + artCount + 1;
    const int firstArt = int(w) * artCount;
    for (int d = int(tid); d < nD; d += int(threads)) {
        const int art = dofArticulation[dofBase + d] - firstArt;
        float value = v[d];
        for (int e = starts[art]; e < starts[art + 1]; e++) {
            const int i = entries[e] >> 1, slot = entries[e] & 1;
            float scale = select(i);
            if (scale == 0)
                continue;
            uint gi = w * MAX_ROWS + i;
            int start = rowBlockMeta[gi * 8 + slot * 2] - dofBase;
            int width = rowBlockMeta[gi * 8 + slot * 2 + 1];
            if (d >= start && d < start + width)
                value += rowY[gi * ROW_STRIDE + slot * BLOCK_DOFS + d - start] * scale;
        }
        v[d] = value;
    }
}

struct SteelPropWarm {
    const device float* lambda;
    uint base;
    float operator()(int i) const { return lambda[base + i]; }
};
struct SteelPropDelta {
    const device float* lambda;
    const device float* start;
    const device int2* slotBody;
    uint base;
    float operator()(int i) const {
        return slotBody[base + i].x == PROP_DENSE ? 0.0f : lambda[base + i] - start[base + i];
    }
};

// One SIMD group per world: dense rows, then the propagation units in row
// order against the private body copies, then the tree propagation and the
// velocity limits.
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
                             const device float2* patchSupport [[buffer(12)]],
                             const device float* rowContactFlags [[buffer(13)]],
                             const device float* rowStaticMu [[buffer(14)]],
                             device PatchFrictionAnchor* patchAnchors [[buffer(15)]],
                             const device int2* slotBody [[buffer(16)]],
                             const device float* rowYSplit [[buffer(17)]],
                             const device float* rowDiagSplit [[buffer(18)]],
                             device float* flagsSplit [[buffer(19)]],
                             const device float* rowK01Split [[buffer(20)]],
                             device float* lambdaStart [[buffer(21)]],
                             device float* bodyVelocity [[buffer(22)]],
                             const device int4* bodyList [[buffer(23)]],
                             const device int* worldBodyCount [[buffer(24)]],
                             const device int* rowsByArticulation [[buffer(25)]],
                             const device int* dofArticulation [[buffer(26)]],
                             uint w [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint threads [[threads_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    if (w >= P.worldCount)
        return;
    if (P.velocityPass == 2 && rowCount[2 * P.worldCount + w] == 0)
        return;
    if (P.positionPhase == 2 && rowCount[3 * P.worldCount + w] == 0)
        return;
    const int m = rowCount[w];
    if (m == 0)
        return;
    const int nD = int(P.dofCount / P.worldCount);
    const int artCount = int(P.articulationCount / P.worldCount);
    const int dofBase = int(w) * nD;
    device float* v = vOut + dofBase;
    const uint base = w * MAX_ROWS;
    const uint plane = P.worldCount * MAX_ROWS;

    // Event flags may change between passes; refresh the split copy, with
    // the split tangent coupling of propagation tangent pairs.
    for (int i = int(tid); i < m; i += int(threads)) {
        uint gi = base + i;
        bool split = slotBody[gi].x != PROP_DENSE && steel_prop_first_tangent(i, m, w, rowType, rowParent);
        flagsSplit[gi] = split ? rowK01Split[gi] : rowContactFlags[gi];
        flagsSplit[plane + gi] = rowContactFlags[plane + gi];
    }
    if (P.velocityPass == 0 && P.positionPhase == 0) {
        // Realize seeded impulses with the exact response.
        SteelPropWarm warm{rowLambda, base};
        steel_prop_apply_rows(w, dofBase, nD, artCount, tid, threads, rowBlockMeta, rowY, v, rowsByArticulation, dofArticulation,
                              warm);
    }
    threadgroup_barrier(mem_flags::mem_device);

    const uint iterations = P.velocityPass
                                ? max(P.velocityIterations, rowCount[2 * P.worldCount + w] != 0 ? P.iterations : 0u)
                                : P.iterations;
    const int bodyCount = worldBodyCount[w];
    const device int4* bodies = bodyList + w * 2 * MAX_ROWS;
#if STEEL_ROW_SCHEDULE
    for (uint sweep = 0; sweep < iterations * 3; ++sweep) {
        uint iter;
        const SteelRowPhase phase = steel_schedule_phase(sweep, iterations, iter);
#else
    for (uint iter = 0; iter < iterations; iter++) {
#endif
        const bool record = iter + 1 == iterations;
#if STEEL_LATE_FRICTION
        const bool delayFriction = !P.velocityPass && iter < P.frictionStart;
#endif
        // Dense rows: limits, drives and same-articulation contacts.
        for (int i = 0; i < m;) {
            uint gi = base + i;
            if (slotBody[gi].x != PROP_DENSE
#if STEEL_ROW_SCHEDULE
                || steel_row_phase(rowType[gi]) != phase
#else
                || rowType[gi] == ROW_VELOCITY_LIMIT
#endif
#if STEEL_LATE_FRICTION
                || (delayFriction && (rowType[gi] == ROW_FRICTION || rowType[gi] == ROW_ROLLING || rowType[gi] == ROW_SPIN))
#endif
            ) {
                i++;
                continue;
            }
            i = steel_solve_row<32>(i, m, w, dofBase, lane, P, rowBlockMeta, rowJ, rowY, rowDiag, rowRhs, (const device float*)flagsSplit,
                                    rowType, rowParent, rowMu, rowLambda, patchSupport, rowStaticMu, patchAnchors, v,
                                    record);
        }
        threadgroup_barrier(mem_flags::mem_device);
#if STEEL_ROW_SCHEDULE
        if (phase != phaseContact) {
#if STEEL_DRIVE_VELOCITY_LIMITS
            if (phase == phaseVelocityLimit)
                steel_clamp_driven_speeds<32>(m, w, dofBase, lane, P, rowBlockMeta, rowJ, rowY, rowType, v);
#endif
            continue;
        }
#endif
        // Private body copies and the sweep's starting impulses.
        for (int k = int(tid); k < bodyCount * BLOCK_DOFS; k += int(threads)) {
            int4 entry = bodies[k / BLOCK_DOFS];
            int d = k % BLOCK_DOFS;
            if (d < entry.z)
                bodyVelocity[entry.x * BLOCK_DOFS + d] = v[entry.y - dofBase + d];
        }
        for (int i = int(tid); i < m; i += int(threads))
            if (slotBody[base + i].x != PROP_DENSE)
                lambdaStart[base + i] = rowLambda[base + i];
        threadgroup_barrier(mem_flags::mem_device);
        for (int i = 0; i < m;) {
            uint gi = base + i;
            if (slotBody[gi].x == PROP_DENSE) {
                i++;
                continue;
            }
            int end = steel_unit_end(i, m, w, rowType, rowParent);
            SteelPropVelocity view = steel_prop_view(gi, dofBase, nD, rowBlockMeta, slotBody, bodyVelocity);
            SteelPropMeta meta{rowBlockMeta, nD};
            while (i < end) {
#if STEEL_LATE_FRICTION
                const int type = rowType[base + i];
                if (delayFriction && (type == ROW_FRICTION || type == ROW_ROLLING || type == ROW_SPIN)) { i++; continue; }
#endif
                i = steel_solve_row<32>(i, end, w, dofBase, lane, P, meta, rowJ, rowYSplit, rowDiagSplit,
                                        rowRhs, (const device float*)flagsSplit, rowType, rowParent, rowMu, rowLambda, patchSupport,
                                        rowStaticMu, patchAnchors, view, record);
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        // Tree propagation: the sweep's impulse change with the exact response.
        SteelPropDelta delta{rowLambda, lambdaStart, slotBody, base};
        steel_prop_apply_rows(w, dofBase, nD, artCount, tid, threads, rowBlockMeta, rowY, v, rowsByArticulation, dofArticulation,
                              delta);
        threadgroup_barrier(mem_flags::mem_device);
#if !STEEL_ROW_SCHEDULE
        for (int i = 0; i < m; i++) {
            if (rowType[base + i] != ROW_VELOCITY_LIMIT)
                continue;
            steel_solve_row<32>(i, m, w, dofBase, lane, P, rowBlockMeta, rowJ, rowY, rowDiag, rowRhs, (const device float*)flagsSplit,
                                rowType, rowParent, rowMu, rowLambda, patchSupport, rowStaticMu, patchAnchors, v,
                                record);
        }
#if STEEL_DRIVE_VELOCITY_LIMITS
        steel_clamp_driven_speeds<32>(m, w, dofBase, lane, P, rowBlockMeta, rowJ, rowY, rowType, v);
#endif
        threadgroup_barrier(mem_flags::mem_device);
#endif
    }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Included only by the recording library, after the ordinary serial solver.
// The sparse row operations and the solve-plan layout are the forward ones.
inline void sweep_factor_covector(bool entering,
                                  int base,
                                  int count,
                                  device float* v,
                                  const device int* articulation,
                                  const device int* width,
                                  const device int* offset,
                                  const device float* factors) {
#if STEEL_FACTOR_ROWS
    for (int first = 0; first < count;) {
        const int art = articulation[base + first], n = width[art];
        const device float* L = factors + offset[art];
        if (entering) { // scatter v = inverse(L) z; its transpose solves L^T.
            for (int j = n - 1; j >= 0; --j) {
                float sum = v[first + j];
                for (int k = j + 1; k < n; ++k)
                    sum -= L[k * n + j] * v[first + k];
                v[first + j] = sum / L[j * n + j];
            }
        } else { // gather z = L v.
            for (int j = 0; j < n; ++j) {
                float sum = 0;
                for (int k = j; k < n; ++k)
                    sum += L[k * n + j] * v[first + k];
                v[first + j] = sum;
            }
        }
        first += n;
    }
#endif
}

// For a loaded disk the multiplier eta enforces |x| = radius. Differentiate
// (K + eta I)x = -b and x.dx = radius.dRadius on the sliding branch.
inline float3 sweep_disk_pull(float2x2 K, float2 b, float2 x, float radius, float2 seed) {
    if (!(radius > 0))
        return 0;
    const float2 freeResidual = -b - K * x;
    float eta = dot(freeResidual, x) / max(dot(x, x), FLT_MIN);
    const bool boundary = length(x) >= radius * (1.f - 2e-5f) && eta > 0;
    if (!boundary)
        eta = 0;
    const float det = max(0.f, determinant(K)) + eta * (K[0][0] + K[1][1] + eta);
    const float2x2 H = float2x2(float2(K[1][1] + eta, -K[1][0]), float2(-K[0][1], K[0][0] + eta)) / det;
    float2 db = -(H * seed);
    float dr = 0;
    if (boundary) {
        const float2 z = H * x;
        const float scale = dot(z, seed) / dot(x, z);
        db += z * scale;
        dr = radius * scale;
    }
    return float3(db, dr);
}

inline void sweep_load_pull(constant Params& P,
                            uint w,
                            int parent,
                            int load,
                            float seed,
                            const device int* meta,
                            const device float* impulses,
                            device float* bar) {
    uint base = w * MAX_ROWS;
    if (P.newtonFriction != 2 || load == 0) {
        uint row = base + parent;
        if (impulses[row] + steel_contact_pull(row, meta) > 0)
            bar[row] += seed;
        return;
    }
#if STEEL_COMPOUND_PATCH
    if (load < 0) {
        const device int* links = meta + P.worldCount * MAX_ROWS * 8 + base;
        for (int i = -1 - load; i >= 0; i = links[i])
            if (impulses[base + i] + steel_contact_pull(base + i, meta) > 0)
                bar[base + i] += seed;
        return;
    }
#endif
    uint mask = uint(load) & ((1u << FP_LOAD_SHIFT) - 1u);
    int first = load >> FP_LOAD_SHIFT;
    for (int k = 0; k < FP_LOAD_SHIFT; ++k)
        if (mask & (1u << k))
            bar[base + first + k] += seed;
}

kernel void steel_reverse_sweeps(constant Params& P [[buffer(0)]],
                                 const device int* meta [[buffer(1)]],
                                 const device int* counts [[buffer(2)]],
                                 const device float* rawJ [[buffer(3)]],
                                 const device float* Y [[buffer(4)]],
                                 const device float* diag [[buffer(5)]],
                                 const device int* type [[buffer(6)]],
                                 const device int* parent [[buffer(7)]],
                                 const device float* mu [[buffer(8)]],
                                 const device float* bound [[buffer(9)]],
                                 const device float* flags [[buffer(10)]],
                                 const device float* closureFactors [[buffer(11)]],
                                 const device float* L [[buffer(12)]],
                                 const device float* initial [[buffer(13)]],
                                 const device int* unitCounts [[buffer(14)]],
                                 const device int2* plan [[buffer(15)]],
                                 const device int* articulation [[buffer(16)]],
                                 const device int* width [[buffer(17)]],
                                 const device int* Lstart [[buffer(18)]],
                                 device float* velocityBar [[buffer(19)]],
                                 device float* impulseBar [[buffer(20)]],
                                 device float* rhsBar [[buffer(21)]],
                                 device float* scratch [[buffer(22)]],
                                 device int* status [[buffer(23)]],
                                 device float* incomingBar [[buffer(24)]],
                                 uint w [[thread_position_in_grid]]) {
    if (w >= P.worldCount || status[w] != 0)
        return;
    int m = counts[w], n = P.dofCount / P.worldCount, base = int(w) * MAX_ROWS, dofs = int(w) * n;
    const int capacity = int(P.worldCount) * MAX_ROWS;
    device float* startBar = incomingBar + dofs;
    for (int d = 0; d < n; ++d)
        startBar[d] = 0;
    for (int i = 0; i < m; ++i)
        rhsBar[base + i] = 0;
    if (!m || (P.velocityPass == 2 && !counts[2 * P.worldCount + w])
        || (P.positionPhase == 2 && !counts[3 * P.worldCount + w]))
        return;
    // These forward operators have additional state beyond the individual rows.
    // Return a status to the internal consumer instead of a partial derivative.
#if STEEL_HAS_CONTACT_TREE
    if (P.iterations > 0 && P.patchWrench && P.frictionEnabled && P.contactRegularization == 0) {
        status[w] = -1;
        return;
    }
#endif
    const device float* log = reinterpret_cast<const device float*>(plan + capacity);
    int iterations = int(log[w]);
    int impulseWords = MAX_ROWS * (P.fuseVelocityLimits && P.clampsDrivenVelocities ? 2 : 1);
    int pitch = 1 + impulseWords + MAX_ROWS + (MAX_ROWS + 7) / 8;
    device float* historyBar = scratch + base;
    device float* lambda = scratch + capacity;
    device float* v = velocityBar + dofs;
#if STEEL_FACTOR_ROWS
    const device float* J = Y;
#else
    const device float* J = rawJ;
#endif
    sweep_factor_covector(true, dofs, n, v, articulation, width, Lstart, L);
    int closureEnd = 0;
    for (int i = 0; i < m; ++i) {
        historyBar[i] = 0;
        if (steel_closure_row(type[base + i]))
            closureEnd = i + 1;
    }
    for (int k = iterations - 1; k >= 0; --k) {
        const device float* record = log + P.worldCount + (k * P.worldCount + w) * pitch;
        const device float* before = k ? record - P.worldCount * pitch + 1 : initial + base;
        const device float* earlier = k > 1 ? before - P.worldCount * pitch : initial + base;
        float beta = record[0];
        for (int i = 0; i < m; ++i)
            lambda[base + i] = record[i + 1];
#if STEEL_DRIVE_VELOCITY_LIMITS
        if (P.fuseVelocityLimits && P.clampsDrivenVelocities) {
            // A bound on one motor can change every coupled speed. Undo in reverse drive order.
            for (int i = m - 1; i >= 0; --i) {
                int row = base + i;
                if (type[row] != ROW_DRIVE)
                    continue;
                float delta = record[1 + MAX_ROWS + i];
                if (delta == 0)
                    continue;
                float mobility = as_type<float>(meta[8 * row + 6]);
                float pull = -steel_row_dot<1>(row, meta, Y, dofs, 0, v) / mobility;
                steel_row_add<1>(row, pull, meta, J, dofs, 0, v);
            }
        }
#endif
        // Each closure group uses its stored forward triangular factor. Its
        // differential is constant within this pass, including zero pivots.
        for (uint repeat = 0; repeat <= P.closureExtraIters; ++repeat) {
            for (int end = closureEnd; end > 0 && steel_closure_row(type[base + end - 1]);) {
                int start = end - 1;
                while (start > 0 && steel_closure_row(type[base + start - 1]) && parent[base + start - 1] == end)
                    --start;
                int len = end - start, g = base + start;
                const device float* A = closureFactors + 36 * meta[8 * g + 5];
                float delta[6];
                for (int i = 0; i < len; ++i) {
                    float seed = impulseBar[g + i] + steel_row_dot<1>(g + i, meta, Y, dofs, 0, v);
                    for (int j = 0; j < i; ++j)
                        seed -= A[i * len + j] * delta[j];
                    delta[i] = A[i * len + i] < 0 ? 0 : seed / A[i * len + i];
                }
                for (int i = len - 1; i >= 0; --i) {
                    float seed = delta[i];
                    for (int j = i + 1; j < len; ++j)
                        seed -= A[j * len + i] * delta[j];
                    delta[i] = A[i * len + i] < 0 ? 0 : seed / A[i * len + i];
                }
                for (int i = 0; i < len; ++i) {
                    int row = g + i, local = start + i;
                    float r = -P.omega * delta[i];
                    rhsBar[row] += r;
                    impulseBar[row] += mu[row] * r;
                    steel_row_add<1>(row, r, meta, J, dofs, 0, v);
                    if (repeat == 0) {
                        float old = before[local] + beta * (before[local] - earlier[local]);
                        lambda[row] = old;
                    }
                }
                end = start;
            }
        }
        for (int op = unitCounts[w] - 1; op >= 0; --op) {
#if STEEL_MINOR_ROWS
            int2 unit = plan[op * P.worldCount + w];
#else
            int2 unit = plan[base + op];
#endif
            int kind = unit.x & 7, i = unit.x >> 3, row = base + i, t = type[row];
            if (!P.velocityPass && uint(k) < P.frictionStart
                && (t == ROW_FRICTION || t == ROW_ROLLING || t == ROW_SPIN))
                continue;
            if (kind != UNIT_SCALAR && kind != UNIT_TANGENTS) {
                status[w] = 1 + kind;
                return;
            }
            int unitWidth = kind == UNIT_TANGENTS ? 2 : 1;
            float newValue[2], old[2], g[2];
            for (int j = 0; j < unitWidth; ++j) {
                newValue[j] = lambda[row + j];
                old[j] =
                    before[i + j] + (type[row + j] == ROW_VELOCITY_LIMIT ? 0 : beta * (before[i + j] - earlier[i + j]));
                g[j] = impulseBar[row + j] + steel_row_dot<1>(row + j, meta, Y, dofs, 0, v);
                lambda[row + j] = old[j];
            }
            if (kind == UNIT_TANGENTS) {
                const device float* pairs = record + 1 + impulseWords;
                float2 b(pairs[i], pairs[i + 1]);
                uint branch = reinterpret_cast<const device uchar*>(pairs + MAX_ROWS)[i / 2];
                float2x2 K(float2(diag[row], flags[row]), float2(flags[row], diag[row + 1]));
                int load = meta[row * 8 + 5];
                float normal = steel_friction_load(P, w, unit.y, load, lambda, meta);
                float dynamicMu = max(mu[row], 0.0f), staticMu = max(bound[row], dynamicMu);
                float friction = (branch & 1u) ? staticMu : dynamicMu;
                float2 seed(g[0], g[1]);
                float3 pull;
                float relaxation = P.omega;
                if (branch & 4u) {
                    // The remaining impulse scales linearly with the remaining interval
                    // for both holding and sliding disks. Differentiate the stop time too.
                    int startRow = capacity + base + unit.y;
                    float2 start(flags[startRow], flags[startRow + 1]);
                    float2 increment = b - start;
                    float2 direction = -dynamicMu * normalize(start);
                    float2 ray = normal * direction;
                    float2 change = increment + K * ray;
                    float square = dot(change, change);
                    float fraction = -dot(start, change) / square;
                    float2 tail = steel_friction_disk(K[0][0], K[1][1], K[0][1], increment, friction * normal);
                    float3 end = sweep_disk_pull(K, increment, tail, friction * normal, (1 - fraction) * seed);
                    float fractionSeed = dot(seed, ray - tail);
                    float2 time = fractionSeed * (-start - 2 * fraction * change) / square;
                    float2 rayBar = fraction * seed + K * time;
                    pull = float3(end.xy + time, friction * end.z + dot(direction, rayBar));
                    float2 axis = normalize(start);
                    float2 prior = -pull.xy - fractionSeed * change / square
                                   - (dynamicMu * normal / length(start)) * (rayBar - axis * dot(axis, rayBar));
                    steel_row_add<1>(row, prior.x, meta, J, dofs, 0, startBar);
                    steel_row_add<1>(row + 1, prior.y, meta, J, dofs, 0, startBar);
                    relaxation = 1;
                } else {
                    pull = sweep_disk_pull(K, b, float2(newValue[0], newValue[1]), friction * normal, seed);
                    pull.z *= friction;
                }
                float2 previous = -seed - K * pull.xy;
                impulseBar[row] += previous.x;
                impulseBar[row + 1] += previous.y;
                sweep_load_pull(P, w, unit.y, load, pull.z, meta, lambda, impulseBar);
                for (int j = 0; j < 2; ++j) {
                    float r = relaxation * pull[j];
                    if (branch & 2u)
                        rhsBar[row + j] += r;
                    steel_row_add<1>(row + j, r, meta, J, dofs, 0, v);
                }
            } else {
                bool unilateral = t == ROW_CONTACT || t == ROW_JOINT_LIMIT || t == ROW_VELOCITY_LIMIT;
                bool box = t == ROW_DRIVE || t == ROW_JOINT_FRICTION;
                bool loadedBox = t == ROW_SPIN || t == ROW_ROLLING;
                if (!unilateral && !box && !loadedBox && t != ROW_MIMIC) {
                    status[w] = 16 + t;
                    return;
                }
                float reg = t == ROW_DRIVE ? mu[row] : 0;
                if (t == ROW_CONTACT && !P.velocityPass && !(as_type<uint>(flags[row]) & CONTACT_HARD_TARGET))
                    reg = P.contactRegularization * max(0.f, diag[row] - P.cfm);
                float lower = t == ROW_CONTACT ? -steel_contact_pull(row, meta) : 0;
                float cap = bound[row];
                if (loadedBox) {
                    float load = steel_friction_load(P, w, parent[row], meta[8 * row + 5], lambda, meta);
                    cap = max(0.f, mu[row] * load);
                }
                bool active = (!unilateral || newValue[0] > lower) && (!(box || loadedBox) || abs(newValue[0]) < cap);
                if (loadedBox && !active && cap > 0)
                    sweep_load_pull(P, w, parent[row], meta[8 * row + 5], sign(newValue[0]) * mu[row] * g[0], meta,
                                    lambda, impulseBar);
                float omega = t == ROW_DRIVE && P.newtonIntegrator ? 1 : P.omega;
                float r = active ? -g[0] * omega / (diag[row] + (t == ROW_CONTACT ? reg : 0)) : 0;
                impulseBar[row] += (active ? 0 : -g[0]) + reg * r;
                rhsBar[row] += r;
                steel_row_add<1>(row, r, meta, J, dofs, 0, v);
            }
        }
        if (k && P.nesterovMomentum)
            for (int i = 0; i < m; ++i) {
                int row = base + i;
                float ext = 0;
                if (type[row] != ROW_VELOCITY_LIMIT) {
                    ext = beta * (impulseBar[row] + steel_row_dot<1>(row, meta, Y, dofs, 0, v));
                }
                impulseBar[row] += historyBar[i] + ext;
                historyBar[i] = -ext;
            }
    }
    if (!P.velocityPass && !P.positionPhase)
        for (int i = 0; i < m; ++i)
            impulseBar[base + i] += steel_row_dot<1>(base + i, meta, Y, dofs, 0, v);
    sweep_factor_covector(false, dofs, n, v, articulation, width, Lstart, L);
    sweep_factor_covector(false, dofs, n, startBar, articulation, width, Lstart, L);
}

kernel void steel_reverse_row_targets(constant uint2& layout [[buffer(0)]],
                                      device const int* counts [[buffer(1)]],
                                      device const float4* slopes [[buffer(2)]],
                                      device const float* rhs [[buffer(3)]],
                                      device float4* inputBar [[buffer(4)]],
                                      uint row [[thread_position_in_grid]]) {
    uint world = row / layout.x;
    if (row % layout.x < uint(counts[world]))
        inputBar[row] += rhs[row] * slopes[2 * row + layout.y];
}

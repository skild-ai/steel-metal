// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Included only by the recording library, after the ordinary serial solver.
// The sparse row operations and the solve-plan layout are the forward ones.
template <typename Velocity> inline void sweep_factor_covector(bool entering,
                                  int base,
                                  int count,
                                  Velocity v,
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
    float2 interior;
    const float determinant = max(0.f, K[0][0] * K[1][1] - K[0][1] * K[0][1]);
    const bool boundary = !steel_friction_disk_interior(K[0][0], K[1][1], K[0][1], determinant, b, radius, interior);
    if (boundary && dot(x, x) == 0)
        return 0;
    if (!boundary)
        eta = 0;
    const float det = determinant + eta * (K[0][0] + K[1][1] + eta);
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

template <typename Impulses, typename Cotangents> inline void sweep_load_pull(constant Params& P,
                            uint w,
                            int parent,
                            int load,
                            float seed,
                            const device int* meta,
                            Impulses impulses,
                            Cotangents bar) {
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

// A cooperative world keeps the mutable adjoints on chip. A packed world retains
// the single-lane layout. Both traverse the same recorded units in reverse order.
#if STEEL_COOPERATIVE_SWEEP
constant constexpr int SWEEP_LANES = 32;
inline void sweep_fence() { simdgroup_barrier(mem_flags::mem_threadgroup); }
#else
constant constexpr int SWEEP_LANES = 1;
inline void sweep_fence() {}
#endif
template <typename Velocity>
inline void sweep_row_add(int row, float scale, const device int* meta, const device float* jac,
                          int base, uint lane, Velocity velocity) {
    steel_row_add<SWEEP_LANES>(row, scale, meta, jac, base, lane, velocity);
    sweep_fence();
}

// Pull v' = v + Y dlambda and the row mobility J.Y through the
// sparse response blocks. Each world/seed owns its own adjoint rows.
template <typename Velocity>
inline void sweep_response_pull(int r,
                                float impulse,
                                float mobility,
                                const device int* meta,
                                const device float* J,
                                int worldBase,
                                uint lane,
                                Velocity v,
                                device float* ybar) {
    for (int side = 0; side < 2; ++side) {
        int start = meta[8 * r + 2 * side] - worldBase, width = meta[8 * r + 2 * side + 1];
        for (int k = int(lane); k < width; k += SWEEP_LANES) {
            int entry = r * ROW_STRIDE + side * BLOCK_DOFS + k;
            ybar[entry] += impulse * v[start + k] + mobility * J[entry];
        }
    }
}

// The two rows of a tangent disk and every row in one authored closure
// group use the same articulation slots, including disabled/zero columns.
inline void sweep_metric_pull(int yrow,
                              int jrow,
                              float coefficient,
                              const device int* meta,
                              const device float* J,
                              uint lane,
                              device float* ybar) {
    for (int side = 0; side < 2; ++side)
        for (int k = int(lane); k < meta[8 * yrow + 2 * side + 1]; k += SWEEP_LANES) {
            int col = side * BLOCK_DOFS + k;
            ybar[yrow * ROW_STRIDE + col] += coefficient * J[jrow * ROW_STRIDE + col];
        }
}

// Undo a primal velocity update to recover the input to the row residual.
// Reversing on one velocity vector per seed avoids recording a vector per row/iteration.
inline void sweep_undo_velocity(
    int row, float delta, const device int* meta, const device float* Y, int base, uint lane, device float* velocity) {
    steel_row_add<SWEEP_LANES>(row, -delta, meta, Y, base, lane, velocity);
#if STEEL_COOPERATIVE_SWEEP
    simdgroup_barrier(mem_flags::mem_device);
#endif
}

inline void sweep_jacobian_pull(int row,
                                float rhs,
                                float metric,
                                const device int* meta,
                                const device float* Y,
                                int base,
                                uint lane,
                                const device float* velocity,
                                device float* jacobian) {
    for (int side = 0; side < 2; ++side) {
        int first = meta[8 * row + 2 * side] - base, width = meta[8 * row + 2 * side + 1];
        for (int k = int(lane); k < width; k += SWEEP_LANES) {
            int entry = row * ROW_STRIDE + side * BLOCK_DOFS + k;
            jacobian[entry] += rhs * velocity[first + k] + metric * Y[entry];
        }
    }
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
                                 device float* impulseOutput [[buffer(20)]],
                                 device float* rhsOutput [[buffer(21)]],
                                 device float* scratch [[buffer(22)]],
                                 device int* status [[buffer(23)]],
                                 device float* incomingBar [[buffer(24)]],
                                 device float* responseBar [[buffer(25)]],
                                 constant uint& geometry [[buffer(26)]],
                                 device float* jacobianBar [[buffer(27)]],
                                 const device float* passEnd [[buffer(28)]],
                                 device float* primal [[buffer(29)]],
                                 const device float* initialSpeed [[buffer(30)]],
#if STEEL_COOPERATIVE_SWEEP
                                 threadgroup float* cache [[threadgroup(0)]],
                                 uint w [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
#else
                                 uint w [[thread_position_in_grid]]) {
    constexpr uint lane = 0;
#endif
    // All output seeds share the same immutable recording. Each seed owns
    // its velocity, impulses, scratch and status in the expanded dispatch.
    uint seed = w / P.worldCount;
    w %= P.worldCount;
    uint rowOffset = seed * P.worldCount * MAX_ROWS;
    if (geometry)
        responseBar += rowOffset * ROW_STRIDE;
    velocityBar += seed * P.dofCount;
    incomingBar += seed * P.dofCount;
    impulseOutput += rowOffset;
    rhsOutput += rowOffset;
#if !STEEL_COOPERATIVE_SWEEP
    scratch += 2 * rowOffset;
#endif
    status += seed * P.worldCount;
    if (status[w] != 0) {
        for (int i = int(lane); i < counts[w]; i += SWEEP_LANES)
            rhsOutput[w * MAX_ROWS + i] = 0;
        return;
    }
    int m = counts[w], n = P.dofCount / P.worldCount, base = int(w) * MAX_ROWS, dofs = int(w) * n;
    bool movingRows = geometry == 3;
    if (movingRows) {
        jacobianBar += rowOffset * ROW_STRIDE;
        primal += seed * P.dofCount + dofs;
        for (int d = int(lane); d < n; d += SWEEP_LANES)
            primal[d] = passEnd[dofs + d];
#if STEEL_COOPERATIVE_SWEEP
        simdgroup_barrier(mem_flags::mem_device);
#endif
    }
    const int capacity = int(P.worldCount) * MAX_ROWS;
    for (int d = int(lane); d < n; d += SWEEP_LANES)
        incomingBar[dofs + d] = 0;
    for (int i = int(lane); i < m; i += SWEEP_LANES)
        rhsOutput[base + i] = 0;
    if (!m || (P.velocityPass == 2 && !counts[2 * P.worldCount + w])
        || (P.positionPhase == 2 && !counts[3 * P.worldCount + w]))
        return;
    // These forward operators have additional state beyond the individual rows.
    // Return a status to the internal consumer instead of a partial derivative.
#if STEEL_HAS_CONTACT_TREE
    if (P.iterations > 0 && P.patchWrench && P.frictionEnabled && P.contactRegularization == 0) {
        if (lane == 0) status[w] = -1;
        return;
    }
#endif
    const device float* log = reinterpret_cast<const device float*>(plan + capacity);
    int iterations = int(log[w]);
    int impulseWords = MAX_ROWS * (P.fuseVelocityLimits && P.clampsDrivenVelocities ? 2 : 1);
    int closureOffset = 1 + impulseWords + MAX_ROWS + (MAX_ROWS + 7) / 8;
    int pitch = closureOffset + int(P.closureExtraIters) * MAX_ROWS;
#if STEEL_COOPERATIVE_SWEEP
    threadgroup float* v = cache;
    threadgroup float* startBar = v + n;
    threadgroup float* historyBar = startBar + n;
    SteelWorldLambdas lambda{historyBar + MAX_ROWS, uint(base)};
    SteelWorldLambdas impulseBar{lambda.rows + MAX_ROWS, uint(base)};
    SteelWorldLambdas rhsBar{impulseBar.rows + MAX_ROWS, uint(base)};
    for (int d = int(lane); d < n; d += SWEEP_LANES) {
        v[d] = velocityBar[dofs + d];
        startBar[d] = 0;
    }
    for (int i = int(lane); i < m; i += SWEEP_LANES) {
        impulseBar[base + i] = impulseOutput[base + i];
        rhsBar[base + i] = 0;
    }
#else
    device float* historyBar = scratch + base;
    device float* lambda = scratch + capacity;
    device float* v = velocityBar + dofs;
    device float* startBar = incomingBar + dofs;
    device float* impulseBar = impulseOutput;
    device float* rhsBar = rhsOutput;
#endif
    sweep_fence();
#if STEEL_FACTOR_ROWS
    const device float* J = Y;
#else
    const device float* J = rawJ;
#endif
    if (lane == 0) sweep_factor_covector(true, dofs, n, v, articulation, width, Lstart, L);
    sweep_fence();
    int closureEnd = 0;
    for (int i = int(lane); i < m; i += SWEEP_LANES) {
        historyBar[i] = 0;
        if (steel_closure_row(type[base + i]))
            closureEnd = i + 1;
    }
#if STEEL_COOPERATIVE_SWEEP
    closureEnd = simd_max(closureEnd);
#endif
    for (int k = iterations - 1; k >= 0; --k) {
        const device float* record = log + P.worldCount + (k * P.worldCount + w) * pitch;
        const device float* before = k ? record - P.worldCount * pitch + 1 : initial + base;
        const device float* earlier = k > 1 ? before - P.worldCount * pitch : initial + base;
        float beta = record[0];
        for (int i = int(lane); i < m; i += SWEEP_LANES)
            lambda[base + i] = record[i + 1];
        sweep_fence();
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
                float pull = -steel_row_dot<SWEEP_LANES>(row, meta, Y, dofs, lane, v) / mobility;
                if (geometry)
                    sweep_response_pull(row, delta, pull * delta, meta, rawJ, dofs, lane, v, responseBar);
                if (movingRows) {
                    sweep_undo_velocity(row, delta, meta, Y, dofs, lane, primal);
                    sweep_jacobian_pull(row, pull, pull * delta, meta, Y, dofs, lane, primal, jacobianBar);
                }
                sweep_row_add(row, pull, meta, J, dofs, lane, v);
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
                    float seed = impulseBar[g + i] + steel_row_dot<SWEEP_LANES>(g + i, meta, Y, dofs, lane, v);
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
                if (geometry) {
                    float increment[6], previous[6];
                    uint pass = P.closureExtraIters - repeat;
                    for (int i = 0; i < len; ++i) {
                        int row = g + i, local = start + i;
                        previous[i] = pass ? record[closureOffset + (pass - 1) * MAX_ROWS + local]
                                           : before[local] + beta * (before[local] - earlier[local]);
                        float next = pass == P.closureExtraIters ? record[1 + local]
                                                                 : record[closureOffset + pass * MAX_ROWS + local];
                        increment[i] = next - previous[i];
                        if (movingRows)
                            sweep_undo_velocity(row, increment[i], meta, Y, dofs, lane, primal);
                        sweep_response_pull(row, increment[i], 0, meta, rawJ, dofs, lane, v, responseBar);
                    }
                    for (int i = 0; i < len; ++i) {
                        int row = g + i;
                        for (int j = 0; j < len; ++j) {
                            float a = -0.5f * (delta[i] * increment[j] + delta[j] * increment[i]);
                            if (i == j && type[row] == ROW_BILATERAL) {
                                float raw = max(0.f, diag[row] - mu[row] - P.cfm);
                                float den = P.closureSingularDiag + raw;
                                float slope = raw > 0 && den > 0 ? P.closureCompliance
                                                                       - (P.closureComplianceSoft / (P.dt * P.dt))
                                                                             * P.closureSingularDiag / (den * den)
                                                                 : 0;
                                a += slope * (a - P.omega * delta[i] * previous[i]);
                            }
                            sweep_metric_pull(g + j, row, a, meta, rawJ, lane, responseBar);
                            if (movingRows)
                                sweep_metric_pull(row, g + j, a, meta, Y, lane, jacobianBar);
                        }
                    }
                }
                for (int i = 0; i < len; ++i) {
                    int row = g + i, local = start + i;
                    float r = -P.omega * delta[i];
                    if (movingRows)
                        sweep_jacobian_pull(row, r, 0, meta, Y, dofs, lane, primal, jacobianBar);
                    if (lane == 0) {
                        rhsBar[row] += r;
                        impulseBar[row] += mu[row] * r;
                    }
                    sweep_row_add(row, r, meta, J, dofs, lane, v);
                    if (lane == 0 && repeat == 0) {
                        float old = before[local] + beta * (before[local] - earlier[local]);
                        lambda[row] = old;
                    }
                }
                end = start;
            }
        }
        sweep_fence();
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
                if (lane == 0) status[w] = 1 + kind;
                return;
            }
            int unitWidth = kind == UNIT_TANGENTS ? 2 : 1;
            float newValue[2], old[2], g[2];
            for (int j = 0; j < unitWidth; ++j) {
                newValue[j] = steel_lane_first<SWEEP_LANES>(lane == 0 ? lambda[row + j] : 0.f, lane);
                old[j] =
                    before[i + j] + (type[row + j] == ROW_VELOCITY_LIMIT ? 0 : beta * (before[i + j] - earlier[i + j]));
                g[j] = impulseBar[row + j] + steel_row_dot<SWEEP_LANES>(row + j, meta, Y, dofs, lane, v);
                if (lane == 0) lambda[row + j] = old[j];
            }
            sweep_fence();
            if (movingRows)
                for (int j = unitWidth - 1; j >= 0; --j)
                    sweep_undo_velocity(row + j, newValue[j] - old[j], meta, Y, dofs, lane, primal);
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
                float3 metric = 0; // k00, k11 and the shared k01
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
                    if (movingRows)
                        for (int j = 0; j < 2; ++j)
                            sweep_jacobian_pull(row + j, prior[j], 0, meta, Y, dofs, lane, initialSpeed + dofs,
                                                jacobianBar);
                    sweep_row_add(row, prior.x, meta, J, dofs, lane, startBar);
                    sweep_row_add(row + 1, prior.y, meta, J, dofs, lane, startBar);
                    if (geometry) {
                        metric = float3(end.x * tail.x + time.x * ray.x, end.y * tail.y + time.y * ray.y,
                                        end.x * tail.y + end.y * tail.x + time.x * ray.y + time.y * ray.x);
                    }
                    relaxation = 1;
                } else {
                    pull = sweep_disk_pull(K, b, float2(newValue[0], newValue[1]), friction * normal, seed);
                    if (geometry)
                        metric = float3(pull.x * newValue[0], pull.y * newValue[1],
                                        pull.x * newValue[1] + pull.y * newValue[0]);
                    pull.z *= friction;
                }
                if (geometry) {
                    metric -= float3(pull.x * old[0], pull.y * old[1], pull.x * old[1] + pull.y * old[0]);
                    sweep_response_pull(row, newValue[0] - old[0], metric.x, meta, rawJ, dofs, lane, v, responseBar);
                    sweep_response_pull(row + 1, newValue[1] - old[1], metric.y, meta, rawJ, dofs, lane, v,
                                        responseBar);
                    // Forward builds k01 as J1.Y0 in the tangent-pair response.
                    sweep_metric_pull(row, row + 1, metric.z, meta, rawJ, lane, responseBar);
                    if (movingRows) {
                        for (int j = 0; j < 2; ++j)
                            sweep_jacobian_pull(row + j, relaxation * pull[j], metric[j], meta, Y, dofs, lane, primal,
                                                jacobianBar);
                        sweep_metric_pull(row + 1, row, metric.z, meta, Y, lane, jacobianBar);
                    }
                }
                float2 previous = -seed - K * pull.xy;
                if (lane == 0) {
                    impulseBar[row] += previous.x;
                    impulseBar[row + 1] += previous.y;
                    sweep_load_pull(P, w, unit.y, load, pull.z, meta, lambda, impulseBar);
                }
                for (int j = 0; j < 2; ++j) {
                    float r = relaxation * pull[j];
                    if (lane == 0 && (branch & 2u))
                        rhsBar[row + j] += r;
                    sweep_row_add(row + j, r, meta, J, dofs, lane, v);
                }
            } else {
                bool unilateral = t == ROW_CONTACT || t == ROW_JOINT_LIMIT || t == ROW_VELOCITY_LIMIT;
                bool box = t == ROW_DRIVE || t == ROW_JOINT_FRICTION;
                bool loadedBox = t == ROW_SPIN || t == ROW_ROLLING;
                if (!unilateral && !box && !loadedBox && t != ROW_MIMIC) {
                    if (lane == 0) status[w] = 16 + t;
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
                if (lane == 0 && loadedBox && !active && cap > 0)
                    sweep_load_pull(P, w, parent[row], meta[8 * row + 5], sign(newValue[0]) * mu[row] * g[0], meta,
                                    lambda, impulseBar);
                float omega = t == ROW_DRIVE && P.newtonIntegrator ? 1 : P.omega;
                float r = active ? -g[0] * omega / (diag[row] + (t == ROW_CONTACT ? reg : 0)) : 0;
                if (geometry) {
                    float dl = newValue[0] - old[0];
                    float denominator = diag[row] + (t == ROW_CONTACT ? reg : 0);
                    float diagonalBar = active ? -g[0] * dl / denominator : 0;
                    if (reg > 0 && t == ROW_CONTACT)
                        diagonalBar += P.contactRegularization * (diagonalBar + r * old[0]);
                    if (movingRows)
                        sweep_jacobian_pull(row, r, diagonalBar, meta, Y, dofs, lane, primal, jacobianBar);
                    sweep_response_pull(row, dl, diagonalBar, meta, rawJ, dofs, lane, v, responseBar);
                }
                if (lane == 0) {
                    impulseBar[row] += (active ? 0 : -g[0]) + reg * r;
                    rhsBar[row] += r;
                }
                sweep_row_add(row, r, meta, J, dofs, lane, v);
            }
        }
        sweep_fence();
        if (geometry && beta != 0) {
            for (int i = 0; i < m; ++i) {
                int row = base + i;
                if (type[row] != ROW_VELOCITY_LIMIT) {
                    float increment = beta * (before[i] - earlier[i]);
                    sweep_response_pull(row, increment, 0, meta, rawJ, dofs, lane, v, responseBar);
                    if (movingRows)
                        sweep_undo_velocity(row, increment, meta, Y, dofs, lane, primal);
                }
            }
        }
        if (k && P.nesterovMomentum)
            for (int i = int(lane); i < m; i += SWEEP_LANES) {
                int row = base + i;
                float ext = 0;
                if (type[row] != ROW_VELOCITY_LIMIT) {
                    ext = beta * (impulseBar[row] + steel_row_dot<1>(row, meta, Y, dofs, 0, v));
                }
                impulseBar[row] += historyBar[i] + ext;
                historyBar[i] = -ext;
            }
    }
    sweep_fence();
    if (!P.velocityPass && !P.positionPhase)
        for (int i = int(lane); i < m; i += SWEEP_LANES)
            impulseBar[base + i] += steel_row_dot<1>(base + i, meta, Y, dofs, 0, v);
    sweep_fence();
    if (lane == 0) {
        sweep_factor_covector(false, dofs, n, v, articulation, width, Lstart, L);
        sweep_factor_covector(false, dofs, n, startBar, articulation, width, Lstart, L);
    }
#if STEEL_COOPERATIVE_SWEEP
    sweep_fence();
    for (int d = int(lane); d < n; d += SWEEP_LANES) {
        velocityBar[dofs + d] = v[d];
        incomingBar[dofs + d] = startBar[d];
    }
    for (int i = int(lane); i < m; i += SWEEP_LANES) {
        impulseOutput[base + i] = impulseBar[base + i];
        rhsOutput[base + i] = rhsBar[base + i];
    }
#endif
}

kernel void steel_reverse_row_targets(constant uint4& layout [[buffer(0)]],
                                      device const int* counts [[buffer(1)]],
                                      device const float4* slopes [[buffer(2)]],
                                      device const float* rhs [[buffer(3)]],
                                      device float4* inputBar [[buffer(4)]],
                                      uint entry [[thread_position_in_grid]]) {
    uint row = entry % layout.z, world = row / layout.x;
    if (row % layout.x < uint(counts[world]))
        inputBar[entry] += rhs[entry] * slopes[2 * row + layout.y];
}

// For an affine bilateral row, the same generated J maps dq to the signed gap
// and dv to the row speed. Contract the actual sweep VJP into columns shared by
// native and external GPU consumers. Different seeds never share mutable state.
struct SweepSeeds {
    uint worlds, dofs, rows, first;
};

kernel void steel_sweep_seed_worlds(constant SweepSeeds& p [[buffer(0)]],
                                    const device int* counts [[buffer(1)]],
                                    const device int* types [[buffer(2)]],
                                    device int* status [[buffer(3)]],
                                    uint index [[thread_position_in_grid]]) {
    uint world = index % p.worlds;
    bool affine = counts[world] > 0;
    for (int k = 0; k < counts[world]; ++k) {
        int type = types[world * p.rows + k];
        affine = affine && (steel_closure_row(type) || type == ROW_MIMIC);
    }
    status[index] = affine ? 0 : -1;
}

kernel void steel_sweep_seed_rows(device float* impulses [[buffer(0)]],
                                  device float4* targets [[buffer(1)]],
                                  uint i [[thread_position_in_grid]]) {
    impulses[i] = 0;
    targets[i] = 0;
}

// The ordinary solver persists the POSITION impulses for closure rows. Their
// fixed storage identity survives row compaction and changes in solver order.
kernel void steel_sweep_seed_stored(constant SweepSeeds& p [[buffer(0)]], const device int* counts [[buffer(1)]],
                                    const device int* meta [[buffer(2)]], device float* impulses [[buffer(3)]],
                                    constant uint2& layout [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint replica=i/p.rows, w=replica%p.worlds, seed=p.first+replica/p.worlds;
    if (seed < 2*p.dofs || i%p.rows >= uint(counts[w])) return;
    int slot = meta[(w*p.rows+i%p.rows)*8+4]-int(layout.y+w*layout.x);
    if (slot == int(seed-2*p.dofs)) impulses[i] += 1;
}

kernel void steel_sweep_gather_stored(constant SweepSeeds& p [[buffer(0)]], const device int* counts [[buffer(1)]],
                                      const device int* meta [[buffer(2)]], const device float* impulses [[buffer(3)]],
                                      constant uint2& layout [[buffer(4)]], const device int* status [[buffer(5)]],
                                      device float* response [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    uint replica=i/layout.x, w=replica%p.worlds, seed=p.first+replica/p.worlds, h=i%layout.x;
    int identity=int(layout.y+w*layout.x+h);
    float bar=0;
    if (status[replica]==0)
        for (int r=0; r<counts[w]; ++r)
            if (meta[(w*p.rows+r)*8+4]==identity) bar+=impulses[replica*p.rows+r];
    response[(w*(2*p.dofs+layout.x)+seed)*layout.x+h]=bar;
}

kernel void steel_sweep_seed_velocity(constant SweepSeeds& p [[buffer(0)]],
                                      device float* velocity [[buffer(1)]],
                                      constant uint& position [[buffer(2)]],
                                      uint i [[thread_position_in_grid]]) {
    uint seed = p.first + i / (p.dofs * p.worlds), d = i % p.dofs;
    if (position)
        velocity[i] += float(seed == d);
    else
        velocity[i] = float(seed == p.dofs + d);
}

kernel void steel_sweep_response_columns(constant SweepSeeds& p [[buffer(0)]],
                                         const device int* counts [[buffer(1)]],
                                         const device int* meta [[buffer(2)]],
                                         const device float* jacobian [[buffer(3)]],
                                         const device float4* rowInputs [[buffer(4)]],
                                         const device float* velocity [[buffer(5)]],
                                         const device int* status [[buffer(6)]],
                                         device float4* output [[buffer(7)]],
                                         device float4* stored [[buffer(8)]],
                                         uint index [[thread_position_in_grid]]) {
    uint d = index % p.dofs, replica = index / p.dofs, w = replica % p.worlds;
    uint seed = p.first + replica / p.worlds;
    uint dest = (w * 2 * p.dofs + seed) * p.dofs + d;
    if (seed >= 2*p.dofs) {
        output = stored;
        dest = ((seed-2*p.dofs)*p.worlds+w)*p.dofs+d;
    }
    if (status[replica]) {
        output[dest] = 0;
        return;
    }
    float3 g(0, 0, velocity[index]);
    for (int i = 0; i < counts[w]; ++i) {
        uint row = w * p.rows + i;
        float j = 0;
        for (uint slot = 0; slot < 2; ++slot) {
            int coord = int(w * p.dofs + d) - meta[8 * row + 2 * slot];
            if (coord >= 0 && coord < meta[8 * row + 2 * slot + 1])
                j += jacobian[row * ROW_STRIDE + slot * BLOCK_DOFS + coord];
        }
        g += j * rowInputs[replica * p.rows + i].xyz;
    }
    output[dest] = float4(g, 1);
}

kernel void steel_curvature_row_cotangent(constant Params& P [[buffer(0)]], const device int* meta [[buffer(1)]],
                                          const device int* counts [[buffer(2)]], const device int* types [[buffer(3)]],
                                          const device float* J [[buffer(4)]], const device float* rhs [[buffer(5)]],
                                          device float* result [[buffer(6)]], uint id [[thread_position_in_grid]]) {
    uint d=id%P.dofCount, w=d/(P.dofCount/P.worldCount), seed=id/P.dofCount;
    float bar=0;
    for (int k=0; k<counts[w]; ++k) {
        uint r=w*MAX_ROWS+k;
        if (!steel_curvature_row(types[r])) continue;
        for (int side=0;side<2;++side) {
            int component=int(d)-meta[8*r+2*side];
            if (component>=0 && component<meta[8*r+2*side+1])
                bar+=J[r*ROW_STRIDE+side*BLOCK_DOFS+component]*rhs[seed*P.worldCount*MAX_ROWS+r];
        }
    }
    result[id]=bar;
}

// Row targets depend on projected incoming speed, free speed and (for
// position passes) the articulated curvature prediction. The speed
// derivatives are pulled separately; these are the three dJ terms.
kernel void steel_target_jacobian_pull(constant Params& P [[buffer(0)]],
                                       const device int* meta [[buffer(1)]],
                                       const device int* counts [[buffer(2)]],
                                       const device int* types [[buffer(3)]],
                                       const device float4* slopes [[buffer(4)]],
                                       const device float* initial [[buffer(5)]],
                                       const device float* force [[buffer(6)]],
                                       const device float* curve [[buffer(7)]],
                                       const device float* rhs [[buffer(8)]],
                                       device float* jacobian [[buffer(9)]],
                                       constant uint& prediction [[buffer(10)]],
                                       uint i [[thread_position_in_grid]]) {
    uint row = i % (P.worldCount * MAX_ROWS);
    if (row % MAX_ROWS >= uint(counts[row / MAX_ROWS]) || rhs[i] == 0)
        return;
    float2 speeds = slopes[2 * row + uint(P.velocityPass != 0)].yz;
    bool curved = prediction && steel_curvature_row(types[row]);
    for (int side = 0; side < 2; ++side) {
        int start = meta[8 * row + 2 * side];
        for (int k = 0; k < meta[8 * row + 2 * side + 1]; ++k) {
            int d = start + k;
            float v = speeds.x * initial[d] + speeds.y * force[d] + (curved ? curve[d] : 0.f);
            jacobian[i * ROW_STRIDE + side * BLOCK_DOFS + k] += rhs[i] * v;
        }
    }
}

kernel void steel_curvature_input_cotangent(constant Params& P [[buffer(0)]],constant uint& width [[buffer(1)]],
                                            const device int* owner [[buffer(2)]],const device int* starts [[buffer(3)]],
                                            const device float2* columns [[buffer(4)]],const device float* projection [[buffer(5)]],
                                            device float* pose [[buffer(6)]],device float* speed [[buffer(7)]],
                                            uint id [[thread_position_in_grid]]) {
    uint d=id%P.dofCount, seed=id/P.dofCount;
    int art=owner[d], start=starts[art], end=starts[art+1];
    uint col=d-start;
    if (col>=width) return;
    float2 bar=0;
    for (int j=start;j<end;++j)
        bar+=columns[j*width+col]*projection[seed*P.dofCount+j];
    pose[id]+=bar.x;
    speed[id]+=bar.y;
}

// The ordinary scalar integrator advances q by dt times position speed
// and publishes terminal speed. A position-only solve supplies both.
kernel void steel_scalar_clock_pull(constant Params& P [[buffer(0)]],
                                    constant uint& separate [[buffer(1)]],
                                    const device float* q [[buffer(2)]],
                                    const device float* v [[buffer(3)]],
                                    device float* pose [[buffer(4)]],
                                    device float* incoming [[buffer(5)]],
                                    device float* force [[buffer(6)]],
                                    device float* positional [[buffer(7)]],
                                    device float* terminal [[buffer(8)]],
                                    uint i [[thread_position_in_grid]]) {
    pose[i] = q[i];
    incoming[i] = force[i] = 0;
    float position = P.dt * q[i];
    positional[i] = separate ? position : 0;
    terminal[i] = v[i] + (separate ? 0 : position);
}

kernel void steel_split_clock_pull(constant Params& P [[buffer(0)]],
                                   constant uint& width [[buffer(1)]],
                                   const device int* owners [[buffer(2)]],
                                   const device int* starts [[buffer(3)]],
                                   const device float2* columns [[buffer(4)]],
                                   const device float* poseSeed [[buffer(5)]],
                                   const device float* speedSeed [[buffer(6)]],
                                   device float* pose [[buffer(7)]],
                                   device float* incoming [[buffer(8)]],
                                   device float* force [[buffer(9)]],
                                   device float* positional [[buffer(10)]],
                                   device float* terminal [[buffer(11)]],
                                   uint i [[thread_position_in_grid]]) {
    uint d = i % P.dofCount, seed = i / P.dofCount, a = owners[d], start = starts[a], end = starts[a + 1];
    float inputs[5] = {};
    for (uint j = start; j < end; ++j) {
        float2 loss(poseSeed[seed * P.dofCount + j], speedSeed[seed * P.dofCount + j]);
        for (uint f = 0; f < 5; ++f)
            inputs[f] += dot(loss, columns[(j * width + d - start) * 5 + f]);
    }
    pose[i] = inputs[0];
    incoming[i] = inputs[1];
    force[i] = inputs[2];
    positional[i] = inputs[3];
    terminal[i] = inputs[4];
}

kernel void steel_linked_warm_rows(constant Params& P [[buffer(0)]],
                                   const device int* counts [[buffer(1)]],
                                   const device int* meta [[buffer(2)]],
                                   const device int* type [[buffer(3)]],
                                   const device float* Y [[buffer(4)]],
                                   const device uint* rejected [[buffer(5)]],
                                   const device float* speed [[buffer(6)]],
                                   device float* impulse [[buffer(7)]],
                                   const device float* initial [[buffer(8)]],
                                   device float* responseBar [[buffer(9)]],
                                   uint i [[thread_position_in_grid]]) {
    uint r = i % (P.worldCount * MAX_ROWS), w = r / MAX_ROWS, seed = i / (P.worldCount * MAX_ROWS);
    if (r % MAX_ROWS >= uint(counts[w]))
        return;
    bool terminal = P.velocityPass != 0;
    if (terminal && !rejected[w])
        return;
    if (rejected[w] && (!terminal || type[r] != ROW_DRIVE)) {
        impulse[i] = 0;
        return;
    }
    float bar = 0;
    for (int side = 0; side < 2; ++side)
        for (int k = 0; k < meta[8 * r + 2 * side + 1]; ++k) {
            uint slot = side * BLOCK_DOFS + k;
            float v = speed[seed * P.dofCount + meta[8 * r + 2 * side] + k];
            bar += Y[r * ROW_STRIDE + slot] * v;
            responseBar[i * ROW_STRIDE + slot] += initial[r] * v;
        }
    // The scalar position sweep transposes its own seed application.
    if (terminal || P.positionPhase != 0)
        impulse[i] += bar;
}

kernel void steel_terminal_warm_velocity(constant Params& P [[buffer(0)]],
                                         const device uint* rejected [[buffer(1)]],
                                         const device float* positional [[buffer(2)]],
                                         device float* force [[buffer(3)]],
                                         device float* velocity [[buffer(4)]],
                                         uint i [[thread_position_in_grid]]) {
    uint w = (i % P.dofCount) / (P.dofCount / P.worldCount);
    if (rejected[w]) {
        force[i] += velocity[i];
        velocity[i] = positional[i];
    } else
        velocity[i] += positional[i];
}

kernel void steel_add_speed_cotangent(const device float* source [[buffer(0)]],
                                      device float* dest [[buffer(1)]],
                                      uint i [[thread_position_in_grid]]) {
    dest[i] += source[i];
}

kernel void steel_contact_input_cotangent(constant Params& P [[buffer(0)]],
                                          const device int* meta [[buffer(1)]],
                                          const device int* counts [[buffer(2)]],
                                          const device float* J [[buffer(3)]],
                                          const device float4* targets [[buffer(4)]],
                                          const device float* velocity [[buffer(5)]],
                                          device float* incoming [[buffer(6)]],
                                          device float* force [[buffer(7)]],
                                          const device int* types [[buffer(8)]],
                                          device float* pose [[buffer(9)]],
                                          uint i [[thread_position_in_grid]]) {
    uint d = i % P.dofCount, w = d / (P.dofCount / P.worldCount), seed = i / P.dofCount;
    float3 bar = 0;
    for (int k = 0; k < counts[w]; ++k) {
        uint r = w * MAX_ROWS + k;
        float3 slopes = targets[seed * P.worldCount * MAX_ROWS + r].xyz;
        // These two distance functions are affine in scalar joint coordinates.
        if (types[r] != ROW_JOINT_LIMIT && types[r] != ROW_MIMIC)
            slopes.x = 0;
        for (int side = 0; side < 2; ++side) {
            int j = int(d) - meta[8 * r + 2 * side];
            if (j >= 0 && j < meta[8 * r + 2 * side + 1])
                bar += J[r * ROW_STRIDE + side * BLOCK_DOFS + j] * slopes;
        }
    }
    pose[i] += bar.x;
    incoming[i] += bar.y;
    force[i] += bar.z + velocity[i];
}

// Explicit joint efforts are clipped before the mass solve. A finite positive
// effort limit instead produces a bounded implicit drive row in steel_build_rows.
kernel void steel_record_drive_slopes(constant Params& P [[buffer(0)]],
                                      const device int* dofStarts [[buffer(1)]],
                                      const device float* dofParams [[buffer(2)]],
                                      const device float* q [[buffer(3)]],
                                      const device float* v [[buffer(4)]],
                                      const device float* controls [[buffer(5)]],
                                      device float4* slopes [[buffer(6)]],
                                      const device int* coordinates [[buffer(7)]],
                                      const device int* kinds [[buffer(8)]],
                                      uint j [[thread_position_in_grid]]) {
    int start = dofStarts[j], end = dofStarts[j + 1], type = kinds[j];
    for (int d = start; d < end; ++d) {
        float4 result = 0;
        float2 k(dofParams[P.dofCount + d], dofParams[2 * P.dofCount + d]);
        float gain = k.x * P.dt + k.y, cap = dofParams[3 * P.dofCount + d];
        if (steel_scalar_dofs(type) && d < steel_scalar_end(start, end) && gain > 0) {
            if (isfinite(cap) && cap > 0) {
                result.zw = k / gain;
            } else if (!isfinite(cap) || cap < 0) {
                float error = q[coordinates[j] + d - start] - controls[d];
                if (type == JOINT_REVOLUTE && cap >= 0)
                    error -= 6.28318530718f * floor((error + 3.14159265359f) / 6.28318530718f);
                float applied = -(k.x * (error + P.dt * v[d]) + k.y * (v[d] - controls[P.dofCount + d]));
                if (!isfinite(cap) || abs(applied) < -cap)
                    result.xy = k;
            }
        }
        slopes[d] = result;
    }
}

// Each articulation owns its subvector. H = L^T L, including all implicit
// passive and drive terms, so the transpose kick uses the same two solves.
kernel void steel_kick_force_pull(constant Params& P [[buffer(0)]],
                                  const device int* starts [[buffer(1)]],
                                  const device float* factors [[buffer(2)]],
                                  const device float* seed [[buffer(3)]],
                                  device float* controls [[buffer(4)]],
                                  const device float4* com [[buffer(5)]],
                                  const device int* lStarts [[buffer(6)]],
                                  const device int* flags [[buffer(7)]],
                                  const device int* joints [[buffer(8)]],
                                  const device int* child [[buffer(9)]],
                                  const device int* dofStarts [[buffer(10)]],
                                  uint i [[thread_position_in_grid]]) {
    uint art = i % P.articulationCount, s = i / P.articulationCount;
    int start = starts[art], n = starts[art + 1] - start;
    device float* x = controls + (3 * s + 2) * P.dofCount + start;
    const device float* L = factors + lStarts[art];
    for (int j = joints[art]; j < joints[art + 1]; ++j) {
        bool prescribed = P.hasPrescribedMotion && com[child[j]].w != 0;
        for (int d = dofStarts[j]; d < dofStarts[j + 1]; ++d)
            x[d - start] = (prescribed || (flags[art] & 16)) ? 0 : P.dt * seed[s * P.dofCount + d];
    }
    for (int k = n - 1; k >= 0; --k) {
        x[k] /= L[k * n + k];
        for (int d = 0; d < k; ++d)
            x[d] -= L[k * n + d] * x[k];
    }
    for (int k = 0; k < n; ++k) {
        float v = x[k];
        for (int d = 0; d < k; ++d)
            v -= L[k * n + d] * x[d];
        x[k] = v / L[k * n + k];
    }
}

kernel void steel_actuator_pull(constant Params& P [[buffer(0)]],
                                const device int* meta [[buffer(1)]],
                                const device int* counts [[buffer(2)]],
                                const device int* type [[buffer(3)]],
                                const device float* J [[buffer(4)]],
                                const device float4* slopes [[buffer(5)]],
                                const device float4* targets [[buffer(6)]],
                                device float* output [[buffer(7)]],
                                uint i [[thread_position_in_grid]]) {
    uint d = i % P.dofCount, s = i / P.dofCount, w = d / (P.dofCount / P.worldCount);
    device float* ctrl = output + 3 * s * P.dofCount;
    float4 k = slopes[d];
    float2 grad = k.xy * ctrl[2 * P.dofCount + d];
    if (any(k.zw != 0)) {
        for (int j = 0; j < counts[w]; ++j) {
            uint r = w * MAX_ROWS + j;
            int col = int(d) - meta[8 * r];
            if (type[r] == ROW_DRIVE && col >= 0 && col < meta[8 * r + 1] && J[r * ROW_STRIDE + col] != 0)
                grad += k.zw * targets[s * P.worldCount * MAX_ROWS + r].w;
        }
    }
    ctrl[d] = grad.x;
    ctrl[P.dofCount + d] = grad.y;
}

// Input to the inverse dynamics differential. Contact impulses are applied
// after this acceleration has been fixed by the kick.
kernel void steel_kick_acceleration(constant Params& P [[buffer(0)]],
                                    const device float* incoming [[buffer(1)]],
                                    const device float* kicked [[buffer(2)]],
                                    device float* a [[buffer(3)]],
                                    uint d [[thread_position_in_grid]]) {
    a[d] = (kicked[d] - incoming[d]) / P.dt;
}

// dg = dq/dd, with J^T*dLambda already accounted for by the finite sweeps.
// For the force kick, d(vHat) = dv + dt H^-1 (df - dH*a).
kernel void steel_kick_state_pull(constant Params& P [[buffer(0)]],
                                  const device float* bias [[buffer(1)]],
                                  const device float4* slopes [[buffer(2)]],
                                  const device float* actuators [[buffer(3)]],
                                  const device float* freeSpeed [[buffer(4)]],
                                  device float* pose [[buffer(5)]],
                                  device float* speed [[buffer(6)]],
                                  uint i [[thread_position_in_grid]]) {
    uint total = P.dofCount, seed = i / total, d = i % total, n = total / P.worldCount, w = d / n, local = d % n;
    const device float* tau = actuators + (3 * seed + 2) * total;
    float2 bar(0);
    for (uint j = 0; j < n; ++j) {
        float effort = tau[w * n + j];
        bar.x += bias[(2 * w * n + local) * n + j] * effort;
        bar.y += bias[((2 * w + 1) * n + local) * n + j] * effort;
    }
    pose[i] -= bar.x + actuators[3 * seed * total + d];
    speed[i] += freeSpeed[i] - bar.y - (slopes[d].y + P.dt * slopes[d].x) * tau[d];
}

kernel void steel_endpoint_seed(constant uint4& layout [[buffer(0)]],
                                device float* states [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
    uint worldDofs = layout.x * layout.y, out = layout.z + i / worldDofs, d = i % layout.y;
    states[i] = float(out == d);
    states[i + layout.w * worldDofs] = float(out == layout.y + d);
}

kernel void steel_endpoint_gather(constant int4& layout [[buffer(0)]],
                                  const device float* q [[buffer(1)]],
                                  const device float* v [[buffer(2)]],
                                  const device float* controls [[buffer(3)]],
                                  device float* result [[buffer(4)]],
                                  uint i [[thread_position_in_grid]]) {
    uint total = layout.x * layout.y, d = i % total, seed = i / total;
    for (uint channel = 0; channel < 5; ++channel) {
        float x = channel == 0 ? q[i] : (channel == 1 ? v[i] : controls[(3 * seed + channel - 2) * total + d]);
        uint index = layout.z < 0
                         ? channel * total + d
                         : (((d / layout.y * 2 * layout.y + layout.z + seed) * 5 + channel) * layout.y + d % layout.y);
        if (layout.w)
            result[index] += x;
        else
            result[index] = x;
    }
}

// Transpose the two disk projections before transferring the old impulses.
// One lane per world preserves the accumulation order of shared patch loads.
kernel void steel_pull_warm_loads(constant Params& p [[buffer(0)]],
                                  const device int* count [[buffer(1)]],
                                  const device int* meta [[buffer(2)]],
                                  const device int* type [[buffer(3)]],
                                  const device int* parent [[buffer(4)]],
                                  const device float* initial [[buffer(5)]],
                                  const device SteelWarmTransfer* transfer [[buffer(6)]],
                                  device float* bar [[buffer(7)]],
                                  uint w [[thread_position_in_grid]]) {
    const uint base = w * MAX_ROWS;
    for (int i = 0; i < count[w]; ++i) {
        uint g = base + i;
        if (type[g] != ROW_FRICTION)
            continue;
        float4 slopes = transfer[g].weights;
        if (slopes.z != 0)
            bar[base + parent[g]] += bar[g] * slopes.z;
        if (slopes.w != 0)
            sweep_load_pull(p, w, parent[g], meta[8 * g + 5], bar[g] * slopes.w, meta, initial, bar);
    }
}

// Gather by the stable warm-store slot, or by the exact prior row when
// the material anchor crossed leaves. Each thread owns one previous row.
kernel void steel_pull_warm_impulses(const device int* previousCount [[buffer(0)]],
                                     const device int* previousMeta [[buffer(1)]],
                                     const device int* currentCount [[buffer(2)]],
                                     const device SteelWarmTransfer* transfer [[buffer(3)]],
                                     const device float* incoming [[buffer(4)]],
                                     device float* position [[buffer(5)]],
                                     device float* terminal [[buffer(6)]],
                                     device float4* frame [[buffer(7)]],
                                     uint g [[thread_position_in_grid]]) {
    uint w = g / MAX_ROWS, row = g % MAX_ROWS, base = w * MAX_ROWS;
    float2 result = 0;
    float4 normal = 0, angular = 0;
    if (row < uint(previousCount[w])) {
        int id = previousMeta[8 * g + 4];
        for (int i = 0; i < currentCount[w]; ++i) {
            SteelWarmTransfer t = transfer[base + i];
            int key = t.source.z ? int(row) : id;
            if (key < 0)
                continue;
            float slope = (t.source.x == key ? t.weights.x : 0.f) + (t.source.y == key ? t.weights.y : 0.f);
            float seed = incoming[base + i];
            result[t.source.w] += slope * seed;
            if (key == t.source.x) {
                normal += seed * t.frame.oldNormal;
                angular += seed * t.frame.oldAngular;
            }
        }
    }
    position[g] = result.x;
    terminal[g] = result.y;
    frame[2 * g] = normal;
    frame[2 * g + 1] = angular;
}

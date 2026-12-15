// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// The tape stores logical world-major rows, like the physical response and
// per-seed cotangents. Transpose the mapped prefix once at capture time.
kernel void steel_capture_tape_rows(const device uint* live [[buffer(0)]],
                                    device uint* tape [[buffer(1)]],
                                    constant uint& worlds [[buffer(2)]],
                                    uint tid [[thread_position_in_grid]]) {
    uint slot = tid / ROW_STRIDE;
    uint gi = (slot % worlds) * MAX_ROWS + slot / worlds;
    tape[gi * ROW_STRIDE + tid % ROW_STRIDE] = live[tid];
}

struct SteelTapeRows {
    const device float* data;
    const device float* row(uint gi) const { return data + gi * ROW_STRIDE; }
};

inline float2 steel_entry(SteelTapeRows rows, int gi, int k) {
    return ((const device float2*)rows.row(uint(gi)))[k];
}

template <typename Velocity> inline void steel_constraint_factor_covector(bool entering,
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

template <typename Impulses, typename Cotangents> inline void steel_constraint_load_pull(constant Params& P,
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

// For a loaded disk the multiplier eta enforces |x| = radius. Differentiate
// (K + eta I)x = -b and x.dx = radius.dRadius on the sliding branch.
inline float3 steel_event_disk_pull(float2x2 K, float2 b, float2 x, float radius, float2 seed) {
    if (!(radius > 0))
        return 0;
    const float trace = K[0][0] + K[1][1];
    const float determinant = max(0.f, K[0][0] * K[1][1] - K[0][1] * K[0][1]);
    // A rank-one K at an off-axis angle leaves a few float32 ulps in the determinant, so test it
    // relative to trace^2 rather than against zero.
    const bool singular = !(determinant > 16.f * FLT_EPSILON * trace * trace);
    const float magnitude = length(x);
    if (singular && magnitude < radius * (1.f - 1e-5f)) {
        // Sticking on a rail: K+ = K / trace(K)^2 on its reachable tangent.
        return trace > 0 ? float3(-(K * seed / trace) / trace, 0) : float3(0);
    }
    float2 free;
    if (!singular && steel_friction_disk_interior(K[0][0], K[1][1], K[0][1], determinant, b, radius, free)) {
        const float2 inverseSeed = float2(K[1][1] * seed.x - K[1][0] * seed.y,
                                          K[0][0] * seed.y - K[0][1] * seed.x) / determinant;
        return float3(-inverseSeed, 0);
    }
    if (!(magnitude > 0)) return 0;
    const float2 u = x / magnitude, t = float2(-u.y, u.x);
    const float eta = max(0.f, dot(-b - K * x, u) / magnitude);
    // Eliminate the radial equality before solving the one tangent equation.
    const float stiffness = dot(t, K * t) + eta;
    if (!(stiffness > 0)) return 0;
    const float tangent = dot(t, seed) / stiffness;
    return float3(-t * tangent, dot(seed, u) - tangent * dot(t, K * u));
}

struct SteelConstraintProjection {
    float2 impulse, speed; // derivatives of the update in this row and its sibling
    float2 incident;
    float load;
    int sibling; // zero for a scalar, +/- 1 for a tangent pair
    packed_float3 metric; // k00, k11, k01
    bool usesRHS, held;
};
static_assert(sizeof(SteelConstraintProjection) == 48, "constraint projection layout");

// The stop-and-restart calculation is a physical event applied to the incident
// and free tangential velocities. Its derivative needs no iteration history.
inline SteelConstraintProjection steel_stop_projection(float2x2 K, float2 free, float2 start, float2 lambda,
                                                       float load, float dynamicMu, float staticMu,
                                                       float fraction, bool sticks, int axis, bool usesRHS) {
    float2 direction = -dynamicMu * normalize(start);
    float2 ray = load * direction, change = free - start + K * ray;
    float square = dot(change, change);
    float friction = sticks ? staticMu : dynamicMu;
    float2 tail = steel_friction_disk(K[0][0], K[1][1], K[0][1], free - start, friction * load);
    float2 seed = axis == 0 ? float2(1, 0) : float2(0, 1);
    float3 end = steel_event_disk_pull(K, free - start, tail, friction * load, (1 - fraction) * seed);
    float fractionSeed = dot(seed, ray - tail);
    float2 time = fractionSeed * (-start - 2 * fraction * change) / square;
    float2 rayBar = fraction * seed + K * time;
    float2 speed = end.xy + time, unit = normalize(start);
    float2 prior = -speed - fractionSeed * change / square
                   - (dynamicMu * load / length(start)) * (rayBar - unit * dot(unit, rayBar));
    float3 metric(end.x * tail.x + time.x * ray.x, end.y * tail.y + time.y * ray.y,
                  end.x * tail.y + end.y * tail.x + time.x * ray.y + time.y * ray.x);
    metric -= float3(speed.x * lambda.x, speed.y * lambda.y, speed.x * lambda.y + speed.y * lambda.x);
    float2 impulse = -(K * speed);
    return {axis == 0 ? impulse : impulse.yx, axis == 0 ? -speed : -speed.yx,
            axis == 0 ? prior : prior.yx, friction * end.z + dot(direction, rayBar),
            axis == 0 ? 1 : -1, metric, usesRHS, false};
}

// The normal and friction conditions are written as F = lambda - projection(lambda - h * residual).
// A row may also preserve an entering impulse when it was excluded from this pass.
// The resulting operator uses sparse J and Y = M^-1 J^T, with no dense row matrix.
constant constexpr int constraintAdjointLanes = 32;
constant constexpr int overflowFactorLanes = 128;
template <bool Wide> constexpr int steel_adjoint_lanes() { return Wide ? overflowFactorLanes : constraintAdjointLanes; }

template <bool Wide = false> inline void steel_adjoint_fence() {
    if (Wide) threadgroup_barrier(mem_flags::mem_device);
    else simdgroup_barrier(mem_flags::mem_device);
}

// One header per world, then one (one-based group, pooled load key) per
// contact row. Reconstruct the load key from the block-local APG mask:
// splitting a large component can put part of a friction patch outside it.
kernel void steel_capture_pinch(constant Params& p [[buffer(0)]],
                                const device int* meta [[buffer(1)]],
                                const device int* counts [[buffer(2)]],
                                const device int* groups [[buffer(3)]],
                                const device int* starts [[buffer(4)]],
                                const device int* ids [[buffer(5)]],
                                const device float* mu [[buffer(6)]],
                                const device ulong* masks [[buffer(7)]],
                                device int2* plan [[buffer(8)]],
                                uint w [[thread_position_in_grid]]) {
    if (w >= p.worldCount) return;
    plan[w] = int2(groups[w], 0);
    if (!groups[w]) return;
    const int base = w * MAX_ROWS;
    device int2* rows = plan + p.worldCount + base;
    for (int i = 0; i < min(counts[w], int(MAX_ROWS)); ++i) rows[i] = 0;
    starts += w * (PINCH_KMAX + 1);
    ids += w * 3 * PINCH_KMAX;
    mu += w * 3 * PINCH_KMAX;
    masks += w * 3 * PINCH_KMAX;
    for (int group = 0; group < groups[w]; ++group) {
        const int first = starts[group], last = starts[group + 1];
        for (int a = first; a < last; ++a) {
            const int row = ids[a];
            int load = 0;
            if (mu[a] < 0) {
                int normal = first + int(-mu[a] + 0.5f) - 1;
                int t1 = ids[normal + 1];
                if (ids[normal + 2] != t1 + 1) plan[w].y = -1;
                const int key = meta[(base + t1) * 8 + 5];
                if (key > 0) {
                    const int offset = key >> FP_LOAD_SHIFT;
                    int mask = 0;
                    for (int b = first; b < last; ++b) {
                        if (!(masks[normal] & (1ull << (b - first)))) continue;
                        int bit = ids[b] - offset;
                        if (bit >= 0 && bit < FP_LOAD_SHIFT) mask |= 1 << bit;
                    }
                    if (mask) load = (offset << FP_LOAD_SHIFT) | mask;
                }
            }
            rows[row] = int2(group + 1, load);
        }
    }
}

struct SteelConstraintAdjoint {
    constant Params& p;
    int world, rows, base, dofBase, dofs, lane;
    const device int* meta;
    const device int* parent;
    const device int* type;
    const device float* J;
    const device float* Y;
    const device float* solution;
    device SteelConstraintProjection* projection;
    device float* regularizer;
    device float* scale;
    device float* scratchVelocity;
    device float* rowBar;
    device int* articulationRoot;
    device int* rowStarts;
    device int* rowIncidence;
    const device int* driveEntries;
    const device int2* pinchRows;

    int loadKey(int i) const {
        return pinchRows ? pinchRows[i].y : meta[8 * (base + i) + 5];
    }

#if !STEEL_FACTOR_ROWS
    // The regular Jacobian product handles empty and multi-coordinate drives.
    int singleDriveEntry(int i) const {
        int g = base + i, entry = -1;
        for (int slot = 0; slot < 2; ++slot) {
            int width = meta[8 * g + 2 * slot + 1];
            for (int d = 0; d < width; ++d) {
                int k = slot * BLOCK_DOFS + d;
                if (J[g * ROW_STRIDE + k] == 0) continue;
                if (entry >= 0) return -1;
                entry = k;
            }
        }
        return entry;
    }
#endif

    float jacobianSpeed(int i) const {
#if !STEEL_FACTOR_ROWS
        int g = base + i, entry = pinchRows ? -1 : driveEntries[i];
        if (entry >= 0) {
            int d = meta[8 * g + 2 * (entry / BLOCK_DOFS)] - dofBase + entry % BLOCK_DOFS;
            return J[g * ROW_STRIDE + entry] * scratchVelocity[d];
        }
#endif
        return steel_row_dot<1>(base + i, meta, SteelTapeRows{J}, dofBase, 0, scratchVelocity);
    }

    bool active(int i) const {
        const device auto& a = projection[i];
        return any(a.impulse != 0) || any(a.speed != 0) || a.load != 0;
    }

    float residualBar(int i, const device float* seed) const {
        int sibling = projection[i].sibling;
        return projection[i].speed.x * seed[i] + projection[i + sibling].speed.y * seed[i + sibling];
    }

    float incidentBar(int i, const device float* seed) const {
        int sibling = projection[i].sibling;
        return projection[i].incident.x * seed[i] + projection[i + sibling].incident.y * seed[i + sibling];
    }

    float loadDirection(int i, const device float* source) const {
        const int g = base + i, load = loadKey(i);
        if (p.newtonFriction != 2 || load == 0) {
            int row = base + parent[g];
            return solution[row] + steel_contact_pull(row, meta) > 0 ? source[row - base] * scale[row - base] : 0;
        }
        float sum = 0;
#if STEEL_COMPOUND_PATCH
        if (load < 0) {
            const device int* links = meta + p.worldCount * MAX_ROWS * 8 + base;
            for (int row = -1 - load; row >= 0; row = links[row])
                if (solution[base + row] + steel_contact_pull(base + row, meta) > 0)
                    sum += source[row] * scale[row];
            return sum;
        }
#endif
        uint mask = uint(load) & ((1u << FP_LOAD_SHIFT) - 1u);
        int first = load >> FP_LOAD_SHIFT;
        for (; mask; mask &= mask - 1u) {
            int row = first + ctz(mask);
            sum += source[row] * scale[row];
        }
        return sum;
    }

    bool entersVelocity(int i) const {
        const device auto& a = projection[i];
        const device auto& sibling = projection[i + a.sibling];
        return active(i) || a.incident.x != 0 || sibling.speed.y != 0 || sibling.incident.y != 0;
    }

    void prepareIncidence(const device int* dofArt, const device int* artWidth) const {
        // A contact couples at most two articulation blocks. Group
        // its incidences once instead of scanning every row for each DOF.
        for (int d = 0; d < dofs;) {
            int width = artWidth[dofArt[dofBase + d]];
            for (int k = 0; k < width; ++k)
                articulationRoot[d + k] = d;
            d += width;
        }
        device int* cursor = reinterpret_cast<device int*>(scratchVelocity);
        for (int d = 0; d < dofs; ++d) cursor[d] = 0;
        for (int i = 0; i < rows; ++i) {
            if (!entersVelocity(i)) continue;
            for (int slot = 0; slot < 2; ++slot) {
                int key = 8 * (base + i) + 2 * slot;
                if (meta[key + 1] > 0) ++cursor[meta[key] - dofBase];
            }
        }
        rowStarts[0] = 0;
        for (int d = 0; d < dofs; ++d) {
            rowStarts[d + 1] = rowStarts[d] + cursor[d];
            cursor[d] = rowStarts[d];
        }
        for (int i = 0; i < rows; ++i) {
            if (!entersVelocity(i)) continue;
            for (int slot = 0; slot < 2; ++slot) {
                int key = 8 * (base + i) + 2 * slot;
                if (meta[key + 1] > 0)
                    rowIncidence[cursor[meta[key] - dofBase]++] = 2 * i + slot;
            }
        }
    }

    template <bool Wide = false> void gather(const device float* matrix, const device float* weights, device float* output,
                bool add = false, bool scaleWeights = false) const {
        // Each lane owns a coordinate, so neither multiply needs atomics.
        for (int d = lane; d < dofs; d += steel_adjoint_lanes<Wide>()) {
            float value = add ? output[d] : 0;
            int start = articulationRoot[d];
            for (int j = rowStarts[start]; j < rowStarts[start + 1]; ++j) {
                int local = rowIncidence[j] >> 1, remote = base + local;
                float weight = weights[local];
                if (weight == 0) continue;
                if (scaleWeights) weight *= scale[local];
#if STEEL_FACTOR_ROWS
                for (int k = 0; k < meta[remote * 8 + 7]; ++k) {
                    float2 entry = steel_entry(SteelTapeRows{matrix}, remote, k);
                    if (as_type<int>(entry.y) == d)
                        value = fma(entry.x, weight, value);
                }
#else
                int slot = rowIncidence[j] & 1;
                if (d - start < meta[8 * remote + 2 * slot + 1])
                    value = fma(matrix[remote * ROW_STRIDE + slot * BLOCK_DOFS + d - start], weight, value);
#endif
            }
            output[d] = value;
        }
        steel_adjoint_fence<Wide>();
    }

    // Equilibrate using the effective mass of each row. The adjoint solve
    // uses (D A^T D^-1) z' = D b and returns z = D^-1 z'.
    template <bool Wide = false> void forward(const device float* source, device float* result, device float* rowSpeed) const {
        gather<Wide>(Y, source, scratchVelocity, false, true);
        for (int i = lane; i < rows; i += steel_adjoint_lanes<Wide>()) {
            int sibling = i + projection[i].sibling;
            bool used = projection[i].speed.x != 0 || projection[sibling].speed.y != 0;
            rowSpeed[i] = used
                ? jacobianSpeed(i)
                    + regularizer[i] * source[i] * scale[i]
                : 0;
        }
        steel_adjoint_fence<Wide>();
        for (int i = lane; i < rows; i += steel_adjoint_lanes<Wide>()) {
            if (!active(i)) {
                result[i] = 0;
                continue;
            }
            const device auto& a = projection[i];
            int sibling = i + a.sibling;
            float value = (1 - a.impulse.x) * source[i] * scale[i] - a.impulse.y * source[sibling] * scale[sibling]
                + a.speed.x * rowSpeed[i] + a.speed.y * rowSpeed[sibling];
            if (a.load != 0) value -= a.load * loadDirection(i, source);
            result[i] = value / scale[i];
        }
        steel_adjoint_fence<Wide>();
    }

    template <bool Wide = false> void transpose(const device float* seed, device float* result, device float* physical,
                   bool activeOnly = true) const {
        for (int i = lane; i < rows; i += steel_adjoint_lanes<Wide>())
            physical[i] = seed[i] / scale[i];
        steel_adjoint_fence<Wide>();
        for (int i = lane; i < rows; i += steel_adjoint_lanes<Wide>()) {
            float r = residualBar(i, physical);
            int sibling = i + projection[i].sibling;
            result[i] = (1 - projection[i].impulse.x) * physical[i]
                - projection[sibling].impulse.y * physical[sibling] + regularizer[i] * r;
            rowBar[i] = r;
        }
        steel_adjoint_fence<Wide>();
        // Scatter the short patch normal-load lists once, on one lane.
        if (lane == 0)
            for (int i = 0; i < rows; ++i) {
                const int g = base + i;
                float load = -projection[i].load * physical[i];
                if (load != 0)
                    steel_constraint_load_pull(p, world, parent[g], loadKey(i), load, meta, solution, result - base);
            }
        gather<Wide>(J, rowBar, scratchVelocity);
        for (int i = lane; i < rows; i += steel_adjoint_lanes<Wide>())
            result[i] = activeOnly && !active(i) ? 0
                : scale[i] * (result[i] + steel_row_dot<1>(base + i, meta, SteelTapeRows{Y}, dofBase, 0, scratchVelocity));
        steel_adjoint_fence<Wide>();
    }
};

template <bool Wide = false> inline float steel_constraint_dot(int n, const device float* a, const device float* b, int lane) {
    steel_adjoint_fence<Wide>();
    float sum = 0;
    // Replicate the same 32-lane sum in each SIMD group to preserve the stopping criterion.
    if (Wide) lane %= constraintAdjointLanes;
    for (int i = lane; i < n; i += constraintAdjointLanes)
        sum = fma(a[i], b[i], sum);
    sum = simd_sum(sum);
    if (Wide) steel_adjoint_fence<true>();
    return sum;
}

// Conjugate gradients on the least-squares equations, applying A and A^T
// separately. Starting at zero selects the minimum-norm adjoint when the row
// equations are redundant. A stationary residual may contain a nullspace
// component, so check both the residual and its image under A.
template <bool Wide = false>
inline bool steel_solve_constraint_adjoint(thread const SteelConstraintAdjoint& A, int activeCount, const device float* b,
                                          device float* x, device float* scratch, device float* physical, thread bool& usedRoundoff) {
    const int n = A.rows, lane = A.lane;
    device float* residual = scratch;
    device float* normal = residual + n;
    device float* direction = normal + n;
    device float* image = direction + n;
    device float* rowSpeed = image + n;
    const float seedSquared = steel_constraint_dot<Wide>(n, b, b, lane);
    for (int i = lane; i < n; i += steel_adjoint_lanes<Wide>()) {
        x[i] = 0;
        residual[i] = b[i];
    }
    if (!(seedSquared > 0)) return seedSquared == 0;
    steel_adjoint_fence<Wide>();
    A.forward<Wide>(residual, normal, rowSpeed);
    float beta = steel_constraint_dot<Wide>(n, normal, normal, lane);
    float operatorSquared = beta / seedSquared;
    const float relative = max(1e-5f, float(n) * FLT_EPSILON);
    const float threshold = relative * relative * seedSquared;
    for (int i = lane; i < n; i += steel_adjoint_lanes<Wide>())
        direction[i] = normal[i];
    for (int k = 0; k < min(max(4 * activeCount, 32), 384); ++k) {
        if (beta <= threshold * operatorSquared) {
            // Verify the original operator because the recursive residual can
            // lose accuracy after a long or ill-conditioned solve.
            steel_adjoint_fence<Wide>();
            A.transpose<Wide>(x, image, physical);
            for (int i = lane; i < n; i += steel_adjoint_lanes<Wide>()) residual[i] = b[i] - image[i];
            float residualSquared = steel_constraint_dot<Wide>(n, residual, residual, lane);
            if (residualSquared <= threshold) return true;
            A.forward<Wide>(residual, normal, rowSpeed);
            beta = steel_constraint_dot<Wide>(n, normal, normal, lane);
            if (beta <= relative * relative * residualSquared * operatorSquared) return true;
            for (int i = lane; i < n; i += steel_adjoint_lanes<Wide>()) direction[i] = normal[i];
        }
        steel_adjoint_fence<Wide>();
        A.transpose<Wide>(direction, image, physical);
        float square = steel_constraint_dot<Wide>(n, image, image, lane);
        float directionSquared = steel_constraint_dot<Wide>(n, direction, direction, lane);
        if (!(square > 0 && directionSquared > 0)) break;
        operatorSquared = max(operatorSquared, square / directionSquared);
        float alpha = beta / square;
        for (int i = lane; i < n; i += steel_adjoint_lanes<Wide>()) {
            x[i] = fma(alpha, direction[i], x[i]);
            residual[i] = fma(-alpha, image[i], residual[i]);
        }
        steel_adjoint_fence<Wide>();
        A.forward<Wide>(residual, normal, rowSpeed);
        float next = steel_constraint_dot<Wide>(n, normal, normal, lane);
        for (int i = lane; i < n; i += steel_adjoint_lanes<Wide>())
            direction[i] = fma(next / beta, direction[i], normal[i]);
        beta = next;
    }
    steel_adjoint_fence<Wide>();
    A.transpose<Wide>(x, image, physical);
    for (int i = lane; i < n; i += steel_adjoint_lanes<Wide>()) residual[i] = b[i] - image[i];
    if (steel_constraint_dot<Wide>(n, residual, residual, lane) <= threshold) return true;
    A.forward<Wide>(residual, normal, rowSpeed);
    const float normal2 = steel_constraint_dot<Wide>(n, normal, normal, lane);
    if (normal2 <= threshold * operatorSquared) return true;
    const float r2 = steel_constraint_dot<Wide>(n, residual, residual, lane);
    // Each Krylov direction supplies a lower bound on the operator norm.
    // Recheck the explicit residual at float precision when cancellation in A^T x
    // exceeds the strict tolerance, including for inconsistent least-squares seeds.
    const float normA = sqrt(operatorSquared);
    const float normX = sqrt(steel_constraint_dot<Wide>(n, x, x, lane));
    const float bound = sqrt(threshold) + 2.f * FLT_EPSILON * normA * normX;
    usedRoundoff = normA > 0 && isfinite(bound) && (sqrt(r2) <= bound || sqrt(normal2) / normA <= bound);
    return usedRoundoff;
}

// Assemble the active contact system directly from its sparse response rows.
// Larger factorizations can use device memory without taking extra threadgroup storage.

template <bool DriveColumns>
inline float steel_adjoint_mobility(thread const SteelConstraintAdjoint& a, int velocityRow, int impulseRow) {
    int j = a.base + velocityRow, y = a.base + impulseRow;
    float value = 0;
#if STEEL_FACTOR_ROWS
    for (int k = 0; k < a.meta[8 * j + 7]; ++k) {
        float2 left = steel_entry(SteelTapeRows{a.J}, j, k);
        for (int l = 0; l < a.meta[8 * y + 7]; ++l) {
            float2 right = steel_entry(SteelTapeRows{a.Y}, y, l);
            if (as_type<uint>(left.y) == as_type<uint>(right.y))
                value = fma(left.x, right.x, value);
        }
    }
#else
    int entry = DriveColumns ? a.driveEntries[velocityRow] : -1;
    if (entry >= 0) {
        int start = a.meta[8 * j + 2 * (entry / BLOCK_DOFS)], d = entry % BLOCK_DOFS;
        float coeff = a.J[j * ROW_STRIDE + entry];
        for (int slot = 0; slot < 2; ++slot)
            if (a.meta[8 * y + 2 * slot] == start && d < a.meta[8 * y + 2 * slot + 1])
                value = fma(coeff, a.Y[y * ROW_STRIDE + slot * BLOCK_DOFS + d], value);
        return value + float(velocityRow == impulseRow) * a.regularizer[velocityRow];
    }
    for (int u = 0; u < 2; ++u)
        for (int v = 0; v < 2; ++v) {
            int s = a.meta[8 * j + u * 2], w = a.meta[8 * y + v * 2];
            if (s != w) continue;
            int n = min(a.meta[8 * j + 2 * u + 1], a.meta[8 * y + 2 * v + 1]);
#pragma clang loop unroll_count(8)
            for (int d = 0; d < n; ++d)
                value = fma(a.J[j * ROW_STRIDE + u * BLOCK_DOFS + d], a.Y[y * ROW_STRIDE + v * BLOCK_DOFS + d], value);
        }
#endif
    return value + float(velocityRow == impulseRow) * a.regularizer[velocityRow];
}

// Present per-world scratch to the same point and patch load functions as the solver.
struct SteelAdjointWorldRows {
    device float* values;
    uint base;
    device float& operator[](uint row) const { return values[row - base]; }
};

// A sticking projection on a previously loaded patch can continue carrying
// shear. An interior impulse on first impact alone does not establish sustained
// support. Check all patches against the same proposed release set.
inline void steel_keep_sticking_load(thread const SteelConstraintAdjoint& a,
                                     int parent,
                                     int key,
                                     float magnitude,
                                     float friction,
                                     float radius,
                                     const device float* initial,
                                     device float* loads,
                                     device float* keep) {
    const float roundoff = 32.f * FLT_EPSILON * radius;
    if (magnitude + roundoff >= radius || steel_friction_load(a.p, a.world, parent, key, initial, a.meta) <= 0)
        return;
    const float remaining =
        steel_friction_load(a.p, a.world, parent, key, SteelAdjointWorldRows{loads, uint(a.base)}, a.meta);
    if (friction * remaining <= magnitude + roundoff)
        steel_constraint_load_pull(a.p, a.world, parent, key, 1.f, a.meta, a.solution,
                                   SteelAdjointWorldRows{keep, uint(a.base)});
}

// Avoid sweeping a large, well-supported block. Let d be each recorded
// load above its lower bound. A row update with divisor h maps |dx| < d
// back into that box if |speed_i| + sum_{j!=i} |Kij| d_j is less than
// (h - |h - Kii|) d_i. Starting at dx = 0, no normal can then release.
inline bool steel_normals_stay_loaded(thread const SteelConstraintAdjoint& a,
                                      const device float* diag,
                                      const device float* loads,
                                      const device int* indices,
                                      const device float* speed,
                                      const threadgroup float* mobility,
                                      bool cached,
                                      int count,
                                      float tolerance) {
    if (!cached) {
        // Group sparse normals by articulation in the unused incidence buffers.
        // Entries are indexed by twice the normal index plus its block slot.
        for (int d = a.lane; d < a.dofs; d += constraintAdjointLanes)
            a.rowStarts[d] = -1;
        steel_adjoint_fence();
        if (a.lane == 0) {
            for (int j = 0; j < count; ++j) {
                for (int slot = 0; slot < 2; ++slot) {
                    int key = 8 * (a.base + indices[j]) + 2 * slot;
                    if (a.meta[key + 1] <= 0)
                        continue;
                    int root = a.meta[key] - a.dofBase;
                    a.rowIncidence[2 * j + slot] = a.rowStarts[root];
                    a.rowStarts[root] = 2 * j + slot;
                }
            }
        }
        steel_adjoint_fence();
    }

    bool interior = true;
    for (int k = a.lane; k < count; k += constraintAdjointLanes) {
        int i = indices[k];
        float h = diag[a.base + i] + a.regularizer[i];
        float d = max(0.f, loads[i] + steel_contact_pull(a.base + i, a.meta));
        float diagonal = cached ? mobility[k * count + k] : steel_adjoint_mobility<false>(a, i, i);
        float margin = (h - abs(h - diagonal)) * d;
        float bound = abs(speed[k]);
        if (cached) {
            for (int j = 0; j < count; ++j) {
                if (j == k)
                    continue;
                int row = indices[j];
                bound += abs(mobility[j * count + k]) * max(0.f, loads[row] + steel_contact_pull(a.base + row, a.meta));
            }
        } else {
            // Double-counting a neighbor shared by both blocks only loosens
            // this upper bound. Give up on dense neighborhoods.
            int budget = constraintAdjointLanes;
            for (int slot = 0; slot < 2; ++slot) {
                int key = 8 * (a.base + i) + 2 * slot;
                if (a.meta[key + 1] <= 0)
                    continue;
                int head = a.rowStarts[a.meta[key] - a.dofBase];
                for (int e = head; e >= 0 && bound < margin; e = a.rowIncidence[e]) {
                    if ((e >> 1) == k)
                        continue;
                    if (--budget < 0) {
                        bound = margin;
                        break;
                    }
                    int row = indices[e >> 1];
                    float coeff = steel_adjoint_mobility<false>(a, i, row);
                    bound += abs(coeff) * max(0.f, loads[row] + steel_contact_pull(a.base + row, a.meta));
                }
            }
        }
        interior &= margin > bound + tolerance;
    }
    steel_adjoint_fence();
    return simd_all(interior);
}

// Finite PGS can leave a separating contact with a residual positive impulse.
// Check unilateral feasibility with friction, drives and other non-normal impulses
// held at their recorded values. A closing or degenerate support keeps its branch.
// Only the normal impulse derivative uses this check. The recorded step is immutable.
inline bool steel_classify_normal_bounds(thread const SteelConstraintAdjoint& a,
                                         const device int* type,
                                         const device float* diag,
                                         const device float* bias,
                                         const device float* flags,
                                         device float* loads,
                                         device int* indices,
                                         threadgroup float* mobility,
                                         int capacity,
                                         device float* speed,
                                         device float* velocity) {
    if (a.p.velocityPass)
        return false;

    // Compact independent normals in row order. Preserve the recorded load on
    // every other contact for the friction patch checks.
    int count = 0;
    bool hasSupport = false;
    for (int base = 0; base < a.rows; base += constraintAdjointLanes) {
        int i = base + a.lane, g = a.base + i;
        bool normal = i < a.rows && type[g] == ROW_CONTACT;
        if (normal)
            loads[i] = a.solution[g];
        bool independent = normal && diag[g] > 4 * a.p.cfm;
        int slot = simd_prefix_exclusive_sum(int(independent));
        if (independent) {
            indices[count + slot] = i;
            hasSupport |= loads[i] > -steel_contact_pull(g, a.meta) + 1e-7f;
        }
        count += simd_sum(int(independent));
    }
    steel_adjoint_fence();
    if (!simd_any(hasSupport))
        return false;

    float scale = 0, residual = 0;
    for (int k = a.lane; k < count; k += constraintAdjointLanes) {
        int i = indices[k], g = a.base + i;
        float reg = (as_type<uint>(flags[g]) & CONTACT_HARD_TARGET)
                        ? 0
                        : a.p.contactRegularization * max(0.f, diag[g] - a.p.cfm);
        a.regularizer[i] = reg;
        speed[k] = steel_row_dot<1>(g, a.meta, SteelTapeRows{a.J}, a.dofBase, 0, a.scratchVelocity) + bias[g] + reg * loads[i];
        float supported = (loads[i] + steel_contact_pull(g, a.meta)) * (diag[g] + reg);
        residual = max(residual, abs(min(speed[k], supported)));
        scale = max(scale, max(abs(speed[k]), abs(supported)));
    }
    float tolerance = 32 * FLT_EPSILON * simd_max(scale);
    residual = simd_max(residual);
    steel_adjoint_fence();
    if (residual <= tolerance)
        return false;

    // Borrow the threadgroup QR workspace until assembly. Store columns
    // contiguously so one SIMD group can update all speeds for a load change.
    bool cached = count <= capacity;
    if (cached) {
        for (int k = a.lane; k < count * count; k += constraintAdjointLanes)
            mobility[k] = steel_adjoint_mobility<false>(a, indices[k % count], indices[k / count]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (count > constraintAdjointLanes
        && steel_normals_stay_loaded(a, diag, loads, indices, speed, mobility, cached, count, tolerance))
        return false;

    // Keep a small block in registers, one normal per lane. All lanes
    // participate in the broadcast, even for a partially filled group.
    constexpr int maxSweeps = 64;
    if (cached && count <= constraintAdjointLanes) {
        int k = min(a.lane, count - 1), i = indices[k], g = a.base + i;
        float lower = -steel_contact_pull(g, a.meta), h = diag[g] + a.regularizer[i];
        float x = loads[i], v = speed[k];
        for (int sweep = 0; sweep < maxSweeps && residual > tolerance; ++sweep) {
            for (int j = 0; j < count; ++j) {
                float next = max(lower, x - v / h);
                float change = simd_shuffle(next - x, ushort(j));
                if (k == j)
                    x = next;
                v = fma(mobility[j * count + k], change, v);
            }
            residual = simd_max(abs(min(v, (x - lower) * h)));
        }
        bool release = a.lane < count && residual <= tolerance && x == lower && v > tolerance;
        if (release)
            loads[i] = lower;
        steel_adjoint_fence();
        return simd_any(release && a.solution[g] > lower + 1e-7f);
    }

    if (!cached) {
        for (int d = a.lane; d < a.dofs; d += constraintAdjointLanes)
            velocity[d] = a.scratchVelocity[d];
        steel_adjoint_fence();
    }
    // The cap bounds backward work. An unresolved block retains every recorded branch.
    for (int sweep = 0; sweep < maxSweeps && residual > tolerance; ++sweep) {
        for (int j = 0; j < count; ++j) {
            int i = indices[j], g = a.base + i;
            int owner = j % constraintAdjointLanes;
            float rowSpeed = 0;
            if (!cached)
                rowSpeed = steel_row_dot<constraintAdjointLanes>(g, a.meta, SteelTapeRows{a.J}, a.dofBase, a.lane, velocity);
            float change = 0;
            if (a.lane == owner) {
                float residualSpeed = cached ? speed[j] : rowSpeed + bias[g] + a.regularizer[i] * loads[i];
                float next =
                    max(-steel_contact_pull(g, a.meta), loads[i] - residualSpeed / (diag[g] + a.regularizer[i]));
                change = next - loads[i];
                loads[i] = next;
            }
            change = simd_shuffle(change, ushort(owner));
            if (change != 0) {
                if (cached) {
                    for (int k = a.lane; k < count; k += constraintAdjointLanes)
                        speed[k] = fma(mobility[j * count + k], change, speed[k]);
                } else {
                    steel_row_add<constraintAdjointLanes>(g, change, a.meta, SteelTapeRows{a.Y}, a.dofBase, a.lane, velocity);
                    steel_adjoint_fence();
                }
            }
        }
        residual = 0;
        for (int k = a.lane; k < count; k += constraintAdjointLanes) {
            int i = indices[k], g = a.base + i;
            if (!cached)
                speed[k] =
                    steel_row_dot<1>(g, a.meta, SteelTapeRows{a.J}, a.dofBase, 0, velocity) + bias[g] + a.regularizer[i] * loads[i];
            float supported = (loads[i] + steel_contact_pull(g, a.meta)) * (diag[g] + a.regularizer[i]);
            residual = max(residual, abs(min(speed[k], supported)));
        }
        residual = simd_max(residual);
    }
    if (!cached)
        for (int d = a.lane; d < a.dofs; d += constraintAdjointLanes)
            velocity[d] = 0;
    bool released = false;
    for (int k = a.lane; k < count; k += constraintAdjointLanes) {
        int i = indices[k], g = a.base + i;
        float lower = -steel_contact_pull(g, a.meta);
        if (residual <= tolerance && loads[i] == lower && speed[k] > tolerance)
            released |= a.solution[g] > lower + 1e-7f;
        else
            loads[i] = a.solution[g];
    }
    steel_adjoint_fence();
    return simd_any(released);
}

inline float steel_adjoint_load_coefficient(thread const SteelConstraintAdjoint& a, int i, int row) {
    int g = a.base + i, load = a.loadKey(i);
    bool compressive = a.solution[a.base + row] + steel_contact_pull(a.base + row, a.meta) > 0;
    if (a.p.newtonFriction != 2 || load == 0)
        return float(compressive && a.parent[g] == row);
#if STEEL_COMPOUND_PATCH
    if (load < 0) {
        if (!compressive) return 0;
        const device int* links = a.meta + a.p.worldCount * MAX_ROWS * 8 + a.base;
        for (int r = -1 - load; r >= 0; r = links[r])
            if (r == row) return 1;
        return 0;
    }
#endif
    int bit = row - (load >> FP_LOAD_SHIFT);
    return float(bit >= 0 && bit < FP_LOAD_SHIFT && (uint(load) & (1u << uint(bit))));
}

template <bool Wide> inline void steel_direct_adjoint_fence() {
    if (Wide) threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    else simdgroup_barrier(mem_flags::mem_threadgroup);
}

template <bool Wide> inline float steel_direct_sum(float value, int lane, threadgroup float* reductions) {
    float sum = simd_sum(value);
    if (!Wide) return sum;
    if (lane % constraintAdjointLanes == 0) reductions[lane / constraintAdjointLanes] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0;
    for (int group = 0; group < overflowFactorLanes / constraintAdjointLanes; ++group) sum += reductions[group];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sum;
}

template <bool Wide> inline int steel_direct_pivot(float value, int index, int lane, int count,
                                                  threadgroup float* reductions) {
    float peak = simd_max(value);
    int pivot = simd_min(value == peak ? index : count);
    if (!Wide) return pivot;
    if (lane % constraintAdjointLanes == 0) {
        int group = lane / constraintAdjointLanes;
        reductions[2 * group] = peak;
        reductions[2 * group + 1] = pivot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = -1;
    pivot = count;
    for (int group = 0; group < overflowFactorLanes / constraintAdjointLanes; ++group) {
        float candidate = reductions[2 * group];
        int selected = int(reductions[2 * group + 1]);
        if (candidate > peak || (candidate == peak && selected < pivot)) {
            peak = candidate;
            pivot = selected;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return pivot;
}

// In threadgroup memory, lanes can reuse one drive coefficient across a column.
// In device memory, traverse rows to keep the matrix stores contiguous.
template <bool Wide, bool DriveColumns, typename Workspace>
inline float steel_assemble_constraint_adjoint(thread const SteelConstraintAdjoint& a, Workspace qr,
                                             Workspace rows, int count, int lane, threadgroup float* reductions) {
    constexpr int lanes = Wide ? overflowFactorLanes : constraintAdjointLanes;
    constexpr bool byColumn = DriveColumns && !Wide;
    float sumSquares = 0;
    for (int k = lane; k < count * count; k += lanes) {
        int row = byColumn ? k % count : k / count;
        int column = byColumn ? k / count : k % count;
        int i = int(rows[column]), j = int(rows[row]);
        const device auto& r = a.projection[i];
        int sibling = i + r.sibling;
        float value = float(i == j) * (1 - r.impulse.x) - float(j == sibling) * r.impulse.y;
        if (r.speed.x != 0) value += r.speed.x * steel_adjoint_mobility<DriveColumns>(a, i, j);
        if (r.speed.y != 0) value += r.speed.y * steel_adjoint_mobility<DriveColumns>(a, sibling, j);
        if (r.load != 0) value -= r.load * steel_adjoint_load_coefficient(a, i, j);
        qr[row * count + column] = value * a.scale[j] / a.scale[i];
        if (!byColumn) sumSquares = fma(qr[k], qr[k], sumSquares);
    }
    if (byColumn) {
        // Preserve the original row-major reduction and thus the rank threshold.
        steel_direct_adjoint_fence<Wide>();
        for (int k = lane; k < count * count; k += lanes) sumSquares = fma(qr[k], qr[k], sumSquares);
    }
    return sqrt(steel_direct_sum<Wide>(sumSquares, lane, reductions));
}

template <bool Wide, typename Workspace>
inline bool steel_direct_constraint_adjoint(thread const SteelConstraintAdjoint& a, const device float* seed,
                                            device float* adjoint, Workspace workspace, int cap, int count,
                                            int lane, threadgroup float* reductions, thread float& operatorNorm,
                                            float contactRelThreshold = 0.f, bool equilibrate = false) {
    constexpr int lanes = Wide ? overflowFactorLanes : constraintAdjointLanes;
    auto qr = workspace;
    auto rhs = qr + cap * cap;
    auto rz = rhs + cap;
    auto rows = rz + cap;
    auto permutation = rows + cap;
    auto norms = permutation + cap;
    auto referenceNorms = norms + cap;
    if (count > cap) return false;
    for (int i = lane; i < a.rows; i += lanes) adjoint[i] = 0;
    if (!count) return true;
    if (lane == 0) {
        int column = 0;
#if !STEEL_FACTOR_ROWS
        bool hasDrive = false;
#endif
        for (int i = 0; i < a.rows; ++i) {
            if (!a.active(i)) continue;
            rows[column++] = i;
#if !STEEL_FACTOR_ROWS
            hasDrive |= !a.pinchRows && a.driveEntries[i] >= 0;
#endif
        }
#if !STEEL_FACTOR_ROWS
        // Permutation storage is available until factorization starts.
        permutation[0] = float(hasDrive);
#endif
    }
    steel_direct_adjoint_fence<Wide>();

#if !STEEL_FACTOR_ROWS
    if (permutation[0] != 0)
        operatorNorm = steel_assemble_constraint_adjoint<Wide, true>(a, qr, rows, count, lane, reductions);
    else
#endif
        operatorNorm = steel_assemble_constraint_adjoint<Wide, false>(a, qr, rows, count, lane, reductions);
    // Scaling the equations changes the least-squares objective for a
    // rank-deficient system. Refine in the original units used by the
    // residual check. Only the damped and truncated solves equilibrate.
    float factorNorm = operatorNorm;
    if (equilibrate) {
        float eqSumSquares = 0;
        for (int i = lane; i < count; i += lanes) {
            float rowSq = 0;
            for (int j = 0; j < count; ++j) {
                float v = qr[i * count + j];
                rowSq = fma(v, v, rowSq);
            }
            float rowNorm = sqrt(rowSq);
            float invRow = rowNorm > 1e-20f ? (1.f / rowNorm) : 1.f;
            for (int j = 0; j < count; ++j) {
                float v = qr[i * count + j] * invRow;
                qr[i * count + j] = v;
                eqSumSquares = fma(v, v, eqSumSquares);
            }
            rhs[i] = seed[int(rows[i])] * invRow;
            permutation[i] = i;
        }
        factorNorm = sqrt(steel_direct_sum<Wide>(eqSumSquares, lane, reductions));
    } else {
        for (int i = lane; i < count; i += lanes) {
            rhs[i] = seed[int(rows[i])];
            permutation[i] = i;
        }
    }
    steel_direct_adjoint_fence<Wide>();
    for (int j = lane; j < count; j += lanes) {
        float square = 0;
        for (int i = 0; i < count; ++i) square = fma(qr[i * count + j], qr[i * count + j], square);
        norms[j] = referenceNorms[j] = rz[j] = square;
    }
    steel_direct_adjoint_fence<Wide>();

    // Column-pivoted Householder QR determines the numerical rank.
    // Under tight forward iteration budgets (contactRelThreshold > 0), factor
    // non-contact rows (drives, bilaterals, limits) at machine precision first,
    // then apply a per-column relative rank threshold to contact/friction rows.
    const float rankThreshold = float(count) * FLT_EPSILON * factorNorm;
    const bool twoPhase = contactRelThreshold > 0.f;
    bool contactPhase = false;
    int rank = 0;
    for (int k = 0; k < count; ++k) {
        int pivot = count;
        float norm = 0;
        if (!twoPhase) {
            float maxSquared = -1;
            int best = count;
            for (int j = k + lane; j < count; j += lanes) {
                float square = norms[j];
                if (square > maxSquared) {
                    maxSquared = square;
                    best = j;
                }
            }
            pivot = steel_direct_pivot<Wide>(maxSquared, best, lane, count, reductions);
            float exactSquared = 0;
            for (int i = k + lane; i < count; i += lanes) {
                float value = qr[i * count + pivot];
                exactSquared = fma(value, value, exactSquared);
            }
            norm = sqrt(steel_direct_sum<Wide>(exactSquared, lane, reductions));
            if (!(norm > rankThreshold)) break;
        } else {
            if (!contactPhase) {
                float maxSquared = -1;
                int best = count;
                for (int j = k + lane; j < count; j += lanes) {
                    int t = a.type[a.base + int(rows[int(permutation[j])])];
                    bool isContact = (t == ROW_CONTACT || t == ROW_FRICTION || t == ROW_ROLLING || t == ROW_SPIN);
                    if (isContact) continue;
                    float square = norms[j];
                    if (square > maxSquared) {
                        maxSquared = square;
                        best = j;
                    }
                }
                pivot = steel_direct_pivot<Wide>(maxSquared, best, lane, count, reductions);
                if (pivot < count) {
                    float exactSquared = 0;
                    for (int i = k + lane; i < count; i += lanes) {
                        float value = qr[i * count + pivot];
                        exactSquared = fma(value, value, exactSquared);
                    }
                    norm = sqrt(steel_direct_sum<Wide>(exactSquared, lane, reductions));
                    if (!(norm > rankThreshold)) pivot = count;
                }
                if (pivot >= count) contactPhase = true;
            }
            if (contactPhase) {
                float maxRatio = -1;
                int best = count;
                for (int j = k + lane; j < count; j += lanes) {
                    int t = a.type[a.base + int(rows[int(permutation[j])])];
                    bool isContact = (t == ROW_CONTACT || t == ROW_FRICTION || t == ROW_ROLLING || t == ROW_SPIN);
                    if (!isContact) continue;
                    float ratio = norms[j] / max(rz[j], 1e-20f);
                    if (ratio > maxRatio) {
                        maxRatio = ratio;
                        best = j;
                    }
                }
                pivot = steel_direct_pivot<Wide>(maxRatio, best, lane, count, reductions);
                if (pivot >= count) break;
                float exactSquared = 0;
                for (int i = k + lane; i < count; i += lanes) {
                    float value = qr[i * count + pivot];
                    exactSquared = fma(value, value, exactSquared);
                }
                norm = sqrt(steel_direct_sum<Wide>(exactSquared, lane, reductions));
                float colThreshold = max(rankThreshold, contactRelThreshold * sqrt(max(rz[pivot], 0.f)));
                if (!(norm > colThreshold)) break;
            }
        }
        if (k != pivot) {
            for (int i = lane; i < count; i += lanes) {
                float v = qr[i * count + k];
                qr[i * count + k] = qr[i * count + pivot];
                qr[i * count + pivot] = v;
            }
            if (lane == 0) {
                float id = permutation[k];
                permutation[k] = permutation[pivot];
                permutation[pivot] = id;
                norms[pivot] = norms[k];
                referenceNorms[pivot] = referenceNorms[k];
                float initSq = rz[k];
                rz[k] = rz[pivot];
                rz[pivot] = initSq;
            }
            steel_direct_adjoint_fence<Wide>();
        }
        float head = qr[k * count + k], diagonal = -copysign(norm, head);
        // No lane may overwrite the shared head before the others load it.
        steel_direct_adjoint_fence<Wide>();
        for (int i = k + 1 + lane; i < count; i += lanes)
            qr[i * count + k] /= head - diagonal;
        if (lane == 0) qr[k * count + k] = diagonal;
        steel_direct_adjoint_fence<Wide>();
        float tau = (diagonal - head) / diagonal;
        for (int j = k + 1 + lane; j <= count; j += lanes) {
            bool isRHS = j == count;
            auto vector = isRHS ? rhs : qr + j;
            int stride = isRHS ? 1 : count;
            // Unroll short inner loops to expose independent loads while keeping
            // the FMA order used for pivot selection and rank decisions.
            float dot = vector[k * stride];
#pragma clang loop unroll_count(8)
            for (int i = k + 1; i < count; ++i) dot = fma(qr[i * count + k], vector[i * stride], dot);
            dot *= tau;
            vector[k * stride] -= dot;
#pragma clang loop unroll_count(8)
            for (int i = k + 1; i < count; ++i)
                vector[i * stride] = fma(-dot, qr[i * count + k], vector[i * stride]);
            if (!isRHS) {
                // The reflector preserves the norm. Removing its first entry
                // gives the next tail norm, except near subtractive cancellation.
                float square = max(fma(-vector[k * stride], vector[k * stride], norms[j]), 0.f);
                if (square <= sqrt(FLT_EPSILON) * referenceNorms[j]) {
                    square = 0;
#pragma clang loop unroll_count(8)
                    for (int i = k + 1; i < count; ++i) square = fma(vector[i * stride], vector[i * stride], square);
                    referenceNorms[j] = square;
                }
                norms[j] = square;
            }
        }
        steel_direct_adjoint_fence<Wide>();
        rank++;
    }

    // Complete the orthogonal factorization from the right. This gives the
    // minimum-norm solution instead of arbitrarily zeroing dependent columns.
    if (rank < count) {
        for (int k = rank - 1; k >= 0; --k) {
            auto row = qr + k * count;
            float head = row[k];
            float tail = 0;
            for (int j = rank + lane; j < count; j += lanes) tail = fma(row[j], row[j], tail);
            tail = steel_direct_sum<Wide>(tail, lane, reductions);
            if (tail == 0) {
                if (lane == 0) rz[k] = 0;
                continue;
            }
            float diagonal = -copysign(sqrt(head * head + tail), head), tau = (diagonal - head) / diagonal;
            if (lane == 0) {
                rz[k] = tau;
                row[k] = diagonal;
            }
            for (int j = rank + lane; j < count; j += lanes) row[j] /= head - diagonal;
            steel_direct_adjoint_fence<Wide>();
            for (int i = lane; i < k; i += lanes) {
                auto upper = qr + i * count;
                float dot = upper[k];
                for (int j = rank; j < count; ++j) dot = fma(row[j], upper[j], dot);
                dot *= tau;
                upper[k] -= dot;
                for (int j = rank; j < count; ++j)
                    upper[j] = fma(-dot, row[j], upper[j]);
            }
            steel_direct_adjoint_fence<Wide>();
        }
    }
    for (int i = rank + lane; i < count; i += lanes) rhs[i] = 0;
    if (lane == 0) {
        for (int k = rank - 1; k >= 0; --k) {
            float value = rhs[k];
#pragma clang loop unroll_count(8)
            for (int j = k + 1; j < rank; ++j) value = fma(-qr[k * count + j], rhs[j], value);
            rhs[k] = value / qr[k * count + k];
        }
    }
    steel_direct_adjoint_fence<Wide>();
    if (rank < count) {
        for (int k = 0; k < rank; ++k) {
            if (rz[k] == 0) continue;
            float dot = lane == 0 ? rhs[k] : 0;
            for (int j = rank + lane; j < count; j += lanes)
                dot = fma(qr[k * count + j], rhs[j], dot);
            dot = steel_direct_sum<Wide>(dot, lane, reductions) * rz[k];
            if (lane == 0) rhs[k] -= dot;
            for (int j = rank + lane; j < count; j += lanes)
                rhs[j] = fma(-dot, qr[k * count + j], rhs[j]);
            steel_direct_adjoint_fence<Wide>();
        }
    }
    for (int i = lane; i < count; i += lanes)
        adjoint[int(rows[int(permutation[i])])] = rhs[i];
    steel_adjoint_fence();
    return true;
}

template <bool Wide> inline bool steel_check_direct_adjoint(thread const SteelConstraintAdjoint& A, const device float* seed,
                                       const device float* adjoint, device float* scratch, device float* physical,
                                       float operatorNorm) {
    if (!(operatorNorm > 0)) return operatorNorm == 0;
    A.transpose<Wide>(adjoint, scratch, physical);
    for (int i = A.lane; i < A.rows; i += steel_adjoint_lanes<Wide>()) scratch[i] = seed[i] - scratch[i];
    float residualSquared = steel_constraint_dot<Wide>(A.rows, scratch, scratch, A.lane);
    float seedSquared = steel_constraint_dot<Wide>(A.rows, seed, seed, A.lane);
    float relative = max(1e-5f, float(A.rows) * FLT_EPSILON);
    float threshold = relative * relative * seedSquared;
    if (residualSquared <= threshold) return true;
    A.forward<Wide>(scratch, scratch + A.rows, scratch + 2 * A.rows);
    return steel_constraint_dot<Wide>(A.rows, scratch + A.rows, scratch + A.rows, A.lane)
        <= threshold * operatorNorm * operatorNorm;
}

template <bool Wide, typename Workspace>
inline bool steel_refine_constraint_adjoint(thread const SteelConstraintAdjoint& A, const device float* seed,
                                           device float* z, device float* basis, device float* physical,
                                           Workspace qr, int capacity, int count, int lane,
                                           threadgroup float* reductions, thread float& operatorNorm) {
    device float* correction = basis + 3 * MAX_ROWS;
    device float* defect = basis + 4 * MAX_ROWS;
    for (int attempt = 0; ; ++attempt) {
        if (steel_check_direct_adjoint<Wide>(A, seed, z, basis, physical, operatorNorm)) return true;
        if (attempt == 3) return false;
        A.transpose<Wide>(z, basis, physical);
        for (int i = lane; i < A.rows; i += steel_adjoint_lanes<Wide>()) defect[i] = seed[i] - basis[i];
        steel_adjoint_fence<Wide>();
        steel_direct_constraint_adjoint<Wide>(A, defect, correction, qr, capacity, count, lane, reductions, operatorNorm);
        for (int i = lane; i < A.rows; i += steel_adjoint_lanes<Wide>()) z[i] += correction[i];
        steel_adjoint_fence<Wide>();
    }
}

// False in ordinary pullbacks so Metal eliminates the optional binding and reductions.
constant bool steel_collect_residuals [[function_constant(1)]];

kernel void steel_pull_constraint_solution(constant Params& p [[buffer(0)]],
                                           const device int* meta [[buffer(1)]],
                                           const device int* counts [[buffer(2)]],
                                           const device float* J [[buffer(3)]],
                                           const device float* Y [[buffer(4)]],
                                           const device float* diag [[buffer(5)]],
                                           const device int* type [[buffer(6)]],
                                           const device int* parent [[buffer(7)]],
                                           const device float* mu [[buffer(8)]],
                                           const device float* bounds [[buffer(9)]],
                                           const device float* flags [[buffer(10)]],
                                           const device float* closure [[buffer(11)]],
                                           const device float* L [[buffer(12)]],
                                           const device float* initial [[buffer(13)]],
                                           const device float* solution [[buffer(14)]],
                                           const device float* bias [[buffer(15)]],
                                           const device float* endSpeed [[buffer(16)]],
                                           const device int* dofArt [[buffer(17)]],
                                           const device int* artWidth [[buffer(18)]],
                                           const device int* factorOffsets [[buffer(19)]],
                                           device float* velocityBar [[buffer(20)]],
                                           device float* impulseBar [[buffer(21)]],
                                           device float* rhsBar [[buffer(22)]],
                                           device float* incomingBar [[buffer(23)]],
                                           device int* status [[buffer(24)]],
                                           device float* scratch [[buffer(25)]],
                                           device float* responseBar [[buffer(26)]],
                                           device float* jacobianBar [[buffer(27)]],
                                           constant uint4& options [[buffer(28)]],
                                           const device float* incidentSpeed [[buffer(29)]],
                                           device float4* diagnostics [[buffer(30), function_constant(steel_collect_residuals)]],
                                           threadgroup float* direct [[threadgroup(0)]],
                                           uint id [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_threadgroup]]) {
    threadgroup float reductions[2 * overflowFactorLanes / constraintAdjointLanes];
    threadgroup int activeCount;
    const bool preparesRows = lane < constraintAdjointLanes;
    const int world = id % p.worldCount, seed = id / p.worldCount;
    const int n = p.dofCount / p.worldCount, m = counts[world], base = world * MAX_ROWS, dofBase = world * n;
    const int seedBase = seed * p.worldCount * MAX_ROWS + base;
    device float* vbar = velocityBar + seed * p.dofCount + dofBase;
    device float* impulses = impulseBar + seedBase;
    device float* rhs = rhsBar + seedBase;
    // The low two bits select geometry derivatives. The remaining bits
    // select a single block of the final position correction, or zero for PGS.
    const int group = int(options.x >> 2);
    const device int2* plan = reinterpret_cast<const device int2*>(closure);
    if (group && group > plan[world].x) return;
    if (group && plan[world].y) {
        if (lane == 0) status[id] = -3;
        return;
    }
    const device int2* pinchRows = group ? plan + p.worldCount + base : nullptr;
    device float* blockSpeed = incomingBar + seed * p.dofCount + dofBase;
    if (preparesRows) {
        for (int d = int(lane); d < n; d += constraintAdjointLanes) incomingBar[seed * p.dofCount + dofBase + d] = 0;
        if (!group) for (int i = int(lane); i < m; i += constraintAdjointLanes) rhs[i] = 0;
    }
    if (status[id] || m == 0 || (p.velocityPass == 2 && counts[2 * p.worldCount + world] == 0)
        || (p.positionPhase == 2 && counts[3 * p.worldCount + world] == 0))
        return;
    int iterations = p.velocityPass
        ? max(p.velocityIterations, counts[2 * p.worldCount + world] != 0 ? p.iterations : 0u) : p.iterations;
    if (iterations == 0) return;

    // Each seed owns one contiguous, aligned projection table and spare dense storage.
    const int sparseWords = (26 * MAX_ROWS + 3 * n + 4) & ~3;
    const int directCapacity = int(options.y), overflowCapacity = int(options.z);
    const float contactImplicitReg = as_type<float>(options.w);
    const int denseWords = (overflowCapacity * (overflowCapacity + 6) + 3) & ~3;
    const int wordsPerWorld = sparseWords + denseWords;
    scratch += seed * p.worldCount * wordsPerWorld;
    device auto* projection = reinterpret_cast<device SteelConstraintProjection*>(scratch) + world * MAX_ROWS;
    device float* work = scratch + 12 * MAX_ROWS * p.worldCount + world * (14 * MAX_ROWS + 3 * n + 1);
    device float* regularizer = work;
    device float* residual = work + MAX_ROWS;
    device float* z = work + 2 * MAX_ROWS;
    device float* scale = work + 3 * MAX_ROWS;
    device float* physical = work + 4 * MAX_ROWS;
    device float* basis = work + 5 * MAX_ROWS;
    device float* activeSeed = work + 10 * MAX_ROWS;
    device float* rowBar = work + 11 * MAX_ROWS;
    device int* incidence = reinterpret_cast<device int*>(work + 12 * MAX_ROWS);
    device float* scratchVelocity = work + 14 * MAX_ROWS;
    device int* roots = reinterpret_cast<device int*>(scratchVelocity + n);
    device int* starts = roots + n;
    // The RHS output is first written after the adjoint solve. Reuse its
    // row slots for the drive coordinates during assembly and residual checks.
    device int* driveEntries = reinterpret_cast<device int*>(rhs);
    SteelConstraintAdjoint A{p, world, m, base, dofBase, n, int(lane), meta, parent, type, J, Y, solution,
                             projection, regularizer, scale, scratchVelocity, rowBar, roots, starts, incidence, driveEntries, pinchRows};
    if (preparesRows) {
        for (int i = int(lane); i < m; i += constraintAdjointLanes) {
            scale[i] = rsqrt(max(diag[base + i], p.cfm));
#if !STEEL_FACTOR_ROWS
            if (!group) driveEntries[i] = type[base + i] == ROW_DRIVE ? A.singleDriveEntry(i) : -1;
#endif
        }
        if (group) {
            // Blocks have disjoint impulse rows but can move shared DOFs.
            // Undo later blocks' deltas to recover this block's endpoint.
            for (int d = int(lane); d < n; d += constraintAdjointLanes) {
                float v = endSpeed[dofBase + d];
                if (group < plan[world].x) {
                    for (int i = 0; i < m; ++i) {
                        if (pinchRows[i].x <= group) continue;
                        int g = base + i;
                        for (int slot = 0; slot < 2; ++slot) {
                            int k = 8 * g + 2 * slot, j = dofBase + d - meta[k];
                            if (j >= 0 && j < meta[k + 1])
                                v -= Y[g * ROW_STRIDE + slot * BLOCK_DOFS + j] * (solution[g] - initial[g]);
                        }
                    }
                }
                blockSpeed[d] = scratchVelocity[d] = v;
            }
        } else if (lane == 0) {
            for (int d = 0; d < n; ++d) scratchVelocity[d] = endSpeed[dofBase + d];
#if STEEL_FACTOR_ROWS
            steel_factor_velocity<1>(true, scratchVelocity, dofBase, n, 0, dofArt, dofArt, artWidth, factorOffsets, L);
#endif
        }
        steel_adjoint_fence();
        // These solve buffers are idle until the projections are complete. The sparse
        // path restores the zero incoming cotangent before it returns.
        bool released = !group && steel_classify_normal_bounds(A, type, diag, bias, flags, physical,
                                                     reinterpret_cast<device int*>(activeSeed), direct, directCapacity,
                                                     rowBar, incomingBar + seed * p.dofCount + dofBase);
        if (released) {
            for (int i = int(lane); i < m; i += constraintAdjointLanes)
                z[i] = 0;
            steel_adjoint_fence();
        }
        // Evaluate the endpoint row speeds across lanes. The subsequent patch
        // decisions share normal loads and stay ordered. The residual buffer is
        // free until the post-projection fence, even in the overflow path.
        device float* rowSpeed = residual;
        for (int i = int(lane); i < m; i += constraintAdjointLanes) {
            int g = base + i, t = type[g];
            bool needed =
                t == ROW_FRICTION || t == ROW_ROLLING || t == ROW_SPIN || (steel_collect_residuals && t == ROW_CONTACT);
#if STEEL_DRIVE_VELOCITY_LIMITS
            needed |= t == ROW_DRIVE && p.fuseVelocityLimits && p.clampsDrivenVelocities;
#endif
            if (needed)
                rowSpeed[i] = steel_row_dot<1>(g, meta, SteelTapeRows{J}, dofBase, 0, scratchVelocity);
        }
        steel_adjoint_fence();
        if (lane == 0) {
            float3 peak = 0;
            for (int i = 0; i < m; ++i) {
                const int g = base + i, t = type[g];
                if (group) {
                    // Pinch APG projects positive normal impulses, then joint
                    // tangent disks. Its RHS includes the tangential targets
                    // even on a sliding branch. Nonmembers pass through unchanged.
                    projection[i] = {};
                    regularizer[i] = 0;
                    if (pinchRows[i].x != group) continue;
                    if (t == ROW_CONTACT) {
                        float reg = (as_type<uint>(flags[g]) & CONTACT_HARD_TARGET)
                            ? 0.f : p.contactRegularization * max(0.f, diag[g] - p.cfm);
                        regularizer[i] = reg + contactImplicitReg * diag[g];
                        float h = 1.f / max(diag[g] + reg, FLT_MIN);
                        if (solution[g] > 0) {
                            projection[i].impulse.x = 1;
                            projection[i].speed.x = h;
                            projection[i].usesRHS = true;
                        }
                        if (steel_collect_residuals) {
                            float r = rowSpeed[i] + bias[g] + reg * solution[g];
                            peak.x = max(peak.x, abs(min(r, solution[g] / h)));
                        }
                        continue;
                    }
                    float load = steel_friction_load(p, world, parent[g], A.loadKey(i), solution, meta);
                    float friction = p.frictionEnabled ? max(mu[g], 0.f) : 0.f;
                    float radius = friction * load;
                    float h = 2.f / max(diag[g] + diag[g + 1], FLT_MIN);
                    float2 x(solution[g], solution[g + 1]);
                    float2 speed = float2(rowSpeed[i], rowSpeed[i + 1]) + float2(bias[g], bias[g + 1]);
                    if (steel_collect_residuals) {
                        float2 trial = x - h * speed;
                        float2 projected = trial * min(1.f, radius / max(length(trial), FLT_MIN));
                        peak.y = max(peak.y, length(x - projected) / h);
                    }
                    float2x2 slope = float2x2(radius > 0 ? 1.f : 0.f);
                    float2 loadSlope = 0;
                    bool sliding = radius > 0 && length(x) >= .999f * radius && length(x) > 1e-7f;
                    if (sliding) {
                        float2 u = normalize(x);
                        float mag = radius + h * abs(dot(speed, u)) + contactImplicitReg * radius;
                        slope = (radius / mag) * (float2x2(1.f) - float2x2(u.x * u, u.y * u));
                        loadSlope = friction * u;
                    }
                    for (int axis = 0; axis < 2; ++axis) {
                        float2 pair = axis == 0 ? slope[0] : slope[1].yx;
                        projection[i + axis] = {pair, h * pair, float2(0), loadSlope[axis],
                                                axis == 0 ? 1 : -1, float3(0), true, false};
                        regularizer[i + axis] = sliding ? 0.f : contactImplicitReg * diag[g + axis];
                    }
                    ++i;
                    continue;
                }
                const bool closureRow = steel_closure_row(t);
                bool independent = diag[g] > p.cfm * 4;
                if (closureRow) {
                    int end = parent[g], start = i;
                    while (start > 0 && steel_closure_row(type[base + start - 1]) && parent[base + start - 1] == end)
                        --start;
                    int axis = i - start, block = meta[8 * (base + start) + 5];
                    independent = closure[36 * block + (end - start + 1) * axis] > 0;
                }
                bool frictionActive = p.velocityPass || uint(iterations) > p.frictionStart;
                bool enabled = independent && !(p.velocityPass && t == ROW_DRIVE);
                if (t == ROW_FRICTION || t == ROW_ROLLING || t == ROW_SPIN)
                    enabled &= frictionActive;
                float reg = closureRow || t == ROW_DRIVE ? mu[g] : 0;
                if (t == ROW_CONTACT && !p.velocityPass && !(as_type<uint>(flags[g]) & CONTACT_HARD_TARGET))
                    reg = p.contactRegularization * max(0.f, diag[g] - p.cfm);
#if STEEL_DRIVE_VELOCITY_LIMITS
                if (t == ROW_DRIVE && p.fuseVelocityLimits && p.clampsDrivenVelocities) {
                    float limit = as_type<float>(meta[g * 8 + 5]);
                    float response = as_type<float>(meta[g * 8 + 6]);
                    if (limit > 0 && isfinite(limit) && response > 0) {
                        float solved = rowSpeed[i];
                        float demand = solved + bias[g] + reg * solution[g];
                        float tolerance = 32.f * FLT_EPSILON * limit;
                        bool clamped = abs(abs(solved) - limit) <= tolerance && demand * solved < 0;
                        if (clamped) {
                            // The motor and the speed bound act through the same response
                            // column. Their combined impulse enforces the hard speed row.
                            projection[i] = {float2(1, 0), float2(1.f / response, 0), float2(0), 0, 0,
                                             float3(0), false, false};
                            regularizer[i] = 0;
                            continue;
                        }
                    }
                }
#endif
                // Optional backward-only Tikhonov regularization on contact/friction rows (matching
                // Newton PR #5's implicit_regularization): smoothly damps redundant/ill-conditioned
                // multi-contact modes without disturbing drives, bilaterals, or limits.
                const bool isContactOrFriction = (t == ROW_CONTACT || t == ROW_FRICTION || t == ROW_ROLLING || t == ROW_SPIN);
                float backwardReg = (enabled && isContactOrFriction && contactImplicitReg > 0.f)
                    ? contactImplicitReg * max(0.f, diag[g]) : 0.f;
                regularizer[i] = reg + backwardReg;
                float h = enabled ? 1.f / max(diag[g] + (t == ROW_CONTACT ? reg : 0.f), FLT_MIN) : 0;
                if (steel_collect_residuals && enabled && t == ROW_CONTACT) {
                    float speed = rowSpeed[i] + bias[g] + reg * solution[g];
                    float distance = solution[g] + steel_contact_pull(g, meta);
                    peak.x = max(peak.x, abs(min(speed, distance / h)));
                }
                SteelConstraintProjection local = {};
                local.impulse.x = 1;
                local.usesRHS = true;
                if (t == ROW_CONTACT || t == ROW_JOINT_LIMIT || t == ROW_VELOCITY_LIMIT) {
                    float lower = t == ROW_CONTACT ? -steel_contact_pull(g, meta) : 0;
                    local.impulse.x = solution[g] > lower + (t == ROW_CONTACT ? 1e-7f : 0.f);
                } else if (t == ROW_DRIVE || t == ROW_JOINT_FRICTION) {
                    local.impulse.x = abs(solution[g]) < bounds[g];
                } else if (t == ROW_FRICTION || t == ROW_ROLLING || t == ROW_SPIN) {
                    const int parentRow = parent[g], loadKey = meta[8 * g + 5];
                    float load = steel_friction_load(p, world, parentRow, loadKey, solution, meta);
                    float friction = mu[g], radius = friction * load;
                    bool paired = frictionActive && steel_tangent_pair(g, base, m, type, parent, diag, meta);
                    if (paired) {
                        h = 2.f / (diag[g] + diag[g + 1]);
                        float2 x(solution[g], solution[g + 1]);
                        float2 speed(rowSpeed[i], rowSpeed[i + 1]);
                        float2 target(bias[g], bias[g + 1]);
                        if (as_type<uint>(flags[g + 1]) & CONTACT_STARTED_SLIDING) {
                            int incident = p.worldCount * MAX_ROWS + base + parentRow;
                            float2 start(flags[incident], flags[incident + 1]);
                            float2x2 K(float2(diag[g], flags[g]), float2(flags[g], diag[g + 1]));
                            // The physical velocity excludes any static-anchor bias.
                            bool usesRHS = false;
#if STEEL_HAS_KINEMATIC_ROTATION
                            usesRHS = true;
                            speed += target;
#endif
                            float2 free = speed - K * x, predicted;
                            bool sticks;
                            const float staticMu = max(bounds[g], friction);
                            if (steel_friction_disk_event(diag[g], diag[g + 1], flags[g], free, start, load,
                                                          friction, staticMu, predicted, sticks)) {
                                if (steel_collect_residuals && enabled) {
                                    int component = t == ROW_ROLLING ? 2 : 1;
                                    peak[component] = max(peak[component], length(x - predicted) / h);
                                }
                                if (released && sticks && enabled)
                                    steel_keep_sticking_load(A, parentRow, loadKey, length(x), staticMu,
                                                             staticMu * load, initial, physical, z);
                                float fraction;
                                float2 change = free - start - K * (load * friction * normalize(start));
                                steel_friction_stop_fraction(float3(start, 0), float3(change, 0), fraction);
                                for (int axis = 0; axis < 2; ++axis)
                                    projection[i + axis] = steel_stop_projection(K, free, start, x, load, friction,
                                                                                staticMu, fraction, sticks, axis, usesRHS);
                                regularizer[i + 1] = 0;
                                ++i;
                                continue;
                            }
#if STEEL_HAS_KINEMATIC_ROTATION
                            speed -= target;
#endif
                        }
                        float2 trial = x - h * (speed + target);
                        float magnitude = length(trial);
                        float impulseMag = length(x);
                        // The impulse identifies the active disk when static friction exceeds dynamic friction.
                        if (bounds[g] > friction && impulseMag > radius * (1.f + 1e-5f)) {
                            friction = bounds[g];
                            radius = friction * load;
                        }
                        if (steel_collect_residuals && enabled) {
                            float2 projected = magnitude > radius ? trial * (radius / magnitude) : trial;
                            int component = t == ROW_ROLLING ? 2 : 1;
                            peak[component] = max(peak[component], length(x - projected) / h);
                        }
                        // Classify sliding from the solved impulse so underconverged residuals do not
                        // corrupt the cone tangent or inject static-anchor bias into sliding rows.
                        bool isSliding = radius > 0 && impulseMag >= 0.999f * radius && impulseMag > 1e-7f;
                        float2x2 slope = float2x2(radius > 0 ? 1.f : 0.f);
                        float2 loadSlope = 0;
                        if (isSliding) {
                            float2 u = x / impulseMag;
                            float slipSpeed = abs(dot(speed, u));
                            float effMag = max(radius, radius + h * slipSpeed + contactImplicitReg * radius);
                            slope = (radius / effMag) * float2x2(float2(1 - u.x * u.x, -u.x * u.y),
                                                                 float2(-u.x * u.y, 1 - u.y * u.y));
                            loadSlope = friction * u;
                        }
                        for (int axis = 0; axis < 2; ++axis) {
                            float2 pair = axis == 0 ? slope[0] : slope[1].yx;
                            projection[i + axis] = {pair, h * pair, float2(0), loadSlope[axis],
                                                   axis == 0 ? 1 : -1, float3(0), !isSliding, false};
                        }
                        if (released && !isSliding && enabled)
                            steel_keep_sticking_load(A, parentRow, loadKey, impulseMag, friction, radius, initial,
                                                     physical, z);
                        if (isSliding) {
                            regularizer[i] = 0;
                            regularizer[i + 1] = 0;
                        } else {
                            regularizer[i + 1] = enabled ? contactImplicitReg * max(0.f, diag[g + 1]) : 0.f;
                        }
                        ++i;
                        continue;
                    }
                    if (steel_collect_residuals && enabled) {
                        float speed = rowSpeed[i] + bias[g];
                        float projected = clamp(solution[g] - h * speed, -radius, radius);
                        int component = t == ROW_FRICTION ? 1 : 2;
                        peak[component] = max(peak[component], abs(solution[g] - projected) / h);
                    }
                    bool scalarSliding = radius > 1e-7f && abs(solution[g]) >= 0.999f * radius;
                    local.impulse.x = radius > 0 && !scalarSliding;
                    if (released && enabled && local.impulse.x != 0)
                        steel_keep_sticking_load(A, parentRow, loadKey, abs(solution[g]), friction, radius, initial,
                                                 physical, z);
                    local.usesRHS = !scalarSliding;
                    if (scalarSliding) local.load = sign(solution[g]) * friction;
                }
                if (enabled) {
                    local.speed.x = h * local.impulse.x;
                } else {
                    local = {};
                    local.held = true;
                }
                projection[i] = local;
            }
            // Defer release until every friction patch has marked its required supports in z.
            // Preserve the tangent response of sliding impulses applied by the recorded step.
            if (released) {
                for (int i = 0; i < m; ++i) {
                    int g = base + i;
                    if (type[g] != ROW_CONTACT || z[i] != 0 || physical[i] == solution[g])
                        continue;
                    projection[i].impulse.x = 0;
                    projection[i].speed.x = 0;
                }
            }
            if (steel_collect_residuals) diagnostics[id].xyz = max(diagnostics[id].xyz, peak);
            A.prepareIncidence(dofArt, artWidth);
            steel_constraint_factor_covector(true, dofBase, n, vbar, dofArt, artWidth, factorOffsets, L);
        }
        steel_adjoint_fence();
        for (int i = int(lane); i < m; i += constraintAdjointLanes) {
            residual[i] = scale[i] * (impulses[i] + steel_row_dot<1>(base + i, meta, SteelTapeRows{Y}, dofBase, 0, vbar));
            activeSeed[i] = A.active(i) ? residual[i] : 0;
        }
        float activeSeedSquared = steel_constraint_dot(m, activeSeed, activeSeed, lane);
        if (lane == 0) {
            activeCount = 0;
            if (activeSeedSquared != 0)
                for (int i = 0; i < m; ++i) activeCount += int(A.active(i));
        }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    float operatorNorm = 0;
    const float contactRelThreshold = group || contactImplicitReg > 0.f ? 0.f : (iterations <= 6 ? 2e-2f : 0.f);
    const bool skipRefinement = contactRelThreshold > 0.f || contactImplicitReg > 0.f;
    bool factorized = false, converged = false;
    if (activeCount > directCapacity && activeCount <= overflowCapacity) {
        device float* overflow = scratch + p.worldCount * sparseWords + world * denseWords;
        factorized = steel_direct_constraint_adjoint<true>(
            A, activeSeed, z, overflow, overflowCapacity, activeCount, lane, reductions, operatorNorm, contactRelThreshold, skipRefinement);
        if (factorized) converged = skipRefinement ? true : steel_refine_constraint_adjoint<true>(
            A, activeSeed, z, basis, physical, overflow, overflowCapacity, activeCount, lane, reductions, operatorNorm);
        threadgroup_barrier(mem_flags::mem_device);
    }
    // The overflow dispatch already has four SIMD groups. Use them all for
    // the matrix-free products when the active matrix exceeds the QR workspace.
    bool usedRoundoff = false;
    const bool usedWideIteration = overflowCapacity && activeCount > overflowCapacity;
    if (usedWideIteration && !steel_solve_constraint_adjoint<true>(A, activeCount, activeSeed, z, basis, physical, usedRoundoff)) {
        if (lane == 0) status[id] = -2;
        return;
    }
    if (!preparesRows) return;
    if (activeCount <= directCapacity) {
        factorized = steel_direct_constraint_adjoint<false>(
            A, activeSeed, z, direct, directCapacity, activeCount, lane, reductions, operatorNorm, contactRelThreshold, skipRefinement);
        if (factorized) converged = skipRefinement ? true : steel_refine_constraint_adjoint<false>(
            A, activeSeed, z, basis, physical, direct, directCapacity, activeCount, lane, reductions, operatorNorm);
    }
    converged |= usedWideIteration;
    if (!converged && factorized && isfinite(operatorNorm) && operatorNorm > 0) {
        // After refinement, account for cancellation in A^T z. The residual
        // still has to be consistent with machine precision in the operator.
        A.transpose(z, basis, physical);
        for (int i = int(lane); i < m; i += constraintAdjointLanes)
            basis[i] = activeSeed[i] - basis[i];
        const float err = sqrt(steel_constraint_dot(m, basis, basis, lane));
        const float normZ = sqrt(steel_constraint_dot(m, z, z, lane));
        const float normB = sqrt(steel_constraint_dot(m, activeSeed, activeSeed, lane));
        const float roundoff = 2.f * FLT_EPSILON * operatorNorm * normZ;
        converged = isfinite(err) && isfinite(roundoff)
            && err <= max(1e-5f, float(m) * FLT_EPSILON) * normB + roundoff;
        if (!converged && isfinite(err) && isfinite(roundoff)) {
            A.forward(basis, basis + MAX_ROWS, basis + 2 * MAX_ROWS);
            float normalErr = sqrt(steel_constraint_dot(m, basis + MAX_ROWS, basis + MAX_ROWS, lane));
            converged = isfinite(normalErr) && normalErr / operatorNorm <=
                max(1e-5f, float(m) * FLT_EPSILON) * normB + roundoff;
        }
        usedRoundoff = converged;
    }
    if (!converged && !steel_solve_constraint_adjoint(A, activeCount, activeSeed, z, basis, physical, usedRoundoff)) {
        // Automatic damped QR fallback for ill-conditioned multi-contact systems (instead of
        // aborting the whole batch with status -2).
        if (activeCount <= directCapacity && contactImplicitReg == 0.f) {
            const float fallbackReg = 1e-2f;
            for (int i = int(lane); i < m; i += constraintAdjointLanes) {
                const int g = base + i, t = type[g];
                const bool isCF = (t == ROW_CONTACT || t == ROW_FRICTION || t == ROW_ROLLING || t == ROW_SPIN);
                if (isCF && A.active(i) && projection[i].usesRHS && (!group || pinchRows[i].x == group)) {
                    regularizer[i] += fallbackReg * max(0.f, diag[g]);
                }
            }
            steel_adjoint_fence();
            if (steel_direct_constraint_adjoint<false>(
                    A, activeSeed, z, direct, directCapacity, activeCount, lane, reductions, operatorNorm, 0.f, true)) {
                converged = true;
                usedRoundoff = true;
            }
        }
        if (!converged) {
            if (lane == 0) status[id] = -2;
            return;
        }
    }
    // Rows with a constant projection contribute one identity row. Recover
    // their adjoints after solving the smaller active system.
    steel_adjoint_fence();
    A.transpose(z, basis, physical, false);
    if (steel_collect_residuals) {
        float error2 = 0, seed2 = 0;
        for (int i = int(lane); i < m; i += constraintAdjointLanes) {
            if (!A.active(i)) continue;
            float error = basis[i] - activeSeed[i];
            error2 = fma(error, error, error2);
            seed2 = fma(activeSeed[i], activeSeed[i], seed2);
        }
        error2 = simd_sum(error2);
        seed2 = simd_sum(seed2);
        if (lane == 0 && seed2 > 0) {
            float prior = diagnostics[id].w;
            float peakError = max(abs(prior), sqrt(error2 / seed2));
            diagnostics[id].w = copysign(peakError, usedRoundoff ? -1.f : prior);
        }
    }
    for (int i = int(lane); i < m; i += constraintAdjointLanes)
        z[i] = (A.active(i) ? z[i] : residual[i] - basis[i]) / scale[i];
    steel_adjoint_fence();
    device float* prior = incomingBar + seed * p.dofCount + dofBase;
    for (int i = int(lane); i < m; i += constraintAdjointLanes) {
        float speedBar = -A.residualBar(i, z);
        if (!group || pinchRows[i].x == group) rhs[i] = projection[i].usesRHS ? speedBar : 0;
        rowBar[i] = speedBar;
        physical[i] = A.incidentBar(i, z);
    }
    steel_adjoint_fence();
    A.gather(J, rowBar, vbar, true);
    if (!group) A.gather(J, physical, prior);
    const uint geometry = options.x & 3u;
    const bool appliesInitial = !group && !p.velocityPass && !p.positionPhase;
    for (int i = int(lane); i < m; i += constraintAdjointLanes) {
        const int g = base + i, t = type[g];
        if (group && pinchRows[i].x != group) continue;
        impulses[i] = projection[i].held ? z[i] : 0;
        if (!appliesInitial)
            impulses[i] -= steel_row_dot<1>(g, meta, SteelTapeRows{Y}, dofBase, 0, vbar);
        if (!geometry) continue;
        float delta = solution[g] - (appliesInitial ? 0.f : initial[g]);
        float diagonal = 0;
        if (t == ROW_CONTACT && !p.velocityPass && !(as_type<uint>(flags[g]) & CONTACT_HARD_TARGET) && p.contactRegularization > 0)
            diagonal = rhs[i] * solution[g] * p.contactRegularization;
        if (t == ROW_BILATERAL) {
            float raw = max(0.f, diag[g] - mu[g] - p.cfm), den = p.closureSingularDiag + raw;
            if (raw > 0 && den > 0)
                diagonal = rhs[i] * solution[g] * (p.closureCompliance
                    - (p.closureComplianceSoft / (p.dt * p.dt)) * p.closureSingularDiag / (den * den));
        }
        float3 metric = float3(projection[i].metric) * z[i];
        int sibling = projection[i].sibling;
        float crossMetric = 0;
        if (sibling) {
            metric += float3(projection[i + sibling].metric) * z[i + sibling];
            diagonal += metric[sibling < 0];
            crossMetric = metric.z;
        }
        for (int side = 0; side < 2; ++side) {
            int start = meta[8 * g + side * 2] - dofBase, width = meta[8 * g + side * 2 + 1];
            for (int d = 0; d < width; ++d) {
                int k = side * BLOCK_DOFS + d, entry = (seedBase + i) * ROW_STRIDE + k;
                responseBar[entry] += delta * vbar[start + d] + diagonal * J[g * ROW_STRIDE + k];
                if (sibling > 0)
                    responseBar[entry] += crossMetric * J[(g + 1) * ROW_STRIDE + k];
                if (geometry == 3) {
                    float v = group ? blockSpeed[start + d] : endSpeed[dofBase + start + d];
                    jacobianBar[entry] += -A.residualBar(i, z) * v
                        + A.incidentBar(i, z) * incidentSpeed[dofBase + start + d] + diagonal * Y[g * ROW_STRIDE + k];
                    if (sibling < 0)
                        jacobianBar[entry] += crossMetric * Y[(g - 1) * ROW_STRIDE + k];
                }
            }
        }
    }
    steel_adjoint_fence();
    if (lane == 0) {
        steel_constraint_factor_covector(false, dofBase, n, vbar, dofArt, artWidth, factorOffsets, L);
        steel_constraint_factor_covector(false, dofBase, n, prior, dofArt, artWidth, factorOffsets, L);
    }
}

kernel void steel_clear_geometry_cotangents(constant uint4& layout [[buffer(0)]],
                                            device float* response [[buffer(1)]],
                                            device float* jacobian [[buffer(2)]],
                                            uint i [[thread_position_in_grid]]) {
    uint width = layout.z * ROW_STRIDE;
    uint index = (i / width) * layout.y * ROW_STRIDE + i % width;
    response[index] = 0;
    if (layout.w) jacobian[index] = 0;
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
// and dv to the row speed. Contract the active constraint VJP into columns shared by
// native and external GPU consumers. Different seeds never share mutable state.
struct SteelAffineSeeds {
    uint worlds, dofs, rows, first;
};

kernel void steel_affine_seed_worlds(constant SteelAffineSeeds& p [[buffer(0)]],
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

kernel void steel_affine_seed_rows(device float* impulses [[buffer(0)]],
                                  device float4* targets [[buffer(1)]],
                                  uint i [[thread_position_in_grid]]) {
    impulses[i] = 0;
    targets[i] = 0;
}

// The ordinary solver persists the POSITION impulses for closure rows. Their
// fixed storage identity survives row compaction and changes in solver order.
kernel void steel_affine_seed_history(constant SteelAffineSeeds& p [[buffer(0)]], const device int* counts [[buffer(1)]],
                                    const device int* meta [[buffer(2)]], device float* impulses [[buffer(3)]],
                                    constant uint2& layout [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint replica=i/p.rows, w=replica%p.worlds, seed=p.first+replica/p.worlds;
    if (seed < 2*p.dofs || i%p.rows >= uint(counts[w])) return;
    int slot = meta[(w*p.rows+i%p.rows)*8+4]-int(layout.y+w*layout.x);
    if (slot == int(seed-2*p.dofs)) impulses[i] += 1;
}

kernel void steel_affine_gather_history(constant SteelAffineSeeds& p [[buffer(0)]], const device int* counts [[buffer(1)]],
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

kernel void steel_affine_seed_velocity(constant SteelAffineSeeds& p [[buffer(0)]],
                                      device float* velocity [[buffer(1)]],
                                      constant uint& position [[buffer(2)]],
                                      uint i [[thread_position_in_grid]]) {
    uint seed = p.first + i / (p.dofs * p.worlds), d = i % p.dofs;
    if (position)
        velocity[i] += float(seed == d);
    else
        velocity[i] = float(seed == p.dofs + d);
}

kernel void steel_affine_response_columns(constant SteelAffineSeeds& p [[buffer(0)]],
                                         const device int* counts [[buffer(1)]],
                                         const device int* meta [[buffer(2)]],
                                         const device float* jacobian [[buffer(3)]],
                                         const device float4* rowInputs [[buffer(4)]],
                                         const device float* velocity [[buffer(5)]],
                                         const device int* status [[buffer(6)]],
                                         device float4* output [[buffer(7)]],
                                         device float4* stored [[buffer(8)]],
                                         device int* recordedStatus [[buffer(9)]],
                                         uint index [[thread_position_in_grid]]) {
    uint d = index % p.dofs, replica = index / p.dofs, w = replica % p.worlds;
    uint seed = p.first + replica / p.worlds;
    if (d == 0) recordedStatus[seed * p.worlds + w] = status[replica];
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

// The row target's dependence on each entering speed also contributes a dJ term.
kernel void steel_target_jacobian_pull(constant Params& P [[buffer(0)]],
                                       const device int* meta [[buffer(1)]],
                                       const device int* counts [[buffer(2)]],
                                       const device float4* slopes [[buffer(3)]],
                                       const device float* initial [[buffer(4)]],
                                       const device float* force [[buffer(5)]],
                                       const device float* rhs [[buffer(6)]],
                                       device float* jacobian [[buffer(7)]],
                                       uint i [[thread_position_in_grid]]) {
    uint row = i % (P.worldCount * MAX_ROWS);
    if (row % MAX_ROWS >= uint(counts[row / MAX_ROWS]) || rhs[i] == 0)
        return;
    float2 speeds = slopes[2 * row + uint(P.velocityPass != 0)].yz;
    for (int side = 0; side < 2; ++side) {
        int start = meta[8 * row + 2 * side];
        for (int k = 0; k < meta[8 * row + 2 * side + 1]; ++k) {
            int d = start + k;
            float v = speeds.x * initial[d] + speeds.y * force[d];
            jacobian[i * ROW_STRIDE + side * BLOCK_DOFS + k] += rhs[i] * v;
        }
    }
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

// Transpose the normalized Euler rotation in the public left tangent frame.
kernel void steel_euler_endpoint_pull(constant Params& P [[buffer(0)]],
                                     constant uint& separate [[buffer(1)]],
                                     const device float* poseSeed [[buffer(2)]],
                                     const device float* speedSeed [[buffer(3)]],
                                     device float* pose [[buffer(4)]],
                                     device float* incoming [[buffer(5)]],
                                     device float* force [[buffer(6)]],
                                     device float* positional [[buffer(7)]],
                                     device float* terminal [[buffer(8)]],
                                     const device int* topo [[buffer(9)]],
                                     const device float* q [[buffer(10)]],
                                     const device float* speed [[buffer(11)]],
                                     const device XForm* childAnchor [[buffer(12)]],
                                     const device float4* com [[buffer(13)]],
                                     uint i [[thread_position_in_grid]]) {
    uint joint = i % P.jointCount, seed = i / P.jointCount * P.dofCount;
    int kind = T_JT(joint), start = T_JQD(joint), end = T_JQD(joint + 1);
    for (int d = start; d < end; ++d) {
        int k = seed + d;
        pose[k] = poseSeed[k];
        incoming[k] = force[k] = 0;
        float rate = P.dt * pose[k];
        positional[k] = separate ? rate : 0;
        terminal[k] = speedSeed[k] + (separate ? 0 : rate);
    }
    if (kind != JOINT_FREE && kind != JOINT_BALL && kind != JOINT_CABLE)
        return;

    bool isExtCable = (kind == JOINT_CABLE && (end - start) == 6);
    int angular = start + ((kind == JOINT_FREE || isExtCable) ? 3 : 0), k = seed + angular;
    float3 omega(speed[angular], speed[angular + 1], speed[angular + 2]);
    float3 increment = 0.5f * P.dt * omega;
    float4 delta = normalize(float4(increment, 1));
    float3 rotationBar(poseSeed[k], poseSeed[k + 1], poseSeed[k + 2]);
    float3 initialArmBar = 0;
    float3 leverRate = 0;
    float angularDamping = 1;
    if (kind == JOINT_FREE) {
        int child = T_JC(joint), c = T_JQS(joint) + 3;
        float4 before(q[c], q[c + 1], q[c + 2], q[c + 3]);
        float3 point = xpoint(xinv(childAnchor[joint]), com[child].xyz);
        float3 armBefore = qrot(before, point);
        float3 armAfter = qrot(steel_rotation_step(before, omega, P.dt), point);
        float3 translationBar(poseSeed[k - 3], poseSeed[k - 2], poseSeed[k - 1]);
        initialArmBar = cross(armBefore, translationBar);
        rotationBar -= cross(armAfter, translationBar);
        float linearDamping = 1;
        float angularDrag = P.angularDamping;
        float4 material = com[P.bodyCount + child];
        linearDamping = max(1 - P.dt * material.y, 0.0f);
        if (material.x >= 0)
            angularDrag = material.x;
        angularDamping = max(1 - P.dt * angularDrag, 0.0f);
        for (int d = k - 3; d < k; ++d)
            terminal[d] = linearDamping * speedSeed[d] + (separate ? 0 : P.dt * poseSeed[d]);
    } else if (isExtCable) {
        int child = T_JC(joint), c = T_JQS(joint) + 3;
        float4 before(q[c], q[c + 1], q[c + 2], q[c + 3]);
        float3 point = xpoint(xinv(childAnchor[joint]), com[child].xyz);
        float3 armBefore = qrot(before, point);
        float3 armAfter = qrot(steel_rotation_step(before, omega, P.dt), point);
        float3 translationBar(poseSeed[k - 3], poseSeed[k - 2], poseSeed[k - 1]);
        initialArmBar = cross(armBefore, translationBar);
        rotationBar -= cross(armAfter, translationBar);
    }
    float3 prior = qrot(qconj(delta), rotationBar) + initialArmBar;
    float3 rate = P.dt * delta.w * (delta.w * rotationBar - cross(delta.xyz, rotationBar));
    for (int axis = 0; axis < 3; ++axis) {
        pose[k + axis] = prior[axis];
        positional[k + axis] = separate ? rate[axis] : 0;
        terminal[k + axis] = angularDamping * speedSeed[k + axis] + (separate ? 0 : rate[axis]);
    }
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

// Transpose the single-free-body correction in steel_dynamics. In joint coordinates
// a Cayley substep satisfies A(y - x) = h (I m) x m, m = (x + y)/2. The step is
// reversible and preserves y' A y, so we can walk the same substeps backwards
// from the recorded velocity without storing intermediate rotations.
kernel void steel_gyro_kick_pull(constant Params& P [[buffer(0)]],
                                 const device int* topo [[buffer(1)]],
                                 const device float* factors [[buffer(2)]],
                                 const device XForm* frames [[buffer(3)]],
                                 const device XForm* parentAnchor [[buffer(4)]],
                                 const device float4* inertia [[buffer(5)]],
                                 const device float4* com [[buffer(6)]],
                                 const device float* incoming [[buffer(7)]],
                                 const device float* corrected [[buffer(8)]],
                                 device float* seed [[buffer(9)]],
                                 device float* pose [[buffer(10)]],
                                 uint i [[thread_position_in_grid]]) {
    uint art = i % P.articulationCount, j = T_AJS(art);
    if (T_ADC(art) != 6 || T_AJS(art + 1) != j + 1 || !(T_ARF(art) & 1)) return;
    int body = T_JC(j), d = T_ADS(art) + 3;
    float3 principal = inertia[body].xyz;
    if (com[body].w != 0 || all(principal == principal.xxx)) return;
    uint base = (i / P.articulationCount) * P.dofCount + d;
    float3 bar(seed[base], seed[base + 1], seed[base + 2]);
    if (all(bar == 0)) return;
    float4 q = qmul(qconj(parentAnchor[j].q), frames[body].q);
    float3x3 R(qrot(q, float3(1,0,0)), qrot(q, float3(0,1,0)), qrot(q, float3(0,0,1)));
    float3x3 I = float3x3(R[0] * principal.x, R[1] * principal.y, R[2] * principal.z) * transpose(R);
    float3x3 A = steel_free_angular_mass(factors + T_ALS(art));
    float3 y(corrected[d], corrected[d + 1], corrected[d + 2]);
    float3 initial(incoming[d], incoming[d + 1], incoming[d + 2]);
    // Scale both inertias together as in the forward solve to keep the 3x3
    // inverse well conditioned in magnitude for small bodies.
    const float scale = 1.0f / max(A[0][0], max(A[1][1], A[2][2]));
    A = A * scale;
    I = I * scale;
    float3x3 inv = steel_gyro_inverse(A);
    uint count = steel_gyro_steps(A, inv, y, P.dt);
    float h = P.dt / float(count);
    float3 orientation = 0;
    // The tape supports zero authored body drag. Armature and joint damping
    // are pose independent. Diagonal loading scales only the diagonal of dI.
    float3x3 dI[3], dA[3];
    for (int k = 0; k < 3; ++k) {
        float3x3 axis = steel_gyro_skew(float3x3(1.0f)[k]);
        dI[k] = axis * I - I * axis;
        dA[k] = dI[k];
        for (int r = 0; r < 3; ++r) dA[k][r][r] *= 1 + P.massLoad;
    }
    for (uint step = 0; step < count; ++step) {
        float3 x = steel_gyro_step(A, I, y, -h);
        float3 mid = 0.5f * (x + y);
        float3x3 D = (0.5f * h) * (steel_gyro_skew(I * mid) - steel_gyro_skew(mid) * I);
        float3 lambda = transpose(steel_gyro_inverse(A - D)) * bar;
        for (int k = 0; k < 3; ++k)
            orientation[k] += dot(lambda, h * cross(dI[k] * mid, mid) - dA[k] * (y - x));
        bar = transpose(A + D) * lambda;
        y = x;
    }
    // y is now the torque kick before gyroscopic transport. The existing
    // transpose solve applies dt A^-1 to this seed for effort and damping.
    float3 load = inv * bar;
    for (int k = 0; k < 3; ++k) {
        pose[base + k] += orientation[k] - dot(load, dA[k] * (y - initial));
        seed[base + k] = bar[k];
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
                                  uint i [[threadgroup_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]]) {
    uint art = i % P.articulationCount, s = i / P.articulationCount;
    int start = starts[art], n = starts[art + 1] - start;
    device float* output = controls + (3 * s + 2) * P.dofCount + start;
    const device float* L = factors + lStarts[art];
    // Each lane owns every 32nd coordinate. Broadcast each pivot and update
    // independent coordinates in parallel, in the original substitution order.
    constexpr int tiles = (STEEL_DYNAMICS_DOFS + 31) / 32;
    float x[tiles];
    for (int tile = 0; tile < tiles; ++tile) {
        int d = 32 * tile + lane;
        x[tile] = 0;
        if (d >= n || (flags[art] & 16)) continue;
        if (P.hasPrescribedMotion) {
            int j = joints[art];
            while (dofStarts[j + 1] <= start + d) ++j;
            if (com[child[j]].w != 0) continue;
        }
        x[tile] = P.dt * seed[s * P.dofCount + start + d];
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (int step = 0; step < n; ++step) {
            int k = pass == 0 ? n - 1 - step : step;
            if (lane == (k & 31)) x[k / 32] /= L[k * n + k];
            float pivot = simd_shuffle(x[k / 32], ushort(k & 31));
            for (int tile = 0; tile < tiles; ++tile) {
                int d = 32 * tile + lane;
                if (pass == 0 && d < k) x[tile] -= L[k * n + d] * pivot;
                if (pass == 1 && d > k && d < n) x[tile] -= L[d * n + k] * pivot;
            }
        }
    }
    for (int tile = 0; tile < tiles; ++tile) {
        int d = 32 * tile + lane;
        if (d < n) output[d] = x[tile];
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
            steel_constraint_load_pull(p, w, parent[g], meta[8 * g + 5], bar[g] * slopes.w, meta, initial, bar);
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

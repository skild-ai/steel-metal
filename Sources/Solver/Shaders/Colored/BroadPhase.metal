// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// The broad phase: the shape pairs the narrow phase examines.
//
// A pair survives when the shapes belong to different bodies, at least one of them can move, the
// scene does not filter the pair, and the boxes overlap at some time before the next detection:
// box i is swept along the travel of body i relative to body j (Shapes.metal).
//
// Pairs come from a hash grid of several levels (ColoredScenePacker.BroadPhaseGrid), each with
// cells twice the size of the level below. A shape belongs to the lowest level at which the box
// it can be in over the frame (its box swept along its own body's travel, which covers any
// relative sweep) touches two cells an axis at most. The shapes of a cell are stored together, by
// a counting sort over the cells' hash buckets:
//
// - `grid_count`, a thread per shape: finds the shape's cells and counts it in their buckets;
// - `grid_offsets`, one threadgroup: turns the counts into each bucket's first entry;
// - `grid_fill`, a thread per shape: writes the shape and each cell's key into the buckets;
// - `broad_phase`, a thread per shape and level: looks in the cells of the shape's box at that
//   level, if it is the shape's own or one above. A pair is found from its finer shape, and at
//   equal levels from the shape with the lower index. Two shapes that share several cells pair
//   up in one of them only: the cell of the lowest corner their boxes have in common.
//
// A shape too large for the top level (a plane) is listed as large instead and tested against
// every shape.
//
// A shape's cells are found once, in `grid_count`, and kept as whole numbers: the lowest level's
// cells of the box's two corners. Every later step shifts those, so the passes agree on a
// shape's cells exactly, whatever rounding each kernel's arithmetic has.
//
// The grid buffer holds, as words: a count per bucket (zero outside the three passes above), the
// first entry of each bucket and the total, the entries (shape, cell key), the large shapes, and
// each shape's corners and level. Every part is sized for all the shapes; nothing here can
// overflow.
//
// counters[0] counts the pairs found, counters[2] the large shapes; the solve resets both.

constant uint grid_levels = GRID_LEVELS;
constant uint grid_starts = GRID_BUCKETS;
constant uint grid_entries = grid_starts + GRID_BUCKETS + 1u;
constant uint grid_large = grid_entries + NS * 16u;
constant uint grid_shapes = grid_large + NS;

// A shape in the grid: the lowest level's cells of its box's corners, counted from the grid's
// centre, and its level (grid_levels when it is large).
struct GridShape {
    int3 low, high;
    uint level;
};
constant uint cell_level_mask = 0xffu, cells_valid = 1u << 8, cells_changed = 1u << 9;

static inline GridShape grid_shape(device atomic_uint* grid, uint shape) {
    const uint o = grid_shapes + shape * 7u;
    return GridShape{int3(int(load(&grid[o])), int(load(&grid[o + 1u])), int(load(&grid[o + 2u]))),
                     int3(int(load(&grid[o + 3u])), int(load(&grid[o + 4u])), int(load(&grid[o + 5u]))),
                     load(&grid[o + 6u])};
}
// The cell of a lowest-level cell at a level. A level has 512 cells an axis around the grid's
// centre; what lies outside lands in its outermost cells.
static inline uint3 cell_at(int3 lowest, uint level) {
    return uint3(clamp((lowest >> int(level)) + 256, int3(0), int3(511)));
}
static inline uint cell_key(uint3 cell, uint level) {
    return cell.x | (cell.y << 9) | (cell.z << 18) | (level << 27);
}
static inline uint bucket_of(uint key) {
    return hash(key) & (GRID_BUCKETS - 1u);
}
#if SPARSE_FILTERS && LOCAL_WORLDS > 1
static inline int shape_world(const device uint* scene_u, uint shape) {
    return as_type<int>(scene_u[SU_FILTER + (shape % NSC)]);
}
static inline uint bucket_of_world(uint key, uint world) {
    return hash(key ^ (world * 0x9e3779b9u)) & (GRID_BUCKETS - 1u);
}
#endif

kernel void grid_count(const device float4* scene_f [[buffer(0)]],
                       const device uint* scene_u [[buffer(1)]],
                       const device float4* poses [[buffer(2)]],
                       const device float4* twists [[buffer(3)]],
                       device atomic_uint* counters [[buffer(4)]],
                       device atomic_uint* grid [[buffer(5)]],
                       constant StepParams& params [[buffer(15)]],
                       uint3 cell [[thread_position_in_grid]],
                       uint3 batchGroup [[threadgroup_position_in_grid]],
                       constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], batchGroup.z);
    scene_u = batch_const_plane(scene_u, planeStrides[1], batchGroup.z);
    poses = batch_const_plane(poses, planeStrides[2], batchGroup.z);
    twists = batch_const_plane(twists, planeStrides[3], batchGroup.z);
    counters = batch_plane(counters, planeStrides[4], batchGroup.z);
    grid = batch_plane(grid, planeStrides[5], batchGroup.z);
    (void)scene_u;
    const uint shape = cell.x;
    if (shape >= NS || load(&counters[3]) == 0u) {
        return;
    }
    // The box the shape can be in before the next detection, in lowest-level cells.
    const int body = int(scene_f[SF_SHAPE + shape * 7u].x);
    const Bodies bodies{scene_f};
#if HAS_PREDICT_CONTACTS
    const float interval = params.detection_slack < 0.0f ? params.dt : params.frame_dt;
#else
    const float interval = params.detection_slack < 0.0f ? 0.0f : params.frame_dt;
#endif
    const float3 travel =
        body < 0 || bodies.kind(body) == body_immovable ? float3(0) : twists[uint(body) * 2u].xyz * interval;
    const float3 centre = float3(F_GRID_X, F_GRID_Y, F_GRID_Z);
    const int3 low = int3(clamp(floor((poses[P_AABB + shape * 2u].xyz + min(travel, float3(0)) - centre) / F_GRID_CELL),
                                float3(-1e9f), float3(1e9f)));
    const int3 high =
        int3(clamp(floor((poses[P_AABB + shape * 2u + 1u].xyz + max(travel, float3(0)) - centre) / F_GRID_CELL),
                   float3(-1e9f), float3(1e9f)));
    // The lowest level at which the box touches two cells an axis at most.
    uint level = 0u;
    while (level < grid_levels && any((high >> int(level)) - (low >> int(level)) > int3(1))) {
        level++;
    }
#if SPARSE_FILTERS && LOCAL_WORLDS > 1 && !PAIR_CELL_MASKS
    // Global shared shapes (world < 0) route into `grid_large` so every local world
    // tests against them while local worlds stay completely isolated in hash buckets.
    const int myWorld = shape_world(scene_u, shape);
    if (myWorld < 0) {
        level = grid_levels;
    }
#endif
    const uint o = grid_shapes + shape * 7u;
#if PAIR_CELL_MASKS
    const GridShape previous = grid_shape(grid, shape);
    const bool dirty = any(previous.low != low) || any(previous.high != high)
                       || (previous.level & cell_level_mask) != level || (previous.level & cells_valid) == 0u;
#endif
    store(&grid[o], uint(low.x));
    store(&grid[o + 1u], uint(low.y));
    store(&grid[o + 2u], uint(low.z));
    store(&grid[o + 3u], uint(high.x));
    store(&grid[o + 4u], uint(high.y));
    store(&grid[o + 5u], uint(high.z));
#if PAIR_CELL_MASKS
    store(&grid[o + 6u], level | cells_valid | (dirty ? cells_changed : 0u));
    if (level == grid_levels)
        fetch_add(counters + 2u, 1u);
    return;
#endif
    store(&grid[o + 6u], level);
    if (level == grid_levels) {
        store(&grid[grid_large + fetch_add(&counters[2], 1u)], shape);
        return;
    }
    const uint3 first = cell_at(low, level), last = cell_at(high, level);
    for (uint z = first.z; z <= last.z; z++) {
        for (uint y = first.y; y <= last.y; y++) {
            for (uint x = first.x; x <= last.x; x++) {
                const uint key = cell_key(uint3(x, y, z), level);
#if SPARSE_FILTERS && LOCAL_WORLDS > 1
                fetch_add(&grid[bucket_of_world(key, uint(myWorld))], 1u);
#else
                fetch_add(&grid[bucket_of(key)], 1u);
#endif
            }
        }
    }
}

// Each bucket's first entry: the running sum of the counts, over one threadgroup.
kernel void grid_offsets(device atomic_uint* counters [[buffer(4)]],
                         device atomic_uint* grid [[buffer(5)]],
                         uint worker [[thread_index_in_threadgroup]],
                         uint3 batchGroup [[threadgroup_position_in_grid]],
                         constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    counters = batch_plane(counters, planeStrides[4], batchGroup.z);
    grid = batch_plane(grid, planeStrides[5], batchGroup.z);
    if (worker == 0u) {
#if PACK_MANIFOLDS
        store(&counters[15], 0u); // pending manifold jobs
#endif
#if REDUCE_RUNS
        store(&counters[14], 0u); // long sorted body-pair run
#endif
    }
#if PAIR_CELL_MASKS
    return;
#endif
    threadgroup uint group_sums[offset_threads / 32u];
    if (load(&counters[3]) == 0u) {
        return;
    }
    const uint per_thread = GRID_BUCKETS / offset_threads;
    const uint first = worker * per_thread;
    uint sum = 0u;
    for (uint b = first; b < first + per_thread; b++) {
        sum += load(&grid[b]);
    }
    const uint inclusive = simd_prefix_inclusive_sum(sum);
    if (worker % 32u == 31u) {
        group_sums[worker / 32u] = inclusive;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (worker < 32u) {
        group_sums[worker] = simd_prefix_exclusive_sum(group_sums[worker]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint running = inclusive - sum + group_sums[worker / 32u];
    for (uint b = first; b < first + per_thread; b++) {
        store(&grid[grid_starts + b], running);
        running += load(&grid[b]);
    }
    if (worker == offset_threads - 1u) {
        store(&grid[grid_starts + GRID_BUCKETS], running);
    }
}

kernel void grid_fill(const device uint* scene_u [[buffer(1)]],
                      device atomic_uint* counters [[buffer(4)]],
                      device atomic_uint* grid [[buffer(5)]],
                      uint3 cell [[thread_position_in_grid]],
                      uint3 batchGroup [[threadgroup_position_in_grid]],
                      constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_u = batch_const_plane(scene_u, planeStrides[1], batchGroup.z);
    counters = batch_plane(counters, planeStrides[4], batchGroup.z);
    grid = batch_plane(grid, planeStrides[5], batchGroup.z);
    (void)scene_u;
    const uint shape = cell.x;
    if (shape >= NS || load(&counters[3]) == 0u) {
        return;
    }
    const GridShape own = grid_shape(grid, shape);
    if (own.level == grid_levels) {
        return;
    }
#if SPARSE_FILTERS && LOCAL_WORLDS > 1
    const int myWorld = shape_world(scene_u, shape);
#endif
    const uint3 first = cell_at(own.low, own.level), last = cell_at(own.high, own.level);
    for (uint z = first.z; z <= last.z; z++) {
        for (uint y = first.y; y <= last.y; y++) {
            for (uint x = first.x; x <= last.x; x++) {
                const uint key = cell_key(uint3(x, y, z), own.level);
#if SPARSE_FILTERS && LOCAL_WORLDS > 1
                const uint b = bucket_of_world(key, uint(myWorld));
#else
                const uint b = bucket_of(key);
#endif
                // The bucket's entries are filled from its end; its count is back at zero when
                // every shape has written.
                const uint entry = grid_entries
                                   + (load(&grid[grid_starts + b])
                                      + atomic_fetch_sub_explicit(&grid[b], 1u, memory_order_relaxed) - 1u)
                                         * 2u;
                store(&grid[entry], shape);
                store(&grid[entry + 1u], key);
            }
        }
    }
}

struct BroadPhase {
    const device float4* scene_f;
    const device uint* scene_u;
    const device float4* poses;
    device atomic_uint* counters;
    device atomic_uint* grid;
    device uint2* pairs;
    const device float4* twists;
    float frame_dt;

    float3 body_velocity(int body) const {
        const Bodies bodies{scene_f};
        return body < 0 || bodies.kind(body) == body_immovable ? float3(0) : twists[uint(body) * 2u].xyz;
    }
    // Records the pair if it survives; the order of the two shapes does not matter.
    void test(uint first, uint second) const {
        const uint i = min(first, second), j = max(first, second);
        const Bodies bodies{scene_f};
        const int body_i = int(scene_f[SF_SHAPE + i * 7u].x);
        const int body_j = int(scene_f[SF_SHAPE + j * 7u].x);
        if (body_i == body_j) {
            return;
        }
        if (bodies.is_inactive(body_i) || bodies.is_inactive(body_j)) {
            return;
        }
        if (bodies.is_fixed(body_i) && bodies.is_fixed(body_j)) {
            return;
        }
        // The filter is one copy's; shapes of different copies never meet.
        if (i / NSC != j / NSC) {
            return;
        }
#if SPARSE_FILTERS
        const uint a = i % NSC, b = j % NSC;
        const device uint* filter = scene_u + SU_FILTER;
        const int wa = as_type<int>(filter[a]), wb = as_type<int>(filter[b]);
        const int ga = as_type<int>(filter[NSC + a]), gb = as_type<int>(filter[NSC + b]);
        if (wa >= 0 && wb >= 0 && wa != wb) { return; }
#if NATIVE_FILTER_GROUPS
        const device uint* shared = filter + 2u * NSC;
        if (ga != gb && !(ga == 0 && shared[b]) && !(gb == 0 && shared[a])) { return; }
        const device uint* offsets = filter + 3u * NSC;
#else
        if (ga == 0 || gb == 0 ||
            !(ga > 0 ? (ga == gb || gb < 0) : ga != gb)) { return; }
        const device uint* offsets = filter + 2u * NSC;
#endif
        const device uint* partners = offsets + NSC + 1u;
        uint lo = offsets[a], hi = offsets[a + 1u];
        while (lo < hi) {
            const uint mid = lo + (hi - lo) / 2u;
            if (partners[mid] < b) { lo = mid + 1u; } else { hi = mid; }
        }
        if (lo < offsets[a + 1u] && partners[lo] == b) { return; }
#else
        const uint bit = (i % NSC) * NSC + j % NSC;
        if ((scene_u[SU_FILTER + (bit >> 5)] & (1u << (bit & 31u))) != 0u) { return; }
#endif
        const float3 min_i = poses[P_AABB + i * 2u].xyz, max_i = poses[P_AABB + i * 2u + 1u].xyz;
        const float3 min_j = poses[P_AABB + j * 2u].xyz, max_j = poses[P_AABB + j * 2u + 1u].xyz;
        const float3 travel = (body_velocity(body_i) - body_velocity(body_j)) * frame_dt;
        if (any(min_i + min(travel, float3(0)) > max_j) || any(min_j > max_i + max(travel, float3(0)))) {
            return;
        }
        const uint slot = fetch_add(&counters[0], 1u);
        if (slot < MAXP) {
            pairs[slot] = uint2(i, j);
        }
    }

    // The pairs of a shape with the shapes of one level.
    void run(uint shape, uint level) const {
        const GridShape own = grid_shape(grid, shape);
        if (level < own.level) {
            return;
        }
        const uint large_count = load(&counters[2]);
        if (own.level == grid_levels) {
            for (uint k = 0; k < large_count; k++) {
                const uint other = load(&grid[grid_large + k]);
                if (other > shape) {
                    test(shape, other);
                }
            }
            return;
        }
        if (level == grid_levels) {
            for (uint k = 0; k < large_count; k++) {
                test(shape, load(&grid[grid_large + k]));
            }
            return;
        }
#if SPARSE_FILTERS && LOCAL_WORLDS > 1
        const int myWorld = shape_world(scene_u, shape);
#endif
        const uint3 first = cell_at(own.low, level), last = cell_at(own.high, level);
        for (uint z = first.z; z <= last.z; z++) {
            for (uint y = first.y; y <= last.y; y++) {
                for (uint x = first.x; x <= last.x; x++) {
                    const uint3 at = uint3(x, y, z);
                    const uint key = cell_key(at, level);
#if SPARSE_FILTERS && LOCAL_WORLDS > 1
                    const uint b = bucket_of_world(key, uint(myWorld));
#else
                    const uint b = bucket_of(key);
#endif
                    const uint end = load(&grid[grid_starts + b + 1u]);
                    for (uint e = load(&grid[grid_starts + b]); e < end; e++) {
                        const uint entry = grid_entries + e * 2u;
                        if (load(&grid[entry + 1u]) != key) {
                            continue;
                        }
                        const uint other = load(&grid[entry]);
#if SPARSE_FILTERS && LOCAL_WORLDS > 1
                        if (shape_world(scene_u, other) != myWorld) {
                            continue;
                        }
#endif
                        // At its own level a shape meets the shapes after it.
                        if (level == own.level && other <= shape) {
                            continue;
                        }
                        // Each pair in one cell: that of the boxes' lowest common corner.
                        if (any(max(first, cell_at(grid_shape(grid, other).low, level)) != at)) {
                            continue;
                        }
                        test(shape, other);
                    }
                }
            }
        }
    }
};

// A thread per shape (x) and level (y); the last y is the large shapes.
kernel void broad_phase(const device float4* scene_f [[buffer(0)]],
                        const device uint* scene_u [[buffer(1)]],
                        const device float4* poses [[buffer(2)]],
                        const device float4* twists [[buffer(3)]],
                        device atomic_uint* counters [[buffer(4)]],
                        device uint2* pairs [[buffer(5)]],
                        device atomic_uint* grid [[buffer(6)]],
                        constant StepParams& params [[buffer(15)]],
                        uint3 cell [[thread_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]],
                        uint width [[threads_per_simdgroup]],
                        uint3 batchGroup [[threadgroup_position_in_grid]],
                        constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], batchGroup.z);
    scene_u = batch_const_plane(scene_u, planeStrides[1], batchGroup.z);
    poses = batch_const_plane(poses, planeStrides[2], batchGroup.z);
    twists = batch_const_plane(twists, planeStrides[3], batchGroup.z);
    counters = batch_plane(counters, planeStrides[4], batchGroup.z);
    pairs = batch_plane(pairs, planeStrides[5], batchGroup.z);
    grid = batch_plane(grid, planeStrides[6], batchGroup.z);
    // counters[3] says whether contacts are detected this substep (Solve.metal); a host that
    // dispatches the detection stages in every substep relies on this.
#if HAS_PREDICT_CONTACTS
    const float interval = params.detection_slack < 0.0f ? params.dt : params.frame_dt;
#else
    const float interval = params.detection_slack < 0.0f ? 0.0f : params.frame_dt;
#endif
    const BroadPhase stage{scene_f, scene_u, poses, counters, grid, pairs, twists, interval};
#if PAIR_CELL_MASKS
    // A bit means the pair shares a cell at its coarser level (or involves a large
    // shape). Only changes to the integer corners or the level can invalidate it.
    // Motion, filters, and relative sweeping are evaluated on today's data for every set bit.
    const uint i = cell.y, j = cell.x, block = batchGroup.x;
    if (block * 32u + 31u <= i || load(counters + 3u) == 0u)
        return;
    const uint word = i * ((NS + 31u) / 32u) + block;
    const uint bit = 1u << lane;
    const uint previous = load(grid + word);
    bool eligible = false;
    if (j > i && j < NS) {
#if SPARSE_FILTERS && LOCAL_WORLDS > 1
        const int wi = shape_world(scene_u, i), wj = shape_world(scene_u, j);
        const bool sameOrGlobal = !(wi >= 0 && wj >= 0 && wi != wj);
#else
        const bool sameOrGlobal = true;
#endif
        if (sameOrGlobal) {
            const uint li = load(grid + grid_shapes + i * 7u + 6u);
            const uint lj = load(grid + grid_shapes + j * 7u + 6u);
            if (((li | lj) & cells_changed) == 0u) {
                eligible = (previous & bit) != 0u;
            } else {
                const uint level = max(li & cell_level_mask, lj & cell_level_mask);
                if (level == grid_levels)
                    eligible = true;
                else {
                    const GridShape a = grid_shape(grid, i), b = grid_shape(grid, j);
                    eligible = all(cell_at(a.low, level) <= cell_at(b.high, level))
                               && all(cell_at(b.low, level) <= cell_at(a.high, level));
                }
            }
        }
    }
    threadgroup uint bits[32];
    if (width == 32u) {
        const uint mask = simd_or(eligible ? bit : 0u);
        if (lane == 0u && mask != previous)
            store(grid + word, mask);
    } else {
        bits[lane] = eligible ? bit : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            uint mask = 0u;
            for (uint n = 0u; n < 32u; ++n)
                mask |= bits[n];
            store(grid + word, mask);
        }
    }
    if (eligible)
        stage.test(i, j);
#else
    if (cell.x >= NS || cell.y > grid_levels || load(&counters[3]) == 0u) {
        return;
    }
    stage.run(cell.x, cell.y);
#endif
}

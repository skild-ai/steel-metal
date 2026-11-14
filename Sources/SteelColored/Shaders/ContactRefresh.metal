// Contacts once per frame.
//
// Shapes, broad phase and narrow phase run in a frame's first substep, and again in a later one
// only when the solve asks (a body outran what the last detection allowed for, Solve.metal). They
// find candidates: every contact that can come within its shapes' gaps before the next detection,
// which is a margin widened by how fast the pair is closing (NarrowPhase.metal). This stage keeps
// the candidates and, each substep, hands the solver the ones that are within their gaps now:
//
// - after a detection: store every candidate with its two witness points, each in its body's frame;
// - every substep: move the witnesses with the bodies, take the gap along the detection's normal,
//   and write the candidates within their gaps to `contacts`, in order, as the contact list.
//
// So the solver sees what a detection in every substep would give it from the same contact points,
// and a pair that closes between detections is caught when it does.
//
// After a detection the candidates are also colored, once, for every substep until the next one
// (Prepare.metal, "Colors and batches"): a contact keeps its color whichever substeps it is in.
//
// A candidate is eight records: the five of a contact, the shapes' friction pair with the gap the
// shapes allow in z and the contact's color in w, and the witness on body a and on body b.

constant uint refresh_threads = 1024u;
constant uint candidate_records = 8u;
// The gap of a contact that reduction dropped: nothing is within it.
constant float never = -1e30f;

static inline float3 to_local(const device float4* poses, int body, float3 p) {
    if (body < 0) { return p; }
    return rotate_inverse(poses[P_BODY + uint(body) * 2u + 1u], p - poses[P_BODY + uint(body) * 2u].xyz);
}
static inline float3 to_world(const device float4* poses, int body, float3 p) {
    if (body < 0) { return p; }
    return poses[P_BODY + uint(body) * 2u].xyz + rotate(poses[P_BODY + uint(body) * 2u + 1u], p);
}

// Greedy first fit over the first `palette` colors: the lowest one neither body holds, which both
// then hold. World geometry (a negative body) never conflicts. NCOL when the two hold every one of
// them between them.
static inline uint first_free_color(BODY_SCRATCH uint* body_colors, int a, int b, uint palette) {
    for (uint w = 0; w * 32u < palette; w++) {
        uint used = 0u;
        if (a >= 0) { used |= body_colors[uint(a) * NCOLW + w]; }
        if (b >= 0) { used |= body_colors[uint(b) * NCOLW + w]; }
        if (palette < w * 32u + 32u) { used |= 0xffffffffu << (palette - w * 32u); }
        if (used != 0xffffffffu) {
            const uint k = ctz(~used);
            if (a >= 0) { body_colors[uint(a) * NCOLW + w] |= 1u << k; }
            if (b >= 0) { body_colors[uint(b) * NCOLW + w] |= 1u << k; }
            return w * 32u + k;
        }
    }
    return NCOL;
}

// How many exact colors to use, from the number of bodies carrying each number of contacts (the
// last bucket holds every body with NCOL or more). Batches trade exactness for a shorter sweep, so
// only outliers go there: the palette is the smallest that all but one body in fifty (at least one
// body) fit, and it is used only when it and the batches together are shorter than the palette
// every body would fit. Otherwise every contact gets an exact color.
static inline uint choose_palette(threadgroup atomic_uint* bodies_carrying) {
    const uint limit = NCOL - NBATCH;
    uint largest = 0u, carrying = 0u;
    for (uint n = 1u; n <= NCOL; n++) {
        const uint bodies = atomic_load_explicit(&bodies_carrying[n], memory_order_relaxed);
        carrying += bodies;
        if (bodies != 0u) { largest = n; }
    }
    const uint outliers = max(carrying / 50u, 1u);
    // Walking down from the top bucket, bodies_over is the number of bodies carrying more than k.
    uint palette = min(largest, limit), bodies_over = 0u;
    for (uint k = NCOL; k >= 1u; k--) {
        if (bodies_over > outliers) { break; }
        if (k <= limit && k + NBATCH < largest) { palette = k; }
        bodies_over += atomic_load_explicit(&bodies_carrying[k], memory_order_relaxed);
    }
    return max(palette, 1u);
}

// One threadgroup of refresh_threads threads; thread t handles a contiguous run of candidates so
// that the kept ones stay in order.
kernel void contact_refresh(const device float4* scene_f [[buffer(0)]],
                            const device float4* poses [[buffer(2)]],
                            device atomic_uint* counters [[buffer(4)]],
                            device float4* contacts [[buffer(6)]],
                            device atomic_uint* schedule [[buffer(7)]],
                            device atomic_uint* stats [[buffer(11)]],
                            device float4* candidates [[buffer(12)]],
                            device uint* color_scratch [[buffer(13)]],
                            device atomic_uint* count_scratch [[buffer(14)]],
                            constant StepParams& params [[buffer(15)]],
                            uint worker [[thread_index_in_threadgroup]]) {
    // Per body: the exact colors its contacts hold, and how many contacts it carries.
#if BIG
    device uint* body_colors = color_scratch;
    device atomic_uint* contacts_of_body = count_scratch;
#else
    threadgroup uint body_colors[NBP * NCOLW];
    threadgroup atomic_uint contacts_of_body[NBP];
#endif
    threadgroup atomic_uint bodies_carrying[NCOL + 1u];  // bodies by the contacts they carry
    threadgroup uint block[refresh_threads];             // a block of contacts: their bodies, then their colors
    threadgroup uint palette;
    enum : uint { uncolored = 0xffffffffu };
    threadgroup uint group_sums[32];
    threadgroup uint candidate_count;
    threadgroup uint detected;

    // counters[3] says whether detection ran this substep; the solve sets it again for the next.
    if (worker == 0u) { detected = atomic_exchange_explicit(&counters[3], 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (detected != 0u) {
        // The header record holds the candidate count, and what the narrow phase emitted, which is
        // more when the capacity was exceeded.
        const uint emitted = load(&counters[1]), found = min(emitted, uint(MAXC));
        if (worker == 0u) {
            candidates[0] = float4(float(found), float(emitted), 0, 0);
            // The host reads the peak number of contacts detected: past MAXC the rest were dropped.
            atomic_fetch_max_explicit(&stats[10], emitted, memory_order_relaxed);
        }
        for (uint c = worker; c < found; c += refresh_threads) {
            const uint o = 1u + c * candidate_records;
            for (uint q = 0; q < 5u; q++) { candidates[o + q] = contacts[c * 5u + q]; }
            // A contact the reduction dropped (Prepare.metal, mark_reduced) stays in its place, so
            // the order holds, with a gap it can never be within.
            const bool kept = atomic_load_explicit(&schedule[S_ROWOF + c], memory_order_relaxed) != 0u;
            candidates[o + 5u] = kept ? contacts[MAXC * 5u + c] : float4(0, 0, never, 0);
            const float4 point = contacts[c * 5u];
            const float3 normal = contacts[c * 5u + 1u].xyz;
            const float4 ids = contacts[c * 5u + 2u];
            candidates[o + 6u] = float4(to_local(poses, int(ids.x), point.xyz - normal * (0.5f * point.w)), 0);
            candidates[o + 7u] = float4(to_local(poses, int(ids.y), point.xyz + normal * (0.5f * point.w)), 0);
        }
        // Color the candidates. Contacts inside one articulation become dense rows, which are not
        // colored.
        const Bodies bodies{scene_f};
        for (uint i = worker; i < NBP * NCOLW; i += refresh_threads) { body_colors[i] = 0u; }
        for (uint i = worker; i < NBP; i += refresh_threads) { atomic_store_explicit(&contacts_of_body[i], 0u, memory_order_relaxed); }
        for (uint i = worker; i <= NCOL; i += refresh_threads) { atomic_store_explicit(&bodies_carrying[i], 0u, memory_order_relaxed); }
        threadgroup_barrier(mem_flags::mem_device); threadgroup_barrier(mem_flags::mem_threadgroup);
        // The palette is sized by the contacts that are within their gaps now: the others are
        // candidates only, and most never become rows.
        for (uint c = worker; c < found; c += refresh_threads) {
            const uint o = 1u + c * candidate_records;
            const float4 ids = candidates[o + 2u];
            const int a = int(ids.x), b = int(ids.y);
            if (bodies.same_articulation(a, b) || candidates[o].w > candidates[o + 5u].z) { continue; }  // also the dropped ones
            if (a >= 0) { atomic_fetch_add_explicit(&contacts_of_body[uint(a)], 1u, memory_order_relaxed); }
            if (b >= 0) { atomic_fetch_add_explicit(&contacts_of_body[uint(b)], 1u, memory_order_relaxed); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint body = worker; body < NB; body += refresh_threads) {
            const uint n = atomic_load_explicit(&contacts_of_body[body], memory_order_relaxed);
            if (n != 0u) { atomic_fetch_add_explicit(&bodies_carrying[min(n, uint(NCOL))], 1u, memory_order_relaxed); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (worker == 0u) {
            palette = choose_palette(bodies_carrying);
            store(&schedule[S_META + 7u], palette);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // In order, on one thread: contacts are sorted by body pair, so a pair's points and a
        // body's pairs come together, and their dependency chains are too long for parallel
        // rounds to pay. The other threads fetch each block's bodies for it and store its colors,
        // so the one thread works from threadgroup memory. The contacts within their gaps are
        // colored first and get the low colors; the rest follow. A contact with no exact color
        // free takes the batch its index picks, which deals a body's surplus evenly and keeps a
        // pair's points in different batches.
        for (uint pass = 0; pass < 2u; pass++) {
            for (uint base = 0u; base < found; base += refresh_threads) {
                const uint c = base + worker, o = 1u + c * candidate_records;
                bool mine = false;
                if (c < found) {
                    const float4 ids = candidates[o + 2u];
                    const int a = int(ids.x), b = int(ids.y);
                    mine = (candidates[o].w <= candidates[o + 5u].z) == (pass == 0u);
                    const bool dropped = candidates[o + 5u].z == never;
                    block[worker] = (!mine || dropped || bodies.same_articulation(a, b)) ? uint(uncolored) : (uint(a + 1) | (uint(b + 1) << 16));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (worker == 0u) {
                    const uint n = min(uint(refresh_threads), found - base), exact = palette;
                    for (uint i = 0; i < n; i++) {
                        const uint key = block[i];
                        if (key == uncolored) { block[i] = 0u; continue; }
                        const uint color = first_free_color(body_colors, int(key & 0xffffu) - 1, int(key >> 16) - 1, exact);
                        block[i] = color != NCOL ? color : exact + (base + i) % NBATCH;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (mine) { candidates[o + 5u].w = float(block[worker]); }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
    if (worker == 0u) { candidate_count = uint(candidates[0].x); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = candidate_count;
    const uint per_thread = (count + refresh_threads - 1u) / refresh_threads;
    const uint first = min(worker * per_thread, count), end = min(first + per_thread, count);

    // Refresh this thread's candidates in place and count the ones within their gaps.
    uint kept = 0u;
    for (uint c = first; c < end; c++) {
        const uint o = 1u + c * candidate_records;
        const float4 ids = candidates[o + 2u];
        const float3 normal = candidates[o + 1u].xyz;
        const float3 on_a = to_world(poses, int(ids.x), candidates[o + 6u].xyz);
        const float3 on_b = to_world(poses, int(ids.y), candidates[o + 7u].xyz);
        const float gap = dot(normal, on_b - on_a);
        candidates[o] = float4(0.5f * (on_a + on_b), gap);
        if (gap <= candidates[o + 5u].z) { kept++; }
    }
    // Exclusive prefix sum of the counts over the threadgroup.
    const uint inclusive = simd_prefix_inclusive_sum(kept);
    if (worker % 32u == 31u) { group_sums[worker / 32u] = inclusive; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (worker < 32u) { group_sums[worker] = simd_prefix_exclusive_sum(group_sums[worker]); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint slot = inclusive - kept + group_sums[worker / 32u];
    if (worker == refresh_threads - 1u) { store(&counters[1], slot + kept); }

    for (uint c = first; c < end; c++) {
        const uint o = 1u + c * candidate_records;
        if (!(candidates[o].w <= candidates[o + 5u].z)) { continue; }
        for (uint q = 0; q < 5u; q++) { contacts[slot * 5u + q] = candidates[o + q]; }
        contacts[MAXC * 5u + slot] = candidates[o + 5u];
        slot++;
    }
}

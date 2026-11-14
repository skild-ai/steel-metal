// Contacts once per frame.
//
// Shapes, broad phase and narrow phase run in a frame's first substep, and again in a later one
// only when the solve asks (a body outran what the last detection allowed for, Solve.metal). They
// find candidates: every contact that can come within its shapes' gaps before the next detection,
// which is a margin widened by how fast the pair is closing (NarrowPhase.metal). This stage keeps
// the candidates and, each substep, hands them to prepare with their gaps as they are now:
//
// - after a detection: store every candidate with its two witness points, each in its body's frame;
// - every substep (contact_update): move the witnesses with the bodies, take the gap along the
//   detection's normal, and write the candidates the reduction kept to `contacts`, in order, as
//   the contact list.
//
// The list is therefore the same contacts in the same places in every substep until the next
// detection, and only their points and gaps change. Prepare builds a working row for a contact
// that is within its gap and an inert one otherwise (Prepare.metal, build_row), so the solver sees
// what a detection in every substep would give it from the same contact points, a pair that
// closes between detections is caught when it does, and everything prepare derives from which
// contacts there are (body pairs, row order, colors) is built once per detection.
// schedule[S_META + 4] tells prepare whether this substep's list is a new one.
//
// After a detection the candidates are also colored, once, for every substep until the next one
// (Prepare.metal, "Colors and batches"): a contact keeps its color whichever substeps it is in.
//
// A candidate is eight records: the five of a contact, the shapes' friction pair with the gap the
// shapes allow in z and the contact's color in w, the witness on body a with the candidate's place
// in the contact list in w, and the witness on body b. The header record holds the candidates
// found, the contacts the narrow phase emitted, and the length of the contact list.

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

// Whether a body's contacts hold every one of the first `palette` colors.
static inline bool holds_every_color(BODY_SCRATCH uint* body_colors, int body, uint palette) {
    for (uint w = 0; w * 32u < palette; w++) {
        const uint all = palette < w * 32u + 32u ? ~(0xffffffffu << (palette - w * 32u)) : 0xffffffffu;
        if ((body_colors[uint(body) * NCOLW + w] & all) != all) { return false; }
    }
    return true;
}

// A contact's bid in a coloring round: distinct for every contact and never zero. The contacts
// within their gaps bid above the others. Below that the heavier pairs bid higher, in steps of
// a factor of the square root of two in the pair's reduced mass (a body nothing can move counts
// as infinitely heavy): when a body carries more contacts than there are exact colors, the ones
// that bear its load keep them, and the surplus that goes to the batches is its lightest
// partners. A carton held by a gripper keeps the finger contacts exact while the cereal in it
// shares it. Among equals the bids are hashed, which keeps the chains of contacts waiting on
// each other short.
static inline uint priority(Bodies bodies, uint contact, int a, int b, bool within_gap) {
    const float compliance = (bodies.is_fixed(a) ? 0.0f : bodies.inverse_mass(a)) + (bodies.is_fixed(b) ? 0.0f : bodies.inverse_mass(b));
    const uint heaviness = compliance > 0 ? uint(clamp(32.0f - floor(2.0f * log2(compliance)), 1.0f, 62.0f)) : 63u;
    return (within_gap ? 0x80000000u : 0u) | (heaviness << 25) | ((contact * 0x9e3779b1u) & 0x1ffffffu);
}

// The color field of a candidate that waits for a color.
constant float uncolored = -1.0f;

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
    // Once the palette is chosen the same words hold each body's highest bid of a coloring round.
    BODY_SCRATCH atomic_uint* highest_bid = contacts_of_body;
    threadgroup atomic_uint bodies_carrying[NCOL + 1u];  // bodies by the contacts they carry
    threadgroup atomic_uint waiting;                     // contacts a coloring round left uncolored
    threadgroup uint palette;
    threadgroup uint group_sums[32];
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
        // Color in rounds. Each uncolored contact bids its priority on its two bodies; the one
        // that holds the highest bid on both takes the lowest color neither body holds, and the
        // rest wait for the next round. A body's contacts are therefore colored one a round, by
        // one thread each, and the result does not depend on how the threads are scheduled. A
        // contact on a body that already holds every exact color takes the batch its index picks,
        // without waiting, as does one whose two bodies hold them all between them: that deals
        // a body's surplus evenly and keeps a pair's points in different batches. Priorities
        // put the contacts within their gaps first, so they get the low colors, and are hashed
        // below that, which keeps the chains of contacts waiting on each other short.
        for (uint c = worker; c < found; c += refresh_threads) {
            const uint o = 1u + c * candidate_records;
            const float4 ids = candidates[o + 2u];
            const bool colored = candidates[o + 5u].z != never && !bodies.same_articulation(int(ids.x), int(ids.y));
            candidates[o + 5u].w = colored ? uncolored : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device);
        const uint exact = palette;
        while (true) {
            for (uint body = worker; body < NB; body += refresh_threads) { atomic_store_explicit(&highest_bid[body], 0u, memory_order_relaxed); }
            if (worker == 0u) { atomic_store_explicit(&waiting, 0u, memory_order_relaxed); }
            threadgroup_barrier(mem_flags::mem_device); threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = worker; c < found; c += refresh_threads) {
                const uint o = 1u + c * candidate_records;
                if (candidates[o + 5u].w != uncolored) { continue; }
                const float4 ids = candidates[o + 2u];
                const int a = int(ids.x), b = int(ids.y);
                if ((a >= 0 && holds_every_color(body_colors, a, exact)) || (b >= 0 && holds_every_color(body_colors, b, exact))) {
                    candidates[o + 5u].w = float(exact + c % NBATCH);
                    continue;
                }
                const uint bid = priority(bodies, c, a, b, candidates[o].w <= candidates[o + 5u].z);
                if (a >= 0) { atomic_fetch_max_explicit(&highest_bid[uint(a)], bid, memory_order_relaxed); }
                if (b >= 0) { atomic_fetch_max_explicit(&highest_bid[uint(b)], bid, memory_order_relaxed); }
            }
            threadgroup_barrier(mem_flags::mem_device); threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = worker; c < found; c += refresh_threads) {
                const uint o = 1u + c * candidate_records;
                if (candidates[o + 5u].w != uncolored) { continue; }
                const float4 ids = candidates[o + 2u];
                const int a = int(ids.x), b = int(ids.y);
                const uint bid = priority(bodies, c, a, b, candidates[o].w <= candidates[o + 5u].z);
                if ((a >= 0 && atomic_load_explicit(&highest_bid[uint(a)], memory_order_relaxed) != bid)
                    || (b >= 0 && atomic_load_explicit(&highest_bid[uint(b)], memory_order_relaxed) != bid)) {
                    atomic_fetch_add_explicit(&waiting, 1u, memory_order_relaxed);
                    continue;
                }
                const uint color = first_free_color(body_colors, a, b, exact);
                candidates[o + 5u].w = float(color != NCOL ? color : exact + c % NBATCH);
            }
            threadgroup_barrier(mem_flags::mem_device); threadgroup_barrier(mem_flags::mem_threadgroup);
            // Every thread reads the count before the next round clears it.
            const uint left = atomic_load_explicit(&waiting, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (left == 0u) { break; }
        }
        threadgroup_barrier(mem_flags::mem_device);
        // Where each kept candidate goes in the contact list, for every substep until the next
        // detection: its rank among the kept ones, in the w of its witness on a.
        const uint per_thread = (found + refresh_threads - 1u) / refresh_threads;
        const uint first = min(worker * per_thread, found), end = min(first + per_thread, found);
        uint kept = 0u;
        for (uint c = first; c < end; c++) { if (candidates[1u + c * candidate_records + 5u].z != never) { kept++; } }
        const uint inclusive = simd_prefix_inclusive_sum(kept);
        if (worker % 32u == 31u) { group_sums[worker / 32u] = inclusive; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (worker < 32u) { group_sums[worker] = simd_prefix_exclusive_sum(group_sums[worker]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint slot = inclusive - kept + group_sums[worker / 32u];
        if (worker == refresh_threads - 1u) { candidates[0].z = float(slot + kept); }
        for (uint c = first; c < end; c++) {
            const uint o = 1u + c * candidate_records;
            if (candidates[o + 5u].z == never) { continue; }
            candidates[o + 6u].w = float(slot);
            slot++;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
    // Every substep: the length of the contact list, which the solve cleared, and whether the list
    // is a new one.
    if (worker == 0u) {
        store(&counters[1], uint(candidates[0].z));
        store(&schedule[S_META + 4u], detected);
    }
}

constant uint update_threads = 256u;

// Every substep, over as many threadgroups as the host chose (each thread takes every
// stride-th candidate): move a kept candidate's witnesses with its bodies, take the gap along the
// detection's normal, and write it to its place in the contact list.
kernel void contact_update(const device float4* poses [[buffer(2)]],
                           device float4* contacts [[buffer(6)]],
                           const device float4* candidates [[buffer(12)]],
                           constant uint& groups [[buffer(16)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint worker [[thread_index_in_threadgroup]]) {
    const uint found = uint(candidates[0].x), stride = groups * update_threads;
    for (uint c = group.x * update_threads + worker; c < found; c += stride) {
        const uint o = 1u + c * candidate_records;
        const float4 margin = candidates[o + 5u];
        if (margin.z == never) { continue; }
        const float4 ids = candidates[o + 2u], on_a_local = candidates[o + 6u];
        const float3 normal = candidates[o + 1u].xyz;
        const float3 on_a = to_world(poses, int(ids.x), on_a_local.xyz);
        const float3 on_b = to_world(poses, int(ids.y), candidates[o + 7u].xyz);
        const uint slot = uint(on_a_local.w);
        contacts[slot * 5u] = float4(0.5f * (on_a + on_b), dot(normal, on_b - on_a));
        for (uint q = 1u; q < 5u; q++) { contacts[slot * 5u + q] = candidates[o + q]; }
        contacts[MAXC * 5u + slot] = margin;
    }
}

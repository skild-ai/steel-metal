// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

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
//   detection's normal, and write each contact's point and gap in place.
//
// The contact list is therefore the detection's sorted contacts, in the same places in every
// substep until the next detection, and only their points and gaps change. Prepare builds a working row for a contact
// that is within its gap and an inert one otherwise (Prepare.metal, build_row), so the solver sees
// what a detection in every substep would give it from the same contact points, a pair that
// closes between detections is caught when it does, and everything prepare derives from which
// contacts there are (body pairs, row order, colors) is built once per detection.
// schedule[S_META + 4] tells prepare whether this substep's list is a new one.
//
// After a detection the candidates are also colored, once, for every substep until the next one
// (Prepare.metal, "Colors"): the candidates within their gaps take exact colors, greedy first fit
// in a fixed hashed order of their indices; the rest wait in the tail (Common.metal, tail_color).
//
// A candidate is eight records: the five of a contact, the shapes' friction pair with the gap the
// shapes allow in z and the contact's color in w, and the witness on body a and on body b. The
// header record holds the candidates found and the contacts the narrow phase emitted.

constant uint candidate_records = 8u;
// The gap of a contact that reduction dropped: nothing is within it.
constant float never = -1e30f;

static inline float3 to_local(const device float4* poses, int body, float3 p) {
    if (body < 0) {
        return p;
    }
    return rotate_inverse(poses[P_BODY + uint(body) * 2u + 1u], p - poses[P_BODY + uint(body) * 2u].xyz);
}
static inline float3 to_world(const device float4* poses, int body, float3 p) {
    if (body < 0) {
        return p;
    }
    return poses[P_BODY + uint(body) * 2u].xyz + rotate(poses[P_BODY + uint(body) * 2u + 1u], p);
}

// Greedy first fit over the first `palette` colors: the lowest one neither body holds, which both
// then hold. World geometry (a negative body) never conflicts. NCOL when the two hold every one of
// them between them.
static inline uint first_free_color(BODY_SCRATCH uint* body_colors, int a, int b, uint palette) {
    for (uint w = 0; w * 32u < palette; w++) {
        uint used = 0u;
        if (a >= 0) {
            used |= body_colors[uint(a) * NCOLW + w];
        }
        if (b >= 0) {
            used |= body_colors[uint(b) * NCOLW + w];
        }
        if (palette < w * 32u + 32u) {
            used |= 0xffffffffu << (palette - w * 32u);
        }
        if (used != 0xffffffffu) {
            const uint k = ctz(~used);
            if (a >= 0) {
                body_colors[uint(a) * NCOLW + w] |= 1u << k;
            }
            if (b >= 0) {
                body_colors[uint(b) * NCOLW + w] |= 1u << k;
            }
            return w * 32u + k;
        }
    }
    return NCOL;
}

// Whether a body's contacts hold every one of the first `palette` colors.
static inline bool holds_every_color(BODY_SCRATCH uint* body_colors, int body, uint palette) {
    for (uint w = 0; w * 32u < palette; w++) {
        const uint all = palette < w * 32u + 32u ? ~(0xffffffffu << (palette - w * 32u)) : 0xffffffffu;
        if ((body_colors[uint(body) * NCOLW + w] & all) != all) {
            return false;
        }
    }
    return true;
}

// At most this many coloring rounds; the jobs still waiting then take batches (overflow_color),
// so a coloring always ends. Hashed bids make long waiting chains rare.
constant uint color_rounds = 256u;

// The color of a candidate's work record while it waits for one; of a candidate that gets none
// (dropped by the reduction, or inside one articulation, whose rows are dense); and of one that
// was not within its gap at the detection, which waits in the tail.
enum : uint { uncolored = 0xffffffffu, no_color = 0xfffffffeu, late = 0xfffffffdu };

// How many exact colors to use, from the number of bodies carrying each number of contacts
// within their gaps (the last bucket holds every body with NCOL or more). The batches that follow
// the exact colors trade exactness for a shorter sweep, so only outliers go there: in scenes with
// at least 50 active bodies, the palette fits all but one body in fifty; in smaller scenes, every
// body keeps exact colors whenever all fit within `limit`, while a body that already exceeds
// `limit` (a pile on one container, as in `brick_pour`) still acts as a single outlier so batches
// shorten the sweep instead of pinning the palette at `limit`. The palette is used only when it
// and the batches together are shorter than the palette every body would fit.
static inline uint choose_palette(threadgroup atomic_uint* bodies_carrying) {
    const uint limit = tail_color - NBATCH;
    uint largest = 0u, carrying = 0u;
    for (uint n = 1u; n <= NCOL; n++) {
        const uint bodies = atomic_load_explicit(&bodies_carrying[n], memory_order_relaxed);
        carrying += bodies;
        if (bodies != 0u) {
            largest = n;
        }
    }
    if (largest <= NBATCH) {
        return tail_color;
    }
    const uint outliers = max(carrying / 50u, largest > limit ? 1u : 0u);
    // Walking down from the top bucket, bodies_over is the number of bodies carrying more than k.
    uint palette = min(largest, limit), bodies_over = 0u;
    for (uint k = NCOL; k >= 1u; k--) {
        if (bodies_over > outliers) {
            break;
        }
        if (k <= limit && k + NBATCH < largest) {
            palette = k;
        }
        bodies_over += atomic_load_explicit(&bodies_carrying[k], memory_order_relaxed);
    }
    return (NB <= 32u && palette >= largest) ? tail_color : max(palette, 1u);
}

// The batch of a contact that finds no exact color: the palette always leaves room for the
// batches before the tail (choose_palette). Hash the run head so distinct shape pairs spread
// across batches while consecutive contacts of one run take distinct batches.
static inline uint overflow_color(uint exact, uint first, uint contact) {
    if (exact > tail_color - NBATCH) { return tail_color; }
    const uint start = hash(first) % NBATCH;
    return exact + (start + (contact - first)) % NBATCH;
}

// What a detection does to the candidates, as loops over every `stride`-th candidate or body from
// `first`: one threadgroup runs them in turn with barriers between (contact_refresh), and a scene
// of thousands of bodies runs each over many threadgroups (refresh_wide).
struct Refresh {
    const device float4* scene_f;
    const device float4* poses;
    const device float4* contacts;
    device atomic_uint* schedule;
    device float4* candidates;
    // Per body: the exact colors its contacts hold, and how many contacts it carries; once the
    // palette is chosen the second holds each body's highest bid of a coloring round.
    BODY_SCRATCH uint* body_colors;
    BODY_SCRATCH atomic_uint* contacts_of_body;
    // The contacts a coloring round left uncolored, and whether the coloring is finished.
    device atomic_uint* waiting;
    device uint4* work;

    // Store every candidate with its two witness points, each in its body's frame.
    void store_candidates(uint first, uint stride, uint found, bool reuse) const {
        for (uint c = first; c < found; c += stride) {
            const uint o = 1u + c * candidate_records;
            for (uint q = 0; q < 5u; q++) {
                candidates[o + q] = contacts[c * 5u + q];
            }
            // A contact the reduction dropped (Prepare.metal, reduce_pass) stays in its place, so
            // the order holds, with a gap it can never be within.
            const bool kept = atomic_load_explicit(&schedule[S_ROWOF + c], memory_order_relaxed) != 0u;
            candidates[o + 5u] = kept ? contacts[MAXC * 5u + c] : float4(0, 0, never, 0);
            const float4 point = contacts[c * 5u];
            const float3 normal = contacts[c * 5u + 1u].xyz;
            const auto ids = ManifoldContactIDs::from_storage(contacts[c * 5u + 2u]);
#if REFRESH_SPHERE_PLANE
            if (reuse) {
                const uint sa = ids.words.y, sb = ids.words.z;
                const uint ra = SF_SHAPE + sa * 7u, rb = SF_SHAPE + sb * 7u;
                const float ka = scene_f[ra + 3u].x, kb = scene_f[rb + 3u].x;
                if ((ka == 1 && kb == 4) || (ka == 4 && kb == 1)) {
                    // A sphere's support follows its center and the plane normal under rotation.
                    // Store the center and plane equation in their owners' frames. The signed
                    // radius records which body owns the sphere; ordinary point witnesses use zero.
                    const uint shape = ka == 1 ? sa : sb, record = ka == 1 ? ra : rb;
                    const float radius = scene_f[record + 3u].y + scene_f[record + 1u].w;
                    if (radius > 0) {
                        const int sphere = int(scene_f[record].x);
                        const bool sphereA = sphere == ids.a();
                        const int plane = sphereA ? ids.b() : ids.a();
                        const float3 outward = sphereA ? -normal : normal;
                        const float3 planePoint = point.xyz - outward * (0.5f * point.w);
                        const float3 localNormal = plane < 0 ? outward : rotate_inverse(poses[P_BODY + uint(plane)*2u+1u], outward);
                        candidates[o + 6u] = float4(to_local(poses, sphere, poses[P_SHAPE + shape*2u].xyz),
                                                    sphereA ? radius : -radius);
                        candidates[o + 7u] = float4(localNormal, dot(localNormal, to_local(poses, plane, planePoint)));
                        continue;
                    }
                }
            }
#endif
            candidates[o + 6u] = float4(to_local(poses, ids.a(), point.xyz - normal * (0.5f * point.w)), 0);
            candidates[o + 7u] = float4(to_local(poses, ids.b(), point.xyz + normal * (0.5f * point.w)), 0);
        }
    }
    void clear_bodies(uint first, uint stride) const {
        for (uint i = first; i < NBP * NCOLW; i += stride) {
            body_colors[i] = 0u;
        }
        for (uint i = first; i < NBP; i += stride) {
            atomic_store_explicit(&contacts_of_body[i], 0u, memory_order_relaxed);
        }
    }
    // The coloring works on one small record per candidate, so that a round reads little: its two
    // conflict bodies (plus one, zero for none), its bid, and its color, or `uncolored` while it
    // waits, `late` for a candidate not within its gap now and `no_color` for one with no row
    // (dropped by the reduction, or inside one articulation).
    //
    // Only the candidates within their gaps take exact colors, greedy first fit in the order of
    // their bids: of two jobs that conflict, the one with the higher bid takes its color first, so
    // the parallel rounds give exactly the colors of the greedy first fit taken one job at a time
    // in that order. Heavier pairs (smaller reduced compliance; fixed bodies count as infinitely
    // heavy) bid higher in steps of sqrt(2), so when a body overflows into batches its load-bearing
    // contacts (supports, gripper fingers) keep exact colors while lighter partners (such as cereal
    // inside a held carton) share the batches. Within a heaviness bucket, bids use a 26-bit
    // odd-multiplier bijection across the full 1 << 26 contact range, approximating the golden-ratio
    // spacing of the 31-bit 0x9e3779b1u hash so conflict chains stay short; heaviness >= 1 keeps
    // every run-head bid nonzero so 0 remains reserved for run continuations. Consecutive contacts
    // of the same shape pair (one contact manifold) bid as one job so planar face patches stay
    // ordered, while multi-hull compound grips (distinct shape pairs) interleave across both sides
    // of a pinch.
#if HAS_MESH_SDF
    // The geometry kind of a contact's shape (narrow phase records valid shape indices).
    uint shape_kind(uint shape) const { return uint(scene_f[SF_SHAPE + shape * 7u + 6u].x); }
    bool touches_mesh_sdf(ManifoldContactIDs ids) const {
        return shape_kind(ids.words.y) == geometry_mesh_sdf || shape_kind(ids.words.z) == geometry_mesh_sdf;
    }
#endif
    void mark_uncolored(uint first, uint stride, uint found) const {
        const Bodies bodies{scene_f};
        for (uint c = first; c < found; c += stride) {
            const uint o = 1u + c * candidate_records;
            const auto ids = ManifoldContactIDs::from_storage(candidates[o + 2u]);
            const int a = bodies.contact_conflict_body(ids.a()), b = bodies.contact_conflict_body(ids.b());
            const bool rows = candidates[o + 5u].z != never && !bodies.dense_contact(ids.a(), ids.b());
            const bool live = rows && candidates[o].w <= candidates[o + 5u].z;
            const float compliance =
                (bodies.is_fixed(ids.a()) ? 0.0f : bodies.inverse_mass(ids.a())) +
                (bodies.is_fixed(ids.b()) ? 0.0f : bodies.inverse_mass(ids.b()));
            const uint heaviness = compliance > 0
                ? uint(clamp(32.0f - floor(2.0f * log2(compliance)), 1.0f, 62.0f)) : 63u;
            uint bid = (heaviness << 26) | ((c * 0x00f1bbcdu) & 0x03ffffffu);
            if (live && c > 0u) {
                const uint prev = o - candidate_records;
                const auto old = ManifoldContactIDs::from_storage(candidates[prev + 2u]);
                bool same_patch = old.a() == ids.a() && old.b() == ids.b() && all(old.words.yz == ids.words.yz);
#if HAS_MESH_SDF
                if (same_patch && a >= 0 && b >= 0 && (touches_mesh_sdf(ids) || touches_mesh_sdf(old))) {
                    const uint kind_a = shape_kind(ids.words.y), kind_b = shape_kind(ids.words.z);
                    if (kind_b == geometry_mesh_sdf && kind_a > 1u && kind_a != geometry_mesh_sdf) same_patch = false;
                }
#endif
                if (same_patch && candidates[prev + 5u].z != never
                    && candidates[prev].w <= candidates[prev + 5u].z) {
                    bid = 0u;
                }
            }
            work[c] = uint4(uint(a + 1), uint(b + 1), bid, live ? uint(uncolored) : rows ? uint(late) : uint(no_color));
        }
    }
    // A coloring round, in three loops. Each uncolored job bids on its two bodies; the one that
    // holds the highest bid on both takes the lowest exact color neither body holds, and the rest
    // wait for the next round. A body's jobs are therefore colored one a round, by one thread
    // each, and the result does not depend on how the threads are scheduled. A job on a body that
    // already holds every exact color overflows without waiting (overflow_color), as does one
    // whose two bodies hold them all between them.
    void reset_bids(uint first, uint stride) const {
        for (uint body = first; body < NB; body += stride) {
            atomic_store_explicit(&contacts_of_body[body], 0u, memory_order_relaxed);
        }
    }
    uint run_end(uint first, uint found) const {
        uint end = first + 1u;
        while (end < found && work[end].z == 0u) { ++end; }
        return end;
    }
    // Device rounds publish through work. Local rounds already hold the end of the run
    // and can commit the final colors straight to the candidates.
    template<bool publish, bool saturated>
    void finish_run(uint4 w, uint first, uint bound, uint exact) const {
        const int a = int(w.x) - 1, b = int(w.y) - 1;
        const uint end = publish ? bound : run_end(first, bound);
        for (uint c = first; c < end; ++c) {
            const uint next = saturated ? uint(NCOL) : first_free_color(body_colors, a, b, exact);
            const uint color = next != NCOL ? next : overflow_color(exact, first, c);
            if (publish) { candidates[1u + c * candidate_records + 5u].w = float(color); }
            else         { work[c].w = color; }
        }
    }
    template<bool publish>
    bool bid_run(uint4 w, uint c, uint bound, uint exact) const {
        const int a = int(w.x) - 1, b = int(w.y) - 1;
        if ((a >= 0 && holds_every_color(body_colors, a, exact)) ||
            (b >= 0 && holds_every_color(body_colors, b, exact))) {
            finish_run<publish, true>(w, c, bound, exact);
            return false;
        }
        if (a >= 0) { atomic_fetch_max_explicit(&contacts_of_body[uint(a)], w.z, memory_order_relaxed); }
        if (b >= 0) { atomic_fetch_max_explicit(&contacts_of_body[uint(b)], w.z, memory_order_relaxed); }
        return true;
    }
    template<bool publish>
    bool take_run(uint4 w, uint c, uint bound, uint exact) const {
        const int a = int(w.x) - 1, b = int(w.y) - 1;
        if ((a >= 0 && atomic_load_explicit(&contacts_of_body[uint(a)], memory_order_relaxed) != w.z) ||
            (b >= 0 && atomic_load_explicit(&contacts_of_body[uint(b)], memory_order_relaxed) != w.z)) {
            return false;
        }
        finish_run<publish, false>(w, c, bound, exact);
        return true;
    }
    void bid(uint first, uint stride, uint found, uint exact) const {
        for (uint c = first; c < found; c += stride) {
            const uint4 w = work[c];
            if (w.z != 0u && w.w == uncolored) { bid_run<false>(w, c, found, exact); }
        }
    }
    void take_colors(uint first, uint stride, uint found, uint exact) const {
        for (uint c = first; c < found; c += stride) {
            const uint4 w = work[c];
            if (w.z != 0u && w.w == uncolored && !take_run<false>(w, c, found, exact)) {
                atomic_fetch_add_explicit(&waiting[0], 1u, memory_order_relaxed);
            }
        }
    }
    // A candidate's color as stored: a color, the tail, or zero for one with no row.
    static float stored_color(uint color) {
        return color == no_color ? 0.0f : color == late ? float(tail_color) : float(color);
    }
#if !BIG && !WIDE
    // Keep each lane's contact-order runs through the bidding rounds. Only its owner
    // can change the run, and the disjoint runs can publish their final colors directly.
    void color_local_runs(uint worker, uint found, uint exact, threadgroup atomic_uint& left) const {
        uint4 jobs[refresh_runs_per_thread] = {};
        for (uint i = 0; i < refresh_runs_per_thread; ++i) {
            const uint c = worker + i * refresh_threads;
            if (c >= found) { continue; }
            const uint4 w = work[c];
            if (w.w != uncolored) {
                candidates[1u + c * candidate_records + 5u].w = stored_color(w.w);
            } else if (w.z != 0u) {
                jobs[i] = uint4(w.xyz, run_end(c, found));
            }
        }
        for (uint round = 0; round < color_rounds; ++round) {
            reset_bids(worker, refresh_threads);
            if (worker == 0u) { atomic_store_explicit(&left, 0u, memory_order_relaxed); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < refresh_runs_per_thread; ++i) {
                const uint4 w = jobs[i];
                if (w.z == 0u) { continue; }
                if (!bid_run<true>(w, worker + i * refresh_threads, w.w, exact)) { jobs[i].z = 0u; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < refresh_runs_per_thread; ++i) {
                const uint4 w = jobs[i];
                if (w.z == 0u) { continue; }
                if (take_run<true>(w, worker + i * refresh_threads, w.w, exact)) { jobs[i].z = 0u; }
                else { atomic_fetch_add_explicit(&left, 1u, memory_order_relaxed); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint pending = atomic_load_explicit(&left, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (pending == 0u) { return; }
        }
        for (uint i = 0; i < refresh_runs_per_thread; ++i) {
            const uint4 w = jobs[i];
            if (w.z != 0u) { finish_run<true, true>(w, worker + i * refresh_threads, w.w, exact); }
        }
    }
#endif
    // The colors go to the candidates, where each substep's contact list takes them from.
    void store_colors(uint first, uint stride, uint found) const {
        for (uint c = first; c < found; c += stride) {
            candidates[1u + c * candidate_records + 5u].w = stored_color(work[c].w);
        }
    }
    // Rounds until no contact waits, in one threadgroup.
#if !BIG && !WIDE
    void color_remaining(uint worker, uint found, uint exact, threadgroup atomic_uint& tg_left) const {
        for (uint round = 0; round < color_rounds; ++round) {
            reset_bids(worker, refresh_threads);
            if (worker == 0u) {
                atomic_store_explicit(&tg_left, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bid(worker, refresh_threads, found, exact);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = worker; c < found; c += refresh_threads) {
                const uint4 w = work[c];
                if (w.z != 0u && w.w == uncolored && !take_run<false>(w, c, found, exact)) {
                    atomic_fetch_add_explicit(&tg_left, 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint left = atomic_load_explicit(&tg_left, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (left == 0u) {
                break;
            }
        }
        finish_waiting(worker, found, exact);
        threadgroup_barrier(mem_flags::mem_device);
    }
    // After the last round: the jobs still waiting take batches.
    void finish_waiting(uint worker, uint found, uint exact) const {
        for (uint c = worker; c < found; c += refresh_threads) {
            const uint4 w = work[c];
            if (w.z != 0u && w.w == uncolored) { finish_run<false, true>(w, c, found, exact); }
        }
    }
#else
    void color_remaining(uint worker, uint found, uint exact, uint rounds_done = 0u) const {
        for (uint round = rounds_done; round < color_rounds; ++round) {
            reset_bids(worker, refresh_threads);
            if (worker == 0u) {
                atomic_store_explicit(&waiting[0], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            bid(worker, refresh_threads, found, exact);
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            take_colors(worker, refresh_threads, found, exact);
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Every thread reads the count before the next round clears it.
            const uint left = atomic_load_explicit(&waiting[0], memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_device);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (left == 0u) {
                break;
            }
        }
        // After the last round: the jobs still waiting take batches.
        for (uint c = worker; c < found; c += refresh_threads) {
            const uint4 w = work[c];
            if (w.z != 0u && w.w == uncolored) { finish_run<false, true>(w, c, found, exact); }
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
#endif
    // How many contacts within their gaps each conflict body carries (contacts_of_body, cleared
    // by clear_bodies), for the palette.
    void count_live(uint first, uint stride, uint found) const {
        const Bodies bodies{scene_f};
        for (uint c = first; c < found; c += stride) {
            const uint o = 1u + c * candidate_records;
            const auto ids = ManifoldContactIDs::from_storage(candidates[o + 2u]);
            // Dropped candidates have a gap they are never within.
            if (bodies.dense_contact(ids.a(), ids.b()) || candidates[o].w > candidates[o + 5u].z) continue;
            const int a = bodies.contact_conflict_body(ids.a()), b = bodies.contact_conflict_body(ids.b());
            if (a >= 0) atomic_fetch_add_explicit(&contacts_of_body[uint(a)], 1u, memory_order_relaxed);
            if (b >= 0) atomic_fetch_add_explicit(&contacts_of_body[uint(b)], 1u, memory_order_relaxed);
        }
    }
    // The palette (S_META + 7: the exact colors; the batches follow them), from the number of bodies
    // carrying each number of contacts within their gaps; the rounds start with nothing waiting.
    uint size_palette(uint worker, threadgroup atomic_uint* bodies_carrying, threadgroup uint& palette) const {
        for (uint i = worker; i <= NCOL; i += refresh_threads) {
            atomic_store_explicit(&bodies_carrying[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint body = worker; body < NB; body += refresh_threads) {
            const uint n = atomic_load_explicit(&contacts_of_body[body], memory_order_relaxed);
            if (n != 0u) {
                atomic_fetch_add_explicit(&bodies_carrying[min(n, uint(NCOL))], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (worker == 0u) {
            palette = choose_palette(bodies_carrying);
            atomic_store_explicit(&schedule[S_META + 7u], palette, memory_order_relaxed);
            atomic_store_explicit(&waiting[0], 0u, memory_order_relaxed);
            atomic_store_explicit(&waiting[1], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return palette;
    }
};

#define REFRESH_ARGUMENTS                                                                                              \
    const device float4 *scene_f [[buffer(0)]], const device float4 *poses [[buffer(2)]],                              \
        device atomic_uint *counters [[buffer(4)]], device float4 *contacts [[buffer(6)]],                             \
        device atomic_uint *schedule [[buffer(7)]], device atomic_uint *stats [[buffer(11)]],                          \
        device float4 *candidates [[buffer(12)]], device uint *color_scratch [[buffer(13)]],                           \
        device atomic_uint *count_scratch [[buffer(14)]], device uint4 *coloring_work [[buffer(5)]],                   \
        constant StepParams &params [[buffer(15)]]

// What every substep needs from this stage, by one thread: whether this substep detected (the
// solve set counters[3]; prepare reads schedule[S_META + 4]), and the length of the contact list,
// which the solve cleared. After a detection the header record takes the candidate count, and
// what the narrow phase emitted, which is more when the capacity was exceeded.
static inline void open_refresh(device atomic_uint* counters,
                                device atomic_uint* schedule,
                                device atomic_uint* stats,
                                device float4* candidates) {
    const uint detected = atomic_exchange_explicit(&counters[3], 0u, memory_order_relaxed);
    if (detected != 0u) {
        const uint emitted = load(&counters[1]);
        candidates[0] = float4(float(min(emitted, uint(MAXC))), float(emitted), 0, 0);
        // The host reads the peak number of contacts detected: past MAXC the rest were dropped.
        atomic_fetch_max_explicit(&stats[10], emitted, memory_order_relaxed);
#if FAMILY_STATUS
        if (emitted > MAXC) flag_global_contact_loss(counters);
#endif
    }
    store(&counters[1], uint(candidates[0].x));
    store(&schedule[S_META + 4u], detected);
}

#if WIDE

// One threadgroup, on a scene of thousands of bodies, where the host sequences this stage
// (PrepareStep): what every substep needs, then the coloring's start, then whatever the
// coloring rounds dispatched over many threadgroups left uncolored.
kernel void contact_refresh(REFRESH_ARGUMENTS,
                            constant PrepareStep& step [[buffer(16)]],
                            uint worker [[thread_index_in_threadgroup]],
                            uint3 batchGroup [[threadgroup_position_in_grid]],
                            constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], batchGroup.z);
    poses = batch_const_plane(poses, planeStrides[2], batchGroup.z);
    counters = batch_plane(counters, planeStrides[4], batchGroup.z);
    contacts = batch_plane(contacts, planeStrides[6], batchGroup.z);
    schedule = batch_plane(schedule, planeStrides[7], batchGroup.z);
    stats = batch_plane(stats, planeStrides[11], batchGroup.z);
    candidates = batch_plane(candidates, planeStrides[12], batchGroup.z);
    color_scratch = batch_plane(color_scratch, planeStrides[13], batchGroup.z);
    count_scratch = batch_plane(count_scratch, planeStrides[14], batchGroup.z);
    coloring_work = batch_plane(coloring_work, planeStrides[5], batchGroup.z);
    threadgroup atomic_uint bodies_carrying[NCOL + 1u]; // bodies by the contacts they carry
    threadgroup uint palette;
    const Refresh stage{scene_f,      poses,         contacts,      schedule,
                        candidates,   color_scratch, count_scratch, count_scratch + NBP,
                        coloring_work};
    if (step.part == refresh_open) {
        if (worker == 0u) {
            open_refresh(counters, schedule, stats, candidates);
        }
        return;
    }
    if (load(&schedule[S_META + 4u]) == 0u) {
        return;
    }
    if (step.part == refresh_palette) {
        stage.size_palette(worker, bodies_carrying, palette);
    } else {
        stage.color_remaining(worker, uint(candidates[0].x), load(&schedule[S_META + 7u]), step.groups);
    }
}

// One of the stage's loops (step.part) over step.groups threadgroups: each thread takes every
// (step.groups * wide_threads)-th candidate or body. A coloring round's loops return at once
// when the round before left nothing uncolored.
kernel void refresh_wide(REFRESH_ARGUMENTS,
                         constant PrepareStep& step [[buffer(16)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint worker [[thread_index_in_threadgroup]],
                         constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], group.z);
    poses = batch_const_plane(poses, planeStrides[2], group.z);
    counters = batch_plane(counters, planeStrides[4], group.z);
    contacts = batch_plane(contacts, planeStrides[6], group.z);
    schedule = batch_plane(schedule, planeStrides[7], group.z);
    stats = batch_plane(stats, planeStrides[11], group.z);
    candidates = batch_plane(candidates, planeStrides[12], group.z);
    color_scratch = batch_plane(color_scratch, planeStrides[13], group.z);
    count_scratch = batch_plane(count_scratch, planeStrides[14], group.z);
    coloring_work = batch_plane(coloring_work, planeStrides[5], group.z);
    if (load(&schedule[S_META + 4u]) == 0u) {
        return;
    }
    const Refresh stage{scene_f,      poses,         contacts,      schedule,
                        candidates,   color_scratch, count_scratch, count_scratch + NBP,
                        coloring_work};
    const uint first = group.x * wide_threads + worker, stride = step.groups * wide_threads;
    const uint found = uint(candidates[0].x), exact = load(&schedule[S_META + 7u]);
    device atomic_uint* finished = count_scratch + NBP + 1u;
    if (step.part == refresh_store) {
        stage.store_candidates(first, stride, found, params.detection_slack >= 0);
        stage.clear_bodies(first, stride);
    } else if (step.part == refresh_count) {
        stage.count_live(first, stride, found);
    } else if (step.part == refresh_mark) {
        stage.mark_uncolored(first, stride, found);
    } else if (step.part == refresh_store_colors) {
        stage.store_colors(first, stride, found);
    } else if (step.part == refresh_first_reset || step.part == refresh_reset) {
        // One thread closes the round before: nothing left waiting means the coloring is finished.
        if (first == 0u) {
            const uint left = atomic_exchange_explicit(&count_scratch[NBP], 0u, memory_order_relaxed);
            if (step.part == refresh_reset && left == 0u) {
                atomic_store_explicit(finished, 1u, memory_order_relaxed);
            }
        }
        stage.reset_bids(first, stride);
    } else if (atomic_load_explicit(finished, memory_order_relaxed) == 0u) {
        if (step.part == refresh_bid) {
            stage.bid(first, stride, found, exact);
        } else {
            stage.take_colors(first, stride, found, exact);
        }
    }
}

#else

// One threadgroup of refresh_threads threads.
kernel void contact_refresh(REFRESH_ARGUMENTS, uint worker [[thread_index_in_threadgroup]],
                            uint3 batchGroup [[threadgroup_position_in_grid]],
                            constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    scene_f = batch_const_plane(scene_f, planeStrides[0], batchGroup.z);
    poses = batch_const_plane(poses, planeStrides[2], batchGroup.z);
    counters = batch_plane(counters, planeStrides[4], batchGroup.z);
    contacts = batch_plane(contacts, planeStrides[6], batchGroup.z);
    schedule = batch_plane(schedule, planeStrides[7], batchGroup.z);
    stats = batch_plane(stats, planeStrides[11], batchGroup.z);
    candidates = batch_plane(candidates, planeStrides[12], batchGroup.z);
    color_scratch = batch_plane(color_scratch, planeStrides[13], batchGroup.z);
    count_scratch = batch_plane(count_scratch, planeStrides[14], batchGroup.z);
    coloring_work = batch_plane(coloring_work, planeStrides[5], batchGroup.z);
#if BIG
    device uint* body_colors = color_scratch;
    device atomic_uint* contacts_of_body = count_scratch;
#else
    threadgroup uint body_colors[NBP * NCOLW];
    threadgroup atomic_uint contacts_of_body[NBP];
#endif
    threadgroup atomic_uint bodies_carrying[NCOL + 1u]; // bodies by the contacts they carry
    threadgroup uint palette;
    if (worker == 0u) {
        open_refresh(counters, schedule, stats, candidates);
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (load(&schedule[S_META + 4u]) == 0u) {
        return;
    }
    const Refresh stage{scene_f,      poses,       contacts,         schedule,
                        candidates,   body_colors, contacts_of_body, count_scratch + NBP,
                        coloring_work};
    const uint found = uint(candidates[0].x);
    stage.store_candidates(worker, refresh_threads, found, params.detection_slack >= 0);
    stage.clear_bodies(worker, refresh_threads);
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    stage.count_live(worker, refresh_threads, found);
    const uint exact = stage.size_palette(worker, bodies_carrying, palette);
    stage.mark_uncolored(worker, refresh_threads, found);
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if !BIG && !WIDE
    threadgroup atomic_uint local_left;
    if (found <= refresh_runs_per_thread * refresh_threads) {
        stage.color_local_runs(worker, found, exact, local_left);
        return;
    }
    stage.color_remaining(worker, found, exact, local_left);
#else
    stage.color_remaining(worker, found, exact);
#endif
    stage.store_colors(worker, refresh_threads, found);
}

#endif

// Every substep, over as many threadgroups as the host chose (each thread takes every
// stride-th candidate): move a candidate's witnesses with its bodies, take the gap along the
// detection's normal, and write the contact's point and gap. The rest of the contact is as the
// detection left it. A candidate the reduction dropped keeps a gap it is never within.
kernel void contact_update(const device float4* poses [[buffer(2)]],
                           device float4* contacts [[buffer(6)]],
                           const device float4* candidates [[buffer(12)]],
                           constant uint& groups [[buffer(16)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint worker [[thread_index_in_threadgroup]],
                           constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    poses = batch_const_plane(poses, planeStrides[2], group.z);
    contacts = batch_plane(contacts, planeStrides[6], group.z);
    candidates = batch_const_plane(candidates, planeStrides[12], group.z);
    const uint found = uint(candidates[0].x), stride = groups * wide_threads;
    for (uint c = group.x * wide_threads + worker; c < found; c += stride) {
        const uint o = 1u + c * candidate_records;
        const auto ids = ManifoldContactIDs::from_storage(candidates[o + 2u]);
        const float3 normal = candidates[o + 1u].xyz;
#if REFRESH_SPHERE_PLANE
        const float4 support = candidates[o + 6u];
        if (support.w != 0) {
            const bool sphereA = support.w > 0;
            const int sphere = sphereA ? ids.a() : ids.b(), plane = sphereA ? ids.b() : ids.a();
            const float4 equation = candidates[o + 7u];
            const float3 outward = plane < 0 ? equation.xyz : rotate(poses[P_BODY + uint(plane)*2u+1u], equation.xyz);
            const float3 origin = plane < 0 ? float3(0) : poses[P_BODY + uint(plane)*2u].xyz;
            const float3 center = to_world(poses, sphere, support.xyz);
            const float radius = abs(support.w);
            const float gap = dot(outward, center - origin) - equation.w - radius;
            contacts[c * 5u] = float4(center - outward * (radius + 0.5f * gap), gap);
            contacts[c * 5u + 1u].xyz = sphereA ? -outward : outward;
            contacts[MAXC * 5u + c] = candidates[o + 5u];
            continue;
        }
#endif
        const float3 on_a = to_world(poses, ids.a(), candidates[o + 6u].xyz);
        const float3 on_b = to_world(poses, ids.b(), candidates[o + 7u].xyz);
        contacts[c * 5u] = float4(contact_midpoint(on_a, on_b), contact_gap(on_a, on_b, normal));
        contacts[MAXC * 5u + c] = candidates[o + 5u];
    }
}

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
// A candidate is eight records: the five of a contact, the shapes' friction pair with the gap the
// shapes allow in z, and the witness on body a and on body b.

constant uint refresh_threads = 1024u;
constant uint candidate_records = 8u;

static inline float3 to_local(const device float4* poses, int body, float3 p) {
    if (body < 0) { return p; }
    return rotate_inverse(poses[P_BODY + uint(body) * 2u + 1u], p - poses[P_BODY + uint(body) * 2u].xyz);
}
static inline float3 to_world(const device float4* poses, int body, float3 p) {
    if (body < 0) { return p; }
    return poses[P_BODY + uint(body) * 2u].xyz + rotate(poses[P_BODY + uint(body) * 2u + 1u], p);
}

// One threadgroup of refresh_threads threads; thread t handles a contiguous run of candidates so
// that the kept ones stay in order.
kernel void contact_refresh(const device float4* poses [[buffer(2)]],
                            device atomic_uint* counters [[buffer(4)]],
                            device float4* contacts [[buffer(6)]],
                            device float4* candidates [[buffer(12)]],
                            constant StepParams& params [[buffer(15)]],
                            uint worker [[thread_index_in_threadgroup]]) {
    threadgroup uint kept_before[refresh_threads];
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
        if (worker == 0u) { candidates[0] = float4(float(found), float(emitted), 0, 0); }
        for (uint c = worker; c < found; c += refresh_threads) {
            const uint o = 1u + c * candidate_records;
            for (uint q = 0; q < 5u; q++) { candidates[o + q] = contacts[c * 5u + q]; }
            candidates[o + 5u] = contacts[MAXC * 5u + c];
            const float4 point = contacts[c * 5u];
            const float3 normal = contacts[c * 5u + 1u].xyz;
            const float4 ids = contacts[c * 5u + 2u];
            candidates[o + 6u] = float4(to_local(poses, int(ids.x), point.xyz - normal * (0.5f * point.w)), 0);
            candidates[o + 7u] = float4(to_local(poses, int(ids.y), point.xyz + normal * (0.5f * point.w)), 0);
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

// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// Each sorted row tests the current competitors in its body-pair run. A single
// winning slot proves survival, including exact score/identity ties.
static inline uint sorted_body_pair(const device float4* contacts, uint c) {
    return ManifoldContactIDs::from_storage(contacts[5u * c + 2u]).words.x;
}

kernel void key_contact_runs(const device float4* scene_f [[buffer(0)]],
                             const device float4* poses [[buffer(2)]],
                             device atomic_uint* counters [[buffer(4)]],
                             const device float4* contacts [[buffer(6)]],
                             device ReductionKey* keys [[buffer(14)]],
                             uint3 pos [[thread_position_in_grid]],
                             uint3 grid [[threads_per_grid]],
                             uint width [[threads_per_simdgroup]],
                             constant ulong* strides [[buffer(20)]]) {
    counters = batch_plane(counters, strides[4], pos.z);
    if (load(counters + 3u) == 0u)
        return;
    scene_f = batch_const_plane(scene_f, strides[0], pos.z);
    poses = batch_const_plane(poses, strides[2], pos.z);
    contacts = batch_const_plane(contacts, strides[6], pos.z);
    keys = batch_plane(keys, strides[14], pos.z);
    const uint count = min(load(counters + 1u), uint(MAXC));
    for (uint c = pos.x; c < count; c += grid.x) {
        // Bound the local search by one SIMD group. The ordinary grouped reducer handles
        // a long run, using the same compatible scores and the same survivor order.
        if (c + width < count && sorted_body_pair(contacts, c) == sorted_body_pair(contacts, c + width)) {
            store(counters + 14u, 1u);
        }
        keys[c] = colored_reduction_key(contacts, scene_f, poses, c);
    }
}

kernel void certify_contact_runs(device atomic_uint* counters [[buffer(4)]],
                                 const device float4* contacts [[buffer(6)]],
                                 device ReductionKey* keys [[buffer(14)]],
                                 uint3 pos [[thread_position_in_grid]],
                                 uint3 grid [[threads_per_grid]],
                                 constant ulong* strides [[buffer(20)]]) {
    counters = batch_plane(counters, strides[4], pos.z);
    if (load(counters + 3u) == 0u || load(counters + 14u) != 0u)
        return;
    contacts = batch_const_plane(contacts, strides[6], pos.z);
    keys = batch_plane(keys, strides[14], pos.z);
    device uint* kept = reinterpret_cast<device uint*>(keys + MAXC);
    const uint count = min(load(counters + 1u), uint(MAXC));
    for (uint c = pos.x; c < count; c += grid.x) {
        const uint pair = sorted_body_pair(contacts, c);
        uint first = c, end = c + 1u;
        while (first > 0u && sorted_body_pair(contacts, first - 1u) == pair)
            --first;
        while (end < count && sorted_body_pair(contacts, end) == pair)
            ++end;
        if (COMPL == 1u || end - first == 1u) {
            kept[c] = 1u;
            continue;
        }
        const ReductionKey own = keys[c];
        const uint qmax = own.gap > 0.0f ? 7u : 13u;
        bool keep = false;
        for (uint slot = 0u; slot < qmax; ++slot) {
            const uint2 score = reduction_score(own, slot);
            if (score.y == 0u)
                continue;
            bool wins = true;
            for (uint j = first; j < end; ++j) {
                if (j == c || any(keys[j].group != own.group))
                    continue;
                const uint2 rival = reduction_score(keys[j], slot);
                if (rival.x > score.x || (rival.x == score.x && rival.y > score.y)) {
                    wins = false;
                    break;
                }
            }
            if (wins) {
                keep = true;
                break;
            }
        }
        kept[c] = uint(keep);
    }
}

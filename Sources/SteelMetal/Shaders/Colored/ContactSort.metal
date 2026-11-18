// The contact sort: put the narrow phase's contacts in a canonical order, so the solve does not depend on
// which thread wrote which contact. Keys order contacts by body pair, then feature, then a hash of
// the contact point, then arrival index (so keys are distinct).
//
// A contact is five float4 in `raw` (and in `contacts` after the sort), followed in the same
// buffers by one float4 of shape friction per contact at MAXC * 5.
// Blocks of CSB contacts are sorted in threadgroup memory by a bitonic network; with more than one
// block, contact_sort_merge then ranks every key against the other blocks.

// At or below this many contacts, one block ranks them directly.
constant uint small_count = 512u;
// The merge runs MAXC / 1024 threadgroups of 256 threads; each thread takes every merge_threads-th key.
constant uint merge_threads = MAXC / 4u;

static inline uint4 sort_key(const device float4* raw, uint contact) {
    const float4 point = raw[contact * 5u];
    const float4 ids = raw[contact * 5u + 2u];
    const uint pair = uint(int(ids.x) + 1) | (uint(int(ids.y) + 1) << 16);
    const uint feature = uint(ids.z) | (uint(ids.w) << 16);
    const uint bits = hash(hash(hash(as_type<uint>(point.x)) ^ as_type<uint>(point.y)) ^ as_type<uint>(point.z))
                      ^ as_type<uint>(point.w);
    return uint4(pair, feature, bits, contact);
}
static inline bool key_greater(uint4 a, uint4 b) {
    if (a.x != b.x) {
        return a.x > b.x;
    }
    if (a.y != b.y) {
        return a.y > b.y;
    }
    if (a.z != b.z) {
        return a.z > b.z;
    }
    return a.w > b.w;
}
static inline void place(device float4* contacts, const device float4* raw, uint slot, uint contact) {
    for (uint q = 0; q < 5u; q++) {
        contacts[slot * 5u + q] = raw[contact * 5u + q];
    }
    contacts[MAXC * 5u + slot] = raw[MAXC * 5u + contact];
}

// CSB / 2 threads per threadgroup, one threadgroup per block.
kernel void contact_sort_blocks(device atomic_uint* counters [[buffer(4)]],
                                device float4* contacts [[buffer(6)]],
                                device uint4* sorted_keys [[buffer(13)]],
                                const device float4* raw [[buffer(14)]],
                                uint3 block [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    counters = batch_plane(counters, planeStrides[4], block.z);
    contacts = batch_plane(contacts, planeStrides[6], block.z);
    sorted_keys = batch_plane(sorted_keys, planeStrides[13], block.z);
    raw = batch_const_plane(raw, planeStrides[14], block.z);
    threadgroup uint4 keys[CSB];
    const uint stride = CSB / 2u;
    const uint count = min(load(&counters[1]), uint(MAXC));
    const uint base = block.x * CSB;
    if (base >= count) {
        return;
    }
    const uint in_block = min(uint(CSB), count - base);
    uint padded = 2u;
    for (uint r = 0; r < 12u && padded < in_block; r++) {
        padded <<= 1;
    }
    for (uint q = t; q < padded; q += stride) {
        keys[q] = q < in_block ? sort_key(raw, base + q) : uint4(0xffffffffu);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (count <= small_count) {
        // Few contacts: a key's slot is the number of smaller keys.
        for (uint q = t; q < count; q += stride) {
            const uint4 key = keys[q];
            uint rank = 0;
            for (uint j = 0; j < count; j++) {
                if (key_greater(key, keys[j])) {
                    rank++;
                }
            }
            place(contacts, raw, rank, key.w);
        }
        return;
    }
    for (uint k = 2u; k <= padded; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint q = t; q < padded / 2u; q += stride) {
                const uint i = 2u * j * (q / j) + q % j, l = i + j;
                const uint4 a = keys[i], b = keys[l];
                if (key_greater(a, b) == ((i & k) == 0u)) {
                    keys[i] = b;
                    keys[l] = a;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (count <= CSB) {
        for (uint q = t; q < in_block; q += stride) {
            place(contacts, raw, q, keys[q].w);
        }
        return;
    }
    for (uint q = t; q < in_block; q += stride) {
        sorted_keys[base + q] = keys[q];
    }
}

// Number of keys below `key` in the sorted block of `n` keys at `base`.
static inline uint keys_below(const device uint4* sorted_keys, uint base, uint n, uint4 key) {
    uint lo = 0, hi = n;
    for (uint r = 0; r < 16u && lo < hi; r++) {
        const uint mid = (lo + hi) / 2u;
        if (key_greater(key, sorted_keys[base + mid])) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

kernel void contact_sort_merge(device atomic_uint* counters [[buffer(4)]],
                               device float4* contacts [[buffer(6)]],
                               const device uint4* sorted_keys [[buffer(13)]],
                               const device float4* raw [[buffer(14)]],
                               uint3 cell [[thread_position_in_grid]],
                               uint3 batchGroup [[threadgroup_position_in_grid]],
                               constant ulong* planeStrides [[buffer(20)]]) {
    // Select this world before any reads, writes, or stage-object construction.
    counters = batch_plane(counters, planeStrides[4], batchGroup.z);
    contacts = batch_plane(contacts, planeStrides[6], batchGroup.z);
    sorted_keys = batch_const_plane(sorted_keys, planeStrides[13], batchGroup.z);
    raw = batch_const_plane(raw, planeStrides[14], batchGroup.z);
    const uint count = min(load(&counters[1]), uint(MAXC));
    if (count <= CSB) {
        return;
    }
    for (uint i = cell.x; i < count; i += merge_threads) {
        const uint4 key = sorted_keys[i];
        const uint own = i / CSB;
        uint slot = i - own * CSB;
        for (uint b = 0; b * CSB < count; b++) {
            if (b != own) {
                slot += keys_below(sorted_keys, b * CSB, min(uint(CSB), count - b * CSB), key);
            }
        }
        place(contacts, raw, slot, key.w);
    }
}

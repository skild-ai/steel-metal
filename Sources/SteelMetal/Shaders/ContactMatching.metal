struct MatchParams { uint capacity; float distance2, normalDot; uint bodyFrame; };

kernel void match_clear(constant MatchParams& p [[buffer(0)]], device MatchSample* now [[buffer(1)]],
                        device atomic_uint* heads [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.capacity) return;
    now[i].id.x = 0;
    atomic_store_explicit(heads+i, 0, memory_order_relaxed);
}
kernel void match_index(constant MatchParams& p [[buffer(0)]], device MatchSample* now [[buffer(1)]],
                        device atomic_uint* heads [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.capacity || !now[i].id.x) return;
    match_insert(i, p.capacity, now, heads);
}
// A resident restore can move a world and swap the two generation buffers.
// Rebuild the lookup and rebase indices in copied samples before the next match.
kernel void match_rebase(constant MatchParams& p [[buffer(0)]], device MatchSample* samples [[buffer(1)]],
                         device atomic_uint* heads [[buffer(3)]], constant uint& worldStride [[buffer(5)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= p.capacity) return;
    atomic_store_explicit(heads+i, 0, memory_order_relaxed);
    if (!samples[i].id.x) return;
    const uint world = i / worldStride;
    samples[i].id.x = world + 1;
    if (samples[i].link.z >= 0) samples[i].link.z = int(world * worldStride + uint(samples[i].link.z) % worldStride);
}
kernel void match_probe(constant MatchParams& p [[buffer(0)]], device MatchSample* now [[buffer(1)]],
                        const device MatchSample* old [[buffer(2)]], const device uint* oldHeads [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.capacity || !now[i].id.x) return;
    match_find(i, p.capacity, p.distance2, p.normalDot, p.bodyFrame, now, old, oldHeads);
}
kernel void match_resolve(constant MatchParams& p [[buffer(0)]], device MatchSample* now [[buffer(1)]],
                          const device MatchSample* old [[buffer(2)]], const device uint* heads [[buffer(3)]],
                          const device uint* oldHeads [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.capacity || !now[i].id.x) return;
    match_claim(i, p.capacity, now, old, heads, oldHeads);
}

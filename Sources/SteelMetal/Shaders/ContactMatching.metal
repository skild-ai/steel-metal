struct MatchParams { uint capacity; float distance2, normalDot; uint bodyFrame; };

inline uint match_bucket(uint3 id, uint capacity) {
    uint h = (id.x * 73856093u) ^ (id.y * 19349663u) ^ (id.z * 83492791u);
    return h % capacity;
}

kernel void match_clear(constant MatchParams& p [[buffer(0)]], device MatchSample* now [[buffer(1)]],
                        device atomic_uint* heads [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.capacity) return;
    now[i].id.x = 0;
    atomic_store_explicit(heads+i, 0, memory_order_relaxed);
}
kernel void match_index(constant MatchParams& p [[buffer(0)]], device MatchSample* now [[buffer(1)]],
                        device atomic_uint* heads [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.capacity || !now[i].id.x) return;
    const uint bucket = match_bucket(now[i].id.xyz, p.capacity);
    now[i].link.x = int(atomic_exchange_explicit(heads+bucket, i+1, memory_order_relaxed)) - 1;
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
inline float match_distance(float3 diff) { return dot(diff, diff); }
kernel void match_probe(constant MatchParams& p [[buffer(0)]], device MatchSample* now [[buffer(1)]],
                        const device MatchSample* old [[buffer(2)]], const device uint* oldHeads [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.capacity || !now[i].id.x) return;
    const MatchSample entry = now[i];
    const uint bucket = match_bucket(entry.id.xyz, p.capacity);
    float distance = p.distance2;
    int best = -1;
    for (int j = int(oldHeads[bucket])-1; j >= 0; j = old[j].link.x) {
        const MatchSample other = old[j];
        if (any(other.id.xyz != entry.id.xyz)) continue;
        if (best == -1) best = -2;
        float d = INFINITY;
        if (dot(entry.normal.xyz,other.normal.xyz) >= p.normalDot)
            d = match_distance(entry.midpoint.xyz-other.midpoint.xyz);
        if (p.bodyFrame && dot(entry.normalA.xyz,other.normalA.xyz) >= p.normalDot && dot(entry.normalB.xyz,other.normalB.xyz) >= p.normalDot)
            d = min(d, max(match_distance(entry.localA.xyz-other.localA.xyz),match_distance(entry.localB.xyz-other.localB.xyz)));
        // Newton's sorted previous pair range selects the last subkey on an exact distance tie.
        if (d < distance || (d == distance && (best < 0 || other.id.w > old[best].id.w ||
                (other.id.w == old[best].id.w && j > best)))) { distance = d; best = j; }
    }
    now[i].link.y = best;
    now[i].midpoint.w = distance;
}
kernel void match_resolve(constant MatchParams& p [[buffer(0)]], device MatchSample* now [[buffer(1)]],
                          const device MatchSample* old [[buffer(2)]], const device uint* heads [[buffer(3)]],
                          const device uint* oldHeads [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.capacity || !now[i].id.x) return;
    const uint4 own = now[i].id;
    const uint bucket = match_bucket(own.xyz, p.capacity);
    int match = now[i].link.y;
    uint rank = 0;
    for (int j = int(heads[bucket])-1; j >= 0; j = now[j].link.x) {
        if (any(now[j].id.xyz != own.xyz) || uint(j) == i) continue;
        const bool first = now[j].id.w < own.w || (now[j].id.w == own.w && uint(j) < i);
        rank += uint(first);
        if (match >= 0 && now[j].link.y == match &&
            (now[j].midpoint.w < now[i].midpoint.w || (now[j].midpoint.w == now[i].midpoint.w && first))) match = -2;
    }
    now[i].link.z = match;
    if (match >= 0) { now[i].link.w = old[match].link.w; return; }
    // Choose the rank-th token absent from the preceding generation. Even two geometrically
    // broken points whose producer subkeys agree must not inherit one another's warm impulses.
    for (uint token = 0;; ++token) {
        bool used = false;
        for (int j = int(oldHeads[bucket])-1; j >= 0 && !used; j = old[j].link.x)
            used = all(old[j].id.xyz == own.xyz) && uint(old[j].link.w) == token;
        if (!used && rank-- == 0) { now[i].link.w = int(token); return; }
    }
}

inline uint match_bucket(uint3 id, uint capacity) {
    uint h = (id.x * 73856093u) ^ (id.y * 19349663u) ^ (id.z * 83492791u);
    return h % capacity;
}

inline void match_insert(uint i, uint capacity, device MatchSample* now, device atomic_uint* heads) {
    const uint bucket = match_bucket(now[i].id.xyz, capacity);
    now[i].link.x = int(atomic_exchange_explicit(heads+bucket, i+1, memory_order_relaxed)) - 1;
}

inline float match_distance(float3 diff) { return dot(diff, diff); }

inline void match_find(uint i, uint capacity, float distance2, float normalDot, bool bodyFrame,
                       device MatchSample* now, const device MatchSample* old, const device uint* oldHeads) {
    const MatchSample entry = now[i];
    const uint bucket = match_bucket(entry.id.xyz, capacity);
    float distance = distance2;
    int best = -1;
    for (int j = int(oldHeads[bucket])-1; j >= 0; j = old[j].link.x) {
        const MatchSample other = old[j];
        if (any(other.id.xyz != entry.id.xyz)) continue;
        if (best == -1) best = -2;
        float d = INFINITY;
        if (dot(entry.normal.xyz,other.normal.xyz) >= normalDot)
            d = match_distance(entry.midpoint.xyz-other.midpoint.xyz);
        if (bodyFrame && dot(entry.normalA.xyz,other.normalA.xyz) >= normalDot && dot(entry.normalB.xyz,other.normalB.xyz) >= normalDot)
            d = min(d, max(match_distance(entry.localA.xyz-other.localA.xyz),match_distance(entry.localB.xyz-other.localB.xyz)));
        // Newton's sorted previous pair range selects the last subkey on an exact distance tie.
        if (d < distance || (d == distance && (best < 0 || other.id.w > old[best].id.w ||
                (other.id.w == old[best].id.w && j > best)))) { distance = d; best = j; }
    }
    now[i].link.y = best;
    now[i].midpoint.w = distance;
}

inline void match_claim(uint i, uint capacity, device MatchSample* now, const device MatchSample* old,
                        const device uint* heads, const device uint* oldHeads) {
    const uint4 own = now[i].id;
    const uint bucket = match_bucket(own.xyz, capacity);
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

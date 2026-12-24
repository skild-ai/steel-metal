// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

// External producers emit separate manifolds for convex leaves. Assemble the Newton
// footprint in body-pair order, while leaving the original witnesses in the producer's
// layout for contact reporting, normal warm starts and the row allocator.
#if STEEL_COMPOUND_PATCH
struct SavedCompoundPair {
    int4 key;       // local body A/B and oriented collision leaf A/B
    float4 material;
    uint4 state;    // used anchors, witnesses, saved count (first record), previous timestep bits
    FrictionPatchPair history;
};
static_assert(sizeof(SavedCompoundPair) == 1040, "saved compound contact ABI");

inline bool compound_key_before(int4 a, int4 b) {
    if (a.x != b.x) return a.x < b.x;
    if (a.y != b.y) return a.y < b.y;
    if (a.z != b.z) return a.z < b.z;
    return a.w < b.w;
}

inline float4 compound_leaf(const device float4* table, int shape, uint lane) {
    // Negative leaf indices denote the built-in ground.
    return shape >= 0 ? table[2u * uint(shape) + lane] : float4(0);
}

inline bool compound_side_adjacent(int a, int b, const device float4* leaves) {
    if (a == b) return true;
    if (a < 0 || b < 0) return false;
    const float4 u = compound_leaf(leaves, a, 0), v = compound_leaf(leaves, b, 0);
    return friction_anchor::adjacent(u.xyz - v.xyz, u.w + v.w);
}

struct CompoundWitnesses {
    const device uint* order;
    device StagedPair* staged;
    const device float4* leaves;
    uint end;

    uint pair(uint i) const { return order[i / SLOTS_PER_PAIR]; }
    uint slot(uint i) const { return pair(i) * SLOTS_PER_PAIR + i % SLOTS_PER_PAIR; }
    device CompoundMember& member(uint i) const { return staged[pair(i)].patch[i % SLOTS_PER_PAIR]; }
    const device StagedContact& contact(uint i) const { return staged[pair(i)].contacts[i % SLOTS_PER_PAIR]; }
    float3 center(uint i) const { return contact_midpoint(contact(i).pointA.xyz, contact(i).pointB.xyz); }
    float gap(uint i) const { return dot(contact(i).normal.xyz, contact(i).pointB.xyz - contact(i).pointA.xyz); }
    float3 normal(uint i) const {
        const device StagedPair& source = staged[pair(i)];
        return source.patchOrientation * contact(i).normal.xyz;
    }
    uint2 shapes(uint i) const { return as_type<uint2>(staged[pair(i)].patchKey.zw); }
    float2 mu(uint i) const { return staged[pair(i)].patchMaterial.xy; }
    float2 angular(uint i) const { return staged[pair(i)].patchMaterial.zw; }
    bool adjacent(uint2 a, uint2 b) const {
        return compound_side_adjacent(as_type<int>(a.x), as_type<int>(b.x), leaves) &&
               compound_side_adjacent(as_type<int>(a.y), as_type<int>(b.y), leaves);
    }
    bool eligible(uint i) const { return (member(i).flags & patchEligible) != 0; }
    bool available(uint i) const { return (member(i).flags & patchWitness) && member(i).owner == ~0u; }
    bool has_torsion(uint) const { return false; }
    uint owner(uint i) const { return member(i).owner; }
    uint next(uint i) const { return member(i).next; }
    void claim(uint i, uint seed) const { member(i).owner = seed; member(i).next = end; }
    void link(uint from, uint to) const { member(from).next = to; }
};

struct CompoundAnchorHistory {
    device SavedCompoundPair* saved;
    uint stride;
    thread CompoundWitnesses* data;
    uint seed;
#if STEEL_RECORD_PULLBACK
    uint savedStart;
    int key(int i) const { return int(savedStart * SLOTS_PER_PAIR + i); }
#endif
    FrictionAnchorRecord at(int i) const { return saved[uint(i / SLOTS_PER_PAIR) * stride].history.records[i % SLOTS_PER_PAIR]; }
    bool wasFlipped(int i) const { return saved[uint(i / SLOTS_PER_PAIR) * stride].history.meta.z != 0; }
    bool valid(int i) const { return at(i).meta.x != 0; }
    bool available(int i) const {
        const device SavedCompoundPair& prev = saved[uint(i / SLOTS_PER_PAIR) * stride];
        if (!valid(i) || (prev.state.x & (1u << (i % SLOTS_PER_PAIR))) ||
            any(prev.material.xy != data->mu(seed))) return false;
        const uint2 shapes = as_type<uint2>(prev.key.zw);
        for (uint c = seed; c < data->end; c = data->next(c))
            if (data->adjacent(shapes, data->shapes(c))) return true;
        return false;
    }
    void consume(int i) const { saved[uint(i / SLOTS_PER_PAIR) * stride].state.x |= 1u << (i % SLOTS_PER_PAIR); }
};

// One owner per world makes a stable index of only the active compound manifolds.
// Merge runs avoid quadratic work when a large body touches many distinct partners.
kernel void steel_compound_order(constant Params& p [[buffer(0)]], device StagedPair* staged [[buffer(1)]],
    const device int* starts [[buffer(2)]], const device int* bodyA [[buffer(3)]], const device int* bodyB [[buffer(4)]],
    const device int* src [[buffer(5)]], const device RigidContactRecordGPU* records [[buffer(6)]],
    const device float4* shapes [[buffer(7)]], constant uint& stride [[buffer(8)]],
    const device int* identity [[buffer(9)]], const device FrictionPatchPair* history [[buffer(10)]],
    const device float4* angular [[buffer(11)]], const device float2* staticAngular [[buffer(12)]],
    device uint* work [[buffer(13)]], device atomic_uint* invalid [[buffer(14)]], uint w [[thread_position_in_grid]]) {
    if (w >= p.worldCount) return;
    const uint cap = p.compoundPatchCapacity;
    device uint* count = work + w * (2 * cap + 1);
    if (steel_sparse_aborted(p) || (p.mappedTotalPairs > 0 && uint(starts[p.worldCount]) > p.mappedTotalPairs)) {
        *count = 0;
        return;
    }
    device uint *order = count + 1, *temp = order + cap;
#if !STEEL_GLOBAL_CONTACT_SHAPES
    shapes += 2 * w * stride;
    const int bodies = int(p.bodyCount / p.worldCount);
#endif
    uint n = 0;
    for (int pair = starts[w]; pair < starts[w + 1]; ++pair) {
        device StagedPair& s = staged[pair];
        s.patchKey.x = INT_MIN;
        if (src[pair] < 0) continue;
        int2 sides = records[src[pair] * SLOTS_PER_PAIR].metadata.xy;
        if (any(sides < -1) || any(sides >= int(stride))) {
            atomic_fetch_add_explicit(invalid, 1u, memory_order_relaxed);
            for (uint k = 0; k < SLOTS_PER_PAIR; ++k) s.contacts[k].normal.w = 0;
            continue;
        }
        const int a = bodyA[pair], b = bodyB[pair];
        const bool flip = (a < 0 ? INT_MAX : a) > (b < 0 ? INT_MAX : b);
        if (flip) sides = sides.yx;
        const float4 ma = compound_leaf(shapes, sides.x, 1), mb = compound_leaf(shapes, sides.y, 1);
        if (ma.w == 0 && mb.w == 0) continue;
        const device FrictionPatchPair& old = history[steel_pair_slot(uint(identity[pair]), p.pairSlotStride, p.worldCount)];
        uint mask = as_type<uint>(old.extra.z) == p.stepIndex ? as_type<uint>(old.extra.y) : 0;
        const bool frozen = mask != 0;
        for (uint k = 0; k < SLOTS_PER_PAIR; ++k) if (s.contacts[k].normal.w != 0) mask |= 1u << k;
        if (mask == 0) continue;
        const int ca = flip ? b : a, cb = flip ? a : b;
#if STEEL_GLOBAL_CONTACT_SHAPES
        const int ba = ca >= 0 ? ca : -2 - (sides.x >= 0 ? as_type<int>(ma.z) : -1);
        const int bb = cb >= 0 ? cb : -2 - (sides.y >= 0 ? as_type<int>(mb.z) : -1);
#else
        const int ba = ca >= 0 ? ca % bodies : -2 - (sides.x >= 0 ? as_type<int>(ma.z) : -1);
        const int bb = cb >= 0 ? cb % bodies : -2 - (sides.y >= 0 ? as_type<int>(mb.z) : -1);
#endif
        s.patchKey = int4(ba, bb, sides);
        s.patchOrientation = flip ? 1.0f : -1.0f;
        s.patchRadius = max(friction_anchor::minimum_radius, min(ca >= 0 ? ma.y : INFINITY, cb >= 0 ? mb.y : INFINITY));
        s.patchMaterial = float4(sides.x >= 0 ? ma.x : p.groundFriction, sides.y >= 0 ? mb.x : p.groundFriction,
                                 steel_free_rigid_angular(p, s, a, b, angular, staticAngular));
        s.patchMask = mask;
        s.patchFrozen = frozen;
        for (uint k = 0; k < SLOTS_PER_PAIR; ++k)
            s.patch[k] = {~0u, ~0u, mask & (1u << k) ? patchWitness : 0u, -1, float4(0)};
        order[n++] = uint(pair);
    }
    *count = n;
    device uint *input = order, *output = temp;
    for (uint width = 1; width < n; width *= 2) {
        for (uint run = 0; run < n; run += 2 * width) {
            uint a = run, mid = min(run + width, n), b = mid, end = min(mid + width, n);
            for (uint j = run; j < end; ++j) {
                bool takeA = b == end || (a < mid && !compound_key_before(staged[input[b]].patchKey, staged[input[a]].patchKey));
                output[j] = takeA ? input[a++] : input[b++];
            }
        }
        device uint* swap = input; input = output; output = swap;
    }
    if (input != order) for (uint i = 0; i < n; ++i) order[i] = input[i];
}

kernel void steel_compound_build(constant Params& p [[buffer(0)]],
                                 device StagedPair* staged [[buffer(1)]],
                                 const device uint* work [[buffer(2)]],
                                 const device int* world [[buffer(3)]],
                                 const device int* starts [[buffer(4)]],
                                 const device int* bodyA [[buffer(5)]],
                                 const device int* bodyB [[buffer(6)]],
                                 const device int* identity [[buffer(7)]],
                                 const device float4* shapes [[buffer(8)]],
                                 constant uint& stride [[buffer(9)]],
                                 const device XForm* bodyQ [[buffer(10)]],
                                 device FrictionPatchPair* patches [[buffer(11)]],
                                 device SavedCompoundPair* saved [[buffer(12)]],
#if STEEL_RECORD_PULLBACK
                                 device SteelAnchorInput* anchorTape [[buffer(13)]],
#endif
                                 uint threadIndex [[thread_position_in_grid]]) {
    if (threadIndex >= p.pairCount) return;
    if (steel_sparse_aborted(p) || (p.mappedTotalPairs > 0 && uint(starts[p.worldCount]) > p.mappedTotalPairs)) return;
    const uint w = world[threadIndex], cap = p.compoundPatchCapacity;
    const device uint* count = work + w * (2 * cap + 1);
    const uint pos = threadIndex - starts[w], n = *count;
    if (pos >= n) return;
    const device uint* order = count + 1;
    const uint lead = order[pos];
    const int2 key = staged[lead].patchKey.xy;
    if (pos > 0 && all(staged[order[pos - 1]].patchKey.xy == key)) return;
    uint stop = pos + 1;
    while (stop < n && all(staged[order[stop]].patchKey.xy == key)) ++stop;
    const uint first = pos * SLOTS_PER_PAIR, end = stop * SLOTS_PER_PAIR;
    const uint savedStep = p.pairSlotStride > 0 ? p.worldCount : 1u;
    saved += p.pairSlotStride > 0 ? w : w * cap;
    const uint oldCount = min(saved[0].state.z, cap);
    uint lo = 0, hi = oldCount;
    while (lo < hi) {
        const uint mid = lo + (hi - lo) / 2;
        const int2 candidate = saved[mid * savedStep].key.xy;
        if (candidate.x < key.x || (candidate.x == key.x && candidate.y < key.y)) lo = mid + 1;
        else hi = mid;
    }
    uint oldEnd = lo;
    while (oldEnd < oldCount && all(saved[oldEnd * savedStep].key.xy == key)) ++oldEnd;
    if (lo < oldEnd && saved[lo * savedStep].history.meta.x + 1u != p.stepIndex) oldEnd = lo;
    const bool hasPrevious = oldEnd > lo;
    bool repeats = hasPrevious && oldEnd - lo == stop - pos;
    for (uint j = pos; repeats && j < stop; ++j) {
        const device StagedPair& s = staged[order[j]];
        const device SavedCompoundPair& prev = saved[(lo + j - pos) * savedStep];
        repeats = s.patchFrozen && all(s.patchKey == prev.key) && all(s.patchMaterial == prev.material)
            && popcount(s.patchMask) == popcount(prev.state.y);
    }
    const XForm unit = {float4(0),float4(0,0,0,1)};
    const int a = staged[lead].patchOrientation > 0 ? bodyB[lead] : bodyA[lead];
    const int b = staged[lead].patchOrientation > 0 ? bodyA[lead] : bodyB[lead];
    const XForm qa = a >= 0 ? bodyQ[a] : unit, qb = b >= 0 ? bodyQ[b] : unit;
    const float r = staged[lead].patchRadius;
    for (uint j = pos; j < stop; ++j) {
        const uint pair = order[j];
        const device StagedPair& s = staged[pair];
        device FrictionPatchPair& h = patches[steel_pair_slot(uint(identity[pair]), p.pairSlotStride, p.worldCount)];
        h.poseA = qa; h.poseB = qb;
        h.meta = uint4(p.stepIndex, w, s.patchOrientation > 0, popcount(s.patchMask));
        h.extra = float4(r, 0, 0, hasPrevious ? as_type<float>(saved[lo * savedStep].state.w) : 0);
        uint oldMask = repeats ? saved[(lo + j - pos) * savedStep].state.y : 0;
        for (uint k = 0; k < SLOTS_PER_PAIR; ++k) {
            h.records[k].meta = int4(0,-1,-1,0);
            if (!repeats || !(s.patchMask & (1u << k))) continue;
            uint hslot = ctz(oldMask); oldMask &= oldMask - 1;
            h.records[k] = saved[(lo + j - pos) * savedStep].history.records[hslot];
            h.records[k].meta.z = -1;
        }
    }
    if (repeats) return;
    for (uint j = lo; j < oldEnd; ++j) saved[j * savedStep].state.x = 0;
#if STEEL_GLOBAL_CONTACT_SHAPES
    CompoundWitnesses data = {order, staged, shapes, end};
#else
    CompoundWitnesses data = {order, staged, shapes + 2 * w * stride, end};
#endif
    float nearest = INFINITY;
    for (uint i = first; i < end; ++i) if (data.available(i)) nearest = min(nearest, data.gap(i));
    const float threshold = max(nearest, 0.0f) + friction_anchor::touch_tolerance * r;
    for (uint i = first; i < end; ++i)
        if (data.available(i) && data.gap(i) <= threshold && data.contact(i).material.x > 0)
            data.member(i).flags |= patchEligible;
    for (uint seed = first; seed < end; ++seed) {
        if (!data.available(seed)) continue;
        const uint members = friction_anchor::flood(data, seed, end, r);
#if STEEL_RECORD_PULLBACK
        friction_anchor::RecordFootprint<SteelAnchorInput> record{anchorTape, -staged[data.pair(seed)].patchOrientation};
#else
        friction_anchor::IgnoreFootprint record;
#endif
        const auto footprint = friction_anchor::footprint(data, seed, end, r, members, record);
        CompoundAnchorHistory previous = {saved + lo * savedStep, savedStep, &data, seed
#if STEEL_RECORD_PULLBACK
                                          , lo
#endif
        };
        for (uint j = 0; j < footprint.count; ++j) {
            const uint c = j == 0 ? footprint.first : footprint.second;
            const float3 location = j == 0 ? footprint.location0 : footprint.location1;
            const uint pair = data.pair(c), slot = c % SLOTS_PER_PAIR;
            device CompoundMember& member = data.member(c);
            member.location = float4(location,0);
            member.flags |= footprint.carry_only ? patchCarryOnly : patchAnchor;
            if (!footprint.carry_only && c == min(footprint.first,footprint.second)) member.flags |= patchAngular;
            FrictionPairContacts point;
            point.a = a; point.b = b; point.radius = r; point.flipped = staged[pair].patchOrientation > 0;
            point.normal[0] = data.normal(c);
            device FrictionAnchorRecord& record = patches[steel_pair_slot(uint(identity[pair]), p.pairSlotStride, p.worldCount)].records[slot];
            steel_friction_anchor(
                point, 0, location, int(seed), data.contact(c), bodyQ, previous, int(oldEnd - lo) * SLOTS_PER_PAIR,
                hasPrevious, hasPrevious ? saved[lo * savedStep].history.poseA : unit, hasPrevious ? saved[lo * savedStep].history.poseB : unit,
                max(p.contactMargin, 0.0f), footprint.carry_only, record
#if STEEL_RECORD_PULLBACK
                ,
                anchorTape + pair * SLOTS_PER_PAIR + slot, int(c)
#endif
            );
            record.normal.w = 1; // filtered compound anchors look up the linked load by their allocated normal row
            if (footprint.carry_only && !record.meta.w) record.meta.x = 0;
        }
    }
}

// Join only the normal rows that actually received capacity. The first allocated
// normal identifies the region for torsion; all its tangents see the same sum.
kernel void steel_compound_link(constant Params& p [[buffer(0)]], device StagedPair* staged [[buffer(1)]],
    const device uint* work [[buffer(2)]], const device int* world [[buffer(3)]], const device int* starts [[buffer(4)]],
    const device int* identity [[buffer(5)]], device FrictionPatchPair* patches [[buffer(6)]],
    device int* meta [[buffer(7)]], const device int* type [[buffer(8)]], const device int* parent [[buffer(9)]],
    device float* mu [[buffer(10)]], device float* rest [[buffer(11)]], uint threadIndex [[thread_position_in_grid]]) {
    if (threadIndex >= p.pairCount) return;
    if (steel_sparse_aborted(p) || (p.mappedTotalPairs > 0 && uint(starts[p.worldCount]) > p.mappedTotalPairs)) return;
    const uint w = world[threadIndex], pos = threadIndex - starts[w], base = w * MAX_ROWS;
    const device uint* count = work + w * (2 * p.compoundPatchCapacity + 1);
    if (pos >= *count) return;
    const device uint* order = count + 1;
    const uint pair = order[pos];
    device int* links = meta + p.worldCount * MAX_ROWS * 8u + base;
    for (uint k = 0; k < SLOTS_PER_PAIR; ++k) {
        const uint seed = pos * SLOTS_PER_PAIR + k;
        if (staged[pair].patch[k].owner != seed) continue;
        uint stop = pos + 1;
        while (stop < *count && all(staged[order[stop]].patchKey.xy == staged[pair].patchKey.xy)) ++stop;
        const uint end = stop * SLOTS_PER_PAIR;
        int first = -1, tail = -1, anchors = 0;
        for (uint c = seed; c < end; ) {
            const device CompoundMember& member = staged[order[c / SLOTS_PER_PAIR]].patch[c % SLOTS_PER_PAIR];
            if (member.normalRow >= 0) {
                if (first < 0) first = member.normalRow;
                else links[tail] = member.normalRow;
                tail = member.normalRow;
                if (member.flags & patchAnchor) ++anchors;
            }
            if (member.next <= c) break;
            c = member.next;
        }
        if (first < 0) continue;
        links[tail] = -1;
        for (uint c = seed; c < end; ) {
            const uint pc = order[c / SLOTS_PER_PAIR], slot = c % SLOTS_PER_PAIR;
            const device CompoundMember& member = staged[pc].patch[slot];
            const int row = member.normalRow;
            if (row >= 0) {
                meta[(base + row) * 8 + 5] = -1 - first;
                if (member.flags & patchCarryOnly) patches[steel_pair_slot(uint(identity[pc]), p.pairSlotStride, p.worldCount)].records[slot].meta.z = -2 - row;
                if (member.flags & patchAnchor) {
                    // Tangent and angular rows are contiguous behind this contact’s normal.
                    const float2 angular = staged[pc].patchMaterial.zw;
                    const uint width = 2u + ((member.flags & patchAngular) ? 2u * uint(angular.y > 0) + uint(angular.x > 0) : 0u);
                    for (uint offset = 1; offset <= width; ++offset) {
                        const uint g = base + uint(row) + offset;
                        if (parent[g] != row || (type[g] != ROW_FRICTION && type[g] != ROW_ROLLING && type[g] != ROW_SPIN)) break;
                        meta[g * 8 + 5] = -1 - first;
                        if (type[g] == ROW_FRICTION) { mu[g] /= float(anchors); rest[g] /= float(anchors); }
                    }
                }
            }
            if (member.next <= c) break;
            c = member.next;
        }
    }
}

kernel void steel_compound_save(constant Params& p [[buffer(0)]], const device StagedPair* staged [[buffer(1)]],
    const device uint* work [[buffer(2)]], const device int* identity [[buffer(3)]],
    const device FrictionPatchPair* patches [[buffer(4)]], device SavedCompoundPair* saved [[buffer(5)]],
    uint w [[thread_position_in_grid]]) {
    if (w >= p.worldCount) return;
    if (steel_sparse_aborted(p)) return;
    const uint cap = p.compoundPatchCapacity;
    const device uint* count = work + w * (2 * cap + 1);
    const uint n = *count;
    if (p.pairSlotStride > 0 && n > p.mappedPairSlots) return;
    const uint savedStep = p.pairSlotStride > 0 ? p.worldCount : 1u;
    saved += p.pairSlotStride > 0 ? w : w * cap;
    for (uint i = 0; i < n; ++i) {
        const uint pair = count[1 + i];
        saved[i * savedStep].key = staged[pair].patchKey;
        saved[i * savedStep].material = staged[pair].patchMaterial;
        saved[i * savedStep].state = uint4(0, staged[pair].patchMask, 0, as_type<uint>(p.dt));
        saved[i * savedStep].history = patches[steel_pair_slot(uint(identity[pair]), p.pairSlotStride, p.worldCount)];
    }
    saved[0].state.z = n;
}
#endif

constant float3 reduction_bins[20] = {float3(-0.57095543f, 0.75026579f, 0.33333337f),
                                      float3(-0.64404845f, 0.17218052f, 0.74535593f),
                                      float3(-0.86918069f, -0.36525859f, 0.33333330f),
                                      float3(-0.93522697f, -0.11932883f, -0.33333339f),
                                      float3(-0.75091368f, 0.57010308f, -0.33333336f),
                                      float3(0.36427171f, 0.86959472f, -0.33333337f),
                                      float3(-0.17291149f, 0.64385240f, -0.74535609f),
                                      float3(0.47113684f, 0.47167205f, 0.74535599f),
                                      float3(0.11826704f, 0.93536185f, 0.33333335f),
                                      float3(0.17291155f, -0.64385245f, 0.74535603f),
                                      float3(0.0f, 0.0f, 1.0f),
                                      float3(-0.11826707f, -0.93536184f, -0.33333335f),
                                      float3(-0.36427169f, -0.86959473f, 0.33333337f),
                                      float3(0.0f, 0.0f, -1.0f),
                                      float3(-0.47113677f, -0.47167196f, -0.74535609f),
                                      float3(0.93522695f, 0.11932898f, 0.33333339f),
                                      float3(0.75091367f, -0.57010306f, 0.33333340f),
                                      float3(0.57095545f, -0.75026579f, -0.33333334f),
                                      float3(0.64404840f, -0.17218051f, -0.74535597f),
                                      float3(0.86918063f, 0.36525872f, -0.33333332f)};

// A contact's reduction key: (smaller group, larger group, direction bin and cell), its position in
// the bin's plane, signed gap and a 31-bit identity of the position.
struct ReductionKey {
    uint3 group;
    float2 position;
    float gap;
    uint identity;
};

// A terrain/convex source pair keeps up to seven directional/depth winners per normal
// bin, plus the deepest witness in each occupied terrain-local voxel. Producer leaves
// only supply candidates; their individual manifolds do not define the retained patch.
struct TerrainWinners {
    enum : uint { binCount = 20, directions = 6, voxelCount = 100,
                  binsEnd = binCount * (directions + 1), predictiveStart = binsEnd + voxelCount,
#if STEEL_PREDICT_CONTACTS || HAS_PREDICT_CONTACTS
                  capacity = predictiveStart + directions + 1
#else
                  capacity = predictiveStart
#endif
    };
    int indices[capacity];
    float scores[capacity];
    uint2 ties[capacity];
    void clear() thread { for (uint i = 0; i < capacity; ++i) indices[i] = -1; }
    void compete(uint slot, float score, uint2 tie, int index) thread {
        if (indices[slot] < 0 || score > scores[slot] ||
            (score == scores[slot] && (tie.x > ties[slot].x || (tie.x == ties[slot].x && tie.y > ties[slot].y)))) {
            indices[slot] = index; scores[slot] = score; ties[slot] = tie;
        }
    }
#if STEEL_PREDICT_CONTACTS || HAS_PREDICT_CONTACTS
    // Newton reserves six hashed nearest-clearance slots and a separate earliest impact
    // for witnesses outside the authored gap that close before the next collision query.
    void predict(float clearance, float impact, uint2 tie, int index) thread {
        uint h = tie.y ^ (tie.x * 0x9e3779b1u);
        h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
        compete(predictiveStart+h%directions, -clearance, tie, index);
        compete(predictiveStart+directions, impact, tie, index);
    }
#endif
    void sample(ManifoldWitness witness, float3 local, const device float4* grid, uint2 tie, int index) thread {
        uint bin = 0;
        float best = dot(witness.normal, reduction_bins[0]);
        for (uint i = 1; i < binCount; ++i) {
            const float d = dot(witness.normal, reduction_bins[i]);
            if (d > best) { bin = i; best = d; }
        }
        const uint base = bin * (directions + 1);
        const float gap = witness.pointGap.w;
        compete(base + directions, -gap, tie, index);
        if (gap < grid[3].w) {
            const float3 axis = reduction_bins[bin];
            const float3 seed = abs(axis.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0);
            const float3 u = normalize(seed - dot(seed, axis) * axis);
            const float2 position(dot(witness.pointGap.xyz, u), dot(witness.pointGap.xyz, cross(axis, u)));
            for (uint i = 0; i < directions; ++i) {
                const float angle = float(i) * 1.0471975511965976f;
                compete(base + i, dot(position, float2(cos(angle), sin(angle))), tie, index);
            }
        }
        const uint code = uint(grid[2].w);
        const uint3 n = (uint3(code) >> uint3(0, 7, 14)) & 127u;
        const uint3 cell = uint3(clamp((local - grid[2].xyz) * grid[3].xyz, float3(0), float3(n - 1u)));
        compete(binsEnd + cell.x + n.x * (cell.y + n.y * cell.z), -gap, tie, index);
    }
};

struct TerrainPair {
    int terrain, convex, leaf;
    bool first;
    bool matches(TerrainPair other) const thread { return terrain == other.terrain && convex == other.convex; }
};

inline TerrainPair terrain_pair(const device float4* grids, int2 shape, uint count) {
    if (any(uint2(shape) >= count)) return TerrainPair{-1, -1, -1, false};
    const int a = int(grids[4 * shape.x].w), b = int(grids[4 * shape.y].w);
    if (a > 0) return TerrainPair{a - 1, shape.y, shape.x, true};
    return TerrainPair{b - 1, shape.x, shape.y, false};
}

// Maps floats to unsigned integers that sort the same way.
static inline uint sortable(float f) {
    const uint i = as_type<uint>(f);
    return i ^ (((i >> 31) != 0u ? 0xffffffffu : 0u) | 0x80000000u);
}

inline ReductionKey contact_reduction_key(ManifoldWitness witness, float3 origin,
                                           uint ga, uint gb, float activationGap, float cellSize) {
    const float4 point = witness.pointGap;
    const float3 normal = gb < ga ? -witness.normal : witness.normal;
    uint bin = 0u;
    float best = -2.0f;
    for (uint i = 0; i < 20u; i++) {
        const float d = dot(normal, reduction_bins[i]);
        if (d > best) {
            best = d;
            bin = i;
        }
    }
    const float3 axis = reduction_bins[bin];
    const float3 seed = abs(axis.y) < 0.9f ? float3(0, 1, 0) : float3(1, 0, 0);
    const float3 u = normalize(seed - dot(seed, axis) * axis), v = cross(axis, u);
    const float3 x = point.xyz - origin;
    const float2 position = float2(dot(x, u), dot(x, v));
    const uint cx = uint(int(clamp(floor(position.x / cellSize + 0.5f), -31.0f, 31.0f)) + 31);
    const uint cy = uint(int(clamp(floor(position.y / cellSize + 0.5f), -31.0f, 31.0f)) + 31);
    const float2 local = position / cellSize - float2(int(cx) - 31, int(cy) - 31);
    const uint2 quantized = uint2(clamp(floor(local * 32768.0f), -16384.0f, 16383.0f) + 16384.0f);
    // The candidates that are not within their gaps yet are reduced apart from
    // those that are: they would take the extreme slots from the contacts that carry the
    // bodies now, and a body resting on a rounded hull would rock between detections.
    const uint approaching = point.w > activationGap ? 1u << 17 : 0u;
    return ReductionKey{uint3(min(ga, gb), max(ga, gb), bin | (cx << 5) | (cy << 11) | approaching), position, point.w,
                        (quantized.x << 16) | (quantized.y << 1) | 1u};
}
// The packed (score, identity) of slot q for a contact: slots 0-5 are the extremes along six
// directions 60 degrees apart, 6 the deepest, 7-12 the extremes over touching contacts
// (gap <= 0). Zero when the contact does not enter the slot.
inline uint2 reduction_score(ReductionKey key, uint q) {
    if (q == 6u) {
        return uint2(sortable(-key.gap), key.identity);
    }
    if (q > 6u && key.gap > 0) {
        return uint2(0u);
    }
    const float angle = float(q > 6u ? q - 7u : q) * 1.0471975511965976f;
    return uint2(sortable(dot(key.position, float2(cos(angle), sin(angle)))), key.identity);
}

template <typename Group>
inline void retain_spatial_extremes(Group group, int head) {
    uint2 best[13] = {};
    for (int j = head; j >= 0; j = group.next(j)) {
        const ReductionKey key = group.key(j);
        for (uint q = 0; q < 13; ++q) {
            const uint2 score = reduction_score(key, q);
            if (score.x > best[q].x || (score.x == best[q].x && score.y > best[q].y))
                best[q] = score;
        }
    }
    for (int j = head; j >= 0; j = group.next(j)) {
        const ReductionKey key = group.key(j);
        bool wins = false;
        for (uint q = 0; q < 13 && !wins; ++q)
            wins = best[q].y != 0 && all(reduction_score(key, q) == best[q]);
        if (!wins) group.drop(j);
    }
}
